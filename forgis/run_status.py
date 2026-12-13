"""Reusable atomic heartbeat writer for ``~/.forgis/run_status.json``.

Zero external dependencies (Python stdlib only). Any motion-commanding runner
(``scripts/pickrim_bench.py``, ``scripts/operator_ui.py``, etc.) can use
:class:`RunStatusHeartbeat` to publish a fresh (<10 s) status file read by
``forgis/monitor/controls.py:read_run_status()`` so the Cell Monitor interlock
blocks dashboard motion while an external controller owns the arm, and unlocks
immediately on normal exit, abort, exception, or ``Ctrl-C``.

Path resolution:
  - Explicit ``path`` argument (if given): empty/whitespace disables writing.
  - Otherwise, if ``FORGIS_RUN_STATUS`` is set in ``os.environ``:
      - empty/whitespace (``FORGIS_RUN_STATUS=""``) disables writing cleanly;
      - non-empty string selects that path.
  - Otherwise defaults to ``Path.home() / ".forgis" / "run_status.json"``.

All filesystem errors are caught and stored on ``self.last_error`` (never
fatal to the caller). Writes are serialized under an internal lock and flushed
atomically via temp-file + ``os.replace`` so readers never observe partial or
corrupt JSON and a background heartbeat can never overwrite a ``stop()`` write.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ENV_RUN_STATUS = "FORGIS_RUN_STATUS"
DEFAULT_INTERVAL_S = 2.0
MIN_INTERVAL_S = 0.05
_INACTIVE_STATES = frozenset({"idle", "done", "stopped", "error"})


def resolve_run_status_path(path: str | os.PathLike[str] | None = None) -> Path | None:
    """Resolve the run-status JSON path, or return ``None`` when disabled."""
    if path is not None:
        raw = str(path).strip()
        return Path(raw) if raw else None
    if ENV_RUN_STATUS in os.environ:
        raw = os.environ[ENV_RUN_STATUS].strip()
        return Path(raw) if raw else None
    return Path.home() / ".forgis" / "run_status.json"


def _sanitize_json(value: Any) -> Any:
    """Convert arbitrary values into strict RFC-8259 JSON-safe primitives (no NaN/Inf)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return str(value)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` as strict UTF-8 JSON to ``path`` via same-dir temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_json(payload), allow_nan=False, separators=(",", ":")) + "\n"
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_name = f.name
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


class RunStatusHeartbeat:
    """Background daemon heartbeat writer for ``~/.forgis/run_status.json``.

    Compatible with ``forgis/monitor/controls.py:read_run_status()`` and
    ``active_runner_reason()`` (PR #62):
      - Active payload includes ``active: True``, ``updated_at``, ``pid``,
        ``runner``, ``mode``, ``phase``, ``stage`` (mirrors ``phase``),
        ``state: "running"``, ``cycle``, and ``pause_supported: False``.
      - Stopped payload writes ``active: False`` with ``stage``/``state`` in
        ``{"done", "stopped", "error"}`` and a fresh ``updated_at`` so the
        Cell Monitor unlocks immediately on exit without waiting for staleness.
    """

    def __init__(
        self,
        runner: str = "pickrim_bench",
        mode: str = "",
        phase: str = "starting",
        cycle: int = 0,
        *,
        pause_supported: bool = False,
        interval_s: float = DEFAULT_INTERVAL_S,
        path: str | os.PathLike[str] | None = None,
        enabled: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self._path: Path | None = resolve_run_status_path(path) if enabled else None
        self._enabled: bool = bool(enabled) and self._path is not None
        self._interval_s: float = max(MIN_INTERVAL_S, float(interval_s))
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started: bool = False
        self._stopped: bool = False
        self._active: bool = False
        self._started_at: float | None = None
        self.last_error: str | None = None
        self._fields: dict[str, Any] = {
            "runner": str(runner),
            "mode": str(mode),
            "phase": str(phase),
            "stage": str(phase),
            "state": "running",
            "cycle": int(cycle),
            "pause_supported": bool(pause_supported),
        }
        if extra:
            for k, v in extra.items():
                if k not in ("active", "updated_at", "pid"):
                    self._fields[str(k)] = v

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def path(self) -> Path | None:
        return self._path

    def snapshot(self) -> dict[str, Any]:
        """Return a copy of the JSON payload that would be written right now."""
        with self._lock:
            return self._build_payload_locked()

    def _build_payload_locked(self) -> dict[str, Any]:
        now = time.time()
        payload: dict[str, Any] = dict(self._fields)
        payload["active"] = bool(self._active)
        payload["updated_at"] = now
        payload["pid"] = os.getpid()
        if self._started_at is not None:
            payload["started_at"] = self._started_at
        return payload

    def _write_locked(self) -> bool:
        if not self._enabled or self._path is None:
            return False
        payload = self._build_payload_locked()
        try:
            write_json_atomic(self._path, payload)
            self.last_error = None
            return True
        except Exception as exc:  # noqa: BLE001 — best-effort non-fatal status writer
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False

    def start(self) -> "RunStatusHeartbeat":
        """Write the initial active status immediately and start the daemon heartbeat thread."""
        if not self._enabled:
            return self
        with self._lock:
            if self._started or self._stopped:
                return self
            self._started = True
            self._active = True
            self._started_at = time.time()
            self._stop_event.clear()
            self._write_locked()
            t = threading.Thread(
                target=self._loop,
                name=f"run-status-{self._fields.get('runner', 'runner')}",
                daemon=True,
            )
            self._thread = t
            t.start()
        return self

    def _loop(self) -> None:
        while not self._stop_event.wait(self._interval_s):
            with self._lock:
                if self._stopped or not self._active:
                    return
                self._write_locked()

    def update(
        self,
        *,
        phase: str | None = None,
        stage: str | None = None,
        cycle: int | None = None,
        mode: str | None = None,
        flush: bool = True,
        **extra: Any,
    ) -> None:
        """Update status fields while active (safe no-op if disabled or already stopped)."""
        if not self._enabled:
            return
        with self._lock:
            if self._stopped or not self._active:
                return
            if mode is not None:
                self._fields["mode"] = str(mode)
            if phase is not None:
                self._fields["phase"] = str(phase)
                if stage is None:
                    self._fields["stage"] = str(phase)
            if stage is not None:
                self._fields["stage"] = str(stage)
                if phase is None:
                    self._fields["phase"] = str(stage)
            if cycle is not None:
                self._fields["cycle"] = int(cycle)
            for k, v in extra.items():
                if k not in ("active", "updated_at", "pid"):
                    self._fields[str(k)] = v
            if flush:
                self._write_locked()

    def stop(self, reason: str = "stopped", *, state: str | None = None) -> None:
        """Stop the heartbeat thread and atomically write ``active: False`` (idempotent)."""
        if not self._enabled:
            return
        thread: threading.Thread | None = None
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            self._active = False
            self._stop_event.set()
            reason_s = str(reason or "stopped")
            if state is not None and str(state).strip().lower() in _INACTIVE_STATES:
                final_state = str(state).strip().lower()
            elif reason_s.strip().lower() in _INACTIVE_STATES:
                final_state = reason_s.strip().lower()
            elif reason_s.strip().lower().startswith("error"):
                final_state = "error"
            else:
                final_state = "stopped"
            self._fields["state"] = final_state
            self._fields["stage"] = final_state
            self._fields["phase"] = final_state
            self._fields["reason"] = reason_s
            if self._started:
                self._write_locked()
            thread = self._thread
            self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def __enter__(self) -> "RunStatusHeartbeat":
        return self.start()

    def __exit__(self, exc_type, exc, _tb) -> bool:
        if exc_type is None:
            self.stop(reason="done", state="done")
        elif issubclass(exc_type, KeyboardInterrupt):
            self.stop(reason="ctrl_c", state="stopped")
        elif not issubclass(exc_type, Exception) or exc_type.__name__ in (
            "RunAborted",
            "StuckBlock",
            "StopRequested",
        ):
            msg = f"{exc_type.__name__}: {exc}" if str(exc) else exc_type.__name__
            self.stop(reason=f"aborted: {msg}", state="stopped")
        else:
            msg = f"{exc_type.__name__}: {exc}" if str(exc) else exc_type.__name__
            self.stop(reason=msg, state="error")
        return False
