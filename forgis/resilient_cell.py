"""Resilient proxy around ``cell_api.Cell`` that rides out transient Wi-Fi / ZMQ drops safely.

Design principles (fail-closed robotics safety):
- Strict timeouts: ``15 s`` for quick reads/control, ``60 s`` for arm/gripper motions (never ``cell_api``'s
  600 s default hang), and ``5 s`` for stop commands.
- Real ``CellError`` replies from the cell (4xx / robot fault / protective stop / soft stop / IK refusal /
  mode error) are **never** retried and are re-raised immediately.
- Reads (``state``, ``image``, ``image_array``, ``gripper_state``, ``jog_status``, ``capabilities``,
  ``record_status``): retried on transient transport drops with short backoff while honoring ``stop_event``.
- **Unanswered moves fail closed by default (``allow_unanswered_move_resume=False``)**: if ``move_l``,
  ``move_j``, ``move_c``, ``gripper_move``, ``gripper_open``, or ``gripper_close`` hits ``NoAnswer`` (or
  another unanswered transport drop), the cell may have been halted by an external cell-monitor STOP while
  leaving ``mode == "ready"``. By default, ``ResilientCell`` sends one short-timeout best-effort stop and
  **never** auto-resumes/re-issues motion on ``NoAnswer``. Callers that explicitly opt in
  (``allow_unanswered_move_resume=True``) still enforce stillness (2 consecutive ``state()`` reads),
  ``mode == "ready"``, already-at-target check, the ``< 5.0 s`` short-outage cap, and ``stop_event`` /
  optional ``stop_latch_path``.
- **Short-outage cap (``max_auto_resume_outage_s = 5.0 s``)**: unsent retries (and opt-in unanswered resumes)
  may auto-resume ONLY when the outage is strictly ``< 5.0 s``. For outages ``>= 5.0 s``, people may have
  walked up to a stopped cell, so ``confirm_resume_fn(outage_s, op_name) -> bool`` is consulted (default
  ``None`` -> fail closed without moving).
- **Strict non-ready refusal**: every mode check treats ANY ``mode != "ready"`` (including ``'freedrive'``,
  ``'disabled'``, ``'error'``, ``'paused'``, ``'unknown'``, ``'protective_stop'``, ``None``) as non-ready /
  halt without ever string-matching stop words.
- **Servo streams (``servo``, ``servo_start``, ``servo_step``, ``servo_move``)**: NEVER auto-retried. On any
  transient transport error, sends a bounded ``servo_stop()`` and re-raises immediately so the caller
  re-observes and sends a fresh chunk from rest through the first-jump fence.
- **Stop commands (``stop``, ``servo_stop``, ``gripper_stop``, ``jog_stop``)**: send **ONE** short-timeout
  (``5 s``) stop with **NO retry loop** by default (``max_stop_retries=0``) so shutdown/abort never hangs
  on a lost cell (always executed even when ``stop_event`` or ``stop_latch_path`` is set; callers may opt
  into bounded stop retries via ``max_stop_retries > 0``). ``stop()`` immediately latches wrapper STOP
  before/regardless of RPC outcome; subsystem stops (``servo_stop``, ``gripper_stop``, ``jog_stop``) do
  not latch full E-STOP because callers legitimately invoke them during normal motion transitions.
- **Monitor STOP latch (enabled by default: ``use_monitor_stop_latch=True``)**: checks
  ``FORGIS_STOP_LATCH`` (or ``~/.forgis/stop_latch`` when unset) outside ``_lock``. Any latch timestamp
  ``>= start_time`` (with ``st_mtime`` fallback for empty/non-float/non-UTF-8 files, and fail-closed on
  non-``FileNotFoundError`` ``OSError``) trips stickily until explicit ``clear_stop_latch()``.
"""

from __future__ import annotations

import logging
import math
import os
import socket
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

try:
    from cell_api.client import NoAnswer, Unreachable
    from cell_api.protocol import CellError
except Exception:  # pragma: no cover - fallback when cell_api is absent in minimal envs
    class CellError(RuntimeError):
        pass

    class NoAnswer(CellError):
        pass

    class Unreachable(NoAnswer):
        pass

try:
    import zmq as _zmq
    _ZMQ_ERROR_TYPES: tuple[type[BaseException], ...] = (_zmq.ZMQError,)
except Exception:  # pragma: no cover
    _ZMQ_ERROR_TYPES = ()

try:
    from forgis.cell import StopRequested
except Exception:  # pragma: no cover
    class StopRequested(RuntimeError):
        pass


DEFAULT_TIMEOUT_S = 15.0
DEFAULT_MOVE_TIMEOUT_S = 60.0
DEFAULT_STOP_TIMEOUT_S = 5.0
DEFAULT_BUDGET_S = 180.0
DEFAULT_STOP_BUDGET_S = 5.0
DEFAULT_MAX_MOVE_RETRIES = 2
DEFAULT_MAX_STOP_RETRIES = 0
DEFAULT_ALLOW_UNANSWERED_MOVE_RESUME = False
DEFAULT_MAX_AUTO_RESUME_OUTAGE_S = 5.0
DEFAULT_READ_BACKOFF_S = 0.5
DEFAULT_MAX_READ_BACKOFF_S = 2.0
DEFAULT_STOP_BACKOFF_S = 0.25
DEFAULT_POLL_INTERVAL_S = 0.5
DEFAULT_STILL_SETTLE_S = 0.25
DEFAULT_STILL_TIMEOUT_S = 30.0
DEFAULT_INFLIGHT_POLL_INTERVAL_S = 0.05
DEFAULT_INFLIGHT_STOP_INTERVAL_S = 0.10
STILL_MAX_DQ_RAD = 0.002
STILL_MAX_DP_M = 0.001
GRIPPER_AT_TARGET_TOL_M = 0.002
STOP_LATCH_ENV_VAR = "FORGIS_STOP_LATCH"
DEFAULT_MONITOR_STOP_LATCH_REL = Path(".forgis") / "stop_latch"
DEFAULT_USE_MONITOR_STOP_LATCH = True

_UNSENT_EXTRA_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionRefusedError,
    socket.gaierror,
)
_UNANSWERED_EXTRA_ERRORS: tuple[type[BaseException], ...] = (
    TimeoutError,
    BrokenPipeError,
    ConnectionResetError,
    ConnectionAbortedError,
) + _ZMQ_ERROR_TYPES


def is_real_cell_error(exc: BaseException) -> bool:
    """True when ``exc`` is an authoritative ``CellError`` from the cell (NOT a transport drop)."""
    return isinstance(exc, CellError) and not isinstance(exc, NoAnswer)


def is_unsent_error(exc: BaseException) -> bool:
    """True when ``exc`` indicates the request never left the client (safe to re-send once ready)."""
    return isinstance(exc, Unreachable) or isinstance(exc, _UNSENT_EXTRA_ERRORS)


def is_unanswered_error(exc: BaseException) -> bool:
    """True when ``exc`` indicates a transport drop AFTER the request may have been sent."""
    if is_unsent_error(exc):
        return False
    if isinstance(exc, NoAnswer):
        return True
    return isinstance(exc, _UNANSWERED_EXTRA_ERRORS)


def is_transient_error(exc: BaseException) -> bool:
    """True for any retryable transport/timeout drop; strictly False for real ``CellError`` replies."""
    if is_real_cell_error(exc):
        return False
    return is_unsent_error(exc) or is_unanswered_error(exc)


def _positive_float(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be a finite positive number, got {val!r}")
    return f


def _nonneg_float(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {val!r}")
    return f


def _nonneg_int(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return int(val)


def _finite_vec(values: Any, min_len: int) -> list[float] | None:
    if isinstance(values, (str, bytes, bytearray, dict)):
        return None
    if not isinstance(values, (list, tuple)) and not hasattr(values, "__iter__"):
        return None
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    if len(out) < min_len or not all(math.isfinite(v) for v in out):
        return None
    return out


def _state_mode(st: Any) -> Any:
    """Extract ``mode`` from a cell ``state()`` dict, or ``None`` if missing / non-dict."""
    return st.get("mode") if isinstance(st, dict) else None


def _materialize_iterable_arg(raw: Any) -> Any:
    """Convert one-shot iterators/generators to a reusable list so fn() and retries see identical targets."""
    if raw is None or isinstance(raw, (list, tuple, str, bytes, bytearray, dict)):
        return raw
    if hasattr(raw, "__len__") and hasattr(raw, "__getitem__"):
        return raw
    if hasattr(raw, "__iter__"):
        return list(raw)
    return raw


class ResilientCell:
    """Safety-hardened proxy around ``cell_api.Cell`` for unreliable Wi-Fi links."""

    READ_METHODS: frozenset[str] = frozenset({
        "state",
        "image",
        "image_array",
        "gripper_state",
        "jog_status",
        "capabilities",
        "record_status",
    })
    # Stop commands always bypass STOP/stop_latch guards so operators can re-stop safely.
    # Only full cell `stop()` latches `_stop_latched = True`; subsystem/chunk stops (`servo_stop`,
    # `gripper_stop`, `jog_stop`) are used during normal transitions (e.g. Stage-1 servo chunk end
    # before Stage-2 move_l) and intentionally do NOT latch the full wrapper E-STOP.
    STOP_METHODS: frozenset[str] = frozenset({
        "stop",
        "servo_stop",
        "gripper_stop",
        "jog_stop",
    })
    # Cleanup/teardown callables safe to run even after STOP / stop_latch is active.
    SAFE_WHEN_STOPPED_METHODS: frozenset[str] = frozenset({
        "record_stop",
        "close",
    })
    # Absolute-target arm moves safe to resume after stillness + ready + short-outage checks.
    # Relative / delta motions and arc moves (move_c) must NEVER auto-resume on unanswered drops.
    MOVE_METHODS: frozenset[str] = frozenset({
        "move_l",
        "move_j",
    })
    # Non-absolute arm moves (e.g. arc through via point): retry unsent only, NEVER auto-resume unanswered.
    NON_ABSOLUTE_MOVE_METHODS: frozenset[str] = frozenset({
        "move_c",
    })
    GRIPPER_MOVE_METHODS: frozenset[str] = frozenset({
        "gripper_move",
        "gripper_open",
        "gripper_close",
    })
    # Servo streaming calls: NEVER retried; on transient drop attempt servo_stop() and re-raise immediately.
    NO_RETRY_SERVO_METHODS: frozenset[str] = frozenset({
        "servo",
        "servo_start",
        "servo_step",
        "servo_move",
    })

    def __init__(
        self,
        cell: Any,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        move_timeout_s: float = DEFAULT_MOVE_TIMEOUT_S,
        stop_timeout_s: float = DEFAULT_STOP_TIMEOUT_S,
        connect_timeout_s: float | None = None,
        budget_s: float = DEFAULT_BUDGET_S,
        stop_budget_s: float = DEFAULT_STOP_BUDGET_S,
        max_move_retries: int = DEFAULT_MAX_MOVE_RETRIES,
        max_stop_retries: int = DEFAULT_MAX_STOP_RETRIES,
        allow_unanswered_move_resume: bool = DEFAULT_ALLOW_UNANSWERED_MOVE_RESUME,
        max_auto_resume_outage_s: float = DEFAULT_MAX_AUTO_RESUME_OUTAGE_S,
        confirm_resume_fn: Callable[[float, str], bool] | None = None,
        read_backoff_s: float = DEFAULT_READ_BACKOFF_S,
        max_read_backoff_s: float = DEFAULT_MAX_READ_BACKOFF_S,
        stop_backoff_s: float = DEFAULT_STOP_BACKOFF_S,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        still_settle_s: float = DEFAULT_STILL_SETTLE_S,
        still_timeout_s: float = DEFAULT_STILL_TIMEOUT_S,
        still_max_dq_rad: float = STILL_MAX_DQ_RAD,
        still_max_dp_m: float = STILL_MAX_DP_M,
        stop_event: Any = None,
        stop_latch_path: str | Path | None = None,
        use_monitor_stop_latch: bool = DEFAULT_USE_MONITOR_STOP_LATCH,
        inflight_poll_interval_s: float = DEFAULT_INFLIGHT_POLL_INTERVAL_S,
        inflight_stop_interval_s: float = DEFAULT_INFLIGHT_STOP_INTERVAL_S,
        sleep_fn: Callable[[float], None] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
        wall_time_fn: Callable[[], float] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if cell is None:
            raise ValueError("ResilientCell requires a non-None cell instance")
        if confirm_resume_fn is not None and not callable(confirm_resume_fn):
            raise ValueError("confirm_resume_fn must be callable or None")
        self._use_monitor_stop_latch = bool(use_monitor_stop_latch)
        if stop_latch_path is not None:
            if isinstance(stop_latch_path, str) and not stop_latch_path.strip():
                raise ValueError("stop_latch_path must be a non-empty path or None")
            self._stop_latch_path: Path | None = Path(stop_latch_path)
        elif self._use_monitor_stop_latch:
            env_latch = os.environ.get(STOP_LATCH_ENV_VAR, "").strip()
            if env_latch:
                self._stop_latch_path = Path(env_latch)
            else:
                self._stop_latch_path = Path.home() / DEFAULT_MONITOR_STOP_LATCH_REL
        else:
            self._stop_latch_path = None
        self._cell = cell
        self._timeout_s = _positive_float(timeout_s, "timeout_s")
        self._move_timeout_s = _positive_float(move_timeout_s, "move_timeout_s")
        self._stop_timeout_s = _positive_float(stop_timeout_s, "stop_timeout_s")
        self._connect_timeout_s = (
            _positive_float(connect_timeout_s, "connect_timeout_s")
            if connect_timeout_s is not None
            else None
        )
        self._budget_s = _nonneg_float(budget_s, "budget_s")
        self._stop_budget_s = _nonneg_float(stop_budget_s, "stop_budget_s")
        self._max_move_retries = _nonneg_int(max_move_retries, "max_move_retries")
        self._max_stop_retries = _nonneg_int(max_stop_retries, "max_stop_retries")
        self._allow_unanswered_move_resume = bool(allow_unanswered_move_resume)
        self._max_auto_resume_outage_s = _nonneg_float(max_auto_resume_outage_s, "max_auto_resume_outage_s")
        self._confirm_resume_fn = confirm_resume_fn
        self._read_backoff_s = _nonneg_float(read_backoff_s, "read_backoff_s")
        self._max_read_backoff_s = max(self._read_backoff_s, _nonneg_float(max_read_backoff_s, "max_read_backoff_s"))
        self._stop_backoff_s = _nonneg_float(stop_backoff_s, "stop_backoff_s")
        self._poll_interval_s = _nonneg_float(poll_interval_s, "poll_interval_s")
        self._still_settle_s = _nonneg_float(still_settle_s, "still_settle_s")
        self._still_timeout_s = _positive_float(still_timeout_s, "still_timeout_s")
        self._still_max_dq_rad = _positive_float(still_max_dq_rad, "still_max_dq_rad")
        self._still_max_dp_m = _positive_float(still_max_dp_m, "still_max_dp_m")
        self._stop_event = stop_event
        self._sleep_fn = sleep_fn
        self._monotonic = monotonic_fn or time.monotonic
        self._wall_time = wall_time_fn or time.time
        self._start_time = float(self._wall_time())
        self._log = logger or logging.getLogger(__name__)

        self._lock = threading.RLock()
        self._active_stops = 0
        self._stop_latched = False
        self._wrapper_stop_latched = False
        self._file_stop_latched = False

        # Dedicated in-flight motion tracker & active STOP/monitor-latch watcher state.
        # _inflight_lock is NEVER held during RPCs or filesystem I/O and NEVER nested with _lock.
        self._inflight_lock = threading.Lock()
        self._inflight_cond = threading.Condition(self._inflight_lock)
        self._inflight_calls: dict[int, str] = {}
        self._inflight_next_id = 0
        self._inflight_stop_triggered = False
        self._stopped_flight_kinds: set[str] = set()
        self._inflight_watcher_running = False
        self._inflight_watcher_thread: threading.Thread | None = None
        self._inflight_wake_gen = 0
        self._inflight_latest_start_mono = 0.0
        self._inflight_poll_interval_s = _positive_float(inflight_poll_interval_s, "inflight_poll_interval_s")
        self._inflight_stop_interval_s = _positive_float(inflight_stop_interval_s, "inflight_stop_interval_s")

        # Telemetry counters
        self._retries = 0
        self._read_retries = 0
        self._move_retries = 0
        self._stop_retries = 0
        self._reconnects = 0
        self._last_error: str | None = None
        self._last_error_ts: float | None = None

        # Enforce strict quick/motion timeouts on wrapped Cell immediately (never 600 s default hang)
        if hasattr(self._cell, "timeout_s"):
            self._cell.timeout_s = self._timeout_s
        if hasattr(self._cell, "move_timeout_s"):
            self._cell.move_timeout_s = self._move_timeout_s
        if self._connect_timeout_s is not None and hasattr(self._cell, "connect_timeout_s"):
            self._cell.connect_timeout_s = self._connect_timeout_s

    def __repr__(self) -> str:  # never exposes tokens
        return (
            f"ResilientCell({self._cell!r}, timeout_s={self._timeout_s:g}, "
            f"move_timeout_s={self._move_timeout_s:g}, retries={self.retries}, reconnects={self.reconnects})"
        )

    @property
    def cell(self) -> Any:
        """Underlying wrapped ``Cell`` object."""
        return self._cell

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    @property
    def move_timeout_s(self) -> float:
        return self._move_timeout_s

    @property
    def stop_timeout_s(self) -> float:
        return self._stop_timeout_s

    @property
    def max_auto_resume_outage_s(self) -> float:
        return self._max_auto_resume_outage_s

    @property
    def allow_unanswered_move_resume(self) -> bool:
        return self._allow_unanswered_move_resume

    @property
    def stop_latch_path(self) -> Path | None:
        return self._stop_latch_path

    @property
    def use_monitor_stop_latch(self) -> bool:
        return self._use_monitor_stop_latch

    @property
    def start_time(self) -> float:
        with self._lock:
            return self._start_time

    @property
    def stop_latched(self) -> bool:
        return self._is_stop_latched()

    def clear_stop_latch(self) -> None:
        """Clear wrapper-local and sticky file STOP latch and advance start_time (explicit operator reset only)."""
        with self._lock:
            self._stop_latched = False
            self._wrapper_stop_latched = False
            self._file_stop_latched = False
            self._start_time = float(self._wall_time())
        with self._inflight_lock:
            if not self._inflight_calls:
                self._inflight_stop_triggered = False
                self._stopped_flight_kinds.clear()

    @property
    def retries(self) -> int:
        with self._lock:
            return self._retries

    @property
    def reconnects(self) -> int:
        with self._lock:
            return self._reconnects

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def telemetry(self) -> dict[str, Any]:
        """Thread-safe snapshot of resilience counters for UI / logging (never holds ``_lock`` during latch I/O)."""
        with self._lock:
            latched = self._stop_latched
            wrapper_latched = self._wrapper_stop_latched
            snap = {
                "retries": self._retries,
                "read_retries": self._read_retries,
                "move_retries": self._move_retries,
                "stop_retries": self._stop_retries,
                "reconnects": self._reconnects,
                "last_error": self._last_error,
                "last_error_ts": self._last_error_ts,
                "timeout_s": self._timeout_s,
                "move_timeout_s": self._move_timeout_s,
                "stop_timeout_s": self._stop_timeout_s,
                "max_stop_retries": self._max_stop_retries,
                "allow_unanswered_move_resume": self._allow_unanswered_move_resume,
                "wrapper_stop_latched": wrapper_latched,
                "stop_latch_active": latched,
                "max_auto_resume_outage_s": self._max_auto_resume_outage_s,
            }
        if not latched and self._is_stop_latch_file_tripped():
            snap["stop_latch_active"] = True
        return snap

    # ----- stop_event & timing helpers

    def _latch_wrapper_stop(self) -> None:
        """Latch internal STOP immediately (and set stop_event if present) before/regardless of stop() RPC outcome."""
        with self._lock:
            self._stop_latched = True
            self._wrapper_stop_latched = True
        ev = self._stop_event
        if ev is not None:
            set_fn = getattr(ev, "set", None)
            if callable(set_fn):
                try:
                    set_fn()
                except Exception:
                    pass
        # If any motion/actuator call is already in flight (e.g. blocked in ZMQ connect/POLLOUT),
        # activate/wake the in-flight watcher immediately so follow-up stops land after it connects.
        t_to_start: threading.Thread | None = None
        with self._inflight_lock:
            if self._inflight_calls:
                self._inflight_stop_triggered = True
                self._stopped_flight_kinds.update(self._inflight_calls.values())
                if not self._inflight_watcher_running:
                    self._inflight_watcher_running = True
                    t_to_start = threading.Thread(
                        target=self._inflight_watcher_loop,
                        name="ResilientCell-inflight-watcher",
                        daemon=True,
                    )
                    self._inflight_watcher_thread = t_to_start
                else:
                    self._inflight_wake_gen += 1
                    self._inflight_cond.notify_all()
        if t_to_start is not None:
            try:
                t_to_start.start()
            except BaseException:
                with self._inflight_lock:
                    self._inflight_watcher_running = False
                    self._inflight_cond.notify_all()

    @staticmethod
    def _inflight_cmd_kind(name: str) -> str:
        if name.startswith("gripper"):
            return "gripper"
        if name == "freedrive":
            return "freedrive"
        if name.startswith("jog"):
            return "jog"
        if name.startswith("servo"):
            return "servo"
        return "arm"

    def _enter_inflight(self, name: str) -> int:
        """Register a motion/actuator call in-flight with Dekker STOP re-check and active watcher."""
        kind = self._inflight_cmd_kind(name)
        t_to_start: threading.Thread | None = None
        now_mono = time.monotonic()
        with self._inflight_lock:
            self._inflight_next_id += 1
            call_id = self._inflight_next_id
            self._inflight_calls[call_id] = kind
            self._inflight_latest_start_mono = now_mono
            if self._inflight_stop_triggered:
                self._stopped_flight_kinds.add(kind)
        # Dekker re-check AFTER registering in-flight (OUTSIDE all locks so latch file I/O never holds a lock).
        try:
            self._check_not_stopped(name)
        except BaseException:
            self._exit_inflight(call_id, aborted_before_send=True)
            raise
        with self._inflight_lock:
            if call_id in self._inflight_calls:
                if not self._inflight_watcher_running:
                    self._inflight_watcher_running = True
                    t_to_start = threading.Thread(
                        target=self._inflight_watcher_loop,
                        name="ResilientCell-inflight-watcher",
                        daemon=True,
                    )
                    self._inflight_watcher_thread = t_to_start
                else:
                    self._inflight_wake_gen += 1
                    self._inflight_cond.notify_all()
        if t_to_start is not None:
            try:
                t_to_start.start()
            except BaseException:
                with self._inflight_lock:
                    self._inflight_watcher_running = False
                    self._inflight_cond.notify_all()
                raise
        return call_id

    def _exit_inflight(self, call_id: int, *, aborted_before_send: bool = False) -> None:
        """Remove a completed motion/actuator call and wake watcher for post-drain stop or clean exit."""
        # Fast catch outside all locks: if STOP / monitor stop_latch tripped while a short call was in flight
        # (before the watcher's next 50 ms poll tick), ensure the post-drain stop pass still fires.
        stopped_at_exit = (not aborted_before_send) and self._is_stop_latched()
        t_to_start: threading.Thread | None = None
        with self._inflight_lock:
            kind = self._inflight_calls.pop(call_id, None)
            if not aborted_before_send and kind is not None and (stopped_at_exit or self._inflight_stop_triggered):
                self._inflight_stop_triggered = True
                self._stopped_flight_kinds.add(kind)
                if not self._inflight_watcher_running:
                    self._inflight_watcher_running = True
                    t_to_start = threading.Thread(
                        target=self._inflight_watcher_loop,
                        name="ResilientCell-inflight-watcher",
                        daemon=True,
                    )
                    self._inflight_watcher_thread = t_to_start
            if not self._inflight_calls or stopped_at_exit:
                self._inflight_wake_gen += 1
                self._inflight_cond.notify_all()
        if t_to_start is not None:
            try:
                t_to_start.start()
            except BaseException:
                with self._inflight_lock:
                    self._inflight_watcher_running = False
                    self._inflight_cond.notify_all()

    def _send_inflight_followup_stops(self, kinds: set[str]) -> None:
        """Send targeted underlying stop commands directly outside ``_lock`` / ``_inflight_lock``."""
        calls: list[tuple[str, tuple[Any, ...]]] = [("stop", ())]
        if "gripper" in kinds:
            calls.append(("gripper_stop", ()))
        if "freedrive" in kinds:
            calls.append(("freedrive", (False,)))
        if "jog" in kinds:
            calls.append(("jog_stop", ()))
        if "servo" in kinds:
            calls.append(("servo_stop", ()))
        for method_name, call_args in calls:
            fn = getattr(self._cell, method_name, None)
            if not callable(fn):
                continue
            try:
                fn(*call_args)
            except Exception as exc:
                self._log.warning("ResilientCell in-flight follow-up %s failed: %s", method_name, exc)

    def _inflight_watcher_loop(self) -> None:
        """Daemon watcher active ONLY while in-flight motion/actuator calls exist or post-drain stops remain."""
        stop_active_for_flight = False
        try:
            while True:
                # 1. Inspect in-flight state FIRST so an already-drained normal flight exits cleanly
                #    without doing unnecessary post-flight stop_latch filesystem I/O.
                with self._inflight_lock:
                    gen = self._inflight_wake_gen
                    active_kinds = set(self._inflight_calls.values())
                    latest_start = self._inflight_latest_start_mono
                    triggered = self._inflight_stop_triggered
                    if not active_kinds:
                        if (triggered or stop_active_for_flight) and self._stopped_flight_kinds:
                            send_kinds = set(self._stopped_flight_kinds)
                            self._stopped_flight_kinds.clear()
                            self._inflight_stop_triggered = False
                            stop_active_for_flight = False
                            do_post_drain = True
                        else:
                            self._inflight_stop_triggered = False
                            self._stopped_flight_kinds.clear()
                            self._inflight_watcher_running = False
                            self._inflight_cond.notify_all()
                            return
                    else:
                        do_post_drain = False
                        # If not yet triggered by rc.stop() / previous poll, wait one poll tick first:
                        # Dekker just verified not-stopped at call entry, rc.stop() wakes us immediately
                        # via _inflight_cond, and fast unstopped calls exit here with zero extra file I/O.
                        if not triggered and not stop_active_for_flight:
                            elapsed = time.monotonic() - latest_start if latest_start > 0.0 else 0.0
                            if elapsed >= self._move_timeout_s:
                                self._inflight_watcher_running = False
                                self._inflight_cond.notify_all()
                                return
                            self._inflight_cond.wait(timeout=self._inflight_poll_interval_s)
                            if not self._inflight_calls:
                                continue
                            gen = self._inflight_wake_gen
                            active_kinds = set(self._inflight_calls.values())
                            latest_start = self._inflight_latest_start_mono
                            triggered = self._inflight_stop_triggered

                # 2. Final post-drain stop pass right after all in-flight calls return (outside all locks).
                if do_post_drain:
                    self._send_inflight_followup_stops(send_kinds)
                    continue

                # 3. Call(s) ARE still in flight! Check stop latch OUTSIDE all locks.
                stopped = self._is_stop_latched()
                elapsed = time.monotonic() - latest_start if latest_start > 0.0 else 0.0
                if stopped or triggered or stop_active_for_flight:
                    with self._inflight_lock:
                        # Re-check under lock: if all calls drained cleanly before stop fired, don't spuriously stop!
                        if (
                            not self._inflight_calls
                            and not self._inflight_stop_triggered
                            and not self._stopped_flight_kinds
                        ):
                            continue
                        self._inflight_stop_triggered = True
                        self._stopped_flight_kinds.update(self._inflight_calls.values())
                        if not self._stopped_flight_kinds:
                            self._stopped_flight_kinds.update(active_kinds)
                        send_kinds = set(self._stopped_flight_kinds)
                    stop_active_for_flight = True
                    self._send_inflight_followup_stops(send_kinds)
                    with self._inflight_lock:
                        if not self._inflight_calls:
                            continue
                    if elapsed >= self._move_timeout_s:
                        self._log.warning(
                            "ResilientCell in-flight STOP watcher reached move_timeout_s=%.1fs bound; exiting",
                            self._move_timeout_s,
                        )
                        with self._inflight_lock:
                            self._inflight_watcher_running = False
                            self._inflight_cond.notify_all()
                        return
                    with self._inflight_lock:
                        if self._inflight_wake_gen == gen and self._inflight_calls:
                            self._inflight_cond.wait(timeout=self._inflight_stop_interval_s)
                else:
                    if elapsed >= self._move_timeout_s:
                        with self._inflight_lock:
                            self._inflight_watcher_running = False
                            self._inflight_cond.notify_all()
                        return
        except BaseException:
            with self._inflight_lock:
                self._inflight_watcher_running = False
                self._inflight_cond.notify_all()
            raise

    def _latch_file_trip(self, observed_start_time: float) -> bool:
        """Stickily latch a monitor stop-latch file trip unless ``clear_stop_latch()`` already advanced ``_start_time``."""
        with self._lock:
            if self._start_time != observed_start_time:
                return False
            self._stop_latched = True
            self._file_stop_latched = True
            return True

    def _is_stop_latch_file_tripped(self) -> bool:
        """Return True iff the monitor stop-latch file exists with timestamp >= ``_start_time`` (or unreadable).

        Performs all filesystem I/O outside ``_lock``, tolerates non-UTF-8 bytes via ``st_mtime`` fallback,
        and latches ``_stop_latched = True`` stickily once tripped so removing/clearing the file later cannot
        un-halt an already-tripped wrapper.
        """
        path = self._stop_latch_path
        if path is None:
            return False
        with self._lock:
            start_time = self._start_time
        try:
            st = path.stat()
        except FileNotFoundError:
            return False
        except OSError:
            return self._latch_file_trip(start_time)  # fail closed on permission / I/O errors
        try:
            raw_bytes = path.read_bytes()
        except FileNotFoundError:
            return False
        except OSError:
            return self._latch_file_trip(start_time)  # fail closed on unreadable latch
        latch_ts: float | None = None
        try:
            raw_text = raw_bytes.decode("utf-8").strip()
        except ValueError:  # catches UnicodeDecodeError safely; fall back to st_mtime
            raw_text = ""
        if raw_text:
            first_line = raw_text.splitlines()[0].strip()
            try:
                parsed = float(first_line)
                if math.isfinite(parsed):
                    latch_ts = parsed
            except ValueError:
                latch_ts = None
        if latch_ts is None:
            latch_ts = float(st.st_mtime)
        if latch_ts >= start_time:
            return self._latch_file_trip(start_time)
        return False

    def _is_stop_latched(self) -> bool:
        with self._lock:
            if self._stop_latched:
                return True
        return self._is_stop_latch_file_tripped()

    def _is_stopped(self) -> bool:
        if self._is_stop_latched():
            return True
        ev = self._stop_event
        if ev is None:
            return False
        is_set = getattr(ev, "is_set", None)
        if callable(is_set):
            return bool(is_set())
        if callable(ev):
            return bool(ev())
        return bool(ev)

    def _check_not_stopped(self, action: str) -> None:
        with self._lock:
            latched = self._stop_latched
            wrapper_latched = self._wrapper_stop_latched
            file_latched = self._file_stop_latched
        if latched:
            if file_latched and not wrapper_latched:
                raise StopRequested(f"stop latch active ({self._stop_latch_path}): aborted {action}")
            raise StopRequested(f"wrapper stop latched: aborted {action}")
        if self._is_stop_latch_file_tripped():
            raise StopRequested(f"stop latch active ({self._stop_latch_path}): aborted {action}")
        if self._is_stopped():
            raise StopRequested(f"stop requested: aborted {action}")

    def _sleep(self, seconds: float, *, honor_stop: bool) -> None:
        dt = max(0.0, float(seconds))
        if honor_stop:
            self._check_not_stopped("retry wait")
        if dt <= 0.0:
            return
        if self._sleep_fn is not None:
            self._sleep_fn(dt)
            if honor_stop:
                self._check_not_stopped("retry wait")
            return
        if honor_stop and self._stop_event is not None and callable(getattr(self._stop_event, "wait", None)):
            if self._stop_event.wait(timeout=dt):
                raise StopRequested("stop requested: aborted retry wait")
            return
        time.sleep(dt)
        if honor_stop:
            self._check_not_stopped("retry wait")

    def _record_error(self, where: str, exc: BaseException) -> None:
        msg = f"{where}: {type(exc).__name__}: {exc}"
        with self._lock:
            self._last_error = msg
            self._last_error_ts = self._monotonic()

    def _inc_retry(self, kind: str) -> None:
        with self._lock:
            self._retries += 1
            if kind == "read":
                self._read_retries += 1
            elif kind == "move":
                self._move_retries += 1
            elif kind == "stop":
                self._stop_retries += 1

    def _inc_reconnect(self) -> None:
        with self._lock:
            self._reconnects += 1

    def _check_outage_resume_allowed(self, outage_s: float, op_name: str, exc: BaseException) -> bool:
        """Gate automatic motion resume on short-outage cap (< 5.0 s) or explicit operator confirmation.

        Returns True when ``confirm_resume_fn`` was consulted and approved (caller should re-verify state).
        """
        if outage_s < self._max_auto_resume_outage_s:
            return False
        if self._confirm_resume_fn is None:
            raise RuntimeError(
                f"{op_name}: outage lasted {outage_s:.2f} s (>= {self._max_auto_resume_outage_s:g} s); "
                f"refusing to auto-resume without confirmation"
            ) from exc
        approved = bool(self._confirm_resume_fn(outage_s, op_name))
        if not approved:
            raise RuntimeError(
                f"{op_name}: resume declined after {outage_s:.2f} s outage"
            ) from exc
        return True

    # ----- dynamic attribute / method forwarding

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._cell, name)
        if not callable(attr):
            return attr
        if name in self.READ_METHODS:
            return lambda *a, **kw: self._retry_read(name, attr, a, kw)
        if name in self.STOP_METHODS:
            return lambda *a, **kw: self._retry_stop(name, attr, a, kw, latch_stop=(name == "stop"))
        if name in self.MOVE_METHODS:
            return lambda *a, **kw: self._resilient_move(
                name, attr, a, kw, allow_unanswered_resume=self._allow_unanswered_move_resume
            )
        if name in self.NON_ABSOLUTE_MOVE_METHODS:
            return lambda *a, **kw: self._resilient_move(name, attr, a, kw, allow_unanswered_resume=False)
        if name in self.GRIPPER_MOVE_METHODS:
            return lambda *a, **kw: self._resilient_gripper_move(name, attr, a, kw)
        if name in self.NO_RETRY_SERVO_METHODS:
            return lambda *a, **kw: self._fail_closed_servo(name, attr, a, kw)
        if name in self.SAFE_WHEN_STOPPED_METHODS:
            return attr
        return lambda *a, **kw: self._guarded_passthrough(name, attr, a, kw)

    def _guarded_passthrough(
        self, name: str, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        call_id = self._enter_inflight(name)
        try:
            return fn(*args, **kwargs)
        finally:
            self._exit_inflight(call_id)

    def run_motion(
        self,
        method_name: str,
        *args: Any,
        allow_unanswered_resume: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Invoke a cell motion method with explicit ``allow_unanswered_resume`` control.

        Defaults to ``allow_unanswered_resume=False`` so relative/delta moves (shake-off twists,
        nudges, arcs) never auto-resume blindly after an unanswered drop; callers must recompute
        targets from fresh ``state()`` instead.
        """
        fn = getattr(self._cell, method_name)
        if not callable(fn):
            raise TypeError(f"{method_name!r} on wrapped cell is not callable")
        if method_name in self.NO_RETRY_SERVO_METHODS:
            return self._fail_closed_servo(method_name, fn, args, kwargs)
        return self._resilient_move(
            method_name,
            fn,
            args,
            kwargs,
            allow_unanswered_resume=bool(allow_unanswered_resume),
        )

    # ----- reads

    def _retry_read(
        self,
        name: str,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        budget_override_s: float | None = None,
    ) -> Any:
        t0 = self._monotonic()
        budget = self._budget_s if budget_override_s is None else max(0.0, float(budget_override_s))
        backoff = self._read_backoff_s
        while True:
            self._check_not_stopped(name)
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                self._record_error(name, exc)
                if not is_transient_error(exc):
                    raise
                self._check_not_stopped(name)
                elapsed = self._monotonic() - t0
                if elapsed >= budget:
                    raise
                self._inc_retry("read")
                self._log.warning("ResilientCell %s transient error (%s); retrying in %.2fs", name, exc, backoff)
                self._sleep(min(backoff, max(0.0, budget - elapsed)), honor_stop=True)
                backoff = min(self._max_read_backoff_s, max(backoff * 1.5, self._read_backoff_s))

    # ----- stops (always aggressive, short 5s timeout, NEVER aborted by stop_event)

    def _call_with_stop_timeout(self, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        has_timeout = hasattr(self._cell, "timeout_s")
        if has_timeout:
            with self._lock:
                self._active_stops += 1
                self._cell.timeout_s = self._stop_timeout_s
        try:
            return fn(*args, **kwargs)
        finally:
            if has_timeout:
                with self._lock:
                    self._active_stops = max(0, self._active_stops - 1)
                    if self._active_stops == 0:
                        self._cell.timeout_s = self._timeout_s

    def _retry_stop(
        self,
        name: str,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        latch_stop: bool = False,
    ) -> Any:
        if latch_stop:
            self._latch_wrapper_stop()
        t0 = self._monotonic()
        attempts = 0
        while True:
            try:
                return self._call_with_stop_timeout(fn, args, kwargs)
            except Exception as exc:
                self._record_error(name, exc)
                if not is_transient_error(exc):
                    raise
                elapsed = self._monotonic() - t0
                if attempts >= self._max_stop_retries or elapsed >= self._stop_budget_s:
                    raise
                attempts += 1
                self._inc_retry("stop")
                self._log.warning(
                    "ResilientCell %s transient error (%s); aggressive stop retry %d/%d",
                    name, exc, attempts, self._max_stop_retries,
                )
                self._sleep(min(self._stop_backoff_s, max(0.0, self._stop_budget_s - elapsed)), honor_stop=False)

    def _best_effort_stop(self, stop_method: str) -> bool:
        """Send one quick short-timeout stop command; returns True if the cell answered cleanly."""
        fn = getattr(self._cell, stop_method, None)
        if not callable(fn):
            return False
        try:
            self._call_with_stop_timeout(fn, (), {})
            return True
        except Exception as exc:
            self._record_error(stop_method, exc)
            if not is_transient_error(exc):
                self._log.warning("ResilientCell best-effort %s returned CellError: %s", stop_method, exc)
                return True
            return False

    # ----- servo (strict fail-closed + aggressive servo_stop on transport drop)

    def _fail_closed_servo(
        self, name: str, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        call_id = self._enter_inflight(name)
        try:
            try:
                return fn(*args, **kwargs)
            finally:
                self._exit_inflight(call_id)
        except Exception as exc:
            self._record_error(name, exc)
            if is_transient_error(exc):
                servo_stop_fn = getattr(self._cell, "servo_stop", None)
                if callable(servo_stop_fn):
                    try:
                        self._retry_stop("servo_stop", servo_stop_fn, (), {})
                    except Exception as stop_exc:
                        self._log.warning(
                            "ResilientCell aggressive servo_stop after %s drop failed: %s", name, stop_exc
                        )
            raise

    # ----- reconnect & stillness verification

    def _wait_for_reconnect(
        self,
        reason: str,
        t0: float,
        *,
        t_disconnect: float | None = None,
    ) -> tuple[dict[str, Any], float]:
        """Poll ``cell.state()`` until the cell responds; returns ``(state, outage_s)``."""
        t_disc = self._monotonic() if t_disconnect is None else float(t_disconnect)
        self._log.warning("ResilientCell connection drop (%s); waiting for reconnect (budget %.0fs)", reason, self._budget_s)
        backoff = self._poll_interval_s
        while True:
            self._check_not_stopped(f"reconnect after {reason}")
            try:
                st = self._cell.state()
            except Exception as exc:
                self._record_error("reconnect:state", exc)
                if not is_transient_error(exc):
                    raise
                elapsed = self._monotonic() - t0
                if elapsed >= self._budget_s:
                    raise NoAnswer(f"no connection to cell for {elapsed:.1f} s ({exc})") from exc
                self._sleep(min(backoff, max(0.0, self._budget_s - elapsed)), honor_stop=True)
                backoff = min(self._max_read_backoff_s, max(backoff * 1.25, self._poll_interval_s))
                continue
            outage_s = max(0.0, self._monotonic() - t_disc)
            self._inc_reconnect()
            self._log.info("ResilientCell reconnected after %.2fs (mode=%r)", outage_s, _state_mode(st))
            return st, outage_s

    def _states_confirm_still(self, st1: dict[str, Any], st2: dict[str, Any]) -> bool:
        """True iff two consecutive ``state()`` reads confirm arm is not moving and |dq|<2mrad & |dp|<1mm."""
        if not isinstance(st1, dict) or not isinstance(st2, dict):
            return False
        if st1.get("moving") is True or st2.get("moving") is True:
            return False
        q1 = _finite_vec(st1.get("position"), 1)
        q2 = _finite_vec(st2.get("position"), 1)
        if q1 is None or q2 is None or len(q1) != len(q2):
            return False
        max_dq = max(abs(a - b) for a, b in zip(q1, q2))
        if max_dq >= self._still_max_dq_rad:
            return False
        p1 = _finite_vec(st1.get("tcp_pose"), 3)
        p2 = _finite_vec(st2.get("tcp_pose"), 3)
        if p1 is None or p2 is None:
            return False
        max_dp = max(abs(a - b) for a, b in zip(p1[:3], p2[:3]))
        return max_dp < self._still_max_dp_m

    def _wait_until_still_and_ready(self, name: str, first_state: dict[str, Any], t0: float) -> dict[str, Any]:
        """Confirm ``mode == 'ready'`` AND arm stillness across 2 consecutive ``state()`` reads."""
        t_still_start = self._monotonic()
        st1 = first_state
        while True:
            self._check_not_stopped(f"{name} stillness check")
            mode1 = _state_mode(st1)
            if mode1 != "ready":
                raise RuntimeError(
                    f"{name}: arm mode is {mode1!r} (not 'ready') after reconnect; refusing to resume"
                )
            elapsed_still = self._monotonic() - t_still_start
            elapsed_total = self._monotonic() - t0
            rem = min(self._still_timeout_s - elapsed_still, self._budget_s - elapsed_total)
            if rem <= 0.0:
                raise RuntimeError(
                    f"{name}: arm still moving after {elapsed_still:.1f} s; refusing to resume"
                )
            self._sleep(min(self._still_settle_s, rem), honor_stop=True)
            rem_read = min(
                self._still_timeout_s - (self._monotonic() - t_still_start),
                self._budget_s - (self._monotonic() - t0),
            )
            if rem_read <= 0.0:
                raise RuntimeError(
                    f"{name}: arm still moving after {self._monotonic() - t_still_start:.1f} s; refusing to resume"
                )
            st2 = self._retry_read("state", self._cell.state, (), {}, budget_override_s=rem_read)
            mode2 = _state_mode(st2)
            if mode2 != "ready":
                raise RuntimeError(
                    f"{name}: arm mode changed to {mode2!r} (not 'ready') during stillness check; refusing to resume"
                )
            if self._states_confirm_still(st1, st2):
                elapsed_after = self._monotonic() - t_still_start
                if elapsed_after >= self._still_timeout_s or (self._monotonic() - t0) >= self._budget_s:
                    raise RuntimeError(
                        f"{name}: stillness check exceeded timeout ({elapsed_after:.1f} s); refusing to resume"
                    )
                return st2
            st1 = st2

    @staticmethod
    def _materialize_move_call(
        name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any], list[float] | None]:
        """Materialize any one-shot iterator/generator targets in args/kwargs and extract finite target vector."""
        new_args = list(args)
        new_kwargs = dict(kwargs)
        raw: Any = None
        if name == "move_j":
            if len(new_args) >= 1:
                new_args[0] = _materialize_iterable_arg(new_args[0])
                raw = new_args[0]
            elif "joints" in new_kwargs:
                new_kwargs["joints"] = _materialize_iterable_arg(new_kwargs["joints"])
                raw = new_kwargs["joints"]
        elif name == "move_l":
            if len(new_args) >= 1:
                new_args[0] = _materialize_iterable_arg(new_args[0])
                raw = new_args[0]
            elif "pose" in new_kwargs:
                new_kwargs["pose"] = _materialize_iterable_arg(new_kwargs["pose"])
                raw = new_kwargs["pose"]
        elif name == "move_c":
            if len(new_args) >= 1:
                new_args[0] = _materialize_iterable_arg(new_args[0])
            elif "via" in new_kwargs:
                new_kwargs["via"] = _materialize_iterable_arg(new_kwargs["via"])
            if len(new_args) >= 2:
                new_args[1] = _materialize_iterable_arg(new_args[1])
                raw = new_args[1]
            elif "pose" in new_kwargs:
                new_kwargs["pose"] = _materialize_iterable_arg(new_kwargs["pose"])
                raw = new_kwargs["pose"]
        target = _finite_vec(raw, 1) if raw is not None else None
        return tuple(new_args), new_kwargs, target

    @staticmethod
    def _target_reached(name: str, target: Sequence[float] | None, st: dict[str, Any]) -> bool:
        if target is None:
            return False
        if name == "move_j":
            q = _finite_vec(st.get("position"), len(target))
            if q is None or len(q) != len(target):
                return False
            return max(abs(a - b) for a, b in zip(q, target)) < math.radians(0.5)
        if len(target) < 7:
            return False
        p = _finite_vec(st.get("tcp_pose"), 7)
        if p is None:
            return False
        dpos = math.dist(p[:3], target[:3])
        if dpos >= 0.002:
            return False
        n1 = math.sqrt(sum(v * v for v in p[3:7]))
        n2 = math.sqrt(sum(v * v for v in target[3:7]))
        if n1 < 1e-9 or n2 < 1e-9:
            return False
        dot = abs(sum((a / n1) * (b / n2) for a, b in zip(p[3:7], target[3:7])))
        ang = 2.0 * math.acos(min(1.0, dot))
        return ang < math.radians(1.0)

    # ----- arm motions

    def _ensure_stop_before_abort(self, stop_method: str, stop_answered: bool) -> None:
        if stop_answered or self._max_stop_retries <= 0:
            return
        fn = getattr(self._cell, stop_method, None)
        if callable(fn):
            try:
                self._retry_stop(stop_method, fn, (), {})
            except Exception:
                pass

    def _resilient_move(
        self,
        name: str,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        allow_unanswered_resume: bool,
    ) -> Any:
        args, kwargs, extracted_target = self._materialize_move_call(name, args, kwargs)
        target = extracted_target if allow_unanswered_resume else None
        t0 = self._monotonic()
        attempt_retries = 0
        while True:
            self._check_not_stopped(name)
            t_call_start = self._monotonic()
            call_id = self._enter_inflight(name)
            try:
                try:
                    return fn(*args, **kwargs)
                finally:
                    self._exit_inflight(call_id)
            except Exception as exc:
                t_err = self._monotonic()
                self._record_error(name, exc)
                if not is_transient_error(exc):
                    raise

                if is_unsent_error(exc):
                    self._check_not_stopped(name)
                    if attempt_retries >= self._max_move_retries or (self._monotonic() - t0) >= self._budget_s:
                        raise
                    # Include connect_timeout_s elapsed during fn() inside total outage duration
                    st, _ = self._wait_for_reconnect(f"{name} unsent: {exc}", t0, t_disconnect=t_call_start)
                    mode = _state_mode(st)
                    if mode != "ready":
                        raise RuntimeError(
                            f"{name}: arm mode is {mode!r} (not 'ready') after reconnect; refusing to retry unsent move"
                        ) from exc
                    effective_outage_s = max(0.0, self._monotonic() - t_call_start)
                    if self._check_outage_resume_allowed(effective_outage_s, name, exc):
                        self._check_not_stopped(name)
                        st_post = self._retry_read("state", self._cell.state, (), {})
                        post_mode = _state_mode(st_post)
                        if post_mode != "ready":
                            raise RuntimeError(
                                f"{name}: arm mode is {post_mode!r} after confirmation; refusing to retry"
                            ) from exc
                    self._check_not_stopped(name)
                    attempt_retries += 1
                    self._inc_retry("move")
                    self._log.warning(
                        "ResilientCell retrying unsent %s (%d/%d) after %.2fs outage",
                        name, attempt_retries, self._max_move_retries, effective_outage_s,
                    )
                    continue

                # Unanswered move: request may have been executed! Stop first!
                stop_answered = self._best_effort_stop("stop")
                if self._is_stopped():
                    self._ensure_stop_before_abort("stop", stop_answered)
                    raise StopRequested(f"stop requested: aborted {name} recovery") from exc
                if not allow_unanswered_resume:
                    self._ensure_stop_before_abort("stop", stop_answered)
                    kind_label = (
                        "non-absolute/relative motion"
                        if name in self.NON_ABSOLUTE_MOVE_METHODS or name not in self.MOVE_METHODS
                        else "motion"
                    )
                    raise RuntimeError(
                        f"{name}: unanswered transport drop on {kind_label} ({exc}); "
                        f"refusing to auto-resume (recompute from fresh state())"
                    ) from exc
                if attempt_retries >= self._max_move_retries or (self._monotonic() - t0) >= self._budget_s:
                    self._ensure_stop_before_abort("stop", stop_answered)
                    raise

                st, _ = self._wait_for_reconnect(f"{name} unanswered: {exc}", t0, t_disconnect=t_err)
                if not stop_answered or (isinstance(st, dict) and st.get("moving") is True):
                    # Ensure arm receives stop once reachable so it decelerates cleanly along the path
                    if callable(getattr(self._cell, "stop", None)):
                        try:
                            self._retry_stop("stop", self._cell.stop, (), {})
                        except Exception as stop_exc:
                            if not is_real_cell_error(stop_exc):
                                raise
                        rem_b = max(0.0, self._budget_s - (self._monotonic() - t0))
                        st = self._retry_read("state", self._cell.state, (), {}, budget_override_s=rem_b)

                st = self._wait_until_still_and_ready(name, st, t0)
                if self._target_reached(name, target, st):
                    self._log.info("ResilientCell %s already reached target before drop; returning", name)
                    return "reached (answer lost)"

                # Guard against BOTH (a) long move_timeout_s NoAnswer silence AND (b) 2nd drop during stop/stillness
                effective_outage_s = max(
                    0.0,
                    self._monotonic() - t_err,
                    t_err - t_call_start,
                )
                if self._check_outage_resume_allowed(effective_outage_s, name, exc):
                    self._check_not_stopped(name)
                    st_post = self._retry_read("state", self._cell.state, (), {})
                    post_mode = _state_mode(st_post)
                    if post_mode != "ready" or (isinstance(st_post, dict) and st_post.get("moving") is True):
                        raise RuntimeError(
                            f"{name}: arm not ready/still after confirmation (mode={post_mode!r}); refusing"
                        ) from exc
                self._check_not_stopped(name)
                attempt_retries += 1
                self._inc_retry("move")
                self._log.warning(
                    "ResilientCell resuming unanswered %s (%d/%d) after %.2fs outage & stillness+ready check",
                    name, attempt_retries, self._max_move_retries, effective_outage_s,
                )

    # ----- gripper motions (idempotent absolute width / open / close)

    @staticmethod
    def _extract_gripper_target_width(args: tuple[Any, ...], kwargs: dict[str, Any]) -> float | None:
        raw = args[0] if len(args) >= 1 else kwargs.get("width")
        if raw is None:
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        return val if math.isfinite(val) else None

    def _gripper_already_at_target(self, target_width_m: float | None) -> dict[str, Any] | None:
        if target_width_m is None or not callable(getattr(self._cell, "gripper_state", None)):
            return None
        gs = self._retry_read("gripper_state", self._cell.gripper_state, (), {})
        if not isinstance(gs, dict) or gs.get("busy") is True:
            return None
        raw_w = gs.get("width")
        if raw_w is None:
            return None
        try:
            w = float(raw_w)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(w):
            return None
        if abs(w - target_width_m) < GRIPPER_AT_TARGET_TOL_M:
            return {
                "width": w,
                "holding": bool(gs.get("holding", gs.get("grip_detected", False))),
                "reached_goal": True,
                "already_at_target": True,
            }
        return None

    def _resilient_gripper_move(
        self, name: str, fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        target_w = self._extract_gripper_target_width(args, kwargs) if name == "gripper_move" else None
        t0 = self._monotonic()
        attempt_retries = 0
        while True:
            self._check_not_stopped(name)
            t_call_start = self._monotonic()
            call_id = self._enter_inflight(name)
            try:
                try:
                    return fn(*args, **kwargs)
                finally:
                    self._exit_inflight(call_id)
            except Exception as exc:
                t_err = self._monotonic()
                self._record_error(name, exc)
                if not is_transient_error(exc):
                    raise
                unanswered = is_unanswered_error(exc)
                stop_answered = self._best_effort_stop("gripper_stop") if unanswered else True
                if self._is_stopped():
                    if unanswered:
                        self._ensure_stop_before_abort("gripper_stop", stop_answered)
                    raise StopRequested(f"stop requested: aborted {name} recovery") from exc
                if unanswered and not self._allow_unanswered_move_resume:
                    self._ensure_stop_before_abort("gripper_stop", stop_answered)
                    raise RuntimeError(
                        f"{name}: unanswered transport drop ({exc}); "
                        f"refusing to auto-resume gripper motion (re-verify gripper_state())"
                    ) from exc
                if attempt_retries >= self._max_move_retries or (self._monotonic() - t0) >= self._budget_s:
                    if unanswered:
                        self._ensure_stop_before_abort("gripper_stop", stop_answered)
                    raise
                t_disc = t_err if unanswered else t_call_start
                st, _ = self._wait_for_reconnect(f"{name}: {exc}", t0, t_disconnect=t_disc)
                if unanswered and not stop_answered and callable(getattr(self._cell, "gripper_stop", None)):
                    try:
                        self._retry_stop("gripper_stop", self._cell.gripper_stop, (), {})
                    except Exception as stop_exc:
                        if not is_real_cell_error(stop_exc):
                            raise
                    # Refresh arm state after gripper_stop so protective_stop/fault is never missed!
                    rem_b = max(0.0, self._budget_s - (self._monotonic() - t0))
                    st = self._retry_read("state", self._cell.state, (), {}, budget_override_s=rem_b)
                mode = _state_mode(st)
                if mode != "ready":
                    raise RuntimeError(
                        f"{name}: arm mode is {mode!r} (not 'ready') after reconnect; refusing to retry gripper command"
                    ) from exc
                if unanswered and name == "gripper_move":
                    done_reply = self._gripper_already_at_target(target_w)
                    if done_reply is not None:
                        self._log.info(
                            "ResilientCell gripper_move already at target %.4f m; skipping re-send",
                            float(done_reply["width"]),
                        )
                        return done_reply
                effective_outage_s = (
                    max(0.0, self._monotonic() - t_err, t_err - t_call_start)
                    if unanswered
                    else max(0.0, self._monotonic() - t_call_start)
                )
                if self._check_outage_resume_allowed(effective_outage_s, name, exc):
                    self._check_not_stopped(name)
                    st_post = self._retry_read("state", self._cell.state, (), {})
                    post_mode = _state_mode(st_post)
                    if post_mode != "ready":
                        raise RuntimeError(
                            f"{name}: arm mode is {post_mode!r} after confirmation; refusing"
                        ) from exc
                self._check_not_stopped(name)
                attempt_retries += 1
                self._inc_retry("move")
                self._log.warning(
                    "ResilientCell retrying %s (%d/%d) after %.2fs outage",
                    name, attempt_retries, self._max_move_retries, effective_outage_s,
                )


def wrap_resilient_cell(
    cell: Any,
    *,
    stop_event: Any = None,
    stop_latch_path: str | Path | None = None,
    use_monitor_stop_latch: bool | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    move_timeout_s: float = DEFAULT_MOVE_TIMEOUT_S,
    stop_timeout_s: float = DEFAULT_STOP_TIMEOUT_S,
    connect_timeout_s: float | None = None,
    budget_s: float = DEFAULT_BUDGET_S,
    max_move_retries: int = DEFAULT_MAX_MOVE_RETRIES,
    max_stop_retries: int = DEFAULT_MAX_STOP_RETRIES,
    allow_unanswered_move_resume: bool = DEFAULT_ALLOW_UNANSWERED_MOVE_RESUME,
    max_auto_resume_outage_s: float = DEFAULT_MAX_AUTO_RESUME_OUTAGE_S,
    confirm_resume_fn: Callable[[float, str], bool] | None = None,
    **kwargs: Any,
) -> ResilientCell:
    """Wrap ``cell`` in a ``ResilientCell`` with strict ``15 s`` / ``60 s`` / ``5 s`` timeouts.

    If ``cell`` is already a ``ResilientCell``, unwraps the inner cell so retries never double-stack while
    preserving ``stop_event``, ``stop_latch_path`` / ``use_monitor_stop_latch``, and any active STOP latch
    unless explicitly overridden.
    """
    existing = cell if isinstance(cell, ResilientCell) else None
    inner = existing.cell if existing is not None else cell
    if existing is not None:
        eff_stop_event = stop_event if stop_event is not None else existing._stop_event
        if stop_latch_path is not None:
            eff_latch_path: str | Path | None = stop_latch_path
            eff_use_monitor = (
                existing._use_monitor_stop_latch
                if use_monitor_stop_latch is None
                else bool(use_monitor_stop_latch)
            )
        elif use_monitor_stop_latch is not None:
            eff_use_monitor = bool(use_monitor_stop_latch)
            eff_latch_path = existing._stop_latch_path if eff_use_monitor else None
        else:
            eff_latch_path = existing._stop_latch_path
            eff_use_monitor = existing._use_monitor_stop_latch
    else:
        eff_stop_event = stop_event
        eff_latch_path = stop_latch_path
        eff_use_monitor = (
            DEFAULT_USE_MONITOR_STOP_LATCH if use_monitor_stop_latch is None else bool(use_monitor_stop_latch)
        )

    wrapped = ResilientCell(
        inner,
        timeout_s=timeout_s,
        move_timeout_s=move_timeout_s,
        stop_timeout_s=stop_timeout_s,
        connect_timeout_s=connect_timeout_s,
        budget_s=budget_s,
        max_move_retries=max_move_retries,
        max_stop_retries=max_stop_retries,
        allow_unanswered_move_resume=allow_unanswered_move_resume,
        max_auto_resume_outage_s=max_auto_resume_outage_s,
        confirm_resume_fn=confirm_resume_fn,
        stop_event=eff_stop_event,
        stop_latch_path=eff_latch_path,
        use_monitor_stop_latch=eff_use_monitor,
        **kwargs,
    )
    if existing is not None:
        with existing._lock:
            prev_latched = existing._stop_latched
            prev_wrapper_latched = existing._wrapper_stop_latched
            prev_file_latched = existing._file_stop_latched
            prev_start_time = existing._start_time
        with wrapped._lock:
            if "wall_time_fn" not in kwargs:
                wrapped._start_time = min(wrapped._start_time, prev_start_time)
            if prev_latched:
                wrapped._stop_latched = True
                wrapped._wrapper_stop_latched = prev_wrapper_latched
                wrapped._file_stop_latched = prev_file_latched
    return wrapped


__all__ = [
    "DEFAULT_ALLOW_UNANSWERED_MOVE_RESUME",
    "DEFAULT_BUDGET_S",
    "DEFAULT_INFLIGHT_POLL_INTERVAL_S",
    "DEFAULT_INFLIGHT_STOP_INTERVAL_S",
    "DEFAULT_MAX_AUTO_RESUME_OUTAGE_S",
    "DEFAULT_MAX_MOVE_RETRIES",
    "DEFAULT_MAX_STOP_RETRIES",
    "DEFAULT_MONITOR_STOP_LATCH_REL",
    "DEFAULT_MOVE_TIMEOUT_S",
    "DEFAULT_STOP_BUDGET_S",
    "DEFAULT_STOP_TIMEOUT_S",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_USE_MONITOR_STOP_LATCH",
    "GRIPPER_AT_TARGET_TOL_M",
    "STILL_MAX_DP_M",
    "STILL_MAX_DQ_RAD",
    "STOP_LATCH_ENV_VAR",
    "ResilientCell",
    "is_real_cell_error",
    "is_transient_error",
    "is_unanswered_error",
    "is_unsent_error",
    "wrap_resilient_cell",
]
