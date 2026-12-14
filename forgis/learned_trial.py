"""Helpers for scripts/try_learned_stage1.py: a target-conditioned GR00T model, the cell monitor's STOP latch, and the
first chunk's predicted TCP path. Kept out of forgis/orchestrator.py on purpose: all of this wraps LiveCellPolicyRunner's cell
and its policy_fn (the runner itself only gained PR #75's bin-wall fence).

Target conditioning (GR00T model B, gpu-f:5559; config tgt/ur12e_target_config.py): every request carries
state.target, float32 shape (1, 1, 2), the TCP (x, y) in the base frame (m) where the policy should end its hover.
B was trained with state.target = where each demo's TCP ended, so at run time we send

    state.target = (block x, y) - offset

offset is the model's constant bias (where it ends minus what it was fed). B's in Isaac sim (black cam1):
B_SIM_OFFSET_XY = (0.0331, -0.0078) m (27/30 within 30 mm, median 15 mm; with (0.0018, -0.0047): median 28 mm). It
has NOT been measured on the real cell: the default is 0 and it is the first thing to calibrate live. After a run fed
X, Y that settles with the TCP at E: new offset = old offset + (E - (X, Y)).

--black-cam1: video.front is an all-zero 640x480 RGB frame (the sim demos' cam1 is black; B on real frames with a
black cam1 answers the target with sim's strength, probe slope 0.27 vs 0.10 with the real cam1).

STOP latch: forgis/monitor/controls.stop() writes time.time() (repr, line 1) to $FORGIS_STOP_LATCH, else
~/.forgis/stop_latch, before it sends every STOP. A latch written at or after the run's start means "someone pressed
STOP during this run": no more motion. Older ones are ignored. An unreadable first line falls back to the file's mtime
(a write in progress reads empty: it still trips); any other read error trips (fails closed).
"""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

B_SIM_OFFSET_XY = (0.0331, -0.0078)  # model B, Isaac sim, black cam1: end TCP - fed target, m (NOT measured live)
BLACK_CAM1_SHAPE = (480, 640, 3)  # the dataset's video.front size (cam1 cropped and scaled back to 640x480)


def parse_xy(text: str) -> tuple[float, float]:
    """'0.23,0.60' (or '0.23 0.60') -> (0.23, 0.60); finite, two numbers."""
    parts = [p for p in str(text).replace(",", " ").split() if p]
    if len(parts) != 2:
        raise ValueError(f"expected X,Y (two numbers), got {text!r}")
    x, y = float(parts[0]), float(parts[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"not finite: {text!r}")
    return x, y


# --------------------------------------------------------------------------------------------- target conditioning
class TargetFeed:
    """Wraps a policy_fn(obs, prompt): adds obs["target"] (forgis.groot_client sends it as state.target, float32
    (1, 1, 2)) = target_xy - offset_xy, and with black_cam1 replaces cam1 by an all-zero 640x480 frame. With neither, it
    passes obs through untouched."""

    def __init__(self, inner: Callable[[dict, str], Any], target_xy: Sequence[float] | None = None,
                 offset_xy: Sequence[float] = (0.0, 0.0), black_cam1: bool = False) -> None:
        self.inner = inner
        self.offset = np.asarray(offset_xy, dtype=np.float64).reshape(2)
        self.asked = None if target_xy is None else np.asarray(target_xy, dtype=np.float64).reshape(2)
        self.sent = None if self.asked is None else (self.asked - self.offset).astype(np.float32)
        self.black_cam1 = bool(black_cam1)

    @property
    def active(self) -> bool:
        return self.sent is not None or self.black_cam1

    def __call__(self, obs: dict, prompt: str) -> Any:
        if not self.active:
            return self.inner(obs, prompt)
        obs = dict(obs)
        if self.sent is not None:
            obs["target"] = self.sent.copy()
        if self.black_cam1:
            obs["images"] = {**obs.get("images", {}), "cam1": np.zeros(BLACK_CAM1_SHAPE, dtype=np.uint8)}
        return self.inner(obs, prompt)


def target_outside_bin(xy: Sequence[float], margin_m: float = 0.0) -> str | None:
    """Why (x, y) can't be a block in the source bin (config/floor.json source_bin, inner floor bounds), else None."""
    from forgis.fallback_pick import FloorConfig

    sb = FloorConfig.load().source_bin
    if sb is None:
        return None
    x, y = float(xy[0]), float(xy[1])
    if sb.x_min - margin_m <= x <= sb.x_max + margin_m and sb.y_min - margin_m <= y <= sb.y_max + margin_m:
        return None
    return (f"target ({x:.3f}, {y:.3f}) m is outside the source bin (x {sb.x_min:.3f}..{sb.x_max:.3f}, "
            f"y {sb.y_min:.3f}..{sb.y_max:.3f})")


class ReadOnlyCell:
    """Only reads (state, gripper_state, image, capabilities) reach the cell; anything else is refused."""

    READS = frozenset({"state", "gripper_state", "image", "capabilities"})

    def __init__(self, cell: Any) -> None:
        self._cell = cell

    def __getattr__(self, name: str) -> Any:
        if name not in self.READS:
            raise RuntimeError(f"read-only cell: {name} refused")
        return getattr(self._cell, name)


def detect_target_xy(cell: Any, colour: str, cam_cells: dict[str, Any] | None = None,
                     stop_event: threading.Event | None = None, fallback: Any = None) -> dict[str, Any]:
    """The asked-colour block the scripted stage 1 would pick, seen from where the arm stands now (no motion).

    The scripted survey's own steps (forgis.fallback_pick.FallbackPolicyRunner.run_stage1 on main): cam2 once the arm
    is still (capture_settled_cam2), detect_blocks, project with the fisheye calibration onto the floor plane, keep hits
    in the workspace with bin-wall clearance, rank_candidates with the asked colour needed; the first of that colour.
    The cell is wrapped read-only. The scripted survey looks from source_above; this one looks from where the arm is.
    """
    from forgis.fallback_pick import FallbackPolicyRunner, detect_blocks, rank_candidates

    if fallback is None:
        fallback = FallbackPolicyRunner(
            cell=ReadOnlyCell(cell), estop_cell=ReadOnlyCell(cell),
            cam_cells={k: ReadOnlyCell(v) for k, v in (cam_cells or {}).items()},
        )
    err = fallback._require_live_calibration()
    if err:
        raise RuntimeError(f"--target-from-detector: {err}")
    bgr, _raw, st = fallback.capture_settled_cam2(stop_event or threading.Event())
    if bgr is None:
        raise RuntimeError("--target-from-detector: no decodable cam2 image")
    h, w = bgr.shape[:2]
    in_bin: list[tuple[Any, np.ndarray]] = []
    for cand in detect_blocks(bgr, calib=fallback.calib, empty_bin_bgr=fallback.empty_bin_bgr):
        proj = fallback.calib.pixel_to_plane_base(cand.u, cand.v, w, h, st["tcp_pose"], floor=fallback.floor,
                                                  z_offset_m=fallback.h_c_m)
        if proj is None or not fallback.workspace.contains(proj):
            continue
        grasp_z = fallback.safe_grasp_z_m(float(proj[0]), float(proj[1]))
        ok, _ = fallback.check_bin_wall_clearance(float(proj[0]), float(proj[1]), grasp_z, quat=st["tcp_pose"][3:7])
        if ok:
            in_bin.append((cand, np.asarray(proj, dtype=np.float64)))
    ranked = rank_candidates([c for c, _ in in_bin], needed_colors=(colour,), image_size=(w, h))
    chosen = next((d for d in ranked if d.color == colour), None)
    if chosen is None:
        seen = sorted({c.color for c, _ in in_bin})
        raise RuntimeError(f"--target-from-detector: no {colour} block in the source bin from here "
                           f"(cam2 sees {', '.join(seen) or 'no blocks'} there)")
    hit = next(p for c, p in in_bin if c.u == chosen.u and c.v == chosen.v and c.color == chosen.color)
    return {
        "xy": (round(float(hit[0]), 4), round(float(hit[1]), 4)),
        "z": round(float(hit[2]), 4),
        "colour": chosen.color,
        "pixel": (round(chosen.u, 1), round(chosen.v, 1)),
        "image_size": (w, h),
        "survey_tcp": [round(float(v), 4) for v in st["tcp_pose"][:3]],
        "blocks_in_bin": [(c.color, round(float(p[0]), 4), round(float(p[1]), 4)) for c, p in in_bin],
    }


# ------------------------------------------------------------------------------------------------------ STOP latch
def default_latch_path() -> Path:
    env = os.environ.get("FORGIS_STOP_LATCH")
    return Path(env) if env else Path.home() / ".forgis" / "stop_latch"


class StopLatchTripped(RuntimeError):
    pass


class StopLatch:
    """The cell monitor's STOP latch, compared with this run's start (time.time(), the monitor's clock)."""

    def __init__(self, path: Path | str | None = None, run_start: float | None = None) -> None:
        self.path = Path(path) if path is not None else default_latch_path()
        self.run_start = time.time() if run_start is None else float(run_start)

    def stamp(self) -> float | None:
        """When the latch was written (line 1, else the file's mtime); None if there is none. OSError: unreadable."""
        try:
            text = self.path.read_text()
        except FileNotFoundError:
            return None
        try:
            t = float(text.splitlines()[0].strip())
            if math.isfinite(t):
                return t
        except (IndexError, ValueError):
            pass
        return self.path.stat().st_mtime  # empty / half-written / not a number: when it was touched

    def tripped(self) -> str | None:
        try:
            t = self.stamp()
        except OSError as exc:
            return f"STOP latch {self.path} unreadable ({exc}): failing closed"
        if t is None or t < self.run_start:
            return None
        return (f"STOP latch {self.path} written {time.strftime('%H:%M:%S', time.localtime(t))} "
                f"({t - self.run_start:.1f} s after this run started)")


class LatchGuardedCell:
    """Cell proxy: checks the STOP latch before every call (so before each observation's state(), each chunk's
    servo_start() and servo(), and go_home's moves) except the stops, which always go through. On a trip it calls
    on_trip(reason) once and raises StopLatchTripped: LiveCellPolicyRunner's loop catches that like any cell error and
    E-STOPs (servo_stop, stop, gripper_stop on the E-STOP connection), sending nothing more."""

    PASS = frozenset({"servo_stop", "stop", "gripper_stop"})

    def __init__(self, cell: Any, latch: StopLatch, on_trip: Callable[[str], None] | None = None) -> None:
        self._cell = cell
        self._latch = latch
        self._on_trip = on_trip
        self._lock = threading.Lock()
        self.trip_reason: str | None = None

    def check(self) -> None:
        why = self.trip_reason or self._latch.tripped()
        if why is None:
            return
        with self._lock:
            first = self.trip_reason is None
            self.trip_reason = why
        if first and self._on_trip is not None:
            self._on_trip(why)
        raise StopLatchTripped(why)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._cell, name)
        if name in self.PASS or not callable(attr):
            return attr

        def guarded(*args: Any, **kwargs: Any) -> Any:
            self.check()
            return attr(*args, **kwargs)

        return guarded


class LatchWatcher:
    """Polls the latch every poll_s in a daemon thread (covers a STOP pressed while a chunk runs, between the proxy's
    checks): on a trip, guard.check()'s on_trip runs once (the trial sets its stop event and E-STOPs)."""

    def __init__(self, guard: LatchGuardedCell, poll_s: float = 0.05) -> None:
        self.guard = guard
        self.poll_s = float(poll_s)
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, name="stop-latch-watch", daemon=True)

    def _run(self) -> None:
        while not self._done.wait(self.poll_s):
            try:
                self.guard.check()
            except StopLatchTripped:
                return

    def __enter__(self) -> "LatchWatcher":
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._done.set()
        self._thread.join(1.0)


# ------------------------------------------------------------------------------------------- predicted TCP path
def chunk_tcp_path(targets: Any, steps: int | None = None) -> np.ndarray:
    """(N, 3) TCP xyz (forgis.fk, the cell's TCP) of a chunk's joint targets, the first `steps` of them."""
    from forgis.fk import fk

    arr = np.asarray(targets, dtype=np.float64)
    if steps is not None:
        arr = arr[: int(steps)]
    return np.array([fk(q)[:3, 3] for q in arr])


def describe_chunk(q_now: Any, targets: Any, steps: int | None = None, target_xy: Sequence[float] | None = None,
                   every: int = 4) -> str:
    """One chunk's predicted TCP path as text: now, every `every`-th step, the end; xy distance to target_xy."""
    from forgis.fk import fk

    p0 = fk(np.asarray(q_now, dtype=np.float64))[:3, 3]
    path = chunk_tcp_path(targets, steps)
    idx = sorted({*range(every - 1, len(path), every), len(path) - 1})
    fmt = lambda p: f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"  # noqa: E731
    text = f"TCP {fmt(p0)} -> " + " -> ".join(f"[{i + 1}] {fmt(path[i])}" for i in idx)
    text += f"; chunk moves {1000 * np.linalg.norm(path[-1] - p0):.1f} mm"
    if target_xy is not None:
        t = np.asarray(target_xy, dtype=np.float64)
        d0, d1 = np.linalg.norm(p0[:2] - t), np.linalg.norm(path[-1][:2] - t)
        text += f", xy to target {1000 * d0:.0f} -> {1000 * d1:.0f} mm"
    return text


__all__ = [
    "B_SIM_OFFSET_XY", "BLACK_CAM1_SHAPE", "LatchGuardedCell", "LatchWatcher", "ReadOnlyCell", "StopLatch",
    "StopLatchTripped", "TargetFeed", "chunk_tcp_path", "default_latch_path", "describe_chunk", "detect_target_xy",
    "parse_xy", "target_outside_bin",
]
