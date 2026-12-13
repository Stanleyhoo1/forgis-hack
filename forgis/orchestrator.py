"""Two-stage autonomous kitting orchestrator for Challenge 3 (UR12e_2, PLAN.md §2.2 & §6 & §7.1).

Supports per-stage execution mode (stage1='learned'|'scripted', stage2='learned'|'scripted'):
  - Learned stage failures (or stage-1 timeout ~9 s) automatically call servo_stop(), count a recovery,
    and fall back to the scripted runner for that stage.
  - Every GR00T servo batch is pre-checked by forgis/fk.py (when present or injected); violations drop the
    batch and call emergency_stop().
  - Implements PLAN.md §5.3 gate flows (KIT, REJECT, SKIP, FLIP on scarce closed blocks, SECOND_LOOK on uncertain
    scarce blocks) and §6 recovery (protective stop >=5.5s recover/lift/home, gripper fault safe transit before
    re-activation, missed-grasp retry, 2 consecutive empty surveys).
  - Data-engine recording mode (record_episodes=True) calls record_start(task=json) per cycle and writes
    <episode_id>.skills.jsonl matching PR #1's converter ({skill, stage, start, end, prompt} in cell stamp seconds).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from forgis import tool as _tool
from forgis.inspector import Inspector, MockInspector
from forgis.kit_state import (
    STAGE1_PROMPT,
    BlockInspectionState,
    InspectionVerdict,
    KitStateManager,
    RouteAction,
    RouteDecision,
    check_grasp_width,
    stage1_prompt,
)

# Gripper normalization matching episode.json / read_episode.py on UR12e_2 (POS 255 -> 0.0 m, open -> 0.140 m).
DEFAULT_EPISODE_OPEN_M = 0.140
DEFAULT_EPISODE_CLOSED_M = 0.0
DEFAULT_DEMO_DURATION_S = 600.0  # 10-minute live demo clock
VALID_STAGE_MODES = ("learned", "scripted")
VALID_FLIP_MODES = ("rim", "tilt")
DEFAULT_FLIP_MODE = "rim"
VALID_RIM_WALLS = ("near", "east", "west")
DEFAULT_RIM_WALL = "near"
# Offline simulated telemetry default home pose (matches config/poses.json "home").
DEFAULT_HOME_JOINTS_DEG = (-134.89, -110.01, 105.48, -85.73, -89.86, -44.93)
DEFAULT_HOME_TCP_POSE = (0.2175, 0.4631, 0.4448, -1.0, -0.0004, -0.0033, 0.0002)
CORRUPT_FLOOR_FALLBACK_Z_M = 0.35
# Recoverable per-block Stage-2 outcomes where the arm is healthy and safe to lift & re-survey on the next cycle.
# Fatal kinds (gripper_preopen_failed, cam2_verify_failed, block_stuck_on_tip, jaws_occupied_at_start,
# dropped_in_transit, gripper_fault, estopped, uncalibrated, not_ready, wrist3_cable_wrap, fk_violation,
# fk_missing, unconfigured, timeout, no_target, unhandled "") still halt in Stage.ERROR.
RECOVERABLE_STAGE2_ERRORS: frozenset[str] = frozenset(
    {
        "missed_grasp",
        "dropped_on_lift",
        "descent_contact",
        "wall_clearance",
        "tilted_hover",
        "hover_target_mismatch",
        "inspected_target_unpickable",
        "cam2_unavailable",
    }
)


class Stage(str, Enum):
    IDLE = "idle"
    HOMING = "homing"
    STAGE1_APPROACH = "stage1_approach"
    INSPECTING = "inspecting"
    STAGE2_PLACE = "stage2_place"
    FLIPPING = "flipping"
    VERIFYING = "verifying"
    RECOVERING = "recovering"
    COMPLETE = "complete"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass
class StageResult:
    ok: bool
    reason: str = ""
    min_gripper_width_m: float | None = None
    last_gripper_width_m: float | None = None
    steps: int = 0
    elapsed_s: float = 0.0
    error_kind: str = ""  # "", "timeout", "protective_stop", "gripper_fault", "empty_survey", "fk_violation", "stopped"
    verified_by_camera: bool = False


@dataclass
class RobotTelemetry:
    connected: bool = False
    mode: str = "dry-run"
    joints_deg: list[float] = field(default_factory=lambda: list(DEFAULT_HOME_JOINTS_DEG))
    tcp_pose: list[float] = field(default_factory=lambda: list(DEFAULT_HOME_TCP_POSE))
    gripper_width_mm: float | None = 138.4
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "mode": self.mode,
            "joints_deg": [round(v, 2) for v in self.joints_deg],
            "tcp_pose": [round(v, 4) for v in self.tcp_pose],
            "gripper_width_mm": None if self.gripper_width_mm is None else round(self.gripper_width_mm, 1),
            "updated_at": self.updated_at,
        }


class PolicyRunner(Protocol):
    def telemetry(self) -> RobotTelemetry: ...
    def capture_frame(self, camera: str, flip_180: bool = False) -> bytes | None: ...
    def go_home(self) -> str: ...
    def run_stage1(self, prompt: str, stop_event: threading.Event) -> StageResult: ...
    def hold_and_inspect(
        self, stop_event: threading.Event, inspect_fn: Callable[[bytes], InspectionVerdict]
    ) -> tuple[InspectionVerdict, bytes | None]: ...
    def run_stage2(self, prompt: str, decision: RouteDecision, stop_event: threading.Event) -> StageResult: ...
    def emergency_stop(self) -> str: ...


def _flip_jpeg_180(jpeg_bytes: bytes) -> bytes:
    """Rotate a JPEG 180 degrees (cam1 is mounted upside down on UR12e_2)."""
    try:
        import cv2
    except ImportError:
        return jpeg_bytes
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return jpeg_bytes
    rot = cv2.rotate(bgr, cv2.ROTATE_180)
    ok, enc = cv2.imencode(".jpg", rot, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return enc.tobytes() if ok else jpeg_bytes


def _render_dry_run_frame(camera: str, subtitle: str, color_hint: str | None = None) -> bytes:
    try:
        import cv2
    except ImportError:
        return b""
    w, h = 640, 480
    img = np.full((h, w, 3), (24, 28, 36), dtype=np.uint8)
    for x in range(0, w, 40):
        cv2.line(img, (x, 0), (x, h), (35, 42, 54), 1)
    for y in range(0, h, 40):
        cv2.line(img, (0, y), (w, y), (35, 42, 54), 1)

    if camera == "cam2":
        palette = {"blue": (210, 110, 35), "black": (42, 44, 48), "beige": (150, 195, 220)}
        bgr = palette.get(color_hint or "", (90, 105, 125))
        cv2.rectangle(img, (215, 165), (425, 315), bgr, -1)
        cv2.rectangle(img, (215, 165), (425, 315), (220, 225, 235), 2)
        cv2.circle(img, (275, 240), 16, (185, 190, 200), -1)
        cv2.circle(img, (365, 240), 16, (185, 190, 200), -1)
        cv2.rectangle(img, (150, 110), (490, 370), (60, 200, 140), 2)
        title = "DRY-RUN cam2 (WRIST / INSPECTION)"
    else:
        cv2.rectangle(img, (50, 150), (300, 380), (95, 100, 108), 2)
        cv2.putText(img, "SOURCE BIN", (95, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (185, 190, 200), 1)
        cv2.rectangle(img, (350, 150), (590, 255), (65, 185, 115), 2)
        cv2.putText(img, "KIT BIN (GREEN)", (385, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (115, 230, 155), 1)
        cv2.rectangle(img, (350, 275), (590, 380), (75, 110, 235), 2)
        cv2.putText(img, "REJECT BIN (BLUE)", (378, 405), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (130, 165, 255), 1)
        title = "DRY-RUN cam1 (FIXED OVERVIEW, UPRIGHT)"

    cv2.putText(img, title, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 240, 248), 2)
    cv2.putText(img, subtitle[:68], (18, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (145, 205, 255), 1)
    cv2.putText(img, time.strftime("%H:%M:%S"), (525, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 170, 185), 1)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return enc.tobytes() if ok else b""


class DryRunPolicyRunner:
    """Offline simulated runner for testing per-stage fallback, recovery, recording, E-stop, and Operator UI."""

    def __init__(
        self,
        step_delay_s: float = 0.35,
        miss_grasp_indices: set[int] | None = None,
        fail_stage1_indices: set[int] | None = None,
        fail_stage2_indices: set[int] | None = None,
    ) -> None:
        self.step_delay_s = float(step_delay_s)
        self.miss_grasp_indices = set(miss_grasp_indices or ())
        self.fail_stage1_indices = set(fail_stage1_indices or ())
        self.fail_stage2_indices = set(fail_stage2_indices or ())
        self._s1_count = 0
        self._pick_count = 0
        self._subtitle = "idle at home"
        self._color_hint: str | None = None
        self._telemetry = RobotTelemetry(connected=False, mode="dry-run")
        self.stage2_calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def _sleep_interruptible(self, seconds: float, stop_event: threading.Event) -> bool:
        end = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < end:
            if stop_event.is_set():
                return False
            time.sleep(min(0.05, max(0.0, end - time.monotonic())))
        return not stop_event.is_set()

    def telemetry(self) -> RobotTelemetry:
        with self._lock:
            self._telemetry.updated_at = time.time()
            return RobotTelemetry(**self._telemetry.__dict__)

    def capture_frame(self, camera: str, flip_180: bool = False) -> bytes | None:
        with self._lock:
            sub, hint = self._subtitle, self._color_hint
        return _render_dry_run_frame(camera, sub, hint)

    def go_home(self) -> str:
        with self._lock:
            self._telemetry.joints_deg = list(DEFAULT_HOME_JOINTS_DEG)
            self._telemetry.tcp_pose = list(DEFAULT_HOME_TCP_POSE)
            self._telemetry.gripper_width_mm = 138.4
            self._telemetry.mode = "dry-run (home)"
            self._subtitle = "at home pose"
        return "dry-run: moved to home"

    def run_stage1(self, prompt: str, stop_event: threading.Event, **_: Any) -> StageResult:
        t0 = time.monotonic()
        idx = self._s1_count
        self._s1_count += 1
        with self._lock:
            self._subtitle = f"stage 1: {prompt}"
            self._telemetry.mode = "dry-run (stage 1)"
            self._telemetry.gripper_width_mm = 138.4
        if not self._sleep_interruptible(self.step_delay_s, stop_event):
            return StageResult(ok=False, reason="stopped during stage 1", error_kind="stopped",
                               elapsed_s=time.monotonic() - t0)
        if idx in self.fail_stage1_indices:
            return StageResult(ok=False, reason="simulated learned stage 1 timeout", error_kind="timeout",
                               elapsed_s=time.monotonic() - t0)
        with self._lock:
            self._telemetry.joints_deg = [-84.2, -72.5, 108.0, -125.5, -90.0, 4.0]
            self._telemetry.tcp_pose = [-0.18, 0.62, 0.19, 0.0, 0.0, 0.0, 1.0]
        return StageResult(ok=True, reason="reached inspection pause", steps=15, elapsed_s=time.monotonic() - t0)

    def hold_and_inspect(
        self, stop_event: threading.Event, inspect_fn: Callable[[bytes], InspectionVerdict]
    ) -> tuple[InspectionVerdict, bytes | None]:
        with self._lock:
            self._telemetry.mode = "dry-run (hold & inspect)"
        frame = self.capture_frame("cam2") or b""
        verdict = inspect_fn(frame)
        with self._lock:
            self._color_hint = verdict.normalized_color()
            self._subtitle = f"verdict: {verdict.color} {verdict.face} intact={verdict.intact} ({verdict.confidence:.2f})"
        frame = self.capture_frame("cam2") or frame
        return verdict, frame

    def run_stage2(
        self,
        prompt: str,
        decision: RouteDecision,
        stop_event: threading.Event,
        *,
        expected_color: str | None = None,
        from_staging: bool = False,
    ) -> StageResult:
        t0 = time.monotonic()
        idx = self._pick_count
        self._pick_count += 1
        where = " (from staging)" if from_staging else ""
        with self._lock:
            self.stage2_calls.append(
                {
                    "decision": decision,
                    "from_staging": bool(from_staging),
                    "expected_color": expected_color,
                    "prompt": prompt,
                }
            )
            self._subtitle = f"stage 2 ({decision.value}{where}): {prompt}"
            self._telemetry.mode = f"dry-run (stage 2 -> {decision.value}{where})"
        if not self._sleep_interruptible(self.step_delay_s, stop_event):
            return StageResult(ok=False, reason="stopped during stage 2", error_kind="stopped",
                               elapsed_s=time.monotonic() - t0)
        if idx in self.fail_stage2_indices:
            return StageResult(ok=False, reason="simulated learned stage 2 failure", error_kind="timeout",
                               elapsed_s=time.monotonic() - t0)
        missed = idx in self.miss_grasp_indices
        held_width_m = 0.0148 if missed else 0.0205
        with self._lock:
            self._telemetry.gripper_width_mm = held_width_m * 1000.0
        if not self._sleep_interruptible(self.step_delay_s * 0.5, stop_event):
            return StageResult(ok=False, reason="stopped during place", error_kind="stopped",
                               elapsed_s=time.monotonic() - t0)
        with self._lock:
            self._telemetry.gripper_width_mm = 138.4
        return StageResult(
            ok=True,
            reason=f"simulated {decision.value}{where} complete",
            min_gripper_width_m=held_width_m,
            last_gripper_width_m=0.1384,
            steps=24,
            elapsed_s=time.monotonic() - t0,
        )

    def emergency_stop(self) -> str:
        with self._lock:
            self._telemetry.mode = "dry-run (E-STOP)"
            self._subtitle = "E-STOPPED"
        return "dry-run: emergency stop"


def _as_recorded(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Center-crop to match aspect ratio and shrink with INTER_AREA, matching example_scripts/policy_loop.py."""
    import cv2

    h, w = image.shape[:2]
    if w * height > h * width:
        keep = round(h * width / height)
        image = image[:, (w - keep) // 2 : (w - keep) // 2 + keep]
    else:
        keep = round(w * height / width)
        image = image[(h - keep) // 2 : (h - keep) // 2 + keep]
    if (image.shape[1], image.shape[0]) != (width, height):
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return image


class _GripperWorker:
    """Asynchronous gripper command thread (matches example_scripts/policy_loop.py)."""

    def __init__(self, cell: Any, force: float, step_m: float = 0.001) -> None:
        self._cell = cell
        self._force = float(force)
        self._step_m = float(step_m)
        self._wanted: float | None = None
        self._sent: float | None = None
        self._wake = threading.Event()
        self._closing = False
        self.error: str | None = None
        self._thread = threading.Thread(target=self._work, name="gripper-worker", daemon=True)
        self._thread.start()

    def ask(self, width_m: float | None) -> None:
        if width_m is not None:
            self._wanted = float(width_m)
            self._wake.set()

    def _work(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            if self._closing:
                return
            wanted = self._wanted
            if wanted is None or (self._sent is not None and abs(wanted - self._sent) <= self._step_m):
                continue
            self._sent = wanted
            try:
                self._cell.gripper_move(wanted, self._force)
            except Exception as exc:
                self.error = str(exc)

    def close(self) -> None:
        self._closing = True
        self._wake.set()
        self._thread.join(timeout=1.0)


def ur12e_nominal_tcp_xyz(q_rad: Sequence[float], tcp_z_m: float = _tool.TCP_FROM_TOOL0_M) -> np.ndarray:
    """Nominal UR10e/UR12e forward kinematics (+0.240 m TCP along tool z, verified against UR12e_2 live poses).
    tcp_z_m=forgis.tool.FINGERTIP_FROM_TOOL0_M (0.272) gives the pink fingertips' ends instead."""
    a = (0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0)
    d = (0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655)
    alpha = (math.pi / 2.0, 0.0, 0.0, math.pi / 2.0, -math.pi / 2.0, 0.0)
    T = np.eye(4, dtype=np.float64)
    for ai, di, ali, th in zip(a, d, alpha, q_rad):
        ct, st = math.cos(th), math.sin(th)
        ca, sa = math.cos(ali), math.sin(ali)
        T = T @ np.array(
            [
                [ct, -st * ca, st * sa, ai * ct],
                [st, ct * ca, -ct * sa, ai * st],
                [0.0, sa, ca, di],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    return (T @ np.array([0.0, 0.0, tcp_z_m, 1.0], dtype=np.float64))[:3]


def _builtin_fk_checker(
    min_z_m: float = 0.030,
    max_z_m: float = 0.78,
    x_bounds: tuple[float, float] = (-0.80, 0.30),
    y_bounds: tuple[float, float] = (0.20, 1.05),
) -> Callable[[list[list[float]]], tuple[bool, str]]:
    """Fallback height & XY safety fence when forgis/fk.py is not yet present: the pink fingertips' ends (0.272 m from
    the flange, 32 mm past the TCP) at least min_z_m up, the TCP at most max_z_m up and inside the XY bounds."""

    def _check(positions: list[list[float]]) -> tuple[bool, str]:
        for idx, q in enumerate(positions):
            xyz = ur12e_nominal_tcp_xyz(q)
            tips = ur12e_nominal_tcp_xyz(q, tcp_z_m=_tool.FINGERTIP_FROM_TOOL0_M)
            if tips[2] < min_z_m:
                return False, f"step {idx}: fingertips z={tips[2]:.3f} m below {min_z_m:.3f}"
            if xyz[2] > max_z_m:
                return False, f"step {idx}: TCP z={xyz[2]:.3f} m above {max_z_m:.3f}"
            if not (x_bounds[0] <= xyz[0] <= x_bounds[1] and y_bounds[0] <= xyz[1] <= y_bounds[1]):
                return False, f"step {idx}: TCP xy=({xyz[0]:.3f}, {xyz[1]:.3f}) outside safe fence"
        return True, "ok"

    return _check


def transit_tcp_z_from_floor_json(
    min_z_m: float = 0.25,
    path: Path | None = None,
    *,
    corrupt_fallback_z_m: float | None = None,
    raise_on_corrupt: bool = False,
) -> float:
    """TCP z for lifting / moving sideways from config/floor.json (heights of the surfaces): the pink fingertips (32 mm
    under the TCP) 0.25 m over the table and 0.12 m over the source bin's rim (forgis.tool.transit_tcp_z_m), never
    under min_z_m.

    If the file exists on disk but is corrupt/unparseable JSON (or has non-numeric/non-finite heights), emits a
    RuntimeWarning instead of failing silently: raises ValueError when raise_on_corrupt=True, returns
    max(min_z_m, corrupt_fallback_z_m) when corrupt_fallback_z_m is set (used by LiveCellPolicyRunner so live lifts
    never silently fall back to a low 0.25 m), or returns float(min_z_m) otherwise."""
    p = Path(path) if path is not None else _tool.FLOOR_JSON
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"expected JSON object, got {type(data).__name__}")
            if data.get("table_z_m") is not None:
                tz = float(data["table_z_m"])
                if not math.isfinite(tz):
                    raise ValueError("table_z_m is not finite")
            sb = data.get("source_bin")
            if sb is not None and not isinstance(sb, dict):
                raise ValueError(f"source_bin must be a JSON object, got {type(sb).__name__}")
            if isinstance(sb, dict) and sb.get("wall_top_z_m") is not None:
                wt = float(sb["wall_top_z_m"])
                if not math.isfinite(wt):
                    raise ValueError("source_bin.wall_top_z_m is not finite")
        except (OSError, ValueError, TypeError) as exc:
            warnings.warn(
                f"corrupt/unreadable floor config {p}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            if raise_on_corrupt:
                raise ValueError(f"corrupt floor config {p}: {exc}") from exc
            if corrupt_fallback_z_m is not None:
                return max(float(min_z_m), float(corrupt_fallback_z_m))
            return float(min_z_m)
    return _tool.transit_tcp_z_from_floor_json(float(min_z_m), p)


def _load_forgis_fk_checker() -> Callable[..., tuple[bool, str]] | None:
    """Load forgis/fk.py check_batch() (owned by yubo's agent per PLAN.md §2.2); returns None if unavailable."""
    try:
        import forgis.fk as fk_mod  # type: ignore[import-not-found]
    except ImportError:
        return None
    for name in ("check_batch", "check_targets", "validate_batch"):
        fn = getattr(fk_mod, name, None)
        if callable(fn):
            def _wrapped(
                positions: list[list[float]],
                *,
                current: Any = None,
                times: list[float] | None = None,
                _fn: Any = fn,
            ) -> tuple[bool, str]:
                try:
                    res = _fn(positions, current=current, times=times)
                except TypeError:
                    res = _fn(positions)
                if isinstance(res, tuple):
                    return bool(res[0]), str(res[1])
                return bool(res), "" if res else "forgis.fk batch violation"
            return _wrapped
    return None


class _StopGuardedCell:
    """Thin Cell proxy that runs `stop_check()` immediately before EVERY RPC (capabilities, state, move_l, move_j, ...)."""

    def __init__(self, cell: Any, stop_check: Callable[[], None]) -> None:
        self._cell = cell
        self._stop_check = stop_check

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._cell, name)
        if not callable(attr):
            return attr

        def _guarded(*args: Any, **kwargs: Any) -> Any:
            self._stop_check()
            return attr(*args, **kwargs)

        return _guarded


def check_servo_speed_fence(
    positions: list[list[float]],
    current_q: np.ndarray,
    times: list[float],
    max_speed_rad_s: float = 0.5,
    max_first_jump_rad: float = 0.1,
    obs_latency_s: float = 0.0,
    q_send: np.ndarray | None = None,
) -> tuple[bool, str]:
    """Enforce UR12e_2 servo safety caps: <= max_first_jump_rad jump and <= max_speed_rad_s speed.

    For step 0: compares against live `q_send` when provided (if the arm moved during inference, checks true speed
    from `q_send` over `times[0]`; otherwise credits `obs_latency_s` on `dt0` so normal motion with ~150 ms inference
    latency does not false-trigger E-STOP). Subsequent steps (idx >= 1) strictly check `|q[i] - q[i-1]| / (t[i] - t[i-1])`.
    """
    if not positions or not times:
        return True, "empty"
    q_obs = np.asarray(current_q, dtype=np.float64)
    q_live = np.asarray(q_send, dtype=np.float64) if q_send is not None else q_obs
    latency = max(0.0, min(1.0, float(obs_latency_s)))

    first_q = np.asarray(positions[0], dtype=np.float64)
    first_jump = float(np.max(np.abs(first_q - q_live)))
    jump_cap = max_first_jump_rad if q_send is not None else (max_first_jump_rad + max_speed_rad_s * min(latency, 0.5))
    if first_jump > jump_cap + 1e-6:
        return False, f"first servo target jumps {first_jump:.3f} rad (> {jump_cap:.3f} rad cap)"

    # If q_send moved away from q_obs, arm is already in motion -> measure exact speed from q_send over times[0].
    # Otherwise (stationary arm or no q_send), credit inference latency on step 0.
    arm_moved_during_infer = q_send is not None and float(np.max(np.abs(q_live - q_obs))) > 1e-4
    dt0 = max(1e-3, float(times[0]) + (0.0 if arm_moved_during_infer else latency))
    speed0 = first_jump / dt0
    if speed0 > max_speed_rad_s + 1e-6:
        return False, f"servo step 0 speed {speed0:.3f} rad/s (> {max_speed_rad_s:.3f} rad/s cap)"

    prev, prev_t = first_q, float(times[0])
    for idx in range(1, min(len(positions), len(times))):
        arr = np.asarray(positions[idx], dtype=np.float64)
        t = float(times[idx])
        dt = max(1e-3, t - prev_t)
        speed = float(np.max(np.abs(arr - prev))) / dt
        if speed > max_speed_rad_s + 1e-6:
            return False, f"servo step {idx} speed {speed:.3f} rad/s (> {max_speed_rad_s:.3f} rad/s cap)"
        prev, prev_t = arr, t
    return True, "ok"


HOVER_TCP_Z_M = (0.08, 0.16)  # run 2's 13 stage-1 demos hold their final hover at TCP z 0.089-0.146 m (FK)
HOVER_MAX_TILT_DEG = 10.0  # fallback_pick's MAX_WALL_TILT_DEG: a more tilted hover makes the grasp's descent refuse
STAGE1_HANDOVERS = ("pause", "hover")


def hover_target_centred(bgr: np.ndarray, prompt: str, max_center_frac: float = 0.15) -> tuple[bool, str]:
    """(done, why): cam2 shows a block of the prompt's colour (any colour for a colour-agnostic prompt) centred."""
    import re

    from forgis.defect import CROP_FRAC, find_block
    from forgis.kit_state import VALID_COLORS

    # find_block's area limits are for the inspector's CROP_FRAC centre crop, not the full frame
    h, w = bgr.shape[:2]
    ch, cw = round(h * CROP_FRAC), round(w * CROP_FRAC)
    crop = bgr[(h - ch) // 2 : (h - ch) // 2 + ch, (w - cw) // 2 : (w - cw) // 2 + cw]
    block = find_block(crop, max_center_dist_frac=max_center_frac / CROP_FRAC)
    if block is None:
        return False, "no block centred in cam2"
    m = re.search(r"the (\w+) terminal block", prompt.lower())
    want = m.group(1) if m and m.group(1) in VALID_COLORS else None
    if want and block.color != want:
        return False, f"{block.color} block centred in cam2, want {want}"
    return True, f"{block.color} block centred in cam2"


class LiveCellPolicyRunner:
    """Connects the orchestrator to UR12e_2 via forgis.cell and a pluggable GR00T policy callable.

    Includes PLAN.md §2.2 & §6 safety invariants:
      - Dedicated lock-free estop_cell so emergency_stop() NEVER waits on a blocking move/RPC.
      - Pre-checks EVERY servo batch for joint speed (<=0.5 rad/s), jump (<=0.1 rad), and TCP height/XY via
        forgis/fk.py (or built-in UR12e DH FK fallback); violation drops batch & E-stops.
      - Calls cell.servo_stop() in finally on every stage exit.
      - Supports parallel cam1/cam2 Cell handles and serves cached UI frames while servoing.
    """

    UI_FRAME_MIN_INTERVAL_S = 1.0  # at most one UI image() per camera per second, however many tabs poll

    def __init__(
        self,
        cell: Any,
        policy_fn: Callable[[dict[str, Any], str], tuple[Any, float | None]] | None = None,
        estop_cell: Any | None = None,
        cam_cells: dict[str, Any] | None = None,
        fk_checker: Callable[[list[list[float]]], tuple[bool, str]] | None = None,
        require_forgis_fk: bool = True,
        max_servo_speed_rad_s: float = 0.5,
        max_servo_jump_rad: float = 0.1,
        step_s: float = 1.0 / 15.0,
        every_s: float = 0.5,
        stage1_timeout_s: float = 9.5,
        stage2_timeout_s: float = 18.0,
        still_rad_s: float = 0.025,
        still_hold_s: float = 0.6,
        gripper_open_m: float = DEFAULT_EPISODE_OPEN_M,
        gripper_closed_m: float = DEFAULT_EPISODE_CLOSED_M,
        gripper_force_n: float = 18.0,
        policy_image_size: tuple[int, int] = (640, 480),
        camera_views: dict[str, Any] | None = None,
        floor_path: Path | str | None = None,
        stage1_handover: str = "pause",
        hover_tcp_z_m: tuple[float, float] = HOVER_TCP_Z_M,
        hover_max_tilt_deg: float = HOVER_MAX_TILT_DEG,
        hover_max_misses: int = 2,
        stage1_min_tcp_z_m: float = 0.0,
        hover_check: Callable[[np.ndarray, str], tuple[bool, str]] | None = None,
        stop_and_go: bool = False,
        stop_and_go_steps: int = 16,
        stop_and_go_settle_s: float = 0.3,
        stop_and_go_wall_s: float | None = None,
        stop_and_go_still_tol_rad: float = 0.002,
        frame_source: Any | None = None,
    ) -> None:
        if stage1_handover not in STAGE1_HANDOVERS:
            raise ValueError(f"stage1_handover must be one of {STAGE1_HANDOVERS}")
        # "pause": stage 1 ends at the first still_hold_s pause. "hover": a pause ends it only at hover height with
        # the named block centred in cam2; run 2's demos pause mid-approach (9/13 would stop 16-59 % of the way).
        self.stage1_handover = stage1_handover
        self.hover_tcp_z_m = (float(hover_tcp_z_m[0]), float(hover_tcp_z_m[1]))
        self.hover_max_tilt_deg = float(hover_max_tilt_deg)
        # settled hovers at hover height without the named block under cam2 before handing to scripted stage 1
        # (0: wait for the timeout). Live, run 2 settles over remembered spots, not the named block.
        self.hover_max_misses = int(hover_max_misses)
        # learned stage 1 never sends a chunk whose FK takes the TCP under this z (0: off); it hands to scripted
        # instead. A policy that keeps descending past the hover meets this before the tips' floor fence E-stops.
        self.stage1_min_tcp_z_m = float(stage1_min_tcp_z_m)
        self.hover_check = hover_check or hover_target_centred
        self.cell = cell
        self.estop_cell = estop_cell if estop_cell is not None else cell
        self.policy_fn = policy_fn
        self.cam_cells: dict[str, Any] = dict(cam_cells or {})
        self._cam_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cam-fetch") if self.cam_cells else None
        # Fail CLOSED when require_forgis_fk=True and neither forgis.fk nor an explicit fk_checker is loaded!
        self.require_forgis_fk = bool(require_forgis_fk)
        self.fk_checker = fk_checker if fk_checker is not None else _load_forgis_fk_checker()
        self._builtin_fk = _builtin_fk_checker()
        self._estop_latched = threading.Event()
        self._soft_stopped = threading.Event()
        self._stop_latch_since = time.time()  # a cell-monitor STOP latch from now on (or since the last Reset) trips
        self.max_servo_speed_rad_s = float(max_servo_speed_rad_s)
        self.max_servo_jump_rad = float(max_servo_jump_rad)
        self.step_s = float(step_s)
        self.every_s = float(every_s)
        self.stage1_timeout_s = float(stage1_timeout_s)
        self.stage2_timeout_s = float(stage2_timeout_s)
        self.still_rad_s = float(still_rad_s)
        self.still_hold_s = float(still_hold_s)
        self.gripper_open_m = float(gripper_open_m)
        self.gripper_closed_m = float(gripper_closed_m)
        self.gripper_force_n = float(gripper_force_n)
        self.policy_image_size = policy_image_size
        # Stop-and-go (for a slow camera link: each image() is 2-10 s over the venue Wi-Fi, so a chunk is stale long
        # before it could be sent): the arm stands still while both cameras are read and the policy runs, then one
        # chunk's first stop_and_go_steps targets run in their own servo session, timed from when the batch is sent
        # (the arm hasn't moved since the observation, so that is when the chunk starts); the loop waits the chunk
        # out plus stop_and_go_settle_s, ends the servo and observes again. A stage's timeout then counts the
        # seconds of policy motion executed; stop_and_go_wall_s (default 8 x the timeout) caps the wall clock.
        self.stop_and_go = bool(stop_and_go)
        self.stop_and_go_steps = max(1, int(stop_and_go_steps))
        self.stop_and_go_settle_s = max(0.0, float(stop_and_go_settle_s))
        self.stop_and_go_wall_s = None if stop_and_go_wall_s is None else float(stop_and_go_wall_s)
        self.stop_and_go_still_tol_rad = float(stop_and_go_still_tol_rad)
        # Where the policy's camera frames come from: a forgis.frame_client.FrameServerCams (both cameras' newest JPEGs
        # from scripts/jetson_frame_server.py in one ~0.2 s request) or, without one, cell.image() per camera.
        self.frame_source = frame_source
        self._frame_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="frame-fetch") if frame_source else None
        # The crop the training data was made with (config/cameras.json, forgis/camera_view.py), applied to the
        # upright, as-recorded frame exactly as scripts/mcap_to_lerobot.py does: train and serve see the same pixels.
        if camera_views is None:
            from forgis.camera_view import load_views

            camera_views = load_views()
        self.camera_views: dict[str, Any] = dict(camera_views)
        self.floor_path: Path | None = Path(floor_path) if floor_path is not None else None
        self._caps: dict[str, Any] | None = None
        self._last_telemetry = RobotTelemetry(connected=True, mode="connecting")
        self._cell_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cached_frames: dict[str, bytes] = {}
        self._cached_at: dict[str, float] = {}  # monotonic time of each camera's last UI fetch
        self._fetching: set[str] = set()  # cameras with a UI fetch in flight
        self._servoing = False

    def _caps_cached(self) -> dict[str, Any]:
        if self._caps is None:
            with self._cell_lock:
                self._caps = self.cell.capabilities()
        return self._caps

    def _width_from_action(self, gripper_0_to_1: float) -> float:
        g = max(0.0, min(1.0, float(gripper_0_to_1)))
        return self.gripper_open_m - g * (self.gripper_open_m - self.gripper_closed_m)

    def _action_from_width(self, width_m: float | None) -> float:
        if width_m is None:
            return 0.0
        span = self.gripper_open_m - self.gripper_closed_m
        if span <= 0:
            return 0.0
        return max(0.0, min(1.0, (self.gripper_open_m - width_m) / span))

    def telemetry(self) -> RobotTelemetry:
        if self._servoing:
            with self._cache_lock:
                return RobotTelemetry(**self._last_telemetry.__dict__)
        try:
            with self._cell_lock:
                st = self.cell.state()
                gs = self.cell.gripper_state()
            width_m = gs.get("width") if isinstance(gs, dict) else None
            t = RobotTelemetry(
                connected=True,
                mode=str(st.get("mode", "unknown")),
                joints_deg=[math.degrees(v) for v in st.get("position", [])],
                tcp_pose=[float(v) for v in st.get("tcp_pose", [])],
                gripper_width_mm=None if width_m is None else float(width_m) * 1000.0,
                updated_at=time.time(),
            )
            with self._cache_lock:
                self._last_telemetry = t
            return t
        except Exception as exc:
            with self._cache_lock:
                self._last_telemetry.connected = False
                self._last_telemetry.mode = f"disconnected ({type(exc).__name__})"
                return RobotTelemetry(**self._last_telemetry.__dict__)

    def capture_frame(self, camera: str, flip_180: bool = False, force_fresh: bool = False) -> bytes | None:
        if self._servoing and not force_fresh:
            with self._cache_lock:
                cached = self._cached_frames.get(camera)
            if cached:
                return _flip_jpeg_180(cached) if flip_180 else cached
            return None
        # Every open UI tab (console, presenter, ...) polls each camera about once a second, and each image() is a
        # full-size frame over Wi-Fi from the Jetson. Share one fetch per camera per UI_FRAME_MIN_INTERVAL_S across
        # all requests, and never stack fetches, so the UI's load on the cell doesn't grow with the number of tabs.
        now = time.monotonic()
        with self._cache_lock:
            cached = self._cached_frames.get(camera)
            fresh = cached is not None and now - self._cached_at.get(camera, 0.0) < self.UI_FRAME_MIN_INTERVAL_S
            if not force_fresh and (fresh or camera in self._fetching):
                return (_flip_jpeg_180(cached) if flip_180 else cached) if cached else None
            self._fetching.add(camera)
        try:
            cam_cell = self.cam_cells.get(camera, self.cell)
            if cam_cell is self.cell:
                with self._cell_lock:
                    data = cam_cell.image(camera)
            else:
                data = cam_cell.image(camera)
            if data:
                with self._cache_lock:
                    self._cached_frames[camera] = data
                    self._cached_at[camera] = time.monotonic()
            return _flip_jpeg_180(data) if (flip_180 and data) else data
        except Exception:
            return None
        finally:
            with self._cache_lock:
                self._fetching.discard(camera)

    def _check_not_stopped(self, stop_event: threading.Event | None = None) -> None:
        if self._estop_latched.is_set():
            raise RuntimeError("E-STOP latched; reset required")
        if self._soft_stopped.is_set() or (stop_event is not None and stop_event.is_set()):
            raise RuntimeError("stopped by operator")

    def clear_soft_stop(self) -> None:
        self._soft_stopped.clear()

    def go_home(self, stop_event: threading.Event | None = None) -> str:
        from forgis.cell import go_home as safe_go_home

        self._check_not_stopped(stop_event)
        guarded = _StopGuardedCell(self.cell, lambda: self._check_not_stopped(stop_event))
        target_z = transit_tcp_z_from_floor_json(
            0.25,
            path=self.floor_path,
            corrupt_fallback_z_m=CORRUPT_FLOOR_FALLBACK_Z_M,
        )
        # Lift cleanly above the bin rim via move_l_with_ik_fallback + FK fence BEFORE safe_go_home so UR's
        # deprecated move_l safety-limit refusal can never strand the tips under the rim or abort go_home!
        self.lift_straight_up(target_z, stop_event=stop_event, raise_on_error=True)
        self._check_not_stopped(stop_event)
        # Never hold _cell_lock across blocking move_j; both _StopGuardedCell AND go_home(..., should_stop=...)
        # abort immediately if E-STOP or Soft Stop lands during capabilities()/state() or before move_j!
        stop_pred = lambda: (
            self._estop_latched.is_set()
            or self._soft_stopped.is_set()
            or (stop_event is not None and stop_event.is_set())
        )
        try:
            res = safe_go_home(guarded, safe_z_m=target_z, lift=False, verbose=False, should_stop=stop_pred)
        except TypeError:
            res = safe_go_home(guarded, safe_z_m=target_z, verbose=False)
        return f"moved to home ({[round(v, 1) for v in res.get('final_deg') or []]} deg)"

    def _policy_image(self, camera: str, recorded: np.ndarray) -> np.ndarray:
        """An upright, as-recorded frame as the policy was trained on it: cropped to the camera's view, if it has one."""
        view = self.camera_views.get(camera)
        if view is None:
            return recorded
        from forgis.camera_view import apply_view

        return apply_view(recorded, view)

    def _observe_for_policy(self, at_rest: bool = False) -> tuple[dict[str, Any], float | None, str]:
        import cv2

        at = time.monotonic()
        if self.frame_source is not None:
            if self.stop_and_go or at_rest:
                # The state first, then both cameras in one request for frames that reached the Jetson after the
                # request did: they show the arm where it stands still, and the loop refuses the chunk if the arm
                # moved after this state was read.
                with self._cell_lock:
                    st = self.cell.state()
                    gs = self.cell.gripper_state()
                raw1, raw2 = self.frame_source.image_pair(fresh=True)
            else:
                # Both cameras' newest frames (~0.1 s) fetched while the state and gripper are read (~0.15 + 0.2 s).
                assert self._frame_pool is not None
                pair = self._frame_pool.submit(self.frame_source.image_pair, False)
                with self._cell_lock:
                    st = self.cell.state()
                    gs = self.cell.gripper_state()
                raw1, raw2 = pair.result()
        elif self.stop_and_go and "cam1" in self.cam_cells and "cam2" in self.cam_cells:
            # The arm is still, so there's no hurry: one image at a time (in parallel they share the slow link and
            # both arrive later), on the camera handles so the control handle stays free. The state is read FIRST:
            # the loop compares it with the arm's position just before sending, so any motion while the images were
            # read (or the policy ran) refuses the chunk.
            with self._cell_lock:
                st = self.cell.state()
                gs = self.cell.gripper_state()
            raw1 = self.cam_cells["cam1"].image("cam1")
            raw2 = self.cam_cells["cam2"].image("cam2")
        elif self._cam_pool is not None and "cam1" in self.cam_cells and "cam2" in self.cam_cells:
            f1 = self._cam_pool.submit(self.cam_cells["cam1"].image, "cam1")
            f2 = self._cam_pool.submit(self.cam_cells["cam2"].image, "cam2")
            with self._cell_lock:
                st = self.cell.state()
                gs = self.cell.gripper_state()
            raw1, raw2 = f1.result(), f2.result()
        else:
            with self._cell_lock:
                st = self.cell.state()
                gs = self.cell.gripper_state()
                raw1 = self.cell.image("cam1")
                raw2 = self.cell.image("cam2")
        width_m = gs.get("width") if isinstance(gs, dict) else None
        mode = str(st.get("mode", "servo"))
        with self._cache_lock:
            if raw1:
                self._cached_frames["cam1"] = raw1
            if raw2:
                self._cached_frames["cam2"] = raw2
            self._last_telemetry = RobotTelemetry(
                connected=True,
                mode=mode,
                joints_deg=[math.degrees(v) for v in st.get("position", [])],
                tcp_pose=[float(v) for v in st.get("tcp_pose", [])],
                gripper_width_mm=None if width_m is None else float(width_m) * 1000.0,
                updated_at=time.time(),
            )
        w, h = self.policy_image_size
        imgs: dict[str, np.ndarray] = {}
        for cam, raw, do_flip in (("cam1", raw1, True), ("cam2", raw2, False)):
            bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                if do_flip:
                    bgr = cv2.rotate(bgr, cv2.ROTATE_180)
                imgs[cam] = self._policy_image(cam, _as_recorded(bgr, w, h))
        obs = {
            "at": at,
            "stamp": st.get("stamp"),
            "position": np.asarray(st["position"], dtype=np.float64),
            "gripper": self._action_from_width(width_m),
            "gripper_width": width_m,
            "gripper_width_m": width_m,
            "images": imgs,
        }
        return obs, width_m, mode

    def clear_estop_latch(self) -> None:
        self._estop_latched.clear()
        self._stop_latch_since = time.time()

    def _check_stop_latch(self) -> bool:
        """The cell monitor's STOP (forgis/monitor/controls.stop()) writes time.time() to FORGIS_STOP_LATCH (default
        ~/.forgis/stop_latch) before cell.stop(). One that lands while the arm stands still between chunks leaves the
        cell 'ready' with nothing to remember it by: a latch at or after this runner's start / last Reset E-STOPs."""
        path = Path(os.environ.get("FORGIS_STOP_LATCH") or Path.home() / ".forgis" / "stop_latch")
        try:
            try:
                t = float(path.read_text().strip())
                if not math.isfinite(t):
                    raise ValueError(t)
            except ValueError:  # not a finite time: the file's time instead
                t = path.stat().st_mtime
        except FileNotFoundError:
            return False
        except OSError:
            t = math.inf  # there but unreadable: fail closed
        if t >= self._stop_latch_since and not self._estop_latched.is_set():
            self.emergency_stop()
        return t >= self._stop_latch_since

    def lift_straight_up(
        self,
        min_z_m: float = 0.25,
        *,
        stop_event: threading.Event | None = None,
        raise_on_error: bool = False,
    ) -> str:
        """Lift TCP straight up to z >= max(min_z_m, the fingertips 0.25 over the table / 0.12 over the source bin's
        rim) (never moves sideways) using `move_l_with_ik_fallback` + `fk.check_batch`."""
        from forgis.cell import MoveRefused
        from forgis.ik_move import move_l_with_ik_fallback

        if (
            self._estop_latched.is_set()
            or self._soft_stopped.is_set()
            or (stop_event is not None and stop_event.is_set())
        ):
            if raise_on_error:
                self._check_not_stopped(stop_event)
            return "skipped lift: stopped / E-STOP latched"
        if self.cell is None:
            return "skipped lift: stopped / E-STOP latched"
        target_z = transit_tcp_z_from_floor_json(
            min_z_m,
            path=self.floor_path,
            corrupt_fallback_z_m=CORRUPT_FLOOR_FALLBACK_Z_M,
        )
        stop_pred = lambda: (
            self._estop_latched.is_set()
            or self._soft_stopped.is_set()
            or (stop_event is not None and stop_event.is_set())
        )
        try:
            # Unconditionally end any active servo stream before reading state / issuing move_l or IK move_j:
            # the real UR cell can report mode == "ready" even while servoing (Yubo 01:09 #162).
            self._safe_servo_stop()
            if stop_pred():
                if raise_on_error:
                    self._check_not_stopped(stop_event)
                return "skipped lift: stopped / E-STOP latched"
            st = self.cell.state()
            if stop_pred():
                if raise_on_error:
                    self._check_not_stopped(stop_event)
                return "skipped lift: stopped / E-STOP latched"
            if st.get("mode") != "ready":
                if raise_on_error:
                    raise MoveRefused(f"arm mode is {st.get('mode')!r}, not 'ready'")
                return f"skipped lift: arm mode is {st.get('mode')}"
            tcp = list(st["tcp_pose"])
            if tcp[2] >= target_z - 0.002:
                return f"already at safe z={tcp[2]:.3f} m"
            res = move_l_with_ik_fallback(
                self.cell,
                [tcp[0], tcp[1], target_z, *tcp[3:]],
                speed=0.05,
                acceleration=0.5,
                floor=self.floor_path,
                should_stop=stop_pred,
                monotonic_z_dir="up",
                ik_speed=0.15,
                dry_run=False,
                workspace_x_m=(-0.80, 0.70),
            )
            msgs = res.get("messages") or []
            return str(msgs[-1]) if msgs else f"lifted via {res.get('method', 'move_l')}"
        except Exception as exc:
            if raise_on_error:
                raise
            return f"lift error: {exc}"

    def _safe_servo_stop(self) -> None:
        for target in (self.estop_cell, self.cell):
            if target is None:
                continue
            fn = getattr(target, "servo_stop", None)
            if not callable(fn):
                continue
            try:
                fn()
                return
            except Exception as exc:
                msg = str(exc).lower()
                if any(tok in msg for tok in ("not servoing", "no servo", "already stopped", "not active")):
                    return
                # Try fallback cell handle if distinct; otherwise swallow safely so recovery lift still runs.
                if target is self.estop_cell and self.cell is not None and self.cell is not self.estop_cell:
                    continue
                return

    def _send_chunk_from_rest(self, times: list[float], positions: list[list[float]], q_send: np.ndarray,
                              stop_event: threading.Event) -> bool:
        """Stop-and-go: start this chunk's servo and send it. False if a stop came first (the servo is ended again).

        The cell ends a servo that gets no batch within 1 s of servo_start, and refuses the batch ('not servoing'); a
        Wi-Fi delay between the two does that. Nothing moved then, so: check the arm is still where the fences saw it,
        and try once more. Any other refusal, or a second one, raises (the caller E-STOPs).
        """

        def stopping() -> bool:
            return stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set()

        for attempt in (0, 1):
            self.cell.servo_start()
            # A stop whose servo_stop/stop reached the cell during servo_start's round trip found nothing to stop,
            # and the cell keeps no memory of it: re-check before sending the chunk.
            self._check_stop_latch()
            if stopping():
                self._safe_servo_stop()
                return False
            try:
                self.cell.servo(times, positions)
                return True
            except Exception as exc:
                text = str(exc).lower()
                if attempt or "not servoing" not in text or "no batch" not in text:
                    raise
            q_now = np.asarray(self.cell.state()["position"], dtype=np.float64)
            drift = float(np.nanmax(np.abs(q_now - q_send)))
            if not np.isfinite(drift) or drift > self.stop_and_go_still_tol_rad:
                raise RuntimeError(f"the cell refused the chunk and the arm is {drift:.4f} rad from where it was")
            self.last_resent_chunks = getattr(self, "last_resent_chunks", 0) + 1
        return False  # pragma: no cover

    def _run_servo_loop(
        self, prompt: str, stop_event: threading.Event, stop_on_pause: bool, timeout_s: float
    ) -> StageResult:
        if self._estop_latched.is_set():
            return StageResult(ok=False, reason="E-STOP latched; reset required", error_kind="estopped")
        if self.policy_fn is None:
            return StageResult(ok=False, reason="no GR00T policy_fn configured", error_kind="unconfigured")
        # Fail CLOSED if forgis.fk is required and missing (Item 5 of safety review).
        if self.require_forgis_fk and self.fk_checker is None:
            return StageResult(
                ok=False,
                reason="refused learned servo: forgis/fk.py check_batch() not loaded (fails closed)",
                error_kind="fk_missing",
            )
        caps = self._caps_cached()
        low = np.asarray(caps["joint_min"], dtype=np.float64)
        high = np.asarray(caps["joint_max"], dtype=np.float64)
        t0 = time.monotonic()
        policy_s = 0.0  # seconds of policy motion sent (the stage clock in stop-and-go)
        wall_s = self.stop_and_go_wall_s if self.stop_and_go_wall_s is not None else 8.0 * timeout_s

        def time_left() -> bool:
            if self.stop_and_go:
                return policy_s < timeout_s and (time.monotonic() - t0) < wall_s
            return (time.monotonic() - t0) < timeout_s

        still_since: float | None = None
        start_pos: np.ndarray | None = None
        min_width: float | None = None
        last_width: float | None = None
        grasped_seen = False
        reopened_after_grasp = False
        steps = 0
        gripper = _GripperWorker(self.cell, force=self.gripper_force_n)
        self._servoing = True
        keep_servo_alive = False
        servo_started = False
        try:
            self._check_not_stopped(stop_event)
            if hasattr(self.cell, "servo_start") and not self.stop_and_go:  # stop-and-go: one servo per chunk
                self.cell.servo_start()
                servo_started = True
            hover_misses = 0
            streaming_from_rest = False  # streaming restarts after a hover check: time the batch like stop-and-go
            stream_end_t, stream_last_q = 0.0, None  # streaming: when the chunk in flight runs out, and its last target
            while (
                not stop_event.is_set()
                and not self._estop_latched.is_set()
                and not self._soft_stopped.is_set()
                and time_left()
            ):
                if self._check_stop_latch():
                    break
                obs, width_m, mode = self._observe_for_policy()
                if "protective" in mode.lower():
                    return StageResult(ok=False, reason=f"arm in {mode}", error_kind="protective_stop",
                                       steps=steps, elapsed_s=time.monotonic() - t0)
                if width_m is not None:
                    last_width = width_m
                    min_width = width_m if min_width is None else min(min_width, width_m)
                    if width_m <= 0.065:
                        grasped_seen = True
                    elif grasped_seen and width_m >= 0.080:
                        reopened_after_grasp = True
                if start_pos is None:
                    start_pos = obs["position"].copy()
                if stop_on_pause and self.stage1_handover == "hover" and self._hover_gates(obs) is None:
                    # In the hover band, tool near vertical: check at rest now, not only after a pause (a policy that
                    # keeps descending never pauses). Stop-and-go stands still between chunks; streaming holds here
                    # with its servo alive (as hold_and_inspect does): a STOP from another program (stop() +
                    # servo_stop()) during the check then ends that servo, and the resume's servo() is refused and
                    # E-STOPs. Ending the servo ourselves left the cell nothing to stop, and it remembers no STOP.
                    if servo_started and not self.stop_and_go:
                        # Let the chunk in flight run out (its targets passed the fences), then hold at its last
                        # target: a hold at a pose read while moving would pull the arm back in one unchecked step.
                        while time.monotonic() < stream_end_t and not (
                            stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set()
                        ):
                            if self._check_stop_latch():
                                break
                            time.sleep(0.02)
                        if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                            break
                        if not time_left():
                            break  # the chunk ran past the deadline: the timeout's fallback, not a late handover
                        hold_q = stream_last_q if stream_last_q is not None else list(self.cell.state()["position"])
                        self.cell.servo([round((k + 1) * self.step_s, 4) for k in range(22)], [hold_q] * 22)
                        streaming_from_rest = True
                        settle_end = time.monotonic() + self.stop_and_go_settle_s
                        while time.monotonic() < settle_end and not (
                            stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set()
                        ):
                            time.sleep(0.02)
                        self._check_stop_latch()
                        if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                            break
                        obs, width_m, mode = self._observe_for_policy(at_rest=True)  # frames from after the hold
                        if "protective" in mode.lower():
                            return StageResult(ok=False, reason=f"arm in {mode}", error_kind="protective_stop",
                                               steps=steps, elapsed_s=time.monotonic() - t0)
                        if self._hover_gates(obs) is not None:
                            continue  # the chunk ran out of the band: no check, no miss; the policy resumes from rest
                    done, why = self._stage1_done(obs, prompt)
                    self._check_stop_latch()  # a STOP during the check: no handover to the scripted grasp
                    if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                        break
                    if done:
                        keep_servo_alive = servo_started
                        return StageResult(
                            ok=True,
                            reason=f"hover reached ({why})",
                            min_gripper_width_m=min_width,
                            last_gripper_width_m=last_width,
                            steps=steps,
                            elapsed_s=time.monotonic() - t0,
                        )
                    hover_misses += 1
                    if self.hover_max_misses and hover_misses >= self.hover_max_misses:
                        # a clean end at rest like the timeout's: the orchestrator lifts and runs scripted stage 1
                        return StageResult(
                            ok=False,
                            reason=f"checked at rest at hover height {hover_misses}x without the named block ({why})",
                            error_kind="timeout",
                            min_gripper_width_m=min_width,
                            last_gripper_width_m=last_width,
                            steps=steps,
                            elapsed_s=time.monotonic() - t0,
                        )

                targets, grip_act = self.policy_fn(obs, prompt)
                if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                    break
                targets_arr = np.asarray(targets, dtype=np.float64)
                # Validate policy output shape (T, 6), T >= 1, and finiteness before any servo command.
                if targets_arr.ndim != 2 or targets_arr.shape[0] < 1 or targets_arr.shape[1] != len(low):
                    self.emergency_stop()
                    return StageResult(
                        ok=False,
                        reason=f"invalid policy targets shape {targets_arr.shape} (expected (T, {len(low)}))",
                        error_kind="invalid_policy_output",
                        steps=steps,
                        elapsed_s=time.monotonic() - t0,
                    )
                if not np.all(np.isfinite(targets_arr)) or (grip_act is not None and not math.isfinite(float(grip_act))):
                    self.emergency_stop()
                    return StageResult(
                        ok=False,
                        reason="non-finite NaN/Inf in policy output",
                        error_kind="invalid_policy_output",
                        steps=steps,
                        elapsed_s=time.monotonic() - t0,
                    )
                elapsed = time.monotonic() - obs["at"]
                from_rest = self.stop_and_go or streaming_from_rest

                times, positions = [], []
                for idx, row in enumerate(targets_arr):
                    if self.stop_and_go:
                        # Timed from the batch reaching the cell: the arm has stood at obs["position"] since the
                        # observation, so the chunk starts now, whatever the cameras and inference took.
                        if idx >= self.stop_and_go_steps:
                            break
                        t_rel = (idx + 1) * self.step_s
                    else:
                        t_rel = (idx + 1) * self.step_s - (0.0 if from_rest else elapsed)
                    if (t_rel <= 0.02 and not from_rest) or t_rel > 2.95:
                        continue
                    clamped = np.clip(row, low, high)
                    times.append(round(t_rel, 4))
                    positions.append(clamped.tolist())

                if positions:
                    # Read fresh send-time arm position (and check mode + stop latch) right before speed/FK fences.
                    st_send = self.cell.state()
                    if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                        break
                    if "protective" in str(st_send.get("mode", "")).lower():
                        return StageResult(ok=False, reason=f"arm in {st_send.get('mode')}", error_kind="protective_stop",
                                           steps=steps, elapsed_s=time.monotonic() - t0)
                    q_send = np.asarray(st_send["position"], dtype=np.float64)
                    if self.stop_and_go:
                        # Nothing has been commanded since the observation: if the arm moved anyway, someone or
                        # something else is driving it, and the chunk no longer starts where the policy thought.
                        drift = float(np.max(np.abs(q_send - obs["position"])))
                        moving = st_send.get("moving")  # NaN when the robot gives nothing: only a real True counts
                        if drift > self.stop_and_go_still_tol_rad or (isinstance(moving, (bool, np.bool_)) and moving):
                            self.emergency_stop()
                            return StageResult(
                                ok=False,
                                reason=f"arm moved while it should have been still (by {drift:.4f} rad, "
                                f"moving={st_send.get('moving')}) before a stop-and-go chunk",
                                error_kind="arm_moved",
                                steps=steps,
                                elapsed_s=time.monotonic() - t0,
                            )
                    spd_ok, spd_reason = check_servo_speed_fence(
                        positions,
                        obs["position"],
                        times,
                        max_speed_rad_s=self.max_servo_speed_rad_s,
                        max_first_jump_rad=self.max_servo_jump_rad,
                        obs_latency_s=0.0 if from_rest else elapsed,
                        q_send=q_send,
                    )
                    if not spd_ok:
                        self.emergency_stop()
                        return StageResult(
                            ok=False,
                            reason=f"servo speed fence violation: {spd_reason}",
                            error_kind="speed_violation",
                            steps=steps,
                            elapsed_s=time.monotonic() - t0,
                        )
                    if stop_on_pause and self.stage1_min_tcp_z_m > 0.0:
                        from forgis.fk import fk as _tcp_fk

                        low_z = min(float(_tcp_fk(q)[2, 3]) for q in positions)
                        if low_z < self.stage1_min_tcp_z_m:
                            # before the fences that E-STOP (the tips' floor): not sent, a clean end like the timeout's;
                            # the orchestrator lifts and runs scripted
                            return StageResult(
                                ok=False,
                                reason=f"next chunk would take the TCP to z {low_z:.3f} m, under learned stage 1's "
                                       f"{self.stage1_min_tcp_z_m:g} m floor",
                                error_kind="timeout",
                                min_gripper_width_m=min_width,
                                last_gripper_width_m=last_width,
                                steps=steps,
                                elapsed_s=time.monotonic() - t0,
                            )

                    active_fk = self.fk_checker if self.fk_checker is not None else self._builtin_fk
                    # Per forgis/fk.py check_batch docstring: when passing `current`, `times` must count from when
                    # `current` was measured (if arm moved during inference, use live q_send + times; otherwise use
                    # obs["position"] + [t + elapsed for t in times] so inference latency doesn't cause false refusals).
                    arm_moved = float(np.max(np.abs(q_send - obs["position"]))) > 1e-4
                    fk_current = q_send if (arm_moved or from_rest) else obs["position"]
                    fk_times = times if (arm_moved or from_rest) else [round(t + max(0.0, elapsed), 4) for t in times]
                    try:
                        fk_ok, fk_reason = active_fk(positions, current=fk_current, times=fk_times)
                    except TypeError:
                        fk_ok, fk_reason = active_fk(positions)
                    if not fk_ok:
                        self.emergency_stop()
                        return StageResult(
                            ok=False,
                            reason=f"forgis.fk safety violation: {fk_reason}",
                            error_kind="fk_violation",
                            steps=steps,
                            elapsed_s=time.monotonic() - t0,
                        )
                if times:
                    self._check_stop_latch()
                    if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                        break
                    if self.stop_and_go:
                        if not self._send_chunk_from_rest(times, positions, q_send, stop_event):
                            break  # stopped before the chunk was sent
                        servo_started = True
                        policy_s += float(times[-1])
                    elif streaming_from_rest:
                        # resuming from the hover check's hold, timed from rest. The cell ends a held servo 1 s after
                        # its batch runs out ('no batch'): a slow check. Nothing moved then; start a new one. Any
                        # other refusal (a STOP ended the servo) raises and E-STOPs.
                        if not time_left():
                            break  # the deadline passed during inference: no new motion from rest
                        try:
                            self.cell.servo(times, positions)
                        except Exception as exc:
                            text = str(exc).lower()
                            if "not servoing" not in text or "no batch" not in text:
                                raise
                            if not self._send_chunk_from_rest(times, positions, q_send, stop_event):
                                break
                        streaming_from_rest = False
                    else:
                        self.cell.servo(times, positions)
                    if not self.stop_and_go:
                        stream_end_t, stream_last_q = time.monotonic() + float(times[-1]), list(positions[-1])
                # stage 1 only approaches and hovers: hold the jaws as they are, so a policy's gripper output can't
                # open or close them over the bin (scripted stage 1 / the grasp set the width they need)
                if grip_act is not None and not stop_on_pause and not (
                    stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set()
                ):
                    gripper.ask(self._width_from_action(grip_act))
                if self.stop_and_go and servo_started:
                    # Wait the chunk out (times count from the batch reaching the cell, before servo() returned),
                    # let the arm settle on its last target, then end this chunk's servo before observing again.
                    chunk_end = time.monotonic() + (float(times[-1]) if times else 0.0) + self.stop_and_go_settle_s
                    while time.monotonic() < chunk_end:
                        if self._check_stop_latch() or stop_event.is_set() or self._estop_latched.is_set() or (
                            self._soft_stopped.is_set()
                        ):
                            break
                        time.sleep(0.02)
                    if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                        break
                    try:
                        answer = str(self.cell.servo_stop() or "")
                    except Exception as first:
                        # The real cell's mode reads 'ready' even while servoing, so it can't tell us the servo
                        # ended: retry once on the E-STOP connection, else stop everything and say why.
                        try:
                            answer = str(self.estop_cell.servo_stop() or "")
                        except Exception as second:
                            self.emergency_stop()
                            return StageResult(ok=False, reason=f"servo_stop failed: {first}; retry: {second}",
                                               error_kind="error", steps=steps, elapsed_s=time.monotonic() - t0)
                    servo_started = False
                    if answer.lower().startswith("not servoing"):
                        if "no batch" in answer.lower():
                            # The cell's idle end: it holds the last target for 1 s after a batch runs out, then ends
                            # the servo. A slow Wi-Fi round trip got our servo_stop there later than that; the chunk
                            # had finished and the arm was holding still (the next chunk's drift check sees it).
                            self.idle_ended_chunks = getattr(self, "idle_ended_chunks", 0) + 1
                        else:
                            # Ended for some other reason (its own safety, say): don't start another chunk on top.
                            return StageResult(ok=False, reason=f"the cell ended the servo by itself: {answer}",
                                               error_kind="servo_ended", steps=steps,
                                               elapsed_s=time.monotonic() - t0)
                if gripper.error:
                    return StageResult(ok=False, reason=f"gripper fault: {gripper.error}", error_kind="gripper_fault",
                                       steps=steps, elapsed_s=time.monotonic() - t0)
                steps += 1

                disp = float(np.max(np.abs(obs["position"] - start_pos)))
                cmd_speed = float(np.max(np.abs(targets_arr[0] - obs["position"]))) / self.step_s
                if stop_on_pause:
                    if self.stage1_handover == "pause":
                        # the whole chunk, not just its first step: stop-and-go has already run it from this obs
                        sent = targets_arr[: self.stop_and_go_steps] if self.stop_and_go else targets_arr
                        steps_s = self.step_s * np.arange(1, len(sent) + 1)
                        chunk_speed = float(np.max(np.max(np.abs(sent - obs["position"]), axis=1) / steps_s))
                        if disp >= 0.05 and chunk_speed < self.still_rad_s:
                            still_since = still_since or time.monotonic()
                            if time.monotonic() - still_since >= self.still_hold_s:
                                keep_servo_alive = True
                                return StageResult(
                                    ok=True,
                                    reason="inspection pause reached (pause)",
                                    min_gripper_width_m=min_width,
                                    last_gripper_width_m=last_width,
                                    steps=steps,
                                    elapsed_s=time.monotonic() - t0,
                                )
                        else:
                            still_since = None
                else:
                    # Stage 2 succeeds ONLY once gripper grasped AND reopened AND arm settled (Item 3).
                    if reopened_after_grasp and cmd_speed < self.still_rad_s:
                        still_since = still_since or time.monotonic()
                        if time.monotonic() - still_since >= 0.3:
                            return StageResult(
                                ok=True,
                                reason="stage 2 placed and gripper reopened",
                                min_gripper_width_m=min_width,
                                last_gripper_width_m=last_width,
                                steps=steps,
                                elapsed_s=time.monotonic() - t0,
                            )
                    else:
                        still_since = None

                time.sleep(max(0.0, self.every_s - (time.monotonic() - obs["at"])))
        except Exception as exc:
            err_txt = str(exc).lower()
            kind = "protective_stop" if "protective" in err_txt else ("gripper_fault" if "modbus" in err_txt else "error")
            self.emergency_stop()
            return StageResult(ok=False, reason=f"servo error: {exc}", error_kind=kind,
                               steps=steps, elapsed_s=time.monotonic() - t0)
        finally:
            self._servoing = False
            if servo_started and not keep_servo_alive:
                self._safe_servo_stop()  # before joining the gripper worker (up to 1 s): stop the arm first
            gripper.close()

        self._check_stop_latch()  # a STOP since the last read, then the deadline: no timeout fallback's lift
        if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
            # an E-STOP latched here (the monitor's STOP latch) must not read as a plain stop the orchestrator lifts from
            return StageResult(ok=False, reason="stopped by operator",
                               error_kind="estopped" if self._estop_latched.is_set() else "stopped",
                               steps=steps, elapsed_s=time.monotonic() - t0)

        # Item 3: Stage-2 timeout MUST return ok=False and lift straight up before anything else!
        if not stop_on_pause:
            self.lift_straight_up(0.25)
        return StageResult(
            ok=False,
            reason="stage 1 timeout reached" if stop_on_pause else "stage 2 timeout before gripper reopened",
            error_kind="timeout",
            min_gripper_width_m=min_width,
            last_gripper_width_m=last_width,
            steps=steps,
            elapsed_s=time.monotonic() - t0,
        )

    def _stage1_done(self, obs: dict[str, Any], prompt: str) -> tuple[bool, str]:
        if self.stage1_handover == "pause":
            return True, "pause"
        why = self._hover_gates(obs)
        if why is not None:
            return False, why
        try:
            return self.hover_check(obs["images"]["cam2"], prompt)
        except Exception as exc:
            return False, f"hover check error: {exc}"

    def _hover_gates(self, obs: dict[str, Any]) -> str | None:
        """Why the latest pose / obs can't be a hover (None: hover height, tool near vertical, cam2 frame)."""
        tcp = self._last_telemetry.tcp_pose
        lo, hi = self.hover_tcp_z_m
        if len(tcp) < 3 or not lo <= tcp[2] <= hi:
            return f"TCP z {tcp[2]:.3f} m outside hover {lo}-{hi} m" if len(tcp) >= 3 else "no TCP pose"
        if len(tcp) < 7:
            return "no TCP orientation"
        qx, qy, qz, qw = (float(v) for v in tcp[3:7])
        n2 = qx * qx + qy * qy + qz * qz + qw * qw
        if not n2 > 0.0:
            return "bad TCP orientation"
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 2.0 * (qx * qx + qy * qy) / n2 - 1.0))))
        if tilt > self.hover_max_tilt_deg:
            return f"tool tilted {tilt:.1f} deg from straight down (max {self.hover_max_tilt_deg:g})"
        if obs.get("images", {}).get("cam2") is None:
            return "no cam2 frame"
        return None

    def run_stage1(self, prompt: str, stop_event: threading.Event, **_: Any) -> StageResult:
        return self._run_servo_loop(prompt, stop_event, stop_on_pause=True, timeout_s=self.stage1_timeout_s)

    def hold_and_inspect(
        self, stop_event: threading.Event, inspect_fn: Callable[[bytes], InspectionVerdict]
    ) -> tuple[InspectionVerdict, bytes | None]:
        """Capture full-res cam2 (retrying transient RPC drops & corrupt/empty JPEGs, #221 #6 / #258) and inspect while holding."""
        frame = b""
        for attempt in range(3):
            if stop_event.is_set():
                self._safe_servo_stop()
                return (
                    InspectionVerdict(None, False, 0.0, "stopped during inspection", "aborted", 0.0, face="unknown"),
                    None,
                )
            cand_frame = self.capture_frame("cam2", flip_180=False, force_fresh=True) or b""
            if cand_frame:
                valid_img = True
                try:
                    import cv2

                    arr = np.frombuffer(cand_frame, dtype=np.uint8)
                    dec = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size > 0 else None
                    valid_img = dec is not None and dec.size > 0
                except ImportError:
                    valid_img = True
                except Exception:  # noqa: BLE001
                    valid_img = False
                if valid_img:
                    frame = cand_frame
                    break
            if attempt + 1 < 3:
                time.sleep(0.05)
        if not frame:
            return (
                InspectionVerdict(
                    color=None,
                    intact=False,
                    confidence=0.0,
                    defect_reason="cam2_unavailable: empty or corrupt cam2 frame after retries",
                    source="cam2_unavailable",
                    latency_s=0.0,
                    face="unknown",
                    outline_ok=False,
                ),
                None,
            )
        with self._cell_lock:
            st_hold = self.cell.state()
            hold_pos = list(st_hold["position"])
            tcp_hold = st_hold.get("tcp_pose")
            self._last_inspect_tcp_pose = (
                [float(v) for v in tcp_hold]
                if isinstance(tcp_hold, (list, tuple, np.ndarray)) and len(tcp_hold) >= 7
                else None
            )
        self._servoing = True
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut: Future[InspectionVerdict] = pool.submit(inspect_fn, frame)
                while not fut.done() and not stop_event.is_set():
                    if self.stop_and_go:
                        # Stop-and-go ended its last servo: the arm is idle in 'ready' and holds by itself.
                        time.sleep(0.05)
                        continue
                    try:
                        times = [round((k + 1) * self.step_s, 4) for k in range(22)]
                        with self._cell_lock:
                            self.cell.servo(times, [hold_pos] * len(times))
                    except Exception:
                        pass
                    time.sleep(0.35)
                if stop_event.is_set():
                    self._safe_servo_stop()
                    return (
                        InspectionVerdict(None, False, 0.0, "stopped during inspection", "aborted", 0.0),
                        frame,
                    )
                return fut.result(), frame
        finally:
            self._servoing = False

    def run_stage2(self, prompt: str, decision: RouteDecision, stop_event: threading.Event) -> StageResult:
        return self._run_servo_loop(prompt, stop_event, stop_on_pause=False, timeout_s=self.stage2_timeout_s)

    def soft_stop(self) -> str:
        """Stop active motion without latching E-STOP; aborts any in-flight go_home/servo step."""
        self._soft_stopped.set()
        msgs = []
        for fn_name in ("servo_stop", "stop"):
            fn = getattr(self.estop_cell, fn_name, None)
            if callable(fn):
                try:
                    msgs.append(f"{fn_name}={fn()}")
                except Exception as exc:
                    msgs.append(f"{fn_name}=err({type(exc).__name__})")
        return "; ".join(msgs)

    def emergency_stop(self) -> str:
        """LOCK-FREE latched immediate E-STOP: calls servo_stop(), stop(), and gripper_stop()."""
        self._estop_latched.set()
        msgs = []
        for fn_name in ("servo_stop", "stop", "gripper_stop"):
            fn = getattr(self.estop_cell, fn_name, None)
            if callable(fn):
                try:
                    msgs.append(f"{fn_name}={fn()}")
                except Exception as exc:
                    msgs.append(f"{fn_name}=err({type(exc).__name__})")
        return "; ".join(msgs)


class DataEngineRecorder:
    """PLAN.md §7.1 per-cycle recorder writing PR #1's exact <episode_id>.skills.jsonl format.

    Each line in <skill_log_dir>/<episode_id>.skills.jsonl:
        {"skill": "approach_inspect"|"pick"|"place"|"flip", "stage": 1|2, "start": <s cell stamp>, "end": <s>, "prompt": "..."}

    When `gcs_skills_dest` (or SKILLS_SRC env var, e.g. gs://hackathon-nvidia/UR12e_2_skills) is set, each completed
    skill log is uploaded in the background via `gcloud storage cp` (falling back to `gsutil cp`).
    """

    def __init__(
        self,
        cell: Any,
        skill_log_dir: Path | str = "data/skill_logs",
        gcs_skills_dest: str | None = None,
    ) -> None:
        self.cell = cell
        self.skill_log_dir = Path(skill_log_dir)
        self.gcs_skills_dest = (
            gcs_skills_dest if gcs_skills_dest is not None else os.environ.get("SKILLS_SRC", "")
        ).rstrip("/")
        self._episode_id: str | None = None
        self._skills: list[dict[str, Any]] = []

    def _upload_async(self, local_path: Path) -> None:
        if not self.gcs_skills_dest:
            return
        dest = f"{self.gcs_skills_dest}/{local_path.name}"
        if shutil.which("gcloud"):
            cmd = ["gcloud", "storage", "cp", str(local_path), dest]
        elif shutil.which("gsutil"):
            cmd = ["gsutil", "cp", str(local_path), dest]
        else:
            return

        def _run() -> None:
            try:
                subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            except Exception:
                pass

        threading.Thread(target=_run, name="skill-log-upload", daemon=True).start()

    def _stamp(self) -> float:
        if self.cell is not None:
            try:
                st = self.cell.state()
                if st.get("stamp") is not None:
                    return float(st["stamp"])
            except Exception:
                pass
        return time.time()

    def begin_cycle(self, stage1: str, stage2_hint: str, color: str | None) -> str:
        task_payload = json.dumps({
            "stage1": stage1,
            "stage2": stage2_hint,
            "colour": color or "unknown",
            "skills": ["approach_inspect", "pick_place"],
        })
        ep_id = f"local_{int(time.time() * 1000)}"
        if self.cell is not None and hasattr(self.cell, "record_start"):
            try:
                res = self.cell.record_start(task=task_payload)
                if isinstance(res, dict) and res.get("episode"):
                    ep_id = str(res["episode"])
                elif isinstance(res, str) and res.strip():
                    ep_id = res.strip()
            except Exception:
                pass
        self._episode_id = ep_id
        self._skills = []
        return ep_id

    def mark_skill_start(self) -> float:
        return self._stamp()

    def log_skill(self, skill: str, stage: int, start_s: float, prompt: str, end_s: float | None = None) -> None:
        self._skills.append({
            "skill": skill,
            "stage": int(stage),
            "start": round(float(start_s), 6),
            "end": round(float(self._stamp() if end_s is None else end_s), 6),
            "prompt": prompt,
        })

    def end_cycle(self, success: bool) -> Path | None:
        outcome = "success" if success else "failure"
        if self.cell is not None and hasattr(self.cell, "record_stop"):
            try:
                self.cell.record_stop(outcome=outcome)
            except Exception:
                pass
        if not self._episode_id or not self._skills:
            self._episode_id = None
            return None
        self.skill_log_dir.mkdir(parents=True, exist_ok=True)
        out = self.skill_log_dir / f"{self._episode_id}.skills.jsonl"
        out.write_text("".join(json.dumps(row) + "\n" for row in self._skills), encoding="utf-8")
        self._upload_async(out)
        self._episode_id = None
        self._skills = []
        return out


class KittingOrchestrator:
    """Thread-safe controller owning KitStateManager, per-stage learned/scripted runners, Inspector, recovery & recording."""

    def __init__(
        self,
        runner: PolicyRunner,
        inspector: Inspector | None = None,
        fallback_runner: PolicyRunner | None = None,
        stage1_mode: str = "scripted",
        stage2_mode: str = "scripted",
        color_conditioned_stage1: bool = True,
        instruction: str = "2 blue, 2 black, 1 beige",
        min_confidence: float = 0.85,
        require_open_face: bool = True,
        require_both_faces: bool = False,
        max_flip_attempts: int = 3,
        max_cycles: int = 30,
        max_grasp_retries: int = 2,
        demo_duration_s: float = DEFAULT_DEMO_DURATION_S,
        short_clock_s: float = 75.0,
        auto_home_on_start: bool = False,
        recorder: DataEngineRecorder | None = None,
        data_engine_mode: bool = False,
        pipeline_status_path: Path | str | None = None,
        protective_wait_s: float = 5.6,
        auto_recover_protective_stop: bool = False,
        inspect_log_dir: Path | str | None = "data/inspect",
        hover_only: bool = False,
        flip_mode: str = DEFAULT_FLIP_MODE,
        rim_wall: str = DEFAULT_RIM_WALL,
    ) -> None:
        if stage1_mode not in VALID_STAGE_MODES or stage2_mode not in VALID_STAGE_MODES:
            raise ValueError(f"stage modes must be in {VALID_STAGE_MODES}")
        if flip_mode not in VALID_FLIP_MODES:
            raise ValueError(f"flip_mode must be in {VALID_FLIP_MODES}, got {flip_mode!r}")
        if rim_wall not in VALID_RIM_WALLS:
            raise ValueError(f"rim_wall must be in {VALID_RIM_WALLS}, got {rim_wall!r}")
        self.runner = runner  # primary runner (learned when LiveCellPolicyRunner, or dry-run)
        self.fallback_runner: PolicyRunner = fallback_runner or runner
        self.stage1_mode = stage1_mode
        self.stage2_mode = stage2_mode
        self._learned_stage1_disabled_for_run: bool = False
        self.flip_mode = str(flip_mode)
        self.rim_wall = str(rim_wall)
        self.color_conditioned_stage1 = bool(color_conditioned_stage1)
        self.inspector: Inspector = inspector or MockInspector()
        self.kit = KitStateManager(
            instruction=instruction,
            min_confidence=min_confidence,
            require_open_face=require_open_face,
            require_both_faces=require_both_faces,
            max_flip_attempts=max_flip_attempts,
        )
        self.max_cycles = int(max_cycles)
        self.max_grasp_retries = int(max_grasp_retries)
        self.demo_duration_s = float(demo_duration_s)
        self.short_clock_s = float(short_clock_s)
        self.auto_home_on_start = bool(auto_home_on_start)
        self.recorder = recorder
        self.data_engine_mode = bool(data_engine_mode)
        self.pipeline_status_path = Path(pipeline_status_path) if pipeline_status_path else None
        self.protective_wait_s = float(protective_wait_s)
        self.auto_recover_protective_stop = bool(auto_recover_protective_stop)
        self.inspect_log_dir = Path(inspect_log_dir) if inspect_log_dir else None
        self.hover_only = bool(hover_only)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._estop_latched = threading.Event()
        self._soft_stopped = threading.Event()
        self._recovery_confirmed = threading.Event()
        self._awaiting_recovery_confirm = False
        self._thread: threading.Thread | None = None
        self._stage: Stage = Stage.IDLE
        self._active_prompt: str = ""
        self._active_stage_source: str = ""  # "learned" | "scripted" | "scripted (fallback)"
        self._status_message: str = "Ready"
        self._last_verdict: dict[str, Any] | None = None
        self._last_action: dict[str, Any] | None = None
        self._last_inspect_jpeg: bytes | None = None
        self._block_crops: dict[int, bytes] = {}
        self._demo_started_at: float | None = None
        self._estopped: bool = False
        self._recoveries: int = 0
        self._recovery_log: list[dict[str, Any]] = []

    def _save_inspect_image(
        self,
        runner: Any,
        jpeg: bytes | None,
        verdict: Any,
        cand: Any,
        cycle: int,
        attempt: int,
        *,
        pass_tag: str = "",
    ) -> Path | None:
        """Keep each hover close-up for the inspector (WS C): <inspect_log_dir>/<YYYYMMDD>/<time>_c<cycle>a<attempt>_
        [<pass_tag>_]<target colour>.jpg plus a line in index.jsonl beside it. The label is read live from
        <inspect_log_dir>/label.txt ("good", "defect", ...), so an operator can mark a window in which only known
        good or only known defective blocks are in the bin. Dry runs save nothing. Never raises into the cycle."""
        if not jpeg or self.inspect_log_dir is None:
            return None
        if isinstance(runner, DryRunPolicyRunner) or getattr(runner, "dry_run_motions", False):
            return None
        try:
            now = time.time()
            local = time.localtime(now)
            day = self.inspect_log_dir / time.strftime("%Y%m%d", local)
            day.mkdir(parents=True, exist_ok=True)
            verdict_color = verdict.normalized_color() if hasattr(verdict, "normalized_color") else None
            target = str(getattr(cand, "color", None) or verdict_color or "unknown")
            tag_part = f"_{pass_tag}" if pass_tag else ""
            stem = f"{time.strftime('%H%M%S', local)}_{int(now * 1000) % 1000:03d}_c{cycle}a{attempt}{tag_part}_{target}"
            name = f"{stem}.jpg"
            path = day / name
            suffix = 2
            while path.exists():
                name = f"{stem}_{suffix}.jpg"
                path = day / name
                suffix += 1
            path.write_bytes(jpeg)
            label_p = self.inspect_log_dir / "label.txt"
            label = label_p.read_text(encoding="utf-8").strip() if label_p.is_file() else ""
            uv = [getattr(cand, "u", None), getattr(cand, "v", None)] if cand is not None else None
            rec = {
                "file": name,
                "time": time.strftime("%Y-%m-%dT%H:%M:%S", local),
                "cycle": cycle,
                "attempt": attempt,
                "pass": pass_tag or "initial",
                "target_color": target,
                "target_uv": uv,
                "label": label or "unlabelled",
                "verdict": verdict.to_dict() if hasattr(verdict, "to_dict") else None,
                "episode": getattr(self.recorder, "_episode_id", None) if self.recorder is not None else None,
                "data_engine": self.data_engine_mode,
            }
            with (day / "index.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            return path
        except Exception:
            return None

    def is_running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def set_stage_modes(self, stage1_mode: str | None = None, stage2_mode: str | None = None) -> dict[str, str]:
        """stage2_mode='learned' is for tests and the sim: on the real cell forgis/fk.py keeps the pink fingertips
        >= 10 mm over the bin floor in every phase (no grasp phase), so a learned grasp is refused at its descent
        and the refusal E-STOPs. Stage 2 stays scripted (PLAN.md §6) until a grasp-phase floor is decided."""
        with self._lock:
            if stage1_mode is not None:
                if stage1_mode not in VALID_STAGE_MODES:
                    raise ValueError(f"stage1_mode must be in {VALID_STAGE_MODES}")
                self.stage1_mode = stage1_mode
            if stage2_mode is not None:
                if stage2_mode not in VALID_STAGE_MODES:
                    raise ValueError(f"stage2_mode must be in {VALID_STAGE_MODES}")
                self.stage2_mode = stage2_mode
            return {"stage1_mode": self.stage1_mode, "stage2_mode": self.stage2_mode}

    def start_demo_timer(self, reset: bool = False) -> float:
        with self._lock:
            if reset or self._demo_started_at is None:
                self._demo_started_at = time.time()
            return self._demo_started_at

    def demo_remaining_s(self) -> float:
        with self._lock:
            if self._demo_started_at is None:
                return self.demo_duration_s
            return max(0.0, self.demo_duration_s - (time.time() - self._demo_started_at))

    def set_instruction(self, text: str) -> dict[str, Any]:
        if self.is_running():
            raise RuntimeError("Stop the active run before changing the instruction.")
        with self._lock:
            parsed = self.kit.set_instruction(text)
            self._stage = Stage.IDLE
            self._status_message = f"Instruction set: {parsed.canonical_text()}"
            self._estopped = False
            return parsed.to_dict()

    def reset(self) -> None:
        if self.is_running():
            raise RuntimeError("Stop the active run before resetting.")
        self._estop_latched.clear()
        self._recovery_confirmed.clear()
        for r in (self.runner, self.fallback_runner):
            for fn_name in ("clear_estop_latch", "clear_soft_stop", "clear_target", "reset_drop_counts", "reset_flip_state"):
                fn = getattr(r, fn_name, None)
                if callable(fn):
                    fn()
        with self._lock:
            self.kit.reset_run()
            self._stage = Stage.IDLE
            self._active_prompt = ""
            self._active_stage_source = ""
            self._last_verdict = None
            self._last_action = None
            self._last_inspect_jpeg = None
            self._block_crops.clear()
            self._recoveries = 0
            self._recovery_log.clear()
            self._awaiting_recovery_confirm = False
            self._status_message = "Run reset (E-STOP latch cleared); ready for next try"
            self._estopped = False

    def confirm_recovery(self) -> bool:
        """Operator UI confirmation to proceed with protective-stop recover() + go_home()."""
        with self._lock:
            if not self._awaiting_recovery_confirm:
                return False
            self._awaiting_recovery_confirm = False
        self._recovery_confirmed.set()
        return True

    def _call_go_home(self, runner: PolicyRunner) -> str:
        try:
            return runner.go_home(stop_event=self._stop_event)  # type: ignore[call-arg]
        except TypeError:
            return runner.go_home()

    def go_home(self) -> str:
        if self.is_running():
            raise RuntimeError("Cannot go home while a run is active; stop first.")
        if self._estop_latched.is_set():
            raise RuntimeError("E-STOP is latched; click Reset Kit to clear E-STOP before moving.")
        self._stop_event.clear()
        for r in (self.runner, self.fallback_runner):
            fn = getattr(r, "clear_soft_stop", None)
            if callable(fn):
                fn()
        with self._lock:
            self._stage = Stage.HOMING
            self._status_message = "Moving to home pose..."
        try:
            msg = self._call_go_home(self.fallback_runner)
            with self._lock:
                self._stage = Stage.IDLE
                self._status_message = msg
            return msg
        except Exception as exc:
            with self._lock:
                if self._estop_latched.is_set() or self._stop_event.is_set():
                    self._stage = Stage.STOPPED
                else:
                    self._stage = Stage.ERROR
                self._status_message = f"Go home aborted: {exc}"
            raise

    def start(self) -> bool:
        if self._estop_latched.is_set():
            raise RuntimeError("E-STOP is latched; click Reset Kit to clear E-STOP before starting a new run.")
        with self._lock:
            if self.is_running():
                return False
            if self.kit.is_complete():
                self.kit.reset_run()
                self._block_crops.clear()
                for r in (self.runner, self.fallback_runner):
                    fn = getattr(r, "reset_drop_counts", None)
                    if callable(fn):
                        fn()
            self._stop_event.clear()
            for r in (self.runner, self.fallback_runner):
                for fn_name in ("clear_soft_stop", "clear_target", "reset_flip_state"):
                    fn = getattr(r, fn_name, None)
                    if callable(fn):
                        fn()
            self._recovery_confirmed.clear()
            self._awaiting_recovery_confirm = False
            self._estopped = False
            # No demo clock (Stanley, 12 Dec): a run no longer starts it, so the gate's short-clock SKIP stays off
            # and a visibly defective block is rejected, never skipped. POST /api/demo_timer still starts it.
            self.kit.begin_try()
            self._stage = Stage.STAGE1_APPROACH
            self._status_message = f"Starting try #{self.kit.tries}..."
            self._thread = threading.Thread(target=self._run_loop, name="kitting-orchestrator", daemon=True)
            self._thread.start()
            return True

    def stop(self) -> str:
        """Soft stop: cancels loop AND sends non-latched cell.stop()/servo_stop() immediately."""
        self._stop_event.set()
        msgs = []
        for r in ({self.runner, self.fallback_runner}):
            soft = getattr(r, "soft_stop", None)
            if callable(soft):
                msgs.append(str(soft()))
            else:
                ec = getattr(r, "estop_cell", None)
                if ec is not None and hasattr(ec, "stop"):
                    try:
                        msgs.append(f"stop={ec.stop()}")
                    except Exception:
                        pass
        with self._lock:
            self._awaiting_recovery_confirm = False
            if self._stage not in (Stage.COMPLETE, Stage.ERROR):
                self._stage = Stage.STOPPED
            self._status_message = "Stop requested" + (f" ({'; '.join(msgs)})" if msgs else "")
        return "stop requested"

    def emergency_stop(self) -> str:
        """Hard latched E-STOP: ends the try immediately, stops arm & gripper lock-free, latches until Reset."""
        self._stop_event.set()
        self._estop_latched.set()
        msgs = [self.runner.emergency_stop()]
        if self.fallback_runner is not self.runner:
            msgs.append(self.fallback_runner.emergency_stop())
        hw_msg = "; ".join(msgs)
        with self._lock:
            self._estopped = True
            self._awaiting_recovery_confirm = False
            self._stage = Stage.STOPPED
            self._active_prompt = ""
            self._status_message = f"E-STOP LATCHED ({hw_msg}) — Reset required before moving"
        return hw_msg

    def _log_recovery(self, kind: str, detail: str) -> None:
        with self._lock:
            self._recoveries += 1
            self._recovery_log.append({"t": time.time(), "kind": kind, "detail": detail})
            self._recovery_log = self._recovery_log[-30:]

    def _set_state(self, stage: Stage, message: str, prompt: str | None = None, source: str | None = None) -> None:
        with self._lock:
            # Never let a late wrap-up transition (e.g. VERIFYING) overwrite STOPPED once Stop / E-STOP fired.
            if (self._stop_event.is_set() or self._estop_latched.is_set()) and stage not in (
                Stage.STOPPED,
                Stage.ERROR,
            ):
                return
            self._stage = stage
            self._status_message = message
            if prompt is not None:
                self._active_prompt = prompt
            if source is not None:
                self._active_stage_source = source

    def _ensure_stopped_state(self, message: str) -> None:
        with self._lock:
            if self._stage != Stage.STOPPED:
                self._stage = Stage.STOPPED
                self._status_message = message
                self._active_prompt = ""
                self._active_stage_source = ""

    def _invoke_lift_fail_closed(self, lift_fn: Callable[..., Any], min_z_m: float) -> Any:
        import inspect

        kwargs: dict[str, Any] = {}
        try:
            params = inspect.signature(lift_fn).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if has_varkw or "stop_event" in params:
                kwargs["stop_event"] = self._stop_event
            if has_varkw or "raise_on_error" in params:
                kwargs["raise_on_error"] = True
        except (TypeError, ValueError):
            pass
        return lift_fn(min_z_m, **kwargs)

    def _post_cycle_lift(self, active_runner: PolicyRunner, cycle: int, label: str) -> bool:
        """Fail-closed straight-up lift after hover_only / SKIP / recoverable Stage 2 before the next cycle."""
        if self._stop_event.is_set() or self._estop_latched.is_set():
            self._ensure_stopped_state(f"Stopped before {label}")
            return False
        lift_fn = getattr(active_runner, "lift_straight_up", None)
        if not callable(lift_fn):
            for r in (self.fallback_runner, self.runner):
                cand = getattr(r, "lift_straight_up", None)
                if callable(cand):
                    lift_fn = cand
                    break
        if not callable(lift_fn):
            return True
        try:
            self._invoke_lift_fail_closed(lift_fn, 0.25)
            return True
        except Exception as exc:
            if self._stop_event.is_set() or self._estop_latched.is_set():
                self._set_state(Stage.STOPPED, f"Stopped during {label} ({exc})", "", "")
            else:
                self._set_state(Stage.ERROR, f"Cycle {cycle}: {label} failed: {exc}", "", "")
            return False

    def _lift_straight_up(self, min_z_m: float = 0.25) -> None:
        for r in (self.fallback_runner, self.runner):
            fn = getattr(r, "lift_straight_up", None)
            if callable(fn):
                try:
                    fn(min_z_m)
                    return
                except Exception:
                    pass

    def _recover_protective_stop(self, detail: str) -> bool:
        """PLAN.md §6 + safety review: require operator UI confirmation by default before recover() + go_home()."""
        self._log_recovery("protective_stop", detail)
        if not self.auto_recover_protective_stop:
            self._recovery_confirmed.clear()
            with self._lock:
                self._awaiting_recovery_confirm = True
                self._stage = Stage.RECOVERING
                self._status_message = (
                    f"Protective stop ({detail}): inspect cell & click Confirm Recovery to recover() + go_home()"
                )
            while not self._recovery_confirmed.is_set() and not self._stop_event.is_set():
                time.sleep(0.1)
            with self._lock:
                self._awaiting_recovery_confirm = False
            if self._stop_event.is_set() or self._estop_latched.is_set():
                return False

        self._set_state(Stage.RECOVERING, f"Protective stop recovery ({detail}): waiting {self.protective_wait_s:.1f}s...")
        end = time.monotonic() + self.protective_wait_s
        while time.monotonic() < end:
            if self._stop_event.is_set() or self._estop_latched.is_set():
                return False
            time.sleep(0.1)
        cell = getattr(self.runner, "cell", None) or getattr(self.fallback_runner, "cell", None)
        try:
            if cell is not None and hasattr(cell, "recover"):
                if self._stop_event.is_set() or self._estop_latched.is_set():
                    return False
                cell.recover()
                if self._stop_event.is_set() or self._estop_latched.is_set():
                    return False
                st = cell.state()
                if st.get("mode") != "ready":
                    return False
            if self._stop_event.is_set() or self._estop_latched.is_set():
                return False
            self._lift_straight_up(0.25)
            if self._stop_event.is_set() or self._estop_latched.is_set():
                return False
            self._call_go_home(self.fallback_runner)
            return True
        except Exception:
            return False

    def _recover_gripper_fault(self, detail: str) -> None:
        """PLAN.md §6: lift straight up, then move over reject/source BEFORE any gripper re-activation."""
        self._log_recovery("gripper_fault", detail)
        safe_pose = "source_above" if self.data_engine_mode else "reject_above"
        self._set_state(Stage.RECOVERING, f"Gripper fault: lifting & moving safely over {safe_pose}...")
        try:
            self._lift_straight_up(0.25)
            if hasattr(self.fallback_runner, "_move_pose"):
                self.fallback_runner._move_pose(safe_pose)  # type: ignore[attr-defined]
            else:
                self.fallback_runner.go_home()
        except Exception:
            pass

    def _run_stage1_with_fallback(self, prompt: str, cycle: int, needed: Sequence[str]) -> tuple[StageResult, PolicyRunner]:
        use_learned = self.stage1_mode == "learned" and not self._learned_stage1_disabled_for_run
        primary = self.runner if use_learned else self.fallback_runner
        src = "learned" if use_learned else ("scripted (fallback)" if self.stage1_mode == "learned" else "scripted")
        self._set_state(Stage.STAGE1_APPROACH, f"Cycle {cycle} [{src}]: {prompt}", prompt, src)

        def _invoke(r: PolicyRunner) -> StageResult:
            try:
                return r.run_stage1(prompt, self._stop_event, needed_colors=needed)  # type: ignore[call-arg]
            except TypeError:
                return r.run_stage1(prompt, self._stop_event)

        res = _invoke(primary)
        if res.error_kind == "estopped" and not self._estop_latched.is_set():
            self.emergency_stop()  # the runner latched it (the monitor's STOP latch): latch everything, move nothing
        if res.ok or self._stop_event.is_set() or self._estop_latched.is_set():
            return res, primary
        if use_learned:
            # Strict allowlist: ONLY a clean Stage-1 timeout may fall back to scripted Stage 1!
            # NEVER hand off fk_violation, speed_violation, fk_missing, gripper_fault, unconfigured,
            # invalid_policy_output, protective_stop, or arbitrary errors to scripted motion.
            if res.error_kind == "timeout":
                self._lift_straight_up(0.25)
                if self._stop_event.is_set() or self._estop_latched.is_set():
                    return res, primary
                self._log_recovery("stage1_fallback", f"learned stage 1 timeout ({res.reason}) -> lifted & scripted fallback")
                self._set_state(Stage.STAGE1_APPROACH, f"Cycle {cycle} [scripted fallback]: {prompt}", prompt, "scripted (fallback)")
                fb_res = _invoke(self.fallback_runner)
                return fb_res, self.fallback_runner
            if res.error_kind == "gripper_fault":
                self._recover_gripper_fault(res.reason)
                return res, primary
            if res.error_kind not in ("protective_stop", "estopped", "unconfigured", "fk_missing"):
                self._lift_straight_up(0.25)
            return res, primary
        return res, primary

    def _run_stage2_with_fallback(
        self,
        prompt: str,
        decision: RouteDecision,
        cycle: int,
        expected_color: str | None = None,
        from_staging: bool = False,
    ) -> StageResult:
        # FLIP and staging-pad re-picks are always scripted (PLAN.md §2.1 & §5.3).
        use_learned = self.stage2_mode == "learned" and decision != RouteDecision.FLIP and not from_staging
        primary = self.runner if use_learned else self.fallback_runner
        src = "learned" if use_learned else "scripted"
        if not use_learned and self.stage1_mode == "learned":
            safe_stop = getattr(self.runner, "_safe_servo_stop", None)
            if callable(safe_stop):
                safe_stop()
        stage_enum = Stage.FLIPPING if decision == RouteDecision.FLIP else Stage.STAGE2_PLACE
        self._set_state(stage_enum, f"Cycle {cycle} [{src}]: {prompt}", prompt, src)
        try:
            res = primary.run_stage2(
                prompt, decision, self._stop_event, expected_color=expected_color, from_staging=from_staging
            )  # type: ignore[call-arg]
        except TypeError:
            try:
                res = primary.run_stage2(prompt, decision, self._stop_event, expected_color=expected_color)  # type: ignore[call-arg]
            except TypeError:
                res = primary.run_stage2(prompt, decision, self._stop_event)
        if res.error_kind == "estopped" and not self._estop_latched.is_set():
            self.emergency_stop()  # the runner latched it (the monitor's STOP latch): latch everything, move nothing
        if res.ok or self._stop_event.is_set() or self._estop_latched.is_set():
            return res
        if res.error_kind == "gripper_fault":
            self._recover_gripper_fault(res.reason)
            return res
        if res.error_kind == "protective_stop":
            # Handled ONCE in _run_loop() so recovery never prompts twice or auto-resumes unexpectedly.
            return res
        # Safety review Item 4: NEVER hand a failed/timed-out learned Stage 2 straight into scripted run_stage2
        # (diagonal move_l from unknown arm/gripper state). Stop, lift straight up >= 0.25 m, and halt for operator!
        if use_learned and res.error_kind not in ("estopped", "unconfigured", "fk_missing"):
            self._lift_straight_up(0.25)
        return res

    def _check_stage2_grasp_width(self, width_m: float | None, color: str | None) -> tuple[bool, str]:
        """Verify held gripper width using calibrated GripperCalibration width_map when loaded, else legacy bands."""
        grip_cal = getattr(self.fallback_runner, "gripper_calib", None) or getattr(self.runner, "gripper_calib", None)
        if grip_cal is not None and getattr(grip_cal, "has_width_map", False):
            from forgis.fallback_pick import check_grasp_width as _cal_check_grasp_width

            return _cal_check_grasp_width(width_m, gripper_calib=grip_cal, color=color)
        return check_grasp_width(width_m)

    def _is_stage2_reopened_ok(self, last_width_m: float | None, color: str | None) -> bool:
        """Verify post-release gripper opening (calibrated min(0.08, reading(flat_w+4mm)) so beige 54.9mm passes)."""
        if last_width_m is None:
            return True
        thresh_fn = getattr(self.fallback_runner, "_reopen_threshold_m", None)
        if callable(thresh_fn):
            thresh = float(thresh_fn(color))
            return float(last_width_m) >= thresh - 1e-6
        grip_cal = getattr(self.fallback_runner, "gripper_calib", None) or getattr(self.runner, "gripper_calib", None)
        if grip_cal is not None and getattr(grip_cal, "has_width_map", False):
            from forgis.fallback_pick import flat_grasp_width_mm

            flat_w = flat_grasp_width_mm(color)
            thresh = min(0.08, float(grip_cal.reading_m_for_actual_mm(flat_w + 4.0)))
            return float(last_width_m) >= thresh - 1e-6
        return float(last_width_m) >= 0.08

    def _inspect_and_decide(
        self,
        inspect_runner: PolicyRunner,
        cycle: int,
        block_state: BlockInspectionState,
        *,
        label: str = "cam2 close-up",
        pass_tag: str = "",
        judge_dropped_override: bool | None = None,
    ) -> tuple[InspectionVerdict | None, bytes | None, RouteAction | None, bool]:
        """Run hold_and_inspect() (with optional SECOND_LOOK for scarce uncertain blocks), log hover close-up, and route."""
        attempt = 1
        verdict: InspectionVerdict | None = None
        inspect_jpeg: bytes | None = None
        action: RouteAction | None = None
        judge_dropped = bool(judge_dropped_override) if judge_dropped_override is not None else False
        while attempt <= 2:
            self._set_state(Stage.INSPECTING, f"Cycle {cycle}: inspecting {label} (attempt {attempt})...")
            cand_pre = getattr(inspect_runner, "_target_candidate", None)
            expected_col = getattr(cand_pre, "color", None)
            accepts_expected_color = False
            if expected_col:
                import inspect as _inspect

                try:
                    _params = _inspect.signature(self.inspector.inspect).parameters
                    accepts_expected_color = (
                        "expected_color" in _params
                        or any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in _params.values())
                    )
                except (TypeError, ValueError):
                    accepts_expected_color = False
            if expected_col and accepts_expected_color:
                def _inspect_with_color(img_bytes: bytes, _col: str = str(expected_col)) -> InspectionVerdict:
                    return self.inspector.inspect(img_bytes, expected_color=_col)

                inspect_fn = _inspect_with_color
            else:
                inspect_fn = self.inspector.inspect
            verdict, inspect_jpeg = inspect_runner.hold_and_inspect(self._stop_event, inspect_fn)
            if self._stop_event.is_set() or self._estop_latched.is_set():
                return None, inspect_jpeg, None, judge_dropped
            cand = getattr(inspect_runner, "_target_candidate", None)
            self._save_inspect_image(inspect_runner, inspect_jpeg, verdict, cand, cycle, attempt, pass_tag=pass_tag)
            if judge_dropped_override is None:
                judge_dropped = bool(getattr(cand, "newly_appeared", False))
            short_clock = self.demo_remaining_s() < self.short_clock_s
            reason_lo = (verdict.defect_reason or "").lower()
            cam2_unavail = (
                verdict.source in ("cam2_unavailable", "camera")
                or "corrupt jpeg" in reason_lo
                or "empty jpeg" in reason_lo
                or (
                    not inspect_jpeg
                    and ("inspector not available" in reason_lo or verdict.source in ("defect-unconfigured", "anomaly-error"))
                )
            )
            with self._lock:
                if cam2_unavail:
                    # #221 #6: Transient cam2 RPC failure during hold_and_inspect -> SKIP & re-survey, NEVER REJECT!
                    action = RouteAction(
                        decision=RouteDecision.SKIP,
                        prompt=None,
                        reason=f"cam2_unavailable ({verdict.defect_reason or 'capture failed'}); skipping without reject",
                        color=None,
                    )
                else:
                    action = self.kit.decide_route(
                        verdict,
                        attempt=attempt,
                        faces_seen=block_state,
                        short_clock=short_clock,
                        judge_dropped=judge_dropped,
                    )
                self._last_verdict = verdict.to_dict()
                self._last_action = action.to_dict()
                if inspect_jpeg:
                    self._last_inspect_jpeg = inspect_jpeg
            if cam2_unavail:
                self._log_recovery("cam2_unavailable", verdict.defect_reason or "cam2 capture failed")
                break
            if not self.hover_only and action.decision == RouteDecision.SECOND_LOOK and attempt == 1:
                self._log_recovery("second_look", action.reason)
                attempt += 1
                continue
            # R3: Record inspected block's projected base XY & colour on fallback_runner so Stage-2
            # _acquire_hover_target matches the inspected block (even 76-107 mm off image centre!)
            # and refuses neighbour swaps or colour mismatches.
            rec_hover_fn = getattr(self.fallback_runner, "record_inspected_hover_target", None)
            if callable(rec_hover_fn) and action.decision != RouteDecision.SKIP:
                inspect_tcp = getattr(inspect_runner, "_last_inspect_tcp_pose", None)
                if inspect_tcp is None:
                    for _cand_runner in (inspect_runner, self.fallback_runner):
                        _c = getattr(_cand_runner, "cell", None)
                        _st_fn = getattr(_c, "state", None)
                        if callable(_st_fn):
                            try:
                                _st = _st_fn()
                                _tp = _st.get("tcp_pose") if isinstance(_st, dict) else None
                                if isinstance(_tp, (list, tuple, np.ndarray)) and len(_tp) >= 7:
                                    inspect_tcp = [float(v) for v in _tp]
                                    break
                            except Exception:  # noqa: BLE001
                                pass
                try:
                    rec_hover_fn(verdict, inspect_jpeg, inspect_tcp)
                except Exception:  # noqa: BLE001
                    pass
            break
        return verdict, inspect_jpeg, action, judge_dropped

    def _handle_stage2_failure(self, s2: StageResult) -> str:
        """Handle a non-ok Stage-2 result; returns 'continue' (auto-recovered protective stop) or 'return'."""
        if self.recorder is not None:
            self.recorder.end_cycle(success=False)
        with self._lock:
            self.kit.clear_active_block()
        if self._stop_event.is_set() or self._estop_latched.is_set():
            self._ensure_stopped_state(f"Stopped ({s2.reason})")
            return "return"
        if s2.error_kind == "protective_stop":
            if self._recover_protective_stop(s2.reason):
                if self.auto_recover_protective_stop:
                    return "continue"
                self._set_state(
                    Stage.STOPPED,
                    "Recovered & homed after protective stop — click Start to resume",
                    "",
                    "",
                )
                return "return"
        if s2.error_kind == "gripper_fault":
            self._set_state(Stage.ERROR, f"Stage 2 gripper fault (moved to safe pose): {s2.reason}", "", "")
            return "return"
        self._set_state(Stage.ERROR, f"Stage 2 failed: {s2.reason}", "", "")
        return "return"

    def _run_loop(self) -> None:
        try:
            if self.auto_home_on_start:
                self._set_state(Stage.HOMING, "Homing before run...", "", "")
                self._call_go_home(self.fallback_runner)
                if self.stage1_mode == "learned":
                    reopen_fn = getattr(self.fallback_runner, "reopen_wide_at_safe_pose", None)
                    if callable(reopen_fn):
                        r_ok, r_note = reopen_fn(self._stop_event, context="home")
                        if not r_ok:
                            self._set_state(Stage.ERROR, f"Refused wide reopen at home before run: {r_note}", "", "")
                            return

            self._learned_stage1_disabled_for_run = False
            consecutive_misses = 0
            consecutive_hover_mismatches = 0
            consecutive_cam2_unavail = 0
            max_hover_mismatch_retries = max(self.max_grasp_retries, 3)
            empty_surveys = 0

            for cycle in range(1, self.max_cycles + 1):
                if self._stop_event.is_set() or self._estop_latched.is_set():
                    self._set_state(Stage.STOPPED, "Stopped by operator", "", "")
                    return
                if self.kit.is_complete():
                    break
                if (
                    self.stage1_mode == "learned"
                    and not self._learned_stage1_disabled_for_run
                    and (cycle > 1 or not self.auto_home_on_start)
                    and getattr(self.runner, "policy_fn", True) is not None  # no policy: stage 1 refuses, don't move
                ):
                    # run 2's demos all start near home; a learned stage 1 from anywhere else is off its data
                    self._set_state(Stage.HOMING, f"Cycle {cycle}: homing before learned stage 1...", "", "")
                    servo_stop = getattr(self.runner, "_safe_servo_stop", None)
                    if callable(servo_stop):
                        servo_stop()  # a skipped block leaves stage 1's hover servo running; go_home needs 'ready'
                    try:
                        self._call_go_home(self.fallback_runner)
                        # #306 #1: After a post-box-shake cycle leaves jaws at 90.6 mm, reopen wide (138 mm) cleanly at home!
                        reopen_fn = getattr(self.fallback_runner, "reopen_wide_at_safe_pose", None)
                        if callable(reopen_fn):
                            r_ok, r_note = reopen_fn(self._stop_event, context="home")
                            if not r_ok:
                                self._set_state(Stage.ERROR, f"Refused wide reopen at home before learned stage 1: {r_note}", "", "")
                                return
                    except Exception as exc:
                        if self._stop_event.is_set() or self._estop_latched.is_set():
                            self._set_state(Stage.STOPPED, "Stopped by operator", "", "")
                        else:
                            try:
                                from forgis.cell import MoveRefused
                            except ImportError:
                                MoveRefused = ()  # type: ignore[assignment,misc]
                            if not isinstance(exc, MoveRefused):  # a move may have been sent: stop the arm
                                self.emergency_stop()
                            else:  # nothing was sent, but the servo_stop above may have failed: stop, unlatched
                                soft = getattr(self.runner, "soft_stop", None)
                                if callable(soft):
                                    soft()
                            self._set_state(Stage.ERROR, f"Homing before learned stage 1 failed: {exc}", "", "")
                        return
                    if self._stop_event.is_set() or self._estop_latched.is_set():
                        self._set_state(Stage.STOPPED, "Stopped by operator", "", "")
                        return
                # Always clear previous cycle's fallback target so learned Stage 1 + scripted Stage 2 can NEVER reuse it!
                clear_t = getattr(self.fallback_runner, "clear_target", None)
                if callable(clear_t):
                    clear_t()

                needed = self.kit.needed_colors()
                if self.hover_only and len(needed) > 1:
                    shift = (cycle - 1) % len(needed)
                    needed = needed[shift:] + needed[:shift]
                target_color = needed[0] if needed else None
                s1_prompt = stage1_prompt(target_color, color_conditioned=self.color_conditioned_stage1)

                if self.recorder is not None:
                    self.recorder.begin_cycle(
                        stage1=s1_prompt,
                        stage2_hint=f"pick the {target_color or 'terminal'} block",
                        color=target_color,
                    )
                s1_start = self.recorder.mark_skill_start() if self.recorder else 0.0

                s1, active_runner = self._run_stage1_with_fallback(s1_prompt, cycle, needed)
                if not s1.ok:
                    if self.recorder is not None:
                        self.recorder.end_cycle(success=False)
                    if self._stop_event.is_set() or self._estop_latched.is_set():
                        self._set_state(Stage.STOPPED, f"Stopped ({s1.reason})", "", "")
                        return
                    if "empty_survey" in s1.reason or s1.error_kind == "empty_survey":
                        empty_surveys += 1
                        self._log_recovery("empty_survey", f"survey #{empty_surveys} found no candidate")
                        if empty_surveys >= 2:
                            self._set_state(Stage.STOPPED, "Ended try: 2 consecutive surveys with no candidate.", "", "")
                            return
                        continue
                    if s1.error_kind == "wall_clearance":
                        consecutive_misses += 1
                        self._log_recovery("wall_clearance", f"cycle {cycle} stage 1 miss #{consecutive_misses}: {s1.reason}")
                        if not self._post_cycle_lift(active_runner, cycle, "post-wall_clearance lift"):
                            return
                        if self._stop_event.is_set() or self._estop_latched.is_set():
                            self._ensure_stopped_state(f"Stopped ({s1.reason})")
                            return
                        if consecutive_misses > self.max_grasp_retries:
                            self._set_state(
                                Stage.ERROR,
                                f"Aborted after {consecutive_misses} consecutive failed picks ({s1.reason})",
                                "",
                                "",
                            )
                            return
                        self._set_state(
                            Stage.RECOVERING,
                            f"Cycle {cycle}: {s1.reason} — re-surveying next cycle",
                            "",
                            "",
                        )
                        continue
                    if s1.error_kind == "protective_stop":
                        if self._recover_protective_stop(s1.reason):
                            if self.auto_recover_protective_stop:
                                continue
                            self._set_state(
                                Stage.STOPPED,
                                "Recovered & homed after protective stop — click Start to resume",
                                "",
                                "",
                            )
                            return
                    self._set_state(Stage.ERROR, f"Stage 1 failed: {s1.reason}", "", "")
                    return
                empty_surveys = 0

                with self._lock:
                    block_state = self.kit.begin_block()

                # Pass 1 inspection (with optional SECOND_LOOK for uncertain scarce blocks per §5.3)
                verdict, inspect_jpeg, action, judge_dropped = self._inspect_and_decide(
                    active_runner, cycle, block_state, label="cam2 close-up"
                )
                if verdict is None or action is None:
                    if self.recorder is not None:
                        self.recorder.end_cycle(success=False)
                    with self._lock:
                        self.kit.clear_active_block()
                    self._ensure_stopped_state("Stopped during inspection")
                    return

                if self.recorder is not None:
                    self.recorder.log_skill("approach_inspect", stage=1, start_s=s1_start, prompt=s1_prompt)

                if self.hover_only:
                    hover_action = RouteAction(
                        decision=RouteDecision.SKIP,
                        reason="hover_only",
                        prompt=None,
                        color=verdict.normalized_color(),
                    )
                    with self._lock:
                        self._last_action = hover_action.to_dict()
                        ev = self.kit.record_outcome(
                            verdict,
                            hover_action,
                            grasp_ok=None,
                            grasp_note="hover_only (stage 2 skipped)",
                            placed_ok=True,
                            has_crop=bool(inspect_jpeg),
                            faces_seen=sorted(block_state.faces_seen),
                            flipped=False,
                            flip_attempts=0,
                        )
                        self.kit.clear_active_block()
                        if inspect_jpeg:
                            self._block_crops[ev.seq] = inspect_jpeg
                    if self.recorder is not None:
                        self.recorder.end_cycle(success=True)
                    if self._stop_event.is_set() or self._estop_latched.is_set():
                        self._ensure_stopped_state("Stopped during hover wrap-up")
                        return
                    self._set_state(
                        Stage.VERIFYING,
                        f"Cycle {cycle}/{self.max_cycles}: hover_only saved close-up (stage 2 skipped)",
                        "",
                    )
                    if not self._post_cycle_lift(active_runner, cycle, "post-hover lift"):
                        return
                    if self._stop_event.is_set() or self._estop_latched.is_set():
                        self._ensure_stopped_state("Stopped after post-hover lift")
                        return
                    continue

                if action.decision == RouteDecision.SKIP:
                    with self._lock:
                        ev = self.kit.record_outcome(
                            verdict, action, grasp_ok=None, grasp_note="skipped", placed_ok=True,
                            has_crop=bool(inspect_jpeg),
                            faces_seen=sorted(block_state.faces_seen),
                            flipped=False,
                            flip_attempts=0,
                        )
                        self.kit.clear_active_block()
                        if inspect_jpeg:
                            self._block_crops[ev.seq] = inspect_jpeg
                    if self.recorder is not None:
                        self.recorder.end_cycle(success=True)
                    if self._stop_event.is_set() or self._estop_latched.is_set():
                        self._ensure_stopped_state("Stopped during skip wrap-up")
                        return
                    self._set_state(Stage.VERIFYING, f"Cycle {cycle}: skipped ({action.reason})", "")
                    if not self._post_cycle_lift(active_runner, cycle, "post-skip lift"):
                        return
                    if self._stop_event.is_set() or self._estop_latched.is_set():
                        self._ensure_stopped_state("Stopped after post-skip lift")
                        return
                    continue

                if action.decision in (RouteDecision.FLIP, RouteDecision.KIT):
                    block_state.record_clean_face(verdict.normalized_face())
                    if block_state.initial_color is None:
                        block_state.initial_color = verdict.normalized_color()

                # PLAN.md §5.3 flip handling:
                #   - flip_mode == "rim" (default): pure-vertical rim ledge flip back into source bin -> end cycle
                #     cleanly and re-survey bin next cycle (no staging-pad re-inspect).
                #   - flip_mode == "tilt" (opt-in): staging-pad tilt-release + post-flip staging re-inspect loop.
                on_staging = False
                flip_aborted_cycle = False
                flip_completed_cycle = False
                while action.decision == RouteDecision.FLIP:
                    assert action.prompt is not None
                    s2_flip_start = self.recorder.mark_skill_start() if self.recorder else 0.0
                    s2_flip = self._run_stage2_with_fallback(
                        action.prompt,
                        RouteDecision.FLIP,
                        cycle,
                        expected_color=verdict.normalized_color(),
                        from_staging=on_staging,
                    )
                    if not s2_flip.ok:
                        if self._stop_event.is_set() or self._estop_latched.is_set():
                            if self.recorder is not None:
                                self.recorder.end_cycle(success=False)
                            with self._lock:
                                self.kit.clear_active_block()
                            self._ensure_stopped_state(f"Stopped ({s2_flip.reason})")
                            return
                        if s2_flip.error_kind in (RECOVERABLE_STAGE2_ERRORS | {"dropped_before_flip"}):
                            is_hover_mismatch = s2_flip.error_kind in ("hover_target_mismatch", "inspected_target_unpickable")
                            is_cam2_unavail = s2_flip.error_kind == "cam2_unavailable"
                            if (
                                is_hover_mismatch
                                and self.stage1_mode == "learned"
                                and active_runner is self.runner
                                and not self._learned_stage1_disabled_for_run
                            ):
                                # #306 #5 + #307: Per-RUN scripted Stage 1 fallback after first learned hover mismatch/unpickable!
                                self._learned_stage1_disabled_for_run = True
                                self._log_recovery(
                                    "stage1_scripted_fallback",
                                    f"cycle {cycle}: learned Stage 1 disabled for rest of run after flip {s2_flip.error_kind} "
                                    f"({s2_flip.reason}); switching to scripted Stage 1",
                                )
                            rec_action = (
                                RouteAction(
                                    decision=RouteDecision.SKIP,
                                    prompt=None,
                                    reason=f"cam2_unavailable during flip hover acquire ({s2_flip.reason})",
                                    color=action.color,
                                )
                                if is_cam2_unavail
                                else action
                            )
                            with self._lock:
                                ev = self.kit.record_outcome(
                                    verdict,
                                    rec_action,
                                    grasp_ok=(None if (is_hover_mismatch or is_cam2_unavail) else False),
                                    grasp_note=s2_flip.reason,
                                    placed_ok=bool(is_cam2_unavail),
                                    note=f"flip aborted ({s2_flip.error_kind}); re-surveying",
                                    has_crop=bool(inspect_jpeg),
                                    faces_seen=sorted(block_state.faces_seen),
                                    flipped=(block_state.flip_attempts > 0),
                                    flip_attempts=block_state.flip_attempts,
                                )
                                self.kit.clear_active_block()
                                if inspect_jpeg:
                                    self._block_crops[ev.seq] = inspect_jpeg
                            if self.recorder is not None:
                                self.recorder.log_skill("flip", stage=2, start_s=s2_flip_start, prompt=action.prompt)
                                self.recorder.end_cycle(success=False)
                            if is_hover_mismatch:
                                consecutive_hover_mismatches += 1
                                self._log_recovery(
                                    s2_flip.error_kind,
                                    f"cycle {cycle} flip hover mismatch #{consecutive_hover_mismatches}: {s2_flip.reason}",
                                )
                            elif is_cam2_unavail:
                                consecutive_cam2_unavail += 1
                                self._log_recovery(
                                    s2_flip.error_kind,
                                    f"cycle {cycle} flip cam2_unavailable #{consecutive_cam2_unavail}: {s2_flip.reason}",
                                )
                            else:
                                consecutive_misses += 1
                                consecutive_hover_mismatches = 0
                                consecutive_cam2_unavail = 0
                                self._log_recovery(
                                    s2_flip.error_kind,
                                    f"cycle {cycle} flip miss #{consecutive_misses}: {s2_flip.reason}",
                                )
                            if not self._post_cycle_lift(active_runner, cycle, f"post-{s2_flip.error_kind} lift"):
                                return
                            if self._stop_event.is_set() or self._estop_latched.is_set():
                                self._ensure_stopped_state(f"Stopped after {s2_flip.error_kind}")
                                return
                            if is_hover_mismatch and consecutive_hover_mismatches > max_hover_mismatch_retries:
                                self._set_state(
                                    Stage.ERROR,
                                    f"Aborted after {consecutive_hover_mismatches} consecutive hover target mismatches ({s2_flip.reason})",
                                    "",
                                    "",
                                )
                                return
                            if is_cam2_unavail and consecutive_cam2_unavail > max_hover_mismatch_retries:
                                self._set_state(
                                    Stage.ERROR,
                                    f"Aborted after {consecutive_cam2_unavail} consecutive cam2_unavailable hover acquires ({s2_flip.reason})",
                                    "",
                                    "",
                                )
                                return
                            if not is_hover_mismatch and not is_cam2_unavail and consecutive_misses > self.max_grasp_retries:
                                self._set_state(
                                    Stage.ERROR,
                                    f"Aborted after {consecutive_misses} consecutive failed picks ({s2_flip.error_kind}: {s2_flip.reason})",
                                    "",
                                    "",
                                )
                                return
                            self._set_state(
                                Stage.RECOVERING,
                                f"Cycle {cycle}: flip {s2_flip.error_kind} ({s2_flip.reason}) — re-surveying next cycle",
                                "",
                                "",
                            )
                            flip_aborted_cycle = True
                            break
                        outcome_ctrl = self._handle_stage2_failure(s2_flip)
                        if outcome_ctrl == "continue":
                            flip_aborted_cycle = True
                            break
                        return

                    self._set_state(Stage.VERIFYING, f"Cycle {cycle}: checking flip grasp & release...")
                    if s2_flip.verified_by_camera:
                        flip_grasp_ok = True
                        flip_grasp_note = f"verified by cam2 ({s2_flip.reason})"
                    else:
                        flip_grasp_ok, flip_grasp_note = self._check_stage2_grasp_width(
                            s2_flip.min_gripper_width_m, verdict.normalized_color()
                        )
                    flip_reopened_ok = self._is_stage2_reopened_ok(
                        s2_flip.last_gripper_width_m, verdict.normalized_color()
                    )
                    flip_placed_ok = bool(flip_grasp_ok and flip_reopened_ok)
                    if flip_grasp_ok and not flip_reopened_ok:
                        flip_grasp_note = (
                            f"{flip_grasp_note}; gripper did not reopen ({s2_flip.last_gripper_width_m * 1000:.1f} mm)"
                        )
                    if self.recorder is not None:
                        self.recorder.log_skill("flip", stage=2, start_s=s2_flip_start, prompt=action.prompt)

                    if not flip_placed_ok:
                        with self._lock:
                            ev = self.kit.record_outcome(
                                verdict,
                                action,
                                grasp_ok=flip_grasp_ok,
                                grasp_note=flip_grasp_note,
                                placed_ok=False,
                                note="flip grasp/release check failed",
                                has_crop=bool(inspect_jpeg),
                                faces_seen=sorted(block_state.faces_seen),
                                flipped=(block_state.flip_attempts > 0),
                                flip_attempts=block_state.flip_attempts,
                            )
                            self.kit.clear_active_block()
                            if inspect_jpeg:
                                self._block_crops[ev.seq] = inspect_jpeg
                        if self.recorder is not None:
                            self.recorder.end_cycle(success=False)
                        if not flip_grasp_ok:
                            consecutive_misses += 1
                            self._log_recovery("missed_grasp", f"miss #{consecutive_misses}: {flip_grasp_note}")
                            if consecutive_misses > self.max_grasp_retries:
                                self._set_state(
                                    Stage.ERROR,
                                    f"Aborted after {consecutive_misses} consecutive missed grasps ({flip_grasp_note})",
                                    "",
                                    "",
                                )
                                return
                        flip_aborted_cycle = True
                        break

                    block_state.flip_attempts += 1
                    block_state.picked = True
                    consecutive_misses = 0
                    consecutive_hover_mismatches = 0
                    consecutive_cam2_unavail = 0

                    if self.flip_mode == "rim":
                        # Rim ledge flip drops the flipped block back into the source bin: record flip outcome
                        # (which increments kit.flipped += 1), end cycle cleanly, and re-survey bin next cycle!
                        with self._lock:
                            ev = self.kit.record_outcome(
                                verdict,
                                action,
                                grasp_ok=flip_grasp_ok,
                                grasp_note=flip_grasp_note,
                                placed_ok=True,
                                note=f"rim ledge flipped ({self.rim_wall} wall); re-surveying bin",
                                has_crop=bool(inspect_jpeg),
                                faces_seen=sorted(block_state.faces_seen),
                                flipped=True,
                                flip_attempts=block_state.flip_attempts,
                            )
                            self.kit.clear_active_block()
                            if inspect_jpeg:
                                self._block_crops[ev.seq] = inspect_jpeg
                        if self.recorder is not None:
                            self.recorder.end_cycle(success=True)
                        if self._stop_event.is_set() or self._estop_latched.is_set():
                            self._ensure_stopped_state("Stopped during rim-flip wrap-up")
                            return
                        self._set_state(
                            Stage.VERIFYING,
                            f"Cycle {cycle}: flipped block over source bin rim ({self.rim_wall}); re-surveying next cycle",
                            "",
                        )
                        flip_completed_cycle = True
                        break

                    on_staging = True
                    with self._lock:
                        self.kit.flipped += 1

                    # Position cam2 at exact post-flip inspection hover over platform top plane (z = pad_top_z)
                    # and re-survey/re-centre on the tumbled block before re-inspection (PLAN.md §5.3).
                    prep_fn = getattr(self.fallback_runner, "prepare_post_flip_inspection", None)
                    if callable(prep_fn):
                        try:
                            prep_fn(self._stop_event, expected_color=verdict.normalized_color())
                        except Exception as exc:
                            if self.recorder is not None:
                                self.recorder.end_cycle(success=False)
                            with self._lock:
                                self.kit.clear_active_block()
                            if self._stop_event.is_set() or self._estop_latched.is_set():
                                self._set_state(Stage.STOPPED, "Stopped during post-flip hover", "", "")
                            else:
                                self.emergency_stop()
                                self._set_state(Stage.ERROR, f"Post-flip hover failed: {exc}", "", "")
                            return
                        if self._stop_event.is_set() or self._estop_latched.is_set():
                            if self.recorder is not None:
                                self.recorder.end_cycle(success=False)
                            with self._lock:
                                self.kit.clear_active_block()
                            self._set_state(Stage.STOPPED, "Stopped during post-flip hover", "", "")
                            return

                    # Re-inspect opposite face at staging_above using hold_and_inspect() (saves post-flip close-up too)
                    verdict, inspect_jpeg, action, _ = self._inspect_and_decide(
                        self.fallback_runner,
                        cycle,
                        block_state,
                        label=f"post-flip #{block_state.flip_attempts} at staging_above",
                        pass_tag=f"flip{block_state.flip_attempts}",
                        judge_dropped_override=judge_dropped,
                    )
                    if verdict is None or action is None:
                        if self.recorder is not None:
                            self.recorder.end_cycle(success=False)
                        with self._lock:
                            self.kit.clear_active_block()
                        self._ensure_stopped_state("Stopped during post-flip inspection")
                        return
                    if action.decision in (RouteDecision.FLIP, RouteDecision.KIT):
                        block_state.record_clean_face(verdict.normalized_face())
                    if action.decision == RouteDecision.SKIP:
                        # L2: Ensure post-flip RouteDecision.SKIP records outcome, ends cycle, and lifts cleanly!
                        with self._lock:
                            ev = self.kit.record_outcome(
                                verdict,
                                action,
                                grasp_ok=None,
                                grasp_note="post-flip skipped",
                                placed_ok=True,
                                has_crop=bool(inspect_jpeg),
                                faces_seen=sorted(block_state.faces_seen),
                                flipped=(block_state.flip_attempts > 0),
                                flip_attempts=block_state.flip_attempts,
                            )
                            self.kit.clear_active_block()
                            if inspect_jpeg:
                                self._block_crops[ev.seq] = inspect_jpeg
                        if self.recorder is not None:
                            self.recorder.end_cycle(success=True)
                        if self._stop_event.is_set() or self._estop_latched.is_set():
                            self._ensure_stopped_state("Stopped during post-flip skip wrap-up")
                            return
                        self._set_state(Stage.VERIFYING, f"Cycle {cycle}: post-flip skipped ({action.reason})", "")
                        if not self._post_cycle_lift(self.fallback_runner, cycle, "post-flip skip lift"):
                            return
                        if self._stop_event.is_set() or self._estop_latched.is_set():
                            self._ensure_stopped_state("Stopped after post-flip skip lift")
                            return
                        flip_aborted_cycle = True
                        break

                if flip_aborted_cycle or flip_completed_cycle:
                    continue

                # Stage 2: KIT / REJECT (either directly from source on immediate defect, or from staging pad post-flip)
                assert action.prompt is not None
                s2_start = self.recorder.mark_skill_start() if self.recorder else 0.0
                s2 = self._run_stage2_with_fallback(
                    action.prompt,
                    action.decision,
                    cycle,
                    expected_color=verdict.normalized_color(),
                    from_staging=on_staging,
                )
                if not s2.ok or s2.error_kind == "block_stuck_on_tip":
                    if self._stop_event.is_set() or self._estop_latched.is_set():
                        if self.recorder is not None:
                            self.recorder.end_cycle(success=False)
                        with self._lock:
                            self.kit.clear_active_block()
                        self._ensure_stopped_state(f"Stopped ({s2.reason})")
                        return
                    if s2.error_kind in RECOVERABLE_STAGE2_ERRORS:
                        is_hover_mismatch = s2.error_kind in ("hover_target_mismatch", "inspected_target_unpickable")
                        is_cam2_unavail = s2.error_kind == "cam2_unavailable"
                        if (
                            is_hover_mismatch
                            and self.stage1_mode == "learned"
                            and active_runner is self.runner
                            and not self._learned_stage1_disabled_for_run
                        ):
                            # #306 #5 + #307: Per-RUN scripted Stage 1 fallback after first learned hover mismatch/unpickable!
                            self._learned_stage1_disabled_for_run = True
                            self._log_recovery(
                                "stage1_scripted_fallback",
                                f"cycle {cycle}: learned Stage 1 disabled for rest of run after {s2.error_kind} "
                                f"({s2.reason}); switching to scripted Stage 1",
                            )
                        rec_action = (
                            RouteAction(
                                decision=RouteDecision.SKIP,
                                prompt=None,
                                reason=f"cam2_unavailable during hover acquire ({s2.reason})",
                                color=action.color,
                            )
                            if is_cam2_unavail
                            else action
                        )
                        with self._lock:
                            ev = self.kit.record_outcome(
                                verdict,
                                rec_action,
                                grasp_ok=(None if (is_hover_mismatch or is_cam2_unavail) else False),
                                grasp_note=s2.reason,
                                placed_ok=bool(is_cam2_unavail),
                                note=f"stage 2 recoverable failure ({s2.error_kind}); re-surveying",
                                has_crop=bool(inspect_jpeg),
                                faces_seen=sorted(block_state.faces_seen),
                                flipped=(block_state.flip_attempts > 0),
                                flip_attempts=block_state.flip_attempts,
                            )
                            self.kit.clear_active_block()
                            if inspect_jpeg:
                                self._block_crops[ev.seq] = inspect_jpeg
                        if self.recorder is not None:
                            self.recorder.log_skill("pick_place", stage=2, start_s=s2_start, prompt=action.prompt)
                            self.recorder.end_cycle(success=False)
                        if is_hover_mismatch:
                            consecutive_hover_mismatches += 1
                            self._log_recovery(
                                s2.error_kind,
                                f"cycle {cycle} hover mismatch #{consecutive_hover_mismatches}: {s2.reason}",
                            )
                        elif is_cam2_unavail:
                            consecutive_cam2_unavail += 1
                            self._log_recovery(
                                s2.error_kind,
                                f"cycle {cycle} cam2_unavailable #{consecutive_cam2_unavail}: {s2.reason}",
                            )
                        else:
                            consecutive_misses += 1
                            consecutive_hover_mismatches = 0
                            consecutive_cam2_unavail = 0
                            self._log_recovery(
                                s2.error_kind,
                                f"cycle {cycle} miss #{consecutive_misses}: {s2.reason}",
                            )
                        if not self._post_cycle_lift(active_runner, cycle, f"post-{s2.error_kind} lift"):
                            return
                        if self._stop_event.is_set() or self._estop_latched.is_set():
                            self._ensure_stopped_state(f"Stopped after {s2.error_kind}")
                            return
                        if is_hover_mismatch and consecutive_hover_mismatches > max_hover_mismatch_retries:
                            self._set_state(
                                Stage.ERROR,
                                f"Aborted after {consecutive_hover_mismatches} consecutive hover target mismatches ({s2.reason})",
                                "",
                                "",
                            )
                            return
                        if is_cam2_unavail and consecutive_cam2_unavail > max_hover_mismatch_retries:
                            self._set_state(
                                Stage.ERROR,
                                f"Aborted after {consecutive_cam2_unavail} consecutive cam2_unavailable hover acquires ({s2.reason})",
                                "",
                                "",
                            )
                            return
                        if not is_hover_mismatch and not is_cam2_unavail and consecutive_misses > self.max_grasp_retries:
                            self._set_state(
                                Stage.ERROR,
                                f"Aborted after {consecutive_misses} consecutive failed picks ({s2.error_kind}: {s2.reason})",
                                "",
                                "",
                            )
                            return
                        self._set_state(
                            Stage.RECOVERING,
                            f"Cycle {cycle}: {s2.error_kind} ({s2.reason}) — re-surveying next cycle",
                            "",
                            "",
                        )
                        continue
                    outcome_ctrl = self._handle_stage2_failure(s2)
                    if outcome_ctrl == "continue":
                        continue
                    return

                self._set_state(Stage.VERIFYING, f"Cycle {cycle}: checking grasp & gripper release...")
                if s2.verified_by_camera:
                    grasp_ok = True
                    grasp_note = f"verified by cam2 ({s2.reason})"
                else:
                    grasp_ok, grasp_note = self._check_stage2_grasp_width(
                        s2.min_gripper_width_m, verdict.normalized_color()
                    )
                reopened_ok = self._is_stage2_reopened_ok(
                    s2.last_gripper_width_m, verdict.normalized_color()
                )
                placed_ok = bool(grasp_ok and reopened_ok)
                if grasp_ok and not reopened_ok:
                    grasp_note = f"{grasp_note}; gripper did not reopen ({s2.last_gripper_width_m * 1000:.1f} mm)"

                with self._lock:
                    ev = self.kit.record_outcome(
                        verdict,
                        action,
                        grasp_ok=grasp_ok,
                        grasp_note=grasp_note,
                        placed_ok=placed_ok,
                        note="" if placed_ok else "not counted as placed (grasp/release check failed)",
                        has_crop=bool(inspect_jpeg),
                        faces_seen=sorted(block_state.faces_seen),
                        flipped=(block_state.flip_attempts > 0),
                        flip_attempts=block_state.flip_attempts,
                    )
                    self.kit.clear_active_block()
                    if inspect_jpeg:
                        self._block_crops[ev.seq] = inspect_jpeg

                if self.recorder is not None:
                    self.recorder.log_skill("pick_place", stage=2, start_s=s2_start, prompt=action.prompt)
                    self.recorder.end_cycle(success=grasp_ok)

                if not grasp_ok:
                    consecutive_misses += 1
                    self._log_recovery("missed_grasp", f"miss #{consecutive_misses}: {grasp_note}")
                    if consecutive_misses > self.max_grasp_retries:
                        self._set_state(
                            Stage.ERROR,
                            f"Aborted after {consecutive_misses} consecutive missed grasps ({grasp_note})",
                            "",
                            "",
                        )
                        return
                else:
                    consecutive_misses = 0
                    consecutive_hover_mismatches = 0
                    consecutive_cam2_unavail = 0

            with self._lock:
                self.kit.clear_active_block()
                if self.kit.is_complete():
                    self.kit.mark_try_succeeded()
                    self._stage = Stage.COMPLETE
                    self._active_prompt = ""
                    self._status_message = (
                        f"KIT COMPLETE ({self.kit.placed_total()}/{self.kit.instruction.total})! "
                        f"Rejected {self.kit.rejected}, skipped {self.kit.skipped}, recoveries {self._recoveries}."
                    )
                elif self.hover_only:
                    self._stage = Stage.STOPPED
                    self._active_prompt = ""
                    self._status_message = (
                        f"Hover-only capture complete ({self.max_cycles} cycles; stage 2 skipped)."
                    )
                else:
                    self._stage = Stage.STOPPED
                    self._active_prompt = ""
                    self._status_message = f"Reached cycle limit ({self.max_cycles}) before completing kit."
        except Exception as exc:
            self.emergency_stop()
            with self._lock:
                self.kit.clear_active_block()
            self._set_state(Stage.ERROR, f"Unhandled orchestrator error: {exc}", "", "")

    def wait(self, timeout: float | None = None) -> None:
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)

    def latest_frame(self, camera: str) -> bytes | None:
        if camera == "last_inspect":
            with self._lock:
                return self._last_inspect_jpeg
        if camera.endswith("_policy"):
            return self.policy_view_frame(camera[: -len("_policy")])
        return self.runner.capture_frame(camera, flip_180=(camera == "cam1"))

    def policy_view_frame(self, camera: str) -> bytes | None:
        """The camera as the policy sees it, for the UI: the UI's own (shared, upright) frame through the live runner's
        _as_recorded + camera-view crop (config/cameras.json). Adds no image() call on the cell."""
        import cv2

        raw = self.runner.capture_frame(camera, flip_180=(camera == "cam1"))
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR) if raw else None
        if bgr is None:
            return None
        width, height = getattr(self.runner, "policy_image_size", (640, 480))
        image = _as_recorded(bgr, width, height)
        policy_image = getattr(self.runner, "_policy_image", None)
        if callable(policy_image):  # LiveCellPolicyRunner: exactly what GR00T is fed
            image = policy_image(camera, image)
        else:  # dry run: the same crop from the same config
            from forgis.camera_view import apply_view, load_views

            view = load_views().get(camera)
            if view is not None:
                image = apply_view(image, view)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return jpeg.tobytes() if ok else None

    def block_crop(self, seq: int) -> bytes | None:
        with self._lock:
            return self._block_crops.get(seq)

    def _read_pipeline_status(self) -> dict[str, Any] | None:
        if self.pipeline_status_path is None or not self.pipeline_status_path.is_file():
            return None
        try:
            return json.loads(self.pipeline_status_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def snapshot(self) -> dict[str, Any]:
        telem = self.runner.telemetry()
        pipeline_status = self._read_pipeline_status()
        with self._lock:
            return {
                "stage": self._stage.value,
                "stage1_mode": self.stage1_mode,
                "stage2_mode": self.stage2_mode,
                "flip_mode": self.flip_mode,
                "rim_wall": self.rim_wall,
                "hover_only": self.hover_only,
                "active_stage_source": self._active_stage_source,
                "color_conditioned_stage1": self.color_conditioned_stage1,
                "running": self.is_running(),
                "estopped": self._estopped,
                "estop_latched": self._estop_latched.is_set(),
                "awaiting_recovery_confirm": self._awaiting_recovery_confirm,
                "active_prompt": self._active_prompt,
                "status_message": self._status_message,
                "recoveries": self._recoveries,
                "recovery_log": list(self._recovery_log[-10:]),
                "last_verdict": self._last_verdict,
                "last_action": self._last_action,
                "has_inspect_image": self._last_inspect_jpeg is not None,
                "demo_remaining_s": round(
                    self.demo_duration_s
                    if self._demo_started_at is None
                    else max(0.0, self.demo_duration_s - (time.time() - self._demo_started_at)),
                    1,
                ),
                "demo_timer_active": self._demo_started_at is not None,
                "telemetry": telem.to_dict(),
                "kit": self.kit.snapshot(),
                "pipeline_status": pipeline_status,
            }
