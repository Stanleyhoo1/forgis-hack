"""Two-stage autonomous kitting orchestrator for Challenge 3 (UR12e_2).

State loop per block:
  1. Stage 1 (verdict-independent): run GR00T with STAGE1_PROMPT ("approach and inspect the terminal block")
     until the arm reaches the close-up inspection pause over a block.
  2. Inspect (async during hold): keep the arm stationary (sending hold servo batches when live so the cell's
     1 s servo timeout never triggers) while running Inspector.inspect() on a fresh full-res cam2 frame.
  3. Gate: KitStateManager applies the recall-biased rule (intact & confidence >= threshold & colour needed -> KIT;
     intact & quota full -> SKIP; defective / low-confidence / unknown -> REJECT).
  4. Stage 2 (verdict-conditioned): run GR00T with the canonical Stage-2 prompt to pick and place into the kit tray
     or reject bin, checking Robotiq 2F-140 gripper width (~20 mm held vs 14.8 mm empty close) for grasp recovery.
  5. Repeat until the 5-block kit is complete, operator stops, or E-STOP fires.
"""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol

import numpy as np

from forgis.inspector import Inspector, MockInspector
from forgis.kit_state import (
    STAGE1_PROMPT,
    InspectionVerdict,
    KitStateManager,
    RouteAction,
    RouteDecision,
    check_grasp_width,
)

# Gripper normalization matching episode.json / read_episode.py on UR12e_2 (POS 255 -> 0.0 m, open -> 0.140 m).
DEFAULT_EPISODE_OPEN_M = 0.140
DEFAULT_EPISODE_CLOSED_M = 0.0
DEFAULT_DEMO_DURATION_S = 600.0  # 10-minute live demo clock


class Stage(str, Enum):
    IDLE = "idle"
    HOMING = "homing"
    STAGE1_APPROACH = "stage1_approach"
    INSPECTING = "inspecting"
    STAGE2_PLACE = "stage2_place"
    VERIFYING = "verifying"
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


@dataclass
class RobotTelemetry:
    connected: bool = False
    mode: str = "dry-run"
    joints_deg: list[float] = field(default_factory=lambda: [-90.0, -90.0, 90.0, -90.0, -90.0, 0.0])
    tcp_pose: list[float] = field(default_factory=lambda: [-0.19, 0.68, 0.46, 0.0, 0.0, 0.0, 1.0])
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
    """Generate a clean synthetic camera JPEG for offline dry-run UI previews."""
    try:
        import cv2
    except ImportError:
        return b""
    w, h = 640, 480
    img = np.full((h, w, 3), (24, 28, 36), dtype=np.uint8)
    # Draw subtle grid
    for x in range(0, w, 40):
        cv2.line(img, (x, 0), (x, h), (35, 42, 54), 1)
    for y in range(0, h, 40):
        cv2.line(img, (0, y), (w, y), (35, 42, 54), 1)

    if camera == "cam2":
        # Draw simulated terminal block in center of wrist view
        palette = {"blue": (210, 110, 35), "black": (42, 44, 48), "beige": (150, 195, 220)}
        bgr = palette.get(color_hint or "", (90, 105, 125))
        cv2.rectangle(img, (215, 165), (425, 315), bgr, -1)
        cv2.rectangle(img, (215, 165), (425, 315), (220, 225, 235), 2)
        cv2.circle(img, (275, 240), 16, (185, 190, 200), -1)
        cv2.circle(img, (365, 240), 16, (185, 190, 200), -1)
        # Inspection ROI box
        cv2.rectangle(img, (150, 110), (490, 370), (60, 200, 140), 2)
        title = "DRY-RUN cam2 (WRIST / INSPECTION)"
    else:
        # Overview of the 3 bins (source grey, kit green, reject blue)
        cv2.rectangle(img, (50, 150), (300, 380), (95, 100, 108), 2)
        cv2.putText(img, "SOURCE BIN", (95, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (185, 190, 200), 1)
        cv2.rectangle(img, (350, 150), (590, 255), (65, 185, 115), 2)
        cv2.putText(img, "KIT BIN", (415, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (115, 230, 155), 1)
        cv2.rectangle(img, (350, 275), (590, 380), (75, 110, 235), 2)
        cv2.putText(img, "REJECT BIN", (400, 405), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (130, 165, 255), 1)
        title = "DRY-RUN cam1 (FIXED OVERVIEW, UPRIGHT)"

    cv2.putText(img, title, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 240, 248), 2)
    cv2.putText(img, subtitle[:68], (18, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (145, 205, 255), 1)
    cv2.putText(img, time.strftime("%H:%M:%S"), (525, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 170, 185), 1)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return enc.tobytes() if ok else b""


class DryRunPolicyRunner:
    """Offline simulated runner for testing the state machine, retries, E-stop, and Operator UI without hardware."""

    def __init__(self, step_delay_s: float = 0.35, miss_grasp_indices: set[int] | None = None) -> None:
        self.step_delay_s = float(step_delay_s)
        self.miss_grasp_indices = set(miss_grasp_indices or ())
        self._pick_count = 0
        self._subtitle = "idle at home"
        self._color_hint: str | None = None
        self._telemetry = RobotTelemetry(connected=False, mode="dry-run")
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
            self._telemetry.joints_deg = [-90.0, -90.0, 90.0, -90.0, -90.0, 0.0]
            self._telemetry.tcp_pose = [-0.19, 0.68, 0.46, 0.0, 0.0, 0.0, 1.0]
            self._telemetry.gripper_width_mm = 138.4
            self._telemetry.mode = "dry-run (home)"
            self._subtitle = "at home pose"
        return "dry-run: moved to home"

    def run_stage1(self, prompt: str, stop_event: threading.Event) -> StageResult:
        t0 = time.monotonic()
        with self._lock:
            self._subtitle = f"stage 1: {prompt}"
            self._telemetry.mode = "dry-run (servo stage 1)"
            self._telemetry.gripper_width_mm = 138.4
        if not self._sleep_interruptible(self.step_delay_s, stop_event):
            return StageResult(ok=False, reason="stopped during stage 1", elapsed_s=time.monotonic() - t0)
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
            self._subtitle = f"verdict: {verdict.color} intact={verdict.intact} ({verdict.confidence:.2f})"
        frame = self.capture_frame("cam2") or frame
        return verdict, frame

    def run_stage2(self, prompt: str, decision: RouteDecision, stop_event: threading.Event) -> StageResult:
        t0 = time.monotonic()
        idx = self._pick_count
        self._pick_count += 1
        with self._lock:
            self._subtitle = f"stage 2 ({decision.value}): {prompt}"
            self._telemetry.mode = f"dry-run (servo stage 2 -> {decision.value})"
        if not self._sleep_interruptible(self.step_delay_s, stop_event):
            return StageResult(ok=False, reason="stopped during stage 2", elapsed_s=time.monotonic() - t0)
        missed = idx in self.miss_grasp_indices
        held_width_m = 0.0148 if missed else 0.0205
        with self._lock:
            self._telemetry.gripper_width_mm = held_width_m * 1000.0
        if not self._sleep_interruptible(self.step_delay_s * 0.5, stop_event):
            return StageResult(ok=False, reason="stopped during place", elapsed_s=time.monotonic() - t0)
        with self._lock:
            self._telemetry.gripper_width_mm = 138.4
        return StageResult(
            ok=True,
            reason="simulated place complete",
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
    """Asynchronous gripper command thread (matches example_scripts/policy_loop.py).

    gripper_move() blocks until fingers stop, which would stall the 1 s servo horizon if called inline.
    Latest requested width wins; requests within 1 mm of the last command are skipped.
    """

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


class LiveCellPolicyRunner:
    """Connects the orchestrator to UR12e_2 via forgis.cell and a pluggable GR00T policy callable.

    Policy callable signature (compatible with Workstream B's GR00T client):
        policy_fn(obs: dict, task: str) -> tuple[np.ndarray, float | None]
      where obs has {"position": (6,), "gripper": float (0 open..1 closed), "images": {"cam1": bgr, "cam2": bgr}},
      and returns (joint_targets (T, 6) in rad, gripper_action_0_to_1 or None).

    During hold_and_inspect(), runs the VLM inspector on a background thread while continuously sending
    stationary hold servo batches so UR12e_2's 1 s servo timeout never drops servo mode.
    While servoing, live UI camera/telemetry reads are served from cached frames so the browser never adds
    extra RPC latency to the control loop.
    """

    def __init__(
        self,
        cell: Any,
        policy_fn: Callable[[dict[str, Any], str], tuple[np.ndarray, float | None]] | None = None,
        cam_cells: dict[str, Any] | None = None,
        step_s: float = 1.0 / 15.0,
        every_s: float = 0.5,
        stage_timeout_s: float = 18.0,
        still_rad_s: float = 0.025,
        still_hold_s: float = 0.6,
        gripper_open_m: float = DEFAULT_EPISODE_OPEN_M,
        gripper_closed_m: float = DEFAULT_EPISODE_CLOSED_M,
        gripper_force_n: float = 20.0,
        policy_image_size: tuple[int, int] = (640, 480),
    ) -> None:
        self.cell = cell
        self.policy_fn = policy_fn
        # Optional separate Cell handles per camera so cam1 and cam2 can be fetched in parallel over Wi-Fi.
        self.cam_cells: dict[str, Any] = dict(cam_cells or {})
        self._cam_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cam-fetch") if self.cam_cells else None
        self.step_s = float(step_s)
        self.every_s = float(every_s)
        self.stage_timeout_s = float(stage_timeout_s)
        self.still_rad_s = float(still_rad_s)
        self.still_hold_s = float(still_hold_s)
        self.gripper_open_m = float(gripper_open_m)
        self.gripper_closed_m = float(gripper_closed_m)
        self.gripper_force_n = float(gripper_force_n)
        self.policy_image_size = policy_image_size
        self._caps: dict[str, Any] | None = None
        self._last_telemetry = RobotTelemetry(connected=True, mode="connecting")
        self._cell_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cached_frames: dict[str, bytes] = {}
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

    def capture_frame(self, camera: str, flip_180: bool = False) -> bytes | None:
        if self._servoing:
            with self._cache_lock:
                cached = self._cached_frames.get(camera)
            if cached:
                return _flip_jpeg_180(cached) if flip_180 else cached
            return None
        try:
            with self._cell_lock:
                data = self.cell.image(camera)
            if data:
                with self._cache_lock:
                    self._cached_frames[camera] = data
            if flip_180 and data:
                return _flip_jpeg_180(data)
            return data
        except Exception:
            return None

    def go_home(self) -> str:
        from forgis.cell import go_home as safe_go_home

        with self._cell_lock:
            res = safe_go_home(self.cell, verbose=False)
        return f"moved to home ({[round(v, 1) for v in res.get('final_deg') or []]} deg)"

    def _observe_for_policy(self) -> tuple[dict[str, Any], float | None]:
        import cv2

        at = time.monotonic()
        if self._cam_pool is not None and "cam1" in self.cam_cells and "cam2" in self.cam_cells:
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
        with self._cache_lock:
            if raw1:
                self._cached_frames["cam1"] = raw1
            if raw2:
                self._cached_frames["cam2"] = raw2
            self._last_telemetry = RobotTelemetry(
                connected=True,
                mode=str(st.get("mode", "servo")),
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
                imgs[cam] = _as_recorded(bgr, w, h)
        obs = {
            "at": at,
            "position": np.asarray(st["position"], dtype=np.float64),
            "gripper": self._action_from_width(width_m),
            "gripper_width_m": width_m,
            "images": imgs,
        }
        return obs, width_m

    def _run_servo_loop(
        self, prompt: str, stop_event: threading.Event, stop_on_pause: bool
    ) -> StageResult:
        if self.policy_fn is None:
            return StageResult(
                ok=False,
                reason="no GR00T policy_fn configured (connect a policy client or run with --dry-run)",
            )
        caps = self._caps_cached()
        low = np.asarray(caps["joint_min"], dtype=np.float64)
        high = np.asarray(caps["joint_max"], dtype=np.float64)
        t0 = time.monotonic()
        still_since: float | None = None
        start_pos: np.ndarray | None = None
        min_width: float | None = None
        last_width: float | None = None
        steps = 0
        gripper = _GripperWorker(self.cell, force=self.gripper_force_n)
        self._servoing = True
        try:
            while not stop_event.is_set() and (time.monotonic() - t0) < self.stage_timeout_s:
                obs, width_m = self._observe_for_policy()
                if width_m is not None:
                    last_width = width_m
                    min_width = width_m if min_width is None else min(min_width, width_m)
                if start_pos is None:
                    start_pos = obs["position"].copy()

                targets, grip_act = self.policy_fn(obs, prompt)
                targets = np.asarray(targets, dtype=np.float64)
                elapsed = time.monotonic() - obs["at"]

                times, positions = [], []
                for idx, row in enumerate(targets):
                    t_rel = (idx + 1) * self.step_s - elapsed
                    if t_rel <= 0.02:
                        continue
                    clamped = np.clip(row, low, high)
                    times.append(round(t_rel, 4))
                    positions.append(clamped.tolist())
                if times:
                    with self._cell_lock:
                        self.cell.servo(times, positions)
                if grip_act is not None:
                    gripper.ask(self._width_from_action(grip_act))
                steps += 1

                if stop_on_pause and len(targets) > 0:
                    disp = float(np.max(np.abs(obs["position"] - start_pos)))
                    cmd_speed = float(np.max(np.abs(targets[0] - obs["position"]))) / self.step_s
                    if disp >= 0.05 and cmd_speed < self.still_rad_s:
                        still_since = still_since or time.monotonic()
                        if time.monotonic() - still_since >= self.still_hold_s:
                            return StageResult(
                                ok=True,
                                reason="inspection pause reached",
                                min_gripper_width_m=min_width,
                                last_gripper_width_m=last_width,
                                steps=steps,
                                elapsed_s=time.monotonic() - t0,
                            )
                    else:
                        still_since = None

                time.sleep(max(0.0, self.every_s - (time.monotonic() - obs["at"])))
        except Exception as exc:
            self.emergency_stop()
            return StageResult(ok=False, reason=f"servo error: {exc}", steps=steps, elapsed_s=time.monotonic() - t0)
        finally:
            self._servoing = False
            gripper.close()

        if stop_event.is_set():
            try:
                with self._cell_lock:
                    self.cell.servo_stop()
            except Exception:
                pass
            return StageResult(ok=False, reason="stopped by operator", steps=steps, elapsed_s=time.monotonic() - t0)

        return StageResult(
            ok=not stop_on_pause,
            reason="stage timeout reached" if stop_on_pause else "stage 2 horizon complete",
            min_gripper_width_m=min_width,
            last_gripper_width_m=last_width,
            steps=steps,
            elapsed_s=time.monotonic() - t0,
        )

    def run_stage1(self, prompt: str, stop_event: threading.Event) -> StageResult:
        return self._run_servo_loop(prompt, stop_event, stop_on_pause=True)

    def hold_and_inspect(
        self, stop_event: threading.Event, inspect_fn: Callable[[bytes], InspectionVerdict]
    ) -> tuple[InspectionVerdict, bytes | None]:
        """Capture full-res cam2 and run VLM inspection asynchronously while holding the arm still."""
        frame = self.capture_frame("cam2", flip_180=False) or b""
        with self._cell_lock:
            hold_pos = list(self.cell.state()["position"])
        self._servoing = True
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut: Future[InspectionVerdict] = pool.submit(inspect_fn, frame)
                while not fut.done() and not stop_event.is_set():
                    try:
                        # Send stationary 1.5 s hold batch so servo mode stays alive past the cell's 1.0 s timeout.
                        times = [round((k + 1) * self.step_s, 4) for k in range(22)]
                        with self._cell_lock:
                            self.cell.servo(times, [hold_pos] * len(times))
                    except Exception:
                        pass
                    time.sleep(0.35)
                if stop_event.is_set():
                    return (
                        InspectionVerdict(None, False, 0.0, "stopped during inspection", "aborted", 0.0),
                        frame,
                    )
                return fut.result(), frame
        finally:
            self._servoing = False

    def run_stage2(self, prompt: str, decision: RouteDecision, stop_event: threading.Event) -> StageResult:
        res = self._run_servo_loop(prompt, stop_event, stop_on_pause=False)
        try:
            with self._cell_lock:
                self.cell.servo_stop()
        except Exception:
            pass
        return res

    def emergency_stop(self) -> str:
        msgs = []
        for fn_name in ("servo_stop", "stop"):
            try:
                with self._cell_lock:
                    msgs.append(f"{fn_name}={getattr(self.cell, fn_name)()}")
            except Exception as exc:
                msgs.append(f"{fn_name}=err({type(exc).__name__})")
        return "; ".join(msgs)


class KittingOrchestrator:
    """Thread-safe controller owning KitStateManager, PolicyRunner, Inspector, and demo clock."""

    def __init__(
        self,
        runner: PolicyRunner,
        inspector: Inspector | None = None,
        instruction: str = "2 blue, 2 black, 1 beige",
        min_confidence: float = 0.85,
        max_cycles: int = 30,
        max_grasp_retries: int = 2,
        demo_duration_s: float = DEFAULT_DEMO_DURATION_S,
        auto_home_on_start: bool = False,
    ) -> None:
        self.runner = runner
        self.inspector: Inspector = inspector or MockInspector()
        self.kit = KitStateManager(instruction=instruction, min_confidence=min_confidence)
        self.max_cycles = int(max_cycles)
        self.max_grasp_retries = int(max_grasp_retries)
        self.demo_duration_s = float(demo_duration_s)
        self.auto_home_on_start = bool(auto_home_on_start)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stage: Stage = Stage.IDLE
        self._active_prompt: str = ""
        self._status_message: str = "Ready"
        self._last_verdict: dict[str, Any] | None = None
        self._last_action: dict[str, Any] | None = None
        self._last_inspect_jpeg: bytes | None = None
        self._demo_started_at: float | None = None
        self._estopped: bool = False

    def is_running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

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
        with self._lock:
            self.kit.reset_run()
            self._stage = Stage.IDLE
            self._active_prompt = ""
            self._last_verdict = None
            self._last_action = None
            self._last_inspect_jpeg = None
            self._status_message = "Run reset; ready for next try"
            self._estopped = False

    def go_home(self) -> str:
        if self.is_running():
            raise RuntimeError("Cannot go home while a run is active; stop first.")
        with self._lock:
            self._stage = Stage.HOMING
            self._status_message = "Moving to home pose..."
        try:
            msg = self.runner.go_home()
            with self._lock:
                self._stage = Stage.IDLE
                self._status_message = msg
            return msg
        except Exception as exc:
            with self._lock:
                self._stage = Stage.ERROR
                self._status_message = f"Go home failed: {exc}"
            raise

    def start(self) -> bool:
        with self._lock:
            if self.is_running():
                return False
            if self.kit.is_complete():
                self.kit.reset_run()
            self._stop_event.clear()
            self._estopped = False
            if self._demo_started_at is None:
                self._demo_started_at = time.time()
            self.kit.begin_try()
            self._stage = Stage.STAGE1_APPROACH
            self._status_message = f"Starting try #{self.kit.tries}..."
            self._thread = threading.Thread(target=self._run_loop, name="kitting-orchestrator", daemon=True)
            self._thread.start()
            return True

    def stop(self) -> str:
        """Soft stop: signal the loop to stop cleanly."""
        self._stop_event.set()
        with self._lock:
            if self._stage not in (Stage.COMPLETE, Stage.ERROR):
                self._stage = Stage.STOPPED
            self._status_message = "Stop requested"
        return "stop requested"

    def emergency_stop(self) -> str:
        """Hard E-STOP: signal loop and immediately invoke cell.servo_stop() + cell.stop()."""
        self._stop_event.set()
        hw_msg = self.runner.emergency_stop()
        with self._lock:
            self._estopped = True
            self._stage = Stage.STOPPED
            self._active_prompt = ""
            self._status_message = f"E-STOP TRIGGERED ({hw_msg})"
        return hw_msg

    def _set_state(self, stage: Stage, message: str, prompt: str | None = None) -> None:
        with self._lock:
            self._stage = stage
            self._status_message = message
            if prompt is not None:
                self._active_prompt = prompt

    def _run_loop(self) -> None:
        try:
            if self.auto_home_on_start:
                self._set_state(Stage.HOMING, "Homing before run...", "")
                self.runner.go_home()

            consecutive_misses = 0
            for cycle in range(1, self.max_cycles + 1):
                if self._stop_event.is_set():
                    self._set_state(Stage.STOPPED, "Stopped by operator", "")
                    return
                if self.kit.is_complete():
                    break

                # Stage 1: verdict-independent approach to inspection pause
                self._set_state(Stage.STAGE1_APPROACH, f"Cycle {cycle}: approaching block for inspection", STAGE1_PROMPT)
                s1 = self.runner.run_stage1(STAGE1_PROMPT, self._stop_event)
                if not s1.ok:
                    if self._stop_event.is_set():
                        self._set_state(Stage.STOPPED, f"Stopped ({s1.reason})", "")
                        return
                    self._set_state(Stage.ERROR, f"Stage 1 failed: {s1.reason}", "")
                    return

                # Inspection during stationary hold
                self._set_state(Stage.INSPECTING, f"Cycle {cycle}: inspecting cam2 close-up (Cosmos Reason 2)...")
                verdict, inspect_jpeg = self.runner.hold_and_inspect(self._stop_event, self.inspector.inspect)
                if self._stop_event.is_set():
                    self._set_state(Stage.STOPPED, "Stopped during inspection", "")
                    return

                with self._lock:
                    action: RouteAction = self.kit.decide(verdict)
                    self._last_verdict = verdict.to_dict()
                    self._last_action = action.to_dict()
                    if inspect_jpeg:
                        self._last_inspect_jpeg = inspect_jpeg

                if action.decision == RouteDecision.SKIP:
                    with self._lock:
                        self.kit.record_outcome(verdict, action, grasp_ok=None, grasp_note="skipped", placed_ok=True)
                    self._set_state(Stage.VERIFYING, f"Cycle {cycle}: skipped ({action.reason})", "")
                    continue

                # Stage 2: verdict-conditioned pick & place
                assert action.prompt is not None
                self._set_state(
                    Stage.STAGE2_PLACE,
                    f"Cycle {cycle}: routing to {action.decision.value.upper()} ({action.reason})",
                    action.prompt,
                )
                s2 = self.runner.run_stage2(action.prompt, action.decision, self._stop_event)
                if not s2.ok:
                    if self._stop_event.is_set():
                        self._set_state(Stage.STOPPED, f"Stopped ({s2.reason})", "")
                        return
                    self._set_state(Stage.ERROR, f"Stage 2 failed: {s2.reason}", "")
                    return

                # Grasp verification via calibrated 2F-140 width threshold
                self._set_state(Stage.VERIFYING, f"Cycle {cycle}: checking grasp & kit count...")
                grasp_ok, grasp_note = check_grasp_width(s2.min_gripper_width_m)
                with self._lock:
                    self.kit.record_outcome(
                        verdict,
                        action,
                        grasp_ok=grasp_ok,
                        grasp_note=grasp_note,
                        placed_ok=grasp_ok,
                        note="" if grasp_ok else "retrying after missed grasp",
                    )

                if not grasp_ok:
                    consecutive_misses += 1
                    if consecutive_misses > self.max_grasp_retries:
                        self._set_state(
                            Stage.ERROR,
                            f"Aborted after {consecutive_misses} consecutive missed grasps ({grasp_note})",
                            "",
                        )
                        return
                else:
                    consecutive_misses = 0

            with self._lock:
                if self.kit.is_complete():
                    self.kit.mark_try_succeeded()
                    self._stage = Stage.COMPLETE
                    self._active_prompt = ""
                    self._status_message = (
                        f"KIT COMPLETE ({self.kit.placed_total()}/{self.kit.instruction.total})! "
                        f"Rejected {self.kit.rejected}, skipped {self.kit.skipped}."
                    )
                else:
                    self._stage = Stage.STOPPED
                    self._active_prompt = ""
                    self._status_message = f"Reached cycle limit ({self.max_cycles}) before completing kit."
        except Exception as exc:
            self.runner.emergency_stop()
            self._set_state(Stage.ERROR, f"Unhandled orchestrator error: {exc}", "")

    def wait(self, timeout: float | None = None) -> None:
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)

    def latest_frame(self, camera: str) -> bytes | None:
        if camera == "last_inspect":
            with self._lock:
                return self._last_inspect_jpeg
        return self.runner.capture_frame(camera, flip_180=(camera == "cam1"))

    def snapshot(self) -> dict[str, Any]:
        telem = self.runner.telemetry()
        with self._lock:
            return {
                "stage": self._stage.value,
                "running": self.is_running(),
                "estopped": self._estopped,
                "active_prompt": self._active_prompt,
                "status_message": self._status_message,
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
            }
