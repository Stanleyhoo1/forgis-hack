"""Calibrated fisheye pixel-to-base projection, block detection, and scripted top-down fallback picker.

Uses Yubo's calibrated config/calibration/cam2.json (OpenCV cv2.fisheye.* with D = [k1..k4] and tcp_T_camera,
table surface at z = +0.0035 m in base frame) to:
  1. Undistort cam2 pixels at any resolution (2048x1536, 1024x768, 640x480) and intersect rays with the bin floor.
  2. Detect blue / black / beige terminal block candidates in the source bin (excluding blown-out glare and
     staying inside the calibrated ~900 px radius).
  3. Implement the PolicyRunner protocol (FallbackPolicyRunner) so KittingOrchestrator and Operator UI can run
     a safe top-down move_l fallback if the learned VLA policy isn't ready yet.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from forgis.inspector import repair_torn_rows
from forgis.kit_state import InspectionVerdict, RouteDecision
from forgis.orchestrator import (
    RobotTelemetry,
    StageResult,
    _flip_jpeg_180,
)

ROOT = Path(__file__).resolve().parents[1]
CAM2_CALIB_PATH = ROOT / "config" / "calibration" / "cam2.json"
FLOOR_CONFIG_PATH = ROOT / "config" / "floor.json"
GRIPPER_CONFIG_PATH = ROOT / "config" / "gripper.json"
DEFAULT_TABLE_Z_M = 0.0035  # from cam2.json _about (table top near boards)
VALID_RADIUS_FULLRES_PX = 900.0


@dataclass(frozen=True)
class FloorConfig:
    """Bin-floor plane height in UR12e base frame (loaded from config/floor.json when available)."""

    bin_floor_z_m: float = DEFAULT_TABLE_Z_M + 0.005
    table_z_m: float = DEFAULT_TABLE_Z_M
    source: str = "default"

    @classmethod
    def load(cls, path: Path | str = FLOOR_CONFIG_PATH) -> "FloorConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        table_z = float(data.get("table_z_m", DEFAULT_TABLE_Z_M))
        for key in ("bin_floor_z_m", "source_bin_floor_z_m", "floor_z_m", "z_m"):
            if key in data and data[key] is not None:
                return cls(bin_floor_z_m=float(data[key]), table_z_m=table_z, source=str(p))
        if "plane" in data and isinstance(data["plane"], dict) and "z_m" in data["plane"]:
            return cls(bin_floor_z_m=float(data["plane"]["z_m"]), table_z_m=table_z, source=str(p))
        return cls(bin_floor_z_m=table_z + 0.005, table_z_m=table_z, source=str(p))


@dataclass(frozen=True)
class GripperCalibration:
    """Robotiq 2F-140 width & fingertip-rise calibration (loaded from config/gripper.json when available).

    On a 2F-140 parallel linkage, open fingertips sit up to ~23 mm higher than closed fingertips; when descending
    with fingers open and then closing to grasp a 5-6 mm block, the tips sweep downward by fingertip_drop_on_close_m.
    """

    empty_close_m: float = 0.0148
    open_width_m: float = 0.1384
    fingertip_drop_on_close_m: float = 0.023  # conservative default until config/gripper.json specifies measured curve
    source: str = "default"

    @classmethod
    def load(cls, path: Path | str = GRIPPER_CONFIG_PATH) -> "GripperCalibration":
        p = Path(path)
        if not p.is_file():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        empty_close = float(data.get("empty_close_m", data.get("closed_width_m", 0.0148)))
        open_width = float(data.get("open_width_m", 0.1384))
        drop = 0.023
        for key in ("fingertip_drop_on_close_m", "fingertip_rise_m", "tip_rise_open_m", "max_tip_rise_m"):
            if key in data and data[key] is not None:
                drop = float(data[key])
                break
        return cls(
            empty_close_m=empty_close,
            open_width_m=open_width,
            fingertip_drop_on_close_m=max(0.0, drop),
            source=str(p),
        )


def quat_xyzw_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion (qx, qy, qz, qw) to a 3x3 rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def pose_to_matrix(tcp_pose: list[float] | np.ndarray) -> np.ndarray:
    """Convert cell tcp_pose [x, y, z, qx, qy, qz, qw] to a 4x4 base_T_tcp matrix."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_rotmat(tcp_pose[3], tcp_pose[4], tcp_pose[5], tcp_pose[6])
    T[:3, 3] = [tcp_pose[0], tcp_pose[1], tcp_pose[2]]
    return T


@dataclass(frozen=True)
class FisheyeCalibration:
    image_size: tuple[int, int]  # (width, height) of calibration images (2048, 1536)
    K: np.ndarray                # (3, 3)
    D: np.ndarray                # (4,)
    tcp_T_camera: np.ndarray     # (4, 4)

    @classmethod
    def load(cls, path: Path | str = CAM2_CALIB_PATH) -> "FisheyeCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("model") != "fisheye":
            raise ValueError(f"Expected fisheye calibration model in {path}, got {data.get('model')!r}")
        return cls(
            image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
            K=np.asarray(data["K"], dtype=np.float64),
            D=np.asarray(data["D"], dtype=np.float64).reshape(4),
            tcp_T_camera=np.asarray(data["hand_eye"]["tcp_T_camera"], dtype=np.float64),
        )

    def scaled_K(self, width: int, height: int) -> np.ndarray:
        """Scale full-res K to (width, height) using Yubo's exact formula: c' = (c + 0.5)/s - 0.5."""
        sx = self.image_size[0] / float(width)
        sy = self.image_size[1] / float(height)
        K = self.K.copy()
        K[0, 0] /= sx
        K[1, 1] /= sy
        K[0, 2] = (K[0, 2] + 0.5) / sx - 0.5
        K[1, 2] = (K[1, 2] + 0.5) / sy - 0.5
        return K

    def within_valid_radius(self, u: float, v: float, width: int, height: int) -> bool:
        """True if pixel (u, v) falls inside the calibrated ~900 px full-res radius from image center."""
        sx = self.image_size[0] / float(width)
        sy = self.image_size[1] / float(height)
        du = (u - width / 2.0) * sx
        dv = (v - height / 2.0) * sy
        return math.hypot(du, dv) <= VALID_RADIUS_FULLRES_PX

    def pixel_to_camera_ray(self, u: float, v: float, width: int, height: int) -> np.ndarray:
        """Return unit 3D ray in camera optical frame (+x right, +y down, +z forward) via cv2.fisheye."""
        K = self.scaled_K(width, height)
        pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
        undist = cv2.fisheye.undistortPoints(pts, K, self.D)
        xn, yn = float(undist[0, 0, 0]), float(undist[0, 0, 1])
        ray = np.array([xn, yn, 1.0], dtype=np.float64)
        return ray / np.linalg.norm(ray)

    def pixel_to_plane_base(
        self,
        u: float,
        v: float,
        width: int,
        height: int,
        tcp_pose: list[float] | np.ndarray,
        plane_z_m: float = DEFAULT_TABLE_Z_M,
    ) -> np.ndarray | None:
        """Intersect calibrated cam2 pixel ray with horizontal plane z = plane_z_m in UR12e base frame."""
        base_T_cam = pose_to_matrix(tcp_pose) @ self.tcp_T_camera
        origin = base_T_cam[:3, 3]
        d_cam = self.pixel_to_camera_ray(u, v, width, height)
        d_base = base_T_cam[:3, :3] @ d_cam
        if d_base[2] >= -1e-4:
            return None  # ray points parallel or upward away from table
        t = (plane_z_m - origin[2]) / d_base[2]
        if t <= 0.0:
            return None
        return origin + t * d_base


@dataclass(frozen=True)
class BlockDetection:
    color: str
    u: float
    v: float
    area_px: float
    angle_deg: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)


def detect_blocks(
    bgr: np.ndarray,
    roi: tuple[float, float, float, float] = (0.12, 0.08, 0.88, 0.80),
    min_area_frac: float = 0.0012,
    max_area_frac: float = 0.09,
    calib: FisheyeCalibration | None = None,
) -> list[BlockDetection]:
    """Detect blue / black / beige terminal block blobs inside a normalized image ROI (x0, y0, x1, y1).

    Default ROI trims the bottom 20% where Robotiq 2F-140 fingers sit in cam2 and the far edges.
    Returns detections sorted by proximity to ROI center (closest candidate first).
    """
    if bgr is None or bgr.size == 0:
        return []
    h, w = bgr.shape[:2]
    x0, y0 = max(0, int(roi[0] * w)), max(0, int(roi[1] * h))
    x1, y1 = min(w, int(roi[2] * w)), min(h, int(roi[3] * h))
    if x1 <= x0 or y1 <= y0:
        return []

    crop = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ch, cs, cv_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    glare = (cv_ > 248) & (cs < 25)

    masks = {
        "blue": ((ch >= 92) & (ch <= 138) & (cs >= 55) & (cv_ >= 35) & ~glare),
        "black": ((cv_ <= 68) & (cs <= 120) & ~glare),
        "beige": ((ch >= 10) & (ch <= 38) & (cs >= 22) & (cs <= 135) & (cv_ >= 115) & (cv_ <= 246) & ~glare),
    }

    total_px = float(w * h)
    min_area = max(30.0, min_area_frac * total_px)
    max_area = max_area_frac * total_px
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    detections: list[BlockDetection] = []

    for color, m in masks.items():
        bin_mask = (m.astype(np.uint8) * 255)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if not (min_area <= area <= max_area):
                continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (rw, rh), angle = rect
            u, v = float(cx + x0), float(cy + y0)
            if calib is not None and not calib.within_valid_radius(u, v, w, h):
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            detections.append(
                BlockDetection(
                    color=color,
                    u=u,
                    v=v,
                    area_px=area,
                    angle_deg=float(angle if rw >= rh else angle + 90.0),
                    bbox=(bx + x0, by + y0, bw, bh),
                )
            )

    cx_mid, cy_mid = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    detections.sort(key=lambda d: math.hypot(d.u - cx_mid, d.v - cy_mid))
    return detections


@dataclass(frozen=True)
class WorkspaceBox:
    """Hard safety box in UR12e base frame (m); FallbackPolicyRunner refuses moves outside it."""

    x_min: float = -0.75
    x_max: float = 0.25
    y_min: float = 0.25
    y_max: float = 1.05
    z_min: float = 0.015  # 11.5 mm above table (+3.5 mm) to protect gripper fingers
    z_max: float = 0.70

    def contains(self, xyz: np.ndarray | list[float]) -> bool:
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        return (
            self.x_min <= x <= self.x_max
            and self.y_min <= y <= self.y_max
            and self.z_min <= z <= self.z_max
        )


class FallbackPolicyRunner:
    """Scripted top-down pick-and-place fallback using calibrated cam2.json + move_l + named poses.

    Implements the same PolicyRunner protocol as LiveCellPolicyRunner / DryRunPolicyRunner so it drops straight
    into KittingOrchestrator and scripts/operator_ui.py (--fallback).

    Requires named poses in config/poses.json: 'home' (required), plus 'source_above', 'kit_above', 'reject_above'
    (configurable via constructor; falls back to 'home' for scanning if 'source_above' isn't saved yet).
    """

    def __init__(
        self,
        cell: Any,
        calib: FisheyeCalibration | None = None,
        floor: FloorConfig | None = None,
        gripper_calib: GripperCalibration | None = None,
        workspace: WorkspaceBox | None = None,
        bin_floor_z_m: float | None = None,
        grasp_z_offset_m: float = 0.012,
        min_floor_clearance_m: float = 0.004,
        inspect_height_m: float = 0.14,
        approach_height_m: float = 0.12,
        safe_transit_z_m: float = 0.28,
        move_l_speed: float = 0.06,
        move_j_speed: float = 0.15,
        source_pose: str = "source_above",
        kit_pose: str = "kit_above",
        reject_pose: str = "reject_above",
        gripper_force_n: float = 20.0,
        dry_run_motions: bool = False,
    ) -> None:
        self.cell = cell
        self.calib = calib or FisheyeCalibration.load()
        self.floor = floor or FloorConfig.load()
        self.gripper_calib = gripper_calib or GripperCalibration.load()
        self.workspace = workspace or WorkspaceBox()
        self.bin_floor_z_m = float(self.floor.bin_floor_z_m if bin_floor_z_m is None else bin_floor_z_m)
        self.grasp_z_offset_m = float(grasp_z_offset_m)
        self.min_floor_clearance_m = float(min_floor_clearance_m)
        self.inspect_height_m = float(inspect_height_m)
        self.approach_height_m = float(approach_height_m)
        self.safe_transit_z_m = float(safe_transit_z_m)
        self.move_l_speed = float(move_l_speed)
        self.move_j_speed = float(move_j_speed)
        self.source_pose = source_pose
        self.kit_pose = kit_pose
        self.reject_pose = reject_pose
        self.gripper_force_n = float(gripper_force_n)
        self.dry_run_motions = bool(dry_run_motions)
        self._target_xyz: np.ndarray | None = None
        self._planned_motions: list[str] = []
        self._cell_lock = threading.Lock()

    def safe_grasp_z_m(self) -> float:
        """Compute TCP z for grasping so closed 2F-140 fingertips clear the bin floor.

        Accounts for the 2F-140 linkage fingertip drop when closing from open (~23 mm in config/gripper.json).
        """
        nominal = self.bin_floor_z_m + self.grasp_z_offset_m
        min_safe = self.bin_floor_z_m + self.gripper_calib.fingertip_drop_on_close_m + self.min_floor_clearance_m
        return max(self.workspace.z_min, nominal, min_safe)

    def telemetry(self) -> RobotTelemetry:
        try:
            with self._cell_lock:
                st = self.cell.state()
                gs = self.cell.gripper_state()
            width_m = gs.get("width") if isinstance(gs, dict) else None
            return RobotTelemetry(
                connected=True,
                mode=f"fallback ({st.get('mode', 'unknown')})",
                joints_deg=[math.degrees(v) for v in st.get("position", [])],
                tcp_pose=[float(v) for v in st.get("tcp_pose", [])],
                gripper_width_mm=None if width_m is None else float(width_m) * 1000.0,
                updated_at=time.time(),
            )
        except Exception as exc:
            return RobotTelemetry(connected=False, mode=f"fallback disconnected ({type(exc).__name__})")

    def capture_frame(self, camera: str, flip_180: bool = False) -> bytes | None:
        try:
            with self._cell_lock:
                data = self.cell.image(camera)
            return _flip_jpeg_180(data) if (flip_180 and data) else data
        except Exception:
            return None

    def _move_pose(self, pose_name: str) -> str:
        from forgis.cell import go_home as safe_go_home

        if self.dry_run_motions:
            msg = f"dry-run: move_j pose={pose_name} speed={self.move_j_speed}"
            self._planned_motions.append(msg)
            return msg
        with self._cell_lock:
            res = safe_go_home(
                self.cell, pose=pose_name, speed=self.move_j_speed, safe_z_m=self.safe_transit_z_m, verbose=False
            )
        return f"moved to {pose_name} ({[round(v, 1) for v in res.get('final_deg') or []]} deg)"

    def go_home(self) -> str:
        return self._move_pose("home")

    def _safe_move_l(self, xyz: list[float] | np.ndarray, quat: list[float], stop_event: threading.Event) -> None:
        if stop_event.is_set():
            raise RuntimeError("stopped by operator")
        if not self.workspace.contains(xyz):
            raise ValueError(f"target {[round(float(v), 4) for v in xyz]} outside safe workspace {self.workspace}")
        pose = [float(xyz[0]), float(xyz[1]), float(xyz[2]), float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]
        if self.dry_run_motions:
            self._planned_motions.append(f"dry-run: move_l xyz={[round(v, 4) for v in pose[:3]]} speed={self.move_l_speed}")
            return
        with self._cell_lock:
            self.cell.move_l(pose, speed=self.move_l_speed)

    def run_stage1(self, prompt: str, stop_event: threading.Event) -> StageResult:
        """Move above source bin, detect a block in cam2, and position cam2 close above it for inspection."""
        t0 = time.monotonic()
        self._target_xyz = None
        try:
            from forgis.cell import load_pose

            try:
                load_pose(self.source_pose)
                scan_pose = self.source_pose
            except KeyError:
                scan_pose = "home"
            self._move_pose(scan_pose)
            if stop_event.is_set():
                return StageResult(ok=False, reason="stopped before scan", elapsed_s=time.monotonic() - t0)

            with self._cell_lock:
                if not self.dry_run_motions:
                    self.cell.gripper_open()
                st = self.cell.state()
                raw = self.cell.image("cam2")
            bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                bgr, _ = repair_torn_rows(bgr)
            dets = detect_blocks(bgr, calib=self.calib)
            if not dets:
                return StageResult(ok=False, reason="no block detected in cam2 source ROI", elapsed_s=time.monotonic() - t0)

            h, w = bgr.shape[:2]
            pick_plane_z = self.safe_grasp_z_m()
            hit = self.calib.pixel_to_plane_base(dets[0].u, dets[0].v, w, h, st["tcp_pose"], plane_z_m=pick_plane_z)
            if hit is None:
                return StageResult(ok=False, reason="ray did not intersect bin floor", elapsed_s=time.monotonic() - t0)
            if not self.workspace.contains(hit):
                return StageResult(ok=False, reason=f"detected block {hit.round(3).tolist()} outside workspace",
                                   elapsed_s=time.monotonic() - t0)

            self._target_xyz = hit
            # Offset TCP laterally by -R_base_tcp @ [cam_dx, cam_dy, 0] so cam2 centers directly over the block.
            base_R_tcp = quat_xyzw_to_rotmat(*st["tcp_pose"][3:])
            cam_xy_in_tcp = np.array([self.calib.tcp_T_camera[0, 3], self.calib.tcp_T_camera[1, 3], 0.0])
            tcp_shift = base_R_tcp @ cam_xy_in_tcp
            inspect_xyz = [
                float(hit[0] - tcp_shift[0]),
                float(hit[1] - tcp_shift[1]),
                max(self.workspace.z_min, float(hit[2]) + self.inspect_height_m),
            ]
            if not self.workspace.contains(inspect_xyz):
                inspect_xyz = [float(hit[0]), float(hit[1]), max(self.workspace.z_min, float(hit[2]) + self.inspect_height_m)]
            self._safe_move_l(inspect_xyz, list(st["tcp_pose"][3:]), stop_event)
            return StageResult(ok=True, reason=f"positioned above {dets[0].color} candidate", steps=2,
                               elapsed_s=time.monotonic() - t0)
        except Exception as exc:
            return StageResult(ok=False, reason=f"fallback stage 1 failed: {exc}", elapsed_s=time.monotonic() - t0)

    def hold_and_inspect(
        self, stop_event: threading.Event, inspect_fn: Callable[[bytes], InspectionVerdict]
    ) -> tuple[InspectionVerdict, bytes | None]:
        frame = self.capture_frame("cam2", flip_180=False) or b""
        if stop_event.is_set():
            return InspectionVerdict(None, False, 0.0, "stopped during inspection", "aborted", 0.0), frame
        return inspect_fn(frame), frame

    def run_stage2(self, prompt: str, decision: RouteDecision, stop_event: threading.Event) -> StageResult:
        """Top-down move_l pick at detected block, check 2F-140 width, lift, transit to kit/reject bin, release."""
        t0 = time.monotonic()
        if self._target_xyz is None:
            return StageResult(ok=False, reason="no target from stage 1", elapsed_s=time.monotonic() - t0)
        try:
            with self._cell_lock:
                st = self.cell.state()
            quat = list(st["tcp_pose"][3:])
            hit = self._target_xyz

            grasp_z = max(self.safe_grasp_z_m(), float(hit[2]))
            above = [float(hit[0]), float(hit[1]), grasp_z + self.approach_height_m]
            grasp = [float(hit[0]), float(hit[1]), grasp_z]
            lift = [float(hit[0]), float(hit[1]), max(above[2], self.safe_transit_z_m)]

            self._safe_move_l(above, quat, stop_event)
            self._safe_move_l(grasp, quat, stop_event)
            if self.dry_run_motions:
                self._planned_motions.append(f"dry-run: gripper_close(force={self.gripper_force_n})")
                held_width = self.gripper_calib.empty_close_m + 0.0055
            else:
                with self._cell_lock:
                    self.cell.gripper_close(force=self.gripper_force_n)
                    gs = self.cell.gripper_state()
                held_width = gs.get("width") if isinstance(gs, dict) else None
            self._safe_move_l(lift, quat, stop_event)

            dest_pose = self.kit_pose if decision == RouteDecision.KIT else self.reject_pose
            self._move_pose(dest_pose)
            if stop_event.is_set():
                return StageResult(ok=False, reason="stopped before release", min_gripper_width_m=held_width,
                                   elapsed_s=time.monotonic() - t0)
            if self.dry_run_motions:
                self._planned_motions.append("dry-run: gripper_open()")
                after_width = self.gripper_calib.open_width_m
            else:
                with self._cell_lock:
                    self.cell.gripper_open()
                    gs_after = self.cell.gripper_state()
                after_width = gs_after.get("width") if isinstance(gs_after, dict) else None
            return StageResult(
                ok=True,
                reason=f"placed in {dest_pose}",
                min_gripper_width_m=held_width,
                last_gripper_width_m=after_width,
                steps=5,
                elapsed_s=time.monotonic() - t0,
            )
        except Exception as exc:
            self.emergency_stop()
            return StageResult(ok=False, reason=f"fallback stage 2 failed: {exc}", elapsed_s=time.monotonic() - t0)

    def emergency_stop(self) -> str:
        try:
            with self._cell_lock:
                return f"stop={self.cell.stop()}"
        except Exception as exc:
            return f"stop=err({type(exc).__name__})"
