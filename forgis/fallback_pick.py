"""Calibrated fisheye pixel-to-base projection, survey ranking, and scripted top-down fallback picker (PLAN.md §4 & §6).

Uses:
  - config/calibration/cam2.json (OpenCV cv2.fisheye.* with D = [k1..k4], tcp_T_camera, ~900 px full-res valid radius)
  - config/floor.json (5-point fitted bin-floor plane z(x, y) = a*x + b*y + c, or flat bin_floor_z_m)
  - config/gripper.json (Robotiq 2F-140 width map actual_mm <-> commanded_m / reading_m, plus fingertip-rise curve Δ(w))

Implements PLAN.md §2.2 item 5 & §6:
  - Grasp height TCP z = floor_plane(x, y) + h_c - Δ(w_block), checked against fingertip-floor clearance
  - Every gripper command routed through the width map
  - Survey candidate ranking: newly appeared (judge drop-in) > needed/scarce colour > isolated > centered
  - Settled frame capture (not moving + >= 0.4 s settle) with GigE torn-row repair
  - Re-centre at hover before descending, guarded descent (|Δfz| > 8 N), lift before sideways transfer, staging-pad flip
  - dry_run_motions=True logs every planned motion for Yubo's safety review without moving the arm
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from forgis.inspector import detect_torn_rows, repair_torn_rows
from forgis.kit_state import InspectionVerdict, RouteDecision
from forgis.orchestrator import RobotTelemetry, StageResult, _flip_jpeg_180, _StopGuardedCell

ROOT = Path(__file__).resolve().parents[1]
CAM2_CALIB_PATH = ROOT / "config" / "calibration" / "cam2.json"
FLOOR_CONFIG_PATH = ROOT / "config" / "floor.json"
GRIPPER_CONFIG_PATH = ROOT / "config" / "gripper.json"
DEFAULT_TABLE_Z_M = 0.0  # placeholder for dry-run/tests only (table moved; live mode requires config/floor.json from touch_off.py)
VALID_RADIUS_FULLRES_PX = 900.0

# PLAN.md §4 motion defaults (always pass speed & accel explicitly; 0 uses cell's slow default)
DEFAULT_LINEAR_ACCEL = 0.8   # m/s^2
DEFAULT_JOINT_ACCEL = 1.2    # rad/s^2
DEFAULT_SETTLE_S = 0.4


@dataclass(frozen=True)
class BinFootprint:
    """Source bin inner XY bounds and wall height in UR12e base frame (m), for wall-clearance & finger rejection."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    wall_top_z_m: float = 0.130  # placeholder only; live mode requires measured wall_top_z_m in floor.json
    has_wall_top_z: bool = False

    def contains_with_margin(self, x: float, y: float, margin_m: float) -> tuple[bool, str]:
        if x < self.x_min + margin_m or x > self.x_max - margin_m:
            return False, (
                f"x={x:.3f} m violates bin wall clearance [{self.x_min + margin_m:.3f}, {self.x_max - margin_m:.3f}]"
            )
        if y < self.y_min + margin_m or y > self.y_max - margin_m:
            return False, (
                f"y={y:.3f} m violates bin wall clearance [{self.y_min + margin_m:.3f}, {self.y_max - margin_m:.3f}]"
            )
        return True, "inside bin with wall clearance"


@dataclass(frozen=True)
class FloorConfig:
    """Bin-floor plane in UR12e base frame: z(x, y) = a*x + b*y + c (from config/floor.json)."""

    plane_abc: tuple[float, float, float] = (0.0, 0.0, DEFAULT_TABLE_Z_M + 0.005)
    table_z_m: float = DEFAULT_TABLE_Z_M
    source_bin: BinFootprint | None = None
    source: str = "default"
    has_bin_floor: bool = False
    has_plane_abc: bool = False
    has_bin_floor_z: bool = False
    has_table_z: bool = False
    mean_bin_floor_z_m: float | None = None
    table_points: tuple[tuple[float, float, float], ...] = ()
    bin_points: tuple[tuple[float, float, float], ...] = ()
    workspace_bounds: tuple[float, float, float, float, float, float] | None = None

    @property
    def bin_floor_z_m(self) -> float:
        if self.mean_bin_floor_z_m is not None:
            return self.mean_bin_floor_z_m
        return self.plane_abc[2]

    def z_at(self, x: float, y: float) -> float:
        a, b, c = self.plane_abc
        return a * float(x) + b * float(y) + c

    @classmethod
    def load(cls, path: Path | str = FLOOR_CONFIG_PATH) -> "FloorConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        has_table_z = data.get("table_z_m") is not None
        table_z = float(data["table_z_m"]) if has_table_z else DEFAULT_TABLE_Z_M

        def _extract_pts(key: str) -> tuple[tuple[float, float, float], ...]:
            rec = data.get(key)
            if isinstance(rec, dict) and isinstance(rec.get("points"), list):
                return tuple(
                    (float(pt[0]), float(pt[1]), float(pt[2]))
                    for pt in rec["points"]
                    if isinstance(pt, (list, tuple)) and len(pt) >= 3
                )
            return ()

        table_pts = _extract_pts("table")
        bin_pts = _extract_pts("bin_floor")

        has_bin_floor_z = False
        mean_bin_z: float | None = None
        if data.get("bin_floor_z_m") is not None:
            mean_bin_z = float(data["bin_floor_z_m"])
            has_bin_floor_z = True
        elif bin_pts:
            mean_bin_z = float(np.mean([pt[2] for pt in bin_pts]))
            has_bin_floor_z = True

        ws_bounds: tuple[float, float, float, float, float, float] | None = None
        ws = data.get("workspace")
        if isinstance(ws, dict) and all(k in ws for k in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")):
            ws_bounds = (
                float(ws["x_min"]),
                float(ws["x_max"]),
                float(ws["y_min"]),
                float(ws["y_max"]),
                float(ws["z_min"]),
                float(ws["z_max"]),
            )

        src_bin: BinFootprint | None = None
        sb = data.get("source_bin")
        if isinstance(sb, dict) and all(k in sb for k in ("x_min", "x_max", "y_min", "y_max")):
            has_wall = sb.get("wall_top_z_m") is not None
            src_bin = BinFootprint(
                x_min=float(sb["x_min"]),
                x_max=float(sb["x_max"]),
                y_min=float(sb["y_min"]),
                y_max=float(sb["y_max"]),
                wall_top_z_m=float(sb["wall_top_z_m"]) if has_wall else (table_z + 0.125),
                has_wall_top_z=has_wall,
            )

        if "plane_abc" in data and len(data["plane_abc"]) == 3:
            a, b, c = (float(v) for v in data["plane_abc"])
            return cls(
                plane_abc=(a, b, c),
                table_z_m=table_z,
                source_bin=src_bin,
                source=str(p),
                has_bin_floor=True,
                has_plane_abc=True,
                has_bin_floor_z=has_bin_floor_z,
                has_table_z=has_table_z,
                mean_bin_floor_z_m=mean_bin_z,
                table_points=table_pts,
                bin_points=bin_pts,
                workspace_bounds=ws_bounds,
            )
        if isinstance(data.get("plane"), dict):
            pl = data["plane"]
            if all(k in pl for k in ("a", "b", "c")):
                return cls(
                    plane_abc=(float(pl["a"]), float(pl["b"]), float(pl["c"])),
                    table_z_m=table_z,
                    source_bin=src_bin,
                    source=str(p),
                    has_bin_floor=True,
                    has_plane_abc=True,
                    has_bin_floor_z=has_bin_floor_z,
                    has_table_z=has_table_z,
                    mean_bin_floor_z_m=mean_bin_z,
                    table_points=table_pts,
                    bin_points=bin_pts,
                    workspace_bounds=ws_bounds,
                )
            if "z_m" in pl:
                z_val = float(pl["z_m"])
                return cls(
                    plane_abc=(0.0, 0.0, z_val),
                    table_z_m=table_z,
                    source_bin=src_bin,
                    source=str(p),
                    has_bin_floor=True,
                    has_plane_abc=False,
                    has_bin_floor_z=True,
                    has_table_z=has_table_z,
                    mean_bin_floor_z_m=mean_bin_z if mean_bin_z is not None else z_val,
                    table_points=table_pts,
                    bin_points=bin_pts,
                    workspace_bounds=ws_bounds,
                )
        for key in ("bin_floor_z_m", "source_bin_floor_z_m", "floor_z_m", "z_m"):
            if key in data and data[key] is not None:
                z_val = float(data[key])
                return cls(
                    plane_abc=(0.0, 0.0, z_val),
                    table_z_m=table_z,
                    source_bin=src_bin,
                    source=str(p),
                    has_bin_floor=True,
                    has_plane_abc=False,
                    has_bin_floor_z=True,
                    has_table_z=has_table_z,
                    mean_bin_floor_z_m=z_val,
                    table_points=table_pts,
                    bin_points=bin_pts,
                    workspace_bounds=ws_bounds,
                )
        # table_only floor.json (e.g. touch_off.py table ran, but touch_off.py bin has not run yet)
        return cls(
            plane_abc=(0.0, 0.0, table_z + 0.005),
            table_z_m=table_z,
            source_bin=src_bin,
            source=f"{p}:table_only",
            has_bin_floor=False,
            has_plane_abc=False,
            has_bin_floor_z=False,
            has_table_z=has_table_z,
            mean_bin_floor_z_m=None,
            table_points=table_pts,
            bin_points=bin_pts,
            workspace_bounds=ws_bounds,
        )


@dataclass(frozen=True)
class GripperCalibration:
    """Robotiq 2F-140 width map & fingertip-rise curve Δ(w) from config/gripper.json (PLAN.md §4 & §6).

    Until config/gripper.json is recorded, defaults to PLAN.md §4's empirical formula:
        reading_mm ≈ 14.8 + 0.88 * actual_mm
    and a smooth 2F-140 linkage fingertip-rise estimate peaking at ~23 mm when fully open.
    """

    empty_close_m: float = 0.0148
    open_width_m: float = 0.1384
    reading_slope: float = 0.88
    # Optional piecewise-linear tables: sorted pairs of (actual_mm, command_m), (actual_mm, reading_m), (actual_mm, rise_m)
    width_table: tuple[tuple[float, float], ...] = ()
    reading_table: tuple[tuple[float, float], ...] = ()
    delta_table: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (20.0, 0.003),
        (41.0, 0.008),
        (47.0, 0.010),
        (55.0, 0.013),
        (63.0, 0.015),
        (75.0, 0.018),
        (140.0, 0.023),
    )
    fingertip_drop_on_close_m: float = 0.023
    source: str = "default"

    def actual_mm_to_command_m(self, actual_mm: float) -> float:
        """Map desired physical opening (actual mm) to cell gripper_move() command units (m)."""
        w = max(0.0, float(actual_mm))
        if len(self.width_table) >= 2:
            xs = [pt[0] for pt in self.width_table]
            ys = [pt[1] for pt in self.width_table]
            return float(np.interp(w, xs, ys))
        # PLAN.md §4: reading ≈ 14.8 mm + 0.88 * actual_mm
        return min(self.open_width_m, self.empty_close_m + (self.reading_slope * w) / 1000.0)

    def reading_m_to_actual_mm(self, reading_m: float) -> float:
        """Inverse map from cell gripper_state()['width'] (m) to physical opening (actual mm)."""
        r = float(reading_m)
        table = self.reading_table if len(self.reading_table) >= 2 else self.width_table
        if len(table) >= 2:
            ys = [pt[0] for pt in table]
            xs = [pt[1] for pt in table]
            order = np.argsort(xs)
            return float(np.interp(r, [xs[i] for i in order], [ys[i] for i in order]))
        return max(0.0, (r - self.empty_close_m) * 1000.0 / max(1e-6, self.reading_slope))

    def delta_m(self, actual_mm: float) -> float:
        """Fingertip rise Δ(w) in metres at physical opening `actual_mm` (0 when closed, up to ~23 mm when open)."""
        if len(self.delta_table) >= 2:
            xs = [pt[0] for pt in self.delta_table]
            ys = [pt[1] for pt in self.delta_table]
            return float(np.interp(max(0.0, float(actual_mm)), xs, ys))
        frac = min(1.0, max(0.0, float(actual_mm) / 140.0))
        return frac * self.fingertip_drop_on_close_m

    @classmethod
    def load(cls, path: Path | str = GRIPPER_CONFIG_PATH) -> "GripperCalibration":
        p = Path(path)
        if not p.is_file():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        empty_close = float(data.get("empty_close_m", data.get("closed_width_m", 0.0148)))
        open_width = float(data.get("open_width_m", 0.1384))
        slope = float(data.get("reading_slope", 0.88))

        width_table: list[tuple[float, float]] = []
        reading_table: list[tuple[float, float]] = []
        raw_wm = data.get("width_map") or data.get("width_table")
        if isinstance(raw_wm, dict):
            for k, v in raw_wm.items():
                width_table.append((float(k), float(v)))
                reading_table.append((float(k), float(v)))
        elif isinstance(raw_wm, list):
            for item in raw_wm:
                if isinstance(item, dict) and "actual_mm" in item:
                    actual = float(item["actual_mm"])
                    cmd = item.get("command_m", item.get("reading_m"))
                    rd = item.get("reading_m", item.get("command_m"))
                    if cmd is not None:
                        width_table.append((actual, float(cmd)))
                    if rd is not None:
                        reading_table.append((actual, float(rd)))
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    width_table.append((float(item[0]), float(item[1])))
                    reading_table.append((float(item[0]), float(item[1])))
        width_table.sort(key=lambda pair: pair[0])
        reading_table.sort(key=lambda pair: pair[0])

        delta_table: list[tuple[float, float]] = []
        raw_dt = data.get("delta_w_m") or data.get("fingertip_rise_table") or data.get("delta_table")
        if isinstance(raw_dt, dict):
            for k, v in raw_dt.items():
                delta_table.append((float(k), float(v)))
        elif isinstance(raw_dt, list):
            for item in raw_dt:
                if isinstance(item, dict) and "actual_mm" in item:
                    rise = item.get("rise_m", item.get("delta_m"))
                    if rise is not None:
                        delta_table.append((float(item["actual_mm"]), float(rise)))
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    delta_table.append((float(item[0]), float(item[1])))
        if not delta_table and isinstance(data.get("delta_by_reading"), list):
            # Fallback when touch_off.py gripper skipped ruler gaps: map reading_m -> approx actual_mm
            tmp_cal = cls(
                empty_close_m=empty_close,
                open_width_m=open_width,
                reading_slope=slope,
                width_table=tuple(width_table),
                reading_table=tuple(reading_table),
            )
            for item in data["delta_by_reading"]:
                if isinstance(item, dict) and "reading_m" in item and item.get("rise_m") is not None:
                    actual_est = tmp_cal.reading_m_to_actual_mm(float(item["reading_m"]))
                    delta_table.append((actual_est, float(item["rise_m"])))
        delta_table.sort(key=lambda pair: pair[0])

        drop = cls.fingertip_drop_on_close_m
        for key in ("fingertip_drop_on_close_m", "fingertip_rise_m", "tip_rise_open_m", "max_tip_rise_m"):
            if key in data and data[key] is not None:
                drop = float(data[key])
                break
        if delta_table:
            drop = max(drop, max(v for _, v in delta_table))

        return cls(
            empty_close_m=empty_close,
            open_width_m=open_width,
            reading_slope=slope,
            width_table=tuple(width_table),
            reading_table=tuple(reading_table),
            delta_table=tuple(delta_table) if delta_table else cls.delta_table,
            fingertip_drop_on_close_m=max(0.0, drop),
            source=str(p),
        )


def quat_xyzw_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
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
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_rotmat(tcp_pose[3], tcp_pose[4], tcp_pose[5], tcp_pose[6])
    T[:3, 3] = [tcp_pose[0], tcp_pose[1], tcp_pose[2]]
    return T


@dataclass(frozen=True)
class FisheyeCalibration:
    image_size: tuple[int, int]
    K: np.ndarray
    D: np.ndarray
    tcp_T_camera: np.ndarray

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
        sx = self.image_size[0] / float(width)
        sy = self.image_size[1] / float(height)
        K = self.K.copy()
        K[0, 0] /= sx
        K[1, 1] /= sy
        K[0, 2] = (K[0, 2] + 0.5) / sx - 0.5
        K[1, 2] = (K[1, 2] + 0.5) / sy - 0.5
        return K

    def within_valid_radius(self, u: float, v: float, width: int, height: int) -> bool:
        sx = self.image_size[0] / float(width)
        sy = self.image_size[1] / float(height)
        du = (u - width / 2.0) * sx
        dv = (v - height / 2.0) * sy
        return math.hypot(du, dv) <= VALID_RADIUS_FULLRES_PX

    def pixel_to_camera_ray(self, u: float, v: float, width: int, height: int) -> np.ndarray:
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
        floor: FloorConfig | None = None,
        z_offset_m: float = 0.0,
    ) -> np.ndarray | None:
        """Intersect calibrated cam2 pixel ray with horizontal or tilted floor plane in UR12e base frame."""
        base_T_cam = pose_to_matrix(tcp_pose) @ self.tcp_T_camera
        origin = base_T_cam[:3, 3]
        d_cam = self.pixel_to_camera_ray(u, v, width, height)
        d_base = base_T_cam[:3, :3] @ d_cam
        if floor is not None:
            a, b, c = floor.plane_abc
            c_eff = c + z_offset_m
            # Solve (origin.z + t*d.z) = a*(origin.x + t*d.x) + b*(origin.y + t*d.y) + c_eff
            denom = d_base[2] - a * d_base[0] - b * d_base[1]
            if denom >= -1e-4:
                return None
            t = (a * origin[0] + b * origin[1] + c_eff - origin[2]) / denom
        else:
            if d_base[2] >= -1e-4:
                return None
            t = (plane_z_m + z_offset_m - origin[2]) / d_base[2]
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
    newly_appeared: bool = False
    face_hint: str = "unknown"  # "open" | "closed" | "unknown"


def detect_blocks(
    bgr: np.ndarray,
    roi: tuple[float, float, float, float] = (0.16, 0.08, 0.84, 0.55),
    min_area_frac: float = 0.0012,
    max_area_frac: float = 0.09,
    calib: FisheyeCalibration | None = None,
    empty_bin_bgr: np.ndarray | None = None,
    bg_diff_thresh: float = 22.0,
) -> list[BlockDetection]:
    """Detect blue / black / beige terminal block blobs inside a normalized image ROI (x0, y0, x1, y1).

    Default ROI excludes the bottom 45% of cam2 (y <= 0.55) where the dark Robotiq 2F-140 fingers sit.
    When `empty_bin_bgr` is provided, static background/finger pixels differing by < bg_diff_thresh are masked out.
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

    fg_mask = np.ones((y1 - y0, x1 - x0), dtype=bool)
    if empty_bin_bgr is not None and empty_bin_bgr.shape[:2] == bgr.shape[:2]:
        bg_crop = empty_bin_bgr[y0:y1, x0:x1]
        diff = np.mean(np.abs(crop.astype(np.float32) - bg_crop.astype(np.float32)), axis=2)
        fg_mask = diff >= bg_diff_thresh

    masks = {
        "blue": ((ch >= 92) & (ch <= 138) & (cs >= 55) & (cv_ >= 35) & ~glare & fg_mask),
        "black": ((cv_ <= 68) & (cs <= 120) & ~glare & fg_mask),
        "beige": ((ch >= 10) & (ch <= 38) & (cs >= 22) & (cs <= 135) & (cv_ >= 115) & (cv_ <= 246) & ~glare & fg_mask),
    }

    total_px = float(w * h)
    min_area = max(30.0, min_area_frac * total_px)
    max_area = max_area_frac * total_px
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    detections: list[BlockDetection] = []

    for color, m in masks.items():
        bin_mask = m.astype(np.uint8) * 255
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


def rank_candidates(
    detections: Sequence[BlockDetection],
    needed_colors: Sequence[str],
    image_size: tuple[int, int] = (1024, 768),
    prev_detections: Sequence[BlockDetection] | None = None,
    new_thresh_px: float = 35.0,
) -> list[BlockDetection]:
    """Rank survey candidates per PLAN.md §2.1 & §5.3:

      1. Newly appeared blocks first (judge drop-in during run!)
      2. Open face hint preferred over unknown / closed
      3. Needed colour (respecting needed_colors priority order, scarce first)
      4. Isolated blocks (largest distance to nearest neighbour -> nothing on top)
      5. Closer to image center (highest fisheye calibration accuracy)
    """
    if not detections:
        return []
    cx_img, cy_img = image_size[0] * 0.5, image_size[1] * 0.5
    color_rank = {c: i for i, c in enumerate(needed_colors)}
    enriched: list[tuple[tuple, BlockDetection]] = []

    for i, d in enumerate(detections):
        is_new = d.newly_appeared
        if prev_detections is not None and len(prev_detections) > 0:
            nearest_prev = min(math.hypot(d.u - p.u, d.v - p.v) for p in prev_detections)
            if nearest_prev >= new_thresh_px:
                is_new = True
        cand = BlockDetection(
            color=d.color,
            u=d.u,
            v=d.v,
            area_px=d.area_px,
            angle_deg=d.angle_deg,
            bbox=d.bbox,
            newly_appeared=is_new,
            face_hint=d.face_hint,
        )
        # Nearest-neighbour spacing inside this frame (larger = more isolated)
        others = [math.hypot(d.u - o.u, d.v - o.v) for j, o in enumerate(detections) if j != i]
        min_nbr = min(others) if others else 9999.0
        isolated_tier = 0 if min_nbr >= 45.0 else 1
        face_tier = 0 if d.face_hint == "open" else (1 if d.face_hint == "unknown" else 2)
        needed_tier = color_rank.get(d.color, 99)
        dist_center = math.hypot(d.u - cx_img, d.v - cy_img)
        key = (0 if is_new else 1, face_tier, 0 if needed_tier < 99 else 1, needed_tier, isolated_tier, -min_nbr, dist_center)
        enriched.append((key, cand))

    enriched.sort(key=lambda item: item[0])
    return [cand for _, cand in enriched]


@dataclass(frozen=True)
class WorkspaceBox:
    """Hard safety box in UR12e base frame (m); FallbackPolicyRunner refuses moves outside it."""

    x_min: float = -0.75
    x_max: float = 0.25
    y_min: float = 0.25
    y_max: float = 1.05
    z_min: float = 0.015
    z_max: float = 0.70

    def contains(self, xyz: np.ndarray | list[float]) -> bool:
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        return (
            self.x_min <= x <= self.x_max
            and self.y_min <= y <= self.y_max
            and self.z_min <= z <= self.z_max
        )


class FallbackPolicyRunner:
    """Scripted top-down pick-and-place fallback using calibrated cam2.json + floor.json + gripper.json.

    Implements PLAN.md §2.2 item 5 & §6:
      - Grasp z = floor_plane(x, y) + h_c - Δ(w_block) with fingertip-floor guard
      - All gripper widths mapped via GripperCalibration.actual_mm_to_command_m()
      - Survey candidate ranking (newly appeared > open > needed > isolated)
      - Re-centre at hover after settled cam2 image (>= 0.4 s still) before descending
      - Guarded final 15 mm descent (10 mm/s, |Δfz| > 8 N backoff), lift before sideways move
      - Staging-pad flip for closed-face scarce blocks
    """

    def __init__(
        self,
        cell: Any,
        estop_cell: Any | None = None,
        cam_cells: dict[str, Any] | None = None,
        calib: FisheyeCalibration | None = None,
        floor: FloorConfig | None = None,
        gripper_calib: GripperCalibration | None = None,
        workspace: WorkspaceBox | None = None,
        bin_floor_z_m: float | None = None,
        h_c_m: float = 0.0012,
        min_floor_clearance_m: float = 0.002,
        block_grasp_width_mm: float = 6.0,
        preopen_margin_mm: float = 14.0,
        finger_pad_margin_m: float = 0.028,
        inspect_height_m: float = 0.14,
        approach_height_m: float = 0.12,
        safe_transit_z_m: float = 0.25,
        guarded_step_m: float = 0.015,
        guarded_speed_m_s: float = 0.01,
        guarded_fz_n: float = 8.0,
        move_l_speed: float = 0.06,
        move_l_accel: float = DEFAULT_LINEAR_ACCEL,
        move_j_speed: float = 0.15,
        source_pose: str = "source_above",
        kit_pose: str = "kit_above",
        reject_pose: str = "reject_above",
        staging_pose: str = "staging_above",
        gripper_force_n: float = 18.0,
        settle_s: float = DEFAULT_SETTLE_S,
        empty_bin_bgr: np.ndarray | None = None,
        max_hover_redetect_jump_m: float = 0.030,
        dry_run_motions: bool = False,
        allow_uncalibrated_floor: bool = False,
    ) -> None:
        self.cell = cell
        # Dedicated lock-free Cell handle for immediate E-STOP so stop() NEVER waits on a blocking move_l/move_j!
        self.estop_cell = estop_cell if estop_cell is not None else cell
        self.cam_cells = dict(cam_cells) if cam_cells else {}
        self.calib = calib or FisheyeCalibration.load()
        self.floor = (
            FloorConfig(
                plane_abc=(0.0, 0.0, float(bin_floor_z_m)),
                table_z_m=float(bin_floor_z_m),
                source="override",
                has_bin_floor=True,
                has_plane_abc=True,
                has_bin_floor_z=True,
                has_table_z=True,
                mean_bin_floor_z_m=float(bin_floor_z_m),
            )
            if bin_floor_z_m is not None
            else (floor or FloorConfig.load())
        )
        self.gripper_calib = gripper_calib or GripperCalibration.load()
        self.workspace = workspace if workspace is not None else self._derive_workspace(self.floor)
        self.h_c_m = float(h_c_m)
        self.min_floor_clearance_m = float(min_floor_clearance_m)
        self.block_grasp_width_mm = float(block_grasp_width_mm)
        self.preopen_margin_mm = float(preopen_margin_mm)
        self.finger_pad_margin_m = float(finger_pad_margin_m)
        self.inspect_height_m = float(inspect_height_m)
        self.approach_height_m = float(approach_height_m)
        self.safe_transit_z_m = float(safe_transit_z_m)
        self.guarded_step_m = float(guarded_step_m)
        self.guarded_speed_m_s = min(0.025, max(0.002, float(guarded_speed_m_s)))
        self.guarded_fz_n = float(guarded_fz_n)
        self.move_l_speed = min(0.15, max(0.01, float(move_l_speed)))
        self.move_l_accel = min(1.2, max(0.1, float(move_l_accel)))
        self.move_j_speed = min(0.30, max(0.02, float(move_j_speed)))
        self.source_pose = source_pose
        self.kit_pose = kit_pose
        self.reject_pose = reject_pose
        self.staging_pose = staging_pose
        self.gripper_force_n = float(gripper_force_n)
        self.settle_s = float(settle_s)
        self.empty_bin_bgr = empty_bin_bgr
        self.max_hover_redetect_jump_m = float(max_hover_redetect_jump_m)
        self.dry_run_motions = bool(dry_run_motions)
        self.allow_uncalibrated_floor = bool(allow_uncalibrated_floor)
        self._target_xyz: np.ndarray | None = None
        self._target_candidate: BlockDetection | None = None
        self._prev_detections: list[BlockDetection] | None = None
        self._planned_motions: list[str] = []
        self._estop_latched = threading.Event()
        self._soft_stopped = threading.Event()
        self._cell_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cached_frames: dict[str, bytes] = {}
        self._cached_at: dict[str, float] = {}
        self._fetching: set[str] = set()

    @staticmethod
    def _derive_workspace(floor: FloorConfig) -> WorkspaceBox:
        """Derive WorkspaceBox XY and Z bounds from measured floor.json (never stale old-table constants)."""
        if floor.workspace_bounds is not None:
            return WorkspaceBox(*floor.workspace_bounds)
        xs: list[float] = []
        ys: list[float] = []
        for pt in (*floor.table_points, *floor.bin_points):
            xs.append(pt[0])
            ys.append(pt[1])
        if floor.source_bin is not None:
            xs.extend([floor.source_bin.x_min, floor.source_bin.x_max])
            ys.extend([floor.source_bin.y_min, floor.source_bin.y_max])
        base = WorkspaceBox()
        x_min = (min(xs) - 0.35) if xs else base.x_min
        x_max = (max(xs) + 0.35) if xs else base.x_max
        y_min = (min(ys) - 0.35) if ys else base.y_min
        y_max = (max(ys) + 0.35) if ys else base.y_max
        if floor.has_bin_floor or floor.has_table_z:
            low_z = min(floor.table_z_m, floor.bin_floor_z_m) if floor.has_bin_floor else floor.table_z_m
            z_min = low_z - 0.030
            z_max = max(0.70, floor.table_z_m + 0.70)
        else:
            z_min, z_max = base.z_min, base.z_max
        return WorkspaceBox(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, z_min=z_min, z_max=z_max)

    def clear_estop_latch(self) -> None:
        self._estop_latched.clear()

    def clear_soft_stop(self) -> None:
        self._soft_stopped.clear()

    def clear_target(self) -> None:
        self._target_xyz = None
        self._target_candidate = None

    def _check_not_stopped(self, stop_event: threading.Event | None = None) -> None:
        if self._estop_latched.is_set():
            raise RuntimeError("E-STOP latched; reset before moving")
        if self._soft_stopped.is_set() or (stop_event is not None and stop_event.is_set()):
            raise RuntimeError("stopped by operator")

    def _effective_transit_z_m(self) -> float:
        table_clear = self.floor.table_z_m + 0.25
        wall_clear = (self.floor.source_bin.wall_top_z_m + 0.12) if self.floor.source_bin is not None else table_clear
        return max(self.safe_transit_z_m, wall_clear, table_clear, 0.25)

    def _require_live_calibration(self) -> str | None:
        if self.dry_run_motions or self.allow_uncalibrated_floor:
            return None
        if self.floor.source == "default":
            return "refused live fallback: config/floor.json not loaded (run scripts/touch_off.py table & bin)"
        if not self.floor.has_table_z:
            return "refused live fallback: floor.json missing measured table_z_m (run scripts/touch_off.py table)"
        if not self.floor.has_plane_abc:
            return "refused live fallback: floor.json missing measured plane_abc (run scripts/touch_off.py bin)"
        if not self.floor.has_bin_floor_z:
            return "refused live fallback: floor.json missing measured bin_floor_z_m (run scripts/touch_off.py bin)"
        if self.floor.source_bin is None:
            return "refused live fallback: floor.json missing measured source_bin XY bounds"
        if not self.floor.source_bin.has_wall_top_z:
            return "refused live fallback: floor.json source_bin missing measured wall_top_z_m"
        if self.gripper_calib.source == "default":
            return "refused live fallback: config/gripper.json not loaded (run scripts/touch_off.py gripper)"
        return None

    def gripper_wall_clearance_m(self, opening_mm: float | None = None) -> float:
        """Half-width of open 2F-140 gripper + finger pad margin needed to clear the 120 mm source bin walls."""
        open_mm = (self.block_grasp_width_mm + self.preopen_margin_mm) if opening_mm is None else float(opening_mm)
        return 0.5 * (open_mm / 1000.0) + self.finger_pad_margin_m

    def check_bin_wall_clearance(self, x: float, y: float, z: float, opening_mm: float | None = None) -> tuple[bool, str]:
        """Verify open fingers will not clip the source bin walls when descending below wall_top_z_m."""
        sb = self.floor.source_bin
        if sb is None:
            return True, "no source_bin bounds in floor.json (workspace box only)"
        if z >= sb.wall_top_z_m + 0.02:
            return True, "above bin wall top"
        margin = self.gripper_wall_clearance_m(opening_mm)
        return sb.contains_with_margin(x, y, margin)

    def safe_grasp_z_m(self, x: float = 0.0, y: float = 0.0, width_mm: float | None = None) -> float:
        """PLAN.md §6 grasp height: TCP z = floor_plane(x, y) + h_c - Δ(w_block), guarded against floor contact.

        Also ensures closed fingertips (which sit lower than open fingertips by Δ(w_open)) clear the floor.
        """
        w_mm = self.block_grasp_width_mm if width_mm is None else float(width_mm)
        floor_z = self.floor.z_at(x, y)
        # TCP z formula from §6 (if Δ(w) is measured relative to closed=0, open tips are higher by Δ(w), so
        # closing drops tips by Δ(w_preopen) - Δ(w_block); keep closed tips >= floor_z + min_floor_clearance_m).
        delta_w = self.gripper_calib.delta_m(w_mm)
        tcp_from_formula = floor_z + self.h_c_m - delta_w
        # Safety floor so closed fingertips never collide with the bin floor
        min_safe_closed = floor_z + self.min_floor_clearance_m
        return max(self.workspace.z_min, tcp_from_formula, min_safe_closed)

    def _command_gripper_mm(self, actual_mm: float, stop_event: threading.Event | None = None) -> None:
        self._check_not_stopped(stop_event)
        cmd_m = self.gripper_calib.actual_mm_to_command_m(actual_mm)
        if self.dry_run_motions:
            self._planned_motions.append(f"dry-run: gripper_move({cmd_m:.4f} m <- {actual_mm:.1f} mm actual)")
            return
        self.cell.gripper_move(cmd_m, self.gripper_force_n)

    def telemetry(self) -> RobotTelemetry:
        if self.cell is None:
            return RobotTelemetry(connected=False, mode="fallback (no cell)")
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

    UI_FRAME_MIN_INTERVAL_S = 1.0  # share 1 UI image() per camera per second across console + /present tabs

    def capture_frame(self, camera: str, flip_180: bool = False) -> bytes | None:
        if self.cell is None:
            return None
        now = time.monotonic()
        with self._cache_lock:
            cached = self._cached_frames.get(camera)
            fresh = cached is not None and now - self._cached_at.get(camera, 0.0) < self.UI_FRAME_MIN_INTERVAL_S
            if fresh or camera in self._fetching:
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

    def capture_settled_cam2(self, stop_event: threading.Event, retries: int = 2) -> tuple[np.ndarray | None, bytes, dict]:
        """Wait for arm to stop moving + >= 0.4 s settle (PLAN.md §4), grab cam2, re-grab on severe tear."""
        if not self.dry_run_motions:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not stop_event.is_set():
                with self._cell_lock:
                    st = self.cell.state()
                if not st.get("moving", False):
                    break
                time.sleep(0.05)
            time.sleep(self.settle_s)
        best_bgr: np.ndarray | None = None
        best_raw = b""
        best_torn = 10**9
        st_final: dict = {}
        for _ in range(max(1, retries)):
            cam2_cell = self.cam_cells.get("cam2", self.cell)
            with self._cell_lock:
                st_final = self.cell.state()
                if cam2_cell is self.cell:
                    raw = cam2_cell.image("cam2")
                else:
                    raw = b""
            if cam2_cell is not self.cell:
                raw = cam2_cell.image("cam2")
            bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            torn = int(np.count_nonzero(detect_torn_rows(bgr)))
            if torn < best_torn:
                best_torn = torn
                best_bgr = bgr
                best_raw = raw
            if torn == 0:
                break
        if best_bgr is not None and best_torn > 0:
            best_bgr, _ = repair_torn_rows(best_bgr)
        return best_bgr, best_raw, st_final

    def _move_pose(self, pose_name: str, stop_event: threading.Event | None = None) -> str:
        from forgis.cell import go_home as safe_go_home

        self._check_not_stopped(stop_event)
        if self.dry_run_motions:
            msg = f"dry-run: move_j pose={pose_name} speed={self.move_j_speed}"
            self._planned_motions.append(msg)
            return msg
        # Wrap cell in _StopGuardedCell AND pass should_stop= to forgis.cell.go_home so E-STOP / Soft Stop is checked
        # before capabilities(), state(), lift move_l(), AND move_j() — never lost between RPCs!
        guarded = _StopGuardedCell(self.cell, lambda: self._check_not_stopped(stop_event))
        stop_pred = lambda: (
            self._estop_latched.is_set()
            or self._soft_stopped.is_set()
            or (stop_event is not None and stop_event.is_set())
        )
        try:
            res = safe_go_home(
                guarded,
                pose=pose_name,
                speed=self.move_j_speed,
                safe_z_m=self._effective_transit_z_m(),
                verbose=False,
                should_stop=stop_pred,
            )
        except TypeError:
            res = safe_go_home(
                guarded, pose=pose_name, speed=self.move_j_speed, safe_z_m=self._effective_transit_z_m(), verbose=False
            )
        return f"moved to {pose_name} ({[round(v, 1) for v in res.get('final_deg') or []]} deg)"

    def go_home(self, stop_event: threading.Event | None = None) -> str:
        return self._move_pose("home", stop_event=stop_event)

    def lift_straight_up(self, min_z_m: float = 0.25) -> str:
        """Emergency/recovery vertical lift only (never moves sideways)."""
        if self._estop_latched.is_set() or self._soft_stopped.is_set():
            return "skipped lift: stopped / E-STOP latched"
        if self.dry_run_motions or self.cell is None:
            self._planned_motions.append(f"dry-run: lift straight up to z >= {min_z_m:.3f} m")
            return f"dry-run: lifted to {min_z_m:.3f} m"
        st = self.cell.state()
        if self._estop_latched.is_set() or self._soft_stopped.is_set():
            return "skipped lift: stopped / E-STOP latched"
        if st.get("mode") != "ready":
            return f"skipped lift: arm mode is {st.get('mode')}"
        tcp = list(st["tcp_pose"])
        target_z = max(float(min_z_m), self._effective_transit_z_m())
        if tcp[2] >= target_z:
            return f"already at safe z={tcp[2]:.3f} m"
        pose = [tcp[0], tcp[1], target_z, tcp[3], tcp[4], tcp[5], tcp[6]]
        return str(self.cell.move_l(pose, speed=0.05, acceleration=0.5))

    def _safe_move_l(
        self,
        xyz: list[float] | np.ndarray,
        quat: list[float],
        stop_event: threading.Event,
        speed: float | None = None,
        check_walls: bool = True,
    ) -> None:
        self._check_not_stopped(stop_event)
        if not self.workspace.contains(xyz):
            raise ValueError(f"target {[round(float(v), 4) for v in xyz]} outside safe workspace {self.workspace}")
        if check_walls:
            wall_ok, wall_reason = self.check_bin_wall_clearance(float(xyz[0]), float(xyz[1]), float(xyz[2]))
            if not wall_ok:
                raise ValueError(f"bin wall clearance refused: {wall_reason}")
        spd = self.move_l_speed if speed is None else float(speed)
        pose = [float(xyz[0]), float(xyz[1]), float(xyz[2]), float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]
        if self.dry_run_motions:
            self._planned_motions.append(f"dry-run: move_l xyz={[round(v, 4) for v in pose[:3]]} speed={spd}")
            return
        # cell-api 0.4.0 signature: move_l(pose, speed=0.0, acceleration=0.0) — no lock held across blocking move!
        self._check_not_stopped(stop_event)
        self.cell.move_l(pose, speed=spd, acceleration=self.move_l_accel)

    def _guarded_descend(self, grasp_xyz: list[float], quat: list[float], stop_event: threading.Event) -> None:
        """PLAN.md §6 guarded descent: last ~15 mm at ~10 mm/s, checking |Δfz| > 8 N if wrench is available."""
        pre_z = grasp_xyz[2] + self.guarded_step_m
        self._safe_move_l([grasp_xyz[0], grasp_xyz[1], pre_z], quat, stop_event, speed=self.move_l_speed)
        if self.dry_run_motions:
            self._safe_move_l(grasp_xyz, quat, stop_event, speed=self.guarded_speed_m_s)
            return
        # Sample fz baseline if tcp_wrench is reported by cell.state()
        with self._cell_lock:
            st0 = self.cell.state()
        wrench0 = st0.get("tcp_wrench") or st0.get("wrench")
        if wrench0 is None or len(wrench0) < 3:
            self._safe_move_l(grasp_xyz, quat, stop_event, speed=self.guarded_speed_m_s)
            return
        fz0 = float(wrench0[2])
        # Descend in small increments checking |Δfz| > guarded_fz_n
        steps = 5
        for k in range(1, steps + 1):
            z_k = pre_z - (self.guarded_step_m * k / steps)
            self._safe_move_l([grasp_xyz[0], grasp_xyz[1], z_k], quat, stop_event, speed=self.guarded_speed_m_s)
            with self._cell_lock:
                stk = self.cell.state()
            wk = stk.get("tcp_wrench") or stk.get("wrench")
            if wk is not None and len(wk) >= 3 and abs(float(wk[2]) - fz0) > self.guarded_fz_n:
                # Contact detected: back off 1 mm before closing
                self._safe_move_l([grasp_xyz[0], grasp_xyz[1], z_k + 0.001], quat, stop_event, speed=self.guarded_speed_m_s)
                break

    def run_stage1(
        self,
        prompt: str,
        stop_event: threading.Event,
        needed_colors: Sequence[str] = ("beige", "black", "blue"),
    ) -> StageResult:
        """Survey source bin from source_above, restrict hits to source_bin, rank, hover & re-centre."""
        t0 = time.monotonic()
        self._target_xyz = None
        self._target_candidate = None
        if self._estop_latched.is_set():
            return StageResult(ok=False, reason="E-STOP latched; reset required", error_kind="estopped")
        calib_err = self._require_live_calibration()
        if calib_err:
            return StageResult(ok=False, reason=calib_err, error_kind="uncalibrated")
        try:
            from forgis.cell import load_pose

            # Refuse to run without an explicit source_above pose (never silently use home!).
            if not self.dry_run_motions:
                load_pose(self.source_pose)
            self._move_pose(self.source_pose, stop_event=stop_event)
            if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                return StageResult(ok=False, reason="stopped before scan", error_kind="stopped",
                                   elapsed_s=time.monotonic() - t0)

            self._command_gripper_mm(self.block_grasp_width_mm + self.preopen_margin_mm, stop_event=stop_event)
            bgr, _, st = self.capture_settled_cam2(stop_event)
            if bgr is None:
                return StageResult(ok=False, reason="failed to decode cam2 survey image", elapsed_s=time.monotonic() - t0)

            h, w = bgr.shape[:2]
            raw_dets = detect_blocks(bgr, calib=self.calib, empty_bin_bgr=self.empty_bin_bgr)
            # Restrict detections strictly to hits inside source_bin + wall clearance BEFORE tracking prev_detections
            # (so blocks placed in the kit/reject bin can NEVER count as 'newly appeared' on the next survey!).
            in_bin: list[tuple[BlockDetection, np.ndarray]] = []
            for cand in raw_dets:
                proj = self.calib.pixel_to_plane_base(
                    cand.u, cand.v, w, h, st["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m
                )
                if proj is None or not self.workspace.contains(proj):
                    continue
                grasp_z_cand = self.safe_grasp_z_m(float(proj[0]), float(proj[1]))
                wall_ok, _ = self.check_bin_wall_clearance(float(proj[0]), float(proj[1]), grasp_z_cand)
                if not wall_ok:
                    continue
                in_bin.append((cand, proj))

            in_bin_dets = [pair[0] for pair in in_bin]
            ranked = rank_candidates(
                in_bin_dets,
                needed_colors=needed_colors,
                image_size=(w, h),
                prev_detections=self._prev_detections,
            )
            self._prev_detections = in_bin_dets
            if not ranked:
                return StageResult(
                    ok=False,
                    reason="empty_survey: no candidate inside source bin with safe wall clearance",
                    error_kind="empty_survey",
                    elapsed_s=time.monotonic() - t0,
                )

            chosen = ranked[0]
            # Recover exact projected XYZ for chosen candidate
            hit = next(
                proj for cand, proj in in_bin if cand.u == chosen.u and cand.v == chosen.v and cand.color == chosen.color
            )
            self._target_candidate = chosen

            # Move to hover with cam2 centered over the candidate
            base_R_tcp = quat_xyzw_to_rotmat(*st["tcp_pose"][3:])
            cam_xy_in_tcp = np.array([self.calib.tcp_T_camera[0, 3], self.calib.tcp_T_camera[1, 3], 0.0])
            tcp_shift = base_R_tcp @ cam_xy_in_tcp
            hover_z = max(self.workspace.z_min, float(hit[2]) + self.inspect_height_m)
            hover_xyz = [float(hit[0] - tcp_shift[0]), float(hit[1] - tcp_shift[1]), hover_z]
            if not self.workspace.contains(hover_xyz):
                hover_xyz = [float(hit[0]), float(hit[1]), hover_z]
            self._safe_move_l(hover_xyz, list(st["tcp_pose"][3:]), stop_event)

            # PLAN.md §2.2 item 5: re-centre at hover — same colour ONLY + strict max XY jump (<= 30 mm) so we
            # never jump onto a neighbouring block!
            bgr_h, _, st_h = self.capture_settled_cam2(stop_event)
            if bgr_h is not None and not stop_event.is_set() and not self._estop_latched.is_set():
                dets_h = detect_blocks(bgr_h, calib=self.calib)
                same_color = [d for d in dets_h if d.color == chosen.color]
                best_refined: np.ndarray | None = None
                best_dist = float("inf")
                for det in same_color:
                    refined = self.calib.pixel_to_plane_base(
                        det.u, det.v, bgr_h.shape[1], bgr_h.shape[0],
                        st_h["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m,
                    )
                    if refined is None or not self.workspace.contains(refined):
                        continue
                    ref_z = self.safe_grasp_z_m(float(refined[0]), float(refined[1]))
                    ref_wall_ok, _ = self.check_bin_wall_clearance(float(refined[0]), float(refined[1]), ref_z)
                    if not ref_wall_ok:
                        continue
                    dist_xy = math.hypot(float(refined[0]) - float(hit[0]), float(refined[1]) - float(hit[1]))
                    if dist_xy <= self.max_hover_redetect_jump_m and dist_xy < best_dist:
                        best_dist = dist_xy
                        best_refined = refined
                if best_refined is not None:
                    hit = best_refined
            self._target_xyz = hit
            return StageResult(
                ok=True,
                reason=f"hovering & re-centred over {chosen.color}{' (NEW)' if chosen.newly_appeared else ''}",
                steps=3,
                elapsed_s=time.monotonic() - t0,
            )
        except Exception as exc:
            return StageResult(ok=False, reason=f"fallback stage 1 failed: {exc}", elapsed_s=time.monotonic() - t0)

    def hold_and_inspect(
        self, stop_event: threading.Event, inspect_fn: Callable[[bytes], InspectionVerdict]
    ) -> tuple[InspectionVerdict, bytes | None]:
        bgr, raw, _ = self.capture_settled_cam2(stop_event)
        if stop_event.is_set():
            return InspectionVerdict(None, False, 0.0, "stopped during inspection", "aborted", 0.0), raw
        if bgr is not None:
            ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok:
                raw = enc.tobytes()
        return inspect_fn(raw), raw

    def _acquire_hover_target(
        self, stop_event: threading.Event, expected_color: str | None = None, max_offset_m: float = 0.06
    ) -> np.ndarray | None:
        """Acquire a fresh target inside source_bin directly under the current hover pose (used after learned Stage 1)."""
        if self.cell is None:
            return None
        bgr_h, _, st_h = self.capture_settled_cam2(stop_event)
        if bgr_h is None or "tcp_pose" not in st_h:
            return None
        dets_h = detect_blocks(bgr_h, calib=self.calib)
        if expected_color:
            dets_h = [d for d in dets_h if d.color == expected_color]
        if not dets_h:
            return None
        # Reference XY = where cam2 optical centre projects onto the bin floor
        cam_center = self.calib.pixel_to_plane_base(
            bgr_h.shape[1] / 2.0, bgr_h.shape[0] / 2.0, bgr_h.shape[1], bgr_h.shape[0],
            st_h["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m,
        )
        ref_xy = (
            (float(cam_center[0]), float(cam_center[1]))
            if cam_center is not None
            else (float(st_h["tcp_pose"][0]), float(st_h["tcp_pose"][1]))
        )
        best: np.ndarray | None = None
        best_dist = float("inf")
        for det in dets_h:
            proj = self.calib.pixel_to_plane_base(
                det.u, det.v, bgr_h.shape[1], bgr_h.shape[0],
                st_h["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m,
            )
            if proj is None or not self.workspace.contains(proj):
                continue
            gz = self.safe_grasp_z_m(float(proj[0]), float(proj[1]))
            wall_ok, _ = self.check_bin_wall_clearance(float(proj[0]), float(proj[1]), gz)
            if not wall_ok:
                continue
            dist = math.hypot(float(proj[0]) - ref_xy[0], float(proj[1]) - ref_xy[1])
            if dist <= max_offset_m and dist < best_dist:
                best_dist = dist
                best = proj
        return best

    def run_stage2(
        self,
        prompt: str,
        decision: RouteDecision,
        stop_event: threading.Event,
        expected_color: str | None = None,
    ) -> StageResult:
        """Pre-open via width map, guarded descent, grasp, lift above rim before transit, place/flip."""
        t0 = time.monotonic()
        if self._estop_latched.is_set():
            return StageResult(ok=False, reason="E-STOP latched; reset required", error_kind="estopped")
        if self._soft_stopped.is_set() or stop_event.is_set():
            return StageResult(ok=False, reason="stopped by operator", error_kind="stopped")
        calib_err = self._require_live_calibration()
        if calib_err:
            return StageResult(ok=False, reason=calib_err, error_kind="uncalibrated", elapsed_s=time.monotonic() - t0)
        if decision == RouteDecision.KIT:
            dest_pose = self.kit_pose
        elif decision == RouteDecision.FLIP:
            dest_pose = self.staging_pose
        else:
            dest_pose = self.reject_pose
        try:
            hit = self._target_xyz
            if hit is None:
                # Learned Stage 1 + Scripted Stage 2: acquire a fresh target directly beneath hover (never reuse stale!)
                hit = self._acquire_hover_target(stop_event, expected_color=expected_color)
                if hit is None:
                    self.lift_straight_up(0.25)
                    return StageResult(
                        ok=False,
                        reason="no fresh target under hover inside source_bin for scripted stage 2",
                        error_kind="no_target",
                        elapsed_s=time.monotonic() - t0,
                    )

            from forgis.cell import load_pose

            if not self.dry_run_motions:
                load_pose(dest_pose)
            self._check_not_stopped(stop_event)
            st = self.cell.state()
            if not self.dry_run_motions and st.get("mode") != "ready":
                err_kind = "protective_stop" if "protective" in str(st.get("mode", "")).lower() else "not_ready"
                return StageResult(ok=False, reason=f"arm not ready ({st.get('mode')})", error_kind=err_kind,
                                   elapsed_s=time.monotonic() - t0)
            quat = list(st["tcp_pose"][3:])

            grasp_z = self.safe_grasp_z_m(float(hit[0]), float(hit[1]))
            transit_z = self._effective_transit_z_m()
            above = [float(hit[0]), float(hit[1]), max(grasp_z + self.approach_height_m, transit_z)]
            grasp = [float(hit[0]), float(hit[1]), grasp_z]
            lift = [float(hit[0]), float(hit[1]), transit_z]

            # Pre-open to block width + 12-16 mm actual via width map (§6)
            self._command_gripper_mm(self.block_grasp_width_mm + self.preopen_margin_mm, stop_event=stop_event)
            self._safe_move_l(above, quat, stop_event)
            self._guarded_descend(grasp, quat, stop_event)

            self._check_not_stopped(stop_event)
            if self.dry_run_motions:
                self._planned_motions.append(f"dry-run: gripper_move(close, force={self.gripper_force_n})")
                held_width = self.gripper_calib.actual_mm_to_command_m(self.block_grasp_width_mm)
            else:
                # cell-api 0.4.0: gripper_close() takes no args; gripper_move(width, force) gives force-limited close
                self.cell.gripper_move(self.gripper_calib.empty_close_m, self.gripper_force_n)
                gs = self.cell.gripper_state()
                held_width = gs.get("width") if isinstance(gs, dict) else None

            # Always lift clear above bin rim before moving sideways (§6)
            self._safe_move_l(lift, quat, stop_event)

            self._move_pose(dest_pose, stop_event=stop_event)
            if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                return StageResult(ok=False, reason="stopped before release", error_kind="stopped",
                                   min_gripper_width_m=held_width, elapsed_s=time.monotonic() - t0)

            self._check_not_stopped(stop_event)
            if self.dry_run_motions:
                self._planned_motions.append("dry-run: gripper_open()")
                after_width = self.gripper_calib.open_width_m
            else:
                self.cell.gripper_open()
                gs_after = self.cell.gripper_state()
                after_width = gs_after.get("width") if isinstance(gs_after, dict) else None

            reopened = after_width is not None and after_width >= 0.08
            return StageResult(
                ok=reopened,
                reason=f"placed in {dest_pose}" if reopened else f"gripper did not reopen ({after_width})",
                min_gripper_width_m=held_width,
                last_gripper_width_m=after_width,
                steps=6,
                elapsed_s=time.monotonic() - t0,
            )
        except Exception as exc:
            if not self._soft_stopped.is_set() and not stop_event.is_set():
                self.emergency_stop()
            return StageResult(ok=False, reason=f"fallback stage 2 failed: {exc}", elapsed_s=time.monotonic() - t0)
        finally:
            # Always clear target after Stage 2 so the next cycle can NEVER reuse a stale target!
            self._target_xyz = None
            self._target_candidate = None

    def soft_stop(self) -> str:
        """Stop active motion without latching E-STOP; aborts any in-flight go_home/_move_pose RPC."""
        self._soft_stopped.set()
        if self.estop_cell is None or self.dry_run_motions:
            return "dry-run: soft stop"
        fn = getattr(self.estop_cell, "stop", None)
        if callable(fn):
            try:
                return f"stop={fn()}"
            except Exception as exc:
                return f"stop=err({type(exc).__name__})"
        return "soft stop"

    def emergency_stop(self) -> str:
        """LOCK-FREE latched immediate E-STOP: calls stop() + gripper_stop() without acquiring any lock."""
        self._estop_latched.set()
        if self.estop_cell is None or self.dry_run_motions:
            return "dry-run: emergency stop (latched)"
        msgs = []
        for fn_name in ("stop", "gripper_stop"):
            fn = getattr(self.estop_cell, fn_name, None)
            if callable(fn):
                try:
                    msgs.append(f"{fn_name}={fn()}")
                except Exception as exc:
                    msgs.append(f"{fn_name}=err({type(exc).__name__})")
        return "; ".join(msgs) or "latched"
