"""Calibrated fisheye pixel-to-base projection, survey ranking, and scripted top-down fallback picker (PLAN.md §4 & §6).

Uses:
  - config/calibration/cam2.json (OpenCV cv2.fisheye.* with D = [k1..k4], tcp_T_camera, ~900 px full-res valid radius)
  - config/floor.json (bin-floor plane z(x, y) = a*x + b*y + c from scripts/board_plane.py, or flat bin_floor_z_m)
  - config/gripper.json (Robotiq 2F-140 width map actual_mm <-> commanded_m / reading_m, plus fingertip-rise curve Δ(w))

Heights: config/floor.json holds the SURFACES (table, bin floor, rim top; scripts/board_plane.py, touch_off.py rim).
Every motion target here is a TCP z (the cell's TCP, 0.240 m from the flange, the stock 2F-140's tips); our pink
fingertips end 0.272 m from the flange, forgis.tool.FINGERTIP_BELOW_TCP_M = 32 mm below the TCP with the tool down, so
every height that targets the fingertips (grasp depth, floor guard, workspace floor, rim and wall clearance, transit)
adds those 32 mm. The hover (inspect_height_m) is a camera distance and stays TCP-based, but rises near a wall
(hover_xyz).

Implements PLAN.md §2.2 item 5 & §6:
  - Grasp height TCP z = floor_plane(x, y) + h_c - Δ(w_block) + 0.032, checked against fingertip-floor clearance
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
import warnings
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from forgis import tool as _tool
from forgis.ik_move import _R_to_quat_xyzw, move_l_with_ik_fallback
from forgis.inspector import detect_torn_rows, repair_torn_rows
from forgis.kit_state import (
    InspectionVerdict,
    RouteDecision,
    check_grasp_width as _legacy_check_grasp_width,
)
from forgis.orchestrator import (
    CORRUPT_FLOOR_FALLBACK_Z_M,
    RobotTelemetry,
    StageResult,
    _flip_jpeg_180,
    _StopGuardedCell,
)

ROOT = Path(__file__).resolve().parents[1]
CAM2_CALIB_PATH = ROOT / "config" / "calibration" / "cam2.json"
FLOOR_CONFIG_PATH = ROOT / "config" / "floor.json"
GRIPPER_CONFIG_PATH = ROOT / "config" / "gripper.json"
DEFAULT_TABLE_Z_M = 0.0  # placeholder for dry-run/tests only (live mode requires config/floor.json: board_plane.py)
FINGERTIP_BELOW_TCP_M = _tool.FINGERTIP_BELOW_TCP_M  # 0.032: pink fingertips' ends below the cell's TCP (tool down)
VALID_RADIUS_FULLRES_PX = 900.0

# PLAN.md §4 motion defaults (always pass speed & accel explicitly; 0 uses cell's slow default)
DEFAULT_LINEAR_ACCEL = 0.8   # m/s^2
DEFAULT_JOINT_ACCEL = 1.2    # rad/s^2
DEFAULT_SETTLE_S = 0.4

# PLAN.md §5.3 staging-pad tilt-release flip defaults & hard bounds
FLIP_TILT_MIN_DEG = 85.0
FLIP_TILT_MAX_DEG = 125.0
DEFAULT_FLIP_TILT_DEG = 115.0
DEFAULT_FLIP_RELEASE_HEIGHT_M = 0.015  # 1.5 cm above staging pad (within 1-2 cm spec)
DEFAULT_REAL_STAGING_ABOVE_XY_M = (0.5389, 0.3398)  # PR #30 config/poses.json staging_above TCP XY
DEFAULT_REAL_STAGING_PAD_XY_M = (0.561, 0.343)      # Measured staging pad centre (m, base frame)
DEFAULT_REJECT_BOX_XY_M = (0.5433, 0.5781)          # Blue reject box / reject_above TCP XY (tilt away from this!)

# Raised staging platform geometry & safety clearance constants (Stanley's 22-24 cm raised-platform FLIP PLAN)
RAISED_PLATFORM_MIN_HEIGHT_M = 0.02                 # > 2 cm above table activates raised-platform 3D keep-out & hover
DEFAULT_STAGING_PAD_FAR_EDGE_M = 0.08               # <= 8 cm past pad_xy away from base so 2F-140 body overhangs cleanly
DEFAULT_STAGING_PAD_NEAR_EXTENT_M = 0.14            # >= 12 cm toward base to catch the tumbling block on top
DEFAULT_STAGING_PAD_HALF_WIDTH_M = 0.12             # lateral half-width around pad_xy (m)
MIN_RAISED_PAD_TRANSIT_TIPS_CLEARANCE_M = 0.08      # min fingertip clearance above pad_top_z on sideways transits
MIN_RAISED_PAD_STAGING_TIPS_CLEARANCE_M = 0.10      # min fingertip clearance above pad_top_z at staging_above (~0.33-0.35 m for H=0.22-0.24 m)
PLATFORM_KEEPOUT_MARGIN_M = 0.015                   # 3D keep-out box margin for upper arm / body / camera on transits
PLATFORM_OVERHANG_WALL_MARGIN_M = 0.005             # side-wall margin outside solid footprint for overhanging links in flip

# Rigid TCP-frame upper hardware offsets matching forgis/fk.py (protecting cam2, wrist_3/flange, and wrist_2
# even when plan_tilt_release_flip is invoked without 6-DOF joint state).
_DEFAULT_CAM2_IN_TCP_M = (0.00089, -0.05381, -0.16355)  # config/calibration/cam2.json tcp_T_camera[:3, 3]
_GRIPPER_BODY_ALONG_TOOL_Z_FROM_TCP_M = 0.126 - _tool.TCP_FROM_TOOL0_M  # -0.114 m (forgis.fk.GRIPPER_BODY_FROM_TOOL0_M)
_GRIPPER_BODY_RADIUS_M = 0.0475                                         # forgis.fk.GRIPPER_BODY_RADIUS_M
_WRIST3_ALONG_TOOL_Z_FROM_TCP_M = -_tool.TCP_FROM_TOOL0_M           # -0.240 m from TCP to flange/wrist_3
_WRIST2_ALONG_TOOL_Z_FROM_TCP_M = -(_tool.TCP_FROM_TOOL0_M + 0.1156)  # -0.3556 m from TCP to wrist_2 on UR12e_2
_ARM_LINK_RADIUS_M = 0.060
_ARM_EXTRA_FLOOR_MARGIN_M = 0.015     # +0.005 min_floor_clearance_m => 0.020 m (forgis.fk.ARM_FLOOR_MARGIN_M)
_CAMERA_RADIUS_M = 0.035
_CAMERA_EXTRA_FLOOR_MARGIN_M = 0.010  # +0.005 min_floor_clearance_m => 0.015 m (forgis.fk.CAMERA_FLOOR_MARGIN_M)
_BODY_EXTRA_FLOOR_MARGIN_M = 0.015    # +0.005 min_floor_clearance_m => 0.020 m (forgis.fk.GRIPPER_BODY_FLOOR_MARGIN_M)

# Flat-lying terminal block widths (mm, measured on real RS PRO 878-7496 & Wieland WTN 4 blocks).
FLAT_GRASP_WIDTH_RS_PRO_MM = 46.5   # RS PRO 878-7496 (blue, black)
FLAT_GRASP_WIDTH_WTN4_MM = 40.9     # Wieland WTN 4 (grey, gray)
DEFAULT_FLAT_GRASP_WIDTH_MM = FLAT_GRASP_WIDTH_RS_PRO_MM  # safe default for unknown / beige
MAX_CALIBRATED_RULER_GAP_MM = 67.0  # widest calibrated ruler gap in config/gripper.json (0.090 m command)

# wrist_3 cable-wrap protection (cam2 + 2F-140 cables; matches scripts/jog_home.py unwind_wrist3).
DEFAULT_HOME_WRIST3_DEG = -44.93    # fallback when config/poses.json is unavailable
MAX_WRIST3_GRASP_FROM_HOME_DEG = 180.0
MAX_WRIST3_FROM_HOME_DEG = 200.0


def _load_home_wrist3_deg() -> float:
    """Return home pose's wrist_3 angle (deg) from config/poses.json (fallback -44.93 deg)."""
    try:
        from forgis.cell import load_pose

        joints = load_pose("home")
        if len(joints) >= 6 and math.isfinite(float(joints[5])):
            return float(joints[5])
    except Exception:  # noqa: BLE001
        pass
    return DEFAULT_HOME_WRIST3_DEG

FLAT_GRASP_WIDTH_BY_COLOR_MM: dict[str, float] = {
    "blue": FLAT_GRASP_WIDTH_RS_PRO_MM,
    "black": FLAT_GRASP_WIDTH_RS_PRO_MM,
    "grey": FLAT_GRASP_WIDTH_WTN4_MM,
    "gray": FLAT_GRASP_WIDTH_WTN4_MM,
    "beige": DEFAULT_FLAT_GRASP_WIDTH_MM,
}


def flat_grasp_width_mm(color: str | None = None) -> float:
    """Expected flat-lying block grasp width (mm): RS PRO 46.5, Wieland WTN 4 40.9, unknown/beige 46.5."""
    if not color:
        return DEFAULT_FLAT_GRASP_WIDTH_MM
    return FLAT_GRASP_WIDTH_BY_COLOR_MM.get(str(color).strip().lower(), DEFAULT_FLAT_GRASP_WIDTH_MM)

_TZ_OFFSETS_H: dict[str, int] = {
    "UTC": 0, "GMT": 0, "WET": 0, "Z": 0,
    "BST": 1, "WEST": 1, "CET": 1,
    "CEST": 2, "EET": 2,
    "EEST": 3,
    "EST": -5, "EDT": -4,
    "CST": -6, "CDT": -5,
    "MST": -7, "MDT": -6,
    "PST": -8, "PDT": -7,
}


def _finite_float(val: Any, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} is not finite: {val!r}")
    return f


def _parse_measured_timestamp(raw: str | None) -> tuple[datetime, str | None] | None:
    """Parse a floor.json 'measured' timestamp (e.g. '2026-12-12 13:51:59 GMT', '2026-12-12 18:10:02 CET',
    or ISO-8601) into (utc_or_naive_datetime, unknown_tz_tag). Returns None for non-timestamp strings."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    iso_s = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    try:
        dt = datetime.fromisoformat(iso_s)
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc), None
        return dt, None
    except ValueError:
        pass
    parts = s.rsplit(" ", 1)
    if len(parts) == 2:
        dt_part, tz_part = parts[0].strip(), parts[1].strip()
        try:
            naive = datetime.strptime(dt_part, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
        tz_upper = tz_part.upper()
        if tz_upper in _TZ_OFFSETS_H:
            tz = timezone(timedelta(hours=_TZ_OFFSETS_H[tz_upper]))
            return naive.replace(tzinfo=tz).astimezone(timezone.utc), None
        try:
            dt_z = datetime.strptime(f"{dt_part} {tz_part.replace(':', '')}", "%Y-%m-%d %H:%M:%S %z")
            return dt_z.astimezone(timezone.utc), None
        except ValueError:
            return naive, tz_upper
    return None


def _compare_measured_timestamps(a: str | None, b: str | None) -> int | None:
    """Compare two 'measured' timestamps: -1 if a < b, 0 if equal, +1 if a > b, None if incomparable."""
    pa = _parse_measured_timestamp(a)
    pb = _parse_measured_timestamp(b)
    if pa is None or pb is None:
        return None
    dta, tza = pa
    dtb, tzb = pb
    if (dta.tzinfo is None) != (dtb.tzinfo is None):
        return None
    if dta.tzinfo is None and tza != tzb:
        return None
    if dta < dtb:
        return -1
    if dta > dtb:
        return 1
    return 0


@dataclass(frozen=True)
class BinFootprint:
    """Source bin inner XY bounds and wall height in UR12e base frame (m), for wall-clearance & finger rejection."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    wall_top_z_m: float = 0.130  # z of the rim top itself; placeholder only (live mode requires a measured one)
    has_wall_top_z: bool = False
    fingertip_from_tool0_m: float | None = None  # the fingertip length touch_off.py rim converted its touches with
                                                 # (None: older file, TCP heights); live mode needs forgis.tool's
    measured: str | None = None                  # timestamp string written by scripts/touch_off.py rim
    bin_floor_measured: str | None = None        # bin_floor.measured snapshot recorded when rim ran

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= float(x) <= self.x_max and self.y_min <= float(y) <= self.y_max

    def contains_with_margin(self, x: float, y: float, margin_m: float,
                             margin_y_m: float | None = None) -> tuple[bool, str]:
        my = margin_m if margin_y_m is None else margin_y_m
        if x < self.x_min + margin_m or x > self.x_max - margin_m:
            return False, (
                f"x={x:.3f} m violates bin wall clearance [{self.x_min + margin_m:.3f}, {self.x_max - margin_m:.3f}]"
            )
        if y < self.y_min + my or y > self.y_max - my:
            return False, (
                f"y={y:.3f} m violates bin wall clearance [{self.y_min + my:.3f}, {self.y_max - my:.3f}]"
            )
        return True, "inside bin with wall clearance"


@dataclass(frozen=True)
class StagingPlatform:
    """Raised staging flip platform modeled as a 3D oriented box anchored at `center_xy_m`.

    Local horizontal frame in UR12e base XY:
      - `u_rad`: unit vector along base -> `center_xy_m` (away from base, toward the far overhang edge)
      - `u_lat`: `(-u_rad[1], +u_rad[0])` (lateral axis)
    Solid box spans:
      - `s in [-near_extent_m, +far_edge_m]` along `u_rad`
      - `t in [-half_width_m, +half_width_m]` along `u_lat`
      - `z in [table_z_m, table_z_m + height_m]`
    """

    center_xy_m: tuple[float, float] = DEFAULT_REAL_STAGING_PAD_XY_M
    height_m: float = 0.0
    far_edge_m: float = DEFAULT_STAGING_PAD_FAR_EDGE_M
    near_extent_m: float = DEFAULT_STAGING_PAD_NEAR_EXTENT_M
    half_width_m: float = DEFAULT_STAGING_PAD_HALF_WIDTH_M
    overhang_clear: bool = False
    flip_tilt_deg: float | None = None
    measured: str | None = None
    source: str = "default"

    @property
    def is_raised(self) -> bool:
        return self.height_m > RAISED_PLATFORM_MIN_HEIGHT_M

    def axes_xy(self) -> tuple[tuple[float, float], tuple[float, float]]:
        cx, cy = float(self.center_xy_m[0]), float(self.center_xy_m[1])
        n = math.hypot(cx, cy)
        if n > 1e-6:
            ux, uy = cx / n, cy / n
        else:
            ux, uy = 1.0, 0.0
        return (ux, uy), (-uy, ux)

    def local_st(self, x: float, y: float) -> tuple[float, float]:
        (ux, uy), (lx, ly) = self.axes_xy()
        dx = float(x) - float(self.center_xy_m[0])
        dy = float(y) - float(self.center_xy_m[1])
        return dx * ux + dy * uy, dx * lx + dy * ly

    def top_z_m(self, table_z_m: float) -> float:
        return float(table_z_m) + float(self.height_m)

    def footprint_distance_m(self, x: float, y: float) -> float:
        """Signed 2D distance (m) to the platform top rectangle (> 0 outside, <= 0 inside)."""
        s, t = self.local_st(x, y)
        ds = max(-self.near_extent_m - s, s - self.far_edge_m, 0.0)
        dt = max(-self.half_width_m - t, t - self.half_width_m, 0.0)
        if ds > 0.0 or dt > 0.0:
            return math.hypot(ds, dt)
        return -min(s + self.near_extent_m, self.far_edge_m - s, t + self.half_width_m, self.half_width_m - t)

    def contains_xy(self, x: float, y: float, margin_m: float = 0.0) -> bool:
        """Return True if (x, y) lies inside the platform footprint shrunk by `margin_m` (negative expands)."""
        return self.footprint_distance_m(x, y) <= -float(margin_m) + 1e-9

    def box_distance_3d_m(self, xyz: Sequence[float], table_z_m: float) -> float:
        """Signed 3D distance (m) from `xyz` to the solid platform box (> 0 outside, <= 0 inside)."""
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        s, t = self.local_st(x, y)
        z_lo = float(table_z_m)
        z_hi = z_lo + float(self.height_m)
        ds = max(-self.near_extent_m - s, s - self.far_edge_m, 0.0)
        dt = max(-self.half_width_m - t, t - self.half_width_m, 0.0)
        dz = max(z_lo - z, z - z_hi, 0.0)
        if ds > 0.0 or dt > 0.0 or dz > 0.0:
            return math.sqrt(ds * ds + dt * dt + dz * dz)
        return -min(
            s + self.near_extent_m,
            self.far_edge_m - s,
            t + self.half_width_m,
            self.half_width_m - t,
            z - z_lo,
            z_hi - z,
        )

    def check_link_points_clear(
        self,
        pts: dict[str, np.ndarray],
        table_z_m: float,
        *,
        min_clearance_m: float = PLATFORM_KEEPOUT_MARGIN_M,
        tip_clearance_m: float = 0.0045,
        overhang_flip_mode: bool = False,
        overhang_wall_margin_m: float = PLATFORM_OVERHANG_WALL_MARGIN_M,
    ) -> tuple[bool, float, str]:
        """Verify robot link points clear the 3D platform keep-out box (transits) or vertical side walls (overhang flip)."""
        if not self.is_raised:
            return True, float("inf"), "platform not raised"
        top_z = self.top_z_m(table_z_m)
        upper_radii: tuple[tuple[str, float], ...] = (
            ("elbow", _ARM_LINK_RADIUS_M),
            ("wrist_1", _ARM_LINK_RADIUS_M),
            ("wrist_2", _ARM_LINK_RADIUS_M),
            ("wrist_3", _ARM_LINK_RADIUS_M),
            ("gripper_body", _GRIPPER_BODY_RADIUS_M),
            ("camera", _CAMERA_RADIUS_M),
        )
        worst_clr = float("inf")
        worst_detail = "clear"

        if overhang_flip_mode:
            # Any upper link whose bottom dips below pad_top_z + min_clearance_m MUST sit strictly outside the solid
            # footprint (beyond far edge + link radius) so nothing clips the platform's vertical wall!
            for lname, rad in upper_radii:
                p = pts.get(lname)
                if p is None:
                    continue
                pz = float(p[2])
                if pz - rad < top_z + min_clearance_m:
                    wclr = self.footprint_distance_m(float(p[0]), float(p[1])) - rad
                    if wclr < worst_clr:
                        worst_clr = wclr
                        worst_detail = (
                            f"{lname} side-wall clearance {wclr * 1000:+.1f} mm "
                            f"(z_bot={pz - rad:.3f} m < pad_top+{min_clearance_m * 1000:.0f} mm)"
                        )
                    if wclr < overhang_wall_margin_m - 1e-6:
                        return False, wclr, (
                            f"{lname} clips raised platform side wall "
                            f"(clearance {wclr * 1000:+.1f} mm < {overhang_wall_margin_m * 1000:.1f} mm)"
                        )
            return True, worst_clr, worst_detail

        # General non-flip transit / motion keep-out: EVERY link clears the 3D solid platform box.
        for lname, rad in upper_radii:
            p = pts.get(lname)
            if p is None:
                continue
            clr = self.box_distance_3d_m(p, table_z_m) - rad
            if clr < worst_clr:
                worst_clr = clr
                worst_detail = f"{lname} clearance {clr * 1000:+.1f} mm"
            if clr < min_clearance_m - 1e-6:
                return False, clr, (
                    f"{lname} intersects raised platform keep-out box "
                    f"(clearance {clr * 1000:+.1f} mm < {min_clearance_m * 1000:.1f} mm)"
                )
        for tip_key in ("fingertips", "tcp", "finger_block_a", "finger_block_b"):
            p = pts.get(tip_key)
            if p is None:
                continue
            clr = self.box_distance_3d_m(p, table_z_m)
            if clr < worst_clr:
                worst_clr = clr
                worst_detail = f"{tip_key} clearance {clr * 1000:+.1f} mm"
            if clr < tip_clearance_m - 1e-6:
                return False, clr, (
                    f"{tip_key} intersects raised platform keep-out box "
                    f"(clearance {clr * 1000:+.1f} mm < {tip_clearance_m * 1000:.1f} mm)"
                )
        return True, worst_clr, worst_detail

    def check_rigid_tcp_clear(
        self,
        xyz: Sequence[float],
        R: np.ndarray,
        table_z_m: float,
        *,
        tcp_T_camera: np.ndarray | None = None,
        min_clearance_m: float = PLATFORM_KEEPOUT_MARGIN_M,
        tip_clearance_m: float = 0.0045,
        overhang_flip_mode: bool = False,
        overhang_wall_margin_m: float = PLATFORM_OVERHANG_WALL_MARGIN_M,
    ) -> tuple[bool, float, str]:
        """Rigid TCP-frame platform check (when 6-DOF joints are unavailable, e.g. dry-run / pure Cartesian)."""
        p_tcp = np.asarray([float(xyz[0]), float(xyz[1]), float(xyz[2])], dtype=np.float64)
        tool_z = R[:, 2]
        if tcp_T_camera is not None and np.asarray(tcp_T_camera).shape == (4, 4):
            p_cam_local = np.asarray(tcp_T_camera[:3, 3], dtype=np.float64)
        else:
            p_cam_local = np.asarray(_DEFAULT_CAM2_IN_TCP_M, dtype=np.float64)
        pts = {
            "tcp": p_tcp,
            "fingertips": p_tcp + FINGERTIP_BELOW_TCP_M * tool_z,
            "gripper_body": p_tcp + _GRIPPER_BODY_ALONG_TOOL_Z_FROM_TCP_M * tool_z,
            "camera": p_tcp + R @ p_cam_local,
            "wrist_3": p_tcp + _WRIST3_ALONG_TOOL_Z_FROM_TCP_M * tool_z,
            "wrist_2": p_tcp + _WRIST2_ALONG_TOOL_Z_FROM_TCP_M * tool_z,
        }
        return self.check_link_points_clear(
            pts,
            table_z_m,
            min_clearance_m=min_clearance_m,
            tip_clearance_m=tip_clearance_m,
            overhang_flip_mode=overhang_flip_mode,
            overhang_wall_margin_m=overhang_wall_margin_m,
        )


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
    table_measured: str | None = None
    bin_floor_measured: str | None = None
    table_plane_abc: tuple[float, float, float] | None = None
    staging_platform: StagingPlatform | None = None

    @property
    def bin_floor_z_m(self) -> float:
        if self.mean_bin_floor_z_m is not None:
            return self.mean_bin_floor_z_m
        return self.plane_abc[2]

    def z_at(self, x: float, y: float) -> float:
        a, b, c = self.plane_abc
        return a * float(x) + b * float(y) + c

    def to_fk_floor_dict(self) -> dict[str, Any]:
        """Build a fail-closed floor dict matching `forgis.fk.load_floor` (empty dict refuses when uncalibrated)."""
        if self.source.startswith("corrupt:"):
            return {}
        if self.table_plane_abc is not None:
            table_abc = [float(v) for v in self.table_plane_abc]
        elif self.has_table_z:
            table_abc = [0.0, 0.0, float(self.table_z_m)]
        else:
            return {}
        out: dict[str, Any] = {
            "table_plane_abc": table_abc,
            "table_z_m": float(self.table_z_m),
        }
        if self.table_points:
            out["table"] = {"points": [list(pt) for pt in self.table_points]}
        if self.has_bin_floor:
            out["plane_abc"] = [float(v) for v in self.plane_abc]
            if self.bin_points:
                out["bin_floor"] = {"points": [list(pt) for pt in self.bin_points]}
        if self.source_bin is not None:
            sb = self.source_bin
            out["source_bin"] = {
                "x_min": float(sb.x_min),
                "x_max": float(sb.x_max),
                "y_min": float(sb.y_min),
                "y_max": float(sb.y_max),
            }
        return out

    @classmethod
    def load(cls, path: Path | str = FLOOR_CONFIG_PATH) -> "FloorConfig":
        p = Path(path)
        if not p.is_file():
            return cls()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError(f"expected JSON object, got {type(data).__name__}")
            return cls._from_dict(data, p)
        except (OSError, ValueError, TypeError) as exc:
            warnings.warn(
                f"corrupt/unreadable floor config {p}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return cls(source=f"corrupt:{p}: {exc}")

    @classmethod
    def _from_dict(cls, data: dict[str, Any], p: Path) -> "FloorConfig":
        has_table_z = data.get("table_z_m") is not None
        table_z = _finite_float(data["table_z_m"], "table_z_m") if has_table_z else DEFAULT_TABLE_Z_M
        table_plane_abc: tuple[float, float, float] | None = None
        if data.get("table_plane_abc") is not None:
            raw_tp = data["table_plane_abc"]
            if not isinstance(raw_tp, (list, tuple)) or len(raw_tp) != 3:
                raise ValueError("table_plane_abc must be a 3-element list")
            table_plane_abc = tuple(_finite_float(v, "table_plane_abc") for v in raw_tp)  # type: ignore[assignment]

        def _extract_pts(key: str) -> tuple[tuple[float, float, float], ...]:
            rec = data.get(key)
            if isinstance(rec, dict) and isinstance(rec.get("points"), list):
                return tuple(
                    (
                        _finite_float(pt[0], f"{key}.points[0]"),
                        _finite_float(pt[1], f"{key}.points[1]"),
                        _finite_float(pt[2], f"{key}.points[2]"),
                    )
                    for pt in rec["points"]
                    if isinstance(pt, (list, tuple)) and len(pt) >= 3
                )
            return ()

        def _extract_measured(key: str) -> str | None:
            rec = data.get(key)
            if isinstance(rec, dict) and isinstance(rec.get("measured"), str) and rec["measured"].strip():
                return rec["measured"].strip()
            return None

        table_pts = _extract_pts("table")
        bin_pts = _extract_pts("bin_floor")
        table_measured = _extract_measured("table")
        bin_floor_measured = _extract_measured("bin_floor") or _extract_measured("bin")

        has_bin_floor_z = False
        mean_bin_z: float | None = None
        if data.get("bin_floor_z_m") is not None:
            mean_bin_z = _finite_float(data["bin_floor_z_m"], "bin_floor_z_m")
            has_bin_floor_z = True
        elif bin_pts:
            mean_bin_z = float(np.mean([pt[2] for pt in bin_pts]))
            has_bin_floor_z = True

        ws_bounds: tuple[float, float, float, float, float, float] | None = None
        ws = data.get("workspace")
        if isinstance(ws, dict) and all(k in ws for k in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")):
            ws_bounds = (
                _finite_float(ws["x_min"], "workspace.x_min"),
                _finite_float(ws["x_max"], "workspace.x_max"),
                _finite_float(ws["y_min"], "workspace.y_min"),
                _finite_float(ws["y_max"], "workspace.y_max"),
                _finite_float(ws["z_min"], "workspace.z_min"),
                _finite_float(ws["z_max"], "workspace.z_max"),
            )

        src_bin: BinFootprint | None = None
        sb = data.get("source_bin")
        if sb is not None and not isinstance(sb, dict):
            raise ValueError(f"source_bin must be a JSON object, got {type(sb).__name__}")
        if isinstance(sb, dict) and all(k in sb for k in ("x_min", "x_max", "y_min", "y_max")):
            has_wall = sb.get("wall_top_z_m") is not None
            raw_sb_measured = sb.get("measured")
            raw_sb_bf_measured = sb.get("bin_floor_measured")
            src_bin = BinFootprint(
                x_min=_finite_float(sb["x_min"], "source_bin.x_min"),
                x_max=_finite_float(sb["x_max"], "source_bin.x_max"),
                y_min=_finite_float(sb["y_min"], "source_bin.y_min"),
                y_max=_finite_float(sb["y_max"], "source_bin.y_max"),
                wall_top_z_m=_finite_float(sb["wall_top_z_m"], "source_bin.wall_top_z_m") if has_wall else (table_z + 0.125),
                has_wall_top_z=has_wall,
                fingertip_from_tool0_m=(
                    _finite_float(sb["fingertip_from_tool0_m"], "source_bin.fingertip_from_tool0_m")
                    if isinstance(sb.get("fingertip_from_tool0_m"), (int, float))
                    else None
                ),
                measured=raw_sb_measured.strip() if isinstance(raw_sb_measured, str) and raw_sb_measured.strip() else None,
                bin_floor_measured=(
                    raw_sb_bf_measured.strip()
                    if isinstance(raw_sb_bf_measured, str) and raw_sb_bf_measured.strip()
                    else None
                ),
            )

        staging_plat: StagingPlatform | None = None
        raw_sp = data.get("staging_platform")
        if raw_sp is not None:
            if not isinstance(raw_sp, dict):
                raise ValueError(f"staging_platform must be a JSON object, got {type(raw_sp).__name__}")
            if "height_m" not in raw_sp or raw_sp["height_m"] is None:
                raise ValueError("staging_platform.height_m is required")
            sp_h = _finite_float(raw_sp["height_m"], "staging_platform.height_m")
            if sp_h < 0.0:
                raise ValueError(f"staging_platform.height_m must be >= 0, got {sp_h!r}")
            raw_xy = raw_sp.get("center_xy_m", raw_sp.get("xy_m", raw_sp.get("pad_xy_m")))
            if raw_xy is not None:
                if not isinstance(raw_xy, (list, tuple)) or len(raw_xy) != 2:
                    raise ValueError(f"staging_platform.center_xy_m must be [x, y], got {raw_xy!r}")
                sp_xy = (
                    _finite_float(raw_xy[0], "staging_platform.center_xy_m[0]"),
                    _finite_float(raw_xy[1], "staging_platform.center_xy_m[1]"),
                )
            else:
                sp_xy = DEFAULT_REAL_STAGING_PAD_XY_M
            sp_far = (
                _finite_float(raw_sp["far_edge_m"], "staging_platform.far_edge_m")
                if raw_sp.get("far_edge_m") is not None
                else DEFAULT_STAGING_PAD_FAR_EDGE_M
            )
            sp_near = (
                _finite_float(raw_sp["near_extent_m"], "staging_platform.near_extent_m")
                if raw_sp.get("near_extent_m") is not None
                else DEFAULT_STAGING_PAD_NEAR_EXTENT_M
            )
            sp_hw = (
                _finite_float(raw_sp["half_width_m"], "staging_platform.half_width_m")
                if raw_sp.get("half_width_m") is not None
                else DEFAULT_STAGING_PAD_HALF_WIDTH_M
            )
            if sp_far <= 0.0 or sp_near <= 0.0 or sp_hw <= 0.0:
                raise ValueError(
                    f"staging_platform extents must be > 0 (far_edge_m={sp_far}, near_extent_m={sp_near}, half_width_m={sp_hw})"
                )
            raw_ov = raw_sp.get("overhang_clear", raw_sp.get("pad_overhang_clear"))
            if raw_ov is not None and not isinstance(raw_ov, bool):
                raise ValueError(f"staging_platform.overhang_clear must be bool, got {raw_ov!r}")
            sp_ov = bool(raw_ov) if raw_ov is not None else False
            sp_tilt: float | None = None
            if raw_sp.get("flip_tilt_deg") is not None:
                sp_tilt = _finite_float(raw_sp["flip_tilt_deg"], "staging_platform.flip_tilt_deg")
                if not (FLIP_TILT_MIN_DEG <= sp_tilt <= FLIP_TILT_MAX_DEG):
                    raise ValueError(
                        f"staging_platform.flip_tilt_deg must be in [{FLIP_TILT_MIN_DEG:g}, {FLIP_TILT_MAX_DEG:g}], got {sp_tilt!r}"
                    )
            raw_sp_m = raw_sp.get("measured")
            sp_measured = raw_sp_m.strip() if isinstance(raw_sp_m, str) and raw_sp_m.strip() else None
            staging_plat = StagingPlatform(
                center_xy_m=sp_xy,
                height_m=sp_h,
                far_edge_m=sp_far,
                near_extent_m=sp_near,
                half_width_m=sp_hw,
                overhang_clear=sp_ov,
                flip_tilt_deg=sp_tilt,
                measured=sp_measured,
                source=str(p),
            )

        if "plane_abc" in data and len(data["plane_abc"]) == 3:
            a, b, c = (_finite_float(v, "plane_abc") for v in data["plane_abc"])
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
                table_measured=table_measured,
                bin_floor_measured=bin_floor_measured,
                table_plane_abc=table_plane_abc,
                staging_platform=staging_plat,
            )
        if isinstance(data.get("plane"), dict):
            pl = data["plane"]
            if all(k in pl for k in ("a", "b", "c")):
                return cls(
                    plane_abc=(
                        _finite_float(pl["a"], "plane.a"),
                        _finite_float(pl["b"], "plane.b"),
                        _finite_float(pl["c"], "plane.c"),
                    ),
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
                    table_measured=table_measured,
                    bin_floor_measured=bin_floor_measured,
                    table_plane_abc=table_plane_abc,
                    staging_platform=staging_plat,
                )
            if "z_m" in pl:
                z_val = _finite_float(pl["z_m"], "plane.z_m")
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
                    table_measured=table_measured,
                    bin_floor_measured=bin_floor_measured,
                    table_plane_abc=table_plane_abc,
                    staging_platform=staging_plat,
                )
        for key in ("bin_floor_z_m", "source_bin_floor_z_m", "floor_z_m", "z_m"):
            if key in data and data[key] is not None:
                z_val = _finite_float(data[key], key)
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
                    table_measured=table_measured,
                    bin_floor_measured=bin_floor_measured,
                    table_plane_abc=table_plane_abc,
                    staging_platform=staging_plat,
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
            table_measured=table_measured,
            bin_floor_measured=bin_floor_measured,
            table_plane_abc=table_plane_abc,
            staging_platform=staging_plat,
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

    @property
    def has_width_map(self) -> bool:
        """True when piecewise-linear width calibration points were loaded from config/gripper.json."""
        return len(self.width_table) >= 2 or len(self.reading_table) >= 2

    @property
    def max_calibrated_actual_mm(self) -> float | None:
        """Widest ruler gap (mm) in the loaded width map, or None if uncalibrated."""
        table = self.width_table if len(self.width_table) >= 2 else self.reading_table
        if len(table) >= 2:
            return float(table[-1][0])
        return None

    def command_m_for_actual_mm(self, actual_mm: float) -> float:
        """Piecewise-linear lookup: physical ruler gap (actual_mm) -> gripper_move() command_m (clamped safely)."""
        w = max(0.0, float(actual_mm))
        if len(self.width_table) >= 2:
            xs = [pt[0] for pt in self.width_table]
            ys = [pt[1] for pt in self.width_table]
            lo_cmd = min(ys)
            hi_cmd = min(max(self.open_width_m, max(ys)), 0.140)
            return float(min(hi_cmd, max(lo_cmd, float(np.interp(w, xs, ys)))))
        # PLAN.md §4 fallback: reading ≈ 14.8 mm + 0.88 * actual_mm
        return float(min(self.open_width_m, max(self.empty_close_m, self.empty_close_m + (self.reading_slope * w) / 1000.0)))

    def reading_m_for_actual_mm(self, actual_mm: float) -> float:
        """Piecewise-linear lookup: physical ruler gap (actual_mm) -> expected gripper_state()['width'] (m)."""
        w = max(0.0, float(actual_mm))
        table = self.reading_table if len(self.reading_table) >= 2 else self.width_table
        if len(table) >= 2:
            xs = [pt[0] for pt in table]
            ys = [pt[1] for pt in table]
            return float(np.interp(w, xs, ys))
        return float(min(self.open_width_m, max(self.empty_close_m, self.empty_close_m + (self.reading_slope * w) / 1000.0)))

    def actual_mm_for_reading_m(self, reading_m: float) -> float:
        """Inverse piecewise-linear lookup: gripper_state()['width'] (m) -> physical ruler gap (actual_mm)."""
        r = float(reading_m)
        table = self.reading_table if len(self.reading_table) >= 2 else self.width_table
        if len(table) >= 2:
            ys = [pt[0] for pt in table]
            xs = [pt[1] for pt in table]
            order = np.argsort(xs)
            return float(np.interp(r, [xs[i] for i in order], [ys[i] for i in order]))
        return max(0.0, (r - self.empty_close_m) * 1000.0 / max(1e-6, self.reading_slope))

    def actual_mm_to_command_m(self, actual_mm: float) -> float:
        """Map desired physical opening (actual mm) to cell gripper_move() command units (m)."""
        return self.command_m_for_actual_mm(actual_mm)

    def reading_m_to_actual_mm(self, reading_m: float) -> float:
        """Inverse map from cell gripper_state()['width'] (m) to physical opening (actual mm)."""
        return self.actual_mm_for_reading_m(reading_m)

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


def check_grasp_width(
    width_m: float | None,
    grasp_type: str = "any",
    *,
    gripper_calib: GripperCalibration | None = None,
    color: str | None = None,
    tolerance_mm: float = 4.5,
    empty_margin_m: float = 0.003,
) -> tuple[bool, str]:
    """Calibrated held-width grasp verification using `GripperCalibration` width_map (falls back to legacy bands).

    When `gripper_calib` carries a loaded `width_map` (e.g. real `config/gripper.json`):
      - Empty readings (< ~19 mm) fail as `empty grasp`.
      - Flat RS PRO (46.5 mm -> ~69.2 mm reading) and Wieland WTN 4 (40.9 mm -> ~63.0 mm reading) pass as
        `ok/single_flat`.
      - On-edge pinches (6..10 mm -> ~24.5..30.2 mm reading) pass as `ok/single_edge`.
      - Readings wider than `flat_max` fail as `double grasp`.

    When `gripper_calib` is None or has no `width_map`, delegates directly to `forgis.kit_state.check_grasp_width`
    so legacy callers and tests remain unchanged.
    """
    if gripper_calib is None or not gripper_calib.has_width_map:
        return _legacy_check_grasp_width(width_m, grasp_type=grasp_type)

    if width_m is None:
        return False, "no gripper width reading"
    w_m = float(width_m)
    if not math.isfinite(w_m):
        return False, f"non-finite gripper width ({width_m!r})"
    mm = w_m * 1000.0

    empty_cut_m = max(
        float(gripper_calib.empty_close_m) + float(empty_margin_m),
        gripper_calib.reading_m_for_actual_mm(2.0),
    )
    if w_m < empty_cut_m:
        return False, f"empty grasp ({mm:.1f} mm < {empty_cut_m * 1000:.1f} mm)"

    tol = max(0.5, float(tolerance_mm))
    edge_lo_m = max(empty_cut_m, gripper_calib.reading_m_for_actual_mm(3.5))
    edge_hi_m = gripper_calib.reading_m_for_actual_mm(12.5)
    rs_lo_m = gripper_calib.reading_m_for_actual_mm(FLAT_GRASP_WIDTH_RS_PRO_MM - tol)
    rs_hi_m = gripper_calib.reading_m_for_actual_mm(FLAT_GRASP_WIDTH_RS_PRO_MM + tol)
    wtn_lo_m = gripper_calib.reading_m_for_actual_mm(FLAT_GRASP_WIDTH_WTN4_MM - tol)
    wtn_hi_m = gripper_calib.reading_m_for_actual_mm(FLAT_GRASP_WIDTH_WTN4_MM + tol)

    ckey = (color or "").strip().lower()
    if ckey in ("blue", "black"):
        flat_lo_m, flat_hi_m = rs_lo_m, rs_hi_m
    elif ckey in ("grey", "gray"):
        flat_lo_m, flat_hi_m = wtn_lo_m, wtn_hi_m
    else:
        # Unknown or 'beige' (normalized alias for grey/beige): accept both WTN 4 (~63 mm) and RS PRO (~69 mm).
        flat_lo_m, flat_hi_m = min(wtn_lo_m, rs_lo_m), max(wtn_hi_m, rs_hi_m)

    gtype = (grasp_type or "any").strip().lower()
    if gtype in ("pinch", "edge"):
        if edge_lo_m <= w_m <= edge_hi_m:
            return True, f"ok/single_edge ({mm:.1f} mm)"
        if w_m > edge_hi_m:
            return False, f"double/wide edge grasp ({mm:.1f} mm > {edge_hi_m * 1000:.1f} mm)"
        return False, f"edge grasp mismatch ({mm:.1f} mm outside {edge_lo_m * 1000:.1f}..{edge_hi_m * 1000:.1f} mm)"

    if gtype == "flat_rs":
        if rs_lo_m <= w_m <= rs_hi_m:
            return True, f"ok/single_flat rs_pro ({mm:.1f} mm)"
        if w_m > rs_hi_m:
            return False, f"double grasp ({mm:.1f} mm > {rs_hi_m * 1000:.1f} mm flat_max)"
        return False, f"flat_rs width mismatch ({mm:.1f} mm outside {rs_lo_m * 1000:.1f}..{rs_hi_m * 1000:.1f} mm)"

    if gtype == "flat_wtn":
        if wtn_lo_m <= w_m <= wtn_hi_m:
            return True, f"ok/single_flat wtn4 ({mm:.1f} mm)"
        if w_m > wtn_hi_m:
            return False, f"double grasp ({mm:.1f} mm > {wtn_hi_m * 1000:.1f} mm flat_max)"
        return False, f"flat_wtn width mismatch ({mm:.1f} mm outside {wtn_lo_m * 1000:.1f}..{wtn_hi_m * 1000:.1f} mm)"

    if gtype == "flat":
        if flat_lo_m <= w_m <= flat_hi_m:
            return True, f"ok/single_flat ({mm:.1f} mm)"
        if w_m > flat_hi_m:
            return False, f"double grasp ({mm:.1f} mm > {flat_hi_m * 1000:.1f} mm flat_max)"
        return False, f"flat width mismatch ({mm:.1f} mm outside {flat_lo_m * 1000:.1f}..{flat_hi_m * 1000:.1f} mm)"

    # Default grasp_type == "any": accept calibrated flat or edge single grasp, reject double (> flat_max).
    if w_m > flat_hi_m:
        return False, f"double grasp ({mm:.1f} mm > {flat_hi_m * 1000:.1f} mm flat_max)"
    if flat_lo_m <= w_m <= flat_hi_m:
        return True, f"ok/single_flat ({mm:.1f} mm)"
    if edge_lo_m <= w_m <= edge_hi_m:
        return True, f"ok/single_edge ({mm:.1f} mm)"
    return False, (
        f"grasp width mismatch ({mm:.1f} mm outside edge {edge_lo_m * 1000:.1f}..{edge_hi_m * 1000:.1f} mm "
        f"and flat {flat_lo_m * 1000:.1f}..{flat_hi_m * 1000:.1f} mm)"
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


def rotmat_to_quat_xyzw(R: np.ndarray) -> list[float]:
    """Convert a 3x3 rotation matrix to unit quaternion [qx, qy, qz, qw] (Shepperd's method)."""
    m = np.asarray(R, dtype=np.float64)
    q = _R_to_quat_xyzw(m)
    if not np.all(np.isfinite(q)) or float(np.linalg.norm(q)) < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def _min_pad_contact_z_offset_from_tcp(R: np.ndarray) -> float:
    """Lowest z offset relative to TCP across parts directly over the pad (TCP, pink fingertips, aluminium blocks)."""
    tool_x = R[:, 0]
    tool_y = R[:, 1]
    tool_z = R[:, 2]
    tips_z_off = FINGERTIP_BELOW_TCP_M * float(tool_z[2])
    tip_side_drop = (
        (_tool.PINK_DEPTH_M / 2.0) * abs(float(tool_y[2]))
        + _tool.PINK_TIP_OUTER_M * abs(float(tool_x[2]))
    )
    block_along_z = _tool.FINGER_BLOCK_BOTTOM_FROM_TOOL0_M - _tool.TCP_FROM_TOOL0_M
    block_z_off = block_along_z * float(tool_z[2])
    block_drop = (
        _tool.FINGERS_HALF_WIDTH_M * abs(float(tool_y[2]))
        + _tool.FINGER_BLOCK_OUTER_M * abs(float(tool_x[2]))
    )
    return min(0.0, tips_z_off, tips_z_off - tip_side_drop, block_z_off - block_drop)


def _min_tool_z_offset_from_tcp(
    R: np.ndarray,
    *,
    check_gripper_body: bool = True,
    include_wrist_and_camera: bool = True,
    tcp_T_camera: np.ndarray | None = None,
) -> float:
    """Lowest z offset relative to TCP across pink fingertips and (when check_gripper_body) upper gripper/wrist hardware.

    When `check_gripper_body=True` and `include_wrist_and_camera=True` (defaults), accounts for:
      - pink fingertips & aluminium finger blocks
      - 2F-140 gripper body (+ extra margin to match forgis.fk.GRIPPER_BODY_FLOOR_MARGIN_M = 20 mm)
      - cam2 wrist camera in rigid TCP frame (+ extra margin to match forgis.fk.CAMERA_FLOOR_MARGIN_M = 15 mm)
      - flange / wrist_3 and wrist_2 housings along -tool_z (+ extra margin to match forgis.fk.ARM_FLOOR_MARGIN_M = 20 mm)
    """
    tool_x = R[:, 0]
    tool_y = R[:, 1]
    tool_z = R[:, 2]
    tips_z_off = FINGERTIP_BELOW_TCP_M * float(tool_z[2])
    tip_side_drop = (
        (_tool.PINK_DEPTH_M / 2.0) * abs(float(tool_y[2]))
        + _tool.PINK_TIP_OUTER_M * abs(float(tool_x[2]))
    )
    lowest = min(0.0, tips_z_off, tips_z_off - tip_side_drop)
    if check_gripper_body:
        lowest = min(lowest, _min_pad_contact_z_offset_from_tcp(R))

        body_bottom_from_tool0 = _tool.FINGERTIP_FROM_TOOL0_M - _tool.TOOL_PARTS[-1][0]
        body_radius = _tool.TOOL_PARTS[-1][1]
        body_along_z = body_bottom_from_tool0 - _tool.TCP_FROM_TOOL0_M
        body_z_off = body_along_z * float(tool_z[2])
        body_ring_drop = body_radius * math.hypot(float(tool_x[2]), float(tool_y[2]))
        lowest = min(lowest, body_z_off - body_ring_drop - _BODY_EXTRA_FLOOR_MARGIN_M)

        if include_wrist_and_camera:
            if tcp_T_camera is not None and np.asarray(tcp_T_camera).shape == (4, 4):
                p_cam = np.asarray(tcp_T_camera[:3, 3], dtype=np.float64)
            else:
                p_cam = np.asarray(_DEFAULT_CAM2_IN_TCP_M, dtype=np.float64)
            cam_z_off = float((R @ p_cam)[2]) - _CAMERA_RADIUS_M - _CAMERA_EXTRA_FLOOR_MARGIN_M
            w3_z_off = _WRIST3_ALONG_TOOL_Z_FROM_TCP_M * float(tool_z[2]) - _ARM_LINK_RADIUS_M - _ARM_EXTRA_FLOOR_MARGIN_M
            w2_z_off = _WRIST2_ALONG_TOOL_Z_FROM_TCP_M * float(tool_z[2]) - _ARM_LINK_RADIUS_M - _ARM_EXTRA_FLOOR_MARGIN_M
            lowest = min(lowest, cam_z_off, w3_z_off, w2_z_off)
    return lowest


@dataclass(frozen=True)
class TiltFlipWaypoint:
    """One validated Cartesian waypoint in a staging-pad 85-125 deg tilt-release flip."""

    name: str
    xyz: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    tips_xyz: tuple[float, float, float]
    tilt_deg: float
    tips_above_pad_m: float
    tcp_above_pad_m: float
    gripper_action: str | None = None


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


DEFAULT_MAX_BLOCK_AREA_PX_1024X768: float = 12000.0


def detect_blocks(
    bgr: np.ndarray,
    roi: tuple[float, float, float, float] = (0.16, 0.08, 0.84, 0.55),
    min_area_frac: float = 0.0012,
    max_area_frac: float = 0.09,
    calib: FisheyeCalibration | None = None,
    empty_bin_bgr: np.ndarray | None = None,
    bg_diff_thresh: float = 22.0,
    max_area_px: float | None = None,
) -> list[BlockDetection]:
    """Detect blue / black / beige terminal block blobs inside a normalized image ROI (x0, y0, x1, y1).

    Default ROI excludes the bottom 45% of cam2 (y <= 0.55) where the dark Robotiq 2F-140 fingers sit.
    When `empty_bin_bgr` is provided, static background/finger pixels differing by < bg_diff_thresh are masked out.
    By default, blobs larger than `12000 px` at `1024x768` (scaled by `(w * h) / (1024 * 768)`) are rejected so
    bin-wall shadows (17k-32k px) and the blue reject bin (15k-22k px) cannot masquerade as terminal blocks; pass
    an explicit `max_area_px` to override that cap in image pixels.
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
    glare = (cv_ > 250) & (cs < 25)

    fg_mask = np.ones((y1 - y0, x1 - x0), dtype=bool)
    if empty_bin_bgr is not None and empty_bin_bgr.shape[:2] == bgr.shape[:2]:
        bg_crop = empty_bin_bgr[y0:y1, x0:x1]
        diff = np.mean(np.abs(crop.astype(np.float32) - bg_crop.astype(np.float32)), axis=2)
        fg_mask = diff >= bg_diff_thresh

    masks = {
        "blue": ((ch >= 92) & (ch <= 138) & (cs >= 55) & (cv_ >= 35) & ~glare & fg_mask),
        "black": ((cv_ <= 68) & (cs <= 120) & ~glare & fg_mask),
        "beige": ((ch >= 8) & (ch <= 40) & (cs >= 14) & (cs <= 140) & (cv_ >= 90) & (cv_ <= 250) & ~glare & fg_mask),
    }

    total_px = float(w * h)
    min_area = max(30.0, min_area_frac * total_px)
    if max_area_px is None:
        cap_px = DEFAULT_MAX_BLOCK_AREA_PX_1024X768 * (total_px / (1024.0 * 768.0))
    else:
        cap_px = float(max_area_px)
    max_area = min(max_area_frac * total_px, cap_px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    detections: list[BlockDetection] = []

    for color, m in masks.items():
        bin_mask = m.astype(np.uint8) * 255
        # CLOSE before OPEN so thin open-face terminal-block walls bridge before speckle removal.
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel)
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
      - Grasp z = floor_plane(x, y) + h_c - Δ(w_block) + 0.032 (TCP to pink fingertips) with fingertip-floor guard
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
        min_floor_clearance_m: float = 0.005,   # closed tips over the floor: the tip length's +-3 mm + 2 mm
        block_grasp_width_mm: float = DEFAULT_FLAT_GRASP_WIDTH_MM,
        preopen_margin_mm: float = 14.0,
        finger_pad_margin_m: float = 0.020,
        inspect_height_m: float = 0.14,     # TCP over the block's floor point for cam2's hover (a camera distance;
                                            # tips ~0.108 over it, under the rim: higher near a wall, hover_xyz)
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
        release_tips_above_table_m: float = 0.050,
        reject_release_tips_above_table_m: float = 0.080,
        flip_tilt_deg: float | None = None,
        flip_release_height_m: float = DEFAULT_FLIP_RELEASE_HEIGHT_M,
        staging_pad_height_m: float | None = None,
        flip_check_gripper_body: bool = True,
        staging_pad_xy: Sequence[float] | None = None,
        staging_pad_overhang_clear: bool | None = None,
        pad_overhang_clear: bool | None = None,
        staging_pad_far_edge_m: float | None = None,
        staging_pad_near_extent_m: float | None = None,
        staging_pad_half_width_m: float | None = None,
        require_raised_platform: bool = False,
        flip_avoid_xy: Sequence[float] | None = None,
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
        self.release_tips_above_table_m = float(release_tips_above_table_m)
        self.reject_release_tips_above_table_m = float(reject_release_tips_above_table_m)

        sp_cfg = self.floor.staging_platform
        # Resolve flip_tilt_deg: explicit kwarg > floor.json staging_platform > default 115.0 deg
        raw_tilt = (
            flip_tilt_deg
            if flip_tilt_deg is not None
            else (sp_cfg.flip_tilt_deg if sp_cfg is not None and sp_cfg.flip_tilt_deg is not None else DEFAULT_FLIP_TILT_DEG)
        )
        ft = float(raw_tilt)
        if not (math.isfinite(ft) and FLIP_TILT_MIN_DEG <= ft <= FLIP_TILT_MAX_DEG):
            raise ValueError(
                f"flip_tilt_deg must be in [{FLIP_TILT_MIN_DEG:g}, {FLIP_TILT_MAX_DEG:g}] deg, got {raw_tilt!r}"
            )
        self.flip_tilt_deg = ft
        self.flip_release_height_m = float(flip_release_height_m)

        # Resolve staging_pad_height_m: explicit kwarg > floor.json staging_platform > 0.0
        if staging_pad_height_m is not None:
            pad_h = _finite_float(staging_pad_height_m, "staging_pad_height_m")
            if pad_h < 0.0:
                raise ValueError(f"staging_pad_height_m must be >= 0, got {staging_pad_height_m!r}")
            self._staging_platform_calibrated = pad_h > RAISED_PLATFORM_MIN_HEIGHT_M
        elif sp_cfg is not None:
            pad_h = float(sp_cfg.height_m)
            self._staging_platform_calibrated = pad_h > RAISED_PLATFORM_MIN_HEIGHT_M
        else:
            pad_h = 0.0
            self._staging_platform_calibrated = False
        self.staging_pad_height_m = max(0.0, pad_h)
        self.flip_check_gripper_body = bool(flip_check_gripper_body)

        # Resolve staging_pad_xy: explicit kwarg > floor.json staging_platform > None (auto-resolves near real pose)
        if staging_pad_xy is not None:
            pxy = tuple(float(v) for v in staging_pad_xy)
            if len(pxy) != 2 or not all(math.isfinite(v) for v in pxy):
                raise ValueError(f"staging_pad_xy must be 2 finite coordinates (x, y), got {staging_pad_xy!r}")
            self.staging_pad_xy: tuple[float, float] | None = pxy
        elif sp_cfg is not None:
            self.staging_pad_xy = sp_cfg.center_xy_m
        else:
            self.staging_pad_xy = None

        # Resolve overhang_clear (support both pad_overhang_clear and staging_pad_overhang_clear aliases)
        if pad_overhang_clear is not None and staging_pad_overhang_clear is not None:
            if bool(pad_overhang_clear) != bool(staging_pad_overhang_clear):
                raise ValueError(
                    f"conflicting pad_overhang_clear={pad_overhang_clear!r} and "
                    f"staging_pad_overhang_clear={staging_pad_overhang_clear!r}"
                )
        if pad_overhang_clear is not None:
            ov_clear = bool(pad_overhang_clear)
        elif staging_pad_overhang_clear is not None:
            ov_clear = bool(staging_pad_overhang_clear)
        elif sp_cfg is not None:
            ov_clear = bool(sp_cfg.overhang_clear)
        else:
            ov_clear = False
        self.staging_pad_overhang_clear = ov_clear
        self.pad_overhang_clear = ov_clear
        self.require_raised_platform = bool(require_raised_platform)

        # Resolve optional 3D platform footprint geometry
        far_edge = (
            _finite_float(staging_pad_far_edge_m, "staging_pad_far_edge_m")
            if staging_pad_far_edge_m is not None
            else (sp_cfg.far_edge_m if sp_cfg is not None else DEFAULT_STAGING_PAD_FAR_EDGE_M)
        )
        near_extent = (
            _finite_float(staging_pad_near_extent_m, "staging_pad_near_extent_m")
            if staging_pad_near_extent_m is not None
            else (sp_cfg.near_extent_m if sp_cfg is not None else DEFAULT_STAGING_PAD_NEAR_EXTENT_M)
        )
        half_width = (
            _finite_float(staging_pad_half_width_m, "staging_pad_half_width_m")
            if staging_pad_half_width_m is not None
            else (sp_cfg.half_width_m if sp_cfg is not None else DEFAULT_STAGING_PAD_HALF_WIDTH_M)
        )
        if far_edge <= 0.0 or near_extent <= 0.0 or half_width <= 0.0:
            raise ValueError(
                f"staging platform extents must be > 0 (far_edge={far_edge}, near_extent={near_extent}, half_width={half_width})"
            )
        self.staging_pad_far_edge_m = far_edge
        self.staging_pad_near_extent_m = near_extent
        self.staging_pad_half_width_m = half_width

        if self.staging_pad_height_m > RAISED_PLATFORM_MIN_HEIGHT_M or sp_cfg is not None:
            plat_xy = self.staging_pad_xy if self.staging_pad_xy is not None else DEFAULT_REAL_STAGING_PAD_XY_M
            self.staging_platform: StagingPlatform | None = StagingPlatform(
                center_xy_m=plat_xy,
                height_m=self.staging_pad_height_m,
                far_edge_m=far_edge,
                near_extent_m=near_extent,
                half_width_m=half_width,
                overhang_clear=ov_clear,
                flip_tilt_deg=self.flip_tilt_deg,
                measured=sp_cfg.measured if sp_cfg is not None else None,
                source="override" if staging_pad_height_m is not None else (sp_cfg.source if sp_cfg is not None else "default"),
            )
        else:
            self.staging_platform = None

        if flip_avoid_xy is not None:
            axy = tuple(float(v) for v in flip_avoid_xy)
            if len(axy) != 2 or not all(math.isfinite(v) for v in axy):
                raise ValueError(f"flip_avoid_xy must be 2 finite coordinates (x, y), got {flip_avoid_xy!r}")
            self.flip_avoid_xy: tuple[float, float] | None = axy
        else:
            self.flip_avoid_xy = None
        self._target_xyz: np.ndarray | None = None
        self._staging_target_xyz: np.ndarray | None = None
        self._target_candidate: BlockDetection | None = None
        self._last_flip_plan_info: dict[str, Any] = {}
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
            # a box for surface points (projected blocks) as well as TCP targets, so not a fingertip guard: that is
            # _safe_move_l's (fingertips, 32 mm under the TCP, never under the floor)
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
        self._staging_target_xyz = None
        self._target_candidate = None

    def _check_not_stopped(self, stop_event: threading.Event | None = None) -> None:
        if self._estop_latched.is_set():
            raise RuntimeError("E-STOP latched; reset before moving")
        if self._soft_stopped.is_set() or (stop_event is not None and stop_event.is_set()):
            raise RuntimeError("stopped by operator")

    def _has_raised_platform(self) -> bool:
        return self.staging_platform is not None and self.staging_platform.is_raised

    def _is_over_raised_platform(self, x: float, y: float, margin_m: float = 0.010) -> bool:
        """Return True if (x, y) lies over (or within `margin_m` of) a raised staging platform footprint."""
        if not self._has_raised_platform():
            return False
        assert self.staging_platform is not None
        return self.staging_platform.footprint_distance_m(float(x), float(y)) <= float(margin_m) + 1e-9

    def _require_staging_platform_calibration(self) -> str | None:
        """Fail closed in live mode if raised-platform flip/re-grasp is requested without calibrated height."""
        if self.dry_run_motions:
            return None
        if (self.require_raised_platform or self.staging_pad_overhang_clear) and not self._staging_platform_calibrated:
            return (
                "refused live raised-platform flip/re-grasp: staging_platform height missing/uncalibrated "
                "(add 'staging_platform' with height_m > 0.02 to config/floor.json or pass measured --staging-pad-height-m)"
            )
        return None

    def _effective_transit_z_m(self) -> float:
        """TCP z for sideways moves: clears table (+0.25 m tips), source bin rim (+0.12 m tips), safe_transit_z_m,
        and — when a raised staging platform (> 2 cm) is configured — pad_top_z + FINGERTIP_BELOW_TCP_M + 0.10 m
        (strictly >= pad_top_z + FINGERTIP_BELOW_TCP_M + 0.08 m, clamped safely within workspace ceiling)."""
        sb = self.floor.source_bin
        min_floor_z = CORRUPT_FLOOR_FALLBACK_Z_M if self.floor.source.startswith("corrupt:") else 0.25
        base_transit = _tool.transit_tcp_z_m(
            self.floor.table_z_m,
            sb.wall_top_z_m if sb is not None else None,
            at_least_m=max(self.safe_transit_z_m, min_floor_z),
        )
        if self._has_raised_platform():
            pad_tips_clr = max(MIN_RAISED_PAD_TRANSIT_TIPS_CLEARANCE_M, MIN_RAISED_PAD_STAGING_TIPS_CLEARANCE_M)
            pad_transit = self.staging_pad_z_m() + FINGERTIP_BELOW_TCP_M + pad_tips_clr
            ceil_z = float(self.workspace.z_max) - 0.02
            return max(base_transit, min(pad_transit, ceil_z))
        return base_transit

    def _require_live_calibration(self) -> str | None:
        if self.dry_run_motions:
            return None
        if self.floor.source.startswith("corrupt:"):
            return f"refused live fallback: config/floor.json is corrupt ({self.floor.source})"
        if self.allow_uncalibrated_floor:
            return None
        if self.floor.source == "default":
            return "refused live fallback: config/floor.json not loaded (run scripts/board_plane.py table & bin)"
        if not self.floor.has_table_z:
            return "refused live fallback: floor.json missing measured table_z_m (run scripts/board_plane.py table)"
        if not self.floor.has_plane_abc:
            return "refused live fallback: floor.json missing measured plane_abc (run scripts/board_plane.py bin)"
        if not self.floor.has_bin_floor_z:
            return "refused live fallback: floor.json missing measured bin_floor_z_m (run scripts/board_plane.py bin)"
        if self.floor.source_bin is None:
            return "refused live fallback: floor.json missing measured source_bin XY bounds (scripts/touch_off.py rim)"
        if not self.floor.source_bin.has_wall_top_z:
            return ("refused live fallback: floor.json source_bin missing measured wall_top_z_m "
                    "(scripts/touch_off.py rim)")
        made = self.floor.source_bin.fingertip_from_tool0_m
        if made is None or abs(made - _tool.FINGERTIP_FROM_TOOL0_M) > 1e-6:
            return ("refused live fallback: floor.json source_bin was measured "
                    + ("with TCP heights (no fingertip_from_tool0_m)" if made is None else
                       f"with fingertips {made} m from the flange, forgis/tool.py says {_tool.FINGERTIP_FROM_TOOL0_M}")
                    + ": run scripts/touch_off.py rim again")
        sb = self.floor.source_bin
        if (
            sb.bin_floor_measured is not None
            and self.floor.bin_floor_measured is not None
            and sb.bin_floor_measured != self.floor.bin_floor_measured
        ):
            return (
                f"refused live fallback: floor.json source_bin is stale (made with bin floor "
                f"{sb.bin_floor_measured!r}, latest bin floor is {self.floor.bin_floor_measured!r}): "
                "run scripts/touch_off.py rim again"
            )
        if sb.measured is not None and self.floor.bin_floor_measured is not None:
            cmp_ts = _compare_measured_timestamps(sb.measured, self.floor.bin_floor_measured)
            if cmp_ts is not None and cmp_ts < 0:
                return (
                    f"refused live fallback: floor.json source_bin is stale (measured {sb.measured!r} "
                    f"is older than bin floor {self.floor.bin_floor_measured!r}): "
                    "run scripts/touch_off.py rim again"
                )
        if self.gripper_calib.source == "default":
            return "refused live fallback: config/gripper.json not loaded (run scripts/touch_off.py gripper)"
        return None

    def grasp_width_mm_for_color(self, color: str | None = None) -> float:
        """Flat-lying block grasp width (mm) for `color` (respects explicit custom `block_grasp_width_mm` overrides)."""
        if abs(self.block_grasp_width_mm - DEFAULT_FLAT_GRASP_WIDTH_MM) > 1e-6:
            return self.block_grasp_width_mm
        return flat_grasp_width_mm(color)

    def preopen_actual_mm(self, color: str | None = None) -> float:
        """Desired physical pre-open ruler gap (mm) for `color`, clamped to max calibrated ruler gap when available."""
        raw = self.grasp_width_mm_for_color(color) + self.preopen_margin_mm
        max_gap = self.gripper_calib.max_calibrated_actual_mm
        if max_gap is not None:
            return min(raw, max_gap)
        return min(raw, 140.0)

    def preopen_command_m(self, color: str | None = None) -> float:
        """Calibrated `gripper_move` command width (m) for pre-opening over a flat block of `color`."""
        return self.gripper_calib.command_m_for_actual_mm(self.preopen_actual_mm(color))

    def check_grasp_width(
        self,
        width_m: float | None,
        *,
        color: str | None = None,
        grasp_type: str = "any",
    ) -> tuple[bool, str]:
        """Verify held gripper width against this runner's `gripper_calib` width map."""
        return check_grasp_width(width_m, grasp_type=grasp_type, gripper_calib=self.gripper_calib, color=color)

    def _fk_floor_arg(self) -> dict[str, Any]:
        """Floor calibration dict passed to `forgis.ik_move` -> `forgis.fk.check_batch` (fail-closed)."""
        return self.floor.to_fk_floor_dict()

    def _stop_predicate(
        self,
        stop_event: threading.Event | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Callable[[], bool]:
        return lambda: (
            self._estop_latched.is_set()
            or self._soft_stopped.is_set()
            or (stop_event is not None and stop_event.is_set())
            or (should_stop is not None and bool(should_stop()))
        )

    def gripper_wall_clearance_m(self, opening_mm: float | None = None,
                                 below_rim_m: float | None = None,
                                 *, color: str | None = None) -> tuple[float, float]:
        """(along the fingers' closing direction, across it): how far the open gripper reaches from its axis over the
        parts of it that are below the rim (below_rim_m: the rim's height above the fingertips + 5 mm; None: the whole
        tool) plus finger_pad_margin_m of air. The pink fingertips reach 5-22 mm out (tapered), the aluminium blocks
        44 mm (an upper bound) from 65 mm above the tips, the 2F-140's outer fingers 64 mm from 80 mm above them
        (forgis.tool.reach_below_m), each plus half the opening along the closing direction."""
        open_mm = self.preopen_actual_mm(color) if opening_mm is None else float(opening_mm)
        h = 1.0 if below_rim_m is None else float(below_rim_m)
        along, across, _ = _tool.reach_below_m(h)
        return (0.5 * (open_mm / 1000.0) + along + self.finger_pad_margin_m,
                across + self.finger_pad_margin_m)

    def check_bin_wall_clearance(self, x: float, y: float, z: float, opening_mm: float | None = None,
                                 quat: Sequence[float] | None = None,
                                 *, color: str | None = None) -> tuple[bool, str]:
        """Verify the open fingers (and the 2F-140 above them) will not clip the source bin walls at TCP z: the
        fingertips are 32 mm under it; every part of the gripper below the rim keeps its reach + finger_pad_margin_m
        from the walls. quat (the tool's, [qx qy qz qw]) gives the closing direction and the tilt; without it the
        larger reach is kept in every direction and the tool is taken as straight down. A tilted tool puts the parts
        along its axis off to the side of the TCP (a part h above the tips is (0.032 - h) * sin(tilt) from it): that
        is added to the margins (the reaches are for a vertical tool); more than MAX_WALL_TILT_DEG is refused."""
        sb = self.floor.source_bin
        if sb is None:
            return True, "no source_bin bounds in floor.json (workspace box only)"
        if quat is not None:
            R = quat_xyzw_to_rotmat(*[float(v) for v in quat])
            tips_z = float(z) + FINGERTIP_BELOW_TCP_M * float(R[2, 2])
        else:
            R, tips_z = None, float(z) - FINGERTIP_BELOW_TCP_M
        if tips_z >= sb.wall_top_z_m + _tool.RIM_TIPS_CLEARANCE_M:
            return True, "fingertips above bin wall top"
        below_rim = sb.wall_top_z_m + 0.005 - tips_z
        along, across = self.gripper_wall_clearance_m(opening_mm, below_rim_m=below_rim, color=color)
        if R is None:
            mx = my = max(along, across)
        else:
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 2])))))
            if tilt > self.MAX_WALL_TILT_DEG:
                return False, (f"tool tilted {tilt:.1f} deg from straight down with the fingertips under the bin's "
                               f"rim (max {self.MAX_WALL_TILT_DEG:g} deg there)")
            side = max(FINGERTIP_BELOW_TCP_M, below_rim - FINGERTIP_BELOW_TCP_M) * math.sin(math.radians(tilt))
            mx = along * abs(float(R[0, 0])) + across * abs(float(R[0, 1])) + side
            my = along * abs(float(R[1, 0])) + across * abs(float(R[1, 1])) + side
        return sb.contains_with_margin(x, y, mx, my)

    MAX_WALL_TILT_DEG = 10.0   # the tool's tilt from straight down when any of it is under the source bin's rim.
                               # Not 20: the tilt margin shifts the parts sideways but doesn't count parts that
                               # dip under the rim; above ~13 deg accepted poses put the 2F-140's outer fingers
                               # past the wall (final safety check of d7dade1). touch_off.py pose saves <= 10 deg.

    def _wall_clearance_margin_m(
        self,
        x: float,
        y: float,
        z: float,
        *,
        opening_mm: float | None = None,
        quat: Sequence[float] | None = None,
        color: str | None = None,
    ) -> tuple[bool, float, str]:
        """Return (ok, min_wall_margin_m, reason) using the exact `check_bin_wall_clearance` geometry."""
        ok, reason = self.check_bin_wall_clearance(x, y, z, opening_mm=opening_mm, quat=quat, color=color)
        sb = self.floor.source_bin
        if not ok or sb is None:
            return ok, (-1.0 if not ok else float("inf")), reason
        if quat is not None:
            R = quat_xyzw_to_rotmat(*[float(v) for v in quat])
            tips_z = float(z) + FINGERTIP_BELOW_TCP_M * float(R[2, 2])
        else:
            R, tips_z = None, float(z) - FINGERTIP_BELOW_TCP_M
        if tips_z >= sb.wall_top_z_m + _tool.RIM_TIPS_CLEARANCE_M:
            return True, float("inf"), reason
        below_rim = sb.wall_top_z_m + 0.005 - tips_z
        along, across = self.gripper_wall_clearance_m(opening_mm, below_rim_m=below_rim, color=color)
        if R is None:
            mx = my = max(along, across)
        else:
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 2])))))
            side = max(FINGERTIP_BELOW_TCP_M, below_rim - FINGERTIP_BELOW_TCP_M) * math.sin(math.radians(tilt))
            mx = along * abs(float(R[0, 0])) + across * abs(float(R[0, 1])) + side
            my = along * abs(float(R[1, 0])) + across * abs(float(R[1, 1])) + side
        margin = min(
            float(x) - (sb.x_min + mx),
            (sb.x_max - mx) - float(x),
            float(y) - (sb.y_min + my),
            (sb.y_max - my) - float(y),
        )
        return True, margin, reason

    def check_wrist3_cable_guard(
        self,
        state_or_joints: dict | Sequence[float] | float | None,
        *,
        max_offset_deg: float = MAX_WRIST3_FROM_HOME_DEG,
        home_wrist3_deg: float | None = None,
    ) -> str | None:
        """Refuse if current wrist_3 is > `max_offset_deg` (default 200 deg) from home's wrist_3 (cable wrap guard)."""
        w3_rad: float | None = None
        if isinstance(state_or_joints, dict):
            pos = state_or_joints.get("position")
            if isinstance(pos, (list, tuple, np.ndarray)) and len(pos) >= 6:
                w3_rad = float(pos[5])
        elif isinstance(state_or_joints, (int, float)) and not isinstance(state_or_joints, bool):
            w3_rad = float(state_or_joints)
        elif isinstance(state_or_joints, (list, tuple, np.ndarray)) and len(state_or_joints) >= 6:
            w3_rad = float(state_or_joints[5])
        if w3_rad is None or not math.isfinite(w3_rad):
            return None
        home_deg = _load_home_wrist3_deg() if home_wrist3_deg is None else float(home_wrist3_deg)
        w3_deg = math.degrees(w3_rad)
        offset_deg = abs(w3_deg - home_deg)
        if offset_deg > float(max_offset_deg):
            return (
                f"refused: wrist_3={w3_deg:+.1f} deg is {offset_deg:.1f} deg from home "
                f"({home_deg:+.1f} deg, max {float(max_offset_deg):g} deg): unwind wrist_3 first"
            )
        return None

    def select_grasp_quat(
        self,
        x: float,
        y: float,
        z: float,
        base_quat: Sequence[float],
        *,
        opening_mm: float | None = None,
        color: str | None = None,
        block_angle_deg: float | None = None,
        current_wrist3_rad: float | None = None,
        home_wrist3_deg: float | None = None,
    ) -> tuple[list[float], bool, str]:
        """Choose a `wrist_3` yaw around tool Z maximizing `check_bin_wall_clearance` margin at full pre-open width.

        Preserves `base_quat`'s tool-Z axis (and thus tilt angle <= `MAX_WALL_TILT_DEG = 10 deg`). Evaluates
        `[0 deg, +90 deg, -90 deg]`, exact alignment of `tool_x` (jaw-closing axis) with `source_bin`'s longer
        horizontal axis (Y on the real 230.9 x 334.4 mm bin), and optional block-short-axis yaw. When
        `current_wrist3_rad` is supplied, enforces `|wrist_3 - home_wrist3| <= 180 deg` (avoiding one-directional
        cable wind-up) and breaks symmetric yaw ties in favour of the branch closest to `home`'s `wrist_3`.
        Returns `(best_quat, ok, reason)`. Fails closed if no yaw clears the walls or tilt > `MAX_WALL_TILT_DEG`.
        """
        q_base_arr = np.asarray([float(v) for v in base_quat], dtype=float)
        q_norm = float(np.linalg.norm(q_base_arr))
        if q_norm > 1e-12:
            q_base_arr = q_base_arr / q_norm
        R_base = quat_xyzw_to_rotmat(*[float(v) for v in q_base_arr])

        def _wrap_pi(rad: float) -> float:
            return (rad + math.pi) % (2.0 * math.pi) - math.pi

        deltas: list[float] = [0.0, math.pi / 2.0, -math.pi / 2.0]
        sb = self.floor.source_bin
        if sb is not None:
            # Align tool_x with the bin's longer axis so the wider open jaw span faces the roomy axis.
            if (sb.y_max - sb.y_min) >= (sb.x_max - sb.x_min):
                d_long = math.atan2(-float(R_base[0, 0]), float(R_base[0, 1]))
            else:
                d_long = math.atan2(-float(R_base[1, 0]), float(R_base[1, 1]))
            deltas.extend([_wrap_pi(d_long), _wrap_pi(d_long + math.pi)])

        if block_angle_deg is not None and math.isfinite(float(block_angle_deg)):
            # Perpendicular to detected block long axis (closing across block short axis).
            ang = math.radians(float(block_angle_deg))
            deltas.extend([_wrap_pi(ang + math.pi / 2.0), _wrap_pi(ang - math.pi / 2.0)])

        use_home = current_wrist3_rad is not None and math.isfinite(float(current_wrist3_rad))
        home_deg = (_load_home_wrist3_deg() if home_wrist3_deg is None else float(home_wrist3_deg)) if use_home else 0.0
        cur_w3_deg = math.degrees(float(current_wrist3_rad)) if use_home else 0.0
        cur_dist_home = abs(cur_w3_deg - home_deg) if use_home else 0.0

        best_quat: list[float] | None = None
        best_margin = -float("inf")
        best_tie = float("inf")
        best_abs_delta = float("inf")
        best_reason = ""
        base_reason = ""

        for idx, delta in enumerate(deltas):
            if use_home:
                # On UR12e_2, R_base @ Rz(+delta) corresponds to q[5] += delta.
                pred_w3_deg = cur_w3_deg + math.degrees(delta)
                dist_home = abs(pred_w3_deg - home_deg)
                # Keep predicted wrist_3 within ±180 deg of home (or strictly unwinding if already outside).
                if dist_home > MAX_WRIST3_GRASP_FROM_HOME_DEG + 1e-6 and dist_home >= cur_dist_home - 1e-6:
                    if idx == 0:
                        base_reason = (
                            f"wrist_3 {pred_w3_deg:+.1f} deg exceeds ±{MAX_WRIST3_GRASP_FROM_HOME_DEG:g} deg "
                            f"from home ({home_deg:+.1f} deg)"
                        )
                    continue
                tie_metric = dist_home
            else:
                tie_metric = abs(delta)

            c, s = math.cos(delta), math.sin(delta)
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            R_c = R_base @ Rz
            q_c = _R_to_quat_xyzw(R_c)
            if float(np.dot(q_c, q_base_arr)) < 0.0:
                q_c = -q_c
            q_list = [float(v) for v in q_c]
            ok, margin, reason = self._wall_clearance_margin_m(
                x, y, z, opening_mm=opening_mm, quat=q_list, color=color
            )
            if idx == 0:
                base_reason = reason
            if not ok:
                continue
            abs_d = abs(delta)
            # Maximize wall margin; break near-ties (<= 1 mm) by closest wrist_3 to home (or smallest spin).
            if (
                best_quat is None
                or margin > best_margin + 1e-3
                or (
                    abs(margin - best_margin) <= 1e-3
                    and (tie_metric < best_tie - 1e-3 or (abs(tie_metric - best_tie) <= 1e-3 and abs_d < best_abs_delta))
                )
            ):
                best_quat = q_list
                best_margin = margin
                best_tie = tie_metric
                best_abs_delta = abs_d
                best_reason = reason

        if best_quat is not None:
            return best_quat, True, best_reason
        return [float(v) for v in q_base_arr], False, base_reason

    def safe_grasp_z_m(self, x: float = 0.0, y: float = 0.0, width_mm: float | None = None) -> float:
        """PLAN.md §6 grasp height: TCP z = surface_z(x, y) + h_c - Δ(w_block) + 0.032, guarded against floor contact.

        Over a raised staging platform (> 2 cm), uses `pad_top_z` (never raw bin floor / table!) with the same
        >= min_floor_clearance_m (5 mm) fingertip guard.
        """
        w_mm = self.block_grasp_width_mm if width_mm is None else float(width_mm)
        if self._is_over_raised_platform(x, y):
            floor_z = max(self.staging_pad_z_m(), self.floor_under_m(x, y))
        else:
            floor_z = self.floor.z_at(x, y)
        # TCP z formula from §6 (if Δ(w) is measured relative to closed=0, open tips are higher by Δ(w), so
        # closing drops tips by Δ(w_preopen) - Δ(w_block); keep closed tips >= floor_z + min_floor_clearance_m).
        delta_w = self.gripper_calib.delta_m(w_mm)
        tcp_from_formula = floor_z + self.h_c_m - delta_w + FINGERTIP_BELOW_TCP_M
        # Safety floor so closed fingertips never collide with the surface
        min_safe_closed = floor_z + self.min_floor_clearance_m + FINGERTIP_BELOW_TCP_M
        return max(self.workspace.z_min, tcp_from_formula, min_safe_closed)

    def safe_release_z_m(
        self,
        x: float = 0.0,
        y: float = 0.0,
        decision: RouteDecision = RouteDecision.KIT,
        release_tips_above_table_m: float | None = None,
    ) -> float:
        """Safe straight-down release TCP z over the kit tray, reject bin, or raised staging platform.

        Places the closed pink fingertips (FINGERTIP_BELOW_TCP_M = 32 mm under the TCP) at
        `release_tips_above_table_m` above `floor.table_z_m` (or above `pad_top_z` when over a raised platform),
        while keeping closed fingertips >= floor_under_m(x, y) + min_floor_clearance_m and TCP >= workspace.z_min.
        """
        if release_tips_above_table_m is not None:
            tips_above = float(release_tips_above_table_m)
        elif decision == RouteDecision.KIT:
            tips_above = self.release_tips_above_table_m
        else:
            tips_above = self.reject_release_tips_above_table_m
        base_surface = self.staging_pad_z_m() if self._is_over_raised_platform(x, y) else float(self.floor.table_z_m)
        tcp_from_surface = _tool.tcp_z_for_tips(base_surface + tips_above)
        min_safe_closed = _tool.tcp_z_for_tips(self.floor_under_m(x, y) + self.min_floor_clearance_m)
        return max(self.workspace.z_min, tcp_from_surface, min_safe_closed)

    def staging_pad_z_m(self) -> float:
        """Top surface z (m) of the staging pad in robot base frame."""
        return float(self.floor.table_z_m) + self.staging_pad_height_m

    def staging_pad_release_xy(self, staging_tcp: Sequence[float]) -> tuple[float, float]:
        """Target XY (m) over the staging pad centre (defaults to real pad (0.561, 0.343) near real staging_above)."""
        if self.staging_pad_xy is not None:
            return self.staging_pad_xy
        sx, sy = float(staging_tcp[0]), float(staging_tcp[1])
        if math.hypot(sx - DEFAULT_REAL_STAGING_ABOVE_XY_M[0], sy - DEFAULT_REAL_STAGING_ABOVE_XY_M[1]) <= 0.06:
            return DEFAULT_REAL_STAGING_PAD_XY_M
        return (sx, sy)

    def _resolve_flip_avoid_xy(self, rx: float, ry: float, avoid_xy: Sequence[float] | None = None) -> tuple[float, float] | None:
        """Obstacle/reject-box XY to tilt away from (auto-uses real blue reject box when near it)."""
        src = avoid_xy if avoid_xy is not None else self.flip_avoid_xy
        if src is not None:
            axy = tuple(float(v) for v in src)
            if len(axy) != 2 or not all(math.isfinite(v) for v in axy):
                raise ValueError(f"avoid_xy must be 2 finite coordinates (x, y), got {src!r}")
            return axy
        if math.hypot(rx - DEFAULT_REJECT_BOX_XY_M[0], ry - DEFAULT_REJECT_BOX_XY_M[1]) <= 0.35:
            return DEFAULT_REJECT_BOX_XY_M
        return None

    def safe_staging_grasp_z_m(
        self,
        x: float = 0.0,
        y: float = 0.0,
        width_mm: float | None = None,
        *,
        color: str | None = None,
    ) -> float:
        """Safe grasp TCP z over the open staging pad (analogous to safe_grasp_z_m over the bin floor)."""
        w_mm = self.grasp_width_mm_for_color(color) if width_mm is None else float(width_mm)
        pad_z = max(self.staging_pad_z_m(), self.floor_under_m(x, y))
        delta_w = self.gripper_calib.delta_m(w_mm)
        tcp_from_formula = pad_z + self.h_c_m - delta_w + FINGERTIP_BELOW_TCP_M
        min_safe_closed = pad_z + self.min_floor_clearance_m + FINGERTIP_BELOW_TCP_M
        return max(self.workspace.z_min, tcp_from_formula, min_safe_closed)

    def plan_tilt_release_flip(
        self,
        staging_tcp: Sequence[float],
        *,
        flip_tilt_deg: float | None = None,
        release_height_m: float | None = None,
        pad_z_m: float | None = None,
        check_gripper_body: bool | None = None,
        pad_overhang_clear: bool | None = None,
        release_xy: Sequence[float] | None = None,
        avoid_xy: Sequence[float] | None = None,
        q_start: Sequence[float] | None = None,
        tilt_sign: int | None = None,
        require_fk: bool = False,
    ) -> list[TiltFlipWaypoint]:
        """Plan validated 85-125 deg (default 115 deg) tilt-release flip waypoints over the staging pad (PLAN.md §5.3).

        Tilts the wrist around horizontal gripper `tool_x` (jaws stay horizontal so opening releases sideways rather
        than driving a finger into the pad), lowers over the staging pad, opens to tip the block onto its opposite
        face, retracts straight up, and restores vertical hover orientation for cam2 post-flip inspection.

        Strictly validates:
          - `flip_tilt_deg` in [85.0, 125.0] deg
          - On a raised platform (`H > 2 cm`): fails closed if `staging_above` TCP z < `pad_top_z + 0.032 + 0.10` m
            (advising to re-save `staging_above` at TCP z ~0.40 m), OR in live mode if raised-platform overhang flip
            is requested without a calibrated platform height
          - BOTH closed pink fingertips (`TCP + R @ [0, 0, FINGERTIP_BELOW_TCP_M]`) AND TCP >= `pad_z + min_floor_clearance_m`
          - When `check_gripper_body=True` (default): aluminium finger blocks clear `pad_z + min_floor_clearance_m`, and
            2F-140 body, cam2, wrist_3/flange, and wrist_2 stay clear of `surface_z` (or flat `table_z` when
            `pad_overhang_clear=True` for raised-platform edge release) — AND on a raised overhang platform, every link
            dipping below `pad_top_z + 15 mm` lies strictly OUTSIDE the platform's 3D vertical side walls!
          - When `q_start` is provided or `require_fk=True` (live mode): fails closed if `q_start` is missing or
            disagrees with `staging_tcp` by >= 5 cm, searches horizontal-jaw `(yaw_deg, sign, tip_shift)` tilt poses
            away from `avoid_xy` (reject box), and verifies ALL 4 segments (`p1, p2, p3, p4`) against exact UR12e IK +
            `forgis.fk` arm/wrist/camera/body/fingertip clearances and 3D platform side-wall clearance
          - Every waypoint stays inside `self.workspace`
        """
        tcp_arr = [float(v) for v in staging_tcp]
        if len(tcp_arr) != 7 or not all(math.isfinite(v) for v in tcp_arr):
            raise ValueError(f"staging_tcp must have 7 finite values [x,y,z,qx,qy,qz,qw], got {staging_tcp!r}")
        tilt = self.flip_tilt_deg if flip_tilt_deg is None else float(flip_tilt_deg)
        if not (math.isfinite(tilt) and FLIP_TILT_MIN_DEG <= tilt <= FLIP_TILT_MAX_DEG):
            raise ValueError(
                f"flip_tilt_deg must be in [{FLIP_TILT_MIN_DEG:g}, {FLIP_TILT_MAX_DEG:g}] deg, got {tilt!r}"
            )
        rel_h = self.flip_release_height_m if release_height_m is None else float(release_height_m)
        if not (math.isfinite(rel_h) and rel_h >= self.min_floor_clearance_m):
            raise ValueError(
                f"release_height_m must be finite and >= min_floor_clearance_m ({self.min_floor_clearance_m}), "
                f"got {rel_h!r}"
            )
        pad_z = self.staging_pad_z_m() if pad_z_m is None else float(pad_z_m)
        if not math.isfinite(pad_z):
            raise ValueError(f"pad_z_m must be finite, got {pad_z!r}")
        check_body = self.flip_check_gripper_body if check_gripper_body is None else bool(check_gripper_body)
        overhang_clear = (
            self.staging_pad_overhang_clear if pad_overhang_clear is None else bool(pad_overhang_clear)
        )
        if tilt_sign is not None and int(tilt_sign) not in (-1, 1):
            raise ValueError(f"tilt_sign must be -1, +1, or None, got {tilt_sign!r}")

        sx, sy, sz = tcp_arr[0], tcp_arr[1], tcp_arr[2]
        if release_xy is not None:
            rxy = tuple(float(v) for v in release_xy)
            if len(rxy) != 2 or not all(math.isfinite(v) for v in rxy):
                raise ValueError(f"release_xy must be 2 finite coordinates (x, y), got {release_xy!r}")
            rx, ry = rxy
        else:
            rx, ry = self.staging_pad_release_xy(tcp_arr)

        # Base table surface under the overhang (WITHOUT adding the raised staging platform top!)
        table_here = self._base_surface_under_m(rx, ry)
        surface_z = max(pad_z, table_here)
        pad_height_eff = surface_z - table_here
        raised_pad = pad_height_eff > RAISED_PLATFORM_MIN_HEIGHT_M

        # Fail-closed live calibration check when raised-platform overhang flip is requested without measured height
        if require_fk and (overhang_clear or self.require_raised_platform) and not raised_pad:
            raise ValueError(
                "refused live raised-platform tilt-release flip: staging_platform height missing/uncalibrated "
                "(add 'staging_platform' with height_m > 0.02 to config/floor.json or pass measured --staging-pad-height-m)"
            )

        # Fail-closed staging_above height guard over a raised platform (refuses old ~0.314 m pose at H=0.22-0.24 m!)
        if raised_pad:
            min_staging_z = surface_z + FINGERTIP_BELOW_TCP_M + MIN_RAISED_PAD_STAGING_TIPS_CLEARANCE_M
            if sz < min_staging_z - 1e-6:
                raise ValueError(
                    f"refused tilt-release flip over raised platform (H={pad_height_eff:.3f} m, "
                    f"pad_top_z={surface_z:.3f} m): staging_above TCP z={sz:.3f} m < minimum safe "
                    f"{min_staging_z:.3f} m (pad_top_z + {FINGERTIP_BELOW_TCP_M:.3f} + "
                    f"{MIN_RAISED_PAD_STAGING_TIPS_CLEARANCE_M:.2f} m); re-save staging_above at TCP z ~0.40 m "
                    f"via scripts/touch_off.py pose staging_above"
                )

        platform_box: StagingPlatform | None = (
            StagingPlatform(
                center_xy_m=(rx, ry),
                height_m=pad_height_eff,
                far_edge_m=self.staging_pad_far_edge_m,
                near_extent_m=self.staging_pad_near_extent_m,
                half_width_m=self.staging_pad_half_width_m,
                overhang_clear=overhang_clear,
                flip_tilt_deg=tilt,
            )
            if raised_pad
            else None
        )

        min_pad_z = surface_z + self.min_floor_clearance_m
        overhang_surface_z = table_here if overhang_clear else surface_z
        overhang_min_z = overhang_surface_z + self.min_floor_clearance_m
        desired_tips_z = surface_z + rel_h

        avoid_pt = self._resolve_flip_avoid_xy(rx, ry, avoid_xy=avoid_xy)
        v_to_avoid: np.ndarray | None = None
        if avoid_pt is not None:
            dv = np.array([avoid_pt[0] - rx, avoid_pt[1] - ry], dtype=np.float64)
            dn = float(np.linalg.norm(dv))
            if dn > 1e-6:
                v_to_avoid = dv / dn

        R_vert = quat_xyzw_to_rotmat(*tcp_arr[3:7])
        q_vert = tuple(tcp_arr[3:7])
        tcp_T_cam = getattr(self.calib, "tcp_T_camera", None)
        use_overhang_shift = bool(raised_pad and overhang_clear and check_body and platform_box is not None)
        shifts_to_try: tuple[float, ...] = (0.0, 0.015, 0.025, 0.030, 0.035, 0.040) if use_overhang_shift else (0.0,)

        def _release_xy_for(R_c: np.ndarray, shift_m: float) -> tuple[float, float] | None:
            """Compute release TCP XY: on raised overhang platforms, aims pink fingertips onto the pad (+shift toward
            far edge while staying >= 3.5 cm inside the platform edge) so the 2F-140 body clears the vertical wall."""
            if not use_overhang_shift or platform_box is None:
                return (rx, ry)
            tool_z_xy = np.array([float(R_c[0, 2]), float(R_c[1, 2])], dtype=np.float64)
            tn = float(np.linalg.norm(tool_z_xy))
            if tn < 1e-6:
                return (rx, ry)
            bunit = -tool_z_xy / tn
            tips_x = rx + shift_m * float(bunit[0])
            tips_y = ry + shift_m * float(bunit[1])
            # Keep held block at pink fingertips >= 3.5 cm inside the platform edge so it lands cleanly on top!
            if platform_box.footprint_distance_m(tips_x, tips_y) > -0.035 + 1e-9:
                return None
            tcp_x = tips_x - FINGERTIP_BELOW_TCP_M * float(tool_z_xy[0])
            tcp_y = tips_y - FINGERTIP_BELOW_TCP_M * float(tool_z_xy[1])
            return (tcp_x, tcp_y)

        def _geom_plan_for(yaw_deg: float, sign: int) -> tuple[np.ndarray, tuple[float, float, float, float], float, float]:
            yw = math.radians(float(yaw_deg))
            Rz = np.array(
                [[math.cos(yw), -math.sin(yw), 0.0], [math.sin(yw), math.cos(yw), 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            R_base_s = R_vert @ Rz
            th = math.radians(float(sign) * tilt)
            Rx = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, math.cos(th), -math.sin(th)],
                    [0.0, math.sin(th), math.cos(th)],
                ],
                dtype=np.float64,
            )
            R_tilted_s = R_base_s @ Rx
            q_tilted_s = tuple(rotmat_to_quat_xyzw(R_tilted_s))

            tips_z_off_tilted = FINGERTIP_BELOW_TCP_M * float(R_tilted_s[2, 2])
            pad_contact_off = _min_pad_contact_z_offset_from_tcp(R_tilted_s) if check_body else min(0.0, tips_z_off_tilted)
            min_body_off_tilted = _min_tool_z_offset_from_tcp(
                R_tilted_s, check_gripper_body=check_body, tcp_T_camera=tcp_T_cam
            )

            rel_z = max(
                self.workspace.z_min,
                desired_tips_z - tips_z_off_tilted,
                min_pad_z,
                min_pad_z - tips_z_off_tilted,
                min_pad_z - pad_contact_off,
                overhang_min_z - min_body_off_tilted,
            )

            # Ensure transit/tilt height clears the entire 0 -> sign*tilt_deg wrist sweep.
            worst_pad_off = 0.0
            worst_body_off = 0.0
            for frac in np.linspace(0.0, 1.0, 19):
                a = th * float(frac)
                Rx_mid = np.array(
                    [[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]],
                    dtype=np.float64,
                )
                R_mid = R_base_s @ Rx_mid
                if check_body:
                    worst_pad_off = min(worst_pad_off, _min_pad_contact_z_offset_from_tcp(R_mid))
                worst_body_off = min(
                    worst_body_off,
                    _min_tool_z_offset_from_tcp(R_mid, check_gripper_body=check_body, tcp_T_camera=tcp_T_cam),
                )
            tr_z = max(
                sz,
                self._effective_transit_z_m(),
                rel_z + 0.03,
                min_pad_z - worst_pad_off + 0.02,
                overhang_min_z - worst_body_off + 0.02,
            )
            return R_tilted_s, q_tilted_s, rel_z, tr_z

        def _dot_avoid(R_c: np.ndarray) -> float:
            if v_to_avoid is None:
                return 0.0
            tz_xy = np.array([float(R_c[0, 2]), float(R_c[1, 2])], dtype=np.float64)
            n_xy = float(np.linalg.norm(tz_xy))
            if n_xy < 1e-9:
                return 0.0
            return float(np.dot(tz_xy / n_xy, v_to_avoid))

        signs_to_try = (int(tilt_sign),) if tilt_sign is not None else (-1, 1)
        if tilt_sign is not None:
            yaws_to_try: tuple[float, ...] = (0.0,)
        elif use_overhang_shift:
            yaws_to_try = (
                85.0, 90.0, 80.0, 75.0, 95.0, 60.0, 45.0, 100.0,
                0.0, -45.0, -60.0, -75.0, -90.0, -105.0, -120.0, 120.0, 180.0,
            )
        else:
            yaws_to_try = (0.0, 45.0, 60.0, 90.0, -45.0, -60.0, -90.0, 120.0, -120.0, 180.0)

        # Pick initial pure-Cartesian orientation away from `avoid_xy` (and clearing raised-platform side walls!).
        R_tilted, q_tilted, release_tcp_z, staging_transit_z = _geom_plan_for(0.0, signs_to_try[0])
        rel_tcp_xy: tuple[float, float] = (rx, ry)
        restore_z = max(sz, self._effective_transit_z_m(), staging_transit_z)
        plan_info: dict[str, Any] = {}

        if use_overhang_shift and platform_box is not None:
            best_cart: tuple[tuple[float, float, float], np.ndarray, tuple[float, float, float, float], float, float, tuple[float, float], float] | None = None
            last_wall_err = "no overhang orientation clears raised platform side wall"
            for yw_deg in yaws_to_try:
                for sg in signs_to_try:
                    R_c, q_c, rel_c, tr_c = _geom_plan_for(yw_deg, sg)
                    da = _dot_avoid(R_c)
                    if v_to_avoid is not None and da > 0.25:
                        continue
                    for sh in shifts_to_try:
                        cxy = _release_xy_for(R_c, sh)
                        if cxy is None:
                            continue
                        w_ok, w_clr, w_detail = platform_box.check_rigid_tcp_clear(
                            (cxy[0], cxy[1], rel_c),
                            R_c,
                            table_here,
                            tcp_T_camera=tcp_T_cam,
                            overhang_flip_mode=True,
                        )
                        if not w_ok:
                            last_wall_err = w_detail
                            continue
                        c_score = (-round(w_clr, 4), sh, round(da, 3))
                        if best_cart is None or c_score < best_cart[0]:
                            best_cart = (c_score, R_c, q_c, rel_c, tr_c, cxy, w_clr)
            if best_cart is None and not (check_body and (require_fk or q_start is not None)):
                raise ValueError(
                    f"refused overhang tilt-release flip: {last_wall_err} "
                    f"(platform far_edge_m={platform_box.far_edge_m:.3f} m)"
                )
            if best_cart is not None:
                _, R_tilted, q_tilted, release_tcp_z, staging_transit_z, rel_tcp_xy, w_clr_cart = best_cart
                restore_z = max(sz, self._effective_transit_z_m(), staging_transit_z)
                plan_info = {
                    "mode": "cartesian",
                    "min_wall_clearance_m": w_clr_cart,
                    "release_tcp_xy": rel_tcp_xy,
                }
        elif v_to_avoid is not None:
            best_geom: tuple[float, float, np.ndarray, tuple[float, float, float, float], float, float] | None = None
            for yw_deg in yaws_to_try:
                for sg in signs_to_try:
                    R_c, q_c, rel_c, tr_c = _geom_plan_for(yw_deg, sg)
                    da = _dot_avoid(R_c)
                    if da <= 0.25:
                        cand_g = (da, abs(yw_deg), R_c, q_c, rel_c, tr_c)
                        if best_geom is None or (cand_g[0], cand_g[1]) < (best_geom[0], best_geom[1]):
                            best_geom = cand_g
            if best_geom is not None:
                _, _, R_tilted, q_tilted, release_tcp_z, staging_transit_z = best_geom
                restore_z = max(sz, self._effective_transit_z_m(), staging_transit_z)

        # Live UR12e IK + FK verification (mandatory when require_fk=True or q_start is provided with check_body=True).
        if check_body and (require_fk or q_start is not None):
            if q_start is None:
                raise ValueError(
                    "refused live tilt-release flip: cell.state() missing 6-DOF 'position' required for UR12e IK/FK verification"
                )
            if not self.floor.has_table_z:
                raise ValueError(
                    "refused tilt-release flip: floor.json missing measured table_z_m required for FK verification"
                )
            q_list = [float(v) for v in q_start]
            if len(q_list) != 6 or not all(math.isfinite(v) for v in q_list):
                raise ValueError(f"q_start must be 6 finite joint radians, got {q_start!r}")

            from forgis import fk
            from forgis.ik_move import plan_segmented_ik_path

            q0_arr = np.asarray(q_list, dtype=np.float64)
            T0_fk = fk.fk(q0_arr)
            fk_err_m = float(np.linalg.norm(T0_fk[:3, 3] - np.array([sx, sy, sz], dtype=np.float64)))
            if fk_err_m >= 0.05:
                raise ValueError(
                    f"refused tilt-release flip: FK(q_start) disagrees with staging_tcp by {fk_err_m * 1000:.1f} mm (>= 50 mm)"
                )

            fk_floor = self._fk_floor_arg()
            eff_tip_floor = max(0.005, self.min_floor_clearance_m)
            ws_x = (min(self.workspace.x_min, -0.55), max(self.workspace.x_max, 0.90))
            home_w3_deg = _load_home_wrist3_deg()

            def _verify_path_links(plans: Sequence[Any]) -> tuple[str | None, dict[str, float]]:
                """Verify every sampled joint row across all 4 flip segments against pad, table, side-wall, and avoid_xy."""
                min_pad_fb = float("inf")
                min_wall_clr = float("inf")
                min_rej_clr = float("inf")
                min_tbl_clr = float("inf")
                for pl in plans:
                    for row in pl.sampled_joints:
                        pts = fk.link_points(np.asarray(row, dtype=np.float64))
                        for key_fb in ("fingertips", "tcp", "finger_block_a", "finger_block_b"):
                            z_fb = float(pts[key_fb][2])
                            min_pad_fb = min(min_pad_fb, z_fb - surface_z)
                            if z_fb < min_pad_z - 1e-4:
                                return f"{key_fb} z={z_fb:.4f} < pad {min_pad_z:.4f}", {}
                        for ln_t, rad_t in (
                            ("elbow", fk.ARM_LINK_RADIUS_M),
                            ("wrist_1", fk.ARM_LINK_RADIUS_M),
                            ("wrist_2", fk.ARM_LINK_RADIUS_M),
                            ("wrist_3", fk.ARM_LINK_RADIUS_M),
                            ("gripper_body", fk.GRIPPER_BODY_RADIUS_M),
                            ("camera", fk.CAMERA_RADIUS_M),
                        ):
                            min_tbl_clr = min(min_tbl_clr, float(pts[ln_t][2]) - rad_t - table_here)
                        if avoid_pt is not None:
                            for arm_key in ("wrist_2", "wrist_3", "gripper_body"):
                                d_av = math.hypot(
                                    float(pts[arm_key][0]) - avoid_pt[0],
                                    float(pts[arm_key][1]) - avoid_pt[1],
                                )
                                min_rej_clr = min(min_rej_clr, d_av)
                                if d_av < 0.18:
                                    return f"{arm_key} sweeps within {d_av * 100:.1f} cm of avoid_xy (< 18 cm)", {}
                        # Raised overhang platform: verify EVERY upper link dipping below pad_top_z + 15 mm lies
                        # strictly OUTSIDE the platform's 3D solid footprint (+ link radius + 5 mm margin)!
                        if use_overhang_shift and platform_box is not None:
                            w_ok, w_clr, w_msg = platform_box.check_link_points_clear(
                                pts,
                                table_here,
                                min_clearance_m=PLATFORM_KEEPOUT_MARGIN_M,
                                overhang_flip_mode=True,
                                overhang_wall_margin_m=PLATFORM_OVERHANG_WALL_MARGIN_M,
                            )
                            min_wall_clr = min(min_wall_clr, w_clr)
                            if not w_ok:
                                return w_msg, {}
                        # On raised wide pads (not overhang_clear), also verify upper arm/body/cam against pad surface
                        if not overhang_clear and surface_z > table_here + 1e-6:
                            for ln in ("elbow", "wrist_1", "wrist_2", "wrist_3"):
                                if float(pts[ln][2]) - fk.ARM_LINK_RADIUS_M < surface_z + fk.ARM_FLOOR_MARGIN_M - 1e-4:
                                    return f"{ln} below raised pad margin", {}
                            if float(pts["camera"][2]) - fk.CAMERA_RADIUS_M < surface_z + fk.CAMERA_FLOOR_MARGIN_M - 1e-4:
                                return "camera below raised pad margin", {}
                            if (
                                float(pts["gripper_body"][2]) - fk.GRIPPER_BODY_RADIUS_M
                                < surface_z + fk.GRIPPER_BODY_FLOOR_MARGIN_M - 1e-4
                            ):
                                return "gripper_body below raised pad margin", {}
                return None, {
                    "min_pad_clearance_m": min_pad_fb,
                    "min_wall_clearance_m": min_wall_clr,
                    "min_reject_clearance_m": min_rej_clr,
                    "min_table_clearance_m": min_tbl_clr,
                }

            best_fk: tuple[tuple[Any, ...], np.ndarray, tuple[float, float, float, float], float, float, float, tuple[float, float], dict[str, Any]] | None = None
            last_fk_err: str = "no candidate orientation passed IK/FK"
            restore_target_z_base = max(sz, self._effective_transit_z_m())

            for yw_deg in yaws_to_try:
                for cand_sign in signs_to_try:
                    R_c, q_c, rel_c, tr_c = _geom_plan_for(yw_deg, cand_sign)
                    da = _dot_avoid(R_c)
                    if v_to_avoid is not None and da > 0.25:
                        continue

                    if use_overhang_shift and platform_box is not None:
                        # Raised overhang platform search: aim pink fingertips over pad (+small shift toward far edge)
                        # and allow tilted-approach height z_tilt below staging_above so UR12e wrist_1 stays <= -1 deg!
                        for sh in shifts_to_try:
                            cxy = _release_xy_for(R_c, sh)
                            if cxy is None:
                                continue
                            # Quick rigid pre-filter before running 4-segment IK
                            w_pre_ok, _, w_pre_msg = platform_box.check_rigid_tcp_clear(
                                (cxy[0], cxy[1], rel_c),
                                R_c,
                                table_here,
                                tcp_T_camera=tcp_T_cam,
                                overhang_flip_mode=True,
                            )
                            if not w_pre_ok:
                                last_fk_err = w_pre_msg
                                continue
                            cx_rel, cy_rel = cxy
                            z_tilt_cands = [rel_c + 0.025, rel_c + 0.045, tr_c]
                            passed_this_shift = False
                            for tr_try in z_tilt_cands:
                                tr_try = float(tr_try)
                                if tr_try < rel_c + 0.02 or not self.workspace.contains((cx_rel, cy_rel, tr_try)):
                                    continue
                                rest_z_try = max(restore_target_z_base, tr_try)
                                if not self.workspace.contains((rx, ry, rest_z_try)):
                                    continue
                                try:
                                    p1 = plan_segmented_ik_path(
                                        q0_arr,
                                        [cx_rel, cy_rel, tr_try, *q_c],
                                        floor=fk_floor,
                                        min_fingertip_floor_m=eff_tip_floor,
                                        workspace_x_m=ws_x,
                                    )
                                    p2 = plan_segmented_ik_path(
                                        p1.joint_waypoints[-1],
                                        [cx_rel, cy_rel, rel_c, *q_c],
                                        floor=fk_floor,
                                        monotonic_z_dir="down",
                                        min_fingertip_floor_m=eff_tip_floor,
                                        workspace_x_m=ws_x,
                                    )
                                    p3 = plan_segmented_ik_path(
                                        p2.joint_waypoints[-1],
                                        [cx_rel, cy_rel, tr_try, *q_c],
                                        floor=fk_floor,
                                        monotonic_z_dir="up",
                                        min_fingertip_floor_m=eff_tip_floor,
                                        workspace_x_m=ws_x,
                                    )
                                    p4 = plan_segmented_ik_path(
                                        p3.joint_waypoints[-1],
                                        [rx, ry, rest_z_try, *q_vert],
                                        floor=fk_floor,
                                        min_fingertip_floor_m=eff_tip_floor,
                                        workspace_x_m=ws_x,
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    last_fk_err = str(exc)
                                    continue
                                link_err, metrics = _verify_path_links((p1, p2, p3, p4))
                                if link_err is not None:
                                    last_fk_err = link_err
                                    continue
                                w3_deg = math.degrees(float(p2.joint_waypoints[-1][5]))
                                w3_from_home = abs(w3_deg - home_w3_deg)
                                w1_max = max(
                                    math.degrees(float(r[3]))
                                    for pl in (p1, p2, p3, p4)
                                    for r in pl.sampled_joints
                                )
                                w_clr = float(metrics.get("min_wall_clearance_m", 0.0))
                                # Prefer healthy wrist_3 margin, comfortable >= 10 mm wall clearance, then highest wall clearance & smallest shift
                                score = (
                                    w3_from_home > 170.0,
                                    w_clr < 0.0095,
                                    -round(w_clr, 4),
                                    sh,
                                    w3_from_home,
                                )
                                info = {
                                    "mode": "ik_fk_overhang",
                                    "yaw_deg": float(yw_deg),
                                    "sign": int(cand_sign),
                                    "tip_shift_m": float(sh),
                                    "release_tcp_xy": cxy,
                                    "z_tilt_m": tr_try,
                                    "z_rel_m": rel_c,
                                    "restore_z_m": rest_z_try,
                                    "wrist_1_max_deg": w1_max,
                                    "wrist_3_deg": w3_deg,
                                    "wrist_3_from_home_deg": w3_from_home,
                                    **metrics,
                                }
                                if best_fk is None or score < best_fk[0]:
                                    best_fk = (score, R_c, q_c, rel_c, tr_try, rest_z_try, cxy, info)
                                passed_this_shift = True
                                break
                            if passed_this_shift and best_fk is not None and float(best_fk[7].get("min_wall_clearance_m", 0.0)) >= 0.015:
                                break
                        if best_fk is not None and float(best_fk[7].get("min_wall_clearance_m", 0.0)) >= 0.015 and not best_fk[0][0]:
                            break
                        continue

                    # Standard flush / wide-pad IK/FK verification
                    try:
                        p_tilt = plan_segmented_ik_path(
                            q0_arr,
                            [rx, ry, tr_c, *q_c],
                            floor=fk_floor,
                            min_fingertip_floor_m=eff_tip_floor,
                            workspace_x_m=ws_x,
                        )
                    except Exception as exc:  # noqa: BLE001
                        last_fk_err = str(exc)
                        continue

                    q_tilted_tr = np.asarray(p_tilt.joint_waypoints[-1], dtype=np.float64)
                    pts_tr = fk.link_points(q_tilted_tr)
                    if avoid_pt is not None:
                        w2_dist_avoid = math.hypot(
                            float(pts_tr["wrist_2"][0]) - avoid_pt[0],
                            float(pts_tr["wrist_2"][1]) - avoid_pt[1],
                        )
                        if w2_dist_avoid < 0.18:
                            last_fk_err = f"wrist_2 too close to avoid_xy ({w2_dist_avoid * 100:.1f} cm < 18 cm)"
                            continue

                    tcp_z_tr = float(pts_tr["tcp"][2])
                    req_overhang = 0.0
                    for link_name in ("elbow", "wrist_1", "wrist_2", "wrist_3"):
                        drop = tcp_z_tr - float(pts_tr[link_name][2]) + fk.ARM_LINK_RADIUS_M + fk.ARM_FLOOR_MARGIN_M
                        req_overhang = max(req_overhang, drop)
                    cam_drop = tcp_z_tr - float(pts_tr["camera"][2]) + fk.CAMERA_RADIUS_M + fk.CAMERA_FLOOR_MARGIN_M
                    req_overhang = max(req_overhang, cam_drop)
                    rel_fk_base = max(rel_c, overhang_surface_z + req_overhang + 0.005)

                    for bump in range(6):
                        rel_try = rel_fk_base + 0.01 * bump
                        tr_try = max(tr_c, rel_try + 0.03)
                        if not self.workspace.contains((rx, ry, tr_try)):
                            break
                        try:
                            p1 = (
                                p_tilt
                                if abs(tr_try - tr_c) < 1e-9
                                else plan_segmented_ik_path(
                                    q0_arr,
                                    [rx, ry, tr_try, *q_c],
                                    floor=fk_floor,
                                    min_fingertip_floor_m=eff_tip_floor,
                                    workspace_x_m=ws_x,
                                )
                            )
                            p2 = plan_segmented_ik_path(
                                p1.joint_waypoints[-1],
                                [rx, ry, rel_try, *q_c],
                                floor=fk_floor,
                                monotonic_z_dir="down",
                                min_fingertip_floor_m=eff_tip_floor,
                                workspace_x_m=ws_x,
                            )
                            p3 = plan_segmented_ik_path(
                                p2.joint_waypoints[-1],
                                [rx, ry, tr_try, *q_c],
                                floor=fk_floor,
                                monotonic_z_dir="up",
                                min_fingertip_floor_m=eff_tip_floor,
                                workspace_x_m=ws_x,
                            )
                            p4 = plan_segmented_ik_path(
                                p3.joint_waypoints[-1],
                                [rx, ry, tr_try, *q_vert],
                                floor=fk_floor,
                                min_fingertip_floor_m=eff_tip_floor,
                                workspace_x_m=ws_x,
                            )
                        except Exception as exc:  # noqa: BLE001
                            last_fk_err = str(exc)
                            continue
                        link_err, metrics = _verify_path_links((p1, p2, p3, p4))
                        if link_err is not None:
                            last_fk_err = link_err
                            continue
                        w3_deg = math.degrees(float(p2.joint_waypoints[-1][5]))
                        w3_from_home = abs(w3_deg - home_w3_deg)
                        score = (w3_from_home > 170.0, round(da, 3), w3_from_home, abs(yw_deg))
                        info = {
                            "mode": "ik_fk",
                            "yaw_deg": float(yw_deg),
                            "sign": int(cand_sign),
                            "tip_shift_m": 0.0,
                            "release_tcp_xy": (rx, ry),
                            "z_tilt_m": tr_try,
                            "z_rel_m": rel_try,
                            "restore_z_m": tr_try,
                            "wrist_3_deg": w3_deg,
                            "wrist_3_from_home_deg": w3_from_home,
                            **metrics,
                        }
                        if best_fk is None or score < best_fk[0]:
                            best_fk = (score, R_c, q_c, rel_try, tr_try, tr_try, (rx, ry), info)
                        break

            if best_fk is None:
                raise ValueError(
                    f"no IK/FK-safe {tilt:g} deg flip path from staging_above ({last_fk_err})"
                )
            _, R_tilted, q_tilted, release_tcp_z, staging_transit_z, restore_z, rel_tcp_xy, plan_info = best_fk

        self._last_flip_plan_info = dict(plan_info)

        def _make_wp(
            name: str,
            xy: tuple[float, float],
            tcp_z: float,
            R: np.ndarray,
            quat: tuple[float, float, float, float],
            angle_deg: float,
            gripper_action: str | None = None,
        ) -> TiltFlipWaypoint:
            xyz = (float(xy[0]), float(xy[1]), float(tcp_z))
            if not self.workspace.contains(xyz):
                raise ValueError(
                    f"flip waypoint {name!r} target {[round(v, 4) for v in xyz]} outside safe workspace {self.workspace}"
                )
            tips_vec = np.array(xyz, dtype=np.float64) + R @ np.array([0.0, 0.0, FINGERTIP_BELOW_TCP_M], dtype=np.float64)
            tips_xyz = (float(tips_vec[0]), float(tips_vec[1]), float(tips_vec[2]))
            if tips_xyz[2] < min_pad_z - 1e-9:
                raise ValueError(
                    f"flip waypoint {name!r} puts fingertips at z={tips_xyz[2]:.4f} m, below safe pad floor {min_pad_z:.4f} m"
                )
            if xyz[2] < min_pad_z - 1e-9:
                raise ValueError(
                    f"flip waypoint {name!r} puts TCP at z={xyz[2]:.4f} m, below safe pad floor {min_pad_z:.4f} m"
                )
            if check_body:
                lowest_pad_z = xyz[2] + _min_pad_contact_z_offset_from_tcp(R)
                if lowest_pad_z < min_pad_z - 1e-9:
                    raise ValueError(
                        f"flip waypoint {name!r} puts finger/block at z={lowest_pad_z:.4f} m, "
                        f"below safe pad floor {min_pad_z:.4f} m"
                    )
            lowest_tool_z = xyz[2] + _min_tool_z_offset_from_tcp(
                R, check_gripper_body=check_body, tcp_T_camera=tcp_T_cam
            )
            if lowest_tool_z < overhang_min_z - 1e-9:
                raise ValueError(
                    f"flip waypoint {name!r} puts lowest tool/wrist part at z={lowest_tool_z:.4f} m, "
                    f"below safe clearance floor {overhang_min_z:.4f} m"
                )
            return TiltFlipWaypoint(
                name=name,
                xyz=xyz,
                quat=quat,
                tips_xyz=tips_xyz,
                tilt_deg=float(angle_deg),
                tips_above_pad_m=tips_xyz[2] - surface_z,
                tcp_above_pad_m=xyz[2] - surface_z,
                gripper_action=gripper_action,
            )

        return [
            _make_wp("tilt_above_pad", rel_tcp_xy, staging_transit_z, R_tilted, q_tilted, tilt),
            _make_wp("release_tilted", rel_tcp_xy, release_tcp_z, R_tilted, q_tilted, tilt, gripper_action="open"),
            _make_wp("retreat_tilted", rel_tcp_xy, staging_transit_z, R_tilted, q_tilted, tilt),
            _make_wp("restore_vertical", (rx, ry), restore_z, R_vert, q_vert, 0.0),
        ]

    tilt_release_on_staging_pad = plan_tilt_release_flip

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

    def check_platform_transit_clear_cartesian(
        self,
        end_xyz: Sequence[float],
        quat: Sequence[float],
        *,
        start_xyz: Sequence[float] | None = None,
        min_clearance_m: float = PLATFORM_KEEPOUT_MARGIN_M,
        n_samples: int = 21,
    ) -> tuple[bool, float, str]:
        """Verify a Cartesian target or straight segment clears the raised staging platform 3D keep-out box."""
        if not self._has_raised_platform():
            return True, float("inf"), "platform not raised"
        assert self.staging_platform is not None
        R = quat_xyzw_to_rotmat(*[float(v) for v in quat])
        p_end = np.asarray([float(end_xyz[0]), float(end_xyz[1]), float(end_xyz[2])], dtype=np.float64)
        tcp_T_cam = getattr(self.calib, "tcp_T_camera", None)
        table_z = float(self.floor.table_z_m)
        if start_xyz is None:
            pts_seq = [p_end]
        else:
            p_start = np.asarray([float(start_xyz[0]), float(start_xyz[1]), float(start_xyz[2])], dtype=np.float64)
            pts_seq = [p_start + float(alpha) * (p_end - p_start) for alpha in np.linspace(0.0, 1.0, max(2, n_samples))]
        worst_clr = float("inf")
        worst_msg = "clear"
        for pt in pts_seq:
            ok, clr, msg = self.staging_platform.check_rigid_tcp_clear(
                pt, R, table_z, tcp_T_camera=tcp_T_cam, min_clearance_m=min_clearance_m
            )
            if clr < worst_clr:
                worst_clr = clr
                worst_msg = msg
            if not ok:
                return False, clr, msg
        return True, worst_clr, worst_msg

    def check_platform_transit_clear_joints(
        self,
        q_start: Sequence[float],
        q_end_or_path: Sequence[float] | Sequence[Sequence[float]],
        *,
        min_clearance_m: float = PLATFORM_KEEPOUT_MARGIN_M,
        n_samples: int = 25,
        overhang_flip_mode: bool = False,
    ) -> tuple[bool, float, str]:
        """Verify all UR12e links (`forgis.fk.link_points`) along a joint path clear the 3D platform keep-out box."""
        if not self._has_raised_platform():
            return True, float("inf"), "platform not raised"
        assert self.staging_platform is not None
        from forgis import fk

        arr = np.asarray(q_end_or_path, dtype=np.float64)
        if arr.ndim == 2:
            rows = [arr[i] for i in range(arr.shape[0])]
        else:
            q0 = np.asarray(q_start, dtype=np.float64)
            q1 = arr.reshape(6)
            rows = [q0 + float(a) * (q1 - q0) for a in np.linspace(0.0, 1.0, max(2, n_samples))]

        table_z = float(self.floor.table_z_m)
        worst_clr = float("inf")
        worst_msg = "clear"
        for q in rows:
            pts = fk.link_points(q)
            ok, clr, msg = self.staging_platform.check_link_points_clear(
                pts,
                table_z,
                min_clearance_m=min_clearance_m,
                overhang_flip_mode=overhang_flip_mode,
            )
            if clr < worst_clr:
                worst_clr = clr
                worst_msg = msg
            if not ok:
                return False, clr, msg
        return True, worst_clr, worst_msg

    def _move_pose(self, pose_name: str, stop_event: threading.Event | None = None) -> str:
        from forgis.cell import go_home as safe_go_home, load_pose

        self._check_not_stopped(stop_event)
        safe_z = self._effective_transit_z_m()

        # When a raised staging platform (> 2 cm) is configured, verify target pose and joint transit path
        # clear the 3D platform keep-out box (fail closed before moving!).
        if self._has_raised_platform() and not self.dry_run_motions:
            try:
                target_deg = load_pose(pose_name)
            except KeyError:
                target_deg = None
            if target_deg is not None and len(target_deg) >= 6:
                q_target = np.radians(np.asarray(target_deg[:6], dtype=np.float64))
                ok_t, _, msg_t = self.check_platform_transit_clear_joints(q_target, q_target, n_samples=1)
                if not ok_t:
                    raise ValueError(f"staging platform keep-out refused target pose {pose_name!r}: {msg_t}")
                if self.cell is not None:
                    st_cur = self.cell.state()
                    pos_cur = st_cur.get("position")
                    tcp_cur = st_cur.get("tcp_pose")
                    if (
                        isinstance(pos_cur, (list, tuple, np.ndarray))
                        and len(pos_cur) >= 6
                        and all(math.isfinite(float(v)) for v in pos_cur[:6])
                    ):
                        q_cur = np.asarray([float(v) for v in pos_cur[:6]], dtype=np.float64)
                        from forgis import fk
                        from forgis.ik_move import plan_segmented_ik_path

                        T_cur_fk = fk.fk(q_cur)
                        fk_matches = (
                            isinstance(tcp_cur, (list, tuple, np.ndarray))
                            and len(tcp_cur) >= 3
                            and float(np.linalg.norm(T_cur_fk[:3, 3] - np.asarray(tcp_cur[:3], dtype=np.float64))) < 0.05
                        )
                        if fk_matches:
                            ok_j, _, msg_j = self.check_platform_transit_clear_joints(q_cur, q_target)
                            if not ok_j:
                                # go_home lifts straight up to safe_z first when below safe_z — check that 2-step path!
                                if float(tcp_cur[2]) < safe_z - 1e-4 and len(tcp_cur) >= 7:
                                    lifted_xyz = [float(tcp_cur[0]), float(tcp_cur[1]), safe_z]
                                    ok_lift, _, msg_lift = self.check_platform_transit_clear_cartesian(
                                        lifted_xyz, tcp_cur[3:7], start_xyz=tcp_cur[:3]
                                    )
                                    if not ok_lift:
                                        raise ValueError(
                                            f"staging platform keep-out refused lift before {pose_name!r}: {msg_lift}"
                                        )
                                    try:
                                        p_lift = plan_segmented_ik_path(
                                            q_cur,
                                            [*lifted_xyz, *[float(v) for v in tcp_cur[3:7]]],
                                            floor=self._fk_floor_arg(),
                                            monotonic_z_dir="up",
                                            min_fingertip_floor_m=max(0.005, self.min_floor_clearance_m),
                                            workspace_x_m=(min(self.workspace.x_min, -0.55), max(self.workspace.x_max, 0.90)),
                                        )
                                        q_lifted = np.asarray(p_lift.joint_waypoints[-1], dtype=np.float64)
                                        ok_j2, _, msg_j2 = self.check_platform_transit_clear_joints(q_lifted, q_target)
                                        if not ok_j2:
                                            raise ValueError(
                                                f"staging platform keep-out refused transit to {pose_name!r}: {msg_j2}"
                                            )
                                    except ValueError:
                                        raise
                                    except Exception:
                                        raise ValueError(
                                            f"staging platform keep-out refused transit to {pose_name!r}: {msg_j}"
                                        )
                                else:
                                    raise ValueError(
                                        f"staging platform keep-out refused transit to {pose_name!r}: {msg_j}"
                                    )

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
                safe_z_m=safe_z,
                verbose=False,
                should_stop=stop_pred,
            )
        except TypeError:
            res = safe_go_home(
                guarded, pose=pose_name, speed=self.move_j_speed, safe_z_m=safe_z, verbose=False
            )
        return f"moved to {pose_name} ({[round(v, 1) for v in res.get('final_deg') or []]} deg)"

    def go_home(self, stop_event: threading.Event | None = None) -> str:
        return self._move_pose("home", stop_event=stop_event)

    def lift_straight_up(self, min_z_m: float = 0.25) -> str:
        """Emergency/recovery vertical lift only (never moves sideways)."""
        if self._estop_latched.is_set() or self._soft_stopped.is_set():
            return "skipped lift: stopped / E-STOP latched"
        target_min_z = max(float(min_z_m), self._effective_transit_z_m())
        if self.dry_run_motions or self.cell is None:
            self._planned_motions.append(f"dry-run: lift straight up to z >= {target_min_z:.3f} m")
            return f"dry-run: lifted to {target_min_z:.3f} m"
        st = self.cell.state()
        if self._estop_latched.is_set() or self._soft_stopped.is_set():
            return "skipped lift: stopped / E-STOP latched"
        if st.get("mode") != "ready":
            return f"skipped lift: arm mode is {st.get('mode')}"
        tcp = list(st["tcp_pose"])
        target_z = target_min_z
        if tcp[2] >= target_z:
            return f"already at safe z={tcp[2]:.3f} m"
        pose = [tcp[0], tcp[1], target_z, tcp[3], tcp[4], tcp[5], tcp[6]]
        if self._has_raised_platform():
            ok_p, _, msg_p = self.check_platform_transit_clear_cartesian(pose[:3], pose[3:7], start_xyz=tcp[:3])
            if not ok_p:
                raise ValueError(f"staging platform keep-out refused lift_straight_up: {msg_p}")
        res = move_l_with_ik_fallback(
            self.cell,
            pose,
            speed=0.05,
            acceleration=0.5,
            floor=self._fk_floor_arg(),
            should_stop=self._stop_predicate(),
            monotonic_z_dir="up",
            ik_speed=self.move_j_speed,
            dry_run=False,
            min_fingertip_floor_m=max(0.005, self.min_floor_clearance_m),
            workspace_x_m=(self.workspace.x_min, self.workspace.x_max),
        )
        msgs = res.get("messages") or []
        return str(msgs[-1]) if msgs else f"lifted via {res.get('method', 'move_l')}"

    def _base_surface_under_m(self, x: float, y: float) -> float:
        """Underlying table or bin-floor surface at (x, y) BEFORE accounting for any raised staging platform."""
        sb = self.floor.source_bin
        if sb is not None and self.floor.has_plane_abc:
            return self.floor.z_at(x, y) if sb.contains(x, y) else float(self.floor.table_z_m)
        return min(float(self.floor.table_z_m), self.floor.z_at(x, y))

    def floor_under_m(self, x: float, y: float) -> float:
        """The surface under (x, y) the fingertips must never go below: the bin floor plane inside the source bin's
        measured inner floor, the raised staging platform top over the platform footprint, and the table elsewhere."""
        base_z = self._base_surface_under_m(x, y)
        if self._is_over_raised_platform(x, y):
            return max(base_z, self.staging_pad_z_m())
        return base_z

    def hover_xyz(
        self,
        hit: Sequence[float],
        tcp_pose: Sequence[float],
        opening_mm: float | None = None,
        *,
        color: str | None = None,
    ) -> list[float]:
        """Stage 1 / post-flip hover TCP over a block's surface point `hit`, tool orientation as in tcp_pose:
        cam2 (54 mm off the TCP) centred over it, inspect_height_m above it (~30.5 cm cam2-to-surface, ~26 cm
        cam2-to-block). Over a raised staging platform, uses pad_top_z (never raw bin floor!) and skips bin-rim
        wall logic; inside source_bin, rises above the rim near a wall."""
        base_R_tcp = quat_xyzw_to_rotmat(*[float(v) for v in tcp_pose[3:7]])
        cam_xy_in_tcp = np.array([self.calib.tcp_T_camera[0, 3], self.calib.tcp_T_camera[1, 3], 0.0])
        tcp_shift = base_R_tcp @ cam_xy_in_tcp
        hx, hy = float(hit[0]), float(hit[1])
        over_plat = self._is_over_raised_platform(hx, hy)
        base_hit_z = max(float(hit[2]), self.staging_pad_z_m()) if over_plat else float(hit[2])
        hover_z = max(self.workspace.z_min, base_hit_z + self.inspect_height_m)
        if over_plat:
            hover_z = max(hover_z, self.staging_pad_z_m() + FINGERTIP_BELOW_TCP_M + MIN_RAISED_PAD_TRANSIT_TIPS_CLEARANCE_M)
            hover_z = min(hover_z, float(self.workspace.z_max) - 0.01)
        xyz = [float(hx - tcp_shift[0]), float(hy - tcp_shift[1]), hover_z]
        if not self.workspace.contains(xyz):
            xyz = [hx, hy, hover_z]
        if over_plat:
            return xyz
        sb = self.floor.source_bin
        if sb is not None and not self.check_bin_wall_clearance(
            xyz[0], xyz[1], xyz[2], opening_mm=opening_mm, quat=tcp_pose[3:7], color=color
        )[0]:
            tilt_drop = FINGERTIP_BELOW_TCP_M * float(base_R_tcp[2, 2])     # tips = TCP + this in z
            xyz[2] = max(xyz[2], sb.wall_top_z_m + _tool.RIM_TIPS_CLEARANCE_M - tilt_drop + 0.001)
        return xyz

    def staging_hover_xyz(
        self,
        tcp_pose: Sequence[float],
        target_xy: Sequence[float] | None = None,
    ) -> list[float]:
        """Post-flip inspection hover over the staging pad at the same cam2-to-block distance as Stage 1 (~26 cm).

        Places cam2 directly above `target_xy` (defaults to `staging_pad_release_xy(tcp_pose)`) at
        `TCP z = pad_top_z + h_c_m + inspect_height_m` (giving cam2 height ~30.5 cm over `pad_top_z`,
        ~26-28 cm over a flat block — matching the distance where inspector `tau` was fitted!).
        """
        tx, ty = (
            (float(target_xy[0]), float(target_xy[1]))
            if target_xy is not None
            else self.staging_pad_release_xy(tcp_pose)
        )
        pad_z = self.staging_pad_z_m()
        return self.hover_xyz([tx, ty, pad_z + self.h_c_m], tcp_pose)

    def _safe_move_l(
        self,
        xyz: list[float] | np.ndarray,
        quat: list[float],
        stop_event: threading.Event,
        speed: float | None = None,
        check_walls: bool = True,
        label: str = "",
        *,
        opening_mm: float | None = None,
        color: str | None = None,
        monotonic_z_dir: str | int | None = None,
        should_stop: Callable[[], bool] | None = None,
        check_platform: bool = True,
    ) -> None:
        self._check_not_stopped(stop_event)
        if should_stop is not None and bool(should_stop()):
            raise RuntimeError("stopped by operator")
        if not self.workspace.contains(xyz):
            raise ValueError(f"target {[round(float(v), 4) for v in xyz]} outside safe workspace {self.workspace}")
        tips_z = float(xyz[2]) + FINGERTIP_BELOW_TCP_M * float(quat_xyzw_to_rotmat(*[float(v) for v in quat])[2, 2])
        floor_here = self.floor_under_m(float(xyz[0]), float(xyz[1]))
        if tips_z < floor_here:
            raise ValueError(f"target TCP z {float(xyz[2]):.4f} m puts the fingertips (32 mm under it) at "
                             f"{tips_z:.4f} m, under the floor ({floor_here:.4f} m)")
        if check_walls:
            wall_ok, wall_reason = self.check_bin_wall_clearance(
                float(xyz[0]), float(xyz[1]), float(xyz[2]),
                opening_mm=opening_mm, quat=quat, color=color,
            )
            if not wall_ok:
                raise ValueError(f"bin wall clearance refused: {wall_reason}")
        if check_platform and self._has_raised_platform():
            start_xyz: list[float] | None = None
            q_cur_arr: np.ndarray | None = None
            if self.cell is not None:
                try:
                    st_p = self.cell.state()
                    tcp_p = st_p.get("tcp_pose")
                    if isinstance(tcp_p, (list, tuple, np.ndarray)) and len(tcp_p) >= 3:
                        if all(math.isfinite(float(v)) for v in tcp_p[:3]):
                            start_xyz = [float(tcp_p[0]), float(tcp_p[1]), float(tcp_p[2])]
                    pos_p = st_p.get("position")
                    if (
                        not self.dry_run_motions
                        and isinstance(pos_p, (list, tuple, np.ndarray))
                        and len(pos_p) >= 6
                        and all(math.isfinite(float(v)) for v in pos_p[:6])
                    ):
                        q_cur_arr = np.asarray([float(v) for v in pos_p[:6]], dtype=np.float64)
                except Exception:  # noqa: BLE001
                    start_xyz = None
                    q_cur_arr = None
            plat_ok, _, plat_msg = self.check_platform_transit_clear_cartesian(
                xyz, quat, start_xyz=start_xyz
            )
            if not plat_ok:
                raise ValueError(f"staging platform keep-out refused ({label or 'move_l'}): {plat_msg}")
            if q_cur_arr is not None and start_xyz is not None:
                from forgis import fk
                from forgis.ik_move import plan_segmented_ik_path

                T_cur = fk.fk(q_cur_arr)
                if float(np.linalg.norm(T_cur[:3, 3] - np.asarray(start_xyz, dtype=np.float64))) < 0.05:
                    # Also verify arm/wrist FK links whenever move passes near the raised platform
                    assert self.staging_platform is not None
                    px, py = self.staging_platform.center_xy_m
                    near_plat = (
                        math.hypot(float(xyz[0]) - px, float(xyz[1]) - py) < 0.45
                        or math.hypot(start_xyz[0] - px, start_xyz[1] - py) < 0.45
                    )
                    if near_plat:
                        try:
                            pl_chk = plan_segmented_ik_path(
                                q_cur_arr,
                                [float(xyz[0]), float(xyz[1]), float(xyz[2]), *[float(v) for v in quat]],
                                floor=self._fk_floor_arg(),
                                monotonic_z_dir=monotonic_z_dir,
                                min_fingertip_floor_m=max(0.005, self.min_floor_clearance_m),
                                workspace_x_m=(min(self.workspace.x_min, -0.55), max(self.workspace.x_max, 0.90)),
                            )
                            fk_ok, _, fk_msg = self.check_platform_transit_clear_joints(
                                q_cur_arr, pl_chk.sampled_joints
                            )
                            if not fk_ok:
                                raise ValueError(
                                    f"staging platform FK keep-out refused ({label or 'move_l'}): {fk_msg}"
                                )
                        except ValueError:
                            raise
                        except Exception:  # noqa: BLE001
                            pass
        spd = self.move_l_speed if speed is None else float(speed)
        pose = [float(xyz[0]), float(xyz[1]), float(xyz[2]), float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]
        if self.dry_run_motions:
            suffix = f" ({label})" if label else ""
            self._planned_motions.append(f"dry-run: move_l xyz={[round(v, 4) for v in pose[:3]]} speed={spd}{suffix}")
            return
        # cell-api 0.4.0 signature: move_l(pose, speed=0.0, acceleration=0.0) — no lock held across blocking move!
        # Falls back to FK-verified segmented seeded-IK move_j ONLY on UR pose/safety-limit refusal.
        self._check_not_stopped(stop_event)
        if should_stop is not None and bool(should_stop()):
            raise RuntimeError("stopped by operator")
        move_l_with_ik_fallback(
            self.cell,
            pose,
            speed=spd,
            acceleration=self.move_l_accel,
            floor=self._fk_floor_arg(),
            should_stop=self._stop_predicate(stop_event, should_stop),
            monotonic_z_dir=monotonic_z_dir,
            ik_speed=self.move_j_speed,
            dry_run=False,
            min_fingertip_floor_m=max(0.005, self.min_floor_clearance_m),
            workspace_x_m=(self.workspace.x_min, self.workspace.x_max),
        )

    def _guarded_descend(
        self,
        grasp_xyz: list[float],
        quat: list[float],
        stop_event: threading.Event,
        *,
        opening_mm: float | None = None,
        color: str | None = None,
        check_walls: bool = True,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        """PLAN.md §6 guarded descent: last ~15 mm at ~10 mm/s, checking |Δfz| > 8 N if wrench is available."""
        pre_z = grasp_xyz[2] + self.guarded_step_m
        self._safe_move_l(
            [grasp_xyz[0], grasp_xyz[1], pre_z],
            quat,
            stop_event,
            speed=self.move_l_speed,
            check_walls=check_walls,
            opening_mm=opening_mm,
            color=color,
            monotonic_z_dir="down",
            label="pre-descent",
            should_stop=should_stop,
        )
        if self.dry_run_motions:
            self._safe_move_l(
                grasp_xyz,
                quat,
                stop_event,
                speed=self.guarded_speed_m_s,
                check_walls=check_walls,
                opening_mm=opening_mm,
                color=color,
                monotonic_z_dir="down",
                label="guarded descent",
                should_stop=should_stop,
            )
            return
        # Sample fz baseline if tcp_wrench is reported by cell.state()
        with self._cell_lock:
            st0 = self.cell.state()
        wrench0 = st0.get("tcp_wrench") or st0.get("wrench")
        if wrench0 is None or len(wrench0) < 3:
            self._safe_move_l(
                grasp_xyz,
                quat,
                stop_event,
                speed=self.guarded_speed_m_s,
                check_walls=check_walls,
                opening_mm=opening_mm,
                color=color,
                monotonic_z_dir="down",
                label="guarded descent",
                should_stop=should_stop,
            )
            return
        fz0 = float(wrench0[2])
        # Descend in small increments checking |Δfz| > guarded_fz_n
        steps = 5
        for k in range(1, steps + 1):
            z_k = pre_z - (self.guarded_step_m * k / steps)
            self._safe_move_l(
                [grasp_xyz[0], grasp_xyz[1], z_k],
                quat,
                stop_event,
                speed=self.guarded_speed_m_s,
                check_walls=check_walls,
                opening_mm=opening_mm,
                color=color,
                monotonic_z_dir="down",
                label=f"guarded step {k}/{steps}",
                should_stop=should_stop,
            )
            with self._cell_lock:
                stk = self.cell.state()
            wk = stk.get("tcp_wrench") or stk.get("wrench")
            if wk is not None and len(wk) >= 3 and abs(float(wk[2]) - fz0) > self.guarded_fz_n:
                # Contact detected: back off 1 mm before closing
                self._safe_move_l(
                    [grasp_xyz[0], grasp_xyz[1], z_k + 0.001],
                    quat,
                    stop_event,
                    speed=self.guarded_speed_m_s,
                    check_walls=check_walls,
                    opening_mm=opening_mm,
                    color=color,
                    monotonic_z_dir="up",
                    label="guarded backoff",
                    should_stop=should_stop,
                )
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
                if self.cell is not None:
                    w3_err = self.check_wrist3_cable_guard(self.cell.state())
                    if w3_err:
                        return StageResult(
                            ok=False, reason=w3_err, error_kind="wrist3_cable_wrap", elapsed_s=time.monotonic() - t0
                        )
            self._move_pose(self.source_pose, stop_event=stop_event)
            if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                return StageResult(ok=False, reason="stopped before scan", error_kind="stopped",
                                   elapsed_s=time.monotonic() - t0)

            self._command_gripper_mm(self.preopen_actual_mm(), stop_event=stop_event)
            bgr, _, st = self.capture_settled_cam2(stop_event)
            if bgr is None:
                return StageResult(ok=False, reason="failed to decode cam2 survey image", elapsed_s=time.monotonic() - t0)

            h, w = bgr.shape[:2]
            raw_dets = detect_blocks(bgr, calib=self.calib, empty_bin_bgr=self.empty_bin_bgr)
            # Restrict detections strictly to hits inside source_bin + wall clearance BEFORE tracking prev_detections
            # (so blocks placed in the kit/reject bin can NEVER count as 'newly appeared' on the next survey!).
            cur_w3 = (
                float(st["position"][5])
                if isinstance(st.get("position"), (list, tuple, np.ndarray)) and len(st["position"]) >= 6
                else None
            )
            in_bin: list[tuple[BlockDetection, np.ndarray]] = []
            for cand in raw_dets:
                proj = self.calib.pixel_to_plane_base(
                    cand.u, cand.v, w, h, st["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m
                )
                if proj is None or not self.workspace.contains(proj):
                    continue
                cand_w_mm = self.grasp_width_mm_for_color(cand.color)
                cand_open_mm = self.preopen_actual_mm(cand.color)
                grasp_z_cand = self.safe_grasp_z_m(float(proj[0]), float(proj[1]), width_mm=cand_w_mm)
                _, wall_ok, _ = self.select_grasp_quat(
                    float(proj[0]), float(proj[1]), grasp_z_cand,
                    st["tcp_pose"][3:7],
                    opening_mm=cand_open_mm,
                    block_angle_deg=cand.angle_deg,
                    current_wrist3_rad=cur_w3,
                )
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

            # Move to hover with cam2 centered over the candidate (higher near a wall: hover_xyz)
            chosen_w_mm = self.grasp_width_mm_for_color(chosen.color)
            chosen_open_mm = self.preopen_actual_mm(chosen.color)
            hover_xyz = self.hover_xyz(hit, st["tcp_pose"], opening_mm=chosen_open_mm)
            self._safe_move_l(hover_xyz, list(st["tcp_pose"][3:]), stop_event, opening_mm=chosen_open_mm, label="hover")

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
                    cur_w3_h = (
                        float(st_h["position"][5])
                        if isinstance(st_h.get("position"), (list, tuple, np.ndarray)) and len(st_h["position"]) >= 6
                        else None
                    )
                    ref_z = self.safe_grasp_z_m(float(refined[0]), float(refined[1]), width_mm=chosen_w_mm)
                    _, ref_wall_ok, _ = self.select_grasp_quat(
                        float(refined[0]), float(refined[1]), ref_z,
                        st_h["tcp_pose"][3:7],
                        opening_mm=chosen_open_mm,
                        block_angle_deg=det.angle_deg,
                        current_wrist3_rad=cur_w3_h,
                    )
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
            cur_w3_acq = (
                float(st_h["position"][5])
                if isinstance(st_h.get("position"), (list, tuple, np.ndarray)) and len(st_h["position"]) >= 6
                else None
            )
            det_w_mm = self.grasp_width_mm_for_color(det.color)
            det_open_mm = self.preopen_actual_mm(det.color)
            gz = self.safe_grasp_z_m(float(proj[0]), float(proj[1]), width_mm=det_w_mm)
            _, wall_ok, _ = self.select_grasp_quat(
                float(proj[0]), float(proj[1]), gz,
                st_h["tcp_pose"][3:7],
                opening_mm=det_open_mm,
                block_angle_deg=det.angle_deg,
                current_wrist3_rad=cur_w3_acq,
            )
            if not wall_ok:
                continue
            dist = math.hypot(float(proj[0]) - ref_xy[0], float(proj[1]) - ref_xy[1])
            if dist <= max_offset_m and dist < best_dist:
                best_dist = dist
                best = proj
        return best

    def _acquire_staging_target(
        self, stop_event: threading.Event, expected_color: str | None = None, max_offset_m: float = 0.08
    ) -> np.ndarray | None:
        """Locate the flipped block on the staging pad top plane `z = pad_top_z` (never bin_floor_z).

        On a raised staging platform (> 2 cm), strictly restricts cam2 detections to the platform top footprint
        (covering >= 10 cm toward the base where the block tumbles!) and never blindly falls back to the old
        release pose when cam2 returns a clear frame with no block on the platform.
        """
        if self.cell is None:
            return None
        pad_z = self.staging_pad_z_m()
        st = self.cell.state()
        tcp = st.get("tcp_pose")
        if not tcp or len(tcp) < 7:
            return None
        raised = self._has_raised_platform()
        eff_max_offset = max_offset_m
        if raised and self.staging_platform is not None:
            eff_max_offset = max(
                float(max_offset_m),
                math.hypot(self.staging_platform.near_extent_m, self.staging_platform.half_width_m) + 0.02,
            )
        has_cam = hasattr(self.cell, "image") or "cam2" in self.cam_cells
        got_valid_frame = False
        if has_cam:
            try:
                bgr_h, _, st_h = self.capture_settled_cam2(stop_event)
            except Exception:
                bgr_h, st_h = None, st
            if bgr_h is not None and "tcp_pose" in st_h:
                got_valid_frame = True
                dets_h = detect_blocks(bgr_h, calib=self.calib)
                if expected_color:
                    filtered = [d for d in dets_h if d.color == expected_color]
                    if filtered:
                        dets_h = filtered
                pad_rx, pad_ry = self.staging_pad_release_xy(st_h["tcp_pose"])
                cam_center = self.calib.pixel_to_plane_base(
                    bgr_h.shape[1] / 2.0, bgr_h.shape[0] / 2.0, bgr_h.shape[1], bgr_h.shape[0],
                    st_h["tcp_pose"], plane_z_m=pad_z, z_offset_m=self.h_c_m,
                )
                ref_xy = (
                    (pad_rx, pad_ry)
                    if raised
                    else (
                        (float(cam_center[0]), float(cam_center[1]))
                        if cam_center is not None
                        else (float(st_h["tcp_pose"][0]), float(st_h["tcp_pose"][1]))
                    )
                )
                best: np.ndarray | None = None
                best_dist = float("inf")
                for det in dets_h:
                    proj = self.calib.pixel_to_plane_base(
                        det.u, det.v, bgr_h.shape[1], bgr_h.shape[0],
                        st_h["tcp_pose"], plane_z_m=pad_z, z_offset_m=self.h_c_m,
                    )
                    if proj is None or not self.workspace.contains(proj):
                        continue
                    if raised and self.staging_platform is not None:
                        if not self.staging_platform.contains_xy(float(proj[0]), float(proj[1]), margin_m=-0.01):
                            continue
                    dist = math.hypot(float(proj[0]) - ref_xy[0], float(proj[1]) - ref_xy[1])
                    if dist <= eff_max_offset and dist < best_dist:
                        best_dist = dist
                        best = proj
                if best is not None:
                    self._staging_target_xyz = best
                    return best
        # Fail closed on a live raised platform when cam2 returned a valid frame showing NO block on the pad top
        # (never reuse a stale _staging_target_xyz from an earlier flip attempt!).
        if raised and got_valid_frame and not self.dry_run_motions:
            self._staging_target_xyz = None
            return None
        if self._staging_target_xyz is not None and self.workspace.contains(self._staging_target_xyz):
            return self._staging_target_xyz
        pad_rx, pad_ry = self.staging_pad_release_xy(tcp)
        center = np.array([pad_rx, pad_ry, pad_z + self.h_c_m], dtype=np.float64)
        return center if self.workspace.contains(center) else None

    def prepare_post_flip_inspection(
        self,
        stop_event: threading.Event,
        expected_color: str | None = None,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Position cam2 over the flipped block at the exact inspection hover distance (`pad_top_z + inspect_height_m`,
        ~26 cm camera-to-block), re-survey on the platform top plane `z = pad_top_z` (covering >= 10 cm tumble toward
        the base), and re-centre over the detected block before `hold_and_inspect()` and staging re-pick."""
        # Always clear any prior flip attempt's staging target before starting a fresh post-flip survey!
        self._staging_target_xyz = None
        if not self._has_raised_platform() or self.cell is None:
            return {"moved": False, "target_xyz": None, "reason": "no raised staging platform"}
        self._check_not_stopped(stop_event)
        if should_stop is not None and bool(should_stop()):
            raise RuntimeError("stopped by operator")
        st = self.cell.state()
        tcp = st.get("tcp_pose")
        if not tcp or len(tcp) < 7:
            return {"moved": False, "target_xyz": None, "reason": "missing tcp_pose"}
        quat = [float(v) for v in tcp[3:7]]

        # 1. Move to post-flip hover over pad centre at pad_top_z + inspect_height_m (~26-28 cm cam-to-block)
        pad_hover = self.staging_hover_xyz(tcp)
        self._safe_move_l(
            pad_hover,
            quat,
            stop_event,
            check_walls=False,
            label="post-flip staging hover",
            should_stop=should_stop,
        )

        # 2. Re-survey the platform top plane z = pad_top_z (restricted strictly to platform footprint!)
        hit = self._acquire_staging_target(stop_event, expected_color=expected_color)
        if hit is None:
            return {"moved": True, "target_xyz": None, "hover_xyz": pad_hover, "reason": "no block detected on platform top"}

        # 3. Re-centre cam2 directly over the tumbled block on the platform top plane (if shifted > 8 mm)
        self._staging_target_xyz = hit
        st2 = self.cell.state()
        tcp2 = st2.get("tcp_pose") or tcp
        refined_hover = self.hover_xyz(hit, tcp2)
        if math.hypot(refined_hover[0] - pad_hover[0], refined_hover[1] - pad_hover[1]) > 0.008:
            self._safe_move_l(
                refined_hover,
                [float(v) for v in tcp2[3:7]],
                stop_event,
                check_walls=False,
                label="post-flip re-centre hover",
                should_stop=should_stop,
            )
            return {
                "moved": True,
                "target_xyz": [float(v) for v in hit],
                "hover_xyz": refined_hover,
                "reason": "re-centred over tumbled block on platform top",
            }
        return {
            "moved": True,
            "target_xyz": [float(v) for v in hit],
            "hover_xyz": pad_hover,
            "reason": "block detected on platform top",
        }

    def pick_from_staging_and_place(
        self,
        decision: RouteDecision,
        stop_event: threading.Event,
        prompt: str = "",
        expected_color: str | None = None,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> StageResult:
        """Grasp a flipped block from the staging pad and route it to kit_above / reject_above (or retry flip)."""
        return self.run_stage2(
            prompt or f"pick flipped block from staging pad -> {decision.value}",
            decision,
            stop_event,
            expected_color=expected_color,
            from_staging=True,
            should_stop=should_stop,
        )

    def run_stage2(
        self,
        prompt: str,
        decision: RouteDecision,
        stop_event: threading.Event,
        expected_color: str | None = None,
        from_staging: bool = False,
        should_stop: Callable[[], bool] | None = None,
    ) -> StageResult:
        """Pre-open via width map, guarded descent, grasp, lift above rim before transit, place/flip."""
        t0 = time.monotonic()

        def _stopped() -> bool:
            return (
                self._estop_latched.is_set()
                or self._soft_stopped.is_set()
                or stop_event.is_set()
                or (should_stop is not None and bool(should_stop()))
            )

        if self._estop_latched.is_set():
            return StageResult(ok=False, reason="E-STOP latched; reset required", error_kind="estopped")
        if _stopped():
            return StageResult(ok=False, reason="stopped by operator", error_kind="stopped")
        calib_err = self._require_live_calibration()
        if calib_err:
            return StageResult(ok=False, reason=calib_err, error_kind="uncalibrated", elapsed_s=time.monotonic() - t0)
        if decision == RouteDecision.FLIP or from_staging:
            plat_err = self._require_staging_platform_calibration()
            if plat_err:
                return StageResult(ok=False, reason=plat_err, error_kind="uncalibrated", elapsed_s=time.monotonic() - t0)
        if decision == RouteDecision.KIT:
            dest_pose = self.kit_pose
        elif decision == RouteDecision.FLIP:
            dest_pose = self.staging_pose
        else:
            dest_pose = self.reject_pose
        try:
            from forgis.cell import load_pose

            # Fail closed BEFORE any motion if required named pose (including staging_above for FLIP!) is missing,
            # or if staging_above is still saved too low for a raised flip platform!
            if not self.dry_run_motions:
                try:
                    dest_pose_deg = load_pose(dest_pose)
                except KeyError as exc:
                    return StageResult(
                        ok=False,
                        reason=f"refused stage 2 ({decision.value}): {exc.args[0] if exc.args else exc}",
                        error_kind="missing_pose",
                        elapsed_s=time.monotonic() - t0,
                    )
                if decision == RouteDecision.FLIP and self._has_raised_platform() and len(dest_pose_deg) >= 6:
                    from forgis import fk

                    q_st = np.radians(np.asarray(dest_pose_deg[:6], dtype=np.float64))
                    st_z = float(fk.fk(q_st)[2, 3])
                    min_st_z = self.staging_pad_z_m() + FINGERTIP_BELOW_TCP_M + MIN_RAISED_PAD_STAGING_TIPS_CLEARANCE_M
                    if st_z < min_st_z - 1e-6:
                        return StageResult(
                            ok=False,
                            reason=(
                                f"refused stage 2 (flip) over raised platform (H={self.staging_pad_height_m:.3f} m, "
                                f"pad_top_z={self.staging_pad_z_m():.3f} m): {dest_pose} TCP z={st_z:.3f} m < minimum "
                                f"safe {min_st_z:.3f} m; re-save {dest_pose} at TCP z ~0.40 m via "
                                f"scripts/touch_off.py pose {dest_pose}"
                            ),
                            error_kind="unsafe_pose",
                            elapsed_s=time.monotonic() - t0,
                        )

            if from_staging:
                hit = self._acquire_staging_target(stop_event, expected_color=expected_color)
                if hit is None:
                    self.lift_straight_up(0.25)
                    return StageResult(
                        ok=False,
                        reason="no valid target under staging_above inside workspace for staging re-pick",
                        error_kind="no_target",
                        elapsed_s=time.monotonic() - t0,
                    )
            else:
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

            if _stopped():
                return StageResult(ok=False, reason="stopped before grasp", error_kind="stopped",
                                   elapsed_s=time.monotonic() - t0)
            self._check_not_stopped(stop_event)
            st = self.cell.state()
            if not self.dry_run_motions and st.get("mode") != "ready":
                err_kind = "protective_stop" if "protective" in str(st.get("mode", "")).lower() else "not_ready"
                return StageResult(ok=False, reason=f"arm not ready ({st.get('mode')})", error_kind=err_kind,
                                   elapsed_s=time.monotonic() - t0)
            if not self.dry_run_motions:
                w3_err = self.check_wrist3_cable_guard(st)
                if w3_err:
                    return StageResult(
                        ok=False, reason=w3_err, error_kind="wrist3_cable_wrap", elapsed_s=time.monotonic() - t0
                    )
            quat = list(st["tcp_pose"][3:])
            cur_w3_s2 = (
                float(st["position"][5])
                if isinstance(st.get("position"), (list, tuple, np.ndarray)) and len(st["position"]) >= 6
                else None
            )

            target_color = expected_color or (self._target_candidate.color if self._target_candidate is not None else None)
            grasp_w_mm = self.grasp_width_mm_for_color(target_color)
            preopen_mm = self.preopen_actual_mm(target_color)

            pick_check_walls = not from_staging
            grasp_z = (
                self.safe_staging_grasp_z_m(float(hit[0]), float(hit[1]), width_mm=grasp_w_mm)
                if from_staging
                else self.safe_grasp_z_m(float(hit[0]), float(hit[1]), width_mm=grasp_w_mm)
            )
            transit_z = self._effective_transit_z_m()
            above = [float(hit[0]), float(hit[1]), max(grasp_z + self.approach_height_m, transit_z)]
            grasp = [float(hit[0]), float(hit[1]), grasp_z]
            lift = [float(hit[0]), float(hit[1]), transit_z]

            if from_staging:
                grasp_quat = quat
            else:
                # Choose optimal wrist_3 grasp yaw maximizing bin-wall clearance at full pre-open width (keeps tilt <= 10 deg
                # and keeps wrist_3 nearest to home within ±180 deg to avoid cable wind-up).
                block_angle = self._target_candidate.angle_deg if self._target_candidate is not None else None
                grasp_quat, _, _ = self.select_grasp_quat(
                    float(hit[0]),
                    float(hit[1]),
                    grasp_z,
                    quat,
                    opening_mm=preopen_mm,
                    block_angle_deg=block_angle,
                    current_wrist3_rad=cur_w3_s2,
                )

            # Pre-open to flat block width + preopen_margin_mm via calibrated width map (§6)
            self._command_gripper_mm(preopen_mm, stop_event=stop_event)
            if _stopped():
                return StageResult(ok=False, reason="stopped before approach", error_kind="stopped",
                                   elapsed_s=time.monotonic() - t0)
            self._safe_move_l(
                above,
                grasp_quat,
                stop_event,
                check_walls=pick_check_walls,
                opening_mm=preopen_mm,
                label="approach",
                should_stop=should_stop,
            )
            if _stopped():
                return StageResult(ok=False, reason="stopped before descent", error_kind="stopped",
                                   elapsed_s=time.monotonic() - t0)
            self._guarded_descend(
                grasp,
                grasp_quat,
                stop_event,
                opening_mm=preopen_mm,
                check_walls=pick_check_walls,
                should_stop=should_stop,
            )

            if _stopped():
                return StageResult(ok=False, reason="stopped before close", error_kind="stopped",
                                   elapsed_s=time.monotonic() - t0)
            self._check_not_stopped(stop_event)
            if self.dry_run_motions:
                self._planned_motions.append(f"dry-run: gripper_move(close, force={self.gripper_force_n})")
                held_width = self.gripper_calib.reading_m_for_actual_mm(grasp_w_mm)
            else:
                # cell-api 0.4.0: gripper_close() takes no args; gripper_move(width, force) gives force-limited close
                self.cell.gripper_move(self.gripper_calib.empty_close_m, self.gripper_force_n)
                gs = self.cell.gripper_state()
                held_width = gs.get("width") if isinstance(gs, dict) else None

            # Always lift clear above bin rim before moving sideways (§6)
            if _stopped():
                return StageResult(ok=False, reason="stopped before lift", error_kind="stopped",
                                   min_gripper_width_m=held_width, elapsed_s=time.monotonic() - t0)
            self._safe_move_l(
                lift,
                grasp_quat,
                stop_event,
                check_walls=pick_check_walls,
                opening_mm=preopen_mm,
                monotonic_z_dir="up",
                label="post-grasp lift",
                should_stop=should_stop,
            )

            self._move_pose(dest_pose, stop_event=stop_event)
            if _stopped():
                return StageResult(ok=False, reason="stopped before release", error_kind="stopped",
                                   min_gripper_width_m=held_width, elapsed_s=time.monotonic() - t0)

            if decision == RouteDecision.FLIP:
                # Any prior staging target is invalidated as soon as a new flip executes.
                self._staging_target_xyz = None
                self._check_not_stopped(stop_event)
                st_stage = self.cell.state()
                if not self.dry_run_motions and st_stage.get("mode") != "ready":
                    err_kind = "protective_stop" if "protective" in str(st_stage.get("mode", "")).lower() else "not_ready"
                    return StageResult(
                        ok=False,
                        reason=f"arm not ready before flip ({st_stage.get('mode')})",
                        error_kind=err_kind,
                        min_gripper_width_m=held_width,
                        elapsed_s=time.monotonic() - t0,
                    )
                staging_tcp = list(st_stage["tcp_pose"])
                q_stage = st_stage.get("position")
                flip_wps = self.plan_tilt_release_flip(
                    staging_tcp,
                    q_start=q_stage if isinstance(q_stage, (list, tuple, np.ndarray)) else None,
                    require_fk=(not self.dry_run_motions),
                )
                after_width: float | None = None
                for wp in flip_wps:
                    if _stopped():
                        return StageResult(
                            ok=False,
                            reason=f"stopped before flip step {wp.name}",
                            error_kind="stopped",
                            min_gripper_width_m=held_width,
                            last_gripper_width_m=after_width,
                            elapsed_s=time.monotonic() - t0,
                        )
                    mono_dir = (
                        "down"
                        if wp.name == "release_tilted"
                        else ("up" if wp.name == "retreat_tilted" else None)
                    )
                    self._safe_move_l(
                        list(wp.xyz),
                        list(wp.quat),
                        stop_event,
                        check_walls=False,
                        check_platform=False,
                        monotonic_z_dir=mono_dir,
                        label=f"flip:{wp.name}",
                        should_stop=should_stop,
                    )
                    if wp.gripper_action == "open":
                        if _stopped():
                            return StageResult(
                                ok=False,
                                reason="stopped before flip release open",
                                error_kind="stopped",
                                min_gripper_width_m=held_width,
                                elapsed_s=time.monotonic() - t0,
                            )
                        self._check_not_stopped(stop_event)
                        if self.dry_run_motions:
                            self._planned_motions.append("dry-run: gripper_open() (flip release)")
                            after_width = self.gripper_calib.open_width_m
                        else:
                            self.cell.gripper_open()
                            gs_after = self.cell.gripper_state()
                            after_width = gs_after.get("width") if isinstance(gs_after, dict) else None
                reopened = after_width is not None and after_width >= 0.08
                return StageResult(
                    ok=reopened,
                    reason=(
                        f"flipped on {dest_pose} (tilt {self.flip_tilt_deg:g} deg)"
                        if reopened
                        else f"gripper did not reopen on flip ({after_width})"
                    ),
                    min_gripper_width_m=held_width,
                    last_gripper_width_m=after_width,
                    steps=5 + len(flip_wps),
                    elapsed_s=time.monotonic() - t0,
                )

            dest_tcp: list[float] | None = None
            dest_quat: list[float] | None = None
            lift_back_z: float | None = None
            descended_for_release = False
            if decision in (RouteDecision.KIT, RouteDecision.REJECT):
                self._check_not_stopped(stop_event)
                st_dest = self.cell.state()
                if not self.dry_run_motions and st_dest.get("mode") != "ready":
                    err_kind = "protective_stop" if "protective" in str(st_dest.get("mode", "")).lower() else "not_ready"
                    return StageResult(
                        ok=False,
                        reason=f"arm not ready before release ({st_dest.get('mode')})",
                        error_kind=err_kind,
                        min_gripper_width_m=held_width,
                        elapsed_s=time.monotonic() - t0,
                    )
                dest_tcp = list(st_dest["tcp_pose"])
                dest_quat = dest_tcp[3:7]
                release_z = self.safe_release_z_m(dest_tcp[0], dest_tcp[1], decision)
                lift_back_z = max(float(dest_tcp[2]), transit_z)
                if release_z < float(dest_tcp[2]):
                    self._safe_move_l(
                        [float(dest_tcp[0]), float(dest_tcp[1]), release_z],
                        dest_quat,
                        stop_event,
                        check_walls=False,
                        monotonic_z_dir="down",
                        label="release descent",
                        should_stop=should_stop,
                    )
                    descended_for_release = True
                if _stopped():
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

            if (
                dest_tcp is not None
                and dest_quat is not None
                and lift_back_z is not None
                and (descended_for_release or float(dest_tcp[2]) < lift_back_z)
            ):
                if _stopped():
                    return StageResult(
                        ok=False,
                        reason="stopped before post-release lift",
                        error_kind="stopped",
                        min_gripper_width_m=held_width,
                        last_gripper_width_m=after_width,
                        elapsed_s=time.monotonic() - t0,
                    )
                self._safe_move_l(
                    [float(dest_tcp[0]), float(dest_tcp[1]), lift_back_z],
                    dest_quat,
                    stop_event,
                    check_walls=False,
                    monotonic_z_dir="up",
                    label="post-release lift",
                    should_stop=should_stop,
                )

            return StageResult(
                ok=reopened,
                reason=f"placed in {dest_pose}" if reopened else f"gripper did not reopen ({after_width})",
                min_gripper_width_m=held_width,
                last_gripper_width_m=after_width,
                steps=8 if descended_for_release else 6,
                elapsed_s=time.monotonic() - t0,
            )
        except Exception as exc:
            if not self._soft_stopped.is_set() and not stop_event.is_set():
                self.emergency_stop()
            return StageResult(ok=False, reason=f"fallback stage 2 failed: {exc}", elapsed_s=time.monotonic() - t0)
        finally:
            # Always clear targets after Stage 2 so neither next cycle nor flip retry can reuse a stale target!
            self._target_xyz = None
            self._staging_target_xyz = None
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
