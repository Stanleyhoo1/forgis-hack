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

# Flat-lying terminal block widths (mm, measured on real RS PRO 878-7496 & Wieland WTN 4 blocks).
FLAT_GRASP_WIDTH_RS_PRO_MM = 46.5   # RS PRO 878-7496 (blue, black; 5.1 mm flat thickness)
FLAT_GRASP_WIDTH_WTN4_MM = 40.9     # Wieland WTN 4 (beige, grey, gray; 6.1 mm flat thickness)
DEFAULT_FLAT_GRASP_WIDTH_MM = FLAT_GRASP_WIDTH_RS_PRO_MM  # safe default for unknown / None
MAX_CALIBRATED_RULER_GAP_MM = 67.0  # widest calibrated ruler gap in config/gripper.json (0.090 m command)

# 2F-140 flat-block kinematic-arc grasp parameters (calibrated via config/gripper.json delta_w_m).
DEFAULT_MID_BLOCK_CONTACT_Z_M = 0.0025        # +2.5 mm above bin floor (mid-height of 5.1 mm RS PRO & 6.1 mm WTN 4)
CLOSE_STOP_BELOW_BLOCK_MM = 7.0               # force-limited partial close stops 7 mm narrower than w_block
MIN_CLOSE_STOP_ACTUAL_MM = 20.0               # lower bound on partial-close stop width (mm)
MIN_CLOSE_STOP_FLOOR_CLEARANCE_M = 0.001      # hard invariant: tips at close-stop stay >= +1.0 mm over floor on miss
MIN_PREOPEN_DESCENT_FLOOR_CLEARANCE_M = 0.005 # hard invariant: open tips at preopen stay >= +5.0 mm over floor on descent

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
    "beige": FLAT_GRASP_WIDTH_WTN4_MM,
    "grey": FLAT_GRASP_WIDTH_WTN4_MM,
    "gray": FLAT_GRASP_WIDTH_WTN4_MM,
}


def flat_grasp_width_mm(color: str | None = None) -> float:
    """Expected flat-lying block grasp width (mm): RS PRO (blue/black) 46.5, WTN 4 (beige/grey/gray) 40.9, unknown 46.5."""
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
    elif ckey in ("beige", "grey", "gray"):
        flat_lo_m, flat_hi_m = wtn_lo_m, wtn_hi_m
    else:
        # Unknown colour: accept either WTN 4 (~63 mm) or RS PRO (~69 mm).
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
    box_corners_px: tuple[tuple[float, float], ...] = ()  # 4 ordered minAreaRect corners in full-image (u, v)


DEFAULT_MAX_BLOCK_AREA_PX_1024X768: float = 12000.0
MAX_BLOB_ASPECT: float = 2.2           # reject elongated bin-wall shadows (real blocks are <= 1.3:1)
MIN_BLOB_SOLIDITY_SOLID: float = 0.78  # blue/black RS PRO (real 0.80..0.89); rejects L-shaped merged pairs
MIN_BLOB_SOLIDITY_BEIGE: float = 0.45  # beige WTN 4 open/glared face (real 0.53..0.81)
BLACK_SHADOW_MAX_P20_V: float = 52.0   # real black blocks have dark core p20(V) <= 39; soft floor shadows > 52
MAX_SINGLE_BLOCK_LONG_M: float = 0.075  # 60 mm RS PRO (real max 66.2 mm); rejects merged multi-block clusters
MAX_SINGLE_BLOCK_SHORT_M: float = 0.058  # 46.5 mm RS PRO (real max 54.7 mm)
KIT_RELEASE_XY_OFFSETS_M: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.015, 0.0),
    (-0.015, 0.0),
    (0.0, 0.015),
    (0.0, -0.015),
    (0.012, 0.012),
    (-0.012, -0.012),
    (0.012, -0.012),
    (-0.012, 0.012),
)


def detect_blocks(
    bgr: np.ndarray,
    roi: tuple[float, float, float, float] = (0.16, 0.08, 0.84, 0.60),
    min_area_frac: float = 0.0012,
    max_area_frac: float = 0.09,
    calib: FisheyeCalibration | None = None,
    empty_bin_bgr: np.ndarray | None = None,
    bg_diff_thresh: float = 22.0,
    max_area_px: float | None = None,
) -> list[BlockDetection]:
    """Detect blue / black / beige terminal block blobs inside a normalized image ROI (x0, y0, x1, y1).

    Default ROI excludes the bottom 40% of cam2 (y <= 0.60) where the dark Robotiq 2F-140 fingers sit while
    avoiding clipping centred hover blocks. Rejects bin-wall shadows (aspect > 2.2, left/right/top ROI-edge
    blobs, soft low-contrast bluish-grey floor shadows with p20(V) > 52), uses a tight 3x3 CLOSE after 5x5 OPEN
    for blue/black so adjacent blocks < 6 mm apart never bridge (retaining 5x5 CLOSE-before-OPEN for thin-walled
    beige WTN 4), and enforces contour solidity so merged multi-block clusters are rejected. Stores exact
    full-image `cv2.boxPoints` corners on each `BlockDetection` for 3D base-frame axis deprojection.
    """
    if bgr is None or bgr.size == 0:
        return []
    h, w = bgr.shape[:2]
    x0, y0 = max(0, int(roi[0] * w)), max(0, int(roi[1] * h))
    x1, y1 = min(w, int(roi[2] * w)), min(h, int(roi[3] * h))
    if x1 <= x0 or y1 <= y0:
        return []

    crop = bgr[y0:y1, x0:x1]
    crop_h, crop_w = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ch, cs, cv_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    glare = (cv_ > 250) & (cs < 25)

    fg_mask = np.ones((crop_h, crop_w), dtype=bool)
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
    kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    detections: list[BlockDetection] = []

    for color, m in masks.items():
        bin_mask = m.astype(np.uint8) * 255
        if color == "beige":
            # CLOSE before OPEN so thin open-face WTN 4 walls bridge before speckle removal.
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel5)
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel5)
        else:
            # OPEN then tight 3x3 CLOSE so adjacent solid blue/black blocks < 6 mm apart never bridge.
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel5)
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel3)
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_sol = MIN_BLOB_SOLIDITY_BEIGE if color == "beige" else MIN_BLOB_SOLIDITY_SOLID
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if not (min_area <= area <= max_area):
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            # Reject wall shadows / external structures touching the left, right, or top ROI border.
            if bx <= 1 or by <= 1 or bx + bw >= crop_w - 1:
                continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (rw, rh), angle = rect
            short_px, long_px = sorted((float(rw), float(rh)))
            if short_px < 1e-3 or (long_px / max(1.0, short_px)) > MAX_BLOB_ASPECT:
                continue
            hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
            solidity = area / hull_area if hull_area > 0.0 else 0.0
            if solidity < min_sol:
                continue
            if color == "black":
                # Soft bluish-grey / grey floor shadows lack a genuinely dark plastic core (p20(V) > 52).
                cnt_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
                cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
                v_vals = cv_[cnt_mask > 0]
                if v_vals.size > 0 and float(np.percentile(v_vals, 20)) > BLACK_SHADOW_MAX_P20_V:
                    continue
            u, v = float(cx + x0), float(cy + y0)
            if calib is not None and not calib.within_valid_radius(u, v, w, h):
                continue
            raw_corners = cv2.boxPoints(rect)
            corners_full = tuple((float(pt[0] + x0), float(pt[1] + y0)) for pt in raw_corners)
            detections.append(
                BlockDetection(
                    color=color,
                    u=u,
                    v=v,
                    area_px=area,
                    angle_deg=float(angle if rw >= rh else angle + 90.0),
                    bbox=(bx + x0, by + y0, bw, bh),
                    box_corners_px=corners_full,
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
            box_corners_px=d.box_corners_px,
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
        release_tips_above_table_m: float = 0.085,
        reject_release_tips_above_table_m: float = 0.145,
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
        self._target_xyz: np.ndarray | None = None
        self._target_candidate: BlockDetection | None = None
        self._target_short_yaw_rad: float | None = None
        self._kit_drop_count: int = 0
        self._reject_drop_count: int = 0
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
        self._target_candidate = None
        self._target_short_yaw_rad = None

    def reset_drop_counts(self) -> None:
        self._kit_drop_count = 0
        self._reject_drop_count = 0

    def _check_not_stopped(self, stop_event: threading.Event | None = None) -> None:
        if self._estop_latched.is_set():
            raise RuntimeError("E-STOP latched; reset before moving")
        if self._soft_stopped.is_set() or (stop_event is not None and stop_event.is_set()):
            raise RuntimeError("stopped by operator")

    def _effective_transit_z_m(self) -> float:
        """TCP z for sideways moves: the fingertips (32 mm under the TCP) 0.25 m over the table and 0.12 m over the
        source bin's rim (forgis.tool.transit_tcp_z_m), never under safe_transit_z_m / 0.25 (or 0.35 m when floor.json
        is corrupt)."""
        sb = self.floor.source_bin
        min_floor_z = CORRUPT_FLOOR_FALLBACK_Z_M if self.floor.source.startswith("corrupt:") else 0.25
        return _tool.transit_tcp_z_m(self.floor.table_z_m, sb.wall_top_z_m if sb is not None else None,
                                     at_least_m=max(self.safe_transit_z_m, min_floor_z))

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

    def close_stop_actual_mm(self, color: str | None = None, *, width_mm: float | None = None) -> float:
        """Force-limited partial-close stop width (actual mm): max(w_block - 7.0, 20.0) (never wider than w_block)."""
        w_blk = self.grasp_width_mm_for_color(color) if width_mm is None else float(width_mm)
        stop_mm = max(w_blk - CLOSE_STOP_BELOW_BLOCK_MM, MIN_CLOSE_STOP_ACTUAL_MM)
        return min(w_blk, stop_mm)

    def close_stop_command_m(self, color: str | None = None, *, width_mm: float | None = None) -> float:
        """Calibrated `gripper_move` command width (m) for partial close; falls back to `empty_close_m` if uncalibrated."""
        if not self.gripper_calib.has_width_map:
            return float(self.gripper_calib.empty_close_m)
        return self.gripper_calib.command_m_for_actual_mm(self.close_stop_actual_mm(color, width_mm=width_mm))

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

    def _stop_predicate(self, stop_event: threading.Event | None = None) -> Callable[[], bool]:
        return lambda: (
            self._estop_latched.is_set()
            or self._soft_stopped.is_set()
            or (stop_event is not None and stop_event.is_set())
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

    def _block_axes_base_xy(
        self,
        det: BlockDetection,
        img_w: int,
        img_h: int,
        tcp_pose: Sequence[float],
    ) -> tuple[float, float, float, bool] | None:
        """Deproject all 4 `det.box_corners_px` onto the block-top plane in UR12e base XY.

        Returns `(short_axis_yaw_rad, long_m, short_m, footprint_ok)` where `short_axis_yaw_rad` is the exact
        base-XY azimuth perpendicular to the block's longer 3D side (closing axis across the 46.5 mm RS PRO
        width, zero camera-roll / OpenCV angle ambiguity), and `footprint_ok` rejects merged multi-block blobs
        (`long_m > 75 mm` or `short_m > 58 mm`). Returns `None` if `det.box_corners_px` has != 4 projectable corners.
        """
        if len(det.box_corners_px) != 4:
            return None
        z_off = 0.0061 if det.color in ("beige", "grey", "gray") else 0.0051
        pts: list[np.ndarray] = []
        for cu, cv_ in det.box_corners_px:
            pt = self.calib.pixel_to_plane_base(
                float(cu), float(cv_), img_w, img_h, tcp_pose, floor=self.floor, z_offset_m=z_off
            )
            if pt is None:
                return None
            pts.append(pt)
        # cv2.boxPoints corners walk the perimeter (p0->p1->p2->p3): average opposite parallel edges.
        e0 = 0.5 * ((pts[1][:2] - pts[0][:2]) + (pts[2][:2] - pts[3][:2]))
        e1 = 0.5 * ((pts[2][:2] - pts[1][:2]) + (pts[3][:2] - pts[0][:2]))
        len0 = float(np.linalg.norm(e0))
        len1 = float(np.linalg.norm(e1))
        if len0 < 1e-4 or len1 < 1e-4:
            return None
        if len0 >= len1:
            long_vec, long_m, short_m = e0, len0, len1
        else:
            long_vec, long_m, short_m = e1, len1, len0
        # Short-axis closing vector (-long_y, +long_x) is strictly perpendicular to the long side in base XY.
        short_yaw_rad = math.atan2(float(long_vec[0]), float(-long_vec[1]))
        footprint_ok = (long_m <= MAX_SINGLE_BLOCK_LONG_M) and (short_m <= MAX_SINGLE_BLOCK_SHORT_M)
        return short_yaw_rad, long_m, short_m, footprint_ok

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
        block_short_yaw_rad: float | None = None,
        current_wrist3_rad: float | None = None,
        home_wrist3_deg: float | None = None,
    ) -> tuple[list[float], bool, str]:
        """Choose a pure level straight-down (`tilt = 0 deg`) grasp quaternion with safe wall clearance & wrist_3.

        Fail-closed tilt guard: refuses immediately if input `base_quat` is tilted > `MAX_WALL_TILT_DEG` (10 deg).
        When `base_quat` is within <= 10 deg, ALL candidate grasp quaternions are constructed from pure level
        straight-down orientation `R_level(yaw)` (`tool_z = (0, 0, -1)`, `tilt = 0 deg`), never inheriting residual
        tilt from `source_above` or a learned Stage-1 hover pose.

        When `block_short_yaw_rad` (from 3D 4-corner base-XY deprojection) is supplied:
          - For RS PRO (`blue`, `black`, or unknown; 60 x 46.5 mm): restricts closing axis (`tool_x`) STRICTLY to
            `{short_yaw, short_yaw + pi}` (falling back only to `+-8 deg` wall-relief snap if needed, STILL across
            the 46.5 mm short axis). NEVER falls back to a block-agnostic yaw — fails closed if no block-aligned
            yaw clears the bin walls and `|wrist_3 - home_wrist3| <= 180 deg` cable limit.
          - For square WTN 4 (`beige`, `grey`, `gray`; 44 x 40.9 mm): evaluates all 4 block-aligned cardinal axes
            `{short_yaw, short_yaw + pi, short_yaw + pi/2, short_yaw - pi/2}` (still strictly block-aligned).
        """
        q_base_arr = np.asarray([float(v) for v in base_quat], dtype=float)
        q_norm = float(np.linalg.norm(q_base_arr))
        if q_norm > 1e-12:
            q_base_arr = q_base_arr / q_norm
        R_base = quat_xyzw_to_rotmat(*[float(v) for v in q_base_arr])

        base_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(R_base[2, 2])))))
        if base_tilt_deg > self.MAX_WALL_TILT_DEG:
            return (
                [float(v) for v in q_base_arr],
                False,
                f"tool tilted {base_tilt_deg:.1f} deg from straight down (max {self.MAX_WALL_TILT_DEG:g} deg)",
            )

        def _wrap_pi(rad: float) -> float:
            return (rad + math.pi) % (2.0 * math.pi) - math.pi

        def _level_rot_from_yaw(yaw_rad: float) -> np.ndarray:
            cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
            return np.array([[cy, sy, 0.0], [sy, -cy, 0.0], [0.0, 0.0, -1.0]], dtype=float)

        base_yaw = math.atan2(float(R_base[1, 0]), float(R_base[0, 0]))
        use_home = current_wrist3_rad is not None and math.isfinite(float(current_wrist3_rad))
        home_deg = (_load_home_wrist3_deg() if home_wrist3_deg is None else float(home_wrist3_deg)) if use_home else 0.0
        cur_w3_deg = math.degrees(float(current_wrist3_rad)) if use_home else 0.0
        cur_dist_home = abs(cur_w3_deg - home_deg) if use_home else 0.0

        def _pick_best_from_yaws(
            yaws: Sequence[float],
            *,
            prefer_primary_count: int | None = None,
        ) -> tuple[list[float] | None, str]:
            best_q: list[float] | None = None
            best_margin = -float("inf")
            best_tie = float("inf")
            best_abs_d = float("inf")
            best_primary = 1
            best_rsn = ""
            first_rsn = ""

            for idx, target_yaw in enumerate(yaws):
                # Since tool_z = -base_z, R_level(target_yaw) rotates tool_x by delta_w3 = base_yaw - target_yaw.
                delta_w3 = _wrap_pi(base_yaw - float(target_yaw))
                if use_home:
                    pred_w3_deg = cur_w3_deg + math.degrees(delta_w3)
                    dist_home = abs(pred_w3_deg - home_deg)
                    if dist_home > MAX_WRIST3_GRASP_FROM_HOME_DEG + 1e-6 and dist_home >= cur_dist_home - 1e-6:
                        if not first_rsn:
                            first_rsn = (
                                f"wrist_3 {pred_w3_deg:+.1f} deg exceeds ±{MAX_WRIST3_GRASP_FROM_HOME_DEG:g} deg "
                                f"from home ({home_deg:+.1f} deg)"
                            )
                        continue
                    tie_metric = dist_home
                else:
                    tie_metric = abs(delta_w3)

                R_c = _level_rot_from_yaw(float(target_yaw))
                q_c = _R_to_quat_xyzw(R_c)
                if float(np.dot(q_c, q_base_arr)) < 0.0:
                    q_c = -q_c
                q_list = [float(v) for v in q_c]
                ok, margin, reason = self._wall_clearance_margin_m(
                    x, y, z, opening_mm=opening_mm, quat=q_list, color=color
                )
                if not first_rsn:
                    first_rsn = reason
                if not ok:
                    continue
                abs_d = abs(delta_w3)
                is_prim = 0 if (prefer_primary_count is not None and idx < prefer_primary_count) else 1
                if (
                    best_q is None
                    or margin > best_margin + 1e-3
                    or (
                        abs(margin - best_margin) <= 1e-3
                        and (
                            (is_prim, tie_metric, abs_d) < (best_primary, best_tie - 1e-3, best_abs_d)
                            or (
                                is_prim == best_primary
                                and abs(tie_metric - best_tie) <= 1e-3
                                and abs_d < best_abs_d
                            )
                        )
                    )
                ):
                    best_q = q_list
                    best_margin = margin
                    best_tie = tie_metric
                    best_abs_d = abs_d
                    best_primary = is_prim
                    best_rsn = reason
            return best_q, (best_rsn if best_q is not None else first_rsn)

        if block_short_yaw_rad is not None and math.isfinite(float(block_short_yaw_rad)):
            syaw = _wrap_pi(float(block_short_yaw_rad))
            is_square = (color or "").strip().lower() in ("beige", "grey", "gray")
            if is_square:
                square_yaws = [
                    syaw,
                    _wrap_pi(syaw + math.pi),
                    _wrap_pi(syaw + math.pi / 2.0),
                    _wrap_pi(syaw - math.pi / 2.0),
                ]
                q_sq, rsn_sq = _pick_best_from_yaws(square_yaws, prefer_primary_count=2)
                if q_sq is not None:
                    return q_sq, True, rsn_sq
                return [float(v) for v in q_base_arr], False, f"block-aligned grasp refused: {rsn_sq}"
            # RS PRO (60 x 46.5 mm): exact short-axis closing ONLY (with progressive <= 9 deg wall-relief snap fallback).
            primary_yaws = [syaw, _wrap_pi(syaw + math.pi)]
            q_prim, rsn_prim = _pick_best_from_yaws(primary_yaws)
            if q_prim is not None:
                return q_prim, True, rsn_prim
            rsn_rel = ""
            for snap_deg in (3.0, 6.0, 9.0):
                snap_rad = math.radians(snap_deg)
                relief_yaws = [
                    _wrap_pi(syaw + snap_rad),
                    _wrap_pi(syaw - snap_rad),
                    _wrap_pi(syaw + math.pi + snap_rad),
                    _wrap_pi(syaw + math.pi - snap_rad),
                ]
                q_rel, rsn_rel = _pick_best_from_yaws(relief_yaws)
                if q_rel is not None:
                    return q_rel, True, rsn_rel
            return [float(v) for v in q_base_arr], False, f"block-aligned short-axis grasp refused: {rsn_prim or rsn_rel}"

        # Legacy callers without 3D block_short_yaw_rad: level straight-down bin-long-axis + cardinal yaws.
        legacy_yaws: list[float] = [
            base_yaw,
            _wrap_pi(base_yaw - math.pi / 2.0),
            _wrap_pi(base_yaw + math.pi / 2.0),
        ]
        sb = self.floor.source_bin
        if sb is not None:
            if (sb.y_max - sb.y_min) >= (sb.x_max - sb.x_min):
                legacy_yaws.extend([math.pi / 2.0, -math.pi / 2.0])
            else:
                legacy_yaws.extend([0.0, math.pi])
        if block_angle_deg is not None and math.isfinite(float(block_angle_deg)):
            ang = math.radians(float(block_angle_deg))
            legacy_yaws.extend([_wrap_pi(base_yaw - (ang + math.pi / 2.0)), _wrap_pi(base_yaw - (ang - math.pi / 2.0))])

        q_leg, rsn_leg = _pick_best_from_yaws(legacy_yaws)
        if q_leg is not None:
            return q_leg, True, rsn_leg
        return [float(v) for v in q_base_arr], False, rsn_leg

    def safe_grasp_z_m(
        self,
        x: float = 0.0,
        y: float = 0.0,
        width_mm: float | None = None,
        *,
        color: str | None = None,
    ) -> float:
        """Calibrated flat-block grasp TCP z compensating for 2F-140 kinematic-arc tip rise Δ(w).

        When `gripper_calib.has_width_map` is True:
          - Targets actual pink fingertips at `w_block` to +2.5 mm above `floor_z` (mid-height of 5.1 mm RS PRO and
            6.1 mm Wieland WTN 4 flat blocks):
                tcp_z = floor_z + 0.0025 - delta_m(w_block) + FINGERTIP_BELOW_TCP_M
          - Enforces hard physical floor invariants via calibrated `delta_m`:
                tips at `w_close_stop = max(w_block - 7.0, 20.0)` >= floor_z + 1.0 mm (even on a miss)
                tips at `w_preopen` >= floor_z + max(5.0 mm, min_floor_clearance_m) (clears block top on descent)

        When `gripper_calib` has no `width_map` (legacy/uncalibrated), retains the conservative closed-tip guard
        `floor_z + min_floor_clearance_m + FINGERTIP_BELOW_TCP_M`.
        """
        w_mm = self.grasp_width_mm_for_color(color) if width_mm is None else float(width_mm)
        floor_z = self.floor.z_at(x, y)
        delta_w = self.gripper_calib.delta_m(w_mm)
        if self.gripper_calib.has_width_map:
            w_stop = self.close_stop_actual_mm(width_mm=w_mm)
            w_pre = w_mm + self.preopen_margin_mm
            max_cal = self.gripper_calib.max_calibrated_actual_mm
            if max_cal is not None:
                w_pre = min(w_pre, max_cal)
            delta_stop = self.gripper_calib.delta_m(w_stop)
            delta_pre = self.gripper_calib.delta_m(w_pre)
            tcp_mid_block = floor_z + DEFAULT_MID_BLOCK_CONTACT_Z_M - delta_w + FINGERTIP_BELOW_TCP_M
            min_safe_stop = floor_z + MIN_CLOSE_STOP_FLOOR_CLEARANCE_M - delta_stop + FINGERTIP_BELOW_TCP_M
            min_safe_pre = (
                floor_z
                + max(MIN_PREOPEN_DESCENT_FLOOR_CLEARANCE_M, self.min_floor_clearance_m)
                - delta_pre
                + FINGERTIP_BELOW_TCP_M
            )
            return max(self.workspace.z_min, tcp_mid_block, min_safe_stop, min_safe_pre)
        # Legacy / uncalibrated fallback: closed fingertips stay >= min_floor_clearance_m over the floor.
        tcp_from_formula = floor_z + self.h_c_m - delta_w + FINGERTIP_BELOW_TCP_M
        min_safe_closed = floor_z + self.min_floor_clearance_m + FINGERTIP_BELOW_TCP_M
        return max(self.workspace.z_min, tcp_from_formula, min_safe_closed)

    def safe_release_z_m(
        self,
        x: float = 0.0,
        y: float = 0.0,
        decision: RouteDecision = RouteDecision.KIT,
        release_tips_above_table_m: float | None = None,
        *,
        drop_index: int | None = None,
    ) -> float:
        """Safe straight-down release TCP z strictly above the kit tray (63 mm rim) or reject bin (120 mm rim).

        Places the closed pink fingertips (FINGERTIP_BELOW_TCP_M = 32 mm under the TCP) at:
          - KIT: `release_tips_above_table_m` (default 85 mm = +22 mm above Small Box 8 rim & any <= 60 mm standing
            block) + 6 mm per previously dropped kit block (`_kit_drop_count`),
          - REJECT: `reject_release_tips_above_table_m` (default 145 mm = +25 mm above the 120 mm blue reject box
            rim) + 4 mm per previously dropped reject block (`_reject_drop_count`),
        while keeping closed fingertips >= floor_under_m(x, y) + min_floor_clearance_m and TCP >= workspace.z_min.
        """
        if release_tips_above_table_m is not None:
            tips_above = float(release_tips_above_table_m)
        elif decision == RouteDecision.KIT:
            idx = self._kit_drop_count if drop_index is None else max(0, int(drop_index))
            tips_above = self.release_tips_above_table_m + 0.006 * idx
        else:
            idx = self._reject_drop_count if drop_index is None else max(0, int(drop_index))
            tips_above = self.reject_release_tips_above_table_m + 0.004 * idx
        tcp_from_table = _tool.tcp_z_for_tips(float(self.floor.table_z_m) + tips_above)
        min_safe_closed = _tool.tcp_z_for_tips(self.floor_under_m(x, y) + self.min_floor_clearance_m)
        return max(self.workspace.z_min, tcp_from_table, min_safe_closed)

    def _kit_release_xy_offset_m(self, drop_index: int | None = None) -> tuple[float, float]:
        """Safe gentle XY spread (<= 15 mm from kit_above centre) so successive kit drops avoid piling on one spot."""
        idx = self._kit_drop_count if drop_index is None else max(0, int(drop_index))
        return KIT_RELEASE_XY_OFFSETS_M[idx % len(KIT_RELEASE_XY_OFFSETS_M)]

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
        transit_z = self._effective_transit_z_m()
        # Always lift cleanly above bin rims via move_l_with_ik_fallback + FK fence BEFORE safe_go_home so UR's
        # deprecated move_l safety-limit check can never strand tips under the rim or E-STOP mid-transition!
        if self.cell is not None:
            self.lift_straight_up(transit_z, stop_event=stop_event, raise_on_error=True)
            self._check_not_stopped(stop_event)
        # Wrap cell in _StopGuardedCell AND pass should_stop= to forgis.cell.go_home so E-STOP / Soft Stop is checked
        # before capabilities(), state(), AND move_j() — never lost between RPCs!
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
                safe_z_m=transit_z,
                lift=False,
                verbose=False,
                should_stop=stop_pred,
            )
        except TypeError:
            res = safe_go_home(
                guarded, pose=pose_name, speed=self.move_j_speed, safe_z_m=transit_z, verbose=False
            )
        return f"moved to {pose_name} ({[round(v, 1) for v in res.get('final_deg') or []]} deg)"

    def go_home(self, stop_event: threading.Event | None = None) -> str:
        return self._move_pose("home", stop_event=stop_event)

    def lift_straight_up(
        self,
        min_z_m: float = 0.25,
        *,
        stop_event: threading.Event | None = None,
        raise_on_error: bool = False,
    ) -> str:
        """Emergency/recovery/transit vertical lift only (never moves sideways), using IK fallback + FK fence."""
        from forgis.cell import MoveRefused

        if (
            self._estop_latched.is_set()
            or self._soft_stopped.is_set()
            or (stop_event is not None and stop_event.is_set())
        ):
            if raise_on_error:
                self._check_not_stopped(stop_event)
            return "skipped lift: stopped / E-STOP latched"
        if self.dry_run_motions or self.cell is None:
            self._planned_motions.append(f"dry-run: lift straight up to z >= {min_z_m:.3f} m")
            return f"dry-run: lifted to {min_z_m:.3f} m"
        st = self.cell.state()
        if (
            self._estop_latched.is_set()
            or self._soft_stopped.is_set()
            or (stop_event is not None and stop_event.is_set())
        ):
            if raise_on_error:
                self._check_not_stopped(stop_event)
            return "skipped lift: stopped / E-STOP latched"
        if st.get("mode") != "ready":
            if raise_on_error:
                raise MoveRefused(f"arm mode is {st.get('mode')!r}, not 'ready'")
            return f"skipped lift: arm mode is {st.get('mode')}"
        tcp = list(st["tcp_pose"])
        target_z = max(float(min_z_m), self._effective_transit_z_m())
        if tcp[2] >= target_z - 0.002:
            return f"already at safe z={tcp[2]:.3f} m"
        pose = [tcp[0], tcp[1], target_z, tcp[3], tcp[4], tcp[5], tcp[6]]
        lift_tip_rise = 0.0
        lift_tip_floor = max(0.005, self.min_floor_clearance_m)
        if self.gripper_calib.has_width_map:
            try:
                gs = self.cell.gripper_state()
                w_m = gs.get("width") if isinstance(gs, dict) else None
                if w_m is not None and math.isfinite(float(w_m)):
                    actual_mm = self.gripper_calib.actual_mm_for_reading_m(float(w_m))
                    if actual_mm > 2.0:
                        lift_tip_rise = min(0.013, max(0.0, self.gripper_calib.delta_m(actual_mm)))
                        if lift_tip_rise > 0.0:
                            lift_tip_floor = MIN_CLOSE_STOP_FLOOR_CLEARANCE_M
            except Exception:
                pass
        res = move_l_with_ik_fallback(
            self.cell,
            pose,
            speed=0.05,
            acceleration=0.5,
            floor=self._fk_floor_arg(),
            should_stop=self._stop_predicate(stop_event),
            monotonic_z_dir="up",
            ik_speed=self.move_j_speed,
            dry_run=False,
            min_fingertip_floor_m=lift_tip_floor,
            workspace_x_m=(self.workspace.x_min, self.workspace.x_max),
            gripper_tip_rise_m=lift_tip_rise,
        )
        msgs = res.get("messages") or []
        return str(msgs[-1]) if msgs else f"lifted via {res.get('method', 'move_l')}"

    def floor_under_m(self, x: float, y: float) -> float:
        """The surface under (x, y) the fingertips must never go below: the bin floor plane inside the source bin's
        measured inner floor, the table outside it; with no source_bin measured, the lower of the two (the bin floor
        plane is only known near the board it was measured on)."""
        sb = self.floor.source_bin
        if sb is not None and self.floor.has_plane_abc:
            return self.floor.z_at(x, y) if sb.contains(x, y) else float(self.floor.table_z_m)
        return min(float(self.floor.table_z_m), self.floor.z_at(x, y))

    def hover_xyz(
        self,
        hit: Sequence[float],
        tcp_pose: Sequence[float],
        opening_mm: float | None = None,
        *,
        color: str | None = None,
    ) -> list[float]:
        """Stage 1's hover TCP over a block's floor point `hit`, tool orientation as in tcp_pose: cam2 (54 mm off the
        TCP) centred over it, inspect_height_m above it. inspect_height_m puts the fingertips ~11 cm over the block,
        UNDER a ~12 cm rim, so near a wall (the TCP is shifted away from the camera's side) the gripper would clip
        it: there the hover rises until the tips clear the rim by RIM_TIPS_CLEARANCE_M (cam2 then ~0.33 m from the
        block, still inside its calibrated 20-39 cm), instead of being refused (which stalled stage 1 on the same
        block)."""
        base_R_tcp = quat_xyzw_to_rotmat(*[float(v) for v in tcp_pose[3:7]])
        cam_xy_in_tcp = np.array([self.calib.tcp_T_camera[0, 3], self.calib.tcp_T_camera[1, 3], 0.0])
        tcp_shift = base_R_tcp @ cam_xy_in_tcp
        hover_z = max(self.workspace.z_min, float(hit[2]) + self.inspect_height_m)
        xyz = [float(hit[0] - tcp_shift[0]), float(hit[1] - tcp_shift[1]), hover_z]
        if not self.workspace.contains(xyz):
            xyz = [float(hit[0]), float(hit[1]), hover_z]
        sb = self.floor.source_bin
        if sb is not None and not self.check_bin_wall_clearance(
            xyz[0], xyz[1], xyz[2], opening_mm=opening_mm, quat=tcp_pose[3:7], color=color
        )[0]:
            tilt_drop = FINGERTIP_BELOW_TCP_M * float(base_R_tcp[2, 2])     # tips = TCP + this in z
            xyz[2] = max(xyz[2], sb.wall_top_z_m + _tool.RIM_TIPS_CLEARANCE_M - tilt_drop + 0.001)
        return xyz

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
        gripper_tip_rise_m: float | None = None,
        min_fingertip_floor_m: float | None = None,
    ) -> None:
        self._check_not_stopped(stop_event)
        if not self.workspace.contains(xyz):
            raise ValueError(f"target {[round(float(v), 4) for v in xyz]} outside safe workspace {self.workspace}")
        if gripper_tip_rise_m is not None:
            tip_rise_m = min(0.013, max(0.0, float(gripper_tip_rise_m)))
        elif opening_mm is not None and self.gripper_calib.has_width_map:
            tip_rise_m = min(0.013, max(0.0, self.gripper_calib.delta_m(float(opening_mm))))
        else:
            tip_rise_m = 0.0
        R_tgt = quat_xyzw_to_rotmat(*[float(v) for v in quat])
        cos_tilt = max(0.0, -float(R_tgt[2, 2]))
        tips_z = float(xyz[2]) + FINGERTIP_BELOW_TCP_M * float(R_tgt[2, 2]) + tip_rise_m * cos_tilt
        floor_here = self.floor_under_m(float(xyz[0]), float(xyz[1]))
        if tips_z < floor_here:
            raise ValueError(
                f"target TCP z {float(xyz[2]):.4f} m puts the fingertips (32 mm under it, rise {tip_rise_m * 1000:.1f} mm) "
                f"at {tips_z:.4f} m, under the floor ({floor_here:.4f} m)"
            )
        if check_walls:
            wall_ok, wall_reason = self.check_bin_wall_clearance(
                float(xyz[0]), float(xyz[1]), float(xyz[2]),
                opening_mm=opening_mm, quat=quat, color=color,
            )
            if not wall_ok:
                raise ValueError(f"bin wall clearance refused: {wall_reason}")
        spd = self.move_l_speed if speed is None else float(speed)
        pose = [float(xyz[0]), float(xyz[1]), float(xyz[2]), float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]
        if self.dry_run_motions:
            suffix = f" ({label})" if label else ""
            self._planned_motions.append(f"dry-run: move_l xyz={[round(v, 4) for v in pose[:3]]} speed={spd}{suffix}")
            return
        # cell-api 0.4.0 signature: move_l(pose, speed=0.0, acceleration=0.0) — no lock held across blocking move!
        # Falls back to FK-verified segmented seeded-IK move_j ONLY on UR pose/safety-limit refusal.
        self._check_not_stopped(stop_event)
        eff_tip_floor = (
            float(min_fingertip_floor_m)
            if min_fingertip_floor_m is not None
            else max(0.005, self.min_floor_clearance_m)
        )
        move_l_with_ik_fallback(
            self.cell,
            pose,
            speed=spd,
            acceleration=self.move_l_accel,
            floor=self._fk_floor_arg(),
            should_stop=self._stop_predicate(stop_event),
            monotonic_z_dir=monotonic_z_dir,
            ik_speed=self.move_j_speed,
            dry_run=False,
            min_fingertip_floor_m=eff_tip_floor,
            workspace_x_m=(self.workspace.x_min, self.workspace.x_max),
            gripper_tip_rise_m=tip_rise_m,
        )

    def _guarded_descend(
        self,
        grasp_xyz: list[float],
        quat: list[float],
        stop_event: threading.Event,
        *,
        opening_mm: float | None = None,
        color: str | None = None,
    ) -> tuple[bool, str]:
        """PLAN.md §6 guarded descent: last ~15 mm at ~10 mm/s, checking |Δfz| > 8 N if wrench is available.

        Returns `(True, "ok")` on clean completion. On wrench contact (`|Δfz| > guarded_fz_n`), immediately backs
        off straight up by +12 mm and returns `(False, reason)` so the caller lifts without closing the gripper.
        """
        pre_z = grasp_xyz[2] + self.guarded_step_m
        self._safe_move_l(
            [grasp_xyz[0], grasp_xyz[1], pre_z],
            quat,
            stop_event,
            speed=self.move_l_speed,
            opening_mm=opening_mm,
            color=color,
            monotonic_z_dir="down",
            label="pre-descent",
        )
        if self.dry_run_motions:
            self._safe_move_l(
                grasp_xyz,
                quat,
                stop_event,
                speed=self.guarded_speed_m_s,
                opening_mm=opening_mm,
                color=color,
                monotonic_z_dir="down",
                label="guarded descent",
            )
            return True, "ok"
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
                opening_mm=opening_mm,
                color=color,
                monotonic_z_dir="down",
                label="guarded descent",
            )
            return True, "ok"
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
                opening_mm=opening_mm,
                color=color,
                monotonic_z_dir="down",
                label=f"guarded step {k}/{steps}",
            )
            with self._cell_lock:
                stk = self.cell.state()
            wk = stk.get("tcp_wrench") or stk.get("wrench")
            if wk is not None and len(wk) >= 3:
                dfz = abs(float(wk[2]) - fz0)
                if dfz > self.guarded_fz_n:
                    # Unexpected force contact: back off +12 mm straight up and abort descent (do NOT close!).
                    self._safe_move_l(
                        [grasp_xyz[0], grasp_xyz[1], z_k + 0.012],
                        quat,
                        stop_event,
                        speed=self.guarded_speed_m_s,
                        opening_mm=opening_mm,
                        color=color,
                        monotonic_z_dir="up",
                        label="guarded contact backoff",
                    )
                    return (
                        False,
                        f"descent contact detected (|dfz|={dfz:.1f} N > {self.guarded_fz_n:g} N) at z={z_k:.4f} m; "
                        "backed off +12 mm without closing gripper",
                    )
        return True, "ok"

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
        self._target_short_yaw_rad = None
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
            in_bin: list[tuple[BlockDetection, np.ndarray, float | None]] = []
            for cand in raw_dets:
                proj = self.calib.pixel_to_plane_base(
                    cand.u, cand.v, w, h, st["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m
                )
                if proj is None or not self.workspace.contains(proj):
                    continue
                axes = self._block_axes_base_xy(cand, w, h, st["tcp_pose"])
                if axes is not None and not axes[3]:
                    continue  # reject merged multi-block cluster (> 75 mm long or > 58 mm short)
                cand_short_yaw = axes[0] if axes is not None else None
                cand_w_mm = self.grasp_width_mm_for_color(cand.color)
                cand_open_mm = self.preopen_actual_mm(cand.color)
                grasp_z_cand = self.safe_grasp_z_m(float(proj[0]), float(proj[1]), width_mm=cand_w_mm)
                _, wall_ok, _ = self.select_grasp_quat(
                    float(proj[0]), float(proj[1]), grasp_z_cand,
                    st["tcp_pose"][3:7],
                    opening_mm=cand_open_mm,
                    color=cand.color,
                    block_angle_deg=cand.angle_deg,
                    block_short_yaw_rad=cand_short_yaw,
                    current_wrist3_rad=cur_w3,
                )
                if not wall_ok:
                    continue
                in_bin.append((cand, proj, cand_short_yaw))

            in_bin_dets = [item[0] for item in in_bin]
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
            # Recover exact projected XYZ and 3D short-axis yaw for chosen candidate
            hit, chosen_short_yaw = next(
                (proj, syaw)
                for cand, proj, syaw in in_bin
                if cand.u == chosen.u and cand.v == chosen.v and cand.color == chosen.color
            )
            self._target_candidate = chosen
            self._target_short_yaw_rad = chosen_short_yaw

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
                best_det_h: BlockDetection | None = None
                best_yaw_h: float | None = None
                best_dist = float("inf")
                for det in same_color:
                    refined = self.calib.pixel_to_plane_base(
                        det.u, det.v, bgr_h.shape[1], bgr_h.shape[0],
                        st_h["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m,
                    )
                    if refined is None or not self.workspace.contains(refined):
                        continue
                    axes_h = self._block_axes_base_xy(det, bgr_h.shape[1], bgr_h.shape[0], st_h["tcp_pose"])
                    if axes_h is not None and not axes_h[3]:
                        continue
                    det_short_yaw = axes_h[0] if axes_h is not None else None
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
                        color=det.color,
                        block_angle_deg=det.angle_deg,
                        block_short_yaw_rad=det_short_yaw,
                        current_wrist3_rad=cur_w3_h,
                    )
                    if not ref_wall_ok:
                        continue
                    dist_xy = math.hypot(float(refined[0]) - float(hit[0]), float(refined[1]) - float(hit[1]))
                    if dist_xy <= self.max_hover_redetect_jump_m and dist_xy < best_dist:
                        best_dist = dist_xy
                        best_refined = refined
                        best_det_h = det
                        best_yaw_h = det_short_yaw
                if best_refined is not None:
                    hit = best_refined
                    if best_det_h is not None:
                        self._target_candidate = best_det_h
                    if best_yaw_h is not None:
                        self._target_short_yaw_rad = best_yaw_h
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
        best_det: BlockDetection | None = None
        best_yaw: float | None = None
        best_dist = float("inf")
        for det in dets_h:
            proj = self.calib.pixel_to_plane_base(
                det.u, det.v, bgr_h.shape[1], bgr_h.shape[0],
                st_h["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m,
            )
            if proj is None or not self.workspace.contains(proj):
                continue
            axes_acq = self._block_axes_base_xy(det, bgr_h.shape[1], bgr_h.shape[0], st_h["tcp_pose"])
            if axes_acq is not None and not axes_acq[3]:
                continue
            det_short_yaw = axes_acq[0] if axes_acq is not None else None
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
                color=det.color,
                block_angle_deg=det.angle_deg,
                block_short_yaw_rad=det_short_yaw,
                current_wrist3_rad=cur_w3_acq,
            )
            if not wall_ok:
                continue
            dist = math.hypot(float(proj[0]) - ref_xy[0], float(proj[1]) - ref_xy[1])
            if dist <= max_offset_m and dist < best_dist:
                best_dist = dist
                best = proj
                best_det = det
                best_yaw = det_short_yaw
        if best is not None:
            self._target_candidate = best_det
            self._target_short_yaw_rad = best_yaw
        return best

    def run_stage2(
        self,
        prompt: str,
        decision: RouteDecision,
        stop_event: threading.Event,
        expected_color: str | None = None,
    ) -> StageResult:
        """Pre-open via width map, guarded descent, step-by-step grasp verification, lift above rim, place/flip."""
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
        transit_z = self._effective_transit_z_m()
        try:
            from forgis.cell import load_pose

            if not self.dry_run_motions:
                load_pose(dest_pose)
            self._check_not_stopped(stop_event)

            # Defense-in-depth (HIGH #7): verify arm ready, wrist_3 guard, and hover tilt <= 10 deg BEFORE acquiring
            # or descending so a tilted learned Stage-1 end pose fails closed cleanly with straight-up lift!
            st: dict[str, Any] = self.cell.state() if self.cell is not None else {}
            if not self.dry_run_motions and st.get("mode") != "ready":
                err_kind = "protective_stop" if "protective" in str(st.get("mode", "")).lower() else "not_ready"
                return StageResult(
                    ok=False,
                    reason=f"arm not ready ({st.get('mode')})",
                    error_kind=err_kind,
                    elapsed_s=time.monotonic() - t0,
                )
            if not self.dry_run_motions:
                w3_err = self.check_wrist3_cable_guard(st)
                if w3_err:
                    return StageResult(
                        ok=False, reason=w3_err, error_kind="wrist3_cable_wrap", elapsed_s=time.monotonic() - t0
                    )
            tcp_now = st.get("tcp_pose")
            if isinstance(tcp_now, (list, tuple, np.ndarray)) and len(tcp_now) >= 7:
                R_now = quat_xyzw_to_rotmat(*[float(v) for v in tcp_now[3:7]])
                cur_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(R_now[2, 2])))))
                if cur_tilt_deg > self.MAX_WALL_TILT_DEG:
                    if not self.dry_run_motions:
                        self.lift_straight_up(transit_z, stop_event=stop_event)
                    return StageResult(
                        ok=False,
                        reason=(
                            f"refused stage 2: hover pose tilted {cur_tilt_deg:.1f} deg from straight down "
                            f"(max {self.MAX_WALL_TILT_DEG:g} deg)"
                        ),
                        error_kind="tilted_hover",
                        elapsed_s=time.monotonic() - t0,
                    )

            hit = self._target_xyz
            acquired_fresh = False
            if hit is None:
                # Learned Stage 1 + Scripted Stage 2: acquire a fresh target directly beneath hover (never reuse stale!)
                hit = self._acquire_hover_target(stop_event, expected_color=expected_color)
                acquired_fresh = True
                if hit is None:
                    self.lift_straight_up(0.25, stop_event=stop_event)
                    return StageResult(
                        ok=False,
                        reason="no fresh target under hover inside source_bin for scripted stage 2",
                        error_kind="no_target",
                        elapsed_s=time.monotonic() - t0,
                    )
                st = self.cell.state() if self.cell is not None else st

            self._check_not_stopped(stop_event)
            quat = list(st["tcp_pose"][3:])
            cur_w3_s2 = (
                float(st["position"][5])
                if isinstance(st.get("position"), (list, tuple, np.ndarray)) and len(st["position"]) >= 6
                else None
            )

            target_color = expected_color or (self._target_candidate.color if self._target_candidate is not None else None)
            grasp_w_mm = self.grasp_width_mm_for_color(target_color)
            preopen_mm = self.preopen_actual_mm(target_color)
            target_short_yaw = self._target_short_yaw_rad

            # Fresh pre-descent close-up re-detection when hovering with cam2 over the target (refines XY + 3D yaw).
            cam2_cell = self.cam_cells.get("cam2", self.cell)
            if (
                not acquired_fresh
                and not self.dry_run_motions
                and cam2_cell is not None
                and callable(getattr(cam2_cell, "image", None))
            ):
                try:
                    bgr_pre, _, st_pre = self.capture_settled_cam2(stop_event, retries=1)
                except Exception:
                    bgr_pre, st_pre = None, {}
                if bgr_pre is not None and isinstance(st_pre.get("tcp_pose"), (list, tuple, np.ndarray)):
                    dets_pre = detect_blocks(bgr_pre, calib=self.calib)
                    if target_color:
                        dets_pre = [d for d in dets_pre if d.color == target_color]
                    best_pre_hit: np.ndarray | None = None
                    best_pre_yaw: float | None = None
                    best_pre_det: BlockDetection | None = None
                    best_pre_dist = float("inf")
                    pre_w3 = (
                        float(st_pre["position"][5])
                        if isinstance(st_pre.get("position"), (list, tuple, np.ndarray)) and len(st_pre["position"]) >= 6
                        else cur_w3_s2
                    )
                    for det_p in dets_pre:
                        proj_p = self.calib.pixel_to_plane_base(
                            det_p.u, det_p.v, bgr_pre.shape[1], bgr_pre.shape[0],
                            st_pre["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m,
                        )
                        if proj_p is None or not self.workspace.contains(proj_p):
                            continue
                        axes_p = self._block_axes_base_xy(det_p, bgr_pre.shape[1], bgr_pre.shape[0], st_pre["tcp_pose"])
                        if axes_p is not None and not axes_p[3]:
                            continue
                        syaw_p = axes_p[0] if axes_p is not None else None
                        gz_p = self.safe_grasp_z_m(float(proj_p[0]), float(proj_p[1]), width_mm=grasp_w_mm)
                        _, ok_p, _ = self.select_grasp_quat(
                            float(proj_p[0]), float(proj_p[1]), gz_p,
                            st_pre["tcp_pose"][3:7],
                            opening_mm=preopen_mm,
                            color=det_p.color,
                            block_angle_deg=det_p.angle_deg,
                            block_short_yaw_rad=syaw_p,
                            current_wrist3_rad=pre_w3,
                        )
                        if not ok_p:
                            continue
                        d_xy = math.hypot(float(proj_p[0]) - float(hit[0]), float(proj_p[1]) - float(hit[1]))
                        if d_xy <= self.max_hover_redetect_jump_m and d_xy < best_pre_dist:
                            best_pre_dist = d_xy
                            best_pre_hit = proj_p
                            best_pre_yaw = syaw_p
                            best_pre_det = det_p
                    if best_pre_hit is not None:
                        hit = best_pre_hit
                        if best_pre_det is not None:
                            self._target_candidate = best_pre_det
                        if best_pre_yaw is not None:
                            target_short_yaw = best_pre_yaw
                            self._target_short_yaw_rad = best_pre_yaw

            grasp_z = self.safe_grasp_z_m(float(hit[0]), float(hit[1]), width_mm=grasp_w_mm)
            above = [float(hit[0]), float(hit[1]), max(grasp_z + self.approach_height_m, transit_z)]
            grasp = [float(hit[0]), float(hit[1]), grasp_z]
            lift = [float(hit[0]), float(hit[1]), transit_z]

            # Pure level straight-down grasp orientation (tilt=0 deg), strictly block-aligned when 3D yaw is known.
            block_angle = self._target_candidate.angle_deg if self._target_candidate is not None else None
            grasp_quat, wall_ok, wall_reason = self.select_grasp_quat(
                float(hit[0]),
                float(hit[1]),
                grasp_z,
                quat,
                opening_mm=preopen_mm,
                color=target_color,
                block_angle_deg=block_angle,
                block_short_yaw_rad=target_short_yaw,
                current_wrist3_rad=cur_w3_s2,
            )
            if not wall_ok:
                if not self.dry_run_motions:
                    self.lift_straight_up(transit_z, stop_event=stop_event)
                return StageResult(
                    ok=False,
                    reason=f"grasp orientation refused: {wall_reason}",
                    error_kind="wall_clearance",
                    elapsed_s=time.monotonic() - t0,
                )

            def _fmt_w(w_val: float | None, ok_flag: bool) -> str:
                tag = "ok" if ok_flag else "FAIL"
                return f"{w_val * 1000:.1f}mm({tag})" if w_val is not None else f"None({tag})"

            def _open_for_release_or_abort() -> float | None:
                if self.gripper_calib.has_width_map:
                    self._command_gripper_mm(preopen_mm, stop_event=stop_event)
                    if self.dry_run_motions:
                        return self.gripper_calib.reading_m_for_actual_mm(preopen_mm)
                    gs_o = self.cell.gripper_state()
                    return gs_o.get("width") if isinstance(gs_o, dict) else None
                if self.dry_run_motions:
                    self._planned_motions.append("dry-run: gripper_open()")
                    return self.gripper_calib.open_width_m
                self.cell.gripper_open()
                gs_o = self.cell.gripper_state()
                return gs_o.get("width") if isinstance(gs_o, dict) else None

            # Pre-open to flat block width + preopen_margin_mm via calibrated width map (§6)
            self._command_gripper_mm(preopen_mm, stop_event=stop_event)
            self._safe_move_l(above, grasp_quat, stop_event, opening_mm=preopen_mm, color=target_color, label="approach")
            desc_ok, desc_reason = self._guarded_descend(
                grasp, grasp_quat, stop_event, opening_mm=preopen_mm, color=target_color
            )
            if not desc_ok:
                if not self.dry_run_motions:
                    self.lift_straight_up(transit_z, stop_event=stop_event)
                return StageResult(
                    ok=False,
                    reason=desc_reason,
                    error_kind="descent_contact",
                    elapsed_s=time.monotonic() - t0,
                )

            self._check_not_stopped(stop_event)
            close_stop_mm = self.close_stop_actual_mm(target_color, width_mm=grasp_w_mm)
            close_cmd_m = self.close_stop_command_m(target_color, width_mm=grasp_w_mm)
            if self.dry_run_motions:
                self._planned_motions.append(
                    f"dry-run: gripper_move(close={close_cmd_m:.4f} m <- {close_stop_mm:.1f} mm, force={self.gripper_force_n})"
                )
                w_close: float | None = self.gripper_calib.reading_m_for_actual_mm(grasp_w_mm)
                ok_a, note_a = True, "dry-run ok"
            else:
                # Force-limited partial close to w_block - 7 mm (not empty_close_m!) so tips stay >= +1 mm above
                # bin floor even on a miss while stalling cleanly on a held block.
                self.cell.gripper_move(close_cmd_m, self.gripper_force_n)
                gs_a = self.cell.gripper_state()
                w_close = gs_a.get("width") if isinstance(gs_a, dict) else None
                ok_a, note_a = self.check_grasp_width(w_close, color=target_color)

            ckpt_a = f"close={_fmt_w(w_close, ok_a)}"
            # Step A verification: BEFORE lifting out of bin or transiting!
            if not ok_a:
                _open_for_release_or_abort()
                self.lift_straight_up(transit_z, stop_event=stop_event)
                return StageResult(
                    ok=False,
                    reason=f"missed grasp after close: {ckpt_a} ({note_a})",
                    error_kind="missed_grasp",
                    min_gripper_width_m=w_close,
                    elapsed_s=time.monotonic() - t0,
                )

            # Credit calibrated post-close tip rise so monotonic straight-up lifts clear FK safely.
            lift_tip_rise: float | None = None
            lift_tip_floor: float | None = None
            if self.gripper_calib.has_width_map:
                if w_close is not None and math.isfinite(float(w_close)):
                    actual_held_mm = self.gripper_calib.actual_mm_for_reading_m(float(w_close))
                else:
                    actual_held_mm = close_stop_mm
                lift_tip_rise = min(0.013, max(0.0, self.gripper_calib.delta_m(actual_held_mm)))
                if lift_tip_rise > 0.0:
                    lift_tip_floor = MIN_CLOSE_STOP_FLOOR_CLEARANCE_M

            # Step B: explicit initial +3 cm straight-up test lift & live grasp verification BEFORE full transit!
            test_lift_z = min(transit_z, float(grasp[2]) + 0.030)
            self._safe_move_l(
                [float(grasp[0]), float(grasp[1]), test_lift_z],
                grasp_quat,
                stop_event,
                opening_mm=preopen_mm,
                color=target_color,
                monotonic_z_dir="up",
                label="post-grasp +3cm test lift",
                gripper_tip_rise_m=lift_tip_rise,
                min_fingertip_floor_m=lift_tip_floor,
            )
            if self.dry_run_motions:
                w_lift3: float | None = w_close
                ok_b, note_b = True, "dry-run ok"
            else:
                gs_b = self.cell.gripper_state()
                w_lift3 = gs_b.get("width") if isinstance(gs_b, dict) else None
                ok_b, note_b = self.check_grasp_width(w_lift3, color=target_color)

            ckpt_b = f"lift3cm={_fmt_w(w_lift3, ok_b)}"
            if not ok_b:
                _open_for_release_or_abort()
                self.lift_straight_up(transit_z, stop_event=stop_event)
                return StageResult(
                    ok=False,
                    reason=f"dropped block on +3cm test lift: {ckpt_a}, {ckpt_b} ({note_b})",
                    error_kind="dropped_on_lift",
                    min_gripper_width_m=w_lift3,
                    elapsed_s=time.monotonic() - t0,
                )

            # Finish lifting clear above bin rim before sideways transit (§6)
            if test_lift_z < transit_z - 1e-4:
                self._safe_move_l(
                    lift,
                    grasp_quat,
                    stop_event,
                    opening_mm=preopen_mm,
                    color=target_color,
                    monotonic_z_dir="up",
                    label="post-grasp lift",
                    gripper_tip_rise_m=lift_tip_rise,
                    min_fingertip_floor_m=lift_tip_floor,
                )

            self._move_pose(dest_pose, stop_event=stop_event)
            if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                return StageResult(
                    ok=False,
                    reason="stopped before release",
                    error_kind="stopped",
                    min_gripper_width_m=w_lift3,
                    elapsed_s=time.monotonic() - t0,
                )

            # Step C: verify block is STILL held at destination right BEFORE release descent / opening!
            if self.dry_run_motions:
                w_pre_rel: float | None = w_lift3
                ok_c, note_c = True, "dry-run ok"
            else:
                gs_c = self.cell.gripper_state()
                w_pre_rel = gs_c.get("width") if isinstance(gs_c, dict) else None
                ok_c, note_c = self.check_grasp_width(w_pre_rel, color=target_color)

            ckpt_c = f"pre_release={_fmt_w(w_pre_rel, ok_c)}"
            ckpt_summary = f"{ckpt_a}, {ckpt_b}, {ckpt_c}"
            held_vals = [float(v) for v in (w_close, w_lift3, w_pre_rel) if v is not None]
            held_width = min(held_vals) if held_vals else w_close
            if not ok_c:
                return StageResult(
                    ok=False,
                    reason=f"dropped block in transit to {dest_pose}: {ckpt_summary} ({note_c})",
                    error_kind="dropped_in_transit",
                    min_gripper_width_m=w_pre_rel,
                    elapsed_s=time.monotonic() - t0,
                )

            dest_tcp: list[float] | None = None
            dest_quat: list[float] | None = None
            release_xy: tuple[float, float] | None = None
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
                rx, ry = float(dest_tcp[0]), float(dest_tcp[1])
                release_z = self.safe_release_z_m(rx, ry, decision)
                if decision == RouteDecision.KIT:
                    dx_off, dy_off = self._kit_release_xy_offset_m()
                    cand_x, cand_y = rx + dx_off, ry + dy_off
                    if (abs(dx_off) > 1e-6 or abs(dy_off) > 1e-6) and self.workspace.contains([cand_x, cand_y, release_z]):
                        rx, ry = cand_x, cand_y
                        self._safe_move_l(
                            [rx, ry, float(dest_tcp[2])],
                            dest_quat,
                            stop_event,
                            check_walls=False,
                            label="kit spread offset",
                        )
                release_xy = (rx, ry)
                lift_back_z = max(float(dest_tcp[2]), transit_z)
                if release_z < float(dest_tcp[2]):
                    self._safe_move_l(
                        [rx, ry, release_z],
                        dest_quat,
                        stop_event,
                        check_walls=False,
                        monotonic_z_dir="down",
                        label="release descent",
                    )
                    descended_for_release = True
                if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                    return StageResult(
                        ok=False,
                        reason="stopped before release",
                        error_kind="stopped",
                        min_gripper_width_m=held_width,
                        elapsed_s=time.monotonic() - t0,
                    )

            self._check_not_stopped(stop_event)
            after_width = _open_for_release_or_abort()

            if self.gripper_calib.has_width_map:
                reopen_cut_m = min(0.08, self.gripper_calib.reading_m_for_actual_mm(grasp_w_mm + 4.0))
            else:
                reopen_cut_m = 0.08
            reopened = after_width is not None and after_width >= reopen_cut_m
            if reopened:
                if decision == RouteDecision.KIT:
                    self._kit_drop_count += 1
                elif decision == RouteDecision.REJECT:
                    self._reject_drop_count += 1

            if (
                dest_tcp is not None
                and dest_quat is not None
                and lift_back_z is not None
                and (descended_for_release or float(dest_tcp[2]) < lift_back_z)
            ):
                if stop_event.is_set() or self._estop_latched.is_set() or self._soft_stopped.is_set():
                    return StageResult(
                        ok=False,
                        reason="stopped before post-release lift",
                        error_kind="stopped",
                        min_gripper_width_m=held_width,
                        last_gripper_width_m=after_width,
                        elapsed_s=time.monotonic() - t0,
                    )
                lx, ly = release_xy if release_xy is not None else (float(dest_tcp[0]), float(dest_tcp[1]))
                self._safe_move_l(
                    [lx, ly, lift_back_z],
                    dest_quat,
                    stop_event,
                    check_walls=False,
                    monotonic_z_dir="up",
                    label="post-release lift",
                )

            return StageResult(
                ok=reopened,
                reason=(
                    f"placed in {dest_pose} ({ckpt_summary})"
                    if reopened
                    else f"gripper did not reopen ({after_width}; {ckpt_summary})"
                ),
                min_gripper_width_m=held_width,
                last_gripper_width_m=after_width,
                steps=9 if descended_for_release else 7,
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
            self._target_short_yaw_rad = None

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
