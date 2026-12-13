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
import logging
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
logger = logging.getLogger(__name__)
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

# PLAN.md §5.3 flip modes & Rim Ledge Flip defaults (Stanley's 23:08 cell-verified default flip method)
VALID_FLIP_MODES: tuple[str, ...] = ("rim", "tilt")
DEFAULT_FLIP_MODE = "rim"
VALID_RIM_WALLS: tuple[str, ...] = ("near", "east", "west")
DEFAULT_RIM_WALL = "near"
DEFAULT_RIM_FLIP_X_M = 0.24                   # nominal X along source_bin near wall (clamped >= 6 cm from corners)
RIM_FLIP_NEAR_CANDIDATE_XS_M: tuple[float, ...] = (0.24, 0.20, 0.28)
RIM_FLIP_SIDE_CANDIDATE_YS_M: tuple[float, ...] = (0.590, 0.555, 0.625)
RIM_FLIP_CORNER_MARGIN_M = 0.06               # stay >= 6 cm inside bin corners along the rim
DEFAULT_RIM_INNER_EDGE_OFFSET_M = 0.0015      # inner near-rim edge offset (-y) from floor.json wall_lines['y_min']
DEFAULT_RIM_FLIP_INSET_M = 0.008              # release block COM 8 mm inside the rim inner edge
DEFAULT_RIM_FLIP_CLEARANCE_M = 0.005          # held block underside / fingertips 5 mm above wall_top_z
RIM_FLIP_PRE_DESCEND_OFFSET_M = 0.030         # slow final 3 cm descent above rim release height
RIM_FLIP_APPROACH_SPEED_M_S = 0.06            # approach speed down to release_tcp_z + 3 cm (m/s)
RIM_FLIP_FINAL_SPEED_M_S = 0.01               # final 3 cm descent speed (10 mm/s)
RIM_FLIP_TRANSIT_CLEARANCE_M = 0.12           # minimum transit clearance above wall_top_z (m)
RIM_FLIP_RELEASE_SETTLE_S = 0.5               # settle pause after opening so block tips cleanly over rim into bin
RIM_FLIP_OCCUPANCY_HALF_ALONG_M = 0.05        # +/- 5 cm along wall for landing-zone occupancy check
RIM_FLIP_NEAR_OCCUPANCY_DEPTH_M = 0.08        # 8 cm inward from near-wall inner edge for occupancy check
RIM_FLIP_SIDE_OCCUPANCY_DEPTH_M = 0.12        # 12 cm inward from east/west rim for occupancy check
RIM_FLIP_NEAR_LANDING_INWARD_M = 0.035        # nominal near-wall flipped block landing center inward from y_inner
RIM_FLIP_SIDE_LANDING_INWARD_M = 0.070        # nominal east/west flipped block landing center inward from x_max/x_min
RIM_FLIP_PREFER_RADIUS_M = 0.10               # radius around _last_rim_flip_xy boosted on next survey

# PLAN.md §5.3 staging-pad tilt-release flip defaults & hard bounds (opt-in flip_mode="tilt")
FLIP_TILT_MIN_DEG = 85.0
FLIP_TILT_MAX_DEG = 125.0
DEFAULT_FLIP_TILT_DEG = 105.0  # flat orange staging pad default (85-125 deg supported; 115 deg opt-in for raised pad)
DEFAULT_FLIP_RELEASE_HEIGHT_M = 0.015  # 1.5 cm above staging pad (within 1-2 cm spec)
DEFAULT_REAL_STAGING_ABOVE_XY_M = (0.5389, 0.3398)  # PR #30 config/poses.json staging_above TCP XY
DEFAULT_REAL_STAGING_PAD_XY_M = (0.561, 0.343)      # Measured staging pad centre (m, base frame)
DEFAULT_REJECT_BOX_XY_M = (0.5433, 0.5781)          # Blue reject box / reject_above TCP XY (tilt away from this!)

# Standing-block push-over defaults & hard safety bounds (PR #47 / Stanley 22:17 flat-pad flip + push-over)
DEFAULT_PUSH_OVER_HEIGHT_M = 0.030     # 3.0 cm above pad: topples 40.7 mm WTN 4 & 46.5 mm RS PRO, clears 6 mm flat by 24 mm
MAX_PUSH_OVER_SPEED_M_S = 0.02         # <= 2 cm/s contact-safe linear push speed
STAGING_PAD_PUSH_HALF_M = 0.09         # half-width of actual 16.6 cm orange staging pad (rejects north bounce toward reject box)
PUSH_OVER_REJECT_CLEARANCE_M = 0.18    # hard min XY clearance from reject_box centre for both start & end of push
PUSH_OVER_BACK_M = 0.045               # push start offset behind standing block along -u
PUSH_OVER_FORWARD_M = 0.025            # push end offset past standing block along +u
PUSH_OVER_CLOSE_SETTLE_S = 0.4         # settle time after closing tips before approaching standing block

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
FLAT_GRASP_WIDTH_RS_PRO_MM = 46.5   # RS PRO 878-7496 short axis (blue, black; 5.1 mm flat thickness)
FLAT_GRASP_LONG_RS_PRO_MM = 60.0    # RS PRO 878-7496 long axis (fallback when short axis clips a bin wall)
FLAT_GRASP_WIDTH_WTN4_MM = 40.9     # Wieland WTN 4 short axis (beige, grey, gray; 6.1 mm flat thickness)
FLAT_GRASP_LONG_WTN4_MM = 40.7      # Wieland WTN 4 orthogonal axis (near-square)
DEFAULT_FLAT_GRASP_WIDTH_MM = FLAT_GRASP_WIDTH_RS_PRO_MM  # safe default for unknown / None
MAX_CALIBRATED_RULER_GAP_MM = 67.0  # widest calibrated ruler gap in config/gripper.json (0.090 m command)

# 2F-140 flat-block kinematic-arc grasp parameters (calibrated via config/gripper.json delta_w_m).
# Live bench (2026-12-13 00:36) + Yubo 00:41 approval: close to w_block - 20 mm at 40 N because soft pink foam tips
# absorb a 7 mm squeeze and slip on lift. With tips nominally +2.5 mm over the bin floor at w_block, on a miss the
# soft tips flex by -0.7 mm (RS PRO short 26.5 mm), -1.7 mm (RS PRO long 40.0 mm), or -0.7 mm (WTN 4 20.9 mm) —
# safe at 40 N with soft tips; every miss MUST trigger re-survey on the next cycle.
DEFAULT_MID_BLOCK_CONTACT_Z_M = 0.0025        # +2.5 mm above bin floor (mid-height of 5.1 mm RS PRO & 6.1 mm WTN 4)
CLOSE_STOP_BELOW_BLOCK_MM = 20.0              # squeeze 20 mm inside w_block (RS PRO 26.5 / 40.0 mm, WTN 4 20.9 mm)
MIN_CLOSE_STOP_ACTUAL_MM = 15.0               # lower bound on partial-close stop width (mm)
DEFAULT_CLOSE_FORCE_N = 40.0                  # live-proven 40 N closing force (18 N kept for pre-open/release)
MIN_CLOSE_STOP_FLOOR_CLEARANCE_M = 0.001      # FK straight-up lift clamp for partial-close lifts
MIN_PREOPEN_DESCENT_FLOOR_CLEARANCE_M = 0.005 # hard invariant: open tips at preopen stay >= +5.0 mm over floor on descent
MAX_ALIGN_OFF_DEG = 30.0                      # max yaw offset off short/long axis with widened pre-open (< 45 deg)
GRASP_ALIGN_STEP_DEG = 2.0                    # search resolution for progressive yaw wall-relief relaxation
MIN_ALIGN_CORNER_CLEARANCE_MM = 1.5           # jaws must clear rotated block corners by >= 1.5 mm
STUCK_OPEN_MARGIN_M = 0.005                   # gross stuck-open check after close (> preopen_raw - 5 mm => didn't close)

# Two-phase force-limited close (Yubo 04:05 FINAL spec, #221):
#   Phase 1 at bottom (grasp_z): force-limited close (60 N RS PRO short / 50 N RS PRO long / 50 N WTN 4) clamped at
#     w_block - 20 mm (close_stop_command_m -> -0.7 / -1.7 / -0.7 mm soft-tip flex on miss).
#   Slow initial free-air lift (+2.0 cm @ 0.03 m/s, wall-checked monotonic up): puts 0 mm closed tips >= +13.1..+16.5 mm
#     in free air above the bin floor; any 1-2 cm slip back into the bin is harmless.
#   Phase 2 in free air (at grasp_z + 2.0 cm): full force-limited close to 0 mm (command_m_for_actual_mm(0.0) = 0.0148 m)
#     + ~0.4 s settle; read encoder width: width_held = (reading_m > empty_close_m + 0.008).
#   Finish lifting straight up to transit_z (>= +15 cm so floor-left blocks clear SLOT_CORE) and combine width_held + cam2:
#     - "held"      iff width_held is True  AND cam2 == "held"
#     - At ~0 mm closed tips (n_valid < min_valid_px or w_raw <= max(0.015, empty_close_m + 2mm)), NEVER accept cam2
#       "empty" as proof at transit height: check inner+outer/top closed-tip contact -> occupied/hooked halts fatal
#       cam2_verify_failed (jaws stay closed, 0 opens); clean 0 mm miss lowers back to phase2_z (+2 cm over bin),
#       opens ONLY low over the bin (wide=False), lifts back to transit_z, and returns missed_grasp/dropped_on_lift.
#     - "uncertain" on ANY disagreement, tip contact, cam2 == "uncertain", or unreadable width -> KEEP JAWS CLOSED & halt cam2_verify_failed.
CLOSE_FORCE_SHORT_N = 60.0                    # RS PRO short (46.5 mm) force-limited close
CLOSE_FORCE_LONG_N = 50.0                     # RS PRO long (60.0 mm) force-limited close
CLOSE_FORCE_WTN4_N = 50.0                     # Wieland WTN 4 (beige/grey, 40.9 mm) force-limited close
TWO_PHASE_FREE_AIR_LIFT_M = 0.020             # +2.0 cm slow free-air lift before Phase 2 full close
TWO_PHASE_MIN_FREE_AIR_LIFT_M = 0.015         # hard floor so 0 mm closed tips clear bin floor >= +8 mm at Phase 2
TWO_PHASE_LIFT_SPEED_M_S = 0.03               # slow initial free-air lift speed (m/s)
TWO_PHASE_SETTLE_S = 0.4                      # Phase 2 full-close settle wait (s, interruptible)
TWO_PHASE_HELD_MARGIN_M = 0.008               # width_held iff reading_m > empty_close_m + 0.008 (~23.9 mm on real cell)

# Gripper-masked wrist-cam2 held-block verifier constants (#150 calibrated on 125+ real 1024x768 cam2 frames).
# Excludes both black 2F-140 inner finger links (>=20 px margin even at 0 mm close), bottom linkage (y>=675),
# floor-left blocks after >= +15 cm lift (y<=380), and reject_above blue box (y<=382).
HELD_SLOT_CORE_ROI: tuple[float, float, float, float] = (0.449, 0.500, 0.547, 0.625)  # 100x96 @ 1024x768
HELD_SLOT_TPL_ROI: tuple[float, float, float, float] = (0.459, 0.500, 0.537, 0.612)   # 80x86 @ 1024x768
HELD_SLOT_SRCH_ROI: tuple[float, float, float, float] = (0.443, 0.466, 0.553, 0.651)  # 112x142 @ 1024x768
HELD_CANONICAL_CORE_WH: tuple[int, int] = (100, 96)
HELD_CANONICAL_TPL_WH: tuple[int, int] = (80, 86)
HELD_CANONICAL_SRCH_WH: tuple[int, int] = (112, 142)
HELD_MIN_VALID_FRAC: float = 0.36             # >= 3456/9600 non-pink px (rejects 0 mm empty closed jaws: 2448..3041)
HELD_MIN_RATIO: float = 0.45                  # cur_frac / ref_frac minimum retention ratio
HELD_MAX_RATIO_COLORED: float = 2.20          # upper cap for blue/beige (no upper cap for black)
HELD_BLACK_MIN_GRAD_NCC: float = 0.38         # linear-exposure-invariant Sobel grad NCC (kills shadowed bin/dark table)
HELD_BLACK_TEMPLATE_OVERRIDE_NCC: float = 0.55  # strong Sobel template match overrides v_p20>52 under 2.5x bright exposure (#221 #7)
HELD_MIN_LIFT_FOR_CAM2_M: float = 0.15        # mandatory >= +15 cm lift before after_lift check so floor block clears slot
HELD_UNCERTAIN_MIN_FRAC: float = 0.30         # unmatched colored slot mass -> "uncertain" (above floor-corner 0.18, below held 0.65)
HELD_UNCERTAIN_MIN_LARGEST_FRAC: float = 0.25
HELD_UNCERTAIN_MIN_G90: float = 12.0
HELD_SINGLE_FRAME_MIN_FRAC: float = 0.45      # single-frame held blue/black threshold (above bin wall <=0.38 & floor <=0.26, below held >=0.65)
HELD_SINGLE_FRAME_MIN_LARGEST_FRAC: float = 0.40
HELD_SINGLE_FRAME_BLACK_MIN_G90: float = 20.0 # R1/(9): reverted 12 -> 20 so shadowed walls/floors never false-halt empty jaws
HELD_SINGLE_FRAME_BEIGE_MIN_FRAC: float = 0.14
HELD_SINGLE_FRAME_BEIGE_MIN_LARGEST_FRAC: float = 0.12
HELD_CLOSED_TIP_CONTACT_COLOR_PX_1024X768: int = 5500  # closed-jaw pink_contact color threshold (above floor blue 3784, below hooked 12391+)
WIDE_OPEN_GRIPPER_RAW_M: float = 0.105        # raw gripper width >= 105 mm -> jaws wide open (138 mm)
OPEN_JAW_SKIP_SLOT_RAW_M: float = 0.115       # H1 (#367): ONLY fully wide-open jaws (>= 115 mm) skip closed-jaw slot occupancy; 85-115 mm keeps slot occupancy (or same-width empty_ref diff)!
EMPTY_REF_WIDTH_TOL_M: float = 0.015          # H1 (#367): max |ref_w - w| (15 mm) to match a cached same-width empty-jaw reference
HOLDING_GEOMETRY_MAX_RAW_M: float = 0.082     # raw gripper width <= 82 mm covers all held block axes (incl. 56.6 mm long axis = 79.9 mm)
OPEN_PINK_TIP_GAP_MIN_NORM: float = 0.19      # normalized horizontal pink tip gap >= 0.19 separates open jaws (0.242..0.246) from holding jaws (0.059..0.130)
HOVER_VERDICT_MAX_CENTER_OFFSET_M: float = 0.015  # max XY offset from inspected hover centre for Learned S1 + Scripted S2 (#221 #5)

# Post-release open-jaw empty check + bounded shake-off recovery (#152 / #154; live 01:45 hooked-black incident).
POST_RELEASE_STUCK_DIFF_THRESH: float = 45.0        # exposure-normalized gray absdiff threshold next to open pink tips
POST_RELEASE_STUCK_PX_1024X768: int = 1500          # changed px next to either tip => hooked (real: 0..4 clean vs 3885 hooked)
POST_RELEASE_TIP_BLUE_MIN_SAT: int = 105            # blue saturation floor in _check_pink_tip_contact (above grey bin floor S=53..56, below hooked blue S=180..225; #221 H)
POST_RELEASE_TIP_BLOB_COLOR_PX_1024X768: int = 1500 # pose-free tip-touching blue/beige blob area threshold
POST_RELEASE_TIP_BLOB_BLACK_PX_1024X768: int = 4500 # H2 (#367): pose-free tip-touching dark black blob area threshold (restored 5000 -> 4500 with per-tip filtered mask + V<=48 + bright-ambient V<=68 tier)
POST_RELEASE_SHAKE_CYCLES: int = 2                  # bounded low-speed gripper close/open shake cycles
POST_RELEASE_SHAKE_TWIST_ROUNDS: int = 2            # bounded relative wrist_3 twist rounds
POST_RELEASE_SHAKE_TWIST_DEG: float = 15.0          # safe relative wrist_3 twist angle (clamped inside cable + joint limits)
POST_RELEASE_SHAKE_CLOSE_MM: float = 30.0           # gentle close width during shake-off cycle (actual mm)
POST_RELEASE_BOX_SHAKE_OPEN_MM: float = 85.0        # max actual opening during KIT/REJECT box shake (<= +-42.5 mm inside 108 mm Small Box 7; M7)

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

FLAT_GRASP_LONG_BY_COLOR_MM: dict[str, float] = {
    "blue": FLAT_GRASP_LONG_RS_PRO_MM,
    "black": FLAT_GRASP_LONG_RS_PRO_MM,
    "beige": FLAT_GRASP_LONG_WTN4_MM,
    "grey": FLAT_GRASP_LONG_WTN4_MM,
    "gray": FLAT_GRASP_LONG_WTN4_MM,
}


def flat_grasp_width_mm(color: str | None = None) -> float:
    """Expected flat-lying block short-axis width (mm): RS PRO (blue/black) 46.5, WTN 4 (beige/grey/gray) 40.9."""
    if not color:
        return DEFAULT_FLAT_GRASP_WIDTH_MM
    return FLAT_GRASP_WIDTH_BY_COLOR_MM.get(str(color).strip().lower(), DEFAULT_FLAT_GRASP_WIDTH_MM)


def flat_grasp_long_mm(color: str | None = None) -> float:
    """Expected flat-lying block long-axis width (mm): RS PRO (blue/black) 60.0, WTN 4 (beige/grey/gray) 40.7."""
    if not color:
        return FLAT_GRASP_LONG_RS_PRO_MM
    return FLAT_GRASP_LONG_BY_COLOR_MM.get(str(color).strip().lower(), FLAT_GRASP_LONG_RS_PRO_MM)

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


BIN_WALL_NAMES: tuple[str, ...] = ("x_min", "x_max", "y_min", "y_max")
MAX_WALL_DRAFT_DEG = 10.0   # scripts/touch_off.py rim accepts --draft-deg 0-10; a steeper slope in floor.json is junk


def parse_wall_slopes(sb: Any) -> tuple[tuple[tuple[float, float], ...] | None, str]:
    """How the source bin's walls slope OUT going up, from floor.json's source_bin (scripts/touch_off.py rim).

    rim saves the inner floor box (x_min..y_max) at FLOOR level: each wall touch (an aluminium block's face bottom
    against the wall, contact_above_floor_mm over the bin floor) was moved IN by slope_in_mm = that height *
    tan(draft_deg) to reach the floor. So, with the same model, a wall's inner face at height h above the floor is
    tan(draft) * h further OUT than the floor box, up to the touch height, where it is the measured wall itself.
    Returns (per wall, in BIN_WALL_NAMES order, (tan_out, cap_m)), "") where tan_out = min(tan(draft_deg), every
    touch's slope_in / contact height) and cap_m = the wall's LOWEST touch contact height: the slope is never taken
    above a measured touch (no extrapolation past what was touched, so never further out than a touch; going higher
    would need the opposite assumption about the draft from the one going lower makes). Returns (None, why) when
    anything is missing or malformed: the caller then keeps the floor-level box (never something looser)."""
    if not isinstance(sb, dict):
        return None, "no source_bin"
    walls = sb.get("walls")
    if not isinstance(walls, dict):
        return None, "source_bin.walls missing (floor-level box)"
    draft = sb.get("draft_deg")
    if isinstance(draft, bool) or not isinstance(draft, (int, float)) or not math.isfinite(float(draft)) \
            or not 0.0 <= float(draft) <= MAX_WALL_DRAFT_DEG:
        return None, f"source_bin.draft_deg missing or not in [0, {MAX_WALL_DRAFT_DEG:g}]: {draft!r}"
    tan_draft = math.tan(math.radians(float(draft)))
    out: list[tuple[float, float]] = []
    for name in BIN_WALL_NAMES:
        w = walls.get(name)
        touches = w.get("touches") if isinstance(w, dict) else None
        if not isinstance(touches, list) or len(touches) < 2:
            return None, f"source_bin.walls.{name}: need 2+ touches"
        tans, heights = [], []
        for i, t in enumerate(touches):
            if not isinstance(t, dict):
                return None, f"source_bin.walls.{name}.touches[{i}] is not an object"
            above, slope = t.get("contact_above_floor_mm"), t.get("slope_in_mm")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))
                   for v in (above, slope)):
                return None, f"source_bin.walls.{name}.touches[{i}]: contact_above_floor_mm / slope_in_mm not numbers"
            above_m, slope_m = float(above) / 1000.0, float(slope) / 1000.0
            if above_m <= 0.0 or slope_m < 0.0:
                return None, (f"source_bin.walls.{name}.touches[{i}]: contact {above_m * 1000:.1f} mm above the floor, "
                              f"slope in {slope_m * 1000:.2f} mm")
            tans.append(slope_m / above_m)
            heights.append(above_m)
        out.append((max(0.0, min([tan_draft] + tans)), min(heights)))
    return tuple(out), ""


def tool_dip_above_tips_m(bottom_m: float, top_m: float, open_half_m: float, sin_tilt: float,
                          cos_tilt: float) -> float:
    """How high over the closed fingertips' end (vertically, base z) the LOWEST point of the tool between bottom_m and
    top_m above them along its axis is, the tool tilted from straight down (sin_tilt, cos_tilt): bottom * cos(tilt)
    minus (half the opening + the reach along the closing direction + across it of everything lower than top_m,
    forgis.tool.reach_below_m) * sin(tilt). A lower bound: a corner a along and c across from the axis dips
    a * |R[2,0]| + c * |R[2,1]| <= (a + c) * sin(tilt) below its height on the axis. Straight down: bottom_m."""
    along, across, _ = _tool.reach_below_m(top_m)
    return bottom_m * cos_tilt - (open_half_m + along + across) * sin_tilt


def wall_check_levels(below_rim_m: float, open_half_m: float, sin_tilt: float,
                      cos_tilt: float) -> tuple[list[float], float, float]:
    """Where the height-aware bin wall check cuts the tool: (levels, last_top_m, extent_m), heights above the closed
    fingertips along the tool axis; below_rim_m is the rim + 5 mm over the tips (vertically).

    The tool is banded at its parts' lowest points (forgis.tool.TOOL_PARTS), each band reaching as far as everything
    lower than the next part's bottom. A band COUNTS when its LOWEST point, the tilt's dip included
    (tool_dip_above_tips_m, the formula the check takes a level's height with), is under the rim + 5 mm: NOT its
    bottom along the axis, since a tilted tool dips a wide part above that height (the 2F-140's outer fingers, 80 mm
    up) under the rim on its low side by its reach * sin(tilt). levels: 0 (the pink fingers, always) and every counted
    band's bottom, ascending. last_top_m: the height the topmost level's reach is taken at (reach_below_m): below_rim_m,
    raised to the topmost counted band's top (for the pink band: as high as it can be under the rim) so that every
    counted part is in it. extent_m: the highest point along the axis that can be under the rim + 5 mm, at least
    below_rim_m (for the tilt's side offset). Straight down (sin 0, cos 1) a band counts exactly when its bottom <
    below_rim_m and the levels and reaches are those of the check before the dip was counted."""
    bottoms = sorted({0.0, *(float(p[0]) for p in _tool.TOOL_PARTS[1:])})
    levels, last_top, extent = [0.0], float(below_rim_m), float(below_rim_m)
    for k, bottom in enumerate(bottoms):
        band_top = bottoms[k + 1] if k + 1 < len(bottoms) else 1.0      # 1.0: the whole tool (gripper_wall_clearance_m)
        if not tool_dip_above_tips_m(bottom, band_top, open_half_m, sin_tilt, cos_tilt) < below_rim_m:
            continue
        along, across, _ = _tool.reach_below_m(band_top)
        # a point h up this band, (open_half + along + across) out at most, is under the rim + 5 mm only while
        # h * cos(tilt) - that * sin(tilt) < below_rim_m
        under_to = min(band_top, (below_rim_m + (open_half_m + along + across) * sin_tilt) / cos_tilt)
        extent = max(extent, under_to)
        if bottom > 0.0:
            levels.append(bottom)
            last_top = max(last_top, band_top)
        else:
            last_top = max(last_top, under_to)
    return levels, last_top, extent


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
    wall_y_min_line: tuple[float, float] | None = None  # wall_lines['y_min'] = (a, s): y(x) = a + s*x
    wall_x_min_line: tuple[float, float] | None = None  # wall_lines['x_min'] = (a, s): x(y) = a + s*y
    wall_x_max_line: tuple[float, float] | None = None  # wall_lines['x_max'] = (a, s): x(y) = a + s*y
    wall_y_max_line: tuple[float, float] | None = None  # wall_lines['y_max'] = (a, s): y(x) = a + s*x
    wall_slopes: tuple[tuple[float, float], ...] | None = None  # parse_wall_slopes: per wall (BIN_WALL_NAMES order)
                                                 # (tan_out, cap_m); None: the floor-level box at every height
    wall_slopes_note: str = ""                   # why wall_slopes is None ("" when it is set)

    def wall_out_m(self, wall: str, height_above_floor_m: float, rim_above_floor_m: float | None = None) -> float:
        """How much further OUT than this floor-level box `wall`'s inner face is at a height above the bin floor:
        tan_out * the height, clamped to [0, the wall's lowest touch height] (and to the rim). 0 without measured
        walls (wall_slopes None) or for a non-finite height."""
        if self.wall_slopes is None:
            return 0.0
        tan_out, cap = self.wall_slopes[BIN_WALL_NAMES.index(wall)]
        if rim_above_floor_m is not None:
            cap = min(cap, float(rim_above_floor_m))
        h = float(height_above_floor_m)
        if not math.isfinite(h) or not math.isfinite(cap):
            return 0.0
        return float(tan_out) * min(max(h, 0.0), max(cap, 0.0))

    def near_wall_inner_edge_y(
        self,
        x: float,
        *,
        inner_edge_offset_m: float = DEFAULT_RIM_INNER_EDGE_OFFSET_M,
    ) -> float:
        """Near-wall (y_min) inner rim edge Y (m) at base X: wall_lines['y_min'](x) - inner_edge_offset_m
        (falls back to y_min - inner_edge_offset_m when wall_lines is absent)."""
        if self.wall_y_min_line is not None:
            a, s = self.wall_y_min_line
            return float(a) + float(s) * float(x) - float(inner_edge_offset_m)
        return float(self.y_min) - float(inner_edge_offset_m)

    def near_wall_angle_rad(self) -> float:
        """Near-wall (y_min) angle in base XY plane: atan(dy/dx) from wall_lines['y_min'] (0.0 if axis-aligned)."""
        if self.wall_y_min_line is not None:
            return math.atan2(float(self.wall_y_min_line[1]), 1.0)
        return 0.0

    def east_wall_inner_edge_x(
        self,
        y: float,
        *,
        inner_edge_offset_m: float = DEFAULT_RIM_INNER_EDGE_OFFSET_M,
    ) -> float:
        """East-wall (x_max) inner rim edge X (m) at base Y: wall_lines['x_max'](y) + inner_edge_offset_m
        (falls back to x_max + inner_edge_offset_m when wall_lines is absent)."""
        if self.wall_x_max_line is not None:
            a, s = self.wall_x_max_line
            return float(a) + float(s) * float(y) + float(inner_edge_offset_m)
        return float(self.x_max) + float(inner_edge_offset_m)

    def west_wall_inner_edge_x(
        self,
        y: float,
        *,
        inner_edge_offset_m: float = DEFAULT_RIM_INNER_EDGE_OFFSET_M,
    ) -> float:
        """West-wall (x_min) inner rim edge X (m) at base Y: wall_lines['x_min'](y) - inner_edge_offset_m
        (falls back to x_min - inner_edge_offset_m when wall_lines is absent)."""
        if self.wall_x_min_line is not None:
            a, s = self.wall_x_min_line
            return float(a) + float(s) * float(y) - float(inner_edge_offset_m)
        return float(self.x_min) - float(inner_edge_offset_m)

    def east_wall_angle_rad(self) -> float:
        """East-wall (x_max) tangent angle in base XY plane along +Y (pi/2 if axis-aligned)."""
        if self.wall_x_max_line is not None:
            return math.atan2(1.0, float(self.wall_x_max_line[1]))
        return math.pi / 2.0

    def west_wall_angle_rad(self) -> float:
        """West-wall (x_min) tangent angle in base XY plane along +Y (pi/2 if axis-aligned)."""
        if self.wall_x_min_line is not None:
            return math.atan2(1.0, float(self.wall_x_min_line[1]))
        return math.pi / 2.0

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
        tip_rise_m: float = 0.0,
        overhang_flip_mode: bool = False,
        overhang_wall_margin_m: float = PLATFORM_OVERHANG_WALL_MARGIN_M,
    ) -> tuple[bool, float, str]:
        """Verify robot link points clear the 3D platform keep-out box (transits) or vertical side walls (overhang flip)."""
        if not self.is_raised:
            return True, float("inf"), "platform not raised"
        top_z = self.top_z_m(table_z_m)
        rise_m = min(0.013, max(0.0, float(tip_rise_m)))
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
            # Credit calibrated 2F-140 kinematic-arc tip rise ONLY to fingertips (ZERO credit to tcp/finger_blocks!).
            if tip_key == "fingertips" and rise_m > 0.0:
                p_chk = (float(p[0]), float(p[1]), float(p[2]) + rise_m)
                req_clr = tip_clearance_m
            else:
                p_chk = p
                req_clr = 0.0045
            clr = self.box_distance_3d_m(p_chk, table_z_m)
            if clr < worst_clr:
                worst_clr = clr
                worst_detail = f"{tip_key} clearance {clr * 1000:+.1f} mm"
            if clr < req_clr - 1e-6:
                return False, clr, (
                    f"{tip_key} intersects raised platform keep-out box "
                    f"(clearance {clr * 1000:+.1f} mm < {req_clr * 1000:.1f} mm)"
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
        tip_rise_m: float = 0.0,
        overhang_flip_mode: bool = False,
        overhang_wall_margin_m: float = PLATFORM_OVERHANG_WALL_MARGIN_M,
    ) -> tuple[bool, float, str]:
        """Rigid TCP-frame platform check (when 6-DOF joints are unavailable, e.g. dry-run / pure Cartesian)."""
        p_tcp = np.asarray([float(xyz[0]), float(xyz[1]), float(xyz[2])], dtype=np.float64)
        tool_z = R[:, 2]
        cos_tilt = max(0.0, -float(tool_z[2]))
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
            tip_rise_m=min(0.013, max(0.0, float(tip_rise_m))) * cos_tilt,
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
            raw_wl = sb.get("wall_lines")
            parsed_wl: dict[str, tuple[float, float]] = {}
            if raw_wl is not None:
                if not isinstance(raw_wl, dict):
                    raise ValueError(f"source_bin.wall_lines must be a JSON object, got {type(raw_wl).__name__}")
                for wk in ("x_min", "x_max", "y_min", "y_max"):
                    if wk in raw_wl and raw_wl[wk] is not None:
                        pair = raw_wl[wk]
                        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                            raise ValueError(f"source_bin.wall_lines.{wk} must be a 2-element list, got {pair!r}")
                        parsed_wl[wk] = (
                            _finite_float(pair[0], f"source_bin.wall_lines.{wk}[0]"),
                            _finite_float(pair[1], f"source_bin.wall_lines.{wk}[1]"),
                        )
            slopes, slopes_note = parse_wall_slopes(sb)
            if slopes is None and sb.get("walls") is not None:
                warnings.warn(f"floor.json source_bin.walls unusable ({slopes_note}): the bin wall check keeps the "
                              "floor-level box at every height", RuntimeWarning, stacklevel=2)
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
                wall_y_min_line=parsed_wl.get("y_min"),
                wall_x_min_line=parsed_wl.get("x_min"),
                wall_x_max_line=parsed_wl.get("x_max"),
                wall_y_max_line=parsed_wl.get("y_max"),
                wall_slopes=slopes,
                wall_slopes_note=slopes_note,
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


@dataclass(frozen=True)
class RimFlipConfig:
    """Configuration for source-bin Rim Ledge Flip (`rim_wall`: 'near' | 'east' | 'west')."""

    rim_wall: str = DEFAULT_RIM_WALL
    wall_inward_m: float = DEFAULT_RIM_FLIP_INSET_M
    rim_clearance_m: float = DEFAULT_RIM_FLIP_CLEARANCE_M
    inner_edge_offset_m: float = DEFAULT_RIM_INNER_EDGE_OFFSET_M
    pre_descend_offset_m: float = RIM_FLIP_PRE_DESCEND_OFFSET_M
    settle_s: float = RIM_FLIP_RELEASE_SETTLE_S

    def __post_init__(self) -> None:
        if self.rim_wall not in VALID_RIM_WALLS:
            raise ValueError(f"rim_wall must be in {VALID_RIM_WALLS}, got {self.rim_wall!r}")
        _finite_float(self.wall_inward_m, "wall_inward_m")
        if _finite_float(self.rim_clearance_m, "rim_clearance_m") < 0.005:
            raise ValueError(f"rim_clearance_m must be >= 0.005 m, got {self.rim_clearance_m!r}")
        _finite_float(self.inner_edge_offset_m, "inner_edge_offset_m")
        if _finite_float(self.pre_descend_offset_m, "pre_descend_offset_m") <= 0.0:
            raise ValueError(f"pre_descend_offset_m must be > 0, got {self.pre_descend_offset_m!r}")
        if _finite_float(self.settle_s, "settle_s") < 0.0:
            raise ValueError(f"settle_s must be >= 0, got {self.settle_s!r}")


@dataclass(frozen=True)
class RimFlipWaypoint:
    """One validated pure-vertical (0 deg tilt) waypoint in a source-bin Rim Ledge Flip."""

    name: str
    xyz: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    speed_m_s: float
    monotonic_z_dir: str | None = None
    gripper_action: str | None = None


@dataclass(frozen=True)
class RimLedgeFlipPlan:
    """Validated pure-vertical (0 deg tilt) Rim Ledge Flip plan over a source_bin rim wall."""

    rim_wall: str
    x_m: float
    y_m: float
    edge_coord_m: float
    y_inner_edge_m: float | None
    theta_wall_rad: float
    wall_top_z_m: float
    transit_z_m: float
    pre_descend_z_m: float
    release_tcp_z_m: float
    quat: tuple[float, float, float, float]
    tilt_deg: float
    w_block_mm: float
    preopen_mm: float
    held_tips_above_rim_m: float
    open_tips_above_rim_m: float
    landing_xy: tuple[float, float]
    landing_patch_occupied: int
    wrist3_deg: float | None
    fk_verified: bool
    min_tip_floor_clearance_m: float
    min_body_floor_clearance_m: float
    min_camera_floor_clearance_m: float
    min_arm_floor_clearance_m: float
    max_cartesian_drift_m: float
    waypoints: tuple[RimFlipWaypoint, ...]
    used_measured_grasp_offset: bool = False


def _decode_jpeg_safe(raw: bytes | None) -> np.ndarray | None:
    """Decode JPEG bytes to BGR image safely (returns None on empty or corrupt bytes instead of raising cv2.error)."""
    if not raw:
        return None
    try:
        arr = np.frombuffer(raw, dtype=np.uint8)
        if arr.size == 0:
            return None
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None
        return bgr
    except Exception:  # noqa: BLE001
        return None


def _pad_colour_masks(bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Use forgis.defect.colour_masks when available on this branch, else aligned HSV masks."""
    try:
        from forgis import defect

        return defect.colour_masks(bgr)
    except Exception:  # noqa: BLE001
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        glare = (v > 248) & (s < 25)
        return {
            "blue": (h >= 92) & (h <= 138) & (s >= 55) & (v >= 35) & ~glare,
            "black": (v <= 68) & (s <= 120) & ~glare,
            "beige": (h >= 8) & (h <= 40) & (s >= 22) & (s <= 140) & (v >= 115) & (v <= 250) & ~glare,
        }


def classify_pad_drop_bgr(
    bgr: np.ndarray | None,
    calib: "FisheyeCalibration",
    tcp_pose: Sequence[float],
    pad_z_m: float,
    pad_xy: Sequence[float],
    *,
    ref_bgr: np.ndarray | None = None,
    pad_half_m: float = STAGING_PAD_PUSH_HALF_M,
    source_bin: BinFootprint | None = None,
) -> tuple[str, tuple[float, float] | None, dict[str, Any]]:
    """Classify a post-drop staging-pad image into ('flat' | 'standing' | 'none', xy_or_None, meta).

    A block lying flat shows its broad face (aspect < 2.2, area >= 500 px); standing on its end it shows a narrow
    sliver (aspect >= 3.0, area <= 1500 px). Only blobs whose projected base-frame XY lies within `pad_half_m`
    (<= 0.09 m) of `pad_xy` (and outside `source_bin`) count, so nearby objects or north bounces toward the blue
    reject box never trigger an unsafe push.
    """
    if bgr is None or bgr.size == 0 or len(tcp_pose) < 7:
        return "none", None, {"reason": "empty_or_invalid_frame"}
    h, w = bgr.shape[:2]
    px, py = float(pad_xy[0]), float(pad_xy[1])
    masks = _pad_colour_masks(bgr)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if ref_bgr is not None and ref_bgr.shape == bgr.shape:
        diff = cv2.absdiff(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)) > 30
        diff = cv2.dilate(diff.astype(np.uint8), k, iterations=2) > 0
        masks = {c: m & diff for c, m in masks.items()}

    best: tuple[str, tuple[float, float], float, float, str] | None = None
    for color_name, m in masks.items():
        mu = cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
        contours, _ = cv2.findContours(mu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if not (60.0 <= area <= 5000.0):
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bx <= 1 or by <= 1 or bx + bw >= w - 1 or by + bh >= h - 1 or by + bh > 0.62 * h:
                continue
            (cx, cy), (rw, rh), _ = cv2.minAreaRect(cnt)
            aspect = max(rw, rh) / max(1.0, min(rw, rh))
            xyz = calib.pixel_to_plane_base(cx, cy, w, h, tcp_pose, plane_z_m=float(pad_z_m) + 0.03)
            if xyz is None:
                continue
            ux, uy = float(xyz[0]), float(xyz[1])
            if max(abs(ux - px), abs(uy - py)) > float(pad_half_m) + 1e-9:
                continue
            if source_bin is not None and source_bin.contains(ux, uy):
                continue
            if aspect < 2.2 and area >= 500.0:
                kind = "flat"
            elif aspect >= 3.0 and area <= 1500.0:
                kind = "standing"
            else:
                continue
            if best is None or area > best[2]:
                best = (kind, (ux, uy), area, aspect, color_name)

    if best is None:
        return "none", None, {}
    return best[0], best[1], {"area_px": best[2], "aspect": round(best[3], 2), "color": best[4]}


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
DEFAULT_MIN_BLOCK_AREA_FRAC: float = 0.00042  # ~330 px @ 1024x768; keeps survey WTN 4 beige (~419 px) & corner black (~810 px)
MAX_BLOB_ASPECT: float = 2.2           # reject elongated bin-wall shadows (real blocks are <= 1.3:1)
MIN_BLOB_SOLIDITY_SOLID: float = 0.75  # blue/black RS PRO (open-face survey >= 0.755); still rejects L-shaped merged pairs (0.743)
MIN_BLOB_SOLIDITY_BEIGE: float = 0.45  # beige WTN 4 open/glared face (real 0.53..0.81)
BLUE_MIN_SAT: int = 130                # primary saturated blue (S_med=181..225); strips glossy wall glare (S<=124)
BLUE_SHADED_MIN_SAT: int = 100         # stage-2 shaded-blue recovery near walls/robot shadow (Yubo #8; > grey wall S=45..65)
BLUE_SHADED_MIN_P75_SAT: float = 130.0  # shaded blue blocks still have >=25% pixels S>=130 (Yubo #8: 44-56%); rejects pure glare
BLUE_SHADED_MAX_PRIM_FRAC: float = 0.78 # Low 2 (#309): reject bright unshaded outside-bin objects (81.5-98% S>=130) while keeping Yubo #8 shaded blue (44-56%)
BLUE_SHADED_MAX_MED_SAT: float = 155.0  # Low 2 (#309): shaded blue bulk S_med=105..125; rejects bright S_med=173..215 leaks
BLACK_SHADOW_MAX_P20_V: float = 52.0   # real black blocks have dark core p20(V) <= 39; soft floor shadows > 52
BLACK_MIN_EDGE_GRAD: float = 55.0      # real black blocks have crisp edges (80..93); soft/external shadows < 40
BLACK_MIN_RING_CONTRAST_V: float = 35.0  # real black blocks contrast >= 51 V vs surrounding ring; shaded walls < 35
BLACK_SMOOTH_SHADOW_P20_V: float = 40.0  # shaded side walls with p20(V) > 40 lack internal plastic texture
BLACK_SMOOTH_MIN_INTERIOR_GRAD: float = 14.0  # real closed black blocks have interior grad >= 17; flat shaded walls <= 11
BLACK_SOBEL_CANONICAL_WIDTH_PX: float = 1024.0  # normalize Sobel edge/interior grad to 1024-px cam2 width across 640/1024/2048 (#162)
BLACK_PEEL_MIN_PARENT_AREA_PX_1024X768: float = 1500.0  # min rejected internal black contour area to trigger shaded-wall peel
BLACK_PEEL_PARENT_MIN_P75_V: float = 46.0  # parent must contain shaded grey wall pixels (V>=46); never peels uniform dark blobs
BLACK_PEEL_MAX_CHILD_AREA_RATIO: float = 0.65  # peeled block core must shed >= 35% shaded-wall collar from parent
BLACK_PEEL_MID_V_MAX: int = 48         # stage-1 wall peel strips V=49..68 bin wall under full primary black quality gates
BLACK_PEEL_DEEP_V_MAX: int = 34        # stage-2 deep peel rescues jet-black blocks abutting V=41..48 shaded near-walls
BLACK_PEEL_DEEP_MAX_P20_V: float = 24.0  # jet-black blocks p20(V)=11..22; rejects blurred shadows (28) & wall pockets (>=29)
BLACK_PEEL_DEEP_MIN_EDGE_GRAD: float = 28.0  # jet-black against V~42 wall has eG=30.5..51.5; flat/blurred shadows <= 24
BLACK_PEEL_DEEP_MIN_RING_CONTRAST_V: float = 20.0  # jet-black against V~42 wall has ring_dV=23..38; wall pockets <= 18
BLACK_PEEL_DEEP_MIN_AREA_FRAC: float = 0.00075  # ~590 px @ 1024x768; keeps RS PRO blocks (>=1100 px), rejects small bin cutouts (~394 px)
BLACK_PEEL_DEDUP_PX_1024: float = 20.0  # centroid dedup radius (px @ 1024 width) between primary and peeled black detections
PREOPEN_VERIFY_TOL_MM: float = 3.0     # max allowed shortfall (mm) between commanded pre-open and live gripper width
EXCLUDED_TARGET_RADIUS_M: float = 0.025  # skip targets within 25 mm XY of a wall_clearance / descent_contact failure (#162)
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
# Reject box (Small Box 7) was set by eye — keep 0 mm XY spread (height bump 85 mm + 6 mm/drop only; Yubo #162).
REJECT_RELEASE_XY_OFFSETS_M: tuple[tuple[float, float], ...] = ((0.0, 0.0),)
RELEASE_XY_OFFSETS_M: tuple[tuple[float, float], ...] = KIT_RELEASE_XY_OFFSETS_M


def detect_blocks(
    bgr: np.ndarray,
    roi: tuple[float, float, float, float] = (0.16, 0.08, 0.84, 0.60),
    min_area_frac: float = DEFAULT_MIN_BLOCK_AREA_FRAC,
    max_area_frac: float = 0.09,
    calib: FisheyeCalibration | None = None,
    empty_bin_bgr: np.ndarray | None = None,
    bg_diff_thresh: float = 22.0,
    max_area_px: float | None = None,
    target_color: str | None = None,
    locked_px: tuple[float, float] | None = None,
    locked_color: str | None = None,
    locked_radius_px: float | None = None,
    locked_min_solidity: float = 0.55,
) -> list[BlockDetection]:
    """Detect blue / black / beige terminal block blobs inside a normalized image ROI (x0, y0, x1, y1).

    Default ROI excludes the bottom 40% of cam2 (y <= 0.60) where the dark Robotiq 2F-140 fingers sit while
    avoiding clipping centred hover blocks. Rejects bin-wall shadows (aspect > 2.2, left/right/top ROI-edge
    blobs, soft low-contrast bluish-grey floor shadows with p20(V) > 52), requires saturated blue (S >= 130)
    so cool-grey bin walls (S=45..65) and blue wall reflections (S<=124) never bridge onto wall-adjacent blue
    blocks, excludes strong saturated blue (S >= 110) from the black mask so dark shadowed blue sides never
    read as black without eroding cool-LED black blocks (#155/#156), runs a 2-stage black wall-peel sub-pass
    (V <= 48 under full black quality gates, plus V <= 34 for jet-black cores abutting V=41..48 shaded walls)
    exclusively inside rejected internal shaded-wall contours so swallowed black blocks are recovered cleanly,
    uses resolution-scaled OPEN then tight CLOSE for blue/black (retaining CLOSE-before-OPEN for thin-walled
    beige WTN 4), and enforces contour solidity so merged multi-block clusters are rejected. When
    `target_color` is set, strictly evaluates only that colour's mask so crowded hover re-detection never
    snaps to a different-colour neighbour.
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

    # Strong saturated blue (S >= 110; real blue S_med=181..225) excluded from black so shadowed blue sides
    # never register as black while preserving cool-LED black pixels (S=55..106) (#155/#156).
    blue_base = (ch >= 92) & (ch <= 138) & (cv_ >= 35) & ~glare & fg_mask
    strong_blue = blue_base & (cs >= 110)
    black_base = (cs <= 120) & ~strong_blue & ~glare & fg_mask
    masks = {
        "blue": (blue_base & (cs >= BLUE_MIN_SAT)),
        "black": ((cv_ <= 68) & black_base),
        "beige": ((ch >= 8) & (ch <= 40) & (cs >= 14) & (cs <= 140) & (cv_ >= 90) & (cv_ <= 250) & ~glare & fg_mask),
    }
    norm_target = _normalize_held_color(target_color)
    if norm_target is not None:
        masks = {norm_target: masks[norm_target]}

    total_px = float(w * h)
    area_scale = total_px / (1024.0 * 768.0)
    min_area = max(30.0, min_area_frac * total_px)
    if max_area_px is None:
        cap_px = DEFAULT_MAX_BLOCK_AREA_PX_1024X768 * area_scale
    else:
        cap_px = float(max_area_px)
    max_area = min(max_area_frac * total_px, cap_px)

    def _scaled_odd_kernel(base_k_1024: int, min_k: int = 3) -> np.ndarray:
        raw = base_k_1024 * (float(w) / BLACK_SOBEL_CANONICAL_WIDTH_PX)
        k = max(min_k, 2 * int(round((raw - 1.0) / 2.0)) + 1)
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    kernel_beige = _scaled_odd_kernel(5, min_k=5)
    kernel_blue_open = _scaled_odd_kernel(5, min_k=3)
    kernel_blk_open = _scaled_odd_kernel(3, min_k=3)
    kernel_close3 = _scaled_odd_kernel(3, min_k=3)
    kernel5_can = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel3_can = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel9_can = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    crop_grad: np.ndarray | None = None
    cv_can: np.ndarray | None = None
    detections: list[BlockDetection] = []

    def _ensure_black_maps() -> None:
        nonlocal crop_grad, cv_can
        if crop_grad is not None:
            return
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Resolution-invariant Sobel edge/interior gradient & ring contrast (Yubo #162): normalize crop to
        # 1024-px cam2 width so gradient & ring thresholds behave consistently across 640/1024/2048.
        sobel_scale = BLACK_SOBEL_CANONICAL_WIDTH_PX / float(w)
        if abs(sobel_scale - 1.0) > 0.02:
            can_w = max(8, int(round(crop_w * sobel_scale)))
            can_h = max(8, int(round(crop_h * sobel_scale)))
            interp = cv2.INTER_AREA if sobel_scale < 1.0 else cv2.INTER_LINEAR
            gray_sobel = cv2.resize(gray, (can_w, can_h), interpolation=interp)
            cv_can = cv2.resize(cv_, (can_w, can_h), interpolation=interp)
        else:
            gray_sobel = gray
            cv_can = cv_
        gx = cv2.Sobel(gray_sobel, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_sobel, cv2.CV_32F, 0, 1, ksize=3)
        crop_grad = cv2.magnitude(gx, gy)

    norm_locked_col = _normalize_held_color(locked_color)
    eff_locked_radius_px = (
        float(locked_radius_px)
        if locked_radius_px is not None
        else 65.0 * (float(w) / BLACK_SOBEL_CANONICAL_WIDTH_PX)
    )

    def _eval_contour(
        color: str,
        cnt: np.ndarray,
        *,
        min_sol: float,
        contour_min_area: float = min_area,
        blk_max_p20_v: float = BLACK_SHADOW_MAX_P20_V,
        blk_min_edge_grad: float = BLACK_MIN_EDGE_GRAD,
        blk_min_ring_dv: float = BLACK_MIN_RING_CONTRAST_V,
        check_smooth_shadow: bool = True,
    ) -> BlockDetection | None:
        area = float(cv2.contourArea(cnt))
        if not (contour_min_area <= area <= max_area):
            return None
        bx, by, bw, bh = cv2.boundingRect(cnt)
        # Reject wall shadows / external structures touching the left, right, or top ROI border.
        if bx <= 1 or by <= 1 or bx + bw >= crop_w - 1:
            return None
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (rw, rh), angle = rect
        short_px, long_px = sorted((float(rw), float(rh)))
        if short_px < 1e-3 or (long_px / max(1.0, short_px)) > MAX_BLOB_ASPECT:
            return None
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / hull_area if hull_area > 0.0 else 0.0
        # #306 #6 + #307 + #309: Keep global MIN_BLOB_SOLIDITY_SOLID = 0.75 UNCHANGED; relax ONLY for a candidate
        # within ~15 mm (`eff_locked_radius_px`) of the locked inspected point AND matching the locked colour!
        eff_min_sol = min_sol
        if (
            locked_px is not None
            and (norm_locked_col is None or color == norm_locked_col)
            and math.hypot((cx + x0) - float(locked_px[0]), (cy + y0) - float(locked_px[1])) <= eff_locked_radius_px
        ):
            eff_min_sol = min(min_sol, float(locked_min_solidity))
        if solidity < eff_min_sol:
            return None
        if color == "black":
            # Reject floor shadows & shaded box walls (e.g. p20(V) = 42 smooth shaded reject-box side):
            # real black RS PRO blocks have dark core (p20(V) <= 39), crisp boundary gradient (>= 80),
            # strong ring V contrast (>= 51 vs surrounding floor), and moulded interior texture (>= 17).
            cnt_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
            cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
            v_vals = cv_[cnt_mask > 0]
            if v_vals.size == 0:
                return None
            p20_v = float(np.percentile(v_vals, 20))
            if p20_v > blk_max_p20_v:
                return None
            _ensure_black_maps()
            assert crop_grad is not None and cv_can is not None
            if crop_grad.shape[:2] != (crop_h, crop_w):
                cnt_mask_can = cv2.resize(
                    cnt_mask, (crop_grad.shape[1], crop_grad.shape[0]), interpolation=cv2.INTER_NEAREST
                )
            else:
                cnt_mask_can = cnt_mask
            eroded = cv2.erode(cnt_mask_can, kernel5_can)
            edge_band = cv2.subtract(cnt_mask_can, eroded)
            edge_grad = float(np.mean(crop_grad[edge_band > 0])) if np.any(edge_band > 0) else 0.0
            if edge_grad < blk_min_edge_grad:
                return None
            ring_band = cv2.subtract(cv2.dilate(cnt_mask_can, kernel9_can), cv2.dilate(cnt_mask_can, kernel3_can))
            if np.any(ring_band > 0):
                ring_dv = float(np.median(cv_can[ring_band > 0]) - np.median(v_vals))
                if ring_dv < blk_min_ring_dv:
                    return None
            if check_smooth_shadow:
                interior_grad = float(np.mean(crop_grad[eroded > 0])) if np.any(eroded > 0) else 0.0
                if p20_v > BLACK_SMOOTH_SHADOW_P20_V and interior_grad < BLACK_SMOOTH_MIN_INTERIOR_GRAD:
                    return None
        u, v = float(cx + x0), float(cy + y0)
        if calib is not None and not calib.within_valid_radius(u, v, w, h):
            return None
        raw_corners = cv2.boxPoints(rect)
        corners_full = tuple((float(pt[0] + x0), float(pt[1] + y0)) for pt in raw_corners)
        return BlockDetection(
            color=color,
            u=u,
            v=v,
            area_px=area,
            angle_deg=float(angle if rw >= rh else angle + 90.0),
            bbox=(bx + x0, by + y0, bw, bh),
            box_corners_px=corners_full,
        )

    peel_min_parent_area = BLACK_PEEL_MIN_PARENT_AREA_PX_1024X768 * area_scale
    peel_deep_min_area = max(min_area, BLACK_PEEL_DEEP_MIN_AREA_FRAC * total_px)
    peel_dedup_px = BLACK_PEEL_DEDUP_PX_1024 * (float(w) / BLACK_SOBEL_CANONICAL_WIDTH_PX)

    for color, m in masks.items():
        bin_mask = m.astype(np.uint8) * 255
        if color == "beige":
            # CLOSE before OPEN so thin open-face WTN 4 walls bridge before speckle removal.
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel_beige)
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel_beige)
        elif color == "black":
            # 3x3-canonical OPEN + CLOSE preserves thin open-face black walls around metal clamps while
            # keeping adjacent blocks >= 4 mm apart strictly separated.
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel_blk_open)
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel_close3)
        else:
            # OPEN then tight 3x3 CLOSE so adjacent solid blue blocks < 6 mm apart never bridge.
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel_blue_open)
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel_close3)
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_sol = MIN_BLOB_SOLIDITY_BEIGE if color == "beige" else MIN_BLOB_SOLIDITY_SOLID
        accepted_black: list[BlockDetection] = []
        accepted_blue: list[BlockDetection] = []
        prim_blue_mask: np.ndarray | None = np.zeros((crop_h, crop_w), dtype=np.uint8) if color == "blue" else None
        rejected_peel_parents: list[tuple[np.ndarray, float]] = []
        for cnt in contours:
            det = _eval_contour(color, cnt, min_sol=min_sol)
            if det is not None:
                detections.append(det)
                if color == "black":
                    accepted_black.append(det)
                elif color == "blue":
                    accepted_blue.append(det)
                    assert prim_blue_mask is not None
                    cv2.drawContours(prim_blue_mask, [cnt], -1, 255, -1)
            elif color == "black":
                area = float(cv2.contourArea(cnt))
                bx, by, bw, bh = cv2.boundingRect(cnt)
                touches_edge = bx <= 1 or by <= 1 or bx + bw >= crop_w - 1
                if area >= peel_min_parent_area and not touches_edge:
                    rejected_peel_parents.append((cnt, area))

        # Stage-2 shaded-blue recovery (Yubo #8 / #221): recover shaded blue blocks near walls/robot shadow
        # (bulk S=105..125 with 44-56% pixels S>=130) missed by primary S>=130 without shifting centroids of
        # wall-adjacent bright blues or admitting cool-grey walls (S=45..65) / standalone wall glare (p75<130).
        if color == "blue" and BLUE_SHADED_MIN_SAT < BLUE_MIN_SAT:
            assert prim_blue_mask is not None
            shaded_bin = (blue_base & (cs >= BLUE_SHADED_MIN_SAT)).astype(np.uint8) * 255
            shaded_bin = cv2.morphologyEx(shaded_bin, cv2.MORPH_OPEN, kernel_blue_open)
            shaded_bin = cv2.morphologyEx(shaded_bin, cv2.MORPH_CLOSE, kernel_close3)
            shaded_cnts, _ = cv2.findContours(shaded_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            blue_dedup_px = 25.0 * (float(w) / BLACK_SOBEL_CANONICAL_WIDTH_PX)
            for sc in shaded_cnts:
                det = _eval_contour("blue", sc, min_sol=min_sol)
                if det is None:
                    continue
                if any(math.hypot(det.u - a.u, det.v - a.v) < blue_dedup_px for a in accepted_blue):
                    continue
                sc_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
                cv2.drawContours(sc_mask, [sc], -1, 255, -1)
                if np.any((sc_mask > 0) & (prim_blue_mask > 0)):
                    continue
                s_vals = cs[sc_mask > 0]
                if s_vals.size == 0 or float(np.percentile(s_vals, 75)) < BLUE_SHADED_MIN_P75_SAT:
                    continue
                # L1 (#257) + Low 2 (#309): Stage-2 is strictly for genuinely shaded blue blocks
                # (<= 78% pixels S>=130 and bulk S_med <= 155); bright outside-bin structures (reject box,
                # navy sign: 81.5-98% S>=130, S_med=173..215) stay rejected!
                if float(np.median(s_vals)) > BLUE_SHADED_MAX_MED_SAT:
                    continue
                prim_frac = float(np.count_nonzero((blue_base & (cs >= BLUE_MIN_SAT)) & (sc_mask > 0))) / max(
                    1, int(np.count_nonzero(sc_mask))
                )
                if prim_frac > BLUE_SHADED_MAX_PRIM_FRAC:
                    continue
                detections.append(det)
                accepted_blue.append(det)
                cv2.drawContours(prim_blue_mask, [sc], -1, 255, -1)

        # Black wall-peel sub-pass: recover jet-black blocks swallowed by an internal shaded grey bin-wall
        # U-ring (V=41..64) without ever relaxing primary V<=68 rejection of standalone shadows/walls.
        if color == "black" and rejected_peel_parents:
            peel_stages = (
                (
                    BLACK_PEEL_MID_V_MAX,
                    min_area,
                    BLACK_SHADOW_MAX_P20_V,
                    BLACK_MIN_EDGE_GRAD,
                    BLACK_MIN_RING_CONTRAST_V,
                    True,
                ),
                (
                    BLACK_PEEL_DEEP_V_MAX,
                    peel_deep_min_area,
                    BLACK_PEEL_DEEP_MAX_P20_V,
                    BLACK_PEEL_DEEP_MIN_EDGE_GRAD,
                    BLACK_PEEL_DEEP_MIN_RING_CONTRAST_V,
                    False,
                ),
            )
            for parent_cnt, parent_area in rejected_peel_parents:
                parent_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
                cv2.drawContours(parent_mask, [parent_cnt], -1, 255, -1)
                parent_v = cv_[parent_mask > 0]
                if parent_v.size == 0 or float(np.percentile(parent_v, 75)) < BLACK_PEEL_PARENT_MIN_P75_V:
                    continue
                for v_cap, stage_min_area, p20_cap, eg_min, rdv_min, chk_smooth in peel_stages:
                    sub_bin = ((cv_ <= v_cap) & black_base & (parent_mask > 0)).astype(np.uint8) * 255
                    sub_bin = cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, kernel_blk_open)
                    sub_bin = cv2.morphologyEx(sub_bin, cv2.MORPH_CLOSE, kernel_close3)
                    sub_cnts, _ = cv2.findContours(sub_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    for sc in sub_cnts:
                        if float(cv2.contourArea(sc)) > BLACK_PEEL_MAX_CHILD_AREA_RATIO * parent_area:
                            continue
                        det = _eval_contour(
                            "black",
                            sc,
                            min_sol=min_sol,
                            contour_min_area=stage_min_area,
                            blk_max_p20_v=p20_cap,
                            blk_min_edge_grad=eg_min,
                            blk_min_ring_dv=rdv_min,
                            check_smooth_shadow=chk_smooth,
                        )
                        if det is None:
                            continue
                        if any(math.hypot(det.u - a.u, det.v - a.v) < peel_dedup_px for a in accepted_black):
                            continue
                        detections.append(det)
                        accepted_black.append(det)

    cx_mid, cy_mid = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    detections.sort(key=lambda d: math.hypot(d.u - cx_mid, d.v - cy_mid))
    return detections


@dataclass(frozen=True)
class GraspPlan:
    """Block-aligned flat-grasp plan (short or long axis, up to ±30 deg yaw relaxation with widened pre-open)."""

    quat: list[float]
    grasp_width_mm: float
    preopen_mm: float
    close_stop_mm: float
    grasp_z_m: float
    side: str  # "short" | "long" | "square" | "legacy"
    align_off_deg: float
    reason: str


@dataclass(frozen=True)
class Cam2HeldSlot:
    """Single-frame analysis of the gripper-masked between-tips slot in wrist cam2 (#150 calibrated spec)."""

    readable: bool
    occupied: bool
    color: str
    frac: float = 0.0
    largest_frac: float = 0.0
    n_valid: int = 0
    s_med: float = 0.0
    v_p20: float = 255.0
    g90: float = 0.0
    reason: str = ""
    tpl_grad: np.ndarray | None = None
    srch_grad: np.ndarray | None = None
    muted_blue_occ: bool = False
    muted_blue_frac: float = 0.0
    muted_blue_largest_frac: float = 0.0
    muted_blue_s_med: float = 0.0
    muted_blue_g90: float = 0.0


def _decode_cam2_bgr(bgr_or_jpeg: np.ndarray | bytes | bytearray | None) -> np.ndarray | None:
    if bgr_or_jpeg is None:
        return None
    if isinstance(bgr_or_jpeg, (bytes, bytearray, memoryview)):
        if len(bgr_or_jpeg) == 0:
            return None
        arr = np.frombuffer(bgr_or_jpeg, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    elif isinstance(bgr_or_jpeg, np.ndarray):
        img = bgr_or_jpeg
    else:
        return None
    if img is None or img.ndim != 3 or img.shape[2] != 3 or img.shape[0] < 32 or img.shape[1] < 32:
        return None
    return img


def _crop_resize_norm_roi(
    bgr: np.ndarray, roi: tuple[float, float, float, float], out_wh: tuple[int, int]
) -> np.ndarray:
    h, w = bgr.shape[:2]
    x0 = max(0, min(w - 1, int(round(roi[0] * w))))
    y0 = max(0, min(h - 1, int(round(roi[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(roi[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(roi[3] * h))))
    return cv2.resize(bgr[y0:y1, x0:x1], out_wh, interpolation=cv2.INTER_AREA)


def _cam2_pink_and_grad(patch_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    ch, cs, cv_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    pink_raw = (((ch >= 150) | (ch <= 7)) & (cs >= 75) & (cv_ >= 75)).astype(np.uint8) * 255
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    pink_u8 = cv2.dilate(pink_raw, k5)
    pink = pink_u8 > 0
    pink_pad = cv2.dilate(pink_u8, k9) > 0
    gray = cv2.GaussianBlur(cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    grad_smooth = cv2.GaussianBlur(grad, (3, 3), 0)
    grad_smooth[pink_pad] = 0.0
    return hsv, pink, pink_pad, grad, grad_smooth


def _normalize_held_color(color: str | None) -> str | None:
    if not color:
        return None
    c = str(color).strip().lower()
    if c in ("grey", "gray"):
        return "beige"
    if c in ("blue", "black", "beige"):
        return c
    return None


def assess_held_slot_cam2(
    bgr_or_jpeg: np.ndarray | bytes | bytearray | None,
    color: str | None = None,
    *,
    stage: str = "bottom",
) -> Cam2HeldSlot:
    """Assess single-frame occupancy of the gripper-masked between-tips slot in wrist cam2 (#150 spec).

    Strictly excludes the black 2F-140 finger links (SLOT_CORE=[0.449..0.547, 0.500..0.625] resized to 100x96),
    masks out pink soft fingertips (dilate 5x5; 9x9 for gradient), rejects empty 0 mm closed jaws (n_valid < 3456),
    and uses exposure-tolerant HSV masks + texture g90 + Sobel gradient template/search patches.
    """
    bgr = _decode_cam2_bgr(bgr_or_jpeg)
    norm_col = _normalize_held_color(color)
    if bgr is None:
        return Cam2HeldSlot(readable=False, occupied=False, color=norm_col or "unknown", reason="cam2_unreadable")

    core = _crop_resize_norm_roi(bgr, HELD_SLOT_CORE_ROI, HELD_CANONICAL_CORE_WH)
    hsv, pink, pink_pad, grad, _ = _cam2_pink_and_grad(core)
    ch, cs, cv_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    total_core = HELD_CANONICAL_CORE_WH[0] * HELD_CANONICAL_CORE_WH[1]
    n_valid = int(np.count_nonzero(~pink))
    min_valid_px = int(round(HELD_MIN_VALID_FRAC * total_core))

    tpl_patch = _crop_resize_norm_roi(bgr, HELD_SLOT_TPL_ROI, HELD_CANONICAL_TPL_WH)
    _, _, _, _, tpl_grad = _cam2_pink_and_grad(tpl_patch)
    srch_patch = _crop_resize_norm_roi(bgr, HELD_SLOT_SRCH_ROI, HELD_CANONICAL_SRCH_WH)
    _, _, _, _, srch_grad = _cam2_pink_and_grad(srch_patch)

    if n_valid < min_valid_px:
        return Cam2HeldSlot(
            readable=True,
            occupied=False,
            color=norm_col or "unknown",
            n_valid=n_valid,
            reason=f"jaws closed empty (n_valid={n_valid} < {min_valid_px})",
            tpl_grad=tpl_grad,
            srch_grad=srch_grad,
        )

    glare = (cv_ > 250) & (cs < 16)
    strong_blue = (ch >= 92) & (ch <= 138) & (cs >= 110) & (cv_ >= 22) & ~glare & ~pink
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # #309 #4: Precompute muted/shaded blue fallback metrics (S>=50, frac>=0.45, lfrac>=0.40, s_med>=68) for
    # classify_held_block_cam2 ONLY (does NOT change assess_held_slot_cam2.occupied or start-guard S>=105 gate!).
    mb_raw = (ch >= 92) & (ch <= 138) & (cs >= 50) & (cv_ >= 22) & ~glare & ~pink
    mb_u8 = cv2.morphologyEx(mb_raw.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k5)
    mb_u8 = cv2.morphologyEx(mb_u8, cv2.MORPH_OPEN, k5)
    mb_mask = (mb_u8 > 0) & (~pink)
    mb_px = int(np.count_nonzero(mb_mask))
    mb_frac = mb_px / float(n_valid)
    if mb_px > 0:
        mb_ncc, _, mb_st, _ = cv2.connectedComponentsWithStats(mb_mask.astype(np.uint8))
        mb_lfrac = max((int(mb_st[i, cv2.CC_STAT_AREA]) for i in range(1, mb_ncc)), default=0) / float(n_valid)
        mb_smed = float(np.median(cs[mb_mask]))
        mb_dil = (cv2.dilate(mb_mask.astype(np.uint8) * 255, k5) > 0) & (~pink_pad)
        mb_g90 = float(np.percentile(grad[mb_dil], 90)) if np.any(mb_dil) else 0.0
    else:
        mb_lfrac, mb_smed, mb_g90 = 0.0, 0.0, 0.0
    mb_occ = (mb_frac >= 0.45) and (mb_lfrac >= 0.40) and (mb_smed >= 72.0)

    def _eval_one(col_name: str) -> Cam2HeldSlot:
        if col_name == "blue":
            raw_m = (ch >= 92) & (ch <= 138) & (cs >= POST_RELEASE_TIP_BLUE_MIN_SAT) & (cv_ >= 22) & ~glare & ~pink
        elif col_name == "black":
            raw_m = (cv_ <= 64) & (cs <= 100) & ~strong_blue & ~glare & ~pink
        else:
            raw_m = (ch >= 8) & (ch <= 40) & (cs >= 14) & (cs <= 140) & (cv_ >= 60) & ~glare & ~pink
        m_u8 = raw_m.astype(np.uint8) * 255
        # CLOSE before OPEN preserves open-face WTN 4 beige ribs without losing blue/black core solidity.
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k5)
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k5)
        mask = (m_u8 > 0) & (~pink)
        px = int(np.count_nonzero(mask))
        frac = px / float(n_valid)
        if px > 0:
            n_cc, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            largest_cc = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)), default=0)
            largest_frac = largest_cc / float(n_valid)
            s_med = float(np.median(cs[mask]))
            v_p20 = float(np.percentile(cv_[mask], 20))
            dil_m = (cv2.dilate(mask.astype(np.uint8) * 255, k5) > 0) & (~pink_pad)
            g90 = float(np.percentile(grad[dil_m], 90)) if np.any(dil_m) else 0.0
        else:
            largest_frac, s_med, v_p20, g90 = 0.0, 0.0, 255.0, 0.0

        reasons: list[str] = []
        if col_name == "blue":
            if frac < 0.22:
                reasons.append(f"frac={frac:.2f}<0.22")
            if largest_frac < 0.16:
                reasons.append(f"largest={largest_frac:.2f}<0.16")
            if s_med < 110.0:
                reasons.append(f"s_med={s_med:.0f}<110")
        elif col_name == "beige":
            if frac < 0.14:
                reasons.append(f"frac={frac:.2f}<0.14")
            if g90 < 45.0:
                reasons.append(f"g90={g90:.0f}<45")
        else:
            min_g90 = 35.0 if stage == "bottom" else HELD_SINGLE_FRAME_BLACK_MIN_G90
            if frac < 0.22:
                reasons.append(f"frac={frac:.2f}<0.22")
            if largest_frac < 0.16:
                reasons.append(f"largest={largest_frac:.2f}<0.16")
            if v_p20 > 52.0:
                reasons.append(f"v_p20={v_p20:.0f}>52")
            if g90 < min_g90:
                reasons.append(f"g90={g90:.0f}<{min_g90:.0f}")
        occ = len(reasons) == 0
        rsn = "ok" if occ else ", ".join(reasons)
        return Cam2HeldSlot(
            readable=True,
            occupied=occ,
            color=col_name,
            frac=frac,
            largest_frac=largest_frac,
            n_valid=n_valid,
            s_med=s_med,
            v_p20=v_p20,
            g90=g90,
            reason=rsn,
            tpl_grad=tpl_grad,
            srch_grad=srch_grad,
            muted_blue_occ=mb_occ,
            muted_blue_frac=mb_frac,
            muted_blue_largest_frac=mb_lfrac,
            muted_blue_s_med=mb_smed,
            muted_blue_g90=mb_g90,
        )

    if norm_col is not None:
        return _eval_one(norm_col)
    cands = [_eval_one(c) for c in ("blue", "beige", "black")]
    occ_cands = [s for s in cands if s.occupied]
    if occ_cands:
        return max(occ_cands, key=lambda s: s.frac)
    return max(cands, key=lambda s: s.frac)


def _check_pink_tip_contact(
    cur_bgr: np.ndarray,
    color: str | None = None,
    *,
    require_two_tips: bool = True,
    min_color_px_1024: int = POST_RELEASE_TIP_BLOB_COLOR_PX_1024X768,
    min_black_px_1024: int = POST_RELEASE_TIP_BLOB_BLACK_PX_1024X768,
) -> tuple[bool, str, int]:
    """Pose-free check for a textured block blob touching the inner face of detected pink fingertips.

    Returns `(clear_ok, note, n_tips)`:
      - When `require_two_tips=True` (wide-open post-release check): `n_tips < 2` returns `(False, "stuck_on_tip(open_tips_found=...)", n_tips)`.
      - When `require_two_tips=False` (closed-jaw / ambiguous-occupancy check): only flags an actual textured blob
        making pixel-level contact (`pink_contact`) with a detected pink tip; returns `(True, "tip_contact=clear", n_tips)` otherwise.
    """
    wins, lbl_p = _open_tip_windows_with_labels(cur_bgr)
    if require_two_tips and len(wins) < 2:
        return False, f"stuck_on_tip(open_tips_found={len(wins)} < 2)", len(wins)
    if not wins:
        return True, "tip_contact=no_tips", 0

    h, w = cur_bgr.shape[:2]
    scale = (w * h) / (1024.0 * 768.0)
    hsv = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2HSV)
    ch, cs, cv_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    pink_raw = (((ch >= 150) | (ch <= 7)) & (cs >= 75) & (cv_ >= 75)).astype(np.uint8) * 255
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_c = max(9, int(round(15.0 * min(w / 1024.0, h / 768.0))) | 1)
    k_c_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_c, k_c))
    pink_dil = cv2.dilate(pink_raw, k7) > 0
    pink_pad = cv2.dilate(pink_dil.astype(np.uint8) * 255, k9) > 0
    min_contact_px = max(12, int(round(40.0 * scale)))
    min_blk_strip_px = max(60, int(round(2000.0 * scale)))
    min_blk_bright_area = max(160, int(round(4500.0 * scale)))
    min_blk_bright_strip = max(60, int(round(2000.0 * scale)))
    glare = (cv_ > 250) & (cs < 16)
    strong_blue = (ch >= 92) & (ch <= 138) & (cs >= 110) & (cv_ >= 22) & ~glare & ~pink_dil
    oy0, oy1 = int(0.15 * h), max(int(0.15 * h) + 1, int(0.45 * h))
    ox0, ox1 = int(0.25 * w), max(int(0.25 * w) + 1, int(0.75 * w))
    outer_v50 = float(np.median(cv_[oy0:oy1, ox0:ox1]))
    col_masks = {
        "blue": (ch >= 92) & (ch <= 138) & (cs >= POST_RELEASE_TIP_BLUE_MIN_SAT) & (cv_ >= 22) & ~glare & ~pink_dil,
        # H2 (#367/#386): V<=44 primary black clears dark-grey bin wall bridges (0/343 empty_ref, 0/298 survey,
        # 11/11 hooked & 0/123 clean check_after_release) + bright-ambient V<=68 tier at outer_v50>=140!
        "black": (cv_ <= 44) & (cs <= 95) & ~strong_blue & ~glare & ~pink_dil,
        # H2 (#367): beige cs>=12 & capped <=1500 px (NEVER 5500 px!) so hooked beige blocks are caught at 90.6/138 mm!
        "beige": (ch >= 8) & (ch <= 40) & (cs >= 12) & (cs <= 140) & (cv_ >= 60) & ~glare & ~pink_dil,
    }
    black_bright_mask = (cv_ <= 68) & (cs <= 95) & ~strong_blue & ~glare & ~pink_dil if outer_v50 >= 140.0 else None
    norm_col = _normalize_held_color(color)
    check_cols = (norm_col,) if norm_col is not None else ("blue", "black", "beige")
    gray = cv2.GaussianBlur(cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    blue_px_thresh = max(60, int(round(min_color_px_1024 * scale)))
    beige_px_thresh = max(60, int(round(min(min_color_px_1024, POST_RELEASE_TIP_BLOB_COLOR_PX_1024X768) * scale)))
    blk_px_thresh = max(160, int(round(min_black_px_1024 * scale)))
    blue_start_strip_hi = max(60, int(round(2000.0 * scale)))
    blue_start_area_mid = max(100, int(round(2500.0 * scale)))
    blue_start_strip_mid = max(60, int(round(2200.0 * scale)))

    for x0, y0, x1, y1, tx0, tx1, tid in wins:
        # #309 #3: Dilate ONLY this filtered fingertip component (never stray background pink speckles 70-100 px away!)
        tip_mask = (lbl_p == tid).astype(np.uint8) * 255
        contact_win = cv2.dilate(tip_mask, k_c_el)[y0:y1, x0:x1] > 0
        g_win = grad[y0:y1, x0:x1]
        v_win = cv_[y0:y1, x0:x1]
        pad_win = pink_pad[y0:y1, x0:x1]
        sx0 = max(0, tx0 - x0)
        sx1 = max(sx0, tx1 - x0)
        for cname in check_cols:
            sub = col_masks[cname][y0:y1, x0:x1].astype(np.uint8) * 255
            sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, k5)
            sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, k5)
            n_cc, lbl, cst, _ = cv2.connectedComponentsWithStats(sub)
            for i in range(1, n_cc):
                comp = lbl == i
                contact_px = int(np.count_nonzero(comp & contact_win))
                if contact_px < min_contact_px:
                    continue
                area = int(cst[i, cv2.CC_STAT_AREA])
                strip_px = int(np.count_nonzero(comp[:, sx0:sx1]))
                if cname == "black":
                    min_a = blk_px_thresh
                    if area < min_a or strip_px < min_blk_strip_px:
                        continue
                elif cname == "beige":
                    min_a = beige_px_thresh
                    if area < min_a:
                        continue
                else:
                    min_a = blue_px_thresh
                    if min_color_px_1024 >= 5000:
                        # Start-guard over bin: reject floor-blue corner touch (strip<2000) while catching hooked blue!
                        if not (
                            (area >= blue_px_thresh and strip_px >= blue_start_strip_hi)
                            or (area >= blue_start_area_mid and strip_px >= blue_start_strip_mid)
                        ):
                            continue
                    elif area < min_a:
                        continue
                g_vals = g_win[comp & (~pad_win)]
                g90 = float(np.percentile(g_vals, 90)) if g_vals.size > 16 else 0.0
                min_g90 = 14.0 if cname == "black" else (20.0 if cname == "beige" else 25.0)
                if g90 >= min_g90:
                    return (
                        False,
                        f"stuck_on_tip({cname} area={area}>={min_a}, contact={contact_px}>={min_contact_px}, "
                        f"g90={g90:.1f}>={min_g90:.0f})",
                        len(wins),
                    )
            # H2 (#367) Tier-2 black: lit/bright-ambient hooked black (V=41..68 against bright ambient outer_v50>=135,
            # requiring genuinely dark contrast v_med <= 0.48 * outer_v50 so grey walls under normal light never FP!)
            if cname == "black" and black_bright_mask is not None:
                sub_b = black_bright_mask[y0:y1, x0:x1].astype(np.uint8) * 255
                sub_b = cv2.morphologyEx(sub_b, cv2.MORPH_CLOSE, k5)
                sub_b = cv2.morphologyEx(sub_b, cv2.MORPH_OPEN, k5)
                n_ccb, lbl_b, cstb, _ = cv2.connectedComponentsWithStats(sub_b)
                for i in range(1, n_ccb):
                    comp = lbl_b == i
                    contact_px = int(np.count_nonzero(comp & contact_win))
                    if contact_px < min_contact_px:
                        continue
                    area = int(cstb[i, cv2.CC_STAT_AREA])
                    strip_px = int(np.count_nonzero(comp[:, sx0:sx1]))
                    if area < min_blk_bright_area or strip_px < min_blk_bright_strip:
                        continue
                    v_med = float(np.median(v_win[comp]))
                    if v_med > 0.48 * outer_v50:
                        continue
                    g_vals = g_win[comp & (~pad_win)]
                    g90 = float(np.percentile(g_vals, 90)) if g_vals.size > 16 else 0.0
                    if g90 >= 18.0:
                        return (
                            False,
                            f"stuck_on_tip(black_lit area={area}>={min_blk_bright_area}, contact={contact_px}>={min_contact_px}, "
                            f"v_med={v_med:.0f}/{outer_v50:.0f}, g90={g90:.1f}>=18)",
                            len(wins),
                        )
    return True, f"empty_jaws(tips={len(wins)}, tip_contact=clear)", len(wins)


def _check_closed_pink_tip_exterior(
    cur_bgr: np.ndarray,
    color: str | None = None,
) -> tuple[bool, str]:
    """Check ALL sides (inner seam, left/right outer faces, top pinch zone) of closed ~0 mm pink fingertips.

    `_open_tip_windows_with_labels` only inspects inner faces of wide-open tips and misses blocks hooked on the
    outside of touching 0 mm tips or thin pinches protruding from the closed seam. Always inspects all 3 block
    colours so any hooked or pinched block is caught regardless of target colour.
    """
    inner_ok, inner_note, _ = _check_pink_tip_contact(
        cur_bgr,
        None,
        require_two_tips=False,
        min_color_px_1024=HELD_CLOSED_TIP_CONTACT_COLOR_PX_1024X768,
    )
    if not inner_ok:
        return False, inner_note

    h, w = cur_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return False, "closed_tip_exterior=empty_image"
    scale = (w * h) / (1024.0 * 768.0)
    sx, sy = w / 1024.0, h / 768.0
    hsv = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2HSV)
    ch, cs, cv_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    pink_m = (((ch >= 150) | (ch <= 7)) & (cs > 100) & (cv_ > 90)).astype(np.uint8)
    pink_m[: int(0.4 * h)] = 0
    k_open_sz = max(3, int(round(7.0 * min(sx, sy))) | 1)
    pink_m = cv2.morphologyEx(pink_m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open_sz, k_open_sz)))
    n_cc, lbl_p, stats, _ = cv2.connectedComponentsWithStats(pink_m)
    min_tip_area = max(60, int(round(1500.0 * scale)))
    tip_ids = sorted(
        [i for i in range(1, n_cc) if int(stats[i, cv2.CC_STAT_AREA]) > min_tip_area],
        key=lambda i: -int(stats[i, cv2.CC_STAT_AREA]),
    )[:2]
    if not tip_ids:
        return True, "closed_tip_exterior=no_tips"

    tips_mask = np.isin(lbl_p, tip_ids).astype(np.uint8) * 255
    ys_t, xs_t = np.nonzero(tips_mask)
    bx0, bx1 = int(xs_t.min()), int(xs_t.max()) + 1
    by0, by1 = int(ys_t.min()), int(ys_t.max()) + 1
    bh_t = max(1, by1 - by0)

    x0 = max(0, bx0 - int(round(115.0 * sx)))
    x1 = min(w, bx1 + int(round(115.0 * sx)))
    y0 = max(0, by0 - int(round(95.0 * sy)))
    # Stay strictly above the black aluminum 2F-140 finger bases/linkages below the pink foam tips (matches _open_tip_windows_with_labels).
    y1 = min(h, by0 + int(round(0.6 * bh_t)))
    if x1 <= x0 or y1 <= y0:
        return True, "closed_tip_exterior=empty_roi"

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_c = max(15, int(round(21.0 * min(sx, sy))) | 1)
    k_c_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_c, k_c))

    pink_raw = (((ch >= 150) | (ch <= 7)) & (cs >= 75) & (cv_ >= 75)).astype(np.uint8) * 255
    pink_dil = cv2.dilate(pink_raw, k5) > 0
    pink_pad = cv2.dilate(pink_dil.astype(np.uint8) * 255, k7) > 0
    contact_win = cv2.dilate(tips_mask, k_c_el)[y0:y1, x0:x1] > 0

    glare = (cv_ > 250) & (cs < 16)
    strong_blue = (ch >= 92) & (ch <= 138) & (cs >= 110) & (cv_ >= 22) & ~glare & ~pink_dil
    col_masks = {
        "blue": (ch >= 92) & (ch <= 138) & (cs >= POST_RELEASE_TIP_BLUE_MIN_SAT) & (cv_ >= 22) & ~glare & ~pink_dil,
        # Widen matte black to V<=60 (real LED-lit matte black reaches V=40..60) paired with min_g90=20.0 so
        # textured hooked/pinched black blocks are caught while smooth shaded grey walls (V=38..60, g90<10) stay clear.
        "black": (cv_ <= 60) & (cs <= 95) & ~strong_blue & ~glare & ~pink_dil,
        "beige": (ch >= 8) & (ch <= 40) & (cs >= 14) & (cs <= 140) & (cv_ >= 60) & ~glare & ~pink_dil,
    }
    gray = cv2.GaussianBlur(cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    g_win = grad[y0:y1, x0:x1]
    pad_win = pink_pad[y0:y1, x0:x1]

    min_contact_px = max(10, int(round(25.0 * scale)))
    min_col_area = max(80, int(round(600.0 * scale)))
    min_blk_area = max(120, int(round(900.0 * scale)))

    for cname in ("blue", "black", "beige"):
        sub = col_masks[cname][y0:y1, x0:x1].astype(np.uint8) * 255
        # Close with k5 (matches _check_pink_tip_contact) to bridge 2-3 px metallic ribs on black terminal blocks.
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, k5)
        sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, k3)
        n_c, lbl, cst, _ = cv2.connectedComponentsWithStats(sub)
        min_a = min_blk_area if cname == "black" else min_col_area
        min_g90 = 20.0 if cname == "black" else (30.0 if cname == "beige" else 25.0)
        for i in range(1, n_c):
            comp = lbl == i
            contact_px = int(np.count_nonzero(comp & contact_win))
            if contact_px < min_contact_px:
                continue
            area = int(cst[i, cv2.CC_STAT_AREA])
            if area < min_a:
                continue
            g_vals = g_win[comp & (~pad_win)]
            g90 = float(np.percentile(g_vals, 90)) if g_vals.size > 16 else 0.0
            if g90 >= min_g90:
                return (
                    False,
                    f"closed_tip_exterior({cname} area={area}>={min_a}, contact={contact_px}>={min_contact_px}, "
                    f"g90={g90:.1f}>={min_g90:.0f})",
                )
    return True, "closed_tip_exterior=clear"


def _pink_tip_gap_norm(bgr: np.ndarray) -> float | None:
    """Return normalized horizontal gap `(right_tip_x - left_tip_right_x) / w` between the 2 pink tips, or None."""
    h, w = bgr.shape[:2]
    if h <= 0 or w <= 0:
        return None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ch, cs, cv_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    pink_m = (((ch >= 150) | (ch <= 7)) & (cs > 100) & (cv_ > 90)).astype(np.uint8)
    pink_m[: int(0.4 * h)] = 0
    k_sz = max(3, int(round(7.0 * min(w / 1024.0, h / 768.0))) | 1)
    pink_m = cv2.morphologyEx(pink_m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(pink_m)
    min_tip_area = max(60, int(round(1500.0 * (w * h) / (1024.0 * 768.0))))
    tips = sorted(
        [tuple(int(t) for t in stats[i, :4]) for i in range(1, n_cc) if int(stats[i, 4]) > min_tip_area],
        key=lambda b: -(b[2] * b[3]),
    )[:2]
    if len(tips) < 2:
        return None
    tips.sort(key=lambda b: b[0])
    return float(tips[1][0] - (tips[0][0] + tips[0][2])) / float(w)


def _single_frame_slot_clearly_occupied(
    bgr: np.ndarray,
    *,
    color: str | None = None,
    stage: str = "before_release",
) -> tuple[bool, Cam2HeldSlot, str]:
    """Single-frame held-block occupancy check calibrated against real bin walls & floor blocks (#198/#221).

    When no `bottom` reference frame exists (open-jaw start guard or cross-colour check in `_slot_has_ambiguous_occupancy`),
    requires true held-block `SLOT_CORE` coverage:
      - blue:  `frac >= 0.45, largest_frac >= 0.40, s_med >= 110` (real held 0.65..0.95 vs floor blue <= 0.26)
      - black: `frac >= 0.45, largest_frac >= 0.40, v_p20 <= 52, g90 >= 12` (real held 0.68..0.84 vs bin wall <= 0.38 or g90=9)
               OR bright-exposure `2.5x` black (`frac >= 0.45, largest_frac >= 0.35, g90 >= 25` even when `v_p20 = 53..64`)
      - beige: `frac >= 0.14, largest_frac >= 0.12, g90 >= 45` (catches 2.0x bright beige 0.17 vs real empty <= 0.05)
    """
    norm_col = _normalize_held_color(color)
    cols = (norm_col,) if norm_col is not None else ("blue", "beige", "black")
    best_slot: Cam2HeldSlot | None = None
    for c in cols:
        s = assess_held_slot_cam2(bgr, c, stage=stage)
        if best_slot is None or s.frac > best_slot.frac:
            best_slot = s
        if not s.readable:
            continue
        if c == "black":
            # Also catch bright-exposure (2.5x) held black where v_p20 rises into 53..64 while frac>=0.45 & g90>=25 (#221 #1/#7).
            if (
                s.frac >= HELD_SINGLE_FRAME_MIN_FRAC
                and s.largest_frac >= 0.16
                and s.g90 >= 25.0
            ):
                return True, s, f"black frac={s.frac:.2f}, largest={s.largest_frac:.2f}, v_p20={s.v_p20:.0f}, g90={s.g90:.0f}"
        if not s.occupied:
            continue
        if c == "blue":
            if s.frac >= HELD_SINGLE_FRAME_MIN_FRAC and s.largest_frac >= HELD_SINGLE_FRAME_MIN_LARGEST_FRAC and s.s_med >= 110.0:
                return True, s, f"blue frac={s.frac:.2f}, largest={s.largest_frac:.2f}"
        elif c == "black":
            if (
                s.frac >= HELD_SINGLE_FRAME_MIN_FRAC
                and s.largest_frac >= HELD_SINGLE_FRAME_MIN_LARGEST_FRAC
                and s.v_p20 <= 52.0
                and s.g90 >= HELD_SINGLE_FRAME_BLACK_MIN_G90
            ):
                return True, s, f"black frac={s.frac:.2f}, largest={s.largest_frac:.2f}, g90={s.g90:.0f}"
        else:
            if (
                s.frac >= HELD_SINGLE_FRAME_BEIGE_MIN_FRAC
                and s.largest_frac >= HELD_SINGLE_FRAME_BEIGE_MIN_LARGEST_FRAC
                and s.g90 >= 45.0
            ):
                return True, s, f"beige frac={s.frac:.2f}, largest={s.largest_frac:.2f}, g90={s.g90:.0f}"
    assert best_slot is not None
    return False, best_slot, "clear"


def _bright_exposure_slot_note(bgr: np.ndarray, *, target_color: str | None = None) -> str | None:
    """Detect held black or beige blocks in SLOT_CORE under bright auto-exposure (x1.3..x3.0; #256 (5) / #257 / #309 Low 1).

    Called ONLY in holding/closed-jaw geometry or after-lift non-occupied fallback (NEVER on wide-open empty_ref_*):
      - Clause 1 (bright black, skipped for target_color='blue'): when ambient `outer_v50 >= 150`, adapts V cap to
        `max(64, min(170, 0.58 * outer_v50))` and requires held-scale coverage (`rfrac >= 0.45`, `rlarg >= 0.35`,
        `rg90 >= 30`, and dark core `rv_p20 <= 0.45 * outer_v50`) so bright empty bin floor stays clear!
      - Clause 2 (bright/blown-out beige, skipped for target_color in ('blue', 'black')): catches warm+glare WTN 4
        beige blocks (`warm_f >= 0.01 & glr_f >= 0.45` or `warm_f >= 0.03 & warm_f + glr_f >= 0.22 & glr_f >= 0.10 & slot_g90 >= 40`).
    """
    if bgr is None or bgr.size == 0:
        return None
    norm_col = _normalize_held_color(target_color)
    core = _crop_resize_norm_roi(bgr, HELD_SLOT_CORE_ROI, HELD_CANONICAL_CORE_WH)
    hsv, pink, pink_pad, grad, _ = _cam2_pink_and_grad(core)
    ch, cs, cv_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    total_core = HELD_CANONICAL_CORE_WH[0] * HELD_CANONICAL_CORE_WH[1]
    n_valid = int(np.count_nonzero(~pink))
    min_valid_px = int(round(HELD_MIN_VALID_FRAC * total_core))
    if n_valid < min_valid_px:
        return None

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    glare_core = (cv_ > 250) & (cs < 16)
    strong_blue = (ch >= 92) & (ch <= 138) & (cs >= 110) & (cv_ >= 22) & ~glare_core & ~pink

    # M1 (#367): Distinguish holding/closed jaw geometry (`tip_gap is None or tip_gap < OPEN_PINK_TIP_GAP_MIN_NORM`,
    # 100% of held blocks at lift & closed-jaw start guard!) from wide-open jaws (`tip_gap >= 0.19`, 100% of empty_ref_*):
    #   - Holding/closed jaws: full-recall bright-black thresholds (rfrac>=0.35, rlarg>=0.16, rg90>=20, rv_p20<=0.50*outer_v50,
    #     v_cap<=180) so bright-exposed held black blocks (x1.6..x3.0, metal-split busbar, +brightness) stay 0/60 empty!
    #   - Wide-open jaws: tightened Low 1 thresholds (rfrac>=0.45, rlarg>=0.35, rg90>=30, rv_p20<=0.45*outer_v50) so
    #     empty_ref_* stays near-0 FPs across x1.0..x2.0!
    tip_gap = _pink_tip_gap_norm(bgr)
    is_wide_open_tips = tip_gap is not None and tip_gap >= OPEN_PINK_TIP_GAP_MIN_NORM

    # Clause 1: bright/over-exposed black via ambient outer brightness median
    if norm_col != "blue":
        bh, bw = bgr.shape[:2]
        oy0, oy1 = int(0.15 * bh), max(int(0.15 * bh) + 1, int(0.45 * bh))
        ox0, ox1 = int(0.25 * bw), max(int(0.25 * bw) + 1, int(0.75 * bw))
        outer_v50 = float(np.median(cv2.cvtColor(bgr[oy0:oy1, ox0:ox1], cv2.COLOR_BGR2HSV)[..., 2]))
        if outer_v50 >= 150.0:
            if is_wide_open_tips:
                v_cap = max(64.0, min(170.0, 0.58 * outer_v50))
                min_rfrac, min_rlarg, min_rg90, max_rv_ratio = 0.45, 0.35, 30.0, 0.45
            else:
                v_cap = max(64.0, min(180.0, 0.62 * outer_v50))
                min_rfrac, min_rlarg, min_rg90, max_rv_ratio = 0.35, 0.16, 20.0, 0.50
            rdark_u8 = ((cv_ <= v_cap) & (cs <= 100) & ~strong_blue & ~pink).astype(np.uint8) * 255
            rdark_u8 = cv2.morphologyEx(rdark_u8, cv2.MORPH_CLOSE, k5)
            rdark_u8 = cv2.morphologyEx(rdark_u8, cv2.MORPH_OPEN, k5)
            rdark = (rdark_u8 > 0) & (~pink)
            rpx = int(np.count_nonzero(rdark))
            rfrac = rpx / float(n_valid)
            if rfrac >= min_rfrac:
                n_cc, _, stats, _ = cv2.connectedComponentsWithStats(rdark.astype(np.uint8))
                rlarg = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)), default=0) / float(n_valid)
                rv_p20 = float(np.percentile(cv_[rdark], 20))
                dil_rd = (cv2.dilate(rdark.astype(np.uint8) * 255, k5) > 0) & (~pink_pad)
                rg90 = float(np.percentile(grad[dil_rd], 90)) if np.any(dil_rd) else 0.0
                if rlarg >= min_rlarg and rg90 >= min_rg90 and rv_p20 <= max_rv_ratio * outer_v50:
                    return (
                        f"bright_black(rfrac={rfrac:.2f}, rlarg={rlarg:.2f}, rv_p20={rv_p20:.0f}, "
                        f"rg90={rg90:.0f}, outer_v50={outer_v50:.0f}, v_cap={v_cap:.0f})"
                    )
            if (not is_wide_open_tips) and norm_col == "black" and rfrac >= 0.15:
                # Extreme x2.5..x3.0 clipped held black with dark housing (rfrac>=0.15) + specular busbar glare
                glr_blk = (cv_ > 245) & (cs < 25) & (~pink)
                glr_bf = float(np.count_nonzero(glr_blk)) / float(n_valid)
                slot_bg90 = float(np.percentile(grad[~pink_pad], 90)) if np.any(~pink_pad) else 0.0
                if glr_bf >= 0.22 and slot_bg90 >= 55.0:
                    return f"bright_black_glare(rfrac={rfrac:.2f}, glr={glr_bf:.2f}, g90={slot_bg90:.0f}, outer_v50={outer_v50:.0f})"

    # Clause 2: bright / blown-out beige (warm + glare)
    if norm_col not in ("blue", "black"):
        glr = (cv_ > 245) & (cs < 25) & (~pink)
        warm = (ch >= 8) & (ch <= 42) & (cs >= 8) & (cs <= 130) & (cv_ >= 80) & (~glr) & (~pink)
        warm_f = float(np.count_nonzero(warm)) / float(n_valid)
        glr_f = float(np.count_nonzero(glr)) / float(n_valid)
        slot_g90 = float(np.percentile(grad[~pink_pad], 90)) if np.any(~pink_pad) else 0.0
        if (warm_f >= 0.01 and glr_f >= 0.45) or (
            warm_f >= 0.03 and (warm_f + glr_f) >= 0.22 and glr_f >= 0.10 and slot_g90 >= 40.0
        ):
            return f"bright_beige(warm={warm_f:.2f}, glr={glr_f:.2f}, g90={slot_g90:.0f})"

    return None


def _slot_has_ambiguous_occupancy(
    slot: Cam2HeldSlot,
    cur_bgr: np.ndarray | None,
    *,
    target_color: str | None,
    stage: str,
) -> str | None:
    """Return non-empty reason if `SLOT_CORE` or pink tips show ambiguous/occupied signal (must NOT treat as empty; M1/#198)."""
    min_valid_px = int(round(HELD_MIN_VALID_FRAC * HELD_CANONICAL_CORE_WH[0] * HELD_CANONICAL_CORE_WH[1]))
    if slot.n_valid < min_valid_px:
        # 0 mm closed pink tips fill SLOT_CORE: NEVER treat as confirmed "empty" without checking closed-tip
        # perimeter/exterior contact, and NEVER return None ("empty") for an occluded 0 mm slot (Yubo 11:31 MEDIUM)!
        if cur_bgr is not None:
            ext_clear, ext_note = _check_closed_pink_tip_exterior(cur_bgr, target_color)
            if not ext_clear:
                return f"closed_tip_contact({ext_note})"
        return f"closed_slot_occluded_by_tips(n_valid={slot.n_valid} < {min_valid_px})"
    if slot.color == "black":
        # Shadowed bin walls reach black frac=0.21..0.38 on clean empty lifts; require held-scale dark coverage >= 0.45.
        if (
            slot.frac >= HELD_SINGLE_FRAME_MIN_FRAC
            and slot.largest_frac >= HELD_SINGLE_FRAME_MIN_LARGEST_FRAC
            and slot.v_p20 <= 52.0
            and slot.g90 >= HELD_SINGLE_FRAME_BLACK_MIN_G90
        ):
            return (
                f"unmatched black mass in slot "
                f"(frac={slot.frac:.2f}, largest={slot.largest_frac:.2f}, g90={slot.g90:.0f})"
            )
    else:
        # Distant floor corners on clean missed blue lifts reach frac=0.18; require substantial mass >= 0.30.
        # (4): Also saturation-gate blue (s_med >= 105) so grey bin floor (S=53..56) NEVER triggers unmatched blue!
        blue_sat_ok = slot.color != "blue" or slot.s_med >= float(POST_RELEASE_TIP_BLUE_MIN_SAT)
        if (
            blue_sat_ok
            and slot.frac >= HELD_UNCERTAIN_MIN_FRAC
            and slot.largest_frac >= HELD_UNCERTAIN_MIN_LARGEST_FRAC
            and slot.g90 >= HELD_UNCERTAIN_MIN_G90
        ):
            return (
                f"unmatched {slot.color} mass in slot "
                f"(frac={slot.frac:.2f}, largest={slot.largest_frac:.2f}, g90={slot.g90:.0f})"
            )
    if cur_bgr is not None:
        any_occ, _, any_note = _single_frame_slot_clearly_occupied(cur_bgr, color=None, stage=stage)
        if any_occ:
            return f"slot occupied by {any_note}"
        bright_note = _bright_exposure_slot_note(cur_bgr, target_color=target_color)
        if bright_note is not None:
            return f"bright exposure slot occupied ({bright_note})"
        tip_clear, tip_note, _ = _check_pink_tip_contact(
            cur_bgr,
            target_color,
            require_two_tips=False,
            min_color_px_1024=HELD_CLOSED_TIP_CONTACT_COLOR_PX_1024X768,
        )
        if not tip_clear:
            return f"pink_contact({tip_note})"
    return None


def classify_held_block_cam2(
    bottom_bgr_or_slot: Cam2HeldSlot | np.ndarray | bytes | bytearray | None,
    cur_bgr_or_slot: Cam2HeldSlot | np.ndarray | bytes | bytearray | None,
    color: str | None = None,
    *,
    stage: str = "after_lift",
) -> tuple[str, str]:
    """Explicit 3-state wrist-cam2 held-block classifier (`"held" | "empty" | "uncertain"`, M1 / Yubo 00:34 safety rule).

    Returns `(status, reason)`:
      - `("held", "held(ratio=..., grad_ncc=..., frac=..., ref=...)")`: block verified retained in jaws.
      - `("empty", "empty: ...")`: slot explicitly confirmed empty — safe to reopen over bin to re-survey.
      - `("uncertain", "cam2_unreadable" | "uncertain: ...")`: unreadable frame OR occupied/ambiguous signal
        (`ratio > 2.2`, low ratio while slot still occupied, dark-slot coverage with black `grad_ncc < 0.38` such as a
        25-deg rotated black block, colour/dark mass failing template match, or `pink_contact`). Callers MUST KEEP
        JAWS CLOSED and halt fail-closed (`cam2_verify_failed`) — NEVER open high over the bin!
    """
    ref = (
        bottom_bgr_or_slot
        if isinstance(bottom_bgr_or_slot, Cam2HeldSlot)
        else assess_held_slot_cam2(bottom_bgr_or_slot, color, stage="bottom")
    )
    eff_col = _normalize_held_color(color) or _normalize_held_color(ref.color)
    cur_bgr_img = None if isinstance(cur_bgr_or_slot, Cam2HeldSlot) else _decode_cam2_bgr(cur_bgr_or_slot)
    cur = (
        cur_bgr_or_slot
        if isinstance(cur_bgr_or_slot, Cam2HeldSlot)
        else assess_held_slot_cam2(cur_bgr_img, eff_col, stage=stage)
    )
    if not ref.readable or not cur.readable:
        return "uncertain", "cam2_unreadable"

    col = eff_col or _normalize_held_color(cur.color) or "unknown"
    grad_ncc = 0.0
    if (
        ref.tpl_grad is not None
        and cur.srch_grad is not None
        and ref.tpl_grad.shape[0] <= cur.srch_grad.shape[0]
        and ref.tpl_grad.shape[1] <= cur.srch_grad.shape[1]
        and float(np.std(ref.tpl_grad)) > 1e-3
        and float(np.std(cur.srch_grad)) > 1e-3
    ):
        res_map = cv2.matchTemplate(cur.srch_grad, ref.tpl_grad, cv2.TM_CCOEFF_NORMED)
        val = float(np.max(res_map))
        grad_ncc = val if math.isfinite(val) else 0.0

    ratio = (cur.frac / ref.frac) if ref.frac > 1e-6 else 0.0
    stats_str = f"ratio={ratio:.2f}, grad_ncc={grad_ncc:+.2f}, frac={cur.frac:.2f}, ref={ref.frac:.2f}"

    def _muted_blue_fallback() -> tuple[str, str] | None:
        """#309 #4: Held-only muted/shaded blue fallback (S>=50, frac>=0.45, lfrac>=0.40, s_med>=68) inside
        `classify_held_block_cam2` — keeps start-guard `S>=105` untouched so grey bin floor (S=53..56) stays 0 FPs!"""
        if col not in ("blue", "unknown"):
            return None
        min_valid_px_mb = int(round(HELD_MIN_VALID_FRAC * HELD_CANONICAL_CORE_WH[0] * HELD_CANONICAL_CORE_WH[1]))
        if cur.n_valid < min_valid_px_mb:
            return None
        b_occ = bool(ref.muted_blue_occ)
        b_fr = float(ref.muted_blue_frac)
        c_occ = bool(cur.muted_blue_occ)
        c_fr = float(cur.muted_blue_frac)
        c_lf = float(cur.muted_blue_largest_frac)
        c_smed = float(cur.muted_blue_s_med)
        c_g90 = float(cur.muted_blue_g90)
        if b_occ and c_occ:
            m_ratio = c_fr / max(1e-6, b_fr)
            if HELD_MIN_RATIO <= m_ratio <= HELD_MAX_RATIO_COLORED and (
                grad_ncc >= 0.30 or (c_fr >= 0.55 and c_lf >= 0.50 and c_g90 >= 15.0)
            ):
                return (
                    "held",
                    f"held(muted_blue_fallback ratio={m_ratio:.2f}, grad_ncc={grad_ncc:+.2f}, "
                    f"frac={c_fr:.2f}, ref={b_fr:.2f}, s_med={c_smed:.0f})",
                )
            return (
                "uncertain",
                f"uncertain: muted blue in slot at {stage} (ratio={m_ratio:.2f}, grad_ncc={grad_ncc:+.2f}, "
                f"frac={c_fr:.2f}, ref={b_fr:.2f}, s_med={c_smed:.0f})",
            )
        if c_occ and (ref.occupied or b_occ or grad_ncc >= 0.35):
            return (
                "uncertain",
                f"uncertain: muted blue in slot at {stage} (grad_ncc={grad_ncc:+.2f}, frac={c_fr:.2f}, s_med={c_smed:.0f})",
            )
        return None

    if not ref.occupied:
        mb_res = _muted_blue_fallback()
        if mb_res is not None and mb_res[0] == "held":
            return mb_res
        if cur.occupied:
            return "uncertain", f"uncertain: empty bottom ref but slot occupied at {stage} ({stats_str})"
        amb = _slot_has_ambiguous_occupancy(cur, cur_bgr_img, target_color=eff_col, stage=stage)
        if amb is not None:
            return "uncertain", f"uncertain: {amb} at {stage} ({stats_str})"
        if mb_res is not None:
            return mb_res
        return "empty", f"empty: no {col} block in bottom ref slot ({ref.reason}; {stats_str})"
    if not cur.occupied:
        mb_res = _muted_blue_fallback()
        if mb_res is not None and mb_res[0] == "held":
            return mb_res
        # (5a) (#256/#257): Colour-agnostic Sobel grad_ncc override! Sobel grad_ncc is linear-exposure-invariant
        # (max across 18 real empty missed-grasp pairs x1.0..x3.0 is +0.36 vs >= +0.45..+0.95 for still-held bright
        # black/beige/blue blocks!). NEVER return "empty" and open at lift height when template still matches!
        min_valid_px = int(round(HELD_MIN_VALID_FRAC * HELD_CANONICAL_CORE_WH[0] * HELD_CANONICAL_CORE_WH[1]))
        if cur.n_valid >= min_valid_px and grad_ncc >= 0.45:
            if (
                col == "black"
                and grad_ncc >= HELD_BLACK_TEMPLATE_OVERRIDE_NCC
                and 0.50 <= ratio <= 1.80
                and cur.g90 >= HELD_SINGLE_FRAME_BLACK_MIN_G90
            ):
                return "held", f"held(bright_black_template_override; {stats_str}, v_p20={cur.v_p20:.0f})"
            return (
                "uncertain",
                f"uncertain: bright {col} template match at {stage} "
                f"(grad_ncc={grad_ncc:+.2f} >= 0.45; {stats_str}, v_p20={cur.v_p20:.0f})",
            )
        amb = _slot_has_ambiguous_occupancy(cur, cur_bgr_img, target_color=eff_col, stage=stage)
        if amb is not None:
            return "uncertain", f"uncertain: {amb} at {stage} ({stats_str})"
        if mb_res is not None:
            return mb_res
        return "empty", f"empty: slot empty at {stage} ({cur.reason}; {stats_str})"
    # From here onward cur.occupied is True (SLOT_CORE has a valid colour/dark block mass!) -> any ratio or
    # template-match failure is strictly "uncertain" (NEVER "empty", NEVER open jaws at lift Z!).
    if ratio < HELD_MIN_RATIO:
        return (
            "uncertain",
            f"uncertain: slot still occupied at {stage} with low area ratio {ratio:.2f} < {HELD_MIN_RATIO:.2f} ({stats_str})",
        )
    if col != "black" and ratio > HELD_MAX_RATIO_COLORED:
        return (
            "uncertain",
            f"uncertain: slot occupied at {stage} with high area ratio {ratio:.2f} > {HELD_MAX_RATIO_COLORED:.2f} ({stats_str})",
        )
    if col == "black" and grad_ncc < HELD_BLACK_MIN_GRAD_NCC:
        return (
            "uncertain",
            f"uncertain: dark slot occupied at {stage} but black grad_ncc {grad_ncc:+.2f} < {HELD_BLACK_MIN_GRAD_NCC:.2f} ({stats_str})",
        )
    return "held", f"held({stats_str})"


def _classify_single_frame_held_cam2(
    bgr_or_slot: Cam2HeldSlot | np.ndarray | bytes | bytearray | None,
    color: str | None = None,
    *,
    stage: str = "before_release",
) -> tuple[str, str]:
    """Single-frame 3-state held-slot classifier (`"held" | "empty" | "uncertain"`) when no bottom ref exists (M2)."""
    bgr_img = None if isinstance(bgr_or_slot, Cam2HeldSlot) else _decode_cam2_bgr(bgr_or_slot)
    norm_col = _normalize_held_color(color)
    slot = bgr_or_slot if isinstance(bgr_or_slot, Cam2HeldSlot) else assess_held_slot_cam2(bgr_img, norm_col, stage=stage)
    if not slot.readable:
        return "uncertain", "cam2_unreadable"
    if slot.occupied:
        return "held", f"held(single_frame frac={slot.frac:.2f}, g90={slot.g90:.0f})"
    amb = _slot_has_ambiguous_occupancy(slot, bgr_img, target_color=norm_col, stage=stage)
    if amb is not None:
        return "uncertain", f"uncertain: {amb} at {stage}"
    return "empty", f"empty: slot empty at {stage} ({slot.reason}; frac={slot.frac:.2f})"


def verify_held_block_cam2(
    bottom_bgr_or_slot: Cam2HeldSlot | np.ndarray | bytes | bytearray | None,
    cur_bgr_or_slot: Cam2HeldSlot | np.ndarray | bytes | bytearray | None,
    color: str | None = None,
    *,
    stage: str = "after_lift",
) -> tuple[bool, str]:
    """Two-frame wrist-cam2 held-block verification (`bottom_closed` -> `after_lift` / `before_release`, #150 spec).

    Delegates to 3-state `classify_held_block_cam2(...)` and returns `(held_ok, reason)`:
      - `(True, "held(...)")` when verified retained.
      - `(False, "empty: ...")` ONLY when clearly empty.
      - `(False, "cam2_unreadable" | "uncertain: ...")` on unreadable/ambiguous/occupied-but-unmatched frames —
        callers MUST fail closed and NEVER open the gripper high over the bin (Yubo 00:34 + M1 safety rule).
    """
    status, reason = classify_held_block_cam2(bottom_bgr_or_slot, cur_bgr_or_slot, color, stage=stage)
    return (status == "held"), reason


def combine_two_phase_held_verdict(
    width_held: bool | None,
    cam2_status: str,
    *,
    width_note: str = "",
    cam2_note: str = "",
) -> tuple[str, str]:
    """Combine Phase-2 free-air encoder width verdict with 3-state wrist-cam2 verdict (Yubo 04:05 FINAL spec).

    Returns `(status, reason)` where `status in ("held", "empty", "uncertain")`:
      - `"held"`      ONLY if `width_held is True` AND `cam2_status == "held"`.
      - `"empty"`     ONLY if `width_held is False` AND `cam2_status == "empty"`.
      - `"uncertain"` on ANY disagreement (`True` vs `"empty"`, `False` vs `"held"`), `cam2_status == "uncertain"`,
        or unreadable width (`width_held is None`). Callers MUST KEEP JAWS CLOSED and halt fatal `cam2_verify_failed`!
    """
    cam_norm = str(cam2_status).strip().lower()
    w_tag = width_note or ("held" if width_held is True else ("empty" if width_held is False else "unreadable"))
    c_tag = cam2_note or cam_norm
    if width_held is None:
        return "uncertain", f"uncertain(width_unreadable: {w_tag}; cam2={c_tag})"
    if cam_norm not in ("held", "empty"):
        return "uncertain", f"uncertain(width={w_tag}; cam2={c_tag})"
    if width_held and cam_norm == "held":
        return "held", f"held(width={w_tag}; cam2={c_tag})"
    if (not width_held) and cam_norm == "empty":
        return "empty", f"empty(width={w_tag}; cam2={c_tag})"
    return "uncertain", f"uncertain(disagreement: width={w_tag} vs cam2={c_tag})"


def _open_tip_windows_with_labels(
    bgr: np.ndarray,
) -> tuple[list[tuple[int, int, int, int, int, int, int]], np.ndarray]:
    """Detect the 2 wide-open pink fingertips in cam2 and return `([(x0, y0, x1, y1, tx0, tx1, tid), ...], lbl_p)`.

    Reuses the filtered fingertip connected components (`y >= 0.4*h`, `MORPH_OPEN`, `area > min_tip_area`, top-2)
    so `_check_pink_tip_contact` dilates ONLY the actual fingertip components and never stray background pink speckles (#309 #3).
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ch, cs, cv_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    pink_m = (((ch >= 150) | (ch <= 7)) & (cs > 100) & (cv_ > 90)).astype(np.uint8)
    pink_m[: int(0.4 * h)] = 0
    k_sz = max(3, int(round(7.0 * min(w / 1024.0, h / 768.0))) | 1)
    pink_m = cv2.morphologyEx(pink_m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))
    n_cc, lbl_p, stats, _ = cv2.connectedComponentsWithStats(pink_m)
    min_tip_area = max(60, int(round(1500.0 * (w * h) / (1024.0 * 768.0))))
    tips = sorted(
        [(i, *(int(t) for t in stats[i, :4])) for i in range(1, n_cc) if int(stats[i, 4]) > min_tip_area],
        key=lambda b: -(b[3] * b[4]),
    )[:2]
    sx, sy = w / 1024.0, h / 768.0
    wins: list[tuple[int, int, int, int, int, int, int]] = []
    for tid, x, y, bw, bh in tips:
        if x + 0.5 * bw < 0.5 * w:
            x0 = max(0, x + bw - int(round(10.0 * sx)))
            x1 = min(w, x + bw + int(round(110.0 * sx)))
            tx0 = x0
            tx1 = min(x1, x + bw + int(round(35.0 * sx)))
        else:
            x0 = max(0, x - int(round(110.0 * sx)))
            x1 = min(w, x + int(round(10.0 * sx)))
            tx0 = max(x0, x - int(round(35.0 * sx)))
            tx1 = x1
        y0 = max(0, y - int(round(90.0 * sy)))
        y1 = min(h, y + int(round(0.6 * bh)))
        if x1 > x0 and y1 > y0:
            wins.append((x0, y0, x1, y1, tx0, tx1, tid))
    return wins, lbl_p


def _open_tip_windows(bgr: np.ndarray) -> list[tuple[int, int, int, int, int, int]]:
    """Detect the 2 wide-open pink fingertips in cam2 and return inner next-to-tip windows `(x0, y0, x1, y1, tx0, tx1)`."""
    wins, _ = _open_tip_windows_with_labels(bgr)
    return [(x0, y0, x1, y1, tx0, tx1) for x0, y0, x1, y1, tx0, tx1, _ in wins]


def assess_post_release_empty_cam2(
    cur_bgr_or_jpeg: np.ndarray | bytes | bytearray | None,
    *,
    empty_ref_bgr: np.ndarray | bytes | bytearray | None = None,
    color: str | None = None,
    held_ref: Cam2HeldSlot | np.ndarray | bytes | bytearray | None = None,
) -> tuple[bool, str]:
    """Verify open jaws are EMPTY after release (no block left in SLOT_CORE or hooked on a pink tip, #152/#154).

    Returns `(empty_ok, reason)`:
      - `(False, "cam2_unreadable")` on decode failure -> callers MUST fail closed (`block_stuck_on_tip`).
      - Checks `SLOT_CORE` first (still held or uncertain between tips -> stuck).
      - When `empty_ref_bgr` (same-pose open-empty reference) is provided, compares exposure-gain-normalized gray
        pixels inside the 2 pink-tip windows (`changed >= 1500 px @ 1024x768`, live real frames: 0..4 clean vs 3885 hooked).
      - When no same-pose `empty_ref_bgr` is available (e.g. `kit_above`/`reject_above`/`staging_above`/rim-flip),
        requires both wide-open pink tips to be unobstructed (`len(wins) == 2`) and checks for any textured target-colour
        blob touching the inner face of either pink tip (real 01:45 hooked black: 8586 px, g90=18.1 vs clean <= 2581 px, g90<=11.4).
    """
    cur_bgr = _decode_cam2_bgr(cur_bgr_or_jpeg)
    if cur_bgr is None:
        return False, "cam2_unreadable"

    norm_col = _normalize_held_color(color)
    # 1. SLOT_CORE check (always pose-independent): catch a block still wedged between tips.
    #    Uses held-scale single-frame thresholds (blue/black frac>=0.45, beige>=0.25) so wide-open jaws viewing
    #    bin-floor / box-pile blocks 20-30 cm below (e.g. black frac=0.33, blue frac=0.26) do NOT false-fire (#198).
    slot_occ, _, slot_occ_note = _single_frame_slot_clearly_occupied(cur_bgr, color=norm_col, stage="before_release")
    if slot_occ:
        return False, f"stuck_in_slot({slot_occ_note})"
    if held_ref is not None and norm_col == "beige":
        held_ok, held_note = verify_held_block_cam2(held_ref, cur_bgr, norm_col, stage="before_release")
        if held_ok:
            return False, f"stuck_in_slot({held_note})"

    h, w = cur_bgr.shape[:2]
    scale = (w * h) / (1024.0 * 768.0)

    # 2A. Same-pose exposure-robust diff against open-empty reference (38cd4e3 + exposure gain normalization).
    if empty_ref_bgr is not None:
        ref_bgr = _decode_cam2_bgr(empty_ref_bgr)
        if ref_bgr is None:
            return False, "cam2_unreadable"
        if ref_bgr.shape[:2] != (h, w):
            ref_bgr = cv2.resize(ref_bgr, (w, h), interpolation=cv2.INTER_AREA)
        wins = _open_tip_windows(ref_bgr)
        if len(wins) < 2:
            return False, f"stuck_on_tip(tips_missing_in_ref={len(wins)})"
        a = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        b = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        valid = (a > 10.0) & (a < 245.0) & (b > 10.0) & (b < 245.0)
        g_scale = float(np.median(a[valid]) / max(1.0, float(np.median(b[valid])))) if np.any(valid) else 1.0
        g_scale = min(3.0, max(0.33, g_scale))
        bn = np.clip(b * g_scale, 0.0, 255.0)
        diff_m = (np.abs(a - bn) > POST_RELEASE_STUCK_DIFF_THRESH).astype(np.uint8)
        stuck_px = max(60, int(round(POST_RELEASE_STUCK_PX_1024X768 * scale)))
        changed = [int(diff_m[y0:y1, x0:x1].sum()) for x0, y0, x1, y1, _, _ in wins]
        if max(changed) >= stuck_px:
            return False, f"stuck_on_tip(tip_diff={changed} >= {stuck_px}, gain={g_scale:.2f})"
        return True, f"empty_jaws(tip_diff={changed} < {stuck_px}, gain={g_scale:.2f})"

    # 2B. Pose-free open-tip contact check (at kit_above / reject_above / staging_above / rim-flip without same-pose ref).
    tip_clear, tip_note, _ = _check_pink_tip_contact(cur_bgr, norm_col, require_two_tips=True)
    return tip_clear, tip_note


verify_jaws_empty_cam2 = assess_post_release_empty_cam2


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
        close_force_n: float = DEFAULT_CLOSE_FORCE_N,
        use_two_phase_close: bool = False,
        two_phase_close: bool | None = None,
        close_force_short_n: float = CLOSE_FORCE_SHORT_N,
        close_force_long_n: float = CLOSE_FORCE_LONG_N,
        close_force_wtn4_n: float = CLOSE_FORCE_WTN4_N,
        two_phase_lift_m: float = TWO_PHASE_FREE_AIR_LIFT_M,
        two_phase_lift_speed_m_s: float = TWO_PHASE_LIFT_SPEED_M_S,
        two_phase_settle_s: float | None = None,
        two_phase_held_margin_m: float = TWO_PHASE_HELD_MARGIN_M,
        use_cam2_grasp_verify: bool = True,
        use_post_release_empty_check: bool = True,
        settle_s: float = DEFAULT_SETTLE_S,
        empty_bin_bgr: np.ndarray | None = None,
        max_hover_redetect_jump_m: float = 0.030,
        dry_run_motions: bool = False,
        allow_uncalibrated_floor: bool = False,
        release_tips_above_table_m: float = 0.085,
        reject_release_tips_above_table_m: float = 0.085,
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
        push_over_standing: bool = True,
        push_over_height_m: float = DEFAULT_PUSH_OVER_HEIGHT_M,
        flip_mode: str = DEFAULT_FLIP_MODE,
        rim_wall: str | None = None,
        rim_flip_config: RimFlipConfig | None = None,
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
        self.close_force_n = float(close_force_n)
        self.use_two_phase_close = bool(two_phase_close) if two_phase_close is not None else bool(use_two_phase_close)
        self.close_force_short_n = float(close_force_short_n)
        self.close_force_long_n = float(close_force_long_n)
        self.close_force_wtn4_n = float(close_force_wtn4_n)
        tp_lift = _finite_float(two_phase_lift_m, "two_phase_lift_m")
        if tp_lift < TWO_PHASE_MIN_FREE_AIR_LIFT_M:
            raise ValueError(
                f"two_phase_lift_m must be >= {TWO_PHASE_MIN_FREE_AIR_LIFT_M:.3f} m so 0 mm closed tips clear floor, "
                f"got {two_phase_lift_m!r}"
            )
        self.two_phase_lift_m = tp_lift
        self.two_phase_lift_speed_m_s = min(
            0.08, max(0.005, _finite_float(two_phase_lift_speed_m_s, "two_phase_lift_speed_m_s"))
        )
        self.use_cam2_grasp_verify = bool(use_cam2_grasp_verify)
        self.use_post_release_empty_check = bool(use_post_release_empty_check)
        self.settle_s = float(settle_s)
        if two_phase_settle_s is None:
            self.two_phase_settle_s = 0.0 if self.settle_s <= 0.0 else TWO_PHASE_SETTLE_S
        else:
            tp_set = _finite_float(two_phase_settle_s, "two_phase_settle_s")
            if tp_set < 0.0:
                raise ValueError(f"two_phase_settle_s must be >= 0, got {two_phase_settle_s!r}")
            self.two_phase_settle_s = tp_set
        tp_margin = _finite_float(two_phase_held_margin_m, "two_phase_held_margin_m")
        if tp_margin < 0.0:
            raise ValueError(f"two_phase_held_margin_m must be >= 0, got {two_phase_held_margin_m!r}")
        self.two_phase_held_margin_m = tp_margin
        self.empty_bin_bgr = empty_bin_bgr
        self.max_hover_redetect_jump_m = float(max_hover_redetect_jump_m)
        self.dry_run_motions = bool(dry_run_motions)
        self.allow_uncalibrated_floor = bool(allow_uncalibrated_floor)
        self.release_tips_above_table_m = float(release_tips_above_table_m)
        self.reject_release_tips_above_table_m = float(reject_release_tips_above_table_m)

        sp_cfg = self.floor.staging_platform
        # Resolve flip_tilt_deg: explicit kwarg > floor.json staging_platform > default 105.0 deg (flat orange pad)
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
        self.push_over_standing = bool(push_over_standing)
        ph = _finite_float(push_over_height_m, "push_over_height_m")
        if ph < self.min_floor_clearance_m or ph > 0.08:
            raise ValueError(
                f"push_over_height_m must be in [{self.min_floor_clearance_m}, 0.08] m, got {push_over_height_m!r}"
            )
        self.push_over_height_m = ph
        if flip_mode not in VALID_FLIP_MODES:
            raise ValueError(f"flip_mode must be in {VALID_FLIP_MODES}, got {flip_mode!r}")
        self.flip_mode: str = str(flip_mode)
        if rim_flip_config is not None:
            if not isinstance(rim_flip_config, RimFlipConfig):
                raise TypeError(f"rim_flip_config must be RimFlipConfig, got {type(rim_flip_config).__name__}")
            eff_wall = rim_flip_config.rim_wall if rim_wall is None else str(rim_wall)
            if eff_wall not in VALID_RIM_WALLS:
                raise ValueError(f"rim_wall must be in {VALID_RIM_WALLS}, got {eff_wall!r}")
            self.rim_flip_config: RimFlipConfig = (
                rim_flip_config
                if eff_wall == rim_flip_config.rim_wall
                else RimFlipConfig(
                    rim_wall=eff_wall,
                    wall_inward_m=rim_flip_config.wall_inward_m,
                    rim_clearance_m=rim_flip_config.rim_clearance_m,
                    inner_edge_offset_m=rim_flip_config.inner_edge_offset_m,
                    pre_descend_offset_m=rim_flip_config.pre_descend_offset_m,
                    settle_s=rim_flip_config.settle_s,
                )
            )
        else:
            eff_wall = DEFAULT_RIM_WALL if rim_wall is None else str(rim_wall)
            self.rim_flip_config = RimFlipConfig(rim_wall=eff_wall)
        self.rim_wall: str = self.rim_flip_config.rim_wall
        self._target_xyz: np.ndarray | None = None
        self._staging_target_xyz: np.ndarray | None = None
        self._target_candidate: BlockDetection | None = None
        self._target_short_yaw_rad: float | None = None
        self._kit_drop_count: int = 0
        self._reject_drop_count: int = 0
        self._last_grasp_hit_xy: tuple[float, float] | None = None
        self._last_grasp_tcp_z_m: float | None = None
        self._last_grasp_floor_z_m: float | None = None
        self._last_grasp_width_mm: float | None = None
        self._last_preopen_mm: float | None = None
        self._last_grasp_plan: GraspPlan | None = None
        self._last_held_cam2_ref: Cam2HeldSlot | None = None
        self._empty_jaw_ref_bgr: np.ndarray | None = None
        self._empty_jaw_ref_pose: str | None = None
        self._empty_jaw_refs_by_pose: dict[str, np.ndarray] = {}
        self._empty_jaw_refs_by_pose_width: dict[str, list[tuple[float, np.ndarray]]] = {}
        self._last_grasp_checkpoints: tuple[str, str, float | None, float | None] | None = None
        self._last_flip_plan_info: dict[str, Any] = {}
        self._last_flip_waypoints: list[TiltFlipWaypoint] = []
        self._last_flip_pad_kind: str | None = None
        self._last_rim_flip_plan: RimLedgeFlipPlan | None = None
        self._last_rim_flip_xy: tuple[float, float] | None = None
        self._excluded_targets_xy: list[tuple[float, float]] = []
        self._last_hover_acquire_error: str = ""
        self._last_hover_acquire_error_kind: str = ""
        self._inspected_hover_xy: tuple[float, float] | None = None
        self._inspected_hover_px: tuple[float, float] | None = None
        self._inspected_hover_color: str | None = None
        self._last_inspect_tcp_pose: list[float] | None = None
        self._last_transit_reopen_fatal: bool = False
        self._last_survey_blocks: list[tuple[float, float]] = []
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
        self._target_short_yaw_rad = None
        self._inspected_hover_xy = None
        self._inspected_hover_px = None
        self._inspected_hover_color = None
        self._last_inspect_tcp_pose = None

    def set_inspected_hover_target(
        self,
        xy: Sequence[float] | None,
        color: str | None = None,
    ) -> None:
        """Record the inspected block's projected base XY and colour from hold_and_inspect (R3)."""
        if xy is not None and len(xy) >= 2:
            try:
                px, py = float(xy[0]), float(xy[1])
                if math.isfinite(px) and math.isfinite(py):
                    self._inspected_hover_xy = (px, py)
                else:
                    self._inspected_hover_xy = None
            except (TypeError, ValueError):
                self._inspected_hover_xy = None
        else:
            self._inspected_hover_xy = None
        self._inspected_hover_color = _normalize_held_color(color)

    def record_inspected_hover_target(
        self,
        verdict: InspectionVerdict | None,
        inspect_bgr_or_jpeg: np.ndarray | bytes | bytearray | None,
        tcp_pose: Sequence[float] | None,
    ) -> tuple[float, float] | None:
        """Project the inspected block from hold_and_inspect onto the bin floor for R3 Stage-2 matching.

        Uses (in order):
          1. `verdict.block_center_px` (full-frame `(u, v)` populated by `CompositeInspector` / `forgis.defect`).
          2. `forgis.defect.find_block` on the same 0.65 centre crop (mapped back to full-frame `(u, v)`).
          3. `detect_blocks(inspect_bgr, calib=self.calib)` nearest image centre (matching `inspected_color` first),
             covering learned hovers 76-107 mm off image centre that sit outside the 0.65 crop.
        """
        inspected_color = _normalize_held_color(
            verdict.normalized_color() if verdict is not None and hasattr(verdict, "normalized_color") else getattr(verdict, "color", None)
        )
        self._inspected_hover_color = inspected_color
        self._inspected_hover_xy = None
        self._inspected_hover_px = None
        if tcp_pose is None or len(tcp_pose) < 7:
            return None
        bgr = _decode_cam2_bgr(inspect_bgr_or_jpeg)
        if bgr is None or bgr.size == 0:
            return None
        h, w = bgr.shape[:2]
        center_px: tuple[float, float] | None = None
        raw_c = getattr(verdict, "block_center_px", None) if verdict is not None else None
        if isinstance(raw_c, (list, tuple)) and len(raw_c) >= 2:
            try:
                cu, cv = float(raw_c[0]), float(raw_c[1])
                if math.isfinite(cu) and math.isfinite(cv) and 0.0 <= cu <= float(w) and 0.0 <= cv <= float(h):
                    center_px = (cu, cv)
            except (TypeError, ValueError):
                center_px = None
        if center_px is None:
            # #306 #8: When verdict.block_center_px is None (inspector did not report the exact pixel centroid it
            # inspected), NEVER lock onto an arbitrary far-away block (e.g. 102 mm off centre)! Only accept a fallback
            # block within <= HOVER_VERDICT_MAX_CENTER_OFFSET_M (15 mm) of the cam2 optical centre; otherwise leave
            # _inspected_hover_xy=None so _acquire_hover_target strictly enforces <= 15 mm from image centre!
            cam_center = self.calib.pixel_to_plane_base(
                w / 2.0, h / 2.0, w, h, tcp_pose, floor=self.floor, z_offset_m=self.h_c_m
            )
            if cam_center is not None:
                ref_cx, ref_cy = float(cam_center[0]), float(cam_center[1])
                cand_px: tuple[float, float] | None = None
                try:
                    from forgis import defect as _defect_mod

                    crop_frac = 0.65
                    cw, ch = max(1, int(w * crop_frac)), max(1, int(h * crop_frac))
                    x0, y0 = (w - cw) // 2, (h - ch) // 2
                    blk = _defect_mod.find_block(bgr[y0 : y0 + ch, x0 : x0 + cw])
                    if blk is not None and (inspected_color is None or blk.color == inspected_color):
                        cand_px = (float(x0) + float(blk.center[0]), float(y0) + float(blk.center[1]))
                except Exception:  # noqa: BLE001
                    cand_px = None
                if cand_px is None:
                    dets = detect_blocks(bgr, calib=self.calib, target_color=None)
                    if inspected_color is not None:
                        col_dets = [d for d in dets if d.color == inspected_color]
                        if col_dets:
                            dets = col_dets
                    if dets:
                        cx0, cy0 = w / 2.0, h / 2.0
                        nearest = min(dets, key=lambda d: math.hypot(d.u - cx0, d.v - cy0))
                        cand_px = (float(nearest.u), float(nearest.v))
                if cand_px is not None:
                    cand_proj = self.calib.pixel_to_plane_base(
                        cand_px[0], cand_px[1], w, h, tcp_pose, floor=self.floor, z_offset_m=self.h_c_m
                    )
                    if (
                        cand_proj is not None
                        and self.workspace.contains(cand_proj)
                        and math.hypot(float(cand_proj[0]) - ref_cx, float(cand_proj[1]) - ref_cy)
                        <= HOVER_VERDICT_MAX_CENTER_OFFSET_M
                    ):
                        center_px = cand_px
        if center_px is None:
            return None
        proj = self.calib.pixel_to_plane_base(
            center_px[0], center_px[1], w, h, tcp_pose, floor=self.floor, z_offset_m=self.h_c_m
        )
        if proj is None or not self.workspace.contains(proj):
            return None
        self._inspected_hover_xy = (float(proj[0]), float(proj[1]))
        self._inspected_hover_px = (float(center_px[0]), float(center_px[1]))
        return self._inspected_hover_xy

    def reset_drop_counts(self) -> None:
        self._kit_drop_count = 0
        self._reject_drop_count = 0

    def record_excluded_target(self, xy: Sequence[float] | None) -> None:
        """Exclude a failed (wall_clearance / descent_contact) XY target for the rest of this run (#162)."""
        if xy is None or len(xy) < 2:
            return
        try:
            px, py = float(xy[0]), float(xy[1])
        except (TypeError, ValueError):
            return
        if not (math.isfinite(px) and math.isfinite(py)):
            return
        if not any(math.hypot(px - ex, py - ey) <= 0.005 for ex, ey in self._excluded_targets_xy):
            self._excluded_targets_xy.append((px, py))

    def clear_excluded_targets(self) -> None:
        """Clear per-run failed target XY exclusions (called on run reset/start and after a rim-flip alters the bin)."""
        self._excluded_targets_xy.clear()

    def _invalidate_empty_jaw_ref(self, pose_name: str | None) -> None:
        """Invalidate a cached empty-jaw reference whenever picking/dropping/flipping changes that pose's scene (M8)."""
        if not pose_name:
            return
        self._empty_jaw_refs_by_pose.pop(str(pose_name), None)
        if self._empty_jaw_ref_pose == str(pose_name):
            self._empty_jaw_ref_bgr = None
            self._empty_jaw_ref_pose = None

    def reset_flip_state(self) -> None:
        """Clear persisted rim-flip landing preference, survey occupancy & failed-target exclusions (called on run reset/start)."""
        self._last_rim_flip_xy = None
        self._last_rim_flip_plan = None
        self._excluded_targets_xy.clear()
        self._last_survey_blocks = []
        self._last_grasp_hit_xy = None
        self._last_grasp_tcp_z_m = None
        self._last_grasp_floor_z_m = None
        self._last_flip_waypoints = []
        self._last_flip_plan_info = {}
        self._last_flip_pad_kind = None
        self._empty_jaw_refs_by_pose.clear()
        self._empty_jaw_ref_bgr = None
        self._empty_jaw_ref_pose = None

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

    def preopen_actual_mm(self, color: str | None = None, *, width_mm: float | None = None) -> float:
        """Desired physical pre-open ruler gap (mm) for `color` (or explicit `width_mm`), clamped to max calibrated gap."""
        base_w = self.grasp_width_mm_for_color(color) if width_mm is None else float(width_mm)
        raw = base_w + self.preopen_margin_mm
        max_gap = self.gripper_calib.max_calibrated_actual_mm
        if max_gap is not None:
            return min(raw, max_gap)
        return min(raw, 140.0)

    def preopen_command_m(self, color: str | None = None, *, width_mm: float | None = None) -> float:
        """Calibrated `gripper_move` command width (m) for pre-opening over a flat block of `color`."""
        return self.gripper_calib.command_m_for_actual_mm(self.preopen_actual_mm(color, width_mm=width_mm))

    def close_stop_actual_mm(self, color: str | None = None, *, width_mm: float | None = None) -> float:
        """Force-limited close-stop width (actual mm): max(w_block - 20.0, 15.0) (RS PRO 26.5/40.0, WTN 4 20.9 mm)."""
        w_blk = self.grasp_width_mm_for_color(color) if width_mm is None else float(width_mm)
        stop_mm = max(w_blk - CLOSE_STOP_BELOW_BLOCK_MM, MIN_CLOSE_STOP_ACTUAL_MM)
        return min(w_blk, stop_mm)

    def close_stop_command_m(self, color: str | None = None, *, width_mm: float | None = None) -> float:
        """Calibrated `gripper_move` command width (m) for partial close; falls back to `empty_close_m` if uncalibrated."""
        if not self.gripper_calib.has_width_map:
            return float(self.gripper_calib.empty_close_m)
        return self.gripper_calib.command_m_for_actual_mm(self.close_stop_actual_mm(color, width_mm=width_mm))

    @property
    def two_phase_close(self) -> bool:
        """Alias for ``use_two_phase_close`` (opt-in two-phase force-limited close, default False)."""
        return self.use_two_phase_close

    def close_force_for_grip(
        self,
        color: str | None = None,
        *,
        side: str | None = None,
        width_mm: float | None = None,
    ) -> float:
        """Force-limited close force (N) for the current grasp (Yubo 04:05 FINAL spec).

        When `use_two_phase_close=True`:
          - Wieland WTN 4 (`beige` / `grey` / `gray`): `close_force_wtn4_n` (default 50 N)
          - RS PRO long axis (`side == "long"` or `width_mm >= 55.0`): `close_force_long_n` (default 50 N)
          - RS PRO short axis (`blue` / `black` / default): `close_force_short_n` (default 60 N)
        When `use_two_phase_close=False`: returns `self.close_force_n` (default 40 N).
        """
        if not self.use_two_phase_close:
            return float(self.close_force_n)
        c = (color or "").strip().lower()
        if c in ("beige", "grey", "gray"):
            return float(self.close_force_wtn4_n)
        s = (side or "").strip().lower()
        if s == "long":
            return float(self.close_force_long_n)
        if s == "short":
            return float(self.close_force_short_n)
        if width_mm is not None and math.isfinite(float(width_mm)) and float(width_mm) >= 55.0:
            return float(self.close_force_long_n)
        return float(self.close_force_short_n)

    def two_phase_full_close_command_m(self) -> float:
        """Calibrated Phase-2 free-air full-close command width (m): `command_m_for_actual_mm(0.0)` (~0.0148 m)."""
        if self.gripper_calib.has_width_map:
            return float(self.gripper_calib.command_m_for_actual_mm(0.0))
        return float(self.gripper_calib.empty_close_m)

    def is_two_phase_width_held(self, reading_m: float | None) -> tuple[bool | None, str]:
        """Classify Phase-2 encoder width reading against `empty_close_m + two_phase_held_margin_m` (default +8 mm).

        Returns `(True, note)` when held (`reading_m > threshold`), `(False, note)` when closed empty
        (`reading_m <= threshold`), or `(None, note)` when unreadable/non-finite (caller MUST fail closed).
        """
        if reading_m is None:
            return None, "w=None"
        try:
            w = float(reading_m)
        except (TypeError, ValueError):
            return None, f"w={reading_m!r}"
        if not math.isfinite(w):
            return None, f"w={w!r}"
        thresh = float(self.gripper_calib.empty_close_m) + self.two_phase_held_margin_m
        if w > thresh:
            return True, f"held({w * 1000:.1f}mm>{thresh * 1000:.1f}mm)"
        return False, f"empty({w * 1000:.1f}mm<={thresh * 1000:.1f}mm)"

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
        44 mm (an upper bound) from 65 mm above the tips, the 2F-140's outer fingers 58 mm (measured 2026-12-13,
        forgis.tool.OUTER_FINGERS_FROM_AXIS_M) from 80 mm above them (forgis.tool.reach_below_m), each plus half the
        opening along the closing direction."""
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
        is added to the margins (the reaches are for a vertical tool); more than MAX_WALL_TILT_DEG is refused.

        Height-aware walls: the bin's walls slope OUT going up (floor.json source_bin.walls, touch_off.py rim), so
        each part of the tool is held against the walls AT ITS OWN HEIGHT, the lowest point it reaches, and a part
        counts when that lowest point, the tilt's dip included, is under the rim + 5 mm (see _bin_wall_clearance).
        Without usable measured walls this is the floor-level box at every height, exactly as before (parts counted
        by their height along the tool axis)."""
        ok, _margin, reason = self._bin_wall_clearance(x, y, z, opening_mm=opening_mm, quat=quat, color=color)
        return ok, reason

    MAX_WALL_TILT_DEG = 10.0   # the tool's tilt from straight down when any of it is under the source bin's rim.
                               # Not 20: the floor-box check (no measured walls) shifts the parts sideways but doesn't
                               # count parts that dip under the rim; above ~13 deg accepted poses put the 2F-140's
                               # outer fingers past the wall (final safety check of d7dade1). The height-aware check
                               # counts the dip (wall_check_levels) but keeps this limit. touch_off.py pose saves <= 10.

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
        """Return (ok, min_wall_margin_m, reason) using the exact `check_bin_wall_clearance` geometry (the same
        _bin_wall_clearance call: the same accept/refuse). margin: -1.0 when refused, inf without a source bin or with
        the fingertips over the rim, else the least slack (m) of any tool part to any wall at that part's height."""
        return self._bin_wall_clearance(x, y, z, opening_mm=opening_mm, quat=quat, color=color)

    def _bin_wall_height_ref(self) -> tuple[float, float] | None:
        """(bin floor z, rim height above it) that the height-aware wall check measures part heights from, or None:
        keep the floor-level box. None unless the walls' slopes were parsed (source_bin.walls), the bin floor and the
        rim top are measured, and the walls were measured with this bin floor and this fingertip length. The floor z
        is the HIGHEST the bin floor plane gets over the inner floor box (heights come out lower: walls less far out).
        """
        sb = self.floor.source_bin
        if sb is None or sb.wall_slopes is None or not sb.has_wall_top_z or not self.floor.has_bin_floor:
            return None
        if sb.fingertip_from_tool0_m is None or abs(sb.fingertip_from_tool0_m - _tool.FINGERTIP_FROM_TOOL0_M) > 1e-6:
            return None
        if (sb.bin_floor_measured is not None and self.floor.bin_floor_measured is not None
                and sb.bin_floor_measured != self.floor.bin_floor_measured):
            return None                                  # the bin floor was measured again after rim
        if sb.measured is not None and self.floor.bin_floor_measured is not None:
            cmp_ts = _compare_measured_timestamps(sb.measured, self.floor.bin_floor_measured)
            if cmp_ts is not None and cmp_ts < 0:
                return None                              # rim older than the bin floor (as _require_live_calibration)
        floor_z = max(self.floor.z_at(bx, by) for bx in (sb.x_min, sb.x_max) for by in (sb.y_min, sb.y_max))
        rim_h = float(sb.wall_top_z_m) - floor_z
        if not (math.isfinite(floor_z) and math.isfinite(rim_h)) or rim_h <= 0.0:
            return None
        return floor_z, rim_h

    def _bin_wall_clearance(
        self,
        x: float,
        y: float,
        z: float,
        *,
        opening_mm: float | None = None,
        quat: Sequence[float] | None = None,
        color: str | None = None,
    ) -> tuple[bool, float, str]:
        """(ok, min margin m, reason): THE bin wall check (check_bin_wall_clearance and _wall_clearance_margin_m).

        The tool is cut at its parts' lowest points (forgis.tool.TOOL_PARTS) that are under the rim + 5 mm, a part
        counting by its LOWEST point with the tilt's dip (wall_check_levels: tilted, the 2F-140's outer fingers dip
        under the rim on their low side while their bottom along the axis is still over it). Each level, from its
        bottom b up to the next level (the topmost: up to the rim + 5 mm, or its whole band when it only dips under),
        reaches as far as everything lower than its top (forgis.tool.reach_below_m, as gripper_wall_clearance_m: half
        the opening + reach + finger_pad_margin_m along the closing direction, reach + margin across it, plus the tilt's
        side offset: the tool axis' sideways shift over the highest point that can be under the rim). It must fit
        inside the inner floor box (x_min..y_max) moved OUT on each wall by how far that wall slopes out at the
        level's LOWEST point (BinFootprint.wall_out_m: tan(draft) * its height above the bin floor, at most the
        wall's lowest touch height; the wall only moves out going up, so a part's lowest point binds). That lowest
        point is taken low: tool_dip_above_tips_m (b * cos(tilt) above the closed tips minus the level's whole reach
        * sin(tilt)), minus the tips' FINGERTIP_UNCERTAINTY_M, over the highest point of the bin floor. Without usable
        measured walls (_bin_wall_height_ref None) there is one level with the whole tool against the floor-level
        box: exactly the old check (parts counted by their bottom along the axis, no dip; no slope credited either)."""
        sb = self.floor.source_bin
        if sb is None:
            return True, float("inf"), "no source_bin bounds in floor.json (workspace box only)"
        if quat is not None:
            R = quat_xyzw_to_rotmat(*[float(v) for v in quat])
            tips_z = float(z) + FINGERTIP_BELOW_TCP_M * float(R[2, 2])
        else:
            R, tips_z = None, float(z) - FINGERTIP_BELOW_TCP_M
        if tips_z >= sb.wall_top_z_m + _tool.RIM_TIPS_CLEARANCE_M:
            return True, float("inf"), "fingertips above bin wall top"
        below_rim = sb.wall_top_z_m + 0.005 - tips_z
        tilt = 0.0
        if R is not None:
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 2])))))
            if tilt > self.MAX_WALL_TILT_DEG:
                return False, -1.0, (f"tool tilted {tilt:.1f} deg from straight down with the fingertips under the "
                                     f"bin's rim (max {self.MAX_WALL_TILT_DEG:g} deg there)")
        ref = self._bin_wall_height_ref()
        open_half_m = 0.5 * (self.preopen_actual_mm(color) if opening_mm is None else float(opening_mm)) / 1000.0
        sin_t, cos_t = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
        if ref is None:
            levels, last_top, extent = [0.0], below_rim, below_rim   # the old check: the whole tool, one level
        else:
            if not (math.isfinite(below_rim) and math.isfinite(open_half_m)):
                return False, -1.0, (f"bin wall check: fingertips z {tips_z!r} m / opening {2000 * open_half_m!r} mm "
                                     "not finite")
            levels, last_top, extent = wall_check_levels(below_rim, open_half_m, sin_t, cos_t)
        side = 0.0                                 # the tool axis' sideways offset from the TCP over that height
        if R is not None:
            side = max(FINGERTIP_BELOW_TCP_M, extent - FINGERTIP_BELOW_TCP_M) * math.sin(math.radians(tilt))
        least = float("inf")                       # the least slack over every level and wall (when all fit)
        fail: tuple[float, str] | None = None      # (worst slack, reason) of the level that misses by the most
        for i, bottom in enumerate(levels):
            top = levels[i + 1] if i + 1 < len(levels) else last_top
            along, across = self.gripper_wall_clearance_m(opening_mm, below_rim_m=top, color=color)
            if R is None:
                mx = my = max(along, across)
            else:
                mx = along * abs(float(R[0, 0])) + across * abs(float(R[0, 1])) + side
                my = along * abs(float(R[1, 0])) + across * abs(float(R[1, 1])) + side
            out = (0.0, 0.0, 0.0, 0.0)
            where = ""
            if ref is not None:
                floor_z, rim_h = ref
                dip_h = tool_dip_above_tips_m(bottom, top, open_half_m, sin_t, cos_t)
                low_z = tips_z + dip_h - _tool.FINGERTIP_UNCERTAINTY_M
                h_floor = low_z - floor_z
                out = tuple(sb.wall_out_m(w, h_floor, rim_h) for w in BIN_WALL_NAMES)
                names = "/".join(p[3] for p in _tool.TOOL_PARTS if abs(float(p[0]) - bottom) < 1e-12)
                dips = ", tilted under the rim" if bottom >= below_rim > dip_h else ""
                where = (f" at the {names} ({bottom * 1000:.0f} mm above the tips{dips}, ~{h_floor * 1000:.0f} mm "
                         f"above the bin floor: walls {min(out) * 1000:.1f}-{max(out) * 1000:.1f} mm further out than "
                         f"at the floor)")
            lo_x, hi_x = (sb.x_min - out[0]) + mx, (sb.x_max + out[1]) - mx
            lo_y, hi_y = (sb.y_min - out[2]) + my, (sb.y_max + out[3]) - my
            slacks = (float(x) - lo_x, hi_x - float(x), float(y) - lo_y, hi_y - float(y))
            bad = [sl for sl in slacks if not sl >= 0.0]          # (NaN counts as bad)
            if not bad:
                least = min(least, min(slacks))
                continue
            worst_here = min(sl if math.isfinite(sl) else -float("inf") for sl in bad)
            if not (slacks[0] >= 0.0 and slacks[1] >= 0.0):      # x first, as BinFootprint.contains_with_margin
                why = f"x={float(x):.3f} m violates bin wall clearance [{lo_x:.3f}, {hi_x:.3f}]"
            else:
                why = f"y={float(y):.3f} m violates bin wall clearance [{lo_y:.3f}, {hi_y:.3f}]"
            if fail is None or worst_here < fail[0]:
                fail = (worst_here, why + where)
        if fail is not None:
            return False, -1.0, fail[1]
        return True, least, "inside bin with wall clearance"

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

    def select_grasp_plan(
        self,
        x: float,
        y: float,
        base_quat: Sequence[float],
        *,
        z: float | None = None,
        opening_mm: float | None = None,
        color: str | None = None,
        block_angle_deg: float | None = None,
        block_short_yaw_rad: float | None = None,
        current_wrist3_rad: float | None = None,
        home_wrist3_deg: float | None = None,
        allow_long_axis: bool = True,
        max_align_off_deg: float = MAX_ALIGN_OFF_DEG,
        prefer_side: str = "auto",
    ) -> tuple[GraspPlan | None, bool, str]:
        """Choose a pure level straight-down (`tilt = 0 deg`) grasp plan with wall clearance & wrist_3 guard.

        When `block_short_yaw_rad` (from 3D 4-corner base-XY deprojection) is supplied:
          - Square WTN 4 (`beige`/`grey`/`gray`, 40.9 x 40.7 mm): evaluates all 4 block-aligned axes at 0 deg
            first, then progressive `+-2..max_align_off_deg` (default 30 deg) with widened pre-open.
          - Rectangular RS PRO (`blue`/`black`/unknown, 60.0 x 46.5 mm): tries the 46.5 mm short axis FIRST
            (0 deg, then progressive `+-2..30 deg` with widened pre-open `w*cos(a) + L*sin(a) + preopen_margin`,
            capped safely at `max_calibrated_actual_mm`), then falls back to the 60.0 mm long axis (`close_stop=40 mm`,
            0 deg..30 deg) if `allow_long_axis=True` and short axis fails wall clearance.
          - Every candidate MUST pass `check_bin_wall_clearance` UNCHANGED and `|wrist_3 - home| <= 180 deg`, and
            have physical jaw opening wider than the rotated corner span by `>= 1.5 mm`.
          - NEVER falls back to a block-agnostic yaw — refuses fail-closed (`ok=False`) if no short or long
            candidate within `max_align_off_deg` clears walls.
        """
        q_base_arr = np.asarray([float(v) for v in base_quat], dtype=float)
        q_norm = float(np.linalg.norm(q_base_arr))
        if q_norm > 1e-12:
            q_base_arr = q_base_arr / q_norm
        R_base = quat_xyzw_to_rotmat(*[float(v) for v in q_base_arr])

        base_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -float(R_base[2, 2])))))
        if base_tilt_deg > self.MAX_WALL_TILT_DEG:
            return (
                None,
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
        max_cal = self.gripper_calib.max_calibrated_actual_mm
        max_open_mm = float(max_cal) if max_cal is not None else 140.0

        def _pick_best_from_yaws(
            yaws: Sequence[float],
            *,
            gz_eval: float,
            open_eval_mm: float,
            prefer_primary_count: int | None = None,
        ) -> tuple[list[float] | None, int, str]:
            best_q: list[float] | None = None
            best_idx = -1
            best_margin = -float("inf")
            best_tie = float("inf")
            best_abs_d = float("inf")
            best_primary = 1
            best_rsn = ""
            first_rsn = ""

            for idx, target_yaw in enumerate(yaws):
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
                    x, y, gz_eval, opening_mm=open_eval_mm, quat=q_list, color=color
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
                    best_idx = idx
                    best_margin = margin
                    best_tie = tie_metric
                    best_abs_d = abs_d
                    best_primary = is_prim
                    best_rsn = reason
            return best_q, best_idx, (best_rsn if best_q is not None else first_rsn)

        def _search_axis(
            axis_bases: Sequence[float],
            grip_w: float,
            other_w: float,
            side_label: str,
            *,
            prefer_primary_count: int | None = None,
        ) -> tuple[GraspPlan | None, str]:
            gz_eval = float(z) if z is not None else self.safe_grasp_z_m(x, y, width_mm=grip_w)
            close_stop = self.close_stop_actual_mm(color, width_mm=grip_w)
            max_deg = max(0.0, min(MAX_ALIGN_OFF_DEG, float(max_align_off_deg)))
            step_deg = max(1.0, float(GRASP_ALIGN_STEP_DEG))
            tiers: list[float] = [0.0]
            deg = step_deg
            while deg <= max_deg + 1e-9:
                tiers.append(deg)
                deg += step_deg
            if tiers[-1] < max_deg - 1e-6:
                tiers.append(max_deg)

            first_fail = ""
            for a_deg in tiers:
                a_rad = math.radians(a_deg)
                span_mm = grip_w * math.cos(a_rad) + other_w * abs(math.sin(a_rad))
                if opening_mm is not None and a_deg == 0.0 and side_label in ("short", "square"):
                    open_mm = min(float(opening_mm), max_open_mm)
                else:
                    if span_mm > max_open_mm - MIN_ALIGN_CORNER_CLEARANCE_MM:
                        if not first_fail:
                            first_fail = (
                                f"{side_label} grip at ±{a_deg:g} deg needs {span_mm:.1f} mm > "
                                f"max calibrated {max_open_mm:.1f} mm"
                            )
                        continue
                    open_mm = min(span_mm + self.preopen_margin_mm, max_open_mm)
                if a_deg == 0.0:
                    cand_yaws = [_wrap_pi(b) for b in axis_bases]
                    signed_map = [0.0 for _ in axis_bases]
                    prim_cnt = prefer_primary_count
                else:
                    cand_yaws = []
                    signed_map = []
                    for b in axis_bases:
                        cand_yaws.append(_wrap_pi(b + a_rad))
                        signed_map.append(a_deg)
                        cand_yaws.append(_wrap_pi(b - a_rad))
                        signed_map.append(-a_deg)
                    prim_cnt = prefer_primary_count * 2 if prefer_primary_count is not None else None
                q_hit, idx_hit, rsn_hit = _pick_best_from_yaws(
                    cand_yaws, gz_eval=gz_eval, open_eval_mm=open_mm, prefer_primary_count=prim_cnt
                )
                if not first_fail and rsn_hit:
                    first_fail = rsn_hit
                if q_hit is not None:
                    off_deg = signed_map[idx_hit] if 0 <= idx_hit < len(signed_map) else a_deg
                    note = (
                        f"{side_label} grip ({grip_w:.1f} mm, {off_deg:+.0f} deg off, preopen {open_mm:.1f} mm): {rsn_hit}"
                    )
                    return (
                        GraspPlan(
                            quat=q_hit,
                            grasp_width_mm=grip_w,
                            preopen_mm=open_mm,
                            close_stop_mm=close_stop,
                            grasp_z_m=gz_eval,
                            side=side_label,
                            align_off_deg=off_deg,
                            reason=note,
                        ),
                        note,
                    )
            return None, first_fail

        if block_short_yaw_rad is not None and math.isfinite(float(block_short_yaw_rad)):
            syaw = _wrap_pi(float(block_short_yaw_rad))
            short_w = self.grasp_width_mm_for_color(color)
            long_w = flat_grasp_long_mm(color)
            is_square = (color or "").strip().lower() in ("beige", "grey", "gray") or (long_w <= short_w + 5.0)
            if is_square:
                sq_bases = [syaw, _wrap_pi(syaw + math.pi), _wrap_pi(syaw + math.pi / 2.0), _wrap_pi(syaw - math.pi / 2.0)]
                plan_sq, rsn_sq = _search_axis(sq_bases, short_w, long_w, "square", prefer_primary_count=2)
                if plan_sq is not None:
                    return plan_sq, True, plan_sq.reason
                return None, False, f"block-aligned grasp refused: {rsn_sq}"

            short_bases = [syaw, _wrap_pi(syaw + math.pi)]
            long_bases = [_wrap_pi(syaw + math.pi / 2.0), _wrap_pi(syaw - math.pi / 2.0)]
            order: list[tuple[Sequence[float], float, float, str]] = []
            if prefer_side == "long" and allow_long_axis:
                order.append((long_bases, long_w, short_w, "long"))
                order.append((short_bases, short_w, long_w, "short"))
            else:
                order.append((short_bases, short_w, long_w, "short"))
                if allow_long_axis:
                    order.append((long_bases, long_w, short_w, "long"))

            fail_rsns: list[str] = []
            for bases, gw, ow, slabel in order:
                plan_c, rsn_c = _search_axis(bases, gw, ow, slabel)
                if plan_c is not None:
                    return plan_c, True, plan_c.reason
                if rsn_c:
                    fail_rsns.append(f"{slabel}: {rsn_c}")
            return None, False, f"block-aligned grasp refused ({'; '.join(fail_rsns) or 'wall clearance'})"

        # Legacy callers without 3D block_short_yaw_rad: level straight-down bin-long-axis + cardinal yaws.
        short_w = self.grasp_width_mm_for_color(color)
        open_leg = min(float(opening_mm) if opening_mm is not None else self.preopen_actual_mm(color), max_open_mm)
        gz_leg = float(z) if z is not None else self.safe_grasp_z_m(x, y, width_mm=short_w)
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

        q_leg, _, rsn_leg = _pick_best_from_yaws(legacy_yaws, gz_eval=gz_leg, open_eval_mm=open_leg)
        if q_leg is not None:
            return (
                GraspPlan(
                    quat=q_leg,
                    grasp_width_mm=short_w,
                    preopen_mm=open_leg,
                    close_stop_mm=self.close_stop_actual_mm(color, width_mm=short_w),
                    grasp_z_m=gz_leg,
                    side="legacy",
                    align_off_deg=0.0,
                    reason=rsn_leg,
                ),
                True,
                rsn_leg,
            )
        return None, False, rsn_leg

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
        allow_long_axis: bool = True,
        max_align_off_deg: float = MAX_ALIGN_OFF_DEG,
    ) -> tuple[list[float], bool, str]:
        """Choose a pure level straight-down (`tilt = 0 deg`) grasp quaternion via `select_grasp_plan`."""
        q_base_arr = np.asarray([float(v) for v in base_quat], dtype=float)
        q_norm = float(np.linalg.norm(q_base_arr))
        if q_norm > 1e-12:
            q_base_arr = q_base_arr / q_norm
        plan, ok, reason = self.select_grasp_plan(
            x,
            y,
            q_base_arr,
            z=z,
            opening_mm=opening_mm,
            color=color,
            block_angle_deg=block_angle_deg,
            block_short_yaw_rad=block_short_yaw_rad,
            current_wrist3_rad=current_wrist3_rad,
            home_wrist3_deg=home_wrist3_deg,
            allow_long_axis=allow_long_axis,
            max_align_off_deg=max_align_off_deg,
        )
        if ok and plan is not None:
            return plan.quat, True, reason
        return [float(v) for v in q_base_arr], False, reason

    def _calibrated_grasp_z_for_surface(self, surface_z: float, w_mm: float) -> float:
        """Calibrated flat-block grasp TCP z over `surface_z` compensating for 2F-140 kinematic-arc tip rise Δ(w).

        Keeps pink fingertips at `+2.5 mm` nominal over `surface_z` at `w_block` and `>= +5.0 mm` at `w_preopen`
        (so open descent always clears the 5.1/6.1 mm block top). With `w_close_stop = max(w_block - 20.0, 15.0)`
        at 40 N (live-proven 2026-12-13 00:36 + Yubo 00:41 sign-off), on an empty miss the soft pink foam tips
        flex slightly against the floor (-0.7 mm RS PRO short 26.5 mm, -1.7 mm RS PRO long 40.0 mm, -0.7 mm WTN 4
        20.9 mm) — acceptable at 40 N; every miss MUST trigger re-survey on the next cycle.
        """
        delta_w = self.gripper_calib.delta_m(w_mm)
        if self.gripper_calib.has_width_map:
            w_pre = w_mm + self.preopen_margin_mm
            max_cal = self.gripper_calib.max_calibrated_actual_mm
            if max_cal is not None:
                w_pre = min(w_pre, max_cal)
            delta_pre = self.gripper_calib.delta_m(w_pre)
            tcp_mid_block = surface_z + DEFAULT_MID_BLOCK_CONTACT_Z_M - delta_w + FINGERTIP_BELOW_TCP_M
            min_safe_pre = (
                surface_z
                + max(MIN_PREOPEN_DESCENT_FLOOR_CLEARANCE_M, self.min_floor_clearance_m)
                - delta_pre
                + FINGERTIP_BELOW_TCP_M
            )
            return max(self.workspace.z_min, tcp_mid_block, min_safe_pre)
        # Legacy / uncalibrated fallback: closed fingertips stay >= min_floor_clearance_m over the surface.
        tcp_from_formula = surface_z + self.h_c_m - delta_w + FINGERTIP_BELOW_TCP_M
        min_safe_closed = surface_z + self.min_floor_clearance_m + FINGERTIP_BELOW_TCP_M
        return max(self.workspace.z_min, tcp_from_formula, min_safe_closed)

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
          - Enforces open-descent floor clearance: tips at `w_preopen` >= floor_z + max(5.0 mm, min_floor_clearance_m).
          - Close-stop squeezes to `max(w_block - 20.0, 15.0)` at 40 N (RS PRO short 26.5 mm -> -0.7 mm soft-tip flex
            on miss; RS PRO long 40.0 mm -> -1.7 mm; WTN 4 beige 20.9 mm -> -0.7 mm; approved by Yubo 00:41). Because
            soft pink tips both squish to `close_stop` on a hit AND can stall wide on a floor miss, encoder width is
            NOT trusted for held/miss classification — wrist `cam2` (`verify_held_block_cam2`) verifies retention after
            lifting straight up to transit `safe_z`, and every miss clears targets for mandatory next-cycle re-survey.

        Over a raised staging platform (> 2 cm), uses `pad_top_z` (never raw bin floor / table!).
        When `gripper_calib` has no `width_map` (legacy/uncalibrated), retains the conservative closed-tip guard
        `floor_z + min_floor_clearance_m + FINGERTIP_BELOW_TCP_M`.
        """
        w_mm = self.grasp_width_mm_for_color(color) if width_mm is None else float(width_mm)
        if self._is_over_raised_platform(x, y):
            floor_z = max(self.staging_pad_z_m(), self.floor_under_m(x, y))
        else:
            floor_z = self.floor.z_at(x, y)
        return self._calibrated_grasp_z_for_surface(floor_z, w_mm)

    def safe_release_z_m(
        self,
        x: float = 0.0,
        y: float = 0.0,
        decision: RouteDecision = RouteDecision.KIT,
        release_tips_above_table_m: float | None = None,
        *,
        drop_index: int | None = None,
    ) -> float:
        """Safe straight-down release TCP z strictly above the kit tray (63 mm Small Box 8), reject box (63 mm Small Box 7), or raised staging platform.

        Places the closed pink fingertips (FINGERTIP_BELOW_TCP_M = 32 mm under the TCP) at:
          - KIT: `release_tips_above_table_m` (default 85 mm = +22 mm above Small Box 8 rim & any <= 60 mm standing
            block) + 6 mm per previously dropped kit block (`_kit_drop_count`),
          - REJECT: `reject_release_tips_above_table_m` (default 85 mm = +22 mm above the 63 mm Small Box 7 reject
            rim, PLAN.md §4 / sim/cell.yaml) + 6 mm per previously dropped reject block (`_reject_drop_count`),
        relative to `floor.table_z_m` (or `pad_top_z` when over a raised staging platform),
        while keeping closed fingertips >= floor_under_m(x, y) + min_floor_clearance_m and TCP >= workspace.z_min.
        """
        if release_tips_above_table_m is not None:
            tips_above = float(release_tips_above_table_m)
        elif decision == RouteDecision.KIT:
            idx = self._kit_drop_count if drop_index is None else max(0, int(drop_index))
            tips_above = self.release_tips_above_table_m + 0.006 * idx
        else:
            idx = self._reject_drop_count if drop_index is None else max(0, int(drop_index))
            tips_above = self.reject_release_tips_above_table_m + 0.006 * idx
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
        """Safe calibrated grasp TCP z over the open staging pad (same kinematic-arc mid-block formula as `safe_grasp_z_m`)."""
        w_mm = self.grasp_width_mm_for_color(color) if width_mm is None else float(width_mm)
        pad_z = max(self.staging_pad_z_m(), self.floor_under_m(x, y))
        return self._calibrated_grasp_z_for_surface(pad_z, w_mm)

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
        """Plan validated 85-125 deg (default 105 deg) tilt-release flip waypoints over the staging pad (PLAN.md §5.3).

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

    def look_at_staging_pad(
        self,
        stop_event: threading.Event,
        *,
        ref_bgr: np.ndarray | None = None,
        pad_half_m: float = STAGING_PAD_PUSH_HALF_M,
    ) -> tuple[str, tuple[float, float] | None, bytes]:
        """Photograph the staging pad from current pose and classify ('flat' | 'standing' | 'none', xy, jpeg).

        Guarded against empty or corrupt JPEG bytes (never raises OpenCV decode errors).
        """
        if self.cell is None:
            return "none", None, b""
        bgr, raw, st = self.capture_settled_cam2(stop_event)
        tcp = st.get("tcp_pose") if isinstance(st, dict) else None
        if bgr is None or not tcp or len(tcp) < 7:
            return "none", None, raw
        pad_xy = self.staging_pad_release_xy(tcp)
        kind, xy, _ = classify_pad_drop_bgr(
            bgr,
            self.calib,
            tcp,
            self.staging_pad_z_m(),
            pad_xy,
            ref_bgr=ref_bgr,
            pad_half_m=pad_half_m,
            source_bin=self.floor.source_bin,
        )
        return kind, xy, raw

    def plan_push_over_standing_block(
        self,
        flip_wps: Sequence[TiltFlipWaypoint],
        *,
        at_xy: Sequence[float] | None = None,
        push_height_m: float | None = None,
        avoid_xy: Sequence[float] | None = None,
        pad_half_m: float = STAGING_PAD_PUSH_HALF_M,
    ) -> dict[str, Any]:
        """Plan & strictly validate a closed-tip push-over for a block standing on its end after tilt-release.

        Pushes toward the horizontal projection of `-tool_z` at release (onto the closed face so the open face ends
        up UP) at `push_height_m` above the pad (default 0.030 m: solidly topples 40.7 mm WTN 4 & 46.5 mm RS PRO
        while clearing flat 6 mm blocks by 24 mm) at <= 0.02 m/s.

        Fails closed (raises ValueError) if:
          - `block_xy` is outside `pad_half_m` (<= 0.09 m) of `pad_xy` (e.g. a north bounce off the orange pad!)
          - Either `start`, midpoint, or `end` comes within < 18 cm of `avoid_xy` / blue reject box
          - Either `start`, midpoint, or `end` enters `source_bin` or leaves `self.workspace`
          - Closed fingertips would sit < `min_floor_clearance_m` (5 mm) above `floor_under_m` / `pad_z`
        """
        rel = next((w for w in flip_wps if w.name == "release_tilted"), None)
        up = next((w for w in flip_wps if w.name == "restore_vertical"), None)
        if rel is None or up is None:
            raise ValueError("flip_wps must contain both 'release_tilted' and 'restore_vertical' waypoints")

        R_rel = quat_xyzw_to_rotmat(*rel.quat)
        u_raw = -R_rel[:2, 2]
        u_norm = float(np.linalg.norm(u_raw))
        if u_norm < 1e-6:
            raise ValueError("release_tilted orientation has near-vertical tool_z; cannot determine push direction")
        u = u_raw / u_norm

        pad_xy = self.staging_pad_release_xy(up.xyz)
        if at_xy is not None:
            bxy = (float(at_xy[0]), float(at_xy[1]))
            if not (math.isfinite(bxy[0]) and math.isfinite(bxy[1])):
                raise ValueError(f"at_xy must be 2 finite coordinates, got {at_xy!r}")
        else:
            bxy = (float(rel.tips_xyz[0]), float(rel.tips_xyz[1]))

        if max(abs(bxy[0] - pad_xy[0]), abs(bxy[1] - pad_xy[1])) > float(pad_half_m) + 1e-9:
            raise ValueError(
                f"refused push-over: block at {[round(v, 3) for v in bxy]} is outside staging pad "
                f"half-width {float(pad_half_m):.3f} m around {[round(v, 3) for v in pad_xy]}"
            )

        push_h = self.push_over_height_m if push_height_m is None else float(push_height_m)
        if not (math.isfinite(push_h) and self.min_floor_clearance_m <= push_h <= 0.08):
            raise ValueError(
                f"push_height_m must be in [{self.min_floor_clearance_m}, 0.08] m, got {push_h!r}"
            )

        pad_z = self.staging_pad_z_m()
        push_tcp_z = pad_z + push_h + FINGERTIP_BELOW_TCP_M
        high_z = max(float(up.xyz[2]), self._effective_transit_z_m())
        block_arr = np.array(bxy, dtype=np.float64)
        start = block_arr - PUSH_OVER_BACK_M * u
        end = block_arr + PUSH_OVER_FORWARD_M * u
        mid = 0.5 * (start + end)

        avoid_pt = self._resolve_flip_avoid_xy(pad_xy[0], pad_xy[1], avoid_xy=avoid_xy)
        sb = self.floor.source_bin
        for tag, pt_xy in (("start", start), ("mid", mid), ("end", end)):
            px_i, py_i = float(pt_xy[0]), float(pt_xy[1])
            for z_lbl, z_val in (("push", push_tcp_z), ("high", high_z)):
                if not self.workspace.contains((px_i, py_i, z_val)):
                    raise ValueError(
                        f"refused push-over: {tag} {z_lbl} {[round(px_i, 3), round(py_i, 3), round(z_val, 3)]} "
                        f"outside safe workspace {self.workspace}"
                    )
            if sb is not None and sb.contains(px_i, py_i):
                raise ValueError(
                    f"refused push-over: {tag} {[round(px_i, 3), round(py_i, 3)]} enters source_bin footprint"
                )
            if avoid_pt is not None:
                d_av = math.hypot(px_i - avoid_pt[0], py_i - avoid_pt[1])
                if d_av < PUSH_OVER_REJECT_CLEARANCE_M - 1e-6:
                    raise ValueError(
                        f"refused push-over: {tag} {[round(px_i, 3), round(py_i, 3)]} is only {d_av * 100:.1f} cm "
                        f"from reject box {[round(v, 3) for v in avoid_pt]} (< {PUSH_OVER_REJECT_CLEARANCE_M * 100:.0f} cm)"
                    )
            tips_z_here = push_tcp_z - FINGERTIP_BELOW_TCP_M
            floor_here = max(self.floor_under_m(px_i, py_i), pad_z)
            if tips_z_here < floor_here + self.min_floor_clearance_m - 1e-9:
                raise ValueError(
                    f"refused push-over: {tag} tips z={tips_z_here:.4f} m < floor+clearance "
                    f"{floor_here + self.min_floor_clearance_m:.4f} m"
                )

        push_speed = min(self.move_l_speed, MAX_PUSH_OVER_SPEED_M_S)
        quat = [float(v) for v in up.quat]
        return {
            "u": [float(u[0]), float(u[1])],
            "block_xy": [float(bxy[0]), float(bxy[1])],
            "start_xy": [float(start[0]), float(start[1])],
            "end_xy": [float(end[0]), float(end[1])],
            "push_tcp_z": float(push_tcp_z),
            "high_z": float(high_z),
            "push_height_m": float(push_h),
            "push_speed_m_s": float(push_speed),
            "quat": quat,
            "waypoints": [
                ("P2", [float(start[0]), float(start[1]), high_z], None, None),
                ("P3", [float(start[0]), float(start[1]), push_tcp_z], "down", None),
                ("P4", [float(end[0]), float(end[1]), push_tcp_z], None, push_speed),
                ("P5", [float(end[0]), float(end[1]), high_z], "up", None),
            ],
        }

    def push_over_standing_block(
        self,
        flip_wps: Sequence[TiltFlipWaypoint],
        stop_event: threading.Event,
        *,
        at_xy: Sequence[float] | None = None,
        push_height_m: float | None = None,
        avoid_xy: Sequence[float] | None = None,
        pad_half_m: float = STAGING_PAD_PUSH_HALF_M,
        should_stop: Callable[[], bool] | None = None,
        step_hook: Callable[[str, list[float] | None], bool] | None = None,
        reopen_after: bool = True,
    ) -> bool:
        """Safely close tips and push a standing block over onto its closed face (leaving open face UP).

        Enforces live calibration + wrist_3 cable guard + `plan_push_over_standing_block` (PAD_HALF <= 9 cm,
        reject_box >= 18 cm, outside source_bin, inside workspace, >= 5 mm floor guard, <= 2 cm/s contact push).
        """
        self._check_not_stopped(stop_event)
        if should_stop is not None and bool(should_stop()):
            raise RuntimeError("stopped by operator")
        calib_err = self._require_live_calibration()
        if calib_err:
            raise ValueError(calib_err)
        if not self.dry_run_motions and self.cell is not None:
            st = self.cell.state()
            if st.get("mode") != "ready":
                raise RuntimeError(f"arm not ready before push-over ({st.get('mode')})")
            w3_err = self.check_wrist3_cable_guard(st)
            if w3_err:
                raise ValueError(w3_err)

        plan = self.plan_push_over_standing_block(
            flip_wps,
            at_xy=at_xy,
            push_height_m=push_height_m,
            avoid_xy=avoid_xy,
            pad_half_m=pad_half_m,
        )

        if step_hook is not None and not step_hook("P1", None):
            return False
        self._check_not_stopped(stop_event)
        if self.dry_run_motions:
            self._planned_motions.append(
                f"dry-run: gripper_move(close={self.gripper_calib.empty_close_m:.4f} m, force={self.gripper_force_n}) (push-over)"
            )
        elif self.cell is not None:
            self.cell.gripper_move(self.gripper_calib.empty_close_m, self.gripper_force_n)
            if self.settle_s > 0.0:
                time.sleep(min(PUSH_OVER_CLOSE_SETTLE_S, max(self.settle_s, 0.2)))

        quat = plan["quat"]
        for tag, xyz, mono, spd in plan["waypoints"]:
            if step_hook is not None and not step_hook(tag, xyz):
                return False
            self._safe_move_l(
                xyz,
                quat,
                stop_event,
                speed=spd,
                check_walls=False,
                monotonic_z_dir=mono,
                label=f"push:{tag}",
                should_stop=should_stop,
            )

        if reopen_after:
            self._check_not_stopped(stop_event)
            if self.dry_run_motions:
                self._planned_motions.append("dry-run: gripper_open() (post push-over)")
            elif self.cell is not None:
                self.cell.gripper_open()
        return True

    def _reopen_threshold_m(
        self,
        color: str | None = None,
        *,
        width_mm: float | None = None,
        preopen_mm: float | None = None,
    ) -> float:
        """Minimum gripper_state width (m) proving the gripper reopened after release (handles beige 54.9 mm & long 60 mm)."""
        if self.gripper_calib.has_width_map:
            flat_w = self.grasp_width_mm_for_color(color) if width_mm is None else float(width_mm)
            target_open = (
                self.preopen_actual_mm(color, width_mm=flat_w) if preopen_mm is None else float(preopen_mm)
            )
            min_actual = min(flat_w + 4.0, max(flat_w + 1.0, target_open - 2.0))
            thresh_m = self.gripper_calib.reading_m_for_actual_mm(min_actual)
            if flat_w <= FLAT_GRASP_WIDTH_RS_PRO_MM + 1e-6:
                return min(0.08, thresh_m)
            return thresh_m
        return 0.08

    def plan_rim_ledge_flip(
        self,
        *,
        rim_wall: str | None = None,
        color: str | None = None,
        width_mm: float | None = None,
        x_m: float | None = None,
        y_m: float | None = None,
        inset_m: float | None = None,
        rim_clearance_m: float | None = None,
        inner_edge_offset_m: float | None = None,
        pre_descend_offset_m: float | None = None,
        occupied_xy: Sequence[Sequence[float]] | None = None,
        exclude_xy: Sequence[float] | None = None,
        q_start: Sequence[float] | None = None,
        start_tcp: Sequence[float] | None = None,
        current_wrist3_rad: float | None = None,
        grasp_tcp_z_m: float | None = None,
        grasp_floor_z_m: float | None = None,
        home_wrist3_deg: float | None = None,
        require_fk: bool = False,
    ) -> RimLedgeFlipPlan:
        """Plan a pure-vertical (0 deg tilt) Rim Ledge Flip over source_bin's 'near', 'east', or 'west' wall.

        - Dynamically computes wall edge & angle from `self.floor.source_bin` (`wall_lines` / `x_min`/`x_max`/`y_min`).
        - Fails closed if `source_bin` or `wall_top_z_m` is missing/uncalibrated (or `q_start` missing when `require_fk`).
        - Checks landing-zone occupancy (`occupied_xy` or `self._last_survey_blocks` minus `exclude_xy`) and shifts
          along the rim to the clearest corner-safe candidate (`(0.24, 0.20, 0.28)` for near; `(0.590, 0.555, 0.625)`
          for east/west, all clamped >= 6 cm inside bin corners).
        - Aligns `tool_x` (jaw-closing axis) ALONG the rim wall so the held block's long axis (`tool_y`) points
          perpendicular INTO the bin, choosing the home-nearest `wrist_3` branch within ±180 deg.
        - Targets `release_tcp_z = wall_top_z + 0.005 + FINGERTIP_BELOW_TCP_M - delta_m(w_block)` (verifying both
          held tips and open tips at `preopen_mm` clear `wall_top_z + >= 5 mm`).
        - When `q_start` is provided or `require_fk=True`, validates all 4 segments (`transit_over_rim`,
          `pre_descend`, `release_over_rim`, `post_release_lift`) with exact UR12e IK + `forgis.fk` clearances.
        """
        wall = self.rim_wall if rim_wall is None else str(rim_wall)
        if wall not in VALID_RIM_WALLS:
            raise ValueError(f"rim_wall must be in {VALID_RIM_WALLS}, got {wall!r}")
        eff_inset = self.rim_flip_config.wall_inward_m if inset_m is None else _finite_float(inset_m, "inset_m")
        eff_clr = self.rim_flip_config.rim_clearance_m if rim_clearance_m is None else _finite_float(rim_clearance_m, "rim_clearance_m")
        if eff_clr < self.min_floor_clearance_m - 1e-9:
            raise ValueError(
                f"rim_clearance_m must be >= min_floor_clearance_m ({self.min_floor_clearance_m}), got {eff_clr!r}"
            )
        eff_edge_off = (
            self.rim_flip_config.inner_edge_offset_m
            if inner_edge_offset_m is None
            else _finite_float(inner_edge_offset_m, "inner_edge_offset_m")
        )
        eff_pre_off = (
            self.rim_flip_config.pre_descend_offset_m
            if pre_descend_offset_m is None
            else _finite_float(pre_descend_offset_m, "pre_descend_offset_m")
        )
        if eff_pre_off <= 0.0:
            raise ValueError(f"pre_descend_offset_m must be > 0, got {eff_pre_off!r}")

        sb = self.floor.source_bin
        if sb is None:
            raise ValueError(
                "refused rim ledge flip: floor.json missing measured source_bin bounds (run scripts/touch_off.py rim)"
            )
        if not sb.has_wall_top_z:
            raise ValueError(
                "refused rim ledge flip: floor.json source_bin missing measured wall_top_z_m "
                "(run scripts/touch_off.py rim)"
            )

        # Build clean list of occupied XY points (excluding the just-picked block's own floor position)
        raw_occ = self._last_survey_blocks if occupied_xy is None else occupied_xy
        excl: tuple[float, float] | None = None
        if exclude_xy is not None:
            excl = (_finite_float(exclude_xy[0], "exclude_xy[0]"), _finite_float(exclude_xy[1], "exclude_xy[1]"))
        elif self._target_xyz is not None:
            excl = (float(self._target_xyz[0]), float(self._target_xyz[1]))
        occ_pts: list[tuple[float, float]] = []
        for pt in raw_occ:
            if len(pt) < 2:
                continue
            bx, by = float(pt[0]), float(pt[1])
            if not (math.isfinite(bx) and math.isfinite(by)):
                continue
            if excl is not None and math.hypot(bx - excl[0], by - excl[1]) <= 0.025:
                continue
            occ_pts.append((bx, by))

        # Choose clearest corner-safe target along the requested rim wall
        if wall == "near":
            x_lo = float(sb.x_min) + RIM_FLIP_CORNER_MARGIN_M
            x_hi = float(sb.x_max) - RIM_FLIP_CORNER_MARGIN_M
            if x_lo > x_hi + 1e-9:
                raise ValueError(
                    f"refused rim ledge flip: source_bin X span [{sb.x_min:.3f}, {sb.x_max:.3f}] "
                    f"too narrow for {RIM_FLIP_CORNER_MARGIN_M * 100:.0f} cm corner margin"
                )
            if x_m is not None:
                cand_xs = [min(x_hi, max(x_lo, _finite_float(x_m, "x_m")))]
            else:
                cand_xs = [cx for cx in RIM_FLIP_NEAR_CANDIDATE_XS_M if x_lo - 1e-9 <= cx <= x_hi + 1e-9]
                if not cand_xs:
                    mid_x = 0.5 * (float(sb.x_min) + float(sb.x_max))
                    cand_xs = list(
                        dict.fromkeys(
                            min(x_hi, max(x_lo, v))
                            for v in (mid_x, mid_x - 0.04, mid_x + 0.04)
                        )
                    )
            best_key: tuple[int, float, int] | None = None
            best_geom: tuple[float, float, float, float | None, tuple[float, float], int] | None = None
            for pref_idx, cx in enumerate(cand_xs):
                y_in = sb.near_wall_inner_edge_y(cx, inner_edge_offset_m=eff_edge_off)
                tx, ty = cx, y_in + eff_inset
                land = (cx, y_in + RIM_FLIP_NEAR_LANDING_INWARD_M)
                occ_cnt = sum(
                    1
                    for bx, by in occ_pts
                    if abs(bx - cx) <= RIM_FLIP_OCCUPANCY_HALF_ALONG_M
                    and y_in <= by <= (y_in + RIM_FLIP_NEAR_OCCUPANCY_DEPTH_M)
                )
                min_d = min((math.hypot(bx - land[0], by - land[1]) for bx, by in occ_pts), default=float("inf"))
                key = (0, 0.0, pref_idx) if occ_cnt == 0 else (occ_cnt, -min_d, pref_idx)
                if best_key is None or key < best_key:
                    best_key = key
                    best_geom = (tx, ty, y_in, y_in, land, occ_cnt)
            assert best_geom is not None
            x_tgt, y_tgt, edge_coord, y_inner_opt, landing_xy, occ_count = best_geom
            theta_wall = sb.near_wall_angle_rad()
        else:
            y_lo = float(sb.y_min) + RIM_FLIP_CORNER_MARGIN_M
            y_hi = float(sb.y_max) - RIM_FLIP_CORNER_MARGIN_M
            if y_lo > y_hi + 1e-9:
                raise ValueError(
                    f"refused rim ledge flip: source_bin Y span [{sb.y_min:.3f}, {sb.y_max:.3f}] "
                    f"too narrow for {RIM_FLIP_CORNER_MARGIN_M * 100:.0f} cm corner margin"
                )
            if y_m is not None:
                cand_ys = [min(y_hi, max(y_lo, _finite_float(y_m, "y_m")))]
            else:
                cand_ys = [cy for cy in RIM_FLIP_SIDE_CANDIDATE_YS_M if y_lo - 1e-9 <= cy <= y_hi + 1e-9]
                if not cand_ys:
                    mid_y = 0.5 * (float(sb.y_min) + float(sb.y_max))
                    cand_ys = list(
                        dict.fromkeys(
                            min(y_hi, max(y_lo, v))
                            for v in (mid_y, mid_y - 0.035, mid_y + 0.035)
                        )
                    )
            if wall == "east":
                inward_sign = -1.0
                theta_wall = sb.east_wall_angle_rad()
            else:
                inward_sign = +1.0
                theta_wall = sb.west_wall_angle_rad()
            best_key = None
            best_geom = None
            for pref_idx, cy in enumerate(cand_ys):
                x_edge = (
                    sb.east_wall_inner_edge_x(cy, inner_edge_offset_m=eff_edge_off)
                    if wall == "east"
                    else sb.west_wall_inner_edge_x(cy, inner_edge_offset_m=eff_edge_off)
                )
                tx, ty = x_edge + inward_sign * eff_inset, cy
                land = (x_edge + inward_sign * RIM_FLIP_SIDE_LANDING_INWARD_M, cy)
                if wall == "east":
                    occ_cnt = sum(
                        1
                        for bx, by in occ_pts
                        if (x_edge - RIM_FLIP_SIDE_OCCUPANCY_DEPTH_M) <= bx <= x_edge
                        and abs(by - cy) <= RIM_FLIP_OCCUPANCY_HALF_ALONG_M
                    )
                else:
                    occ_cnt = sum(
                        1
                        for bx, by in occ_pts
                        if x_edge <= bx <= (x_edge + RIM_FLIP_SIDE_OCCUPANCY_DEPTH_M)
                        and abs(by - cy) <= RIM_FLIP_OCCUPANCY_HALF_ALONG_M
                    )
                min_d = min((math.hypot(bx - land[0], by - land[1]) for bx, by in occ_pts), default=float("inf"))
                key = (0, 0.0, pref_idx) if occ_cnt == 0 else (occ_cnt, -min_d, pref_idx)
                if best_key is None or key < best_key:
                    best_key = key
                    best_geom = (tx, ty, x_edge, None, land, occ_cnt)
            assert best_geom is not None
            x_tgt, y_tgt, edge_coord, y_inner_opt, landing_xy, occ_count = best_geom

        # Compute release TCP Z (measured grasp offset + > 10 mm sanity refusal when available;
        # falls back to calibrated 0.032 - delta(w_block) for standalone bench calls).
        w_blk = self.grasp_width_mm_for_color(color) if width_mm is None else _finite_float(width_mm, "width_mm")
        if width_mm is None:
            preopen_mm = self.preopen_actual_mm(color)
        else:
            max_gap = self.gripper_calib.max_calibrated_actual_mm
            preopen_mm = min(w_blk + self.preopen_margin_mm, max_gap if max_gap is not None else 140.0)
        delta_blk = self.gripper_calib.delta_m(w_blk)
        delta_pre = self.gripper_calib.delta_m(preopen_mm)
        wall_top_z = float(sb.wall_top_z_m)
        floor_here = self.floor_under_m(x_tgt, y_tgt)

        used_measured_offset = False
        if grasp_tcp_z_m is not None:
            g_tcp_z = _finite_float(grasp_tcp_z_m, "grasp_tcp_z_m")
            g_floor_z = (
                _finite_float(grasp_floor_z_m, "grasp_floor_z_m")
                if grasp_floor_z_m is not None
                else (
                    self._last_grasp_floor_z_m
                    if self._last_grasp_floor_z_m is not None
                    else float(self.floor.bin_floor_z_m)
                )
            )
            planned_grasp_z = self._calibrated_grasp_z_for_surface(g_floor_z, w_blk)
            if abs(g_tcp_z - planned_grasp_z) > 0.010:
                raise ValueError(
                    f"refused rim ledge flip ({wall}): measured grasp_tcp_z={g_tcp_z:.4f} m differs from "
                    f"planned grasp_z={planned_grasp_z:.4f} m by {(g_tcp_z - planned_grasp_z) * 1000:+.1f} mm (> 10 mm)"
                )
            rel_z_blk = wall_top_z + eff_clr + (g_tcp_z - g_floor_z)
            used_measured_offset = True
        else:
            rel_z_blk = wall_top_z + eff_clr + FINGERTIP_BELOW_TCP_M - delta_blk
        rel_z_open = wall_top_z + eff_clr + FINGERTIP_BELOW_TCP_M - delta_pre
        min_floor_z = floor_here + self.min_floor_clearance_m + FINGERTIP_BELOW_TCP_M
        release_tcp_z = max(self.workspace.z_min, rel_z_blk, rel_z_open, min_floor_z)
        held_tips_above_rim = (release_tcp_z - FINGERTIP_BELOW_TCP_M + delta_blk) - wall_top_z
        open_tips_above_rim = (release_tcp_z - FINGERTIP_BELOW_TCP_M + delta_pre) - wall_top_z
        pre_descend_z = release_tcp_z + eff_pre_off
        transit_z = max(
            self._effective_transit_z_m(),
            wall_top_z + RIM_FLIP_TRANSIT_CLEARANCE_M + FINGERTIP_BELOW_TCP_M,
            pre_descend_z + 0.02,
        )

        for z_name, z_val in (("transit", transit_z), ("pre_descend", pre_descend_z), ("release", release_tcp_z)):
            if not self.workspace.contains([x_tgt, y_tgt, z_val]):
                raise ValueError(
                    f"refused rim ledge flip ({wall}): {z_name} target "
                    f"[{x_tgt:.4f}, {y_tgt:.4f}, {z_val:.4f}] outside safe workspace {self.workspace}"
                )

        # Build the two pure-vertical (0 deg tilt) wall-aligned orientations {theta_wall, theta_wall + pi}.
        # Order/select by predicted wrist_3 nearest HOME_WRIST3 (NEVER nearest tool_x, which winds up on 90 deg ties!).
        def _wrap_pi(rad: float) -> float:
            return (rad + math.pi) % (2.0 * math.pi) - math.pi

        home_w3_deg = _load_home_wrist3_deg() if home_wrist3_deg is None else float(home_wrist3_deg)
        w3_now_rad: float | None = None
        tool_yaw_now_rad: float | None = None
        if q_start is not None:
            q0_tmp = np.asarray([float(v) for v in q_start], dtype=np.float64)
            if q0_tmp.shape == (6,) and np.all(np.isfinite(q0_tmp)):
                from forgis import fk as _fk_yaw

                T_now_yaw = _fk_yaw.fk(q0_tmp)
                w3_now_rad = float(q0_tmp[5])
                tool_yaw_now_rad = math.atan2(float(T_now_yaw[1, 0]), float(T_now_yaw[0, 0]))
        elif current_wrist3_rad is not None and math.isfinite(float(current_wrist3_rad)):
            w3_now_rad = float(current_wrist3_rad)
            if start_tcp is not None and len(start_tcp) >= 7:
                R_st = quat_xyzw_to_rotmat(*[float(v) for v in start_tcp[3:7]])
                tool_yaw_now_rad = math.atan2(float(R_st[1, 0]), float(R_st[0, 0]))

        cand_quats: list[tuple[float, float, float | None, tuple[float, float, float, float], np.ndarray]] = []
        tz = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        for sign, th_c in ((+1.0, theta_wall), (-1.0, theta_wall + math.pi)):
            tx = np.array([math.cos(th_c), math.sin(th_c), 0.0], dtype=np.float64)
            ty = np.cross(tz, tx)
            R_c = np.column_stack([tx, ty, tz])
            q_c = tuple(float(v) for v in _R_to_quat_xyzw(R_c))
            if w3_now_rad is not None and tool_yaw_now_rad is not None:
                pred_w3_deg: float | None = math.degrees(w3_now_rad - _wrap_pi(th_c - tool_yaw_now_rad))
                pred_dist = abs(pred_w3_deg - home_w3_deg)
            else:
                pred_w3_deg = None
                pred_dist = 0.0 if sign > 0 else 1.0
            cand_quats.append((pred_dist, sign, pred_w3_deg, q_c, R_c))
        cand_quats.sort(key=lambda item: item[0])

        fk_verified = False
        chosen_quat: tuple[float, float, float, float] | None = None
        chosen_w3_deg: float | None = None
        min_tip_clr = float("inf")
        min_body_clr = float("inf")
        min_cam_clr = float("inf")
        min_arm_clr = float("inf")
        max_drift = 0.0

        if require_fk and q_start is None:
            raise ValueError("plan_rim_ledge_flip(require_fk=True) requires 6-DOF q_start joints")

        if q_start is not None:
            q0 = np.asarray([float(v) for v in q_start], dtype=np.float64)
            if q0.shape != (6,) or not np.all(np.isfinite(q0)):
                raise ValueError(f"plan_rim_ledge_flip requires 6 finite q_start joints, got {q_start!r}")
            w3_start_err = self.check_wrist3_cable_guard(q0, home_wrist3_deg=home_w3_deg)
            if w3_start_err:
                raise ValueError(w3_start_err)
            w3_start_deg = math.degrees(float(q0[5]))
            cur_dist_home = abs(w3_start_deg - home_w3_deg)

            from forgis import fk
            from forgis.ik_move import plan_segmented_ik_path

            fk_floor = self._fk_floor_arg()
            ws_x = (min(self.workspace.x_min, -0.55), max(self.workspace.x_max, 0.90))
            eff_tip_floor = max(0.005, self.min_floor_clearance_m)
            eff_tip_rise = min(0.013, max(0.0, delta_blk)) if self.gripper_calib.has_width_map else 0.0
            eff_open_rise = min(0.013, max(0.0, delta_pre)) if self.gripper_calib.has_width_map else 0.0

            best_branch_key: tuple[float, float] | None = None
            errors: list[str] = []
            for _pred_dist, sign, _pred_w3, q_c, _ in cand_quats:
                try:
                    p1 = plan_segmented_ik_path(
                        q0,
                        [x_tgt, y_tgt, transit_z, *q_c],
                        floor=fk_floor,
                        min_fingertip_floor_m=eff_tip_floor,
                        workspace_x_m=ws_x,
                        gripper_tip_rise_m=eff_tip_rise,
                    )
                    q1 = p1.joint_waypoints[-1]
                    p2 = plan_segmented_ik_path(
                        q1,
                        [x_tgt, y_tgt, pre_descend_z, *q_c],
                        floor=fk_floor,
                        monotonic_z_dir="down",
                        min_fingertip_floor_m=eff_tip_floor,
                        workspace_x_m=ws_x,
                        gripper_tip_rise_m=eff_tip_rise,
                    )
                    q2 = p2.joint_waypoints[-1]
                    p3 = plan_segmented_ik_path(
                        q2,
                        [x_tgt, y_tgt, release_tcp_z, *q_c],
                        floor=fk_floor,
                        monotonic_z_dir="down",
                        min_fingertip_floor_m=eff_tip_floor,
                        workspace_x_m=ws_x,
                        gripper_tip_rise_m=eff_tip_rise,
                    )
                    q3 = p3.joint_waypoints[-1]
                    p4 = plan_segmented_ik_path(
                        q3,
                        [x_tgt, y_tgt, transit_z, *q_c],
                        floor=fk_floor,
                        monotonic_z_dir="up",
                        min_fingertip_floor_m=eff_tip_floor,
                        workspace_x_m=ws_x,
                        gripper_tip_rise_m=eff_open_rise,
                    )
                    all_q = np.vstack([p1.sampled_joints, p2.sampled_joints, p3.sampled_joints, p4.sampled_joints])
                    w3_rel_deg = math.degrees(float(q3[5]))
                    dist_home = abs(w3_rel_deg - home_w3_deg)
                    max_w3_home = max(abs(math.degrees(float(row[5])) - home_w3_deg) for row in all_q)
                    if dist_home > MAX_WRIST3_GRASP_FROM_HOME_DEG + 1e-6 and dist_home >= cur_dist_home - 1e-6:
                        errors.append(
                            f"sign={sign:+.0f}: wrist_3={w3_rel_deg:+.1f} deg exceeds ±{MAX_WRIST3_GRASP_FROM_HOME_DEG:g} deg from home"
                        )
                        continue
                    if max_w3_home > MAX_WRIST3_FROM_HOME_DEG + 1e-6 and max_w3_home > cur_dist_home + 1e-6:
                        errors.append(
                            f"sign={sign:+.0f}: path wrist_3 offset {max_w3_home:.1f} deg exceeds ±{MAX_WRIST3_FROM_HOME_DEG:g} deg"
                        )
                        continue
                    if self._has_raised_platform():
                        ok_plat, _, msg_plat = self.check_platform_transit_clear_joints(q0, all_q)
                        if not ok_plat:
                            errors.append(f"sign={sign:+.0f}: raised platform keep-out ({msg_plat})")
                            continue

                    b_tip = float("inf")
                    b_body = float("inf")
                    b_cam = float("inf")
                    b_arm = float("inf")
                    for row in all_q:
                        pts = fk.link_points(row)
                        fz_tip = self.floor_under_m(float(pts["fingertips"][0]), float(pts["fingertips"][1]))
                        b_tip = min(b_tip, float(pts["fingertips"][2]) - fz_tip)
                        fz_body = self.floor_under_m(float(pts["gripper_body"][0]), float(pts["gripper_body"][1]))
                        b_body = min(b_body, float(pts["gripper_body"][2]) - fz_body - _GRIPPER_BODY_RADIUS_M)
                        fz_cam = self.floor_under_m(float(pts["camera"][0]), float(pts["camera"][1]))
                        b_cam = min(b_cam, float(pts["camera"][2]) - fz_cam - _CAMERA_RADIUS_M)
                        for lname in ("elbow", "wrist_1", "wrist_2", "wrist_3"):
                            fz_l = self.floor_under_m(float(pts[lname][0]), float(pts[lname][1]))
                            b_arm = min(b_arm, float(pts[lname][2]) - fz_l - _ARM_LINK_RADIUS_M)
                    b_drift = max(float(p.max_pos_err_m) for p in (p1, p2, p3, p4))

                    b_key = (dist_home, abs(w3_rel_deg - w3_start_deg))
                    if best_branch_key is None or b_key < best_branch_key:
                        best_branch_key = b_key
                        chosen_quat = q_c
                        chosen_w3_deg = w3_rel_deg
                        min_tip_clr = b_tip
                        min_body_clr = b_body
                        min_cam_clr = b_cam
                        min_arm_clr = b_arm
                        max_drift = b_drift
                        fk_verified = True
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"sign={sign:+.0f}: {exc}")
            if chosen_quat is None:
                raise ValueError(
                    f"refused rim ledge flip ({wall}): no IK+FK-valid wall-aligned orientation ({'; '.join(errors)})"
                )
        else:
            # Pure Cartesian / dry-run plan without joint state: pick candidate ordered nearest HOME_WRIST3
            _, _, chosen_w3_deg, chosen_quat, R_chosen = cand_quats[0]
            tcp_T_cam = getattr(self.calib, "tcp_T_camera", None)
            p_cam_local = (
                np.asarray(tcp_T_cam[:3, 3], dtype=np.float64)
                if tcp_T_cam is not None and np.asarray(tcp_T_cam).shape == (4, 4)
                else np.asarray(_DEFAULT_CAM2_IN_TCP_M, dtype=np.float64)
            )
            p_rel = np.array([x_tgt, y_tgt, release_tcp_z], dtype=np.float64)
            tool_z = R_chosen[:, 2]
            min_tip_clr = float((p_rel + FINGERTIP_BELOW_TCP_M * tool_z)[2]) - floor_here
            min_body_clr = (
                float((p_rel + _GRIPPER_BODY_ALONG_TOOL_Z_FROM_TCP_M * tool_z)[2]) - floor_here - _GRIPPER_BODY_RADIUS_M
            )
            min_cam_clr = float((p_rel + R_chosen @ p_cam_local)[2]) - floor_here - _CAMERA_RADIUS_M
            min_arm_clr = (
                float((p_rel + _WRIST3_ALONG_TOOL_Z_FROM_TCP_M * tool_z)[2]) - floor_here - _ARM_LINK_RADIUS_M
            )

        waypoints = (
            RimFlipWaypoint(
                name="transit_over_rim",
                xyz=(x_tgt, y_tgt, transit_z),
                quat=chosen_quat,
                speed_m_s=self.move_l_speed,
                monotonic_z_dir=None,
                gripper_action=None,
            ),
            RimFlipWaypoint(
                name="pre_descend",
                xyz=(x_tgt, y_tgt, pre_descend_z),
                quat=chosen_quat,
                speed_m_s=RIM_FLIP_APPROACH_SPEED_M_S,
                monotonic_z_dir="down",
                gripper_action=None,
            ),
            RimFlipWaypoint(
                name="release_over_rim",
                xyz=(x_tgt, y_tgt, release_tcp_z),
                quat=chosen_quat,
                speed_m_s=RIM_FLIP_FINAL_SPEED_M_S,
                monotonic_z_dir="down",
                gripper_action="open",
            ),
            RimFlipWaypoint(
                name="post_release_lift",
                xyz=(x_tgt, y_tgt, transit_z),
                quat=chosen_quat,
                speed_m_s=self.move_l_speed,
                monotonic_z_dir="up",
                gripper_action=None,
            ),
        )
        return RimLedgeFlipPlan(
            rim_wall=wall,
            x_m=x_tgt,
            y_m=y_tgt,
            edge_coord_m=edge_coord,
            y_inner_edge_m=y_inner_opt,
            theta_wall_rad=theta_wall,
            wall_top_z_m=wall_top_z,
            transit_z_m=transit_z,
            pre_descend_z_m=pre_descend_z,
            release_tcp_z_m=release_tcp_z,
            quat=chosen_quat,
            tilt_deg=0.0,
            w_block_mm=w_blk,
            preopen_mm=preopen_mm,
            held_tips_above_rim_m=held_tips_above_rim,
            open_tips_above_rim_m=open_tips_above_rim,
            landing_xy=landing_xy,
            landing_patch_occupied=occ_count,
            wrist3_deg=chosen_w3_deg,
            fk_verified=fk_verified,
            min_tip_floor_clearance_m=min_tip_clr,
            min_body_floor_clearance_m=min_body_clr,
            min_camera_floor_clearance_m=min_cam_clr,
            min_arm_floor_clearance_m=min_arm_clr,
            max_cartesian_drift_m=max_drift,
            waypoints=waypoints,
            used_measured_grasp_offset=used_measured_offset,
        )

    def rim_ledge_flip_held_block(
        self,
        stop_event: threading.Event,
        *,
        rim_wall: str | None = None,
        color: str | None = None,
        width_mm: float | None = None,
        x_m: float | None = None,
        y_m: float | None = None,
        inset_m: float | None = None,
        rim_clearance_m: float | None = None,
        settle_s: float | None = None,
        held_width_m: float | None = None,
        ref_cam2: Cam2HeldSlot | np.ndarray | bytes | None = None,
        grasp_tcp_z_m: float | None = None,
        grasp_floor_z_m: float | None = None,
        occupied_xy: Sequence[Sequence[float]] | None = None,
        exclude_xy: Sequence[float] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> StageResult:
        """Execute a pure-vertical (0 deg tilt) Rim Ledge Flip on a currently held block over source_bin's rim.

        Sequence (every move via `_safe_move_l` -> `move_l_with_ik_fallback` + `forgis.fk`):
          1. Enforce live calibration, ready mode, and `check_wrist3_cable_guard`.
          2. Entry gross-empty/stuck-open guard (never rejecting real `w_block - 20 mm @ 40 N` holds).
          3. Plan & FK-verify wall-aligned vertical pose (`plan_rim_ledge_flip`) with landing-zone occupancy check.
          4. Move at transit Z (`>= wall_top_z + 0.12 m`) over rim -> Step C wrist-cam2 held-block verification
             BEFORE descending (`cam2_verify_failed` fail-closed on unreadable, `dropped_before_flip` if empty!).
          5. Descend to `release_tcp_z + 3 cm` at `0.06 m/s` -> final 3 cm at `0.01 m/s` (`check_walls=False`,
             strictly >= `wall_top_z + 5 mm`, `fk.check_batch` enforced).
          6. Wide release opening (`gripper_open()`, Yubo #154) + settle sleep so block tips cleanly over rim into
             bin without wedging on soft tips, verify reopened, and lift straight up (`monotonic_z_dir="up"`).
          7. Post-release open-jaw empty check + bounded safe shake-off over source bin center (never over the rim;
             halts fail-closed `block_stuck_on_tip` if hooked or unreadable!).
          8. Record `self._last_rim_flip_xy = plan.landing_xy` so the next survey prefers the flipped block.
        """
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

        try:
            st: dict[str, Any] = {}
            if self.cell is not None:
                st = self.cell.state()
            if not self.dry_run_motions:
                if self.cell is None:
                    return StageResult(
                        ok=False,
                        reason="refused rim ledge flip: no cell connected",
                        error_kind="not_ready",
                        elapsed_s=time.monotonic() - t0,
                    )
                if st.get("mode") != "ready":
                    err_kind = "protective_stop" if "protective" in str(st.get("mode", "")).lower() else "not_ready"
                    return StageResult(
                        ok=False,
                        reason=f"arm not ready before rim flip ({st.get('mode')})",
                        error_kind=err_kind,
                        elapsed_s=time.monotonic() - t0,
                    )
                w3_err = self.check_wrist3_cable_guard(st)
                if w3_err:
                    return StageResult(
                        ok=False, reason=w3_err, error_kind="wrist3_cable_wrap", elapsed_s=time.monotonic() - t0
                    )

            eff_w_mm = float(width_mm) if width_mm is not None else self._last_grasp_width_mm
            eff_ref = ref_cam2 if ref_cam2 is not None else self._last_held_cam2_ref

            # Entry check BEFORE moving over rim:
            # - With cam2 verification ON (default), NEVER reject a real w_block - 20 mm compressed hold (20.9..40 mm);
            #   only abort immediately if jaws are obviously stuck wide-open (> preopen - 5 mm) or fully 0 mm closed
            #   (< 5 mm actual, 10 mm below MIN_CLOSE_STOP_ACTUAL_MM). Step C cam2 check then gates descent at rim_above!
            # - With use_cam2_grasp_verify=False (explicit legacy opt-out), use narrow check_grasp_width().
            if self.dry_run_motions:
                if held_width_m is not None:
                    pre_width: float | None = float(held_width_m)
                else:
                    w_exp = self.grasp_width_mm_for_color(color) if eff_w_mm is None else float(eff_w_mm)
                    pre_width = self.gripper_calib.reading_m_for_actual_mm(w_exp)
            else:
                gs_pre = self.cell.gripper_state()
                pre_width = gs_pre.get("width") if isinstance(gs_pre, dict) else None

            if self.use_cam2_grasp_verify:
                eff_preopen_mm = (
                    self._last_preopen_mm
                    if self._last_preopen_mm is not None
                    else self.preopen_actual_mm(color, width_mm=eff_w_mm)
                )
                preopen_ref_m = (
                    self.gripper_calib.reading_m_for_actual_mm(eff_preopen_mm)
                    if self.gripper_calib.has_width_map
                    else self.gripper_calib.actual_mm_to_command_m(eff_preopen_mm)
                )
                entry_abort: str | None = None
                if pre_width is not None and math.isfinite(float(pre_width)):
                    if float(pre_width) > preopen_ref_m - STUCK_OPEN_MARGIN_M:
                        entry_abort = (
                            f"gripper already open ({float(pre_width) * 1000:.1f}mm > "
                            f"{(preopen_ref_m - STUCK_OPEN_MARGIN_M) * 1000:.1f}mm)"
                        )
                    elif self.gripper_calib.has_width_map:
                        act_mm = self.gripper_calib.actual_mm_for_reading_m(float(pre_width))
                        if act_mm < 5.0:
                            entry_abort = f"jaws closed empty ({act_mm:.1f}mm actual < 5.0mm)"
                    elif float(pre_width) <= self.gripper_calib.empty_close_m + 0.002:
                        entry_abort = f"jaws closed empty ({float(pre_width) * 1000:.1f}mm)"
                if entry_abort is not None:
                    self.lift_straight_up(0.25)
                    return StageResult(
                        ok=False,
                        reason=f"aborted rim ledge flip: block not held before descent ({entry_abort})",
                        error_kind="dropped_before_flip",
                        min_gripper_width_m=pre_width,
                        last_gripper_width_m=pre_width,
                        elapsed_s=time.monotonic() - t0,
                    )
            else:
                held_ok, held_note = self.check_grasp_width(pre_width, color=color)
                if not held_ok:
                    self.lift_straight_up(0.25)
                    return StageResult(
                        ok=False,
                        reason=f"aborted rim ledge flip: block not held before descent ({held_note})",
                        error_kind="dropped_before_flip",
                        min_gripper_width_m=pre_width,
                        last_gripper_width_m=pre_width,
                        elapsed_s=time.monotonic() - t0,
                    )

            q_start_pos = st.get("position")
            q_start_arg = (
                list(q_start_pos)
                if isinstance(q_start_pos, (list, tuple, np.ndarray)) and len(q_start_pos) >= 6
                else None
            )
            eff_exclude = exclude_xy if exclude_xy is not None else self._last_grasp_hit_xy
            eff_grasp_tcp_z = grasp_tcp_z_m if grasp_tcp_z_m is not None else self._last_grasp_tcp_z_m
            eff_grasp_floor_z = grasp_floor_z_m if grasp_floor_z_m is not None else self._last_grasp_floor_z_m
            plan = self.plan_rim_ledge_flip(
                rim_wall=rim_wall,
                color=color,
                width_mm=eff_w_mm,
                x_m=x_m,
                y_m=y_m,
                inset_m=inset_m,
                rim_clearance_m=rim_clearance_m,
                occupied_xy=occupied_xy,
                exclude_xy=eff_exclude,
                q_start=q_start_arg,
                start_tcp=st.get("tcp_pose"),
                grasp_tcp_z_m=eff_grasp_tcp_z,
                grasp_floor_z_m=eff_grasp_floor_z,
                require_fk=(not self.dry_run_motions),
            )
            self._last_rim_flip_plan = plan
            self._last_flip_plan_info = {
                "mode": "rim",
                "rim_wall": plan.rim_wall,
                "x_m": plan.x_m,
                "y_m": plan.y_m,
                "release_tcp_z_m": plan.release_tcp_z_m,
                "transit_z_m": plan.transit_z_m,
                "theta_wall_deg": round(math.degrees(plan.theta_wall_rad), 3),
                "wrist3_deg": None if plan.wrist3_deg is None else round(plan.wrist3_deg, 2),
                "landing_xy": list(plan.landing_xy),
                "fk_verified": plan.fk_verified,
            }

            held_rise = (
                min(0.013, max(0.0, self.gripper_calib.delta_m(plan.w_block_mm)))
                if self.gripper_calib.has_width_map
                else None
            )
            open_rise = (
                min(0.013, max(0.0, self.gripper_calib.delta_m(plan.preopen_mm)))
                if self.gripper_calib.has_width_map
                else None
            )
            eff_settle = self.rim_flip_config.settle_s if settle_s is None else max(0.0, float(settle_s))

            min_held = pre_width
            if held_width_m is not None and math.isfinite(float(held_width_m)):
                min_held = float(held_width_m) if min_held is None else min(float(min_held), float(held_width_m))
            pre_open_width: float | None = pre_width
            after_width: float | None = None
            rim_cam2_note = ""
            cam2_verified_rim = False

            for wp in plan.waypoints:
                if _stopped():
                    return StageResult(
                        ok=False,
                        reason=f"stopped before rim flip step {wp.name}",
                        error_kind="stopped",
                        min_gripper_width_m=min_held,
                        last_gripper_width_m=after_width,
                        elapsed_s=time.monotonic() - t0,
                    )
                tip_rise = open_rise if wp.name == "post_release_lift" else held_rise
                self._safe_move_l(
                    list(wp.xyz),
                    list(wp.quat),
                    stop_event,
                    speed=wp.speed_m_s,
                    check_walls=False,
                    monotonic_z_dir=wp.monotonic_z_dir,
                    gripper_tip_rise_m=tip_rise,
                    label=f"rim_flip:{wp.name}",
                    should_stop=should_stop,
                )
                # Step C wrist-cam2 3-state held-block verification right at rim_above (BEFORE descending to release!).
                # M2/M3: "uncertain" MUST fail closed (cam2_verify_failed, fatal, jaws closed — NEVER dropped_before_flip!).
                if wp.name == "transit_over_rim" and self.use_cam2_grasp_verify and not self.dry_run_motions:
                    gs_rim = self.cell.gripper_state()
                    w_rim = gs_rim.get("width") if isinstance(gs_rim, dict) else pre_width
                    rim_bgr = self._capture_cam2_held_bgr(stop_event)
                    if eff_ref is not None:
                        cam_status, cam_note = classify_held_block_cam2(eff_ref, rim_bgr, color, stage="before_release")
                    else:
                        cam_status, cam_note = _classify_single_frame_held_cam2(rim_bgr, color, stage="before_release")
                    if self.use_two_phase_close:
                        wh_rim, wh_rim_note = self.is_two_phase_width_held(w_rim)
                        cam_status, cam_note = combine_two_phase_held_verdict(
                            wh_rim, cam_status, width_note=wh_rim_note, cam2_note=cam_note
                        )
                    if cam_status == "uncertain":
                        return StageResult(
                            ok=False,
                            reason=f"cam2 held-block verification uncertain/failed over rim ({cam_note})",
                            error_kind="cam2_verify_failed",
                            min_gripper_width_m=min_held,
                            last_gripper_width_m=w_rim,
                            elapsed_s=time.monotonic() - t0,
                        )
                    if cam_status != "held":
                        return StageResult(
                            ok=False,
                            reason=f"aborted rim ledge flip: block not held at rim_above ({cam_note})",
                            error_kind="dropped_before_flip",
                            min_gripper_width_m=min_held,
                            last_gripper_width_m=w_rim,
                            elapsed_s=time.monotonic() - t0,
                        )
                    rim_cam2_note = f", rim_cam2={cam_note}"
                    cam2_verified_rim = True

                if wp.gripper_action == "open":
                    if _stopped():
                        return StageResult(
                            ok=False,
                            reason="stopped before rim flip release open",
                            error_kind="stopped",
                            min_gripper_width_m=min_held,
                            elapsed_s=time.monotonic() - t0,
                        )
                    if not self.dry_run_motions:
                        gs_rel = self.cell.gripper_state()
                        pre_open_width = gs_rel.get("width") if isinstance(gs_rel, dict) else pre_open_width
                    # M8: flipping changes source_bin contents -> invalidate any stale Stage-1 source_above reference!
                    self._invalidate_empty_jaw_ref(self.source_pose)
                    # Wide release opening above the rim (Yubo #154): prevents w-20mm squeezed blocks wedging on a tip.
                    after_width = self._open_gripper_for_release(plan.preopen_mm, stop_event=stop_event, wide=True)
                    if not self.dry_run_motions:
                        if eff_settle > 0.0:
                            deadline = time.monotonic() + eff_settle
                            while time.monotonic() < deadline:
                                if _stopped():
                                    return StageResult(
                                        ok=False,
                                        reason="stopped during rim flip settle",
                                        error_kind="stopped",
                                        min_gripper_width_m=min_held,
                                        elapsed_s=time.monotonic() - t0,
                                    )
                                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
                        gs_after = self.cell.gripper_state()
                        after_width = gs_after.get("width") if isinstance(gs_after, dict) else after_width

            reopen_thresh = self._reopen_threshold_m(color=color, width_mm=plan.w_block_mm, preopen_mm=plan.preopen_mm)
            reopened = after_width is not None and float(after_width) >= reopen_thresh - 1e-6
            post_rel_note = ""
            if reopened and self.use_post_release_empty_check and not self.dry_run_motions:
                sb = self.floor.source_bin
                bin_center_xy = (
                    (0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max))
                    if sb is not None
                    else (plan.landing_xy[0], plan.landing_xy[1])
                )
                # M8: NEVER diff rim-flip post-release against a stale Stage-1 source_above survey frame (bin changed!).
                # Always pass same_pose_empty_ref=None so pose-free pink_contact + SLOT_CORE verifies cleanly.
                empty_ok, empty_note = self._verify_post_release_empty_and_shake(
                    stop_event,
                    station_label=f"rim_{plan.rim_wall}",
                    color=color,
                    held_ref=eff_ref if isinstance(eff_ref, Cam2HeldSlot) else None,
                    same_pose_empty_ref=None,
                    shake_center_pose=None,
                    shake_center_xy=bin_center_xy,
                    should_stop=should_stop,
                )
                if not empty_ok:
                    return StageResult(
                        ok=False,
                        reason=f"post-release empty-jaw check failed after rim flip: {empty_note}",
                        error_kind="block_stuck_on_tip",
                        min_gripper_width_m=min_held,
                        last_gripper_width_m=after_width,
                        steps=len(plan.waypoints),
                        elapsed_s=time.monotonic() - t0,
                    )
                post_rel_note = f", post_release={empty_note}"

            if reopened:
                self._last_rim_flip_xy = plan.landing_xy
                self._excluded_targets_xy.clear()
                self._last_grasp_tcp_z_m = None
                self._last_grasp_floor_z_m = None
                self._last_grasp_width_mm = None
                self._last_preopen_mm = None
                self._last_grasp_plan = None
                self._last_held_cam2_ref = None
            w3_str = f", w3={plan.wrist3_deg:+.1f}deg" if plan.wrist3_deg is not None else ""
            pre_s = f"{pre_width * 1000:.1f}mm" if pre_width is not None else "n/a"
            po_s = f"{pre_open_width * 1000:.1f}mm" if pre_open_width is not None else "n/a"
            aft_s = f"{after_width * 1000:.1f}mm" if after_width is not None else "n/a"
            return StageResult(
                ok=reopened,
                reason=(
                    f"rim ledge flipped on {plan.rim_wall} wall "
                    f"({plan.x_m:.3f}, {plan.y_m:.3f}, z={plan.release_tcp_z_m:.4f}m{w3_str}; "
                    f"pre_flip={pre_s}, pre_open={po_s}, open={aft_s}{rim_cam2_note}{post_rel_note})"
                    if reopened
                    else f"gripper did not reopen on rim ledge flip ({aft_s} < {reopen_thresh * 1000:.1f}mm)"
                ),
                error_kind=None if reopened else "gripper_not_reopened",
                min_gripper_width_m=min_held,
                last_gripper_width_m=after_width,
                steps=len(plan.waypoints),
                elapsed_s=time.monotonic() - t0,
                verified_by_camera=bool(cam2_verified_rim),
            )
        except Exception as exc:
            if not self._soft_stopped.is_set() and not stop_event.is_set():
                self.emergency_stop()
            return StageResult(ok=False, reason=f"rim ledge flip failed: {exc}", elapsed_s=time.monotonic() - t0)

    # Alias requested in #126 for callers invoking flip_block_on_rim(...)
    flip_block_on_rim = rim_ledge_flip_held_block

    def _release_xy_offset_m(
        self, decision: RouteDecision = RouteDecision.KIT, drop_index: int | None = None
    ) -> tuple[float, float]:
        """Safe XY spread for release: ±15 mm for KIT box, 0 mm for Small Box 7 REJECT (height bump only; #162)."""
        if decision == RouteDecision.REJECT:
            return REJECT_RELEASE_XY_OFFSETS_M[0]
        if drop_index is not None:
            idx = max(0, int(drop_index))
        else:
            idx = self._kit_drop_count
        return KIT_RELEASE_XY_OFFSETS_M[idx % len(KIT_RELEASE_XY_OFFSETS_M)]

    def _kit_release_xy_offset_m(self, drop_index: int | None = None) -> tuple[float, float]:
        """Backwards-compatible alias for KIT release XY spread."""
        return self._release_xy_offset_m(RouteDecision.KIT, drop_index=drop_index)

    def _command_gripper_mm(
        self,
        actual_mm: float,
        stop_event: threading.Event | None = None,
        *,
        verify_open_tol_mm: float | None = None,
    ) -> tuple[bool, float | None, str]:
        self._check_not_stopped(stop_event)
        cmd_m = self.gripper_calib.actual_mm_to_command_m(actual_mm)
        if self.dry_run_motions:
            self._planned_motions.append(f"dry-run: gripper_move({cmd_m:.4f} m <- {actual_mm:.1f} mm actual)")
            exp_w = (
                self.gripper_calib.reading_m_for_actual_mm(actual_mm)
                if self.gripper_calib.has_width_map
                else cmd_m
            )
            return True, exp_w, "dry-run ok"
        reply = self.cell.gripper_move(cmd_m, self.gripper_force_n)
        width_m: float | None = None
        if verify_open_tol_mm is not None:
            gs_fn = getattr(self.cell, "gripper_state", None)
            gs = gs_fn() if callable(gs_fn) else None
            if isinstance(gs, dict) and gs.get("width") is not None:
                try:
                    width_m = float(gs["width"])
                except (TypeError, ValueError):
                    width_m = None
            if (width_m is None or not math.isfinite(width_m)) and isinstance(reply, dict) and reply.get("width") is not None:
                try:
                    width_m = float(reply["width"])
                except (TypeError, ValueError):
                    width_m = None
            if width_m is None or not math.isfinite(width_m):
                return (
                    False,
                    None,
                    f"gripper pre-open failed: unreadable width after commanding {actual_mm:.1f} mm "
                    f"(cmd {cmd_m * 1000:.1f} mm)",
                )
            tol_mm = max(0.0, float(verify_open_tol_mm))
            if self.gripper_calib.has_width_map:
                actual_read_mm = self.gripper_calib.actual_mm_for_reading_m(width_m)
                if actual_read_mm < float(actual_mm) - tol_mm:
                    return (
                        False,
                        width_m,
                        f"gripper pre-open failed: opened to {actual_read_mm:.1f} mm actual "
                        f"(raw {width_m * 1000:.1f} mm), required >= {actual_mm - tol_mm:.1f} mm "
                        f"(target {actual_mm:.1f} mm, tol {tol_mm:.1f} mm)",
                    )
                return True, width_m, f"opened to {actual_read_mm:.1f} mm actual (raw {width_m * 1000:.1f} mm)"
            raw_mm = width_m * 1000.0
            cmd_mm = cmd_m * 1000.0
            if raw_mm < cmd_mm - tol_mm:
                return (
                    False,
                    width_m,
                    f"gripper pre-open failed: raw width {raw_mm:.1f} mm < required {cmd_mm - tol_mm:.1f} mm "
                    f"(cmd {cmd_mm:.1f} mm, tol {tol_mm:.1f} mm)",
                )
            return True, width_m, f"opened to raw {raw_mm:.1f} mm"
        if isinstance(reply, dict) and reply.get("width") is not None:
            try:
                width_m = float(reply["width"])
            except (TypeError, ValueError):
                width_m = None
        return True, width_m, "ok"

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
        """Wait for arm to stop moving + >= 0.4 s settle (PLAN.md §4), grab cam2, retry transient RPC drops & tears (M4)."""
        if self.cell is None:
            return None, b"", {}
        if not self.dry_run_motions:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not stop_event.is_set():
                try:
                    with self._cell_lock:
                        st = self.cell.state()
                except Exception:  # noqa: BLE001
                    if stop_event.is_set():
                        break
                    time.sleep(0.05)
                    continue
                if not st.get("moving", False):
                    break
                time.sleep(0.05)
            if not stop_event.is_set() and self.settle_s > 0.0:
                time.sleep(self.settle_s)
        best_bgr: np.ndarray | None = None
        best_raw = b""
        best_torn = 10**9
        st_final: dict = {}
        n_tries = max(1, int(retries))
        for attempt in range(n_tries):
            if stop_event.is_set():
                break
            cam2_cell = self.cam_cells.get("cam2", self.cell)
            raw: bytes | None = b""
            try:
                with self._cell_lock:
                    st_final = self.cell.state()
                    if cam2_cell is self.cell:
                        raw = cam2_cell.image("cam2")
                if cam2_cell is not self.cell:
                    raw = cam2_cell.image("cam2")
            except Exception:  # noqa: BLE001
                # Transient Wi-Fi / RPC drop (e.g. Unreachable / timeout): retry cleanly instead of fatal abort (M4).
                if stop_event.is_set():
                    break
                if attempt + 1 < n_tries:
                    time.sleep(0.05)
                continue
            bgr = _decode_jpeg_safe(raw)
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

    def _capture_cam2_held_bgr(self, stop_event: threading.Event) -> np.ndarray | None:
        """Capture a fresh settled wrist-cam2 BGR frame for held-block verification; returns None on any error."""
        if self.cell is None:
            return None
        cam2_cell = self.cam_cells.get("cam2", self.cell)
        if not callable(getattr(cam2_cell, "image", None)):
            return None
        try:
            bgr, _, _ = self.capture_settled_cam2(stop_event, retries=2)
            return bgr
        except Exception:  # noqa: BLE001
            return None

    def record_empty_jaw_reference(
        self,
        bgr_or_jpeg: np.ndarray | bytes | bytearray,
        *,
        pose_name: str | None = None,
        width_m: float | None = None,
    ) -> None:
        """H1 (#367): Cache a verified empty-jaw cam2 reference keyed by `(pose_name, width_m)`."""
        bgr = _decode_cam2_bgr(bgr_or_jpeg)
        if bgr is None:
            return
        target_pose = self.source_pose if pose_name is None else str(pose_name)
        snap = bgr.copy()
        self._empty_jaw_refs_by_pose[target_pose] = snap
        self._empty_jaw_ref_bgr = snap
        self._empty_jaw_ref_pose = target_pose
        w_val = width_m
        if w_val is None and self.cell is not None:
            gs_fn = getattr(self.cell, "gripper_state", None)
            if callable(gs_fn):
                try:
                    gs = gs_fn()
                    if isinstance(gs, dict) and gs.get("width") is not None:
                        cand_w = float(gs["width"])
                        if math.isfinite(cand_w):
                            w_val = cand_w
                except Exception:  # noqa: BLE001
                    w_val = None
        if w_val is not None and math.isfinite(float(w_val)):
            w_f = float(w_val)
            entries = self._empty_jaw_refs_by_pose_width.setdefault(target_pose, [])
            # Replace any prior entry within 5 mm so the latest verified ref at that width wins.
            entries = [(rw, im) for rw, im in entries if abs(rw - w_f) > 0.005]
            entries.append((w_f, snap))
            self._empty_jaw_refs_by_pose_width[target_pose] = entries

    def get_empty_jaw_reference(
        self,
        pose_name: str | None,
        width_m: float | None,
        *,
        tol_m: float = EMPTY_REF_WIDTH_TOL_M,
    ) -> np.ndarray | None:
        """H1 (#367): Return cached empty-jaw reference for `pose_name` within `abs(ref_w - width_m) <= tol_m`."""
        if width_m is None or not math.isfinite(float(width_m)):
            return None
        w_f = float(width_m)
        pose_keys: list[str] = []
        if pose_name:
            p_str = str(pose_name)
            pose_keys.append(p_str)
            if ":" in p_str:
                pose_keys.append(p_str.rsplit(":", 1)[-1])
        else:
            pose_keys.append(self.source_pose)
        best: tuple[float, np.ndarray] | None = None
        for pk in pose_keys:
            for ref_w, ref_im in self._empty_jaw_refs_by_pose_width.get(pk, ()):
                diff = abs(ref_w - w_f)
                if diff <= float(tol_m) and (best is None or diff < best[0]):
                    best = (diff, ref_im)
            if best is not None:
                return best[1]
        return None

    @staticmethod
    def _check_slot_against_same_width_empty_ref(
        ref_bgr: np.ndarray,
        cur_bgr: np.ndarray,
        *,
        stage: str = "before_release",
    ) -> tuple[bool, str]:
        """H1 (#367/#386): Evaluate `85-115 mm` slot occupancy against a same-width empty-jaw reference (`|ref_w - w| <= 15 mm`).

        Never fast-passes on grayscale-only diff or extreme exposure gain collapse (which allowed isoluminant blue,
        black-on-dark-wall, and gain-crushed beige bypasses):
          - Requires tight outer-band exposure gain (`0.65 <= raw_gain <= 1.55`), clip-symmetric per-channel BGR match,
            HSV saturation match (catching isoluminant blue/beige), AND Sobel gradient correlation (catching black blocks
            over dark walls), plus no new colour/occupancy/gradient mass in `SLOT_CORE` vs `ref_bgr`.
          - Still cleanly passes genuine empty jaws under `x0.75..x1.35` exposure shifts (`grad_corr >= 0.90`, `bgr_ch < 0.06`).
        """
        ref_core = _crop_resize_norm_roi(ref_bgr, HELD_SLOT_CORE_ROI, HELD_CANONICAL_CORE_WH)
        cur_core = _crop_resize_norm_roi(cur_bgr, HELD_SLOT_CORE_ROI, HELD_CANONICAL_CORE_WH)
        ref_hsv, pink_ref, pink_ref_pad, ref_grad, _ = _cam2_pink_and_grad(ref_core)
        cur_hsv, pink_cur, pink_cur_pad, cur_grad, _ = _cam2_pink_and_grad(cur_core)
        valid = (~pink_ref) & (~pink_cur)
        valid_pad = (~pink_ref_pad) & (~pink_cur_pad)
        n_valid = int(np.count_nonzero(valid))
        min_valid_px = int(round(HELD_MIN_VALID_FRAC * HELD_CANONICAL_CORE_WH[0] * HELD_CANONICAL_CORE_WH[1]))
        if n_valid < min_valid_px:
            return False, f"same_width_empty_ref insufficient valid slot pixels ({n_valid} < {min_valid_px})"

        # Estimate exposure gain using unclipped top outer frame band
        rh, rw = ref_bgr.shape[:2]
        ch_i, cw_i = cur_bgr.shape[:2]
        ref_out = cv2.cvtColor(
            ref_bgr[int(0.15 * rh) : max(int(0.15 * rh) + 1, int(0.45 * rh)), int(0.25 * rw) : max(int(0.25 * rw) + 1, int(0.75 * rw))],
            cv2.COLOR_BGR2GRAY,
        ).astype(np.float32)
        cur_out = cv2.cvtColor(
            cur_bgr[int(0.15 * ch_i) : max(int(0.15 * ch_i) + 1, int(0.45 * ch_i)), int(0.25 * cw_i) : max(int(0.25 * cw_i) + 1, int(0.75 * cw_i))],
            cv2.COLOR_BGR2GRAY,
        ).astype(np.float32)
        ref_unclip = ref_out[(ref_out > 10.0) & (ref_out < 245.0)]
        cur_unclip = cur_out[(cur_out > 10.0) & (cur_out < 245.0)]
        r_med = float(np.median(ref_unclip)) if ref_unclip.size >= 50 else float(np.median(ref_out))
        c_med = float(np.median(cur_unclip)) if cur_unclip.size >= 50 else float(np.median(cur_out))
        raw_gain = (r_med / max(1.0, c_med)) if (r_med > 10.0 and c_med > 10.0) else 1.0
        gain = min(3.0, max(0.33, raw_gain))

        # Clip-symmetric per-channel BGR & Sobel comparison (scale darker image UP and clip at 255 to match clipping!)
        ref_bgr_f = ref_core.astype(np.float32)
        cur_bgr_f = cur_core.astype(np.float32)
        if gain <= 1.0:
            ref_cmp = np.clip(ref_bgr_f / max(1e-3, gain), 0.0, 255.0)
            cur_cmp = cur_bgr_f
            rg_cmp = ref_grad / max(1e-3, gain)
            cg_cmp = cur_grad
        else:
            ref_cmp = ref_bgr_f
            cur_cmp = np.clip(cur_bgr_f * gain, 0.0, 255.0)
            rg_cmp = ref_grad
            cg_cmp = cur_grad * gain

        max_ch_diff = np.max(np.abs(ref_cmp - cur_cmp), axis=2)[valid]
        bgr_changed_frac = float(np.count_nonzero(max_ch_diff > 35.0)) / float(n_valid)
        bgr_mad = float(np.mean(max_ch_diff))

        # Chrominance (HSV saturation) diff on unclipped pixels -> catches isoluminant blue/beige blocks over grey floor!
        sat_valid = valid & (ref_hsv[..., 2] < 245) & (cur_hsv[..., 2] < 245)
        n_sat_valid = int(np.count_nonzero(sat_valid))
        if n_sat_valid >= 200:
            sat_diff = np.abs(ref_hsv[..., 1].astype(np.float32) - cur_hsv[..., 1].astype(np.float32))[sat_valid]
            sat_changed_frac = float(np.count_nonzero(sat_diff > 35.0)) / float(n_sat_valid)
        else:
            sat_changed_frac = 0.0

        # Scale-invariant Sobel gradient correlation -> catches black blocks over dark walls where luminance is similar!
        if int(np.count_nonzero(valid_pad)) >= 200:
            g_valid = valid_pad & ((ref_hsv[..., 2] < 250) | (cur_hsv[..., 2] < 250))
            if int(np.count_nonzero(g_valid)) < 200:
                g_valid = valid_pad
            rg = rg_cmp[g_valid]
            cg = cg_cmp[g_valid]
            grad_mad = float(np.mean(np.abs(rg - cg)))
            if float(np.std(rg)) > 5.0 or float(np.std(cg)) > 5.0:
                if float(np.std(rg)) > 1e-3 and float(np.std(cg)) > 1e-3:
                    val_corr = float(np.corrcoef(rg, cg)[0, 1])
                    grad_corr = val_corr if math.isfinite(val_corr) else 0.0
                else:
                    grad_corr = 0.0
            else:
                grad_corr = 1.0
        else:
            grad_mad, grad_corr = 999.0, 0.0

        # Fast-pass Tier 1: pixel-for-pixel & edge-for-edge identical scene under realistic x0.65..x1.55 exposure shift
        if (
            0.65 <= raw_gain <= 1.55
            and bgr_changed_frac < 0.06
            and bgr_mad < 10.0
            and sat_changed_frac < 0.05
            and grad_corr >= 0.90
        ):
            return (
                True,
                f"matches same-width empty_ref (bgr_ch={bgr_changed_frac:.2f}, mad={bgr_mad:.1f}, "
                f"sat_ch={sat_changed_frac:.2f}, gcorr={grad_corr:.2f}, gain={raw_gain:.2f})",
            )

        slot_ref = assess_held_slot_cam2(ref_bgr, None, stage=stage)
        slot_cur = assess_held_slot_cam2(cur_bgr, None, stage=stage)
        sf_ref, _, _ = _single_frame_slot_clearly_occupied(ref_bgr, color=None, stage=stage)
        sf_cur, _, sf_note = _single_frame_slot_clearly_occupied(cur_bgr, color=None, stage=stage)

        g_scale_up = max(1.0, 1.0 / max(1e-3, gain))
        new_slot_occ = (
            (slot_cur.occupied and (
                not slot_ref.occupied
                or slot_cur.color != slot_ref.color
                or slot_cur.frac > slot_ref.frac + 0.15
                or slot_cur.g90 > slot_ref.g90 * g_scale_up + 20.0
            ))
            or (sf_cur and not sf_ref)
        )

        # Fast-pass Tier 2: closely matching scene with no new occupancy/colour/gradient signal
        if (
            0.65 <= raw_gain <= 1.55
            and bgr_changed_frac < 0.14
            and bgr_mad < 16.0
            and sat_changed_frac < 0.12
            and grad_mad < 18.0
            and grad_corr >= 0.65
            and not new_slot_occ
        ):
            return (
                True,
                f"matches same-width empty_ref (bgr_ch={bgr_changed_frac:.2f}, mad={bgr_mad:.1f}, "
                f"sat_ch={sat_changed_frac:.2f}, gcorr={grad_corr:.2f}, gain={raw_gain:.2f})",
            )

        amb = _slot_has_ambiguous_occupancy(slot_cur, cur_bgr, target_color=None, stage=stage)
        cls_st, cls_rsn = classify_held_block_cam2(ref_bgr, cur_bgr, color=None, stage=stage)

        if (
            (not slot_cur.occupied)
            and (amb is None)
            and (not sf_cur)
            and cls_st == "empty"
            and bgr_changed_frac < 0.22
            and sat_changed_frac < 0.15
            and grad_corr >= 0.45
        ):
            return True, f"clear slot vs same-width empty_ref (bgr_ch={bgr_changed_frac:.2f}, gcorr={grad_corr:.2f})"

        detail = (
            sf_note if sf_cur
            else (f"{slot_cur.color} frac={slot_cur.frac:.2f}" if slot_cur.occupied
                  else (amb or cls_rsn or f"bgr_delta={bgr_changed_frac:.2f}"))
        )
        return (
            False,
            f"wedged/occupied vs same-width empty_ref ({detail}; bgr_ch={bgr_changed_frac:.2f}, "
            f"sat_ch={sat_changed_frac:.2f}, gcorr={grad_corr:.2f}, gain={raw_gain:.2f})",
        )

    def _check_jaws_empty_before_wide_open_detail(
        self,
        stop_event: threading.Event,
        *,
        context: str = "source_above",
        assume_open_jaws: bool = False,
        empty_ref_bgr: np.ndarray | bytes | bytearray | None = None,
        empty_ref_width_m: float | None = None,
    ) -> tuple[bool, str, str]:
        """Verify jaws are empty BEFORE any jaw widening over the bin, returning `(ok, note, fail_kind)`.

        `fail_kind` is `""` on pass, or one of `"cam2_unreadable"`, `"slot_occupied"`, `"tip_contact"`:
          - Runs `_check_pink_tip_contact` + unreadable/blank cam2 checks at ALL widths (including >= 115 mm).
          - H1 (#367): ONLY fully wide-open jaws (`w_m >= OPEN_JAW_SKIP_SLOT_RAW_M = 0.115 m`) skip closed-jaw slot
            occupancy! For `85-115 mm` (incl. post-box-shake `90.6 mm`):
              * If a same-width empty-jaw reference (`abs(ref_w - w_m) <= 0.015 m`) is provided or cached for `context`,
                evaluates slot occupancy against that same-width empty reference (+ `_check_pink_tip_contact`).
              * If NO same-width empty-jaw reference is available, runs FULL fail-closed slot occupancy + tip contact!
          - Allows genuine 0 mm empty closed jaws (`n_valid < min_valid_px` with no outer tip contact).
          - Zero `'stub frame'` escape hatch (#221 #3): blank/black/over-exposed frames fail closed!
        """
        if self.dry_run_motions or self.cell is None:
            return True, "dry-run", ""
        w_m: float | None = None
        gs_fn = getattr(self.cell, "gripper_state", None)
        if callable(gs_fn):
            try:
                gs = gs_fn()
                if isinstance(gs, dict) and gs.get("width") is not None:
                    w_val = float(gs["width"])
                    if math.isfinite(w_val):
                        w_m = w_val
            except Exception:  # noqa: BLE001
                w_m = None
        is_open_skip_slot = w_m is not None and w_m >= OPEN_JAW_SKIP_SLOT_RAW_M
        w_s = f"{w_m * 1000:.1f} mm" if w_m is not None else "unknown"

        cam2_cell = self.cam_cells.get("cam2", self.cell)
        if not callable(getattr(cam2_cell, "image", None)):
            if self.use_cam2_grasp_verify and not is_open_skip_slot:
                return (
                    False,
                    f"refused to open jaws over {context}: no cam2 available while gripper width={w_s} "
                    f"(< {OPEN_JAW_SKIP_SLOT_RAW_M * 1000:.0f} mm); inspect and clear jaws manually",
                    "cam2_unreadable",
                )
            return True, "no cam2", ""

        bgr = self._capture_cam2_held_bgr(stop_event)
        if bgr is None:
            if self.use_cam2_grasp_verify:
                return (
                    False,
                    f"refused to open jaws over {context}: cam2 unreadable while gripper width={w_s}; "
                    "inspect and clear jaws manually",
                    "cam2_unreadable",
                )
            return True, "cam2 check disabled", ""

        # H1 (#367): ONLY fully wide-open jaws (w_m >= 115 mm) skip closed-jaw slot occupancy!
        if not is_open_skip_slot:
            slot_any = assess_held_slot_cam2(bgr, None, stage="before_release")
            min_valid_px = int(round(HELD_MIN_VALID_FRAC * HELD_CANONICAL_CORE_WH[0] * HELD_CANONICAL_CORE_WH[1]))
            if slot_any.n_valid < min_valid_px:
                # 0 mm closed empty jaws (touching pink tips fill SLOT_CORE); check inner + outer/top closed-tip contact.
                tip_clear, tip_note = _check_closed_pink_tip_exterior(bgr, None)
                if not tip_clear:
                    return (
                        False,
                        f"refused to open jaws over {context}: block hooked on closed tip ({tip_note}); clear jaws manually",
                        "tip_contact",
                    )
                return True, f"closed empty jaws (0 mm, width={w_s})", ""

            # H1 (#367): Look up a same-width empty-jaw reference (|ref_w - w_m| <= 15 mm) when available.
            sw_ref_bgr: np.ndarray | None = None
            if (
                empty_ref_bgr is not None
                and empty_ref_width_m is not None
                and w_m is not None
                and abs(float(empty_ref_width_m) - w_m) <= EMPTY_REF_WIDTH_TOL_M
            ):
                sw_ref_bgr = _decode_cam2_bgr(empty_ref_bgr)
            elif w_m is not None:
                sw_ref_bgr = self.get_empty_jaw_reference(context, w_m, tol_m=EMPTY_REF_WIDTH_TOL_M)

            if sw_ref_bgr is not None and (assume_open_jaws or (w_m is not None and w_m > HOLDING_GEOMETRY_MAX_RAW_M)):
                sw_ok, sw_note = self._check_slot_against_same_width_empty_ref(
                    sw_ref_bgr, bgr, stage="before_release"
                )
                if not sw_ok:
                    return (
                        False,
                        f"refused to open jaws over {context}: {sw_note} (width={w_s}); clear jaws manually",
                        "slot_occupied",
                    )
            else:
                tip_gap = _pink_tip_gap_norm(bgr)
                # H1 (#367) + R2 (#267): Without a same-width empty_ref at w < 115 mm:
                #   - In holding/closed geometry (w <= 82 mm OR tip_gap < 0.19, incl. real 90.6 mm post-shake jaws!):
                #     run FULL slot occupancy + ambiguous/bright-exposure checks!
                #   - In visibly open tip geometry (82 < w < 115 mm with open tip_gap >= 0.19, OR assume_open_jaws=True):
                #     run held-scale `_single_frame_slot_clearly_occupied` + `_bright_exposure_slot_note` (passing
                #     shadowed bin walls frac<=0.38 while catching wedged blocks frac>=0.45 -> 0/759 allowed!).
                in_holding_geometry = (not assume_open_jaws) and (
                    w_m is None or w_m <= HOLDING_GEOMETRY_MAX_RAW_M or tip_gap is None or tip_gap < OPEN_PINK_TIP_GAP_MIN_NORM
                )
                if in_holding_geometry:
                    if slot_any.occupied:
                        return (
                            False,
                            f"refused to open jaws over {context}: block detected in closed jaws ({slot_any.color} "
                            f"frac={slot_any.frac:.2f}, g90={slot_any.g90:.0f}, width={w_s}); clear jaws manually",
                            "slot_occupied",
                        )
                    amb = _slot_has_ambiguous_occupancy(slot_any, bgr, target_color=None, stage="before_release")
                    if amb is not None:
                        fkind = "tip_contact" if ("pink_contact(" in amb or "closed_tip_contact(" in amb) else "slot_occupied"
                        return (
                            False,
                            f"refused to open jaws over {context}: ambiguous object in closed jaws ({amb}, width={w_s}); "
                            "clear jaws manually",
                            fkind,
                        )
                    if w_m is not None and w_m <= max(0.015, float(self.gripper_calib.empty_close_m) + 0.002):
                        ext_ok, ext_note = _check_closed_pink_tip_exterior(bgr, None)
                        if not ext_ok:
                            return (
                                False,
                                f"refused to open jaws over {context}: block hooked on closed tip ({ext_note}, width={w_s}); "
                                "clear jaws manually",
                                "tip_contact",
                            )
                else:
                    slot_occ, _, slot_occ_note = _single_frame_slot_clearly_occupied(bgr, color=None, stage="before_release")
                    if slot_occ:
                        return (
                            False,
                            f"refused to open jaws over {context}: block detected in jaws ({slot_occ_note}, width={w_s}); "
                            "clear jaws manually",
                            "slot_occupied",
                        )
                    if not assume_open_jaws:
                        bright_note = _bright_exposure_slot_note(bgr, target_color=None)
                        if bright_note is not None:
                            return (
                                False,
                                f"refused to open jaws over {context}: bright-exposure block in jaws ({bright_note}, width={w_s}); "
                                "clear jaws manually",
                                "slot_occupied",
                            )

        # #221 H.2 + H2 (#367): ALWAYS run _check_pink_tip_contact at ALL widths (incl. 90.6 mm & 138 mm)!
        tip_ok, tip_note, _ = _check_pink_tip_contact(
            bgr,
            None,
            require_two_tips=True,
            min_color_px_1024=HELD_CLOSED_TIP_CONTACT_COLOR_PX_1024X768,
        )
        if tip_ok:
            return True, tip_note, ""
        return (
            False,
            f"refused to open jaws over {context}: {tip_note} (width={w_s}); inspect and clear jaws manually",
            "tip_contact",
        )

    def _check_jaws_empty_before_wide_open(
        self,
        stop_event: threading.Event,
        *,
        context: str = "source_above",
        assume_open_jaws: bool = False,
        empty_ref_bgr: np.ndarray | bytes | bytearray | None = None,
        empty_ref_width_m: float | None = None,
    ) -> tuple[bool, str]:
        """Verify jaws are empty BEFORE any Stage-1 / Stage-2 / restart jaw widening over the bin."""
        ok, note, _ = self._check_jaws_empty_before_wide_open_detail(
            stop_event,
            context=context,
            assume_open_jaws=assume_open_jaws,
            empty_ref_bgr=empty_ref_bgr,
            empty_ref_width_m=empty_ref_width_m,
        )
        return ok, note

    def reopen_wide_at_safe_pose(
        self,
        stop_event: threading.Event,
        *,
        context: str = "source_above",
        empty_ref_bgr: np.ndarray | bytes | bytearray | None = None,
        empty_ref_width_m: float | None = None,
    ) -> tuple[bool, str]:
        """#306 #1 + H1 (#367): At a safe high pose (`source_above` / `home`) with narrow jaws (< 115 mm),
        verify empty jaws (using same-width empty_ref if cached, else full slot occupancy) and reopen WIDE (138 mm)."""
        if self.dry_run_motions or self.cell is None:
            return True, "dry-run"
        w_m: float | None = None
        gs_fn = getattr(self.cell, "gripper_state", None)
        if callable(gs_fn):
            try:
                gs = gs_fn()
                if isinstance(gs, dict) and gs.get("width") is not None:
                    wv = float(gs["width"])
                    if math.isfinite(wv):
                        w_m = wv
            except Exception:  # noqa: BLE001
                w_m = None
        if w_m is not None and w_m >= OPEN_JAW_SKIP_SLOT_RAW_M:
            return True, f"already wide open ({w_m * 1000:.1f} mm)"
        jaws_ok, jaws_note = self._check_jaws_empty_before_wide_open(
            stop_event,
            context=context,
            empty_ref_bgr=empty_ref_bgr,
            empty_ref_width_m=empty_ref_width_m,
        )
        if not jaws_ok:
            return False, jaws_note
        self._open_gripper_for_release(self.preopen_actual_mm(), stop_event=stop_event, wide=True)
        return True, f"reopened wide at {context} ({jaws_note})"

    def capture_empty_jaw_reference(
        self,
        stop_event: threading.Event,
        *,
        pose_name: str | None = None,
        move_to_pose: bool = True,
        pre_captured_bgr: np.ndarray | None = None,
        verify_empty: bool = True,
        width_m: float | None = None,
    ) -> np.ndarray | None:
        """Capture and store a pose- & width-keyed open-empty-jaw cam2 reference (M8 + H1)."""
        target_pose = self.source_pose if pose_name is None else str(pose_name)
        if pre_captured_bgr is not None and not move_to_pose:
            bgr = pre_captured_bgr
        else:
            if move_to_pose:
                self._move_pose(target_pose, stop_event=stop_event)
                jaws_ok, _ = self._check_jaws_empty_before_wide_open(stop_event, context=target_pose)
                if not jaws_ok:
                    return None
                self._open_gripper_for_release(self.preopen_actual_mm(), stop_event=stop_event, wide=True)
            if self.dry_run_motions:
                return None
            bgr = self._capture_cam2_held_bgr(stop_event)
        if bgr is None:
            return None
        if verify_empty:
            emp_ok, _ = verify_jaws_empty_cam2(bgr, empty_ref_bgr=None, color=None)
            if not emp_ok:
                return None
        self.record_empty_jaw_reference(bgr, pose_name=target_pose, width_m=width_m)
        return bgr

    def _verify_post_release_empty_and_shake(
        self,
        stop_event: threading.Event,
        *,
        station_label: str,
        color: str | None = None,
        held_ref: Cam2HeldSlot | None = None,
        same_pose_empty_ref: np.ndarray | None = None,
        shake_center_pose: str | None = None,
        shake_center_xy: tuple[float, float] | None = None,
        shake_z_m: float | None = None,
        lift_after_shake_z_m: float | None = None,
        shake_max_open_mm: float | None = None,
        ref_pose_name: str | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[bool, str]:
        """Verify open jaws are EMPTY after release; if hooked on a pink tip, run bounded shake-off recovery safely
        centered over the target bin/station, re-verifying cam2 each step (Yubo #154 + live #152 + M7).

        For destination boxes (`KIT` / `REJECT`), `shake_max_open_mm <= 85 mm` (`<= ±42.5 mm`, staying >= 11.5 mm inside
        Small Box 7's 108 mm opening) and `shake_z_m = release_z` keep tips strictly inside the box footprint at low safe
        release height (NEVER shaking 140 mm tips high over the 108 mm box!), then lift back up cleanly once empty.
        Uses low-speed gripper cycles + relative `cur_j6 +- 15 deg` wrist_3 twists strictly clamped within
        `MAX_WRIST3_FROM_HOME_DEG` & `fk.JOINT_LIMITS_RAD[5]` and FK-verified before every move.
        Returns `(True, note)` only when cam2 confirms empty jaws; `(False, reason)` halts fail-closed (`block_stuck_on_tip`).
        """
        if self.dry_run_motions or not self.use_post_release_empty_check:
            return True, "post-release empty check skipped"

        def _stopped() -> bool:
            return (
                self._estop_latched.is_set()
                or self._soft_stopped.is_set()
                or stop_event.is_set()
                or (should_stop is not None and bool(should_stop()))
            )

        if _stopped():
            return False, "stopped before post-release empty check"

        moved_to_center = False
        if same_pose_empty_ref is not None and shake_center_pose is not None:
            self._move_pose(shake_center_pose, stop_event=stop_event)
            moved_to_center = True
            self._open_gripper_for_release(self.preopen_actual_mm(color), stop_event=stop_event, wide=True)

        cur_bgr = self._capture_cam2_held_bgr(stop_event)
        empty_ok, empty_note = verify_jaws_empty_cam2(
            cur_bgr, empty_ref_bgr=same_pose_empty_ref, color=color, held_ref=held_ref
        )
        if empty_ok:
            if ref_pose_name and cur_bgr is not None:
                self.capture_empty_jaw_reference(
                    stop_event, pose_name=ref_pose_name, move_to_pose=False, pre_captured_bgr=cur_bgr, verify_empty=False
                )
            return True, empty_note
        if empty_note == "cam2_unreadable":
            return False, f"post-release cam2 unreadable at {station_label} (refusing transit with unverified jaws)"

        # Block detected hooked on a pink tip or wedged in slot: center safely over target box/bin BEFORE shaking!
        if self.cell is None:
            return False, f"no cell connected for shake-off at {station_label} ({empty_note})"
        st = self.cell.state()
        if st.get("mode") != "ready":
            return False, f"arm not ready for shake-off at {station_label} ({st.get('mode')}; {empty_note})"
        transit_z = self._effective_transit_z_m()
        tcp = st.get("tcp_pose")

        box_shake = shake_max_open_mm is not None
        shake_open_mm = (
            min(float(shake_max_open_mm), max(self.preopen_actual_mm(color) + 15.0, 75.0))
            if box_shake
            else None
        )
        check_up_z = max(float(lift_after_shake_z_m or transit_z), transit_z)

        def _check_box_shake_width_safe(st_hint: dict | None = None) -> tuple[bool, str]:
            """(6) Verify actual measured gripper width <= narrow box limit BEFORE descending into 108 mm box."""
            if not box_shake or self.cell is None:
                return True, "ok"
            max_actual_mm = float(shake_max_open_mm) if shake_max_open_mm is not None else POST_RELEASE_BOX_SHAKE_OPEN_MM
            widths: list[float] = []
            gs_fn = getattr(self.cell, "gripper_state", None)
            if callable(gs_fn):
                try:
                    gs_m = gs_fn()
                    if isinstance(gs_m, dict) and gs_m.get("width") is not None:
                        wv = float(gs_m["width"])
                        if math.isfinite(wv):
                            widths.append(wv)
                except Exception:  # noqa: BLE001
                    pass
            st_check = st_hint
            if st_check is None:
                try:
                    st_check = self.cell.state()
                except Exception:  # noqa: BLE001
                    st_check = None
            if isinstance(st_check, dict):
                for key in ("gripper_width_m", "gripper_width"):
                    if st_check.get(key) is not None:
                        try:
                            wv = float(st_check[key])
                            if math.isfinite(wv):
                                widths.append(wv)
                        except (TypeError, ValueError):
                            pass
            if not widths:
                return False, f"refused box_shake descent at {station_label}: unreadable measured gripper width"
            w_meas = max(widths)
            if self.gripper_calib.has_width_map:
                max_raw_m = max(
                    max_actual_mm / 1000.0,
                    float(self.gripper_calib.reading_m_for_actual_mm(max_actual_mm)) + 0.003,
                )
            else:
                max_raw_m = max_actual_mm / 1000.0
            if w_meas > max_raw_m + 1e-6:
                return (
                    False,
                    f"refused box_shake descent at {station_label}: measured gripper_width={w_meas * 1000:.1f} mm "
                    f"exceeds narrow box limit ({max_raw_m * 1000:.1f} mm raw / <= {max_actual_mm:.0f} mm actual)",
                )
            return True, f"measured gripper_width={w_meas * 1000:.1f} mm <= {max_raw_m * 1000:.1f} mm"

        def _descend_for_box_shake() -> tuple[bool, str]:
            if not box_shake or shake_z_m is None or self.cell is None:
                return True, "ok"
            st_cur = self.cell.state()
            w_ok, w_note = _check_box_shake_width_safe(st_cur)
            if not w_ok:
                return False, w_note
            t_cur = st_cur.get("tcp_pose")
            if isinstance(t_cur, (list, tuple, np.ndarray)) and len(t_cur) >= 7 and float(t_cur[2]) > float(shake_z_m) + 0.002:
                tx_s = float(shake_center_xy[0]) if shake_center_xy is not None else float(t_cur[0])
                ty_s = float(shake_center_xy[1]) if shake_center_xy is not None else float(t_cur[1])
                self._safe_move_l(
                    [tx_s, ty_s, float(shake_z_m)],
                    [float(v) for v in t_cur[3:7]],
                    stop_event,
                    check_walls=False,
                    monotonic_z_dir="down",
                    label=f"shake_descend:{station_label}",
                    should_stop=should_stop,
                )
            return True, w_note

        def _lift_for_box_check() -> None:
            """Lift straight up to dest_pose check height (jaws kept <= shake_open_mm inside box) BEFORE cam2 check (#198)."""
            if not box_shake or self.cell is None:
                return
            st_cur = self.cell.state()
            t_cur = st_cur.get("tcp_pose")
            if isinstance(t_cur, (list, tuple, np.ndarray)) and len(t_cur) >= 7 and float(t_cur[2]) < check_up_z - 0.002:
                self._safe_move_l(
                    [float(t_cur[0]), float(t_cur[1]), check_up_z],
                    [float(v) for v in t_cur[3:7]],
                    stop_event,
                    check_walls=False,
                    monotonic_z_dir="up",
                    label=f"shake_lift:{station_label}",
                    should_stop=should_stop,
                )

        def _finalize_box_shake_empty(verified_bgr: np.ndarray | None) -> tuple[bool, str]:
            """Finalize verified-empty jaws after shake-off (#198 + (7)).

            (7): Over ANY destination box (`box_shake=True`, covering BOTH `kit_above` AND `reject_above` — both
            108 mm Small Box 7!), NEVER open to 140 mm at 0.297 m and drop the unused post-shake empty-ref wide-open
            capture; keep jaws narrowed (<= 85 mm / 67 mm actual) until back over `source_above`!
            """
            if box_shake:
                return True, "kept <=85 mm over destination box (no 140 mm wide open)"
            if ref_pose_name and verified_bgr is not None:
                self.capture_empty_jaw_reference(
                    stop_event,
                    pose_name=ref_pose_name,
                    move_to_pose=False,
                    pre_captured_bgr=verified_bgr,
                    verify_empty=False,
                )
            return True, "empty verified"

        # During box_shake, jaws stay narrowed (<= 85 mm / 67 mm actual) while checking UP at check_up_z; NEVER diff
        # narrow-jaw frames against a 138 mm wide-open same_pose_empty_ref (shifted pink tips would false-trigger diff!).
        shake_empty_ref = None if box_shake else same_pose_empty_ref

        if box_shake:
            # M7 + #198 + (6): Narrow to <= 85 mm (67 mm actual = +-33.5 mm, >= 20.5 mm inside 108 mm Small Box 7)
            # FIRST, and VERIFY measured gripper width BEFORE horizontal centering or descending into the box!
            assert shake_open_mm is not None
            self._command_gripper_mm(shake_open_mm, stop_event=stop_event)
            w_ok_init, w_note_init = _check_box_shake_width_safe()
            if not w_ok_init:
                return False, w_note_init
            if shake_center_xy is not None and isinstance(tcp, (list, tuple, np.ndarray)) and len(tcp) >= 7:
                cx_s, cy_s = float(shake_center_xy[0]), float(shake_center_xy[1])
                if math.hypot(float(tcp[0]) - cx_s, float(tcp[1]) - cy_s) > 0.002:
                    self._safe_move_l(
                        [cx_s, cy_s, max(float(tcp[2]), check_up_z)],
                        [float(v) for v in tcp[3:7]],
                        stop_event,
                        check_walls=False,
                        label=f"shake_center:{station_label}",
                        should_stop=should_stop,
                    )
        else:
            if isinstance(tcp, (list, tuple, np.ndarray)) and len(tcp) >= 7 and float(tcp[2]) < transit_z - 0.01:
                self.lift_straight_up(transit_z, stop_event=stop_event, raise_on_error=True)
                st = self.cell.state()
                tcp = st.get("tcp_pose")

            if not moved_to_center:
                if shake_center_pose is not None:
                    try:
                        self._move_pose(shake_center_pose, stop_event=stop_event)
                        moved_to_center = True
                    except Exception:  # noqa: BLE001
                        moved_to_center = False
                if not moved_to_center and shake_center_xy is not None and isinstance(tcp, (list, tuple, np.ndarray)) and len(tcp) >= 7:
                    cx_s, cy_s = float(shake_center_xy[0]), float(shake_center_xy[1])
                    cz_s = max(float(tcp[2]), transit_z)
                    self._safe_move_l(
                        [cx_s, cy_s, cz_s],
                        [float(v) for v in tcp[3:7]],
                        stop_event,
                        check_walls=False,
                        label=f"shake_center:{station_label}",
                        should_stop=should_stop,
                    )
                    moved_to_center = True

        # Phase 1: bounded low-speed gripper close/open cycles directly over the safe target box/bin.
        for cyc in range(POST_RELEASE_SHAKE_CYCLES):
            if _stopped():
                return False, f"stopped during shake-off gripper cycle {cyc + 1} at {station_label}"
            if box_shake:
                desc_ok, desc_note = _descend_for_box_shake()
                if not desc_ok:
                    return False, desc_note
            self._command_gripper_mm(POST_RELEASE_SHAKE_CLOSE_MM, stop_event=stop_event)
            if box_shake and shake_open_mm is not None:
                self._command_gripper_mm(shake_open_mm, stop_event=stop_event)
                # Lift straight back up to dest_pose height BEFORE cam2 check so Small Box 7 clears SLOT_CORE (#198)!
                _lift_for_box_check()
            else:
                self._open_gripper_for_release(self.preopen_actual_mm(color), stop_event=stop_event, wide=True)
            cur_bgr = self._capture_cam2_held_bgr(stop_event)
            empty_ok, empty_note = verify_jaws_empty_cam2(
                cur_bgr, empty_ref_bgr=shake_empty_ref, color=color, held_ref=held_ref
            )
            if empty_ok:
                fin_ok, fin_note = _finalize_box_shake_empty(cur_bgr)
                if not fin_ok:
                    return False, fin_note
                return True, f"cleared by shake gripper cycle {cyc + 1} ({empty_note}; {fin_note})"
            if empty_note == "cam2_unreadable":
                return False, f"post-release cam2 unreadable during shake cycle {cyc + 1} at {station_label}"

        # Phase 2: bounded relative wrist_3 twists (cur_j6 +- 15 deg), strictly clamped inside cable & joint limits
        # and verified with forgis.fk.check_batch before every move.
        move_j_fn = getattr(self.cell, "move_j", None)
        if callable(move_j_fn):
            from forgis import fk
            from forgis.cell import MoveRefused
            from forgis.ik_move import _verify_samples_with_fk_fence

            home_j6 = math.radians(_load_home_wrist3_deg())
            max_off = math.radians(MAX_WRIST3_FROM_HOME_DEG)
            lim_lo = float(fk.JOINT_LIMITS_RAD[5][0]) + float(fk.JOINT_LIMIT_MARGIN_RAD)
            lim_hi = float(fk.JOINT_LIMITS_RAD[5][1]) - float(fk.JOINT_LIMIT_MARGIN_RAD)
            # Also intersect with live cell capabilities() joint_min / joint_max when available (Yubo #154).
            cap_fn = getattr(self.cell, "capabilities", None)
            if callable(cap_fn):
                try:
                    caps = cap_fn()
                    if isinstance(caps, dict):
                        jmin = caps.get("joint_min")
                        jmax = caps.get("joint_max")
                        if isinstance(jmin, (list, tuple)) and len(jmin) >= 6 and math.isfinite(float(jmin[5])):
                            lim_lo = max(lim_lo, float(jmin[5]) + float(fk.JOINT_LIMIT_MARGIN_RAD))
                        if isinstance(jmax, (list, tuple)) and len(jmax) >= 6 and math.isfinite(float(jmax[5])):
                            lim_hi = min(lim_hi, float(jmax[5]) - float(fk.JOINT_LIMIT_MARGIN_RAD))
                except Exception:  # noqa: BLE001
                    pass
            j6_lo = max(lim_lo, home_j6 - max_off)
            j6_hi = min(lim_hi, home_j6 + max_off)
            twist_rad = math.radians(POST_RELEASE_SHAKE_TWIST_DEG)
            fk_floor = self._fk_floor_arg()
            ws_x = (self.workspace.x_min, self.workspace.x_max)

            for rnd in range(POST_RELEASE_SHAKE_TWIST_ROUNDS):
                if _stopped():
                    return False, f"stopped during shake-off wrist_3 twist {rnd + 1} at {station_label}"
                if box_shake:
                    desc_ok, desc_note = _descend_for_box_shake()
                    if not desc_ok:
                        return False, desc_note
                st_tw = self.cell.state()
                q_pos = st_tw.get("position")
                if not isinstance(q_pos, (list, tuple, np.ndarray)) or len(q_pos) < 6:
                    if box_shake:
                        _lift_for_box_check()
                    break
                q_base = np.asarray([float(v) for v in q_pos[:6]], dtype=np.float64)
                j6_plus = min(j6_hi, float(q_base[5]) + twist_rad)
                j6_minus = max(j6_lo, float(q_base[5]) - twist_rad)
                q_prev = q_base.copy()
                for j6_tgt in (j6_plus, j6_minus, float(q_base[5])):
                    if abs(j6_tgt - float(q_prev[5])) < 1e-3 and j6_tgt != float(q_base[5]):
                        continue
                    q_cand = q_base.copy()
                    q_cand[5] = j6_tgt
                    q_path = np.linspace(q_prev, q_cand, 8)
                    try:
                        # Pass workspace_x_m so reject_above (x=+0.543 m) & staging_above (x=+0.539 m) pass FK (#167)!
                        _verify_samples_with_fk_fence(q_path, fk_floor, workspace_x_m=ws_x)
                    except (MoveRefused, ValueError):
                        continue
                    self._check_not_stopped(stop_event)
                    move_j_fn(q_cand.tolist(), speed=self.move_j_speed, acceleration=0.5)
                    q_prev = q_cand
                if box_shake:
                    # Lift straight back up to dest_pose height BEFORE cam2 check so Small Box 7 clears SLOT_CORE (#198)!
                    _lift_for_box_check()
                cur_bgr = self._capture_cam2_held_bgr(stop_event)
                empty_ok, empty_note = verify_jaws_empty_cam2(
                    cur_bgr, empty_ref_bgr=shake_empty_ref, color=color, held_ref=held_ref
                )
                if empty_ok:
                    fin_ok, fin_note = _finalize_box_shake_empty(cur_bgr)
                    if not fin_ok:
                        return False, fin_note
                    return True, f"cleared by wrist_3 shake round {rnd + 1} ({empty_note}; {fin_note})"
                if empty_note == "cam2_unreadable":
                    return False, f"post-release cam2 unreadable during wrist_3 twist {rnd + 1} at {station_label}"

        return False, f"block still hooked on tip after shake-off at {station_label} ({empty_note})"

    def check_platform_transit_clear_cartesian(
        self,
        end_xyz: Sequence[float],
        quat: Sequence[float],
        *,
        start_xyz: Sequence[float] | None = None,
        min_clearance_m: float = PLATFORM_KEEPOUT_MARGIN_M,
        tip_clearance_m: float = 0.0045,
        tip_rise_m: float = 0.0,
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
                pt,
                R,
                table_z,
                tcp_T_camera=tcp_T_cam,
                min_clearance_m=min_clearance_m,
                tip_clearance_m=tip_clearance_m,
                tip_rise_m=tip_rise_m,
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
        tip_clearance_m: float = 0.0045,
        tip_rise_m: float = 0.0,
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
            cos_tilt = max(0.0, -float(fk.fk(q)[2, 2])) if tip_rise_m > 0.0 else 1.0
            ok, clr, msg = self.staging_platform.check_link_points_clear(
                pts,
                table_z,
                min_clearance_m=min_clearance_m,
                tip_clearance_m=tip_clearance_m,
                tip_rise_m=min(0.013, max(0.0, float(tip_rise_m))) * cos_tilt,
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

    def _safe_servo_stop(self) -> None:
        """Unconditionally end any active servo stream before standard move_l/move_j lifts (#162)."""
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
                if target is self.estop_cell and self.cell is not None and self.cell is not self.estop_cell:
                    continue
                return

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
        target_min_z = max(float(min_z_m), self._effective_transit_z_m())
        if self.dry_run_motions or self.cell is None:
            self._planned_motions.append(f"dry-run: lift straight up to z >= {target_min_z:.3f} m")
            return f"dry-run: lifted to {target_min_z:.3f} m"
        # Unconditionally stop any active servo stream even if cell reports mode == "ready" (Yubo 01:09 #162).
        self._safe_servo_stop()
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
        target_z = target_min_z
        if tcp[2] >= target_z - 0.002:
            return f"already at safe z={tcp[2]:.3f} m"
        pose = [tcp[0], tcp[1], target_z, tcp[3], tcp[4], tcp[5], tcp[6]]
        if self._has_raised_platform():
            ok_p, _, msg_p = self.check_platform_transit_clear_cartesian(pose[:3], pose[3:7], start_xyz=tcp[:3])
            if not ok_p:
                raise ValueError(f"staging platform keep-out refused lift_straight_up: {msg_p}")
        lift_tip_rise = 0.0
        lift_tip_floor = max(0.005, self.min_floor_clearance_m)
        if self.gripper_calib.has_width_map:
            try:
                gs = self.cell.gripper_state()
                w_m = gs.get("width") if isinstance(gs, dict) else None
                if w_m is not None and math.isfinite(float(w_m)):
                    actual_mm = self.gripper_calib.actual_mm_for_reading_m(float(w_m))
                    if actual_mm > 2.0:
                        # Under live w_block - 20 mm @ 40 N soft-tip squeeze, a real held block can read
                        # near close_stop (>= 15 mm actual) while tips clear the bin floor by +2.5 mm.
                        # Strictly on monotonic straight-up lifts (never when closed empty <= 2 mm), credit up to
                        # min(actual_mm + CLOSE_STOP_BELOW_BLOCK_MM, cap_mm) so IK fallback passes FK cleanly.
                        eff_rise_mm = actual_mm
                        if actual_mm >= MIN_CLOSE_STOP_ACTUAL_MM - 1.0:
                            cap_w = max(actual_mm, float(self._last_grasp_width_mm or FLAT_GRASP_LONG_RS_PRO_MM))
                            max_cal = self.gripper_calib.max_calibrated_actual_mm
                            if max_cal is not None:
                                cap_w = min(cap_w, float(max_cal))
                            eff_rise_mm = min(cap_w, actual_mm + CLOSE_STOP_BELOW_BLOCK_MM)
                        lift_tip_rise = min(0.013, max(0.0, self.gripper_calib.delta_m(eff_rise_mm)))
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
        check_bin_walls: bool = True,
    ) -> list[float]:
        """Stage 1 / post-flip hover TCP over a block's surface point `hit`, tool orientation as in tcp_pose:
        cam2 (54 mm off the TCP) centred over it, inspect_height_m above it (~30.5 cm cam2-to-surface, ~26 cm
        cam2-to-block). Over a staging pad (flat or raised), skips source_bin rim-wall lift so cam2 stays at the
        exact ~26 cm camera-to-block distance; inside source_bin, rises above the rim near a wall."""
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
        if over_plat or not check_bin_walls:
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
        `TCP z = pad_top_z + h_c_m + inspect_height_m` (giving cam2 height ~30.5 cm over the flat or raised pad,
        ~26-28 cm over a flat block — matching the distance where inspector `tau` was fitted!).
        """
        tx, ty = (
            (float(target_xy[0]), float(target_xy[1]))
            if target_xy is not None
            else self.staging_pad_release_xy(tcp_pose)
        )
        pad_z = self.staging_pad_z_m()
        return self.hover_xyz([tx, ty, pad_z + self.h_c_m], tcp_pose, check_bin_walls=False)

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
        should_stop: Callable[[], bool] | None = None,
        check_platform: bool = True,
    ) -> None:
        self._check_not_stopped(stop_event)
        if should_stop is not None and bool(should_stop()):
            raise RuntimeError("stopped by operator")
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
            eff_plat_tip_floor = (
                max(0.0005, float(min_fingertip_floor_m) - 0.0005)
                if min_fingertip_floor_m is not None
                else 0.0045
            )
            plat_ok, _, plat_msg = self.check_platform_transit_clear_cartesian(
                xyz,
                quat,
                start_xyz=start_xyz,
                tip_clearance_m=eff_plat_tip_floor,
                tip_rise_m=tip_rise_m,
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
                            eff_ik_tip_floor = (
                                float(min_fingertip_floor_m)
                                if min_fingertip_floor_m is not None
                                else max(0.005, self.min_floor_clearance_m)
                            )
                            pl_chk = plan_segmented_ik_path(
                                q_cur_arr,
                                [float(xyz[0]), float(xyz[1]), float(xyz[2]), *[float(v) for v in quat]],
                                floor=self._fk_floor_arg(),
                                monotonic_z_dir=monotonic_z_dir,
                                min_fingertip_floor_m=eff_ik_tip_floor,
                                workspace_x_m=(min(self.workspace.x_min, -0.55), max(self.workspace.x_max, 0.90)),
                                gripper_tip_rise_m=tip_rise_m,
                            )
                            fk_ok, _, fk_msg = self.check_platform_transit_clear_joints(
                                q_cur_arr,
                                pl_chk.sampled_joints,
                                tip_clearance_m=eff_plat_tip_floor,
                                tip_rise_m=tip_rise_m,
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
            should_stop=self._stop_predicate(stop_event, should_stop),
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
        check_walls: bool = True,
        should_stop: Callable[[], bool] | None = None,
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
                check_walls=check_walls,
                opening_mm=opening_mm,
                color=color,
                monotonic_z_dir="down",
                label="guarded descent",
                should_stop=should_stop,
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
            if wk is not None and len(wk) >= 3:
                dfz = abs(float(wk[2]) - fz0)
                if dfz > self.guarded_fz_n:
                    # Unexpected force contact: back off +12 mm straight up and abort descent (do NOT close!).
                    self._safe_move_l(
                        [grasp_xyz[0], grasp_xyz[1], z_k + 0.012],
                        quat,
                        stop_event,
                        speed=self.guarded_speed_m_s,
                        check_walls=check_walls,
                        opening_mm=opening_mm,
                        color=color,
                        monotonic_z_dir="up",
                        label="guarded contact backoff",
                        should_stop=should_stop,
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

            # M2/M3: verify jaws are empty BEFORE wide-opening over source_bin (prevents dropping a block left in
            # closed jaws after a fatal halt/restart!).
            jaws_ok, jaws_note = self._check_jaws_empty_before_wide_open(stop_event, context=self.source_pose)
            if not jaws_ok:
                return StageResult(
                    ok=False,
                    reason=jaws_note,
                    error_kind="jaws_occupied_at_start",
                    elapsed_s=time.monotonic() - t0,
                )

            self._open_gripper_for_release(self.preopen_actual_mm(), stop_event=stop_event, wide=True)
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
            in_bin: list[tuple[BlockDetection, np.ndarray, float | None, GraspPlan | None]] = []
            all_bin_xy: list[tuple[float, float]] = []
            sb = self.floor.source_bin
            rim_pref_xy = self._last_rim_flip_xy
            for cand in raw_dets:
                proj = self.calib.pixel_to_plane_base(
                    cand.u, cand.v, w, h, st["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m
                )
                if proj is None or not self.workspace.contains(proj):
                    continue
                px_f, py_f = float(proj[0]), float(proj[1])
                if sb is None or sb.contains(px_f, py_f):
                    all_bin_xy.append((px_f, py_f))
                if any(
                    math.hypot(px_f - ex, py_f - ey) <= EXCLUDED_TARGET_RADIUS_M
                    for ex, ey in self._excluded_targets_xy
                ):
                    continue  # skip previously refused wall_clearance / descent_contact target (#162)
                axes = self._block_axes_base_xy(cand, w, h, st["tcp_pose"])
                if axes is not None and not axes[3]:
                    continue  # reject merged multi-block cluster (> 75 mm long or > 58 mm short)
                cand_short_yaw = axes[0] if axes is not None else None
                cand_plan, wall_ok, _ = self.select_grasp_plan(
                    px_f,
                    py_f,
                    st["tcp_pose"][3:7],
                    z=None,
                    opening_mm=None,
                    color=cand.color,
                    block_angle_deg=cand.angle_deg,
                    block_short_yaw_rad=cand_short_yaw,
                    current_wrist3_rad=cur_w3,
                )
                if not wall_ok:
                    continue
                if rim_pref_xy is not None and math.hypot(px_f - rim_pref_xy[0], py_f - rim_pref_xy[1]) <= RIM_FLIP_PREFER_RADIUS_M:
                    cand = BlockDetection(
                        color=cand.color,
                        u=cand.u,
                        v=cand.v,
                        area_px=cand.area_px,
                        angle_deg=cand.angle_deg,
                        bbox=cand.bbox,
                        newly_appeared=True,
                        face_hint=cand.face_hint,
                        box_corners_px=cand.box_corners_px,
                    )
                in_bin.append((cand, proj, cand_short_yaw, cand_plan))

            self._last_survey_blocks = all_bin_xy
            in_bin_dets = [item[0] for item in in_bin]
            ranked = rank_candidates(
                in_bin_dets,
                needed_colors=needed_colors,
                image_size=(w, h),
                prev_detections=self._prev_detections,
            )
            if rim_pref_xy is not None and len(ranked) > 1:
                needed_set = set(needed_colors)
                proj_by_key = {(c.u, c.v, c.color): p for c, p, _, _ in in_bin}

                def _rim_sort_key(d: BlockDetection) -> tuple[int, int, float]:
                    p = proj_by_key.get((d.u, d.v, d.color))
                    if p is None:
                        return (1, 1, float("inf"))
                    dist = math.hypot(float(p[0]) - rim_pref_xy[0], float(p[1]) - rim_pref_xy[1])
                    if dist <= RIM_FLIP_PREFER_RADIUS_M:
                        return (0, 0 if (not needed_set or d.color in needed_set) else 1, dist)
                    return (1, 0, 0.0)

                ranked = sorted(ranked, key=_rim_sort_key)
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
            hit, chosen_short_yaw, chosen_plan = next(
                (proj, syaw, cplan)
                for cand, proj, syaw, cplan in in_bin
                if cand.u == chosen.u and cand.v == chosen.v and cand.color == chosen.color
            )
            self._target_candidate = chosen
            self._target_short_yaw_rad = chosen_short_yaw
            if rim_pref_xy is not None:
                self._last_rim_flip_xy = None

            # Move to hover with cam2 centered over the candidate (higher near a wall: hover_xyz)
            chosen_open_mm = chosen_plan.preopen_mm if chosen_plan is not None else self.preopen_actual_mm(chosen.color)
            hover_xyz = self.hover_xyz(hit, st["tcp_pose"], opening_mm=chosen_open_mm)
            self._safe_move_l(hover_xyz, list(st["tcp_pose"][3:]), stop_event, opening_mm=chosen_open_mm, label="hover")

            # PLAN.md §2.2 item 5 + #152: re-centre at hover — strictly SAME colour ONLY + max XY jump (<= 30 mm)
            # so we never snap onto a different-colour neighbour; fail CLOSED if close-up fails merged/wall checks!
            bgr_h, _, st_h = self.capture_settled_cam2(stop_event)
            if (
                bgr_h is not None
                and isinstance(st_h.get("tcp_pose"), (list, tuple, np.ndarray))
                and not stop_event.is_set()
                and not self._estop_latched.is_set()
            ):
                dets_h = detect_blocks(bgr_h, calib=self.calib, target_color=chosen.color)
                same_color = [d for d in dets_h if d.color == chosen.color]
                best_refined: np.ndarray | None = None
                best_det_h: BlockDetection | None = None
                best_yaw_h: float | None = None
                best_dist = float("inf")
                rejected_in_range_reason: str | None = None
                for det in same_color:
                    refined = self.calib.pixel_to_plane_base(
                        det.u, det.v, bgr_h.shape[1], bgr_h.shape[0],
                        st_h["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m,
                    )
                    if refined is None or not self.workspace.contains(refined):
                        continue
                    dist_xy = math.hypot(float(refined[0]) - float(hit[0]), float(refined[1]) - float(hit[1]))
                    if dist_xy > self.max_hover_redetect_jump_m:
                        continue
                    axes_h = self._block_axes_base_xy(det, bgr_h.shape[1], bgr_h.shape[0], st_h["tcp_pose"])
                    if axes_h is not None and not axes_h[3]:
                        rejected_in_range_reason = (
                            f"merged close-up footprint ({axes_h[1] * 1000:.0f}x{axes_h[2] * 1000:.0f} mm)"
                        )
                        continue
                    det_short_yaw = axes_h[0] if axes_h is not None else None
                    cur_w3_h = (
                        float(st_h["position"][5])
                        if isinstance(st_h.get("position"), (list, tuple, np.ndarray)) and len(st_h["position"]) >= 6
                        else None
                    )
                    _, ref_wall_ok, ref_wall_reason = self.select_grasp_plan(
                        float(refined[0]),
                        float(refined[1]),
                        st_h["tcp_pose"][3:7],
                        z=None,
                        opening_mm=None,
                        color=det.color,
                        block_angle_deg=det.angle_deg,
                        block_short_yaw_rad=det_short_yaw,
                        current_wrist3_rad=cur_w3_h,
                    )
                    if not ref_wall_ok:
                        rejected_in_range_reason = ref_wall_reason or "close-up yaw wall clearance refused"
                        continue
                    if dist_xy < best_dist:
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
                elif rejected_in_range_reason is not None:
                    self.record_excluded_target(hit)
                    self._target_xyz = None
                    self._target_candidate = None
                    self._target_short_yaw_rad = None
                    if not self.dry_run_motions:
                        self.lift_straight_up(self._effective_transit_z_m(), stop_event=stop_event)
                    return StageResult(
                        ok=False,
                        reason=f"hover re-detection refused target: {rejected_in_range_reason}",
                        error_kind="wall_clearance",
                        steps=2,
                        elapsed_s=time.monotonic() - t0,
                    )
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
        bgr, raw, st = self.capture_settled_cam2(stop_event, retries=3)
        if stop_event.is_set():
            return InspectionVerdict(None, False, 0.0, "stopped during inspection", "aborted", 0.0), raw
        if bgr is None and self.cell is not None:
            # #221 #6: Transient cam2 RPC failure during hold_and_inspect -> recoverable cam2_unavailable
            # (orchestrator skips & re-surveys instead of throwing an uninspected good block into REJECT!).
            return (
                InspectionVerdict(
                    color=None,
                    intact=False,
                    confidence=0.0,
                    defect_reason="cam2_unavailable: failed to capture cam2 frame after retries",
                    source="cam2_unavailable",
                    latency_s=0.0,
                    face="unknown",
                    outline_ok=False,
                ),
                None,
            )
        tcp_pose = st.get("tcp_pose") if isinstance(st, dict) else None
        self._last_inspect_tcp_pose = (
            [float(v) for v in tcp_pose]
            if isinstance(tcp_pose, (list, tuple, np.ndarray)) and len(tcp_pose) >= 7
            else None
        )
        if bgr is not None:
            ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok:
                raw = enc.tobytes()
        verdict = inspect_fn(raw)
        if bgr is not None and self._last_inspect_tcp_pose is not None:
            self.record_inspected_hover_target(verdict, bgr, self._last_inspect_tcp_pose)
        return verdict, raw

    def _acquire_hover_target(
        self,
        stop_event: threading.Event,
        expected_color: str | None = None,
        max_offset_m: float = HOVER_VERDICT_MAX_CENTER_OFFSET_M,
        inspected_xy: Sequence[float] | None = None,
    ) -> np.ndarray | None:
        """Acquire a fresh target inside source_bin matching the inspected block under the current hover pose (R3/L4).

        - L4: Retries transient cam2 RPC drops (3x, matching `hold_and_inspect`) and sets
          `_last_hover_acquire_error_kind = "cam2_unavailable"` (recoverable SKIP) on capture failure.
        - R3: Matches Stage-2 `detect_blocks` target within `<= max_offset_m` (default 15 mm) of the **inspected
          block's** projected XY (`inspected_xy` or `self._inspected_hover_xy` recorded during `hold_and_inspect`),
          so learned hovers 76-107 mm off image centre PASS cleanly; falls back to cam2 optical centre only when no
          prior inspection coordinates were recorded. Refuses neighbour swaps AND colour mismatches with
          `_last_hover_acquire_error_kind = "hover_target_mismatch"`!
        """
        self._last_hover_acquire_error = ""
        self._last_hover_acquire_error_kind = ""
        if self.cell is None:
            return None
        bgr_h, _, st_h = self.capture_settled_cam2(stop_event, retries=3)
        if bgr_h is None:
            self._last_hover_acquire_error_kind = "cam2_unavailable"
            self._last_hover_acquire_error = "cam2_unavailable: failed to capture cam2 frame during hover acquire after retries"
            return None
        if "tcp_pose" not in st_h:
            return None
        norm_exp = _normalize_held_color(expected_color) or self._inspected_hover_color
        eff_inspected_xy: tuple[float, float] | None = None
        if inspected_xy is not None and len(inspected_xy) >= 2:
            eff_inspected_xy = (float(inspected_xy[0]), float(inspected_xy[1]))
        elif self._inspected_hover_xy is not None:
            eff_inspected_xy = self._inspected_hover_xy
        inspected_lock_active = eff_inspected_xy is not None or self._inspected_hover_color is not None

        # R3 + #306 #6 (#307/#309): Detect ALL colours (so wrong-colour blocks at the inspected position are caught
        # and refused), relaxing solidity 0.75 -> 0.55 ONLY within ~15 mm of the locked inspected pixel & colour!
        locked_px_acq: tuple[float, float] | None = self._inspected_hover_px
        if locked_px_acq is None and eff_inspected_xy is None:
            locked_px_acq = (bgr_h.shape[1] / 2.0, bgr_h.shape[0] / 2.0)
        dets_all = detect_blocks(
            bgr_h,
            calib=self.calib,
            target_color=None,
            locked_px=locked_px_acq,
            locked_color=norm_exp,
        )
        if not dets_all:
            if inspected_lock_active:
                self._last_hover_acquire_error_kind = "hover_target_mismatch"
                self._last_hover_acquire_error = (
                    "inspected block not found in Stage-2 hover frame (0 detections); re-inspection required"
                )
            return None

        if eff_inspected_xy is not None:
            ref_xy = eff_inspected_xy
            ref_label = "inspected block"
        else:
            # Fallback when called directly without prior hold_and_inspect: cam2 optical centre on bin floor
            cam_center = self.calib.pixel_to_plane_base(
                bgr_h.shape[1] / 2.0, bgr_h.shape[0] / 2.0, bgr_h.shape[1], bgr_h.shape[0],
                st_h["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m,
            )
            ref_xy = (
                (float(cam_center[0]), float(cam_center[1]))
                if cam_center is not None
                else (float(st_h["tcp_pose"][0]), float(st_h["tcp_pose"][1]))
            )
            ref_label = "hover centre"

        best: np.ndarray | None = None
        best_det: BlockDetection | None = None
        best_yaw: float | None = None
        best_dist = float("inf")
        nearest_far_dist = float("inf")
        excluded_at_ref = False
        wrong_color_at_ref: tuple[float, str] | None = None
        unpickable_at_ref: tuple[float, np.ndarray, str] | None = None
        for det in dets_all:
            proj = self.calib.pixel_to_plane_base(
                det.u, det.v, bgr_h.shape[1], bgr_h.shape[0],
                st_h["tcp_pose"], floor=self.floor, z_offset_m=self.h_c_m,
            )
            if proj is None or not self.workspace.contains(proj):
                continue
            dist = math.hypot(float(proj[0]) - ref_xy[0], float(proj[1]) - ref_xy[1])
            if norm_exp is not None and det.color != norm_exp:
                if dist <= max_offset_m:
                    if wrong_color_at_ref is None or dist < wrong_color_at_ref[0]:
                        wrong_color_at_ref = (dist, det.color)
                elif dist < nearest_far_dist:
                    nearest_far_dist = dist
                continue
            if any(
                math.hypot(float(proj[0]) - ex, float(proj[1]) - ey) <= EXCLUDED_TARGET_RADIUS_M
                for ex, ey in self._excluded_targets_xy
            ):
                if dist <= max_offset_m:
                    excluded_at_ref = True
                continue  # skip previously refused wall_clearance / descent_contact target (M5/#258)
            axes_acq = self._block_axes_base_xy(det, bgr_h.shape[1], bgr_h.shape[0], st_h["tcp_pose"])
            if axes_acq is not None and not axes_acq[3]:
                # #306 #7: Match inspected block BEFORE footprint/wall filtering so an unpickable inspected block is
                # explicitly excluded + reported as `inspected_target_unpickable` (NEVER misreported as neighbour!).
                if dist <= max_offset_m and (unpickable_at_ref is None or dist < unpickable_at_ref[0]):
                    unpickable_at_ref = (
                        dist,
                        proj,
                        f"merged footprint ({axes_acq[1] * 1000:.0f}x{axes_acq[2] * 1000:.0f} mm)",
                    )
                continue
            det_short_yaw = axes_acq[0] if axes_acq is not None else None
            cur_w3_acq = (
                float(st_h["position"][5])
                if isinstance(st_h.get("position"), (list, tuple, np.ndarray)) and len(st_h["position"]) >= 6
                else None
            )
            _, wall_ok, wall_reason = self.select_grasp_plan(
                float(proj[0]),
                float(proj[1]),
                st_h["tcp_pose"][3:7],
                z=None,
                opening_mm=None,
                color=det.color,
                block_angle_deg=det.angle_deg,
                block_short_yaw_rad=det_short_yaw,
                current_wrist3_rad=cur_w3_acq,
            )
            if not wall_ok:
                # #306 #7: Inspected block exists in raw detections but fails wall clearance / wrist_3 cable limit!
                if dist <= max_offset_m and (unpickable_at_ref is None or dist < unpickable_at_ref[0]):
                    unpickable_at_ref = (dist, proj, wall_reason or "wall clearance / wrist_3 refused")
                continue
            if dist <= max_offset_m and dist < best_dist:
                best_dist = dist
                best = proj
                best_det = det
                best_yaw = det_short_yaw
            elif dist > max_offset_m and dist < nearest_far_dist:
                nearest_far_dist = dist
        if best is not None:
            self._target_candidate = best_det
            self._target_short_yaw_rad = best_yaw
            return best
        if unpickable_at_ref is not None:
            # #306 #7: Explicitly exclude the unpickable inspected block so we never loop back onto it!
            self.record_excluded_target(unpickable_at_ref[1])
            self._last_hover_acquire_error_kind = "inspected_target_unpickable"
            self._last_hover_acquire_error = (
                f"inspected block at {ref_label} unpickable ({unpickable_at_ref[2]}); excluded from run"
            )
        elif wrong_color_at_ref is not None:
            self._last_hover_acquire_error_kind = "hover_target_mismatch"
            self._last_hover_acquire_error = (
                f"colour mismatch at {ref_label}: expected {norm_exp}, saw {wrong_color_at_ref[1]} "
                f"({wrong_color_at_ref[0] * 1000:.1f} mm away); re-inspection required"
            )
        elif excluded_at_ref:
            self._last_hover_acquire_error_kind = "hover_target_mismatch"
            self._last_hover_acquire_error = f"block at {ref_label} is excluded; re-survey required"
        elif math.isfinite(nearest_far_dist):
            self._last_hover_acquire_error_kind = "hover_target_mismatch"
            self._last_hover_acquire_error = (
                f"refused uninspected neighbour {nearest_far_dist * 1000:.1f} mm off {ref_label} "
                f"(> {max_offset_m * 1000:.0f} mm); re-inspection required"
            )
        elif inspected_lock_active:
            # #258: EVERY inspected-block lock refusal MUST return hover_target_mismatch (RECOVERING), NEVER no_target (ERROR)!
            self._last_hover_acquire_error_kind = "hover_target_mismatch"
            self._last_hover_acquire_error = (
                f"inspected block at {ref_label} ungraspable or lost in Stage-2 hover; re-inspection required"
            )
        return None

    def _acquire_staging_target(
        self, stop_event: threading.Event, expected_color: str | None = None, max_offset_m: float = 0.14
    ) -> np.ndarray | None:
        """Locate the flipped block on the staging pad top plane `z = pad_top_z` (never bin_floor_z).

        On a raised staging platform (> 2 cm), strictly restricts cam2 detections to the platform top footprint
        (covering >= 10 cm toward the base where the block tumbles!) and never blindly falls back to the old
        release pose when cam2 returns a clear frame with no block on the platform. On a flat orange staging pad
        (H = 0), searches within `max_offset_m` (default 0.14 m) of `pad_xy` while ignoring any detections inside
        `source_bin`.
        """
        if self.cell is None:
            return None
        pad_z = self.staging_pad_z_m()
        st = self.cell.state()
        tcp = st.get("tcp_pose")
        if not tcp or len(tcp) < 7:
            return None
        raised = self._has_raised_platform()
        eff_max_offset = float(max_offset_m)
        if not raised and self._last_flip_pad_kind == "none":
            eff_max_offset = max(eff_max_offset, 0.18)
        if raised and self.staging_platform is not None:
            eff_max_offset = max(
                eff_max_offset,
                math.hypot(self.staging_platform.near_extent_m, self.staging_platform.half_width_m) + 0.02,
            )
        has_cam = hasattr(self.cell, "image") or "cam2" in self.cam_cells
        got_valid_frame = False
        sb = self.floor.source_bin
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
                ref_xy = (pad_rx, pad_ry)
                avoid_pt = self._resolve_flip_avoid_xy(pad_rx, pad_ry)
                best: np.ndarray | None = None
                best_dist = float("inf")
                for det in dets_h:
                    proj = self.calib.pixel_to_plane_base(
                        det.u, det.v, bgr_h.shape[1], bgr_h.shape[0],
                        st_h["tcp_pose"], plane_z_m=pad_z, z_offset_m=self.h_c_m,
                    )
                    if proj is None or not self.workspace.contains(proj):
                        continue
                    if sb is not None and sb.contains(float(proj[0]), float(proj[1])):
                        continue
                    if avoid_pt is not None and math.hypot(float(proj[0]) - avoid_pt[0], float(proj[1]) - avoid_pt[1]) < PUSH_OVER_REJECT_CLEARANCE_M:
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
        ~26 cm camera-to-block), re-survey on the staging pad plane `z = pad_top_z` (both flat orange pad and opt-in
        raised platform), and re-centre over the tumbled block before `hold_and_inspect()` and staging re-pick."""
        # Always clear any prior flip attempt's staging target before starting a fresh post-flip survey!
        self._staging_target_xyz = None
        if self.cell is None:
            return {"moved": False, "target_xyz": None, "reason": "no cell connected"}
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

        # 2. Re-survey the staging pad plane z = pad_top_z (restricted to platform footprint when raised)
        hit = self._acquire_staging_target(stop_event, expected_color=expected_color)
        if hit is None:
            return {"moved": True, "target_xyz": None, "hover_xyz": pad_hover, "reason": "no block detected on staging pad"}

        # 3. Re-centre cam2 directly over the tumbled block on the staging pad plane (if shifted > 8 mm)
        self._staging_target_xyz = hit
        st2 = self.cell.state()
        tcp2 = st2.get("tcp_pose") or tcp
        refined_hover = self.hover_xyz(hit, tcp2, check_bin_walls=False)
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
                "reason": "re-centred over tumbled block on staging pad",
            }
        return {
            "moved": True,
            "target_xyz": [float(v) for v in hit],
            "hover_xyz": pad_hover,
            "reason": "block detected on staging pad",
        }

    def _safe_wide_reopen_at_transit(
        self,
        stop_event: threading.Event,
        preopen_mm: float,
        *,
        context: str,
    ) -> tuple[bool, str]:
        """R2 + #306 #2 + M2 (#367): After recoverable descent_contact or stuck_open, confirm jaws empty then reopen WIDE (138 mm).

        - If refused ONLY on slot occupancy at z_clear (e.g. dark bin wall directly underneath), moves safely to
          `source_above` and re-checks there (using any cached same-width empty_ref at `source_above`):
            * If clear at `source_above`: reopens WIDE (138 mm) so next cycle starts cleanly (`0/40 jaws_occupied_at_start`)!
            * If STILL refused at `source_above` (genuinely wedged/occupied slot, tip contact, or unreadable cam2):
              sets `_last_transit_reopen_fatal = True` and halts fail-closed immediately as `cam2_verify_failed`
              (0 wide opens; NEVER returns a bogus 'recoverable' that leaves preopen jaws to fail next cycle!).
        - Real pink-tip hooked contact OR corrupt/unreadable cam2 ALWAYS sets `_last_transit_reopen_fatal = True`.
        """
        self._last_transit_reopen_fatal = False
        if self.dry_run_motions or self.cell is None:
            return True, "dry-run"
        cam2_cell = self.cam_cells.get("cam2", self.cell)
        has_cam2 = callable(getattr(cam2_cell, "image", None))
        if self.use_cam2_grasp_verify and has_cam2:
            jaws_ok, jaws_note, fail_kind = self._check_jaws_empty_before_wide_open_detail(
                stop_event, context=context, assume_open_jaws=True
            )
            if jaws_ok:
                self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=True)
                return True, f"reopened wide after confirming empty ({jaws_note})"
            if fail_kind in ("tip_contact", "cam2_unreadable"):
                self._last_transit_reopen_fatal = True
                return False, jaws_note
            # #306 #2 + M2 (#367): Refused ONLY on slot_occupied at z_clear (e.g. near dark bin wall) -> move safely to
            # source_above and re-check there (leveraging same-width empty_ref if cached). If STILL occupied at
            # source_above, halt fail-closed immediately (NEVER leave occupied preopen jaws for next cycle!).
            moved_to_sa = False
            try:
                self._move_pose(self.source_pose, stop_event=stop_event)
                moved_to_sa = True
            except Exception:  # noqa: BLE001
                moved_to_sa = False
            if moved_to_sa:
                sa_ok, sa_note, _ = self._check_jaws_empty_before_wide_open_detail(
                    stop_event, context=f"{context}:{self.source_pose}", assume_open_jaws=True
                )
                if sa_ok:
                    self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=True)
                    return True, f"reopened wide at {self.source_pose} after slot retry ({sa_note})"
                self._last_transit_reopen_fatal = True
                return False, f"jaws still occupied/ambiguous at {self.source_pose} ({sa_note}); halting fail-closed"
            self._last_transit_reopen_fatal = True
            return False, f"slot occupied at transit ({jaws_note}) and could not move to {self.source_pose}; halting fail-closed"
        # Minimal no-cam2 stub: only call gripper_open() if exposed so pre-open-only stubs keep exact move counts.
        if callable(getattr(self.cell, "gripper_open", None)):
            self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=True)
            return True, "reopened wide (no cam2)"
        return True, "no cam2/gripper_open"

    def _open_gripper_for_release(
        self,
        preopen_mm: float,
        stop_event: threading.Event | None = None,
        *,
        wide: bool = False,
    ) -> float | None:
        """Open gripper after release or in-bin abort.

        - `wide=True` (above-rim releases at KIT / REJECT / STAGING / rim-ledge flip; Yubo #154): calls full
          `gripper_open()` so blocks squeezed at `w_block - 20 mm @ 40 N` drop cleanly without wedging on soft pink
          tips and both open tips sit cleanly in view for post-release empty-jaw verification.
        - `wide=False` (in-bin reopen after miss/error): stays at calibrated `preopen_mm` to respect bin wall clearance.
        """
        if wide:
            self._check_not_stopped(stop_event)
            if self.dry_run_motions:
                self._planned_motions.append("dry-run: gripper_open()")
                return self.gripper_calib.open_width_m
            open_fn = getattr(self.cell, "gripper_open", None)
            if callable(open_fn):
                open_fn()
                gs_o = self.cell.gripper_state()
                return gs_o.get("width") if isinstance(gs_o, dict) else None
            max_cal = self.gripper_calib.max_calibrated_actual_mm
            wide_mm = float(max_cal) if max_cal is not None else max(float(preopen_mm) + 30.0, 90.0)
            self._command_gripper_mm(wide_mm, stop_event=stop_event)
            gs_o = self.cell.gripper_state()
            return gs_o.get("width") if isinstance(gs_o, dict) else None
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

    def grasp_and_lift_from_bin(
        self,
        stop_event: threading.Event,
        *,
        expected_color: str | None = None,
        needed_colors: Sequence[str] | None = None,
        target_xyz: Sequence[float] | None = None,
        survey_if_needed: bool = True,
        from_staging: bool = False,
        verify_grasp: bool = True,
        prompt: str = "",
        should_stop: Callable[[], bool] | None = None,
    ) -> StageResult:
        """Grasp-only step with dual-axis (`short 46.5 mm -> long 60.0 mm`) + `<= 30 deg` widened-preopen wall-safe
        grasp planning, live-proven `w_block - 20 mm @ 40 N` squeeze, and gripper-masked wrist-`cam2` held verification.

        Live squeeze math (2026-12-13 00:36 bench + Yubo 00:41 approval):
          - Tips sit nominally `+2.5 mm` over the bin floor at `w_block` and `>= +5.0 mm` at `w_preopen` on descent.
          - Close target is `max(w_block - 20 mm, 15 mm)` at `close_force_n = 40 N` (RS PRO short `26.5 mm`, long
            `40.0 mm`, WTN 4 `20.9 mm`). On an empty miss, the soft pink foam tips flex by `-0.7 mm` (RS PRO short),
            `-1.7 mm` (RS PRO long), or `-0.7 mm` (WTN 4) — acceptable at 40 N with soft tips; every miss clears target
            state so the next cycle MUST re-survey the bin.
          - Encoder width alone is unreliable both ways (soft-tip compression reads narrow on a hit, floor stall can
            read wide on a miss), so encoder readback is used ONLY for: (a) pre-open verification (`>= preopen - 3 mm`,
            fail-closed `gripper_preopen_failed`), and (b) gross stuck-open check after close (`> preopen_raw - 5 mm`).
          - Wrist-`cam2` verification (Yubo 00:34 rule): capture closed bottom ref -> lift straight up directly to
            transit Z (`>= +15 cm`, zero horizontal transit) -> verify via `verify_held_block_cam2()`. On unreadable or
            ambiguous `cam2`, fail closed (`cam2_verify_failed`, fatal `Stage.ERROR`) and NEVER open high over the bin!
            Only reopen to re-survey when `cam2` explicitly confirms empty.
        """
        t0 = time.monotonic()
        self._last_grasp_checkpoints = None
        self._last_grasp_tcp_z_m = None
        self._last_grasp_floor_z_m = None
        self._last_grasp_width_mm = None
        self._last_preopen_mm = None
        self._last_grasp_plan = None
        self._last_held_cam2_ref = None

        def _stopped() -> bool:
            return (
                self._estop_latched.is_set()
                or self._soft_stopped.is_set()
                or stop_event.is_set()
                or (should_stop is not None and bool(should_stop()))
            )

        def _fmt_w(w_val: float | None, ok_flag: bool) -> str:
            tag = "ok" if ok_flag else "FAIL"
            return f"{w_val * 1000:.1f}mm({tag})" if w_val is not None else f"None({tag})"

        if self._estop_latched.is_set():
            return StageResult(ok=False, reason="E-STOP latched; reset required", error_kind="estopped")
        if _stopped():
            return StageResult(ok=False, reason="stopped by operator", error_kind="stopped")
        calib_err = self._require_live_calibration()
        if calib_err:
            return StageResult(ok=False, reason=calib_err, error_kind="uncalibrated", elapsed_s=time.monotonic() - t0)
        if from_staging:
            plat_err = self._require_staging_platform_calibration()
            if plat_err:
                return StageResult(ok=False, reason=plat_err, error_kind="uncalibrated", elapsed_s=time.monotonic() - t0)

        transit_z = self._effective_transit_z_m()
        try:
            # Optional survey first if caller asked for standalone survey-and-grasp with no target set yet.
            if target_xyz is None and not from_staging and self._target_xyz is None and survey_if_needed:
                cols = (
                    (expected_color,)
                    if expected_color
                    else (tuple(needed_colors) if needed_colors else ("beige", "black", "blue"))
                )
                s1_prompt = prompt or f"approach and inspect the {expected_color or 'terminal'} block"
                s1_res = self.run_stage1(s1_prompt, stop_event, needed_colors=cols)
                if not s1_res.ok:
                    return s1_res

            if _stopped():
                return StageResult(
                    ok=False, reason="stopped before grasp", error_kind="stopped", elapsed_s=time.monotonic() - t0
                )
            self._check_not_stopped(stop_event)

            # Defense-in-depth (PR #34 HIGH #7): verify arm ready, wrist_3 guard, and hover tilt <= 10 deg
            # BEFORE acquiring or descending so a tilted hover fails closed cleanly with straight-up lift!
            st: dict[str, Any] = self.cell.state() if self.cell is not None else {}
            if not self.dry_run_motions and st.get("mode") != "ready":
                err_kind = "protective_stop" if "protective" in str(st.get("mode", "")).lower() else "not_ready"
                return StageResult(
                    ok=False, reason=f"arm not ready ({st.get('mode')})", error_kind=err_kind, elapsed_s=time.monotonic() - t0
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

            acquired_fresh = False
            if target_xyz is not None:
                arr = np.asarray([_finite_float(v, "target_xyz") for v in target_xyz[:3]], dtype=np.float64)
                if arr.shape != (3,) or not self.workspace.contains(arr):
                    return StageResult(
                        ok=False,
                        reason=f"target_xyz {[round(float(v), 4) for v in arr]} outside safe workspace",
                        error_kind="no_target",
                        elapsed_s=time.monotonic() - t0,
                    )
                hit: np.ndarray | None = arr
                acquired_fresh = True
            elif from_staging:
                hit = self._acquire_staging_target(stop_event, expected_color=expected_color)
                acquired_fresh = True
                if hit is None:
                    self.lift_straight_up(0.25, stop_event=stop_event)
                    return StageResult(
                        ok=False,
                        reason="no valid target under staging_above inside workspace for staging re-pick",
                        error_kind="no_target",
                        elapsed_s=time.monotonic() - t0,
                    )
            else:
                hit = self._target_xyz
                if hit is None:
                    # Learned Stage 1 + Scripted Stage 2: acquire fresh target directly under hover
                    hit = self._acquire_hover_target(stop_event, expected_color=expected_color)
                    acquired_fresh = True
                    if hit is None:
                        self.lift_straight_up(0.25, stop_event=stop_event)
                        err_kind = self._last_hover_acquire_error_kind or "no_target"
                        err_msg = (
                            self._last_hover_acquire_error
                            or "no fresh target under hover inside source_bin for scripted stage 2"
                        )
                        return StageResult(
                            ok=False,
                            reason=err_msg,
                            error_kind=err_kind,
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
            norm_target_col = _normalize_held_color(target_color)
            target_short_yaw = self._target_short_yaw_rad

            # Fresh pre-descent close-up re-detection when hovering with cam2 over source_bin (strictly target_color ONLY!).
            cam2_cell = self.cam_cells.get("cam2", self.cell)
            if (
                not from_staging
                and not acquired_fresh
                and not self.dry_run_motions
                and cam2_cell is not None
                and callable(getattr(cam2_cell, "image", None))
            ):
                try:
                    bgr_pre, _, st_pre = self.capture_settled_cam2(stop_event, retries=1)
                except Exception:
                    bgr_pre, st_pre = None, {}
                if bgr_pre is not None and isinstance(st_pre.get("tcp_pose"), (list, tuple, np.ndarray)):
                    locked_px_pre = self._inspected_hover_px or (bgr_pre.shape[1] / 2.0, bgr_pre.shape[0] / 2.0)
                    dets_pre = detect_blocks(
                        bgr_pre,
                        calib=self.calib,
                        target_color=norm_target_col,
                        locked_px=locked_px_pre,
                        locked_color=norm_target_col,
                    )
                    if norm_target_col:
                        dets_pre = [d for d in dets_pre if d.color == norm_target_col]
                    best_pre_hit: np.ndarray | None = None
                    best_pre_yaw: float | None = None
                    best_pre_det: BlockDetection | None = None
                    best_pre_dist = float("inf")
                    rejected_pre_reason: str | None = None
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
                        d_xy = math.hypot(float(proj_p[0]) - float(hit[0]), float(proj_p[1]) - float(hit[1]))
                        if d_xy > self.max_hover_redetect_jump_m:
                            continue
                        axes_p = self._block_axes_base_xy(det_p, bgr_pre.shape[1], bgr_pre.shape[0], st_pre["tcp_pose"])
                        if axes_p is not None and not axes_p[3]:
                            rejected_pre_reason = (
                                f"merged close-up footprint ({axes_p[1] * 1000:.0f}x{axes_p[2] * 1000:.0f} mm)"
                            )
                            continue
                        syaw_p = axes_p[0] if axes_p is not None else None
                        _, ok_p, reason_p = self.select_grasp_plan(
                            float(proj_p[0]),
                            float(proj_p[1]),
                            st_pre["tcp_pose"][3:7],
                            z=None,
                            opening_mm=None,
                            color=det_p.color,
                            block_angle_deg=det_p.angle_deg,
                            block_short_yaw_rad=syaw_p,
                            current_wrist3_rad=pre_w3,
                        )
                        if not ok_p:
                            rejected_pre_reason = reason_p or "close-up yaw wall clearance refused"
                            continue
                        if d_xy < best_pre_dist:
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
                    elif rejected_pre_reason is not None:
                        self.record_excluded_target(hit)
                        self.lift_straight_up(transit_z, stop_event=stop_event)
                        return StageResult(
                            ok=False,
                            reason=f"pre-descent hover re-detection refused target: {rejected_pre_reason}",
                            error_kind="wall_clearance",
                            elapsed_s=time.monotonic() - t0,
                        )

            pick_check_walls = not from_staging
            grasp_plan: GraspPlan | None = None
            if from_staging:
                grasp_w_mm = self.grasp_width_mm_for_color(target_color)
                preopen_mm = self.preopen_actual_mm(target_color, width_mm=grasp_w_mm)
                close_stop_mm = self.close_stop_actual_mm(target_color, width_mm=grasp_w_mm)
                grasp_z = self.safe_staging_grasp_z_m(float(hit[0]), float(hit[1]), width_mm=grasp_w_mm)
                grasp_quat = quat
            else:
                # Dual-axis (short 46.5 mm first -> long 60.0 mm fallback) + <= 30 deg yaw relaxation with widened
                # pre-open, strictly gated by check_bin_wall_clearance UNCHANGED & wrist_3 cable limits.
                block_angle = self._target_candidate.angle_deg if self._target_candidate is not None else None
                grasp_plan, wall_ok, wall_reason = self.select_grasp_plan(
                    float(hit[0]),
                    float(hit[1]),
                    quat,
                    z=None,
                    opening_mm=None,
                    color=target_color,
                    block_angle_deg=block_angle,
                    block_short_yaw_rad=target_short_yaw,
                    current_wrist3_rad=cur_w3_s2,
                )
                if not wall_ok or grasp_plan is None:
                    self.record_excluded_target(hit)
                    if not self.dry_run_motions:
                        self.lift_straight_up(transit_z, stop_event=stop_event)
                    return StageResult(
                        ok=False,
                        reason=f"grasp orientation refused: {wall_reason}",
                        error_kind="wall_clearance",
                        elapsed_s=time.monotonic() - t0,
                    )
                grasp_quat = grasp_plan.quat
                grasp_w_mm = grasp_plan.grasp_width_mm
                preopen_mm = grasp_plan.preopen_mm
                close_stop_mm = grasp_plan.close_stop_mm
                grasp_z = grasp_plan.grasp_z_m

            self._last_grasp_plan = grasp_plan
            self._last_grasp_width_mm = grasp_w_mm
            self._last_preopen_mm = preopen_mm

            above = [float(hit[0]), float(hit[1]), max(grasp_z + self.approach_height_m, transit_z)]
            grasp = [float(hit[0]), float(hit[1]), grasp_z]
            test_lift_z = min(transit_z, float(grasp[2]) + 0.030)
            lift_target_z = max(transit_z, float(grasp_z) + HELD_MIN_LIFT_FOR_CAM2_M)
            lift = [float(hit[0]), float(hit[1]), lift_target_z]
            self._last_grasp_hit_xy = (float(hit[0]), float(hit[1]))

            # Item 9b (#222): Now that learned Stage 1 holds the gripper (PR #52), the FIRST jaw opening after a
            # restart with a block left in closed jaws can be Stage 2's pre-open at hover height! Whenever pre-open
            # would WIDEN the jaws (cur_width_m < target_preopen_m - 0.002), verify jaws are empty BEFORE opening!
            if not self.dry_run_motions and self.cell is not None:
                cur_w_pre: float | None = None
                gs_pre_fn = getattr(self.cell, "gripper_state", None)
                if callable(gs_pre_fn):
                    try:
                        gs_pre = gs_pre_fn()
                        if isinstance(gs_pre, dict) and gs_pre.get("width") is not None:
                            w_v = float(gs_pre["width"])
                            if math.isfinite(w_v):
                                cur_w_pre = w_v
                    except Exception:  # noqa: BLE001
                        cur_w_pre = None
                target_preopen_rd_m = self.gripper_calib.reading_m_for_actual_mm(preopen_mm)
                if cur_w_pre is not None and cur_w_pre < target_preopen_rd_m - 0.002:
                    jaws_ok, jaws_note = self._check_jaws_empty_before_wide_open(
                        stop_event, context="stage2_preopen"
                    )
                    if not jaws_ok:
                        return StageResult(
                            ok=False,
                            reason=jaws_note,
                            error_kind="jaws_occupied_at_start",
                            last_gripper_width_m=cur_w_pre,
                            elapsed_s=time.monotonic() - t0,
                        )

            # Pre-open to selected preopen_mm via calibrated width map, and strictly verify the gripper actually
            # opened >= preopen - 3 mm BEFORE descending (Yubo HIGH #1)!
            preopen_ok, preopen_w_m, preopen_note = self._command_gripper_mm(
                preopen_mm, stop_event=stop_event, verify_open_tol_mm=PREOPEN_VERIFY_TOL_MM
            )
            if not preopen_ok:
                if not self.dry_run_motions:
                    self.lift_straight_up(transit_z, stop_event=stop_event)
                return StageResult(
                    ok=False,
                    reason=f"refused descent: {preopen_note}",
                    error_kind="gripper_preopen_failed",
                    last_gripper_width_m=preopen_w_m,
                    elapsed_s=time.monotonic() - t0,
                )
            if _stopped():
                return StageResult(
                    ok=False, reason="stopped before approach", error_kind="stopped", elapsed_s=time.monotonic() - t0
                )
            self._safe_move_l(
                above,
                grasp_quat,
                stop_event,
                check_walls=pick_check_walls,
                opening_mm=preopen_mm,
                color=target_color,
                label="approach",
                should_stop=should_stop,
            )
            if _stopped():
                return StageResult(
                    ok=False, reason="stopped before descent", error_kind="stopped", elapsed_s=time.monotonic() - t0
                )
            desc_ok, desc_reason = self._guarded_descend(
                grasp,
                grasp_quat,
                stop_event,
                opening_mm=preopen_mm,
                color=target_color,
                check_walls=pick_check_walls,
                should_stop=should_stop,
            )
            if not desc_ok:
                self.record_excluded_target(hit)
                if not self.dry_run_motions:
                    self.lift_straight_up(transit_z, stop_event=stop_event)
                    reopen_ok, reopen_note = self._safe_wide_reopen_at_transit(
                        stop_event, preopen_mm, context="descent_contact_reopen"
                    )
                    if not reopen_ok and self._last_transit_reopen_fatal:
                        return StageResult(
                            ok=False,
                            reason=f"descent_contact jaws not empty at transit: {reopen_note} ({desc_reason})",
                            error_kind="cam2_verify_failed",
                            elapsed_s=time.monotonic() - t0,
                        )
                return StageResult(
                    ok=False,
                    reason=desc_reason,
                    error_kind="descent_contact",
                    elapsed_s=time.monotonic() - t0,
                )

            if _stopped():
                return StageResult(
                    ok=False, reason="stopped before close", error_kind="stopped", elapsed_s=time.monotonic() - t0
                )
            self._check_not_stopped(stop_event)
            close_cmd_m = self.close_stop_command_m(target_color, width_mm=grasp_w_mm)
            close_force = self.close_force_for_grip(
                target_color,
                side=grasp_plan.side if grasp_plan is not None else None,
                width_mm=grasp_w_mm,
            )
            phase2_z = min(lift_target_z, float(grasp[2]) + self.two_phase_lift_m)
            phase2_xyz = [float(grasp[0]), float(grasp[1]), phase2_z]
            full_close_cmd_m = self.two_phase_full_close_command_m()
            if self.dry_run_motions:
                self._planned_motions.append(
                    f"dry-run: gripper_move(close={close_cmd_m:.4f} m <- {close_stop_mm:.1f} mm, force={close_force})"
                )
                w_close: float | None = self.gripper_calib.reading_m_for_actual_mm(grasp_w_mm)
                measured_grasp_tcp_z: float | None = float(grasp_z)
            else:
                self.cell.gripper_move(close_cmd_m, close_force)
                gs_a = self.cell.gripper_state()
                w_close = gs_a.get("width") if isinstance(gs_a, dict) else None
                st_close = self.cell.state()
                tcp_close = st_close.get("tcp_pose") if isinstance(st_close, dict) else None
                measured_grasp_tcp_z = (
                    float(tcp_close[2])
                    if isinstance(tcp_close, (list, tuple, np.ndarray))
                    and len(tcp_close) >= 3
                    and math.isfinite(float(tcp_close[2]))
                    else None
                )

            # #132.2: Refuse fail-closed if actual grasp TCP z deviates > 10 mm from planned grasp_z!
            if (
                not self.dry_run_motions
                and measured_grasp_tcp_z is not None
                and abs(measured_grasp_tcp_z - float(grasp_z)) > 0.010
            ):
                self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=False)
                self.lift_straight_up(transit_z, stop_event=stop_event)
                return StageResult(
                    ok=False,
                    reason=(
                        f"refused grasp: measured grasp_tcp_z={measured_grasp_tcp_z:.4f} m differs from "
                        f"planned grasp_z={float(grasp_z):.4f} m by "
                        f"{(measured_grasp_tcp_z - float(grasp_z)) * 1000:+.1f} mm (> 10 mm)"
                    ),
                    error_kind="grasp_z_mismatch",
                    min_gripper_width_m=w_close,
                    last_gripper_width_m=w_close,
                    steps=4,
                    elapsed_s=time.monotonic() - t0,
                )

            grasp_floor_z = (
                max(self.staging_pad_z_m(), self.floor_under_m(float(hit[0]), float(hit[1])))
                if from_staging
                else self.floor.z_at(float(hit[0]), float(hit[1]))
            )
            self._last_grasp_tcp_z_m = measured_grasp_tcp_z
            self._last_grasp_floor_z_m = float(grasp_floor_z)

            # Credit calibrated post-close tip rise on monotonic straight-up lifts so IK fallback clears FK safely
            # even when soft-tip squeeze compresses encoder width down to w_block - 20 mm (close_stop >= 15 mm).
            lift_tip_rise: float | None = None
            lift_tip_floor: float | None = None
            if self.gripper_calib.has_width_map:
                if w_close is not None and math.isfinite(float(w_close)):
                    actual_held_mm = self.gripper_calib.actual_mm_for_reading_m(float(w_close))
                else:
                    actual_held_mm = close_stop_mm
                eff_lift_w_mm = (
                    max(actual_held_mm, grasp_w_mm)
                    if actual_held_mm >= MIN_CLOSE_STOP_ACTUAL_MM - 1.0
                    else actual_held_mm
                )
                lift_tip_rise = min(0.013, max(0.0, self.gripper_calib.delta_m(eff_lift_w_mm)))
                if lift_tip_rise > 0.0:
                    lift_tip_floor = MIN_CLOSE_STOP_FLOOR_CLEARANCE_M

            side_tag = (
                f" [{grasp_plan.side} {grasp_w_mm:.1f}mm, {grasp_plan.align_off_deg:+.0f}deg]"
                if grasp_plan is not None
                else ""
            )

            # PRIMARY LIVE PATH: gripper-masked wrist-cam2 3-step held verification (#150/#151 + Yubo 00:34 rule).
            if self.use_cam2_grasp_verify and verify_grasp and not self.dry_run_motions:
                # Gross stuck-open guard ONLY (never reject a real w_block - 20 mm compressed hold!).
                preopen_ref_m = (
                    self.gripper_calib.reading_m_for_actual_mm(preopen_mm)
                    if self.gripper_calib.has_width_map
                    else self.gripper_calib.actual_mm_to_command_m(preopen_mm)
                )
                stuck_open = (
                    w_close is None
                    or not math.isfinite(float(w_close))
                    or float(w_close) > preopen_ref_m - STUCK_OPEN_MARGIN_M
                )
                if stuck_open:
                    self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=False)
                    self.lift_straight_up(transit_z, stop_event=stop_event)
                    reopen_ok, reopen_note = self._safe_wide_reopen_at_transit(
                        stop_event, preopen_mm, context="stuck_open_reopen"
                    )
                    w_s = f"{float(w_close) * 1000:.1f}mm" if w_close is not None else "None"
                    if not reopen_ok and self._last_transit_reopen_fatal:
                        return StageResult(
                            ok=False,
                            reason=f"stuck_open jaws not empty at transit: {reopen_note} (w={w_s})",
                            error_kind="cam2_verify_failed",
                            min_gripper_width_m=w_close,
                            last_gripper_width_m=w_close,
                            steps=4,
                            elapsed_s=time.monotonic() - t0,
                        )
                    return StageResult(
                        ok=False,
                        reason=(
                            f"missed grasp after close: gripper failed to close / stuck open "
                            f"(w={w_s} > {(preopen_ref_m - STUCK_OPEN_MARGIN_M) * 1000:.1f}mm)"
                        ),
                        error_kind="missed_grasp",
                        min_gripper_width_m=w_close,
                        last_gripper_width_m=w_close,
                        steps=4,
                        elapsed_s=time.monotonic() - t0,
                    )

                # Step A (bottom closed): capture reference cam2 frame. Do NOT open at bottom!
                bottom_bgr = self._capture_cam2_held_bgr(stop_event)
                bottom_slot = assess_held_slot_cam2(bottom_bgr, target_color, stage="bottom")

                if _stopped():
                    return StageResult(
                        ok=False,
                        reason="stopped before lift",
                        error_kind="stopped",
                        min_gripper_width_m=w_close,
                        elapsed_s=time.monotonic() - t0,
                    )

                # Step B: lift straight up directly to transit Z (>= +15 cm, ZERO horizontal transit!) so any
                # floor-left block shifts completely out of SLOT_CORE before comparing!
                if not from_staging:
                    self._invalidate_empty_jaw_ref(self.source_pose)
                if self.use_two_phase_close:
                    # Two-phase force-limited close (Yubo 04:05 FINAL spec, #221):
                    #   1. Slow +2.0 cm initial free-air lift (~0.03 m/s, wall-checked monotonic up): puts 0 mm closed
                    #      tips >= +13.1..+16.5 mm in free air; any 1-2 cm slip back into bin is harmless.
                    #   2. Phase 2 full force-limited close (command_m_for_actual_mm(0.0) @ close_force) + settle ->
                    #      encoder width cleanly drops to empty_close_m (~15.9 mm) on any miss or slip!
                    #   3. Finish straight-up lift to transit_z (>= +15 cm so floor blocks clear SLOT_CORE) with
                    #      gripper_tip_rise_m=0.0 (no open-jaw credit needed in free air!) and combine width_held + cam2.
                    self._safe_move_l(
                        phase2_xyz,
                        grasp_quat,
                        stop_event,
                        speed=self.two_phase_lift_speed_m_s,
                        check_walls=pick_check_walls,
                        opening_mm=preopen_mm,
                        color=target_color,
                        monotonic_z_dir="up",
                        label="post-grasp +2cm free-air lift",
                        gripper_tip_rise_m=lift_tip_rise,
                        min_fingertip_floor_m=lift_tip_floor,
                        should_stop=should_stop,
                    )
                    if _stopped():
                        return StageResult(
                            ok=False,
                            reason="stopped before phase-2 close",
                            error_kind="stopped",
                            min_gripper_width_m=w_close,
                            elapsed_s=time.monotonic() - t0,
                        )
                    self._check_not_stopped(stop_event)
                    self.cell.gripper_move(full_close_cmd_m, close_force)
                    if self.two_phase_settle_s > 0.0:
                        deadline_p2 = time.monotonic() + self.two_phase_settle_s
                        while time.monotonic() < deadline_p2:
                            if _stopped():
                                return StageResult(
                                    ok=False,
                                    reason="stopped during phase-2 close settle",
                                    error_kind="stopped",
                                    min_gripper_width_m=w_close,
                                    elapsed_s=time.monotonic() - t0,
                                )
                            time.sleep(min(0.02, max(0.0, deadline_p2 - time.monotonic())))
                    if _stopped():
                        return StageResult(
                            ok=False,
                            reason="stopped after phase-2 close",
                            error_kind="stopped",
                            min_gripper_width_m=w_close,
                            elapsed_s=time.monotonic() - t0,
                        )
                    gs_p2 = self.cell.gripper_state()
                    w_phase2 = gs_p2.get("width") if isinstance(gs_p2, dict) else None
                    wh_p2, wh_p2_note = self.is_two_phase_width_held(w_phase2)
                    if phase2_z < lift_target_z - 1e-4:
                        self._safe_move_l(
                            lift,
                            grasp_quat,
                            stop_event,
                            check_walls=pick_check_walls,
                            opening_mm=preopen_mm,
                            color=target_color,
                            monotonic_z_dir="up",
                            label="post-grasp lift",
                            gripper_tip_rise_m=0.0,
                            min_fingertip_floor_m=None,
                            should_stop=should_stop,
                        )
                    if _stopped():
                        return StageResult(
                            ok=False,
                            reason="stopped after transit lift",
                            error_kind="stopped",
                            min_gripper_width_m=w_phase2 if w_phase2 is not None else w_close,
                            last_gripper_width_m=w_phase2,
                            elapsed_s=time.monotonic() - t0,
                        )
                    gs_b = self.cell.gripper_state()
                    w_lift = gs_b.get("width") if isinstance(gs_b, dict) else None
                    wh_lift, wh_lift_note = self.is_two_phase_width_held(w_lift)
                    lift_bgr = self._capture_cam2_held_bgr(stop_event)
                    lift_slot = assess_held_slot_cam2(lift_bgr, target_color, stage="after_lift")
                    cam_status, cam2_note = classify_held_block_cam2(
                        bottom_slot, lift_bgr, target_color, stage="after_lift"
                    )
                    if wh_p2 is None or wh_lift is None:
                        width_held: bool | None = None
                        width_note = f"p2={wh_p2_note},lift={wh_lift_note}"
                    elif (not wh_p2) and wh_lift:
                        width_held = None
                        width_note = f"inconsistent(p2={wh_p2_note}->lift={wh_lift_note})"
                    else:
                        width_held = wh_lift
                        width_note = wh_lift_note if wh_p2 == wh_lift else f"p2={wh_p2_note}->lift={wh_lift_note}"

                    # Yubo 11:31 MEDIUM: at ~0 mm closed tips (n_valid < min_valid_px or w_raw <= max(0.015, empty_close_m + 2mm)),
                    # NEVER accept cam2 "empty" as proof to wide-open at transit height! Always run closed-tip exterior
                    # contact check; on contact -> fatal cam2_verify_failed (keep jaws closed); on clean 0 mm miss ->
                    # lower low over the bin (phase2_z) and open ONLY low over the bin floor!
                    min_valid_px_2p = int(round(HELD_MIN_VALID_FRAC * HELD_CANONICAL_CORE_WH[0] * HELD_CANONICAL_CORE_WH[1]))
                    closed_zero_raw_thr_m = max(0.015, float(self.gripper_calib.empty_close_m) + 0.002)
                    w_at_zero_mm = (
                        w_lift is not None
                        and math.isfinite(float(w_lift))
                        and float(w_lift) <= closed_zero_raw_thr_m
                    )
                    is_zero_mm_closed = (not lift_slot.readable) or (lift_slot.n_valid < min_valid_px_2p) or w_at_zero_mm
                    ext_clear = True
                    ext_note = ""
                    if (is_zero_mm_closed or width_held is False) and lift_slot.readable and lift_bgr is not None and cam_status != "held":
                        ext_clear, ext_note = _check_closed_pink_tip_exterior(lift_bgr, target_color)
                        if not ext_clear:
                            cam_status = "uncertain"
                            cam2_note = f"uncertain: closed_tip_contact({ext_note}) at after_lift"
                        elif is_zero_mm_closed and cam_status == "empty":
                            cam_status = "uncertain"
                            cam2_note = (
                                f"uncertain: closed_0mm_unverified_at_transit("
                                f"n_valid={lift_slot.n_valid}; {cam2_note})"
                            )

                    final_status, combined_note = combine_two_phase_held_verdict(
                        width_held, cam_status, width_note=width_note, cam2_note=cam2_note
                    )
                    w_close_s = f"{float(w_close) * 1000:.1f}mm" if w_close is not None else "None"
                    w_p2_s = f"{float(w_phase2) * 1000:.1f}mm" if w_phase2 is not None else "None"
                    w_lift_s = f"{float(w_lift) * 1000:.1f}mm" if w_lift is not None else "None"
                    ckpt_a = f"close={w_close_s}(ref_frac={bottom_slot.frac:.2f})"
                    ckpt_b = f"p2={w_p2_s},lift_cam2={cam2_note}(w={w_lift_s})"

                    clean_zero_mm_miss = (
                        final_status == "uncertain"
                        and width_held is False
                        and is_zero_mm_closed
                        and lift_slot.readable
                        and not lift_slot.occupied
                        and ext_clear
                        and (
                            "closed_slot_occluded_by_tips(" in cam2_note
                            or "closed_0mm_unverified_at_transit(" in cam2_note
                        )
                    )
                    if clean_zero_mm_miss:
                        # Clean 0 mm closed-tip miss: cam2 cannot prove empty through touching pink tips at transit Z,
                        # so NEVER wide-open at transit! Lower safely back to phase2_z (low over the bin), open to
                        # preopen_mm ONLY low over the bin, then lift straight back up to transit_z.
                        if phase2_z < lift_target_z - 1e-4:
                            self._safe_move_l(
                                phase2_xyz,
                                grasp_quat,
                                stop_event,
                                check_walls=pick_check_walls,
                                opening_mm=preopen_mm,
                                color=target_color,
                                monotonic_z_dir="down",
                                label="0mm-miss low reopen descend",
                                gripper_tip_rise_m=0.0,
                                min_fingertip_floor_m=None,
                                should_stop=should_stop,
                            )
                        if _stopped():
                            return StageResult(
                                ok=False,
                                reason="stopped before low-over-bin 0mm-miss reopen",
                                error_kind="stopped",
                                min_gripper_width_m=w_lift,
                                last_gripper_width_m=w_lift,
                                steps=6,
                                elapsed_s=time.monotonic() - t0,
                            )
                        self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=False)
                        if phase2_z < lift_target_z - 1e-4:
                            self._safe_move_l(
                                lift,
                                grasp_quat,
                                stop_event,
                                check_walls=pick_check_walls,
                                opening_mm=preopen_mm,
                                color=target_color,
                                monotonic_z_dir="up",
                                label="0mm-miss post-reopen lift",
                                gripper_tip_rise_m=lift_tip_rise,
                                min_fingertip_floor_m=lift_tip_floor,
                                should_stop=should_stop,
                            )
                        err_k = "missed_grasp" if not bottom_slot.occupied else "dropped_on_lift"
                        valid_ws_z = [float(w_v) for w_v in (w_phase2, w_lift) if w_v is not None]
                        return StageResult(
                            ok=False,
                            reason=(
                                f"{err_k} at 0mm closed jaws (lowered to z={phase2_z:.3f}m and reopened low over bin; "
                                f"never wide-opened at transit; {combined_note}): {ckpt_a}, {ckpt_b}"
                            ),
                            error_kind=err_k,
                            min_gripper_width_m=min(valid_ws_z) if valid_ws_z else w_close,
                            last_gripper_width_m=w_lift,
                            steps=7,
                            elapsed_s=time.monotonic() - t0,
                        )

                    if final_status == "uncertain":
                        # Yubo 04:05 + 00:34 safety invariant: NEVER open high over the bin on disagreement, hook, or uncertain!
                        valid_ws_u = [float(w_v) for w_v in (w_close, w_phase2, w_lift) if w_v is not None]
                        return StageResult(
                            ok=False,
                            reason=(
                                f"two-phase held-block verification uncertain/disagreed after lift "
                                f"({combined_note}): {ckpt_a}, {ckpt_b}"
                            ),
                            error_kind="cam2_verify_failed",
                            min_gripper_width_m=min(valid_ws_u) if valid_ws_u else w_close,
                            last_gripper_width_m=w_lift,
                            steps=6,
                            elapsed_s=time.monotonic() - t0,
                        )
                    if final_status != "held":
                        # Non-0mm closed miss (width_held=False, visible open-slot cam2=="empty", exterior clear):
                        # still lower to phase2_z and reopen ONLY low over the bin (NEVER wide-open at transit height!).
                        if phase2_z < lift_target_z - 1e-4:
                            self._safe_move_l(
                                phase2_xyz,
                                grasp_quat,
                                stop_event,
                                check_walls=pick_check_walls,
                                opening_mm=preopen_mm,
                                color=target_color,
                                monotonic_z_dir="down",
                                label="0mm-miss low reopen descend",
                                gripper_tip_rise_m=0.0,
                                min_fingertip_floor_m=None,
                                should_stop=should_stop,
                            )
                        if _stopped():
                            return StageResult(
                                ok=False,
                                reason="stopped before low-over-bin two-phase miss reopen",
                                error_kind="stopped",
                                min_gripper_width_m=w_lift,
                                last_gripper_width_m=w_lift,
                                steps=6,
                                elapsed_s=time.monotonic() - t0,
                            )
                        self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=False)
                        if phase2_z < lift_target_z - 1e-4:
                            self._safe_move_l(
                                lift,
                                grasp_quat,
                                stop_event,
                                check_walls=pick_check_walls,
                                opening_mm=preopen_mm,
                                color=target_color,
                                monotonic_z_dir="up",
                                label="0mm-miss post-reopen lift",
                                gripper_tip_rise_m=lift_tip_rise,
                                min_fingertip_floor_m=lift_tip_floor,
                                should_stop=should_stop,
                            )
                        err_k = "missed_grasp" if not bottom_slot.occupied else "dropped_on_lift"
                        valid_ws_e = [float(w_v) for w_v in (w_phase2, w_lift) if w_v is not None]
                        return StageResult(
                            ok=False,
                            reason=(
                                f"{err_k} confirmed by two-phase width+cam2 after lift "
                                f"(lowered to z={phase2_z:.3f}m and reopened low over bin; {combined_note}): {ckpt_a}, {ckpt_b}"
                            ),
                            error_kind=err_k,
                            min_gripper_width_m=min(valid_ws_e) if valid_ws_e else w_close,
                            last_gripper_width_m=w_lift,
                            steps=7,
                            elapsed_s=time.monotonic() - t0,
                        )

                    self._last_held_cam2_ref = bottom_slot
                    self._last_grasp_checkpoints = (ckpt_a, ckpt_b, w_close, w_lift)
                    valid_ws = [float(w_v) for w_v in (w_close, w_phase2, w_lift) if w_v is not None]
                    min_held = min(valid_ws) if valid_ws else w_close
                    return StageResult(
                        ok=True,
                        reason=(
                            f"grasped and lifted {target_color or 'block'}{side_tag} to transit z={lift_target_z:.3f}m "
                            f"({ckpt_a}, {ckpt_b})"
                        ),
                        min_gripper_width_m=min_held,
                        last_gripper_width_m=w_lift,
                        steps=6,
                        elapsed_s=time.monotonic() - t0,
                        verified_by_camera=True,
                    )

                self._safe_move_l(
                    lift,
                    grasp_quat,
                    stop_event,
                    check_walls=pick_check_walls,
                    opening_mm=preopen_mm,
                    color=target_color,
                    monotonic_z_dir="up",
                    label="post-grasp lift",
                    gripper_tip_rise_m=lift_tip_rise,
                    min_fingertip_floor_m=lift_tip_floor,
                    should_stop=should_stop,
                )
                gs_b = self.cell.gripper_state()
                w_lift = gs_b.get("width") if isinstance(gs_b, dict) else None
                lift_bgr = self._capture_cam2_held_bgr(stop_event)
                # M1: 3-state held classification ("held" | "empty" | "uncertain").
                # ONLY open at lift height when explicitly "empty"; on "uncertain" KEEP JAWS CLOSED and halt fatal!
                cam_status, cam2_note = classify_held_block_cam2(bottom_slot, lift_bgr, target_color, stage="after_lift")
                w_close_s = f"{float(w_close) * 1000:.1f}mm" if w_close is not None else "None"
                w_lift_s = f"{float(w_lift) * 1000:.1f}mm" if w_lift is not None else "None"
                ckpt_a = f"close={w_close_s}(ref_frac={bottom_slot.frac:.2f})"
                ckpt_b = f"lift_cam2={cam2_note}(w={w_lift_s})"

                # (8): Use measured w_lift! If jaws are STILL physically clamped on an object above the commanded
                # close_stop reading while commanded closed, NEVER open 140 mm at lift height even if cam2 says "empty"!
                close_stop_rd_m = (
                    self.gripper_calib.reading_m_for_actual_mm(close_stop_mm)
                    if self.gripper_calib.has_width_map
                    else float(self.gripper_calib.empty_close_m)
                )
                w_lift_clamped = (
                    w_lift is not None
                    and math.isfinite(float(w_lift))
                    and float(w_lift) > close_stop_rd_m + 0.004
                )
                if cam_status != "held" and w_lift_clamped:
                    cam_status = "uncertain"
                    cam2_note = (
                        f"uncertain: w_lift={w_lift_s} still clamped above close_stop={close_stop_rd_m * 1000:.1f}mm "
                        f"(cam2={cam2_note})"
                    )
                    ckpt_b = f"lift_cam2={cam2_note}(w={w_lift_s})"

                if cam_status == "uncertain":
                    # Yubo 00:34 + M1 safety invariant: NEVER open high over the bin on unreadable/uncertain cam2!
                    return StageResult(
                        ok=False,
                        reason=f"cam2 held-block verification uncertain/failed after lift: {ckpt_a}, {ckpt_b}",
                        error_kind="cam2_verify_failed",
                        min_gripper_width_m=w_close,
                        last_gripper_width_m=w_lift,
                        steps=5,
                        elapsed_s=time.monotonic() - t0,
                    )
                if cam_status != "held":
                    # cam2 explicitly confirmed empty up at lift/transit Z -> open WIDE (gripper_open(), #221 H.3)
                    # so the next cycle starts wide open cleanly instead of narrow 83.5 mm preopen!
                    self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=True)
                    err_k = "missed_grasp" if not bottom_slot.occupied else "dropped_on_lift"
                    return StageResult(
                        ok=False,
                        reason=f"{err_k} confirmed by cam2 after lift: {ckpt_a}, {ckpt_b}",
                        error_kind=err_k,
                        min_gripper_width_m=w_lift if w_lift is not None else w_close,
                        last_gripper_width_m=w_lift,
                        steps=5,
                        elapsed_s=time.monotonic() - t0,
                    )

                self._last_held_cam2_ref = bottom_slot
                self._last_grasp_checkpoints = (ckpt_a, ckpt_b, w_close, w_lift)
                valid_ws = [float(w_v) for w_v in (w_close, w_lift) if w_v is not None]
                min_held = min(valid_ws) if valid_ws else w_close
                return StageResult(
                    ok=True,
                    reason=(
                        f"grasped and lifted {target_color or 'block'}{side_tag} to transit z={lift_target_z:.3f}m "
                        f"({ckpt_a}, {ckpt_b})"
                    ),
                    min_gripper_width_m=min_held,
                    last_gripper_width_m=w_lift,
                    steps=5,
                    elapsed_s=time.monotonic() - t0,
                    verified_by_camera=True,
                )

            # LEGACY / DRY-RUN PATH (explicit use_cam2_grasp_verify=False or dry_run_motions=True).
            if self.use_two_phase_close and not self.dry_run_motions:
                # Yubo 11:31 Low 1: do NOT silently skip Phase 2 when use_cam2_grasp_verify=False!
                # Log explicitly and run width-gated Phase 2 safely, opening ONLY low over the bin on miss/slip.
                logger.warning(
                    "use_two_phase_close=True with use_cam2_grasp_verify=False: running width-gated Phase 2 "
                    "without cam2 verification (reopens low over bin on miss/slip)"
                )
                preopen_ref_m = (
                    self.gripper_calib.reading_m_for_actual_mm(preopen_mm)
                    if self.gripper_calib.has_width_map
                    else self.gripper_calib.actual_mm_to_command_m(preopen_mm)
                )
                w_close_unreadable = verify_grasp and (w_close is None or not math.isfinite(float(w_close)))
                w_close_s = f"{float(w_close) * 1000:.1f}mm" if w_close is not None else "None"
                ckpt_a = f"close={w_close_s}(cam2_verify=disabled)"
                if w_close_unreadable:
                    return StageResult(
                        ok=False,
                        reason=f"two-phase width unreadable at Phase 1 (cam2_verify=disabled): {ckpt_a}",
                        error_kind="cam2_verify_failed",
                        min_gripper_width_m=w_close,
                        last_gripper_width_m=w_close,
                        steps=4,
                        elapsed_s=time.monotonic() - t0,
                    )
                stuck_open_nw = verify_grasp and w_close is not None and float(w_close) > preopen_ref_m - STUCK_OPEN_MARGIN_M
                if stuck_open_nw:
                    self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=False)
                    self.lift_straight_up(transit_z, stop_event=stop_event)
                    return StageResult(
                        ok=False,
                        reason=f"missed grasp after close (two-phase width-only, cam2_verify=disabled): {ckpt_a} (stuck open)",
                        error_kind="missed_grasp",
                        min_gripper_width_m=w_close,
                        last_gripper_width_m=w_close,
                        steps=4,
                        elapsed_s=time.monotonic() - t0,
                    )
                if _stopped():
                    return StageResult(
                        ok=False,
                        reason="stopped before phase-2 lift (cam2_verify=disabled)",
                        error_kind="stopped",
                        min_gripper_width_m=w_close,
                        elapsed_s=time.monotonic() - t0,
                    )
                self._safe_move_l(
                    phase2_xyz,
                    grasp_quat,
                    stop_event,
                    speed=self.two_phase_lift_speed_m_s,
                    check_walls=pick_check_walls,
                    opening_mm=preopen_mm,
                    color=target_color,
                    monotonic_z_dir="up",
                    label="post-grasp +2cm free-air lift",
                    gripper_tip_rise_m=lift_tip_rise,
                    min_fingertip_floor_m=lift_tip_floor,
                    should_stop=should_stop,
                )
                if _stopped():
                    return StageResult(
                        ok=False,
                        reason="stopped before phase-2 close (cam2_verify=disabled)",
                        error_kind="stopped",
                        min_gripper_width_m=w_close,
                        elapsed_s=time.monotonic() - t0,
                    )
                self._check_not_stopped(stop_event)
                self.cell.gripper_move(full_close_cmd_m, close_force)
                if self.two_phase_settle_s > 0.0:
                    deadline_p2 = time.monotonic() + self.two_phase_settle_s
                    while time.monotonic() < deadline_p2:
                        if _stopped():
                            return StageResult(
                                ok=False,
                                reason="stopped during phase-2 close settle (cam2_verify=disabled)",
                                error_kind="stopped",
                                min_gripper_width_m=w_close,
                                elapsed_s=time.monotonic() - t0,
                            )
                        time.sleep(min(0.02, max(0.0, deadline_p2 - time.monotonic())))
                gs_p2 = self.cell.gripper_state()
                w_phase2 = gs_p2.get("width") if isinstance(gs_p2, dict) else None
                wh_p2, wh_p2_note = self.is_two_phase_width_held(w_phase2)
                w_p2_s = f"{float(w_phase2) * 1000:.1f}mm" if w_phase2 is not None else "None"
                if verify_grasp and wh_p2 is None:
                    return StageResult(
                        ok=False,
                        reason=f"two-phase width unreadable at Phase 2 (cam2_verify=disabled, {wh_p2_note}): {ckpt_a}",
                        error_kind="cam2_verify_failed",
                        min_gripper_width_m=w_close,
                        last_gripper_width_m=w_phase2,
                        steps=5,
                        elapsed_s=time.monotonic() - t0,
                    )
                if verify_grasp and not wh_p2:
                    # Already low over the bin at phase2_z -> open ONLY low, then lift straight up to transit_z!
                    self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=False)
                    if phase2_z < lift_target_z - 1e-4:
                        self._safe_move_l(
                            lift,
                            grasp_quat,
                            stop_event,
                            check_walls=pick_check_walls,
                            opening_mm=preopen_mm,
                            color=target_color,
                            monotonic_z_dir="up",
                            label="0mm-miss post-reopen lift",
                            gripper_tip_rise_m=lift_tip_rise,
                            min_fingertip_floor_m=lift_tip_floor,
                            should_stop=should_stop,
                        )
                    return StageResult(
                        ok=False,
                        reason=(
                            f"missed grasp at Phase 2 width-only (cam2_verify=disabled; reopened low over bin "
                            f"z={phase2_z:.3f}m; {wh_p2_note}): {ckpt_a}, p2={w_p2_s}"
                        ),
                        error_kind="missed_grasp",
                        min_gripper_width_m=w_phase2,
                        last_gripper_width_m=w_phase2,
                        steps=6,
                        elapsed_s=time.monotonic() - t0,
                    )
                if phase2_z < lift_target_z - 1e-4:
                    self._safe_move_l(
                        lift,
                        grasp_quat,
                        stop_event,
                        check_walls=pick_check_walls,
                        opening_mm=preopen_mm,
                        color=target_color,
                        monotonic_z_dir="up",
                        label="post-grasp lift",
                        gripper_tip_rise_m=0.0,
                        min_fingertip_floor_m=None,
                        should_stop=should_stop,
                    )
                gs_b = self.cell.gripper_state()
                w_lift = gs_b.get("width") if isinstance(gs_b, dict) else None
                wh_lift, wh_lift_note = self.is_two_phase_width_held(w_lift)
                w_lift_s = f"{float(w_lift) * 1000:.1f}mm" if w_lift is not None else "None"
                ckpt_b = f"p2={w_p2_s},lift_w={w_lift_s}(cam2_verify=disabled)"
                if verify_grasp and wh_lift is None:
                    return StageResult(
                        ok=False,
                        reason=f"two-phase width unreadable after lift (cam2_verify=disabled, {wh_lift_note}): {ckpt_a}, {ckpt_b}",
                        error_kind="cam2_verify_failed",
                        min_gripper_width_m=w_phase2 if w_phase2 is not None else w_close,
                        last_gripper_width_m=w_lift,
                        steps=6,
                        elapsed_s=time.monotonic() - t0,
                    )
                if verify_grasp and not wh_lift:
                    # Dropped during transit lift -> lower low over the bin before reopening (NEVER wide-open at transit)!
                    if phase2_z < lift_target_z - 1e-4:
                        self._safe_move_l(
                            phase2_xyz,
                            grasp_quat,
                            stop_event,
                            check_walls=pick_check_walls,
                            opening_mm=preopen_mm,
                            color=target_color,
                            monotonic_z_dir="down",
                            label="0mm-miss low reopen descend",
                            gripper_tip_rise_m=0.0,
                            min_fingertip_floor_m=None,
                            should_stop=should_stop,
                        )
                    if _stopped():
                        return StageResult(
                            ok=False,
                            reason="stopped before low-over-bin width-only reopen (cam2_verify=disabled)",
                            error_kind="stopped",
                            min_gripper_width_m=w_lift,
                            last_gripper_width_m=w_lift,
                            steps=6,
                            elapsed_s=time.monotonic() - t0,
                        )
                    self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=False)
                    if phase2_z < lift_target_z - 1e-4:
                        self._safe_move_l(
                            lift,
                            grasp_quat,
                            stop_event,
                            check_walls=pick_check_walls,
                            opening_mm=preopen_mm,
                            color=target_color,
                            monotonic_z_dir="up",
                            label="0mm-miss post-reopen lift",
                            gripper_tip_rise_m=lift_tip_rise,
                            min_fingertip_floor_m=lift_tip_floor,
                            should_stop=should_stop,
                        )
                    return StageResult(
                        ok=False,
                        reason=(
                            f"dropped block on transit lift width-only (cam2_verify=disabled; lowered to z={phase2_z:.3f}m "
                            f"and reopened low over bin; {wh_lift_note}): {ckpt_a}, {ckpt_b}"
                        ),
                        error_kind="dropped_on_lift",
                        min_gripper_width_m=w_lift,
                        last_gripper_width_m=w_lift,
                        steps=7,
                        elapsed_s=time.monotonic() - t0,
                    )
                self._last_grasp_checkpoints = (ckpt_a, ckpt_b, w_close, w_lift)
                valid_ws = [float(w_v) for w_v in (w_close, w_phase2, w_lift) if w_v is not None]
                return StageResult(
                    ok=True,
                    reason=(
                        f"grasped and lifted {target_color or 'block'}{side_tag} to transit z={lift_target_z:.3f}m "
                        f"(two-phase width-only; cam2_verify=disabled; {ckpt_a}, {ckpt_b})"
                    ),
                    min_gripper_width_m=min(valid_ws) if valid_ws else w_close,
                    last_gripper_width_m=w_lift,
                    steps=6,
                    elapsed_s=time.monotonic() - t0,
                    verified_by_camera=False,
                )

            if self.dry_run_motions or not verify_grasp:
                ok_a, note_a = True, "dry-run ok"
            else:
                ok_a, note_a = self.check_grasp_width(w_close, color=target_color)

            ckpt_a = f"close={_fmt_w(w_close, ok_a)}"
            if verify_grasp and not ok_a:
                self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=False)
                self.lift_straight_up(transit_z, stop_event=stop_event)
                return StageResult(
                    ok=False,
                    reason=f"missed grasp after close: {ckpt_a} ({note_a})",
                    error_kind="missed_grasp",
                    min_gripper_width_m=w_close,
                    last_gripper_width_m=w_close,
                    steps=4,
                    elapsed_s=time.monotonic() - t0,
                )

            if _stopped():
                return StageResult(
                    ok=False,
                    reason="stopped before lift",
                    error_kind="stopped",
                    min_gripper_width_m=w_close,
                    elapsed_s=time.monotonic() - t0,
                )

            if self.dry_run_motions and self.use_two_phase_close:
                self._safe_move_l(
                    phase2_xyz,
                    grasp_quat,
                    stop_event,
                    speed=self.two_phase_lift_speed_m_s,
                    check_walls=pick_check_walls,
                    opening_mm=preopen_mm,
                    color=target_color,
                    monotonic_z_dir="up",
                    label="post-grasp +2cm free-air lift",
                    gripper_tip_rise_m=lift_tip_rise,
                    min_fingertip_floor_m=lift_tip_floor,
                    should_stop=should_stop,
                )
                self._planned_motions.append(
                    f"dry-run: gripper_move(phase2_full_close={full_close_cmd_m:.4f} m <- 0.0 mm, "
                    f"force={close_force}, settle={self.two_phase_settle_s:.2f}s)"
                )
                if phase2_z < lift_target_z - 1e-4:
                    self._safe_move_l(
                        lift,
                        grasp_quat,
                        stop_event,
                        check_walls=pick_check_walls,
                        opening_mm=preopen_mm,
                        color=target_color,
                        monotonic_z_dir="up",
                        label="post-grasp lift",
                        gripper_tip_rise_m=0.0,
                        min_fingertip_floor_m=None,
                        should_stop=should_stop,
                    )
                w_lift3: float | None = w_close
                ckpt_b = f"p2={_fmt_w(w_close, True)},lift_cam2=dry-run"
                self._last_grasp_checkpoints = (ckpt_a, ckpt_b, w_close, w_lift3)
                return StageResult(
                    ok=True,
                    reason=(
                        f"grasped and lifted {target_color or 'block'}{side_tag} to transit z={lift_target_z:.3f}m "
                        f"({ckpt_a}, {ckpt_b})"
                    ),
                    min_gripper_width_m=w_close,
                    last_gripper_width_m=w_lift3,
                    steps=6,
                    elapsed_s=time.monotonic() - t0,
                )

            self._safe_move_l(
                [float(grasp[0]), float(grasp[1]), test_lift_z],
                grasp_quat,
                stop_event,
                check_walls=pick_check_walls,
                opening_mm=preopen_mm,
                color=target_color,
                monotonic_z_dir="up",
                label="post-grasp +3cm test lift",
                gripper_tip_rise_m=lift_tip_rise,
                min_fingertip_floor_m=lift_tip_floor,
                should_stop=should_stop,
            )
            if self.dry_run_motions:
                w_lift3: float | None = w_close
                ok_b, note_b = True, "dry-run ok"
            else:
                gs_b = self.cell.gripper_state()
                w_lift3 = gs_b.get("width") if isinstance(gs_b, dict) else None
                ok_b, note_b = self.check_grasp_width(w_lift3, color=target_color) if verify_grasp else (True, "ok")

            ckpt_b = f"lift3cm={_fmt_w(w_lift3, ok_b)}"
            if verify_grasp and not ok_b:
                self._open_gripper_for_release(preopen_mm, stop_event=stop_event, wide=False)
                self.lift_straight_up(transit_z, stop_event=stop_event)
                return StageResult(
                    ok=False,
                    reason=f"dropped block on +3cm test lift: {ckpt_a}, {ckpt_b} ({note_b})",
                    error_kind="dropped_on_lift",
                    min_gripper_width_m=w_lift3,
                    last_gripper_width_m=w_lift3,
                    steps=5,
                    elapsed_s=time.monotonic() - t0,
                )

            if _stopped():
                return StageResult(
                    ok=False,
                    reason="stopped before transit lift",
                    error_kind="stopped",
                    min_gripper_width_m=w_close,
                    last_gripper_width_m=w_lift3,
                    elapsed_s=time.monotonic() - t0,
                )

            if test_lift_z < transit_z - 1e-4:
                self._safe_move_l(
                    [float(hit[0]), float(hit[1]), transit_z],
                    grasp_quat,
                    stop_event,
                    check_walls=pick_check_walls,
                    opening_mm=preopen_mm,
                    color=target_color,
                    monotonic_z_dir="up",
                    label="post-grasp lift",
                    gripper_tip_rise_m=lift_tip_rise,
                    min_fingertip_floor_m=lift_tip_floor,
                    should_stop=should_stop,
                )

            self._last_grasp_checkpoints = (ckpt_a, ckpt_b, w_close, w_lift3)
            valid_ws = [float(w_v) for w_v in (w_close, w_lift3) if w_v is not None]
            min_held = min(valid_ws) if valid_ws else w_close
            return StageResult(
                ok=True,
                reason=f"grasped and lifted {target_color or 'block'}{side_tag} to transit z={transit_z:.3f}m ({ckpt_a}, {ckpt_b})",
                min_gripper_width_m=min_held,
                last_gripper_width_m=w_lift3,
                steps=5,
                elapsed_s=time.monotonic() - t0,
            )
        except Exception as exc:
            if not self._soft_stopped.is_set() and not stop_event.is_set():
                self.emergency_stop()
            return StageResult(ok=False, reason=f"grasp_and_lift_from_bin failed: {exc}", elapsed_s=time.monotonic() - t0)
        finally:
            self._target_xyz = None
            self._staging_target_xyz = None
            self._target_candidate = None
            self._target_short_yaw_rad = None
            self._inspected_hover_xy = None
            self._inspected_hover_px = None
            self._inspected_hover_color = None

    def run_stage2(
        self,
        prompt: str,
        decision: RouteDecision,
        stop_event: threading.Event,
        expected_color: str | None = None,
        from_staging: bool = False,
        should_stop: Callable[[], bool] | None = None,
    ) -> StageResult:
        """Pre-open via width map, guarded descent, step-by-step grasp verification, lift above rim, place/flip."""
        t0 = time.monotonic()

        def _stopped() -> bool:
            return (
                self._estop_latched.is_set()
                or self._soft_stopped.is_set()
                or stop_event.is_set()
                or (should_stop is not None and bool(should_stop()))
            )

        def _fmt_w(w_val: float | None, ok_flag: bool) -> str:
            tag = "ok" if ok_flag else "FAIL"
            return f"{w_val * 1000:.1f}mm({tag})" if w_val is not None else f"None({tag})"

        if self._estop_latched.is_set():
            return StageResult(ok=False, reason="E-STOP latched; reset required", error_kind="estopped")
        if _stopped():
            return StageResult(ok=False, reason="stopped by operator", error_kind="stopped")
        calib_err = self._require_live_calibration()
        if calib_err:
            return StageResult(ok=False, reason=calib_err, error_kind="uncalibrated", elapsed_s=time.monotonic() - t0)

        use_rim_flip = decision == RouteDecision.FLIP and self.flip_mode == "rim"
        if (decision == RouteDecision.FLIP and not use_rim_flip) or from_staging:
            plat_err = self._require_staging_platform_calibration()
            if plat_err:
                return StageResult(ok=False, reason=plat_err, error_kind="uncalibrated", elapsed_s=time.monotonic() - t0)
        if use_rim_flip:
            sb = self.floor.source_bin
            if sb is None or not sb.has_wall_top_z:
                return StageResult(
                    ok=False,
                    reason=(
                        "refused stage 2 (rim flip): floor.json missing measured source_bin / wall_top_z_m "
                        "(run scripts/touch_off.py rim)"
                    ),
                    error_kind="uncalibrated",
                    elapsed_s=time.monotonic() - t0,
                )

        if decision == RouteDecision.KIT:
            dest_pose = self.kit_pose
        elif decision == RouteDecision.FLIP:
            dest_pose = self.staging_pose
        else:
            dest_pose = self.reject_pose
        target_color = expected_color or (self._target_candidate.color if self._target_candidate is not None else None)
        grasp_w_mm = self.grasp_width_mm_for_color(target_color)
        preopen_mm = self.preopen_actual_mm(target_color)
        try:
            from forgis.cell import load_pose

            # Fail closed BEFORE any motion if required named pose (kit/reject, or staging_above for tilt flip!)
            # is missing, or if staging_above is still saved too low for a raised flip platform!
            if not self.dry_run_motions and not use_rim_flip:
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

            grasp_res = self.grasp_and_lift_from_bin(
                stop_event,
                expected_color=target_color,
                survey_if_needed=False,
                from_staging=from_staging,
                verify_grasp=True,
                prompt=prompt,
                should_stop=should_stop,
            )
            if not grasp_res.ok:
                return grasp_res
            eff_grasp_w_mm = self._last_grasp_width_mm if self._last_grasp_width_mm is not None else grasp_w_mm
            eff_preopen_mm = self._last_preopen_mm if self._last_preopen_mm is not None else preopen_mm
            held_cam2_ref = self._last_held_cam2_ref
            cam2_verified_lift = bool(grasp_res.verified_by_camera)
            ckpts = self._last_grasp_checkpoints
            if ckpts is not None:
                ckpt_a, ckpt_b, w_close, w_lift3 = ckpts
            else:
                w_close = grasp_res.min_gripper_width_m
                w_lift3 = grasp_res.last_gripper_width_m
                ckpt_a = f"close={_fmt_w(w_close, True)}"
                ckpt_b = f"lift3cm={_fmt_w(w_lift3, True)}"
            held_width = grasp_res.min_gripper_width_m
            transit_z = self._effective_transit_z_m()

            if use_rim_flip:
                return self.rim_ledge_flip_held_block(
                    stop_event,
                    color=target_color,
                    width_mm=eff_grasp_w_mm,
                    held_width_m=held_width,
                    ref_cam2=held_cam2_ref,
                    grasp_tcp_z_m=self._last_grasp_tcp_z_m,
                    grasp_floor_z_m=self._last_grasp_floor_z_m,
                    exclude_xy=self._last_grasp_hit_xy,
                    should_stop=should_stop,
                )

            if decision in (RouteDecision.KIT, RouteDecision.REJECT):
                self._last_rim_flip_xy = None

            self._move_pose(dest_pose, stop_event=stop_event)
            if _stopped():
                return StageResult(
                    ok=False,
                    reason="stopped before release",
                    error_kind="stopped",
                    min_gripper_width_m=w_lift3,
                    elapsed_s=time.monotonic() - t0,
                )

            # Step C: verify block is STILL held at destination right BEFORE release descent / opening!
            cam2_verified_dest = False
            if self.dry_run_motions:
                w_pre_rel: float | None = w_lift3
                ok_c, note_c = True, "dry-run ok"
                ckpt_c = f"pre_release={_fmt_w(w_pre_rel, ok_c)}"
            elif self.use_cam2_grasp_verify:
                gs_c = self.cell.gripper_state()
                w_pre_rel = gs_c.get("width") if isinstance(gs_c, dict) else None
                dest_bgr = self._capture_cam2_held_bgr(stop_event)
                dest_status, note_c = classify_held_block_cam2(held_cam2_ref, dest_bgr, target_color, stage="before_release")
                if self.use_two_phase_close:
                    wh_dest, wh_dest_note = self.is_two_phase_width_held(w_pre_rel)
                    dest_status, note_c = combine_two_phase_held_verdict(
                        wh_dest, dest_status, width_note=wh_dest_note, cam2_note=note_c
                    )
                ok_c = dest_status == "held"
                w_pre_s = f"{float(w_pre_rel) * 1000:.1f}mm" if w_pre_rel is not None else "None"
                ckpt_c = f"dest_cam2={note_c}(w={w_pre_s})"
                ckpt_summary = f"{ckpt_a}, {ckpt_b}, {ckpt_c}"
                held_vals = [float(v) for v in (w_close, w_lift3, w_pre_rel) if v is not None]
                held_width = min(held_vals) if held_vals else w_close
                if dest_status == "uncertain":
                    return StageResult(
                        ok=False,
                        reason=f"cam2 held-block verification uncertain/failed at {dest_pose}: {ckpt_summary}",
                        error_kind="cam2_verify_failed",
                        min_gripper_width_m=held_width,
                        last_gripper_width_m=w_pre_rel,
                        elapsed_s=time.monotonic() - t0,
                    )
                if not ok_c:
                    return StageResult(
                        ok=False,
                        reason=f"dropped block in transit to {dest_pose}: {ckpt_summary}",
                        error_kind="dropped_in_transit",
                        min_gripper_width_m=w_pre_rel,
                        elapsed_s=time.monotonic() - t0,
                    )
                cam2_verified_dest = True
            else:
                gs_c = self.cell.gripper_state()
                w_pre_rel = gs_c.get("width") if isinstance(gs_c, dict) else None
                if self.use_two_phase_close:
                    wh_c, note_c = self.is_two_phase_width_held(w_pre_rel)
                    if wh_c is None:
                        w_pre_s = f"{float(w_pre_rel) * 1000:.1f}mm" if w_pre_rel is not None else "None"
                        ckpt_c = f"pre_release={w_pre_s}(unreadable)"
                        ckpt_summary = f"{ckpt_a}, {ckpt_b}, {ckpt_c}"
                        held_vals = [float(v) for v in (w_close, w_lift3, w_pre_rel) if v is not None]
                        held_width = min(held_vals) if held_vals else w_close
                        return StageResult(
                            ok=False,
                            reason=f"two-phase width unreadable at {dest_pose} (cam2_verify=disabled, {note_c}): {ckpt_summary}",
                            error_kind="cam2_verify_failed",
                            min_gripper_width_m=held_width,
                            last_gripper_width_m=w_pre_rel,
                            elapsed_s=time.monotonic() - t0,
                        )
                    ok_c = bool(wh_c)
                    ckpt_c = f"pre_release={_fmt_w(w_pre_rel, ok_c)}"
                else:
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

            if decision == RouteDecision.FLIP:
                # Any prior staging target is invalidated as soon as a new flip executes.
                self._staging_target_xyz = None
                self._last_flip_pad_kind = None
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
                # Capture empty-pad reference frame at staging_above before dropping the block (non-fatal if unavailable)
                has_cam = self.cell is not None and (hasattr(self.cell, "image") or "cam2" in self.cam_cells)
                empty_pad_ref_bgr: np.ndarray | None = None
                if has_cam and not self.dry_run_motions and self.push_over_standing:
                    try:
                        empty_pad_ref_bgr, _, _ = self.capture_settled_cam2(stop_event, retries=1)
                    except Exception:  # noqa: BLE001
                        empty_pad_ref_bgr = None
                staging_tcp = list(st_stage["tcp_pose"])
                q_stage = st_stage.get("position")
                flip_wps = self.plan_tilt_release_flip(
                    staging_tcp,
                    q_start=q_stage if isinstance(q_stage, (list, tuple, np.ndarray)) else None,
                    require_fk=(not self.dry_run_motions),
                )
                self._last_flip_waypoints = list(flip_wps)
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
                reopen_flip_cut = self._reopen_threshold_m(
                    color=target_color, width_mm=eff_grasp_w_mm, preopen_mm=eff_preopen_mm
                )
                reopened = after_width is not None and float(after_width) >= max(0.08, reopen_flip_cut) - 1e-6
                post_flip_note = ""
                if reopened and self.use_post_release_empty_check and not self.dry_run_motions:
                    empty_ok, empty_note = self._verify_post_release_empty_and_shake(
                        stop_event,
                        station_label=dest_pose,
                        color=target_color,
                        held_ref=held_cam2_ref,
                        shake_center_xy=(float(staging_tcp[0]), float(staging_tcp[1])),
                        should_stop=should_stop,
                    )
                    if not empty_ok:
                        return StageResult(
                            ok=False,
                            reason=f"post-release empty-jaw check failed at {dest_pose}: {empty_note} ({ckpt_summary})",
                            error_kind="block_stuck_on_tip",
                            min_gripper_width_m=held_width,
                            last_gripper_width_m=after_width,
                            steps=5 + len(flip_wps),
                            elapsed_s=time.monotonic() - t0,
                        )
                    post_flip_note = f"; post_release={empty_note}"
                push_note = ""
                if reopened and has_cam and not self.dry_run_motions and self.push_over_standing and not _stopped():
                    # Align back to staging_tcp XY at restore_z so ref_bgr and post-drop photo share exact camera pose
                    up_wp = flip_wps[-1]
                    if (
                        empty_pad_ref_bgr is not None
                        and math.hypot(up_wp.xyz[0] - staging_tcp[0], up_wp.xyz[1] - staging_tcp[1]) > 0.005
                    ):
                        self._safe_move_l(
                            [float(staging_tcp[0]), float(staging_tcp[1]), max(float(staging_tcp[2]), float(up_wp.xyz[2]))],
                            list(up_wp.quat),
                            stop_event,
                            check_walls=False,
                            label="post-flip look pose",
                            should_stop=should_stop,
                        )
                    kind, drop_xy, _ = self.look_at_staging_pad(stop_event, ref_bgr=empty_pad_ref_bgr)
                    self._last_flip_pad_kind = kind
                    if kind == "standing":
                        try:
                            pushed = self.push_over_standing_block(
                                flip_wps,
                                stop_event,
                                at_xy=drop_xy,
                                should_stop=should_stop,
                            )
                            if pushed:
                                push_note = "; pushed standing block over"
                                # Return above pad centre so post-flip hover starts cleanly
                                up_wp = flip_wps[-1]
                                self._safe_move_l(
                                    list(up_wp.xyz),
                                    list(up_wp.quat),
                                    stop_event,
                                    check_walls=False,
                                    label="post-push return",
                                    should_stop=should_stop,
                                )
                        except ValueError as pexc:
                            # Unsafe push-over geometry (e.g. north bounce near reject box): fail closed without crashing!
                            self._last_flip_pad_kind = "standing_refused"
                            push_note = f"; push-over refused ({pexc})"
                return StageResult(
                    ok=reopened,
                    reason=(
                        f"flipped on {dest_pose} (tilt {self.flip_tilt_deg:g} deg){push_note}{post_flip_note} ({ckpt_summary})"
                        if reopened
                        else f"gripper did not reopen on flip ({after_width}; {ckpt_summary})"
                    ),
                    min_gripper_width_m=held_width,
                    last_gripper_width_m=after_width,
                    steps=5 + len(flip_wps),
                    elapsed_s=time.monotonic() - t0,
                    verified_by_camera=bool(cam2_verified_lift and cam2_verified_dest),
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
                dx_off, dy_off = self._release_xy_offset_m(decision)
                cand_x, cand_y = rx + dx_off, ry + dy_off
                if (abs(dx_off) > 1e-6 or abs(dy_off) > 1e-6) and self.workspace.contains([cand_x, cand_y, release_z]):
                    rx, ry = cand_x, cand_y
                    self._safe_move_l(
                        [rx, ry, float(dest_tcp[2])],
                        dest_quat,
                        stop_event,
                        check_walls=False,
                        label=f"{decision.value} spread offset",
                        should_stop=should_stop,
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
                        should_stop=should_stop,
                    )
                    descended_for_release = True
                if _stopped():
                    return StageResult(
                        ok=False,
                        reason="stopped before release",
                        error_kind="stopped",
                        min_gripper_width_m=held_width,
                        elapsed_s=time.monotonic() - t0,
                    )

            self._check_not_stopped(stop_event)
            # M8: releasing into dest_pose mutates its box contents -> invalidate any cached pre-drop ref for dest_pose.
            self._invalidate_empty_jaw_ref(dest_pose)
            # Wide release opening above KIT / REJECT bin (Yubo #154): prevents w-20mm squeezed blocks hooking a tip!
            after_width = self._open_gripper_for_release(eff_preopen_mm, stop_event=stop_event, wide=True)

            reopen_cut_m = self._reopen_threshold_m(
                color=target_color, width_mm=eff_grasp_w_mm, preopen_mm=eff_preopen_mm
            )
            reopened = after_width is not None and float(after_width) >= reopen_cut_m - 1e-6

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
                lx, ly = release_xy if release_xy is not None else (float(dest_tcp[0]), float(dest_tcp[1]))
                self._safe_move_l(
                    [lx, ly, lift_back_z],
                    dest_quat,
                    stop_event,
                    check_walls=False,
                    monotonic_z_dir="up",
                    label="post-release lift",
                    should_stop=should_stop,
                )

            post_rel_note = ""
            if reopened and self.use_post_release_empty_check and not self.dry_run_motions:
                shake_xy = (float(dest_tcp[0]), float(dest_tcp[1])) if dest_tcp is not None else None
                box_release_z = (
                    self.safe_release_z_m(shake_xy[0], shake_xy[1], decision)
                    if (shake_xy is not None and decision in (RouteDecision.KIT, RouteDecision.REJECT))
                    else None
                )
                empty_ok, empty_note = self._verify_post_release_empty_and_shake(
                    stop_event,
                    station_label=dest_pose,
                    color=target_color,
                    held_ref=held_cam2_ref,
                    same_pose_empty_ref=None,
                    shake_center_xy=shake_xy,
                    shake_z_m=box_release_z,
                    lift_after_shake_z_m=lift_back_z,
                    shake_max_open_mm=(
                        POST_RELEASE_BOX_SHAKE_OPEN_MM
                        if decision in (RouteDecision.KIT, RouteDecision.REJECT)
                        else None
                    ),
                    ref_pose_name=dest_pose,
                    should_stop=should_stop,
                )
                if not empty_ok:
                    return StageResult(
                        ok=False,
                        reason=f"post-release empty-jaw check failed at {dest_pose}: {empty_note} ({ckpt_summary})",
                        error_kind="block_stuck_on_tip",
                        min_gripper_width_m=held_width,
                        last_gripper_width_m=after_width,
                        steps=9 if descended_for_release else 7,
                        elapsed_s=time.monotonic() - t0,
                    )
                post_rel_note = f", post_release={empty_note}"

            if reopened:
                if decision == RouteDecision.KIT:
                    self._kit_drop_count += 1
                elif decision == RouteDecision.REJECT:
                    self._reject_drop_count += 1

            return StageResult(
                ok=reopened,
                reason=(
                    f"placed in {dest_pose} ({ckpt_summary}{post_rel_note})"
                    if reopened
                    else f"gripper did not reopen ({after_width}; {ckpt_summary})"
                ),
                min_gripper_width_m=held_width,
                last_gripper_width_m=after_width,
                steps=9 if descended_for_release else 7,
                elapsed_s=time.monotonic() - t0,
                verified_by_camera=bool(cam2_verified_lift and cam2_verified_dest),
            )
        except Exception as exc:
            if not self._soft_stopped.is_set() and not stop_event.is_set():
                self.emergency_stop()
            return StageResult(ok=False, reason=f"fallback stage 2 failed: {exc}", elapsed_s=time.monotonic() - t0)
        finally:
            # Always clear targets and per-grasp state after Stage 2 so next cycle must re-survey cleanly!
            self._target_xyz = None
            self._staging_target_xyz = None
            self._inspected_hover_xy = None
            self._inspected_hover_px = None
            self._inspected_hover_color = None
            self._target_candidate = None
            self._target_short_yaw_rad = None
            self._last_grasp_tcp_z_m = None
            self._last_grasp_floor_z_m = None
            self._last_grasp_width_mm = None
            self._last_preopen_mm = None
            self._last_grasp_plan = None
            self._last_held_cam2_ref = None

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
