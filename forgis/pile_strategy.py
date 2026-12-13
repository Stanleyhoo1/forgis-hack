"""Jumbled-bin / dense-pile clearing strategy (standalone, dry-run-first, zero impact on fallback_pick.py).

Safety-hardened against UR12e_2 real configs (config/floor.json, config/gripper.json, forgis/tool.py):
  - Every pick, wall-parallel grasp, spread pick-and-drop, and optional push validates start, end, and
    descent against exact forgis/tool.py TOOL_PARTS wall clearance (matching fallback_pick.check_bin_wall_clearance).
  - All heights use FloorConfig.z_at(x, y) (tilted bin-floor plane) with >= 5 mm minimum floor clearance
    and forgis.tool.transit_tcp_z_m() (~0.262 m on main).
  - Gripper openings use flat CAD widths (46.5 mm RS PRO / 40.9 mm Wieland beige, +14 mm pre-open ->
    60.5 / 54.9 mm ruler gap) mapped through GripperCalibration (config/gripper.json) including delta_w_m
    fingertip rise, with separate narrow edge-pinch widths (5.1 / 6.1 mm) for Gap (c) on-edge blocks.
  - Default spread strategy (per Yubo's safety review) prefers wall-safe PICK-AND-DROP at bin centre
    (reusing fallback_pick's grasp/place envelope) over fixed-Z floor sweeps; optional wall pushes are
    strictly gated on yaw-aware wall clearance, >= 5 mm tilted-floor clearance, and clear start points
    (never descending onto target or neighbour blocks, never raising AssertionError).
  - Image-frame minAreaRect angles are converted to base-frame yaw via image_angle_to_base_yaw_deg().
  - Top-down unoccluded-first ranking (>20 pile mode, CAD-normalized for blue/black vs beige) with
    no colour priority unless needed_colors is explicitly passed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from forgis import tool as _tool
from forgis.fallback_pick import (
    BIN_WALL_NAMES,
    BinFootprint,
    BlockDetection,
    FisheyeCalibration,
    FloorConfig,
    GripperCalibration,
    MAX_CALIBRATED_RULER_GAP_MM,
    flat_grasp_width_mm,
    pose_to_matrix,
    tool_dip_above_tips_m,
    wall_check_levels,
)

# ---------------------------------------------------------------------------
# Exact CAD dimensions (metres) from assets/cad/README.md
# ---------------------------------------------------------------------------

DEFAULT_BLOCK_COUNTS: dict[str, int] = {"blue": 10, "black": 8, "beige": 2}
DEFAULT_TOTAL_BLOCKS: int = sum(DEFAULT_BLOCK_COUNTS.values())  # 20


@dataclass(frozen=True)
class BlockGeometry:
    """Physical CAD bounding-box dimensions of a terminal block in metres."""

    model: str
    width_m: float   # thin thickness (grasp axis when standing on edge)
    length_m: float  # longest face dimension
    height_m: float  # second face dimension (grasp axis when lying flat)

    @property
    def flat_area_m2(self) -> float:
        """Top-down footprint area (m^2) when lying flat on its broad face."""
        return self.length_m * self.height_m

    @property
    def flat_aspect(self) -> float:
        return max(self.length_m, self.height_m) / max(min(self.length_m, self.height_m), 1e-6)


RS_PRO_878_7496 = BlockGeometry(
    model="rs_pro_878_7496",
    width_m=0.0051,
    length_m=0.0600,
    height_m=0.0465,
)
WIELAND_WTN_4 = BlockGeometry(
    model="wieland_wtn_4",
    width_m=0.0061,
    length_m=0.0407,
    height_m=0.0409,
)

# CAD geometry per colour for area/aspect normalization: blue/black are RS PRO; beige/grey/gray use
# Wieland WTN 4 for CAD area normalization, while grasp_width_mm_for_color() ALWAYS delegates to
# fallback_pick.flat_grasp_width_mm() (blue/black -> 46.5 mm RS PRO, beige/grey/gray -> 40.9 mm WTN 4).
DEFAULT_COLOR_GEOMETRY: dict[str, BlockGeometry] = {
    "blue": RS_PRO_878_7496,
    "black": RS_PRO_878_7496,
    "beige": WIELAND_WTN_4,
    "grey": WIELAND_WTN_4,
    "gray": WIELAND_WTN_4,
}


def geometry_for_color(
    color: str,
    overrides: Mapping[str, BlockGeometry] | None = None,
) -> BlockGeometry:
    """Return CAD geometry for a block colour (defaults to RS PRO for unknown colours)."""
    key = (color or "").strip().lower()
    if overrides and key in overrides:
        return overrides[key]
    return DEFAULT_COLOR_GEOMETRY.get(key, RS_PRO_878_7496)


def grasp_width_mm_for_color(
    color: str,
    overrides: Mapping[str, BlockGeometry] | None = None,
) -> float:
    """Nominal FLAT-block grasp width in mm (single source of truth: fallback_pick.flat_grasp_width_mm)."""
    if overrides:
        key = (color or "").strip().lower()
        if key in overrides:
            geom = overrides[key]
            return round(min(geom.length_m, geom.height_m) * 1000.0, 2)
    return round(float(flat_grasp_width_mm(color)), 2)


def edge_pinch_width_mm_for_color(
    color: str,
    overrides: Mapping[str, BlockGeometry] | None = None,
) -> float:
    """Narrow ON-EDGE pinch width in mm (CAD thickness: 5.1 mm RS PRO, 6.1 mm Wieland beige)."""
    geom = geometry_for_color(color, overrides)
    return round(max(5.0, geom.width_m * 1000.0), 2)


def preopen_width_mm_for_color(
    color: str,
    *,
    preopen_margin_mm: float = 14.0,
    overrides: Mapping[str, BlockGeometry] | None = None,
) -> float:
    """Physical ruler-gap pre-open width in mm for a flat block, clamped to MAX_CALIBRATED_RULER_GAP_MM."""
    return round(min(float(MAX_CALIBRATED_RULER_GAP_MM), grasp_width_mm_for_color(color, overrides) + preopen_margin_mm), 2)


# ---------------------------------------------------------------------------
# Strategy configuration & output data structures
# ---------------------------------------------------------------------------

ZoneKind = Literal["pickable", "wall_pushable", "wall_corner_tight", "outside"]


@dataclass(frozen=True)
class PileStrategyConfig:
    """Tunables for pile detection, top-down scoring, pick-and-drop spread, and wall-safe pushes."""

    # Pile-mode detection triggers
    pile_count_threshold: int = 20          # > 20 (or >= threshold when overlap is high)
    crowded_count_threshold: int = 16       # combined with overlap_ratio_threshold
    overlap_neighbor_px: float = 55.0       # pixel spacing below which two blocks are considered touching/stacked
    overlap_ratio_threshold: float = 0.35   # fraction of blocks with a close neighbour -> pile mode
    coverage_ratio_threshold: float = 0.55  # total block area / bin floor area -> dense pile

    # Wall clearance margins (m) derived from forgis/tool.py TOOL_PARTS (+ 20 mm air margin,
    # matching FallbackPolicyRunner.finger_pad_margin_m=0.020 & check_bin_wall_clearance):
    #   - Flat pre-open (~60.5 mm RS PRO): along = 0.030 + 0.064 + 0.020 = 0.114 m, across = 0.0196 + 0.020 = 0.040 m
    #   - Closed gripper (0 mm): along = 0.064 + 0.020 = 0.084 m, across = 0.0196 + 0.020 = 0.040 m
    finger_pad_margin_m: float = 0.020
    preopen_margin_mm: float = 14.0         # added to flat block width (46.5+14=60.5 mm, 40.9+14=54.9 mm)
    preopen_width_mm: float = 60.5          # nominal worst-case RS PRO flat pre-open ruler gap (mm)
    open_wall_margin_m: float = 0.114       # worst-case isotropic open margin (along tool X at 60.5 mm pre-open)
    closed_wall_margin_m: float = 0.040     # thin-axis (tool Y) clearance: 19.6 mm inner knuckles + 20 mm air

    # Safety-first spread mode (per Yubo's review + stanley's claude agent refinements):
    # When True, trapped/crowded blocks are spread via wall-safe pick-and-drop to the emptiest free spot.
    prefer_pick_and_drop_spread: bool = True
    enable_floor_pushes: bool = False       # pushes stay OFF by default (safe pick-and-drop spread only)
    spread_release_height_m: float = 0.015  # low release: tips ~15 mm above floor.z_at (>= min_floor_clearance_m)
    spread_drop_yaw_deg: float = 90.0       # drop with jaws along bin Y (short axis along Y, clears narrow X walls)
    max_spreads_per_block: int = 2          # loop guard: at most 2 spreads per block location
    max_spreads_per_kit: int = 4            # loop guard: at most 4 spreads per kit try

    # Push motion parameters (only used when wall-clearance-verified via check_yaw_bin_clearance(..., opening_mm=0.0))
    push_distance_m: float = 0.065          # sweep inward by ~6.5 cm into the pickable zone
    min_floor_clearance_m: float = 0.005    # main's 5 mm floor clearance rule (+-3 mm tip uncertainty)
    push_tip_height_above_floor_m: float = 0.005  # >= min_floor_clearance_m over FloorConfig.z_at(x, y)
    push_layer_height_m: float = 0.006      # extra Z height per clearly stacked layer
    max_pushes_same_spot: int = 3           # after N pushes/attempts at same spot, switch target
    push_hover_above_rim_m: float = _tool.RIM_TIPS_CLEARANCE_M + 0.020  # 40 mm tip clearance over rim
    push_speed_m_s: float = 0.03            # slow guarded push
    push_force_limit_n: float = 10.0        # abort/backoff if wrench spikes during push
    push_corridor_half_width_m: float = 0.045  # block-to-block clearance along push lane

    # Occlusion / visibility guard: never grab underneath another block if an unoccluded block exists
    min_visible_fraction: float = 0.94      # area_ratio below this means part of the block is hidden underneath
    bbox_overlap_iou_thresh: float = 0.03   # overlapping bboxes: lower-elevation/smaller-ratio one is occluded

    # Top-of-pile scoring weights
    w_area_scale: float = 0.50              # apparent-size ratio vs colour baseline (closer to cam2 = higher)
    w_center_bias: float = 0.30             # closeness to pile/bin centre (stacks peak in the middle)
    w_solidity: float = 0.20                # unoccluded bbox aspect match to CAD flat face

    # Optional colour geometry overrides & gaps (a-c) tunables
    enable_wall_parallel_grasp: bool = True  # gap (a): align tool Y (40 mm) to nearest wall when block orientation allows
    wall_parallel_min_clear_m: float = 0.040 # exact tool Y clearance: 19.6 mm inner knuckles + 20 mm margin (forgis/tool.py)
    wall_parallel_angle_tol_deg: float = 9.0  # RS PRO snap <= 9 deg keeps projected width <= 51.2 mm < 60.5 mm preopen
    stacked_contact_excess_m: float = 0.004  # gap (b): excess above single flat block (catches +5.1 mm 2-stack)
    allow_occluded_pick_fallback: bool = False  # safety: never drive open tips onto a covering block
    on_edge_aspect_threshold: float = 3.0    # gap (c): bbox aspect >= 3.0 indicates block standing on thin edge
    color_geometry: Mapping[str, BlockGeometry] | None = None


@dataclass(frozen=True)
class ScoredCandidate:
    """A single detected block enriched with CAD-normalized pile/occlusion scores and wall zone."""

    detection: BlockDetection
    xy_m: tuple[float, float]
    zone: ZoneKind
    top_score: float            # 0..1+ composite score (higher = closer to top & centre, unoccluded)
    area_ratio: float           # observed_area_px / expected_floor_area_px_for_color (>1 => stacked higher)
    visible_fraction: float     # clamped 0..1 estimate of how much of the block is unoccluded
    occluded: bool              # True if partially hidden under another block
    est_layer: int              # 0 = floor/low, 1 = stacked ~1+ layer, 2+ = high pile
    dist_to_bin_center_m: float
    nearest_wall_dist_m: float
    min_neighbor_px: float
    grasp_width_mm: float       # flat-block grasp width (46.5 mm RS PRO, 40.9 mm beige)


@dataclass(frozen=True)
class PileAssessment:
    """Overall bin-state assessment for one settled cam2 survey."""

    total_detected: int
    is_pile_mode: bool
    reason: str
    overlap_ratio: float
    coverage_ratio: float
    pile_center_xy_m: tuple[float, float]
    candidates: tuple[ScoredCandidate, ...]


@dataclass(frozen=True)
class PushAction:
    """Planned closed-gripper wall-to-centre push (validated against tool.py wall clearance & tilted floor)."""

    target: ScoredCandidate
    start_xy_m: tuple[float, float]
    end_xy_m: tuple[float, float]
    push_tcp_z_m: float
    hover_tcp_z_m: float
    transit_tcp_z_m: float
    direction_xy: tuple[float, float]
    distance_m: float
    speed_m_s: float
    force_limit_n: float
    corridor_obstacles: int = 0
    steered_angle_deg: float = 0.0
    push_yaw_deg: float = 0.0
    target_layer: int = 0
    may_tumble: bool = False
    needs_resurvey: bool = True
    reason: str = ""


@dataclass(frozen=True)
class SpreadAction:
    """Pick-and-drop spread move (Yubo's recommended alternative to fixed-Z floor sweeps).

    Picks a wall-safe block using fallback_pick's grasp envelope, lifts to transit_tcp_z_m,
    and releases over an open drop spot near the bin centre, then re-surveys cam2.
    """

    target: ScoredCandidate
    pick_xy_m: tuple[float, float]
    pick_yaw_deg: float
    drop_xy_m: tuple[float, float]
    drop_tcp_z_m: float
    transit_tcp_z_m: float
    preopen_width_mm: float
    preopen_command_m: float
    grasp_width_mm: float
    grasp_command_m: float
    drop_yaw_deg: float = 90.0
    pick_short_yaw_rad: float | None = None
    needs_resurvey: bool = True
    reason: str = ""


@dataclass(frozen=True)
class ContactZCheck:
    """Result of checking guarded-descent contact TCP Z against a single flat block on the floor (gap b)."""

    is_stacked: bool
    contact_tcp_z_m: float
    expected_tcp_z_m: float
    excess_m: float
    delta_w_m: float
    reason: str


@dataclass(frozen=True)
class EdgePinchPlan:
    """On-edge block detection and narrow pinch-grasp parameters (gap c)."""

    is_on_edge: bool
    obs_aspect: float
    pinch_width_mm: float
    pre_open_width_mm: float
    pre_open_command_m: float
    pinch_command_m: float
    grasp_yaw_deg: float
    reason: str


@dataclass(frozen=True)
class PileAction:
    """Next recommended action: pick, spread_pick_drop, push, or none."""

    kind: Literal["pick", "spread_pick_drop", "push", "none"]
    candidate: ScoredCandidate | None = None
    push: PushAction | None = None
    spread: SpreadAction | None = None
    grasp_width_mm: float | None = None
    preopen_width_mm: float | None = None
    preopen_command_m: float | None = None
    grasp_command_m: float | None = None
    grasp_yaw_deg: float | None = None
    est_grasp_start_tcp_z_m: float | None = None
    transit_tcp_z_m: float | None = None
    edge_pinch: EdgePinchPlan | None = None
    assessment: PileAssessment | None = None
    reason: str = ""


# ---------------------------------------------------------------------------
# Geometry, floor, gripper & frame-conversion helpers
# ---------------------------------------------------------------------------

def bin_center_xy(bin_fp: BinFootprint) -> tuple[float, float]:
    return (0.5 * (bin_fp.x_min + bin_fp.x_max), 0.5 * (bin_fp.y_min + bin_fp.y_max))


def nearest_wall_distance_m(xy: tuple[float, float], bin_fp: BinFootprint) -> float:
    x, y = xy
    return min(x - bin_fp.x_min, bin_fp.x_max - x, y - bin_fp.y_min, bin_fp.y_max - y)


def floor_z_at(
    xy: tuple[float, float],
    floor_z_m: float,
    floor: FloorConfig | None = None,
) -> float:
    """Return tilted bin-floor surface Z at (x, y) using FloorConfig.z_at when available."""
    if floor is not None:
        return float(floor.z_at(xy[0], xy[1]))
    return float(floor_z_m)


def effective_transit_tcp_z_m(
    bin_fp: BinFootprint,
    floor_z_m: float,
    floor: FloorConfig | None = None,
) -> float:
    """Exact transit TCP Z matching forgis/tool.transit_tcp_z_m() (~0.262 m on real config/floor.json)."""
    table_z = floor.table_z_m if floor is not None else floor_z_m
    return round(_tool.transit_tcp_z_m(table_z, bin_fp.wall_top_z_m, at_least_m=0.25), 4)


def image_angle_to_base_yaw_deg(
    image_angle_deg: float,
    *,
    survey_tcp_pose: Sequence[float] | None = None,
    calib: FisheyeCalibration | None = None,
    cam_to_base_yaw_offset_deg: float = 0.0,
) -> float:
    """Convert an image-frame minAreaRect angle (deg) into UR12e base-frame yaw in [0, 180).

    When survey_tcp_pose + calib are provided, projects the image-plane unit direction vector
    through base_T_cam = pose_to_matrix(survey_tcp_pose) @ calib.tcp_T_camera into base XY.
    Otherwise applies cam_to_base_yaw_offset_deg (default 0.0 for aligned synthetic/sim cameras).
    """
    if survey_tcp_pose is not None and calib is not None:
        base_T_cam = pose_to_matrix(list(survey_tcp_pose)) @ calib.tcp_T_camera
        rad = math.radians(image_angle_deg)
        d_cam = np.array([math.cos(rad), math.sin(rad), 0.0], dtype=np.float64)
        d_base = base_T_cam[:3, :3] @ d_cam
        if math.hypot(float(d_base[0]), float(d_base[1])) > 1e-6:
            return round(math.degrees(math.atan2(float(d_base[1]), float(d_base[0]))) % 180.0, 1)
    return round((float(image_angle_deg) + float(cam_to_base_yaw_offset_deg)) % 180.0, 1)


def _angular_diff_180(a_deg: float, b_deg: float) -> float:
    """Smallest angular difference in [0, 90] between two undirected axes (mod 180 deg)."""
    d = abs((a_deg - b_deg) % 180.0)
    return min(d, 180.0 - d)


def gripper_wall_margins_m(
    bin_fp: BinFootprint,
    floor_z_m: float,
    opening_mm: float,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    *,
    tips_z_m: float | None = None,
) -> tuple[float, float]:
    """Exact (along_closing_x_m, across_y_m) wall clearance from forgis/tool.py TOOL_PARTS.

    Matches forgis/fallback_pick.py gripper_wall_clearance_m(opening_mm, below_rim_m):
    accounts for tapered pink_finger.stl (0-68 mm), aluminium blocks (65-78 mm, 44 mm reach),
    inner knuckles (78 mm+, 19.6 mm across), and 2F-140 outer fingers (80 mm+, 64 mm reach).
    """
    tz = (floor_z_m + cfg.min_floor_clearance_m) if tips_z_m is None else float(tips_z_m)
    below_rim = max(0.0, bin_fp.wall_top_z_m + 0.005 - tz)
    along, across, _ = _tool.reach_below_m(below_rim)
    return (
        round(0.5 * (opening_mm / 1000.0) + along + cfg.finger_pad_margin_m, 4),
        round(across + cfg.finger_pad_margin_m, 4),
    )


def check_yaw_bin_clearance(
    xy: tuple[float, float],
    yaw_deg: float,
    bin_fp: BinFootprint,
    floor_z_m: float,
    opening_mm: float,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    *,
    floor: FloorConfig | None = None,
    tips_z_m: float | None = None,
) -> tuple[bool, float, float]:
    """Check if the vertical gripper at (xy, yaw_deg) clears all 4 bin walls per forgis/tool.py.

    Matches fallback_pick._bin_wall_clearance() height-aware sloped-wall bands (39524b47)
    for vertical tool (tilt=0), falling back to flat floor-box when slope data is absent.
    """
    fz = floor_z_at(xy, floor_z_m, floor)
    tz = (fz + cfg.min_floor_clearance_m) if tips_z_m is None else float(tips_z_m)
    rad = math.radians(yaw_deg)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))

    if tz >= bin_fp.wall_top_z_m + _tool.RIM_TIPS_CLEARANCE_M:
        return True, 0.0, 0.0

    below_rim = bin_fp.wall_top_z_m + 0.005 - tz
    open_half_m = 0.5 * (float(opening_mm) / 1000.0)
    # Match FallbackPolicyRunner._bin_wall_height_ref(): height-aware check when rim_h > 0 & slope present
    ref_floor_z = float(floor.bin_floor_z_m) if floor is not None else float(floor_z_m)
    rim_h = float(bin_fp.wall_top_z_m) - ref_floor_z
    has_slope = (
        rim_h > 1e-4
        and hasattr(bin_fp, "wall_out_m")
        and any(bin_fp.wall_out_m(w, rim_h, rim_h) > 1e-6 for w in BIN_WALL_NAMES)
    )

    if not has_slope:
        along, across = gripper_wall_margins_m(bin_fp, fz, opening_mm, cfg, tips_z_m=tz)
        mx = along * c + across * s
        my = along * s + across * c
        ok, _ = bin_fp.contains_with_margin(xy[0], xy[1], mx, my)
        return ok, round(mx, 4), round(my, 4)

    levels, last_top, _ = wall_check_levels(below_rim, open_half_m, 0.0, 1.0)
    max_mx = 0.0
    max_my = 0.0
    for i, bottom in enumerate(levels):
        top = levels[i + 1] if i + 1 < len(levels) else last_top
        a_reach, c_reach, _ = _tool.reach_below_m(top)
        along = open_half_m + a_reach + cfg.finger_pad_margin_m
        across = c_reach + cfg.finger_pad_margin_m
        mx = along * c + across * s
        my = along * s + across * c
        max_mx = max(max_mx, mx)
        max_my = max(max_my, my)
        dip_h = tool_dip_above_tips_m(bottom, top, open_half_m, 0.0, 1.0)
        low_z = tz + dip_h - _tool.FINGERTIP_UNCERTAINTY_M
        h_floor = low_z - ref_floor_z
        out = tuple(bin_fp.wall_out_m(w, h_floor, rim_h) for w in BIN_WALL_NAMES)
        lo_x, hi_x = (bin_fp.x_min - out[0]) + mx, (bin_fp.x_max + out[1]) - mx
        lo_y, hi_y = (bin_fp.y_min - out[2]) + my, (bin_fp.y_max + out[3]) - my
        if not (lo_x <= xy[0] <= hi_x and lo_y <= xy[1] <= hi_y):
            return False, round(mx, 4), round(my, 4)
    return True, round(max_mx, 4), round(max_my, 4)


def check_segment_bin_clearance(
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    yaw_deg: float,
    bin_fp: BinFootprint,
    floor_z_m: float,
    opening_mm: float,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    *,
    floor: FloorConfig | None = None,
    tips_z_m: float | None = None,
    samples: int = 5,
) -> bool:
    """Verify every point along [start_xy, end_xy] clears all 4 bin walls at yaw_deg."""
    for i in range(max(2, samples)):
        t = i / max(1, samples - 1)
        px = start_xy[0] + (end_xy[0] - start_xy[0]) * t
        py = start_xy[1] + (end_xy[1] - start_xy[1]) * t
        ok, _, _ = check_yaw_bin_clearance(
            (px, py), yaw_deg, bin_fp, floor_z_m, opening_mm, cfg, floor=floor, tips_z_m=tips_z_m
        )
        if not ok:
            return False
    return True


def compute_wall_parallel_grasp_yaw(
    xy: tuple[float, float],
    bin_fp: BinFootprint,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    floor_z_m: float | None = None,
    *,
    floor: FloorConfig | None = None,
    opening_mm: float | None = None,
    block_base_yaw_deg: float | None = None,
) -> tuple[bool, float, str]:
    """Gap (a): check if closing fingers PARALLEL to the nearest wall avoids wall collision
    AND aligns with the block's short/long axis (so open fingertips don't land on top of the block).

    Returns (feasible, yaw_deg, nearest_wall_name).
    Fingers close along tool X at yaw=0 deg (wide open reach), while tool Y is only ~30 mm:
      - near y_min / y_max wall -> yaw = 0.0 deg (thin 30 mm side faces wall; closing axis parallel)
      - near x_min / x_max wall -> yaw = 90.0 deg (thin 30 mm side faces wall; closing axis parallel)
    """
    x, y = xy
    dists = {
        "x_min": x - bin_fp.x_min,
        "x_max": bin_fp.x_max - x,
        "y_min": y - bin_fp.y_min,
        "y_max": bin_fp.y_max - y,
    }
    nearest = min(dists, key=dists.__getitem__)
    yaw_deg = 90.0 if nearest in ("x_min", "x_max") else 0.0

    # If block orientation is known, ensure closing at yaw_deg aligns with its short axis (or long axis
    # if opening_mm fits it) within wall_parallel_angle_tol_deg so open tips don't hit the block corners.
    if block_base_yaw_deg is not None:
        short_yaw = (block_base_yaw_deg + 90.0) % 180.0
        if _angular_diff_180(yaw_deg, short_yaw) > cfg.wall_parallel_angle_tol_deg:
            return False, yaw_deg, nearest

    open_mm = cfg.preopen_width_mm if opening_mm is None else float(opening_mm)
    if floor_z_m is not None or floor is not None:
        fz = floor_z_at(xy, 0.0 if floor_z_m is None else floor_z_m, floor)
        feasible, _, _ = check_yaw_bin_clearance(xy, yaw_deg, bin_fp, fz, open_mm, cfg, floor=floor)
        return feasible, yaw_deg, nearest
    d_near = dists[nearest]
    perp_clear = min(dists["y_min"], dists["y_max"]) if nearest in ("x_min", "x_max") else min(dists["x_min"], dists["x_max"])
    feasible = d_near >= cfg.wall_parallel_min_clear_m and perp_clear >= cfg.open_wall_margin_m
    return feasible, yaw_deg, nearest


def compute_optimal_grasp_yaw(
    det: BlockDetection,
    xy: tuple[float, float],
    bin_fp: BinFootprint,
    other_xys: Sequence[tuple[float, float]] = (),
    cfg: PileStrategyConfig = PileStrategyConfig(),
    *,
    floor_z_m: float = 0.0,
    floor: FloorConfig | None = None,
    opening_mm: float | None = None,
    survey_tcp_pose: Sequence[float] | None = None,
    calib: FisheyeCalibration | None = None,
    cam_to_base_yaw_offset_deg: float = 0.0,
    block_short_yaw_rad: float | None = None,
) -> tuple[bool, float]:
    """Choose the best wall-safe base-frame gripper yaw (deg in [0, 180)) to grasp `det` cleanly.

    Returns (feasible, best_yaw_deg).
    Validates every candidate yaw through check_yaw_bin_clearance() (exact tool.py outer-arm reach,
    not a hardcoded finger span) and scores neighbour clearance + short-axis preference.
    When `block_short_yaw_rad` (3D 4-corner hover deprojection) is provided, uses it directly instead
    of 2D `det.angle_deg`, with RS PRO wall-relief snap strictly capped at `<= cfg.wall_parallel_angle_tol_deg`
    (default 9 deg) and zero block-agnostic fallback.
    """
    bx, by = xy
    if block_short_yaw_rad is not None and math.isfinite(float(block_short_yaw_rad)):
        short_yaw = float(math.degrees(float(block_short_yaw_rad)) % 180.0)
        long_yaw = float((short_yaw + 90.0) % 180.0)
    else:
        base_angle = image_angle_to_base_yaw_deg(
            det.angle_deg,
            survey_tcp_pose=survey_tcp_pose,
            calib=calib,
            cam_to_base_yaw_offset_deg=cam_to_base_yaw_offset_deg,
        )
        short_yaw = float((base_angle + 90.0) % 180.0)
        long_yaw = float(base_angle % 180.0)
    open_mm = preopen_width_mm_for_color(det.color, preopen_margin_mm=cfg.preopen_margin_mm, overrides=cfg.color_geometry) if opening_mm is None else float(opening_mm)
    fz = floor_z_at(xy, floor_z_m, floor)
    along_m, _ = gripper_wall_margins_m(bin_fp, fz, open_mm, cfg)
    tip_half_span = 0.5 * (open_mm / 1000.0) + _tool.PINK_TIP_OUTER_M
    neighbors = [pt for pt in other_xys if math.hypot(pt[0] - bx, pt[1] - by) > 0.012]

    # Evaluate exact short-axis first; only allow long-axis if open_mm clears the block's length (+8 mm margin)
    # (allows near-square Wieland beige 40.7 mm @ 54.9 mm preopen, blocks RS PRO 60.0 mm long_yaw!),
    # plus progressive <= wall_parallel_angle_tol_deg (<= 9 deg) relief snaps — zero block-agnostic fallback.
    geom = geometry_for_color(det.color, cfg.color_geometry)
    tol_deg = min(float(cfg.wall_parallel_angle_tol_deg), 9.0)
    candidate_yaws: list[tuple[float, float]] = [(short_yaw, 0.010)]
    if open_mm >= geom.length_m * 1000.0 + 8.0:
        candidate_yaws.append((long_yaw, 0.0))
    for wall_yaw in (0.0, 90.0):
        if _angular_diff_180(wall_yaw, short_yaw) <= tol_deg:
            candidate_yaws.append((wall_yaw, 0.005))
    for snap in (3.0, 6.0, 9.0):
        if snap <= tol_deg + 1e-6:
            candidate_yaws.append((float((short_yaw + snap) % 180.0), 0.002))
            candidate_yaws.append((float((short_yaw - snap) % 180.0), 0.002))

    best_yaw: float | None = None
    best_score = -1e9
    for yaw, bonus in candidate_yaws:
        ok, mx, my = check_yaw_bin_clearance(xy, yaw, bin_fp, fz, open_mm, cfg, floor=floor)
        if not ok:
            continue
        rad = math.radians(yaw)
        fx, fy = math.cos(rad) * tip_half_span, math.sin(rad) * tip_half_span
        tip1 = (bx + fx, by + fy)
        tip2 = (bx - fx, by - fy)
        wall_margin_slack = min(
            bx - (bin_fp.x_min + mx),
            (bin_fp.x_max - mx) - bx,
            by - (bin_fp.y_min + my),
            (bin_fp.y_max - my) - by,
        )
        nbr_clear = min(
            (min(math.hypot(tip1[0] - nx, tip1[1] - ny), math.hypot(tip2[0] - nx, tip2[1] - ny)) for nx, ny in neighbors),
            default=0.10,
        )
        score = min(wall_margin_slack, 0.05) + min(nbr_clear, 0.06) + bonus - 0.001 * along_m
        if score > best_score:
            best_score = score
            best_yaw = yaw

    if best_yaw is None:
        return False, round(short_yaw, 1)
    return True, round(best_yaw, 1)


def check_contact_z_stacked(
    contact_tcp_z_m: float,
    floor_z_m: float,
    color: str,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    *,
    xy: tuple[float, float] | None = None,
    floor: FloorConfig | None = None,
    opening_mm: float | None = None,
    gripper_calib: GripperCalibration | None = None,
) -> ContactZCheck:
    """Gap (b): detect a stacked/tilted block from guarded-descent fz contact TCP Z.

    Accounts for both tilted floor plane FloorConfig.z_at(x, y) AND GripperCalibration.delta_m(opening_mm)
    fingertip rise (which is ~9.5-11.9 mm at 55-67 mm flat pre-open in config/gripper.json!).
    """
    geom = geometry_for_color(color, cfg.color_geometry)
    fz = floor_z_at(xy, floor_z_m, floor) if xy is not None else float(floor_z_m)
    open_mm = (
        preopen_width_mm_for_color(color, preopen_margin_mm=cfg.preopen_margin_mm, overrides=cfg.color_geometry)
        if opening_mm is None
        else float(opening_mm)
    )
    gcal = gripper_calib or GripperCalibration.load()
    delta_w = gcal.delta_m(open_mm)
    expected_tcp_z = fz + geom.width_m + _tool.FINGERTIP_BELOW_TCP_M - delta_w
    excess = contact_tcp_z_m - expected_tcp_z
    thresh = cfg.stacked_contact_excess_m
    is_stacked = excess > thresh
    reason = (
        f"contact TCP z={contact_tcp_z_m:.4f}m is +{excess*1000:.1f}mm above single {color} block "
        f"(expected {expected_tcp_z:.4f}m with delta_w={delta_w*1000:.1f}mm) -> stacked/tilted, abort flat grasp"
        if is_stacked
        else f"contact TCP z={contact_tcp_z_m:.4f}m matches single floor {color} block "
             f"(delta={excess*1000:+.1f}mm, delta_w={delta_w*1000:.1f}mm)"
    )
    return ContactZCheck(
        is_stacked=is_stacked,
        contact_tcp_z_m=round(contact_tcp_z_m, 4),
        expected_tcp_z_m=round(expected_tcp_z, 4),
        excess_m=round(excess, 4),
        delta_w_m=round(delta_w, 4),
        reason=reason,
    )


def detect_on_edge_and_plan_pinch(
    det: BlockDetection,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    *,
    gripper_calib: GripperCalibration | None = None,
    survey_tcp_pose: Sequence[float] | None = None,
    calib: FisheyeCalibration | None = None,
    cam_to_base_yaw_offset_deg: float = 0.0,
) -> EdgePinchPlan:
    """Gap (c): detect a block standing on its thin edge from bbox aspect and plan a narrow pinch grasp."""
    if det.bbox and len(det.bbox) >= 4 and det.bbox[2] > 0 and det.bbox[3] > 0:
        w, h = float(det.bbox[2]), float(det.bbox[3])
        obs_aspect = max(w, h) / max(min(w, h), 1e-6)
    else:
        obs_aspect = 1.0
    is_on_edge = obs_aspect >= cfg.on_edge_aspect_threshold
    pinch_mm = edge_pinch_width_mm_for_color(det.color, cfg.color_geometry)
    pre_open_mm = round(min(45.0, pinch_mm + 24.0), 1)
    gcal = gripper_calib or GripperCalibration.load()
    pre_open_cmd = round(gcal.actual_mm_to_command_m(pre_open_mm), 4)
    pinch_cmd = round(gcal.actual_mm_to_command_m(pinch_mm), 4)
    base_angle = image_angle_to_base_yaw_deg(
        det.angle_deg,
        survey_tcp_pose=survey_tcp_pose,
        calib=calib,
        cam_to_base_yaw_offset_deg=cam_to_base_yaw_offset_deg,
    )
    grasp_yaw = float((base_angle + 90.0) % 180.0)
    reason = (
        f"on-edge {det.color} block (aspect={obs_aspect:.1f} >= {cfg.on_edge_aspect_threshold:.1f}): "
        f"narrow pinch {pre_open_mm:.0f}->{pinch_mm:.1f}mm (cmd {pre_open_cmd:.4f}->{pinch_cmd:.4f}m) at yaw={grasp_yaw:.0f} deg"
        if is_on_edge
        else f"flat {det.color} block (aspect={obs_aspect:.1f})"
    )
    return EdgePinchPlan(
        is_on_edge=is_on_edge,
        obs_aspect=round(obs_aspect, 2),
        pinch_width_mm=pinch_mm,
        pre_open_width_mm=pre_open_mm,
        pre_open_command_m=pre_open_cmd,
        pinch_command_m=pinch_cmd,
        grasp_yaw_deg=round(grasp_yaw, 1),
        reason=reason,
    )


def classify_zone(
    xy: tuple[float, float],
    bin_fp: BinFootprint,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    *,
    floor_z_m: float | None = None,
    floor: FloorConfig | None = None,
    opening_mm: float | None = None,
) -> ZoneKind:
    """Classify a block's base-frame XY as pickable, wall_pushable, wall_corner_tight, or outside.

    Note: on the real 230.9 x 334.4 mm bin, a block near an X wall is pickable at yaw=90 deg
    (closing along the long Y axis) even when isotropic open_wall_margin_m fails; classify_zone
    reflects isotropic open clearance (pickable), thin-axis clearance (wall_pushable), or tight corner.
    """
    x, y = xy
    if not bin_fp.contains(x, y):
        return "outside"
    if floor_z_m is not None or floor is not None:
        fz = floor_z_at(xy, 0.0 if floor_z_m is None else floor_z_m, floor)
        open_mm = cfg.preopen_width_mm if opening_mm is None else float(opening_mm)
        along_open, across = gripper_wall_margins_m(bin_fp, fz, open_mm, cfg)
        ok_open, _ = bin_fp.contains_with_margin(x, y, along_open)
        if ok_open:
            return "pickable"
        ok_thin, _ = bin_fp.contains_with_margin(x, y, across)
        if ok_thin:
            return "wall_pushable"
        return "wall_corner_tight"
    ok_open, _ = bin_fp.contains_with_margin(x, y, cfg.open_wall_margin_m)
    if ok_open:
        return "pickable"
    ok_closed, _ = bin_fp.contains_with_margin(x, y, cfg.closed_wall_margin_m)
    if ok_closed:
        return "wall_pushable"
    return "wall_corner_tight"


def _bbox_aspect_score(det: BlockDetection, geom: BlockGeometry) -> float:
    """0..1 score of how cleanly det.bbox matches an unoccluded block's aspect ratio."""
    if not det.bbox or len(det.bbox) < 4:
        return 0.5
    _, _, w, h = det.bbox
    if w <= 0 or h <= 0:
        return 0.0
    obs_aspect = max(w, h) / max(min(w, h), 1e-6)
    diff = abs(obs_aspect - geom.flat_aspect)
    return max(0.0, 1.0 - min(diff / 2.5, 1.0))


# ---------------------------------------------------------------------------
# Pile assessment & top-down scoring
# ---------------------------------------------------------------------------

def assess_pile(
    detections: Sequence[BlockDetection],
    xy_by_index: Sequence[tuple[float, float]],
    bin_fp: BinFootprint,
    *,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    floor_px_per_m2: float | None = None,
    floor_z_m: float | None = None,
    floor: FloorConfig | None = None,
) -> PileAssessment:
    """Assess whether the bin is in crowded/stacked pile mode and score every block top-down."""
    if len(detections) != len(xy_by_index):
        raise ValueError(f"detections ({len(detections)}) and xy_by_index ({len(xy_by_index)}) must have equal length")

    cx_bin, cy_bin = bin_center_xy(bin_fp)
    if not detections:
        return PileAssessment(
            total_detected=0,
            is_pile_mode=False,
            reason="bin empty",
            overlap_ratio=0.0,
            coverage_ratio=0.0,
            pile_center_xy_m=(cx_bin, cy_bin),
            candidates=(),
        )

    geoms = [geometry_for_color(d.color, cfg.color_geometry) for d in detections]
    if floor_px_per_m2 is None:
        raw_densities = [
            d.area_px / max(g.flat_area_m2, 1e-9)
            for d, g in zip(detections, geoms)
            if d.area_px > 0
        ]
        px_per_m2 = float(np.median(raw_densities)) if raw_densities else 1.0
    else:
        px_per_m2 = max(float(floor_px_per_m2), 1.0)

    n = len(detections)
    min_nbrs: list[float] = []
    for i, d in enumerate(detections):
        others = [math.hypot(d.u - o.u, d.v - o.v) for j, o in enumerate(detections) if j != i]
        min_nbrs.append(min(others) if others else 9999.0)

    overlapping = sum(1 for dist in min_nbrs if dist < cfg.overlap_neighbor_px)
    overlap_ratio = overlapping / n

    bin_area_m2 = max((bin_fp.x_max - bin_fp.x_min) * (bin_fp.y_max - bin_fp.y_min), 1e-6)
    total_block_area_m2 = sum(g.flat_area_m2 for g in geoms)
    coverage_ratio = total_block_area_m2 / bin_area_m2

    in_bin_pts = [xy for xy in xy_by_index if bin_fp.contains(xy[0], xy[1])]
    if in_bin_pts:
        mean_x = float(np.mean([p[0] for p in in_bin_pts]))
        mean_y = float(np.mean([p[1] for p in in_bin_pts]))
        pile_center = (0.5 * (mean_x + cx_bin), 0.5 * (mean_y + cy_bin))
    else:
        pile_center = (cx_bin, cy_bin)

    reasons: list[str] = []
    if n > cfg.pile_count_threshold:
        reasons.append(f"count={n} > {cfg.pile_count_threshold}")
    if n >= cfg.crowded_count_threshold and overlap_ratio >= cfg.overlap_ratio_threshold:
        reasons.append(f"crowded count={n} overlap={overlap_ratio:.2f}")
    if overlap_ratio >= 0.50:
        reasons.append(f"heavy overlap={overlap_ratio:.2f}")
    if coverage_ratio >= cfg.coverage_ratio_threshold:
        reasons.append(f"coverage={coverage_ratio:.2f}")
    is_pile_mode = bool(reasons)
    reason = "; ".join(reasons) if reasons else f"sparse (count={n}, overlap={overlap_ratio:.2f})"

    area_ratios: list[float] = []
    for d, geom in zip(detections, geoms):
        expected_floor_px = geom.flat_area_m2 * px_per_m2
        area_ratios.append((d.area_px / max(expected_floor_px, 1e-6)) if d.area_px > 0 else 1.0)

    def _bbox_overlap_frac(a: BlockDetection, b: BlockDetection) -> float:
        if not a.bbox or not b.bbox or len(a.bbox) < 4 or len(b.bbox) < 4:
            return 0.0
        ax, ay, aw, ah = a.bbox
        bx, by, bw, bh = b.bbox
        ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
        iy = max(0, min(ay + ah, by + bh) - max(ay, by))
        inter = ix * iy
        if inter <= 0:
            return 0.0
        return inter / max(float(aw * ah), 1.0)

    occluded_flags = [r < cfg.min_visible_fraction for r in area_ratios]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            bbox_ov = _bbox_overlap_frac(detections[i], detections[j])
            xy_dist = math.hypot(xy_by_index[i][0] - xy_by_index[j][0], xy_by_index[i][1] - xy_by_index[j][1])
            footprint_touch = xy_dist < 0.45 * (geoms[i].length_m + geoms[j].length_m)
            if bbox_ov >= cfg.bbox_overlap_iou_thresh or footprint_touch:
                if area_ratios[j] > area_ratios[i] + 0.012 or (area_ratios[i] < 0.985 and area_ratios[j] >= area_ratios[i]):
                    occluded_flags[i] = True

    half_diag = 0.5 * math.hypot(bin_fp.x_max - bin_fp.x_min, bin_fp.y_max - bin_fp.y_min)
    scored: list[ScoredCandidate] = []
    for i, (d, xy, geom, min_nbr) in enumerate(zip(detections, xy_by_index, geoms, min_nbrs)):
        open_mm = preopen_width_mm_for_color(d.color, preopen_margin_mm=cfg.preopen_margin_mm, overrides=cfg.color_geometry)
        zone = classify_zone(xy, bin_fp, cfg, floor_z_m=floor_z_m, floor=floor, opening_mm=open_mm)
        area_ratio = area_ratios[i]
        visible_fraction = max(0.0, min(1.0, area_ratio))
        is_occluded = occluded_flags[i]

        area_cue = max(0.0, min(1.0, (area_ratio - 0.95) / 0.15))
        est_layer = 0 if is_occluded else (2 if area_ratio >= 1.16 else (1 if area_ratio >= 1.08 else 0))

        dist_pile = math.hypot(xy[0] - pile_center[0], xy[1] - pile_center[1])
        center_cue = max(0.0, 1.0 - dist_pile / max(half_diag, 1e-6))
        solidity_cue = _bbox_aspect_score(d, geom)

        top_score = (
            cfg.w_area_scale * area_cue
            + cfg.w_center_bias * center_cue
            + cfg.w_solidity * solidity_cue
        )
        if is_occluded:
            top_score *= 0.25
        scored.append(
            ScoredCandidate(
                detection=d,
                xy_m=(float(xy[0]), float(xy[1])),
                zone=zone,
                top_score=round(top_score, 4),
                area_ratio=round(area_ratio, 4),
                visible_fraction=round(visible_fraction, 3),
                occluded=is_occluded,
                est_layer=est_layer,
                dist_to_bin_center_m=round(math.hypot(xy[0] - cx_bin, xy[1] - cy_bin), 4),
                nearest_wall_dist_m=round(nearest_wall_distance_m(xy, bin_fp), 4),
                min_neighbor_px=round(min_nbr, 2),
                grasp_width_mm=grasp_width_mm_for_color(d.color, cfg.color_geometry),
            )
        )

    return PileAssessment(
        total_detected=n,
        is_pile_mode=is_pile_mode,
        reason=reason,
        overlap_ratio=round(overlap_ratio, 3),
        coverage_ratio=round(coverage_ratio, 3),
        pile_center_xy_m=(round(pile_center[0], 4), round(pile_center[1], 4)),
        candidates=tuple(scored),
    )


# ---------------------------------------------------------------------------
# Pick-and-drop spread planner (Yubo's recommended safe spread)
# ---------------------------------------------------------------------------

def plan_spread_pick_and_drop(
    candidate: ScoredCandidate,
    pick_yaw_deg: float,
    bin_fp: BinFootprint,
    floor_z_m: float,
    *,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    other_xys: Sequence[tuple[float, float]] = (),
    floor: FloorConfig | None = None,
    gripper_calib: GripperCalibration | None = None,
    drop_yaw_deg: float | None = None,
    pick_short_yaw_rad: float | None = None,
    min_displacement_m: float = 0.040,
) -> SpreadAction | None:
    """Plan a wall-safe pick-and-drop spread move to the emptiest free spot in the bin.

    Reuses fallback_pick's grasp/place envelope (validated via check_yaw_bin_clearance,
    FloorConfig.z_at, and GripperCalibration) instead of dragging tips along the bin floor.
    Releases low (~15 mm tips above floor.z_at, >= 5 mm rule) at drop_yaw_deg=90 deg so the
    open jaws align with the roomy bin Y axis.
    """
    gcal = gripper_calib or GripperCalibration.load()
    grasp_mm = grasp_width_mm_for_color(candidate.detection.color, cfg.color_geometry)
    preopen_mm = preopen_width_mm_for_color(
        candidate.detection.color, preopen_margin_mm=cfg.preopen_margin_mm, overrides=cfg.color_geometry
    )
    ok_pick, _, _ = check_yaw_bin_clearance(
        candidate.xy_m, pick_yaw_deg, bin_fp, floor_z_m, preopen_mm, cfg, floor=floor
    )
    if not ok_pick:
        return None

    target_drop_yaw = cfg.spread_drop_yaw_deg if drop_yaw_deg is None else float(drop_yaw_deg)
    cx, cy = bin_center_xy(bin_fp)
    bx, by = candidate.xy_m
    obstacles = [pt for pt in other_xys if math.hypot(pt[0] - bx, pt[1] - by) > 0.012]

    # Search a full interior grid across the bin (+ bin centre) for the emptiest wall-safe drop spot
    xs = np.linspace(bin_fp.x_min + 0.04, bin_fp.x_max - 0.04, 7)
    ys = np.linspace(bin_fp.y_min + 0.04, bin_fp.y_max - 0.04, 9)
    candidates_xy: list[tuple[float, float]] = [(cx, cy)]
    for gx in xs:
        for gy in ys:
            candidates_xy.append((float(gx), float(gy)))

    best_drop: tuple[float, float] | None = None
    best_score: tuple[float, float, float] | None = None
    for dx, dy in candidates_xy:
        if math.hypot(dx - bx, dy - by) < float(min_displacement_m):
            continue
        ok_drop, _, _ = check_yaw_bin_clearance(
            (dx, dy), target_drop_yaw, bin_fp, floor_z_m, preopen_mm, cfg, floor=floor
        )
        if not ok_drop:
            continue
        nbr_clear = min((math.hypot(dx - ox, dy - oy) for ox, oy in obstacles), default=0.30)
        wall_clear = nearest_wall_distance_m((dx, dy), bin_fp)
        # Prefer spots farthest from BOTH neighbours and walls, then farthest from neighbours, then nearest centre
        score = (round(min(nbr_clear, wall_clear), 4), round(nbr_clear, 4), -round(math.hypot(dx - cx, dy - cy), 4))
        if best_score is None or score > best_score:
            best_score = score
            best_drop = (dx, dy)

    if best_drop is None:
        return None

    drop_fz = floor_z_at(best_drop, floor_z_m, floor)
    # Release low (~15 mm tips above tilted floor.z_at, strictly >= min_floor_clearance_m = 5 mm)
    drop_tips_z = drop_fz + max(cfg.spread_release_height_m, cfg.min_floor_clearance_m)
    drop_tcp_z = round(drop_tips_z + _tool.FINGERTIP_BELOW_TCP_M, 4)
    transit_z = effective_transit_tcp_z_m(bin_fp, floor_z_m, floor)

    return SpreadAction(
        target=candidate,
        pick_xy_m=(round(bx, 4), round(by, 4)),
        pick_yaw_deg=round(pick_yaw_deg, 1),
        drop_xy_m=(round(best_drop[0], 4), round(best_drop[1], 4)),
        drop_tcp_z_m=drop_tcp_z,
        transit_tcp_z_m=transit_z,
        preopen_width_mm=preopen_mm,
        preopen_command_m=round(gcal.command_m_for_actual_mm(preopen_mm), 4),
        grasp_width_mm=grasp_mm,
        grasp_command_m=round(gcal.command_m_for_actual_mm(grasp_mm), 4),
        drop_yaw_deg=round(target_drop_yaw, 1),
        pick_short_yaw_rad=pick_short_yaw_rad,
        needs_resurvey=True,
        reason=(
            f"spread pick-and-drop {candidate.detection.color} from ({bx:.3f},{by:.3f}) "
            f"to emptiest spot ({best_drop[0]:.3f},{best_drop[1]:.3f}) at drop_yaw={target_drop_yaw:.0f} deg"
        ),
    )


# ---------------------------------------------------------------------------
# Wall-to-centre push planner (strictly wall-clearance & floor-plane gated)
# ---------------------------------------------------------------------------

def _point_segment_distance_and_t(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, float]:
    """Return (perpendicular distance from P to segment AB, projection t in [0, 1])."""
    vx, vy = bx - ax, by - ay
    seg_len2 = vx * vx + vy * vy
    if seg_len2 < 1e-12:
        return math.hypot(px - ax, py - ay), 0.0
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / seg_len2))
    proj_x, proj_y = ax + t * vx, ay + t * vy
    return math.hypot(px - proj_x, py - proj_y), t


def plan_wall_push(
    candidate: ScoredCandidate,
    bin_fp: BinFootprint,
    floor_z_m: float,
    *,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    other_xys: Sequence[tuple[float, float]] = (),
    floor: FloorConfig | None = None,
) -> PushAction | None:
    """Compute a strictly wall-safe closed-gripper push toward the bin centre, or None if unsafe.

    Safety invariants (enforced before returning):
      1) Every point along [start_xy, end_xy] passes check_yaw_bin_clearance(..., opening_mm=0.0)
         accounting for the 2F-140's 64 mm outer fingers along tool X and 19.6 mm knuckles along Y.
      2) start_xy clears BOTH the target block AND every neighbour block (never descends onto a block).
      3) tip_z >= max(FloorConfig.z_at(start), FloorConfig.z_at(end)) + cfg.min_floor_clearance_m (>= 5 mm).
      4) Returns None (never raises AssertionError) if no wall-safe lane exists.
    """
    cx, cy = bin_center_xy(bin_fp)
    bx, by = candidate.xy_m

    dx, dy = cx - bx, cy - by
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        dx, dy, norm = 1.0, 0.0, 1.0
    base_ux, base_uy = dx / norm, dy / norm
    needed_inward = max(cfg.push_distance_m, cfg.open_wall_margin_m - candidate.nearest_wall_dist_m + 0.025)
    base_dist = min(needed_inward, max(0.035, norm))

    obstacles = [pt for pt in other_xys if math.hypot(pt[0] - bx, pt[1] - by) > 0.012]
    geom_target = geometry_for_color(candidate.detection.color, cfg.color_geometry)
    back_offset = max(0.038, 0.5 * geom_target.length_m + 0.008)
    min_start_clear_target = 0.5 * geom_target.height_m + 0.008  # ~31 mm RS PRO, ~28 mm beige
    min_start_clear_nbr = 0.036  # never descend on top of a neighbouring block

    best_choice: tuple | None = None
    for deg in (0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0, -70.0, 70.0, -80.0, 80.0):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        ux = base_ux * c - base_uy * s
        uy = base_ux * s + base_uy * c

        # Orient closed pink fingers so their flat 20 mm face (along tool X) is perpendicular to push dir
        push_yaw_deg = round((math.degrees(math.atan2(uy, ux)) + 90.0) % 180.0, 1)

        # Compute exact yaw-specific wall margins (mx, my) at closed opening (0.0 mm) + 0.5 mm rounding pad
        fz_here = floor_z_at((bx, by), floor_z_m, floor)
        _, mx, my = check_yaw_bin_clearance((bx, by), push_yaw_deg, bin_fp, fz_here, 0.0, cfg, floor=floor)
        mx_pad, my_pad = mx + 0.0005, my + 0.0005
        if bin_fp.x_min + mx_pad >= bin_fp.x_max - mx_pad or bin_fp.y_min + my_pad >= bin_fp.y_max - my_pad:
            continue

        sx = min(max(bx - ux * back_offset, bin_fp.x_min + mx_pad), bin_fp.x_max - mx_pad)
        sy = min(max(by - uy * back_offset, bin_fp.y_min + my_pad), bin_fp.y_max - my_pad)

        # CRITICAL #3: start point MUST NOT land on target block OR on any neighbour block!
        if math.hypot(sx - bx, sy - by) < min_start_clear_target:
            continue
        if any(math.hypot(sx - ox, sy - oy) < min_start_clear_nbr for ox, oy in obstacles):
            continue

        ex = min(max(sx + ux * base_dist, bin_fp.x_min + mx_pad), bin_fp.x_max - mx_pad)
        ey = min(max(sy + uy * base_dist, bin_fp.y_min + my_pad), bin_fp.y_max - my_pad)

        # Verify entire segment clears all 4 bin walls at push_yaw_deg
        if not check_segment_bin_clearance((sx, sy), (ex, ey), push_yaw_deg, bin_fp, floor_z_m, 0.0, cfg, floor=floor):
            continue

        end_wall_clear = nearest_wall_distance_m((ex, ey), bin_fp)
        if candidate.zone != "pickable":
            if end_wall_clear <= candidate.nearest_wall_dist_m + 0.005:
                continue
        else:
            if math.hypot(ex - sx, ey - sy) < 0.025:
                continue

        blocking_ts: list[float] = []
        for ox, oy in obstacles:
            dist, t = _point_segment_distance_and_t(ox, oy, bx, by, ex, ey)
            if dist < cfg.push_corridor_half_width_m and t > 0.05:
                blocking_ts.append(t)

        seg_len = math.hypot(ex - sx, ey - sy)
        if blocking_ts and seg_len > 1e-6:
            first_t = min(blocking_ts)
            safe_dist = max(0.025, first_t * seg_len - cfg.push_corridor_half_width_m)
            if safe_dist < seg_len:
                ex_short = min(max(sx + ux * safe_dist, bin_fp.x_min + mx), bin_fp.x_max - mx)
                ey_short = min(max(sy + uy * safe_dist, bin_fp.y_min + my), bin_fp.y_max - my)
                if (
                    nearest_wall_distance_m((ex_short, ey_short), bin_fp) > candidate.nearest_wall_dist_m + 0.005
                    and check_segment_bin_clearance((sx, sy), (ex_short, ey_short), push_yaw_deg, bin_fp, floor_z_m, 0.0, cfg, floor=floor)
                ):
                    ex, ey = ex_short, ey_short
                    blocking_ts = [
                        t
                        for ox, oy in obstacles
                        for dist, t in (_point_segment_distance_and_t(ox, oy, bx, by, ex, ey),)
                        if dist < cfg.push_corridor_half_width_m and t > 0.05
                    ]

        n_obs = len(blocking_ts)
        actual_dist = math.hypot(ex - sx, ey - sy)
        if actual_dist < 0.020:
            continue
        end_wall_clear = nearest_wall_distance_m((ex, ey), bin_fp)
        reaches_pickable = end_wall_clear >= cfg.open_wall_margin_m
        score = (n_obs, 0 if reaches_pickable else 1, abs(deg), -end_wall_clear, -actual_dist)
        if best_choice is None or score < best_choice[0]:
            best_choice = (score, sx, sy, ex, ey, ux, uy, actual_dist, n_obs, deg, push_yaw_deg)

    if best_choice is None:
        return None
    _, sx, sy, ex, ey, ux, uy, actual_dist, n_obs, steer_deg, push_yaw_deg = best_choice

    # CRITICAL #2: worst-case tilted floor plane across [start, end] + >= 5 mm floor clearance!
    worst_floor_z = max(floor_z_at((sx, sy), floor_z_m, floor), floor_z_at((ex, ey), floor_z_m, floor))
    base_tip_z = worst_floor_z + max(cfg.push_tip_height_above_floor_m, cfg.min_floor_clearance_m)
    tip_z = min(
        base_tip_z + candidate.est_layer * cfg.push_layer_height_m,
        bin_fp.wall_top_z_m - 0.010,
    )
    push_tcp_z = tip_z + _tool.FINGERTIP_BELOW_TCP_M
    hover_tcp_z = bin_fp.wall_top_z_m + cfg.push_hover_above_rim_m + _tool.FINGERTIP_BELOW_TCP_M
    transit_tcp_z = effective_transit_tcp_z_m(bin_fp, floor_z_m, floor)

    may_tumble = candidate.est_layer > 0
    steer_note = f", steered {steer_deg:+.0f} deg" if abs(steer_deg) > 1e-3 else ""
    obs_note = f", {n_obs} corridor obstacle(s)" if n_obs else ", clear lane"
    tumble_note = f", stacked L{candidate.est_layer} (may tumble -> re-survey)" if may_tumble else ""
    return PushAction(
        target=candidate,
        start_xy_m=(round(sx, 4), round(sy, 4)),
        end_xy_m=(round(ex, 4), round(ey, 4)),
        push_tcp_z_m=round(push_tcp_z, 4),
        hover_tcp_z_m=round(hover_tcp_z, 4),
        transit_tcp_z_m=round(transit_tcp_z, 4),
        direction_xy=(round(ux, 4), round(uy, 4)),
        distance_m=round(actual_dist, 4),
        speed_m_s=cfg.push_speed_m_s,
        force_limit_n=cfg.push_force_limit_n,
        corridor_obstacles=n_obs,
        steered_angle_deg=steer_deg,
        push_yaw_deg=push_yaw_deg,
        target_layer=candidate.est_layer,
        may_tumble=may_tumble,
        needs_resurvey=True,
        reason=(
            f"nudge {candidate.detection.color} block ({candidate.zone}) "
            f"{actual_dist*100:.1f} cm inward{steer_note}{obs_note}{tumble_note}"
        ),
    )


def plan_boundary_sweep(
    candidates: Sequence[ScoredCandidate],
    bin_fp: BinFootprint,
    floor_z_m: float,
    *,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    target_wall: Literal["x_min", "x_max", "y_min", "y_max"] = "y_min",
    floor: FloorConfig | None = None,
) -> PushAction | None:
    """Plan a wall-clearance-verified flat-face boundary sweep using tilted floor Z + >= 5 mm clearance."""
    in_bin = [c for c in candidates if c.zone != "outside"]
    if not in_bin:
        return None
    cx, cy = bin_center_xy(bin_fp)
    fz_mid = floor_z_at((cx, cy), floor_z_m, floor)
    push_yaw_deg = 0.0 if target_wall in ("y_min", "y_max") else 90.0
    _, mx, my = check_yaw_bin_clearance((cx, cy), push_yaw_deg, bin_fp, fz_mid, 0.0, cfg, floor=floor)
    m_stop = max(cfg.open_wall_margin_m, my if target_wall in ("y_min", "y_max") else mx)

    if target_wall == "y_min":
        sx, sy = cx, bin_fp.y_max - my - 0.005
        ex, ey = cx, bin_fp.y_min + m_stop
    elif target_wall == "y_max":
        sx, sy = cx, bin_fp.y_min + my + 0.005
        ex, ey = cx, bin_fp.y_max - m_stop
    elif target_wall == "x_min":
        sx, sy = bin_fp.x_max - mx - 0.005, cy
        ex, ey = bin_fp.x_min + m_stop, cy
    else:
        sx, sy = bin_fp.x_min + mx + 0.005, cy
        ex, ey = bin_fp.x_max - m_stop, cy

    dx, dy = ex - sx, ey - sy
    dist = math.hypot(dx, dy)
    if dist < 0.02:
        return None
    if not check_segment_bin_clearance((sx, sy), (ex, ey), push_yaw_deg, bin_fp, floor_z_m, 0.0, cfg, floor=floor):
        return None

    ux, uy = dx / dist, dy / dist
    worst_floor_z = max(floor_z_at((sx, sy), floor_z_m, floor), floor_z_at((ex, ey), floor_z_m, floor))
    tip_z = worst_floor_z + max(cfg.push_tip_height_above_floor_m, cfg.min_floor_clearance_m)
    push_tcp_z = tip_z + _tool.FINGERTIP_BELOW_TCP_M
    hover_tcp_z = bin_fp.wall_top_z_m + cfg.push_hover_above_rim_m + _tool.FINGERTIP_BELOW_TCP_M
    transit_tcp_z = effective_transit_tcp_z_m(bin_fp, floor_z_m, floor)

    return PushAction(
        target=in_bin[0],
        start_xy_m=(round(sx, 4), round(sy, 4)),
        end_xy_m=(round(ex, 4), round(ey, 4)),
        push_tcp_z_m=round(push_tcp_z, 4),
        hover_tcp_z_m=round(hover_tcp_z, 4),
        transit_tcp_z_m=round(transit_tcp_z, 4),
        direction_xy=(round(ux, 4), round(uy, 4)),
        distance_m=round(dist, 4),
        speed_m_s=cfg.push_speed_m_s,
        force_limit_n=cfg.push_force_limit_n,
        corridor_obstacles=0,
        steered_angle_deg=0.0,
        push_yaw_deg=push_yaw_deg,
        target_layer=0,
        may_tumble=False,
        needs_resurvey=True,
        reason=f"boundary sweep {dist*100:.1f} cm toward {target_wall} (yaw={push_yaw_deg:.0f} deg, wall-clearance verified)",
    )


def estimate_grasp_start_tcp_z_m(
    candidate: ScoredCandidate,
    floor_z_m: float,
    *,
    layer_height_m: float = 0.015,
    approach_margin_m: float = 0.025,
    is_on_edge: bool = False,
    floor: FloorConfig | None = None,
    cfg: PileStrategyConfig = PileStrategyConfig(),
) -> float:
    """Safe TCP z to begin guarded descent above a block (clears stacked layers AND 46.5 mm on-edge blocks)."""
    fz = floor_z_at(candidate.xy_m, floor_z_m, floor)
    if is_on_edge:
        geom = geometry_for_color(candidate.detection.color, cfg.color_geometry)
        est_top_z = fz + max(geom.height_m, (candidate.est_layer + 1) * layer_height_m)
    else:
        est_top_z = fz + (candidate.est_layer + 1) * layer_height_m
    return round(est_top_z + approach_margin_m + _tool.FINGERTIP_BELOW_TCP_M, 4)


# ---------------------------------------------------------------------------
# Main action selector (unoccluded top-down + wall-safe pick/spread/push)
# ---------------------------------------------------------------------------

def plan_next_action(
    detections: Sequence[BlockDetection],
    xy_by_index: Sequence[tuple[float, float]],
    bin_fp: BinFootprint,
    floor_z_m: float,
    *,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    needed_colors: Sequence[str] | None = None,
    floor_px_per_m2: float | None = None,
    recent_push_xys: Sequence[tuple[float, float]] = (),
    failed_pick_xys: Sequence[tuple[float, float]] = (),
    recent_spread_xys: Sequence[tuple[float, float]] = (),
    total_spreads_done: int = 0,
    floor: FloorConfig | None = None,
    gripper_calib: GripperCalibration | None = None,
    survey_tcp_pose: Sequence[float] | None = None,
    calib: FisheyeCalibration | None = None,
    cam_to_base_yaw_offset_deg: float = 0.0,
) -> PileAction:
    """Choose the next wall-safe action: pick, spread_pick_drop, push, or none.

    Strict invariants:
      - Never picks an occluded block while any unoccluded wall-safe pick/spread/push exists.
      - Every pick yaw is verified via check_yaw_bin_clearance() using real config/gripper.json widths.
      - failed_pick_xys is checked on BOTH middle picks AND wall-parallel picks (never loops).
      - No colour priority unless needed_colors is explicitly passed.
    """
    gcal = gripper_calib or GripperCalibration.load()
    transit_z = effective_transit_tcp_z_m(bin_fp, floor_z_m, floor)
    assessment = assess_pile(
        detections, xy_by_index, bin_fp, cfg=cfg, floor_px_per_m2=floor_px_per_m2, floor_z_m=floor_z_m, floor=floor
    )
    in_bin = [c for c in assessment.candidates if c.zone != "outside"]
    if not in_bin:
        return PileAction(kind="none", assessment=assessment, transit_tcp_z_m=transit_z, reason="no blocks inside source bin")

    def _norm_color(c: str) -> str:
        lc = str(c).strip().lower()
        return "beige" if lc in ("grey", "gray") else lc

    color_set = {_norm_color(c) for c in needed_colors if c} if needed_colors else None
    all_in_bin_xys = [c.xy_m for c in in_bin]

    def _failed_pick_count(xy: tuple[float, float]) -> int:
        return sum(1 for fx, fy in failed_pick_xys if math.hypot(fx - xy[0], fy - xy[1]) < 0.025)

    def _recent_push_count(xy: tuple[float, float]) -> int:
        return sum(1 for px, py in recent_push_xys if math.hypot(px - xy[0], py - xy[1]) < 0.025)

    def _recent_spread_count(xy: tuple[float, float]) -> int:
        return sum(1 for sx, sy in recent_spread_xys if math.hypot(sx - xy[0], sy - xy[1]) < 0.025)

    def _spread_allowed(xy: tuple[float, float]) -> bool:
        return (
            total_spreads_done < cfg.max_spreads_per_kit
            and _recent_spread_count(xy) < cfg.max_spreads_per_block
        )

    def _make_pick_action(chosen: ScoredCandidate, yaw_deg: float, note_prefix: str) -> PileAction:
        edge_plan = detect_on_edge_and_plan_pinch(
            chosen.detection,
            cfg,
            gripper_calib=gcal,
            survey_tcp_pose=survey_tcp_pose,
            calib=calib,
            cam_to_base_yaw_offset_deg=cam_to_base_yaw_offset_deg,
        )
        grasp_mm = edge_plan.pinch_width_mm if edge_plan.is_on_edge else chosen.grasp_width_mm
        preopen_mm = (
            edge_plan.pre_open_width_mm
            if edge_plan.is_on_edge
            else preopen_width_mm_for_color(chosen.detection.color, preopen_margin_mm=cfg.preopen_margin_mm, overrides=cfg.color_geometry)
        )
        return PileAction(
            kind="pick",
            candidate=chosen,
            grasp_width_mm=grasp_mm,
            preopen_width_mm=preopen_mm,
            preopen_command_m=round(gcal.actual_mm_to_command_m(preopen_mm), 4),
            grasp_command_m=round(gcal.actual_mm_to_command_m(grasp_mm), 4),
            grasp_yaw_deg=yaw_deg,
            est_grasp_start_tcp_z_m=estimate_grasp_start_tcp_z_m(
                chosen, floor_z_m, is_on_edge=edge_plan.is_on_edge, floor=floor, cfg=cfg
            ),
            transit_tcp_z_m=transit_z,
            edge_pinch=edge_plan if edge_plan.is_on_edge else None,
            assessment=assessment,
            reason=(
                f"{note_prefix} [{edge_plan.reason}]: {chosen.detection.color} at ({chosen.xy_m[0]:.3f}, {chosen.xy_m[1]:.3f})"
                if edge_plan.is_on_edge
                else f"{note_prefix} (yaw={yaw_deg:.0f} deg): {chosen.detection.color} at ({chosen.xy_m[0]:.3f}, {chosen.xy_m[1]:.3f})"
            ),
        )

    # Evaluate wall-safe pick yaw for every block inside the bin (handles narrow real 230.9 mm bin cleanly!)
    candidates_pool = in_bin
    if color_set is not None:
        needed_pool = [c for c in in_bin if _norm_color(c.detection.color) in color_set]
        if needed_pool:
            candidates_pool = needed_pool

    feasible_picks: list[tuple[ScoredCandidate, float]] = []
    trapped_picks: list[tuple[ScoredCandidate, float]] = []
    wall_blocked: list[ScoredCandidate] = []
    for c in candidates_pool:
        edge_plan = detect_on_edge_and_plan_pinch(
            c.detection,
            cfg,
            gripper_calib=gcal,
            survey_tcp_pose=survey_tcp_pose,
            calib=calib,
            cam_to_base_yaw_offset_deg=cam_to_base_yaw_offset_deg,
        )
        open_mm = (
            edge_plan.pre_open_width_mm
            if edge_plan.is_on_edge
            else preopen_width_mm_for_color(c.detection.color, preopen_margin_mm=cfg.preopen_margin_mm, overrides=cfg.color_geometry)
        )
        ok_yaw, best_yaw = compute_optimal_grasp_yaw(
            c.detection,
            c.xy_m,
            bin_fp,
            all_in_bin_xys,
            cfg,
            floor_z_m=floor_z_m,
            floor=floor,
            opening_mm=open_mm,
            survey_tcp_pose=survey_tcp_pose,
            calib=calib,
            cam_to_base_yaw_offset_deg=cam_to_base_yaw_offset_deg,
        )
        # Also try Gap (a) wall-parallel yaw if orientation allows
        if not ok_yaw and cfg.enable_wall_parallel_grasp:
            base_angle = image_angle_to_base_yaw_deg(
                c.detection.angle_deg,
                survey_tcp_pose=survey_tcp_pose,
                calib=calib,
                cam_to_base_yaw_offset_deg=cam_to_base_yaw_offset_deg,
            )
            ok_wp, wp_yaw, _ = compute_wall_parallel_grasp_yaw(
                c.xy_m, bin_fp, cfg, floor_z_m=floor_z_m, floor=floor, opening_mm=open_mm, block_base_yaw_deg=base_angle
            )
            if ok_wp:
                ok_yaw, best_yaw = True, wp_yaw

        if ok_yaw:
            if _failed_pick_count(c.xy_m) == 0:
                feasible_picks.append((c, best_yaw))
            else:
                trapped_picks.append((c, best_yaw))
        else:
            wall_blocked.append(c)

    # 1) Priority 1: UNOCCLUDED wall-safe picks (both interior AND orientation-aligned wall-parallel!)
    unoccluded_picks = [(c, y) for c, y in feasible_picks if not c.occluded]
    if unoccluded_picks:
        if assessment.is_pile_mode:
            unoccluded_picks.sort(
                key=lambda item: (
                    -item[0].est_layer,
                    -round(item[0].area_ratio, 3),
                    -item[0].top_score,
                    item[0].dist_to_bin_center_m,
                )
            )
            c0, y0 = unoccluded_picks[0]
            note = f"pile-mode top/unoccluded pick (layer={c0.est_layer}, vis={c0.visible_fraction:.0%}, ar={c0.area_ratio:.3f})"
        else:
            unoccluded_picks.sort(
                key=lambda item: (
                    -item[0].est_layer,
                    -round(item[0].area_ratio, 3),
                    -item[0].top_score,
                    -item[0].min_neighbor_px,
                    item[0].dist_to_bin_center_m,
                )
            )
            c0, y0 = unoccluded_picks[0]
            note = f"sparse unoccluded pick (vis={c0.visible_fraction:.0%}, ar={c0.area_ratio:.3f})"
        return _make_pick_action(c0, y0, note)

    # 2) Priority 2: Trapped/failed-pick blocks -> spread via PICK-AND-DROP to emptiest free spot (Yubo's direction)
    # or wall-safe relocate push if prefer_pick_and_drop_spread is False and enable_floor_pushes is True.
    if trapped_picks:
        trapped_picks.sort(key=lambda item: (1 if item[0].occluded else 0, -round(item[0].visible_fraction, 2), -round(item[0].area_ratio, 3)))
        for c_trapped, y_trapped in trapped_picks:
            if cfg.prefer_pick_and_drop_spread and _spread_allowed(c_trapped.xy_m):
                spread = plan_spread_pick_and_drop(
                    c_trapped, y_trapped, bin_fp, floor_z_m, cfg=cfg, other_xys=all_in_bin_xys, floor=floor, gripper_calib=gcal
                )
                if spread is not None:
                    return PileAction(
                        kind="spread_pick_drop",
                        candidate=c_trapped,
                        spread=spread,
                        grasp_width_mm=spread.grasp_width_mm,
                        preopen_width_mm=spread.preopen_width_mm,
                        preopen_command_m=spread.preopen_command_m,
                        grasp_command_m=spread.grasp_command_m,
                        grasp_yaw_deg=spread.pick_yaw_deg,
                        transit_tcp_z_m=spread.transit_tcp_z_m,
                        assessment=assessment,
                        reason=f"relocate trapped {c_trapped.detection.color} via pick-and-drop: {spread.reason}",
                    )
            if cfg.enable_floor_pushes:
                push = plan_wall_push(c_trapped, bin_fp, floor_z_m, cfg=cfg, other_xys=all_in_bin_xys, floor=floor)
                if push is not None:
                    return PileAction(
                        kind="push",
                        candidate=c_trapped,
                        push=push,
                        transit_tcp_z_m=push.transit_tcp_z_m,
                        assessment=assessment,
                        reason=f"relocate partially-trapped {c_trapped.detection.color} block (avoid repeat grasp): {push.reason}",
                    )

    # 2.5) Uncover occluded needed blocks by spreading an UNOCCLUDED covering/nearest block (any colour!)
    occluded_needed = [c for c, _ in feasible_picks if c.occluded] + [c for c in wall_blocked if c.occluded]
    if occluded_needed and cfg.prefer_pick_and_drop_spread:
        uncovering_candidates: list[tuple[float, ScoredCandidate, float]] = []
        for c_all in in_bin:
            if c_all.occluded or not _spread_allowed(c_all.xy_m):
                continue
            edge_all = detect_on_edge_and_plan_pinch(
                c_all.detection,
                cfg,
                gripper_calib=gcal,
                survey_tcp_pose=survey_tcp_pose,
                calib=calib,
                cam_to_base_yaw_offset_deg=cam_to_base_yaw_offset_deg,
            )
            open_all = (
                edge_all.pre_open_width_mm
                if edge_all.is_on_edge
                else preopen_width_mm_for_color(
                    c_all.detection.color, preopen_margin_mm=cfg.preopen_margin_mm, overrides=cfg.color_geometry
                )
            )
            ok_all, yaw_all = compute_optimal_grasp_yaw(
                c_all.detection,
                c_all.xy_m,
                bin_fp,
                all_in_bin_xys,
                cfg,
                floor_z_m=floor_z_m,
                floor=floor,
                opening_mm=open_all,
                survey_tcp_pose=survey_tcp_pose,
                calib=calib,
                cam_to_base_yaw_offset_deg=cam_to_base_yaw_offset_deg,
            )
            if not ok_all:
                continue
            # Prefer an unoccluded block overlapping or closest to an occluded needed block
            best_dist = min(math.hypot(c_all.xy_m[0] - occ.xy_m[0], c_all.xy_m[1] - occ.xy_m[1]) for occ in occluded_needed)
            def _ov_frac(da: BlockDetection, db: BlockDetection) -> float:
                ax, ay, aw, ah = da.bbox
                bx, by, bw, bh = db.bbox
                iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
                ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
                return (iw * ih) / max(float(aw * ah), 1.0)
            overlaps_occ = any(
                _ov_frac(occ.detection, c_all.detection) >= cfg.bbox_overlap_iou_thresh
                for occ in occluded_needed
            )
            priority = (0.0 if overlaps_occ else 1.0) + best_dist
            uncovering_candidates.append((priority, c_all, yaw_all))
        uncovering_candidates.sort(key=lambda item: (item[0], -item[1].est_layer, -round(item[1].area_ratio, 3)))
        for _, c_cover, y_cover in uncovering_candidates:
            spread = plan_spread_pick_and_drop(
                c_cover, y_cover, bin_fp, floor_z_m, cfg=cfg, other_xys=all_in_bin_xys, floor=floor, gripper_calib=gcal
            )
            if spread is not None:
                return PileAction(
                    kind="spread_pick_drop",
                    candidate=c_cover,
                    spread=spread,
                    grasp_width_mm=spread.grasp_width_mm,
                    preopen_width_mm=spread.preopen_width_mm,
                    preopen_command_m=spread.preopen_command_m,
                    grasp_command_m=spread.grasp_command_m,
                    grasp_yaw_deg=spread.pick_yaw_deg,
                    transit_tcp_z_m=spread.transit_tcp_z_m,
                    assessment=assessment,
                    reason=f"uncover occluded needed block by spreading {c_cover.detection.color}: {spread.reason}",
                )

    # 3) Priority 3: Unoccluded wall-blocked blocks (wall-clearance-verified inward push ONLY if enable_floor_pushes)
    if cfg.enable_floor_pushes:
        fresh_unoccluded_wall = [
            c for c in wall_blocked
            if not c.occluded and _recent_push_count(c.xy_m) < cfg.max_pushes_same_spot
        ]
        planned_top_wall: list[tuple[ScoredCandidate, PushAction]] = []
        for c in fresh_unoccluded_wall:
            p_act = plan_wall_push(c, bin_fp, floor_z_m, cfg=cfg, other_xys=all_in_bin_xys, floor=floor)
            if p_act is not None:
                planned_top_wall.append((c, p_act))
        if planned_top_wall:
            planned_top_wall.sort(
                key=lambda item: (
                    -item[0].est_layer,
                    -round(item[0].area_ratio, 3),
                    item[1].corridor_obstacles,
                    0 if item[0].zone == "wall_pushable" else 1,
                    abs(item[1].steered_angle_deg),
                    -item[0].top_score,
                    -item[0].nearest_wall_dist_m,
                )
            )
            chosen, push = planned_top_wall[0]
            return PileAction(
                kind="push",
                candidate=chosen,
                push=push,
                transit_tcp_z_m=push.transit_tcp_z_m,
                assessment=assessment,
                reason=push.reason,
            )

    # 4) Priority 4: Fallback to occluded wall-safe picks ONLY if explicitly enabled (default False: never drive
    # open tips onto a covering block of another colour)
    occluded_picks = [(c, y) for c, y in feasible_picks if c.occluded]
    if occluded_picks and cfg.allow_occluded_pick_fallback:
        occluded_picks.sort(
            key=lambda item: (
                -round(item[0].visible_fraction, 2),
                -round(item[0].area_ratio, 3),
                -item[0].top_score,
                item[0].dist_to_bin_center_m,
            )
        )
        c0, y0 = occluded_picks[0]
        note = f"fallback most-visible pick (vis={c0.visible_fraction:.0%}, ar={c0.area_ratio:.3f})"
        return _make_pick_action(c0, y0, note)

    # 5) Priority 5: Fallback to any remaining wall-safe push (only when enable_floor_pushes is True)
    if cfg.enable_floor_pushes:
        planned_fallback_pushes: list[tuple[ScoredCandidate, PushAction]] = []
        for c in wall_blocked:
            p_act = plan_wall_push(c, bin_fp, floor_z_m, cfg=cfg, other_xys=all_in_bin_xys, floor=floor)
            if p_act is not None:
                planned_fallback_pushes.append((c, p_act))
        if planned_fallback_pushes:
            planned_fallback_pushes.sort(
                key=lambda item: (
                    1 if _recent_push_count(item[0].xy_m) >= cfg.max_pushes_same_spot else 0,
                    1 if item[0].occluded else 0,
                    -round(item[0].visible_fraction, 2),
                    -round(item[0].area_ratio, 3),
                    -item[0].est_layer,
                    item[1].corridor_obstacles,
                    abs(item[1].steered_angle_deg),
                    -item[0].top_score,
                )
            )
            chosen, push = planned_fallback_pushes[0]
            return PileAction(
                kind="push",
                candidate=chosen,
                push=push,
                transit_tcp_z_m=push.transit_tcp_z_m,
                assessment=assessment,
                reason=push.reason,
            )

    return PileAction(
        kind="none",
        assessment=assessment,
        transit_tcp_z_m=transit_z,
        reason="no wall-safe pick, spread, or push available for remaining tight-corner blocks",
    )


# ---------------------------------------------------------------------------
# Dry-run-first push executor (for offline verification / future integration)
# ---------------------------------------------------------------------------

def execute_push_plan(
    push: PushAction,
    runner: Any = None,
    *,
    dry_run: bool = True,
) -> list[str]:
    """Log (dry_run=True) a closed-gripper wall push sequence; live execution stays gated.

    Live execution (dry_run=False) ALWAYS raises NotImplementedError (even when runner is None)
    until safety-reviewed and explicitly enabled on UR12e_2.
    """
    if not dry_run:
        raise NotImplementedError(
            "Live closed-gripper push execution is intentionally disabled until Yubo's safety review is approved."
        )
    sx, sy = push.start_xy_m
    ex, ey = push.end_xy_m
    steps = [
        f"dry-run: close_gripper(0.0 mm) for flat-face push (yaw={push.push_yaw_deg:.1f} deg)",
        f"dry-run: move_l_transit(x={sx:.4f}, y={sy:.4f}, z={push.transit_tcp_z_m:.4f})",
        f"dry-run: move_l_hover(x={sx:.4f}, y={sy:.4f}, z={push.hover_tcp_z_m:.4f})",
        f"dry-run: guarded_descend(x={sx:.4f}, y={sy:.4f}, z={push.push_tcp_z_m:.4f}, fz_limit={push.force_limit_n:.1f} N)",
        f"dry-run: guarded_push(x={ex:.4f}, y={ey:.4f}, z={push.push_tcp_z_m:.4f}, speed={push.speed_m_s:.3f} m/s, f_limit={push.force_limit_n:.1f} N)",
        f"dry-run: retract(x={ex:.4f}, y={ey:.4f}, z={push.transit_tcp_z_m:.4f})",
        "dry-run: resurvey_cam2() # verify settled block XY after push (re-push if tumbled/not yet pickable)",
    ]
    return steps
