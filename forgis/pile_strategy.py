"""Standalone top-down pile-clearing and wall-to-centre push strategy for UR12e_2 kitting.

Opt-in experimental module: does NOT modify forgis/fallback_pick.py or forgis/orchestrator.py.
Designed to be tested offline / in dry-run / in Isaac Sim before wiring into live runs.

Physical dimensions from assets/cad/README.md (measured directly from the organiser STL meshes):
  - RS PRO 878-7496 (blue, black):  5.1 x 60.0 x 46.5 mm  (flat face ~2790 mm^2)
  - Wieland WTN 4   (beige):        6.1 x 40.7 x 40.9 mm  (flat face ~1665 mm^2, ~0.60x area)

Default starting bin inventory (kitting_description.docx): 10 blue, 8 black, 2 beige (20 total;
judges or overflow tests may place > 20 or stacked piles). No colour priority is enforced by default.

Core strategy:
  1. Detect crowded / stacked / >20-block piles automatically from count, overlap, and area ratio.
  2. Estimate relative stack height ("top-of-pile" score) per block using:
       - colour-normalized apparent area (accounting for smaller beige blocks),
       - contour completeness / aspect consistency (unoccluded top blocks),
       - cluster / bin-centre bias (stacks peak toward the middle).
  3. Clear pickable blocks top-down and middle-first so stacks settle safely.
  4. When blocks sit too close to bin walls/corners for an open-gripper grasp, plan a guarded
     closed-gripper push (pink tips closed = 5 mm radius vs 75+ mm open) inward toward the bin
     centre, then re-survey and pick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from forgis import tool as _tool
from forgis.fallback_pick import BinFootprint, BlockDetection

# ---------------------------------------------------------------------------
# CAD-measured block geometry (assets/cad/README.md) & default inventory
# ---------------------------------------------------------------------------

DEFAULT_BLOCK_COUNTS: dict[str, int] = {"blue": 10, "black": 8, "beige": 2}
DEFAULT_TOTAL_BLOCKS: int = sum(DEFAULT_BLOCK_COUNTS.values())  # 20


@dataclass(frozen=True)
class BlockGeometry:
    """Physical dimensions of one terminal-block model in metres (from assets/cad/README.md)."""

    model: str
    width_m: float   # X: thin dimension (grasp thickness when lying on edge, height when lying flat)
    length_m: float  # Y: long dimension
    height_m: float  # Z: height standing on DIN rail feet

    @property
    def flat_area_m2(self) -> float:
        """Largest face area (lying flat, Y x Z)."""
        return self.length_m * self.height_m

    @property
    def flat_aspect(self) -> float:
        """Length / height ratio of the flat face (>= 1.0)."""
        lo, hi = sorted((self.length_m, self.height_m))
        return hi / max(lo, 1e-6)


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

# Blue and black are standard RS PRO size; beige is the slightly smaller Wieland WTN 4.
DEFAULT_COLOR_GEOMETRY: dict[str, BlockGeometry] = {
    "blue": RS_PRO_878_7496,
    "black": RS_PRO_878_7496,
    "beige": WIELAND_WTN_4,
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
    """Nominal closed-grasp target width in mm for a colour (uses CAD thickness, clamped >= 5 mm)."""
    geom = geometry_for_color(color, overrides)
    return round(max(5.0, geom.width_m * 1000.0), 2)


# ---------------------------------------------------------------------------
# Strategy configuration & output data structures
# ---------------------------------------------------------------------------

ZoneKind = Literal["pickable", "wall_pushable", "wall_corner_tight", "outside"]


@dataclass(frozen=True)
class PileStrategyConfig:
    """Tunables for pile detection, top-down scoring, and closed-gripper wall pushes."""

    # Pile-mode detection triggers
    pile_count_threshold: int = 20          # > 20 (or >= threshold when overlap is high)
    crowded_count_threshold: int = 16       # combined with overlap_ratio_threshold
    overlap_neighbor_px: float = 55.0       # pixel spacing below which two blocks are considered touching/stacked
    overlap_ratio_threshold: float = 0.35   # fraction of blocks with a close neighbour -> pile mode
    coverage_ratio_threshold: float = 0.55  # total block area / bin floor area -> dense pile

    # Wall clearance margins (m) from inner bin wall to tool axis, derived from forgis/tool.py TOOL_PARTS
    # at a 120 mm bin rim (below_rim = 0.125 m, + 10 mm air margin, matching fallback_pick.check_bin_wall_clearance):
    #   - Open grasp (50 mm pre-open) along closing axis (tool X): 0.025 + 0.064 (2F-140 outer arms) + 0.010 = 0.099 m
    #   - Vertical thin axis (tool Y, knuckles 19.6 mm + 10 mm margin) for wall-parallel grasp: 0.030 m
    #   - Closed-gripper blade push (pink tip 5 mm outer, outer arms parallel to wall; <=10 deg tilt keeps knuckles
    #     clear of rim while tips reach 18 mm from wall behind a wall-hugging block): 0.018 m
    finger_pad_margin_m: float = 0.010
    preopen_width_mm: float = 50.0
    open_wall_margin_m: float = 0.099
    closed_wall_margin_m: float = 0.018

    # Push motion parameters
    push_distance_m: float = 0.065          # sweep inward by ~6.5 cm into the pickable zone
    push_tip_height_above_floor_m: float = 0.0025 # tips ~2.5 mm above bin floor (flat RS PRO block is 5.1 mm tall!)
    push_layer_height_m: float = 0.006      # extra Z height per stacked layer (~block thickness) so tips push the top block
    max_pushes_same_spot: int = 3           # after N pushes at the same spot (wedged/tumbling), try another block first
    push_hover_above_rim_m: float = _tool.RIM_TIPS_CLEARANCE_M + 0.020  # 40 mm tip clearance over rim
    push_speed_m_s: float = 0.03            # slow guarded push
    push_force_limit_n: float = 10.0        # abort/backoff if wrench spikes during push
    push_corridor_half_width_m: float = 0.045  # block-to-block clearance along push lane so it doesn't collide/slide under another block
    min_floor_clearance_m: float = 0.002    # never let tips come within 2 mm of bin floor (guarded by fz limit)

    # Occlusion / visibility guard: never grab underneath another block if an unoccluded block exists
    min_visible_fraction: float = 0.94      # area_ratio below this means part of the block is hidden underneath
    bbox_overlap_iou_thresh: float = 0.03   # overlapping bboxes: lower-elevation/smaller-ratio one is occluded

    # Top-of-pile scoring weights
    w_area_scale: float = 0.50              # apparent-size ratio vs colour baseline (closer to cam2 = higher)
    w_center_bias: float = 0.30             # closeness to pile/bin centre (stacks peak in the middle)
    w_solidity: float = 0.20                # unoccluded bbox aspect match to CAD flat face

    # Optional colour geometry overrides & gaps (a-c) tunables
    enable_wall_parallel_grasp: bool = True  # gap (a): try closing fingers parallel to wall before pushing
    wall_parallel_min_clear_m: float = 0.030 # exact tool Y clearance: 19.6 mm inner knuckles + 10 mm margin (forgis/tool.py)
    stacked_contact_excess_m: float = 0.004  # gap (b): guarded-descent contact TCP z above single flat block -> stacked
    on_edge_aspect_threshold: float = 3.0    # gap (c): bbox aspect >= 3.0 indicates block standing on thin edge
    color_geometry: Mapping[str, BlockGeometry] = field(default_factory=lambda: dict(DEFAULT_COLOR_GEOMETRY))


@dataclass(frozen=True)
class ScoredCandidate:
    """One detected block enriched with base-frame XY, zone classification, and stack/top score."""

    detection: BlockDetection
    xy_m: tuple[float, float]
    zone: ZoneKind
    top_score: float              # higher = more likely on top / middle of pile
    area_ratio: float             # apparent area / colour-normalized floor baseline (>1.0 suggests elevated)
    visible_fraction: float       # estimated visible fraction 0..1 (< min_visible_fraction => occluded underneath)
    occluded: bool                # True if partially hidden or overlapped by a higher block
    est_layer: int                # 0 = floor, 1+ = likely stacked on top of other blocks
    dist_to_bin_center_m: float
    nearest_wall_dist_m: float
    min_neighbor_px: float
    grasp_width_mm: float


@dataclass(frozen=True)
class PileAssessment:
    """Summary of the current source-bin state."""

    total_detected: int
    is_pile_mode: bool
    reason: str
    overlap_ratio: float
    coverage_ratio: float
    pile_center_xy_m: tuple[float, float]
    candidates: tuple[ScoredCandidate, ...]


@dataclass(frozen=True)
class PushAction:
    """Guarded closed-gripper push plan to nudge a wall-hugging block toward the bin centre."""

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
    push_yaw_deg: float = 0.0       # gripper yaw so the flat 20 mm side of closed pink fingers sweeps perpendicular to push dir
    target_layer: int = 0
    may_tumble: bool = False        # True when pushing a stacked block off another block -> expect drop/scatter
    needs_resurvey: bool = True     # always re-survey with cam2 after pushing to verify settled XY (re-push if needed)
    reason: str = ""


@dataclass(frozen=True)
class ContactZCheck:
    """Result of checking guarded-descent contact TCP Z against a single flat block on the floor (gap b)."""

    is_stacked: bool
    contact_tcp_z_m: float
    expected_tcp_z_m: float
    excess_m: float
    reason: str


@dataclass(frozen=True)
class EdgePinchPlan:
    """On-edge block detection and narrow pinch-grasp parameters (gap c)."""

    is_on_edge: bool
    obs_aspect: float
    pinch_width_mm: float
    pre_open_width_mm: float
    grasp_yaw_deg: float
    reason: str


@dataclass(frozen=True)
class PileAction:
    """Next recommended action for the clearing loop: pick, push, or none (bin empty)."""

    kind: Literal["pick", "push", "none"]
    candidate: ScoredCandidate | None = None
    push: PushAction | None = None
    grasp_width_mm: float | None = None
    grasp_yaw_deg: float | None = None
    est_grasp_start_tcp_z_m: float | None = None
    edge_pinch: EdgePinchPlan | None = None
    assessment: PileAssessment | None = None
    reason: str = ""


# ---------------------------------------------------------------------------
# Geometry & zone helpers
# ---------------------------------------------------------------------------

def bin_center_xy(bin_fp: BinFootprint) -> tuple[float, float]:
    return (0.5 * (bin_fp.x_min + bin_fp.x_max), 0.5 * (bin_fp.y_min + bin_fp.y_max))


def nearest_wall_distance_m(xy: tuple[float, float], bin_fp: BinFootprint) -> float:
    x, y = xy
    return min(x - bin_fp.x_min, bin_fp.x_max - x, y - bin_fp.y_min, bin_fp.y_max - y)


def gripper_wall_margins_m(
    bin_fp: BinFootprint,
    floor_z_m: float,
    opening_mm: float,
    cfg: PileStrategyConfig = PileStrategyConfig(),
) -> tuple[float, float]:
    """Exact (along_closing_x_m, across_y_m) wall clearance from forgis/tool.py TOOL_PARTS at bin floor.

    Matches forgis/fallback_pick.py gripper_wall_clearance_m(opening_mm, below_rim_m):
    accounts for tapered pink_finger.stl (0-68 mm), aluminium blocks (65-78 mm, 44 mm reach),
    inner knuckles (78 mm+, 19.6 mm across), and 2F-140 outer fingers (80 mm+, 64 mm reach).
    """
    below_rim = max(0.0, bin_fp.wall_top_z_m + 0.005 - floor_z_m)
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
) -> tuple[bool, float, float]:
    """Check if the vertical gripper at `(xy, yaw_deg)` clears all 4 bin walls per forgis/tool.py.

    Returns (ok, mx, my) using the exact rotation projection from fallback_pick.check_bin_wall_clearance.
    """
    along, across = gripper_wall_margins_m(bin_fp, floor_z_m, opening_mm, cfg)
    rad = math.radians(yaw_deg)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    mx = along * c + across * s
    my = along * s + across * c
    ok, _ = bin_fp.contains_with_margin(xy[0], xy[1], mx, my)
    return ok, round(mx, 4), round(my, 4)


def compute_wall_parallel_grasp_yaw(
    xy: tuple[float, float],
    bin_fp: BinFootprint,
    cfg: PileStrategyConfig = PileStrategyConfig(),
    floor_z_m: float | None = None,
) -> tuple[bool, float, str]:
    """Gap (a): check if closing fingers PARALLEL to the nearest wall avoids wall collision.

    Returns (feasible, yaw_deg, nearest_wall_name).
    Fingers close along tool X at yaw=0 deg (wide 99 mm open reach), while tool Y is only 30 mm:
      - near y_min / y_max wall -> yaw = 0.0 deg (thin 30 mm side faces wall; 99 mm axis runs parallel)
      - near x_min / x_max wall -> yaw = 90.0 deg (thin 30 mm side faces wall; 99 mm axis runs parallel)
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
    if floor_z_m is not None:
        feasible, _, _ = check_yaw_bin_clearance(xy, yaw_deg, bin_fp, floor_z_m, cfg.preopen_width_mm, cfg)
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
) -> float:
    """Choose the best gripper yaw (deg in [0, 180)) to grasp `det` cleanly.

    Evaluates closing across the block's shorter axis (`angle_deg + 90`) vs longer axis (`angle_deg`),
    scoring finger-tip clearance from bin walls and neighbouring blocks (preferring the short-axis
    grasp when clearance is comparable).
    """
    bx, by = xy
    short_yaw = float((det.angle_deg + 90.0) % 180.0)
    long_yaw = float(det.angle_deg % 180.0)
    finger_half_span = 0.048  # open pink tips (~48 mm each side of tool axis)
    neighbors = [pt for pt in other_xys if math.hypot(pt[0] - bx, pt[1] - by) > 0.012]

    best_yaw = short_yaw
    best_score = -1e9
    for idx, yaw in enumerate((short_yaw, long_yaw)):
        rad = math.radians(yaw)
        fx, fy = math.cos(rad) * finger_half_span, math.sin(rad) * finger_half_span
        tip1 = (bx + fx, by + fy)
        tip2 = (bx - fx, by - fy)
        wall_clear = min(nearest_wall_distance_m(tip1, bin_fp), nearest_wall_distance_m(tip2, bin_fp))
        nbr_clear = min(
            (min(math.hypot(tip1[0] - nx, tip1[1] - ny), math.hypot(tip2[0] - nx, tip2[1] - ny)) for nx, ny in neighbors),
            default=0.10,
        )
        # Prefer short-axis grasp (+0.008 m bonus) unless long-axis has notably better wall/neighbour clearance
        bonus = 0.008 if idx == 0 else 0.0
        score = min(wall_clear, 0.05) + min(nbr_clear, 0.06) + bonus
        if score > best_score:
            best_score = score
            best_yaw = yaw
    return round(best_yaw, 1)


def check_contact_z_stacked(
    contact_tcp_z_m: float,
    floor_z_m: float,
    color: str,
    cfg: PileStrategyConfig = PileStrategyConfig(),
) -> ContactZCheck:
    """Gap (b): detect a stacked/tilted block from guarded-descent fz contact TCP Z.

    Compares actual contact TCP Z against expected single flat block on bin floor
    (floor_z_m + block flat thickness + FINGERTIP_BELOW_TCP_M).
    """
    geom = geometry_for_color(color, cfg.color_geometry)
    expected_tcp_z = floor_z_m + geom.width_m + _tool.FINGERTIP_BELOW_TCP_M
    excess = contact_tcp_z_m - expected_tcp_z
    thresh = max(cfg.stacked_contact_excess_m, 0.5 * geom.width_m)
    is_stacked = excess > thresh
    reason = (
        f"contact TCP z={contact_tcp_z_m:.4f}m is +{excess*1000:.1f}mm above single {color} block "
        f"(expected {expected_tcp_z:.4f}m) -> stacked/tilted, abort flat grasp"
        if is_stacked
        else f"contact TCP z={contact_tcp_z_m:.4f}m matches single floor {color} block (delta={excess*1000:+.1f}mm)"
    )
    return ContactZCheck(
        is_stacked=is_stacked,
        contact_tcp_z_m=round(contact_tcp_z_m, 4),
        expected_tcp_z_m=round(expected_tcp_z, 4),
        excess_m=round(excess, 4),
        reason=reason,
    )


def detect_on_edge_and_plan_pinch(
    det: BlockDetection,
    cfg: PileStrategyConfig = PileStrategyConfig(),
) -> EdgePinchPlan:
    """Gap (c): detect a block standing on its thin edge from bbox aspect and plan a narrow pinch grasp."""
    if det.bbox and len(det.bbox) >= 4 and det.bbox[2] > 0 and det.bbox[3] > 0:
        w, h = float(det.bbox[2]), float(det.bbox[3])
        obs_aspect = max(w, h) / max(min(w, h), 1e-6)
    else:
        obs_aspect = 1.0
    is_on_edge = obs_aspect >= cfg.on_edge_aspect_threshold
    pinch_mm = grasp_width_mm_for_color(det.color, cfg.color_geometry)
    pre_open_mm = round(min(45.0, pinch_mm + 24.0), 1)
    # Close fingers perpendicular to the block's long axis
    grasp_yaw = float((det.angle_deg + 90.0) % 180.0)
    reason = (
        f"on-edge {det.color} block (aspect={obs_aspect:.1f} >= {cfg.on_edge_aspect_threshold:.1f}): "
        f"narrow pinch {pre_open_mm:.0f}->{pinch_mm:.1f}mm at yaw={grasp_yaw:.0f} deg"
        if is_on_edge
        else f"flat {det.color} block (aspect={obs_aspect:.1f})"
    )
    return EdgePinchPlan(
        is_on_edge=is_on_edge,
        obs_aspect=round(obs_aspect, 2),
        pinch_width_mm=pinch_mm,
        pre_open_width_mm=pre_open_mm,
        grasp_yaw_deg=round(grasp_yaw, 1),
        reason=reason,
    )


def classify_zone(
    xy: tuple[float, float],
    bin_fp: BinFootprint,
    cfg: PileStrategyConfig = PileStrategyConfig(),
) -> ZoneKind:
    """Classify a block's base-frame XY as pickable, wall_pushable, wall_corner_tight, or outside."""
    x, y = xy
    if not bin_fp.contains(x, y):
        return "outside"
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
    # A block lying flat has aspect ~1.0-1.3; on edge ~7-11. Penalize extreme clipped slivers (> 3x flat aspect).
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
) -> PileAssessment:
    """Assess whether the bin is in crowded/stacked pile mode and score every block top-down.

    Args:
        detections: Detected blocks from settled cam2 survey.
        xy_by_index: Base-frame (x, y) m for each detection (same length/order as detections).
        bin_fp: Measured source bin footprint from config/floor.json.
        cfg: Strategy parameters.
        floor_px_per_m2: Optional calibrated pixels-per-m^2 on the bin floor at survey height.
            If omitted, estimated robustly from the lower-quartile colour-normalized area in frame.
    """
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

    # 1. Estimate floor-level px/m^2 normalized by each colour's CAD flat area
    geoms = [geometry_for_color(d.color, cfg.color_geometry) for d in detections]
    if floor_px_per_m2 is None:
        raw_densities = [
            d.area_px / max(g.flat_area_m2, 1e-9)
            for d, g in zip(detections, geoms)
            if d.area_px > 0
        ]
        # Median is robust against both occluded fragments (low) and stacked top blocks (high)
        px_per_m2 = float(np.median(raw_densities)) if raw_densities else 1.0
    else:
        px_per_m2 = max(float(floor_px_per_m2), 1.0)

    # 2. Pairwise pixel neighbour distances for overlap detection
    n = len(detections)
    min_nbrs: list[float] = []
    for i, d in enumerate(detections):
        others = [math.hypot(d.u - o.u, d.v - o.v) for j, o in enumerate(detections) if j != i]
        min_nbrs.append(min(others) if others else 9999.0)

    overlapping = sum(1 for dist in min_nbrs if dist < cfg.overlap_neighbor_px)
    overlap_ratio = overlapping / n

    # 3. Bin floor area coverage estimate
    bin_area_m2 = max((bin_fp.x_max - bin_fp.x_min) * (bin_fp.y_max - bin_fp.y_min), 1e-6)
    total_block_area_m2 = sum(g.flat_area_m2 for g in geoms)
    coverage_ratio = total_block_area_m2 / bin_area_m2

    # 4. Pile centroid (weighted toward crowded blocks inside the bin, blended with bin centre)
    in_bin_pts = [xy for xy in xy_by_index if bin_fp.contains(xy[0], xy[1])]
    if in_bin_pts:
        mean_x = float(np.mean([p[0] for p in in_bin_pts]))
        mean_y = float(np.mean([p[1] for p in in_bin_pts]))
        pile_center = (0.5 * (mean_x + cx_bin), 0.5 * (mean_y + cy_bin))
    else:
        pile_center = (cx_bin, cy_bin)

    # 5. Pile-mode trigger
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

    # 6. Precompute per-block area_ratio and pairwise bbox occlusion (if B overlaps A and B has higher area_ratio, A is underneath)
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
                # At ~40-55 cm cam2 height, even a single 5.1 mm layer adds ~2% apparent area:
                # if j overlaps i and j has higher area_ratio (+1.2% margin), or i is clipped (< 0.985) and j >= i, j is on top of i.
                if area_ratios[j] > area_ratios[i] + 0.012 or (area_ratios[i] < 0.985 and area_ratios[j] >= area_ratios[i]):
                    occluded_flags[i] = True

    # 7. Score each block for top-of-pile priority
    half_diag = 0.5 * math.hypot(bin_fp.x_max - bin_fp.x_min, bin_fp.y_max - bin_fp.y_min)
    scored: list[ScoredCandidate] = []
    for i, (d, xy, geom, min_nbr) in enumerate(zip(detections, xy_by_index, geoms, min_nbrs)):
        zone = classify_zone(xy, bin_fp, cfg)
        area_ratio = area_ratios[i]
        visible_fraction = max(0.0, min(1.0, area_ratio))
        is_occluded = occluded_flags[i]

        # Perspective cue: at ~40-55 cm survey height, off-axis floor blocks near walls can show ~1.04-1.06
        # area_ratio from their visible 5.1 mm side face. Keep est_layer=0 below 1.08 so wall pushes never
        # raise tip_z above a 5.1 mm floor block (while pairwise occlusion & area_ratio sorting still rank 1-layer stacks).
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
# Wall-to-centre push planner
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
) -> PushAction:
    """Compute a safe closed-gripper push from near the bin wall/corner toward the bin centre.

    Evaluates a fan of inward angles (0, +-20, +-40, +-60 deg) to avoid bulldozing other blocks
    along the push corridor (which causes friction/jamming), and shortens the push if needed to
    stop before any obstacle in its lane.
    """
    cx, cy = bin_center_xy(bin_fp)
    bx, by = candidate.xy_m

    # Base direction from block toward bin centre (naturally bisects corners too)
    dx, dy = cx - bx, cy - by
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        dx, dy, norm = 1.0, 0.0, 1.0
    base_ux, base_uy = dx / norm, dy / norm
    m = cfg.closed_wall_margin_m
    needed_inward = max(cfg.push_distance_m, cfg.open_wall_margin_m - candidate.nearest_wall_dist_m + 0.025)
    base_dist = min(needed_inward, max(0.035, norm))

    # Filter out the target block itself from obstacle list
    obstacles = [pt for pt in other_xys if math.hypot(pt[0] - bx, pt[1] - by) > 0.012]

    best_choice: tuple | None = None
    geom_target = geometry_for_color(candidate.detection.color, cfg.color_geometry)
    # Clear the block's half-length + half pusher blade (~5 mm) so the gripper descends onto open floor, NOT on top of the block!
    back_offset = max(0.038, 0.5 * geom_target.length_m + 0.008)
    min_start_clear_m = 0.5 * geom_target.height_m + 0.008  # ~31 mm for RS PRO, ~28 mm for beige
    for deg in (0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0, -70.0, 70.0, -80.0, 80.0):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        ux = base_ux * c - base_uy * s
        uy = base_ux * s + base_uy * c

        # Start behind the block's wall-side edge, clamped inside closed-gripper wall margin
        sx = min(max(bx - ux * back_offset, bin_fp.x_min + m), bin_fp.x_max - m)
        sy = min(max(by - uy * back_offset, bin_fp.y_min + m), bin_fp.y_max - m)
        start_dist_from_block = math.hypot(sx - bx, sy - by)
        start_clears_block = start_dist_from_block >= min_start_clear_m

        # Tentative end point along this direction
        ex = min(max(sx + ux * base_dist, bin_fp.x_min + m), bin_fp.x_max - m)
        ey = min(max(sy + uy * base_dist, bin_fp.y_min + m), bin_fp.y_max - m)
        # For wall blocks, reject directions that don't move inward; for interior (trapped) relocates, stay in safe zone
        end_wall_clear = nearest_wall_distance_m((ex, ey), bin_fp)
        if candidate.zone != "pickable":
            if end_wall_clear <= candidate.nearest_wall_dist_m + 0.005:
                continue
        else:
            if end_wall_clear < cfg.open_wall_margin_m:
                continue

        # Check corridor obstacles ahead along [target -> end] (t > 0.05 ignores neighbours we are steering away from)
        blocking_ts: list[float] = []
        for ox, oy in obstacles:
            dist, t = _point_segment_distance_and_t(ox, oy, bx, by, ex, ey)
            if dist < cfg.push_corridor_half_width_m and t > 0.05:
                blocking_ts.append(t)

        # If blocked far along the lane, try shortening the push to stop safely before the first obstacle
        seg_len = math.hypot(ex - sx, ey - sy)
        if blocking_ts and seg_len > 1e-6:
            first_t = min(blocking_ts)
            # Stop ~corridor_half_width before the obstacle
            safe_dist = max(0.025, first_t * seg_len - cfg.push_corridor_half_width_m)
            if safe_dist < seg_len:
                ex_short = min(max(sx + ux * safe_dist, bin_fp.x_min + m), bin_fp.x_max - m)
                ey_short = min(max(sy + uy * safe_dist, bin_fp.y_min + m), bin_fp.y_max - m)
                if nearest_wall_distance_m((ex_short, ey_short), bin_fp) > candidate.nearest_wall_dist_m + 0.005:
                    ex, ey = ex_short, ey_short
                    blocking_ts = [
                        t
                        for ox, oy in obstacles
                        for dist, t in (_point_segment_distance_and_t(ox, oy, bx, by, ex, ey),)
                        if dist < cfg.push_corridor_half_width_m and t > 0.05
                    ]

        n_obs = len(blocking_ts)
        actual_dist = math.hypot(ex - sx, ey - sy)
        end_wall_clear = nearest_wall_distance_m((ex, ey), bin_fp)
        reaches_pickable = end_wall_clear >= cfg.open_wall_margin_m
        # Prefer: start lands on empty floor (not on top of block!) -> 0 corridor obstacles -> reaches pickable zone -> smallest steering angle -> most inward gain
        score = (0 if start_clears_block else 1, n_obs, 0 if reaches_pickable else 1, abs(deg), -end_wall_clear, -actual_dist)
        if best_choice is None or score < best_choice[0]:
            best_choice = (score, sx, sy, ex, ey, ux, uy, actual_dist, n_obs, deg)

    assert best_choice is not None
    _, sx, sy, ex, ey, ux, uy, actual_dist, n_obs, steer_deg = best_choice

    # Heights: raise tips for stacked wall blocks so we push the TOP block (not the one underneath),
    # then convert tip target -> TCP z by adding FINGERTIP_BELOW_TCP_M (0.032 m).
    base_tip_z = floor_z_m + max(cfg.push_tip_height_above_floor_m, cfg.min_floor_clearance_m)
    tip_z = min(
        base_tip_z + candidate.est_layer * cfg.push_layer_height_m,
        bin_fp.wall_top_z_m - 0.010,
    )
    push_tcp_z = tip_z + _tool.FINGERTIP_BELOW_TCP_M
    hover_tcp_z = bin_fp.wall_top_z_m + cfg.push_hover_above_rim_m + _tool.FINGERTIP_BELOW_TCP_M
    transit_tcp_z = bin_fp.wall_top_z_m + _tool.TRANSIT_TIPS_ABOVE_WALL_M + _tool.FINGERTIP_BELOW_TCP_M

    # Orient closed pink fingers so their flat 20 mm face is perpendicular to the push direction (blade sweep)
    push_yaw_deg = round((math.degrees(math.atan2(uy, ux)) + 90.0) % 180.0, 1)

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
) -> PushAction | None:
    """Plan a flat-face boundary sweep to corral scattered blocks into an organised graspable cluster.

    Sweeps with the flat 20 mm side of the closed pink fingers perpendicular to the sweep axis,
    stopping at `open_wall_margin_m` from the target boundary so swept blocks stay cleanly graspable.
    """
    in_bin = [c for c in candidates if c.zone != "outside"]
    if not in_bin:
        return None
    cx, cy = bin_center_xy(bin_fp)
    m_stop = cfg.open_wall_margin_m
    m_start = cfg.closed_wall_margin_m + 0.010

    if target_wall == "y_min":
        sx, sy = cx, bin_fp.y_max - m_start
        ex, ey = cx, bin_fp.y_min + m_stop
    elif target_wall == "y_max":
        sx, sy = cx, bin_fp.y_min + m_start
        ex, ey = cx, bin_fp.y_max - m_stop
    elif target_wall == "x_min":
        sx, sy = bin_fp.x_max - m_start, cy
        ex, ey = bin_fp.x_min + m_stop, cy
    else:
        sx, sy = bin_fp.x_min + m_start, cy
        ex, ey = bin_fp.x_max - m_stop, cy

    dx, dy = ex - sx, ey - sy
    dist = math.hypot(dx, dy)
    if dist < 0.02:
        return None
    ux, uy = dx / dist, dy / dist
    push_yaw_deg = round((math.degrees(math.atan2(uy, ux)) + 90.0) % 180.0, 1)

    tip_z = floor_z_m + max(cfg.push_tip_height_above_floor_m, cfg.min_floor_clearance_m)
    push_tcp_z = tip_z + _tool.FINGERTIP_BELOW_TCP_M
    hover_tcp_z = bin_fp.wall_top_z_m + cfg.push_hover_above_rim_m + _tool.FINGERTIP_BELOW_TCP_M
    transit_tcp_z = bin_fp.wall_top_z_m + _tool.TRANSIT_TIPS_ABOVE_WALL_M + _tool.FINGERTIP_BELOW_TCP_M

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
        reason=f"boundary sweep {dist*100:.1f} cm toward {target_wall} (yaw={push_yaw_deg:.0f} deg, stops inside safe grasp zone)",
    )


def estimate_grasp_start_tcp_z_m(
    candidate: ScoredCandidate,
    floor_z_m: float,
    *,
    layer_height_m: float = 0.015,
    approach_margin_m: float = 0.025,
) -> float:
    """Safe TCP z to begin guarded descent above a block (higher for stacked layers)."""
    est_top_z = floor_z_m + (candidate.est_layer + 1) * layer_height_m
    return round(est_top_z + approach_margin_m + _tool.FINGERTIP_BELOW_TCP_M, 4)


# ---------------------------------------------------------------------------
# Main action selector (top-down + middle-first + wall push)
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
) -> PileAction:
    """Choose the next action: pick top/middle pickable block, or push a side block inward.

    No colour priority is applied unless `needed_colors` is explicitly provided.
    """
    assessment = assess_pile(detections, xy_by_index, bin_fp, cfg=cfg, floor_px_per_m2=floor_px_per_m2)
    in_bin = [c for c in assessment.candidates if c.zone != "outside"]
    if not in_bin:
        return PileAction(kind="none", assessment=assessment, reason="no blocks inside source bin")

    color_set = set(needed_colors) if needed_colors else None
    pickable = [c for c in in_bin if c.zone == "pickable"]
    wall_blocked = [c for c in in_bin if c.zone in ("wall_pushable", "wall_corner_tight")]

    # Optional colour filter if caller requested specific colours (falls back to all if none match)
    if color_set is not None:
        pickable_needed = [c for c in pickable if c.detection.color in color_set]
        if pickable_needed:
            pickable = pickable_needed
        wall_needed = [c for c in wall_blocked if c.detection.color in color_set]
        if wall_needed:
            wall_blocked = wall_needed

    all_in_bin_xys = [c.xy_m for c in in_bin]

    def _failed_pick_count(xy: tuple[float, float]) -> int:
        return sum(1 for fx, fy in failed_pick_xys if math.hypot(fx - xy[0], fy - xy[1]) < 0.025)

    def _recent_push_count(xy: tuple[float, float]) -> int:
        return sum(1 for px, py in recent_push_xys if math.hypot(px - xy[0], py - xy[1]) < 0.025)

    # Separate clean pickable blocks from partially-trapped blocks that already failed a grasp attempt,
    # and strictly separate UNOCCLUDED from OCCLUDED so we NEVER grab underneath a top block
    # (even if the top block sits just outside the 99 mm green zone in wall_pushable!).
    clean_pickable = [c for c in pickable if _failed_pick_count(c.xy_m) == 0]
    unoccluded_pickable = [c for c in clean_pickable if not c.occluded]
    occluded_pickable = [c for c in clean_pickable if c.occluded]
    trapped_pickable = [c for c in pickable if _failed_pick_count(c.xy_m) > 0]

    def _make_pick_action(chosen: ScoredCandidate, note_prefix: str) -> PileAction:
        edge_plan = detect_on_edge_and_plan_pinch(chosen.detection, cfg)
        best_yaw = (
            edge_plan.grasp_yaw_deg
            if edge_plan.is_on_edge
            else compute_optimal_grasp_yaw(chosen.detection, chosen.xy_m, bin_fp, all_in_bin_xys, cfg)
        )
        return PileAction(
            kind="pick",
            candidate=chosen,
            grasp_width_mm=edge_plan.pinch_width_mm if edge_plan.is_on_edge else chosen.grasp_width_mm,
            grasp_yaw_deg=best_yaw,
            est_grasp_start_tcp_z_m=estimate_grasp_start_tcp_z_m(chosen, floor_z_m),
            edge_pinch=edge_plan if edge_plan.is_on_edge else None,
            assessment=assessment,
            reason=(
                f"{note_prefix} [{edge_plan.reason}]: {chosen.detection.color} at ({chosen.xy_m[0]:.3f}, {chosen.xy_m[1]:.3f})"
                if edge_plan.is_on_edge
                else f"{note_prefix} (yaw={best_yaw:.0f} deg): {chosen.detection.color} at ({chosen.xy_m[0]:.3f}, {chosen.xy_m[1]:.3f})"
            ),
        )

    # 1) Priority 1: UNOCCLUDED pickable blocks (highest layer & highest apparent area_ratio first!)
    if unoccluded_pickable:
        if assessment.is_pile_mode:
            unoccluded_pickable.sort(
                key=lambda c: (
                    -c.est_layer,
                    -round(c.area_ratio, 3),
                    -c.top_score,
                    c.dist_to_bin_center_m,
                )
            )
            mode_note = (
                f"pile-mode top/unoccluded pick (layer={unoccluded_pickable[0].est_layer}, "
                f"vis={unoccluded_pickable[0].visible_fraction:.0%}, ar={unoccluded_pickable[0].area_ratio:.3f})"
            )
        else:
            unoccluded_pickable.sort(
                key=lambda c: (
                    -c.est_layer,
                    -round(c.area_ratio, 3),
                    -c.top_score,
                    -c.min_neighbor_px,
                    c.dist_to_bin_center_m,
                )
            )
            mode_note = f"sparse unoccluded pick (vis={unoccluded_pickable[0].visible_fraction:.0%}, ar={unoccluded_pickable[0].area_ratio:.3f})"
        return _make_pick_action(unoccluded_pickable[0], mode_note)

    # 2) Priority 2 (Gap a): UNOCCLUDED wall-parallel graspable blocks — grab top blocks near the wall
    # BEFORE ever touching an occluded middle block underneath them!
    if cfg.enable_wall_parallel_grasp:
        wp_candidates: list[tuple[ScoredCandidate, float, str]] = []
        for c in wall_blocked:
            if c.occluded:
                continue
            ok_wp, wp_yaw, wall_name = compute_wall_parallel_grasp_yaw(c.xy_m, bin_fp, cfg, floor_z_m=floor_z_m)
            if ok_wp:
                wp_candidates.append((c, wp_yaw, wall_name))
        if wp_candidates:
            wp_candidates.sort(
                key=lambda item: (
                    -item[0].est_layer,
                    -round(item[0].area_ratio, 3),
                    -item[0].top_score,
                    -item[0].nearest_wall_dist_m,
                )
            )
            chosen, wp_yaw, wall_name = wp_candidates[0]
            edge_plan = detect_on_edge_and_plan_pinch(chosen.detection, cfg)
            return PileAction(
                kind="pick",
                candidate=chosen,
                grasp_width_mm=chosen.grasp_width_mm,
                grasp_yaw_deg=wp_yaw,
                est_grasp_start_tcp_z_m=estimate_grasp_start_tcp_z_m(chosen, floor_z_m),
                edge_pinch=edge_plan if edge_plan.is_on_edge else None,
                assessment=assessment,
                reason=(
                    f"wall-parallel grasp (yaw={wp_yaw:.0f} deg parallel to {wall_name}, no push needed): "
                    f"{chosen.detection.color} at ({chosen.xy_m[0]:.3f}, {chosen.xy_m[1]:.3f})"
                ),
            )

    # 3) Priority 3: UNOCCLUDED wall-blocked blocks that cannot be wall-parallel grasped (push them inward first
    # so any top block resting over an occluded middle block is cleared off the top before picking underneath)
    fresh_unoccluded_wall = [
        c for c in wall_blocked
        if not c.occluded and _recent_push_count(c.xy_m) < cfg.max_pushes_same_spot
    ]
    if fresh_unoccluded_wall:
        planned_top_wall = [
            (c, plan_wall_push(c, bin_fp, floor_z_m, cfg=cfg, other_xys=all_in_bin_xys))
            for c in fresh_unoccluded_wall
        ]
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
            assessment=assessment,
            reason=push.reason,
        )

    # 4) Priority 4: Relocate partially-trapped pickable blocks that already failed a grasp
    if trapped_pickable:
        trapped_pickable.sort(key=lambda c: (1 if c.occluded else 0, -round(c.visible_fraction, 2), -round(c.area_ratio, 3)))
        chosen = trapped_pickable[0]
        push = plan_wall_push(chosen, bin_fp, floor_z_m, cfg=cfg, other_xys=all_in_bin_xys)
        return PileAction(
            kind="push",
            candidate=chosen,
            push=push,
            assessment=assessment,
            reason=f"relocate partially-trapped {chosen.detection.color} block (avoid repeat grasp): {push.reason}",
        )

    # 5) Priority 5: Fallback to occluded pickable blocks ONLY when zero unoccluded blocks remain anywhere in bin
    if occluded_pickable:
        occluded_pickable.sort(
            key=lambda c: (
                -round(c.visible_fraction, 2),
                -round(c.area_ratio, 3),
                -c.top_score,
                c.dist_to_bin_center_m,
            )
        )
        chosen = occluded_pickable[0]
        mode_note = f"fallback most-visible pick (vis={chosen.visible_fraction:.0%}, ar={chosen.area_ratio:.3f})"
        return _make_pick_action(chosen, mode_note)

    # 6) Priority 6: Fallback to remaining wall-blocked pushes (occluded or previously pushed corner blocks)
    planned_pushes = [
        (c, plan_wall_push(c, bin_fp, floor_z_m, cfg=cfg, other_xys=all_in_bin_xys))
        for c in wall_blocked
    ]
    planned_pushes.sort(
        key=lambda item: (
            1 if _recent_push_count(item[0].xy_m) >= cfg.max_pushes_same_spot else 0,
            1 if item[0].occluded else 0,
            -round(item[0].visible_fraction, 2),
            -round(item[0].area_ratio, 3),
            -item[0].est_layer,
            item[1].corridor_obstacles,
            0 if item[0].zone == "wall_pushable" else 1,
            abs(item[1].steered_angle_deg),
            -item[0].top_score,
            -item[0].nearest_wall_dist_m,
        )
    )
    chosen, push = planned_pushes[0]
    return PileAction(
        kind="push",
        candidate=chosen,
        push=push,
        assessment=assessment,
        reason=push.reason,
    )


# ---------------------------------------------------------------------------
# Dry-run-first push executor (for offline verification / future integration)
# ---------------------------------------------------------------------------

def execute_push_plan(
    push: PushAction,
    *,
    runner: Any | None = None,
    dry_run: bool = True,
) -> list[str]:
    """Generate (and optionally execute) the motion sequence for a closed-gripper wall push.

    Defaults to dry_run=True so calling this never moves the physical robot unless explicitly enabled.
    """
    sx, sy = push.start_xy_m
    ex, ey = push.end_xy_m
    steps = [
        "gripper_close(width_mm=0.0)",
        f"move_l(x={sx:.4f}, y={sy:.4f}, z={push.hover_tcp_z_m:.4f}, speed=0.06)",
        f"guarded_descend(x={sx:.4f}, y={sy:.4f}, z={push.push_tcp_z_m:.4f}, speed=0.015, fz_limit={push.force_limit_n:.1f}N)",
        f"guarded_push(x={ex:.4f}, y={ey:.4f}, z={push.push_tcp_z_m:.4f}, speed={push.speed_m_s:.3f}, f_limit={push.force_limit_n:.1f}N)",
        f"lift_straight_up(z={push.transit_tcp_z_m:.4f}, speed=0.05)",
        "resurvey_cam2()  # verify where block settled (re-push if still in wall zone)",
    ]
    if dry_run or runner is None:
        return [f"dry-run: {s}" for s in steps]
    raise NotImplementedError(
        "Live push execution is intentionally gated until offline/sim validation passes and safety review is complete."
    )


__all__ = [
    "BlockGeometry",
    "ContactZCheck",
    "DEFAULT_BLOCK_COUNTS",
    "DEFAULT_COLOR_GEOMETRY",
    "DEFAULT_TOTAL_BLOCKS",
    "EdgePinchPlan",
    "PileAction",
    "PileAssessment",
    "PileStrategyConfig",
    "PushAction",
    "RS_PRO_878_7496",
    "ScoredCandidate",
    "WIELAND_WTN_4",
    "assess_pile",
    "bin_center_xy",
    "check_contact_z_stacked",
    "check_yaw_bin_clearance",
    "classify_zone",
    "compute_optimal_grasp_yaw",
    "compute_wall_parallel_grasp_yaw",
    "detect_on_edge_and_plan_pinch",
    "estimate_grasp_start_tcp_z_m",
    "execute_push_plan",
    "geometry_for_color",
    "grasp_width_mm_for_color",
    "gripper_wall_margins_m",
    "nearest_wall_distance_m",
    "plan_boundary_sweep",
    "plan_next_action",
    "plan_wall_push",
]
