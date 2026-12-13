"""The tool on UR12e_2's flange: the cell's TCP, and where our (pink) fingertips really are. No dependencies.

ONE SOURCE OF TRUTH: every height that targets the fingertips (the fk fence's floor clearance, grasp depth, rim and
wall clearance, transit, release, touch-off) takes the fingertip length from here. All lengths in metres, along tool z
(out of the flange face, tool0) unless said otherwise.

The cell's TCP, TCP_FROM_TOOL0_M = 0.240 (the organisers' tool.yaml, sim/assets/tool.yaml: "the fingertips' ends,
closed"), is the STOCK Robotiq 2F-140's (232 mm + its 11 mm coupling, rounded), NOT our fingers. It stays as it is:
cam2's calibration (config/calibration/cam2.json tcp_T_camera), every recording, state()["tcp_pose"] and every
move_l target are in it. Do not change the cell's TCP; convert with FINGERTIP_BELOW_TCP_M instead.

Our fingers (seen 2026-12-12): on each 2F-140 inner finger, where its stock pad was, a ~10 mm thick aluminium block,
and under the block a soft PINK tapered finger ~68 mm long. Closed, the two pink tips meet (gripper_state width
~0.0148 m) while the aluminium blocks stay a few cm apart. Opening the gripper moves each finger out by half the tip
gap and UP: the inner finger follows the 2F-140's arc (CAD: its end rises ~8 mm by finger_joint 0.3, ~23 mm fully
open), so CLOSED is the lowest the tips ever reach.

FINGERTIP_FROM_TOOL0_M = 0.272: the closed pink tips' ends from the flange face, i.e. 0.032 m BELOW the TCP.
Evidence, 2026-12-12 (table plane from scripts/board_plane.py, config/floor.json):
  - closed tips touching the table: TCP z +11.7 mm where the table plane is -19.1 mm  -> 0.240 + 0.0308 = 0.271;
  - a ruler hover, tips 17 cm above the table, flange z 424.7 mm                       -> ~0.274;
  - ruler photos along the gripper body                                                 -> 0.272-0.280.
Uncertainty about +-3 mm, and the soft tips compress ~1-2 mm when pressed: keep >= 10 mm of margin wherever a tip
must not touch. A better number: touch the (camera-measured) table with the closed tips, `scripts/touch_off.py tips`
answers with the length those touches imply (a LOWER bound: the tips squash; nothing saved).
TO CHANGE THE LENGTH (the same three steps everywhere: here, touch_off.py tips, CLAUDE.md): (1) FINGERTIP_FROM_TOOL0_M
below AND sim/cell.yaml's gripper.pink_fingers.fingertip_from_tool0_m (tests/test_fingertips.py fails while they
differ), (2) rerun sim/assets/make_urdf.py, (3) run both test suites (venv/bin/python -m unittest; sim/.venv/bin/python
-m pytest sim/tests). The tests derive their numbers from here, so none of them needs editing.

The finger SHAPE (closed gripper, per finger, distances from the tool axis along the closing direction = tool x)
is from photos (ruler_imgs*, 2026-12-12) and the 2F-140 CAD (sim/assets): good to a few mm, the depths across (tool
y) are GUESSES until someone takes calipers to them. It matters for tilted tools (forgis/fk.py), near bin walls
(fallback_pick) and for wall touches (touch_off.py rim). Where photos and CAD disagree, each number below is on the
side that is safe for its use: an UPPER bound where a part must stay clear of something (fence, picker), a LOWER
bound where a touch's contact point is inferred (touch_off.py rim).

PHOTOS vs THE TWIN (open, 2026-12-12): in the frontal photo (ruler_imgs/..835046983.jpg, gripper closed) the 2F-140's
lower pivots sit only ~3-13 mm above the aluminium blocks, ~81-89 mm above the pink tips, while the twin (sim/, whose
gripper.coupling_m was FITTED to put the stock pads at the 0.240 TCP, not measured) has them 104-110 mm above. cam2
agrees with the photo: sim/validate_cam2.py fits both real cam2 images best with the twin's 2F-140 15-20 mm further
from the flange (coupling 0.022-0.027 instead of 0.0071: test fixture IoU 0.775 -> 0.801, edges 5.0 -> 3.0 px;
cam2_now 0.809 -> 0.829, edges 34 -> 13 px). So the real 2F-140 most likely sits ~15-20 mm lower than the twin's
(an adapter plate?) with the pink tips at 0.272 as touched. Heights above the tips are what the photo measures
directly, so those below take the photo where it is lower (the safe side for walls). A ruler in the finger plane,
gripper closed: flange face -> 2F-140 base face -> lower pivots -> block top -> tips, settles it.
"""

from __future__ import annotations

import json
from pathlib import Path

# ----- along tool z -------------------------------------------------------------------------------------------------
TCP_FROM_TOOL0_M = 0.240            # the cell's TCP (stock 2F-140 closed tips): what tcp_pose and move_l use
FINGERTIP_FROM_TOOL0_M = 0.272      # our closed pink tips' ends (see the module docstring for the evidence)
FINGERTIP_BELOW_TCP_M = round(FINGERTIP_FROM_TOOL0_M - TCP_FROM_TOOL0_M, 6)   # 0.032: tips = TCP + this along tool z
FINGERTIP_UNCERTAINTY_M = 0.003     # +- on FINGERTIP_FROM_TOOL0_M (plus ~1-2 mm squash when pressed)
FINGERTIP_MAX_RISE_M = 0.023        # how much higher the tips sit fully open than closed (2F-140 CAD; not credited)

PINK_FINGER_LENGTH_M = 0.068        # pink part, block's underside to the tip (ruler photos 64-70 mm)
FINGER_BLOCK_THICKNESS_M = 0.010    # aluminium block, along tool z
FINGER_BLOCK_BOTTOM_FROM_TOOL0_M = round(FINGERTIP_FROM_TOOL0_M - PINK_FINGER_LENGTH_M, 6)    # 0.204
FINGER_BLOCK_TOP_FROM_TOOL0_M = round(FINGER_BLOCK_BOTTOM_FROM_TOOL0_M - FINGER_BLOCK_THICKNESS_M, 6)  # 0.194

# ----- across the tool axis, gripper closed, per finger (mirrored for the other one) ---------------------------------
PINK_TIP_OUTER_M = 0.005            # a pink tip's outer face from the axis at its end (each tip ~4-5 mm thick)
PINK_TOP_OUTER_M = 0.022            # the pink finger's outer face at its top (it tapers ~linearly to the tip)
FINGER_BLOCK_INNER_M = 0.007        # aluminium block's inner end from the axis (photos)
# The block's outer face from the axis: 36-40 mm in three photos (as a ratio to the pink finger's 22 mm top and 68 mm
# length). The 2F-140 CAD's 44.4 mm is its inner finger's knuckle, ~30 mm higher up in the twin, not the block. MEASURE:
# across both blocks' outer faces with the gripper closed, halved; then set both numbers from it.
FINGER_BLOCK_OUTER_M = 0.044        # UPPER bound, for clearance (fence, picker): the blocks stick out no further
FINGER_BLOCK_OUTER_MIN_M = 0.035    # LOWER bound, for touches (touch_off.py rim: a block's face against a wall puts
                                    # the tool axis at least this far from it; assuming more puts the wall too far OUT)
PINK_DEPTH_M = 0.020                # pink finger's size across the closing direction (tool y). GUESS: calipers
FINGER_BLOCK_DEPTH_M = 0.027        # block's size across (tool y). GUESS: the stock pad's width it replaced
OPEN_TIP_GAP_M = 0.140              # tip gap fully open (gripper reading 0.1384: PLAN.md 14.8 mm + 0.88 x actual)

# Conservative envelopes for the fence (forgis/fk.py), any opening. The fingers close along tool0's x (sim/assets'
# 2F-140, whose cam2 render matches the real wrist camera's view: sim/validate_cam2.py).
FINGERTIP_OPEN_REACH_M = 0.085      # open tips' outer faces: OPEN_TIP_GAP_M / 2 + PINK_TIP_OUTER_M = 0.075, + 10 mm
                                    # (the stock pads' old value, kept); the fence takes it in ANY direction round
                                    # the axis
FINGERS_OPEN_ALONG_M = round(OPEN_TIP_GAP_M / 2 + FINGER_BLOCK_OUTER_M, 6)   # 0.114: the blocks' (and the 2F-140
                                    # inner and outer fingers') outer faces fully open, along tool x
FINGERS_HALF_WIDTH_M = 0.020        # across (tool y): the 2F-140 inner knuckles +-19.6 mm, the blocks +-13.5 (guess)

# ----- transit heights: how high the TIPS stay above things while the arm moves sideways ----------------------------
TRANSIT_TIPS_ABOVE_TABLE_M = 0.25   # above the table (was "TCP 0.25 above the table" when TCP = tips)
TRANSIT_TIPS_ABOVE_WALL_M = 0.12    # above the source bin's rim (a held block hangs below the tips)
RIM_TIPS_CLEARANCE_M = 0.02         # tips at least this above the rim count as clear of the bin's walls

# Heights above the closed pink tips (photos measure these directly, whatever the tips' length from the flange), and
# reaches from the tool axis along tool x / across tool y. Reaches: the twin's (sim/assets' Robotiq meshes posed
# closed), upper bounds of the photo's, except the outer fingers' (measured 2026-12-13, below). Heights: the photo's
# (ruler_imgs/..835046983.jpg, scaled by the pink finger), LOWER than the twin's by ~20 mm (see the module
# docstring), so a part counts as under a rim no later than it is.
BLOCK_FACE_ABOVE_TIPS_M = (PINK_FINGER_LENGTH_M, round(PINK_FINGER_LENGTH_M + FINGER_BLOCK_THICKNESS_M, 6))
                                    # (0.068, 0.078): the aluminium blocks' outer faces, bottom and top: what touches
                                    # a wall in touch_off.py rim (the black 2F-140 inner finger sits on the block's top
                                    # and reaches no further out)
INNER_FINGER_HALF_WIDTH_M = 0.0077  # inner finger across (tool y): rigid, the least any part reaches sideways there
INNER_KNUCKLES_ABOVE_TIPS_M = 0.078  # the 2F-140's inner fingers / knuckles: from the blocks' top (photo: pivots 81-83
                                    # mm above the tips; twin 98)
OUTER_FINGERS_ABOVE_TIPS_M = 0.080  # the outer fingers' lowest point (photo: their pivots 87-89 mm above the tips, the
                                    # link ends ~80; twin 104; measured 2026-12-13 ~82-83 above the tip end: 80 kept,
                                    # the safe side) ...
OUTER_FINGERS_FROM_AXIS_M = 0.058   # ... and how far out they stick along tool x beyond half the tip gap: further
                                    # than the blocks. MEASURED 2026-12-13 (ruler photos, ~100 mm opening): the outer
                                    # link's rounded lower end sticks out ~53 mm on the ruler (~55 after parallax)
                                    # beyond the inner face of the pink tip on the same side, the same at any opening
                                    # over ~40 mm (tip and link end sit on the same rigid inner finger); 58 = 55 + 3 mm
                                    # photo uncertainty. Was the twin's 64 (sim/ keeps its meshes); photos of 12 Dec
                                    # said 54-60

# The tool's parts by height, for wall clearance: (lowest point above the closed fingertips, reach from the tool axis
# along the closing direction BEYOND half the tip gap, half-width across the closing direction, name). Closed
# gripper; each part rises with the tips when the gripper opens, so heights above the tips hold at any opening.
TOOL_PARTS = (
    (0.0, PINK_TIP_OUTER_M, PINK_DEPTH_M / 2, "pink fingertips"),      # tapers out to PINK_TOP_OUTER_M at the top
    (PINK_FINGER_LENGTH_M - FINGERTIP_UNCERTAINTY_M, FINGER_BLOCK_OUTER_M, FINGER_BLOCK_DEPTH_M / 2,
     "aluminium blocks"),                                              # 0.065: pink 64-70 mm in the ruler photos
    (INNER_KNUCKLES_ABOVE_TIPS_M, 0.027, 0.0196, "2F-140 inner fingers / knuckles"),
    (OUTER_FINGERS_ABOVE_TIPS_M, OUTER_FINGERS_FROM_AXIS_M, 0.0137, "2F-140 outer fingers"),
    (FINGERTIP_FROM_TOOL0_M - 0.126, 0.0475, 0.0475, "2F-140 body"),   # tool.xacro: body bottom 0.126, d 0.085 + 5 mm
)                                                                       # (photo: ~0.17 above the tips)


def tcp_z_for_tips(tips_z_m: float) -> float:
    """TCP z that puts the closed fingertips at tips_z_m, tool pointing straight down."""
    return float(tips_z_m) + FINGERTIP_BELOW_TCP_M


def tips_z_for_tcp(tcp_z_m: float) -> float:
    """Closed fingertips' z for a TCP z, tool pointing straight down."""
    return float(tcp_z_m) - FINGERTIP_BELOW_TCP_M


def tips_from_tcp(tcp_xyz, tool_z_axis) -> tuple[float, float, float]:
    """The closed fingertips' end point for a TCP position and the tool's z axis (base frame, unit vector)."""
    return tuple(float(p) + FINGERTIP_BELOW_TCP_M * float(a) for p, a in zip(tcp_xyz, tool_z_axis))


def transit_tcp_z_m(table_z_m: float | None = None, wall_top_z_m: float | None = None,
                    at_least_m: float = 0.25) -> float:
    """TCP z for moving sideways: tips TRANSIT_TIPS_ABOVE_TABLE_M over the table and TRANSIT_TIPS_ABOVE_WALL_M over
    the source bin's rim (whichever are known), never below at_least_m (forgis.cell.SAFE_Z_M, a TCP height)."""
    need = [float(at_least_m)]
    if table_z_m is not None:
        need.append(tcp_z_for_tips(float(table_z_m) + TRANSIT_TIPS_ABOVE_TABLE_M))
    if wall_top_z_m is not None:
        need.append(tcp_z_for_tips(float(wall_top_z_m) + TRANSIT_TIPS_ABOVE_WALL_M))
    return max(need)


FLOOR_JSON = Path(__file__).resolve().parents[1] / "config" / "floor.json"


def transit_tcp_z_from_floor_json(at_least_m: float = 0.25, path: Path | str | None = None) -> float:
    """transit_tcp_z_m from config/floor.json's surface heights (table_z_m, source_bin.wall_top_z_m): the TCP z that
    lifts the fingertips 0.25 m over the table and 0.12 m over the source bin's rim, never under at_least_m. A
    missing or unreadable file (or a key in it) gives at_least_m for what it lacks."""
    p = Path(path) if path is not None else FLOOR_JSON
    table_z = wall_top = None
    try:
        data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        if isinstance(data, dict):
            if data.get("table_z_m") is not None:
                table_z = float(data["table_z_m"])
            sb = data.get("source_bin")
            if isinstance(sb, dict) and sb.get("wall_top_z_m") is not None:
                wall_top = float(sb["wall_top_z_m"])
    except (OSError, ValueError, TypeError):
        table_z = wall_top = None
    return transit_tcp_z_m(table_z, wall_top, at_least_m=float(at_least_m))


def reach_below_m(height_above_tips_m: float) -> tuple[float, float, str]:
    """How far the tool sticks out from its axis over all its parts lower than height_above_tips_m above the closed
    fingertips: (along the closing direction beyond half the tip gap, across it, the widest part's name). The pink
    fingers' taper is interpolated. Nothing is below a height <= 0: (0, 0, '')."""
    h = float(height_above_tips_m)
    if h <= 0.0:
        return 0.0, 0.0, ""
    taper = (PINK_TOP_OUTER_M - PINK_TIP_OUTER_M) / PINK_FINGER_LENGTH_M
    along = PINK_TIP_OUTER_M + taper * min(h, PINK_FINGER_LENGTH_M)
    across, name = PINK_DEPTH_M / 2, "pink fingers"
    for bottom, a, c, part in TOOL_PARTS[1:]:
        if h > bottom:
            if a > along:
                along, name = a, part
            across = max(across, c)
    return along, across, name


__all__ = [n for n in dir() if n.isupper() or n in ("tcp_z_for_tips", "tips_z_for_tcp", "tips_from_tcp",
                                                     "transit_tcp_z_m", "transit_tcp_z_from_floor_json",
                                                     "reach_below_m")]
