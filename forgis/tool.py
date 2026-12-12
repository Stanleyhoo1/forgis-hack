"""The tool on UR12e_2's flange: the cell's TCP, and where our (pink) fingertips really are. No dependencies.

STATUS (first commit): nothing imports this yet. The code that uses it (forgis/fk.py's fence, fallback_pick, the
orchestrator, touch_off's `tips` check, the sim twin's pink fingers, tests/test_fingertips.py) follows in its own PR;
until then the code on main still treats the TCP as the fingertips.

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
answers with the length those touches imply (nothing saved), then change it HERE only (and sim/cell.yaml's
gripper.pink_fingers.fingertip_from_tool0_m, which tests/test_fingertips.py holds to this; rerun
sim/assets/make_urdf.py).

The finger SHAPE (closed gripper, per finger, distances from the tool axis along the closing direction = tool x)
is from photos and the 2F-140 CAD (sim/assets): good to a few mm, the depths across (tool y) are GUESSES until
someone takes calipers to them. It matters for tilted tools (forgis/fk.py) and near bin walls (fallback_pick).
"""

from __future__ import annotations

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
FINGER_BLOCK_OUTER_M = 0.044        # its outer face, flush with the 2F-140 inner finger's (CAD 44.4 mm). MEASURE:
                                    # across both blocks' outer faces with the gripper closed, halved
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

# The 2F-140's own parts, closed, from sim/assets/ur12e_2f140.urdf's Robotiq meshes posed closed (sim.twin.model),
# heights above the closed pink tips (0.272 from the flange), reaches from the tool axis along tool x / across tool y.
INNER_FINGER_FACE_ABOVE_TIPS_M = (0.066, 0.116)  # the inner fingers' outer faces (44.4 mm out, flush with the blocks)
INNER_FINGER_HALF_WIDTH_M = 0.0077  # inner finger across (tool y): rigid, the least any part reaches sideways there
OUTER_FINGERS_ABOVE_TIPS_M = 0.104  # the outer fingers' lowest point ...
OUTER_FINGERS_FROM_AXIS_M = 0.064   # ... and how far out they stick along tool x: further than the blocks

# The tool's parts by height, for wall clearance: (lowest point above the closed fingertips, reach from the tool axis
# along the closing direction BEYOND half the tip gap, half-width across the closing direction, name). Closed
# gripper; each part rises with the tips when the gripper opens, so heights above the tips hold at any opening.
TOOL_PARTS = (
    (0.0, PINK_TIP_OUTER_M, PINK_DEPTH_M / 2, "pink fingertips"),      # tapers out to PINK_TOP_OUTER_M at the top
    (INNER_FINGER_FACE_ABOVE_TIPS_M[0], FINGER_BLOCK_OUTER_M, FINGER_BLOCK_DEPTH_M / 2,
     "aluminium blocks / 2F-140 inner fingers"),
    (0.098, 0.027, 0.0196, "2F-140 inner knuckles"),
    (OUTER_FINGERS_ABOVE_TIPS_M, OUTER_FINGERS_FROM_AXIS_M, 0.0137, "2F-140 outer fingers"),
    (FINGERTIP_FROM_TOOL0_M - 0.126, 0.0475, 0.0475, "2F-140 body"),   # tool.xacro: body bottom 0.126, d 0.085 + 5 mm
)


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
                                                     "transit_tcp_z_m", "reach_below_m")]
