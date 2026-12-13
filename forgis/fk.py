"""UR12e_2 forward kinematics and the safety fence every learned (GR00T) servo batch must pass.

PLAN.md §2.2 / §6. PR #2's orchestrator (`_load_forgis_fk_checker`) imports this module and calls
`check_batch(positions)` on every batch of servo targets before `cell.servo(...)`; on `(False, reason)` it drops the
batch and stops the arm. Without this module it refuses learned servo altogether (fails closed).

Kinematics: this arm's own factory calibration (config/ur12e_2_kinematics.yaml, ROS ur_description "kinematics"
format) chained exactly as ur_description's URDF does, then the cell's TCP 0.240 m along tool0's z (cells/UR12e_2/
tool.yaml: the STOCK 2F-140's closed tips; it stays, cam2's calibration and every recording use it). Our pink
fingertips end 0.272 m from the flange, 32 mm BELOW the TCP (forgis/tool.py, the one place that number lives): every
clearance here is checked on them, not on the TCP. Every pose and point is in ur_description's "base" frame
(= base_link_inertia, base_link turned 180 deg about z), the controller's Base, which is the frame
`cell.state()["tcp_pose"]` is reported in.
Check: `python -m forgis.fk --check-samples` (FK against the controller's own tcp_pose for every calibration sample).

`check_batch` returns `(False, reason)`, and never raises, unless ALL of these hold (thresholds: constants below):
  1. shape (N, 6), 1 <= N <= MAX_ROWS, every value a finite number (radians);
  2. every row inside the cell's joint limits (cells/UR12e_2/joint_limits.yaml) shrunk by JOINT_LIMIT_MARGIN_RAD;
  3. the largest joint step between consecutive rows, and from `current` (the measured position) when given, is at
     most MAX_JOINT_SPEED_RAD_S x the row spacing (`dt`, default 1/15 s, or the spacing of `times`);
  4. clearance above the floor planes of config/floor.json (scripts/board_plane.py: the table everywhere, the
     source bin's floor over the bin): the closed fingertips' ends, the ring the open fingertips can reach, the
     plate the aluminium finger blocks (and the 2F-140's fingers) sweep along the closing direction, the gripper
     body, the elbow and wrist joints and the wrist camera, each with its own margin (FLOOR CLEARANCES below);
  5. the TCP inside the workspace box (WORKSPACE_*);
  6. only with keep_out=True (default KEEP_OUT_ENABLED, env FORGIS_FENCE_KEEP_OUT=1; off for now): no part of the
     arm (upper arm and forearm capsules, wrist spheres, camera, tool) inside a KEEP_OUT_BOXES box (cam1 and the
     loose stack it stands on, next to the base).
No table plane in config/floor.json -> every batch is refused: the table gets moved, so no height is a safe default.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    from forgis import tool as _tool
except ImportError:  # run as a file, not as part of the package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from forgis import tool as _tool

ROOT = Path(__file__).resolve().parents[1]
KINEMATICS_YAML = ROOT / "config" / "ur12e_2_kinematics.yaml"
FLOOR_JSON = ROOT / "config" / "floor.json"
CAM2_JSON = ROOT / "config" / "calibration" / "cam2.json"
SAMPLES_DIR = ROOT / "data" / "calibration" / "cam2_run1"

# ----- the arm ------------------------------------------------------------------------------------------------------
KINEMATICS_HASH = "calib_17906516324204548468"   # UR12e_2's (SN 20245200109): any other file is refused
JOINT_FRAMES = ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3")
JOINT_NAMES = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint",
               "wrist_3_joint")
TCP_FROM_TOOL0_M = _tool.TCP_FROM_TOOL0_M              # 0.240: the cell's TCP (tool.yaml; the STOCK 2F-140's tips)
FINGERTIP_FROM_TOOL0_M = _tool.FINGERTIP_FROM_TOOL0_M  # 0.272: our closed pink tips' ends (+-3 mm; forgis/tool.py)

# ----- 1. batch shape -----------------------------------------------------------------------------------------------
MAX_ROWS = 45                   # 3 s at 15 Hz: the orchestrator sends targets at most 2.95 s ahead

# ----- 2. joint limits (rad): cells/UR12e_2/joint_limits.yaml (the robot node's); wrist 3 has none there -> the
# UR's own +-360 deg. A row must stay JOINT_LIMIT_MARGIN_RAD inside each.
JOINT_LIMITS_RAD = (
    (-3.2289, 3.2289),          # shoulder_pan  -185 .. 185 deg
    (-3.1416, 0.0),             # shoulder_lift -180 .. 0 deg (upper arm above the table's level)
    (-3.0543, 3.0543),          # elbow         -175 .. 175 deg
    (-3.1416, 0.0),             # wrist_1       -180 .. 0 deg
    (-3.1416, 3.1416),          # wrist_2       -180 .. 180 deg
    (-2 * math.pi, 2 * math.pi),  # wrist_3     unlimited in the cell: the UR's +-360 deg
)
JOINT_LIMIT_MARGIN_RAD = math.radians(1.0)

# ----- 3. speed: max over joints of |q[i] - q[i-1]| <= MAX_JOINT_SPEED_RAD_S * spacing (the cell's servo cap, PLAN.md
# §2.2). Raw differences, no wrap-around (servo moves joints linearly, so a 2 pi jump is a real full turn).
MAX_JOINT_SPEED_RAD_S = 0.5
DEFAULT_DT_S = 1.0 / 15.0       # row spacing of a GR00T chunk (the orchestrator's step_s)
MAX_DT_S = 0.2                  # a longer spacing is credited only this much (so at most a 0.1 rad step)
SPEED_TOLERANCE_RAD = 1e-9      # float rounding only

# ----- 4. FLOOR CLEARANCES (m). The floor: config/floor.json's planes z = a*x + b*y + c, the surfaces themselves
# (scripts/board_plane.py measures them with cam2; scripts/touch_off.py converts its TCP touches to the fingertips).
# Each part's lowest point must be at least its margin above every plane that applies to it.
FINGERTIP_FLOOR_MARGIN_M = 0.010  # the closed pink tips' ends (0.272 from the flange, 32 mm below the TCP): the lowest
                                # the tips ever reach along the tool axis (open, they sit up to ~23 mm higher; NOT
                                # credited). PLAN.md §6: + 10 mm, which also covers the tip length's +-3 mm. It holds
                                # in EVERY phase (the fence has no grasp phase), so a learned policy can't bring the
                                # tips within 10 mm of the bin floor to grasp: stage 2 stays scripted (PLAN.md §6);
                                # a learned stage 2 is refused and E-STOPs at its grasp
FINGERTIP_REACH_M = _tool.FINGERTIP_OPEN_REACH_M   # 0.085: the open pink tips' outer faces reach this far sideways
                                # from the tool axis (140 mm stroke / 2 + the tip + spare); taken at the closed tips'
                                # height, in any direction round the axis
OPEN_FINGERTIPS_FLOOR_MARGIN_M = 0.005  # every point of that ring (matters when the tool is tilted)
FINGER_BLOCK_FROM_TOOL0_M = _tool.FINGER_BLOCK_BOTTOM_FROM_TOOL0_M  # 0.204: the aluminium blocks' undersides, closed
FINGER_BLOCK_REACH_M = _tool.FINGERS_OPEN_ALONG_M  # 0.114: their outer faces fully open, along tool x (the closing
                                # direction); the 2F-140's inner/outer fingers above them reach no further, and the pink
                                # fingers in between lie inside the hull of this plate and the fingertip ring
FINGER_BLOCK_HALF_WIDTH_M = _tool.FINGERS_HALF_WIDTH_M  # 0.020 across (tool y): blocks and the 2F-140's knuckles
FINGER_BLOCK_FLOOR_MARGIN_M = 0.005
GRIPPER_BODY_FROM_TOOL0_M = 0.126  # tool.xacro: coupling 0.011 + body 0.115: the 2F-140 body's bottom face
GRIPPER_BODY_RADIUS_M = 0.0475  # tool.xacro: body diameter 0.085 + its 5 mm margin
GRIPPER_BODY_FLOOR_MARGIN_M = 0.020
ARM_LINK_RADIUS_M = 0.060       # UR12e elbow / wrist housings (diameter ~90-120 mm): a sphere round each joint point
ARM_FLOOR_MARGIN_M = 0.020
CAMERA_RADIUS_M = 0.035         # cam2 housing and lens round its optical centre (config/calibration/cam2.json)
CAMERA_FLOOR_MARGIN_M = 0.015
BIN_FOOTPRINT_PAD_M = 0.060     # the bin floor plane applies within its measured points' x/y box + this (board_plane.py
                                # points: the ChArUco board's corners, which cover only part of the bin floor) united
                                # with source_bin's inner floor bounds + BIN_WALL_PAD_M once touch_off.py rim has run
                                # (outside it only the table, ~3 mm lower, is checked); with neither it applies
                                # everywhere
BIN_WALL_PAD_M = 0.010          # source_bin's inner floor bounds are ~2 mm in from the walls (touch_off.py's inset)
TABLE_PLANE_MAX_TILT_DEG = 3.0  # a steeper fitted plane is a bad touch-off: refuse
PLANE_Z_RANGE_M = (-0.20, 0.30)  # plausible plane height at the robot's base

# ----- 5. workspace box for the TCP (m, base frame). Covers the three bins as measured before the table move (source
# x -0.34..0.06, kit -0.55..-0.39, reject 0.11..0.22; y 0.50..0.91) and home (-0.19, 0.68, 0.46) with >= 0.15 m to
# spare. RE-CHECK after moving the table: bins outside it make every learned batch near them refused.
WORKSPACE_X_M = (-0.80, 0.45)
WORKSPACE_Y_M = (0.25, 1.05)    # y >= 0.25: keeps the tool off the robot's own base and in front of it
WORKSPACE_Z_MAX_M = 0.80

# KEEP-OUT (check 6). Boxes: base frame, m, (x, y, z) ranges, 3 cm margin already inside; from Yubo's phone scan
# registered to the base frame, 2026-12-13 (cam1's lens at about (0.295, 0.102, 0.413), looking +y, 25 deg down).
KEEP_OUT_ENABLED = os.environ.get("FORGIS_FENCE_KEEP_OUT", "") == "1"
KEEP_OUT_BOXES = (
    ("cam1 + bucket", ((0.19, 0.41), (-0.08, 0.15), (0.22, 0.475))),
    ("stack", ((0.17, 0.55), (-0.29, 0.13), (-0.02, 0.30))),
)
# (name, link frame, end a, end b (in that frame), radius): fitted to ur_description's ur10e collision meshes (the
# UR12e's links), whose axis is offset along the joint axis from the frames' origins; mesh-tight radius 0.111 / 0.076.
ARM_CAPSULES = (
    ("upper arm", "upper_arm", (0.0, 0.0, 0.175), (-0.6122, 0.0, 0.175), 0.115),
    ("forearm", "forearm", (0.0, 0.0, 0.051), (-0.5713, 0.0, 0.051), 0.085),
)
WRIST_KEEP_OUT_RADIUS_M = (0.085, 0.085, 0.070)  # wrist 1 / 2 / 3 housings round their frames' origins (mesh: 0.082,
#                                                  0.081, 0.067)
TOOL_KEEP_OUT_RADIUS_M = FINGER_BLOCK_REACH_M     # flange to fingertips, with the fingers fully open

NO_FLOOR_REASON = "no config/floor.json table plane: run scripts/board_plane.py table"


class FenceError(Exception):
    """A configuration the fence can't trust (missing or implausible): every batch is refused with its message."""


# ----- kinematics -----------------------------------------------------------------------------------------------------

def _rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF rpy: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _transform(xyz, rpy) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _rpy(*rpy)
    T[:3, 3] = xyz
    return T


def _rot_z(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    T = np.eye(4)
    T[0, 0], T[0, 1], T[1, 0], T[1, 1] = c, -s, s, c
    return T


# ur_description's fixed joints after wrist_3_link: wrist_3 -> flange (rpy 0 -pi/2 -pi/2), flange -> tool0
# (rpy pi/2 0 pi/2). Together they are the identity rotation (tool0 = wrist_3_link), kept as ur_description has them.
WRIST3_T_TOOL0 = _transform((0, 0, 0), (0, -math.pi / 2, -math.pi / 2)) @ _transform((0, 0, 0),
                                                                                  (math.pi / 2, 0, math.pi / 2))
TOOL0_T_TCP = _transform((0, 0, TCP_FROM_TOOL0_M), (0, 0, 0))
TOOL0_T_FINGERTIPS = _transform((0, 0, FINGERTIP_FROM_TOOL0_M), (0, 0, 0))


def parse_kinematics_yaml(text: str) -> dict[str, Any]:
    """The small ur_description kinematics file: {'shoulder': {'x': .., 'roll': ..}, ..., 'hash': '...'}."""
    out: dict[str, Any] = {}
    in_kin, section = False, None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, sep, val = line.strip().partition(":")
        if not sep:
            raise FenceError(f"kinematics file: can't read line {raw!r}")
        key, val = key.strip(), val.strip()
        if indent == 0:
            in_kin, section = key == "kinematics", None
        elif in_kin and indent == 2:
            if val:
                out[key] = val
                section = None
            else:
                section = key
                out[section] = {}
        elif in_kin and indent == 4 and section is not None:
            out[section][key] = float(val)
    return out


_KIN_CACHE: dict[str, tuple] = {}


def _joint_origins(path: Path | None = None) -> tuple[np.ndarray, ...]:
    """The six joint origin transforms (parent link -> joint frame before its rotation), from the kinematics file."""
    path = Path(path or KINEMATICS_YAML)
    key = str(path)
    if key not in _KIN_CACHE:
        if not path.is_file():
            raise FenceError(f"no kinematics file {path}")
        kin = parse_kinematics_yaml(path.read_text(encoding="utf-8"))
        if kin.get("hash") != KINEMATICS_HASH:
            raise FenceError(f"kinematics file {path.name} has hash {kin.get('hash')!r}, not UR12e_2's "
                             f"{KINEMATICS_HASH}: wrong robot's calibration?")
        origins = []
        for name in JOINT_FRAMES:
            j = kin.get(name)
            vals = [j.get(k) if isinstance(j, dict) else None for k in ("x", "y", "z", "roll", "pitch", "yaw")]
            if any(v is None or not math.isfinite(v) for v in vals):
                raise FenceError(f"kinematics file {path.name}: {name} incomplete")
            origins.append(_transform(vals[:3], vals[3:]))
        _KIN_CACHE[key] = tuple(origins)
    return _KIN_CACHE[key]


_CAM_CACHE: dict[str, np.ndarray] = {}


def tool0_T_camera(path: Path | None = None) -> np.ndarray:
    """cam2's optical frame in tool0 (cam2.json's flange_T_camera; its 'flange' is tool0: TCP 0.240 m along z)."""
    path = Path(path or CAM2_JSON)
    key = str(path)
    if key not in _CAM_CACHE:
        if not path.is_file():
            raise FenceError(f"no camera calibration {path}")
        T = np.asarray(json.loads(path.read_text(encoding="utf-8"))["hand_eye"]["flange_T_camera"], dtype=float)
        R = T[:3, :3] if T.shape == (4, 4) else None
        if R is None or not np.all(np.isfinite(T)) or not np.allclose(R @ R.T, np.eye(3), atol=1e-6):
            raise FenceError(f"{path.name}: flange_T_camera is not a rigid 4x4 transform")
        _CAM_CACHE[key] = T
    return _CAM_CACHE[key]


def link_frames(q) -> dict[str, np.ndarray]:
    """4x4 base_T_<frame> for: shoulder, upper_arm, forearm, wrist_1, wrist_2, wrist_3 (ur_description's link
    frames, each on its joint's axis), tool0 (the flange face, z out of it), tcp (the cell's, 0.240), fingertips (the
    closed pink tips' ends, 0.272, same axes as tcp), camera (cam2 optical frame)."""
    q = np.asarray(q, dtype=float).reshape(6)
    frames: dict[str, np.ndarray] = {}
    T = np.eye(4)
    for name, origin, qi in zip(JOINT_FRAMES, _joint_origins(), q):
        T = T @ origin @ _rot_z(float(qi))
        frames[name] = T
    frames["tool0"] = T @ WRIST3_T_TOOL0
    frames["tcp"] = frames["tool0"] @ TOOL0_T_TCP
    frames["fingertips"] = frames["tool0"] @ TOOL0_T_FINGERTIPS
    frames["camera"] = frames["tool0"] @ tool0_T_camera()
    return frames


def fk(q) -> np.ndarray:
    """4x4 base_T_tcp for joint positions q (6, rad), in the frame the controller reports tcp_pose in."""
    q = np.asarray(q, dtype=float).reshape(6)
    T = np.eye(4)
    for origin, qi in zip(_joint_origins(), q):
        T = T @ origin @ _rot_z(float(qi))
    return T @ WRIST3_T_TOOL0 @ TOOL0_T_TCP


def link_points(q) -> dict[str, np.ndarray]:
    """Named 3D points (base frame, m) for the monitor / twin: base, shoulder, elbow, wrist_1, wrist_2, wrist_3
    (= flange: the flange face's centre), gripper_body (the 2F-140 body's bottom face, on the tool axis), camera (cam2's
    optical centre), tcp (the cell's TCP, 0.240: NOT the fingertips), fingertips (the closed pink tips' ends, 0.272),
    fingertip_open_a / _b (the fence's conservative model of the open tips: FINGERTIP_REACH_M either side of the
    fingertips along tool0's x, the fingers' closing direction, at the closed tips' height), finger_block_a / _b (the
    aluminium blocks' outer faces fully open, FINGER_BLOCK_REACH_M out along tool0's x, at the blocks' undersides)."""
    f = link_frames(q)
    tool0 = f["tool0"]
    X, Z = tool0[:3, 0], tool0[:3, 2]
    tcp = f["tcp"][:3, 3]
    tips = f["fingertips"][:3, 3]
    block = tool0[:3, 3] + FINGER_BLOCK_FROM_TOOL0_M * Z
    return {
        "base": np.zeros(3),
        "shoulder": f["shoulder"][:3, 3].copy(),
        "elbow": f["forearm"][:3, 3].copy(),
        "wrist_1": f["wrist_1"][:3, 3].copy(),
        "wrist_2": f["wrist_2"][:3, 3].copy(),
        "wrist_3": f["wrist_3"][:3, 3].copy(),
        "flange": tool0[:3, 3].copy(),
        "gripper_body": tool0[:3, 3] + GRIPPER_BODY_FROM_TOOL0_M * Z,
        "camera": f["camera"][:3, 3].copy(),
        "tcp": tcp.copy(),
        "fingertips": tips.copy(),
        "fingertip_open_a": tips + FINGERTIP_REACH_M * X,
        "fingertip_open_b": tips - FINGERTIP_REACH_M * X,
        "finger_block_a": block + FINGER_BLOCK_REACH_M * X,
        "finger_block_b": block - FINGER_BLOCK_REACH_M * X,
    }


def tool_tilt_deg(T: np.ndarray) -> float:
    """Angle between the tool's z axis and straight down."""
    return math.degrees(math.acos(max(-1.0, min(1.0, -float(T[2, 2])))))


# ----- floor config -------------------------------------------------------------------------------------------------

def _plane(value, what: str) -> tuple[float, float, float]:
    # a list of 3 numbers only: "000" or [false, false, false] would otherwise read as the plane z = 0
    if not (isinstance(value, (list, tuple)) and len(value) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)):
        raise FenceError(f"config/floor.json {what} is not [a, b, c]")
    a, b, c = (float(v) for v in value)
    if not all(math.isfinite(v) for v in (a, b, c)):
        raise FenceError(f"config/floor.json {what} is not finite")
    tilt = math.degrees(math.atan(math.hypot(a, b)))
    if tilt > TABLE_PLANE_MAX_TILT_DEG:
        raise FenceError(f"config/floor.json {what} is tilted {tilt:.1f} deg (max {TABLE_PLANE_MAX_TILT_DEG}): "
                         "measure it again (scripts/board_plane.py)")
    if not PLANE_Z_RANGE_M[0] <= c <= PLANE_Z_RANGE_M[1]:
        raise FenceError(f"config/floor.json {what} height {c:+.3f} m is implausible: measure it again "
                         "(scripts/board_plane.py)")
    return a, b, c


def load_floor(source: Any = None) -> dict[str, Any]:
    """The floor planes the fence uses, from config/floor.json (or another path, or an already-loaded dict):
    {'table': (a, b, c), 'bin': (a, b, c) or None, 'bin_box': ((xmin, xmax), (ymin, ymax)) or None}.
    Raises FenceError (NO_FLOOR_REASON when there is no table plane)."""
    if isinstance(source, dict):
        data = source
    else:
        path = Path(source) if source is not None else FLOOR_JSON
        if not path.is_file():
            raise FenceError(NO_FLOOR_REASON)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FenceError(f"config/floor.json unreadable ({exc}): run scripts/board_plane.py table") from None
    if not isinstance(data, dict) or data.get("table_plane_abc") is None:
        raise FenceError(NO_FLOOR_REASON)
    floor: dict[str, Any] = {"table": _plane(data["table_plane_abc"], "table_plane_abc"), "bin": None,
                             "bin_box": None}
    table_rec = data.get("table") if isinstance(data.get("table"), dict) else {}
    if data.get("table_z_m") is not None and table_rec.get("points"):
        pts = np.asarray(table_rec["points"], dtype=float)
        a, b, c = floor["table"]
        mid = pts[:, :3].mean(axis=0)
        if abs(a * mid[0] + b * mid[1] + c - float(data["table_z_m"])) > 0.005:
            raise FenceError("config/floor.json table_plane_abc and table_z_m disagree by > 5 mm: measure the table "
                             "again (scripts/board_plane.py table)")
    if data.get("plane_abc") is not None:
        floor["bin"] = _plane(data["plane_abc"], "plane_abc (bin floor)")
        rec = data.get("bin_floor") if isinstance(data.get("bin_floor"), dict) else {}
        pts = np.asarray(rec.get("points") or [], dtype=float)
        boxes = []
        if pts.ndim == 2 and len(pts) >= 3 and pts.shape[1] >= 2 and np.all(np.isfinite(pts[:, :2])):
            p = BIN_FOOTPRINT_PAD_M
            boxes.append(((float(pts[:, 0].min()) - p, float(pts[:, 0].max()) + p),
                          (float(pts[:, 1].min()) - p, float(pts[:, 1].max()) + p)))
        sb = data.get("source_bin")
        if isinstance(sb, dict):
            try:
                x0, x1, y0, y1 = (float(sb[k]) for k in ("x_min", "x_max", "y_min", "y_max"))
            except (KeyError, TypeError, ValueError):
                x0 = x1 = y0 = y1 = float("nan")
            if all(math.isfinite(v) for v in (x0, x1, y0, y1)) and x0 < x1 and y0 < y1:
                w = BIN_WALL_PAD_M
                boxes.append(((x0 - w, x1 + w), (y0 - w, y1 + w)))
        if boxes:
            floor["bin_box"] = ((min(b[0][0] for b in boxes), max(b[0][1] for b in boxes)),
                                (min(b[1][0] for b in boxes), max(b[1][1] for b in boxes)))
    return floor


# ----- the fence ----------------------------------------------------------------------------------------------------

def _rows(positions) -> np.ndarray:
    arr = np.asarray(positions)
    if arr.dtype.kind not in "iuf":
        raise FenceError(f"positions are not numbers (dtype {arr.dtype})")
    arr = arr.astype(float)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise FenceError(f"positions have shape {arr.shape}, need (N, 6)")
    if not 1 <= arr.shape[0] <= MAX_ROWS:
        raise FenceError(f"{arr.shape[0]} rows, need 1..{MAX_ROWS}")
    if not np.all(np.isfinite(arr)):
        r = int(np.argwhere(~np.isfinite(arr))[0][0])
        raise FenceError(f"row {r}: non-finite joint value")
    return arr


def _spacings(n: int, dt: float, times, has_current: bool) -> np.ndarray:
    """Seconds before each row's target (from the previous row, or from now for row 0 when `current` is given)."""
    if times is not None:
        t = np.asarray(times, dtype=float).reshape(-1)
        if len(t) != n or not np.all(np.isfinite(t)):
            raise FenceError(f"times: need {n} finite values")
        sp = np.diff(t, prepend=0.0) if has_current else np.r_[t[0] if t[0] > 0 else 0.0, np.diff(t)]
        bad = np.flatnonzero(sp[0 if has_current else 1:] <= 0)
        if len(bad):
            raise FenceError("times must increase (and start after now when current is given)")
    else:
        dt = float(dt)
        if not (math.isfinite(dt) and dt > 0):
            raise FenceError(f"dt {dt} must be a positive number of seconds")
        sp = np.full(n, dt)
    return np.minimum(sp, MAX_DT_S)


def _parts(f: dict[str, np.ndarray]):
    """(name, centre, kind, radius, margin) for each part checked against the floor; kind: point / ring (a disc
    perpendicular to the tool axis) / sphere / plate (a rectangle perpendicular to the tool axis, radius = (half
    length along tool x, half width along tool y))."""
    tool0 = f["tool0"]
    Z = tool0[:3, 2]
    tips = f["fingertips"][:3, 3]
    return [
        ("fingertips", tips, "point", 0.0, FINGERTIP_FLOOR_MARGIN_M),
        ("open fingertips", tips, "ring", FINGERTIP_REACH_M, OPEN_FINGERTIPS_FLOOR_MARGIN_M),
        ("finger blocks", tool0[:3, 3] + FINGER_BLOCK_FROM_TOOL0_M * Z, "plate",
         (FINGER_BLOCK_REACH_M, FINGER_BLOCK_HALF_WIDTH_M), FINGER_BLOCK_FLOOR_MARGIN_M),
        ("gripper body", tool0[:3, 3] + GRIPPER_BODY_FROM_TOOL0_M * Z, "ring", GRIPPER_BODY_RADIUS_M,
         GRIPPER_BODY_FLOOR_MARGIN_M),
        ("wrist 3 (flange)", f["wrist_3"][:3, 3], "sphere", ARM_LINK_RADIUS_M, ARM_FLOOR_MARGIN_M),
        ("wrist 2", f["wrist_2"][:3, 3], "sphere", ARM_LINK_RADIUS_M, ARM_FLOOR_MARGIN_M),
        ("wrist 1", f["wrist_1"][:3, 3], "sphere", ARM_LINK_RADIUS_M, ARM_FLOOR_MARGIN_M),
        ("elbow", f["forearm"][:3, 3], "sphere", ARM_LINK_RADIUS_M, ARM_FLOOR_MARGIN_M),
        ("camera", f["camera"][:3, 3], "sphere", CAMERA_RADIUS_M, CAMERA_FLOOR_MARGIN_M),
    ]


def _clearance(plane, centre: np.ndarray, kind: str, radius, tool0: np.ndarray) -> float:
    """Vertical gap (m) between the part's lowest point and the plane z = a x + b y + c (< 0: through it)."""
    a, b, c = plane
    g = np.array([-a, -b, 1.0])
    h = float(g @ centre) - c
    if kind == "ring":
        return h - radius * math.hypot(float(g @ tool0[:3, 0]), float(g @ tool0[:3, 1]))
    if kind == "sphere":
        return h - radius * float(np.linalg.norm(g))
    if kind == "plate":
        along, across = radius
        return h - along * abs(float(g @ tool0[:3, 0])) - across * abs(float(g @ tool0[:3, 1]))
    return h


def _in_box(xy, box) -> bool:
    return box is None or (box[0][0] <= xy[0] <= box[0][1] and box[1][0] <= xy[1] <= box[1][1])


def _segment_box_dist(a: np.ndarray, b: np.ndarray, box) -> float:
    """Shortest distance between segment a-b and an axis-aligned box (0 inside)."""
    return float(_segment_box_dists(np.asarray(a, float)[None], np.asarray(b, float)[None],
                                    np.array([[r[0] for r in box]]), np.array([[r[1] for r in box]]))[0])


def _segment_box_dists(a: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Row-wise distance between segments a-b and boxes lo-hi, all (n, 3). Point-box distance is convex along a
    segment, so a ternary search finds its minimum (30 rounds: within (2/3)^30 of the length, ~3 um at 0.6 m)."""
    d = b - a

    def dist(t):
        p = a + t[:, None] * d
        return np.linalg.norm(np.maximum(np.maximum(lo - p, p - hi), 0.0), axis=1)

    t0, t1 = np.zeros(len(a)), np.ones(len(a))
    for _ in range(30):
        m1, m2 = t0 + (t1 - t0) / 3, t1 - (t1 - t0) / 3
        left = dist(m1) <= dist(m2)
        t1 = np.where(left, m2, t1)
        t0 = np.where(left, t0, m1)
    return np.minimum.reduce([dist(np.zeros(len(a))), dist(np.ones(len(a))), dist((t0 + t1) / 2)])


def keep_out_parts(f: dict[str, np.ndarray]):
    """(name, end a, end b, radius) for every arm part checked against KEEP_OUT_BOXES (a sphere has a == b)."""
    parts = []
    for name, frame, pa, pb, r in ARM_CAPSULES:
        T = f[frame]
        parts.append((name, T[:3, :3] @ np.asarray(pa) + T[:3, 3], T[:3, :3] @ np.asarray(pb) + T[:3, 3], r))
    for frame, r in zip(("wrist_1", "wrist_2", "wrist_3"), WRIST_KEEP_OUT_RADIUS_M):
        c = f[frame][:3, 3]
        parts.append((frame.replace("_", " "), c, c, r))
    c = f["camera"][:3, 3]
    parts.append(("camera", c, c, CAMERA_RADIUS_M))
    parts.append(("tool", f["tool0"][:3, 3], f["fingertips"][:3, 3], TOOL_KEEP_OUT_RADIUS_M))
    return parts


def keep_out_clearance(f: dict[str, np.ndarray]) -> list[tuple[float, str, str]]:
    """(gap m (< 0: inside), part, box) for every part and box."""
    pairs = [(part, box) for part in keep_out_parts(f) for box in KEEP_OUT_BOXES]
    gaps = _segment_box_dists(np.array([p[1] for p, _ in pairs]), np.array([p[2] for p, _ in pairs]),
                              np.array([[r[0] for r in b[1]] for _, b in pairs]),
                              np.array([[r[1] for r in b[1]] for _, b in pairs]))
    return [(float(g) - p[3], p[0], b[0]) for g, (p, b) in zip(gaps, pairs)]


def evaluate(positions, current=None, dt: float = DEFAULT_DT_S, times=None, floor=None,
             keep_out: bool | None = None) -> dict[str, Any]:
    """Every check on every row: {'violations': [str, ...], 'rows': [per-row dict], 'max_speed_rad_s': float}.
    Raises FenceError for a batch or a configuration it can't evaluate at all."""
    keep_out = KEEP_OUT_ENABLED if keep_out is None else bool(keep_out)
    fl = load_floor(floor)
    q = _rows(positions)
    n = len(q)
    violations: list[str] = []
    lo = np.array([v[0] for v in JOINT_LIMITS_RAD]) + JOINT_LIMIT_MARGIN_RAD
    hi = np.array([v[1] for v in JOINT_LIMITS_RAD]) - JOINT_LIMIT_MARGIN_RAD

    # 2. joint limits
    for i, row in enumerate(q):
        for j in np.flatnonzero((row < lo) | (row > hi)):
            violations.append(f"row {i}: {JOINT_NAMES[j]} {math.degrees(row[j]):+.1f} deg outside its limits "
                              f"{math.degrees(lo[j]):+.1f} .. {math.degrees(hi[j]):+.1f} deg (1 deg inside the cell's)")

    # 3. speed
    prev = None
    if current is not None:
        prev = np.asarray(current, dtype=float).reshape(-1)
        if prev.shape != (6,) or not np.all(np.isfinite(prev)):
            raise FenceError("current must be 6 finite joint positions (rad)")
    sp = _spacings(n, dt, times, prev is not None)
    steps = np.abs(np.diff(np.vstack([prev[None, :], q]) if prev is not None else q, axis=0))
    step_sp = sp if prev is not None else sp[1:]
    max_speed = 0.0
    for k, (step, s) in enumerate(zip(steps, step_sp)):
        i = k if prev is not None else k + 1
        j = int(np.argmax(step))
        max_speed = max(max_speed, float(step[j]) / s)
        if step[j] > MAX_JOINT_SPEED_RAD_S * s + SPEED_TOLERANCE_RAD:
            frm = "the current position" if i == 0 else f"row {i - 1}"
            violations.append(f"row {i}: {JOINT_NAMES[j]} steps {step[j]:.4f} rad from {frm} in {s:.4f} s = "
                              f"{step[j] / s:.2f} rad/s > {MAX_JOINT_SPEED_RAD_S} rad/s cap")

    # 4. floor and 5. workspace
    planes = [("table", fl["table"], None)]
    if fl["bin"] is not None:
        planes.append(("bin floor", fl["bin"], fl["bin_box"]))
    rows = []
    for i, row in enumerate(q):
        f = link_frames(row)
        tcp = f["tcp"][:3, 3]
        info: dict[str, Any] = {"tcp": tcp.tolist(), "fingertips": f["fingertips"][:3, 3].tolist(),
                                "tilt_deg": tool_tilt_deg(f["tcp"]), "clearance": {}}
        for name, centre, kind, radius, margin in _parts(f):
            for pname, plane, box in planes:
                if not _in_box(centre, box):
                    continue
                clr = _clearance(plane, centre, kind, radius, f["tool0"])
                key = f"{name} / {pname}"
                info["clearance"][key] = (clr, margin)
                if clr < margin:
                    low = "lowest point " if kind != "point" else ""
                    violations.append(f"row {i}: {name} {low}{clr * 1000:+.1f} mm above the {pname} plane near "
                                      f"({centre[0]:+.3f}, {centre[1]:+.3f}) m, needs >= {margin * 1000:.0f} mm")
        x, y, z = tcp
        if not (WORKSPACE_X_M[0] <= x <= WORKSPACE_X_M[1] and WORKSPACE_Y_M[0] <= y <= WORKSPACE_Y_M[1]):
            violations.append(f"row {i}: TCP x, y ({x:+.3f}, {y:+.3f}) m outside the workspace box x "
                              f"{WORKSPACE_X_M[0]:+.2f}..{WORKSPACE_X_M[1]:+.2f}, y {WORKSPACE_Y_M[0]:+.2f}.."
                              f"{WORKSPACE_Y_M[1]:+.2f} m")
        if z > WORKSPACE_Z_MAX_M:
            violations.append(f"row {i}: TCP z {z:.3f} m above the workspace ceiling {WORKSPACE_Z_MAX_M} m")
        if keep_out:
            gaps = keep_out_clearance(f)
            info["keep_out"] = min(gaps)
            for gap, part, box in gaps:
                if gap < 0:
                    violations.append(f"row {i}: {part} {-gap * 1000:.0f} mm inside the {box} keep-out box")
        rows.append(info)
    return {"violations": violations, "rows": rows, "max_speed_rad_s": max_speed, "spacing_s": sp.tolist()}


def check_batch(positions, current=None, dt: float = DEFAULT_DT_S, times=None, floor=None,
                keep_out: bool | None = None) -> tuple[bool, str]:
    """Safety fence for one servo batch. positions: N rows of 6 joint targets (rad), in order, the first one `dt`
    after `current` (or use `times`: each row's time in seconds). current: the measured joint position (optional,
    checks the first step too). With `current`, `times` must count from when `current` was measured, not from now:
    PR #2's servo times are from now, its obs['position'] is `elapsed` older, so pass t + elapsed (else the first
    step's time is understated by the observation + inference latency and safe batches are refused). floor:
    config/floor.json (default), another path or a loaded dict. Returns (True, summary) or (False, the first
    violation); never raises (an error is a refusal). keep_out: check 6 (default KEEP_OUT_ENABLED)."""
    try:
        res = evaluate(positions, current=current, dt=dt, times=times, floor=floor, keep_out=keep_out)
    except FenceError as exc:
        return False, str(exc)
    except Exception as exc:  # anything unexpected refuses the batch rather than reach the servo loop
        return False, f"fk check failed ({type(exc).__name__}: {exc}): batch refused"
    v = res["violations"]
    if v:
        return False, v[0] + (f" (+{len(v) - 1} more)" if len(v) > 1 else "")
    worst = min(((clr - m, k, clr) for r in res["rows"] for k, (clr, m) in r["clearance"].items()), default=None)
    tail = f"; tightest: {worst[1]} {worst[2] * 1000:.0f} mm" if worst else ""
    return True, f"ok: {len(res['rows'])} rows, max {res['max_speed_rad_s']:.2f} rad/s{tail}"


# ----- CLI ------------------------------------------------------------------------------------------------------------

def _quat_xyzw_to_R(qv) -> np.ndarray:
    x, y, z, w = (float(v) for v in qv)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_error(T: np.ndarray, tcp_pose) -> tuple[float, float]:
    """(position error m, rotation error deg) between a 4x4 and a controller tcp_pose [x, y, z, qx, qy, qz, qw]."""
    dp = float(np.linalg.norm(T[:3, 3] - np.asarray(tcp_pose[:3], dtype=float)))
    dR = T[:3, :3].T @ _quat_xyzw_to_R(tcp_pose[3:7])
    return dp, math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(dR)) - 1) / 2))))


def check_samples(samples_dir: Path = SAMPLES_DIR) -> dict[str, Any]:
    """FK against the controller's tcp_pose for every sample_*.json (joints -> tcp_pose)."""
    errs = []
    for p in sorted(Path(samples_dir).glob("sample_*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        dp, dr = pose_error(fk(s["joints"]), s["tcp_pose"])
        errs.append((p.name, dp, dr))
    if not errs:
        raise FenceError(f"no sample_*.json in {samples_dir}")
    dps, drs = np.array([e[1] for e in errs]), np.array([e[2] for e in errs])
    return {"n": len(errs), "per_sample": errs, "max_mm": float(dps.max() * 1000), "mean_mm": float(dps.mean() * 1000),
            "max_deg": float(drs.max()), "mean_deg": float(drs.mean())}


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m forgis.fk", description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check-samples", action="store_true", help="FK vs the controller's tcp_pose, calibration samples")
    g.add_argument("--explain", metavar="JSON", help="rows of 6 joint targets (rad; --deg for degrees), JSON or a file")
    ap.add_argument("--samples", type=Path, default=SAMPLES_DIR, help="folder of sample_*.json (--check-samples)")
    ap.add_argument("--deg", action="store_true", help="--explain/--current rows are in degrees")
    ap.add_argument("--current", help="measured joint position (JSON list of 6)")
    ap.add_argument("--dt", type=float, default=DEFAULT_DT_S, help="row spacing, s (default 1/15)")
    ap.add_argument("--floor", type=Path, default=None, help="floor.json to use (default config/floor.json)")
    args = ap.parse_args(argv)

    if args.check_samples:
        r = check_samples(args.samples)
        for name, dp, dr in r["per_sample"]:
            print(f"  {name}: {dp * 1000:7.4f} mm  {dr:7.5f} deg")
        print(f"FK vs controller tcp_pose, {r['n']} samples: position max {r['max_mm']:.4f} mm (mean "
              f"{r['mean_mm']:.4f}), rotation max {r['max_deg']:.5f} deg (mean {r['mean_deg']:.5f})")
        ok = r["max_mm"] < 1.0 and r["max_deg"] < 0.1
        print("PASS (< 1 mm, < 0.1 deg)" if ok else "FAIL (needs < 1 mm and < 0.1 deg)")
        return 0 if ok else 1

    try:   # inline JSON first: a 16-row chunk is longer than a file name may be (is_file() raises ENAMETOOLONG)
        rows = json.loads(args.explain)
    except ValueError:
        rows = json.loads(Path(args.explain).read_text(encoding="utf-8"))
    rows = np.asarray(rows, dtype=float)
    rows = rows.reshape(1, -1) if rows.ndim == 1 else rows
    cur = np.asarray(json.loads(args.current), dtype=float) if args.current else None
    if args.deg:
        rows = np.radians(rows)
        cur = np.radians(cur) if cur is not None else None
    for i, row in enumerate(rows):
        try:
            T = fk(row)
        except Exception as exc:
            print(f"row {i}: no FK ({exc})")
            continue
        x, y, z = T[:3, 3]
        tz = (T @ np.array([0.0, 0.0, FINGERTIP_FROM_TOOL0_M - TCP_FROM_TOOL0_M, 1.0]))[2]
        print(f"row {i}: q {np.round(np.degrees(row), 1).tolist()} deg -> TCP ({x:+.4f}, {y:+.4f}, {z:+.4f}) m, "
              f"fingertips z {tz:+.4f} m, tilt {tool_tilt_deg(T):.1f} deg")
    try:
        res = evaluate(rows, current=cur, dt=args.dt, floor=args.floor)
    except FenceError as exc:
        print(f"REFUSED: {exc}")
        return 1
    for i, r in enumerate(res["rows"]):
        parts = ", ".join(f"{k} {c * 1000:+.0f} (>= {m * 1000:.0f})" for k, (c, m) in r["clearance"].items())
        print(f"row {i} clearances mm: {parts}")
    print(f"max joint speed {res['max_speed_rad_s']:.3f} rad/s (cap {MAX_JOINT_SPEED_RAD_S}), spacing "
          f"{res['spacing_s'][0]:.4f} s")
    for v in res["violations"]:
        print("VIOLATION:", v)
    ok, reason = check_batch(rows, current=cur, dt=args.dt, floor=args.floor)
    print(reason if ok else "REFUSED: " + reason)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_main())
