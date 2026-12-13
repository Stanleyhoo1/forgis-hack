#!/usr/bin/env python3
"""Show a terminal block's bottom face to cam1 (the fixed camera) and photograph it: a supervised test on the real arm.

    python scripts/cam1_present_test.py                     # plan (default): every target and check, NO cell at all
    python scripts/cam1_present_test.py check --live        # read-only: preconditions + live path checks, no motion
    python scripts/cam1_present_test.py empty-far --live    # block face 0.40 m from cam1's lens, gripper untouched
    python scripts/cam1_present_test.py empty-near --live   # 0.25 m
    python scripts/cam1_present_test.py held --live         # 0.25 m with a block handed over at source_above
    python scripts/cam1_present_test.py held-far --live     # 0.35 m: a dropped block falls back into the source bin
    python scripts/cam1_present_test.py release --live      # at source_above only: gripper to 74 mm (hold the block!)

Suggested order: plan, check, empty-far, empty-near, held-far (the first motion with a block: a drop lands in the
bin), held --keep-block (0.25 m: a drop there lands on the table, outside the bin), release.

HANDOVER from another program (e.g. a bench script): stop that program first (it must not send anything while this
runs), take any block out of its gripper, then `python scripts/go_home.py --pose source_above` (that move is NOT
checked by this script: watch it) and `check --live`. Someone stays at the emergency stop for every live step. If
another program moves the arm or turns jogging on while this one waits at a prompt, the next move is refused (below).

WHAT MOVES: only cell.move_j between source_above (config/poses.json) and the step's presenting pose, and back the same
way, at --speed (default 0.10 rad/s, refused above 0.15). Nothing else: no move_l, no servo, no named-pose moves. The
presenting poses hold the block's bottom face toward the lens (tool z at the lens, the tool horizontal, the jaw axis
vertical), the face 25 deg above cam1's optical axis, so it sits in the upper middle of the upright image.
Every live motion step refuses unless: the cell answers via forgis.cell.connect (.env); mode 'ready' (no protective /
emergency stop, not freedrive or off) and not moving; jogging off; the arm at source_above within 1 deg per joint
(else: python scripts/go_home.py --pose source_above); wrist 3 within 200 deg of home's (FallbackPolicyRunner's cable
guard); both poses inside the cell's live joint limits; the gripper reading no wider than 100 mm (fully open, its upper
finger comes within ~2 cm of the forearm at the 0.40 m pose: `release --live` sets 74 mm); every check below passes;
and you type 'yes' to a prompt naming the step, the speed and that someone is at the e-stop.
RE-READ BEFORE SENDING: right before EVERY move_j and EVERY gripper_move the cell's state, jog status (and for a
move_j the gripper reading) are read again: ready, not moving, jogging off, every joint within 0.1 deg of where the
path / preconditions were checked from (and at source_above for the first move_j and every gripper move: gripper moves
happen only there), the gripper within 2 mm of the reading the path was checked with. Otherwise nothing is sent.

CHECKS, before anything is sent, on the straight line in joint space from the MEASURED position to the target (and,
before the return, from the measured position back to source_above), sampled every 0.5 deg of the largest joint:
  - forgis.fk's fence (evaluate, PR #34's): joint limits, the table / bin-floor planes for the fingertips, finger
    blocks, gripper body, wrists, elbow and cam2, and the TCP workspace box;
  - cam1 keep-out: every point of the arm's links (the collision meshes in sim/assets), the gripper with its fingers
    fully open (an envelope plus the URDF's 2F-140 linkage open, half and closed), cam2 and a held block's envelope
    >= 0.15 m from cam1's fitted lens centre (config/calibration/cam1.json).
    0.15 m = the fit's worst position error (2.1 cm: +-1 cm x/y, +-1.5 cm z) + cam1's own body and lens (~9 cm behind /
    3.5 cm around its optical centre, as cam2's) + >= 4 cm to spare;
  - cam1's mount, not modelled and never seen: assumed to come from BELOW (in cam2's photo toward cam1 the points under
    the fitted lens land on a box / stand next to the robot's base; a camera 0.43 m over the table there is most
    likely on a post). Nothing may enter the column |x - cx| <= 0.12, |y - cy| <= 0.12 m, z <= 0.55 m round the lens;
  - source-bin walls (forgis.fk has none): over the bin's footprint (config/floor.json wall_lines + 4 cm for the rim's
    lip), every checked point stays >= 5 cm above the rim (wall_top_z_m, ~0.100 m);
  - self-clearance (forgis.fk has none): the URDF's 2F-140 linkage, finger blocks and pink fingers at the gripper's
    reading (plan: the widest allowed, 100 mm), cam2 and a held block's envelope >= 25 mm from the forearm, wrist 1,
    upper arm, shoulder and base collision meshes: exact distances to their triangles, minus 2.3 mm for the tool's
    surface sampling, and between the exact samples a bound from how fast anything can move (so the whole line, not
    only samples). The nearest today: the upper outer finger to the forearm at the 0.40 m pose, 35 mm (74 mm pre-open:
    37; closed: 45; fully open, refused: 20). The arm's cable loop is not modelled: watch that gap on empty-far;
  - wrist 3 within 200 deg of home's along the whole path, and no joint turning more than 170 deg in one move_j.
  The cam1 / mount / rim checks are made half the largest point movement between samples stricter (sampling slack).
  They always include a held block, so an empty step checks exactly what a held one will do.
  move_j's path: cell_api 0.4.0 documents move_j as "linear in joint space" (speed in rad/s, blocking) and the cell
  runs the UR backend (sim/assets/tool.yaml: ur_rtde, whose moveJ the UR controller interpolates in joint space, every
  joint starting and stopping together); the organisers' backend source was not read here. So the arm follows the
  straight joint-space line from where it is to the target, the line checked above (wrist 3 "always the short way"
  agrees while no joint turns near 180 deg: checked); speed and acceleration change the timing, not the line.
  A blocking move_j over Wi-Fi runs to its end once sent (Ctrl-C sends cell.stop(), which may arrive late): checking the
  WHOLE path BEFORE sending, and re-reading the cell right before, is the protection; the e-stop is the real stop.

HELD STEPS: at source_above the gripper opens to 74 mm (the kit bench's long grip of a 60 mm blue/black RS PRO block:
60 + 14 mm), you hold the block between the open tips (fingers on its two SHORT ends, the face to photograph DOWN,
level with the tip ends), press Enter, it closes fully at 50 N (as the bench's long grip) and must stop on something
(gripper reading > fully-closed + 8 mm, pickrim_bench's gripper_has_block, and below the open width - 5 mm), else it
opens again and the step ends with no motion. Then type 'clear' once your hands are out of the arm's way: no motion
before that; after it every precondition and the path are checked again with the gripper's real reading. Back at
source_above the block stays in the gripper: `release --live` opens it there (hold the block) - it only ever moves the
gripper at source_above, to 74 mm (so it also closes a fully open gripper to 74 mm for the empty steps).
--keep-block (held steps): present the block already in the gripper (from the last held step): no opening, no handover.

CAPTURES at the presenting pose: 0.6 s settle, then 3 x cell.image('cam1') 0.5 s apart (cell_api's image() returns
no timestamp, so freshness is by asking only after the move ended) and 1 x cell.image('cam2'). Saved in
data/cam1_present/<YYYYmmdd-HHMMSS>_<step>/ (data/ is gitignored; the folder is made before the arm moves): the raw
JPEGs, cam1 upright with the projected block face, fingertips, a 60 mm scale bar and the pose-uncertainty circle drawn,
and meta.json (joints, TCP, cell state, path checks, projected pixels, timings, image sizes and latencies).

STOPS: any exception or a non-ready state ends the run with no further motion (exit 1); a refusal before any motion
exits 2; Ctrl-C during one of this script's own motions sends cell.stop() (gripper: gripper_stop()) and exits 130,
Ctrl-C anywhere else sends nothing. Nothing here catches an error around a motion and carries on.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from forgis import fk  # noqa: E402
from forgis import tool as _tool  # noqa: E402

CAM1_JSON = ROOT / "config" / "calibration" / "cam1.json"
POSES_JSON = ROOT / "config" / "poses.json"
FLOOR_JSON = ROOT / "config" / "floor.json"
URDF = ROOT / "sim" / "assets" / "ur12e_2f140.urdf"
OUT_ROOT = ROOT / "data" / "cam1_present"

START_POSE = "source_above"
AT_POSE_TOL_DEG = 1.0           # the arm must be this close to source_above (every joint) before anything moves
RECHECK_TOL_DEG = 0.1           # re-read right before every move_j / gripper_move: the arm still this close (every
                                # joint) to where its path / preconditions were checked from, else nothing is sent
ARRIVE_TOL_DEG = 0.5            # after a move_j: every joint this close to its target, else stop there
MAX_STATE_AGE_S = 2.0           # an older cell.state() is not trusted for "at source_above"
DEFAULT_SPEED = 0.10            # rad/s
MAX_SPEED = 0.15                # rad/s: refused above
PATH_STEP_DEG = 0.5             # densified joint-space path: the largest joint moves at most this between samples
SETTLE_S = 0.6
CAM1_SHOTS = 3
CAM1_GAP_S = 0.5

# ----- extra checks (forgis.fk has none of these)
CAM1_KEEPOUT_M = 0.15           # sphere round cam1's fitted lens centre (see the module docstring)
MOUNT_BOX_HALF_XY_M = 0.12      # cam1's mount (assumed from below): no point inside this column round the lens ...
MOUNT_BOX_TOP_Z_M = 0.55        # ... up to this z (0.14 m over the lens)
RIM_CLEARANCE_M = 0.05          # over the source bin's footprint: every point >= this above the rim
BIN_FOOTPRINT_PAD_M = 0.04      # wall_lines are the inner wall faces; the rim's lip reaches ~2.5 cm further out
MAX_WRIST3_FROM_HOME_DEG = 200.0  # forgis.fallback_pick.MAX_WRIST3_FROM_HOME_DEG (check_wrist3_cable_guard)
MAX_JOINT_TRAVEL_DEG = 170.0    # one move_j: no joint turns more (wrist 3 is "always moved the short way": the line is
                                # the controller's only while every joint turns well under 180 deg)
# self-clearance: the tool (the URDF's 2F-140 linkage at the gripper's opening, finger blocks, pink fingers; cam2; a
# held block's envelope) against the base, shoulder, upper arm, forearm and wrist 1 collision meshes (sim/assets).
# EXACT distances to the arm's triangles from points on the tool's surface (<= TOOL_SAMPLE_EDGE_M / sqrt(3) = 2.3 mm
# from any of its points, taken off); between path samples a bound from how far anything can move (see check_self).
# The cam1 study's 3 cm limit was measured on mesh vertices: on the forearm's long faces that reads up to ~8 mm more
# than the exact gap (the 0.40 m pose, gripper fully open: 28 mm vertex-sampled, 19.7 mm exact).
SELF_CLEARANCE_M = 0.025
SELF_LINKS = {"forearm_link": "forearm", "wrist_1_link": "wrist_1", "upper_arm_link": "upper_arm",
              "shoulder_link": "shoulder", "base_link_inertia": None}   # link -> forgis.fk frame (None: the base)
SELF_CAP_M = 0.08               # self distances beyond this are reported as ">= 80 mm"
SELF_EXACT_BELOW_M = 0.05       # ... and beyond this possibly only as a lower bound (faster; still <= the distance)
TOOL_SAMPLE_EDGE_M = 0.004
SELF_MAX_EVALS = 400            # exact evaluations per move_j line before giving up (refused)
# The arm never moves with the gripper open wider than this (gripper_state width): fully open, the upper finger comes
# within ~20 mm of the forearm at the 0.40 m pose. The 74 mm pre-open reads ~0.0975 (config/gripper.json: reading =
# command +-1 mm); a block in the long grip ~0.083. The self check models the linkage where the URDF's pads are this
# far apart (finger_joint 0.175: ~90 mm between the URDF's tips, wider than the real ~76 mm: on the safe side).
MAX_MOVING_READING_M = 0.100
READING_DRIFT_M = 0.002         # the reading may change this much between the check and the move_j, else refused

# ----- the gripper and the held block (RS PRO 878-7496, assets/cad/README.md: 5.1 x 60.0 x 46.5 mm housing)
BLOCK_LONG_M = 0.060            # along tool x: the long grip closes across the block's length
BLOCK_SHORT_M = 0.0465          # along tool y
BLOCK_THICK_M = 0.0051          # along tool z (lying flat it is 5.1 mm tall)
BLOCK_FACE_FROM_TOOL0_M = 0.2685  # the bottom face (toward cam1): the closed tips' 0.272 - ~6 mm tip rise + 2.5 mm
                                  # (the presenting poses were solved for this; a face flush with the tips at a 60 mm
                                  # opening is ~0.263: 5 mm nearer the flange, inside the envelope below)
BLOCK_ENVELOPE_PAD_M = (0.005, 0.010, 0.004)  # placement slop round the block (tool x, y, z) for the clearance checks
LONG_GRIP_PREOPEN_MM = 60.0 + 14.0  # block length + FallbackPolicyRunner's preopen_margin_mm, as the kit bench
OPEN_FORCE_N = 18.0             # pre-open / release (the bench's)
GRIP_FORCE_N = 50.0             # close fully at this force (the bench's long grip)
GRIP_STOP_MARGIN_M = 0.008      # pickrim_bench: stopped this far (reading) short of fully closed = holding something
STUCK_OPEN_MARGIN_M = 0.005     # fallback_pick: still within this of the open reading = it didn't close
FULL_OPEN_COMMAND_M = 0.1384
TIP_HALF_THICK_M = 0.0025       # a pink tip's centre from its inner face (each tip ~4-5 mm thick, forgis/tool.py)

# ----- the presenting poses (deg, UR12e_2 joint order). Solved in the cam1 study (present_pose/: urik.py's analytic
# UR IK refined on forgis.fk, then forgis.fk fence + clearance checks): block face centre at cam1_centre + d * u,
# u = cam1's optical axis turned 25 deg up (so the tool is horizontal), tool z from the face to the lens, tool x (jaw
# axis) straight down, the solution nearest the 0.35 m one. The 0.40 m pose was solved the same way here (it
# reproduces the given 0.25 / 0.35 m poses to 0.005 deg).


@dataclass(frozen=True)
class Step:
    name: str
    distance_m: float
    held: bool
    joints_deg: tuple[float, ...]
    note: str


STEPS: dict[str, Step] = {
    "empty-far": Step("empty-far", 0.40, False, (-119.75, -53.08, 67.18, -14.02, -118.86, -90.23),
                      "rehearsal far from cam1, gripper untouched"),
    "empty-near": Step("empty-near", 0.25, False, (-125.05, -66.26, 87.78, -21.48, -124.11, -90.23),
                       "rehearsal of the held pose, gripper untouched"),
    "held": Step("held", 0.25, True, (-125.05, -66.26, 87.78, -21.48, -124.11, -90.23),
                 "a block handed over at source_above"),
    "held-far": Step("held-far", 0.35, True, (-121.33, -57.68, 74.67, -16.92, -120.42, -90.23),
                     "a dropped block falls back into the source bin"),
    # 0.20 m: solved the same way (cam1test_tmp/solve/solve_near.py reproduces the 0.25 m pose to 0.004 deg)
    "held-near": Step("held-near", 0.20, True, (-127.24, -70.37, 93.64, -23.24, -126.30, -90.23),
                      "closer (more pixels); a drop lands on the table, outside the bin"),
}
OTHER_STEPS = ("plan", "check", "release")


class Refused(Exception):
    """A precondition or a check failed before this step moved the arm: nothing (more) was sent. Exit 2."""


class MotionError(RuntimeError):
    """Something went wrong after the arm moved (not where it should be, not ready, a failed return check): no
    further motion. Exit 1."""


# ----- small geometry helpers ---------------------------------------------------------------------------------------

def _rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw),
                              math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rodrigues(rvec) -> np.ndarray:
    r = np.asarray(rvec, dtype=float).reshape(3)
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)


def _apply(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ T[:3, :3].T + T[:3, 3]


def load_pose_deg(name: str) -> list[float]:
    """config/poses.json's joints (deg), read directly (no forgis.cell needed for this). Plan mode never connects to
    the cell, though it imports forgis.fallback_pick (and with it forgis.cell / cell_api) for the gripper's width
    map."""
    poses = json.loads(POSES_JSON.read_text(encoding="utf-8"))
    if name.startswith("_") or name not in poses:
        raise KeyError(f"no pose {name!r} in {POSES_JSON}")
    return [float(v) for v in poses[name]["joints_deg"]]


# ----- cam1 ----------------------------------------------------------------------------------------------------------

class Cam1:
    """cam1's fitted fisheye model (config/calibration/cam1.json, K at the raw 640x480 frame)."""

    def __init__(self, path: Path = CAM1_JSON):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("model") != "fisheye":
            raise ValueError(f"{path}: model {d.get('model')!r}, need 'fisheye'")
        self.K640 = np.asarray(d["K"], dtype=float)
        self.D = np.asarray(d["D"], dtype=float).reshape(4)
        self.size0 = tuple(int(v) for v in d["image_size"])
        self.R = rodrigues(d["rvec"])                       # base -> camera
        self.t = np.asarray(d["tvec"], dtype=float).reshape(3)
        self.centre = -self.R.T @ self.t
        self.axis = self.R[2].copy()
        T = np.asarray(d["base_T_camera"], dtype=float)
        if np.abs(T[:3, 3] - self.centre).max() > 1e-4 or np.abs(T[:3, :3] - self.R.T).max() > 1e-4:
            raise ValueError(f"{path}: base_T_camera disagrees with rvec/tvec")
        unc = d.get("uncertainty", {})
        self.centre_unc_m = float(np.linalg.norm(unc.get("centre_m", [0.01, 0.01, 0.015])))
        self.axis_unc_deg = float(unc.get("axis_deg", 1.5))

    def K(self, size: tuple[int, int]) -> np.ndarray:
        """K for an image of `size` (w, h): s = w / 640, f * s, c' = (c + 0.5) * s - 0.5."""
        s = size[0] / self.size0[0]
        K = self.K640.copy()
        K[0, 0] *= s
        K[1, 1] *= s
        K[0, 2] = (K[0, 2] + 0.5) * s - 0.5
        K[1, 2] = (K[1, 2] + 0.5) * s - 0.5
        return K

    def project_raw(self, P, size: tuple[int, int] = (640, 480)) -> tuple[np.ndarray, np.ndarray]:
        """OpenCV fisheye projection (cv2.fisheye.projectPoints) of base-frame points -> (raw pixels (N, 2), in front
        of the camera (N,))."""
        P = np.asarray(P, dtype=float).reshape(-1, 3)
        Xc = P @ self.R.T + self.t
        z = Xc[:, 2]
        a, b = Xc[:, 0] / np.where(z == 0, 1e-12, z), Xc[:, 1] / np.where(z == 0, 1e-12, z)
        r = np.hypot(a, b)
        th = np.arctan(r)
        k1, k2, k3, k4 = self.D
        thd = th * (1 + k1 * th ** 2 + k2 * th ** 4 + k3 * th ** 6 + k4 * th ** 8)
        scale = np.where(r > 1e-12, thd / np.where(r > 1e-12, r, 1.0), 1.0)
        K = self.K(size)
        u = K[0, 0] * a * scale + K[0, 2]
        v = K[1, 1] * b * scale + K[1, 2]
        return np.c_[u, v], z > 0

    def project_upright(self, P, size: tuple[int, int] = (640, 480)) -> tuple[np.ndarray, np.ndarray]:
        """Pixels in the UPRIGHT image (the raw frame rotated 180 deg: u' = w - 1 - u, v' = h - 1 - v)."""
        uv, ok = self.project_raw(P, size)
        return np.c_[size[0] - 1 - uv[:, 0], size[1] - 1 - uv[:, 1]], ok


# ----- what gets checked: the arm's links, the tool, cam2, a held block -------------------------------------------

_MESH_LINKS = {"shoulder_link": "shoulder", "upper_arm_link": "upper_arm", "forearm_link": "forearm",
               "wrist_1_link": "wrist_1", "wrist_2_link": "wrist_2", "wrist_3_link": "wrist_3"}


def read_stl(path: Path) -> np.ndarray:
    """Triangles (N, 3, 3) of a binary or ASCII STL."""
    b = path.read_bytes()
    n = struct.unpack("<I", b[80:84])[0] if len(b) >= 84 else -1
    if len(b) == 84 + 50 * n:
        a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        return a["v"].astype(float)
    v = [[float(t) for t in ln.split()[1:4]] for ln in b.decode("ascii", "replace").splitlines()
         if ln.strip().startswith("vertex")]
    if not v or len(v) % 3:
        raise ValueError(f"{path.name}: not an STL")
    return np.asarray(v, dtype=float).reshape(-1, 3, 3)


def box_triangles(size, centre=(0.0, 0.0, 0.0)) -> np.ndarray:
    """The 12 triangles of a box's surface."""
    h = np.asarray(size, dtype=float) / 2
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + np.asarray(centre)
    tris = []
    for a, b, cc, d in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        tris += [[c[a], c[b], c[cc]], [c[a], c[cc], c[d]]]
    return np.asarray(tris)


def surface_points(tri: np.ndarray, max_edge: float) -> np.ndarray:
    """The vertices of the triangles split at their longest edge's midpoint until no edge is longer than max_edge:
    every point of the surface is then within max_edge / sqrt(3) of one of them."""
    done = []
    t = np.asarray(tri, dtype=float).reshape(-1, 3, 3)
    while len(t):
        e = np.stack([np.linalg.norm(t[:, 1] - t[:, 2], axis=1), np.linalg.norm(t[:, 2] - t[:, 0], axis=1),
                      np.linalg.norm(t[:, 0] - t[:, 1], axis=1)], axis=1)      # the edge opposite vertex i
        big = e.max(axis=1) > max_edge
        done.append(t[~big])
        t, e = t[big], e[big]
        k = np.argmax(e, axis=1)
        t = np.take_along_axis(t, np.stack([(k + 1) % 3, (k + 2) % 3, k], axis=1)[:, :, None], axis=1)
        mid = (t[:, 0] + t[:, 1]) / 2
        t = np.concatenate([np.stack([t[:, 0], mid, t[:, 2]], axis=1), np.stack([mid, t[:, 1], t[:, 2]], axis=1)])
    return np.unique(np.round(np.concatenate(done).reshape(-1, 3), 6), axis=0)


def point_triangle_distance(p, a, b, c) -> np.ndarray:
    """Distance from each point p[i] to the triangle (a[i], b[i], c[i]) (Ericson's closest point on a triangle)."""
    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    ab, ac = b - a, c - a
    d1, d2 = dot(ab, p - a), dot(ac, p - a)
    d3, d4 = dot(ab, p - b), dot(ac, p - b)
    d5, d6 = dot(ab, p - c), dot(ac, p - c)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        v, w = np.where(den != 0, vb / den, 0.0), np.where(den != 0, vc / den, 0.0)
        q = a + ab * v[:, None] + ac * w[:, None]                                          # inside the face
        for m, pt in (((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),                         # edge BC
                       b + (c - b) * np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None]),
                      ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * np.nan_to_num(d2 / (d2 - d6))[:, None]),  # AC
                      ((d6 >= 0) & (d5 <= d6), c),                                           # vertex C
                      ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * np.nan_to_num(d1 / (d1 - d3))[:, None]),  # AB
                      ((d3 >= 0) & (d4 <= d3), b),                                           # vertex B
                      ((d1 <= 0) & (d2 <= 0), a)):                                           # vertex A (wins)
            q = np.where(m[:, None], pt, q)
    return np.linalg.norm(p - q, axis=1)


@dataclass
class Cloud:
    """Points in one frame (with a label each), grouped in cubes (centre, radius) for fast nearest distances."""
    pts: np.ndarray
    labels: np.ndarray
    starts: np.ndarray
    centre: np.ndarray
    radius: np.ndarray
    names: tuple[str, ...]

    @classmethod
    def of(cls, parts: dict[str, np.ndarray], cube_m: float = 0.04) -> "Cloud":
        names = tuple(parts)
        P = np.concatenate([np.asarray(parts[n], dtype=float).reshape(-1, 3) for n in names])
        lab = np.concatenate([np.full(len(parts[n]), i) for i, n in enumerate(names)])
        _, inv = np.unique(np.floor(P / cube_m).astype(np.int64), axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        order = np.argsort(inv, kind="stable")
        P, lab, inv = P[order], lab[order], inv[order]
        starts = np.r_[0, np.flatnonzero(np.diff(inv)) + 1, len(P)]
        counts = np.diff(starts)
        centre = np.add.reduceat(P, starts[:-1], axis=0) / counts[:, None]
        r = np.linalg.norm(P - np.repeat(centre, counts, axis=0), axis=1)
        return cls(P, lab, starts, centre, np.maximum.reduceat(r, starts[:-1]), names)

    def bbox_corners(self) -> np.ndarray:
        lo, hi = self.pts.min(axis=0), self.pts.max(axis=0)
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


@dataclass
class TriMesh:
    """A link's collision mesh in its own frame, with a bounding sphere per triangle."""
    tri: np.ndarray
    centre: np.ndarray
    radius: np.ndarray

    @classmethod
    def of(cls, tri) -> "TriMesh":
        t = np.asarray(tri, dtype=float)
        c = t.mean(axis=1)
        return cls(t, c, np.linalg.norm(t - c[:, None, :], axis=2).max(axis=1))

    def bbox_corners(self) -> np.ndarray:
        v = self.tri.reshape(-1, 3)
        lo, hi = v.min(axis=0), v.max(axis=0)
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def mesh_distance(mesh: TriMesh, Tm: np.ndarray, cloud: Cloud, Tc: np.ndarray, cap: float,
                  exact_below: float | None = None, batch: int = 20000) -> tuple[float, str | None]:
    """The smallest distance from the cloud's points (placed by Tc) to the mesh's surface (placed by Tm), exact, if it
    is below cap (else cap); and the label of the cloud point where it is. Broad phase: triangle spheres against cube
    spheres; then each pair's exact distance from the cube's centre (minus the cube's radius: a lower bound for its
    points, plus it: an upper bound); then the points of the pairs whose lower bound is below the best so far.
    exact_below: if every pair's lower bound is already at least this, return that bound (<= the distance)."""
    cm, cc = _apply(Tm, mesh.centre), _apply(Tc, cloud.centre)
    near = np.linalg.norm(cm[:, None, :] - cc[None, :, :], axis=2) - mesh.radius[:, None] - cloud.radius[None, :]
    ii, jj = np.nonzero(near < cap)
    if not len(ii):
        return cap, None
    T = mesh.tri[ii] @ Tm[:3, :3].T + Tm[:3, 3]
    dc = point_triangle_distance(cc[jj], T[:, 0], T[:, 1], T[:, 2])
    lb = dc - cloud.radius[jj]
    if exact_below is not None and float(lb.min()) >= exact_below:
        return min(cap, float(lb.min())), None
    best = min(cap, float((dc + cloud.radius[jj]).min()) + 1e-9)
    sel = np.flatnonzero(lb < best)
    sel = sel[np.argsort(lb[sel], kind="stable")]
    counts = cloud.starts[jj[sel] + 1] - cloud.starts[jj[sel]]
    label, k = None, 0
    while k < len(sel) and lb[sel[k]] < best:
        stop = k + max(1, int(np.searchsorted(np.cumsum(counts[k:]), batch)))
        b = sel[k:stop]
        b = b[lb[b] < best]
        k = stop
        cnt = cloud.starts[jj[b] + 1] - cloud.starts[jj[b]]
        idx = np.repeat(cloud.starts[jj[b]], cnt) + np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        P = _apply(Tc, cloud.pts[idx])
        TT = np.repeat(T[b], cnt, axis=0)
        d = point_triangle_distance(P, TT[:, 0], TT[:, 1], TT[:, 2])
        m = int(np.argmin(d))
        if d[m] < best:
            best, label = float(d[m]), cloud.names[int(cloud.labels[idx[m]])]
    return best, label


def _origin(el) -> np.ndarray:
    T = np.eye(4)
    if el is not None:
        T[:3, :3] = _rpy(*[float(v) for v in el.get("rpy", "0 0 0").split()])
        T[:3, 3] = [float(v) for v in el.get("xyz", "0 0 0").split()]
    return T


def _axis_rot(axis, angle: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rodrigues(np.asarray(axis, dtype=float) / np.linalg.norm(axis) * angle)
    return T


GRIPPER_LINKS = ("robotiq_arg2f_base_link", "left_outer_knuckle", "right_outer_knuckle", "left_outer_finger",
                 "right_outer_finger", "left_inner_knuckle", "right_inner_knuckle", "left_inner_finger",
                 "right_inner_finger", "left_finger_block", "right_finger_block", "left_pink_finger",
                 "right_pink_finger")
PAD_THICK_M = 0.0075            # sim/twin/model.py PAD_SIZE[2]: the URDF pads' thickness (opening: their inner faces)


class Urdf:
    """sim/assets' URDF: links' collision geometry and chains of joints (the gripper's driven by finger_joint)."""

    def __init__(self, path: Path = URDF):
        self.path = Path(path)
        root = ET.parse(self.path).getroot()
        self.links = {el.get("name"): el for el in root.findall("link")}
        self.parent_joint = {j.find("child").get("link"): j for j in root.findall("joint")}

    def collision_triangles(self, link: str) -> np.ndarray:
        out = []
        for col in self.links[link].findall("collision"):
            g = col.find("geometry")
            mesh, box = g.find("mesh"), g.find("box")
            if mesh is not None:
                tri = read_stl(self.path.parent / mesh.get("filename"))
            elif box is not None:
                tri = box_triangles([float(v) for v in box.get("size").split()])
            else:
                raise ValueError(f"{self.path.name}: {link} has a collision shape this script can't read")
            To = _origin(col.find("origin"))
            out.append(tri @ To[:3, :3].T + To[:3, 3])
        if not out:
            raise ValueError(f"{self.path.name}: {link} has no collision geometry")
        return np.concatenate(out)

    def T(self, ancestor: str, link: str, finger_joint: float = 0.0) -> np.ndarray:
        """ancestor_T_link with the gripper's joints at finger_joint (its mimics follow; any other moving joint
        on the way is an error)."""
        chain, n = [], link
        while n != ancestor:
            j = self.parent_joint[n]
            chain.append(j)
            n = j.find("parent").get("link")
        T = np.eye(4)
        for j in reversed(chain):
            T = T @ _origin(j.find("origin"))
            if j.get("type") == "fixed":
                continue
            mim = j.find("mimic")
            if j.get("name") == "finger_joint":
                a = finger_joint
            elif mim is not None and mim.get("joint") == "finger_joint":
                a = finger_joint * float(mim.get("multiplier", "1")) + float(mim.get("offset", "0"))
            else:
                raise ValueError(f"{self.path.name}: moving joint {j.get('name')} between {ancestor} and {link}")
            T = T @ _axis_rot([float(v) for v in j.find("axis").get("xyz").split()], a)
        return T


class GripperModel:
    """The 2F-140, finger blocks and pink fingers of the URDF in tool0 at any finger_joint (0 open .. 0.7 closed)."""

    def __init__(self, urdf: Urdf, max_edge: float):
        self.urdf = urdf
        self.local = {n: surface_points(urdf.collision_triangles(n), max_edge) for n in GRIPPER_LINKS}
        self.fj_closed = float(urdf.parent_joint["left_outer_knuckle"].find("limit").get("upper"))
        fjs = np.linspace(0.0, self.fj_closed, 141)
        gaps = np.array([self.pad_gap(f) for f in fjs])
        if np.any(np.diff(gaps) >= 0):
            raise ValueError(f"{urdf.path.name}: the pads' gap doesn't shrink as finger_joint closes")
        self._gap_to_fj = (gaps[::-1], fjs[::-1])

    def pad_gap(self, finger_joint: float) -> float:
        a = self.urdf.T("tool0", "left_inner_finger_pad", finger_joint)[:3, 3]
        b = self.urdf.T("tool0", "right_inner_finger_pad", finger_joint)[:3, 3]
        return float(np.linalg.norm(a - b)) - PAD_THICK_M

    def fj_for_reading(self, reading_m: float) -> float:
        """finger_joint where the URDF's pads are reading_m apart (gripper_state width = the 2F-140's pad stroke;
        clamped to fully open)."""
        return float(np.interp(float(reading_m), *self._gap_to_fj))

    def points(self, finger_joint: float) -> dict[str, np.ndarray]:
        return {n: _apply(self.urdf.T("tool0", n, finger_joint), P) for n, P in self.local.items()}


def arm_mesh_points(urdf: Urdf) -> dict[str, tuple[str, np.ndarray]]:
    """{link: (forgis.fk frame, points (N, 3) in that frame)}: each moving link's collision mesh (ur_description's
    UR10e meshes = the UR12e's shape, sim/assets), its vertices and triangle centroids (for the cam1, mount and rim
    checks, whose margins are centimetres)."""
    out = {}
    for name, frame in _MESH_LINKS.items():
        tri = urdf.collision_triangles(name)
        out[name] = (frame, np.unique(np.round(np.concatenate([tri.reshape(-1, 3), tri.mean(axis=1)]), 4), axis=0))
    return out


def tool_points_tool0(gripper_urdf: GripperModel | None = None) -> np.ndarray:
    """The 2F-140 and the pink fingers in tool0 (m), for the cam1, mount and rim checks: body + coupling (radius
    0.0475, tool.xacro + 5 mm) to 0.137 m, then the fingers FULLY OPEN (+-FINGERS_OPEN_ALONG_M along x,
    +-FINGERS_HALF_WIDTH_M along y) down to the closed tips' 0.272 m; plus (gripper_urdf) the URDF's 2F-140 linkage,
    finger blocks and pink fingers fully open, half and closed (the open outer knuckles reach |x| 0.101 m above 0.137,
    outside the cylinder)."""
    pts = []
    for z in np.linspace(0.0, 0.137, 10):
        for t in np.linspace(0, 2 * np.pi, 20, endpoint=False):
            pts.append([0.0475 * math.cos(t), 0.0475 * math.sin(t), z])
        pts.append([0.0, 0.0, z])
    half_x, half_y = _tool.FINGERS_OPEN_ALONG_M, _tool.FINGERS_HALF_WIDTH_M
    for x in np.linspace(-half_x, half_x, 15):
        for y in (-half_y, 0.0, half_y):
            for z in np.linspace(0.137, _tool.FINGERTIP_FROM_TOOL0_M, 10):
                pts.append([x, y, z])
    if gripper_urdf is not None:
        for fj in (0.0, gripper_urdf.fj_closed / 2, gripper_urdf.fj_closed):
            pts.extend(np.concatenate(list(gripper_urdf.points(fj).values())))
    return np.asarray(pts, dtype=float)


def block_box_tool0() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """A held block's envelope in tool0 (size, centre): the 60 x 46.5 x 5.1 mm housing + BLOCK_ENVELOPE_PAD_M on every
    side, from the nearest the face can be to the flange (0.263, flush with tips 60 mm apart) to the closed tips."""
    px, py, pz = BLOCK_ENVELOPE_PAD_M
    z0 = min(BLOCK_FACE_FROM_TOOL0_M - BLOCK_THICK_M, 0.263 - BLOCK_THICK_M) - pz
    z1 = max(BLOCK_FACE_FROM_TOOL0_M, _tool.FINGERTIP_FROM_TOOL0_M) + pz
    return (BLOCK_LONG_M + 2 * px, BLOCK_SHORT_M + 2 * py, z1 - z0), (0.0, 0.0, (z0 + z1) / 2)


def block_points_tool0() -> np.ndarray:
    """A held block's envelope in tool0: the 60 x 46.5 x 5.1 mm housing + BLOCK_ENVELOPE_PAD_M on every side."""
    px, py, pz = BLOCK_ENVELOPE_PAD_M
    hx, hy = BLOCK_LONG_M / 2 + px, BLOCK_SHORT_M / 2 + py
    z0 = min(BLOCK_FACE_FROM_TOOL0_M - BLOCK_THICK_M, 0.263 - BLOCK_THICK_M) - pz
    z1 = max(BLOCK_FACE_FROM_TOOL0_M, _tool.FINGERTIP_FROM_TOOL0_M) + pz
    g = np.array([[x, y, z] for x in np.linspace(-hx, hx, 7) for y in np.linspace(-hy, hy, 7) for z in (z0, z1)])
    return g


CAM2_RADIUS_M = 0.035           # cam2 housing + lens round its optical centre, and 3.5 cm behind it (sim/assets urdf)


@dataclass
class Geometry:
    cam1: Cam1
    meshes: dict[str, tuple[str, np.ndarray]]
    tool_local: np.ndarray
    block_local: np.ndarray
    q_source: np.ndarray
    home_w3_deg: float
    rim_z: float
    wall_lines: dict[str, tuple[float, float]]
    floor: dict[str, Any]
    gripper: GripperModel                               # the self check's tool, TOOL_SAMPLE_EDGE_M apart
    self_meshes: dict[str, tuple[str | None, TriMesh]]  # SELF_LINKS' collision meshes, exact
    block_surface: np.ndarray                           # the held block's envelope's surface points (tool0)
    cam2_cloud: Cloud                                   # cam2's two sphere centres (camera frame), radius CAM2_RADIUS_M
    _self_tools: dict[float, Cloud] = field(default_factory=dict)

    def target(self, step: Step) -> np.ndarray:
        return np.radians(np.asarray(step.joints_deg, dtype=float))

    @property
    def tool_sample_err_m(self) -> float:
        return TOOL_SAMPLE_EDGE_M / math.sqrt(3.0)

    def self_tool(self, finger_joint: float) -> Cloud:
        """The tool for the self check at this finger_joint (tool0): the URDF gripper + the held block's envelope."""
        key = round(float(finger_joint), 4)
        if key not in self._self_tools:
            parts = self.gripper.points(key)
            self._self_tools[key] = Cloud.of({**parts, "held block": self.block_surface})
        return self._self_tools[key]


def load_geometry() -> Geometry:
    floor_raw = json.loads(FLOOR_JSON.read_text(encoding="utf-8"))
    sb = floor_raw.get("source_bin") or {}
    wl = sb.get("wall_lines")
    if not wl or sb.get("wall_top_z_m") is None:
        raise Refused("config/floor.json has no source_bin wall_lines / wall_top_z_m: run scripts/touch_off.py rim")
    urdf = Urdf(URDF)
    size, centre = block_box_tool0()
    return Geometry(
        cam1=Cam1(), meshes=arm_mesh_points(urdf), tool_local=tool_points_tool0(GripperModel(urdf, 0.02)),
        block_local=block_points_tool0(), q_source=np.radians(load_pose_deg(START_POSE)),
        home_w3_deg=load_pose_deg("home")[5], rim_z=float(sb["wall_top_z_m"]),
        wall_lines={k: (float(v[0]), float(v[1])) for k, v in wl.items()}, floor=floor_raw,
        gripper=GripperModel(urdf, TOOL_SAMPLE_EDGE_M),
        self_meshes={n: (f, TriMesh.of(urdf.collision_triangles(n))) for n, f in SELF_LINKS.items()},
        block_surface=surface_points(box_triangles(size, centre), TOOL_SAMPLE_EDGE_M),
        cam2_cloud=Cloud.of({"cam2": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.035]])}))


def body_at(geo: Geometry, q) -> tuple[np.ndarray, list[str], np.ndarray, list[tuple[str, np.ndarray, float]], dict]:
    """Everything checked at joint position q: (points (N, 3), part names, part index per point, spheres
    [(name, centre, radius)], fk frames)."""
    F = fk.link_frames(q)
    names, chunks, idx = [], [], []
    for link, (frame, local) in geo.meshes.items():
        names.append(link)
        chunks.append(_apply(F[frame], local))
        idx.append(np.full(len(local), len(names) - 1))
    T0 = F["tool0"]
    for name, local in (("gripper+fingers", geo.tool_local), ("held block", geo.block_local)):
        names.append(name)
        chunks.append(_apply(T0, local))
        idx.append(np.full(len(local), len(names) - 1))
    cam = F["camera"]
    spheres = [("cam2", cam[:3, 3].copy(), CAM2_RADIUS_M),
               ("cam2", cam[:3, 3] - 0.035 * cam[:3, 2], CAM2_RADIUS_M)]
    return np.concatenate(chunks), names, np.concatenate(idx), spheres, F


def in_bin_footprint(geo: Geometry, xy: np.ndarray, extra_m: float | np.ndarray = 0.0) -> np.ndarray:
    """Inside config/floor.json's wall_lines (x = a + b y for x_min / x_max, y = a + b x for y_min / y_max) grown by
    BIN_FOOTPRINT_PAD_M + extra_m."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    pad = BIN_FOOTPRINT_PAD_M + np.asarray(extra_m, dtype=float)
    wl = geo.wall_lines
    return ((x >= wl["x_min"][0] + wl["x_min"][1] * y - pad) & (x <= wl["x_max"][0] + wl["x_max"][1] * y + pad)
            & (y >= wl["y_min"][0] + wl["y_min"][1] * x - pad) & (y <= wl["y_max"][0] + wl["y_max"][1] * x + pad))


def _box_dist(geo: Geometry, P: np.ndarray) -> np.ndarray:
    """Distance from each point to cam1's mount column (0 inside)."""
    c = geo.cam1.centre
    dx = np.maximum(np.abs(P[:, 0] - c[0]) - MOUNT_BOX_HALF_XY_M, 0.0)
    dy = np.maximum(np.abs(P[:, 1] - c[1]) - MOUNT_BOX_HALF_XY_M, 0.0)
    dz = np.maximum(P[:, 2] - MOUNT_BOX_TOP_Z_M, 0.0)
    return np.sqrt(dx * dx + dy * dy + dz * dz)


def clearances(geo: Geometry, q) -> dict[str, Any]:
    """The extra checks' numbers at one joint position: cam1 keep-out, mount column, rim (None: nothing over the
    bin), wrist 3 from home; each (value, part)."""
    P, names, idx, spheres, F = body_at(geo, q)
    c = geo.cam1.centre
    d = np.linalg.norm(P - c, axis=1)
    i = int(np.argmin(d))
    cam1 = (float(d[i]), names[idx[i]])
    for name, sc, r in spheres:
        v = float(np.linalg.norm(sc - c)) - r
        if v < cam1[0]:
            cam1 = (v, name)
    bd = _box_dist(geo, P)
    i = int(np.argmin(bd))
    mount = (float(bd[i]), names[idx[i]])
    for name, sc, r in spheres:
        v = float(_box_dist(geo, sc[None, :])[0]) - r
        if v < mount[0]:
            mount = (v, name)
    over = in_bin_footprint(geo, P[:, :2])
    rim = None
    if over.any():
        zz = P[over, 2] - geo.rim_z
        j = int(np.argmin(zz))
        rim = (float(zz[j]), names[idx[np.flatnonzero(over)[j]]])
    for name, sc, r in spheres:
        if in_bin_footprint(geo, sc[None, :2], r)[0]:
            v = float(sc[2] - r - geo.rim_z)
            if rim is None or v < rim[0]:
                rim = (v, name)
    w3 = abs(math.degrees(float(np.asarray(q, dtype=float)[5])) - geo.home_w3_deg)
    return {"cam1": cam1, "mount": mount, "rim": rim, "w3_from_home_deg": w3, "points": P, "frames": F}


# ----- the densified path and its checks ----------------------------------------------------------------------------

def densify(q_from, q_to, step_deg: float | None = None) -> np.ndarray:
    """The straight line in joint space (what move_j follows) from q_from to q_to, both ends included, the largest
    joint moving at most step_deg (default PATH_STEP_DEG) between samples."""
    step_deg = PATH_STEP_DEG if step_deg is None else float(step_deg)
    q0, q1 = np.asarray(q_from, dtype=float), np.asarray(q_to, dtype=float)
    n = max(1, int(math.ceil(math.degrees(float(np.abs(q1 - q0).max())) / step_deg - 1e-9)))
    return q0 + (q1 - q0) * (np.arange(n + 1)[:, None] / n)


@dataclass
class SelfCheck:
    reading_m: float            # gripper_state width the tool was modelled at
    finger_joint: float         # ... = the URDF's finger_joint (pads that far apart)
    min_m: float                # the smallest distance found (SELF_CAP_M: nothing nearer; exact unless min_exact
                                # is False: then a lower bound, above SELF_EXACT_BELOW_M)
    bound_m: float              # a lower bound for the whole line (the sampling error not yet taken off)
    part: str                   # tool part and arm link of min_m
    link: str
    at: float                   # where on the line (0 = start, 1 = end)
    evals: int
    problem: str | None = None
    min_exact: bool = True


def self_distance(geo: Geometry, q, tool: Cloud, cap: float = SELF_CAP_M) -> tuple[float, str, str, bool]:
    """(distance, tool part, arm link, exact) between the tool / cam2 and SELF_LINKS at q: exact below
    SELF_EXACT_BELOW_M, else possibly a lower bound (exact False), at most cap."""
    F = fk.link_frames(q)
    best = (cap, "", "", False)
    for link, (frame, mesh) in geo.self_meshes.items():
        Tm = np.eye(4) if frame is None else F[frame]
        d, part = mesh_distance(mesh, Tm, tool, F["tool0"], best[0], SELF_EXACT_BELOW_M)
        if d < best[0] - 1e-9:      # (mesh_distance returns the cap itself when nothing is nearer)
            best = (d, part or "tool", link, part is not None)
        d, part = mesh_distance(mesh, Tm, geo.cam2_cloud, F["camera"], best[0] + CAM2_RADIUS_M,
                                SELF_EXACT_BELOW_M + CAM2_RADIUS_M)
        if d - CAM2_RADIUS_M < best[0] - 1e-9:
            best = (d - CAM2_RADIUS_M, "cam2", link, part is not None)
    return best


_SELF_CACHE: dict[tuple, Any] = {}     # check_self results by line, finger_joint and every constant they depend on


def check_self(geo: Geometry, q_from, q_to, reading_m: float) -> SelfCheck:
    """Self-clearance on the whole joint-space line q_from -> q_to (s from 0 to 1), the gripper's linkage where the
    reading puts it. Exact distances at chosen s; between two of them, a and b, the line is at least
    (d(a) + d(b) - L (b - a)) / 2 from the arm, L bounding how fast any tool point moves relative to any arm link
    (a rigid body's points move most at a corner of its bounding box: the tool's and every link's box corners, the
    largest movements summed, from the PATH_STEP_DEG samples, x 1.05). Intervals are halved until that reaches
    SELF_CLEARANCE_M + the tool's sampling error (2.3 mm), or an exact distance falls short (a problem)."""
    q0, q1 = np.asarray(q_from, dtype=float), np.asarray(q_to, dtype=float)
    fj = geo.gripper.fj_for_reading(reading_m)
    ends = sorted((tuple(np.round(q0, 7)), tuple(np.round(q1, 7))))
    key = (round(fj, 4), *ends, SELF_CLEARANCE_M, SELF_CAP_M, SELF_EXACT_BELOW_M, TOOL_SAMPLE_EDGE_M, PATH_STEP_DEG,
           CAM2_RADIUS_M, tuple(SELF_LINKS), str(geo.gripper.urdf.path))
    flip = tuple(np.round(q0, 7)) != ends[0]
    if key in _SELF_CACHE:
        sc = _SELF_CACHE[key]
        return SelfCheck(**{**sc.__dict__, "reading_m": float(reading_m), "at": 1.0 - sc.at if flip else sc.at})
    tool = geo.self_tool(fj)
    need = SELF_CLEARANCE_M + geo.tool_sample_err_m
    tool_c = tool.bbox_corners()
    link_c = {n: (f, m.bbox_corners()) for n, (f, m) in geo.self_meshes.items()}
    Q = densify(q0, q1)
    prev, step_max = None, 0.0
    for q in Q:
        F = fk.link_frames(q)
        tp = np.vstack([_apply(F["tool0"], tool_c), _apply(F["camera"], geo.cam2_cloud.pts)])
        lp = [_apply(np.eye(4) if f is None else F[f], c) for f, c in link_c.values()]
        if prev is not None:
            step_max = max(step_max, float(np.linalg.norm(tp - prev[0], axis=1).max())
                           + max(float(np.linalg.norm(a - b, axis=1).max()) for a, b in zip(lp, prev[1])))
        prev = (tp, lp)
    L = 1.05 * step_max * (len(Q) - 1)          # per unit s
    vals: dict[float, tuple[float, str, str, bool]] = {}

    def ev(s: float) -> float:
        vals[s] = self_distance(geo, q0 + s * (q1 - q0), tool)
        return vals[s][0]

    problem, bound = None, math.inf
    stack = [(0.0, 1.0)]
    for s in (1.0, 0.0):
        if ev(s) < need:
            stack = []
    while stack:
        a, b = stack.pop()
        lb = (vals[a][0] + vals[b][0] - L * (b - a)) / 2
        if lb >= need or L * (b - a) / 2 < 0.0005:
            bound = min(bound, lb)
            continue
        if len(vals) >= SELF_MAX_EVALS:
            problem = (f"self-clearance: still not settled after {len(vals)} exact distances (the tool stays within "
                       f"~{min(v[0] for v in vals.values()) * 1000:.0f} mm of the arm for long): refused")
            break
        m = (a + b) / 2
        if ev(m) < need:
            break
        stack += [(m, b), (a, m)]
    s_min = min(vals, key=lambda k: vals[k][0])
    d_min, part, link, exact = vals[s_min]
    bound = min(bound, d_min)
    if problem is None and bound < need:
        what = (f"the {part} comes {d_min * 1000:.1f} mm from the {link}" if d_min < need else
                f"between path samples the {part} may come within {bound * 1000:.1f} mm of the {link}")
        problem = (f"self-clearance: {what} at {s_min:.0%} of the move (gripper reading {reading_m * 1000:.1f} mm; "
                   f"needs >= {SELF_CLEARANCE_M * 1000:.0f} mm + {geo.tool_sample_err_m * 1000:.1f} mm for the "
                   f"tool's sampling)")
    sc = SelfCheck(reading_m=float(reading_m), finger_joint=fj, min_m=d_min, bound_m=bound, part=part, link=link,
                   at=s_min, evals=len(vals), problem=problem, min_exact=exact)
    _SELF_CACHE[key] = sc if not flip else SelfCheck(**{**sc.__dict__, "at": 1.0 - sc.at})
    return sc


@dataclass
class PathCheck:
    q_from: np.ndarray
    q_to: np.ndarray
    samples: int
    max_joint_deg: float
    max_joint: str
    gap_m: float
    fence_tightest: tuple[float, str] | None
    cam1_min: tuple[float, str, int]
    mount_min: tuple[float, str, int]
    rim_min: tuple[float, str, int] | None
    w3_max_deg: float
    self_check: SelfCheck | None = None
    problems: list[str] = field(default_factory=list)
    at_end: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems

    def seconds(self, speed: float) -> float:
        return math.radians(self.max_joint_deg) / speed


def check_path(geo: Geometry, q_from, q_to, step_deg: float | None = None,
               gripper_reading_m: float | None = None) -> PathCheck:
    """Every check on every sample of the joint-space line q_from -> q_to, with the gripper at gripper_reading_m
    (None: MAX_MOVING_READING_M, the widest it may be while the arm moves). problems: why it must not be sent."""
    reading = MAX_MOVING_READING_M if gripper_reading_m is None else float(gripper_reading_m)
    Q = densify(q_from, q_to, step_deg)
    problems: list[str] = []
    if not (math.isfinite(reading) and reading <= MAX_MOVING_READING_M):
        problems.append(f"the gripper reads {reading * 1000:.1f} mm, wider than the "
                        f"{MAX_MOVING_READING_M * 1000:.0f} mm the arm may move with (fully open its fingers come too "
                        f"near the forearm): 'release --live' sets it to {LONG_GRIP_PREOPEN_MM:.0f} mm at {START_POSE}")
    dq = np.degrees(np.abs(np.asarray(q_to, dtype=float) - np.asarray(q_from, dtype=float)))
    if dq.max() > MAX_JOINT_TRAVEL_DEG:
        j = int(np.argmax(dq))
        problems.append(f"{fk.JOINT_NAMES[j]} would turn {dq[j]:.0f} deg in one move_j (max {MAX_JOINT_TRAVEL_DEG:g}: "
                        f"the controller may take another way round)")
    # forgis.fk's fence, in batches of at most MAX_ROWS rows chained by `current`; spacing MAX_DT_S, so its speed
    # check only bounds the step (0.1 rad per row; ours are <= step_deg)
    tight = None
    prev = None
    for s in range(0, len(Q), fk.MAX_ROWS):
        rows = Q[s:s + fk.MAX_ROWS]
        try:
            res = fk.evaluate(rows, current=prev, dt=fk.MAX_DT_S)
        except fk.FenceError as exc:
            problems.append(f"forgis.fk fence: {exc}")
            break
        for v in res["violations"]:
            if len(problems) < 8:
                problems.append(f"forgis.fk fence (batch from sample {s}): {v}")
        for r in res["rows"]:
            for k, (clr, m) in r["clearance"].items():
                if tight is None or clr - m < tight[0]:
                    tight = (clr - m, k)
        prev = rows[-1]
    cam1_min, mount_min, rim_min = (math.inf, "", -1), (math.inf, "", -1), None
    w3_max, gap, last_pts, at_end = 0.0, 0.0, None, {}
    for i, q in enumerate(Q):
        c = clearances(geo, q)
        if last_pts is not None:
            gap = max(gap, float(np.linalg.norm(c["points"] - last_pts, axis=1).max()))
        last_pts = c["points"]
        if c["cam1"][0] < cam1_min[0]:
            cam1_min = (*c["cam1"], i)
        if c["mount"][0] < mount_min[0]:
            mount_min = (*c["mount"], i)
        if c["rim"] is not None and (rim_min is None or c["rim"][0] < rim_min[0]):
            rim_min = (*c["rim"], i)
        w3_max = max(w3_max, c["w3_from_home_deg"])
        if i == len(Q) - 1:
            at_end = {k: c[k] for k in ("cam1", "mount", "rim")}
    slack = gap / 2
    if cam1_min[0] - slack < CAM1_KEEPOUT_M:
        problems.append(f"cam1 keep-out: {cam1_min[1]} {cam1_min[0]:.3f} m from cam1's lens at sample {cam1_min[2]}"
                        f" (needs >= {CAM1_KEEPOUT_M} m + {slack * 1000:.0f} mm sampling slack)")
    if mount_min[0] - slack <= 0.0:
        problems.append(f"cam1 mount column: {mount_min[1]} {'inside' if mount_min[0] <= 0 else 'within slack of'} "
                        f"|x - {geo.cam1.centre[0]:.3f}|, |y - {geo.cam1.centre[1]:.3f}| <= {MOUNT_BOX_HALF_XY_M} m, "
                        f"z <= {MOUNT_BOX_TOP_Z_M} m at sample {mount_min[2]}")
    if rim_min is not None and rim_min[0] - slack < RIM_CLEARANCE_M:
        problems.append(f"source-bin rim: {rim_min[1]} {rim_min[0] * 1000:+.0f} mm above the rim (z {geo.rim_z:.3f}) "
                        f"over the bin at sample {rim_min[2]} (needs >= {RIM_CLEARANCE_M * 1000:.0f} mm + "
                        f"{slack * 1000:.0f} mm sampling slack)")
    if w3_max > MAX_WRIST3_FROM_HOME_DEG:
        problems.append(f"wrist 3 goes {w3_max:.0f} deg from home's ({geo.home_w3_deg:+.1f}), max "
                        f"{MAX_WRIST3_FROM_HOME_DEG:g} (cable guard)")
    sc = check_self(geo, q_from, q_to, min(reading, MAX_MOVING_READING_M) if math.isfinite(reading)
                    else MAX_MOVING_READING_M)
    if sc.problem:
        problems.append(sc.problem)
    j = int(np.argmax(dq))
    return PathCheck(q_from=np.asarray(q_from, dtype=float), q_to=np.asarray(q_to, dtype=float), samples=len(Q),
                     max_joint_deg=float(dq[j]), max_joint=fk.JOINT_NAMES[j], gap_m=gap, fence_tightest=tight,
                     cam1_min=cam1_min, mount_min=mount_min, rim_min=rim_min, w3_max_deg=w3_max, self_check=sc,
                     problems=problems, at_end=at_end)


def describe_path(label: str, pc: PathCheck, speed: float) -> list[str]:
    rim = (f"rim >= {pc.rim_min[0] * 1000:+.0f} mm ({pc.rim_min[1]}) [>= {RIM_CLEARANCE_M * 1000:.0f}]"
           if pc.rim_min else "nothing over the bin")
    fence = (f"fence OK, tightest {pc.fence_tightest[1]} {pc.fence_tightest[0] * 1000:+.0f} mm over its margin"
             if pc.fence_tightest else "fence: no rows")
    lines = [f"   {label}: largest joint {pc.max_joint} {pc.max_joint_deg:.1f} deg = {pc.seconds(speed):.1f} s at "
             f"{speed:.2f} rad/s (+ ramps); {pc.samples} samples every <= {PATH_STEP_DEG} deg, points move <= "
             f"{pc.gap_m * 1000:.0f} mm between samples",
             f"      {fence} | cam1 >= {pc.cam1_min[0]:.3f} m ({pc.cam1_min[1]}) [>= {CAM1_KEEPOUT_M}] | mount column "
             f">= {pc.mount_min[0]:.3f} m ({pc.mount_min[1]}) [> 0] | {rim} | wrist 3 <= {pc.w3_max_deg:.0f} deg from "
             f"home [<= {MAX_WRIST3_FROM_HOME_DEG:g}]"]
    sc = pc.self_check
    if sc is not None:
        head = f"      self (gripper reading {sc.reading_m * 1000:.1f} mm = finger_joint {sc.finger_joint:.3f}): "
        if sc.min_m >= SELF_CAP_M:
            lines.append(head + f"nothing within {SELF_CAP_M * 1000:.0f} mm")
        else:
            lines.append(head + f"nearest {sc.part} - {sc.link} {'' if sc.min_exact else '>= '}"
                         f"{sc.min_m * 1000:.1f} mm at {sc.at:.0%} of the move, proven >= "
                         f"{sc.bound_m * 1000:.1f} mm all along [>= {SELF_CLEARANCE_M * 1000:.0f} + "
                         f"{TOOL_SAMPLE_EDGE_M / math.sqrt(3) * 1000:.1f}; {sc.evals} exact distances]")
    for p in pc.problems:
        lines.append(f"      PROBLEM: {p}")
    return lines


# ----- what cam1 should see -------------------------------------------------------------------------------------------

def tip_rise_m(actual_mm: float) -> float:
    """How much higher (toward the flange) the pink tips sit at this opening than closed (config/gripper.json)."""
    try:
        g = json.loads((ROOT / "config" / "gripper.json").read_text(encoding="utf-8"))
        pts = sorted((float(p["actual_mm"]), float(p["rise_m"])) for p in g["delta_w_m"])
        if pts[-1][0] < _tool.OPEN_TIP_GAP_M * 1000:   # measured to 67 mm; fully open: the 2F-140's ~23 mm
            pts.append((_tool.OPEN_TIP_GAP_M * 1000, _tool.FINGERTIP_MAX_RISE_M))
        return float(np.interp(actual_mm, [p[0] for p in pts], [p[1] for p in pts]))
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0


def expected_view(geo: Geometry, q, size: tuple[int, int] = (640, 480), opening_mm: float | None = None) -> dict:
    """Where the block face, fingertips and TCP land in cam1's UPRIGHT image of `size` at joint position q."""
    F = fk.link_frames(q)
    T0 = F["tool0"]
    x, y, z, p = T0[:3, 0], T0[:3, 1], T0[:3, 2], T0[:3, 3]
    face = p + BLOCK_FACE_FROM_TOOL0_M * z
    hx, hy = BLOCK_LONG_M / 2, BLOCK_SHORT_M / 2
    quad = np.array([face + hx * x + hy * y, face - hx * x + hy * y, face - hx * x - hy * y, face + hx * x - hy * y])
    w = BLOCK_LONG_M * 1000 if opening_mm is None else float(opening_mm)
    tip_z = _tool.FINGERTIP_FROM_TOOL0_M - tip_rise_m(w)
    out_x = (w / 2000 + TIP_HALF_THICK_M) * x
    tips = np.array([p + tip_z * z + out_x, p + tip_z * z - out_x])
    axis_tip = F["fingertips"][:3, 3]
    tcp = F["tcp"][:3, 3]
    pts = np.vstack([quad, face[None], tips, axis_tip[None], tcp[None]])
    uv, front = geo.cam1.project_upright(pts, size)
    q_uv = uv[:4]
    long_px = 0.5 * (np.linalg.norm(q_uv[0] - q_uv[1]) + np.linalg.norm(q_uv[2] - q_uv[3]))
    short_px = 0.5 * (np.linalg.norm(q_uv[1] - q_uv[2]) + np.linalg.norm(q_uv[3] - q_uv[0]))
    dist = float(np.linalg.norm(geo.cam1.centre - face))
    to_cam = (geo.cam1.centre - face) / dist
    f = geo.cam1.K(size)[0, 0]
    unc_px = f * (math.radians(geo.cam1.axis_unc_deg) + geo.cam1.centre_unc_m / dist)
    inside = bool(np.all(front) and np.all((uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0)
                                         & (uv[:, 1] < size[1])))
    return {
        "size": list(size), "quad_px": q_uv.round(1).tolist(), "face_centre_px": uv[4].round(1).tolist(),
        "tips_px": uv[5:7].round(1).tolist(), "axis_fingertip_px": uv[7].round(1).tolist(),
        "tcp_px": uv[8].round(1).tolist(), "long_side_px": round(float(long_px), 1),
        "short_side_px": round(float(short_px), 1),
        "quad_bbox_px": [round(float(np.ptp(q_uv[:, 0])), 1), round(float(np.ptp(q_uv[:, 1])), 1)],
        "px_per_mm": round(float(long_px / (BLOCK_LONG_M * 1000)), 3), "uncertainty_px": round(float(unc_px), 1),
        "face_centre_m": face.round(4).tolist(), "face_distance_m": round(dist, 4),
        "face_tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(z @ to_cam))))), 2),
        "tcp_m": tcp.round(4).tolist(), "in_frame": inside, "opening_mm": w,
    }


def describe_view(v: dict) -> str:
    w, h = v["size"]
    return (f"{w}x{h} upright: face centre ({v['face_centre_px'][0]:.0f}, {v['face_centre_px'][1]:.0f}), 60 mm side "
            f"{v['long_side_px']:.0f} px, 46.5 mm side {v['short_side_px']:.0f} px (quad bbox "
            f"{v['quad_bbox_px'][0]:.0f} x {v['quad_bbox_px'][1]:.0f} px, {v['px_per_mm']:.2f} px/mm), tips "
            f"({v['tips_px'][0][0]:.0f}, {v['tips_px'][0][1]:.0f}) / "
            f"({v['tips_px'][1][0]:.0f}, {v['tips_px'][1][1]:.0f}),"
            f" pose uncertainty ~+-{v['uncertainty_px']:.0f} px{'' if v['in_frame'] else ', NOT ALL IN FRAME'}")


# ----- the gripper ----------------------------------------------------------------------------------------------------

def gripper_calib():
    """config/gripper.json's width map, as FallbackPolicyRunner reads it (forgis.fallback_pick.GripperCalibration)."""
    from forgis.fallback_pick import GripperCalibration

    return GripperCalibration.load()


def preopen_command_m(g, actual_mm: float) -> float:
    """gripper_move width for actual_mm between the tips. config/gripper.json is calibrated up to 67 mm and its lookup
    clamps there; above it the last two points' slope, up to fully open (pickrim_bench's open_gripper_mm)."""
    tbl = sorted(getattr(g, "width_table", ()) or ())
    if len(tbl) < 2 or actual_mm <= tbl[-1][0]:
        return float(g.command_m_for_actual_mm(actual_mm))
    (x0, y0), (x1, y1) = tbl[-2], tbl[-1]
    return float(min(FULL_OPEN_COMMAND_M, y1 + (actual_mm - x1) * (y1 - y0) / max(1e-9, x1 - x0)))


def gripper_plan(g) -> dict:
    return {"preopen_mm": LONG_GRIP_PREOPEN_MM,
            "preopen_command_m": round(preopen_command_m(g, LONG_GRIP_PREOPEN_MM), 4),
            "open_force_n": OPEN_FORCE_N, "close_command_m": round(float(g.command_m_for_actual_mm(0.0)), 4),
            "close_force_n": GRIP_FORCE_N,
            "held_if_reading_above_m": round(float(g.reading_m_for_actual_mm(0.0)) + GRIP_STOP_MARGIN_M, 4)}


# ----- plan ---------------------------------------------------------------------------------------------------------

def plan_step(geo: Geometry, step: Step, speed: float, q_start=None) -> dict:
    """Everything about one step without a cell: the target, both paths checked, what cam1 should see."""
    q_t = geo.target(step)
    q_s = geo.q_source if q_start is None else np.asarray(q_start, dtype=float)
    out = check_path(geo, q_s, q_t)
    back = check_path(geo, q_t, geo.q_source)
    F = fk.link_frames(q_t)
    views = {s: expected_view(geo, q_t, s) for s in ((640, 480), (1024, 768))}
    problems = [f"out: {p}" for p in out.problems] + [f"back: {p}" for p in back.problems]
    face = np.asarray(views[(640, 480)]["face_centre_m"])
    if abs(views[(640, 480)]["face_distance_m"] - step.distance_m) > 0.005:
        problems.append(f"the block face is {views[(640, 480)]['face_distance_m']:.3f} m from cam1, not "
                        f"{step.distance_m} m: a wrong pose for this cam1.json?")
    if not views[(640, 480)]["in_frame"]:
        problems.append("the block face is not all inside cam1's frame")
    drop = bool(in_bin_footprint(geo, face[None, :2], -BIN_FOOTPRINT_PAD_M - 0.02)[0])
    open_self = self_distance(geo, q_t, geo.self_tool(0.0))    # for information: never moved like this
    return {"step": step, "q_target": q_t, "out": out, "back": back, "frames": F, "views": views,
            "drop_into_bin": drop, "problems": problems, "self_fully_open": open_self}


def print_plan_step(p: dict, speed: float, say: Callable[..., Any], g=None) -> None:
    step: Step = p["step"]
    F = p["frames"]
    T0 = F["tool0"]
    tcp = F["tcp"][:3, 3]
    v640 = p["views"][(640, 480)]
    say(f"\n== {step.name}: block face {step.distance_m:.2f} m from cam1's lens, "
        f"{'block handed over at source_above' if step.held else 'gripper untouched'} ({step.note})")
    say(f"   target joints deg {list(step.joints_deg)} -> TCP ({tcp[0]:.4f}, {tcp[1]:.4f}, {tcp[2]:.4f}) m; tool z "
        f"{np.round(T0[:3, 2], 3).tolist()} ({v640['face_tilt_deg']:.1f} deg off the line to the lens), jaw axis "
        f"(tool x) {np.round(T0[:3, 0], 3).tolist()}")
    say(f"   block face centre {v640['face_centre_m']} m, {v640['face_distance_m']:.3f} m from the lens; dropped, it "
        f"falls {'INTO the source bin' if p['drop_into_bin'] else 'onto the table / bin rim (outside the bin)'}")
    for line in describe_path("source_above -> target (move_j)", p["out"], speed):
        say(line)
    for line in describe_path("target -> source_above (move_j)", p["back"], speed):
        say(line)
    e = p["out"].at_end
    rim = f"{e['rim'][0] * 1000:+.0f} mm ({e['rim'][1]})" if e.get("rim") else "nothing over the bin"
    say(f"   at the target: cam1 >= {e['cam1'][0]:.3f} m ({e['cam1'][1]}), mount column >= {e['mount'][0]:.3f} m "
        f"({e['mount'][1]}), rim {rim}")
    d, part, link, exact = p["self_fully_open"]
    say(f"   (for comparison, the gripper FULLY OPEN at the target: {part or 'tool'} - {link or 'arm'} "
        f"{'' if exact else '>= '}{d * 1000:.1f} mm; live steps refuse a reading over "
        f"{MAX_MOVING_READING_M * 1000:.0f} mm)")
    for s in ((640, 480), (1024, 768)):
        say(f"   cam1 {describe_view(p['views'][s])}")
    if step.held and g is not None:
        gp = gripper_plan(g)
        say(f"   gripper: open to {gp['preopen_mm']:.0f} mm (command {gp['preopen_command_m']:.4f} m, "
            f"{gp['open_force_n']:.0f} N), Enter, close fully (command {gp['close_command_m']:.4f} m) at "
            f"{gp['close_force_n']:.0f} N, held if the reading > {gp['held_if_reading_above_m']:.4f} m; 'clear' before "
            f"any motion")
    say(f"   => {'OK' if not p['problems'] else 'REFUSED: ' + '; '.join(p['problems'])}")


def run_plan(speed: float, say: Callable[..., Any]) -> int:
    geo = load_geometry()
    c = geo.cam1
    say("cam1 present test - PLAN (no cell connection)")
    say(f"cam1 (config/calibration/cam1.json, fitted, not measured): lens centre {np.round(c.centre, 4).tolist()} m "
        f"(+-{c.centre_unc_m * 100:.1f} cm worst case), optical axis {np.round(c.axis, 3).tolist()} (+-"
        f"{c.axis_unc_deg:g} deg); raw K at 640x480, x1.6 for 1024x768; upright = raw rotated 180 deg")
    say(f"checks on every {PATH_STEP_DEG:g} deg sample of each move_j line: forgis.fk fence; cam1 keep-out >= "
        f"{CAM1_KEEPOUT_M} m (arm meshes, open gripper, cam2, held-block envelope); mount column |dx|,|dy| <= "
        f"{MOUNT_BOX_HALF_XY_M} m, z <= {MOUNT_BOX_TOP_Z_M} m empty; >= {RIM_CLEARANCE_M * 100:.0f} cm over the rim "
        f"(z {geo.rim_z:.3f}) over the bin footprint (+{BIN_FOOTPRINT_PAD_M * 100:.0f} cm); wrist 3 <= "
        f"{MAX_WRIST3_FROM_HOME_DEG:g} deg from home; no joint over {MAX_JOINT_TRAVEL_DEG:g} deg; and all along the "
        f"line (exact + bounded between samples) the tool, cam2 and a held block >= {SELF_CLEARANCE_M * 1000:.0f} mm "
        f"from the forearm, wrist 1, upper arm, shoulder and base, the gripper modelled at the widest it may be while "
        f"moving (reading {MAX_MOVING_READING_M * 1000:.0f} mm; live: as it reads)")
    say(f"before EVERY move_j and gripper_move (live) the cell is read again: ready, not moving, jogging off, the arm "
        f"within {RECHECK_TOL_DEG:g} deg of where its path was checked from (and at {START_POSE} for the first move "
        f"and every gripper move), the gripper within {READING_DRIFT_M * 1000:.0f} mm of the reading checked")
    say(f"start / end pose: {START_POSE} {np.round(np.degrees(geo.q_source), 2).tolist()} deg (live: the measured "
        f"position, within {AT_POSE_TOL_DEG} deg of it, is the line's start)")
    try:
        g = gripper_calib()
    except Exception as exc:  # the plan still shows the motion checks
        say(f"(gripper calibration unavailable: {exc})")
        g = None
    bad = []
    for step in STEPS.values():
        p = plan_step(geo, step, speed)
        print_plan_step(p, speed, say, g)
        if p["problems"]:
            bad.append(step.name)
    say("\nHANDOVER: the other program stopped and its block out of the gripper -> python scripts/go_home.py --pose "
        "source_above (not checked here: watch it) -> someone at the e-stop -> "
        "python scripts/cam1_present_test.py check --live -> a step with --live")
    say(f"\nPLAN: {'all steps pass every check' if not bad else 'REFUSED steps: ' + ', '.join(bad)}")
    return 0 if not bad else 2


# ----- live ---------------------------------------------------------------------------------------------------------

def _ask(ask: Callable[[str], str], prompt: str) -> str:
    try:
        return ask(prompt)
    except EOFError:
        raise Refused("no answer (input closed)") from None


def _position(st: dict, exc: type[Exception] = Refused) -> np.ndarray:
    q = np.asarray(st.get("position", []), dtype=float).reshape(-1)
    if q.shape != (6,) or not np.all(np.isfinite(q)):
        raise exc(f"the cell's position {st.get('position')!r} is not 6 finite joint values")
    return q


def _live_state(cell, exc: type[Exception] = Refused, when: str = "") -> dict:
    """cell.state() and jog_status(), read now: ready, not moving, a fresh state, jogging off; else exc."""
    st = cell.state()
    mode = st.get("mode")
    if mode != "ready":
        raise exc(f"{when}the arm is {mode!r}, not 'ready' (a protective / emergency stop, freedrive or powered off)")
    if st.get("moving"):
        raise exc(f"{when}the arm is moving: is another program still running?")
    age = st.get("age_s")
    if isinstance(age, (int, float)) and math.isfinite(age) and age > MAX_STATE_AGE_S:
        raise exc(f"{when}the cell's state is {age:.1f} s old (max {MAX_STATE_AGE_S:g}): the robot node isn't "
                  f"updating")
    try:
        jog = cell.jog_status()
    except Exception as e:  # fail closed: can't tell whether the pad drives the arm
        raise exc(f"{when}jog_status failed ({e}): can't confirm jogging is off") from None
    if jog.get("on"):
        raise exc(f"{when}jogging is on: turn it off (pad / cell.jog_stop()) first")
    return st


def gripper_reading(cell, exc: type[Exception] = Refused, when: str = "") -> float:
    """gripper_state()'s width (m), read now; exc if there is none."""
    gs = cell.gripper_state()
    try:
        r = float(gs.get("width"))
    except (AttributeError, TypeError, ValueError):
        raise exc(f"{when}gripper_state() has no width ({gs!r}): can't check the gripper") from None
    if not math.isfinite(r):
        raise exc(f"{when}gripper_state() width {r!r} is not a number")
    return r


def preconditions(cell, geo: Geometry, targets: list[np.ndarray], say: Callable[..., Any]) -> dict:
    """Read-only. Refused unless: ready, not moving, jogging off, at source_above (1 deg), wrist 3 inside the cable
    guard, targets inside the cell's live joint limits."""
    st = _live_state(cell)
    q = _position(st)
    err = np.degrees(np.abs(q - geo.q_source))
    j = int(np.argmax(err))
    if err[j] > AT_POSE_TOL_DEG:
        raise Refused(f"the arm is not at {START_POSE} ({fk.JOINT_NAMES[j]} {err[j]:.1f} deg off, max "
                      f"{AT_POSE_TOL_DEG:g}): run 'python scripts/go_home.py --pose {START_POSE}' first")
    w3 = abs(math.degrees(q[5]) - geo.home_w3_deg)
    if w3 > MAX_WRIST3_FROM_HOME_DEG:
        raise Refused(f"wrist 3 is {w3:.0f} deg from home's: unwind it first (cable guard, max "
                      f"{MAX_WRIST3_FROM_HOME_DEG:g})")
    caps = cell.capabilities()
    try:
        lo, hi = np.asarray(caps["joint_min"], dtype=float), np.asarray(caps["joint_max"], dtype=float)
    except (KeyError, TypeError, ValueError):
        raise Refused("capabilities() has no joint_min / joint_max: can't check the cell's joint limits") from None
    for t in [geo.q_source, *targets]:
        bad = np.flatnonzero((t < lo) | (t > hi))
        if len(bad):
            raise Refused(f"{fk.JOINT_NAMES[bad[0]]} {math.degrees(t[bad[0]]):.1f} deg is outside the cell's limits")
    say(f"  preconditions OK: ready, jogging off, at {START_POSE} (worst joint {err[j]:.2f} deg off), wrist 3 "
        f"{w3:.0f} deg from home")
    return st


def gate(cell, geo: Geometry, q_checked, what: str, *, at_source: bool, reading_checked: float | None = None,
         exc: type[Exception] = Refused) -> dict:
    """Re-read the cell RIGHT BEFORE sending `what` (a prompt may have waited for minutes, and another program may
    have woken up): nothing is sent (exc) unless it is ready, not moving, its state fresh, jogging off, every joint
    within RECHECK_TOL_DEG of q_checked (where the path / preconditions were checked from), at_source: within
    AT_POSE_TOL_DEG of source_above, and (reading_checked) the gripper reads within READING_DRIFT_M of what the path
    was checked with and no wider than MAX_MOVING_READING_M."""
    when = f"just before {what}: "
    st = _live_state(cell, exc, when)
    q = _position(st, exc)
    d = np.degrees(np.abs(q - np.asarray(q_checked, dtype=float)))
    j = int(np.argmax(d))
    if d[j] > RECHECK_TOL_DEG:
        raise exc(f"{when}the arm has moved since it was checked ({fk.JOINT_NAMES[j]} {d[j]:.2f} deg, max "
                  f"{RECHECK_TOL_DEG:g}): is another program driving it? Nothing sent")
    if at_source:
        err = np.degrees(np.abs(q - geo.q_source))
        if err.max() > AT_POSE_TOL_DEG:
            raise exc(f"{when}the arm is not at {START_POSE} ({fk.JOINT_NAMES[int(np.argmax(err))]} "
                      f"{err.max():.1f} deg off): nothing sent")
    if reading_checked is not None:
        r = gripper_reading(cell, exc, when)
        if abs(r - reading_checked) > READING_DRIFT_M or r > MAX_MOVING_READING_M:
            raise exc(f"{when}the gripper reads {r * 1000:.1f} mm, {reading_checked * 1000:.1f} mm when the path was "
                      f"checked (max {MAX_MOVING_READING_M * 1000:.0f}): nothing sent")
    return st


def _stop_after_ctrl_c(stop: Callable[[], Any], say: Callable[..., Any]) -> None:
    try:
        say(f"  Ctrl-C: {stop()}")
    except Exception as exc:
        say(f"  Ctrl-C: the stop failed ({exc}): USE THE E-STOP")


def move_j_checked(cell, geo: Geometry, q_target: np.ndarray, speed: float, label: str, say: Callable[..., Any], *,
                   q_checked, reading_checked: float, at_source: bool, exc: type[Exception] = Refused) -> dict:
    """gate() (exc if the arm / gripper isn't where the path was checked from), one move_j (Ctrl-C during it ->
    cell.stop()), then: ready and every joint within ARRIVE_TOL_DEG of the target, else MotionError (the caller sends
    nothing more)."""
    if not (0.0 < float(speed) <= MAX_SPEED):  # the cap is also enforced here, not only in main()
        raise exc(f"move_j speed {speed} rad/s refused: must be > 0 and <= {MAX_SPEED}")
    gate(cell, geo, q_checked, f"the move_j to {label}", at_source=at_source, reading_checked=reading_checked, exc=exc)
    say(f"  move_j -> {label} {np.round(np.degrees(q_target), 2).tolist()} deg at {speed:.2f} rad/s")
    t0, w0 = time.monotonic(), time.time()
    try:
        msg = cell.move_j([float(v) for v in q_target], speed=float(speed))
    except KeyboardInterrupt:
        _stop_after_ctrl_c(cell.stop, say)
        raise
    dur = time.monotonic() - t0
    st = cell.state()
    if st.get("mode") != "ready":
        raise MotionError(f"after the move to {label} the arm is {st.get('mode')!r}, not 'ready'")
    err = np.degrees(np.abs(_position(st, MotionError) - q_target))
    if err.max() > ARRIVE_TOL_DEG:
        raise MotionError(f"after the move to {label} {fk.JOINT_NAMES[int(np.argmax(err))]} is {err.max():.2f} deg "
                          f"off its target (max {ARRIVE_TOL_DEG})")
    say(f"  arrived at {label} in {dur:.1f} s ({msg})")
    return {"label": label, "message": str(msg), "started": w0, "duration_s": round(dur, 3), "state": _state_meta(st)}


def _gripper_move(cell, geo: Geometry, width: float, force: float, say: Callable[..., Any], *, q_checked,
                  what: str) -> Any:
    """gate() at source_above (every gripper move here happens there, never elsewhere), then gripper_move (Ctrl-C
    during it -> gripper_stop())."""
    gate(cell, geo, q_checked, what, at_source=True)
    say(f"  gripper_move({width:.4f} m, {force:.0f} N): {what}")
    try:
        return cell.gripper_move(float(width), float(force))
    except KeyboardInterrupt:
        _stop_after_ctrl_c(cell.gripper_stop, say)
        raise


def _state_meta(st: dict) -> dict:
    keep = ("mode", "moving", "stamp", "age_s", "position", "tcp_pose", "speed_scaling")
    out = {}
    for k in keep:
        if k in st:
            v = st[k]
            out[k] = [float(x) for x in v] if isinstance(v, (list, tuple, np.ndarray)) else v
    if "position" in out:
        out["position_deg"] = [round(math.degrees(x), 3) for x in out["position"]]
    return out


def confirm(ask: Callable[[str], str], step: Step, speed: float, seconds: float, extra: str = "") -> None:
    a = _ask(ask, f"\nLIVE step '{step.name}': move_j {START_POSE} -> block face {step.distance_m:.2f} m from cam1 and "
                  f"back, at {speed:.2f} rad/s (~{seconds:.0f} s each way).{extra}\nSomeone must be at the e-stop. "
                  f"Type 'yes' if someone is at the e-stop and you want to start: ")
    if a.strip().lower() != "yes":
        raise Refused("not confirmed with 'yes'")


def handover(cell, geo: Geometry, q0: np.ndarray, ask: Callable[[str], str], say: Callable[..., Any],
             sleep: Callable[[float], Any], keep_block: bool) -> dict:
    """At source_above (q0: where the preconditions found the arm; every gripper move re-checks it is still there):
    open, the operator hands the block over, Enter, close fully at GRIP_FORCE_N, check it stopped on something,
    'clear'. Refused (gripper opened again on a miss) with no arm motion otherwise."""
    g = gripper_calib()
    gp = gripper_plan(g)
    closed_reading = float(g.reading_m_for_actual_mm(0.0))
    rec: dict[str, Any] = {"plan": gp, "keep_block": keep_block}
    if keep_block:
        r = gripper_reading(cell)
        rec["reading_m"] = r
        if not r > closed_reading + GRIP_STOP_MARGIN_M:
            raise Refused(f"--keep-block: the gripper reads {r * 1000:.1f} mm, fully closed (nothing held)")
        if not r < float(g.reading_m_for_actual_mm(66.0)):
            raise Refused(f"--keep-block: the gripper reads {r * 1000:.1f} mm: open, not closed on a 60 mm block")
        say(f"  --keep-block: the gripper holds something, ~{g.actual_mm_for_reading_m(r):.1f} mm between the tips")
    else:
        _gripper_move(cell, geo, gp["preopen_command_m"], OPEN_FORCE_N, say, q_checked=q0,
                      what=f"opening the gripper to {LONG_GRIP_PREOPEN_MM:.0f} mm for the handover")
        sleep(0.3)
        w_open = float(cell.gripper_state().get("width") or math.nan)
        rec["open_reading_m"] = w_open
        a = _ask(ask, "  HAND OVER THE BLOCK: hold it between the open pink tips, the tips on its two SHORT ends (the "
                      "jaws close across its 60 mm length), the face to photograph DOWN, level with the tip ends, "
                      "centred; your fingers on its middle, away from the tips. Press Enter to close at "
                      f"{GRIP_FORCE_N:.0f} N (anything else + Enter: stop): ")
        if a.strip():
            raise Refused("handover stopped before closing: the gripper is open, nothing moved")
        try:
            res = _gripper_move(cell, geo, gp["close_command_m"], GRIP_FORCE_N, say, q_checked=q0,
                                what=f"closing the gripper on the block at {GRIP_FORCE_N:.0f} N")
        except Refused as e:
            raise Refused(f"{e}. The gripper is still OPEN: take the block back") from None
        rec["close_result"] = res if isinstance(res, (dict, str)) else str(res)
        sleep(0.5)
        r = float(cell.gripper_state().get("width") or 0.0)
        rec["reading_m"] = r
        stopped = r > closed_reading + GRIP_STOP_MARGIN_M
        closed = not math.isfinite(w_open) or r < w_open - STUCK_OPEN_MARGIN_M
        mm = g.actual_mm_for_reading_m(r)
        say(f"  closed: reading {r * 1000:.1f} mm (~{mm:.1f} mm between the tips; fully closed reads "
            f"{closed_reading * 1000:.1f}) -> {'stopped ON something' if stopped and closed else 'NOT HOLDING'}")
        if not (stopped and closed):
            _gripper_move(cell, geo, gp["preopen_command_m"], OPEN_FORCE_N, say, q_checked=q0,
                          what="opening the gripper again (nothing held)")
            raise Refused("the gripper " + ("closed all the way: no block" if not stopped else "did not close")
                          + "; opened again, nothing moved")
        if not 40.0 <= mm <= 70.0:
            say(f"  NOTE: ~{mm:.0f} mm is not a 60 mm long grip: the drawn quad assumes the long grip")
    a = _ask(ask, "  Hands clear of the gripper and the arm's path? Type 'clear' to move to the presenting pose: ")
    if a.strip().lower() != "clear":
        raise Refused("not confirmed 'clear': the block stays in the gripper at source_above (release --live opens it)")
    return rec


def _decode(jpeg: bytes):
    import cv2

    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


def draw_overlay(img, view: dict, title: str):
    """cam1's upright frame (already rotated) with the expected block face, tips and scale."""
    import cv2

    out = img.copy()
    s = max(1.0, out.shape[1] / 640.0)
    th = max(1, int(round(s)))
    quad = np.asarray(view["quad_px"], dtype=float)
    cv2.polylines(out, [np.round(quad).astype(np.int32)], True, (0, 255, 0), th, cv2.LINE_AA)
    c = np.asarray(view["face_centre_px"], dtype=float)
    cv2.drawMarker(out, tuple(int(round(v)) for v in c), (0, 255, 0), cv2.MARKER_CROSS, int(12 * s), th)
    cv2.circle(out, tuple(int(round(v)) for v in c), int(round(view["uncertainty_px"])), (0, 165, 255), th, cv2.LINE_AA)
    for t in view["tips_px"]:
        cv2.circle(out, tuple(int(round(v)) for v in t), int(4 * s), (255, 0, 255), -1, cv2.LINE_AA)
    cv2.drawMarker(out, tuple(int(round(v)) for v in view["axis_fingertip_px"]), (0, 0, 255), cv2.MARKER_TILTED_CROSS,
                   int(10 * s), th)
    # the 60 mm scale bar: as long as the quad's 60 mm edge (tool x) and parallel to it, beside the quad
    edge = quad[3] - quad[2]
    nrm = np.array([-edge[1], edge[0]]) / max(1e-9, float(np.linalg.norm(edge)))
    nrm = nrm if nrm[0] > 0 or (nrm[0] == 0 and nrm[1] > 0) else -nrm      # to the right (or down)
    off = nrm * (float(np.max((quad - c) @ nrm)) + 10 * s)
    pa, pb = c - edge / 2 + off, c + edge / 2 + off
    cv2.line(out, tuple(int(round(v)) for v in pa), tuple(int(round(v)) for v in pb), (0, 255, 255), th + 1,
             cv2.LINE_AA)
    label_at = (pa + pb) / 2 + 6 * s * nrm
    cv2.putText(out, f"60 mm = {view['long_side_px']:.0f} px", tuple(int(round(v)) for v in label_at),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4 * s, (0, 255, 255), th, cv2.LINE_AA)
    cv2.putText(out, title, (int(6 * s), int(16 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, (255, 255, 255), th,
                cv2.LINE_AA)
    cv2.putText(out, "green: expected block face; orange: pose uncertainty; magenta: tips; red: tool-axis tip",
                (int(6 * s), out.shape[0] - int(8 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * s, (255, 255, 255), th,
                cv2.LINE_AA)
    return out


def capture(cell, geo: Geometry, step: Step, q: np.ndarray, rec_dir: Path, sleep: Callable[[float], Any],
            say: Callable[..., Any], opening_mm: float | None) -> dict:
    """Settle, 3 x cam1 0.5 s apart, 1 x cam2; save raw JPEGs, upright overlays. No motion."""
    import cv2

    rec_dir.mkdir(parents=True, exist_ok=True)
    sleep(SETTLE_S)
    shots = []
    for i in range(CAM1_SHOTS):
        if i:
            sleep(CAM1_GAP_S)
        w0, t0 = time.time(), time.monotonic()
        jpeg = cell.image("cam1")
        lat = time.monotonic() - t0
        name = f"cam1_{i}.jpg"
        (rec_dir / name).write_bytes(jpeg)
        shots.append({"file": name, "requested": w0, "latency_s": round(lat, 3), "bytes": len(jpeg)})
    w0, t0 = time.time(), time.monotonic()
    jpeg2 = cell.image("cam2")
    lat2 = time.monotonic() - t0
    (rec_dir / "cam2.jpg").write_bytes(jpeg2)
    cam2 = {"file": "cam2.jpg", "requested": w0, "latency_s": round(lat2, 3), "bytes": len(jpeg2)}
    img = _decode(jpeg2)
    if img is not None:
        cam2["size"] = [int(img.shape[1]), int(img.shape[0])]
    views = {}
    for sh in shots:
        img = _decode((rec_dir / sh["file"]).read_bytes())
        if img is None:
            sh["error"] = "not a decodable JPEG"
            continue
        h, w = img.shape[:2]
        sh["size"] = [int(w), int(h)]
        if abs(h * 4 - w * 3) > 4:
            sh["error"] = f"{w}x{h} is not 4:3: no overlay (cam1.json is for 640x480 and its multiples)"
            continue
        key = f"{w}x{h}"
        if key not in views:
            views[key] = expected_view(geo, q, (w, h), opening_mm)
        up = cv2.rotate(img, cv2.ROTATE_180)
        name = sh["file"].replace(".jpg", "_upright_overlay.jpg")
        cv2.imwrite(str(rec_dir / name), draw_overlay(up, views[key], f"{step.name}: block face {step.distance_m:.2f} m"
                                                                     f" from cam1 (expected, fitted cam1)"))
        sh["overlay"] = name
    return {"cam1": shots, "cam2": cam2, "views": views}


def _write_meta(rec_dir: Path, meta: dict) -> None:
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)

    (rec_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=default), encoding="utf-8")


def _path_meta(pc: PathCheck) -> dict:
    sc = pc.self_check
    return {"from_deg": np.degrees(pc.q_from).round(3).tolist(), "samples": pc.samples,
            "max_joint_deg": pc.max_joint_deg, "gap_m": pc.gap_m, "cam1_min_m": pc.cam1_min[:2],
            "mount_min_m": pc.mount_min[:2], "rim_min_m": pc.rim_min[:2] if pc.rim_min else None,
            "fence_tightest": pc.fence_tightest,
            "self": None if sc is None else {"reading_m": sc.reading_m, "finger_joint": sc.finger_joint,
                                             "min_m": sc.min_m, "bound_m": sc.bound_m, "part": sc.part,
                                             "link": sc.link, "at": sc.at, "evals": sc.evals}}


def _rec_dir(out_root: Path, step: Step) -> Path:
    """data/cam1_present/<YYYYmmdd-HHMMSS>_<step>[_n]/, created now (before any motion: an unwritable folder must
    not leave the arm at the presenting pose)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rec_dir, n = out_root / f"{stamp}_{step.name}", 1
    while rec_dir.exists():
        n += 1
        rec_dir = out_root / f"{stamp}_{step.name}_{n}"
    try:
        rec_dir.mkdir(parents=True)
        (rec_dir / "meta.json").write_text("{}", encoding="utf-8")
    except OSError as exc:
        raise Refused(f"can't write the captures to {rec_dir} ({exc}): nothing sent") from None
    return rec_dir


def run_step(cell, step: Step, speed: float, *, ask: Callable[[str], str], say: Callable[..., Any],
             out_root: Path, sleep: Callable[[float], Any] = time.sleep, keep_block: bool = False) -> dict:
    geo = load_geometry()
    q_t = geo.target(step)
    st0 = preconditions(cell, geo, [q_t], say)
    q0 = _position(st0)
    # the gripper the paths are checked with: as it is (an empty step leaves it alone, --keep-block presents what it
    # holds), or the widest it may be while moving (a handover sets it; re-checked with the real reading after it)
    r0 = gripper_reading(cell)
    as_is = not step.held or keep_block
    if as_is and r0 > MAX_MOVING_READING_M:
        raise Refused(f"the gripper reads {r0 * 1000:.1f} mm: the arm never moves with it wider than "
                      f"{MAX_MOVING_READING_M * 1000:.0f} mm (fully open, its upper finger comes within ~2 cm of the "
                      f"forearm). Set it to {LONG_GRIP_PREOPEN_MM:.0f} mm first: 'python scripts/cam1_present_test.py "
                      f"release --live' (at {START_POSE}; keep hands away from the tips)")
    r_chk = r0 if as_is else MAX_MOVING_READING_M
    out_chk = check_path(geo, q0, q_t, gripper_reading_m=r_chk)
    back_chk = check_path(geo, q_t, geo.q_source, gripper_reading_m=r_chk)
    for line in describe_path("from here -> target", out_chk, speed) + describe_path("target -> source_above",
                                                                                    back_chk, speed):
        say(line)
    if not (out_chk.ok and back_chk.ok):
        raise Refused("a path check failed (above): nothing sent")
    extra = ""
    if step.held:
        extra = (" The block in the gripper is presented as is (--keep-block)." if keep_block else
                 f" The gripper OPENS first (to {LONG_GRIP_PREOPEN_MM:.0f} mm): if a block is in it, hold it.")
    confirm(ask, step, speed, out_chk.seconds(speed), extra)
    meta: dict[str, Any] = {"step": step.name, "distance_m": step.distance_m, "held": step.held, "speed_rad_s": speed,
                            "target_deg": list(step.joints_deg), "source_above_deg": load_pose_deg(START_POSE),
                            "started": time.time(), "state_before": _state_meta(st0), "gripper_reading_before_m": r0,
                            "cam1_json": str(CAM1_JSON)}
    if step.held:
        # every gripper move in the handover re-reads the arm first (gate): it must still be where it was checked
        meta["gripper"] = handover(cell, geo, q0, ask, say, sleep, keep_block)
        # after the operator's 'clear' (any time later): all preconditions again, the path from where the arm is now
        # with the gripper as it reads now
        st0 = preconditions(cell, geo, [q_t], say)
        q0 = _position(st0)
        r_chk = gripper_reading(cell)
        out_chk = check_path(geo, q0, q_t, gripper_reading_m=r_chk)
        back_chk = check_path(geo, q_t, geo.q_source, gripper_reading_m=r_chk)   # don't go where it can't come back
        if not (out_chk.ok and back_chk.ok):
            raise Refused("the path check after the handover failed (the block stays in the gripper: 'release --live' "
                          "opens it): " + "; ".join(out_chk.problems + back_chk.problems))
    meta["path_out"] = _path_meta(out_chk)
    rec_dir = _rec_dir(out_root, step)
    _write_meta(rec_dir, meta)
    # gate() inside: right before move_j, the arm must still be where out_chk started (0.1 deg) and at source_above,
    # ready, not moving, jogging off, the gripper reading as checked
    meta["move_out"] = move_j_checked(cell, geo, q_t, speed, f"presenting pose ({step.name})", say, q_checked=q0,
                                      reading_checked=r_chk, at_source=True)
    gs = cell.gripper_state()   # a read: where the tips are, for the overlay
    try:
        opening = float(gripper_calib().actual_mm_for_reading_m(float(gs.get("width"))))
        meta["gripper_at_capture"] = {"reading_m": float(gs.get("width")), "opening_mm": round(opening, 1)}
    except (TypeError, ValueError) as exc:  # no usable width: the overlay assumes the 60 mm long grip
        opening = None
        meta["gripper_at_capture"] = {"error": str(exc), "state": gs}
    st_t = cell.state()
    meta["state_at_target"] = _state_meta(st_t)
    meta["tcp_fk_at_target_m"] = fk.fk(_position(st_t, MotionError))[:3, 3].round(4).tolist()
    meta["captures"] = capture(cell, geo, step, _position(st_t, MotionError), rec_dir, sleep, say, opening)
    meta["expected_640"] = expected_view(geo, _position(st_t, MotionError), (640, 480), opening)
    _write_meta(rec_dir, meta)
    # back the same way, re-checked from where the arm really is with the gripper as it reads now; gate() again right
    # before the move_j
    st_t = _live_state(cell, MotionError, "at the presenting pose: ")
    q_back = _position(st_t, MotionError)
    r_back = gripper_reading(cell, MotionError, "at the presenting pose: ")
    back_chk = check_path(geo, q_back, geo.q_source, gripper_reading_m=r_back)
    if not back_chk.ok:
        raise MotionError("the return path check failed, NOT moving back (bring the arm back by hand / pendant): "
                          + "; ".join(back_chk.problems))
    meta["path_back"] = _path_meta(back_chk)
    meta["move_back"] = move_j_checked(cell, geo, geo.q_source, speed, START_POSE, say, q_checked=q_back,
                                       reading_checked=r_back, at_source=False, exc=MotionError)
    meta["finished"] = time.time()
    _write_meta(rec_dir, meta)
    sizes = sorted({tuple(s.get("size", ())) for s in meta["captures"]["cam1"] if s.get("size")})
    say(f"\n  saved {rec_dir}")
    for s in meta["captures"]["cam1"]:
        say(f"  cam1 {s['file']}: {s.get('size')} in {s['latency_s']:.2f} s{'  ' + s['error'] if 'error' in s else ''}")
    say(f"  cam2 {meta['captures']['cam2'].get('size')} in {meta['captures']['cam2']['latency_s']:.2f} s")
    for key, v in meta["captures"]["views"].items():
        say(f"  expected block face at {key}: 60 mm side {v['long_side_px']:.0f} px, quad {v['quad_bbox_px'][0]:.0f} x "
            f"{v['quad_bbox_px'][1]:.0f} px at ({v['face_centre_px'][0]:.0f}, {v['face_centre_px'][1]:.0f}) upright")
    if not sizes:
        say("  (no cam1 frame decoded)")
    if step.held:
        say("  The block is STILL IN THE GRIPPER at source_above. To release it: hold it, then "
            "'python scripts/cam1_present_test.py release --live' (opens only at source_above).")
    return meta


def run_release(cell, *, ask: Callable[[str], str], say: Callable[..., Any]) -> int:
    """At source_above only: set the gripper to the 74 mm pre-open (opens it on a held block; closes a wider one)."""
    geo = load_geometry()
    st = preconditions(cell, geo, [], say)
    q0 = _position(st)
    g = gripper_calib()
    gp = gripper_plan(g)
    r = gripper_reading(cell)
    say(f"  gripper reads {r * 1000:.1f} mm (~{g.actual_mm_for_reading_m(r):.1f} mm between the tips)")
    if r > gp["preopen_command_m"] + 0.003:
        prompt = (f"SET THE GRIPPER at {START_POSE}: it is open wider than {gp['preopen_mm']:.0f} mm; this CLOSES it "
                  f"to {gp['preopen_mm']:.0f} mm (keep your fingers away from the tips). Type 'yes' to close it to "
                  f"{gp['preopen_mm']:.0f} mm: ")
    else:
        prompt = (f"RELEASE at {START_POSE}: hold the block now (it falls when the gripper opens). Type 'yes' to open "
                  f"the gripper to {gp['preopen_mm']:.0f} mm: ")
    a = _ask(ask, prompt)
    if a.strip().lower() != "yes":
        raise Refused("not confirmed with 'yes': the gripper stays as it is")
    # re-read right before: still ready, jogging off, at source_above where it was checked
    _gripper_move(cell, geo, gp["preopen_command_m"], OPEN_FORCE_N, say, q_checked=q0,
                  what=f"setting the gripper to {gp['preopen_mm']:.0f} mm at {START_POSE}")
    say(f"  gripper set to {gp['preopen_mm']:.0f} mm")
    return 0


def run_check(cell, *, say: Callable[..., Any]) -> int:
    geo = load_geometry()
    st = preconditions(cell, geo, [geo.target(s) for s in STEPS.values()], say)
    q = _position(st)
    r = gripper_reading(cell)
    say(f"  gripper reads {r * 1000:.1f} mm" + ("" if r <= MAX_MOVING_READING_M else
        f": wider than {MAX_MOVING_READING_M * 1000:.0f} mm, the empty steps refuse until 'release --live' sets it to "
        f"{LONG_GRIP_PREOPEN_MM:.0f} mm"))
    bad = []
    seen: dict[tuple, tuple[bool, str]] = {}
    for step in STEPS.values():
        rr = MAX_MOVING_READING_M if step.held else r       # held: the handover sets the gripper
        key = (step.joints_deg, rr)
        if key not in seen:
            out = check_path(geo, q, geo.target(step), gripper_reading_m=rr)
            back = check_path(geo, geo.target(step), geo.q_source, gripper_reading_m=rr)
            ok = out.ok and back.ok
            sc = out.self_check
            selfs = "" if sc is None else f", self >= {sc.bound_m * 1000:.0f} mm (nearest {sc.min_m * 1000:.0f})"
            seen[key] = (ok, ("paths OK" + selfs) if ok else "REFUSED: " + "; ".join(out.problems + back.problems))
            say(f"  {step.name}: {seen[key][1]}")
        else:
            say(f"  {step.name}: {'paths OK' if seen[key][0] else 'REFUSED'} (same as above)")
        if not seen[key][0]:
            bad.append(step.name)
    say("CHECK: " + ("ready for every step (nothing was moved)" if not bad else "refused: " + ", ".join(bad)))
    return 0 if not bad else 2


RECOVERY = (f" If the arm is not at {START_POSE}: look at the arm and the pendant first. A stopped move_j stops ON "
            f"its joint-space line, and every line "
            f"here keeps the TCP above go_home's lift height: once the cause is clear, 'python scripts/go_home.py "
            f"--pose {START_POSE}' moves straight back along the rest of the checked line (no lift). A held block is "
            f"still in the gripper.")


def _default_connect():
    from forgis.cell import connect

    return connect()


def main(argv: list[str] | None = None, *, connect: Callable[[], Any] | None = None,
         ask: Callable[[str], str] = input, say: Callable[..., Any] = print, sleep: Callable[[float], Any] = time.sleep,
         out_root: Path | None = None) -> int:
    choices = [*OTHER_STEPS, *STEPS]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog="\n".join(__doc__.splitlines()[1:]),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", choices=choices, help="what to do (default: plan)")
    ap.add_argument("--step", dest="step_opt", choices=choices, help="the same, as an option")
    ap.add_argument("--live", action="store_true", help="talk to the cell (every step but plan needs it)")
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED,
                    help=f"move_j speed, rad/s (default {DEFAULT_SPEED}, refused above {MAX_SPEED})")
    ap.add_argument("--keep-block", action="store_true", help="held steps: present the block already in the gripper")
    ap.add_argument("--out", type=Path, default=None, help=f"captures go under this (default {OUT_ROOT})")
    args = ap.parse_args(argv)
    if args.step and args.step_opt and args.step != args.step_opt:
        ap.error(f"two steps given: {args.step} and {args.step_opt}")
    step = args.step_opt or args.step or "plan"
    if not (math.isfinite(args.speed) and 0 < args.speed <= MAX_SPEED):
        say(f"refused: --speed {args.speed} rad/s, must be in (0, {MAX_SPEED}]")
        return 2
    if step == "plan":
        try:
            return run_plan(args.speed, say)
        except Refused as exc:
            say(f"REFUSED: {exc}")
            return 2
    if not args.live:
        say(f"refused: '{step}' talks to the cell: add --live ('plan' needs no cell)")
        return 2
    if args.keep_block and not (step in STEPS and STEPS[step].held):
        say("refused: --keep-block is for the held steps")
        return 2
    try:
        cell = (connect or _default_connect)()
        if step == "check":
            return run_check(cell, say=say)
        if step == "release":
            return run_release(cell, ask=ask, say=say)
        run_step(cell, STEPS[step], args.speed, ask=ask, say=say, out_root=args.out or out_root or OUT_ROOT,
                 sleep=sleep, keep_block=args.keep_block)
        return 0
    except Refused as exc:
        say(f"REFUSED: {exc}")
        return 2
    except KeyboardInterrupt:
        say("Ctrl-C: nothing further sent." + RECOVERY)
        return 130
    except Exception as exc:  # the top level only: nothing below catches around a motion
        say(f"ERROR ({type(exc).__name__}): {exc}\n  nothing further sent." + RECOVERY)
        return 1


if __name__ == "__main__":
    sys.exit(main())
