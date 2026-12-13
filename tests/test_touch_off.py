"""scripts/touch_off.py with a fake cell and scripted keyboard input: rim (source-bin walls and wall top), pose, show's
READY checklist, and that what they write is what forgis.fallback_pick, forgis.cell.load_pose and forgis.fk read.
The fake arm's TCP is the cell's (0.240 m from the flange); the pink fingertips touch 32 mm further along the tool's z
(forgis/tool.py), so every touch here puts the TCP 32 mm (tool straight down) above what the tips touch.

Run:  venv/bin/python -m unittest tests.test_touch_off -v
Nothing here talks to the cell or touches config/: every file is in a temp folder (touch_off.FLOOR / GRIPPER and
forgis.cell.POSES are pointed there), and the fake cell fails the test on any command that would move the arm.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import forgis.cell as cellmod
from forgis import fk, tool
from forgis.fallback_pick import (BinFootprint, FallbackPolicyRunner, FloorConfig, GripperCalibration,
                                  quat_xyzw_to_rotmat)
from forgis.kit_state import RouteDecision

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("touch_off", ROOT / "scripts" / "touch_off.py")
t = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t)

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
HOME_DEG = [-90.0, -90.0, 90.0, -90.0, -90.0, 0.0]
LOW_DEG = [math.degrees(v) for v in (-1.5705550352679651, -1.5626538622057815, 2.34295899072756, -2.6177097759642542,
                                     -1.569327179585592, 0.00023293495178222656)]   # test_fk's sample_000: TCP z 0.079

# the cell in these tests: a moved, slightly tilted table at ~+41 mm, the source bin's floor 4 mm above it
TABLE_ABC = [0.002, -0.001, 0.0412]
BIN_ABC = [0.002, -0.001, 0.0452]
# the bin's true inner floor (walls at floor level) and its walls' slope (the default allowance)
BIN = {"x_min": -0.34, "x_max": 0.04, "y_min": 0.56, "y_max": 0.84}
# what rim saves for it: pulled in by the safety inset on every side
INSET = t.INSET_MM / 1000
SAVED = {"x_min": BIN["x_min"] + INSET, "x_max": BIN["x_max"] - INSET, "y_min": BIN["y_min"] + INSET,
         "y_max": BIN["y_max"] - INSET}
DEPTH = 0.125
UP = tool.FINGERTIP_BELOW_TCP_M                       # 0.032: TCP above the fingertips, tool straight down
CONTACT_HALF = (t.CONTACT_MM[0] / 2000, t.CONTACT_MM[1] / 2000)   # the block face's reach along / across the closing
FACE_UP = t.CONTACT_ABOVE_TIPS_M[0]                   # the touching face's bottom above the fingertips
WINDOW = t.fingertip_window(DEPTH)                    # the fingertip heights rim asks for on the walls (a few mm)
HEIGHTS = (WINDOW[1] - 0.0015, WINDOW[1] - 0.0005)    # two touches near its top, as rim says
TABLE_XY = ((-0.5, 0.45), (0.2, 0.45), (0.2, 0.95), (-0.5, 0.95), (-0.15, 0.7))
BIN_FLOOR_XY = ((-0.31, 0.59), (0.01, 0.59), (0.01, 0.81), (-0.31, 0.81), (-0.15, 0.7))   # ~3 cm in from the walls


def zf(abc, x, y):
    return abc[0] * x + abc[1] * y + abc[2]


def q_down(yaw_deg: float = 0.0, tilt_deg: float = 0.0) -> list[float]:
    """[qx, qy, qz, qw] of a tool pointing down, turned yaw about base z, tilted about the tool's x."""
    c, s = math.cos(math.radians(yaw_deg) / 2), math.sin(math.radians(yaw_deg) / 2)
    q = np.array([c, s, 0.0, 0.0])                       # Rz(yaw) * Rx(pi)
    if tilt_deg:
        a = math.radians(tilt_deg) / 2                    # then a turn about the tool's own x
        qx, qy, qz, qw = q
        bx, bw = math.sin(a), math.cos(a)
        q = np.array([qw * bx + qx * bw, qy * bw + qz * bx, qz * bw - qy * bx, qw * bw - qx * bx])
    return q.tolist()


def mat_to_quat(R) -> list[float]:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [x, y, z, w]


def fk_pose(joints_deg) -> list[float]:
    T = fk.fk(np.radians(joints_deg))
    return T[:3, 3].tolist() + mat_to_quat(T[:3, :3])


class FakeCell:
    """Answers like cell_api.Cell. Moving the arm (move_*, servo, jog) fails the test; freedrive and the gripper are
    logged."""

    def __init__(self, pose=None, joints_deg=HOME_DEG, mode="ready", width=0.0148):
        self.pose = list(pose or fk_pose(joints_deg))
        self.joints = [math.radians(v) for v in joints_deg]
        self.mode, self.fd, self.width = mode, False, width
        self.log: list[tuple] = []
        self.motions: list[str] = []
        self.state_calls = 0

    def state(self):
        self.state_calls += 1
        return {"velocity": [0.0] * 6, "tcp_pose": list(self.pose), "position": list(self.joints), "stamp": 1.0,
                "wrench": [0.0, 0.0, -2.0, 0.0, 0.0, 0.0], "mode": "freedrive" if self.fd else self.mode}

    def capabilities(self):
        return {"joint_names": JOINTS, "joint_min": [-2 * math.pi] * 6, "joint_max": [2 * math.pi] * 6}

    def freedrive(self, on):
        self.fd = on
        self.log.append(("freedrive", on))
        return "ok"

    def gripper_state(self):
        return {"width": self.width}

    def gripper_close(self):
        self.log.append(("gripper_close",))
        self.width = 0.0148
        return "closed"

    def gripper_move(self, w, force):
        self.log.append(("gripper_move", w))
        self.width = max(0.0148, w)
        return {"width": self.width}

    def stop(self):
        self.log.append(("stop",))
        return "stopped"

    def gripper_stop(self):
        self.log.append(("gripper_stop",))
        return "stopped"

    def _motion(self, name):
        self.motions.append(name)
        raise AssertionError(f"touch-off sent a motion command: {name}")

    def move_j(self, *a, **k):
        self._motion("move_j")

    def move_l(self, *a, **k):
        self._motion("move_l")

    def move_c(self, *a, **k):
        self._motion("move_c")

    def servo(self, *a, **k):
        self._motion("servo")

    def jog(self, *a, **k):
        self._motion("jog")

    def gripper_open(self, *a, **k):
        self._motion("gripper_open")


def tool_axes(q):
    """The tool's x and y in the base frame from [qx, qy, qz, qw], by fallback_pick's own quaternion code (not the
    script's)."""
    R = quat_xyzw_to_rotmat(*q)
    return R[:, 0], R[:, 1]


def wall_touches(bin_=BIN, turn_deg=0.0, yaw_deg=None, heights=HEIGHTS, floor_abc=BIN_ABC,
                 contact_half=CONTACT_HALF, draft_deg=t.DRAFT_DEG, inset=0.05, face_up=FACE_UP):
    """tcp_poses for 2 touches on each wall of a bin with these inner floor bounds, turned turn_deg about its centre,
    with walls sloping out draft_deg, touched with the closed fingertips' ends at these heights above the floor by the
    gripper's part face_up above them (a contact_half box: a vertical face meets an outward-sloping wall at its
    bottom) with the tool turned yaw_deg (None: as rim asks, the fingers closing toward each wall, a block's face
    against it). The TCP is UP above the tips."""
    cx, cy = (bin_["x_min"] + bin_["x_max"]) / 2, (bin_["y_min"] + bin_["y_max"]) / 2
    hu, hv = (bin_["x_max"] - bin_["x_min"]) / 2, (bin_["y_max"] - bin_["y_min"]) / 2
    th = math.radians(turn_deg)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    walls = []
    for normal_local, half, along_half in (((-1, 0), hu, hv), ((1, 0), hu, hv), ((0, -1), hv, hu), ((0, 1), hv, hu)):
        # tool x (closing) toward the wall: for the y walls (normal along y) the tool turned 90 deg from home's
        q = q_down((0.0 if normal_local[0] else 90.0) + turn_deg if yaw_deg is None else yaw_deg)
        tx, ty = tool_axes(q)
        nl = np.array(normal_local, float)
        al = np.array([-nl[1], nl[0]])
        pts = []
        for k, h in zip((-1, 1), heights):
            face_local = nl * (half + (h + face_up) * math.tan(math.radians(draft_deg))) + al * k * (along_half - inset)
            n = R @ nl
            face = np.array([cx, cy]) + R @ face_local
            reach = contact_half[0] * abs(n @ tx[:2]) + contact_half[1] * abs(n @ ty[:2])
            xy = face - reach * n
            pts.append([xy[0], xy[1], zf(floor_abc, *xy) + h + UP] + q)
        walls.append(pts)
    return walls


def rim_touches(bin_=BIN, depth=DEPTH, extra=(0.0, 0.002)):
    """tcp_poses with the fingertips on the rim top (depth above the bin floor): the TCP UP above it."""
    cx = (bin_["x_min"] + bin_["x_max"]) / 2
    return [[cx, bin_["y_min"] - 0.01, zf(BIN_ABC, cx, bin_["y_min"]) + depth + e + UP] + q_down() for e in extra]


def rim_top(rims):
    """The rim top rim saves for these touches: the fingertips' highest point."""
    return max(p[2] for p in rims) - UP


def floor_json(table=True, bin_floor=True, **extra) -> dict:
    d = {"_about": "test", "keep_me": {"anything": [1, 2, 3]}}
    if table:
        pts = [[x, y, zf(TABLE_ABC, x, y)] for x, y in TABLE_XY]
        d.update(table_plane_abc=TABLE_ABC, table_z_m=float(np.mean([p[2] for p in pts])),
                 table={"measured": "x", "points": pts})
    if bin_floor:
        pts = [[x, y, zf(BIN_ABC, x, y)] for x, y in BIN_FLOOR_XY]
        d.update(plane_abc=BIN_ABC, bin_floor_z_m=float(np.mean([p[2] for p in pts])),
                 bin_floor={"measured": "x", "points": pts})
    d.update(extra)
    return d


GRIPPER_JSON = {"measured": "x", "empty_close_m": 0.0148, "open_width_m": 0.1384,
                "width_map": [{"command_m": 0.045, "reading_m": 0.045, "actual_mm": 34.0},
                              {"command_m": 0.06, "reading_m": 0.06, "actual_mm": 51.0}],
                "delta_w_m": [{"actual_mm": 34.0, "rise_m": 0.0056}, {"actual_mm": 51.0, "rise_m": 0.0084}],
                "delta_by_reading": [{"reading_m": 0.045, "rise_m": 0.0056}, {"reading_m": 0.06, "rise_m": 0.0084}]}


class TouchOffCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "config").mkdir()
        self.floor_p = self.tmp / "config" / "floor.json"
        self.grip_p = self.tmp / "config" / "gripper.json"
        self.poses_p = self.tmp / "config" / "poses.json"
        # A fixed poses file, not a copy of the live config/poses.json: the live one changes whenever a real pose is
        # saved on the cell, and these tests assume only "home" at HOME_DEG.
        live_about = json.loads((ROOT / "config" / "poses.json").read_text(encoding="utf-8"))["_about"]
        self.poses_p.write_text(json.dumps({"_about": live_about,
                                            "home": {"joints_deg": HOME_DEG, "note": "test fixture"}}, indent=2) + "\n",
                                encoding="utf-8")
        for target, name, value in ((t, "FLOOR", self.floor_p), (t, "GRIPPER", self.grip_p), (t, "ROOT", self.tmp),
                                    (cellmod, "POSES", self.poses_p)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(t.time, "sleep", lambda s: None)
        p.start()
        self.addCleanup(p.stop)
        stamps = iter(range(10 ** 6))                     # every save its own time stamp, as with a person
        def stamp(n=None):
            n = next(stamps)
            return f"2026-12-12 {10 + n // 3600:02d}:{n // 60 % 60:02d}:{n % 60:02d} TEST"

        p = mock.patch.object(t, "now_local", stamp)
        p.start()
        self.addCleanup(p.stop)
        self.out = ""

    def write(self, path, data):
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def run_script(self, cell, answers, fn, *args, **kwargs):
        """fn(cell, ...) with input() answering from `answers`: a string, or (string, tcp_pose) to put the fake arm
        there first. Returns stdout; an unanswered prompt fails the test."""
        it = iter(answers)
        prompts = []

        def fake_input(prompt=""):
            try:
                a = next(it)
            except StopIteration:
                raise AssertionError(f"unexpected prompt {prompt!r}; output so far:\n{buf.getvalue()}") from None
            if isinstance(a, tuple):
                cell.pose = list(a[1])
                a = a[0]
            prompts.append(prompt)
            return a

        buf = io.StringIO()
        try:
            with mock.patch("builtins.input", fake_input), contextlib.redirect_stdout(buf):
                fn(cell, *args, **kwargs)
        finally:
            self.out = buf.getvalue()
        rest = list(it)
        self.assertEqual(rest, [], f"answers left over: {rest}\n{self.out}")
        self.assertEqual(cell.motions, [])
        self.assertFalse(cell.fd, "freedrive left on")
        return self.out

    @staticmethod
    def rim_answers(rims, walls, save=None):
        a = [""]                                          # Freedrive: Enter switches it on
        a += [("", p) for p in rims] + ["q"]
        for w in walls:
            a += [("", p) for p in w] + ["q"]
        if save is not None:
            a.append(save)
        return a


class RimTest(TouchOffCase):
    def check_footprint(self, expect, tol=0.0002):
        fc = FloorConfig.load(self.floor_p)
        sb = fc.source_bin
        self.assertIsInstance(sb, BinFootprint)
        self.assertTrue(sb.has_wall_top_z)
        for k, v in expect.items():
            self.assertAlmostEqual(getattr(sb, k), v, delta=tol, msg=k)
        return sb

    def test_axis_aligned_bin_footprint_exact(self):
        self.write(self.floor_p, floor_json())
        cell = FakeCell()
        rims, walls = rim_touches(), wall_touches()
        self.run_script(cell, self.rim_answers(rims, walls), t.rim)
        wall_top = rim_top(rims)                                          # the rim itself, not the TCP on it
        self.check_footprint({**SAVED, "wall_top_z_m": wall_top})
        data = json.loads(self.floor_p.read_text())
        for k in ("keep_me", "table_plane_abc", "table_z_m", "table", "plane_abc", "bin_floor_z_m", "bin_floor"):
            self.assertEqual(data[k], floor_json()[k], k)                 # nothing else lost or changed
        sb = data["source_bin"]
        self.assertIn("measured", sb)
        self.assertEqual(len(sb["rim_points"]), 2)
        self.assertEqual(sorted(sb["walls"]), ["x_max", "x_min", "y_max", "y_min"])
        raw = [tt["tcp"] for w in sb["walls"].values() for tt in w["touches"]]
        self.assertEqual(len(raw), 8)
        self.assertTrue(all(len(p) == 7 for p in raw))
        self.assertAlmostEqual(sb["turn_deg"], 0.0, places=3)
        self.assertTrue(all(v < 0.01 for v in sb["shrink_mm"].values()))
        self.assertEqual(sb["inset_mm"], t.INSET_MM)
        self.assertEqual(sb["bin_floor_measured"], "x")                 # the bin-floor touch-off it was made with
        self.assertAlmostEqual(sb["depth_m"], wall_top - zf(BIN_ABC, -0.15, 0.70), places=4)
        self.assertTrue(all(tt["reach_mm"] == t.CONTACT_MM[0] / 2 for w in sb["walls"].values() for tt in w["touches"]))
        self.assertEqual(sb["fingertip_from_tool0_m"], tool.FINGERTIP_FROM_TOOL0_M)
        self.assertAlmostEqual(sb["wall_top_z_m"], zf(BIN_ABC, -0.15, BIN["y_min"]) + DEPTH + 0.002, places=6)
        self.assertEqual(cell.log, [("freedrive", True), ("freedrive", False)])
        self.assertNotIn("WARNING", self.out)
        self.assertNotIn("PROBLEM", self.out)

    def test_walls_in_any_order_and_tool_turned_90_deg(self):
        self.write(self.floor_p, floor_json())
        walls = wall_touches(yaw_deg=90.0, heights=(0.025, 0.045))
        walls = [walls[2], walls[1], walls[3], walls[0]]
        self.run_script(FakeCell(), self.rim_answers(rim_touches(), walls), t.rim)
        self.check_footprint(SAVED)
        self.assertIn("WARNING: wall(s) x_min, x_max touched with the fingers' side toward the wall", self.out)
        sb = json.loads(self.floor_p.read_text())["source_bin"]
        self.assertAlmostEqual(sb["walls"]["x_min"]["touches"][0]["reach_mm"], t.CONTACT_MM[1] / 2, places=2)
        self.assertAlmostEqual(sb["walls"]["y_min"]["touches"][0]["reach_mm"], t.CONTACT_MM[0] / 2, places=2)

    def assert_inside_turned_bin(self, sb, turn_deg):
        cx, cy = (BIN["x_min"] + BIN["x_max"]) / 2, (BIN["y_min"] + BIN["y_max"]) / 2
        hu, hv = (BIN["x_max"] - BIN["x_min"]) / 2, (BIN["y_max"] - BIN["y_min"]) / 2
        th = math.radians(turn_deg)
        for x in (sb.x_min, sb.x_max):
            for y in (sb.y_min, sb.y_max):
                u = math.cos(th) * (x - cx) + math.sin(th) * (y - cy)
                v = -math.sin(th) * (x - cx) + math.cos(th) * (y - cy)
                self.assertLessEqual(abs(u), hu + 1e-5)
                self.assertLessEqual(abs(v), hv + 1e-5)

    def test_turned_bin_is_shrunk_inside_and_warned(self):
        self.write(self.floor_p, floor_json())
        self.run_script(FakeCell(), self.rim_answers(rim_touches(), wall_touches(turn_deg=5.0)), t.rim)
        self.assertIn("WARNING: the bin is turned +5.0 deg", self.out)
        sb = FloorConfig.load(self.floor_p).source_bin
        self.assert_inside_turned_bin(sb, 5.0)
        rec = json.loads(self.floor_p.read_text())["source_bin"]
        self.assertAlmostEqual(rec["turn_deg"], 5.0, places=2)
        # x walls shrink by about half the bin's y length * tan(turn), y walls by half its x length * tan(turn)
        hv = (BIN["y_max"] - BIN["y_min"]) / 2
        hu = (BIN["x_max"] - BIN["x_min"]) / 2
        self.assertAlmostEqual(rec["shrink_mm"]["x_min"], hv * math.tan(math.radians(5)) * 1000, delta=1.5)
        self.assertAlmostEqual(rec["shrink_mm"]["y_min"], hu * math.tan(math.radians(5)) * 1000, delta=1.5)

    def test_slightly_turned_bin_no_warning_still_inside(self):
        self.write(self.floor_p, floor_json())
        self.run_script(FakeCell(), self.rim_answers(rim_touches(), wall_touches(turn_deg=-1.0)), t.rim)
        self.assertNotIn("WARNING", self.out)
        self.assert_inside_turned_bin(FloorConfig.load(self.floor_p).source_bin, -1.0)

    def test_needs_bin_plane_first(self):
        self.write(self.floor_p, floor_json(bin_floor=False))
        cell = FakeCell()
        with self.assertRaises(SystemExit) as cm:
            self.run_script(cell, [], t.rim)
        self.assertIn("touch_off.py bin", str(cm.exception))
        self.assertEqual(cell.log, [])

    def test_implausible_depth_asks_before_saving(self):
        before = floor_json()
        self.write(self.floor_p, before)
        rims = rim_touches(depth=0.30)
        with self.assertRaises(SystemExit):
            self.run_script(FakeCell(), self.rim_answers(rims, wall_touches(), save="n"), t.rim)
        self.assertIn("PROBLEM: the wall top is 30", self.out)
        self.assertEqual(json.loads(self.floor_p.read_text()), before)
        self.run_script(FakeCell(), self.rim_answers(rims, wall_touches(), save="y"), t.rim)
        self.assertIsNotNone(FloorConfig.load(self.floor_p).source_bin)

    def test_moved_bin_flags_bin_floor_points_outside(self):
        self.write(self.floor_p, floor_json())
        moved = {k: v + 0.06 for k, v in BIN.items()}
        with self.assertRaises(SystemExit):
            self.run_script(FakeCell(), self.rim_answers(rim_touches(moved), wall_touches(moved), save=""), t.rim)
        self.assertIn("bin-floor touch points", self.out)
        self.assertNotIn("source_bin", json.loads(self.floor_p.read_text()))

    def test_walls_that_cannot_be_told_apart_save_nothing(self):
        self.write(self.floor_p, floor_json())
        w = wall_touches()
        with self.assertRaises(SystemExit) as cm:
            self.run_script(FakeCell(), self.rim_answers(rim_touches(), [w[0], w[1], w[0], w[1]]), t.rim)
        self.assertIn("2 and 2", str(cm.exception))
        self.assertNotIn("source_bin", json.loads(self.floor_p.read_text()))

    def test_wall_needs_two_points_apart(self):
        self.write(self.floor_p, floor_json())
        w = wall_touches()
        answers = [""] + [("", p) for p in rim_touches()] + ["q"]
        answers += [("", w[0][0]), "q", ("", w[0][1]), "q"]          # q after 1 point: asked for another
        for wall in w[1:]:
            answers += [("", p) for p in wall] + ["q"]
        self.run_script(FakeCell(), answers, t.rim)
        self.assertIn("need 2+ points >= 10 cm apart", self.out)
        self.check_footprint(SAVED)

    def test_opens_gripper_never_closes_without_yes(self):
        self.write(self.floor_p, floor_json())
        cell = FakeCell(width=0.06)
        with self.assertRaises(SystemExit):
            self.run_script(cell, ["n"], t.rim)
        self.assertEqual(cell.log, [])

    def test_pure_footprint_matches_custom_contact_and_draft(self):
        walls = wall_touches(contact_half=(0.010, 0.012), draft_deg=0.0, heights=(0.03, 0.04))
        fp = t.bin_footprint([p[:3] for p in rim_touches()], walls, BIN_ABC, contact_mm=(20.0, 24.0), draft_deg=0.0,
                             inset_mm=0.0)
        for k, v in BIN.items():
            self.assertAlmostEqual(fp[k], v, places=5)
        self.assertAlmostEqual(fp["wall_top_z_m"], rim_top(rim_touches()), places=9)   # [x y z]: tool taken as down
        fp = t.bin_footprint([p[:3] for p in rim_touches()], walls, BIN_ABC, contact_mm=(20.0, 24.0), draft_deg=0.0,
                             inset_mm=3.0)
        self.assertAlmostEqual(fp["x_min"], BIN["x_min"] + 0.003, places=5)
        self.assertAlmostEqual(fp["y_max"], BIN["y_max"] - 0.003, places=5)


class PoseTest(TouchOffCase):
    def rim_floor(self, wall_top=0.17):
        d = floor_json()
        d["source_bin"] = {**BIN, "wall_top_z_m": wall_top}
        self.write(self.floor_p, d)

    def poses(self):
        return json.loads(self.poses_p.read_text())

    def test_saves_joints_load_pose_reads_them(self):
        self.rim_floor()
        before = self.poses()
        cell = FakeCell(joints_deg=[-80.0, -90.0, 90.0, -90.0, -90.0, 0.0])
        self.run_script(cell, ["", ""], t.pose, "source_above")
        self.assertEqual(cell.log, [("freedrive", True), ("freedrive", False)])
        self.assertEqual(cellmod.load_pose("source_above"), [-80.0, -90.0, 90.0, -90.0, -90.0, 0.0])
        p = self.poses()
        self.assertEqual(p["home"], before["home"])
        self.assertEqual(p["_about"], before["_about"])
        self.assertEqual(set(p["source_above"]), set(p["home"]))           # same schema as home
        note = p["source_above"]["note"]
        self.assertIn("TCP (", note)
        self.assertRegex(note, r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")
        self.assertIn(f"needs >= {0.170 + 0.12 + UP:.3f} m (source-bin wall top 0.170 + 0.12 + fingertips {UP:.3f}): "
                      "ok", self.out)

    def test_here_takes_the_pose_without_freedrive(self):
        self.rim_floor()
        cell = FakeCell()
        self.run_script(cell, [], t.pose, "kit_above", here=True)
        self.assertEqual(cell.log, [])
        self.assertEqual(cellmod.load_pose("kit_above"), HOME_DEG)

    def test_cancel_saves_nothing(self):
        self.rim_floor()
        before = self.poses_p.read_text()
        self.run_script(FakeCell(), ["", "q"], t.pose, "kit_above")
        self.assertEqual(self.poses_p.read_text(), before)

    def test_bad_names_refused_before_anything(self):
        self.rim_floor()
        for name in ("_secret", "Source_above", "source1", "", "source-above", "kit above", "_"):
            cell = FakeCell()
            with self.assertRaises(SystemExit, msg=name):
                self.run_script(cell, [], t.pose, name, here=True)
            self.assertEqual(cell.state_calls, 0, name)

    def test_existing_needs_force(self):
        self.rim_floor()
        self.run_script(FakeCell(), [], t.pose, "reject_above", here=True)
        cell = FakeCell(joints_deg=[-100.0, -90.0, 90.0, -90.0, -90.0, 0.0])
        with self.assertRaises(SystemExit) as cm:
            self.run_script(cell, [], t.pose, "reject_above", here=True)
        self.assertIn("--force", str(cm.exception))
        self.assertEqual(cellmod.load_pose("reject_above"), HOME_DEG)
        self.run_script(cell, [], t.pose, "reject_above", force=True, here=True)
        self.assertEqual(cellmod.load_pose("reject_above")[0], -100.0)

    def test_home_needs_force_home(self):
        self.rim_floor()
        cell = FakeCell(joints_deg=[-91.0, -90.0, 90.0, -90.0, -90.0, 0.0])
        with self.assertRaises(SystemExit) as cm:
            self.run_script(cell, [], t.pose, "home", force=True, here=True)
        self.assertIn("--force-home", str(cm.exception))
        self.assertEqual(cellmod.load_pose("home"), HOME_DEG)
        self.run_script(cell, [], t.pose, "home", force_home=True, here=True)
        self.assertEqual(cellmod.load_pose("home")[0], -91.0)

    def test_above_too_low_refused(self):
        self.rim_floor(wall_top=0.40)                    # home's TCP (z ~0.46) is < 0.40 + 0.12 + 0.032
        before = self.poses_p.read_text()
        with self.assertRaises(SystemExit) as cm:
            self.run_script(FakeCell(), [], t.pose, "source_above", here=True)
        self.assertIn("too low", str(cm.exception))
        self.assertIn("TOO LOW", self.out)
        self.assertEqual(self.poses_p.read_text(), before)

    def test_above_tilted_refused(self):
        self.rim_floor()
        pose = [-0.19, 0.68, 0.46] + q_down(0.0, tilt_deg=15.0)
        self.assertAlmostEqual(t.tool_tilt_deg(pose[3:]), 15.0, places=3)
        with self.assertRaises(SystemExit) as cm:
            self.run_script(FakeCell(pose=pose), [], t.pose, "source_above", here=True)
        self.assertIn("tilted 15.0", str(cm.exception))

    def test_other_names_not_height_checked(self):
        self.rim_floor(wall_top=0.40)
        self.run_script(FakeCell(), [], t.pose, "survey", here=True)
        self.assertEqual(cellmod.load_pose("survey"), HOME_DEG)

    def test_without_rim_uses_table_plus_025(self):
        self.write(self.floor_p, floor_json(bin_floor=False))
        x, y = -0.19, 0.68
        need = zf(TABLE_ABC, x, y) + 0.25 + UP                 # the fingertips 0.25 over the table
        with self.assertRaises(SystemExit):
            self.run_script(FakeCell(pose=[x, y, need - 0.002] + q_down()), [], t.pose, "kit_above", here=True)
        self.run_script(FakeCell(pose=[x, y, need + 0.002] + q_down()), [], t.pose, "kit_above", here=True)
        self.assertIn(f"(table 0.040 + 0.25 + fingertips {UP:.3f}): ok", self.out)

    def test_above_without_any_floor_refused(self):
        cell = FakeCell()
        with self.assertRaises(SystemExit) as cm:
            self.run_script(cell, [], t.pose, "kit_above", here=True)
        self.assertIn("board_plane.py table", str(cm.exception))
        self.assertEqual(cell.state_calls, 0)

    def test_arm_not_ready_refused(self):
        self.rim_floor()
        with self.assertRaises(SystemExit) as cm:
            self.run_script(FakeCell(mode="protective_stop"), [], t.pose, "kit_above", here=True)
        self.assertIn("protective_stop", str(cm.exception))


class LiveGateTest(TouchOffCase):
    """The full set, as touch_off writes it, passes fallback_pick's gate; each piece missing is refused."""

    POSES = {"source_above": [-80.0, -90.0, 90.0, -90.0, -90.0, 0.0],
             "kit_above": [-100.0, -90.0, 90.0, -90.0, -90.0, 0.0],
             "reject_above": [-95.0, -90.0, 90.0, -90.0, -90.0, 0.0]}

    def full_set(self):
        """table + bin floor written directly, rim and poses through touch_off, gripper.json as touch_off writes it."""
        self.write(self.floor_p, floor_json())
        self.run_script(FakeCell(), self.rim_answers(rim_touches(), wall_touches()), t.rim)
        self.write(self.grip_p, GRIPPER_JSON)
        for name, j in self.POSES.items():
            self.run_script(FakeCell(joints_deg=j), [], t.pose, name, here=True)

    def gate(self):
        return FallbackPolicyRunner(cell=None, floor=FloorConfig.load(self.floor_p),
                                    gripper_calib=GripperCalibration.load(self.grip_p))._require_live_calibration()

    def readiness(self):
        return t.readiness()

    def test_full_set_ready(self):
        self.full_set()
        self.assertIsNone(self.gate())
        for name, j in self.POSES.items():
            self.assertEqual(cellmod.load_pose(name), j)
        ready, items = self.readiness()
        self.assertTrue(ready, items)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertTrue(t.show())
        self.assertIn("\nREADY", buf.getvalue())
        self.assertIn("staging_above", buf.getvalue())                  # optional, shown as such
        self.assertIn("[  opt  ] pose staging_above", buf.getvalue())

    def assert_refused(self, fragment):
        msg = self.gate()
        self.assertIsNotNone(msg)
        self.assertTrue(msg.startswith("refused live fallback: "), msg)
        self.assertIn(fragment, msg)
        ready, items = self.readiness()
        self.assertFalse(ready)
        self.assertIn(("MISSING", f"fallback_pick live gate (_require_live_calibration): {msg}"), items)

    def edit_floor(self, fn):
        d = json.loads(self.floor_p.read_text())
        fn(d)
        self.write(self.floor_p, d)

    def test_each_floor_piece_missing_is_refused(self):
        cases = [
            ("table_z_m", lambda d: [d.pop(k) for k in ("table_plane_abc", "table_z_m", "table")]),
            ("plane_abc", lambda d: d.pop("plane_abc")),
            ("plane_abc", lambda d: [d.pop(k) for k in ("plane_abc", "bin_floor_z_m", "bin_floor")]),
            ("bin_floor_z_m", lambda d: [d.pop(k) for k in ("bin_floor_z_m", "bin_floor")]),
            ("source_bin XY bounds", lambda d: d.pop("source_bin")),
            ("source_bin XY bounds", lambda d: d["source_bin"].pop("y_max")),
            ("wall_top_z_m", lambda d: d["source_bin"].pop("wall_top_z_m")),
        ]
        for i, (fragment, fn) in enumerate(cases):
            with self.subTest(i=i, missing=fragment):
                self.full_set_once()
                self.edit_floor(fn)
                self.assert_refused(fragment)

    def full_set_once(self):
        if not hasattr(self, "_saved"):
            self.full_set()
            self._saved = {p: p.read_text() for p in (self.floor_p, self.grip_p, self.poses_p)}
        for p, text in self._saved.items():
            p.write_text(text)

    def test_no_floor_json_refused(self):
        self.full_set()
        self.floor_p.unlink()
        self.assert_refused("config/floor.json not loaded")

    def test_no_gripper_json_refused(self):
        self.full_set()
        self.grip_p.unlink()
        self.assert_refused("config/gripper.json not loaded")

    def test_each_pose_missing_is_refused_without_moving(self):
        self.full_set()
        saved = self.poses_p.read_text()
        for name, decision in (("source_above", None), ("kit_above", RouteDecision.KIT),
                               ("reject_above", RouteDecision.REJECT)):
            with self.subTest(name):
                p = json.loads(saved)
                p.pop(name)
                self.poses_p.write_text(json.dumps(p))
                self.assertIsNone(self.gate())                 # the gate itself doesn't look at poses ...
                ready, items = self.readiness()
                self.assertFalse(ready)
                self.assertTrue(any(s == "MISSING" and f"pose {name}" in txt for s, txt in items), items)
                cell = FakeCell()                              # ... the stages refuse before moving
                runner = FallbackPolicyRunner(cell=cell, floor=FloorConfig.load(self.floor_p),
                                              gripper_calib=GripperCalibration.load(self.grip_p))
                if decision is None:
                    res = runner.run_stage1("pick", threading.Event())
                else:
                    runner._target_xyz = np.array([-0.15, 0.70, 0.06])
                    res = runner.run_stage2("pick", decision, threading.Event())
                self.assertFalse(res.ok)
                self.assertIn(f"no pose {name!r}", res.reason)
                self.assertEqual(cell.motions, [])

    def test_pose_lower_than_rim_clearance_not_ready(self):
        self.full_set()
        p = json.loads(self.poses_p.read_text())
        p["kit_above"]["joints_deg"] = [round(v, 3) for v in LOW_DEG]
        self.poses_p.write_text(json.dumps(p))
        ready, items = self.readiness()
        self.assertFalse(ready)
        self.assertTrue(any(s == "MISSING" and "pose kit_above" in txt for s, txt in items), items)

    def test_gripper_without_ruler_widths_not_ready(self):
        self.full_set()
        g = dict(GRIPPER_JSON)
        g["width_map"] = []
        self.write(self.grip_p, g)
        ready, items = self.readiness()
        self.assertFalse(ready)
        self.assertTrue(any(s == "MISSING" and "by ruler" in txt for s, txt in items), items)


class ShowTest(TouchOffCase):
    def test_show_with_nothing_measured_is_not_ready(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(t.show(raw=True))
        out = buf.getvalue()
        self.assertIn("config/floor.json: (none yet)", out)
        self.assertIn("[MISSING] fallback_pick live gate (_require_live_calibration): refused live fallback: "
                      "config/floor.json not loaded", out)
        self.assertTrue(out.rstrip().endswith("NOT READY"))

    def test_main_show_never_connects(self):
        with mock.patch.object(t, "connect", side_effect=AssertionError("show connected to the cell")), \
                mock.patch("sys.argv", ["touch_off.py", "show"]), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(t.main(), 0)

    def test_main_pose_needs_a_name_before_connecting(self):
        with mock.patch.object(t, "connect", side_effect=AssertionError("connected")), \
                mock.patch("sys.argv", ["touch_off.py", "pose"]), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                t.main()


class FkStillWorksTest(TouchOffCase):
    def test_fk_fence_reads_floor_json_with_source_bin_the_same(self):
        self.write(self.floor_p, floor_json())
        self.run_script(FakeCell(), self.rim_answers(rim_touches(), wall_touches()), t.rim)
        with_bin = json.loads(self.floor_p.read_text())
        self.assertIn("source_bin", with_bin)
        without = {k: v for k, v in with_bin.items() if k != "source_bin"}
        self.assertEqual(fk.load_floor(self.floor_p), fk.load_floor(without))
        rows = np.radians([HOME_DEG, [-89.0, -90.0, 90.0, -90.0, -90.0, 0.0]])
        a = fk.check_batch(rows, current=np.radians(HOME_DEG), floor=self.floor_p)
        b = fk.check_batch(rows, current=np.radians(HOME_DEG), floor=without)
        self.assertTrue(a[0], a)
        self.assertEqual(a, b)
        low = np.radians([LOW_DEG])
        self.assertEqual(fk.check_batch(low, floor=self.floor_p), fk.check_batch(low, floor=without))


class ExistingFlowsTest(TouchOffCase):
    def test_table_bin_gripper_rim_poses_end_to_end_ready(self):
        cell = FakeCell()
        table = [[x, y, zf(TABLE_ABC, x, y) + UP] + q_down() for x, y in TABLE_XY]      # the tips on the table
        self.run_script(cell, [""] + [("", p) for p in table] + ["q"], t.surface, "table", 5)
        self.assertIn("supersedes", self.out)
        floor_pts = [[x, y, zf(BIN_ABC, x, y) + UP] + q_down() for x, y in BIN_FLOOR_XY]
        self.run_script(cell, [""] + [("", p) for p in floor_pts] + ["q"], t.surface, "bin", 5)
        saved = json.loads(self.floor_p.read_text())
        np.testing.assert_allclose(saved["table_plane_abc"], TABLE_ABC, atol=1e-9)     # the surface, not the TCP
        np.testing.assert_allclose(saved["plane_abc"], BIN_ABC, atol=1e-9)
        self.assertIn("touch_off", saved["table"]["method"])
        self.assertEqual(saved["bin_floor"]["fingertip_from_tool0_m"], tool.FINGERTIP_FROM_TOOL0_M)
        self.run_script(cell, self.rim_answers(rim_touches(), wall_touches()), t.rim)
        self.assertIn("source_bin (walls, rim) is from", self.run_script(
            cell, [""] + [("", p) for p in floor_pts] + ["q"], t.surface, "bin", 5))
        stale = [txt for s, txt in t.readiness()[1] if s == "MISSING" and "source_bin was made with" in txt]
        self.assertEqual(len(stale), 1, t.readiness()[1])     # bin rerun after rim: rim must be rerun too
        self.run_script(cell, self.rim_answers(rim_touches(), wall_touches()), t.rim)
        self.assertFalse(any("source_bin was made with" in txt for _, txt in t.readiness()[1]))
        rise = lambda w: 0.023 * (w - 0.0148) / (0.1384 - 0.0148)  # noqa: E731
        answers = []
        for w, gap in ((0.0148, "0"), (0.045, "34"), (0.06, "51")):
            x, y = -0.15, 0.45
            answers += ["", gap, "", ("", [x, y, zf(TABLE_ABC, x, y) - rise(w) + UP] + q_down())]
        self.run_script(cell, answers, t.gripper, [0.0148, 0.045, 0.06])
        g = json.loads(self.grip_p.read_text())
        for e in g["delta_by_reading"]:
            self.assertAlmostEqual(e["rise_m"], rise(e["reading_m"]), places=9)
        self.assertEqual(g["fingertip_below_tcp_m"], UP)
        for name, j in LiveGateTest.POSES.items():
            self.run_script(FakeCell(joints_deg=j), ["", ""], t.pose, name)
        fc = FloorConfig.load(self.floor_p)
        self.assertTrue(fc.has_table_z and fc.has_plane_abc and fc.source_bin.has_wall_top_z)
        for k, v in SAVED.items():
            self.assertAlmostEqual(getattr(fc.source_bin, k), v, delta=0.0002)
        ready, items = t.readiness()
        self.assertTrue(ready, items)
        self.assertTrue(all(e[0] in ("freedrive", "gripper_move") for e in cell.log), cell.log)


class FingertipGeometryTest(TouchOffCase):
    """The fingertip correction against an independent model: the TCP is inside the wall by the fingertips' reach,
    so each touch moves OUT to the wall, never past it unless the real fingertips are smaller than assumed."""

    def test_tool_axes_match_fallback_pick_quaternion_code(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            q = rng.normal(size=4)
            tx, ty = t.tool_xy_axes(q)
            rx, ry = tool_axes(q / np.linalg.norm(q))
            np.testing.assert_allclose(tx, rx, atol=1e-12)
            np.testing.assert_allclose(ty, ry, atol=1e-12)
        tx, ty = t.tool_xy_axes(fk_pose(HOME_DEG)[3:])             # at home the fingers close along base x
        self.assertGreater(tx[0], 0.99)
        self.assertLess(ty[1], -0.99)

    def fp(self, walls, **kw):
        kw.setdefault("inset_mm", 0.0)
        return t.bin_footprint([p[:3] for p in rim_touches()], walls, BIN_ABC, **kw)

    def outside_mm(self, fp, turn_deg=0.0):
        """How far the rectangle's worst corner is outside the true (turned) floor, mm (negative: inside)."""
        cx, cy = (BIN["x_min"] + BIN["x_max"]) / 2, (BIN["y_min"] + BIN["y_max"]) / 2
        hu, hv = (BIN["x_max"] - BIN["x_min"]) / 2, (BIN["y_max"] - BIN["y_min"]) / 2
        th = math.radians(turn_deg)
        worst = -1e9
        for x in (fp["x_min"], fp["x_max"]):
            for y in (fp["y_min"], fp["y_max"]):
                u = math.cos(th) * (x - cx) + math.sin(th) * (y - cy)
                v = -math.sin(th) * (x - cx) + math.cos(th) * (y - cy)
                worst = max(worst, abs(u) - hu, abs(v) - hv)
        return worst * 1000

    def test_correction_moves_each_touch_out_to_the_wall(self):
        walls = wall_touches(draft_deg=0.0)
        raw = {"x_min": min(p[0] for p in walls[0]), "x_max": max(p[0] for p in walls[1]),
               "y_min": min(p[1] for p in walls[2]), "y_max": max(p[1] for p in walls[3])}
        fp = self.fp(walls, draft_deg=0.0)
        half_w = t.CONTACT_MM[0] / 2000                               # a block's face toward every wall
        for k, sign in (("x_min", -1), ("x_max", 1), ("y_min", -1), ("y_max", 1)):
            self.assertAlmostEqual(fp[k] - raw[k], sign * half_w, places=6, msg=k)   # outward, by the reach
            self.assertAlmostEqual(fp[k], BIN[k], places=6, msg=k)

    def test_real_contact_bigger_than_assumed_stays_inside_smaller_goes_out(self):
        assumed = CONTACT_HALF[0]                                    # 35 mm: under the photos' 36-40 mm
        self.assertLessEqual(assumed, 0.036)
        self.assertEqual(assumed, tool.FINGER_BLOCK_OUTER_MIN_M)
        for d_mm in (2.5, 0.0, -1.5):
            true_half, expect_out_mm = (assumed + d_mm / 1000, 0.0077), -d_mm
            fp = self.fp(wall_touches(contact_half=true_half))
            self.assertAlmostEqual(self.outside_mm(fp), expect_out_mm, places=3, msg=true_half)
            fp = self.fp(wall_touches(contact_half=true_half), inset_mm=t.INSET_MM)
            self.assertLessEqual(self.outside_mm(fp), expect_out_mm - t.INSET_MM + 1e-6)

    def test_steeper_assumed_slope_is_inside(self):
        # walls really vertical, 5 deg assumed: the touches are pulled in, so the rectangle is inside
        fp = self.fp(wall_touches(draft_deg=0.0, heights=(0.04, 0.04)))      # the face's bottom 40 + 66 mm up
        self.assertAlmostEqual(self.outside_mm(fp), -(40 + FACE_UP * 1000) * math.tan(math.radians(t.DRAFT_DEG)),
                               places=3)

    def test_turned_bin_any_wrist_turn_never_outside(self):
        for turn in (-6.0, -2.0, -0.5, 0.0, 1.0, 3.0, 6.0):
            for yaw in (None, 0.0, 30.0, 45.0, 90.0, 180.0, -60.0):
                for heights in ((0.02, 0.02), (0.025, 0.055)):
                    with self.subTest(turn=turn, yaw=yaw, heights=heights):
                        fp = self.fp(wall_touches(turn_deg=turn, yaw_deg=yaw, heights=heights))
                        self.assertLessEqual(self.outside_mm(fp, turn), 0.001)        # 1 um
                        fp = self.fp(wall_touches(turn_deg=turn, yaw_deg=yaw, heights=heights), inset_mm=t.INSET_MM)
                        self.assertLessEqual(self.outside_mm(fp, turn), -t.INSET_MM + 0.001)

    def test_fingers_side_toward_wall_warned(self):
        self.write(self.floor_p, floor_json())
        self.run_script(FakeCell(), self.rim_answers(rim_touches(), wall_touches(yaw_deg=0.0)), t.rim)
        self.assertIn("WARNING: wall(s) y_min, y_max touched with the fingers' side toward the wall", self.out)
        self.assertNotIn("WARNING: wall(s) x_", self.out)

    def test_turned_bin_floor_points_in_its_corners_not_flagged(self):
        th = math.radians(4.0)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        cx, cy = (BIN["x_min"] + BIN["x_max"]) / 2, (BIN["y_min"] + BIN["y_max"]) / 2
        hu, hv = (BIN["x_max"] - BIN["x_min"]) / 2 - 0.02, (BIN["y_max"] - BIN["y_min"]) / 2 - 0.02
        pts = [np.array([cx, cy]) + R @ np.array([su * hu, sv * hv]) for su in (-1, 1) for sv in (-1, 1)]
        d = floor_json()
        d["bin_floor"]["points"] = [[float(p[0]), float(p[1]), zf(BIN_ABC, *p)] for p in pts]
        self.write(self.floor_p, d)
        self.run_script(FakeCell(), self.rim_answers(rim_touches(), wall_touches(turn_deg=4.0)), t.rim)
        self.assertNotIn("PROBLEM", self.out)                      # corners 2 cm in: inside the walls
        sb = FloorConfig.load(self.floor_p).source_bin
        self.assertTrue(any(not (sb.x_min <= p[0] <= sb.x_max and sb.y_min <= p[1] <= sb.y_max) for p in pts))
        items = dict((txt, st) for st, txt in t.readiness()[1])
        self.assertEqual(items["the bin-floor touch points lie inside the source bin's walls (else the bin moved "
                               "between `bin` and `rim`)"], "ok")

    def test_one_wall_twice_its_opposite_never_is_refused(self):
        self.write(self.floor_p, floor_json())
        w = wall_touches()
        with self.assertRaises(SystemExit) as cm:
            self.run_script(FakeCell(), self.rim_answers(rim_touches(), [w[0], w[2], w[0], w[3]]), t.rim)
        self.assertIn("touched twice", str(cm.exception))
        self.assertNotIn("source_bin", json.loads(self.floor_p.read_text()))


BOARD_PLANE_REC = {"measured": "2026-12-12 13:45:38 GMT", "method": "charuco board photos (scripts/board_plane.py)",
                   "points": [[x, y, zf(TABLE_ABC, x, y)] for x, y in TABLE_XY]}


class PinkFingertipTest(TouchOffCase):
    """The pink fingertips end 0.272 m from the flange, 32 mm past the cell's TCP: touches are converted to them, the
    walls are touched with the rigid aluminium blocks, and board_plane.py's camera planes are not overwritten."""

    POSES = LiveGateTest.POSES

    def test_tip_point_is_the_fk_fingertips(self):
        for joints in (HOME_DEG, LOW_DEG):                           # straight down, and tilted 15 deg
            pose = fk_pose(joints)
            np.testing.assert_allclose(t.tip_point(pose), fk.link_frames(np.radians(joints))["fingertips"][:3, 3],
                                       atol=1e-9)
        np.testing.assert_allclose(t.tip_point([0.1, 0.6, 0.3] + q_down()), [0.1, 0.6, 0.3 - UP], atol=1e-12)
        np.testing.assert_allclose(t.tip_point([0.1, 0.6, 0.3]), [0.1, 0.6, 0.3 - UP], atol=1e-12)

    def test_block_face_over_the_rim_is_a_problem(self):
        before = floor_json()
        self.write(self.floor_p, before)
        lo, hi = t.fingertip_window(DEPTH)
        self.assertAlmostEqual(lo, DEPTH - tool.OUTER_FINGERS_ABOVE_TIPS_M + t.OUTER_OVER_RIM_M, places=9)
        self.assertAlmostEqual(hi, DEPTH - FACE_UP - t.FACE_UNDER_RIM_M, places=9)
        self.assertLess(lo, hi)                                      # a window, if only a few mm
        walls = wall_touches(heights=(0.065, 0.065))                 # blocks' faces 133 mm up: over a 127 mm rim
        with self.assertRaises(SystemExit):
            self.run_script(FakeCell(), self.rim_answers(rim_touches(), walls, save="n"), t.rim)
        self.assertIn("PROBLEM: wall(s) x_min, x_max, y_min, y_max: the fingertips were so high", self.out)
        self.assertIn("too HIGH: the block's face is not under the rim", self.out)
        self.assertEqual(json.loads(self.floor_p.read_text()), before)

    def test_outer_fingers_under_the_rim_warned(self):
        self.write(self.floor_p, floor_json())
        self.run_script(FakeCell(), self.rim_answers(rim_touches(), wall_touches(heights=(0.015, 0.018))), t.rim)
        self.assertIn(f"2F-140's outer fingers ({tool.OUTER_FINGERS_FROM_AXIS_M * 1000:.0f} mm out", self.out)
        too_far_in_mm = (tool.OUTER_FINGERS_FROM_AXIS_M - tool.FINGER_BLOCK_OUTER_MIN_M) * 1000   # 58 - 35
        self.assertIn(f"up to ~{too_far_in_mm:.0f} mm too far in", self.out)
        self.assertIn("low: the outer fingers may be under the rim (safe, costs room)", self.out)
        lo, hi = t.fingertip_window(DEPTH + 0.002)                   # rim_touches' highest point: 127 mm
        self.assertIn(f"127 mm above the bin floor: touch the walls with the fingertips' ends {lo * 1000:.0f}-"
                      f"{hi * 1000:.0f} mm above the floor, as near {hi * 1000:.0f} as you can", self.out)
        self.assertNotIn("PROBLEM", self.out)
        self.check_inside(FloorConfig.load(self.floor_p).source_bin)

    def check_inside(self, sb):
        for k in ("x_min", "y_min"):
            self.assertGreaterEqual(getattr(sb, k), BIN[k] - 1e-6)
        for k in ("x_max", "y_max"):
            self.assertLessEqual(getattr(sb, k), BIN[k] + 1e-6)

    def test_squashed_soft_tips_would_put_the_wall_out_blocks_do_not(self):
        # why the walls are touched with the blocks: a soft tip squashed 2 mm reaches 2 mm less than assumed, which
        # puts the wall 2 mm OUT; a rigid block bigger than its CAD only puts it in
        fp = t.bin_footprint(rim_touches(), wall_touches(contact_half=(0.003, 0.0077)), BIN_ABC,
                             contact_mm=(10.0, 15.4), inset_mm=0.0)
        self.assertGreater(fp["x_max"] - BIN["x_max"], 0.0019)
        fp = t.bin_footprint(rim_touches(), wall_touches(contact_half=(0.0450, 0.0077)), BIN_ABC, inset_mm=0.0)
        self.assertLess(fp["x_max"], BIN["x_max"])

    def test_board_plane_table_and_bin_not_overwritten_without_force(self):
        d = floor_json()
        d["table"] = dict(BOARD_PLANE_REC)
        d["bin_floor"] = dict(d["bin_floor"], method="charuco board photos (scripts/board_plane.py)")
        self.write(self.floor_p, d)
        before = self.floor_p.read_text()
        for kind in ("table", "bin"):
            cell = FakeCell(width=0.06)
            with self.assertRaises(SystemExit) as cm:
                self.run_script(cell, [], t.surface, kind, 5)
            self.assertIn("scripts/board_plane.py", str(cm.exception))
            self.assertIn("--force", str(cm.exception))
            self.assertEqual((cell.log, cell.state_calls), ([], 0), kind)     # no gripper, no freedrive, no state
            self.assertEqual(self.floor_p.read_text(), before)
        table = [[x, y, zf(TABLE_ABC, x, y) + UP + 0.001] + q_down() for x, y in TABLE_XY]
        self.run_script(FakeCell(), [""] + [("", p) for p in table] + ["q"], t.surface, "table", 5, force=True)
        saved = json.loads(self.floor_p.read_text())
        self.assertAlmostEqual(saved["table_plane_abc"][2], TABLE_ABC[2] + 0.001, places=9)
        self.assertIn("touch_off", saved["table"]["method"])
        self.assertEqual(saved["bin_floor"]["method"], "charuco board photos (scripts/board_plane.py)")   # kept

    def test_main_table_refuses_a_board_plane_plane_before_connecting(self):
        d = floor_json()
        d["table"] = dict(BOARD_PLANE_REC)
        self.write(self.floor_p, d)
        with mock.patch.object(t, "_stdin_is_terminal", lambda: True), \
                mock.patch.object(t, "connect", side_effect=AssertionError("connected")), \
                mock.patch("sys.argv", ["touch_off.py", "table"]), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                t.main()
        self.assertIn("not overwritten", str(cm.exception))
        with mock.patch.object(t, "_stdin_is_terminal", lambda: True), \
                mock.patch.object(t, "connect", side_effect=RuntimeError("connect reached")), \
                mock.patch("sys.argv", ["touch_off.py", "bin"]), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "connect reached"):    # the bin floor here is from touches
                t.main()

    def test_tips_reports_the_fingertip_length_and_saves_nothing(self):
        d = floor_json()
        d["table"] = dict(BOARD_PLANE_REC)
        self.write(self.floor_p, d)
        before = self.floor_p.read_text()
        touches = [[x, y, zf(TABLE_ABC, x, y) + 0.0305] + q_down() for x, y in TABLE_XY[:3]]  # tips really 0.2705
        cell = FakeCell()
        self.run_script(cell, [""] + [("", p) for p in touches] + ["q"], t.tips, 3)
        self.assertIn("fingertips 270.5 mm from the flange (spread 0.0 mm over 3 touches, longest 270.5)", self.out)
        self.assertIn(f"{(0.2705 - tool.FINGERTIP_FROM_TOOL0_M) * 1000:+.1f} mm off", self.out)
        self.assertIn("a LOWER bound: the soft tips squash", self.out)
        self.assertIn("Round UP", self.out)
        self.assertEqual(self.floor_p.read_text(), before)
        self.assertEqual(cell.log, [("freedrive", True), ("freedrive", False)])
        tilted = [[-0.15, 0.7, 0.3] + q_down(0.0, tilt_deg=8.0)]
        tip = t.tip_point(tilted[0])
        plane = [0.0, 0.0, float(tip[2])]                             # a plane through the 0.272 tips, tool tilted
        self.assertAlmostEqual(t.implied_fingertip_m(tilted[0], plane), tool.FINGERTIP_FROM_TOOL0_M, places=9)

    def test_tips_needs_a_camera_table(self):
        self.write(self.floor_p, floor_json())                        # table from touches
        cell = FakeCell()
        with self.assertRaises(SystemExit) as cm:
            self.run_script(cell, [], t.tips, 3)
        self.assertIn("board_plane.py table", str(cm.exception))
        self.assertEqual(cell.log, [])

    def test_source_bin_from_before_the_correction_is_not_ready(self):
        LiveGateTest.full_set(self)
        self.assertTrue(t.readiness()[0], t.readiness()[1])
        d = json.loads(self.floor_p.read_text())
        d["source_bin"].pop("fingertip_from_tool0_m")
        self.write(self.floor_p, d)
        ready, items = t.readiness()
        self.assertFalse(ready)
        self.assertTrue(any(st == "MISSING" and "TCP heights" in txt for st, txt in items), items)


class FakeCellStops(FakeCell):
    """freedrive(False) interrupted (Ctrl-C) the first `interrupts` times, or failing with `fail`."""

    def __init__(self, interrupts=0, fail=None, on_raises=None, **kw):
        super().__init__(**kw)
        self.interrupts, self.fail, self.on_raises = interrupts, fail, on_raises

    def freedrive(self, on):
        self.log.append(("freedrive", on))
        if on:
            self.fd = True
            if self.on_raises:
                raise self.on_raises
            return "ok"
        if self.interrupts:
            self.interrupts -= 1
            raise KeyboardInterrupt
        if self.fail:
            raise self.fail
        self.fd = False
        return "ok"


class FreedriveSafetyTest(TouchOffCase):
    def run_raw(self, cell, answers, fn, *args):
        """Like run_script, but returns the exception and doesn't insist on freedrive being off."""
        it = iter(answers)
        eofs = []

        def fake_input(prompt=""):
            a = next(it, EOFError)
            if a is EOFError:
                eofs.append(prompt)
                if len(eofs) > 3:                                   # (it used to loop forever here)
                    raise AssertionError(f"kept asking after the input ended: {prompt!r}")
                raise EOFError
            if isinstance(a, tuple):
                cell.pose = list(a[1])
                a = a[0]
            return a

        err = io.StringIO()
        with mock.patch("builtins.input", fake_input), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(err):
            try:
                fn(cell, *args)
            except BaseException as e:  # noqa: BLE001
                return e, err.getvalue()
        return None, err.getvalue()

    def test_input_ending_with_freedrive_on_stops_and_switches_off(self):
        cell = FakeCell()
        table = [[x, y, zf(TABLE_ABC, x, y)] + q_down() for x, y in TABLE_XY[:2]]
        e, _ = self.run_raw(cell, [""] + [("", p) for p in table], t.surface, "table", 5)   # then stdin ends
        self.assertIsInstance(e, SystemExit)
        self.assertIn("no keyboard input", str(e))
        self.assertEqual(cell.log, [("freedrive", True), ("freedrive", False)])
        self.assertFalse(self.floor_p.exists())

    def test_input_ending_at_the_freedrive_prompt_never_switches_on(self):
        for fn, args in ((t.surface, ("bin", 5)), (t.pose, ("kit_above",))):
            self.write(self.floor_p, floor_json())
            cell = FakeCell()
            e, _ = self.run_raw(cell, [], fn, *args)
            self.assertIsInstance(e, SystemExit)
            self.assertEqual(cell.log, [], fn)

    def test_q_at_the_freedrive_prompt_cancels(self):
        self.write(self.floor_p, floor_json())
        cell = FakeCell()
        e, _ = self.run_raw(cell, ["q"], t.rim)
        self.assertIn("cancelled", str(e))
        self.assertEqual(cell.log, [])

    def test_ctrl_c_while_switching_off_is_retried_and_still_stops(self):
        cell = FakeCellStops(interrupts=2)
        e, err = self.run_raw(cell, [""], t.surface, "table", 5)
        self.assertFalse(cell.fd)
        self.assertEqual(cell.log, [("freedrive", True)] + [("freedrive", False)] * 3)
        self.assertIsInstance(e, SystemExit)                        # the input ending, not swallowed

        cell = FakeCellStops(interrupts=1)
        with mock.patch("builtins.input", lambda p="": ""), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):              # Ctrl-C during a clean exit still stops
                with t.Freedrive(cell):
                    pass
        self.assertFalse(cell.fd)

    def test_ctrl_c_during_switching_on_switches_off(self):
        for exc in (KeyboardInterrupt(), t.CellError("no answer")):
            cell = FakeCellStops(on_raises=exc)
            e, _ = self.run_raw(cell, [""], t.surface, "table", 5)
            self.assertIs(type(e), type(exc))
            self.assertFalse(cell.fd)
            self.assertEqual(cell.log, [("freedrive", True), ("freedrive", False)])

    def test_switching_off_failing_says_pendant(self):
        cell = FakeCellStops(fail=TimeoutError("no answer in 30 s"))
        e, err = self.run_raw(cell, [""], t.surface, "table", 5)
        self.assertIsInstance(e, SystemExit)
        self.assertIn("COULD NOT SWITCH FREEDRIVE OFF", err)
        self.assertIn("pendant", err)

    def test_main_refuses_without_a_terminal_before_connecting(self):
        for argv in (["table"], ["bin"], ["rim"], ["gripper"], ["pose", "kit_above"]):
            with self.subTest(argv), mock.patch.object(t, "_stdin_is_terminal", lambda: False), \
                    mock.patch.object(t, "connect", side_effect=AssertionError("connected")), \
                    mock.patch("sys.argv", ["touch_off.py"] + argv), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    t.main()
                self.assertIn("not a terminal", err.getvalue())
        with mock.patch.object(t, "_stdin_is_terminal", lambda: False), \
                mock.patch.object(t, "connect", side_effect=RuntimeError("connect reached")), \
                mock.patch("sys.argv", ["touch_off.py", "pose", "kit_above", "--here"]):
            with self.assertRaisesRegex(RuntimeError, "connect reached"):  # --here waits for nobody: allowed
                t.main()

    CHILD = r"""
import importlib.util, sys
from pathlib import Path
root, tmp, log = Path(sys.argv[1]), Path(sys.argv[2]), open(sys.argv[3], "a", buffering=1)
spec = importlib.util.spec_from_file_location("touch_off", root / "scripts" / "touch_off.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
t.FLOOR, t.GRIPPER, t.ROOT = tmp / "floor.json", tmp / "gripper.json", tmp

class Cell:
    fd = False
    def state(self):
        return {"velocity": [0.0] * 6, "tcp_pose": [-0.15, 0.7, 0.1, 1.0, 0.0, 0.0, 0.0], "position": [0.0] * 6,
                "stamp": 0.0, "wrench": [0.0] * 6, "mode": "freedrive" if self.fd else "ready"}
    def freedrive(self, on):
        self.fd = on
        log.write(f"freedrive {on}\n")
        return "ok"
    def gripper_state(self):
        return {"width": 0.0148}
    def __getattr__(self, name):
        log.write(f"FORBIDDEN {name}\n")
        raise AssertionError(name)

t.connect = lambda **k: Cell()
sys.argv = ["touch_off.py", "table"]
sys.exit(t.main())
"""

    def run_child(self, stop):
        """touch_off.py table in a child process on a pseudo-terminal with a fake cell: Enter switches freedrive on,
        then stop(proc, master_fd) ends it. Returns the child's freedrive calls."""
        log = self.tmp / "child.log"
        master, slave = os.openpty()
        proc = None
        try:
            proc = subprocess.Popen([sys.executable, "-c", self.CHILD, str(ROOT), str(self.tmp), str(log)],
                                    stdin=slave, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.close(slave)
            os.write(master, b"\n")
            deadline = time.monotonic() + 20
            while "freedrive True" not in (log.read_text() if log.exists() else ""):
                self.assertIsNone(proc.poll(), "the child ended early")
                self.assertLess(time.monotonic(), deadline, "freedrive never switched on")
                time.sleep(0.05)
            time.sleep(0.3)                                          # now waiting at the first touch prompt
            stop(proc, master)
            proc.wait(timeout=20)
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            os.close(master)
        return [ln for ln in log.read_text().splitlines() if ln.startswith(("freedrive", "FORBIDDEN"))]

    def test_kill_hangup_ctrl_c_and_ctrl_d_switch_freedrive_off(self):
        for name, stop in (("SIGTERM", lambda p, m: p.send_signal(signal.SIGTERM)),
                           ("SIGHUP", lambda p, m: p.send_signal(signal.SIGHUP)),
                           ("SIGINT", lambda p, m: p.send_signal(signal.SIGINT)),
                           ("Ctrl-D", lambda p, m: os.write(m, b"\x04"))):
            with self.subTest(name):
                (self.tmp / "child.log").unlink(missing_ok=True)
                self.assertEqual(self.run_child(stop), ["freedrive True", "freedrive False"])
                self.assertFalse((self.tmp / "floor.json").exists())


class GripperRerunTest(TouchOffCase):
    def test_nothing_measured_leaves_gripper_json_alone(self):
        self.write(self.floor_p, floor_json())
        self.write(self.grip_p, GRIPPER_JSON)
        before = self.grip_p.read_text()
        cell = FakeCell()
        self.run_script(cell, ["q"], t.gripper, [0.0148, 0.045])
        self.assertIn("nothing measured", self.out)
        self.assertEqual(self.grip_p.read_text(), before)
        self.assertEqual(cell.log, [])

    def test_rerun_without_table_touches_keeps_the_fingertip_rise(self):
        self.write(self.floor_p, floor_json())
        self.write(self.grip_p, GRIPPER_JSON)
        self.run_script(FakeCell(), ["", "abc", "200", "36", "", "q"], t.gripper, [0.045])   # bad gaps asked again
        g = json.loads(self.grip_p.read_text())
        self.assertEqual(g["width_map"], [{"command_m": 0.045, "reading_m": 0.045, "actual_mm": 36.0}])
        self.assertEqual(g["delta_w_m"], GRIPPER_JSON["delta_w_m"])
        self.assertEqual(g["delta_by_reading"], GRIPPER_JSON["delta_by_reading"])
        self.assertEqual(self.out.count("a number of mm"), 2)


class MoreGateTest(LiveGateTest):
    def test_joint_travel_go_home_would_refuse_not_ready(self):
        self.full_set()
        p = json.loads(self.poses_p.read_text())
        p["reject_above"]["joints_deg"][5] = 230.0                  # wrist_3 wound 230 deg from source_above's
        self.poses_p.write_text(json.dumps(p))
        ready, items = self.readiness()
        self.assertFalse(ready)
        self.assertTrue(any(s == "MISSING" and "joint travel source_above <-> reject_above: 230 deg" in txt
                            for s, txt in items), items)

    def test_without_rim_above_poses_need_at_least_safe_z(self):
        d = floor_json(bin_floor=False)
        d["table_plane_abc"] = [0.0, 0.0, -0.05]                    # a table below z 0: table + 0.25 = 0.20
        self.write(self.floor_p, d)
        need, why = t.above_z_needed(json.loads(self.floor_p.read_text()), 0.0, 0.7)
        self.assertEqual(need, cellmod.SAFE_Z_M)
        self.assertIn("SAFE_Z_M", why)

    def test_pose_refuses_when_poses_json_missing(self):
        self.full_set()
        self.poses_p.unlink()
        with self.assertRaises(SystemExit) as cm:
            self.run_script(FakeCell(), [], t.pose, "kit_above", here=True)
        self.assertIn("not found", str(cm.exception))
        self.assertFalse(self.poses_p.exists())

    def test_show_with_a_broken_file_is_not_ready(self):
        self.full_set()
        self.floor_p.write_text("{ not json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(t.show())
        self.assertTrue(buf.getvalue().rstrip().endswith("NOT READY"))


if __name__ == "__main__":
    unittest.main()
