"""The pink fingertips (0.272 m from the flange, 32 mm past the cell's 0.240 TCP) in every height that targets them:
forgis/tool.py (the one number), the scripted picker (forgis/fallback_pick.py), the orchestrator's lifts and fallback
fence (forgis/orchestrator.py), touch_off's *_above check, and the sim's mirror of the number (sim/cell.yaml).

Run:  venv/bin/python -m unittest tests.test_fingertips -v
Nothing here talks to the cell or reads config/floor.json: floors are built in memory or in temp files.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from forgis import fk, tool
from forgis.fallback_pick import (BinFootprint, FallbackPolicyRunner, FloorConfig, GripperCalibration,
                                  quat_xyzw_to_rotmat)
from forgis.orchestrator import _builtin_fk_checker, transit_tcp_z_from_floor_json, ur12e_nominal_tcp_xyz

ROOT = Path(__file__).resolve().parents[1]
UP = tool.FINGERTIP_BELOW_TCP_M
DOWN = [1.0, 0.0, 0.0, 0.0]             # tool straight down, tool x along base x (fingers close along base x)
DOWN_TURNED = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]   # tool down, turned 90 deg: fingers close along base y
TABLE_Z, BIN_Z, RIM_Z = -0.019, -0.0165, -0.0165 + 0.125  # the table and bin floor board_plane.py measured; a rim
BIN = BinFootprint(-0.34, 0.04, 0.56, 0.84, wall_top_z_m=RIM_Z, has_wall_top_z=True)


def floor(source_bin=BIN) -> FloorConfig:
    return FloorConfig(plane_abc=(0.0, 0.0, BIN_Z), table_z_m=TABLE_Z, source_bin=source_bin, source="floor.json",
                       has_bin_floor=True, has_plane_abc=True, has_bin_floor_z=True, has_table_z=True,
                       mean_bin_floor_z_m=BIN_Z)


def runner(**kw) -> FallbackPolicyRunner:
    return FallbackPolicyRunner(cell=None, floor=floor(**kw), gripper_calib=GripperCalibration(source="gripper.json"),
                                dry_run_motions=True)


def mat_to_quat(R) -> list[float]:
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [x, y, z, w]


def down_tilted(tilt_deg: float, turned: bool = False) -> list[float]:
    """[qx qy qz qw]: the tool straight down (DOWN, or DOWN_TURNED), then tilted tilt_deg about base y."""
    R = quat_xyzw_to_rotmat(*(DOWN_TURNED if turned else DOWN))
    a = math.radians(tilt_deg)
    Ry = np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])
    return mat_to_quat(Ry @ R)


def pink_fingers_in_cell_yaml() -> dict[str, float]:
    """sim/cell.yaml's gripper.pink_fingers numbers ('block.' + key for its block), without a YAML parser."""
    out, block, inside = {}, False, False
    for line in (ROOT / "sim" / "cell.yaml").read_text(encoding="utf-8").splitlines():
        body = line.split("#", 1)[0].rstrip()
        if not body.strip():
            continue
        indent = len(body) - len(body.lstrip())
        if body.strip() == "pink_fingers:":
            inside = True
            continue
        if inside and indent <= 2:
            break
        if inside:
            if body.strip() == "block:":
                block = True
                continue
            if block and indent <= 4:
                block = False
            m = re.match(r"\s*([a-z0-9_]+):\s*([-0-9.]+)\s*$", body)
            if m:
                out[("block." if block else "") + m.group(1)] = float(m.group(2))
    return out


class ToolTest(unittest.TestCase):
    def test_one_number(self):
        # the numbers are derived from tool.py (changing the length edits tool.py and sim/cell.yaml only); here only
        # what must hold whatever it is
        self.assertEqual(tool.TCP_FROM_TOOL0_M, 0.240)              # the cell's: never changed
        self.assertTrue(0.26 <= tool.FINGERTIP_FROM_TOOL0_M <= 0.29, tool.FINGERTIP_FROM_TOOL0_M)
        self.assertAlmostEqual(UP, tool.FINGERTIP_FROM_TOOL0_M - tool.TCP_FROM_TOOL0_M, places=12)
        self.assertEqual(fk.TCP_FROM_TOOL0_M, tool.TCP_FROM_TOOL0_M)
        self.assertEqual(fk.FINGERTIP_FROM_TOOL0_M, tool.FINGERTIP_FROM_TOOL0_M)
        self.assertAlmostEqual(tool.tcp_z_for_tips(0.1), 0.1 + UP, places=12)
        self.assertAlmostEqual(tool.tips_z_for_tcp(0.1 + UP), 0.1, places=12)
        np.testing.assert_allclose(tool.tips_from_tcp((0.1, 0.6, 0.3), (0.0, 0.0, -1.0)), (0.1, 0.6, 0.3 - UP))

    def test_transit(self):
        self.assertAlmostEqual(tool.transit_tcp_z_m(), 0.25, places=12)
        self.assertAlmostEqual(tool.transit_tcp_z_m(0.12), 0.12 + 0.25 + UP, places=12)
        self.assertAlmostEqual(tool.transit_tcp_z_m(TABLE_Z, 0.30), 0.30 + 0.12 + UP, places=12)

    def test_reach_below_grows_with_height(self):
        self.assertEqual(tool.reach_below_m(0.0), (0.0, 0.0, ""))
        last = 0.0
        for h in np.linspace(0.001, 0.3, 60):
            along, across, name = tool.reach_below_m(h)
            self.assertGreaterEqual(along, last)
            self.assertGreater(across, 0.0)
            last = along
        self.assertEqual(tool.reach_below_m(0.03)[2], "pink fingers")
        self.assertEqual(tool.reach_below_m(tool.BLOCK_FACE_ABOVE_TIPS_M[0] + 0.001)[0], tool.FINGER_BLOCK_OUTER_M)
        self.assertEqual(tool.reach_below_m(tool.OUTER_FINGERS_ABOVE_TIPS_M + 0.001)[0], tool.OUTER_FINGERS_FROM_AXIS_M)

    def test_parts_heights_take_the_photo_not_the_twin(self):
        # the frontal photo puts the 2F-140's lower links ~80 mm above the closed tips, the twin ~100: a part must
        # count as under a rim no later than the photo says (coverage review, finding 2)
        self.assertLessEqual(tool.OUTER_FINGERS_ABOVE_TIPS_M, 0.083)
        self.assertLessEqual(tool.INNER_KNUCKLES_ABOVE_TIPS_M, 0.081)
        bottoms = [p[0] for p in tool.TOOL_PARTS]
        self.assertEqual(bottoms, sorted(bottoms))
        self.assertLessEqual(tool.TOOL_PARTS[1][0], tool.PINK_FINGER_LENGTH_M)        # the blocks: from the pink's top
        self.assertEqual(tool.BLOCK_FACE_ABOVE_TIPS_M, (tool.PINK_FINGER_LENGTH_M,
                                                        tool.PINK_FINGER_LENGTH_M + tool.FINGER_BLOCK_THICKNESS_M))

    def test_block_reach_bounds(self):
        # photos: the blocks' outer faces 36-40 mm from the axis. Clearance takes an upper bound, touches a lower one
        self.assertGreaterEqual(tool.FINGER_BLOCK_OUTER_M, 0.040)
        self.assertLessEqual(tool.FINGER_BLOCK_OUTER_MIN_M, 0.036)
        spec = importlib.util.spec_from_file_location("touch_off", ROOT / "scripts" / "touch_off.py")
        t = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(t)
        self.assertEqual(t.CONTACT_MM[0] / 2000, tool.FINGER_BLOCK_OUTER_MIN_M)
        self.assertEqual(t.CONTACT_ABOVE_TIPS_M, tool.BLOCK_FACE_ABOVE_TIPS_M)
        lo, hi = t.fingertip_window(0.125)
        self.assertLess(lo, hi)                                        # a 125 mm bin still has a window

    def test_sim_mirrors_the_number(self):
        text = (ROOT / "sim" / "cell.yaml").read_text(encoding="utf-8")
        pf = pink_fingers_in_cell_yaml()
        mirror = {"fingertip_from_tool0_m": tool.FINGERTIP_FROM_TOOL0_M, "length_m": tool.PINK_FINGER_LENGTH_M,
                  "top_outer_m": tool.PINK_TOP_OUTER_M, "tip_outer_m": tool.PINK_TIP_OUTER_M,
                  "width_m": tool.PINK_DEPTH_M, "block.thickness_m": tool.FINGER_BLOCK_THICKNESS_M,
                  "block.inner_m": tool.FINGER_BLOCK_INNER_M, "block.outer_m": tool.FINGER_BLOCK_OUTER_M,
                  "block.width_m": tool.FINGER_BLOCK_DEPTH_M}
        for key, want in mirror.items():
            self.assertIn(key, pf, f"sim/cell.yaml gripper.pink_fingers.{key}")
            self.assertEqual(pf[key], want, f"sim/cell.yaml gripper.pink_fingers.{key} != forgis/tool.py's")
        m = re.search(r"tcp_offset_m:\s*\[\s*0(?:\.0)?\s*,\s*0(?:\.0)?\s*,\s*([0-9.]+)\s*\]", text)
        self.assertIsNotNone(m)
        self.assertEqual(float(m.group(1)), tool.TCP_FROM_TOOL0_M)  # the cell's TCP stays in the sim too


class PickerHeightsTest(unittest.TestCase):
    def test_grasp_puts_the_tips_not_the_tcp_near_the_floor(self):
        r = runner()
        z = r.safe_grasp_z_m(-0.15, 0.70, width_mm=6.0)
        self.assertAlmostEqual(z - UP, BIN_Z + r.min_floor_clearance_m, places=6)   # tips 2 mm over the bin floor
        self.assertGreater(z, BIN_Z + 0.030)                          # the TCP itself stays > 3 cm up

    def test_transit_is_for_the_tips(self):
        r = runner()
        self.assertAlmostEqual(r._effective_transit_z_m(), max(TABLE_Z + 0.25, RIM_Z + 0.12) + UP, places=9)
        no_bin = runner(source_bin=None)
        self.assertAlmostEqual(no_bin._effective_transit_z_m(), TABLE_Z + 0.25 + UP, places=9)   # 0.263 > 0.25

    def test_wall_check_uses_the_tips(self):
        r = runner()
        near_wall = (-0.33, 0.70)                                     # 10 mm in from the x_min wall
        tips_over = RIM_Z + tool.RIM_TIPS_CLEARANCE_M
        self.assertTrue(r.check_bin_wall_clearance(*near_wall, tips_over + UP + 0.001)[0])
        ok, why = r.check_bin_wall_clearance(*near_wall, tips_over + 0.010)   # the old rule (TCP 0.02 over) passed
        self.assertFalse(ok)
        self.assertIn("x=", why)

    def test_wall_margin_follows_the_parts_below_the_rim_and_the_closing_direction(self):
        r = runner()
        deep = r.safe_grasp_z_m(-0.15, 0.70)                          # tips 2 mm over the floor, 123 mm under the rim
        along, across = r.gripper_wall_clearance_m(below_rim_m=RIM_Z + 0.005 - (deep - UP))
        open_half = (r.block_grasp_width_mm + r.preopen_margin_mm) / 2000
        self.assertAlmostEqual(along, open_half + tool.OUTER_FINGERS_FROM_AXIS_M + r.finger_pad_margin_m, places=9)
        self.assertLess(across, 0.045)
        x_wall = (BIN.x_min + along - 0.005, 0.70)                    # inside by less than the closing-direction reach
        self.assertFalse(r.check_bin_wall_clearance(*x_wall, deep, quat=DOWN)[0])
        self.assertTrue(r.check_bin_wall_clearance(*x_wall, deep, quat=DOWN_TURNED)[0])  # fingers along the wall
        self.assertFalse(r.check_bin_wall_clearance(*x_wall, deep)[0])                 # orientation unknown
        shallow = RIM_Z - 0.010 + UP                                   # only the pink tips' last 15 mm under the rim
        along_s, _ = r.gripper_wall_clearance_m(below_rim_m=RIM_Z + 0.005 - (shallow - UP))
        self.assertLess(along_s, open_half + 0.010 + r.finger_pad_margin_m)

    def test_move_l_refuses_fingertips_under_the_floor(self):
        r = runner()
        stop = threading.Event()
        with self.assertRaisesRegex(ValueError, "fingertips"):
            r._safe_move_l([-0.15, 0.70, TABLE_Z + 0.020], DOWN, stop, check_walls=False)   # TCP 20 mm up
        r._safe_move_l([-0.15, 0.70, BIN_Z + 0.040], DOWN, stop, check_walls=False)        # tips 8 mm up: fine
        self.assertTrue(r._planned_motions[-1].startswith("dry-run: move_l"))


class PickerReviewFixesTest(unittest.TestCase):
    """The safety review's findings on the picker: the hover near a wall, tilt, the floor guard, the live gate."""

    def test_hover_rises_near_a_wall_instead_of_being_refused(self):
        r = runner()
        hit = [-0.15, BIN.y_min + 0.060, BIN_Z + r.h_c_m]              # 6 cm from the camera-side wall
        tcp_pose = [-0.15, 0.70, 0.40] + DOWN
        plain = [hit[0] - r.calib.tcp_T_camera[0, 3], hit[1] + r.calib.tcp_T_camera[1, 3], hit[2] + r.inspect_height_m]
        self.assertFalse(r.check_bin_wall_clearance(*plain, quat=DOWN)[0])          # what used to stall stage 1
        h = r.hover_xyz(hit, tcp_pose)
        np.testing.assert_allclose(h[:2], plain[:2], atol=1e-9)                     # still centred
        self.assertGreaterEqual(h[2] - UP, RIM_Z + tool.RIM_TIPS_CLEARANCE_M)        # tips over the rim
        self.assertTrue(r.check_bin_wall_clearance(*h, quat=DOWN)[0])
        r._safe_move_l(h, DOWN, threading.Event())                                    # dry run: accepted
        cam_z = h[2] + quat_xyzw_to_rotmat(*DOWN)[2] @ r.calib.tcp_T_camera[:3, 3]
        self.assertLess(cam_z - hit[2], 0.39)                                         # cam2's calibrated 20-39 cm
        mid = [-0.15, 0.72, BIN_Z + r.h_c_m]                                          # mid-bin: the usual hover
        self.assertAlmostEqual(r.hover_xyz(mid, tcp_pose)[2], mid[2] + r.inspect_height_m, places=9)

    def test_wall_check_adds_the_tilt(self):
        r = runner()
        z = RIM_Z - 0.030 + UP                                          # tips 30 mm under the rim
        along, across = r.gripper_wall_clearance_m(below_rim_m=RIM_Z + 0.005 - (z - UP))
        x = BIN.x_min + across + 0.001                                  # fingers closing along y: across faces x
        self.assertTrue(r.check_bin_wall_clearance(x, 0.70, z, quat=DOWN_TURNED)[0])
        ok, why = r.check_bin_wall_clearance(x, 0.70, z, quat=down_tilted(10.0, turned=True))
        self.assertFalse(ok, "a 10 deg tilt swings the tool's lower parts ~6 mm toward the wall")
        ok, why = r.check_bin_wall_clearance(-0.15, 0.70, z, quat=down_tilted(r.MAX_WALL_TILT_DEG + 5))
        self.assertFalse(ok)
        self.assertIn("tilted", why)
        self.assertTrue(r.check_bin_wall_clearance(-0.15, 0.70, RIM_Z + 0.06 + UP, quat=down_tilted(30.0))[0])

    def test_floor_guard_uses_the_bin_floor_inside_the_bin(self):
        r = runner()
        stop = threading.Event()
        self.assertAlmostEqual(r.floor_under_m(-0.15, 0.70), BIN_Z, places=12)       # inside the source bin
        self.assertAlmostEqual(r.floor_under_m(0.20, 0.70), TABLE_Z, places=12)      # beside it: the table
        with self.assertRaisesRegex(ValueError, "under the floor"):                  # tips 1 mm under the bin
            r._safe_move_l([-0.15, 0.70, BIN_Z - 0.001 + UP], DOWN, stop, check_walls=False)   # floor, over the table
        r._safe_move_l([0.20, 0.70, TABLE_Z + 0.001 + UP], DOWN, stop, check_walls=False)
        with self.assertRaisesRegex(ValueError, "under the floor"):
            r._safe_move_l([0.20, 0.70, TABLE_Z - 0.001 + UP], DOWN, stop, check_walls=False)
        no_bin = runner(source_bin=None)                                              # bin unknown: the lower one
        self.assertAlmostEqual(no_bin.floor_under_m(-0.15, 0.70), min(TABLE_Z, BIN_Z), places=12)

    def test_live_gate_checks_the_rims_fingertip_length(self):
        def gate(made):
            sb = BinFootprint(BIN.x_min, BIN.x_max, BIN.y_min, BIN.y_max, wall_top_z_m=RIM_Z, has_wall_top_z=True,
                              fingertip_from_tool0_m=made)
            return FallbackPolicyRunner(cell=None, floor=floor(source_bin=sb),
                                        gripper_calib=GripperCalibration(source="gripper.json"),
                                        dry_run_motions=False)._require_live_calibration()
        self.assertIsNone(gate(tool.FINGERTIP_FROM_TOOL0_M))
        self.assertIn("TCP heights", gate(None))
        self.assertIn("touch_off.py rim", gate(tool.FINGERTIP_FROM_TOOL0_M - 0.005))
        with tempfile.TemporaryDirectory() as d:                                       # as FloorConfig.load reads it
            p = Path(d) / "floor.json"
            p.write_text(json.dumps({"table_z_m": TABLE_Z, "plane_abc": [0, 0, BIN_Z], "source_bin": {
                "x_min": -0.3, "x_max": 0.0, "y_min": 0.6, "y_max": 0.8, "wall_top_z_m": RIM_Z,
                "fingertip_from_tool0_m": tool.FINGERTIP_FROM_TOOL0_M}}))
            self.assertEqual(FloorConfig.load(p).source_bin.fingertip_from_tool0_m, tool.FINGERTIP_FROM_TOOL0_M)


class GoHomeAndFenceTest(unittest.TestCase):
    def test_go_home_lifts_to_the_floor_aware_height(self):
        from forgis import cell as cellmod

        class Fake:
            def __init__(self, z):
                self.z, self.sent = z, []

            def capabilities(self):
                return {"joint_names": list("abcdef"), "joint_min": [-7.0] * 6, "joint_max": [7.0] * 6}

            def state(self):
                return {"mode": "ready", "position": list(np.radians([-90, -90, 90, -90, -90, 0])),
                        "tcp_pose": [-0.17, 0.69, self.z, 1.0, 0.0, 0.0, 0.0]}

            def move_l(self, pose, speed=0.0):
                self.sent.append(("move_l", pose[2]))
                return "done"

            def move_j(self, joints, speed=0.0):
                self.sent.append(("move_j",))
                return "done"

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "floor.json"
            p.write_text(json.dumps({"table_z_m": TABLE_Z, "source_bin": {"wall_top_z_m": RIM_Z}}))
            want = tool.transit_tcp_z_m(TABLE_Z, RIM_Z, at_least_m=cellmod.SAFE_Z_M)
            self.assertGreater(want, cellmod.SAFE_Z_M)
            with mock.patch.object(tool, "FLOOR_JSON", p):
                c = Fake(cellmod.SAFE_Z_M + 0.005)                     # over 0.25 but under what floor.json needs
                cellmod.go_home(c, verbose=False)
                self.assertEqual(c.sent[0][0], "move_l")
                self.assertAlmostEqual(c.sent[0][1], want, places=9)
                c = Fake(0.20)
                cellmod.go_home(c, verbose=False, safe_z_m=0.22)       # an explicit height still wins
                self.assertAlmostEqual(c.sent[0][1], 0.22, places=9)
            with mock.patch.object(tool, "FLOOR_JSON", Path(d) / "none.json"):
                c = Fake(0.20)
                cellmod.go_home(c, verbose=False)                      # no floor.json: the old 0.25
                self.assertAlmostEqual(c.sent[0][1], cellmod.SAFE_Z_M, places=9)

    def test_fence_bin_floor_covers_the_whole_source_bin(self):
        q = [-1.5705550352679651, -1.5626538622057815, 2.34295899072756, -2.6177097759642542, -1.569327179585592,
             0.00023293495178222656]                                   # TCP z ~0.08, tool tilted ~15 deg
        f = fk.link_frames(np.array(q))
        x, y, tz = f["fingertips"][:3, 3]
        far = [[x + 0.6, y, 0.0], [x + 0.7, y, 0.0], [x + 0.6, y + 0.1, 0.0]]   # board points elsewhere in the bin
        base = {"table_plane_abc": [0.0, 0.0, tz - 0.2], "plane_abc": [0.0, 0.0, tz - 0.005],
                "bin_floor": {"points": far}}
        self.assertTrue(fk.check_batch([q], floor=base)[0])            # outside the points' box: table only
        sb = {"x_min": x - 0.05, "x_max": x + 0.75, "y_min": y - 0.05, "y_max": y + 0.15}
        ok, why = fk.check_batch([q], floor=dict(base, source_bin=sb))
        self.assertFalse(ok)
        self.assertIn("bin floor plane", why)
        box = fk.load_floor(dict(base, source_bin=sb))["bin_box"]
        self.assertLessEqual(box[0][0], sb["x_min"] - fk.BIN_WALL_PAD_M + 1e-12)
        self.assertGreaterEqual(box[0][1], x + 0.7 + fk.BIN_FOOTPRINT_PAD_M - 1e-12)   # the union of both


class OrchestratorTest(unittest.TestCase):
    def test_lift_and_home_height_from_floor_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "floor.json"
            self.assertEqual(transit_tcp_z_from_floor_json(0.25, p), 0.25)          # no file
            p.write_text(json.dumps({"table_z_m": 0.12}))
            self.assertAlmostEqual(transit_tcp_z_from_floor_json(0.25, p), 0.12 + 0.25 + UP, places=9)
            p.write_text(json.dumps({"table_z_m": TABLE_Z, "source_bin": {"wall_top_z_m": 0.30}}))
            self.assertAlmostEqual(transit_tcp_z_from_floor_json(0.25, p), 0.30 + 0.12 + UP, places=9)
            p.write_text("{broken")
            self.assertEqual(transit_tcp_z_from_floor_json(0.3, p), 0.3)

    def test_builtin_fence_checks_the_fingertips(self):
        q = np.radians([-90, -90, 90, -90, -90, 0])
        tcp = ur12e_nominal_tcp_xyz(q)
        tips = ur12e_nominal_tcp_xyz(q, tcp_z_m=tool.FINGERTIP_FROM_TOOL0_M)
        self.assertAlmostEqual(tcp[2] - tips[2], UP, places=3)
        self.assertTrue(_builtin_fk_checker(min_z_m=tips[2] - 0.001)([list(q)])[0])
        ok, why = _builtin_fk_checker(min_z_m=tips[2] + 0.001)([list(q)])   # the TCP alone would pass
        self.assertFalse(ok)
        self.assertIn("fingertips", why)


class TouchOffAgreesTest(unittest.TestCase):
    def test_above_pose_height_is_the_pickers_transit(self):
        spec = importlib.util.spec_from_file_location("touch_off", ROOT / "scripts" / "touch_off.py")
        t = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(t)
        for table_z, rim in ((TABLE_Z, RIM_Z), (0.12, 0.245), (TABLE_Z, 0.40)):
            fl = {"table_plane_abc": [0.0, 0.0, table_z], "source_bin": {"wall_top_z_m": rim}}
            r = FallbackPolicyRunner(cell=None, floor=FloorConfig(table_z_m=table_z, source_bin=BinFootprint(
                -0.3, 0.0, 0.5, 0.8, wall_top_z_m=rim, has_wall_top_z=True)), dry_run_motions=True)
            self.assertAlmostEqual(t.above_z_needed(fl, -0.15, 0.7)[0], r._effective_transit_z_m(), places=9)


if __name__ == "__main__":
    unittest.main()
