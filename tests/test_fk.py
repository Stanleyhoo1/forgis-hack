"""Tests for forgis/fk.py: FK against the controller's own tcp_pose, and every check of the servo safety fence.

Run (no pytest in venv):  venv/bin/python -m unittest tests.test_fk -v     (pytest works too, if installed)
Nothing here talks to the cell or reads/writes config/floor.json: floors are passed in as dicts or temp files.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from forgis import fk, tool  # noqa: E402

HOME = np.radians([-90, -90, 90, -90, -90, 0])
TABLE_Z = -0.019    # the table top scripts/board_plane.py measured with cam2 after the table was lowered (2026-12-12)
TABLE = {"table_plane_abc": [0.0, 0.0, TABLE_Z], "table_z_m": TABLE_Z}
# data/ is gitignored, so four of its real samples (joints rad, controller tcp_pose [x y z qx qy qz qw]) are copied
# here and the FK check runs on every checkout; sample_000: TCP at z 0.079 m, tool tilted 15 deg.
SAMPLES_DIR = ROOT / "data/calibration/cam2_run1"
EMBEDDED_SAMPLES = {
    "sample_000": {"joints": [-1.5705550352679651, -1.5626538622057815, 2.34295899072756, -2.6177097759642542,
                              -1.569327179585592, 0.00023293495178222656],
                   "tcp_pose": [-0.17393347832556233, 0.6194970201103309, 0.078680778729771, -0.9910936752641974,
                                -0.0031545884849120687, -0.001780063323392495, 0.1331172670894396]},
    "sample_024": {"joints": [-1.5028718153582972, -0.7669531267932435, 0.9967840353595179, -1.298060194855072,
                              -1.7678573767291468, -3.1819902102099817],
                   "tcp_pose": [-0.16562821115354265, 0.9249871697181119, 0.11138899129605359, -0.07691574850015136,
                                0.960898261225984, -0.2458299819904723, 0.1016175140421483]},
    "sample_016": {"joints": [-1.7075446287738245, -1.3576555711082001, 2.151930634175436, -2.799483915368551,
                              -1.3435171286212366, -3.3212159315692347],
                   "tcp_pose": [-0.14487892152924228, 0.8105021346403495, 0.10641901156268499, 0.048455265048604146,
                                -0.9695877987171388, -0.2283716387672104, 0.07347096348014685]},
    "sample_015": {"joints": [-2.2710426489459437, -1.5615101496553798, 2.324704710637228, -2.180840154687399,
                              -0.8651612440692347, -1.9401143232928675],
                   "tcp_pose": [0.009681138021368163, 0.6374856637965113, 0.10997226268289995, -0.7764550308858892,
                                -0.5244823245206599, 0.15492150819770717, 0.3131057370524311]},
}
SAMPLE0 = EMBEDDED_SAMPLES["sample_000"]


def _rotvec(R: np.ndarray) -> np.ndarray:
    return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _ik(target: np.ndarray, q0) -> np.ndarray:
    """Numeric IK near q0 (Newton on position + small rotation error): only to build test trajectories."""
    q = np.array(q0, dtype=float)
    for _ in range(50):
        T = fk.fk(q)
        e = np.r_[target[:3, 3] - T[:3, 3], _rotvec(target[:3, :3] @ T[:3, :3].T)]
        if np.linalg.norm(e) < 1e-10:
            break
        J = np.zeros((6, 6))
        for k in range(6):
            dq = np.zeros(6)
            dq[k] = 1e-7
            Tk = fk.fk(q + dq)
            J[:, k] = np.r_[Tk[:3, 3] - T[:3, 3], _rotvec(Tk[:3, :3] @ T[:3, :3].T)] / 1e-7
        q = q + np.linalg.solve(J, e)
    return q


def _descent(q0, dz_total: float, rows: int) -> list[list[float]]:
    """A straight-down TCP line from FK(q0), same orientation, `rows` equal steps."""
    T0 = fk.fk(q0)
    out, q = [], np.array(q0, dtype=float)
    for k in range(1, rows + 1):
        T = T0.copy()
        T[2, 3] -= dz_total * k / rows
        q = _ik(T, q)
        out.append(q.tolist())
    return out


class TestKinematics(unittest.TestCase):
    def test_fk_matches_controller_on_embedded_samples(self):
        for name, s in EMBEDDED_SAMPLES.items():
            dp, dr = fk.pose_error(fk.fk(s["joints"]), s["tcp_pose"])
            self.assertLess(dp, 0.001, name)
            self.assertLess(dr, 0.1, name)

    @unittest.skipUnless(any(SAMPLES_DIR.glob("sample_*.json")), "data/ (gitignored) not on this machine")
    def test_fk_matches_controller_on_every_calibration_sample(self):
        r = fk.check_samples()
        print(f"\n  FK vs tcp_pose, {r['n']} samples: max {r['max_mm']:.4f} mm, {r['max_deg']:.5f} deg "
              f"(mean {r['mean_mm']:.4f} mm, {r['mean_deg']:.5f} deg)")
        self.assertGreaterEqual(r["n"], 20)
        self.assertLess(r["max_mm"], 1.0)
        self.assertLess(r["max_deg"], 0.1)

    def test_kinematics_file_is_this_arms(self):
        kin = fk.parse_kinematics_yaml(fk.KINEMATICS_YAML.read_text())
        self.assertEqual(kin["hash"], fk.KINEMATICS_HASH)
        self.assertEqual(kin["shoulder"]["z"], 0.18059228767380017)
        self.assertEqual(kin["wrist_3"]["y"], 0.11556179474013538)

    def test_wrong_hash_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "kin.yaml"
            p.write_text(fk.KINEMATICS_YAML.read_text().replace(fk.KINEMATICS_HASH, "calib_1"))
            old = fk.KINEMATICS_YAML
            fk.KINEMATICS_YAML = p
            try:
                ok, reason = fk.check_batch([HOME.tolist()], floor=TABLE)
            finally:
                fk.KINEMATICS_YAML = old
        self.assertFalse(ok)
        self.assertIn("hash", reason)

    def test_home_pose_matches_poses_json_note(self):
        x, y, z = fk.fk(HOME)[:3, 3]   # poses.json: "Tool there was about [-0.19, 0.68, 0.46]" (freedrive pose)
        self.assertAlmostEqual(x, -0.19, delta=0.03)
        self.assertAlmostEqual(y, 0.68, delta=0.03)
        self.assertAlmostEqual(z, 0.46, delta=0.04)
        self.assertLess(fk.tool_tilt_deg(fk.fk(HOME)), 1.0)

    def test_tool0_is_wrist3_and_camera_matches_tcp_T_camera(self):
        self.assertTrue(np.allclose(fk.WRIST3_T_TOOL0[:3, :3], np.eye(3), atol=1e-12))
        cam = json.loads(fk.CAM2_JSON.read_text())["hand_eye"]
        for q in (HOME, np.array(SAMPLE0["joints"])):
            self.assertTrue(np.allclose(fk.link_frames(q)["camera"], fk.fk(q) @ np.array(cam["tcp_T_camera"]),
                                        atol=1e-9))

    def test_link_points(self):
        pts = fk.link_points(HOME)
        for k in ("base", "shoulder", "elbow", "wrist_1", "wrist_2", "wrist_3", "flange", "gripper_body", "camera",
                  "tcp", "fingertips", "fingertip_open_a", "fingertip_open_b", "finger_block_a", "finger_block_b"):
            self.assertEqual(pts[k].shape, (3,), k)
        self.assertTrue(np.allclose(pts["tcp"], fk.fk(HOME)[:3, 3]))
        self.assertTrue(np.allclose(pts["flange"], pts["wrist_3"], atol=1e-12))
        self.assertAlmostEqual(np.linalg.norm(pts["tcp"] - pts["flange"]), 0.240, places=9)        # the cell's TCP
        self.assertAlmostEqual(np.linalg.norm(pts["fingertips"] - pts["flange"]), tool.FINGERTIP_FROM_TOOL0_M,
                               places=9)                                                         # the pink tips
        self.assertAlmostEqual(pts["tcp"][2] - pts["fingertips"][2], tool.FINGERTIP_BELOW_TCP_M, places=3)  # home
        for k in ("fingertip_open_a", "fingertip_open_b"):
            self.assertAlmostEqual(np.linalg.norm(pts[k] - pts["fingertips"]), fk.FINGERTIP_REACH_M, places=9)
        self.assertAlmostEqual(pts["shoulder"][2], 0.1806, places=4)

    def test_one_fingertip_length(self):
        # forgis/tool.py is the one place the fingertip length lives; the cell's TCP stays the stock 0.240
        self.assertEqual(fk.TCP_FROM_TOOL0_M, 0.240)
        self.assertEqual(fk.FINGERTIP_FROM_TOOL0_M, tool.FINGERTIP_FROM_TOOL0_M)
        self.assertAlmostEqual(tool.FINGERTIP_BELOW_TCP_M, tool.FINGERTIP_FROM_TOOL0_M - 0.240, places=9)
        self.assertTrue(np.allclose(fk.link_frames(HOME)["fingertips"][:3, :3], fk.fk(HOME)[:3, :3]))


class TestFailClosed(unittest.TestCase):
    def test_no_floor_json(self):
        with tempfile.TemporaryDirectory() as d:
            old = fk.FLOOR_JSON
            fk.FLOOR_JSON = Path(d) / "floor.json"   # missing
            try:
                ok, reason = fk.check_batch([HOME.tolist()])
            finally:
                fk.FLOOR_JSON = old
        self.assertEqual((ok, reason), (False, "no config/floor.json table plane: run scripts/board_plane.py table"))

    def test_floor_without_table_plane(self):
        for floor in ({}, {"plane_abc": [0, 0, 0.01], "bin_floor_z_m": 0.01}, {"table_z_m": 0.0035}):
            self.assertEqual(fk.check_batch([HOME.tolist()], floor=floor), (False, fk.NO_FLOOR_REASON))

    def test_floor_json_written_like_touch_off(self):
        data = {"_about": "...", "table_plane_abc": [0.001, -0.002, 0.004], "table_z_m": 0.0045,
                "table": {"measured": "x", "points": [[-0.3, 0.5, 0.0035], [0.1, 0.5, 0.0037], [-0.3, 0.9, 0.0028],
                                                      [0.1, 0.9, 0.0032], [-0.1, 0.7, 0.0045]]}}
        data["table_z_m"] = float(np.mean([p[2] for p in data["table"]["points"]]))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "floor.json"
            p.write_text(json.dumps(data))
            ok, reason = fk.check_batch([HOME.tolist()], floor=p)
            self.assertTrue(ok, reason)
            p.write_text("{not json")
            ok, reason = fk.check_batch([HOME.tolist()], floor=p)
            self.assertFalse(ok)
            self.assertIn("unreadable", reason)

    def test_implausible_planes(self):
        steep = {"table_plane_abc": [0.1, 0.0, 0.0]}   # 5.7 deg
        self.assertIn("tilted", fk.check_batch([HOME.tolist()], floor=steep)[1])
        high = {"table_plane_abc": [0.0, 0.0, 0.5]}
        self.assertIn("implausible", fk.check_batch([HOME.tolist()], floor=high)[1])
        nan = {"table_plane_abc": [0.0, float("nan"), 0.0]}
        self.assertFalse(fk.check_batch([HOME.tolist()], floor=nan)[0])
        bad_bin = dict(TABLE, plane_abc=[0.0, 0.0])
        self.assertFalse(fk.check_batch([HOME.tolist()], floor=bad_bin)[0])
        for junk in ("000", [False, False, False], {"a": 0, "b": 0, "c": 0}, [0, 0, "0.0035"]):   # not a z = 0 plane
            ok, reason = fk.check_batch([HOME.tolist()], floor={"table_plane_abc": junk})
            self.assertFalse(ok, junk)
            self.assertIn("is not [a, b, c]", reason)

    def test_never_raises(self):
        for junk in (None, "abc", object(), [[1, 2]], [["a"] * 6], [[True] * 6], 3.0, [[[0] * 6]]):
            ok, reason = fk.check_batch(junk, floor=TABLE)
            self.assertFalse(ok, junk)
            self.assertIsInstance(reason, str)
        self.assertFalse(fk.check_batch([HOME.tolist()], current="x", floor=TABLE)[0])
        self.assertFalse(fk.check_batch([HOME.tolist()], dt=float("nan"), floor=TABLE)[0])
        self.assertFalse(fk.check_batch([HOME.tolist()], dt=0, floor=TABLE)[0])
        self.assertFalse(fk.check_batch([HOME.tolist()], floor=12)[0])


class TestShapeAndLimits(unittest.TestCase):
    def test_home_hold_ok(self):
        ok, reason = fk.check_batch([HOME.tolist()] * 16, floor=TABLE)
        self.assertTrue(ok, reason)
        self.assertTrue(reason.startswith("ok"))

    def test_row_count(self):
        self.assertFalse(fk.check_batch([], floor=TABLE)[0])
        self.assertTrue(fk.check_batch([HOME.tolist()] * 45, floor=TABLE)[0])
        ok, reason = fk.check_batch([HOME.tolist()] * 46, floor=TABLE)
        self.assertFalse(ok)
        self.assertIn("46 rows", reason)

    def test_non_finite(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            rows = [HOME.tolist()] * 3
            rows[1] = list(rows[1])
            rows[1][2] = bad
            ok, reason = fk.check_batch(rows, floor=TABLE)
            self.assertFalse(ok)
            self.assertIn("row 1", reason)

    def test_numpy_input_like_the_orchestrator(self):
        arr = np.tile(HOME, (8, 1))
        self.assertTrue(fk.check_batch(arr, floor=TABLE)[0])
        self.assertTrue(fk.check_batch(arr.tolist(), floor=TABLE)[0])

    def test_joint_limits_with_margin(self):
        q = HOME.copy()
        q[1] = math.radians(-0.5)          # shoulder_lift max is 0: inside the cell's limit, not 1 deg inside it
        ok, reason = fk.check_batch([q.tolist()], floor=TABLE)
        self.assertFalse(ok)
        self.assertIn("shoulder_lift_joint", reason)
        q = HOME.copy()
        q[5] = 2 * math.pi                 # wrist 3 at +360 deg
        ok, reason = fk.check_batch([q.tolist()], floor=TABLE)
        self.assertFalse(ok)
        self.assertIn("wrist_3_joint", reason)
        q = HOME.copy()
        q[0] = math.radians(-184.5)        # base pan limit -185
        self.assertIn("shoulder_pan_joint", fk.check_batch([q.tolist()], floor=TABLE)[1])


class TestSpeed(unittest.TestCase):
    def _ramp(self, step: float, n: int = 10, joint: int = 5):
        rows = []
        for k in range(n):
            q = HOME.copy()
            q[joint] += step * k
            rows.append(q.tolist())
        return rows

    def test_between_rows(self):
        cap = fk.MAX_JOINT_SPEED_RAD_S * fk.DEFAULT_DT_S      # 0.0333 rad per 1/15 s row
        self.assertTrue(fk.check_batch(self._ramp(cap * 0.99), floor=TABLE)[0])
        ok, reason = fk.check_batch(self._ramp(cap * 1.01), floor=TABLE)
        self.assertFalse(ok)
        self.assertIn("rad/s", reason)
        self.assertIn("wrist_3_joint", reason)

    def test_dt_argument(self):
        rows = self._ramp(0.04)                                 # 0.6 rad/s at 1/15 s, 0.4 rad/s at 0.1 s
        self.assertFalse(fk.check_batch(rows, floor=TABLE)[0])
        self.assertTrue(fk.check_batch(rows, dt=0.1, floor=TABLE)[0])
        big = self._ramp(0.15, n=3)                             # 0.15 rad per row: only 0.2 s is ever credited
        self.assertFalse(fk.check_batch(big, dt=1.0, floor=TABLE)[0])

    def test_from_current(self):
        rows = self._ramp(0.0, n=3)
        cur = HOME.copy()
        cur[0] -= 0.05                                          # 0.05 rad before the first row: 0.75 rad/s
        self.assertTrue(fk.check_batch(rows, floor=TABLE)[0])
        ok, reason = fk.check_batch(rows, current=cur.tolist(), floor=TABLE)
        self.assertFalse(ok)
        self.assertIn("current position", reason)
        cur[0] = HOME[0] - 0.03                                 # 0.45 rad/s
        self.assertTrue(fk.check_batch(rows, current=cur, floor=TABLE)[0])

    def test_times_argument(self):
        rows = self._ramp(0.03, n=4)
        self.assertTrue(fk.check_batch(rows, times=[0.0667, 0.1333, 0.2, 0.2667], floor=TABLE)[0])
        self.assertFalse(fk.check_batch(rows, times=[0.03, 0.06, 0.09, 0.12], floor=TABLE)[0])   # 1 rad/s
        self.assertFalse(fk.check_batch(rows, times=[0.1, 0.1, 0.2, 0.3], floor=TABLE)[0])       # not increasing
        self.assertFalse(fk.check_batch(rows, times=[0.1, 0.2], floor=TABLE)[0])                 # wrong length


class TestFloorAndWorkspace(unittest.TestCase):
    def test_descent_through_the_table_is_refused(self):
        q0 = SAMPLE0["joints"]                                  # TCP at z 0.079 m, tool tilted 15 deg
        rows = _descent(q0, 0.12, 45)                           # straight down 12 cm: ends 4 cm under the table
        self.assertLess(fk.fk(rows[-1])[2, 3], 0.0)
        ok, reason = fk.check_batch(rows, floor=TABLE)
        self.assertFalse(ok)
        self.assertNotIn("rad/s", reason)                       # slow enough: refused for the floor alone
        self.assertIn("table plane", reason)
        print(f"\n  through the table: {reason}")

    def test_descent_that_stops_short_is_ok(self):
        q0 = SAMPLE0["joints"]
        rows = _descent(q0, 0.035, 20)                          # TCP to z 0.044, 63 mm over the table: the
                                                                # (tilted) pink tips ~32 mm over it
        ok, reason = fk.check_batch(rows, floor=TABLE)
        self.assertTrue(ok, reason)

    def test_fingertip_margin(self):
        q = np.array(SAMPLE0["joints"])
        z = fk.link_frames(q)["fingertips"][2, 3]                # the pink tips, 32 mm past the TCP
        just_ok = {"table_plane_abc": [0.0, 0.0, z - fk.FINGERTIP_FLOOR_MARGIN_M - 0.03]}
        self.assertTrue(fk.check_batch([q.tolist()], floor=just_ok)[0])
        tight = {"table_plane_abc": [0.0, 0.0, z - fk.FINGERTIP_FLOOR_MARGIN_M + 0.001]}
        ok, reason = fk.check_batch([q.tolist()], floor=tight)
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("row 0: fingertips"), reason)

    def _straight_down_over_table(self, tcp_above_table_m: float) -> list[float]:
        T = fk.fk(HOME)                                           # tool straight down (tilt < 1 deg)
        T[2, 3] = TABLE_Z + tcp_above_table_m
        q = HOME.copy()
        for k in range(1, 9):                                     # IK in steps from home (TCP z 0.46)
            Tk = fk.fk(HOME)
            Tk[2, 3] += (T[2, 3] - Tk[2, 3]) * k / 8
            q = _ik(Tk, q)
        self.assertAlmostEqual(fk.fk(q)[2, 3], T[2, 3], places=6)
        return q.tolist()

    def test_tcp_20mm_over_the_table_is_refused(self):
        # the TCP is the STOCK fingertips (0.240); our pink tips end 32 mm further: TCP 20 mm up = tips 12 mm under
        q = self._straight_down_over_table(0.020)
        ok, reason = fk.check_batch([q], floor=TABLE)
        self.assertFalse(ok)
        tips_mm = (0.020 - tool.FINGERTIP_BELOW_TCP_M) * 1000                   # -12.0
        self.assertTrue(reason.startswith(f"row 0: fingertips {tips_mm:+.1f} mm above the table plane"), reason)
        self.assertIn("table plane", reason)

    def test_tcp_45mm_over_the_table_is_ok(self):
        up = tool.FINGERTIP_BELOW_TCP_M
        q = self._straight_down_over_table(up + 0.013)            # pink tips 13 mm over the table (margin 10)
        ok, reason = fk.check_batch([q], floor=TABLE)
        self.assertTrue(ok, reason)
        q = self._straight_down_over_table(up + 0.009)            # tips 9 mm over it: inside the 10 mm margin
        self.assertFalse(fk.check_batch([q], floor=TABLE)[0])

    def test_tilted_tool_fingertips(self):
        q = np.array(SAMPLE0["joints"])
        q[4] += math.radians(25)                                 # tilt the tool ~29 deg
        T = fk.link_frames(q)["fingertips"]
        tilt = math.radians(fk.tool_tilt_deg(T))
        c = T[2, 3] - 0.030                                      # tips 30 mm over the plane: fine by themselves
        self.assertGreater(fk.FINGERTIP_REACH_M * math.sin(tilt), 0.030)   # but an open pink tip would be under it
        ok, reason = fk.check_batch([q.tolist()], floor={"table_plane_abc": [0.0, 0.0, c]})
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("row 0: open fingertips lowest point"), reason)

    def test_camera_low(self):
        q = np.radians([-44.1, -58.5, 142.9, -76.7, -12.4, -8.8])  # tool sideways, camera underneath
        f = fk.link_frames(q)
        vals = sorted((fk._clearance((0, 0, 0), c, k, r, f["tool0"]) - m, n) for n, c, k, r, m in fk._parts(f))
        self.assertEqual(vals[0][1], "camera")
        c = vals[0][0] + 0.005                                     # camera 5 mm short of its clearance, rest fine
        ok, reason = fk.check_batch([q.tolist()], floor={"table_plane_abc": [0.0, 0.0, c]})
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("row 0: camera"), reason)

    def test_finger_blocks_when_the_fingers_close_vertically(self):
        # tool sideways and turned so the fingers open up/down: the open aluminium blocks (114 mm out) hang lowest
        q = np.radians([-44.1, -58.5, 142.9, -76.7, -12.4, -8.8 + 90])
        f = fk.link_frames(q)
        self.assertGreater(abs(f["tool0"][2, 0]), 0.99)                 # tool x (closing direction) vertical
        vals = sorted((fk._clearance((0, 0, 0), c, k, r, f["tool0"]) - m, n) for n, c, k, r, m in fk._parts(f))
        self.assertEqual(vals[0][1], "finger blocks")
        c = vals[0][0] + 0.005
        ok, reason = fk.check_batch([q.tolist()], floor={"table_plane_abc": [0.0, 0.0, c]})
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("row 0: finger blocks lowest point"), reason)
        q[5] -= math.radians(90)                                        # fingers open sideways: only +-20 mm across
        f = fk.link_frames(q)
        blocks = [fk._clearance((0, 0, 0), c, k, r, f["tool0"]) for n, c, k, r, m in fk._parts(f)
                  if n == "finger blocks"][0]
        axis = float(f["tool0"][2, 3] + fk.FINGER_BLOCK_FROM_TOOL0_M * f["tool0"][2, 2])
        self.assertLess(axis - blocks, 0.025)

    def test_bin_floor_applies_over_the_bin_only(self):
        q = np.array(SAMPLE0["joints"])
        x, y, z = fk.fk(q)[:3, 3]
        corners = [[x - 0.15, y - 0.1, 0.0], [x + 0.15, y - 0.1, 0.0], [x - 0.15, y + 0.1, 0.0],
                   [x + 0.15, y + 0.1, 0.0], [x, y, 0.0]]
        raised = dict(TABLE, plane_abc=[0.0, 0.0, z - 0.005], bin_floor_z_m=z - 0.005,
                      bin_floor={"points": corners})
        ok, reason = fk.check_batch([q.tolist()], floor=raised)
        self.assertFalse(ok)
        self.assertIn("bin floor plane", reason)
        far = [[p[0] + 0.6, p[1], p[2]] for p in corners]       # the bin elsewhere: its floor doesn't apply here
        self.assertTrue(fk.check_batch([q.tolist()], floor=dict(raised, bin_floor={"points": far}))[0])
        no_points = dict(raised, bin_floor={})                    # footprint unknown: applies everywhere
        self.assertFalse(fk.check_batch([q.tolist()], floor=no_points)[0])

    def test_workspace_box(self):
        q = HOME.copy()
        q[0] = 0.0                                                 # base turned 90 deg: tool at y ~ -0.17
        ok, reason = fk.check_batch([q.tolist()], floor=TABLE)
        self.assertFalse(ok)
        self.assertIn("workspace box", reason)
        q = np.radians([-90, -90, 10, -100, -90, 0])              # forearm up: TCP at z ~1.47 m
        self.assertGreater(fk.fk(q)[2, 3], fk.WORKSPACE_Z_MAX_M)
        ok, reason = fk.check_batch([q.tolist()], floor=TABLE)
        self.assertFalse(ok)
        self.assertIn("ceiling", reason)

    def test_reports_first_violation_and_count(self):
        rows = _descent(SAMPLE0["joints"], 0.12, 45)
        res = fk.evaluate(rows, floor=TABLE)
        self.assertGreater(len(res["violations"]), 1)
        ok, reason = fk.check_batch(rows, floor=TABLE)
        self.assertEqual(reason.split(" (+")[0], res["violations"][0])
        self.assertIn("more)", reason)


class TestOrchestratorContract(unittest.TestCase):
    def test_loader_contract(self):
        # PR #2 _load_forgis_fk_checker: getattr(forgis.fk, "check_batch"), calls fn(positions), takes res[0], res[1]
        fn = getattr(fk, "check_batch")
        self.assertTrue(callable(fn))
        res = fn(np.clip(np.tile(HOME, (16, 1)), -2 * math.pi, 2 * math.pi).tolist())
        self.assertIsInstance(res, tuple)
        self.assertEqual(len(res), 2)
        self.assertIsInstance(res[0], bool)
        self.assertIsInstance(res[1], str)

    def test_cli_explain_inline_chunk(self):
        # a 16-row chunk as inline JSON is > 255 bytes: it once crashed on Path(...).is_file() (ENAMETOOLONG)
        rows = json.dumps(np.round(np.degrees(np.tile(HOME, (16, 1))), 3).tolist())
        self.assertGreater(len(rows), 255)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "floor.json"
            p.write_text(json.dumps(TABLE))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                rc = fk._main(["--explain", rows, "--deg", "--floor", str(p)])
        self.assertEqual(rc, 0, out.getvalue()[-300:])
        self.assertIn("ok: 16 rows", out.getvalue())

    def test_fast_enough_for_the_servo_loop(self):
        rows = [HOME.tolist()] * 45
        fk.check_batch(rows, floor=TABLE)
        t0 = time.perf_counter()
        for _ in range(10):
            fk.check_batch(rows, floor=TABLE)
        per = (time.perf_counter() - t0) / 10
        self.assertLess(per, 0.05, f"{per * 1000:.1f} ms per 45-row batch")

    def test_keep_out_fast_enough_for_the_servo_loop(self):
        rows = [HOME.tolist()] * 45
        t0 = time.perf_counter()
        for _ in range(5):
            self.assertTrue(fk.check_batch(rows, floor=TABLE, keep_out=True)[0])
        per = (time.perf_counter() - t0) / 5
        self.assertLess(per, 0.05, f"{per * 1000:.1f} ms per 45-row batch with keep_out")


class TestKeepOut(unittest.TestCase):
    def test_off_by_default(self):
        self.assertFalse(fk.KEEP_OUT_ENABLED)

    def test_named_poses_clear(self):
        poses = json.loads((ROOT / "config/poses.json").read_text())
        for name, v in poses.items():
            if isinstance(v, dict) and "joints_deg" in v:
                gap, part, box = min(fk.keep_out_clearance(fk.link_frames(np.radians(v["joints_deg"]))))
                self.assertGreater(gap, 0.05, f"{name}: {part} / {box}")

    def test_box_round_the_forearm_refuses_only_when_on(self):
        q = np.radians(json.loads((ROOT / "config/poses.json").read_text())["source_above"]["joints_deg"])
        a, b = next((a, b) for n, a, b, _ in fk.keep_out_parts(fk.link_frames(q)) if n == "forearm")
        m = (a + b) / 2
        box = (("probe", tuple((float(v) - 0.01, float(v) + 0.01) for v in m)),)
        with mock.patch.object(fk, "KEEP_OUT_BOXES", box):
            self.assertTrue(fk.check_batch([q.tolist()], floor=TABLE)[0])
            self.assertTrue(fk.check_batch([q.tolist()], floor=TABLE, keep_out=False)[0])
            ok, reason = fk.check_batch([q.tolist()], floor=TABLE, keep_out=True)
            self.assertFalse(ok)
            self.assertIn("forearm", reason)
            self.assertIn("probe keep-out box", reason)
            with mock.patch.object(fk, "KEEP_OUT_ENABLED", True):
                self.assertFalse(fk.check_batch([q.tolist()], floor=TABLE)[0])

    def test_segment_box_distance(self):
        box = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))
        self.assertEqual(fk._segment_box_dist(np.array([-1.0, 0.5, 0.5]), np.array([2.0, 0.5, 0.5]), box), 0.0)
        self.assertAlmostEqual(fk._segment_box_dist(np.array([-1.0, 1.3, 0.5]), np.array([2.0, 1.3, 0.5]), box), 0.3)
        self.assertAlmostEqual(fk._segment_box_dist(np.array([1.5, 1.5, 0.5]), np.array([3.0, 3.0, 0.5]), box),
                               math.sqrt(0.5), places=6)

    def test_capsules_cover_the_arm_meshes(self):
        import struct
        mesh_dir = ROOT / "sim/assets/third_party/ur_description/meshes/ur10e/collision"
        R = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # the URDF visuals' rpy (pi/2, 0, -pi/2)
        q = np.radians([-130.0, -104.0, 106.0, -92.5, -92.4, -21.8])
        f = fk.link_frames(q)
        parts = {p[0]: p for p in fk.keep_out_parts(f)}
        for name, frame, stl, z in (("upper arm", "upper_arm", "upperarm.stl", 0.1762),
                                    ("forearm", "forearm", "forearm.stl", 0.0393)):
            raw = (mesh_dir / stl).read_bytes()
            n = struct.unpack("<I", raw[80:84])[0]
            v = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
            P = v["v"].reshape(-1, 3).astype(float) @ R.T + [0.0, 0.0, z]
            W = P @ f[frame][:3, :3].T + f[frame][:3, 3]
            _, a, b, r = parts[name]
            t = np.clip((W - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
            self.assertLessEqual(float(np.linalg.norm(W - (a + t[:, None] * (b - a)), axis=1).max()), r, name)


if __name__ == "__main__":
    unittest.main()
