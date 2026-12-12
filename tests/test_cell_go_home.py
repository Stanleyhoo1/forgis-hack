"""forgis.cell.go_home with a fake cell: the should_stop hook cancels the moves not yet sent."""

import math
import threading
import unittest

from forgis.cell import StopRequested, go_home

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


class FakeCell:
    def __init__(self, tcp_z=0.10, on_move=None):
        self.sent, self.tcp_z, self.on_move = [], tcp_z, on_move

    def capabilities(self):
        return {"joint_names": JOINTS, "joint_min": [-2 * math.pi] * 6, "joint_max": [2 * math.pi] * 6}

    def state(self):
        q = [math.radians(v) for v in (-80, -95, 85, -90, -90, 5)]
        return {"mode": "ready", "position": q, "tcp_pose": [-0.17, 0.69, self.tcp_z, 1.0, 0.0, 0.0, 0.0]}

    def move_l(self, pose, speed=0.0):
        self.sent.append("move_l")
        if self.on_move:
            self.on_move("move_l")
        return "done"

    def move_j(self, joints, speed=0.0):
        self.sent.append("move_j")
        return "done"

    def stop(self):
        self.sent.append("stop")
        return "stopped"


class GoHomeStopTest(unittest.TestCase):
    def test_no_hook_sends_lift_and_joint_move(self):
        cell = FakeCell()
        go_home(cell, verbose=False)
        self.assertEqual(cell.sent, ["move_l", "move_j"])

    def test_stop_between_lift_and_joint_move(self):
        stop = threading.Event()
        cell = FakeCell(on_move=lambda name: stop.set())  # STOP pressed while the lift runs
        with self.assertRaises(StopRequested):
            go_home(cell, verbose=False, should_stop=stop)
        self.assertEqual(cell.sent, ["move_l"])

    def test_stop_before_start_sends_nothing(self):
        cell = FakeCell()
        with self.assertRaises(StopRequested):
            go_home(cell, verbose=False, should_stop=lambda: True)
        self.assertEqual(cell.sent, [])

    def test_callable_hook_and_no_lift_when_high(self):
        cell = FakeCell(tcp_z=0.40)
        go_home(cell, verbose=False, should_stop=lambda: False)
        self.assertEqual(cell.sent, ["move_j"])

    def test_2mm_tolerance_skips_redundant_lift_when_microns_short_and_lifts_when_5mm_short(self):
        # IK lifts stopping 4-7 um (or 0.5 mm) short of safe_z_m must NOT trigger a redundant refused move_l.
        cell_near = FakeCell(tcp_z=0.25 - 0.0005)
        res_near = go_home(cell_near, safe_z_m=0.25, verbose=False)
        self.assertEqual(cell_near.sent, ["move_j"])
        self.assertFalse(res_near["lifted"])

        # 5 mm below safe_z_m still lifts cleanly before move_j.
        cell_low = FakeCell(tcp_z=0.25 - 0.005)
        res_low = go_home(cell_low, safe_z_m=0.25, verbose=False)
        self.assertEqual(cell_low.sent, ["move_l", "move_j"])
        self.assertTrue(res_low["lifted"])


if __name__ == "__main__":
    unittest.main()
