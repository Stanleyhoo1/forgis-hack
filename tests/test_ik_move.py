"""Unit tests for `forgis.ik_move`: seeded DLS IK, FK-verified segmented moves, `move_l` fallback, and tilt-flip."""

from __future__ import annotations

import math
import threading
import unittest
from pathlib import Path

import numpy as np
from cell_api import CellError, NoAnswer, Unreachable

from forgis import fk
from forgis import tool as _tool
from forgis.cell import MoveRefused, StopRequested
from forgis.ik_move import (
    MIN_FLIP_TIP_CLEARANCE_M,
    SegmentedIKPlan,
    execute_segmented_ik_move,
    is_pose_move_refusal,
    move_l_with_ik_fallback,
    plan_segmented_ik_path,
    plan_tilt_flip_waypoints,
    solve_pose_ik,
)

# Exact refused low pose over the source bin from hardware testing:
# q = deg([-130.7, -90.2, 125.1, -125.2, -89.9, -40.5]), TCP ~(0.252, 0.558, 0.110).
REFUSED_Q_DEG = (-130.7, -90.2, 125.1, -125.2, -89.9, -40.5)
REFUSED_Q_RAD = np.radians(REFUSED_Q_DEG)
REAL_UR_REFUSAL_MSG = "refused: target pose unreachable or outside the robot's safety limits"

# Clean synthetic floor matching the real table (~-20 mm) and source bin floor (~-17 mm).
TEST_FLOOR = {
    "table_plane_abc": [0.0, 0.0, -0.020],
    "plane_abc": [0.0, 0.0, -0.017],
    "source_bin": {"x_min": 0.10, "x_max": 0.35, "y_min": 0.45, "y_max": 0.75},
}


def _pose_from_q(q: np.ndarray) -> list[float]:
    T = fk.fk(q)
    # Use the module's quaternion conversion via fk-consistent check
    from forgis.ik_move import _R_to_quat_xyzw

    quat = _R_to_quat_xyzw(T[:3, :3])
    return [float(v) for v in np.concatenate([T[:3, 3], quat])]


class FakeCell:
    """In-memory fake cell tracking `move_l`, `move_j`, and `stop` calls without touching hardware."""

    def __init__(
        self,
        q_start: np.ndarray,
        *,
        mode: str = "ready",
        move_l_exc: Exception | None = None,
        on_move_j=None,
        on_move_l=None,
    ):
        self.q = np.asarray(q_start, dtype=float).copy()
        self.mode = mode
        self.move_l_exc = move_l_exc
        self.on_move_j = on_move_j
        self.on_move_l = on_move_l
        self.move_l_calls: list[dict] = []
        self.move_j_calls: list[dict] = []
        self.stop_calls: int = 0

    def state(self) -> dict:
        return {
            "mode": self.mode,
            "position": self.q.tolist(),
            "tcp_pose": _pose_from_q(self.q),
        }

    def move_l(self, pose, speed: float = 0.0, acceleration: float = 0.0) -> str:
        self.move_l_calls.append({"pose": list(pose), "speed": speed, "acceleration": acceleration})
        if self.on_move_l is not None:
            self.on_move_l(pose)
        if self.move_l_exc is not None:
            raise self.move_l_exc
        return "move_l ok"

    def move_j(self, joints, speed: float = 0.0, acceleration: float = 0.0) -> str:
        self.move_j_calls.append({"joints": list(joints), "speed": speed, "acceleration": acceleration})
        self.q = np.asarray(joints, dtype=float).copy()
        if self.on_move_j is not None:
            self.on_move_j(len(self.move_j_calls), joints)
        return f"move_j #{len(self.move_j_calls)} ok"

    def stop(self) -> str:
        self.stop_calls += 1
        return "stopped"


class TestPoseMoveRefusalDetection(unittest.TestCase):
    def test_detects_real_ur_pose_refusal(self):
        self.assertTrue(is_pose_move_refusal(REAL_UR_REFUSAL_MSG))
        self.assertTrue(is_pose_move_refusal(CellError(REAL_UR_REFUSAL_MSG)))
        self.assertTrue(is_pose_move_refusal(CellError("move_l refused: target pose unreachable")))
        self.assertTrue(is_pose_move_refusal("REFUSED: pose outside the robot's safety limits"))

    def test_rejects_estop_protective_timeout_and_connection_errors(self):
        non_refusals = [
            None,
            "",
            123,
            CellError("refused: e-stop active"),
            CellError("refused: e_stop latched (safety limits)"),
            CellError("refused: emergency stop pressed (safety limits)"),
            CellError("refused: protective stop triggered"),
            CellError("refused: protective stop - safety limits exceeded"),
            CellError("refused: safeguard stop"),
            CellError("refused: robot fault"),
            CellError("refused: arm is in freedrive, not ready"),
            CellError("refused: speed 2.0 exceeds max"),
            CellError("move_l timed out after 30 s"),
            CellError("refused: timed_out (safety limits)"),
            CellError("refused: cell unreachable"),
            TimeoutError("refused: timed out waiting for safety limits"),
            ConnectionError("connection refused: host unreachable"),
            OSError("network unreachable (refused)"),
            NoAnswer("cell didn't answer: refused unreachable"),
            Unreachable("cell isn't reachable: refused"),
            StopRequested("stop requested: move_l not sent"),
            KeyboardInterrupt(),
        ]
        for err in non_refusals:
            with self.subTest(err=repr(err)):
                self.assertFalse(is_pose_move_refusal(err))


class TestSolvePoseIK(unittest.TestCase):
    def test_recovers_exact_pose_on_same_branch(self):
        T0 = fk.fk(REFUSED_Q_RAD)
        # Verify the exact refused pose TCP matches hardware reading ~(0.252, 0.558, 0.110)
        self.assertAlmostEqual(float(T0[0, 3]), 0.252, places=3)
        self.assertAlmostEqual(float(T0[1, 3]), 0.558, places=3)
        self.assertAlmostEqual(float(T0[2, 3]), 0.110, places=3)

        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] += 0.04  # 4 cm straight up
        q_sol = solve_pose_ik(REFUSED_Q_RAD, target)
        self.assertEqual(q_sol.shape, (6,))
        dp, dr_deg = fk.pose_error(fk.fk(q_sol), target)
        self.assertLess(dp, 5e-4)
        self.assertLess(math.radians(dr_deg), 5e-3)
        # Stays on same branch (small joint delta)
        self.assertLess(float(np.max(np.abs(q_sol - REFUSED_Q_RAD))), math.radians(15.0))

    def test_solves_orientation_change(self):
        pose = _pose_from_q(REFUSED_Q_RAD)
        pose[2] = 0.24
        # Rotate 20 deg around tool Z (yaw)
        from forgis.ik_move import _R_to_quat_xyzw, _quat_xyzw_to_R

        R0 = _quat_xyzw_to_R(np.array(pose[3:7]))
        c, s = math.cos(math.radians(20.0)), math.sin(math.radians(20.0))
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        pose[3:7] = _R_to_quat_xyzw(Rz @ R0).tolist()

        q_sol = solve_pose_ik(REFUSED_Q_RAD, pose)
        dp, dr_deg = fk.pose_error(fk.fk(q_sol), pose)
        self.assertLess(dp, 5e-4)
        self.assertLess(math.radians(dr_deg), 5e-3)

    def test_refuses_unreachable_pose(self):
        far_pose = _pose_from_q(REFUSED_Q_RAD)
        far_pose[0] = 4.0  # 4 m away: well beyond UR12e reach
        with self.assertRaises(MoveRefused):
            solve_pose_ik(REFUSED_Q_RAD, far_pose, max_iters=30)

    def test_refuses_joint_limit_violation(self):
        # Construct a target pose whose joint configuration violates shoulder_lift <= 0 (with margin)
        q_bad = REFUSED_Q_RAD.copy()
        q_bad[1] = math.radians(-0.2)  # inside 1 deg margin of shoulder_lift upper limit 0 deg
        target = _pose_from_q(q_bad)
        q_seed = q_bad.copy()
        q_seed[1] = math.radians(-2.0)
        with self.assertRaises(MoveRefused):
            solve_pose_ik(q_seed, target)

    def test_refuses_excessive_joint_jump(self):
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] += 0.05
        with self.assertRaises(MoveRefused):
            solve_pose_ik(REFUSED_Q_RAD, target, max_joint_jump_rad=math.radians(1.0))

    def test_rejects_malformed_inputs(self):
        pose = _pose_from_q(REFUSED_Q_RAD)
        with self.assertRaises(ValueError):
            solve_pose_ik([0.0, 0.0], pose)
        with self.assertRaises(ValueError):
            solve_pose_ik(REFUSED_Q_RAD, [0.1, 0.2, 0.3])
        with self.assertRaises(ValueError):
            solve_pose_ik(REFUSED_Q_RAD, [0.2, 0.5, 0.2, 0.0, 0.0, 0.0, 0.0])  # zero quat
        bad_pose = list(pose)
        bad_pose[0] = float("nan")
        with self.assertRaises(ValueError):
            solve_pose_ik(REFUSED_Q_RAD, bad_pose)


class TestPlanSegmentedIKPath(unittest.TestCase):
    def test_exact_refused_pose_lift_to_025_passes_all_checks(self):
        """Exact refused pose from hardware: q=deg([-130.7,-90.2,125.1,-125.2,-89.9,-40.5]), z 0.110 -> 0.25."""
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250

        plan = plan_segmented_ik_path(
            REFUSED_Q_RAD,
            target,
            max_step_m=0.05,
            max_sideways_drift_m=0.005,
            monotonic_z_dir="up",
            floor=None,  # uses repo's real config/floor.json
            samples_per_segment=8,
        )
        self.assertIsInstance(plan, SegmentedIKPlan)
        self.assertEqual(len(plan.joint_waypoints), 3)  # ceil(0.140 / 0.05) = 3
        self.assertEqual(len(plan.sampled_joints), 1 + 3 * 8)
        self.assertLess(plan.max_sideways_drift_m, 0.002)  # prompt: verify < 2 mm sideways drift
        self.assertIn("ok:", plan.fk_summary)

        # Verify strict monotonic rise across every linear joint-space sample
        zs = [pt[2] for pt in plan.sampled_tcp_xyz]
        self.assertAlmostEqual(zs[0], 0.1101, places=3)
        self.assertAlmostEqual(zs[-1], 0.2500, places=3)
        for za, zb in zip(zs[:-1], zs[1:]):
            self.assertGreaterEqual(zb, za - 1e-4)

        # Verify final joint target reaches requested TCP pose accurately
        dp, dr_deg = fk.pose_error(fk.fk(plan.joint_waypoints[-1]), target)
        self.assertLess(dp, 5e-4)
        self.assertLess(math.radians(dr_deg), 5e-3)

    def test_monotonic_descent_and_wrong_direction_refusal(self):
        # First solve top pose at z=0.25
        top_pose = _pose_from_q(REFUSED_Q_RAD)
        top_pose[2] = 0.250
        up_plan = plan_segmented_ik_path(REFUSED_Q_RAD, top_pose, monotonic_z_dir="up", floor=TEST_FLOOR)
        q_top = np.array(up_plan.joint_waypoints[-1])

        low_pose = _pose_from_q(REFUSED_Q_RAD)
        down_plan = plan_segmented_ik_path(q_top, low_pose, monotonic_z_dir="down", floor=TEST_FLOOR)
        zs = [pt[2] for pt in down_plan.sampled_tcp_xyz]
        for za, zb in zip(zs[:-1], zs[1:]):
            self.assertLessEqual(zb, za + 1e-4)

        # Requesting monotonic_z_dir="up" on a downward move must be refused
        with self.assertRaises(MoveRefused):
            plan_segmented_ik_path(q_top, low_pose, monotonic_z_dir="up", floor=TEST_FLOOR)
        # Requesting monotonic_z_dir="down" on an upward move must be refused
        with self.assertRaises(MoveRefused):
            plan_segmented_ik_path(REFUSED_Q_RAD, top_pose, monotonic_z_dir="down", floor=TEST_FLOOR)

    def test_refuses_mid_segment_z_dip_when_monotonic_up_required(self):
        top_pose = _pose_from_q(REFUSED_Q_RAD)
        top_pose[2] = 0.250
        q_top = np.array(plan_segmented_ik_path(REFUSED_Q_RAD, top_pose, floor=TEST_FLOOR).joint_waypoints[-1])
        side_pose = _pose_from_q(q_top)
        side_pose[0] -= 0.25  # same target Z, large single joint-space segment dips mid-path in Z
        with self.assertRaises(MoveRefused) as ctx:
            plan_segmented_ik_path(
                q_top,
                side_pose,
                max_step_m=0.50,
                max_sideways_drift_m=0.10,
                monotonic_z_dir="up",
                floor=TEST_FLOOR,
            )
        self.assertIn("not monotonically rising", str(ctx.exception))

    def test_exact_multiple_step_count_has_no_float_rounding_extra_segment(self):
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] += 0.15  # exact 3 * 0.05 m
        plan = plan_segmented_ik_path(REFUSED_Q_RAD, target, max_step_m=0.05, floor=TEST_FLOOR)
        self.assertEqual(len(plan.joint_waypoints), 3)

    def test_horizontal_move_and_long_chunked_fk_verification(self):
        # Start at z=0.25, move 0.25 m horizontally in small 0.03 m steps -> 9 segments * 8 = 73 samples (> MAX_ROWS=45)
        top_pose = _pose_from_q(REFUSED_Q_RAD)
        top_pose[2] = 0.250
        q_top = np.array(plan_segmented_ik_path(REFUSED_Q_RAD, top_pose, floor=TEST_FLOOR).joint_waypoints[-1])

        target = _pose_from_q(q_top)
        target[0] -= 0.25  # x: ~0.252 -> ~0.002, stays well inside workspace & over table
        plan = plan_segmented_ik_path(
            q_top,
            target,
            max_step_m=0.03,
            max_sideways_drift_m=0.005,
            floor=TEST_FLOOR,
            samples_per_segment=8,
        )
        self.assertGreater(len(plan.sampled_joints), fk.MAX_ROWS)
        self.assertLess(plan.max_sideways_drift_m, 0.005)
        self.assertIn("FK batches ok", plan.fk_summary)

    def test_refuses_floor_collision(self):
        # Bin floor is at -0.017 m; pink tips are 0.032 m below TCP; FK requires tips >= 10 mm above floor
        # -> TCP must be >= -0.017 + 0.032 + 0.010 = +0.025 m. Targeting TCP z = 0.015 m violates floor!
        low_target = _pose_from_q(REFUSED_Q_RAD)
        low_target[2] = 0.015
        with self.assertRaises(MoveRefused) as ctx:
            plan_segmented_ik_path(REFUSED_Q_RAD, low_target, floor=TEST_FLOOR)
        self.assertIn("FK safety fence refused", str(ctx.exception))

    def test_refuses_missing_floor_fail_closed(self):
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250
        with self.assertRaises(MoveRefused):
            plan_segmented_ik_path(REFUSED_Q_RAD, target, floor=Path("/nonexistent/floor.json"))

    def test_refuses_excessive_sideways_drift(self):
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250
        # Force single huge segment + tight 0.1 mm sideways drift cap so natural joint-space arc triggers refusal
        with self.assertRaises(MoveRefused) as ctx:
            plan_segmented_ik_path(
                REFUSED_Q_RAD,
                target,
                max_step_m=0.50,
                max_sideways_drift_m=0.0001,
                floor=TEST_FLOOR,
            )
        self.assertIn("sideways XY drift", str(ctx.exception))

    def test_refuses_workspace_violation(self):
        # x = 0.50 exceeds fk.WORKSPACE_X_M[1] = 0.45
        target = _pose_from_q(REFUSED_Q_RAD)
        target[0] = 0.50
        target[2] = 0.25
        with self.assertRaises(MoveRefused) as ctx:
            plan_segmented_ik_path(REFUSED_Q_RAD, target, floor=TEST_FLOOR)
        self.assertIn("FK safety fence refused", str(ctx.exception))


class TestExecuteSegmentedIKMove(unittest.TestCase):
    def test_executes_all_segments_via_move_j(self):
        cell = FakeCell(REFUSED_Q_RAD)
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250

        res = execute_segmented_ik_move(
            cell,
            target,
            max_step_m=0.05,
            monotonic_z_dir="up",
            speed=0.15,
            acceleration=0.5,
            floor=TEST_FLOOR,
        )
        self.assertEqual(res["method"], "segmented_ik")
        self.assertFalse(res["dry_run"])
        self.assertEqual(res["segments_planned"], 3)
        self.assertEqual(res["segments_executed"], 3)
        self.assertEqual(len(cell.move_j_calls), 3)
        for call in cell.move_j_calls:
            self.assertAlmostEqual(call["speed"], 0.15)
            self.assertAlmostEqual(call["acceleration"], 0.5)
        dp, _ = fk.pose_error(fk.fk(cell.q), target)
        self.assertLess(dp, 5e-4)

    def test_dry_run_verifies_without_sending_moves(self):
        cell = FakeCell(REFUSED_Q_RAD)
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250

        res = execute_segmented_ik_move(cell, target, floor=TEST_FLOOR, dry_run=True)
        self.assertTrue(res["dry_run"])
        self.assertEqual(res["segments_planned"], 3)
        self.assertEqual(res["segments_executed"], 0)
        self.assertEqual(cell.move_j_calls, [])

        # Dry run must STILL fail closed on floor collisions
        bad_target = _pose_from_q(REFUSED_Q_RAD)
        bad_target[2] = 0.015
        with self.assertRaises(MoveRefused):
            execute_segmented_ik_move(cell, bad_target, floor=TEST_FLOOR, dry_run=True)
        self.assertEqual(cell.move_j_calls, [])

    def test_should_stop_before_start_and_mid_segment_abort(self):
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250

        # Stop already set before start -> 0 moves sent
        cell0 = FakeCell(REFUSED_Q_RAD)
        with self.assertRaises(StopRequested):
            execute_segmented_ik_move(cell0, target, floor=TEST_FLOOR, should_stop=lambda: True)
        self.assertEqual(cell0.move_j_calls, [])

        # Stop triggered during segment 1 -> segments 2 and 3 NOT sent
        stop_ev = threading.Event()
        cell1 = FakeCell(REFUSED_Q_RAD, on_move_j=lambda idx, _q: stop_ev.set() if idx == 1 else None)
        with self.assertRaises(StopRequested):
            execute_segmented_ik_move(cell1, target, max_step_m=0.05, floor=TEST_FLOOR, should_stop=stop_ev)
        self.assertEqual(len(cell1.move_j_calls), 1)

    def test_refuses_non_ready_mode_and_floor_collision_before_moving(self):
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250

        cell_not_ready = FakeCell(REFUSED_Q_RAD, mode="protective_stop")
        with self.assertRaises(MoveRefused):
            execute_segmented_ik_move(cell_not_ready, target, floor=TEST_FLOOR)
        self.assertEqual(cell_not_ready.move_j_calls, [])

        cell_low = FakeCell(REFUSED_Q_RAD)
        low_target = _pose_from_q(REFUSED_Q_RAD)
        low_target[2] = 0.015
        with self.assertRaises(MoveRefused):
            execute_segmented_ik_move(cell_low, low_target, floor=TEST_FLOOR)
        self.assertEqual(cell_low.move_j_calls, [])

    def test_refuses_invalid_speed_accel_and_bad_should_stop(self):
        cell = FakeCell(REFUSED_Q_RAD)
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250
        with self.assertRaises(MoveRefused):
            execute_segmented_ik_move(cell, target, speed=0.0, floor=TEST_FLOOR)
        with self.assertRaises(MoveRefused):
            execute_segmented_ik_move(cell, target, speed=1.5, floor=TEST_FLOOR)
        with self.assertRaises(MoveRefused):
            execute_segmented_ik_move(cell, target, acceleration=-0.1, floor=TEST_FLOOR)
        with self.assertRaises(TypeError):
            execute_segmented_ik_move(cell, target, should_stop=True, floor=TEST_FLOOR)
        self.assertEqual(cell.move_j_calls, [])


class TestMoveLWithIKFallback(unittest.TestCase):
    def test_move_l_succeeds_without_fallback(self):
        cell = FakeCell(REFUSED_Q_RAD)
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250

        res = move_l_with_ik_fallback(cell, target, speed=0.05, acceleration=0.5, floor=TEST_FLOOR)
        self.assertEqual(res["method"], "move_l")
        self.assertFalse(res["used_fallback"])
        self.assertEqual(len(cell.move_l_calls), 1)
        self.assertEqual(len(cell.move_j_calls), 0)

    def test_falls_back_on_ur_pose_refusal(self):
        cell = FakeCell(REFUSED_Q_RAD, move_l_exc=CellError(REAL_UR_REFUSAL_MSG))
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250

        res = move_l_with_ik_fallback(
            cell,
            target,
            speed=0.05,
            acceleration=0.5,
            floor=TEST_FLOOR,
            max_step_m=0.05,
            monotonic_z_dir="up",
        )
        self.assertEqual(res["method"], "segmented_ik")
        self.assertTrue(res["used_fallback"])
        self.assertEqual(len(cell.move_l_calls), 1)
        self.assertEqual(len(cell.move_j_calls), 3)
        self.assertLess(res["max_sideways_drift_m"], 0.002)
        dp, _ = fk.pose_error(fk.fk(cell.q), target)
        self.assertLess(dp, 5e-4)

    def test_never_falls_back_on_estop_protective_timeout_or_connection(self):
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250

        fatal_errors = [
            CellError("refused: e-stop active"),
            CellError("refused: emergency stop pressed"),
            CellError("refused: protective stop"),
            TimeoutError("move_l timed out"),
            NoAnswer("gateway timeout"),
            Unreachable("cell isn't reachable: 10.0.0.2"),
            ConnectionError("connection refused: host unreachable"),
        ]
        for exc in fatal_errors:
            with self.subTest(exc=repr(exc)):
                cell = FakeCell(REFUSED_Q_RAD, move_l_exc=exc)
                with self.assertRaises(type(exc)):
                    move_l_with_ik_fallback(cell, target, floor=TEST_FLOOR)
                self.assertEqual(len(cell.move_l_calls), 1)
                self.assertEqual(cell.move_j_calls, [])

    def test_should_stop_aborts_before_fallback_after_move_l_refusal(self):
        stop_ev = threading.Event()
        cell = FakeCell(
            REFUSED_Q_RAD,
            move_l_exc=CellError(REAL_UR_REFUSAL_MSG),
            on_move_l=lambda _pose: stop_ev.set(),
        )
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250
        with self.assertRaises(StopRequested):
            move_l_with_ik_fallback(cell, target, floor=TEST_FLOOR, should_stop=stop_ev)
        self.assertEqual(len(cell.move_l_calls), 1)
        self.assertEqual(cell.move_j_calls, [])

    def test_dry_run_sends_neither_move_l_nor_move_j(self):
        cell = FakeCell(REFUSED_Q_RAD)
        target = _pose_from_q(REFUSED_Q_RAD)
        target[2] = 0.250
        res = move_l_with_ik_fallback(cell, target, floor=TEST_FLOOR, dry_run=True)
        self.assertTrue(res["dry_run"])
        self.assertEqual(cell.move_l_calls, [])
        self.assertEqual(cell.move_j_calls, [])

    def test_opt_in_scripted_5mm_floor_margin_and_reject_above_workspace_x(self):
        import json

        from forgis.fallback_pick import FallbackPolicyRunner, FloorConfig, GripperCalibration

        fc = FloorConfig.load()
        gc = GripperCalibration.load()
        fb = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc, dry_run_motions=True)
        fk_floor = fc.to_fk_floor_dict()
        ws_x = (fb.workspace.x_min, fb.workspace.x_max)
        sb = fc.source_bin
        cx = 0.5 * (sb.x_min + sb.x_max)
        cy = 0.5 * (sb.y_min + sb.y_max)
        # Closed-tip +5.0 mm pose above bin floor (tests zero-rise 5 mm scripted margin)
        closed_5mm_z = fc.z_at(cx, cy) + 0.005 + _tool.FINGERTIP_BELOW_TCP_M

        from forgis.ik_move import _R_to_quat_xyzw

        q_down_y = _R_to_quat_xyzw(np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])).tolist()
        q_closed_5mm = solve_pose_ik(REFUSED_Q_RAD, [cx, cy, closed_5mm_z] + q_down_y, max_joint_jump_rad=math.pi)
        lift_target = [cx, cy, fb._effective_transit_z_m()] + q_down_y

        # Default (min_fingertip_floor_m=None): strict 10 mm fk.check_batch refuses +5 mm closed tips
        with self.assertRaises(MoveRefused):
            plan_segmented_ik_path(q_closed_5mm, lift_target, monotonic_z_dir="up", floor=fk_floor)

        # Opt-in min_fingertip_floor_m=0.005 (zero tip rise): succeeds lifting from +5 mm closed tips up to transit_z!
        cell_lift = FakeCell(q_closed_5mm, move_l_exc=CellError(REAL_UR_REFUSAL_MSG))
        res_lift = move_l_with_ik_fallback(
            cell_lift,
            lift_target,
            floor=fk_floor,
            monotonic_z_dir="up",
            min_fingertip_floor_m=0.005,
            workspace_x_m=ws_x,
        )
        self.assertTrue(res_lift["used_fallback"])
        self.assertGreaterEqual(len(cell_lift.move_j_calls), 5)
        self.assertAlmostEqual(float(fk.fk(cell_lift.q)[2, 3]), fb._effective_transit_z_m(), places=3)

        # With zero tip rise, min_fingertip_floor_m=0.001 is STILL clamped >= 5 mm -> refuses +2 mm closed tips!
        too_low_z = fc.z_at(cx, cy) + 0.002 + _tool.FINGERTIP_BELOW_TCP_M
        q_low = solve_pose_ik(q_closed_5mm, [cx, cy, too_low_z] + q_down_y, max_joint_jump_rad=0.5)
        with self.assertRaises(MoveRefused):
            plan_segmented_ik_path(q_low, lift_target, floor=fk_floor, min_fingertip_floor_m=0.001, workspace_x_m=ws_x)

        # Opt-in calibrated gripper_tip_rise_m for real flat-block safe_grasp_z_m (RS PRO 46.5 & WTN 4 40.9):
        q_above = solve_pose_ik(q_closed_5mm, lift_target, max_joint_jump_rad=math.pi)
        for color in ("blue", "beige"):
            w_blk = fb.grasp_width_mm_for_color(color)
            w_pre = fb.preopen_actual_mm(color)
            w_stop = fb.close_stop_actual_mm(color)
            gz = fb.safe_grasp_z_m(cx, cy, width_mm=w_blk)
            d_pre = gc.delta_m(w_pre)
            d_stop = gc.delta_m(w_stop)

            # Pre-open descent succeeds (>= 5 mm actual tips) with gripper_tip_rise_m=delta(preopen)
            plan_desc = plan_segmented_ik_path(
                q_above,
                [cx, cy, gz] + q_down_y,
                monotonic_z_dir="down",
                floor=fk_floor,
                min_fingertip_floor_m=0.005,
                workspace_x_m=ws_x,
                gripper_tip_rise_m=d_pre,
            )
            self.assertGreaterEqual(len(plan_desc.joint_waypoints), 3)

            # Descent 2 mm lower (actual tips < 5 mm) is REFUSED even if min_fingertip_floor_m=0.001 is passed!
            with self.assertRaises(MoveRefused):
                plan_segmented_ik_path(
                    q_above,
                    [cx, cy, gz - 0.002] + q_down_y,
                    monotonic_z_dir="down",
                    floor=fk_floor,
                    min_fingertip_floor_m=0.001,
                    workspace_x_m=ws_x,
                    gripper_tip_rise_m=d_pre,
                )

            # Monotonic-up lift from close-stop (>= 1 mm actual tips) PASSES; < 1 mm actual tips is REFUSED!
            q_grasp = np.asarray(plan_desc.joint_waypoints[-1], dtype=float)
            plan_up = plan_segmented_ik_path(
                q_grasp,
                lift_target,
                monotonic_z_dir="up",
                floor=fk_floor,
                min_fingertip_floor_m=0.001,
                workspace_x_m=ws_x,
                gripper_tip_rise_m=d_stop,
            )
            self.assertGreaterEqual(len(plan_up.joint_waypoints), 3)

            q_sub_1mm = solve_pose_ik(q_grasp, [cx, cy, gz - 0.001] + q_down_y, max_joint_jump_rad=0.5)
            with self.assertRaises(MoveRefused):
                plan_segmented_ik_path(
                    q_sub_1mm,
                    lift_target,
                    monotonic_z_dir="up",
                    floor=fk_floor,
                    min_fingertip_floor_m=0.001,
                    workspace_x_m=ws_x,
                    gripper_tip_rise_m=d_stop,
                )

        # gripper_tip_rise_m outside [0.0, 0.013] or non-finite is strictly rejected
        for bad_rise in (-0.001, 0.014, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                plan_segmented_ik_path(
                    q_closed_5mm,
                    lift_target,
                    floor=fk_floor,
                    min_fingertip_floor_m=0.005,
                    workspace_x_m=ws_x,
                    gripper_tip_rise_m=bad_rise,
                )

        # Real reject_above (x = +0.5433 m > fk.WORKSPACE_X_M[1] = 0.45) release descent & lift
        poses = json.loads((Path(__file__).resolve().parents[1] / "config" / "poses.json").read_text(encoding="utf-8"))
        q_rej = np.radians(poses["reject_above"]["joints_deg"])
        p_rej = _pose_from_q(q_rej)
        self.assertGreater(p_rej[0], fk.WORKSPACE_X_M[1])
        rel_z = fb.safe_release_z_m(p_rej[0], p_rej[1], "reject")
        rel_target = [p_rej[0], p_rej[1], rel_z] + p_rej[3:7]

        # Default (workspace_x_m=None): strict fk.WORKSPACE_X_M refuses x=+0.5433
        with self.assertRaises(MoveRefused):
            plan_segmented_ik_path(q_rej, rel_target, monotonic_z_dir="down", floor=fk_floor)

        # Opt-in workspace_x_m=(ws_x): succeeds on both release descent and post-release lift!
        cell_rej = FakeCell(q_rej, move_l_exc=CellError(REAL_UR_REFUSAL_MSG))
        res_down = move_l_with_ik_fallback(
            cell_rej, rel_target, floor=fk_floor, monotonic_z_dir="down",
            min_fingertip_floor_m=0.005, workspace_x_m=ws_x,
        )
        self.assertTrue(res_down["used_fallback"])
        self.assertAlmostEqual(float(fk.fk(cell_rej.q)[2, 3]), rel_z, places=3)

        res_up = move_l_with_ik_fallback(
            cell_rej, p_rej, floor=fk_floor, monotonic_z_dir="up",
            min_fingertip_floor_m=0.005, workspace_x_m=ws_x,
        )
        self.assertTrue(res_up["used_fallback"])
        self.assertAlmostEqual(float(fk.fk(cell_rej.q)[2, 3]), p_rej[2], places=3)

    def test_move_l_fallback_respects_linear_speed_and_scales_acceleration(self):
        # HIGH #1 + #122.4: IK fallback MUST respect requested Cartesian speed (10 mm/s guarded descent AND
        # 60 mm/s hover/lift) and scale acceleration down proportionally on slow moves!
        start_pose = _pose_from_q(REFUSED_Q_RAD)
        # 1. Guarded 10 mm/s descent (0.110 -> 0.095 m, 15 mm)
        cell_slow = FakeCell(REFUSED_Q_RAD, move_l_exc=CellError(REAL_UR_REFUSAL_MSG))
        target_slow = [start_pose[0], start_pose[1], start_pose[2] - 0.015] + start_pose[3:7]
        res_slow = move_l_with_ik_fallback(
            cell_slow,
            target_slow,
            speed=0.01,
            acceleration=0.8,
            ik_speed=0.15,
            ik_acceleration=0.5,
            floor=TEST_FLOOR,
            monotonic_z_dir="down",
        )
        self.assertTrue(res_slow["used_fallback"])
        self.assertGreaterEqual(len(cell_slow.move_j_calls), 1)
        q_prev = REFUSED_Q_RAD.copy()
        p_prev = np.asarray(start_pose[:3], dtype=float)
        for call in cell_slow.move_j_calls:
            q_next = np.asarray(call["joints"], dtype=float)
            spd = float(call["speed"])
            acc = float(call["acceleration"])
            p_next = fk.fk(q_next)[:3, 3]
            ds = float(np.linalg.norm(p_next - p_prev))
            dq_max = float(np.max(np.abs(q_next - q_prev)))
            eff_linear_v = ds / max(dq_max / spd, 1e-6)
            self.assertLessEqual(eff_linear_v, 0.0105, f"guarded IK fallback exceeded 10 mm/s: {eff_linear_v:.4f}")
            self.assertLess(spd, 0.15)
            self.assertLess(acc, 0.5)
            self.assertGreaterEqual(acc, 0.05)
            q_prev, p_prev = q_next, p_next

        # 2. Hover / lift 60 mm/s move (0.110 -> 0.250 m, 140 mm)
        cell_lift = FakeCell(REFUSED_Q_RAD, move_l_exc=CellError(REAL_UR_REFUSAL_MSG))
        target_lift = [start_pose[0], start_pose[1], 0.250] + start_pose[3:7]
        res_lift = move_l_with_ik_fallback(
            cell_lift,
            target_lift,
            speed=0.06,
            acceleration=0.8,
            ik_speed=0.15,
            ik_acceleration=0.5,
            floor=TEST_FLOOR,
            monotonic_z_dir="up",
        )
        self.assertTrue(res_lift["used_fallback"])
        q_prev = REFUSED_Q_RAD.copy()
        p_prev = np.asarray(start_pose[:3], dtype=float)
        for call in cell_lift.move_j_calls:
            q_next = np.asarray(call["joints"], dtype=float)
            spd = float(call["speed"])
            acc = float(call["acceleration"])
            p_next = fk.fk(q_next)[:3, 3]
            ds = float(np.linalg.norm(p_next - p_prev))
            dq_max = float(np.max(np.abs(q_next - q_prev)))
            eff_linear_v = ds / max(dq_max / spd, 1e-6)
            self.assertLessEqual(eff_linear_v, 0.0605, f"60 mm/s IK fallback exceeded 60 mm/s: {eff_linear_v:.4f}")
            self.assertLessEqual(spd, 0.15 + 1e-9)
            self.assertLessEqual(acc, 0.5 + 1e-9)
            q_prev, p_prev = q_next, p_next

        # 3. Invalid max_linear_speed_m_s is refused fail-closed
        for bad_v in (0.0, -0.01, float("nan"), float("inf")):
            with self.assertRaises(MoveRefused):
                execute_segmented_ik_move(
                    FakeCell(REFUSED_Q_RAD),
                    target_lift,
                    max_linear_speed_m_s=bad_v,
                    floor=TEST_FLOOR,
                    dry_run=True,
                )


class TestPlanTiltFlipWaypoints(unittest.TestCase):
    def test_default_105_deg_flip_keeps_pink_fingertips_and_body_clear(self):
        floor_z = -0.020
        start_xyz = (0.252, 0.558, 0.110)
        pad_xyz = (0.050, 0.560, -0.020)

        wps = plan_tilt_flip_waypoints(start_xyz, pad_xyz, floor_z, tilt_deg=105.0, release_height_m=0.02)
        names = [w.name for w in wps]
        self.assertEqual(
            names,
            ["lift", "above_pad", "tilt_above_pad", "release", "retreat_tilted", "untilt_above_pad"],
        )

        from forgis.ik_move import _quat_xyzw_to_R

        for wp in wps:
            R = _quat_xyzw_to_R(np.array(wp.pose_7d[3:7]))
            # Independent fingertip check via forgis.tool.tips_from_tcp (uses FINGERTIP_BELOW_TCP_M)
            tips = _tool.tips_from_tcp(wp.pose_7d[:3], R[:, 2])
            self.assertAlmostEqual(tips[2], wp.tips_xyz[2], places=9)
            self.assertGreaterEqual(tips[2], floor_z + MIN_FLIP_TIP_CLEARANCE_M - 1e-9)
            self.assertGreaterEqual(wp.tips_clearance_m, MIN_FLIP_TIP_CLEARANCE_M - 1e-9)
            self.assertGreaterEqual(wp.min_tool_clearance_m, MIN_FLIP_TIP_CLEARANCE_M - 1e-9)
            # Finger-opening axis (tool X) must stay horizontal so jaws never plunge downward into the table
            self.assertAlmostEqual(float(R[2, 0]), 0.0, places=9)

        rel = next(w for w in wps if w.name == "release")
        lift = next(w for w in wps if w.name == "lift")
        self.assertGreaterEqual(lift.tips_xyz[2], floor_z + _tool.TRANSIT_TIPS_ABOVE_TABLE_M - 1e-9)
        self.assertEqual(rel.gripper_action, "open")
        self.assertAlmostEqual(rel.pose_7d[0], pad_xyz[0], places=6)
        self.assertAlmostEqual(rel.pose_7d[1], pad_xyz[1], places=6)
        R_rel = _quat_xyzw_to_R(np.array(rel.pose_7d[3:7]))
        T_rel = np.eye(4)
        T_rel[:3, :3] = R_rel
        self.assertAlmostEqual(fk.tool_tilt_deg(T_rel), 105.0, places=4)
        self.assertGreaterEqual(rel.tips_xyz[2], floor_z + 0.02 - 1e-9)

    def test_tiny_release_height_is_clamped_above_floor_plus_5mm(self):
        floor_z = -0.020
        wps = plan_tilt_flip_waypoints(
            (0.25, 0.56, 0.12),
            (0.05, 0.56, -0.020),
            floor_z,
            tilt_deg=0.0,
            release_height_m=0.001,  # below 5 mm: must be clamped up to >= floor_z + 0.005
        )
        rel = next(w for w in wps if w.name == "release")
        self.assertGreaterEqual(rel.tips_xyz[2], floor_z + 0.005 - 1e-9)
        self.assertAlmostEqual(rel.tips_xyz[2], floor_z + 0.005, places=6)
        # At 0 deg tilt, TCP sits exactly FINGERTIP_BELOW_TCP_M above pink tips
        self.assertAlmostEqual(rel.pose_7d[2] - rel.tips_xyz[2], _tool.FINGERTIP_BELOW_TCP_M, places=6)

    def test_raised_pad_and_moderate_tilt(self):
        floor_z = -0.020
        pad_z = 0.010  # 30 mm raised staging pad
        wps = plan_tilt_flip_waypoints(
            (0.25, 0.56, 0.12),
            (0.05, 0.56, pad_z),
            floor_z,
            tilt_deg=45.0,
            release_height_m=0.02,
        )
        rel = next(w for w in wps if w.name == "release")
        # At 45 deg tilt, tips are the lowest point -> tips sit at pad_z + release_height_m
        self.assertAlmostEqual(rel.tips_xyz[2], pad_z + 0.02, places=6)
        self.assertGreaterEqual(rel.tips_xyz[2], floor_z + 0.005)

    def test_rejects_invalid_flip_arguments(self):
        with self.assertRaises(ValueError):
            plan_tilt_flip_waypoints((0.2, 0.5, 0.1), (0.0, 0.5, -0.02), -0.02, tilt_deg=-10.0)
        with self.assertRaises(ValueError):
            plan_tilt_flip_waypoints((0.2, 0.5, 0.1), (0.0, 0.5, -0.02), -0.02, tilt_deg=190.0)
        with self.assertRaises(ValueError):
            plan_tilt_flip_waypoints((0.2, 0.5, 0.1), (0.0, 0.5, -0.02), -0.02, release_height_m=-0.01)
        with self.assertRaises(ValueError):
            plan_tilt_flip_waypoints((0.2, 0.5), (0.0, 0.5, -0.02), -0.02)


if __name__ == "__main__":
    unittest.main()
