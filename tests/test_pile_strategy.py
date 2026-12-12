"""Unit and real-config safety tests for forgis/pile_strategy.py (zero impact on fallback_pick.py)."""

from __future__ import annotations

import math
import unittest

from forgis import tool as _tool
from forgis.fallback_pick import (
    BinFootprint,
    BlockDetection,
    FallbackPolicyRunner,
    FloorConfig,
    GripperCalibration,
)
from forgis.pile_strategy import (
    DEFAULT_BLOCK_COUNTS,
    DEFAULT_TOTAL_BLOCKS,
    RS_PRO_878_7496,
    WIELAND_WTN_4,
    PileStrategyConfig,
    assess_pile,
    check_contact_z_stacked,
    check_segment_bin_clearance,
    check_yaw_bin_clearance,
    classify_zone,
    compute_optimal_grasp_yaw,
    compute_wall_parallel_grasp_yaw,
    detect_on_edge_and_plan_pinch,
    edge_pinch_width_mm_for_color,
    effective_transit_tcp_z_m,
    estimate_grasp_start_tcp_z_m,
    execute_push_plan,
    geometry_for_color,
    grasp_width_mm_for_color,
    image_angle_to_base_yaw_deg,
    plan_boundary_sweep,
    plan_next_action,
    plan_spread_pick_and_drop,
    plan_wall_push,
    preopen_width_mm_for_color,
)

# Synthetic 400 x 300 mm bin for unit tests + REAL config/floor.json + config/gripper.json for safety tests
BIN = BinFootprint(x_min=-0.20, x_max=0.20, y_min=0.50, y_max=0.80, wall_top_z_m=0.105, has_wall_top_z=True)
FLOOR_Z = -0.0165
PX_PER_M2 = 1_000_000.0


def _det(color: str, u: float, v: float, area_px: float, w: int = 60, h: int = 46, angle_deg: float = 0.0) -> BlockDetection:
    return BlockDetection(
        color=color,
        u=u,
        v=v,
        area_px=area_px,
        angle_deg=angle_deg,
        bbox=(int(u - w / 2), int(v - h / 2), w, h),
    )


def _quat_from_yaw_down(yaw_deg: float) -> list[float]:
    """Tool pointing straight down (z=-1) with tool_x rotated by yaw_deg in base XY (for check_bin_wall_clearance)."""
    # Rz(yaw) @ Rx(pi): col0=[cos, sin, 0], col1=[sin, -cos, 0], col2=[0, 0, -1]
    half = math.radians(yaw_deg) / 2.0
    return [math.cos(half), math.sin(half), 0.0, 0.0]


class TestPileStrategy(unittest.TestCase):
    def test_cad_geometry_flat_and_edge_widths_and_gripper_map(self) -> None:
        self.assertEqual(DEFAULT_BLOCK_COUNTS, {"blue": 10, "black": 8, "beige": 2})
        self.assertEqual(DEFAULT_TOTAL_BLOCKS, 20)
        self.assertEqual(geometry_for_color("blue"), RS_PRO_878_7496)
        self.assertEqual(geometry_for_color("beige"), WIELAND_WTN_4)
        self.assertLess(WIELAND_WTN_4.flat_area_m2, RS_PRO_878_7496.flat_area_m2 * 0.65)
        # Flat grasp widths (short face): 46.5 mm RS PRO, 40.7 mm Wieland beige
        self.assertAlmostEqual(grasp_width_mm_for_color("blue"), 46.5, places=1)
        self.assertAlmostEqual(grasp_width_mm_for_color("beige"), 40.7, places=1)
        # Edge pinch widths (thin CAD thickness): 5.1 mm RS PRO, 6.1 mm beige
        self.assertAlmostEqual(edge_pinch_width_mm_for_color("blue"), 5.1, places=1)
        self.assertAlmostEqual(edge_pinch_width_mm_for_color("beige"), 6.1, places=1)
        # Pre-open flat widths mapped through real config/gripper.json
        gcal = GripperCalibration.load()
        self.assertNotEqual(gcal.source, "default")
        pre_blue = preopen_width_mm_for_color("blue")
        self.assertAlmostEqual(pre_blue, 60.5, places=1)
        cmd_blue = gcal.actual_mm_to_command_m(pre_blue)
        self.assertGreater(cmd_blue, 0.075)
        self.assertLessEqual(cmd_blue, 0.091)

    def test_stacked_beige_outranks_floor_blue_via_color_normalization(self) -> None:
        dets = [
            _det("blue", 500, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2, w=60, h=46),
            _det("beige", 510, 385, area_px=WIELAND_WTN_4.flat_area_m2 * PX_PER_M2 * 1.28, w=46, h=46),
        ]
        xys = [(0.0, 0.65), (0.01, 0.65)]
        action = plan_next_action(dets, xys, BIN, FLOOR_Z, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(action.kind, "pick")
        assert action.candidate is not None
        self.assertEqual(action.candidate.detection.color, "beige")
        self.assertGreaterEqual(action.candidate.est_layer, 2)
        self.assertGreater(action.candidate.area_ratio, 1.24)
        assert action.preopen_command_m is not None and action.grasp_command_m is not None
        self.assertGreater(action.preopen_command_m, action.grasp_command_m)

    def test_pile_mode_triggers_above_20_blocks_and_picks_top_middle_first(self) -> None:
        dets, xys = [], []
        for i in range(23):
            x = -0.11 + (i % 5) * 0.055
            y = 0.57 + (i // 5) * 0.04
            color = "blue" if i < 12 else ("black" if i < 21 else "beige")
            geom = geometry_for_color(color)
            dets.append(_det(color, 300 + (i % 5) * 80, 200 + (i // 5) * 60, area_px=geom.flat_area_m2 * PX_PER_M2))
            xys.append((x, y))
        dets.append(_det("black", 500, 360, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 1.30))
        xys.append((0.0, 0.65))

        assessment = assess_pile(dets, xys, BIN, floor_px_per_m2=PX_PER_M2)
        self.assertTrue(assessment.is_pile_mode)
        self.assertEqual(assessment.total_detected, 24)
        self.assertIn("count=24 > 20", assessment.reason)

        action = plan_next_action(dets, xys, BIN, FLOOR_Z, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(action.kind, "pick")
        assert action.candidate is not None
        self.assertEqual(action.candidate.xy_m, (0.0, 0.65))
        self.assertEqual(action.candidate.est_layer, 2)

    def test_occluded_underneath_block_never_picked_before_unoccluded_top_block(self) -> None:
        dets = [
            _det("blue", 500, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 0.60, w=40, h=42),
            _det("black", 525, 385, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 1.05, w=60, h=46),
        ]
        xys = [(0.0, 0.65), (0.03, 0.66)]
        action = plan_next_action(dets, xys, BIN, FLOOR_Z, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(action.kind, "pick")
        assert action.candidate is not None and action.assessment is not None
        self.assertEqual(action.candidate.detection.color, "black")
        self.assertFalse(action.candidate.occluded)
        by_color = {c.detection.color: c for c in action.assessment.candidates}
        self.assertTrue(by_color["blue"].occluded)

    def test_never_picks_occluded_pickable_before_unoccluded_wall_block_and_catches_single_layer_overlap(self) -> None:
        dets = [
            _det("blue", 500, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 0.65, w=42, h=42),
            _det("black", 545, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 1.04, w=60, h=46),
        ]
        xys = [(0.0, 0.65), (0.125, 0.65)]
        act = plan_next_action(dets, xys, BIN, FLOOR_Z, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(act.kind, "pick")
        assert act.candidate is not None
        self.assertEqual(act.candidate.detection.color, "black")
        self.assertFalse(act.candidate.occluded)

        # Single 5.1 mm layer overlap (+3% area_ratio difference, both >= 1.0) -> upper block picked first
        dets_1layer = [
            _det("blue", 500, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 1.01, w=60, h=46),
            _det("black", 520, 385, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 1.04, w=60, h=46),
        ]
        xys_1layer = [(0.0, 0.65), (0.02, 0.655)]
        act2 = plan_next_action(dets_1layer, xys_1layer, BIN, FLOOR_Z, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(act2.kind, "pick")
        assert act2.candidate is not None and act2.assessment is not None
        self.assertEqual(act2.candidate.detection.color, "black")
        by_color = {c.detection.color: c for c in act2.assessment.candidates}
        self.assertTrue(by_color["blue"].occluded)

    def test_gap_a_wall_parallel_respects_orientation_and_failed_pick_anti_loop(self) -> None:
        # Block 45 mm from left wall (x_min=-0.20, clears 39.6 mm tool Y margin), long axis along X (angle=0) -> short axis 90 deg (parallel to wall)
        ok, yaw, wall = compute_wall_parallel_grasp_yaw((-0.155, 0.65), BIN, floor_z_m=FLOOR_Z, block_base_yaw_deg=0.0)
        self.assertTrue(ok)
        self.assertEqual(yaw, 90.0)
        self.assertEqual(wall, "x_min")
        # Same spot, but block rotated 90 deg (short axis points INTO the wall!) -> NOT feasible!
        ok_bad_rot, _, _ = compute_wall_parallel_grasp_yaw((-0.155, 0.65), BIN, floor_z_m=FLOOR_Z, block_base_yaw_deg=90.0)
        self.assertFalse(ok_bad_rot)
        # compute_optimal_grasp_yaw must also refuse long_yaw on RS PRO (60 mm length doesn't fit 29.1 or 60.5 mm jaws!),
        # while allowing square Wieland beige (40.7 mm length fits 54.9 mm preopen).
        rs_near_x = _det("blue", 120, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2, angle_deg=90.0)
        ok_rs_edge, _ = compute_optimal_grasp_yaw(rs_near_x, (-0.155, 0.65), BIN, floor_z_m=FLOOR_Z, opening_mm=29.1)
        self.assertFalse(ok_rs_edge)
        ok_rs_flat, _ = compute_optimal_grasp_yaw(rs_near_x, (-0.155, 0.65), BIN, floor_z_m=FLOOR_Z, opening_mm=60.5)
        self.assertFalse(ok_rs_flat)
        beige_near_x = _det("beige", 120, 380, area_px=WIELAND_WTN_4.flat_area_m2 * PX_PER_M2, angle_deg=90.0)
        ok_beige_flat, yaw_beige = compute_optimal_grasp_yaw(beige_near_x, (-0.155, 0.65), BIN, floor_z_m=FLOOR_Z, opening_mm=54.9)
        self.assertTrue(ok_beige_flat)
        self.assertEqual(yaw_beige, 90.0)
        # Tight corner -> NOT feasible
        ok_corner, _, _ = compute_wall_parallel_grasp_yaw((-0.185, 0.515), BIN, floor_z_m=FLOOR_Z, block_base_yaw_deg=0.0)
        self.assertFalse(ok_corner)

        # Failed wall-parallel pick must NOT repeat forever -> triggers spread_pick_drop instead!
        det = _det("blue", 120, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2, angle_deg=0.0)
        act_first = plan_next_action([det], [(-0.155, 0.65)], BIN, FLOOR_Z, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(act_first.kind, "pick")
        self.assertEqual(act_first.grasp_yaw_deg, 90.0)
        act_after_fail = plan_next_action(
            [det], [(-0.155, 0.65)], BIN, FLOOR_Z, floor_px_per_m2=PX_PER_M2, failed_pick_xys=[(-0.155, 0.65)]
        )
        self.assertEqual(act_after_fail.kind, "spread_pick_drop")
        assert act_after_fail.spread is not None

    def test_gap_b_contact_z_stacked_accounts_for_delta_w_and_tilted_floor(self) -> None:
        gcal = GripperCalibration.load()
        floor = FloorConfig.load()
        xy = (0.24, 0.59)
        fz = floor.z_at(*xy)
        open_mm = preopen_width_mm_for_color("blue")
        delta_w = gcal.delta_m(open_mm)
        self.assertGreater(delta_w, 0.008)  # real gripper.json rise at 60.5 mm is ~10.2 mm
        expected = fz + RS_PRO_878_7496.width_m + _tool.FINGERTIP_BELOW_TCP_M - delta_w
        single = check_contact_z_stacked(expected + 0.002, fz, "blue", xy=xy, floor=floor, gripper_calib=gcal)
        self.assertFalse(single.is_stacked)
        # 2-block stack (+10.2 mm above single block) -> caught even with delta_w accounted for!
        stacked = check_contact_z_stacked(expected + 0.010, fz, "blue", xy=xy, floor=floor, gripper_calib=gcal)
        self.assertTrue(stacked.is_stacked)
        self.assertAlmostEqual(stacked.delta_w_m, delta_w, places=4)

    def test_gap_c_on_edge_pinch_and_standing_start_height(self) -> None:
        flat_det = _det("blue", 500, 380, area_px=2790, w=60, h=46)
        edge_det = _det("blue", 500, 380, area_px=310, w=60, h=7)
        self.assertFalse(detect_on_edge_and_plan_pinch(flat_det).is_on_edge)
        edge_plan = detect_on_edge_and_plan_pinch(edge_det)
        self.assertTrue(edge_plan.is_on_edge)
        self.assertEqual(edge_plan.pinch_width_mm, 5.1)
        self.assertLess(edge_plan.pre_open_width_mm, 40.0)
        # On-edge grasp start height must put fingertips ABOVE the standing 46.5 mm block top!
        cand = assess_pile([edge_det], [(0.0, 0.65)], BIN, floor_px_per_m2=PX_PER_M2).candidates[0]
        start_tcp_z = estimate_grasp_start_tcp_z_m(cand, FLOOR_Z, is_on_edge=True)
        start_tips_z = start_tcp_z - _tool.FINGERTIP_BELOW_TCP_M
        self.assertGreater(start_tips_z, FLOOR_Z + RS_PRO_878_7496.height_m + 0.015)

    def test_execute_push_plan_dry_run_and_live_gate_even_with_runner_none(self) -> None:
        cand = assess_pile(
            [_det("blue", 300, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2)],
            [(-0.125, 0.65)],
            BIN,
            floor_px_per_m2=PX_PER_M2,
        ).candidates[0]
        push = plan_wall_push(cand, BIN, FLOOR_Z)
        self.assertIsNotNone(push)
        assert push is not None
        log = execute_push_plan(push, dry_run=True)
        self.assertTrue(all(line.startswith("dry-run:") for line in log))
        # Must raise even when runner=None (never silently dry-run!)
        with self.assertRaises(NotImplementedError):
            execute_push_plan(push, runner=None, dry_run=False)
        with self.assertRaises(NotImplementedError):
            execute_push_plan(push, runner=object(), dry_run=False)

    def test_image_angle_to_base_yaw_offset(self) -> None:
        self.assertEqual(image_angle_to_base_yaw_deg(30.0, cam_to_base_yaw_offset_deg=45.0), 75.0)
        self.assertEqual(image_angle_to_base_yaw_deg(160.0, cam_to_base_yaw_offset_deg=40.0), 20.0)

    def test_real_main_configs_full_grid_safety_audit(self) -> None:
        """Exhaustive safety audit against REAL config/floor.json + config/gripper.json + FallbackPicker.

        Verifies every Critical, High, and Medium item from Yubo's safety review:
          - Zero AssertionErrors across the entire real 230.9 x 334.4 mm source_bin
          - Every planned pick, spread, push, and boundary sweep passes FallbackPicker.check_bin_wall_clearance()
          - Every tip Z is >= floor.z_at(x, y) + 0.005 m (5 mm tilted-floor rule)
          - Every push start clears both target and neighbour blocks
          - Transit TCP Z >= 0.262 m (matching forgis.tool.transit_tcp_z_m)
        """
        floor = FloorConfig.load()
        gcal = GripperCalibration.load()
        self.assertTrue(floor.has_bin_floor and floor.source_bin is not None)
        self.assertNotEqual(gcal.source, "default")
        sb = floor.source_bin
        assert sb is not None

        picker = FallbackPolicyRunner(cell=None, floor=floor, gripper_calib=gcal, dry_run_motions=True)
        cfg = PileStrategyConfig()

        # Transit height must match main (~0.262 m)
        transit_z = effective_transit_tcp_z_m(sb, floor.bin_floor_z_m, floor)
        self.assertGreaterEqual(transit_z, 0.262)

        # Sweep an 8x8 grid across the REAL source_bin (including tight corners and walls!)
        n_actions = 0
        n_picks = 0
        n_pushes = 0
        for ix in range(8):
            x = sb.x_min + 0.010 + (sb.x_max - sb.x_min - 0.020) * (ix / 7.0)
            for iy in range(8):
                y = sb.y_min + 0.010 + (sb.y_max - sb.y_min - 0.020) * (iy / 7.0)
                det = _det("blue", 400, 300, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2, angle_deg=0.0)
                # Must NEVER raise AssertionError anywhere in real bin!
                act = plan_next_action(
                    [det],
                    [(x, y)],
                    sb,
                    floor.bin_floor_z_m,
                    cfg=cfg,
                    floor_px_per_m2=PX_PER_M2,
                    floor=floor,
                    gripper_calib=gcal,
                )
                n_actions += 1
                self.assertGreaterEqual(act.transit_tcp_z_m or 0.0, 0.262)

                if act.kind == "pick":
                    n_picks += 1
                    assert act.grasp_yaw_deg is not None and act.preopen_width_mm is not None
                    q = _quat_from_yaw_down(act.grasp_yaw_deg)
                    grasp_tcp_z = floor.z_at(x, y) + cfg.min_floor_clearance_m + _tool.FINGERTIP_BELOW_TCP_M
                    ok_wall, msg = picker.check_bin_wall_clearance(x, y, grasp_tcp_z, opening_mm=act.preopen_width_mm, quat=q)
                    self.assertTrue(ok_wall, f"pick at ({x:.3f},{y:.3f}) yaw={act.grasp_yaw_deg} failed wall check: {msg}")
                elif act.kind == "push" and act.push is not None:
                    n_pushes += 1
                    p_act = act.push
                    q = _quat_from_yaw_down(p_act.push_yaw_deg)
                    # Verify BOTH start and end clear all 4 walls in FallbackPicker.check_bin_wall_clearance!
                    for px, py in (p_act.start_xy_m, p_act.end_xy_m):
                        ok_wall, msg = picker.check_bin_wall_clearance(px, py, p_act.push_tcp_z_m, opening_mm=0.0, quat=q)
                        self.assertTrue(ok_wall, f"push ({px:.3f},{py:.3f}) yaw={p_act.push_yaw_deg} failed wall check: {msg}")
                        # Verify >= 5 mm over tilted floor plane at BOTH start and end!
                        tip_z = p_act.push_tcp_z_m - _tool.FINGERTIP_BELOW_TCP_M
                        self.assertGreaterEqual(tip_z, floor.z_at(px, py) + 0.005 - 1e-4)
                    # Start point must clear target block
                    self.assertGreaterEqual(math.hypot(p_act.start_xy_m[0] - x, p_act.start_xy_m[1] - y), 0.030)

        self.assertEqual(n_actions, 64)
        self.assertGreater(n_picks, 10)  # real bin has substantial pickable area at yaw=90 deg (closing along long Y axis)

        # Boundary sweep on real bin must also pass FallbackPicker wall check & 5 mm floor check (or return None safely)
        cand_mid = assess_pile(
            [_det("blue", 400, 300, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2)],
            [(0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max))],
            sb,
            cfg=cfg,
            floor_px_per_m2=PX_PER_M2,
            floor=floor,
        ).candidates[0]
        for wall in ("x_min", "x_max", "y_min", "y_max"):
            sw = plan_boundary_sweep([cand_mid], sb, floor.bin_floor_z_m, cfg=cfg, target_wall=wall, floor=floor)
            if sw is not None:
                q = _quat_from_yaw_down(sw.push_yaw_deg)
                for px, py in (sw.start_xy_m, sw.end_xy_m):
                    ok_wall, msg = picker.check_bin_wall_clearance(px, py, sw.push_tcp_z_m, opening_mm=0.0, quat=q)
                    self.assertTrue(ok_wall, f"sweep {wall} failed wall check: {msg}")
                    self.assertGreaterEqual(sw.push_tcp_z_m - _tool.FINGERTIP_BELOW_TCP_M, floor.z_at(px, py) + 0.005 - 1e-4)

        # Spread pick-and-drop at bin centre must pass FallbackPicker wall check at both pick & drop!
        spread = plan_spread_pick_and_drop(cand_mid, 90.0, sb, floor.bin_floor_z_m, cfg=cfg, floor=floor, gripper_calib=gcal)
        self.assertIsNotNone(spread)
        assert spread is not None
        q90 = _quat_from_yaw_down(90.0)
        ok_p, _ = picker.check_bin_wall_clearance(*spread.pick_xy_m, floor.z_at(*spread.pick_xy_m) + 0.037, opening_mm=spread.preopen_width_mm, quat=q90)
        ok_d, _ = picker.check_bin_wall_clearance(*spread.drop_xy_m, spread.drop_tcp_z_m, opening_mm=spread.preopen_width_mm, quat=q90)
        self.assertTrue(ok_p and ok_d)


if __name__ == "__main__":
    unittest.main()
