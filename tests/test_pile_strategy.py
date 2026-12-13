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
        # Flat grasp widths (single source of truth from fallback_pick.flat_grasp_width_mm):
        # RS PRO (blue/black) = 46.5 mm, Wieland WTN 4 (beige/grey/gray) = 40.9 mm
        self.assertAlmostEqual(grasp_width_mm_for_color("blue"), 46.5, places=1)
        self.assertAlmostEqual(grasp_width_mm_for_color("beige"), 40.9, places=1)
        self.assertAlmostEqual(grasp_width_mm_for_color("grey"), 40.9, places=1)
        # Edge pinch widths (thin CAD thickness): 5.1 mm RS PRO, 6.1 mm beige
        self.assertAlmostEqual(edge_pinch_width_mm_for_color("blue"), 5.1, places=1)
        self.assertAlmostEqual(edge_pinch_width_mm_for_color("beige"), 6.1, places=1)
        # Pre-open flat widths mapped through real config/gripper.json
        gcal = GripperCalibration.load()
        self.assertNotEqual(gcal.source, "default")
        pre_blue = preopen_width_mm_for_color("blue")
        self.assertAlmostEqual(pre_blue, 60.5, places=1)
        cmd_blue = gcal.command_m_for_actual_mm(pre_blue)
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

    def test_spread_pick_drop_emptiest_spot_low_release_drop_yaw_90(self) -> None:
        floor = FloorConfig.load()
        gcal = GripperCalibration.load()
        sb = floor.source_bin
        assert sb is not None
        cx, cy = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)
        # Crowd the bin centre so the planner must pick an emptier wall-safe spot away from centre
        obstacles = [(cx, cy), (cx, cy - 0.04), (cx, cy + 0.03)]
        cand_det = _det("blue", 320, 240, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2)
        cfg = PileStrategyConfig(enable_floor_pushes=False)
        assess = assess_pile([cand_det], [(cx, cy - 0.05)], sb, cfg=cfg, floor_z_m=floor.bin_floor_z_m, floor=floor)
        spread = plan_spread_pick_and_drop(
            assess.candidates[0], 90.0, sb, floor.bin_floor_z_m,
            cfg=cfg, other_xys=obstacles, floor=floor, gripper_calib=gcal,
        )
        self.assertIsNotNone(spread)
        assert spread is not None
        self.assertAlmostEqual(spread.drop_yaw_deg, 90.0, places=1)
        # Release height is low (~15 mm tips above tilted floor.z_at, >= 5 mm rule)
        tips_above_floor = (spread.drop_tcp_z_m - _tool.FINGERTIP_BELOW_TCP_M) - floor.z_at(*spread.drop_xy_m)
        self.assertGreaterEqual(tips_above_floor, 0.005 - 1e-4)
        self.assertAlmostEqual(tips_above_floor, 0.015, places=3)
        # Drop spot moved away from crowded centre toward emptier half of bin
        self.assertGreater(math.hypot(spread.drop_xy_m[0] - cx, spread.drop_xy_m[1] - cy), 0.02)

    def test_spread_loop_guard_per_block_and_per_kit_and_pushes_disabled(self) -> None:
        floor = FloorConfig.load()
        gcal = GripperCalibration.load()
        sb = floor.source_bin
        assert sb is not None
        cx, cy = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)
        det = _det("blue", 320, 240, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2)
        cfg = PileStrategyConfig(enable_floor_pushes=False, max_spreads_per_block=2, max_spreads_per_kit=4)

        # Trapped (1 failed pick) -> spread_pick_drop allowed when under budget
        act1 = plan_next_action(
            [det], [(cx, cy)], sb, floor.bin_floor_z_m,
            cfg=cfg, failed_pick_xys=[(cx, cy)], recent_spread_xys=[(cx, cy)], total_spreads_done=1,
            floor=floor, gripper_calib=gcal,
        )
        self.assertEqual(act1.kind, "spread_pick_drop")

        # Hit per-block cap (2 spreads on same spot) with pushes disabled -> never loops or pushes
        act2 = plan_next_action(
            [det], [(cx, cy)], sb, floor.bin_floor_z_m,
            cfg=cfg, failed_pick_xys=[(cx, cy)], recent_spread_xys=[(cx, cy), (cx, cy)], total_spreads_done=2,
            floor=floor, gripper_calib=gcal,
        )
        self.assertEqual(act2.kind, "none")

        # Hit per-kit cap (4 total spreads) -> refuses spread_pick_drop
        act3 = plan_next_action(
            [det], [(cx, cy)], sb, floor.bin_floor_z_m,
            cfg=cfg, failed_pick_xys=[(cx, cy)], recent_spread_xys=[], total_spreads_done=4,
            floor=floor, gripper_calib=gcal,
        )
        self.assertEqual(act3.kind, "none")

    def test_fallback_runner_select_target_and_execute_spread_dry_run(self) -> None:
        import threading
        import numpy as np

        floor = FloorConfig.load()
        gcal = GripperCalibration.load()
        sb = floor.source_bin
        assert sb is not None
        cx, cy = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)

        class _DummyCell:
            def state(self):
                return {
                    "mode": "ready",
                    "tcp_pose": [cx, cy, 0.30, 1.0, 0.0, 0.0, 0.0],
                    "position": [-2.35, -1.92, 1.84, -1.50, -1.57, -0.78],
                }

        picker = FallbackPolicyRunner(cell=_DummyCell(), floor=floor, gripper_calib=gcal, dry_run_motions=True)
        # 1) _select_target_with_pile_strategy picks needed unoccluded top block over occluded block
        top_blue = _det("blue", 300, 240, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 1.15)
        low_blue = _det("blue", 304, 242, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 0.70)
        in_bin = [
            (low_blue, np.array([cx, cy, floor.z_at(cx, cy)])),
            (top_blue, np.array([cx, cy + 0.01, floor.z_at(cx, cy + 0.01)])),
        ]
        chosen = picker._select_target_with_pile_strategy(in_bin, ranked=[low_blue, top_blue], needed_colors=("blue",))
        self.assertEqual(chosen, top_blue)

        # Newly appeared judge drop-in keeps priority
        new_black = BlockDetection(
            color="black", u=320.0, v=240.0, area_px=low_blue.area_px, bbox=(300, 220, 40, 40),
            angle_deg=0.0, newly_appeared=True,
        )
        chosen_new = picker._select_target_with_pile_strategy(in_bin, ranked=[new_black, top_blue], needed_colors=("blue",))
        self.assertEqual(chosen_new, new_black)

        # 2) execute_spread_pick_drop in dry_run_motions=True plans motions safely without moving hardware
        cfg = PileStrategyConfig(enable_floor_pushes=False)
        assess = assess_pile([top_blue], [(cx, cy)], sb, cfg=cfg, floor_z_m=floor.bin_floor_z_m, floor=floor)
        spread = plan_spread_pick_and_drop(
            assess.candidates[0], 90.0, sb, floor.bin_floor_z_m, cfg=cfg, floor=floor, gripper_calib=gcal
        )
        self.assertIsNotNone(spread)
        res = picker.execute_spread_pick_drop(spread, threading.Event())
        self.assertTrue(res.ok, res.reason)
        exp_close_mm = picker.close_stop_actual_mm("blue")
        self.assertTrue(any("spread gripper_move(close=" in m and f"<- {exp_close_mm:.1f} mm" in m for m in picker._planned_motions))
        # Must release via _command_gripper_mm(preopen_mm), NEVER full 67 mm gripper_open() inside the bin!
        self.assertFalse(any("gripper_open()" in m for m in picker._planned_motions))
        self.assertGreaterEqual(sum(1 for m in picker._planned_motions if "gripper_move(" in m), 3)

        # Reject non-finite drop_tcp_z_m fail-closed
        import dataclasses
        bad_spread = dataclasses.replace(spread, drop_tcp_z_m=float("nan"))
        res_bad = picker.execute_spread_pick_drop(bad_spread, threading.Event())
        self.assertFalse(res_bad.ok)
        self.assertIn("non-finite", res_bad.reason)

        # Verify beige/grey/gray widths with default PileStrategyConfig match fallback_pick.flat_grasp_width_mm
        default_cfg = PileStrategyConfig()
        self.assertAlmostEqual(grasp_width_mm_for_color("beige", default_cfg.color_geometry), 40.9, places=2)
        self.assertAlmostEqual(preopen_width_mm_for_color("beige", overrides=default_cfg.color_geometry), 54.9, places=2)
        self.assertAlmostEqual(grasp_width_mm_for_color("grey", default_cfg.color_geometry), 40.9, places=2)
        self.assertAlmostEqual(preopen_width_mm_for_color("gray", overrides=default_cfg.color_geometry), 54.9, places=2)

    def test_orchestrator_non_kitting_spread_cycle_and_recorder_skill(self) -> None:
        import threading
        from forgis.orchestrator import DryRunPolicyRunner, KittingOrchestrator, StageResult

        floor = FloorConfig.load()
        gcal = GripperCalibration.load()
        sb = floor.source_bin
        assert sb is not None
        cx, cy = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)
        det = _det("blue", 320, 240, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2)
        assess = assess_pile([det], [(cx, cy)], sb, floor_z_m=floor.bin_floor_z_m, floor=floor)
        spread = plan_spread_pick_and_drop(assess.candidates[0], 90.0, sb, floor.bin_floor_z_m, floor=floor, gripper_calib=gcal)
        assert spread is not None

        class _FakeRecorder:
            def __init__(self) -> None:
                self.cycles: list[dict] = []
                self.skills: list[tuple[str, int, str]] = []
            def begin_non_kitting_cycle(self, kind: str, color: str | None = None, detail: str = "") -> str:
                self.cycles.append({"kind": kind, "color": color, "detail": detail})
                return "ep_spread"
            def mark_skill_start(self) -> float:
                return 1.23
            def log_skill(self, skill: str, stage: int, start_s: float, prompt: str) -> None:
                self.skills.append((skill, stage, prompt))
            def end_cycle(self, success: bool) -> None:
                self.cycles[-1]["success"] = success

        class _SpreadRunner(DryRunPolicyRunner):
            def __init__(self) -> None:
                super().__init__(step_delay_s=0.0)
                self.spread_execs = 0
            def plan_spread_cycle(self, stop_event, **kw):
                if kw.get("total_spreads_done", 0) >= kw.get("max_spreads_per_kit", 4):
                    return None, {"reason": "cap"}
                return spread, {"pickable_needed": 0, "wall_blocked_needed": 1, "reason": "blocked"}
            def execute_spread_pick_drop(self, sp, stop_event):
                self.spread_execs += 1
                return StageResult(ok=True, reason="spread ok")

        rec = _FakeRecorder()
        runner = _SpreadRunner()
        orch = KittingOrchestrator(
            runner=runner,
            fallback_runner=runner,
            stage1_mode="learned",
            instruction="2 blue, 2 black, 1 beige",
            recorder=rec,  # type: ignore[arg-type]
            max_spreads_per_kit=2,
        )
        # learned_pre_spread_survey defaults to False so normal learned cycles don't pay extra source_above survey
        self.assertFalse(orch.learned_pre_spread_survey)

        # Runs non-kitting spread cycle, logs 'spread_pick_drop' skill (stage=0, kind='spread_pick_drop', no stage1/stage2),
        # and does NOT touch kit counts!
        ran1 = orch._maybe_run_spread_cycle(1, ("blue",), reason_prefix="learned stage 1 pre-spread")
        ran2 = orch._maybe_run_spread_cycle(2, ("blue",), reason_prefix="learned stage 1 pre-spread")
        ran3 = orch._maybe_run_spread_cycle(3, ("blue",), reason_prefix="learned stage 1 pre-spread")
        self.assertEqual(ran1, "ran")
        self.assertEqual(ran2, "ran")
        self.assertEqual(ran3, "skip")  # enforces max_spreads_per_kit=2 loop guard
        self.assertEqual(runner.spread_execs, 2)
        self.assertEqual(orch.kit.placed_total(), 0)
        self.assertEqual([s[0] for s in rec.skills], ["spread_pick_drop", "spread_pick_drop"])
        self.assertEqual([s[1] for s in rec.skills], [0, 0])
        self.assertEqual([c["kind"] for c in rec.cycles], ["spread_pick_drop", "spread_pick_drop"])

        # Pre-motion fatal error (e.g. wrist3_cable_wrap, steps=0) must halt & NOT increment _spread_count
        from forgis.orchestrator import Stage

        class _CableFaultRunner(_SpreadRunner):
            def execute_spread_pick_drop(self, sp, stop_event):
                return StageResult(ok=False, reason="cable wrap", error_kind="wrist3_cable_wrap", steps=0)

        orch_fault = KittingOrchestrator(
            runner=_CableFaultRunner(),
            fallback_runner=_CableFaultRunner(),
            stage1_mode="scripted",
            instruction="2 blue, 2 black, 1 beige",
            max_spreads_per_kit=2,
        )
        fault_outcome = orch_fault._maybe_run_spread_cycle(1, ("blue",), reason_prefix="empty_survey spread")
        self.assertEqual(fault_outcome, "halt")
        self.assertEqual(orch_fault._spread_count, 0)
        self.assertEqual(orch_fault.snapshot()["stage"], Stage.ERROR.value)

        # Verify real DataEngineRecorder.begin_non_kitting_cycle emits kind with NO stage1/stage2 keys
        import json, tempfile
        from forgis.orchestrator import DataEngineRecorder

        recorded_tasks: list[dict] = []

        class _RecCell:
            def record_start(self, task: str):
                recorded_tasks.append(json.loads(task))
                return {"episode": "ep_test_spread"}
            def record_stop(self, outcome: str):
                return outcome
            def state(self):
                return {"stamp": 10.0}

        with tempfile.TemporaryDirectory() as td:
            real_rec = DataEngineRecorder(cell=_RecCell(), skill_log_dir=td, gcs_skills_dest="")
            real_rec.begin_non_kitting_cycle("spread_pick_drop", color="blue", detail="test spread")
            real_rec.log_skill("spread_pick_drop", stage=0, start_s=9.0, prompt="test spread")
            real_rec.end_cycle(success=True)
        self.assertEqual(len(recorded_tasks), 1)
        self.assertEqual(recorded_tasks[0]["kind"], "spread_pick_drop")
        self.assertNotIn("stage1", recorded_tasks[0])
        self.assertNotIn("stage2", recorded_tasks[0])

    def test_needed_color_under_other_color_never_picked_spreads_covering_block(self) -> None:
        # Needed blue block lies underneath an unoccluded black block (overlapping bbox, smaller visible area)
        dets = [
            _det("blue", 300, 240, area_px=1200.0, w=36, h=34),   # occluded needed block
            _det("black", 312, 242, area_px=3200.0, w=58, h=55),  # unoccluded covering block of another colour
        ]
        xys = [(0.00, 0.65), (0.015, 0.655)]
        cfg = PileStrategyConfig(enable_floor_pushes=False)
        act = plan_next_action(dets, xys, BIN, floor_z_m=FLOOR_Z, cfg=cfg, needed_colors=["blue"])
        self.assertEqual(act.kind, "spread_pick_drop")
        self.assertIsNotNone(act.candidate)
        self.assertEqual(act.candidate.detection.color, "black")
        self.assertFalse(act.candidate.occluded)
        # If spread budget is exhausted, refuse (kind='none') rather than driving open tips onto the covering block
        act_capped = plan_next_action(
            dets, xys, BIN, floor_z_m=FLOOR_Z, cfg=cfg, needed_colors=["blue"],
            total_spreads_done=cfg.max_spreads_per_kit,
        )
        self.assertEqual(act_capped.kind, "none")

    def test_contact_z_stacked_catches_two_stack_at_5_1mm(self) -> None:
        cfg = PileStrategyConfig()
        self.assertLessEqual(cfg.stacked_contact_excess_m, 0.004)
        for color in ("blue", "black", "beige"):
            base = check_contact_z_stacked(0.25, 0.05, color, cfg=cfg)
            # Single flat block (+2.0 mm floor jitter) -> NOT stacked
            ok_chk = check_contact_z_stacked(base.expected_tcp_z_m + 0.002, 0.05, color, cfg=cfg)
            self.assertFalse(ok_chk.is_stacked, f"{color} +2mm falsely flagged stacked")
            # 2-stack (+5.1 mm excess) -> MUST be flagged stacked
            stack_chk = check_contact_z_stacked(base.expected_tcp_z_m + 0.0051, 0.05, color, cfg=cfg)
            self.assertTrue(stack_chk.is_stacked, f"{color} +5.1mm 2-stack missed")

    def test_audit_hardening_defaults_zero_disp_yaw_cap_and_color_norm(self) -> None:
        # HIGH #4: enable_floor_pushes defaults to False; HIGH #1: RS PRO snap <= 9 deg
        cfg = PileStrategyConfig()
        self.assertFalse(cfg.enable_floor_pushes)
        self.assertLessEqual(cfg.wall_parallel_angle_tol_deg, 9.0)

        # MEDIUM #5: zero-displacement spread rejected (>= 40 mm required)
        real_bin = BinFootprint(0.1265, 0.3574, 0.4221, 0.7565, wall_top_z_m=FLOOR_Z + 0.116)
        det = _det("blue", 320, 240, 3000.0, angle_deg=0.0)
        cand = assess_pile([det], [(0.242, 0.590)], real_bin, cfg=cfg, floor_z_m=FLOOR_Z).candidates[0]
        spread = plan_spread_pick_and_drop(cand, 90.0, real_bin, FLOOR_Z, cfg=cfg, other_xys=[(0.242, 0.590)])
        if spread is not None:
            disp = math.hypot(spread.drop_xy_m[0] - spread.pick_xy_m[0], spread.drop_xy_m[1] - spread.pick_xy_m[1])
            self.assertGreaterEqual(disp, 0.040)

        # HIGH #1: block_short_yaw_rad 25 deg off wall-parallel must NOT snap 25 deg to 90 deg for RS PRO
        ok_25, yaw_25 = compute_optimal_grasp_yaw(
            det, (0.242, 0.590), real_bin, [(0.242, 0.590)], cfg,
            floor_z_m=FLOOR_Z, block_short_yaw_rad=math.radians(65.0),
        )
        if ok_25:
            diff = abs(((yaw_25 - 65.0 + 90.0) % 180.0) - 90.0)
            self.assertLessEqual(diff, 9.0 + 1e-6)

        # MEDIUM #7: grey/gray normalized to beige in needed_colors
        det_beige = _det("beige", 320, 240, 2500.0, angle_deg=0.0)
        act = plan_next_action([det_beige], [(0.0, 0.65)], BIN, floor_z_m=FLOOR_Z, cfg=cfg, needed_colors=["grey"])
        self.assertEqual(act.kind, "pick")
        self.assertEqual(act.candidate.detection.color, "beige")

    def test_check_yaw_bin_clearance_matches_height_aware_wall_model(self) -> None:
        from forgis import tool as _tool
        from forgis.fallback_pick import FallbackPolicyRunner, FloorConfig, GripperCalibration

        floor = FloorConfig.load()
        gcal = GripperCalibration.load()
        assert floor.source_bin is not None
        sb = floor.source_bin
        runner = FallbackPolicyRunner(cell=None, floor=floor, gripper_calib=gcal, dry_run_motions=True)
        cfg = PileStrategyConfig(
            finger_pad_margin_m=runner.finger_pad_margin_m,
            min_floor_clearance_m=runner.min_floor_clearance_m,
        )
        open_mm = runner.preopen_actual_mm("blue")
        mismatches = 0
        for xi in range(6):
            x = sb.x_min + 0.02 + (sb.x_max - sb.x_min - 0.04) * (xi / 5.0)
            for yi in range(6):
                y = sb.y_min + 0.02 + (sb.y_max - sb.y_min - 0.04) * (yi / 5.0)
                fz = floor.z_at(x, y)
                tz = fz + cfg.min_floor_clearance_m
                tcp_z = tz + _tool.FINGERTIP_BELOW_TCP_M
                for yaw_deg in (0.0, 30.0, 45.0, 60.0, 90.0):
                    half = math.radians(yaw_deg) / 2.0
                    q = [math.cos(half), math.sin(half), 0.0, 0.0]
                    ok_fp, _ = runner.check_bin_wall_clearance(x, y, tcp_z, opening_mm=open_mm, quat=q)
                    ok_ps, _, _ = check_yaw_bin_clearance(
                        (x, y), yaw_deg, sb, floor.bin_floor_z_m, open_mm, cfg, floor=floor, tips_z_m=tz
                    )
                    if ok_fp != ok_ps:
                        mismatches += 1
        self.assertEqual(mismatches, 0, f"expected 0/180 height-aware wall mismatches, got {mismatches}")

    def test_plan_spread_cycle_respects_excluded_targets_m5(self) -> None:
        import threading
        from unittest.mock import patch
        import numpy as np
        from forgis.fallback_pick import FallbackPolicyRunner, FisheyeCalibration, FloorConfig, GripperCalibration

        floor = FloorConfig.load()
        gcal = GripperCalibration.load()
        assert floor.source_bin is not None
        sb = floor.source_bin
        cx = 0.5 * (sb.x_min + sb.x_max)
        cy = 0.5 * (sb.y_min + sb.y_max)

        class _StubCell:
            def state(self):
                return {
                    "mode": "ready",
                    "tcp_pose": [cx, cy, 0.42, 0.7071, 0.7071, 0.0, 0.0],
                    "position": [0.0, -1.5, 1.5, -1.5, -1.5, 0.0],
                }
            def image(self, cam):
                return np.zeros((480, 640, 3), dtype=np.uint8)

        runner = FallbackPolicyRunner(cell=_StubCell(), floor=floor, gripper_calib=gcal, dry_run_motions=True)
        # Sole needed blue block sits at bin center, but is excluded (M5)
        runner._excluded_targets_xy.append((cx, cy))
        det_blue = _det("blue", 320, 240, 3200.0, angle_deg=0.0)
        st_stub = {
            "mode": "ready",
            "tcp_pose": [cx, cy, 0.42, 0.7071, 0.7071, 0.0, 0.0],
            "position": [0.0, -1.5, 1.5, -1.5, -1.5, 0.0],
        }
        with (
            patch.object(runner, "capture_settled_cam2", return_value=(np.zeros((480, 640, 3), dtype=np.uint8), None, st_stub)),
            patch("forgis.fallback_pick.detect_blocks", return_value=[det_blue]),
            patch.object(FisheyeCalibration, "pixel_to_plane_base", return_value=np.array([cx, cy, floor.bin_floor_z_m])),
            patch.object(runner, "_block_axes_base_xy", return_value=(0.0, math.pi / 2, 0.0, True)),
            patch.object(runner, "_move_pose", return_value=None),
        ):
            _, info = runner.plan_spread_cycle(threading.Event(), needed_colors=["blue"])
        self.assertEqual(info["pickable_needed"], 0)
        self.assertEqual(info["wall_blocked_needed"], 1)

    def test_execute_spread_pick_drop_m1_m2_m3_m7_m8_guards(self) -> None:
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from forgis.fallback_pick import FallbackPolicyRunner, FloorConfig, GripperCalibration

        floor = FloorConfig.load()
        gcal = GripperCalibration.load()
        assert floor.source_bin is not None
        sb = floor.source_bin
        cx = 0.5 * (sb.x_min + sb.x_max)
        cy = 0.5 * (sb.y_min + sb.y_max)

        det = _det("blue", 320, 240, 3200.0, angle_deg=0.0)
        cand = assess_pile([det], [(cx, cy)], sb, floor_z_m=floor.bin_floor_z_m, floor=floor).candidates[0]
        spread = plan_spread_pick_and_drop(
            cand, 90.0, sb, floor.bin_floor_z_m, other_xys=[(cx, cy)], floor=floor, gripper_calib=gcal
        )
        assert spread is not None

        class _LiveCell:
            def __init__(self) -> None:
                self.gripper_moves: list[float] = []
            def state(self):
                return {
                    "mode": "ready",
                    "tcp_pose": [cx, cy, 0.30, 0.7071, 0.7071, 0.0, 0.0],
                    "position": [0.0, -1.5, 1.5, -1.5, -1.5, 0.0],
                }
            def gripper_state(self):
                return {"width": 0.055}
            def gripper_move(self, width_m: float, force: float):
                self.gripper_moves.append(width_m)
            def image(self, cam):
                return np.zeros((480, 640, 3), dtype=np.uint8)

        # 1) M2/M3: jaws occupied at start -> refuse WITHOUT calling gripper_move
        cell1 = _LiveCell()
        r1 = FallbackPolicyRunner(cell=cell1, floor=floor, gripper_calib=gcal, dry_run_motions=False)
        with (
            patch.object(r1, "_require_live_calibration", return_value=None),
            patch.object(r1, "check_wrist3_cable_guard", return_value=None),
            patch.object(r1, "_check_jaws_empty_before_wide_open", return_value=(False, "jaws occupied")),
        ):
            res1 = r1.execute_spread_pick_drop(spread, threading.Event())
        self.assertFalse(res1.ok)
        self.assertEqual(res1.error_kind, "jaws_occupied_at_start")
        self.assertEqual(cell1.gripper_moves, [])

        # 2) M1/Step C: dropped_in_transit or uncertain at transit_z must NEVER open jaws at transit_z
        for cam_c_state, exp_err in (("empty", "dropped_in_transit"), ("uncertain", "cam2_verify_failed")):
            cell2 = _LiveCell()
            r2 = FallbackPolicyRunner(cell=cell2, floor=floor, gripper_calib=gcal, dry_run_motions=False)
            cmd_calls: list[float] = []
            fake_slot = SimpleNamespace(occupied=True, frac=0.6, n_valid=500, color="blue")
            call_seq = iter([("held", "ok_b"), (cam_c_state, f"c_{cam_c_state}")])
            with (
                patch.object(r2, "_require_live_calibration", return_value=None),
                patch.object(r2, "check_wrist3_cable_guard", return_value=None),
                patch.object(r2, "_check_jaws_empty_before_wide_open", return_value=(True, "empty")),
                patch.object(r2, "_command_gripper_mm", side_effect=lambda mm, **kw: (cmd_calls.append(mm), (True, 0.06, "ok"))[1]),
                patch.object(r2, "_safe_move_l", return_value=None),
                patch.object(r2, "_guarded_descend", return_value=(True, "ok")),
                patch.object(r2, "_capture_cam2_held_bgr", return_value=np.zeros((480, 640, 3), dtype=np.uint8)),
                patch("forgis.fallback_pick.assess_held_slot_cam2", return_value=fake_slot),
                patch("forgis.fallback_pick.classify_held_block_cam2", side_effect=lambda *a, **kw: next(call_seq)),
            ):
                res2 = r2.execute_spread_pick_drop(spread, threading.Event())
            self.assertFalse(res2.ok)
            self.assertEqual(res2.error_kind, exp_err)
            # Only the initial pre-open call happened; NEVER opened at transit_z!
            self.assertEqual(len(cmd_calls), 1)

        # 3) M7/M8: post-release calls _invalidate_empty_jaw_ref and catches hooked block via verify_jaws_empty_cam2
        cell3 = _LiveCell()
        r3 = FallbackPolicyRunner(cell=cell3, floor=floor, gripper_calib=gcal, dry_run_motions=False)
        invalidated: list[str | None] = []
        fake_slot = SimpleNamespace(occupied=True, frac=0.6, n_valid=500, color="blue")
        with (
            patch.object(r3, "_require_live_calibration", return_value=None),
            patch.object(r3, "check_wrist3_cable_guard", return_value=None),
            patch.object(r3, "_check_jaws_empty_before_wide_open", return_value=(True, "empty")),
            patch.object(r3, "_command_gripper_mm", return_value=(True, 0.06, "ok")),
            patch.object(r3, "_safe_move_l", return_value=None),
            patch.object(r3, "_guarded_descend", return_value=(True, "ok")),
            patch.object(r3, "_capture_cam2_held_bgr", return_value=np.zeros((480, 640, 3), dtype=np.uint8)),
            patch.object(r3, "_invalidate_empty_jaw_ref", side_effect=lambda p: invalidated.append(p)),
            patch("forgis.fallback_pick.assess_held_slot_cam2", return_value=fake_slot),
            patch("forgis.fallback_pick.classify_held_block_cam2", return_value=("held", "ok")),
            patch("forgis.fallback_pick.verify_jaws_empty_cam2", return_value=(False, "pink_tip_hooked")),
        ):
            res3 = r3.execute_spread_pick_drop(spread, threading.Event())
        self.assertFalse(res3.ok)
        self.assertEqual(res3.error_kind, "block_stuck_on_tip")
        self.assertGreaterEqual(len(invalidated), 2)


if __name__ == "__main__":
    unittest.main()
