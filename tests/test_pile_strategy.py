"""Unit tests for forgis/pile_strategy.py (offline, zero impact on fallback_pick.py)."""

from __future__ import annotations

import unittest

from forgis import tool as _tool
from forgis.fallback_pick import BinFootprint, BlockDetection
from forgis.pile_strategy import (
    DEFAULT_BLOCK_COUNTS,
    DEFAULT_TOTAL_BLOCKS,
    RS_PRO_878_7496,
    WIELAND_WTN_4,
    PileStrategyConfig,
    assess_pile,
    bin_center_xy,
    check_contact_z_stacked,
    classify_zone,
    compute_optimal_grasp_yaw,
    compute_wall_parallel_grasp_yaw,
    detect_on_edge_and_plan_pinch,
    execute_push_plan,
    geometry_for_color,
    grasp_width_mm_for_color,
    plan_boundary_sweep,
    plan_next_action,
    plan_wall_push,
)

# Typical 400 x 300 mm source bin footprint in base frame (m)
BIN = BinFootprint(x_min=-0.20, x_max=0.20, y_min=0.50, y_max=0.80, wall_top_z_m=0.105, has_wall_top_z=True)
FLOOR_Z = -0.0165
PX_PER_M2 = 1_000_000.0  # 1 px per mm^2 at floor level (RS PRO flat = 2790 px, Wieland flat = 1665 px)


def _det(color: str, u: float, v: float, area_px: float, w: int = 60, h: int = 46) -> BlockDetection:
    return BlockDetection(
        color=color,
        u=u,
        v=v,
        area_px=area_px,
        angle_deg=0.0,
        bbox=(int(u - w / 2), int(v - h / 2), w, h),
    )


class TestPileStrategy(unittest.TestCase):
    def test_cad_geometry_and_default_inventory(self) -> None:
        self.assertEqual(DEFAULT_BLOCK_COUNTS, {"blue": 10, "black": 8, "beige": 2})
        self.assertEqual(DEFAULT_TOTAL_BLOCKS, 20)
        self.assertEqual(geometry_for_color("blue"), RS_PRO_878_7496)
        self.assertEqual(geometry_for_color("black"), RS_PRO_878_7496)
        self.assertEqual(geometry_for_color("beige"), WIELAND_WTN_4)
        # Beige (Wieland WTN 4) is ~60% the flat face area of RS PRO
        self.assertLess(WIELAND_WTN_4.flat_area_m2, RS_PRO_878_7496.flat_area_m2 * 0.65)
        self.assertAlmostEqual(grasp_width_mm_for_color("blue"), 5.1, places=1)
        self.assertAlmostEqual(grasp_width_mm_for_color("beige"), 6.1, places=1)

    def test_stacked_beige_outranks_floor_blue_via_color_normalization(self) -> None:
        # Floor blue block: 2790 px (area_ratio = 1.0)
        # Stacked beige block (+2 layers closer to cam2): 1665 * 1.28 = 2131 px (smaller raw px, but area_ratio = 1.28!)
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

    def test_pile_mode_triggers_above_20_blocks_and_picks_top_middle_first(self) -> None:
        # 24 blocks scattered in bin, with one clearly stacked block in the middle
        dets = []
        xys = []
        for i in range(23):
            x = -0.11 + (i % 5) * 0.055
            y = 0.57 + (i // 5) * 0.04
            color = "blue" if i < 12 else ("black" if i < 21 else "beige")
            geom = geometry_for_color(color)
            dets.append(_det(color, 300 + (i % 5) * 80, 200 + (i // 5) * 60, area_px=geom.flat_area_m2 * PX_PER_M2))
            xys.append((x, y))
        # 24th block: stacked on top in the middle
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

    def test_wall_and_corner_blocks_trigger_safe_inward_push(self) -> None:
        cfg = PileStrategyConfig()
        # Only two blocks left, both stuck against walls/corners
        dets = [
            _det("blue", 120, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2),
            _det("beige", 105, 110, area_px=WIELAND_WTN_4.flat_area_m2 * PX_PER_M2),
        ]
        # Left wall block (wall_pushable) and bottom-left corner block (wall_corner_tight)
        xys = [(-0.175, 0.65), (-0.192, 0.508)]
        self.assertEqual(classify_zone(xys[0], BIN, cfg), "wall_pushable")
        self.assertEqual(classify_zone(xys[1], BIN, cfg), "wall_corner_tight")

        action = plan_next_action(dets, xys, BIN, FLOOR_Z, cfg=cfg, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(action.kind, "push")
        assert action.push is not None
        # Push must move inward toward bin centre (0.0, 0.65), so +x direction (may steer diagonally to clear wall-hugging block)
        cx, cy = bin_center_xy(BIN)
        self.assertGreater(action.push.direction_xy[0], 0.4)
        self.assertGreater(action.push.end_xy_m[0], action.push.start_xy_m[0])
        # Start and end must stay inside closed-gripper wall clearance
        ok_s, _ = BIN.contains_with_margin(*action.push.start_xy_m, cfg.closed_wall_margin_m)
        ok_e, _ = BIN.contains_with_margin(*action.push.end_xy_m, cfg.closed_wall_margin_m)
        self.assertTrue(ok_s)
        self.assertTrue(ok_e)
        # Push tips must clear the bin floor (TCP z - 0.032 >= FLOOR_Z + min_floor_clearance_m)
        self.assertGreaterEqual(
            action.push.push_tcp_z_m - _tool.FINGERTIP_BELOW_TCP_M,
            FLOOR_Z + cfg.min_floor_clearance_m,
        )
        # Corner push must move diagonally inward toward (cx, cy)
        corner_cand = assess_pile([dets[1]], [xys[1]], BIN, cfg=cfg, floor_px_per_m2=PX_PER_M2).candidates[0]
        corner_push = plan_wall_push(corner_cand, BIN, FLOOR_Z, cfg=cfg)
        self.assertGreater(corner_push.direction_xy[0], 0.4)
        self.assertGreater(corner_push.direction_xy[1], 0.4)
        self.assertLess(abs(corner_push.end_xy_m[0] - cx), abs(xys[1][0] - cx))
        self.assertLess(abs(corner_push.end_xy_m[1] - cy), abs(xys[1][1] - cy))

        # Dry-run execution logs steps and never raises; live execution stays gated
        log = execute_push_plan(action.push, dry_run=True)
        self.assertTrue(all(line.startswith("dry-run:") for line in log))
        with self.assertRaises(NotImplementedError):
            execute_push_plan(action.push, runner=object(), dry_run=False)

    def test_full_clearing_loop_picks_middle_then_pushes_and_picks_side(self) -> None:
        # Simulate 2 blocks: 1 in middle, 1 against right wall -> should pick middle, push side, then pick side, then none
        blocks = [
            {"det": _det("blue", 500, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2), "xy": (0.0, 0.65)},
            {"det": _det("black", 850, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2), "xy": (0.175, 0.65)},
        ]
        actions_taken = []
        for _ in range(6):
            act = plan_next_action(
                [b["det"] for b in blocks],
                [b["xy"] for b in blocks],
                BIN,
                FLOOR_Z,
                floor_px_per_m2=PX_PER_M2,
            )
            actions_taken.append(act.kind)
            if act.kind == "none":
                break
            elif act.kind == "pick":
                assert act.candidate is not None
                blocks = [b for b in blocks if b["xy"] != act.candidate.xy_m]
            elif act.kind == "push":
                assert act.push is not None and act.candidate is not None
                for b in blocks:
                    if b["xy"] == act.candidate.xy_m:
                        b["xy"] = act.push.end_xy_m
        self.assertEqual(actions_taken[0], "pick")
        self.assertIn("push", actions_taken)
        self.assertEqual(actions_taken[-2:], ["pick", "none"])
        self.assertEqual(blocks, [])

    def test_occluded_underneath_block_never_picked_before_unoccluded_top_block(self) -> None:
        # Block A sits right at the bin centre, but only 60% of it is visible (another block is on top of it!).
        # Block B is slightly off-centre, 100% visible (unoccluded).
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
        self.assertLess(by_color["blue"].visible_fraction, 0.85)

    def test_wall_push_steers_around_corridor_obstacle(self) -> None:
        cfg = PileStrategyConfig()
        # Wall block on left wall at (-0.175, 0.65); an obstacle sits directly on the straight path toward centre at (-0.125, 0.65)
        wall_det = _det("blue", 120, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2)
        obs_det = _det("black", 205, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2)
        cand = assess_pile([wall_det], [(-0.175, 0.65)], BIN, cfg=cfg, floor_px_per_m2=PX_PER_M2).candidates[0]
        push = plan_wall_push(cand, BIN, FLOOR_Z, cfg=cfg, other_xys=[(-0.175, 0.65), (-0.125, 0.65)])
        # Must steer away from 0 deg to avoid bulldozing the obstacle at (-0.125, 0.65)
        self.assertEqual(push.corridor_obstacles, 0)
        self.assertGreater(abs(push.steered_angle_deg), 0.0)

        # When one wall block has an obstacle directly ahead and another wall block has a clear lane, prefer the clear lane
        dets = [
            wall_det,
            obs_det,
            _det("beige", 850, 380, area_px=WIELAND_WTN_4.flat_area_m2 * PX_PER_M2),
        ]
        # Put obstacle also in the wall zone so neither is pickable (with wall-parallel disabled to test push ranking); must NOT push blocked 'blue' into 'black'
        xys = [(-0.175, 0.65), (-0.145, 0.65), (0.175, 0.65)]
        push_cfg = PileStrategyConfig(enable_wall_parallel_grasp=False)
        action = plan_next_action(dets, xys, BIN, FLOOR_Z, cfg=push_cfg, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(action.kind, "push")
        assert action.push is not None and action.candidate is not None
        self.assertEqual(action.push.corridor_obstacles, 0)
        self.assertEqual(action.push.steered_angle_deg, 0.0)
        self.assertNotEqual(action.candidate.detection.color, "blue")

    def test_wall_push_never_pushes_occluded_underneath_block_first(self) -> None:
        # Two overlapping wall blocks on left wall: blue is underneath (55% visible), black is on top (100% visible)
        dets = [
            _det("blue", 120, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 0.55, w=36, h=42),
            _det("black", 132, 384, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 1.08, w=60, h=46),
        ]
        xys = [(-0.175, 0.65), (-0.165, 0.655)]
        push_cfg = PileStrategyConfig(enable_wall_parallel_grasp=False)
        action = plan_next_action(dets, xys, BIN, FLOOR_Z, cfg=push_cfg, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(action.kind, "push")
        assert action.candidate is not None
        self.assertEqual(action.candidate.detection.color, "black")
        self.assertFalse(action.candidate.occluded)

    def test_stacked_wall_push_raises_height_flags_tumble_and_avoids_stuck_loop(self) -> None:
        cfg = PileStrategyConfig()
        # Floor wall block vs stacked (layer 1) wall block
        dets = [
            _det("blue", 120, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 1.00, w=60, h=46),
            _det("black", 850, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 1.15, w=64, h=50),
        ]
        xys = [(-0.175, 0.65), (0.175, 0.65)]
        cands = assess_pile(dets, xys, BIN, cfg=cfg, floor_px_per_m2=PX_PER_M2).candidates
        floor_push = plan_wall_push(cands[0], BIN, FLOOR_Z, cfg=cfg)
        stack_push = plan_wall_push(cands[1], BIN, FLOOR_Z, cfg=cfg)
        self.assertFalse(floor_push.may_tumble)
        self.assertTrue(stack_push.may_tumble)
        self.assertTrue(stack_push.needs_resurvey)
        self.assertGreater(stack_push.push_tcp_z_m, floor_push.push_tcp_z_m)

        # If the stacked block was already pushed 3 times at the same spot without moving, switch to the other wall block
        stuck_history = [(0.175, 0.65)] * cfg.max_pushes_same_spot
        act = plan_next_action(dets, xys, BIN, FLOOR_Z, cfg=cfg, floor_px_per_m2=PX_PER_M2, recent_push_xys=stuck_history)
        self.assertEqual(act.kind, "push")
        assert act.candidate is not None
        self.assertEqual(act.candidate.detection.color, "blue")

    def test_gap_a_wall_parallel_grasp_yaw_avoids_unnecessary_push(self) -> None:
        # Block 35 mm from left wall (x_min=-0.20), far from y walls -> wall-parallel yaw=90 deg is feasible
        ok, yaw, wall = compute_wall_parallel_grasp_yaw((-0.165, 0.65), BIN)
        self.assertTrue(ok)
        self.assertEqual(yaw, 90.0)
        self.assertEqual(wall, "x_min")
        # Tight corner (15 mm from both walls) -> NOT feasible, must push
        ok_corner, _, _ = compute_wall_parallel_grasp_yaw((-0.185, 0.515), BIN)
        self.assertFalse(ok_corner)
        # plan_next_action picks the wall-parallel block directly instead of pushing
        det = _det("blue", 120, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2)
        act = plan_next_action([det], [(-0.165, 0.65)], BIN, FLOOR_Z, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(act.kind, "pick")
        self.assertEqual(act.grasp_yaw_deg, 90.0)

    def test_gap_b_contact_z_stacked_detection(self) -> None:
        # Single flat RS PRO block on floor: floor_z + 5.1 mm + 32 mm pink tips
        expected = FLOOR_Z + RS_PRO_878_7496.width_m + _tool.FINGERTIP_BELOW_TCP_M
        single = check_contact_z_stacked(expected + 0.001, FLOOR_Z, "blue")
        self.assertFalse(single.is_stacked)
        # Stacked block (+6 mm too high) -> flagged stacked!
        stacked = check_contact_z_stacked(expected + 0.006, FLOOR_Z, "blue")
        self.assertTrue(stacked.is_stacked)
        self.assertGreater(stacked.excess_m, 0.004)

    def test_gap_c_on_edge_pinch_detection(self) -> None:
        flat_det = _det("blue", 500, 380, area_px=2790, w=60, h=46)
        edge_det = _det("blue", 500, 380, area_px=310, w=60, h=7)
        self.assertFalse(detect_on_edge_and_plan_pinch(flat_det).is_on_edge)
        edge_plan = detect_on_edge_and_plan_pinch(edge_det)
        self.assertTrue(edge_plan.is_on_edge)
        self.assertEqual(edge_plan.pinch_width_mm, 5.1)
        self.assertLess(edge_plan.pre_open_width_mm, 40.0)

    def test_optimal_grasp_yaw_trapped_relocate_and_boundary_sweep(self) -> None:
        # 1) Optimal grasp yaw aligns across block's short side (angle_deg=30 -> yaw=120 deg)
        det = BlockDetection(color="blue", u=500, v=380, area_px=2790, angle_deg=30.0, bbox=(470, 357, 60, 46))
        yaw = compute_optimal_grasp_yaw(det, (0.0, 0.65), BIN)
        self.assertEqual(yaw, 120.0)
        act = plan_next_action([det], [(0.0, 0.65)], BIN, FLOOR_Z, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(act.kind, "pick")
        self.assertEqual(act.grasp_yaw_deg, 120.0)

        # 2) If that block already failed a grasp (partially trapped), relocate/push it instead of repeating the same grasp
        act_trapped = plan_next_action(
            [det], [(0.0, 0.65)], BIN, FLOOR_Z, floor_px_per_m2=PX_PER_M2, failed_pick_xys=[(0.0, 0.65)]
        )
        self.assertEqual(act_trapped.kind, "push")
        self.assertIn("trapped", act_trapped.reason)

        # 3) Boundary sweep stops cleanly inside open-grasp safe zone with flat-face yaw perpendicular to sweep
        cands = assess_pile([det], [(0.0, 0.65)], BIN, floor_px_per_m2=PX_PER_M2).candidates
        sweep = plan_boundary_sweep(cands, BIN, FLOOR_Z, target_wall="y_min")
        assert sweep is not None
        self.assertGreaterEqual(sweep.end_xy_m[1], BIN.y_min + PileStrategyConfig().open_wall_margin_m - 1e-4)
        self.assertEqual(sweep.push_yaw_deg, 0.0)  # sweep along -Y -> flat blade along X (0 deg)

    def test_never_picks_occluded_pickable_before_unoccluded_wall_block_and_catches_single_layer_overlap(self) -> None:
        # 1) Occluded block in middle (pickable, 65% visible) underneath an unoccluded block just outside the 99 mm green zone (wall_pushable)
        dets = [
            _det("blue", 500, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 0.65, w=42, h=42),
            _det("black", 545, 380, area_px=RS_PRO_878_7496.flat_area_m2 * PX_PER_M2 * 1.04, w=60, h=46),
        ]
        xys = [(0.0, 0.65), (0.125, 0.65)]  # blue is pickable (occluded), black is wall_pushable (unoccluded, wall-parallel feasible)
        act = plan_next_action(dets, xys, BIN, FLOOR_Z, floor_px_per_m2=PX_PER_M2)
        self.assertEqual(act.kind, "pick")
        assert act.candidate is not None
        self.assertEqual(act.candidate.detection.color, "black")
        self.assertFalse(act.candidate.occluded)

        # 2) Single 5.1 mm layer overlap (~+3% area_ratio difference, both >= 1.0) -> upper block must be picked first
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


if __name__ == "__main__":
    unittest.main()
