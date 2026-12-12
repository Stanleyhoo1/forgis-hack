"""Interactive 2D visual simulator for forgis/pile_strategy.py (no robot or GPU needed).

    python scripts/demo_pile_strategy.py
    python scripts/demo_pile_strategy.py --blocks 26 --seed 7

Controls:
    Space  Pause / resume
    N      Single step (while paused)
    R      Reshuffle a new stacked + wall-hugging pile
    Q/Esc  Quit
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from forgis.fallback_pick import BinFootprint, BlockDetection  # noqa: E402
from forgis.pile_strategy import (  # noqa: E402
    PileAction,
    PileStrategyConfig,
    geometry_for_color,
    plan_next_action,
)

# Source grey bin inner floor from sim/cell.yaml: outer 400x300 mm minus 2*(2.5 mm wall + 10 mm taper) = 375x275 mm
BIN = BinFootprint(x_min=-0.1875, x_max=0.1875, y_min=0.5125, y_max=0.7875, wall_top_z_m=0.105, has_wall_top_z=True)
FLOOR_Z = -0.0165
PX_PER_M2 = 1_000_000.0  # 1 px per mm^2 at floor level

# Canvas layout
WIN_W, WIN_H = 960, 700
SCALE = 1700.0  # pixels per metre on screen
OX = WIN_W // 2
OY = int(WIN_H * 0.56)

COLORS_BGR = {
    "blue": (205, 95, 35),
    "black": (42, 42, 48),
    "beige": (165, 200, 222),
}


@dataclass
class SimBlock:
    bid: int
    color: str
    x: float
    y: float
    layer: int  # 0 = floor, 1 = mid stack, 2 = top stack
    angle_deg: float


def m_to_px(x: float, y: float) -> tuple[int, int]:
    cx = 0.5 * (BIN.x_min + BIN.x_max)
    cy = 0.5 * (BIN.y_min + BIN.y_max)
    return int(round(OX + (x - cx) * SCALE)), int(round(OY - (y - cy) * SCALE))


def clamp_block_inside_bin(x: float, y: float, color: str, angle_deg: float, margin_m: float = 0.002) -> tuple[float, float]:
    """Clamp block centre (x, y) so its entire rotated CAD footprint stays strictly inside BIN walls."""
    geom = geometry_for_color(color)
    rad = math.radians(angle_deg)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    half_x = 0.5 * (geom.length_m * c + geom.height_m * s) + margin_m
    half_y = 0.5 * (geom.length_m * s + geom.height_m * c) + margin_m
    cx = min(max(x, BIN.x_min + half_x), BIN.x_max - half_x)
    cy = min(max(y, BIN.y_min + half_y), BIN.y_max - half_y)
    return cx, cy


def spawn_pile(n_blocks: int, seed: int) -> list[SimBlock]:
    rng = np.random.default_rng(seed)
    # Start with 10 blue, 8 black, 2 beige; extra blocks (>20) cycle colours
    palette = ["blue"] * 10 + ["black"] * 8 + ["beige"] * 2
    while len(palette) < n_blocks:
        palette.append(["blue", "black", "beige"][len(palette) % 3])
    palette = palette[:n_blocks]
    rng.shuffle(palette)

    blocks: list[SimBlock] = []
    # 1) Place ~25% along the walls and corners (including 2 stacked wall blocks so we test top-wall tumble + re-push)
    n_wall = max(5, n_blocks // 4)
    # 2) Place ~35% stacked in the middle (layer 1 and layer 2)
    n_stack = max(4, n_blocks // 3)

    for i, color in enumerate(palette):
        ang = float(rng.uniform(-80, 80))
        if i < n_wall:
            if i >= n_wall - 2 and len(blocks) >= 2:
                # Stack on top of an existing floor wall block to test elevated wall push + tumble + re-survey
                base = blocks[i - (n_wall - 2)]
                x = base.x + float(rng.uniform(-0.008, 0.008))
                y = base.y + float(rng.uniform(-0.008, 0.008))
                layer = 1
            else:
                side = i % 5
                if side == 0:  # left wall
                    x, y = BIN.x_min + float(rng.uniform(0.025, 0.048)), float(rng.uniform(BIN.y_min + 0.04, BIN.y_max - 0.04))
                elif side == 1:  # right wall
                    x, y = BIN.x_max - float(rng.uniform(0.025, 0.048)), float(rng.uniform(BIN.y_min + 0.04, BIN.y_max - 0.04))
                elif side == 2:  # top wall
                    x, y = float(rng.uniform(BIN.x_min + 0.04, BIN.x_max - 0.04)), BIN.y_max - float(rng.uniform(0.025, 0.048))
                elif side == 3:  # bottom wall
                    x, y = float(rng.uniform(BIN.x_min + 0.04, BIN.x_max - 0.04)), BIN.y_min + float(rng.uniform(0.025, 0.048))
                else:  # tight corner
                    x, y = BIN.x_min + 0.032, BIN.y_min + 0.032
                layer = 0
        elif i < n_wall + n_stack:
            # Stacked cluster near bin middle
            x = float(rng.normal(0.0, 0.055))
            y = float(rng.normal(0.65, 0.040))
            x = min(max(x, BIN.x_min + 0.075), BIN.x_max - 0.075)
            y = min(max(y, BIN.y_min + 0.075), BIN.y_max - 0.075)
            layer = 2 if (i - n_wall) < max(2, n_stack // 3) else 1
        else:
            # Floor blocks in interior
            x = float(rng.uniform(BIN.x_min + 0.070, BIN.x_max - 0.070))
            y = float(rng.uniform(BIN.y_min + 0.070, BIN.y_max - 0.070))
            layer = 0
        x, y = clamp_block_inside_bin(x, y, color, ang)
        blocks.append(SimBlock(bid=i, color=color, x=x, y=y, layer=layer, angle_deg=ang))
    return blocks


def blocks_to_detections(blocks: list[SimBlock]) -> tuple[list[BlockDetection], list[tuple[float, float]]]:
    """Render a Z-buffered top-down visibility map so occluded blocks report only their visible area & bbox."""
    # Draw blocks bottom-to-top (layer 0 -> 1 -> 2, then bid order) into an ID buffer
    id_map = np.full((WIN_H, WIN_W), -1, dtype=np.int32)
    ordered = sorted(blocks, key=lambda b: (b.layer, b.bid))
    full_px_by_bid: dict[int, int] = {}
    for b in ordered:
        geom = geometry_for_color(b.color)
        cx, cy = m_to_px(b.x, b.y)
        sc = 1.0 + 0.08 * b.layer
        box = np.int32(cv2.boxPoints(((cx, cy), (geom.length_m * SCALE * sc, geom.height_m * SCALE * sc), b.angle_deg)))
        # Measure full unoccluded pixel count on screen for this block
        mask = np.zeros((WIN_H, WIN_W), dtype=np.uint8)
        cv2.fillPoly(mask, [box], 1)
        full_px_by_bid[b.bid] = max(int(np.count_nonzero(mask)), 1)
        cv2.fillPoly(id_map, [box], b.bid)

    dets, xys = [], []
    for b in blocks:
        ys, xs = np.nonzero(id_map == b.bid)
        if len(xs) == 0:
            # Completely buried underneath other blocks — invisible to cam2!
            continue
        vis_frac = len(xs) / full_px_by_bid[b.bid]
        geom = geometry_for_color(b.color)
        # Perspective cue (higher layers appear larger) * true visible fraction
        scale_factor = 1.0 + 0.14 * b.layer
        area_px = geom.flat_area_m2 * PX_PER_M2 * scale_factor * vis_frac
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        u, v = float(xs.mean()), float(ys.mean())
        dets.append(
            BlockDetection(
                color=b.color,
                u=u,
                v=v,
                area_px=area_px,
                angle_deg=b.angle_deg,
                bbox=(x0, y0, max(1, x1 - x0), max(1, y1 - y0)),
            )
        )
        xys.append((b.x, b.y))
    return dets, xys


def draw_scene(
    blocks: list[SimBlock],
    cfg: PileStrategyConfig,
    action: PileAction | None,
    gripper_xy: tuple[float, float] | None,
    gripper_closed: bool,
    step_num: int,
    picked_count: int,
    pushed_count: int,
    paused: bool,
) -> np.ndarray:
    img = np.full((WIN_H, WIN_W, 3), (30, 32, 36), dtype=np.uint8)

    # Bin outer & inner walls
    p0 = m_to_px(BIN.x_min, BIN.y_max)
    p1 = m_to_px(BIN.x_max, BIN.y_min)
    cv2.rectangle(img, (p0[0] - 8, p0[1] - 8), (p1[0] + 8, p1[1] + 8), (110, 115, 122), -1)
    cv2.rectangle(img, p0, p1, (195, 198, 202), -1)

    # Open-gripper pickable zone (dashed green rectangle)
    op0 = m_to_px(BIN.x_min + cfg.open_wall_margin_m, BIN.y_max - cfg.open_wall_margin_m)
    op1 = m_to_px(BIN.x_max - cfg.open_wall_margin_m, BIN.y_min + cfg.open_wall_margin_m)
    cv2.rectangle(img, op0, op1, (65, 165, 80), 2)
    cv2.putText(img, "OPEN-GRASP SAFE ZONE", (op0[0] + 6, op0[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 120, 55), 1, cv2.LINE_AA)
    cv2.putText(img, "WALL PUSH ZONE (bin inner ~375x275 mm from cell.yaml)", (p0[0] + 8, p0[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 90, 175), 1, cv2.LINE_AA)

    # Map occluded status from assessment so we can outline occluded blocks in red
    occluded_xys = set()
    if action is not None and action.assessment is not None:
        for c in action.assessment.candidates:
            if c.occluded:
                occluded_xys.add((round(c.xy_m[0], 4), round(c.xy_m[1], 4)))

    # Draw blocks bottom-up (layer 0 -> 1 -> 2, then bid so top-most draws last)
    for b in sorted(blocks, key=lambda blk: (blk.layer, blk.bid)):
        geom = geometry_for_color(b.color)
        cx, cy = m_to_px(b.x, b.y)
        sc = 1.0 + 0.08 * b.layer
        bw = geom.length_m * SCALE * sc
        bh = geom.height_m * SCALE * sc
        rect = ((cx, cy), (bw, bh), b.angle_deg)
        box = np.int32(cv2.boxPoints(rect))
        if b.layer > 0:
            shadow = box + np.array([[4 * b.layer, 4 * b.layer]], dtype=np.int32)
            cv2.fillPoly(img, [shadow], (120, 122, 126))
        cv2.fillPoly(img, [box], COLORS_BGR.get(b.color, (140, 140, 140)))
        is_occ = (round(b.x, 4), round(b.y, 4)) in occluded_xys
        border_col = (50, 50, 235) if is_occ else ((0, 230, 255) if b.layer == 2 else ((255, 220, 100) if b.layer == 1 else (20, 20, 20)))
        cv2.polylines(img, [box], True, border_col, 2 if (b.layer > 0 or is_occ) else 1, cv2.LINE_AA)
        label = f"L{b.layer}" + ("*" if is_occ else "")
        txt_col = (240, 240, 240) if b.color != "beige" else (30, 30, 30)
        cv2.putText(img, label, (cx - 12, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, txt_col, 1, cv2.LINE_AA)

    # Highlight planned action
    if action is not None and action.kind == "pick" and action.candidate is not None:
        tx, ty = m_to_px(*action.candidate.xy_m)
        cv2.circle(img, (tx, ty), 22, (0, 255, 120), 2, cv2.LINE_AA)
    elif action is not None and action.kind == "push" and action.push is not None:
        sp = m_to_px(*action.push.start_xy_m)
        ep = m_to_px(*action.push.end_xy_m)
        lane_col = (0, 215, 255) if action.push.corridor_obstacles == 0 else (40, 110, 255)
        cv2.line(img, sp, ep, lane_col, int(round(cfg.push_corridor_half_width_m * SCALE * 0.6)), cv2.LINE_AA)
        cv2.arrowedLine(img, sp, ep, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)

    # Draw animated pink gripper
    if gripper_xy is not None:
        gx, gy = m_to_px(*gripper_xy)
        half_gap = 6 if gripper_closed else 26
        cv2.line(img, (gx - half_gap, gy), (gx + half_gap, gy), (160, 165, 175), 5, cv2.LINE_AA)
        cv2.circle(img, (gx - half_gap, gy), 7, (175, 105, 245), -1, cv2.LINE_AA)
        cv2.circle(img, (gx + half_gap, gy), 7, (175, 105, 245), -1, cv2.LINE_AA)
        cv2.circle(img, (gx, gy), 4, (255, 255, 255), -1, cv2.LINE_AA)

    # Top HUD bar
    cv2.rectangle(img, (0, 0), (WIN_W, 82), (20, 22, 26), -1)
    mode_txt = "EMPTY"
    mode_col = (120, 230, 140)
    reason_txt = "All blocks cleared!"
    if action is not None and action.assessment is not None:
        if action.assessment.is_pile_mode:
            mode_txt = f"PILE MODE ({action.assessment.total_detected} blocks)"
            mode_col = (0, 200, 255)
        elif action.assessment.total_detected > 0:
            mode_txt = f"SPARSE MODE ({action.assessment.total_detected} blocks)"
            mode_col = (130, 235, 160)
        reason_txt = action.reason

    cv2.putText(img, f"MODE: {mode_txt}", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, mode_col, 2, cv2.LINE_AA)
    cv2.putText(
        img,
        f"Step: {step_num}  |  Picked: {picked_count}  |  Pushed: {pushed_count}  |  Remaining: {len(blocks)}"
        + ("  [PAUSED]" if paused else ""),
        (18, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 224, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(img, f"Action: {reason_txt[:95]}", (18, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 215, 255), 1, cv2.LINE_AA)
    cv2.putText(
        img,
        "Space: Pause/Resume   N: Step   R: Reshuffle   Q/Esc: Quit",
        (18, WIN_H - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (165, 170, 180),
        1,
        cv2.LINE_AA,
    )
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", type=int, default=24, help="starting block count (default 24 to show >20 pile mode)")
    ap.add_argument("--seed", type=int, default=7, help="random seed")
    ap.add_argument("--headless", action="store_true", help="run full clearing loop without opening a window")
    args = ap.parse_args()

    cfg = PileStrategyConfig()
    seed = args.seed
    blocks = spawn_pile(args.blocks, seed)
    tumble_rng = np.random.default_rng(seed + 1000)
    recent_push_xys: list[tuple[float, float]] = []
    step_num = picked = pushed = 0

    def _apply_push_outcome(blk: SimBlock, end_xy: tuple[float, float]) -> bool:
        """Move pushed block; if it was stacked (layer > 0), simulate drop/tumble onto floor (may fall short -> re-push)."""
        tumbled = blk.layer > 0
        if tumbled:
            # Drops off the block beneath it partway through the push with scatter & rotation
            frac = float(tumble_rng.uniform(0.45, 0.85))
            tx = blk.x + (end_xy[0] - blk.x) * frac + float(tumble_rng.uniform(-0.015, 0.015))
            ty = blk.y + (end_xy[1] - blk.y) * frac + float(tumble_rng.uniform(-0.015, 0.015))
            blk.layer = 0
            blk.angle_deg = float((blk.angle_deg + tumble_rng.uniform(-35, 35)) % 180 - 90)
            blk.x, blk.y = clamp_block_inside_bin(tx, ty, blk.color, blk.angle_deg)
        else:
            blk.x, blk.y = clamp_block_inside_bin(end_xy[0], end_xy[1], blk.color, blk.angle_deg)
        return tumbled

    if args.headless:
        while blocks and step_num < args.blocks * 5:
            dets, xys = blocks_to_detections(blocks)
            act = plan_next_action(
                dets, xys, BIN, FLOOR_Z, cfg=cfg, floor_px_per_m2=PX_PER_M2, recent_push_xys=recent_push_xys[-12:]
            )
            step_num += 1
            if act.kind == "none":
                break
            if act.kind == "pick" and act.candidate is not None:
                picked += 1
                tx, ty = act.candidate.xy_m
                idx = min(range(len(blocks)), key=lambda i: (math.hypot(blocks[i].x - tx, blocks[i].y - ty), -blocks[i].layer, -blocks[i].bid))
                blocks.pop(idx)
            elif act.kind == "push" and act.candidate is not None and act.push is not None:
                pushed += 1
                tx, ty = act.candidate.xy_m
                recent_push_xys.append((tx, ty))
                idx = min(range(len(blocks)), key=lambda i: (math.hypot(blocks[i].x - tx, blocks[i].y - ty), -blocks[i].layer, -blocks[i].bid))
                _apply_push_outcome(blocks[idx], act.push.end_xy_m)
        print(f"Cleared in {step_num} steps: picked={picked}, pushed={pushed}, remaining={len(blocks)}")
        return 0 if not blocks else 1

    win = "Forgis Pile-Clearing & Wall-Push Simulator"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    paused = False
    gripper_xy = (0.0, 0.65)
    gripper_closed = False

    while True:
        dets, xys = blocks_to_detections(blocks)
        act = plan_next_action(
            dets, xys, BIN, FLOOR_Z, cfg=cfg, floor_px_per_m2=PX_PER_M2, recent_push_xys=recent_push_xys[-12:]
        )
        frame = draw_scene(blocks, cfg, act, gripper_xy, gripper_closed, step_num, picked, pushed, paused)
        cv2.imshow(win, frame)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key == ord(" "):
            paused = not paused
            continue
        if key in (ord("r"), ord("R")):
            seed += 1
            blocks = spawn_pile(args.blocks, seed)
            tumble_rng = np.random.default_rng(seed + 1000)
            recent_push_xys.clear()
            step_num = picked = pushed = 0
            gripper_xy = (0.0, 0.65)
            gripper_closed = False
            continue
        if paused and key not in (ord("n"), ord("N")):
            continue
        if act.kind == "none":
            continue

        step_num += 1
        if act.kind == "pick" and act.candidate is not None:
            tx, ty = act.candidate.xy_m
            # Animate move to target open -> close -> lift
            for t in np.linspace(0, 1, 10):
                gx = gripper_xy[0] + (tx - gripper_xy[0]) * float(t)
                gy = gripper_xy[1] + (ty - gripper_xy[1]) * float(t)
                cv2.imshow(win, draw_scene(blocks, cfg, act, (gx, gy), False, step_num, picked, pushed, paused))
                if (cv2.waitKey(22) & 0xFF) in (ord("q"), ord("Q"), 27):
                    cv2.destroyAllWindows()
                    return 0
            gripper_xy = (tx, ty)
            gripper_closed = True
            cv2.imshow(win, draw_scene(blocks, cfg, act, gripper_xy, True, step_num, picked, pushed, paused))
            cv2.waitKey(140)
            # Remove picked block (highest layer at target xy in case two blocks share nearly the same xy)
            target_idx = min(range(len(blocks)), key=lambda i: (math.hypot(blocks[i].x - tx, blocks[i].y - ty), -blocks[i].layer, -blocks[i].bid))
            blocks.pop(target_idx)
            picked += 1
            gripper_closed = False
        elif act.kind == "push" and act.candidate is not None and act.push is not None:
            sx, sy = act.push.start_xy_m
            ex, ey = act.push.end_xy_m
            tx, ty = act.candidate.xy_m
            target_idx = min(range(len(blocks)), key=lambda i: (math.hypot(blocks[i].x - tx, blocks[i].y - ty), -blocks[i].layer, -blocks[i].bid))
            # Move closed gripper to wall-side start
            for t in np.linspace(0, 1, 10):
                gx = gripper_xy[0] + (sx - gripper_xy[0]) * float(t)
                gy = gripper_xy[1] + (sy - gripper_xy[1]) * float(t)
                cv2.imshow(win, draw_scene(blocks, cfg, act, (gx, gy), True, step_num, picked, pushed, paused))
                if (cv2.waitKey(22) & 0xFF) in (ord("q"), ord("Q"), 27):
                    cv2.destroyAllWindows()
                    return 0
            # Sweep block inward toward bin centre; if stacked (layer > 0), simulate drop/tumble & re-survey
            recent_push_xys.append((tx, ty))
            bx0, by0 = blocks[target_idx].x, blocks[target_idx].y
            was_stacked = blocks[target_idx].layer > 0
            # Precompute final settled position (includes tumble scatter if dropping from a stack)
            tmp_blk = SimBlock(**blocks[target_idx].__dict__)
            _apply_push_outcome(tmp_blk, (ex, ey))
            end_bx, end_by = tmp_blk.x, tmp_blk.y
            for t in np.linspace(0, 1, 14):
                ft = float(t)
                gx = sx + (ex - sx) * ft
                gy = sy + (ey - sy) * ft
                blocks[target_idx].x = bx0 + (end_bx - bx0) * ft
                blocks[target_idx].y = by0 + (end_by - by0) * ft
                if was_stacked and ft >= 0.55:
                    blocks[target_idx].layer = 0
                    blocks[target_idx].angle_deg = tmp_blk.angle_deg
                cv2.imshow(win, draw_scene(blocks, cfg, act, (gx, gy), True, step_num, picked, pushed, paused))
                if (cv2.waitKey(26) & 0xFF) in (ord("q"), ord("Q"), 27):
                    cv2.destroyAllWindows()
                    return 0
            blocks[target_idx].layer = tmp_blk.layer
            blocks[target_idx].angle_deg = tmp_blk.angle_deg
            gripper_xy = (ex, ey)
            gripper_closed = True
            pushed += 1

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
