"""Interactive 3D PyBullet physics simulator for forgis/pile_strategy.py.

Tests real 3D gravity, solid bin walls, friction, stacking, overhead cam2 occlusion,
wall-parallel grasps, physical closed-gripper wall pushes, and stacked-block tumbling.

    python scripts/demo_pile_3d.py
    python scripts/demo_pile_3d.py --blocks 24 --seed 7
    python scripts/demo_pile_3d.py --headless --blocks 24 --seed 7
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybullet as p
import trimesh

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from forgis.fallback_pick import BinFootprint, BlockDetection  # noqa: E402
from forgis.pile_strategy import (  # noqa: E402
    PileStrategyConfig,
    geometry_for_color,
    plan_next_action,
)

# Source grey bin inner floor from sim/cell.yaml: ~375 x 275 x 120 mm
BIN = BinFootprint(x_min=-0.1875, x_max=0.1875, y_min=0.5125, y_max=0.7875, wall_top_z_m=0.120, has_wall_top_z=True)
FLOOR_Z = 0.0
CAM_W, CAM_H = 320, 240
CAM_Z = 0.55

COLORS_RGBA = {
    "blue": (0.12, 0.34, 0.82, 1.0),
    "black": (0.12, 0.12, 0.14, 1.0),
    "beige": (0.86, 0.78, 0.64, 1.0),
}


@dataclass
class BodyBlock:
    body_id: int
    color: str


def build_bin(cfg: PileStrategyConfig) -> None:
    """Create solid 3D floor + 4 bin walls + debug lines showing exact real-gripper grabbable/push zones."""
    cx = 0.5 * (BIN.x_min + BIN.x_max)
    cy = 0.5 * (BIN.y_min + BIN.y_max)
    lx = BIN.x_max - BIN.x_min
    ly = BIN.y_max - BIN.y_min
    wall_t = 0.012
    wall_h = BIN.wall_top_z_m

    def _box(hx: float, hy: float, hz: float, pos: tuple[float, float, float], rgba: tuple[float, float, float, float]) -> None:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, hz])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=rgba)
        bid = p.createMultiBody(0, col, vis, basePosition=pos)
        p.changeDynamics(bid, -1, lateralFriction=0.55, restitution=0.05)

    # Table / floor
    _box(0.55, 0.55, 0.01, (cx, cy, FLOOR_Z - 0.01), (0.88, 0.88, 0.86, 1.0))
    # 4 bin walls
    wall_rgba = (0.58, 0.60, 0.64, 0.85)
    _box(wall_t / 2, ly / 2 + wall_t, wall_h / 2, (BIN.x_min - wall_t / 2, cy, wall_h / 2), wall_rgba)
    _box(wall_t / 2, ly / 2 + wall_t, wall_h / 2, (BIN.x_max + wall_t / 2, cy, wall_h / 2), wall_rgba)
    _box(lx / 2, wall_t / 2, wall_h / 2, (cx, BIN.y_min - wall_t / 2, wall_h / 2), wall_rgba)
    _box(lx / 2, wall_t / 2, wall_h / 2, (cx, BIN.y_max + wall_t / 2, wall_h / 2), wall_rgba)

    # Draw exact grabbable (green, 99 mm open margin) and wall-parallel/push (yellow, 30 mm thin-axis margin) zones
    def _rect(m: float, rgb: list[float], z: float) -> None:
        x0, x1 = BIN.x_min + m, BIN.x_max - m
        y0, y1 = BIN.y_min + m, BIN.y_max - m
        if x1 <= x0 or y1 <= y0:
            return
        pts = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        for i in range(4):
            p.addUserDebugLine(pts[i], pts[(i + 1) % 4], rgb, lineWidth=2.0)

    _rect(cfg.open_wall_margin_m, [0.1, 0.85, 0.2], FLOOR_Z + 0.002)
    _rect(cfg.closed_wall_margin_m, [0.95, 0.75, 0.1], FLOOR_Z + 0.002)


def spawn_blocks_3d(n_blocks: int, seed: int) -> list[BodyBlock]:
    """Drop n_blocks real CAD-sized 3D rigid bodies into the bin and settle under gravity."""
    rng = np.random.default_rng(seed)
    palette = ["blue"] * 10 + ["black"] * 8 + ["beige"] * 2
    while len(palette) < n_blocks:
        palette.append(["blue", "black", "beige"][len(palette) % 3])
    palette = palette[:n_blocks]
    rng.shuffle(palette)

    cx = 0.5 * (BIN.x_min + BIN.x_max)
    cy = 0.5 * (BIN.y_min + BIN.y_max)
    bodies: list[BodyBlock] = []
    for i, color in enumerate(palette):
        g = geometry_for_color(color)
        hx, hy, hz = g.length_m / 2, g.height_m / 2, g.width_m / 2
        if i < max(4, n_blocks // 4):
            # Drop near walls/corners
            side = i % 4
            if side == 0:
                x, y = BIN.x_min + 0.038, float(rng.uniform(BIN.y_min + 0.045, BIN.y_max - 0.045))
            elif side == 1:
                x, y = BIN.x_max - 0.038, float(rng.uniform(BIN.y_min + 0.045, BIN.y_max - 0.045))
            elif side == 2:
                x, y = float(rng.uniform(BIN.x_min + 0.045, BIN.x_max - 0.045)), BIN.y_max - 0.038
            else:
                x, y = float(rng.uniform(BIN.x_min + 0.045, BIN.x_max - 0.045)), BIN.y_min + 0.038
            z = 0.03 + 0.015 * (i // 4)
        else:
            # Drop in a central stacked pile
            x = float(np.clip(rng.normal(cx, 0.055), BIN.x_min + 0.045, BIN.x_max - 0.045))
            y = float(np.clip(rng.normal(cy, 0.042), BIN.y_min + 0.045, BIN.y_max - 0.045))
            z = 0.025 + 0.012 * (i - n_blocks // 4)
        orn = p.getQuaternionFromEuler([0.0, 0.0, float(rng.uniform(-math.pi, math.pi))])
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, hz])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=COLORS_RGBA[color])
        bid = p.createMultiBody(0.025, col, vis, basePosition=[x, y, z], baseOrientation=orn)
        p.changeDynamics(bid, -1, lateralFriction=0.45, spinningFriction=0.01, rollingFriction=0.005, restitution=0.05)
        bodies.append(BodyBlock(body_id=bid, color=color))

    for _ in range(300):
        p.stepSimulation()
    return bodies


def create_pink_pusher() -> tuple[int, int]:
    """Create the real UR12e_2 gripper envelope using sim/assets/pink_finger.stl + aluminium blocks + 2F-140 outer arms.

    Origin of the body is at the closed pink fingertips' bottom tip (z = 0 in local frame, +z up toward flange):
      - 0..68 mm: two mirrored sim/assets/pink_finger.stl meshes (20 x 68 x 22 mm each)
      - 68..78 mm: aluminium mounting blocks (44 mm outer reach along X, 27 mm across Y)
      - 80..150 mm: Robotiq 2F-140 outer arms (64 mm outer reach along X, 27.4 mm across Y)
    """
    pink_stl = REPO / "sim" / "assets" / "pink_finger.stl"
    pink_obj = Path(tempfile.gettempdir()) / "forgis_pink_finger.obj"
    if not pink_obj.exists():
        trimesh.load(str(pink_stl)).export(str(pink_obj))
    # Collision shape at the pink tips (20 mm flat blade along local X x 10 mm thick along Y, centered at z=+0.034)
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.010, 0.005, 0.034], collisionFramePosition=[0, 0, 0.034])
    vis_tip = p.createVisualShape(
        p.GEOM_MESH,
        fileName=str(pink_obj),
        rgbaColor=(0.96, 0.42, 0.66, 1.0),
        visualFramePosition=[0.0, 0.0, 0.034],
        visualFrameOrientation=p.getQuaternionFromEuler([math.pi / 2, 0.0, math.pi / 2]),
    )
    # Compound links: second mirrored pink finger + aluminium blocks + dark 2F-140 outer arm housing
    link_masses = [0.01, 0.01, 0.01]
    link_cols = [-1, -1, -1]
    link_vis = [
        p.createVisualShape(
            p.GEOM_MESH,
            fileName=str(pink_obj),
            rgbaColor=(0.96, 0.42, 0.66, 1.0),
            visualFramePosition=[0.0, 0.0, 0.034],
            visualFrameOrientation=p.getQuaternionFromEuler([math.pi / 2, 0.0, -math.pi / 2]),
        ),
        p.createVisualShape(p.GEOM_BOX, halfExtents=[0.044, 0.0135, 0.005], rgbaColor=(0.74, 0.76, 0.79, 1.0)),
        p.createVisualShape(p.GEOM_BOX, halfExtents=[0.064, 0.0137, 0.035], rgbaColor=(0.14, 0.15, 0.17, 1.0)),
    ]
    link_pos = [[0, 0, 0], [0, 0, 0.073], [0, 0, 0.115]]
    link_orn = [[0, 0, 0, 1]] * 3
    bid = p.createMultiBody(
        0.25,
        col,
        vis_tip,
        basePosition=[0.0, 0.65, 0.35],
        linkMasses=link_masses,
        linkCollisionShapeIndices=link_cols,
        linkVisualShapeIndices=link_vis,
        linkPositions=link_pos,
        linkOrientations=link_orn,
        linkInertialFramePositions=[[0, 0, 0]] * 3,
        linkInertialFrameOrientations=[[0, 0, 0, 1]] * 3,
        linkParentIndices=[0, 0, 0],
        linkJointTypes=[p.JOINT_FIXED] * 3,
        linkJointAxis=[[0, 0, 1]] * 3,
    )
    p.changeDynamics(bid, -1, lateralFriction=0.5, linearDamping=0.8, angularDamping=0.8)
    cid = p.createConstraint(bid, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], [0.0, 0.65, 0.35])
    return bid, cid


def survey_cam2(blocks: list[BodyBlock], pusher_id: int, pusher_cid: int) -> tuple[list[BlockDetection], list[tuple[float, float]], float]:
    """Render overhead cam2 segmentation to get true 3D occlusion, visible area, and bboxes."""
    # Park pusher out of camera view during survey
    p.changeConstraint(pusher_cid, [0.0, 0.65, 0.80], [0, 0, 0, 1], maxForce=200)
    p.resetBasePositionAndOrientation(pusher_id, [0.0, 0.65, 0.80], [0, 0, 0, 1])
    cx = 0.5 * (BIN.x_min + BIN.x_max)
    cy = 0.5 * (BIN.y_min + BIN.y_max)
    view = p.computeViewMatrix([cx, cy, CAM_Z], [cx, cy, FLOOR_Z], [0, 1, 0])
    fov = 48.0
    proj = p.computeProjectionMatrixFOV(fov, CAM_W / CAM_H, 0.05, 1.2)
    _, _, _, _, seg = p.getCameraImage(CAM_W, CAM_H, view, proj, renderer=p.ER_TINY_RENDERER)
    seg_arr = np.asarray(seg, dtype=np.int32).reshape(CAM_H, CAM_W)

    # Exact floor-level px/m^2 from pinhole camera geometry
    view_h_m = 2.0 * (CAM_Z - FLOOR_Z) * math.tan(math.radians(fov / 2.0))
    px_per_m = CAM_H / view_h_m
    floor_px_per_m2 = px_per_m * px_per_m

    dets: list[BlockDetection] = []
    xys: list[tuple[float, float]] = []
    for blk in blocks:
        ys, xs = np.nonzero(seg_arr == blk.body_id)
        if len(xs) < 8:
            continue
        pos, orn = p.getBasePositionAndOrientation(blk.body_id)
        yaw_deg = math.degrees(p.getEulerFromQuaternion(orn)[2])
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        dets.append(
            BlockDetection(
                color=blk.color,
                u=float(xs.mean()),
                v=float(ys.mean()),
                area_px=float(len(xs)),
                angle_deg=yaw_deg,
                bbox=(x0, y0, max(1, x1 - x0), max(1, y1 - y0)),
            )
        )
        xys.append((float(pos[0]), float(pos[1])))
    return dets, xys, floor_px_per_m2


def move_pusher(
    pusher_id: int,
    pusher_cid: int,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    steps: int,
    sleep_s: float,
    yaw_deg: float = 0.0,
) -> None:
    """Smoothly drive the dynamic pink gripper via constraint at `yaw_deg` so PyBullet computes real contact & friction."""
    orn = p.getQuaternionFromEuler([0.0, 0.0, math.radians(yaw_deg)])
    p.resetBasePositionAndOrientation(pusher_id, list(start), orn)
    p.changeConstraint(pusher_cid, list(start), orn, maxForce=40)
    for i in range(1, steps + 1):
        t = i / steps
        pos = [start[k] + (end[k] - start[k]) * t for k in range(3)]
        p.changeConstraint(pusher_cid, pos, orn, maxForce=40)
        p.stepSimulation()
        if sleep_s > 0:
            time.sleep(sleep_s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    cid = p.connect(p.DIRECT if args.headless else p.GUI)
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / 120.0)
    if not args.headless:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.resetDebugVisualizerCamera(0.58, 0, -58, [0.0, 0.65, 0.03])

    cfg = PileStrategyConfig()
    build_bin(cfg)
    blocks = spawn_blocks_3d(args.blocks, args.seed)
    pusher_id, pusher_cid = create_pink_pusher()
    recent_push_xys: list[tuple[float, float]] = []
    sleep_s = 0.0 if args.headless else 0.006
    step_num = picked = pushed = 0
    debug_txt = -1

    while blocks and step_num < args.blocks * 5:
        dets, xys, floor_px_per_m2 = survey_cam2(blocks, pusher_id, pusher_cid)
        act = plan_next_action(
            dets, xys, BIN, FLOOR_Z, cfg=cfg, floor_px_per_m2=floor_px_per_m2, recent_push_xys=recent_push_xys[-12:]
        )
        step_num += 1
        if act.kind == "none":
            break
        if not args.headless:
            if debug_txt >= 0:
                p.removeUserDebugItem(debug_txt)
            debug_txt = p.addUserDebugText(
                f"Step {step_num} | Picked {picked} | Pushed {pushed} | Left {len(blocks)} | {act.kind.upper()}: {act.reason[:65]}",
                [-0.24, 0.83, 0.16],
                textColorRGB=[1, 1, 1],
                textSize=1.1,
            )

        if act.kind == "pick" and act.candidate is not None:
            tx, ty = act.candidate.xy_m
            # Pick highest-Z block matching target XY
            def _dist_key(b: BodyBlock) -> tuple[float, float]:
                pos, _ = p.getBasePositionAndOrientation(b.body_id)
                return (math.hypot(pos[0] - tx, pos[1] - ty), -pos[2])

            chosen = min(blocks, key=_dist_key)
            bpos, _ = p.getBasePositionAndOrientation(chosen.body_id)
            pick_yaw = act.grasp_yaw_deg if act.grasp_yaw_deg is not None else 0.0
            # Body origin is at closed pink fingertips' bottom tip
            move_pusher(pusher_id, pusher_cid, (tx, ty, 0.22), (tx, ty, bpos[2] + 0.004), 25, sleep_s, yaw_deg=pick_yaw)
            p.removeBody(chosen.body_id)
            blocks.remove(chosen)
            move_pusher(pusher_id, pusher_cid, (tx, ty, bpos[2] + 0.004), (tx, ty, 0.22), 20, sleep_s, yaw_deg=pick_yaw)
            picked += 1
        elif act.kind == "push" and act.candidate is not None and act.push is not None:
            sx, sy = act.push.start_xy_m
            ex, ey = act.push.end_xy_m
            recent_push_xys.append(act.candidate.xy_m)
            # Body origin is at closed pink tips' bottom end; align flat 20 mm face perpendicular to sweep
            tip_z = max(FLOOR_Z + 0.002, act.push.push_tcp_z_m - 0.032)
            push_yaw = act.push.push_yaw_deg
            move_pusher(pusher_id, pusher_cid, (sx, sy, 0.22), (sx, sy, tip_z), 25, sleep_s, yaw_deg=push_yaw)
            move_pusher(pusher_id, pusher_cid, (sx, sy, tip_z), (ex, ey, tip_z), 65, sleep_s, yaw_deg=push_yaw)
            move_pusher(pusher_id, pusher_cid, (ex, ey, tip_z), (ex, ey, 0.22), 20, sleep_s, yaw_deg=push_yaw)
            pushed += 1

        # Let disturbed/tumbling blocks settle under real 3D gravity before next cam2 survey
        for _ in range(90):
            p.stepSimulation()
            if sleep_s > 0:
                time.sleep(sleep_s * 0.25)

    print(f"3D PyBullet finished in {step_num} steps: picked={picked}, pushed={pushed}, remaining={len(blocks)}")
    if not args.headless:
        time.sleep(2.0)
    p.disconnect(cid)
    return 0 if not blocks else 1


if __name__ == "__main__":
    raise SystemExit(main())
