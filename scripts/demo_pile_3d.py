"""Interactive 3D PyBullet physics simulator for forgis/pile_strategy.py using REAL main configs.

Uses:
  - Real config/floor.json (source_bin 230.9 x 334.4 mm, tilted floor plane FloorConfig.z_at, rim wall_top_z_m)
  - Real config/gripper.json (GripperCalibration flat pre-open & delta_w_m fingertip rise)
  - Real colliding forgis/tool.py gripper envelope (pink_finger.stl tips + colliding aluminium blocks,
    2F-140 inner knuckles, and 64 mm 2F-140 outer fingers)
  - Verifies zero bin-wall collisions and zero <5 mm floor violations on every pick, spread_pick_drop, and push.

Usage:
    python scripts/demo_pile_3d.py                          # interactive GUI (real bin, 24 blocks, seed 7)
    python scripts/demo_pile_3d.py --headless --seeds 1 2 3 7 12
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

from forgis import tool as _tool  # noqa: E402
from forgis.fallback_pick import (  # noqa: E402
    BinFootprint,
    BlockDetection,
    FallbackPolicyRunner,
    FloorConfig,
    GripperCalibration,
)
from forgis.pile_strategy import (  # noqa: E402
    PileStrategyConfig,
    geometry_for_color,
    plan_next_action,
)

CAM_W, CAM_H = 320, 240
CAM_HEIGHT_ABOVE_FLOOR_M = 0.52

COLORS_RGBA = {
    "blue": (0.12, 0.34, 0.82, 1.0),
    "black": (0.12, 0.12, 0.14, 1.0),
    "beige": (0.86, 0.78, 0.64, 1.0),
}


@dataclass
class BodyBlock:
    body_id: int
    color: str


@dataclass
class SimResult:
    seed: int
    n_blocks: int
    steps: int
    picked: int
    spread: int
    pushed: int
    remaining: int
    wall_collisions: int
    floor_violations: int
    min_wall_slack_mm: float


def _quat_from_yaw_down(yaw_deg: float) -> list[float]:
    half = math.radians(yaw_deg) / 2.0
    return [math.cos(half), math.sin(half), 0.0, 0.0]


def build_bin(bin_fp: BinFootprint, floor: FloorConfig, cfg: PileStrategyConfig) -> tuple[int, list[int]]:
    """Create solid 3D bin floor (at real bin_floor_z_m) + 4 solid bin walls from real config/floor.json."""
    cx = 0.5 * (bin_fp.x_min + bin_fp.x_max)
    cy = 0.5 * (bin_fp.y_min + bin_fp.y_max)
    lx = bin_fp.x_max - bin_fp.x_min
    ly = bin_fp.y_max - bin_fp.y_min
    fz = floor.bin_floor_z_m
    wall_t = 0.012
    wall_h = max(0.08, bin_fp.wall_top_z_m - fz)
    wall_mid_z = fz + wall_h / 2.0

    def _box(hx: float, hy: float, hz: float, pos: tuple[float, float, float], rgba: tuple[float, float, float, float]) -> int:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, hz])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=rgba)
        bid = p.createMultiBody(0, col, vis, basePosition=pos)
        p.changeDynamics(bid, -1, lateralFriction=0.55, restitution=0.05)
        return bid

    floor_id = _box(0.55, 0.55, 0.01, (cx, cy, fz - 0.01), (0.88, 0.88, 0.86, 1.0))
    wall_rgba = (0.58, 0.60, 0.64, 0.85)
    wall_ids = [
        _box(wall_t / 2, ly / 2 + wall_t, wall_h / 2, (bin_fp.x_min - wall_t / 2, cy, wall_mid_z), wall_rgba),
        _box(wall_t / 2, ly / 2 + wall_t, wall_h / 2, (bin_fp.x_max + wall_t / 2, cy, wall_mid_z), wall_rgba),
        _box(lx / 2, wall_t / 2, wall_h / 2, (cx, bin_fp.y_min - wall_t / 2, wall_mid_z), wall_rgba),
        _box(lx / 2, wall_t / 2, wall_h / 2, (cx, bin_fp.y_max + wall_t / 2, wall_mid_z), wall_rgba),
    ]

    # Draw Y-aligned pickable zone (yaw=90: 40 mm X margin, 114 mm Y margin) in green and thin-axis (40 mm) in yellow
    def _rect(mx: float, my: float, rgb: list[float], z: float) -> None:
        x0, x1 = bin_fp.x_min + mx, bin_fp.x_max - mx
        y0, y1 = bin_fp.y_min + my, bin_fp.y_max - my
        if x1 <= x0 or y1 <= y0:
            return
        pts = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        for i in range(4):
            p.addUserDebugLine(pts[i], pts[(i + 1) % 4], rgb, lineWidth=2.0)

    _rect(cfg.wall_parallel_min_clear_m, cfg.open_wall_margin_m, [0.1, 0.85, 0.2], fz + 0.002)
    _rect(cfg.closed_wall_margin_m, cfg.closed_wall_margin_m, [0.95, 0.75, 0.1], fz + 0.002)
    return floor_id, wall_ids


def spawn_blocks_3d(bin_fp: BinFootprint, floor: FloorConfig, n_blocks: int, seed: int) -> list[BodyBlock]:
    """Drop n_blocks real CAD-sized 3D rigid bodies into the real source_bin and settle under gravity."""
    rng = np.random.default_rng(seed)
    palette = ["blue"] * 10 + ["black"] * 8 + ["beige"] * 2
    while len(palette) < n_blocks:
        palette.append(["blue", "black", "beige"][len(palette) % 3])
    palette = palette[:n_blocks]
    rng.shuffle(palette)

    cx = 0.5 * (bin_fp.x_min + bin_fp.x_max)
    cy = 0.5 * (bin_fp.y_min + bin_fp.y_max)
    fz = floor.bin_floor_z_m
    bodies: list[BodyBlock] = []
    for i, color in enumerate(palette):
        g = geometry_for_color(color)
        hx, hy, hz = g.length_m / 2, g.height_m / 2, g.width_m / 2
        if i < max(4, n_blocks // 5):
            side = i % 4
            if side == 0:
                x, y = bin_fp.x_min + 0.042, float(rng.uniform(bin_fp.y_min + 0.05, bin_fp.y_max - 0.05))
            elif side == 1:
                x, y = bin_fp.x_max - 0.042, float(rng.uniform(bin_fp.y_min + 0.05, bin_fp.y_max - 0.05))
            elif side == 2:
                x, y = float(rng.uniform(bin_fp.x_min + 0.045, bin_fp.x_max - 0.045)), bin_fp.y_max - 0.042
            else:
                x, y = float(rng.uniform(bin_fp.x_min + 0.045, bin_fp.x_max - 0.045)), bin_fp.y_min + 0.042
            z = fz + 0.03 + 0.015 * (i // 4)
        else:
            x = float(np.clip(rng.normal(cx, 0.042), bin_fp.x_min + 0.045, bin_fp.x_max - 0.045))
            y = float(np.clip(rng.normal(cy, 0.055), bin_fp.y_min + 0.050, bin_fp.y_max - 0.050))
            z = fz + 0.025 + 0.012 * (i - n_blocks // 5)
        orn = p.getQuaternionFromEuler([0.0, 0.0, float(rng.uniform(-math.pi, math.pi))])
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, hz])
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, hz], rgbaColor=COLORS_RGBA[color])
        bid = p.createMultiBody(0.025, col, vis, basePosition=[x, y, z], baseOrientation=orn)
        p.changeDynamics(bid, -1, lateralFriction=0.45, spinningFriction=0.01, rollingFriction=0.005, restitution=0.05)
        bodies.append(BodyBlock(body_id=bid, color=color))

    for _ in range(300):
        p.stepSimulation()
    return bodies


def create_colliding_gripper(bin_fp: BinFootprint) -> tuple[int, int]:
    """Create the REAL colliding UR12e_2 gripper from forgis/tool.py TOOL_PARTS + sim/assets/pink_finger.stl.

    ALL upper parts (aluminium blocks, 2F-140 inner knuckles, 64 mm 2F-140 outer fingers) have REAL
    PyBullet collision shapes so any wall clipping is physically detected and counted!
    """
    pink_stl = REPO / "sim" / "assets" / "pink_finger.stl"
    pink_obj = Path(tempfile.gettempdir()) / "forgis_pink_finger.obj"
    if not pink_obj.exists():
        trimesh.load(str(pink_stl)).export(str(pink_obj))

    cx = 0.5 * (bin_fp.x_min + bin_fp.x_max)
    cy = 0.5 * (bin_fp.y_min + bin_fp.y_max)
    start_pos = [cx, cy, 0.35]

    # Base: closed pink fingertips (20 mm wide along X, 10 mm thick along Y, 68 mm tall)
    col_tip = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.010, 0.005, 0.034], collisionFramePosition=[0, 0, 0.034])
    vis_tip = p.createVisualShape(
        p.GEOM_MESH,
        fileName=str(pink_obj),
        rgbaColor=(0.96, 0.42, 0.66, 1.0),
        visualFramePosition=[0.0, 0.0, 0.034],
        visualFrameOrientation=p.getQuaternionFromEuler([math.pi / 2, 0.0, math.pi / 2]),
    )
    # Colliding upper links matching forgis/tool.py TOOL_PARTS exact dimensions!
    col_alu = p.createCollisionShape(p.GEOM_BOX, halfExtents=[_tool.FINGER_BLOCK_OUTER_M, _tool.FINGER_BLOCK_DEPTH_M / 2, 0.005])
    col_knuckle = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.027, 0.0196, 0.015])
    col_outer = p.createCollisionShape(p.GEOM_BOX, halfExtents=[_tool.OUTER_FINGERS_FROM_AXIS_M, 0.0137, 0.035])

    link_masses = [0.01, 0.01, 0.01, 0.01]
    link_cols = [-1, col_alu, col_knuckle, col_outer]
    link_vis = [
        p.createVisualShape(
            p.GEOM_MESH,
            fileName=str(pink_obj),
            rgbaColor=(0.96, 0.42, 0.66, 1.0),
            visualFramePosition=[0.0, 0.0, 0.034],
            visualFrameOrientation=p.getQuaternionFromEuler([math.pi / 2, 0.0, -math.pi / 2]),
        ),
        p.createVisualShape(p.GEOM_BOX, halfExtents=[_tool.FINGER_BLOCK_OUTER_M, _tool.FINGER_BLOCK_DEPTH_M / 2, 0.005], rgbaColor=(0.74, 0.76, 0.79, 1.0)),
        p.createVisualShape(p.GEOM_BOX, halfExtents=[0.027, 0.0196, 0.015], rgbaColor=(0.24, 0.25, 0.28, 1.0)),
        p.createVisualShape(p.GEOM_BOX, halfExtents=[_tool.OUTER_FINGERS_FROM_AXIS_M, 0.0137, 0.035], rgbaColor=(0.14, 0.15, 0.17, 1.0)),
    ]
    link_pos = [[0, 0, 0], [0, 0, 0.073], [0, 0, 0.093], [0, 0, 0.115]]
    link_orn = [[0, 0, 0, 1]] * 4
    bid = p.createMultiBody(
        0.25,
        col_tip,
        vis_tip,
        basePosition=start_pos,
        linkMasses=link_masses,
        linkCollisionShapeIndices=link_cols,
        linkVisualShapeIndices=link_vis,
        linkPositions=link_pos,
        linkOrientations=link_orn,
        linkInertialFramePositions=[[0, 0, 0]] * 4,
        linkInertialFrameOrientations=[[0, 0, 0, 1]] * 4,
        linkParentIndices=[0, 0, 0, 0],
        linkJointTypes=[p.JOINT_FIXED] * 4,
        linkJointAxis=[[0, 0, 1]] * 4,
    )
    p.changeDynamics(bid, -1, lateralFriction=0.5, linearDamping=0.8, angularDamping=0.8)
    cid = p.createConstraint(bid, -1, -1, -1, p.JOINT_FIXED, [0, 0, 0], [0, 0, 0], start_pos)
    return bid, cid


def survey_cam2(
    blocks: list[BodyBlock],
    bin_fp: BinFootprint,
    floor: FloorConfig,
    pusher_id: int,
    pusher_cid: int,
) -> tuple[list[BlockDetection], list[tuple[float, float]], float]:
    """Render overhead cam2 segmentation to get true 3D occlusion, visible area, and bboxes."""
    cx = 0.5 * (bin_fp.x_min + bin_fp.x_max)
    cy = 0.5 * (bin_fp.y_min + bin_fp.y_max)
    fz = floor.bin_floor_z_m
    cam_z = fz + CAM_HEIGHT_ABOVE_FLOOR_M

    p.changeConstraint(pusher_cid, [cx, cy, cam_z + 0.25], [0, 0, 0, 1], maxForce=200)
    p.resetBasePositionAndOrientation(pusher_id, [cx, cy, cam_z + 0.25], [0, 0, 0, 1])

    view = p.computeViewMatrix([cx, cy, cam_z], [cx, cy, fz], [0, 1, 0])
    fov = 48.0
    proj = p.computeProjectionMatrixFOV(fov, CAM_W / CAM_H, 0.05, 1.2)
    _, _, _, _, seg = p.getCameraImage(CAM_W, CAM_H, view, proj, renderer=p.ER_TINY_RENDERER)
    seg_arr = np.asarray(seg, dtype=np.int32).reshape(CAM_H, CAM_W)

    view_h_m = 2.0 * CAM_HEIGHT_ABOVE_FLOOR_M * math.tan(math.radians(fov / 2.0))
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


def move_gripper(
    pusher_id: int,
    pusher_cid: int,
    wall_ids: list[int],
    floor: FloorConfig,
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    steps: int,
    sleep_s: float,
    yaw_deg: float = 0.0,
) -> tuple[int, int]:
    """Drive colliding gripper via constraint and count any real PyBullet wall collisions or <5 mm floor violations."""
    orn = p.getQuaternionFromEuler([0.0, 0.0, math.radians(yaw_deg)])
    p.resetBasePositionAndOrientation(pusher_id, list(start), orn)
    p.changeConstraint(pusher_cid, list(start), orn, maxForce=40)
    wall_hits = 0
    floor_hits = 0
    for i in range(1, steps + 1):
        t = i / steps
        pos = [start[k] + (end[k] - start[k]) * t for k in range(3)]
        p.changeConstraint(pusher_cid, pos, orn, maxForce=40)
        p.stepSimulation()
        if any(p.getContactPoints(pusher_id, wid) for wid in wall_ids):
            wall_hits += 1
        actual_pos, _ = p.getBasePositionAndOrientation(pusher_id)
        if actual_pos[2] < floor.z_at(actual_pos[0], actual_pos[1]) + 0.0045:
            floor_hits += 1
        if sleep_s > 0:
            time.sleep(sleep_s)
    return wall_hits, floor_hits


def run_seed(n_blocks: int, seed: int, headless: bool) -> SimResult:
    floor = FloorConfig.load()
    gcal = GripperCalibration.load()
    assert floor.source_bin is not None, "config/floor.json must have source_bin"
    bin_fp = floor.source_bin
    cfg = PileStrategyConfig()
    picker = FallbackPolicyRunner(cell=None, floor=floor, gripper_calib=gcal, dry_run_motions=True)

    cid = p.connect(p.DIRECT if headless else p.GUI)
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(1.0 / 120.0)
    cx = 0.5 * (bin_fp.x_min + bin_fp.x_max)
    cy = 0.5 * (bin_fp.y_min + bin_fp.y_max)
    if not headless:
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.resetDebugVisualizerCamera(0.55, 0, -58, [cx, cy, floor.bin_floor_z_m + 0.03])

    _, wall_ids = build_bin(bin_fp, floor, cfg)
    blocks = spawn_blocks_3d(bin_fp, floor, n_blocks, seed)
    pusher_id, pusher_cid = create_colliding_gripper(bin_fp)

    recent_push_xys: list[tuple[float, float]] = []
    failed_pick_xys: list[tuple[float, float]] = []
    sleep_s = 0.0 if headless else 0.005
    step_num = picked = spread = pushed = 0
    wall_collisions = floor_violations = 0
    min_wall_slack_m = 1.0
    debug_txt = -1
    hover_z = bin_fp.wall_top_z_m + 0.08

    while blocks and step_num < n_blocks * 4:
        dets, xys, floor_px_per_m2 = survey_cam2(blocks, bin_fp, floor, pusher_id, pusher_cid)
        act = plan_next_action(
            dets,
            xys,
            bin_fp,
            floor.bin_floor_z_m,
            cfg=cfg,
            floor_px_per_m2=floor_px_per_m2,
            recent_push_xys=recent_push_xys[-12:],
            failed_pick_xys=failed_pick_xys[-12:],
            floor=floor,
            gripper_calib=gcal,
        )
        step_num += 1
        if act.kind == "none":
            break
        if not headless:
            if debug_txt >= 0:
                p.removeUserDebugItem(debug_txt)
            debug_txt = p.addUserDebugText(
                f"Step {step_num} | Picked {picked} | Spread {spread} | Pushed {pushed} | Left {len(blocks)} | {act.kind.upper()}",
                [bin_fp.x_min - 0.05, bin_fp.y_max + 0.04, bin_fp.wall_top_z_m + 0.05],
                textColorRGB=[1, 1, 1],
                textSize=1.1,
            )

        if act.kind == "pick" and act.candidate is not None:
            tx, ty = act.candidate.xy_m
            pick_yaw = act.grasp_yaw_deg if act.grasp_yaw_deg is not None else 90.0
            open_mm = act.preopen_width_mm or cfg.preopen_width_mm
            fz_here = floor.z_at(tx, ty)
            ok_w, _ = picker.check_bin_wall_clearance(
                tx, ty, fz_here + cfg.min_floor_clearance_m + _tool.FINGERTIP_BELOW_TCP_M,
                opening_mm=open_mm, quat=_quat_from_yaw_down(pick_yaw)
            )
            if not ok_w:
                wall_collisions += 1
            slack = min(tx - bin_fp.x_min, bin_fp.x_max - tx, ty - bin_fp.y_min, bin_fp.y_max - ty)
            min_wall_slack_m = min(min_wall_slack_m, slack)

            chosen = min(
                blocks,
                key=lambda b: (
                    math.hypot(p.getBasePositionAndOrientation(b.body_id)[0][0] - tx, p.getBasePositionAndOrientation(b.body_id)[0][1] - ty),
                    -p.getBasePositionAndOrientation(b.body_id)[0][2],
                ),
            )
            bpos, _ = p.getBasePositionAndOrientation(chosen.body_id)
            target_tip_z = max(fz_here + cfg.min_floor_clearance_m, bpos[2] + 0.003)
            wh1, fh1 = move_gripper(pusher_id, pusher_cid, wall_ids, floor, (tx, ty, hover_z), (tx, ty, target_tip_z), 20, sleep_s, yaw_deg=pick_yaw)
            p.removeBody(chosen.body_id)
            blocks.remove(chosen)
            wh2, fh2 = move_gripper(pusher_id, pusher_cid, wall_ids, floor, (tx, ty, target_tip_z), (tx, ty, hover_z), 18, sleep_s, yaw_deg=pick_yaw)
            wall_collisions += int((wh1 + wh2) > 0)
            floor_violations += int((fh1 + fh2) > 0)
            picked += 1

        elif act.kind == "spread_pick_drop" and act.spread is not None:
            sp = act.spread
            px, py = sp.pick_xy_m
            dx, dy = sp.drop_xy_m
            chosen = min(
                blocks,
                key=lambda b: (
                    math.hypot(p.getBasePositionAndOrientation(b.body_id)[0][0] - px, p.getBasePositionAndOrientation(b.body_id)[0][1] - py),
                    -p.getBasePositionAndOrientation(b.body_id)[0][2],
                ),
            )
            fz_p = floor.z_at(px, py)
            wh1, fh1 = move_gripper(pusher_id, pusher_cid, wall_ids, floor, (px, py, hover_z), (px, py, fz_p + cfg.min_floor_clearance_m), 20, sleep_s, yaw_deg=sp.pick_yaw_deg)
            p.resetBasePositionAndOrientation(chosen.body_id, [dx, dy, sp.drop_tcp_z_m - _tool.FINGERTIP_BELOW_TCP_M], p.getQuaternionFromEuler([0, 0, 0]))
            wh2, fh2 = move_gripper(pusher_id, pusher_cid, wall_ids, floor, (dx, dy, hover_z), (dx, dy, sp.drop_tcp_z_m - _tool.FINGERTIP_BELOW_TCP_M), 20, sleep_s, yaw_deg=sp.pick_yaw_deg)
            wall_collisions += int((wh1 + wh2) > 0)
            floor_violations += int((fh1 + fh2) > 0)
            spread += 1

        elif act.kind == "push" and act.candidate is not None and act.push is not None:
            sx, sy = act.push.start_xy_m
            ex, ey = act.push.end_xy_m
            recent_push_xys.append(act.candidate.xy_m)
            tip_z = act.push.push_tcp_z_m - _tool.FINGERTIP_BELOW_TCP_M
            push_yaw = act.push.push_yaw_deg
            for qx, qy in ((sx, sy), (ex, ey)):
                slack = min(qx - bin_fp.x_min, bin_fp.x_max - qx, qy - bin_fp.y_min, bin_fp.y_max - qy)
                min_wall_slack_m = min(min_wall_slack_m, slack)
            wh1, fh1 = move_gripper(pusher_id, pusher_cid, wall_ids, floor, (sx, sy, hover_z), (sx, sy, tip_z), 20, sleep_s, yaw_deg=push_yaw)
            wh2, fh2 = move_gripper(pusher_id, pusher_cid, wall_ids, floor, (sx, sy, tip_z), (ex, ey, tip_z), 50, sleep_s, yaw_deg=push_yaw)
            wh3, fh3 = move_gripper(pusher_id, pusher_cid, wall_ids, floor, (ex, ey, tip_z), (ex, ey, hover_z), 18, sleep_s, yaw_deg=push_yaw)
            wall_collisions += int((wh1 + wh2 + wh3) > 0)
            floor_violations += int((fh1 + fh2 + fh3) > 0)
            pushed += 1

        for _ in range(90):
            p.stepSimulation()
            if sleep_s > 0:
                time.sleep(sleep_s * 0.25)

    if not headless:
        time.sleep(1.5)
    p.disconnect(cid)
    return SimResult(
        seed=seed,
        n_blocks=n_blocks,
        steps=step_num,
        picked=picked,
        spread=spread,
        pushed=pushed,
        remaining=len(blocks),
        wall_collisions=wall_collisions,
        floor_violations=floor_violations,
        min_wall_slack_mm=round(min_wall_slack_m * 1000.0, 1),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="Run multiple seeds in batch")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    seeds = args.seeds if args.seeds else [args.seed]
    results = [run_seed(args.blocks, s, args.headless) for s in seeds]
    for r in results:
        print(
            f"seed={r.seed:2d}: picked={r.picked:2d}/{r.n_blocks} spread={r.spread} pushed={r.pushed:2d} "
            f"remaining={r.remaining:2d} wall_collisions={r.wall_collisions} floor_violations={r.floor_violations} "
            f"min_wall_dist={r.min_wall_slack_mm:.1f}mm ({r.steps} steps)"
        )
    if len(results) > 1:
        tot_p = sum(r.picked for r in results)
        tot_b = sum(r.n_blocks for r in results)
        tot_wc = sum(r.wall_collisions for r in results)
        tot_fv = sum(r.floor_violations for r in results)
        min_wd = min(r.min_wall_slack_mm for r in results)
        print(f"TOTAL ({len(results)} seeds): picked={tot_p}/{tot_b} ({100*tot_p/tot_b:.1f}%), wall_collisions={tot_wc}, floor_violations={tot_fv}, min_wall_dist={min_wd:.1f}mm")
    return 0 if all(r.wall_collisions == 0 and r.floor_violations == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
