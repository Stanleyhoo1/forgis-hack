"""Build the twin's USD stage from sim/cell.yaml and a SceneSpec, and save it for inspection.

Robot (--robot kinematic, the default and what gen_episodes.py uses): every URDF link as its own Xform, posed from
the calibrated FK (sim.twin.model.Ur12e.link_poses), no physics. --robot urdf instead imports
sim/assets/ur12e_2f140.urdf with Isaac Sim's URDF importer (fixed base; a copy with a root link at the controller's
base frame, because the URDF's base_link is that frame turned 180 deg about z) and poses its link prims the same way.
World frame = the controller's base frame, so table, bins and blocks come straight from the SceneSpec, whose poses
all come from cell.yaml (never hard-coded): after the team moves the table or a bin, re-measure them with
sim/measure_bins.py and rebuild. cam2 hangs under tool0 with cam2.json's fisheye scaled to --size; cam1 (rough,
UNCALIBRATED) is optional.

GPU box (Isaac's venv):  python sim/isaac/build_scene.py --seed 3 --out ~/sim_out/scene_3.usd --render
                         [--settle-physics] [--robot urdf] [--q-deg -90 -90 90 -90 -90 0] [--gripper 0]
CPU, no Isaac (usd-core in sim/.venv; no physics, no rendering):
    sim/.venv/bin/python sim/isaac/build_scene.py --offline --seed 3 --out /tmp/scene_3.usda
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from sim.twin import model as M  # noqa: E402
from sim.twin import scene as S  # noqa: E402

URDF_ROOT = "/World/RobotURDF"


def build_parser() -> argparse.ArgumentParser:
    from sim.isaac.gen_episodes import parse_size

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help=".usd / .usda to write (and .scene.json beside it)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--seed", type=int, default=0, help="sample a scene with this seed")
    g.add_argument("--scene", type=Path, default=None, help="a SceneSpec JSON (e.g. from a hand-off episode)")
    p.add_argument("--config", type=Path, default=None, help="cell.yaml (default sim/cell.yaml)")
    p.add_argument("--size", type=parse_size, default=(640, 480), help="camera output size WxH")
    p.add_argument("--no-cam1", action="store_true", help="leave cam1 out")
    p.add_argument("--robot", choices=("kinematic", "urdf"), default="kinematic")
    p.add_argument("--q-deg", type=float, nargs=6, default=None, help="arm joints in degrees (default: home)")
    p.add_argument("--gripper", type=float, default=0.0, help="0 open .. 1 closed")
    p.add_argument("--settle-physics", action="store_true", help="re-settle the blocks with PhysX (Isaac only)")
    p.add_argument("--light-scale", type=float, default=1.0)
    p.add_argument("--render", action="store_true", help="also render each camera to PNG beside --out (Isaac only)")
    p.add_argument("--renderer", default="RaytracedLighting")
    p.add_argument("--offline", action="store_true", help="author with usd-core, no Isaac Sim (no physics, no render)")
    return p


def load_scene(args: argparse.Namespace, cfg: dict) -> S.SceneSpec:
    if args.scene is not None:
        return S.SceneSpec.from_json(args.scene.read_text())
    return S.sample_scene(cfg, np.random.default_rng(args.seed), seed=args.seed)


def pose_prims_world(stage: Any, poses: dict[str, np.ndarray]) -> None:
    """Give prims world poses (parents first), whatever hierarchy they're in."""
    from sim.isaac import stage as st

    for path in sorted(poses, key=lambda p: p.count("/")):
        parent = stage.GetPrimAtPath(path).GetParent()
        parent_world = st.world_matrix(stage, str(parent.GetPath())) if parent and str(parent.GetPath()) != "/" \
            else np.eye(4)
        st.set_local_matrix(stage.GetPrimAtPath(path), np.linalg.inv(parent_world) @ poses[path])


def add_urdf_robot(stage: Any, robot: M.Ur12e, work_dir: Path, q: Any, gripper: float) -> dict[str, str]:
    """Import the URDF (controller-frame root), reference it at /World/RobotURDF, pose its links at q; returns
    link name -> prim path."""
    from sim.isaac import runtime
    from sim.isaac import stage as st

    urdf = st.controller_frame_urdf(M.DEFAULT_URDF, work_dir / "ur12e_2f140_base.urdf")
    usd = runtime.import_urdf(urdf, work_dir / "urdf_usd")
    prim = stage.DefinePrim(URDF_ROOT, "Xform")
    prim.GetReferences().AddReference(usd)
    poses = robot.link_poses(q, gripper)
    found = st.find_prims_by_name(stage, URDF_ROOT, set(poses))
    pose_prims_world(stage, {path: poses[name] for name, path in found.items()})
    return found


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.offline and (args.settle_physics or args.render or args.robot == "urdf"):
        raise SystemExit("--offline can't --settle-physics, --render or --robot urdf (they need Isaac Sim)")
    app, code = None, 1
    try:
        if not args.offline:
            from sim.isaac import runtime

            app = runtime.start_app(args.renderer)
            stage = runtime.new_stage()
        else:
            from pxr import Usd

            stage = Usd.Stage.CreateInMemory()
        from sim.isaac import stage as st

        cfg = M.load_config(args.config)
        robot = M.Ur12e(cfg)
        scene = load_scene(args, cfg)
        cams = ["cam2"] + ([] if args.no_cam1 or not cfg["cameras"].get("cam1", {}).get("enabled", True) else ["cam1"])
        setups = {c: st.fisheye_setup(cfg, c, args.size) for c in cams}
        h = st.build_stage(stage, cfg, robot, scene, setups, args.light_scale)
        if args.settle_physics:
            settled = runtime.settle_with_physics(stage, h.cell, cfg, scene)
            if settled is None:
                print("physics settle rejected (a block jumped or left the bin): keeping the CPU settle")
            else:
                scene = settled
                st.set_scene(stage, h, cfg, scene, args.light_scale)
        q = robot.home if args.q_deg is None else np.radians(args.q_deg)
        st.set_robot_pose(h.robot, robot, q, args.gripper)
        if args.robot == "urdf":
            found = add_urdf_robot(stage, robot, args.out.parent / "urdf_import", q, args.gripper)
            st.set_visible(stage, h.robot.root, False)  # the imported robot replaces the kinematic one ...
            for path in h.cameras.values():  # ... but cam2 still hangs on the kinematic tool0 (same pose)
                if path.startswith(h.robot.root):
                    st.set_visible(stage, path, True)
            print(f"URDF robot: {len(found)} links posed")
        errs = st.check_robot(stage, h, robot, q, args.gripper)
        print("stage vs model:", {k: f"{v:.2e}" for k, v in errs.items()})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        stage.Export(str(args.out))
        args.out.with_suffix(".scene.json").write_text(scene.to_json())
        print(f"wrote {args.out} ({len(scene.blocks)} blocks, cameras {cams}, sizes "
              f"{ {c: s.render_size for c, s in setups.items()} } incl. pad)")
        if args.render:
            import cv2

            renderer = runtime.Renderer(h.cameras, setups)
            renderer.warm_up()
            for name, rgb in renderer.render().items():
                png = args.out.with_name(f"{args.out.stem}_{name}.png")
                cv2.imwrite(str(png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                print(f"wrote {png}")
            renderer.close()
        code = 0
    except Exception:
        # print now: with Kit's fast shutdown (the 6.2 default) close_app() ends the process before Python would
        traceback.print_exc()
        raise
    finally:
        if app is not None:
            from sim.isaac import runtime

            runtime.close_app(app, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
