"""Generate randomised stage-1 episodes ("approach and inspect the terminal block") with Isaac Sim, headless.

Per episode: a new scene (sim.twin.scene.sample_scene: block layout, colours, defects, bin jitter, lights, camera
jitter; optional PhysX re-settle), a target block with nothing on top, a trajectory (sim.twin.trajectory.
approach_episode), kinematic playback (every link posed from the calibrated FK each frame), cam2 (and cam1) rendered
with the cam2.json fisheye, camera effects in numpy, then the frames + joints + gripper + prompt saved as one hand-off
folder (episode_io.py). write_dataset.py turns the hand-off folders into the GR00T LeRobot dataset (PR #1's format)
with sim/twin/lerobot_writer.py, in an environment with pandas, pyarrow and ffmpeg (sim/.venv, or Isaac's venv after
setup_gpu_box.sh). Episode i always gets the same scene and trajectory for a given --seed (rng = (seed, i, attempt)),
finished episodes are skipped, so a crashed or stopped run resumes where it was.

GPU box (Isaac's venv, from the repo root):
    python sim/isaac/gen_episodes.py --n 500 --out ~/sim_out/stage1 --seed 1 --cam1 render
    # 4 processes on one GPU: same --out and --seed, --shard 0/4 .. 3/4
    sim/.venv/bin/python sim/isaac/write_dataset.py --frames ~/sim_out/stage1 --dataset data/lerobot/sim_stage1
CPU preview with the local renderer (no Isaac): --backend local.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from collections.abc import Callable
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from sim.isaac import episode_io as io  # noqa: E402
from sim.twin import model as M  # noqa: E402
from sim.twin import scene as S  # noqa: E402


def parse_size(text: str) -> tuple[int, int]:
    """'640x480' -> (640, 480)."""
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        w = h = 0
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(f"bad size {text!r}: want WxH, e.g. 640x480")
    return w, h


def parse_shard(text: str) -> tuple[int, int]:
    """'1/4' -> (1, 4): this process does the episode indices i with i % 4 == 1."""
    try:
        k, n = (int(v) for v in text.split("/"))
    except ValueError:
        k, n = 0, 0
    if not 0 <= k < n:
        raise argparse.ArgumentTypeError(f"bad shard {text!r}: want k/N with 0 <= k < N")
    return k, n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True, help="number of episode indices (from --start)")
    p.add_argument("--out", type=Path, required=True, help="hand-off folder (episodes/episode_NNNNNN/)")
    p.add_argument("--seed", type=int, default=0, help="base seed; episode i uses (seed, i, attempt)")
    p.add_argument("--start", type=int, default=0, help="first episode index")
    p.add_argument("--shard", type=parse_shard, default=(0, 1), help="k/N: only indices i with i %% N == k")
    p.add_argument("--size", type=parse_size, default=None,
                   help="render size WxH of both cameras (default cell.yaml episode.image_size, 640x480)")
    p.add_argument("--cam1", choices=("render", "blank"), default="render",
                   help="render cam1 (UNCALIBRATED rough pose, upside down like the raw frames) or leave it out "
                        "(the writer then stores a black front view)")
    p.add_argument("--settle-physics", action="store_true", help="re-settle the blocks with PhysX each episode")
    p.add_argument("--config", type=Path, default=None, help="cell.yaml (default sim/cell.yaml)")
    p.add_argument("--agnostic-prompt", action="store_true",
                   help="use the colour-agnostic prompt (cell.yaml episode.prompt.agnostic)")
    p.add_argument("--backend", choices=("isaac", "local"), default="isaac",
                   help="isaac: Isaac Sim RTX (GPU box); local: sim/render_local.py's CPU renderer (preview)")
    p.add_argument("--renderer", default="RaytracedLighting", help="Isaac renderer (RaytracedLighting is fastest)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--rt-subframes", type=int, default=4, help="RTX subframes per frame (first frame: 16)")
    p.add_argument("--light-scale", type=float, default=1.0, help="multiplies every light (smoke_test suggests one)")
    p.add_argument("--pad", type=int, default=None, help="fisheye render pad px per side (default: computed)")
    p.add_argument("--camera-effects", choices=("auto", "on", "off"), default="auto",
                   help="exposure / white balance / noise / torn rows in numpy (auto: on for isaac, off for local)")
    p.add_argument("--max-attempts", type=int, default=5, help="new scene + target tries when a trajectory fails")
    p.add_argument("--write-dataset", type=Path, default=None,
                   help="also convert to a LeRobot dataset here at the end (needs pandas, pyarrow, ffmpeg)")
    return p


def episode_indices(args: argparse.Namespace) -> list[int]:
    k, n = args.shard
    return [i for i in range(args.start, args.start + args.n) if i % n == k]


def load_cfg(args: argparse.Namespace) -> dict:
    cfg = M.load_config(args.config)
    if args.agnostic_prompt:
        cfg["episode"]["prompt"]["colour_conditioned"] = False
    return cfg


def camera_sizes(args: argparse.Namespace, cfg: dict) -> dict[str, tuple[int, int]]:
    """Render size per camera: --size, else cell.yaml episode.image_size."""
    sizes = cfg.get("episode", {}).get("image_size", {}) or {}
    out = {"cam2": args.size or tuple(sizes.get("cam2", (640, 480)))}
    if args.cam1 == "render" and cfg["cameras"].get("cam1", {}).get("enabled", True):
        out["cam1"] = args.size or tuple(sizes.get("cam1", (640, 480)))
    return out


def check_trajectory(ep: dict, robot: M.Ur12e, cfg: dict) -> str | None:
    """What's wrong with a trajectory dict (None if fine): shapes, limits, speeds, gripper range, frame rate."""
    joints = np.asarray(ep.get("joints"), float)
    grip = np.asarray(ep.get("gripper"), float).reshape(-1)
    t = np.asarray(ep.get("t"), float).reshape(-1)
    if joints.ndim != 2 or joints.shape[1] != 6 or len(joints) < 2:
        return f"joints {joints.shape}"
    if len(grip) != len(joints) or len(t) != len(joints):
        return f"lengths: joints {len(joints)}, gripper {len(grip)}, t {len(t)}"
    if not (np.all(np.isfinite(joints)) and np.all(np.isfinite(grip))):
        return "non-finite values"
    if np.any((grip < 0) | (grip > 1)):
        return "gripper outside 0..1"
    if not all(robot.within_limits(q) for q in joints):
        return "joints outside the limits"
    fps = float(cfg["episode"]["fps"])
    if not np.allclose(np.diff(t), 1.0 / fps, atol=1e-4):
        return f"t is not {fps:g} fps"
    vmax = float(cfg["episode"].get("max_joint_speed_rad_s", 0.5))
    speed = np.abs(np.diff(joints, axis=0)).max() * fps
    if speed > vmax * 1.02:
        return f"joint speed {speed:.3f} rad/s > {vmax}"
    if not isinstance(ep.get("prompt"), str) or not ep["prompt"]:
        return "no prompt"
    return None


def make_episode(cfg: dict, robot: M.Ur12e, index: int, seed: int, sim: Any, settle: bool, max_attempts: int,
                 trajectory_fn: Callable) -> tuple[S.SceneSpec, dict, int]:
    """Scene, trajectory dict and attempt number for episode index (deterministic in seed, index, attempt)."""
    errors = []
    for attempt in range(max_attempts):
        rng = np.random.default_rng([seed, index, attempt])
        scene = S.sample_scene(cfg, rng, seed=seed)
        if not scene.blocks:
            errors.append(f"attempt {attempt}: empty scene")
            continue
        if settle:
            sim.set_scene(scene)
            scene = sim.settle(scene)
        target = io.pick_target(scene, rng)
        try:
            ep = trajectory_fn(robot, scene, target.id, rng, cfg)
        except Exception as e:  # an unreachable target, an IK failure: try another scene
            errors.append(f"attempt {attempt}: {type(e).__name__}: {e}")
            continue
        if ep is None:
            errors.append(f"attempt {attempt}: no trajectory for block {target.id}")
            continue
        problem = check_trajectory(ep, robot, cfg)
        if problem:
            errors.append(f"attempt {attempt}: {problem}")
            continue
        return scene, ep, attempt
    raise RuntimeError(f"episode {index}: no usable trajectory in {max_attempts} attempts: {errors}")


def run(args: argparse.Namespace, cfg: dict, robot: M.Ur12e, sim: Any, trajectory_fn: Callable | None = None,
        log: Callable[[str], None] = print) -> dict:
    """The episode loop over this shard's indices; returns a summary (also written to OUT/logs/)."""
    if trajectory_fn is None:
        from sim.twin.trajectory import approach_episode as trajectory_fn
    effects = args.camera_effects == "on" or (args.camera_effects == "auto" and getattr(sim, "name", "") == "isaac")
    todo = [i for i in episode_indices(args) if not io.is_done(args.out, i)]
    skipped = len(episode_indices(args)) - len(todo)
    io.clean_stale(args.out, todo)
    log(f"{len(todo)} episodes to make, {skipped} already done; cameras {sim.cams}, backend {sim.name}")
    done, frames_total, render_s, failed = 0, 0, 0.0, []
    t_run = time.perf_counter()
    for index in todo:
        t0 = time.perf_counter()
        try:
            scene, ep, attempt = make_episode(cfg, robot, index, args.seed, sim, args.settle_physics,
                                              args.max_attempts, trajectory_fn)
        except RuntimeError as e:
            log(str(e))
            failed.append(index)
            continue
        sim.set_scene(scene)
        joints = np.asarray(ep["joints"], float)
        grip = np.asarray(ep["gripper"], float).reshape(-1)
        fx_rng = np.random.default_rng([args.seed, index, attempt, 7])
        frames: dict[str, list[np.ndarray]] = {c: [] for c in sim.cams}
        t1 = time.perf_counter()
        last = None
        for k in range(len(joints)):
            key = (joints[k].tobytes(), float(grip[k]))
            if key != last:   # still frames (start, pauses, hold) reuse the render; the camera effects stay per frame
                out, last = sim.render(joints[k], float(grip[k])), key
            for c in sim.cams:
                f = out[c]
                frames[c].append(io.camera_effects(f, scene.camera, fx_rng) if effects else f)
        dt = time.perf_counter() - t1
        target = scene.block(int(ep["target_id"])) if "target_id" in ep else None
        meta = {"seed": args.seed, "attempt": attempt, "backend": sim.name, "prompt": ep["prompt"],
                "target_id": ep.get("target_id"), "target_colour": getattr(target, "colour", None),
                "fps": float(cfg["episode"]["fps"]), "t": ep["t"], "joints": joints, "gripper": grip,
                "sizes": {c: list(frames[c][0].shape[1::-1]) for c in sim.cams}, "camera_effects": effects,
                "renderer": getattr(args, "renderer", None), "light_scale": args.light_scale,
                "settle_physics": bool(args.settle_physics), "trajectory_meta": ep.get("meta", {})}
        io.save_episode(args.out, index, frames, meta, scene)
        n = len(joints)
        done += 1
        frames_total += n
        render_s += dt
        log(f"episode {index}: {n} frames, render {n / max(dt, 1e-9):.1f} frames/s ({len(sim.cams)} cams), "
            f"total {time.perf_counter() - t0:.1f} s, target {meta['target_id']} {meta['target_colour']}, "
            f"\"{ep['prompt']}\"")
    summary = {"episodes_done": done, "skipped_existing": skipped, "failed": failed, "frames": frames_total,
               "render_s": round(render_s, 2), "wall_s": round(time.perf_counter() - t_run, 2),
               "render_fps": round(frames_total / render_s, 2) if render_s else None, "shard": list(args.shard),
               "seed": args.seed, "backend": sim.name, "cams": sim.cams}
    logs = Path(args.out) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    k, nsh = args.shard
    (logs / f"gen_{k}of{nsh}_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(summary, indent=1))
    log(f"done: {json.dumps(summary)}")
    return summary


class LocalBackend:
    """CPU preview through sim/render_local.py (its own exposure / noise / torn rows; no physics settle). Mostly to
    try this script's hand-off without a GPU: sim/gen_local.py is the local generator proper."""

    name = "local"

    def __init__(self, cfg: dict, robot: M.Ur12e, sizes: dict[str, tuple[int, int]]) -> None:
        from sim.render_local import LocalRenderer

        self.renderer, self.sizes, self.cams, self.scene = LocalRenderer(cfg), sizes, list(sizes), None
        self.rng = np.random.default_rng(0)

    def set_scene(self, scene: S.SceneSpec) -> None:
        import zlib

        self.scene = scene
        self.rng = np.random.default_rng(zlib.crc32(scene.to_json().encode()))

    def settle(self, scene: S.SceneSpec) -> S.SceneSpec:
        raise NotImplementedError("--settle-physics needs --backend isaac")

    def render(self, q: Any, gripper: float = 0.0) -> dict[str, np.ndarray]:
        return {c: self.renderer.render(self.scene, q, cam=c, size=self.sizes[c], gripper=gripper, rng=self.rng)
                for c in self.cams}

    def close(self) -> None:
        pass


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.write_dataset is not None and args.shard[1] > 1:
        raise SystemExit("--write-dataset with --shard: run write_dataset.py once all shards are done")
    app = None
    code = 1
    try:
        if args.backend == "isaac":
            from sim.isaac import runtime

            app = runtime.start_app(args.renderer, headless=True, gpu=args.gpu)
        cfg = load_cfg(args)
        robot = M.Ur12e(cfg)
        sizes = camera_sizes(args, cfg)
        if args.backend == "isaac":
            sim = runtime.IsaacBackend(cfg, robot, sizes, args.light_scale, args.rt_subframes, 16, args.pad)
        else:
            sim = LocalBackend(cfg, robot, sizes)
        summary = run(args, cfg, robot, sim)
        sim.close()
        if args.write_dataset is not None:
            from sim.isaac import write_dataset

            write_dataset.convert(args.out, args.write_dataset, cfg)
        code = 0 if not summary["failed"] else 2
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
