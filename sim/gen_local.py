"""Generate stage-1 sim episodes on this machine (CPU preview renderer) into a GR00T LeRobot dataset (PR #1's format).

    cd /home/yubow/forgis-hack
    sim/.venv/bin/python sim/gen_local.py --n 3 --out /tmp/sim_ds [--size 640x480] [--seed 0] [--overwrite]
        [--cam1 auto|render|grey|black|omit] [--sheet sim/validation/local_episodes.jpg] [--config sim/cell.yaml]

Per episode (seeded by (--seed, episode number), so a run is reproducible and --n can be extended later with the
same seed and --start): sample a scene (sim/twin/scene.py: bins at cell.yaml's poses with jitter, blocks settled in
the source bin, lights), pick a free block (nothing on top) at random, make its approach trajectory
(sim/twin/trajectory.py; another block if infeasible), render cam2 (and cam1) at every frame (sim/render_local.py),
write it with sim/twin/lerobot_writer.py's EpisodeWriter (appending to an existing sim dataset at --out). The scene
and trajectory details go to <out>/sim_meta/episode_NNNNNN.json (not read by GR00T).

cam1: auto = rendered from cell.yaml's rough UNCALIBRATED pose if cameras.cam1.enabled, else mid-grey frames;
render / grey force one; black / omit leave it to the writer (black frames, or no front video at all).
--size is the render size; the writer stores every frame at the dataset size (episode.image_size, 640x480).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.render_local import GREY, LocalRenderer  # noqa: E402
from sim.twin import model as M  # noqa: E402
from sim.twin import scene as S  # noqa: E402
from sim.twin import trajectory as TJ  # noqa: E402
from sim.twin.lerobot_writer import EpisodeWriter, check_dataset  # noqa: E402


def make_episode(cfg: dict, robot: M.Ur12e, rng: np.random.Generator, seed: list[int], tries: int = 5
                 ) -> tuple[S.SceneSpec, dict]:
    """A scene and a feasible approach to one of its free blocks (new scene if none works)."""
    for _ in range(tries):
        scene = S.sample_scene(cfg, rng, seed=int(seed[0]) * 100000 + int(seed[1]))
        free = scene.free_blocks()
        for k in rng.permutation(len(free)):
            try:
                return scene, TJ.approach_episode(robot, scene, free[int(k)].id, rng, cfg)
            except TJ.Infeasible:
                continue
    raise RuntimeError(f"seed {seed}: no feasible episode in {tries} scenes")


def render_episode(r: LocalRenderer, scene: S.SceneSpec, traj: dict, size: tuple[int, int], cam1: str,
                   rng: np.random.Generator) -> tuple[list[np.ndarray] | None, list[np.ndarray], dict]:
    """cam2 (and cam1) frames for every step of a trajectory, and render timings."""
    w, h = size
    f2, f1 = [], []
    t2 = t1 = 0.0
    for q, g in zip(traj["joints"], traj["gripper"]):
        t = time.perf_counter()
        f2.append(r.render(scene, q, "cam2", size, gripper=float(g), rng=rng))
        t2 += time.perf_counter() - t
        if cam1 == "render":
            t = time.perf_counter()
            f1.append(r.render(scene, q, "cam1", size, gripper=float(g), rng=rng))
            t1 += time.perf_counter() - t
        elif cam1 == "grey":
            f1.append(np.full((h, w, 3), GREY, np.uint8))
    n = len(f2)
    return (f1 if cam1 in ("render", "grey") else None), f2, {"cam2_s_per_frame": t2 / n, "cam1_s_per_frame": t1 / n}


def contact_sheet(rows: list[tuple[str, list[np.ndarray]]], path: str | Path, tile: tuple[int, int] = (320, 240)
                  ) -> None:
    """One row per episode: its label, then its frames as tiles (RGB in, JPEG out)."""
    tw, th = tile
    cols = max(len(f) for _, f in rows)
    sheet = np.full((len(rows) * (th + 24), cols * tw, 3), 255, np.uint8)
    for i, (label, frames) in enumerate(rows):
        y = i * (th + 24)
        cv2.putText(sheet, label, (6, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        for j, f in enumerate(frames):
            sheet[y + 24:y + 24 + th, j * tw:(j + 1) * tw] = cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1, help="episodes to make")
    ap.add_argument("--out", required=True, help="dataset folder (new, or a sim dataset to append to)")
    ap.add_argument("--size", default=None, help="render size WxH (default: episode.image_size.cam2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="first episode number (for the seeds)")
    ap.add_argument("--cam1", default="auto", choices=("auto", "render", "grey", "black", "omit"))
    ap.add_argument("--overwrite", action="store_true", help="start the sim dataset at --out again")
    ap.add_argument("--sheet", default=None, help="save a contact sheet of a few frames per episode here")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)

    cfg = M.load_config(a.config)
    if a.size:
        w, h = (int(v) for v in a.size.lower().split("x"))
    else:
        w, h = (cfg.get("episode") or {}).get("image_size", {}).get("cam2", (640, 480))
    size = (int(w), int(h))
    robot = M.Ur12e(cfg)
    r = LocalRenderer(cfg)
    cam1 = a.cam1
    if cam1 == "auto":
        cam1 = "render" if r.camera_enabled("cam1") else "grey"
    writer = EpisodeWriter(a.out, cfg, overwrite=a.overwrite, cam1_fill="omit" if cam1 == "omit" else "black")
    meta_dir = Path(a.out) / "sim_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, list[np.ndarray]]] = []
    timings = []
    t_all = time.perf_counter()
    for i in range(a.start, a.start + a.n):
        seed = [a.seed, i]
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        scene, traj = make_episode(cfg, robot, rng, seed)
        t_traj = time.perf_counter() - t0
        f1, f2, tr = render_episode(r, scene, traj, size, cam1, rng)
        t1 = time.perf_counter()
        index = writer.add_episode(f1, f2, traj["joints"], traj["gripper"], traj["prompt"],
                                   source=f"gen_local seed {a.seed} episode {i} block {traj['target_id']}")
        t_write = time.perf_counter() - t1
        n = len(f2)
        timing = {"episode_index": index, "frames": n, "trajectory_s": t_traj, **tr,
                  "write_s_per_frame": t_write / n, "total_s_per_frame": (time.perf_counter() - t0) / n}
        timings.append(timing)
        (meta_dir / f"episode_{index:06d}.json").write_text(json.dumps(
            {"seed": seed, "prompt": traj["prompt"], "trajectory": traj["meta"], "timing": timing,
             "scene": json.loads(scene.to_json())}, indent=1))
        picks = sorted({0, n // 3, 2 * n // 3, n - 1})
        tiles = [f2[k] for k in picks]
        if f1 is not None:
            tiles += [np.rot90(f1[k], 2) for k in (0, n - 1)]  # cam1 turned upright for viewing
        m = traj["meta"]
        rows.append((f"ep {index}: '{traj['prompt']}' block {traj['target_id']} ({m['model']}, {m['rest']}"
                     f"{', defective' if m['defective'] else ''}), {n} frames {m['duration_s']:.1f} s, {m['interp']}, hover TCP "
                     f"{m['hover_height_m'] * 100:.0f} cm / cam {m['camera_above_top_m'] * 100:.0f} cm above, "
                     f"target {m['target_px_from_centre']:.0f} px off centre; cam2 frames {picks}"
                     + ("; cam1 first/last (upright)" if f1 is not None else ""), tiles))
        print(f"episode {index}: {n} frames, {traj['prompt']!r}, cam2 {tr['cam2_s_per_frame'] * 1000:.0f} ms/frame,"
              f" cam1 {tr['cam1_s_per_frame'] * 1000:.0f} ms/frame, write {t_write:.1f} s", flush=True)
    counts = writer.finalize()
    problems = check_dataset(a.out)
    frames = sum(t["frames"] for t in timings)
    summary = {**counts, "problems": problems, "render_size": list(size), "cam1": cam1,
               "seconds": time.perf_counter() - t_all,
               "s_per_frame": (time.perf_counter() - t_all) / max(frames, 1),
               "cam2_s_per_frame": float(np.mean([t["cam2_s_per_frame"] for t in timings])),
               "cam1_s_per_frame": float(np.mean([t["cam1_s_per_frame"] for t in timings]))}
    if a.sheet:
        contact_sheet(rows, a.sheet)
        summary["sheet"] = a.sheet
    print(json.dumps(summary, indent=1))
    r.close()
    return summary


if __name__ == "__main__":
    main()
