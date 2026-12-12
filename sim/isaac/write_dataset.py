"""Hand-off episodes (gen_episodes.py's output) -> the GR00T LeRobot dataset, through sim/twin/lerobot_writer.py
(PR #1's format: same keys, dtypes, 640x480 h264 videos at 15 fps, meta and stats). Runs anywhere with pandas,
pyarrow, opencv, pillow and the ffmpeg / ffprobe programs: sim/.venv, or Isaac's venv after setup_gpu_box.sh.

    sim/.venv/bin/python sim/isaac/write_dataset.py --frames ~/sim_out/stage1 --dataset data/lerobot/sim_stage1

Appends to an existing sim dataset and skips episodes already in it (by their source tag), so it can run again
while generation goes on; finished episodes are added in index order. Then it writes the stats and checks the
dataset (lerobot_writer.check_dataset).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from forgis.camera_view import View, load_views  # noqa: E402
from sim.isaac import episode_io as io  # noqa: E402
from sim.twin import model as M  # noqa: E402


def source_tag(meta: dict) -> str:
    """What episodes.jsonl records as the episode's source (the writer prefixes "sim:")."""
    return f"{meta.get('backend', 'isaac')}/seed{meta.get('seed')}/episode_{int(meta['index']):06d}"


def convert(frames_root: str | Path, dataset_root: str | Path, cfg: dict | None = None, overwrite: bool = False,
            cam1_fill: str = "black", limit: int | None = None, views: dict[str, View] | None = None,
            log: Callable[[str], None] = print) -> dict:
    """Add every complete hand-off episode not yet in the dataset; finalize; returns the writer's counts plus
    "added" and "problems" (check_dataset)."""
    from sim.twin.lerobot_writer import EpisodeWriter, check_dataset

    cfg = cfg if cfg is not None else M.load_config()
    # the action's gripper = the next step's state, as the real stage-1 recordings (no /gripper/command) have it
    writer = EpisodeWriter(dataset_root, cfg, overwrite=overwrite, cam1_fill=cam1_fill, views=views,
                           gripper_action="measured")
    have = {e.get("source") for e in writer.episodes}
    added = 0
    for index in io.done_indices(frames_root):
        if limit is not None and added >= limit:
            break
        path = io.episode_dir(frames_root, index)
        frames, meta = io.load_episode(path)
        tag = source_tag(meta)
        if f"sim:{tag}" in have:
            continue
        writer.add_episode(frames.get("cam1"), frames["cam2"], meta["joints"], meta["gripper"], meta["prompt"],
                           source=tag)
        added += 1
        log(f"added {path.name} ({meta['frames']} frames, \"{meta['prompt']}\")")
    counts = writer.finalize()
    problems = check_dataset(dataset_root) if counts["episodes"] else []
    for p in problems:
        log(f"PROBLEM: {p}")
    log(f"{added} added; dataset {counts}")
    return {**counts, "added": added, "problems": problems}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", type=Path, required=True, help="gen_episodes.py --out folder")
    p.add_argument("--dataset", type=Path, required=True, help="LeRobot dataset folder (new or an earlier sim one)")
    p.add_argument("--config", type=Path, default=None, help="cell.yaml (default sim/cell.yaml)")
    p.add_argument("--overwrite", action="store_true", help="start the sim dataset again")
    p.add_argument("--cam1-fill", choices=("black", "omit"), default="black",
                   help="episodes without cam1 frames: black front view, or no front video (wrist-only config)")
    p.add_argument("--limit", type=int, default=None, help="add at most this many episodes")
    p.add_argument("--cameras-config", type=Path, default=None,
                   help="camera views to crop to (default config/cameras.json)")
    p.add_argument("--no-crop", action="store_true", help="keep every camera's full frame")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    views = {} if args.no_crop else load_views(args.cameras_config)
    out = convert(args.frames, args.dataset, M.load_config(args.config), args.overwrite, args.cam1_fill, args.limit,
                  views=views)
    return 1 if out["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
