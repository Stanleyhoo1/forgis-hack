"""Recorded cell episodes (MCAP, as downloaded from GCS) to a LeRobot v2 dataset that GR00T post-trains on.

    python scripts/mcap_to_lerobot.py ~/episodes/* --out data/lerobot/kitting
    python scripts/mcap_to_lerobot.py ~/episodes --out data/lerobot/kitting --no-split --flip cam1

Needs: pip install mcap mcap-ros2-support numpy pandas pyarrow, and ffmpeg on the PATH. No ROS and no cell.

Each episode is read with example_scripts/read_episode.py (one step per camera frame, actions = the next step's
joints and gripper), then, unless --no-split, cut at the inspection pause (PLAN.md): the first time the arm holds
still after moving and before the gripper closes. The part up to the end of the pause becomes a "stage 1" episode
with --stage1-task; the rest a "stage 2" episode with the episode's own task (episode.json) or --stage2-task. An
episode with no pause is kept whole, with its own task, and reported.

Output (GR00T-flavoured LeRobot v2, laid out like Isaac-GR00T's demo_data/cube_to_bowl_5):
  meta/info.json, meta/episodes.jsonl, meta/tasks.jsonl, meta/modality.json (stats: GR00T's gr00t/data/stats.py)
  data/chunk-000/episode_000000.parquet   observation.state (6 joints rad + gripper 0 open..1 closed), action (same,
                                          the next step), timestamp, indices, task_index (the language annotation)
  videos/chunk-000/observation.images.<camera>/episode_000000.mp4   h264, the recording's size and rate
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "example_scripts"))
from read_episode import read  # noqa: E402

STAGE1_TASK = "approach and inspect the terminal block"
CHUNK = 1000
# The 2F-140 on UR12e_2 (PLAN.md), used when episode.json doesn't give its open and closed widths.
OPEN_M, CLOSED_M = 0.1384, 0.0148
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
VIDEO_NAMES = {"cam2": "wrist", "cam1": "front"}  # modality.json keys GR00T sees: video.wrist, video.front
FAILED = {"fail", "failed", "failure", "discard", "discarded"}


def episode_folders(paths: list[str]) -> list[Path]:
    """The episode folders (holding episode.json) given, or found one level inside the folders given."""
    found = []
    for p in map(Path, paths):
        if (p / "episode.json").is_file():
            found.append(p)
        elif p.is_dir():
            found += sorted(q for q in p.iterdir() if (q / "episode.json").is_file())
    return found


def gripper_closed(steps: dict) -> tuple[np.ndarray, np.ndarray]:
    """The gripper (0 open .. 1 closed) at each step and in each action; 0 throughout without a gripper."""
    n = len(steps["t"])
    if steps["gripper"] is not None:
        return np.nan_to_num(steps["gripper"], nan=0.0), np.nan_to_num(steps["action"][:, -1], nan=0.0)
    if steps["gripper_width"] is not None:
        g = np.clip((OPEN_M - steps["gripper_width"]) / (OPEN_M - CLOSED_M), 0.0, 1.0)
        g = np.nan_to_num(g, nan=0.0)
        return g, np.append(g[1:], g[-1])
    return np.zeros(n), np.zeros(n)


def inspection_pause(joints: np.ndarray, gripper: np.ndarray, fps: float, next_joints: np.ndarray | None = None,
                     still_rad_s: float = 0.02, min_s: float = 0.5,
                     moved_rad: float = 0.05) -> tuple[int, int] | None:
    """(first, end) steps of the inspection pause (end exclusive: where stage 2 starts), or None.

    next_joints[k] is step k's action target (default: joints[k + 1], last step held). A step is still when its action
    moves every joint slower than still_rad_s. The pause is the first run of at least min_s still steps, after the arm
    has been moved_rad away from its start and before the gripper first closes past half.
    """
    if len(joints) < 3:
        return None
    if next_joints is None:
        next_joints = np.vstack([joints[1:], joints[-1:]])
    step = np.max(np.abs(next_joints - joints), axis=1)  # (N,) fastest joint move of each step's action
    speed = step * fps
    travelled = np.maximum.accumulate(np.max(np.abs(joints - joints[0]), axis=1))  # furthest yet; jitter never adds up
    closes = np.flatnonzero(gripper > 0.5)
    stop = closes[0] if len(closes) else len(joints)
    need = max(2, int(round(min_s * fps)))
    run_start = None
    for k in range(len(speed)):
        still = speed[k] < still_rad_s and travelled[k] >= moved_rad and k < stop
        if still and run_start is None:
            run_start = k
        if (not still or k == len(speed) - 1) and run_start is not None:
            end = k + 1 if still else k
            if end - run_start >= need:
                return run_start, end
            run_start = None
    return None


SCALE = 4  # torn-row check runs on a 1/4-scale grey copy: a 12 px tear on a 2048x1536 still is 3 rows


def small_grey(jpeg: bytes) -> np.ndarray | None:
    """A 1/SCALE grey copy (JPEG draft decoding, so cheap), or None when the JPEG won't decode."""
    from PIL import Image

    try:
        image = Image.open(io.BytesIO(jpeg))
        size = (max(1, image.width // SCALE), max(1, image.height // SCALE))
        image.draft("L", size)
        return np.asarray(image.convert("L").resize(size), dtype=np.float32)
    except Exception:
        return None


def torn_rows(frames: list[bytes], level: float = 12.0, rows: int = 2) -> list[np.ndarray | None]:
    """Per frame: None if it won't decode, else a bool mask of torn rows (at 1/SCALE) from GigE packet loss.

    A row is torn when the frame differs there from both neighbouring frames by more than `level` grey levels and by
    over 3x as much as the neighbours differ from each other (real motion and scene edges change the neighbours too).
    Fewer than `rows` torn rows counts as none. The first and last frames are only checked for decoding.
    """
    grey = [small_grey(f) for f in frames]
    masks = [None if g is None else np.zeros(g.shape[0], dtype=bool) for g in grey]
    for i in range(1, len(frames) - 1):
        before, now, after = grey[i - 1], grey[i], grey[i + 1]
        if before is None or now is None or after is None or not (before.shape == now.shape == after.shape):
            continue
        own = np.minimum(np.abs(now - before).mean(axis=1), np.abs(now - after).mean(axis=1))
        shared = np.abs(after - before).mean(axis=1)
        torn = (own > level) & (own > 3 * shared + 2)
        if np.count_nonzero(torn) >= rows:
            masks[i] = torn
    return masks


def mend(frame: bytes, donor: bytes, torn: np.ndarray) -> bytes:
    """Copy the torn rows (plus a SCALE px margin) from the neighbouring frame `donor`."""
    from PIL import Image

    image = np.asarray(Image.open(io.BytesIO(frame)).convert("RGB")).copy()
    other = np.asarray(Image.open(io.BytesIO(donor)).convert("RGB"))
    if other.shape != image.shape:
        return donor
    for r in np.flatnonzero(torn):
        image[max(0, (r - 1) * SCALE):(r + 2) * SCALE] = other[max(0, (r - 1) * SCALE):(r + 2) * SCALE]
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def patch_corrupt(frames: list[bytes]) -> tuple[list[bytes], int, int]:
    """Swap undecodable JPEGs for the nearest decodable frame and mend torn bands from a neighbour, so the video
    keeps one clean frame per row. Returns (frames, corrupt, torn), counted over distinct images.

    Repeats of one image (a camera slower than the dataset fps) are checked once, against the distinct images around
    them, since a copy compared with itself never looks torn.
    """
    starts = [i for i in range(len(frames)) if i == 0 or frames[i] != frames[i - 1]]
    mended, bad, torn = mend_distinct([frames[i] for i in starts])
    owner = np.searchsorted(starts, np.arange(len(frames)), side="right") - 1
    rows = [mended[k] for k in owner]
    good = [i for i, frame in enumerate(rows) if frame is not None]
    if not good:
        raise ValueError("no decodable frames")
    out, k = [], 0
    for i in range(len(rows)):  # per row, so each repeat of a bad image takes the image nearest its own time
        while k + 1 < len(good) and abs(good[k + 1] - i) <= abs(good[k] - i):
            k += 1
        out.append(rows[good[k]])
    return out, bad, torn


def mend_distinct(frames: list[bytes]) -> tuple[list[bytes | None], int, int]:
    """Distinct images with torn bands mended from a neighbour and undecodable ones as None; (frames, corrupt, torn)."""
    masks = torn_rows(frames)
    out: list[bytes | None] = [None if mask is None else frame for frame, mask in zip(frames, masks)]
    torn = 0
    for i, mask in enumerate(masks):
        if mask is not None and mask.any():
            copied = mask | np.r_[mask[1:], False] | np.r_[False, mask[:-1]]  # mend's one-row margin
            donor = min((j for j in (i - 1, i + 1) if masks[j] is not None and not (masks[j] & copied).any()),
                        default=None)
            if donor is not None:
                out[i] = mend(frames[i], frames[donor], mask)
            torn += 1
    return out, out.count(None), torn


def encode(frames: list[bytes], path: Path, fps: float, flip: bool) -> None:
    """JPEG frames to an h264 mp4 (yuv420p), turned 180 degrees when flip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", f"{fps:g}", "-c:v", "mjpeg",
           "-i", "-"]
    if flip:
        cmd += ["-vf", "hflip,vflip"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20", "-g", "15", str(path)]
    subprocess.run(cmd, input=b"".join(frames), check=True)


def image_shape(jpeg: bytes) -> list[int]:
    from PIL import Image

    w, h = Image.open(io.BytesIO(jpeg)).size
    return [h, w, 3]


class Writer:
    """Collects episodes into one LeRobot v2.0 dataset folder."""

    def __init__(self, out: Path, fps: float | None, flip: set[str]):
        self.out, self.fps, self.flip = out, fps, flip
        self.tasks: dict[str, int] = {}
        self.episodes: list[dict] = []
        self.frames = 0
        self.cameras: dict[str, list[int]] = {}

    def task(self, text: str) -> int:
        return self.tasks.setdefault(text, len(self.tasks))

    def add(self, state: np.ndarray, action: np.ndarray, frames: dict[str, list[bytes]], fps: float, text: str,
            source: str) -> None:
        if self.fps is None:
            self.fps = fps
        if abs(fps - self.fps) > 1e-6:
            raise ValueError(f"{source}: {fps:g} fps, the dataset is {self.fps:g}")
        if self.cameras and set(frames) != set(self.cameras):
            raise ValueError(f"{source}: cameras {sorted(frames)}, the dataset has {sorted(self.cameras)}")
        index, n, task_index = len(self.episodes), len(state), self.task(text)
        chunk = index // CHUNK
        for cam, jpegs in frames.items():
            jpegs, bad, torn = patch_corrupt(jpegs)
            if bad or torn:
                print(f"{source} {cam}: {bad} corrupt frame(s) replaced, {torn} torn of {len(jpegs)} mended from neighbours")
            self.cameras.setdefault(cam, image_shape(jpegs[0]))
            key = f"observation.images.{cam}"
            encode(jpegs, self.out / f"videos/chunk-{chunk:03d}/{key}/episode_{index:06d}.mp4", fps, cam in self.flip)
        table = pd.DataFrame({
            "observation.state": list(state.astype(np.float32)),
            "action": list(action.astype(np.float32)),
            "timestamp": (np.arange(n) / fps).astype(np.float32),
            "frame_index": np.arange(n, dtype=np.int64),
            "episode_index": np.full(n, index, dtype=np.int64),
            "index": np.arange(self.frames, self.frames + n, dtype=np.int64),
            "task_index": np.full(n, task_index, dtype=np.int64),
            "next.reward": np.zeros(n, dtype=np.float32),
            "next.done": np.arange(n) == n - 1,
        })
        path = self.out / f"data/chunk-{chunk:03d}/episode_{index:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path)
        self.episodes.append({"episode_index": index, "tasks": [text], "length": n, "source": source})
        self.frames += n

    def finish(self) -> None:
        meta = self.out / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        names = JOINTS + ["gripper"]
        features = {
            f"observation.images.{cam}": {
                "dtype": "video", "shape": shape, "names": ["height", "width", "channels"],
                "info": {"video.height": shape[0], "video.width": shape[1], "video.codec": "h264",
                         "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "video.fps": self.fps,
                         "video.channels": 3, "has_audio": False},
            }
            for cam, shape in sorted(self.cameras.items())
        }
        features |= {
            "observation.state": {"dtype": "float32", "shape": [len(names)], "names": names},
            "action": {"dtype": "float32", "shape": [len(names)], "names": names},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "next.reward": {"dtype": "float32", "shape": [1], "names": None},
            "next.done": {"dtype": "bool", "shape": [1], "names": None},
        }
        count = len(self.episodes)
        info = {
            "codebase_version": "v2.1", "robot_type": "ur12e", "total_episodes": count, "total_frames": self.frames,
            "total_tasks": len(self.tasks), "total_videos": count * len(self.cameras),
            "total_chunks": (count - 1) // CHUNK + 1 if count else 0, "chunks_size": CHUNK, "fps": self.fps,
            "splits": {"train": f"0:{count}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features,
        }
        (meta / "info.json").write_text(json.dumps(info, indent=2))
        (meta / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in self.episodes))
        (meta / "tasks.jsonl").write_text(
            "".join(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in self.tasks.items()))
        parts = {"single_arm": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 7}}
        modality = {
            "state": parts,
            "action": parts,
            "video": {VIDEO_NAMES.get(cam, cam): {"original_key": f"observation.images.{cam}"}
                      for cam in sorted(self.cameras)},
            "annotation": {"human.task_description": {"original_key": "task_index"}},
        }
        (meta / "modality.json").write_text(json.dumps(modality, indent=2))


def convert(folders: list[Path], out: Path, split: bool = True, stage1_task: str = STAGE1_TASK,
            stage2_task: str | None = None, flip: set[str] = frozenset(), fps: float | None = None,
            keep_failed: bool = False) -> dict:
    """Write the dataset; returns counts of what was written and skipped."""
    if out.exists():
        out_abs = out.resolve()
        inside = [f for f in folders if f.resolve() == out_abs or out_abs in f.resolve().parents]
        if inside:
            raise ValueError(f"--out {out} holds the episodes being converted ({inside[0]}); pick another folder")
        shutil.rmtree(out)
    writer = Writer(out, None, set(flip))
    report = {"episodes_in": len(folders), "written": 0, "split": 0, "whole": 0, "skipped": []}
    for folder in folders:
        try:
            steps = read(folder, fps)
        except (OSError, ValueError) as e:
            report["skipped"].append(f"{folder.name}: {e}")
            continue
        info = steps["info"]
        outcome = str(info.get("outcome") or "").lower()
        if outcome in FAILED and not keep_failed:
            report["skipped"].append(f"{folder.name}: outcome {outcome}")
            continue
        g, g_next = gripper_closed(steps)
        state = np.column_stack([steps["joints"], g])
        action = np.column_stack([steps["action"][:, : steps["joints"].shape[1]], g_next])
        task = stage2_task or info.get("task") or "pick the terminal block and place it"
        pause = inspection_pause(steps["joints"], g, steps["fps"], steps["action"][:, : steps["joints"].shape[1]]) if split else None
        if pause is None:
            cuts = [(0, len(state), task)]
            report["whole"] += 1
            if split:
                print(f"{folder.name}: no inspection pause found, kept whole")
        else:
            cuts = [(0, pause[1], stage1_task), (pause[1], len(state), task)]
            report["split"] += 1
        for a, b, text in cuts:
            if b - a < 2:
                continue
            writer.add(state[a:b], action[a:b], {c: f[a:b] for c, f in steps["frames"].items()}, steps["fps"],
                       text, f"{folder.name}[{a}:{b}]")
            report["written"] += 1
    writer.finish()
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("episodes", nargs="+", help="episode folders, or folders holding them")
    parser.add_argument("--out", required=True, help="the dataset folder (replaced if it exists)")
    parser.add_argument("--no-split", action="store_true", help="keep each episode whole")
    parser.add_argument("--stage1-task", default=STAGE1_TASK)
    parser.add_argument("--stage2-task", help="instead of each episode's own task")
    parser.add_argument("--flip", nargs="*", default=[], metavar="CAMERA", help="turn these cameras 180 degrees")
    parser.add_argument("--fps", type=float, help="steps a second (the cameras' rate unless given)")
    parser.add_argument("--keep-failed", action="store_true", help="also convert episodes recorded as failed")
    args = parser.parse_args(argv)
    folders = episode_folders(args.episodes)
    if not folders:
        print("no episode folders (with episode.json) found")
        return 1
    try:
        report = convert(folders, Path(args.out), not args.no_split, args.stage1_task, args.stage2_task,
                         set(args.flip), args.fps, args.keep_failed)
    except ValueError as e:
        print(e)
        return 1
    print(f"{report['episodes_in']} episodes in: {report['split']} split, {report['whole']} whole, "
          f"{len(report['skipped'])} skipped; {report['written']} written to {args.out}")
    for line in report["skipped"]:
        print("  skipped", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
