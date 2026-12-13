"""Recorded cell episodes (MCAP, as downloaded from GCS) to a LeRobot v2 dataset that GR00T post-trains on.

    python scripts/mcap_to_lerobot.py ~/episodes/* --out data/lerobot/kitting
    python scripts/mcap_to_lerobot.py ~/episodes --out data/lerobot/kitting --no-split --flip cam1

Every camera is written at the live policy_image_size (--size, default 640x480; --size native keeps the recorded size),
resized as LiveCellPolicyRunner resizes. Cameras with a view in config/cameras.json (cam1) are then cropped to it and
scaled back to that size, after --flip, with the same pixels LiveCellPolicyRunner crops at inference
(forgis/camera_view.py). --no-crop keeps the full frame.

Needs: pip install mcap mcap-ros2-support numpy pandas pyarrow, and ffmpeg on the PATH. No ROS and no cell.

Each episode is read with example_scripts/read_episode.py: messages matched by header.stamp, one step per frame on a
timeline shared by cam1 and cam2, actions = the next step's joints and gripper. Where the bag holds them, the actions
are what was commanded instead (PLAN.md 7.2): /robot/servo_applied's targets while the servo drove the arm, and
/gripper/command as binary open/close carried forward. The first --skip-s seconds are dropped.

Unless --no-split, each episode is cut into "stage 1" and "stage 2" at the first stage-2 skill in its skill log
(<episode>/skills.jsonl or --skill-logs/<episode id>.skills.jsonl; one JSON line per skill: "skill", "stage",
"start", "end" in the cell clock's seconds, "prompt"), each part trained on its skill's canonical prompt. Without a
log, the cut is the inspection pause: the first time the arm holds still after moving and before the gripper closes;
the prompts come from record_start's task when it is JSON {"stage1", "stage2", ...} (a plain task is the stage-2
prompt), else --stage1-task and --stage2-task. An episode with neither is kept whole and reported.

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
TASKS = ROOT / "config" / "episode_tasks.json"  # corrected tasks of recorded episodes
sys.path.insert(0, str(ROOT / "example_scripts"))
sys.path.insert(0, str(ROOT))
from read_episode import read  # noqa: E402

from forgis.camera_view import View, crop_box, ffmpeg_filter, load_views  # noqa: E402

STAGE1_TASK = "approach and inspect the terminal block"
# LiveCellPolicyRunner's policy_image_size: every camera is written at it, so training sees what inference sees.
POLICY_SIZE = (640, 480)
CHUNK = 1000
# The 2F-140 on UR12e_2 (PLAN.md), used when episode.json doesn't give its open and closed widths.
OPEN_M, CLOSED_M = 0.1384, 0.0148
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
VIDEO_NAMES = {"cam2": "wrist", "cam1": "front"}  # modality.json keys GR00T sees: video.wrist, video.front
FAILED = {"fail", "failed", "failure", "discard", "discarded"}
SKIP_S = 1.0  # dropped from each episode's start (PLAN.md 7.2)
NOT_DEMO_SKILLS = {"spread_pick_drop"}  # scripted non-kitting moves the orchestrator records; not policy demos


def task_prompts(task: str | None) -> tuple[str | None, str | None]:
    """(stage-1, stage-2) prompts from record_start's task: JSON {"stage1": ..., "stage2": ..., ...} (PLAN.md 7.1), or
    a plain string, taken as the stage-2 prompt."""
    if not task:
        return None, None
    try:
        data = json.loads(task)
    except ValueError:
        return None, task
    if isinstance(data, dict):
        return data.get("stage1"), data.get("stage2")
    return None, task


def task_kind(task: str | None) -> str | None:
    """record_start's task JSON "kind" (e.g. "spread_pick_drop" for a non-kitting cycle), else None."""
    try:
        data = json.loads(task) if task else None
    except ValueError:
        return None
    return str(data["kind"]) if isinstance(data, dict) and data.get("kind") else None


def load_tasks(path: Path | str | None = None) -> dict[str, str]:
    """{episode id: task} replacing episode.json's task (as record_start's: a JSON object or plain string), from
    `path` or config/episode_tasks.json; {} when the default file doesn't exist. Keys starting with "_" are notes."""
    path = Path(path) if path else TASKS
    if not path.exists():
        if path == TASKS:
            return {}
        raise ValueError(f"{path}: no such file")
    try:
        data = json.loads(path.read_text())
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: give a JSON object {{episode id: task}}")
    tasks = {k: v for k, v in data.items() if not k.startswith("_")}
    bad = [k for k, v in tasks.items() if not (isinstance(v, str) and v.strip() or isinstance(v, dict) and v)]
    if bad:
        raise ValueError(f"{path}: {bad[0]}'s task must be a prompt or a task object like episode.json's")
    return {k: v if isinstance(v, str) else json.dumps(v) for k, v in tasks.items()}


def skill_log(folder: Path, info: dict, logs: Path | None) -> list[dict]:
    """The episode's skill log: <folder>/skills.jsonl, else <logs>/<episode id>.skills.jsonl. One JSON object per
    line: {"skill", "stage": 1|2, "start", "end" (s, the cell's clock: state()['stamp']), "prompt"}."""
    names = [n for n in (info.get("id"), info.get("episode_id"), info.get("episode"), folder.name) if isinstance(n, str)]
    for path in [folder / "skills.jsonl", *((logs / f"{n}.skills.jsonl") for n in names if logs)]:
        if path.is_file():
            return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return []


def command_closed(msg, middle: float) -> float | None:
    """A /gripper/command message as 1 (close) or 0 (open), or None if its fields aren't recognised."""
    for name in ("command", "action", "mode", "type"):
        value = getattr(msg, name, None)
        if isinstance(value, str):
            value = value.lower()
            if "close" in value or "grip" in value:
                return 1.0
            if "open" in value or "release" in value:
                return 0.0
    for name in ("width", "position", "target_width"):
        value = getattr(msg, name, None)
        if isinstance(value, (int, float)) and np.isfinite(value):
            return 1.0 if value < middle else 0.0
    return None


def servo_target(msg) -> np.ndarray | None:
    """A /robot/servo_applied message's joint targets (rad), or None if its fields aren't recognised."""
    for name in ("position", "positions", "target", "targets", "q"):
        value = getattr(msg, name, None)
        if value is not None and not isinstance(value, str):
            try:
                q = np.asarray(list(value), dtype=float)
            except (TypeError, ValueError):
                continue
            if q.ndim == 1 and q.size:
                return q
    return None


def read_commands(folder: Path, middle: float) -> dict:
    """What the arm and gripper were told, from the bag: "start" (the cell-clock time of read()'s first step),
    "gripper" [(t, 0|1)] from /gripper/command, "servo" [(t, joints)] from /robot/servo_applied. {} without a bag."""
    bag = folder / "bag" / "bag_0.mcap"
    if not bag.is_file():
        return {}
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    from read_episode import taken

    first: dict[str, float] = {}
    gripper, servo, unknown = [], [], set()
    with open(bag, "rb") as f:
        for _, channel, _, msg in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages():
            topic = channel.topic
            if topic == "/robot/state" or (topic.startswith("/cameras/") and topic.endswith("/image")):
                first[topic] = min(first.get(topic, np.inf), taken(msg))
            elif topic == "/gripper/command":
                value = command_closed(msg, middle)
                gripper.append((taken(msg), value)) if value is not None else unknown.add(topic)
            elif topic == "/robot/servo_applied":
                q = servo_target(msg)
                servo.append((taken(msg), q)) if q is not None else unknown.add(topic)
    for topic in unknown:
        print(f"{folder.name}: {topic} fields not recognised; using the measured next step instead")
    return {"start": max(first.values()) if first else None, "gripper": sorted(gripper, key=lambda c: c[0]),
            "servo": sorted(servo, key=lambda c: c[0])}


def held(commands: list[tuple[float, object]], times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each time, the index of the last command at or before it, and whether there was one."""
    stamps = np.array([t for t, _ in commands])
    index = np.searchsorted(stamps, times, side="right") - 1
    return np.maximum(index, 0), index >= 0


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


def encode(frames: list[bytes], path: Path, fps: float, flip: bool, crop: str | None = None) -> None:
    """JPEG frames to an h264 mp4 (yuv420p), turned 180 degrees when flip, then cropped by an ffmpeg crop filter."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", f"{fps:g}", "-c:v", "mjpeg",
           "-i", "-"]
    filters = (["hflip,vflip"] if flip else []) + ([crop] if crop else [])
    if filters:
        cmd += ["-vf", ",".join(filters)]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20", "-g", "15", str(path)]
    subprocess.run(cmd, input=b"".join(frames), check=True)


def image_shape(jpeg: bytes) -> list[int]:
    from PIL import Image

    w, h = Image.open(io.BytesIO(jpeg)).size
    return [h, w, 3]


def fit_filter(width: int, height: int, size: tuple[int, int]) -> str | None:
    """An ffmpeg filter taking width x height frames to `size` as LiveCellPolicyRunner does (orchestrator._as_recorded):
    a centre crop to its aspect ratio, then an area resize. None when the frames are that size already."""
    w, h = size
    if (width, height) == (w, h):
        return None
    if width * h > height * w:
        keep = round(height * w / h)
        crop = f"crop={keep}:{height}:{(width - keep) // 2}:0:exact=1,"
    elif width * h < height * w:
        keep = round(width * h / w)
        crop = f"crop={width}:{keep}:0:{(height - keep) // 2}:exact=1,"
    else:
        crop = ""
    return f"{crop}scale={w}:{h}:flags=area"


class Writer:
    """Collects episodes into one LeRobot v2.0 dataset folder."""

    def __init__(self, out: Path, fps: float | None, flip: set[str], views: dict[str, View] | None = None,
                 size: tuple[int, int] | None = POLICY_SIZE):
        self.out, self.fps, self.flip, self.views, self.size = out, fps, flip, views or {}, size
        for cam, view in self.views.items():
            if view.needs_flip and cam not in flip:
                raise ValueError(f"{cam}'s crop (config/cameras.json) is defined on the upright frame: "
                                 f"pass --flip {cam}, or --no-crop")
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
            src = image_shape(jpegs[0])
            w, h = self.size or (src[1], src[0])
            if self.cameras.setdefault(cam, [h, w, 3]) != [h, w, 3]:
                raise ValueError(f"{source} {cam}: {src[1]}x{src[0]} frames, the dataset's are "
                                 f"{self.cameras[cam][1]}x{self.cameras[cam][0]} (pass --size)")
            key = f"observation.images.{cam}"
            # as the live runner sees it: resized to the policy's size, then cropped and scaled back to it
            filters = [f for f in (fit_filter(src[1], src[0], (w, h)),
                                   ffmpeg_filter(self.views[cam], w, h) if cam in self.views else None) if f]
            encode(jpegs, self.out / f"videos/chunk-{chunk:03d}/{key}/episode_{index:06d}.mp4", fps, cam in self.flip,
                   ",".join(filters) or None)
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
        # Which crop this dataset was made with: the live policy must use the same (config/cameras.json).
        (meta / "camera_views.json").write_text(json.dumps({
            cam: {"crop": list(view.crop), "flipped": cam in self.flip,
                  "box_px": list(crop_box(view, self.cameras[cam][1], self.cameras[cam][0]))}
            for cam, view in self.views.items() if cam in self.cameras}, indent=2))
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
            keep_failed: bool = False, skip_s: float = SKIP_S, skill_logs: Path | None = None,
            protect: list[Path] = (), views: dict[str, View] | None = None,
            size: tuple[int, int] | None = POLICY_SIZE, tasks: dict[str, str] | None = None) -> dict:
    """Write the dataset; returns counts of what was written and skipped. `protect`: more folders --out mustn't hold.
    `tasks`: {episode id: task} used instead of episode.json's (load_tasks)."""
    if out.exists():
        out_abs = out.resolve()
        inside = [f for f in [*folders, *protect, *([skill_logs] if skill_logs else [])]
                  if f.resolve() == out_abs or out_abs in f.resolve().parents]
        if inside:
            raise ValueError(f"--out {out} holds the episodes or skill logs being converted ({inside[0]}); pick another folder")
        shutil.rmtree(out)
    writer = Writer(out, None, set(flip), views, size)
    report = {"episodes_in": len(folders), "written": 0, "split": 0, "by_skill_log": 0, "whole": 0,
              "gripper_commands": 0, "servo_actions": 0, "stage1_fallback": 0, "stage1_only": 0, "task_overrides": 0, "skipped": []}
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
        joints = steps["joints"].shape[1]
        next_joints = steps["action"][:, :joints].copy()
        gripper_info = info.get("gripper") or {}
        middle = 0.5 * ((gripper_info.get("open_width_m") or OPEN_M) + (gripper_info.get("closed_width_m") or CLOSED_M))
        told = read_commands(folder, middle)
        clock = told.get("start")
        if clock is not None:
            action_t = clock + steps["t"] + 1.0 / steps["fps"]  # an action is where things are at the next step
            if told["gripper"]:  # binary open/close as commanded, carried forward; measured before the first one
                index, known = held(told["gripper"], action_t)
                g_next = np.where(known, [told["gripper"][i][1] for i in index], g_next)
                report["gripper_commands"] += 1
            if told["servo"]:  # the servo's own targets while it drove the arm (within 0.1 s of a target)
                index, known = held(told["servo"], action_t)
                for k in np.flatnonzero(known):
                    t, q = told["servo"][index[k]]
                    if action_t[k] - t <= 0.1 and len(q) == joints:
                        next_joints[k] = q
                report["servo_actions"] += 1
        state = np.column_stack([steps["joints"], g])
        action = np.column_stack([next_joints, g_next])
        task_json = info.get("task")
        if tasks and folder.name in tasks:
            task_json = tasks[folder.name]
            report["task_overrides"] += 1
        stage1_prompt, stage2_prompt = task_prompts(task_json)
        try:
            log = skill_log(folder, info, skill_logs)
        except ValueError as e:
            if split:
                report["skipped"].append(f"{folder.name}: skill log: {e}")
                continue
            log = []  # only consulted for a stage-1-only check here; the task JSON still applies
        not_demo = task_kind(task_json) or next((x for x in [stage2_prompt, *(e.get("skill") for e in log)]
                                                 if x in NOT_DEMO_SKILLS), None)
        if not_demo:
            report["skipped"].append(f"{folder.name}: {not_demo} episode, not a demo")
            continue
        stage2 = [entry for entry in log if entry.get("stage") == 2 and "start" in entry]
        logged1 = [entry["prompt"] for entry in log if entry.get("stage") == 1 and entry.get("prompt")]
        # a stage-1-only demo (task JSON with "stage1" and no "stage2", no stage-2 skill): one segment, its own prompt
        only1 = (stage1_prompt or (logged1 and logged1[0])) if not (stage2_prompt or stage2_task or stage2) else None
        task = only1 or stage2_task or stage2_prompt or "pick the terminal block and place it"
        first_task = stage1_prompt or stage1_task
        begin = int(np.searchsorted(steps["t"], skip_s))  # the first second or so: cameras settling
        if not split:
            stage2 = []
        if only1:
            cuts = [(begin, len(state), only1)]
            report["stage1_only"] += 1
        elif stage2 and clock is not None:
            first2 = min(stage2, key=lambda entry: entry["start"])
            # stage 1 ends with the last row whose action (the next step) is still before stage 2 starts
            cut = int(np.searchsorted(clock + steps["t"] + 1.0 / steps["fps"], first2["start"]))
            stage1 = [entry for entry in log if entry.get("stage") == 1 and entry.get("prompt")]
            first_task = stage1[0]["prompt"] if stage1 else first_task
            stage1_prompt = stage1_prompt or (stage1 and first_task)
            cuts = [(begin, cut, first_task), (max(begin, cut), len(state), stage2_task or first2.get("prompt") or task)]
            report["by_skill_log"] += 1
        else:
            pause = inspection_pause(steps["joints"], g, steps["fps"], steps["action"][:, :joints]) if split else None
            if pause is None:
                cuts = [(begin, len(state), task)]
                report["whole"] += 1
                if split:
                    print(f"{folder.name}: no skill log or inspection pause found, kept whole")
            else:
                cuts = [(begin, pause[1], first_task), (max(begin, pause[1]), len(state), task)]
                report["split"] += 1
        if len(cuts) > 1 and not stage1_prompt:
            report["stage1_fallback"] += 1
            print(f"{folder.name}: WARNING no stage-1 prompt in its task JSON or skill log, "
                  f"using {first_task!r}")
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
    parser.add_argument("--skip-s", type=float, default=SKIP_S, help="seconds dropped from each episode's start")
    parser.add_argument("--skill-logs", help="folder of <episode id>.skills.jsonl (else <episode>/skills.jsonl)")
    parser.add_argument("--only", help="file listing the episode folder names to convert (one per line)")
    parser.add_argument("--exclude", help="file listing episode folder names to leave out (one per line)")
    parser.add_argument("--tasks", help="JSON {episode id: task} replacing episode.json's task "
                                        "(default config/episode_tasks.json)")
    parser.add_argument("--cameras-config", help="camera views to crop to (default config/cameras.json)")
    parser.add_argument("--no-crop", action="store_true", help="keep every camera's full frame")
    parser.add_argument("--size", default="%dx%d" % POLICY_SIZE,
                        help="WxH every camera is written at, the live policy_image_size (default %(default)s), "
                             "or 'native' for the recorded size")
    args = parser.parse_args(argv)
    folders = found = episode_folders(args.episodes)
    names = lambda path: {line.strip() for line in Path(path).read_text().splitlines() if line.strip()}  # noqa: E731
    if args.only:
        only = names(args.only)
        folders = [f for f in folders if f.name in only]
    if args.exclude:
        exclude = names(args.exclude)
        folders = [f for f in folders if f.name not in exclude]
    if not folders:
        print("no episode folders (with episode.json) found")
        return 1
    try:
        size = None if args.size == "native" else tuple(int(v) for v in args.size.lower().split("x"))
        if size is not None and (len(size) != 2 or min(size) < 2 or any(v % 2 for v in size)):
            raise ValueError(f"--size {args.size}: give an even WxH such as 640x480, or 'native'")
        views = {} if args.no_crop else load_views(args.cameras_config)
        for view in views.values():
            print(f"{view.camera}: cropped to {list(view.crop)} of the upright frame (config/cameras.json)")
        report = convert(folders, Path(args.out), not args.no_split, args.stage1_task, args.stage2_task,
                         set(args.flip), args.fps, args.keep_failed, args.skip_s,
                         Path(args.skill_logs) if args.skill_logs else None,
                         [*found, *([Path(args.tasks)] if args.tasks else [])], views, size,
                         tasks=load_tasks(args.tasks))
    except ValueError as e:
        print(e)
        return 1
    print(f"{report['episodes_in']} episodes in: {report['by_skill_log']} split by skill log, {report['split']} at "
          f"the inspection pause, {report['whole']} whole; gripper commands used in {report['gripper_commands']}, "
          f"servo targets in {report['servo_actions']}; "
          f"{report['stage1_only']} stage-1-only kept whole, "
          f"{report['stage1_fallback']} stage-1 segments on the fallback prompt; "
          f"{report['task_overrides']} tasks from --tasks; "
          f"{len(report['skipped'])} skipped; {report['written']} written to {args.out}")
    for line in report["skipped"]:
        print("  skipped", line)
    if not report["written"]:
        print("no episodes written (too short after --skip-s, failed or unreadable)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
