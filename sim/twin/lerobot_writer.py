"""Sim episodes to a GR00T N1.7 LeRobot v2 dataset laid out exactly like PR #1's real one (scripts/mcap_to_lerobot.py).

    from sim.twin.lerobot_writer import EpisodeWriter
    writer = EpisodeWriter("data/lerobot/sim", cfg)   # starts a sim dataset there, or appends to the one there
    writer.add_episode(frames_cam1, frames_cam2, joints, gripper, prompt)
    writer.finalize()                                 # meta/*.json(l), stats.json, relative_stats.json

Co-train by giving GR00T both folders: PR #1's scripts/pipeline.sh adds $SIM_DATASET (step 5) and runs
gr00t/data/stats.py on it; by hand, launch_finetune.py --dataset-path "$REAL:$SIM". Keep the sim dataset in its own
folder (to ablate, leave it out); this writer never writes into one whose meta/info.json lacks "source": "sim".

Same output as PR #1. Its code is vendored here (PR #1 isn't merged): CHUNK, JOINTS, VIDEO_NAMES, the torn and
corrupt frame mending (patch_corrupt() and helpers), encode(), image_shape() and the bodies of Writer.add() /
Writer.finish(), verbatim from origin/pr/1:scripts/mcap_to_lerobot.py as of 438ffec. Keep them in step:
sim/tests/test_lerobot_writer.py runs PR #1's converter (the repo's once merged, else origin/pr/1's) beside this
writer on the same episodes and diffs the two datasets, so a format change in PR #1 fails it.
  meta/info.json, episodes.jsonl, tasks.jsonl, modality.json
  data/chunk-000/episode_000000.parquet  observation.state (6 joints rad + gripper 0 open .. 1 closed), action (the
                                         next step's joints, the last one held; the gripper as commanded, 0 or 1:
                                         PLAN.md 7.2), timestamp (s, float32), frame_index, episode_index, index,
                                         task_index (int64), next.reward (0), next.done
  videos/chunk-000/observation.images.<cam>/episode_000000.mp4  h264, yuv420p, crf 20, GOP 15, 640 x 480, 15 fps
Additions (GR00T's loader reads these files' keys by name and ignores others):
  info.json "source": "sim" and "sim": {how the frames were made}; each episodes.jsonl line's "source" is "sim:...".
  meta/stats.json and relative_stats.json as Isaac-GR00T's gr00t/data/stats.py writes them (train_groot.sh's step 2):
  stats.json with its fingerprints, so stats.py keeps it; relative_stats.json without, so stats.py recomputes it.

Frames: RGB uint8 (H, W, 3), as the camera sees them, at any size. Each is made what the real recording holds: the
centred 4:3 part resized (INTER_AREA) to episode.image_size (640 x 480, the cell's dataset mode), a JPEG at quality 90
(the cell's camera node does both), then PR #1's patch_corrupt() (torn GigE bands, if the renderer adds them, are
mended from a neighbouring frame as in the real data) and encode(). Cameras with cameras.<cam>.image_rotated_180
(cam1: mounted upside down, so render it upside down too) are turned upright, as train_groot.sh's "--flip cam1" does.
Without cam1 frames the front video is black (GR00T's ur12e_config needs both views), or left out (cam1_fill="omit").

Gripper: given 0 open .. 1 closed between gripper.open_width_m and closed_width_m of sim/cell.yaml (0.1384 / 0.0148 m:
the 2F-140's real open and empty-closed widths). Stored on the scale of the real episodes, the widths in their
episode.json (organisers' gripper.yaml for the 2F-140: 0.140 / 0.0 m), which read_episode.py and so PR #1 use:
the open state is stored as 0.011, the empty-closed one as 0.894, as in the real data. Override with
gripper.dataset_open_width_m / dataset_closed_width_m in cell.yaml if a real episode.json says otherwise. The action's
gripper is the command, 0 open or 1 closed (gripper_action="commanded", as PR #1 does from /gripper/command), or the
next step's state (gripper_action="measured", PR #1's fallback for recordings without commands).
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import warnings
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import pandas as pd

from forgis.camera_view import View, crop_box, ffmpeg_filter, load_views

# ---- vendored from PR #1: origin/pr/1:scripts/mcap_to_lerobot.py as of 438ffec, unchanged ----
CHUNK = 1000
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
VIDEO_NAMES = {"cam2": "wrist", "cam1": "front"}  # modality.json keys GR00T sees: video.wrist, video.front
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
# ---- end of PR #1's code ----

PR1_REF = "origin/pr/1 438ffec"
FPS = 15.0                   # the cell's dataset rate (cells/UR12e_2/cell.yaml cameras.*.dataset.fps)
DATASET_SIZE = (640, 480)    # (w, h) of a recorded frame: UR12e_2's dataset mode sets no size, so the default 640 x 480
JPEG_QUALITY = 90            # the cell's camera node, dataset mode
GRIPPER_WIDTHS_M = (0.1384, 0.0148)          # open, closed: sim/cell.yaml gripper defaults
DATASET_GRIPPER_WIDTHS_M = (0.140, 0.0)      # open, closed: the real episode.json's (2F-140 in gripper.yaml)
ACTION_HORIZON = 16          # config/groot/ur12e_config.py: action delta_indices 0..15
RELATIVE_ACTION_KEYS = ("single_arm",)       # its RELATIVE actions (the gripper's is ABSOLUTE)
STATS_FINGERPRINTS_KEY = "__fingerprints__"  # gr00t/data/stats.py
SIM_TAG = "sim"


def dataset_frame(rgb: np.ndarray, size: tuple[int, int] = DATASET_SIZE) -> np.ndarray:
    """An RGB frame cut to size's aspect ratio (centred, as large as fits) and resized with INTER_AREA to size (w, h)."""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"a frame must be uint8 (H, W, 3), got {rgb.dtype} {rgb.shape}")
    h, w = rgb.shape[:2]
    out_w, out_h = size
    if w * out_h > h * out_w:  # too wide: cut the sides
        keep = round(h * out_w / out_h)
        rgb = rgb[:, (w - keep) // 2:(w - keep) // 2 + keep]
    elif w * out_h < h * out_w:  # too tall: cut top and bottom
        keep = round(w * out_h / out_w)
        rgb = rgb[(h - keep) // 2:(h - keep) // 2 + keep]
    if rgb.shape[:2] != (out_h, out_w):
        rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return rgb


def to_jpeg(rgb: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    """An RGB frame as a JPEG, encoded as the cell does it (OpenCV, from BGR)."""
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("a frame couldn't be made a JPEG")
    return buf.tobytes()


def gripper_to_dataset(g: Any, widths_m: tuple[float, float] = GRIPPER_WIDTHS_M,
                       dataset_widths_m: tuple[float, float] = DATASET_GRIPPER_WIDTHS_M) -> np.ndarray:
    """Gripper values 0 open .. 1 closed between widths_m (open, closed) to the same on dataset_widths_m's scale."""
    (open_m, closed_m), (ds_open, ds_closed) = widths_m, dataset_widths_m
    width = open_m - np.asarray(g, float) * (open_m - closed_m)
    return np.clip((ds_open - width) / (ds_open - ds_closed), 0.0, 1.0)


def stats_fingerprint(feature: str, meta: dict) -> str:
    """gr00t/data/stats.py's fingerprint of a feature's schema in info.json (it reuses a stats entry that matches)."""
    payload = {"feature": feature, "dtype": meta.get("dtype"), "shape": meta.get("shape")}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _summary(x: np.ndarray, order: Sequence[str]) -> dict[str, list]:
    values = {"mean": np.mean(x, axis=0), "std": np.std(x, axis=0), "min": np.min(x, axis=0),
              "max": np.max(x, axis=0), "q01": np.quantile(x, 0.01, axis=0), "q99": np.quantile(x, 0.99, axis=0)}
    return {k: values[k].tolist() for k in order}


def write_stats(root: str | Path) -> dict:
    """meta/stats.json and meta/relative_stats.json as gr00t/data/stats.py computes them; returns stats.json's dict.

    stats.json: mean, std, min, max, q01, q99 of every float feature over all frames, with its fingerprints.
    relative_stats.json: of each RELATIVE action key, the 16-step action chunks minus the state at their start
    (shape (16, n) per statistic), over every start with a full chunk ahead; no fingerprints, so stats.py redoes it.
    """
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    features = info["features"]
    lowdim = [f for f in features if "float" in features[f]["dtype"]]
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line]
    paths = [root / info["data_path"].format(episode_chunk=e["episode_index"] // info["chunks_size"],
                                             episode_index=e["episode_index"]) for e in episodes]
    tables = [pd.read_parquet(p) for p in paths]
    stats: dict[str, Any] = {}
    if tables:
        frames = pd.concat(tables, axis=0)
        for f in lowdim:
            x = np.vstack([np.asarray(v, dtype=np.float32) for v in frames[f]])
            stats[f] = _summary(x, ("mean", "std", "min", "max", "q01", "q99"))
        stats[STATS_FINGERPRINTS_KEY] = {f: stats_fingerprint(f, features[f]) for f in lowdim}
    (root / "meta/stats.json").write_text(json.dumps(stats, indent=4))

    modality = json.loads((root / "meta/modality.json").read_text())
    relative: dict[str, Any] = {}
    for key in RELATIVE_ACTION_KEYS:
        s_part, a_part = modality["state"][key], modality["action"][key]
        chunks = []
        for table in tables:
            state = np.stack(table["observation.state"].to_numpy())[:, s_part["start"]:s_part["end"]]
            action = np.stack(table["action"].to_numpy())[:, a_part["start"]:a_part["end"]]
            for i in range(len(table) - (ACTION_HORIZON - 1)):
                chunks.append((action[i:i + ACTION_HORIZON] - state[i]).astype(np.float32))
        if chunks:
            relative[key] = _summary(np.stack(chunks), ("max", "min", "q01", "q99", "mean", "std"))
    path = root / "meta/relative_stats.json"
    if relative:
        path.write_text(json.dumps(relative, indent=4))
    else:
        path.unlink(missing_ok=True)
    return stats


def _settings(cfg: dict | None) -> dict:
    """What the writer takes from sim/cell.yaml, with PR #1's / the real cell's values as defaults."""
    if cfg is None:
        from sim.twin.model import load_config
        cfg = load_config()
    grip, ep, cams = cfg.get("gripper") or {}, cfg.get("episode") or {}, cfg.get("cameras") or {}
    sizes = ep.get("image_size") or {}
    return {
        "fps": float(ep.get("fps", FPS)),
        "size": {cam: tuple(int(v) for v in (sizes.get(cam) if isinstance(sizes, dict) else sizes) or DATASET_SIZE)
                 for cam in VIDEO_NAMES},
        "flip": sorted(cam for cam in VIDEO_NAMES if (cams.get(cam) or {}).get("image_rotated_180", cam == "cam1")),
        "widths": (float(grip.get("open_width_m", GRIPPER_WIDTHS_M[0])),
                   float(grip.get("closed_width_m", GRIPPER_WIDTHS_M[1]))),
        "dataset_widths": (float(grip.get("dataset_open_width_m", DATASET_GRIPPER_WIDTHS_M[0])),
                           float(grip.get("dataset_closed_width_m", DATASET_GRIPPER_WIDTHS_M[1]))),
    }


class EpisodeWriter:
    """Writes sim episodes into one LeRobot v2 dataset folder, PR #1's layout, tagged "source": "sim".

    An existing sim dataset at root is appended to (overwrite=True starts it again); anything else there is refused.
    The meta files are rewritten after every episode, so a crash leaves a loadable dataset (stats.json is removed
    while appending and written by finalize()). One writer per folder at a time.
    """

    def __init__(self, root: str | Path, cfg: dict | None = None, *, overwrite: bool = False,
                 cam1_fill: str = "black", flip: Sequence[str] | None = None,
                 views: dict[str, View] | None = None,
                 gripper_action: str = "commanded", jpeg_quality: int = JPEG_QUALITY) -> None:
        """cfg: sim/cell.yaml as a dict (None: load it). flip: cameras to turn 180 degrees (default: those with
        cameras.<cam>.image_rotated_180, i.e. cam1, as pipeline.sh / train_groot.sh's --flip cam1).
        views: camera crops (None: load config/cameras.json; {}: no cropping)."""
        if cam1_fill not in ("black", "omit"):
            raise ValueError(f"cam1_fill {cam1_fill!r}: 'black' or 'omit'")
        if gripper_action not in ("commanded", "measured"):
            raise ValueError(f"gripper_action {gripper_action!r}: 'commanded' or 'measured'")
        self.gripper_action = gripper_action
        s = _settings(cfg)
        self.out = Path(root)
        self.fps: float = s["fps"]
        self.sizes: dict[str, tuple[int, int]] = s["size"]
        self.flip: set[str] = set(s["flip"] if flip is None else flip)
        self.views: dict[str, View] = load_views() if views is None else dict(views)
        for cam, view in self.views.items():
            if view.needs_flip and cam not in self.flip:
                raise ValueError(f"{cam}'s crop (config/cameras.json) is defined on the upright frame: "
                                 f"include {cam} in flip, or pass views={{}}")
        for cam, size in self.sizes.items():
            if size != DATASET_SIZE:
                warnings.warn(f"{cam} stored at {size[0]} x {size[1]}: the real episodes are "
                              f"{DATASET_SIZE[0]} x {DATASET_SIZE[1]}, so the datasets won't match")
        self.widths, self.dataset_widths = s["widths"], s["dataset_widths"]
        self.cam1_fill, self.jpeg_quality = cam1_fill, jpeg_quality
        self.tasks: dict[str, int] = {}
        self.episodes: list[dict] = []
        self.frames = 0
        self.cameras: dict[str, list[int]] = {}
        self.cam1_placeholders = 0
        self._stats_dropped = False
        if self.out.exists() and any(self.out.iterdir()):
            info_path = self.out / "meta/info.json"
            info = json.loads(info_path.read_text()) if info_path.is_file() else {}
            if info.get("source") != SIM_TAG:
                raise ValueError(f"{self.out} holds something other than a sim dataset (meta/info.json without "
                                 f'"source": "{SIM_TAG}"): pick an empty or new folder')
            if overwrite:
                shutil.rmtree(self.out)
            else:
                self._resume(info)

    def _resume(self, info: dict) -> None:
        """Carry on from the sim dataset at self.out: its episodes, tasks, frames and cameras."""
        sim = info.get("sim") or {}
        if abs(float(info["fps"]) - self.fps) > 1e-6:
            raise ValueError(f"{self.out}: {info['fps']:g} fps, this writer {self.fps:g}")
        if sorted(sim.get("flip", [])) != sorted(self.flip):
            raise ValueError(f"{self.out}: cameras turned {sim.get('flip')}, this writer {sorted(self.flip)}")
        if sim.get("gripper_action", self.gripper_action) != self.gripper_action:
            raise ValueError(f"{self.out}: gripper actions {sim['gripper_action']}, this writer {self.gripper_action}")
        for key, feature in info["features"].items():
            if key.startswith("observation.images."):
                cam = key.removeprefix("observation.images.")
                h, w = feature["shape"][:2]
                if (w, h) != self.sizes.get(cam, (w, h)):
                    raise ValueError(f"{self.out}: {cam} is {w} x {h}, this writer {self.sizes[cam]}")
                self.cameras[cam] = list(feature["shape"])
        meta = self.out / "meta"
        views_path = meta / "camera_views.json"
        if views_path.is_file():
            existing_views = json.loads(views_path.read_text())
            expected_views = self._camera_views_meta()
            if existing_views != expected_views:
                raise ValueError(f"{self.out}: camera views {existing_views}, this writer {expected_views}")
        self.episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines() if line]
        for line in (meta / "tasks.jsonl").read_text().splitlines():
            if line:
                task = json.loads(line)
                self.tasks[task["task"]] = task["task_index"]
        self.frames = int(info["total_frames"])
        self.cam1_placeholders = int(sim.get("cam1_placeholder_episodes", 0))
        if len(self.episodes) != info["total_episodes"] or sum(e["length"] for e in self.episodes) != self.frames:
            raise ValueError(f"{self.out}: meta/episodes.jsonl doesn't add up to info.json's totals")

    def task(self, text: str) -> int:
        return self.tasks.setdefault(text, len(self.tasks))

    def add_episode(self, frames_cam1: Sequence[np.ndarray] | np.ndarray | None,
                    frames_cam2: Sequence[np.ndarray] | np.ndarray, joints: Any, gripper: Any, prompt: str,
                    source: str | None = None) -> int:
        """Write one episode; returns its episode_index.

        frames_cam*: T RGB uint8 frames as the camera sees them (cam1 upside down; None: see cam1_fill).
        joints: (T, 6) rad, or (T + 1, 6) whose last row is the last step's action (else the last step holds still).
        gripper: (T,) or (T + 1,), 0 open .. 1 closed on cell.yaml's gripper widths. prompt: the task text.
        source: what episodes.jsonl says it came from ("sim:" is added if missing).
        """
        n = len(frames_cam2)
        joints = np.asarray(joints, dtype=float)
        gripper = np.asarray(gripper, dtype=float).reshape(-1)
        if n < 2:
            raise ValueError(f"an episode needs at least 2 frames, got {n}")
        if joints.shape not in ((n, len(JOINTS)), (n + 1, len(JOINTS))):
            raise ValueError(f"joints {joints.shape}: ({n}, 6) or ({n + 1}, 6) for {n} frames")
        if gripper.shape not in ((n,), (n + 1,)):
            raise ValueError(f"gripper {gripper.shape}: ({n},) or ({n + 1},) for {n} frames")
        if not (np.all(np.isfinite(joints)) and np.all(np.isfinite(gripper))):
            raise ValueError("joints and gripper must be finite")
        if np.any((gripper < 0.0) | (gripper > 1.0)):
            raise ValueError("gripper values must be 0 (open) .. 1 (closed)")
        if not prompt or not isinstance(prompt, str):
            raise ValueError("the prompt must be a non-empty string")

        # state and action as PR #1's convert() builds them: the next step's joints; the gripper on the real scale,
        # its action the command (binary, carried forward) or the next step's state
        g = gripper_to_dataset(gripper, self.widths, self.dataset_widths)
        next_joints = joints[1:n + 1] if len(joints) == n + 1 else np.vstack([joints[1:], joints[-1:]])
        upcoming = gripper if self.gripper_action == "commanded" else g
        next_g = upcoming[1:n + 1] if len(upcoming) == n + 1 else np.append(upcoming[1:], upcoming[-1])
        if self.gripper_action == "commanded":
            next_g = (next_g >= 0.5).astype(float)
        state = np.column_stack([joints[:n], g[:n]])
        action = np.column_stack([next_joints, next_g])

        frames: dict[str, Sequence[np.ndarray]] = {"cam2": frames_cam2}
        placeholder = False
        if frames_cam1 is not None:
            frames["cam1"] = frames_cam1
        elif self.cam1_fill == "black":
            w, h = self.sizes["cam1"]
            frames["cam1"] = [np.zeros((h, w, 3), np.uint8)] * n
            placeholder = True
        for cam, seq in frames.items():
            if len(seq) != n:
                raise ValueError(f"{cam}: {len(seq)} frames, cam2 has {n}")
        if self.cameras and set(frames) != set(self.cameras):
            raise ValueError(f"cameras {sorted(frames)}, the dataset has {sorted(self.cameras)}")
        jpegs = {cam: [to_jpeg(dataset_frame(f, self.sizes[cam]), self.jpeg_quality) for f in seq]
                 for cam, seq in sorted(frames.items())}

        if not self._stats_dropped:  # stats of fewer episodes than the dataset has would be taken as current
            for name in ("stats.json", "relative_stats.json"):
                (self.out / "meta" / name).unlink(missing_ok=True)
            self._stats_dropped = True
        index = len(self.episodes)
        source = source or f"episode_{index:06d}"
        source = source if source.startswith(f"{SIM_TAG}:") else f"{SIM_TAG}:{source}"
        self._add(state, action, jpegs, prompt, source)
        self.cam1_placeholders += placeholder
        self._write_meta()
        return index

    def _add(self, state: np.ndarray, action: np.ndarray, frames: dict[str, list[bytes]], text: str,
             source: str) -> None:
        """PR #1's Writer.add() (its fps and camera checks are in add_episode())."""
        fps = self.fps
        index, n, task_index = len(self.episodes), len(state), self.task(text)
        chunk = index // CHUNK
        for cam, jpegs in frames.items():
            jpegs, bad, torn = patch_corrupt(jpegs)
            if bad or torn:
                print(f"{source} {cam}: {bad} corrupt frame(s) replaced, {torn} torn of {len(jpegs)} mended from neighbours")
            shape = image_shape(jpegs[0])
            self.cameras.setdefault(cam, shape)
            key = f"observation.images.{cam}"
            crop = ffmpeg_filter(self.views[cam], shape[1], shape[0]) if cam in self.views else None
            encode(jpegs, self.out / f"videos/chunk-{chunk:03d}/{key}/episode_{index:06d}.mp4", fps, cam in self.flip,
                   crop)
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

    def _camera_views_meta(self) -> dict[str, dict]:
        return {
            cam: {"crop": list(view.crop), "flipped": cam in self.flip,
                  "box_px": list(crop_box(view, self.cameras[cam][1], self.cameras[cam][0]))}
            for cam, view in self.views.items() if cam in self.cameras
        }

    def _write_meta(self) -> None:
        """PR #1's Writer.finish(), plus info.json's "source": "sim" and "sim" (how the frames were made)."""
        meta = self.out / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "camera_views.json").write_text(json.dumps(self._camera_views_meta(), indent=2))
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
            "source": SIM_TAG,
            "sim": {
                "writer": "sim/twin/lerobot_writer.py", "format_of": f"scripts/mcap_to_lerobot.py ({PR1_REF})",
                "flip": sorted(self.flip), "jpeg_quality": self.jpeg_quality, "gripper_action": self.gripper_action,
                "gripper_widths_m": {"open": self.dataset_widths[0], "closed": self.dataset_widths[1]},
                "cam1_placeholder_episodes": self.cam1_placeholders,
            },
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

    def finalize(self, stats: bool = True) -> dict:
        """Write the meta files and (stats) GR00T's stats; returns the dataset's counts."""
        self._write_meta()
        if stats and self.episodes:
            write_stats(self.out)
        return {"root": str(self.out), "episodes": len(self.episodes), "frames": self.frames,
                "tasks": len(self.tasks), "cameras": sorted(self.cameras)}


def probe_video(path: str | Path) -> dict:
    """An mp4's container and first video stream as ffprobe reports them, plus its packet count and audio streams."""
    out = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-show_entries",
                          "format=format_name:stream=codec_type,codec_name,profile,pix_fmt,width,height,r_frame_rate,"
                          "time_base,nb_read_packets,has_b_frames", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    video = [s for s in data["streams"] if s["codec_type"] == "video"]
    return {**video[0], "nb_read_packets": int(video[0]["nb_read_packets"]), "format_name": data["format"]["format_name"],
            "audio_streams": sum(s["codec_type"] == "audio" for s in data["streams"])}


def check_dataset(root: str | Path) -> list[str]:
    """What's wrong with the dataset at root (empty when nothing): totals, indices, one video frame per row."""
    root = Path(root)
    problems = []
    info = json.loads((root / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line]
    tasks = {json.loads(line)["task_index"] for line in (root / "meta/tasks.jsonl").read_text().splitlines() if line}
    cams = [k for k, f in info["features"].items() if f["dtype"] == "video"]
    total = 0
    for k, e in enumerate(episodes):
        if e["episode_index"] != k:
            problems.append(f"episodes.jsonl line {k} is episode {e['episode_index']}")
        chunk = e["episode_index"] // info["chunks_size"]
        df = pd.read_parquet(root / info["data_path"].format(episode_chunk=chunk, episode_index=e["episode_index"]))
        if len(df) != e["length"]:
            problems.append(f"episode {k}: {len(df)} rows, episodes.jsonl says {e['length']}")
        if list(df["index"]) != list(range(total, total + len(df))) or list(df["frame_index"]) != list(range(len(df))):
            problems.append(f"episode {k}: index or frame_index not consecutive")
        if set(df["episode_index"]) != {k} or not set(df["task_index"]) <= tasks:
            problems.append(f"episode {k}: episode_index or task_index off")
        total += len(df)
        for key in cams:
            path = root / info["video_path"].format(episode_chunk=chunk, video_key=key, episode_index=k)
            if not path.is_file():
                problems.append(f"episode {k}: no {path.relative_to(root)}")
                continue
            p = probe_video(path)
            h, w = info["features"][key]["shape"][:2]
            if p["nb_read_packets"] != len(df) or (p["width"], p["height"]) != (w, h):
                problems.append(f"episode {k} {key}: {p['nb_read_packets']} frames {p['width']}x{p['height']}, "
                                f"expected {len(df)} at {w}x{h}")
    if total != info["total_frames"] or len(episodes) != info["total_episodes"]:
        problems.append(f"info.json totals {info['total_episodes']} episodes / {info['total_frames']} frames, "
                        f"found {len(episodes)} / {total}")
    if not (root / "meta/stats.json").is_file():
        problems.append("no meta/stats.json (finalize(), or gr00t/data/stats.py)")
    return problems
