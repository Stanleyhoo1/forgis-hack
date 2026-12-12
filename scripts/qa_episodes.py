#!/usr/bin/env python3
"""Pre-training episode & LeRobot v2 dataset QA validator (Increment 3).

Validates raw MCAP episode directories (--raw-dir) and/or converted LeRobot v2
datasets (--lerobot-dir) before Flora / GR00T N1.7 post-training:

  1. Highlight overexposure / clipping (V > 248 & S < 25)
  2. GigE torn-row rate (calls forgis.inspector.detect_torn_rows when available)
  3. Camera resolution & aspect consistency + meta/info.json / meta/camera_views.json parity
  4. Flora 120 s silent-drop duration limit & empty/too-short episode check
  5. skills.jsonl validity, monotonic/in-bounds timestamps, and forgis/kit_state.py prompt canonicality
  6. State/action/gripper sanity (NaN/Inf, UR12e joint range, zero motion, flat gripper)
     and parquet vs video frame-count parity in LeRobot v2

Outputs a human-readable summary table to stdout, optional structured JSON
(--output-json), and optional --exclude-out file in the exact one-folder-name-per-line
format consumed by `scripts/mcap_to_lerobot.py --exclude`.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "example_scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "example_scripts"))

from forgis.camera_view import View, crop_box, load_views  # noqa: E402
from forgis.kit_state import (  # noqa: E402
    STAGE1_PROMPT,
    VALID_COLORS,
    RouteDecision,
    stage1_prompt,
    stage2_prompt,
)

try:
    from scripts.flora_steps import FLORA_MAX_S  # noqa: E402
except Exception:
    FLORA_MAX_S = 120.0

try:
    from forgis.fk import JOINT_LIMITS_RAD as UR12E_JOINT_LIMITS_RAD  # noqa: E402
except Exception:
    UR12E_JOINT_LIMITS_RAD = (
        (-3.2289, 3.2289),
        (-3.1416, 0.0),
        (-3.0543, 3.0543),
        (-3.1416, 0.0),
        (-3.1416, 3.1416),
        (-2.0 * math.pi, 2.0 * math.pi),
    )

# Keep in sync with scripts/mcap_to_lerobot.py
POLICY_SIZE = (640, 480)
CHUNK_SIZE = 1000
OPEN_M, CLOSED_M = 0.1384, 0.0148
FAILED_OUTCOMES = {"fail", "failed", "failure", "discard", "discarded"}

CANONICAL_STAGE1_PROMPTS: frozenset[str] = frozenset(
    {
        STAGE1_PROMPT,
        stage1_prompt(None, color_conditioned=False),
        *(stage1_prompt(c, color_conditioned=True) for c in VALID_COLORS),
    }
)
CANONICAL_STAGE2_PROMPTS: frozenset[str] = frozenset(
    p
    for c in (*VALID_COLORS, None)
    for d in (RouteDecision.KIT, RouteDecision.REJECT, RouteDecision.FLIP)
    if (p := stage2_prompt(c, d)) is not None
)
CANONICAL_PROMPTS: frozenset[str] = CANONICAL_STAGE1_PROMPTS | CANONICAL_STAGE2_PROMPTS

_VIDEO_DIM_RE = re.compile(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})(?:\s|,|\[|$)")
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_FPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:fps|tbr)")


@dataclass
class QAConfig:
    # Check 1: Highlight overexposure / clipping
    clip_v_thresh: int = 248
    clip_s_thresh: int = 25
    warn_clip_ratio: float = 0.20
    max_clip_ratio: float = 0.25
    max_clipped_frame_rate: float = 0.15

    # Check 2: GigE torn-row rate
    torn_abs_thresh: float = 14.0
    torn_mult_thresh: float = 5.0
    min_torn_rows_per_frame: int = 2
    warn_torn_frame_rate: float = 0.02
    max_torn_frame_rate: float = 0.10
    max_torn_row_rate: float = 0.02
    max_corrupt_frame_rate: float = 0.05

    # Check 3: Resolution / aspect consistency
    expected_res: tuple[int, int] | None = None
    expected_aspect: float | None = 4.0 / 3.0
    aspect_tol: float = 0.02
    cameras_config: Path | None = None

    # Check 4: Flora 120 s silent-drop limit & minimum length
    max_duration_s: float = FLORA_MAX_S
    min_duration_s: float = 1.5
    min_frames: int = 5

    # Check 5: skills.jsonl & prompt canonicality
    skill_time_tol_s: float = 2.0
    require_skills: bool = False
    strict_prompts: bool = False

    # Check 6: State/action/gripper sanity & frame parity
    joint_limits_mode: str = "ur12e"  # "ur12e" | "symmetric" | "off"
    joint_limit_tol_rad: float = 0.05
    max_abs_joint_rad: float = 2.0 * math.pi + 0.1
    min_joint_motion_rad: float = 0.02
    max_joint_step_rad: float = 1.5
    min_gripper_motion: float = 0.05
    allow_flat_gripper: bool = False
    require_gripper_motion: bool = False
    frame_count_tol: int = 0

    # Sampling & reporting
    sample_frames: int = 30
    fail_on_failed_outcome: bool = False
    exclude_warnings: bool = False


@dataclass
class Issue:
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


@dataclass
class EpisodeReport:
    episode_id: str
    exclude_id: str
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> str:
        if self.errors:
            return "FAIL"
        if self.warnings:
            return "WARN"
        return "PASS"

    def add_error(self, code: str, message: str) -> None:
        self.errors.append(Issue(code, message))

    def add_warning(self, code: str, message: str) -> None:
        self.warnings.append(Issue(code, message))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.episode_id,
            "exclude_id": self.exclude_id,
            "status": self.status,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
            "metrics": self.metrics,
        }


@dataclass
class RunReport:
    mode: str  # "raw" | "lerobot"
    path: str
    episodes: list[EpisodeReport] = field(default_factory=list)
    dataset_errors: list[Issue] = field(default_factory=list)
    dataset_warnings: list[Issue] = field(default_factory=list)
    dataset_metrics: dict[str, Any] = field(default_factory=dict)

    def add_dataset_error(self, code: str, message: str) -> None:
        self.dataset_errors.append(Issue(code, message))

    def add_dataset_warning(self, code: str, message: str) -> None:
        self.dataset_warnings.append(Issue(code, message))

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "path": self.path,
            "dataset_errors": [e.to_dict() for e in self.dataset_errors],
            "dataset_warnings": [w.to_dict() for w in self.dataset_warnings],
            "dataset_metrics": self.dataset_metrics,
            "episodes": [e.to_dict() for e in self.episodes],
        }


# ---------------------------------------------------------------------------
# Low-level image, HSV clipping, torn-row, video & parquet helpers
# ---------------------------------------------------------------------------


def parse_resolution(text: str) -> tuple[int, int]:
    parts = text.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution {text!r}: expected WxH (e.g. 640x480)")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid resolution {text!r}: width and height must be positive")
    return w, h


def parse_aspect(text: str) -> float | None:
    cleaned = text.strip().lower()
    if cleaned in ("any", "none", "off", ""):
        return None
    if ":" in cleaned:
        num, den = cleaned.split(":", 1)
        val = float(num) / float(den)
    else:
        val = float(cleaned)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"Invalid aspect ratio {text!r}")
    return val


def decode_jpeg_rgb(data: bytes) -> np.ndarray | None:
    """Decode JPEG bytes into an (H, W, 3) uint8 RGB array using PIL or cv2."""
    if not data:
        return None
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 3 and arr.size > 0:
                return arr
    except Exception:
        pass
    try:
        import cv2

        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None and bgr.ndim == 3 and bgr.shape[2] == 3 and bgr.size > 0:
            return bgr[..., ::-1].copy()
    except Exception:
        pass
    return None


def compute_highlight_clip_ratio(rgb: np.ndarray, v_thresh: int = 248, s_thresh: int = 25) -> float:
    """Fraction of pixels with clipped highlights: HSV V > v_thresh and S < s_thresh (0..255 scale).

    Matches forgis.inspector.classify_color_hsv's glare definition using pure NumPy so it works
    identically with or without OpenCV.
    """
    if rgb is None or rgb.size == 0 or rgb.ndim != 3 or rgb.shape[2] < 3:
        return 0.0
    cmax = np.max(rgb[..., :3], axis=2)
    cmin = np.min(rgb[..., :3], axis=2)
    delta = (cmax - cmin).astype(np.float32)
    v_f = cmax.astype(np.float32)
    sat = np.where(cmax > 0, np.rint(255.0 * delta / np.maximum(v_f, 1.0)), 0.0)
    clipped = (cmax > v_thresh) & (sat < s_thresh)
    return float(np.mean(clipped))


def _detect_torn_rows_numpy(bgr: np.ndarray, abs_thresh: float = 14.0, mult_thresh: float = 5.0) -> np.ndarray:
    """Pure-NumPy mirror of forgis.inspector.detect_torn_rows for environments without cv2."""
    if bgr is None or bgr.shape[0] < 8:
        return np.zeros(0 if bgr is None else bgr.shape[0], dtype=bool)
    gray = np.rint(
        0.114 * bgr[..., 0].astype(np.float32)
        + 0.587 * bgr[..., 1].astype(np.float32)
        + 0.299 * bgr[..., 2].astype(np.float32)
    ).clip(0, 255).astype(np.float32)
    row_diff = np.mean(np.abs(np.diff(gray, axis=0)), axis=1)
    med = float(np.median(row_diff))
    thresh = max(abs_thresh, med * mult_thresh)
    spikes = np.flatnonzero(row_diff > thresh)
    mask = np.zeros(bgr.shape[0], dtype=bool)
    if spikes.size == 0:
        return mask
    bands: list[tuple[int, int]] = []
    start = int(spikes[0])
    prev = start
    for idx in spikes[1:]:
        idx_i = int(idx)
        if idx_i - prev <= 16:
            prev = idx_i
        else:
            bands.append((start, prev + 1))
            start = prev = idx_i
    bands.append((start, prev + 1))
    for a, b in bands:
        if b - a >= 2:
            mask[max(0, a) : min(bgr.shape[0], b + 1)] = True
    return mask


def detect_torn_rows_compat(
    rgb: np.ndarray, abs_thresh: float = 14.0, mult_thresh: float = 5.0
) -> tuple[np.ndarray, str]:
    """Call forgis.inspector.detect_torn_rows directly when available, else pure-NumPy fallback.

    Returns (boolean_row_mask, backend_name).
    """
    bgr = rgb[..., ::-1]
    try:
        from forgis import inspector as _inspector

        mask = _inspector.detect_torn_rows(bgr, abs_thresh=abs_thresh, mult_thresh=mult_thresh)
        return np.asarray(mask, dtype=bool), "forgis.inspector"
    except ImportError:
        return _detect_torn_rows_numpy(bgr, abs_thresh=abs_thresh, mult_thresh=mult_thresh), "numpy_fallback"


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for candidate in (
        f"/Applications/Webots.app/Contents/util/{name}",
        f"/opt/homebrew/bin/{name}",
        f"/usr/local/bin/{name}",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


def _sample_indices(total: int, limit: int) -> list[int]:
    if total <= 0:
        return []
    if limit <= 0 or total <= limit:
        return list(range(total))
    idx = np.linspace(0, total - 1, num=limit)
    return sorted({int(round(i)) for i in idx})


def read_video_info_and_samples(video_path: Path, sample_frames: int = 30) -> dict[str, Any]:
    """Read exact frame count, (width, height), and sampled RGB frames from an MP4.

    Tries cv2 -> PyAV -> ffmpeg pipe (works even without cv2, PyAV, or ffprobe).
    """
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise FileNotFoundError(f"Video missing or empty: {video_path}")

    # 1. Try OpenCV
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            est_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            stride = max(1, est_total // sample_frames) if (sample_frames > 0 and est_total > sample_frames) else 1
            count = 0
            width = height = 0
            samples: list[np.ndarray] = []
            resolutions: list[tuple[int, int]] = []
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                h, w = bgr.shape[:2]
                width, height = w, h
                if sample_frames <= 0 or (count % stride == 0 and len(samples) < sample_frames):
                    samples.append(bgr[..., ::-1].copy())
                    resolutions.append((w, h))
                count += 1
            cap.release()
            if count > 0:
                return {
                    "frame_count": count,
                    "width": width,
                    "height": height,
                    "samples": samples,
                    "sample_resolutions": resolutions,
                    "backend": "cv2",
                }
        cap.release()
    except ImportError:
        pass

    # 2. Try PyAV
    try:
        import av

        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            est_total = int(stream.frames or 0)
            stride = max(1, est_total // sample_frames) if (sample_frames > 0 and est_total > sample_frames) else 1
            count = 0
            width = height = 0
            samples = []
            resolutions = []
            for frame in container.decode(video=0):
                w, h = frame.width, frame.height
                width, height = w, h
                if sample_frames <= 0 or (count % stride == 0 and len(samples) < sample_frames):
                    samples.append(frame.to_ndarray(format="rgb24"))
                    resolutions.append((w, h))
                count += 1
            if count > 0:
                return {
                    "frame_count": count,
                    "width": width,
                    "height": height,
                    "samples": samples,
                    "sample_resolutions": resolutions,
                    "backend": "av",
                }
    except ImportError:
        pass

    # 3. Fallback: ffmpeg CLI (no ffprobe required)
    ffmpeg = _find_binary("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("No video decoder available (need cv2, av, or ffmpeg)")

    probe = subprocess.run([ffmpeg, "-i", str(video_path)], capture_output=True, text=True)
    stderr = probe.stderr or ""
    dim_m = _VIDEO_DIM_RE.search(stderr)
    if not dim_m:
        raise RuntimeError(f"Could not parse video resolution from ffmpeg output for {video_path}")
    width, height = int(dim_m.group(1)), int(dim_m.group(2))

    est_total = 0
    dur_m = _DURATION_RE.search(stderr)
    fps_m = _FPS_RE.search(stderr)
    if dur_m and fps_m:
        dur_s = int(dur_m.group(1)) * 3600 + int(dur_m.group(2)) * 60 + float(dur_m.group(3))
        est_total = int(round(dur_s * float(fps_m.group(1))))

    stride = max(1, est_total // sample_frames) if (sample_frames > 0 and est_total > sample_frames) else 1
    frame_bytes = width * height * 3
    proc = subprocess.Popen(
        [ffmpeg, "-loglevel", "error", "-i", str(video_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    count = 0
    samples = []
    resolutions = []
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            if sample_frames <= 0 or (count % stride == 0 and len(samples) < sample_frames):
                arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3)).copy()
                samples.append(arr)
                resolutions.append((width, height))
            count += 1
    finally:
        proc.stdout.close()
        err_bytes = proc.stderr.read() if proc.stderr else b""
        if proc.stderr:
            proc.stderr.close()
        ret = proc.wait()

    if ret != 0 and count == 0:
        raise RuntimeError(f"ffmpeg decode failed for {video_path}: {err_bytes.decode(errors='replace').strip()}")
    return {
        "frame_count": count,
        "width": width,
        "height": height,
        "samples": samples,
        "sample_resolutions": resolutions,
        "backend": "ffmpeg",
    }


def read_parquet_columns(path: Path) -> dict[str, Any]:
    """Read a LeRobot episode parquet file using pyarrow or pandas."""
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        return {name: table[name].to_pylist() for name in table.column_names}
    except ImportError:
        import pandas as pd

        df = pd.read_parquet(path)
        return {col: df[col].tolist() for col in df.columns}


# ---------------------------------------------------------------------------
# Core QA Check Helpers (shared by Raw & LeRobot validators)
# ---------------------------------------------------------------------------


def _is_stage1_only_prompt(prompts: list[str]) -> bool:
    non_empty = [p.strip().lower() for p in prompts if isinstance(p, str) and p.strip()]
    if not non_empty:
        return False
    return all(p.startswith("approach and inspect") for p in non_empty)


def _check_prompts_canonicality(
    report: EpisodeReport,
    prompts: list[tuple[int | None, str]],
    cfg: QAConfig,
    source_label: str,
) -> dict[str, Any]:
    """Validate prompt non-emptiness and canonicality against forgis/kit_state.py."""
    checked = 0
    non_canonical: list[str] = []
    empty_count = 0
    for stage, prompt in prompts:
        checked += 1
        if not isinstance(prompt, str) or not prompt.strip():
            empty_count += 1
            report.add_error("EMPTY_PROMPT", f"{source_label}: empty or missing prompt")
            continue
        p = prompt.strip()
        if stage == 1:
            is_canon = p in CANONICAL_STAGE1_PROMPTS
        elif stage == 2:
            is_canon = p in CANONICAL_STAGE2_PROMPTS
        else:
            is_canon = p in CANONICAL_PROMPTS
        if not is_canon:
            non_canonical.append(p)
            msg = f"{source_label}: non-canonical prompt {p!r} (expected forgis.kit_state canonical prompt)"
            if cfg.strict_prompts:
                report.add_error("NON_CANONICAL_PROMPT", msg)
            else:
                report.add_warning("NON_CANONICAL_PROMPT", msg)
    return {
        "checked": checked,
        "empty": empty_count,
        "non_canonical": non_canonical,
        "all_canonical": empty_count == 0 and len(non_canonical) == 0 and checked > 0,
    }


def _check_camera_frames(
    report: EpisodeReport,
    cam: str,
    rgb_samples: list[np.ndarray],
    resolutions: list[tuple[int, int]],
    corrupt_count: int,
    total_sampled_attempts: int,
    cfg: QAConfig,
    expected_res: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Run Checks 1, 2, and 3 on sampled frames for a single camera."""
    metrics: dict[str, Any] = {
        "sampled_frames": len(rgb_samples),
        "corrupt_frames": corrupt_count,
        "resolutions_seen": sorted({f"{w}x{h}" for w, h in resolutions}),
    }

    if total_sampled_attempts > 0 and corrupt_count > 0:
        corrupt_rate = corrupt_count / float(total_sampled_attempts)
        metrics["corrupt_frame_rate"] = round(corrupt_rate, 4)
        if corrupt_rate > cfg.max_corrupt_frame_rate:
            report.add_error(
                "CORRUPT_FRAMES",
                f"{cam}: {corrupt_count}/{total_sampled_attempts} ({corrupt_rate:.1%}) undecodable frames "
                f"> {cfg.max_corrupt_frame_rate:.1%}",
            )
        else:
            report.add_warning(
                "CORRUPT_FRAMES",
                f"{cam}: {corrupt_count}/{total_sampled_attempts} undecodable frame(s)",
            )

    if not rgb_samples:
        report.add_error("NO_DECODABLE_FRAMES", f"{cam}: no decodable frames")
        return metrics

    # Check 3: Resolution & aspect consistency
    unique_res = sorted(set(resolutions))
    w0, h0 = resolutions[0]
    metrics["resolution"] = [w0, h0]
    aspect = w0 / float(h0) if h0 > 0 else 0.0
    metrics["aspect_ratio"] = round(aspect, 4)

    if len(unique_res) > 1:
        report.add_error(
            "RESOLUTION_DRIFT_INTRA_EPISODE",
            f"{cam}: resolution changed within episode ({metrics['resolutions_seen']})",
        )

    target_res = expected_res or cfg.expected_res
    if target_res is not None and (w0, h0) != target_res:
        report.add_error(
            "RESOLUTION_MISMATCH",
            f"{cam}: resolution {w0}x{h0} != expected {target_res[0]}x{target_res[1]}",
        )

    if cfg.expected_aspect is not None and abs(aspect - cfg.expected_aspect) > cfg.aspect_tol:
        report.add_error(
            "ASPECT_RATIO_DRIFT",
            f"{cam}: aspect ratio {aspect:.3f} ({w0}x{h0}) differs from expected {cfg.expected_aspect:.3f} "
            f"(±{cfg.aspect_tol:.3f})",
        )

    # Check 1: Highlight overexposure / clipping
    clip_ratios = [compute_highlight_clip_ratio(img, cfg.clip_v_thresh, cfg.clip_s_thresh) for img in rgb_samples]
    mean_clip = float(np.mean(clip_ratios))
    max_clip = float(np.max(clip_ratios))
    clipped_frames = sum(1 for r in clip_ratios if r > cfg.max_clip_ratio)
    clipped_frame_rate = clipped_frames / float(len(clip_ratios))
    metrics["mean_clip_ratio"] = round(mean_clip, 4)
    metrics["max_clip_ratio"] = round(max_clip, 4)
    metrics["clipped_frames"] = clipped_frames
    metrics["clipped_frame_rate"] = round(clipped_frame_rate, 4)

    if mean_clip > cfg.max_clip_ratio or clipped_frame_rate > cfg.max_clipped_frame_rate:
        report.add_error(
            "OVEREXPOSED",
            f"{cam}: highlight clipping mean={mean_clip:.1%}, max={max_clip:.1%}, "
            f"clipped_frames={clipped_frames}/{len(clip_ratios)} ({clipped_frame_rate:.1%}) "
            f"exceeds limit (ratio>{cfg.max_clip_ratio:.1%} or rate>{cfg.max_clipped_frame_rate:.1%})",
        )
    elif mean_clip > cfg.warn_clip_ratio or max_clip > cfg.max_clip_ratio:
        report.add_warning(
            "OVEREXPOSED_WARN",
            f"{cam}: elevated highlight clipping mean={mean_clip:.1%}, max={max_clip:.1%} "
            f"(warn>{cfg.warn_clip_ratio:.1%})",
        )

    # Check 2: GigE torn-row rate
    torn_frames = 0
    total_torn_rows = 0
    total_rows = 0
    max_torn_rows = 0
    detector_backend = "forgis.inspector"
    for img in rgb_samples:
        mask, detector_backend = detect_torn_rows_compat(
            img, abs_thresh=cfg.torn_abs_thresh, mult_thresh=cfg.torn_mult_thresh
        )
        n_torn = int(np.count_nonzero(mask))
        total_torn_rows += n_torn
        total_rows += int(img.shape[0])
        if n_torn > max_torn_rows:
            max_torn_rows = n_torn
        if n_torn >= cfg.min_torn_rows_per_frame:
            torn_frames += 1

    torn_frame_rate = torn_frames / float(len(rgb_samples))
    torn_row_rate = total_torn_rows / float(max(total_rows, 1))
    metrics["torn_frames"] = torn_frames
    metrics["torn_frame_rate"] = round(torn_frame_rate, 4)
    metrics["torn_row_rate"] = round(torn_row_rate, 5)
    metrics["max_torn_rows_in_frame"] = max_torn_rows
    metrics["torn_detector"] = detector_backend

    if torn_frame_rate > cfg.max_torn_frame_rate or torn_row_rate > cfg.max_torn_row_rate:
        report.add_error(
            "TORN_ROWS",
            f"{cam}: GigE tearing {torn_frames}/{len(rgb_samples)} frames ({torn_frame_rate:.1%}), "
            f"row_rate={torn_row_rate:.2%} (limits: frame_rate>{cfg.max_torn_frame_rate:.1%}, "
            f"row_rate>{cfg.max_torn_row_rate:.1%})",
        )
    elif torn_frame_rate > cfg.warn_torn_frame_rate:
        report.add_warning(
            "TORN_ROWS_WARN",
            f"{cam}: GigE tearing in {torn_frames}/{len(rgb_samples)} frames ({torn_frame_rate:.1%})",
        )

    return metrics


def _check_duration(report: EpisodeReport, frame_count: int, fps: float | None, cfg: QAConfig) -> dict[str, Any]:
    """Run Check 4: Flora 120 s silent-drop limit and empty/too-short check."""
    duration_s = (frame_count / float(fps)) if (fps and fps > 0) else 0.0
    metrics = {
        "frame_count": int(frame_count),
        "fps": float(fps) if fps else None,
        "duration_s": round(duration_s, 3),
    }
    if frame_count <= 0:
        report.add_error("EMPTY_EPISODE", "episode has 0 frames")
        return metrics
    if frame_count < cfg.min_frames:
        report.add_error("EPISODE_TOO_SHORT", f"{frame_count} frames < min_frames={cfg.min_frames}")
    if fps is None or fps <= 0:
        report.add_error("INVALID_FPS", f"invalid fps: {fps!r}")
        return metrics
    if duration_s < cfg.min_duration_s:
        report.add_error(
            "EPISODE_TOO_SHORT",
            f"duration {duration_s:.2f} s < min_duration_s={cfg.min_duration_s:.2f} s",
        )
    if duration_s > cfg.max_duration_s:
        report.add_error(
            "FLORA_MAX_DURATION_EXCEEDED",
            f"duration {duration_s:.1f} s > FLORA_MAX_S ({cfg.max_duration_s:.1f} s) — silently dropped by Flora",
        )
    return metrics


def _check_telemetry(
    report: EpisodeReport,
    state: np.ndarray,
    action: np.ndarray | None,
    timestamps: np.ndarray | None,
    is_stage1_only: bool,
    cfg: QAConfig,
) -> dict[str, Any]:
    """Run Check 6: NaN/Inf, joint limits, zero-motion, flat gripper, and timestamp monotonicity."""
    metrics: dict[str, Any] = {
        "state_shape": list(state.shape),
        "action_shape": list(action.shape) if action is not None else None,
        "is_stage1_only": is_stage1_only,
    }
    if state.ndim != 2 or state.shape[0] == 0 or state.shape[1] < 6:
        report.add_error("INVALID_STATE_SHAPE", f"unexpected observation.state shape {state.shape}")
        return metrics

    non_finite_state = int(np.count_nonzero(~np.isfinite(state)))
    non_finite_action = int(np.count_nonzero(~np.isfinite(action))) if action is not None else 0
    non_finite_ts = int(np.count_nonzero(~np.isfinite(timestamps))) if timestamps is not None else 0
    metrics["non_finite_state"] = non_finite_state
    metrics["non_finite_action"] = non_finite_action
    metrics["non_finite_timestamps"] = non_finite_ts

    if non_finite_state > 0 or non_finite_action > 0 or non_finite_ts > 0:
        report.add_error(
            "NON_FINITE_VALUES",
            f"non-finite values detected (state={non_finite_state}, action={non_finite_action}, ts={non_finite_ts})",
        )

    if timestamps is not None and len(timestamps) >= 2 and non_finite_ts == 0:
        diffs = np.diff(timestamps.astype(np.float64))
        if bool(np.any(diffs < -1e-6)):
            report.add_error("NON_MONOTONIC_TIMESTAMPS", "episode timestamps are not monotonic")

    state_joints = state[:, :6]
    action_joints = action[:, :6] if (action is not None and action.ndim == 2 and action.shape[1] >= 6) else None

    # Joint range sanity
    def _check_joints(arr: np.ndarray, label: str) -> list[str]:
        finite_mask = np.isfinite(arr)
        if not np.any(finite_mask):
            return [f"{label}: all joints non-finite"]
        violations: list[str] = []
        if cfg.joint_limits_mode == "ur12e":
            for j, (lo, hi) in enumerate(UR12E_JOINT_LIMITS_RAD):
                col = arr[:, j]
                col = col[np.isfinite(col)]
                if col.size == 0:
                    continue
                cmin, cmax = float(np.min(col)), float(np.max(col))
                if cmin < lo - cfg.joint_limit_tol_rad or cmax > hi + cfg.joint_limit_tol_rad:
                    violations.append(
                        f"{label} j{j} [{cmin:.2f}, {cmax:.2f}] outside [{lo:.2f}, {hi:.2f}]"
                    )
        elif cfg.joint_limits_mode == "symmetric":
            for j in range(6):
                col = arr[:, j]
                col = col[np.isfinite(col)]
                if col.size == 0:
                    continue
                cmin, cmax = float(np.min(col)), float(np.max(col))
                if abs(cmin) > cfg.max_abs_joint_rad or abs(cmax) > cfg.max_abs_joint_rad:
                    violations.append(
                        f"{label} j{j} [{cmin:.2f}, {cmax:.2f}] outside ±{cfg.max_abs_joint_rad:.2f}"
                    )
        return violations

    violations = _check_joints(state_joints, "state")
    if action_joints is not None:
        violations.extend(_check_joints(action_joints, "action"))
    metrics["joint_limit_violations"] = violations
    if violations:
        report.add_error("JOINT_OUT_OF_RANGE", "; ".join(violations[:4]))

    # Constant / zero-motion detection & step jump check
    if non_finite_state == 0:
        joint_ptp = np.ptp(state_joints, axis=0)
        max_joint_ptp = float(np.max(joint_ptp))
        metrics["max_joint_ptp_rad"] = round(max_joint_ptp, 5)
        if max_joint_ptp < cfg.min_joint_motion_rad:
            report.add_error(
                "ZERO_MOTION",
                f"state joints barely moved (max ptp={max_joint_ptp:.4f} rad < {cfg.min_joint_motion_rad:.4f} rad)",
            )
        if len(state_joints) >= 2:
            max_step = float(np.max(np.abs(np.diff(state_joints, axis=0))))
            metrics["max_joint_step_rad"] = round(max_step, 5)
            if max_step > cfg.max_joint_step_rad:
                report.add_warning(
                    "LARGE_JOINT_STEP",
                    f"single-step joint jump {max_step:.3f} rad > {cfg.max_joint_step_rad:.3f} rad",
                )

    if action_joints is not None and non_finite_action == 0:
        action_ptp = float(np.max(np.ptp(action_joints, axis=0)))
        metrics["max_action_joint_ptp_rad"] = round(action_ptp, 5)
        if action_ptp < cfg.min_joint_motion_rad:
            report.add_error(
                "ZERO_MOTION_ACTION",
                f"action joints barely moved (max ptp={action_ptp:.4f} rad < {cfg.min_joint_motion_rad:.4f} rad)",
            )

    # Gripper range & flat gripper detection
    has_state_grip = state.shape[1] >= 7
    has_action_grip = action is not None and action.ndim == 2 and action.shape[1] >= 7
    grip_ptps: list[float] = []

    if has_state_grip:
        g_state = state[:, 6]
        g_fin = g_state[np.isfinite(g_state)]
        if g_fin.size > 0:
            gmin, gmax = float(np.min(g_fin)), float(np.max(g_fin))
            gptp = gmax - gmin
            metrics["state_gripper_range"] = [round(gmin, 4), round(gmax, 4)]
            metrics["state_gripper_ptp"] = round(gptp, 4)
            grip_ptps.append(gptp)
            if gmin < -0.05 or gmax > 1.05:
                report.add_error(
                    "GRIPPER_OUT_OF_RANGE",
                    f"state gripper [{gmin:.3f}, {gmax:.3f}] outside [0, 1]",
                )

    if has_action_grip:
        g_act = action[:, 6]
        g_fin = g_act[np.isfinite(g_act)]
        if g_fin.size > 0:
            gmin, gmax = float(np.min(g_fin)), float(np.max(g_fin))
            gptp = gmax - gmin
            metrics["action_gripper_range"] = [round(gmin, 4), round(gmax, 4)]
            metrics["action_gripper_ptp"] = round(gptp, 4)
            grip_ptps.append(gptp)
            if gmin < -0.05 or gmax > 1.05:
                report.add_error(
                    "GRIPPER_OUT_OF_RANGE",
                    f"action gripper [{gmin:.3f}, {gmax:.3f}] outside [0, 1]",
                )

    if grip_ptps:
        best_grip_ptp = max(grip_ptps)
        metrics["gripper_flat"] = best_grip_ptp < cfg.min_gripper_motion
        if best_grip_ptp < cfg.min_gripper_motion:
            if is_stage1_only and not cfg.require_gripper_motion:
                metrics["flat_gripper_expected_stage1"] = True
            else:
                msg = f"flat gripper across episode (ptp={best_grip_ptp:.4f} < {cfg.min_gripper_motion:.4f})"
                if cfg.allow_flat_gripper:
                    report.add_warning("FLAT_GRIPPER", msg)
                else:
                    report.add_error("FLAT_GRIPPER", msg)

    return metrics


# ---------------------------------------------------------------------------
# Raw MCAP Episode Directory Validator
# ---------------------------------------------------------------------------


def _task_prompts_from_info(task: Any) -> tuple[str | None, str | None]:
    if not task:
        return None, None
    if isinstance(task, dict):
        return task.get("stage1"), task.get("stage2")
    if not isinstance(task, str):
        return None, str(task)
    try:
        data = json.loads(task)
    except ValueError:
        return None, task
    if isinstance(data, dict):
        return data.get("stage1"), data.get("stage2")
    return None, task


def _find_skill_log(folder: Path, info: dict[str, Any], skill_logs: Path | None) -> Path | None:
    names = [
        n
        for n in (info.get("id"), info.get("episode_id"), info.get("episode"), folder.name)
        if isinstance(n, str) and n
    ]
    candidates = [folder / "skills.jsonl"]
    if skill_logs is not None:
        candidates.extend(skill_logs / f"{n}.skills.jsonl" for n in names)
    for path in candidates:
        if path.is_file():
            return path
    return None


def _validate_skills_jsonl(
    report: EpisodeReport,
    skills_path: Path,
    clock_bounds: tuple[float, float] | None,
    cfg: QAConfig,
) -> tuple[list[tuple[int | None, str]], dict[str, Any]]:
    """Validate skills.jsonl syntax, monotonic timestamps, MCAP clock bounds, and prompts."""
    entries: list[dict[str, Any]] = []
    prompts: list[tuple[int | None, str]] = []
    parse_errors = 0

    raw_lines = skills_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line_no, raw in enumerate(raw_lines, start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            parse_errors += 1
            report.add_error("SKILLS_INVALID_JSON", f"{skills_path.name}:{line_no}: invalid JSON ({exc.msg})")
            continue
        if not isinstance(obj, dict):
            parse_errors += 1
            report.add_error("SKILLS_INVALID_SCHEMA", f"{skills_path.name}:{line_no}: expected JSON object")
            continue
        entries.append(obj)

    if not entries and parse_errors == 0:
        report.add_error("SKILLS_EMPTY", f"{skills_path.name}: file has no skill entries")

    prev_start: float | None = None
    prev_end: float | None = None
    non_monotonic = 0
    out_of_bounds = 0
    for idx, entry in enumerate(entries):
        stage = entry.get("stage")
        if stage is not None and stage not in (1, 2):
            report.add_warning("SKILLS_UNKNOWN_STAGE", f"skills entry {idx}: unexpected stage {stage!r}")
        start = entry.get("start")
        end = entry.get("end")
        if not isinstance(start, (int, float)) or not math.isfinite(start):
            report.add_error("SKILLS_INVALID_TIMESTAMPS", f"skills entry {idx}: invalid start {start!r}")
            start_f = None
        else:
            start_f = float(start)

        if end is not None:
            if not isinstance(end, (int, float)) or not math.isfinite(end):
                report.add_error("SKILLS_INVALID_TIMESTAMPS", f"skills entry {idx}: invalid end {end!r}")
                end_f = None
            else:
                end_f = float(end)
        else:
            end_f = None

        if start_f is not None and end_f is not None and end_f < start_f:
            non_monotonic += 1
            report.add_error(
                "SKILLS_NON_MONOTONIC",
                f"skills entry {idx}: end ({end_f:.3f}) < start ({start_f:.3f})",
            )
        if start_f is not None and prev_start is not None and start_f < prev_start:
            non_monotonic += 1
            report.add_error(
                "SKILLS_NON_MONOTONIC",
                f"skills entry {idx}: start ({start_f:.3f}) < previous start ({prev_start:.3f})",
            )
        elif start_f is not None and prev_end is not None and start_f < prev_end - 0.05:
            report.add_warning(
                "SKILLS_OVERLAPPING",
                f"skills entry {idx}: start ({start_f:.3f}) overlaps previous end ({prev_end:.3f})",
            )

        if clock_bounds is not None and start_f is not None:
            lo, hi = clock_bounds
            if start_f < lo - cfg.skill_time_tol_s or start_f > hi + cfg.skill_time_tol_s:
                out_of_bounds += 1
                report.add_error(
                    "SKILLS_OUT_OF_BOUNDS",
                    f"skills entry {idx}: start {start_f:.3f} outside episode clock [{lo:.3f}, {hi:.3f}] "
                    f"(±{cfg.skill_time_tol_s:.1f} s)",
                )
            elif end_f is not None and (end_f < lo - cfg.skill_time_tol_s or end_f > hi + cfg.skill_time_tol_s):
                out_of_bounds += 1
                report.add_error(
                    "SKILLS_OUT_OF_BOUNDS",
                    f"skills entry {idx}: end {end_f:.3f} outside episode clock [{lo:.3f}, {hi:.3f}] "
                    f"(±{cfg.skill_time_tol_s:.1f} s)",
                )

        if start_f is not None:
            prev_start = start_f
        if end_f is not None:
            prev_end = end_f

        prompts.append((stage if stage in (1, 2) else None, entry.get("prompt", "")))

    prompt_metrics = _check_prompts_canonicality(report, prompts, cfg, skills_path.name)
    return prompts, {
        "path": str(skills_path),
        "entries": len(entries),
        "parse_errors": parse_errors,
        "non_monotonic": non_monotonic,
        "out_of_bounds": out_of_bounds,
        **prompt_metrics,
    }


def _read_mcap_clock_start(folder: Path) -> float | None:
    bag = folder / "bag" / "bag_0.mcap"
    if not bag.is_file():
        return None
    try:
        from mcap.reader import make_reader
        from mcap_ros2.decoder import DecoderFactory
        from read_episode import taken
    except ImportError:
        return None

    first: dict[str, float] = {}
    with open(bag, "rb") as f:
        for _, channel, _, msg in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages():
            topic = channel.topic
            if topic == "/robot/state" or (topic.startswith("/cameras/") and topic.endswith("/image")):
                first[topic] = min(first.get(topic, math.inf), float(taken(msg)))
    return max(first.values()) if first else None


def _default_raw_episode_reader(folder: Path) -> dict[str, Any]:
    """Load a raw episode folder from MCAP (read_episode.read) or extracted steps.npz."""
    bag = folder / "bag" / "bag_0.mcap"
    if bag.is_file():
        try:
            from read_episode import read as read_mcap_episode
        except ImportError as exc:
            raise ImportError("mcap / mcap-ros2-support required to read raw .mcap bags") from exc
        steps = read_mcap_episode(folder)
        steps["clock_start"] = _read_mcap_clock_start(folder)
        return steps

    # Support pre-extracted read_episode.py --save format (steps.npz + <cam>/*.jpg)
    npz_path = folder / "steps.npz"
    if npz_path.is_file():
        info = json.loads((folder / "episode.json").read_text(encoding="utf-8"))
        data = np.load(npz_path)
        t = np.asarray(data["t"], dtype=np.float64)
        joints = np.asarray(data["joints"], dtype=np.float64)
        action = np.asarray(data["action"], dtype=np.float64) if "action" in data else None
        gripper = np.asarray(data["gripper"], dtype=np.float64) if "gripper" in data else None
        gripper_width = np.asarray(data["gripper_width"], dtype=np.float64) if "gripper_width" in data else None
        fps = float(data["fps"]) if "fps" in data else min(
            (float(c["fps"]) for c in (info.get("cameras") or []) if "fps" in c), default=15.0
        )
        clock_start = float(data["clock_start"]) if "clock_start" in data else info.get("clock_start")
        frames: dict[str, list[bytes]] = {}
        for child in sorted(folder.iterdir()):
            if child.is_dir() and child.name != "bag":
                jpgs = sorted(child.glob("*.jpg")) + sorted(child.glob("*.jpeg"))
                if jpgs:
                    frames[child.name] = [p.read_bytes() for p in jpgs]
        return {
            "info": info,
            "fps": fps,
            "t": t,
            "joints": joints,
            "gripper": gripper,
            "gripper_width": gripper_width,
            "action": action,
            "frames": frames,
            "clock_start": clock_start,
        }

    raise FileNotFoundError(f"No bag/bag_0.mcap or steps.npz found in {folder}")


def _discover_raw_folders(raw_dir: Path) -> list[Path]:
    """Discover episode folders (matching scripts/mcap_to_lerobot.py episode_folders)."""
    if (raw_dir / "episode.json").is_file() or (raw_dir / "bag" / "bag_0.mcap").is_file():
        return [raw_dir]
    if not raw_dir.is_dir():
        return []
    found: list[Path] = []
    for child in sorted(raw_dir.iterdir()):
        if not child.is_dir():
            continue
        if (
            (child / "episode.json").is_file()
            or (child / "bag" / "bag_0.mcap").is_file()
            or (child / "steps.npz").is_file()
            or any(child.glob("*.mcap"))
        ):
            found.append(child)
    return found


def validate_raw_dir(
    raw_dir: Path,
    cfg: QAConfig,
    skill_logs: Path | None = None,
    reader: Callable[[Path], dict[str, Any]] | None = None,
) -> RunReport:
    """Validate a directory of raw MCAP episode folders."""
    run = RunReport(mode="raw", path=str(raw_dir))
    if not raw_dir.exists():
        run.add_dataset_error("RAW_DIR_NOT_FOUND", f"Raw directory not found: {raw_dir}")
        return run

    folders = _discover_raw_folders(raw_dir)
    if not folders:
        run.add_dataset_error("NO_EPISODES_FOUND", f"No episode folders found under {raw_dir}")
        return run

    load_fn = reader or _default_raw_episode_reader
    seen_res_by_cam: dict[str, list[tuple[EpisodeReport, tuple[int, int]]]] = {}
    seen_cams_per_ep: list[tuple[EpisodeReport, set[str]]] = []

    for folder in folders:
        ep = EpisodeReport(episode_id=folder.name, exclude_id=folder.name)
        ep_json = folder / "episode.json"
        info: dict[str, Any] = {}
        if not ep_json.is_file():
            ep.add_error("MISSING_EPISODE_JSON", f"{folder.name}: missing episode.json")
        else:
            try:
                info = json.loads(ep_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                ep.add_error("INVALID_EPISODE_JSON", f"{folder.name}: invalid episode.json ({exc})")

        outcome = str(info.get("outcome") or "").lower()
        ep.metrics["outcome"] = outcome or None
        if outcome in FAILED_OUTCOMES:
            msg = f"episode.json outcome={outcome!r}"
            if cfg.fail_on_failed_outcome:
                ep.add_error("FAILED_OUTCOME", msg)
            else:
                ep.add_warning("FAILED_OUTCOME", msg)

        # Read episode data (MCAP or extracted steps)
        steps: dict[str, Any] | None = None
        try:
            steps = load_fn(folder)
            if not info and isinstance(steps.get("info"), dict):
                info = steps["info"]
        except ImportError as exc:
            ep.add_error("MCAP_READER_UNAVAILABLE", str(exc))
        except Exception as exc:
            ep.add_error("EPISODE_READ_ERROR", f"failed to read episode: {exc}")

        clock_bounds: tuple[float, float] | None = None
        if steps is not None:
            t_arr = np.asarray(steps["t"], dtype=np.float64)
            fps = float(steps["fps"]) if steps.get("fps") else None
            ep.metrics.update(_check_duration(ep, len(t_arr), fps, cfg))
            clock_start = steps.get("clock_start")
            if clock_start is not None and len(t_arr) > 0:
                clock_bounds = (float(clock_start), float(clock_start) + float(t_arr[-1]) + (1.0 / fps if fps else 0.0))

        # Check 5: skills.jsonl & task prompts
        collected_prompts: list[str] = []
        skills_path = _find_skill_log(folder, info, skill_logs)
        if skills_path is not None:
            skill_prompts, skill_metrics = _validate_skills_jsonl(ep, skills_path, clock_bounds, cfg)
            ep.metrics["skills"] = skill_metrics
            collected_prompts.extend(p for _, p in skill_prompts if isinstance(p, str))
        else:
            ep.metrics["skills"] = {"present": False}
            if cfg.require_skills:
                ep.add_error("SKILLS_MISSING", "skills.jsonl not found")
            else:
                ep.add_warning("SKILLS_MISSING", "skills.jsonl not found (converter will fall back to inspection pause)")

        s1_task, s2_task = _task_prompts_from_info(info.get("task"))
        task_prompt_list: list[tuple[int | None, str]] = []
        if s1_task is not None:
            task_prompt_list.append((1, s1_task))
            collected_prompts.append(s1_task)
        if s2_task is not None:
            task_prompt_list.append((2, s2_task))
            collected_prompts.append(s2_task)
        if task_prompt_list:
            ep.metrics["task_prompts"] = _check_prompts_canonicality(ep, task_prompt_list, cfg, "episode.json:task")
        elif skills_path is None:
            ep.add_error("EMPTY_PROMPT", "neither skills.jsonl nor episode.json['task'] provides a prompt")

        if steps is not None:
            # Checks 1, 2, 3 on camera frames
            cam_meta_dims: dict[str, tuple[int, int]] = {}
            for cam_spec in info.get("cameras") or []:
                if isinstance(cam_spec, dict) and cam_spec.get("name"):
                    cw, ch = cam_spec.get("width"), cam_spec.get("height")
                    if isinstance(cw, int) and isinstance(ch, int) and cw > 0 and ch > 0:
                        cam_meta_dims[str(cam_spec["name"])] = (cw, ch)

            frames_dict = steps.get("frames") or {}
            cam_metrics: dict[str, Any] = {}
            if not frames_dict:
                ep.add_error("NO_CAMERAS", "episode contains no camera frames")
            else:
                seen_cams_per_ep.append((ep, set(frames_dict.keys())))
                for cam, jpegs in sorted(frames_dict.items()):
                    idxs = _sample_indices(len(jpegs), cfg.sample_frames)
                    rgb_samples: list[np.ndarray] = []
                    resolutions: list[tuple[int, int]] = []
                    corrupt = 0
                    for idx in idxs:
                        arr = decode_jpeg_rgb(jpegs[idx])
                        if arr is None:
                            corrupt += 1
                        else:
                            rgb_samples.append(arr)
                            resolutions.append((arr.shape[1], arr.shape[0]))
                    cm = _check_camera_frames(
                        ep, cam, rgb_samples, resolutions, corrupt, len(idxs), cfg
                    )
                    cm["total_frames"] = len(jpegs)
                    if cam in cam_meta_dims and "resolution" in cm:
                        if tuple(cm["resolution"]) != cam_meta_dims[cam]:
                            ep.add_error(
                                "RAW_META_RESOLUTION_MISMATCH",
                                f"{cam}: decoded {cm['resolution'][0]}x{cm['resolution'][1]} != "
                                f"episode.json {cam_meta_dims[cam][0]}x{cam_meta_dims[cam][1]}",
                            )
                    if "resolution" in cm:
                        seen_res_by_cam.setdefault(cam, []).append((ep, (cm["resolution"][0], cm["resolution"][1])))
                    cam_metrics[cam] = cm
            ep.metrics["cameras"] = cam_metrics

            # Check 6: State / action / gripper sanity
            joints = np.asarray(steps["joints"], dtype=np.float64)
            n = len(joints)
            if steps.get("gripper") is not None:
                grip = np.asarray(steps["gripper"], dtype=np.float64)
            elif steps.get("gripper_width") is not None:
                gw = np.asarray(steps["gripper_width"], dtype=np.float64)
                grip = np.clip((OPEN_M - gw) / (OPEN_M - CLOSED_M), 0.0, 1.0)
            else:
                grip = None
            state = np.column_stack([joints, grip]) if grip is not None and len(grip) == n else joints
            action = np.asarray(steps["action"], dtype=np.float64) if steps.get("action") is not None else None
            is_s1_only = _is_stage1_only_prompt(collected_prompts)
            ep.metrics["telemetry"] = _check_telemetry(ep, state, action, t_arr, is_s1_only, cfg)

        run.episodes.append(ep)

    # Cross-episode resolution & camera-set consistency checks
    res_summary: dict[str, dict[str, int]] = {}
    for cam, pairs in sorted(seen_res_by_cam.items()):
        counts = Counter(res for _, res in pairs)
        res_summary[cam] = {f"{w}x{h}": c for (w, h), c in sorted(counts.items())}
        if len(counts) > 1:
            dominant, _ = counts.most_common(1)[0]
            run.add_dataset_error(
                "RESOLUTION_DRIFT_ACROSS_EPISODES",
                f"{cam}: mixed resolutions across raw episodes {res_summary[cam]} "
                f"(dominant {dominant[0]}x{dominant[1]})",
            )
            for ep_rep, res in pairs:
                if res != dominant:
                    ep_rep.add_error(
                        "RESOLUTION_DRIFT_ACROSS_EPISODES",
                        f"{cam}: {res[0]}x{res[1]} differs from batch dominant {dominant[0]}x{dominant[1]}",
                    )
    run.dataset_metrics["resolutions_by_camera"] = res_summary

    if seen_cams_per_ep:
        cam_set_counts = Counter(frozenset(cs) for _, cs in seen_cams_per_ep)
        if len(cam_set_counts) > 1:
            expected_cams = cam_set_counts.most_common(1)[0][0]
            for ep_rep, cs in seen_cams_per_ep:
                if cs != expected_cams:
                    ep_rep.add_error(
                        "CAMERA_SET_MISMATCH",
                        f"cameras {sorted(cs)} != expected {sorted(expected_cams)}",
                    )

    return run


# ---------------------------------------------------------------------------
# LeRobot v2 Dataset Validator
# ---------------------------------------------------------------------------


def _read_jsonl_strict(path: Path, run: RunReport, code: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        run.add_dataset_error(code, f"missing required metadata file: {path.name}")
        return rows
    for line_no, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            run.add_dataset_error(code, f"{path.name}:{line_no}: invalid JSON ({exc.msg})")
            continue
        if not isinstance(obj, dict):
            run.add_dataset_error(code, f"{path.name}:{line_no}: expected JSON object")
            continue
        rows.append(obj)
    return rows


def _extract_exclude_id(ep_meta: dict[str, Any], ep_idx: int) -> str:
    """Return the episode folder name compatible with scripts/mcap_to_lerobot.py --exclude."""
    source = ep_meta.get("source")
    if isinstance(source, str) and source.strip():
        return source.strip().split("[", 1)[0]
    return f"episode_{ep_idx:06d}"


def _validate_camera_views_json(
    dataset: Path,
    cam_declared_dims: dict[str, tuple[int, int]],
    run: RunReport,
    cfg: QAConfig,
) -> dict[str, Any]:
    """Validate meta/camera_views.json parity against meta/info.json and config/cameras.json."""
    views_path = dataset / "meta" / "camera_views.json"
    repo_views: dict[str, View] = {}
    try:
        repo_views = load_views(cfg.cameras_config)
    except Exception as exc:
        run.add_dataset_warning("CAMERAS_CONFIG_ERROR", f"could not load cameras config: {exc}")

    if not views_path.is_file():
        relevant_repo = {c for c in repo_views if c in cam_declared_dims}
        if relevant_repo:
            run.add_dataset_warning(
                "CAMERA_VIEWS_MISSING",
                f"meta/camera_views.json missing while config/cameras.json defines views for {sorted(relevant_repo)}",
            )
        return {"present": False}

    try:
        data = json.loads(views_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        run.add_dataset_error("CAMERA_VIEWS_INVALID", f"meta/camera_views.json invalid JSON: {exc}")
        return {"present": True, "valid": False}

    if not isinstance(data, dict):
        run.add_dataset_error("CAMERA_VIEWS_INVALID", "meta/camera_views.json must be a JSON object")
        return {"present": True, "valid": False}

    for cam, spec in sorted(data.items()):
        if not isinstance(spec, dict):
            run.add_dataset_error("CAMERA_VIEWS_INVALID", f"meta/camera_views.json[{cam!r}]: expected object")
            continue
        if cam not in cam_declared_dims:
            run.add_dataset_error(
                "CAMERA_VIEWS_UNKNOWN_CAM",
                f"meta/camera_views.json references camera {cam!r} not in meta/info.json",
            )
            continue
        crop = spec.get("crop")
        if not isinstance(crop, list) or len(crop) != 4:
            run.add_dataset_error("CAMERA_VIEWS_INVALID", f"meta/camera_views.json[{cam!r}]: invalid crop {crop!r}")
            continue
        x0, y0, x1, y1 = (float(v) for v in crop)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            run.add_dataset_error("CAMERA_VIEWS_INVALID", f"meta/camera_views.json[{cam!r}]: crop out of bounds {crop}")
            continue
        flipped = bool(spec.get("flipped", False))
        w, h = cam_declared_dims[cam]
        expected_box = list(crop_box(View(cam, (x0, y0, x1, y1), flipped), w, h))
        if spec.get("box_px") != expected_box:
            run.add_dataset_error(
                "CAMERA_VIEWS_BOX_MISMATCH",
                f"meta/camera_views.json[{cam!r}]: box_px={spec.get('box_px')} != expected {expected_box} for {w}x{h}",
            )
        if cam in repo_views:
            rv = repo_views[cam]
            crop_drift = any(abs(a - b) > 1e-6 for a, b in zip((x0, y0, x1, y1), rv.crop))
            if crop_drift or flipped != rv.needs_flip:
                run.add_dataset_error(
                    "CAMERA_VIEWS_CONFIG_DRIFT",
                    f"meta/camera_views.json[{cam!r}] (crop={[x0, y0, x1, y1]}, flipped={flipped}) != "
                    f"config/cameras.json (crop={list(rv.crop)}, needs_flip={rv.needs_flip})",
                )

    return {"present": True, "cameras": sorted(data.keys())}


def validate_lerobot_dir(dataset: Path, cfg: QAConfig) -> RunReport:
    """Validate a converted LeRobot v2 dataset directory."""
    run = RunReport(mode="lerobot", path=str(dataset))
    if not dataset.is_dir():
        run.add_dataset_error("LEROBOT_DIR_NOT_FOUND", f"LeRobot dataset directory not found: {dataset}")
        return run

    meta_dir = dataset / "meta"
    info_path = meta_dir / "info.json"
    if not info_path.is_file():
        run.add_dataset_error("MISSING_INFO_JSON", f"missing {info_path}")
        return run

    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        run.add_dataset_error("INVALID_INFO_JSON", f"invalid meta/info.json: {exc}")
        return run

    fps = info.get("fps")
    fps_f = float(fps) if isinstance(fps, (int, float)) and fps > 0 else None
    chunks_size = int(info.get("chunks_size") or CHUNK_SIZE)
    data_tpl = str(info.get("data_path") or "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    video_tpl = str(info.get("video_path") or "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")

    # Parse camera declarations in meta/info.json
    features = info.get("features") or {}
    cam_declared_dims: dict[str, tuple[int, int]] = {}
    for key, spec in sorted(features.items()):
        if not key.startswith("observation.images."):
            continue
        cam = key.removeprefix("observation.images.")
        shape = spec.get("shape")
        vinfo = spec.get("info") or {}
        if isinstance(shape, list) and len(shape) >= 2:
            sh_h, sh_w = int(shape[0]), int(shape[1])
            cam_declared_dims[cam] = (sh_w, sh_h)
            vw, vh = vinfo.get("video.width"), vinfo.get("video.height")
            if vw is not None and vh is not None and (int(vw), int(vh)) != (sh_w, sh_h):
                run.add_dataset_error(
                    "INFO_JSON_SHAPE_MISMATCH",
                    f"{key}: shape [H={sh_h}, W={sh_w}] != info video.width={vw}, video.height={vh}",
                )
            if cfg.expected_res is not None and (sh_w, sh_h) != cfg.expected_res:
                run.add_dataset_error(
                    "INFO_JSON_RESOLUTION_MISMATCH",
                    f"{key}: declared {sh_w}x{sh_h} != expected {cfg.expected_res[0]}x{cfg.expected_res[1]}",
                )
            elif cfg.expected_res is None and (sh_w, sh_h) != POLICY_SIZE:
                run.add_dataset_warning(
                    "NON_POLICY_RESOLUTION",
                    f"{key}: declared {sh_w}x{sh_h} differs from live policy_image_size "
                    f"{POLICY_SIZE[0]}x{POLICY_SIZE[1]}",
                )
        else:
            run.add_dataset_error("INFO_JSON_INVALID_FEATURE", f"{key}: missing valid shape")

    if not cam_declared_dims:
        run.add_dataset_error("NO_VIDEO_FEATURES", "meta/info.json has no observation.images.* features")

    run.dataset_metrics["fps"] = fps_f
    run.dataset_metrics["declared_cameras"] = {c: [w, h] for c, (w, h) in cam_declared_dims.items()}
    run.dataset_metrics["camera_views"] = _validate_camera_views_json(dataset, cam_declared_dims, run, cfg)

    tasks_rows = _read_jsonl_strict(meta_dir / "tasks.jsonl", run, "INVALID_TASKS_JSONL")
    task_by_idx: dict[int, str] = {}
    for row in tasks_rows:
        if "task_index" in row and isinstance(row.get("task"), str):
            task_by_idx[int(row["task_index"])] = row["task"]

    episodes_rows = _read_jsonl_strict(meta_dir / "episodes.jsonl", run, "INVALID_EPISODES_JSONL")
    if not episodes_rows:
        run.add_dataset_error("NO_EPISODES_FOUND", "meta/episodes.jsonl contains 0 episodes")
        return run

    if isinstance(info.get("total_episodes"), int) and info["total_episodes"] != len(episodes_rows):
        run.add_dataset_error(
            "META_TOTAL_EPISODES_MISMATCH",
            f"meta/info.json total_episodes={info['total_episodes']} != episodes.jsonl rows={len(episodes_rows)}",
        )

    total_parquet_frames = 0
    for ep_meta in episodes_rows:
        ep_idx = int(ep_meta.get("episode_index", len(run.episodes)))
        ep_chunk = ep_idx // chunks_size
        source = ep_meta.get("source")
        ep_id = str(source) if isinstance(source, str) and source.strip() else f"episode_{ep_idx:06d}"
        exclude_id = _extract_exclude_id(ep_meta, ep_idx)
        ep = EpisodeReport(episode_id=ep_id, exclude_id=exclude_id)
        ep.metrics["episode_index"] = ep_idx

        meta_length = ep_meta.get("length")
        ep_tasks = ep_meta.get("tasks") if isinstance(ep_meta.get("tasks"), list) else []

        # Read parquet
        pq_rel = data_tpl.format(episode_chunk=ep_chunk, episode_index=ep_idx)
        pq_path = dataset / pq_rel
        parquet_frames = 0
        cols: dict[str, Any] | None = None
        if not pq_path.is_file():
            ep.add_error("MISSING_PARQUET", f"missing parquet file: {pq_rel}")
        else:
            try:
                cols = read_parquet_columns(pq_path)
                first_col = next(iter(cols.values()), [])
                parquet_frames = len(first_col)
                total_parquet_frames += parquet_frames
            except Exception as exc:
                ep.add_error("PARQUET_READ_ERROR", f"failed to read {pq_rel}: {exc}")

        if meta_length is not None and cols is not None and int(meta_length) != parquet_frames:
            ep.add_error(
                "META_LENGTH_MISMATCH",
                f"episodes.jsonl length={meta_length} != parquet rows={parquet_frames}",
            )

        effective_frames = parquet_frames if cols is not None else int(meta_length or 0)
        ep.metrics.update(_check_duration(ep, effective_frames, fps_f, cfg))

        # Check 5: Prompt canonicality & task_index linkage
        prompt_pairs: list[tuple[int | None, str]] = [(None, t) for t in ep_tasks]
        if cols is not None and "task_index" in cols and cols["task_index"]:
            uniq_tidx = sorted({int(v) for v in cols["task_index"]})
            ep.metrics["task_indices"] = uniq_tidx
            for tidx in uniq_tidx:
                if tidx not in task_by_idx:
                    ep.add_error("UNKNOWN_TASK_INDEX", f"parquet task_index={tidx} not found in meta/tasks.jsonl")
                elif not ep_tasks:
                    prompt_pairs.append((None, task_by_idx[tidx]))
        if not prompt_pairs:
            ep.add_error("EMPTY_PROMPT", "episode has no task prompt in meta/episodes.jsonl or meta/tasks.jsonl")
        else:
            ep.metrics["prompts"] = _check_prompts_canonicality(ep, prompt_pairs, cfg, "meta/tasks")

        prompt_strings = [p for _, p in prompt_pairs if isinstance(p, str)]
        is_s1_only = _is_stage1_only_prompt(prompt_strings)

        # Check 6: Telemetry from parquet
        if cols is not None:
            if "observation.state" not in cols:
                ep.add_error("MISSING_STATE_COLUMN", "parquet missing observation.state column")
            else:
                state_arr = np.asarray(cols["observation.state"], dtype=np.float64)
                action_arr = (
                    np.asarray(cols["action"], dtype=np.float64) if "action" in cols else None
                )
                ts_arr = (
                    np.asarray(cols["timestamp"], dtype=np.float64) if "timestamp" in cols else None
                )
                ep.metrics["telemetry"] = _check_telemetry(ep, state_arr, action_arr, ts_arr, is_s1_only, cfg)

        # Checks 1, 2, 3, and parquet-vs-video frame-count parity
        cam_metrics: dict[str, Any] = {}
        for cam, declared_wh in sorted(cam_declared_dims.items()):
            vkey = f"observation.images.{cam}"
            vid_rel = video_tpl.format(episode_chunk=ep_chunk, video_key=vkey, episode_index=ep_idx)
            vid_path = dataset / vid_rel
            if not vid_path.is_file() or vid_path.stat().st_size == 0:
                ep.add_error("MISSING_VIDEO", f"{cam}: missing or empty video {vid_rel}")
                cam_metrics[cam] = {"present": False}
                continue
            try:
                vdata = read_video_info_and_samples(vid_path, sample_frames=cfg.sample_frames)
            except Exception as exc:
                ep.add_error("VIDEO_READ_ERROR", f"{cam}: failed to decode {vid_rel}: {exc}")
                cam_metrics[cam] = {"present": True, "decode_error": str(exc)}
                continue

            cm = _check_camera_frames(
                ep,
                cam,
                vdata["samples"],
                vdata["sample_resolutions"],
                corrupt_count=0,
                total_sampled_attempts=len(vdata["samples"]),
                cfg=cfg,
                expected_res=cfg.expected_res,
            )
            cm["video_frames"] = int(vdata["frame_count"])
            cm["video_backend"] = vdata["backend"]

            actual_wh = (int(vdata["width"]), int(vdata["height"]))
            if actual_wh != declared_wh:
                ep.add_error(
                    "VIDEO_META_RESOLUTION_MISMATCH",
                    f"{cam}: video {actual_wh[0]}x{actual_wh[1]} != meta/info.json {declared_wh[0]}x{declared_wh[1]}",
                )

            if cols is not None and abs(int(vdata["frame_count"]) - parquet_frames) > cfg.frame_count_tol:
                ep.add_error(
                    "PARQUET_VIDEO_FRAME_MISMATCH",
                    f"{cam}: video has {vdata['frame_count']} frames != parquet {parquet_frames} rows "
                    f"(tol={cfg.frame_count_tol})",
                )
            cam_metrics[cam] = cm

        ep.metrics["cameras"] = cam_metrics
        run.episodes.append(ep)

    if isinstance(info.get("total_frames"), int) and info["total_frames"] != total_parquet_frames:
        run.add_dataset_error(
            "META_TOTAL_FRAMES_MISMATCH",
            f"meta/info.json total_frames={info['total_frames']} != sum(parquet rows)={total_parquet_frames}",
        )

    return run


# ---------------------------------------------------------------------------
# Report Formatting & Outputs
# ---------------------------------------------------------------------------


def collect_excluded_ids(runs: list[RunReport], include_warnings: bool = False) -> list[str]:
    """Unique sorted episode IDs to exclude, formatted for `mcap_to_lerobot.py --exclude`."""
    excluded: set[str] = set()
    for run in runs:
        for ep in run.episodes:
            if ep.status == "FAIL" or (include_warnings and ep.status == "WARN"):
                excluded.add(ep.exclude_id)
    return sorted(excluded)


def build_json_report(runs: list[RunReport], cfg: QAConfig, strict: bool, fail_on_warn: bool = False) -> dict[str, Any]:
    total = sum(len(r.episodes) for r in runs)
    passed = sum(1 for r in runs for e in r.episodes if e.status == "PASS")
    warned = sum(1 for r in runs for e in r.episodes if e.status == "WARN")
    failed = sum(1 for r in runs for e in r.episodes if e.status == "FAIL")
    ds_errors = sum(len(r.dataset_errors) for r in runs)
    ds_warnings = sum(len(r.dataset_warnings) for r in runs)
    excluded = collect_excluded_ids(runs, include_warnings=cfg.exclude_warnings)
    overall_ok = (failed == 0 and ds_errors == 0) and (not fail_on_warn or (warned == 0 and ds_warnings == 0))
    return {
        "tool": "qa_episodes",
        "version": "1.0",
        "overall_passed": overall_ok,
        "strict": strict,
        "thresholds": {
            "clip_v_thresh": cfg.clip_v_thresh,
            "clip_s_thresh": cfg.clip_s_thresh,
            "warn_clip_ratio": cfg.warn_clip_ratio,
            "max_clip_ratio": cfg.max_clip_ratio,
            "max_clipped_frame_rate": cfg.max_clipped_frame_rate,
            "torn_abs_thresh": cfg.torn_abs_thresh,
            "torn_mult_thresh": cfg.torn_mult_thresh,
            "warn_torn_frame_rate": cfg.warn_torn_frame_rate,
            "max_torn_frame_rate": cfg.max_torn_frame_rate,
            "max_torn_row_rate": cfg.max_torn_row_rate,
            "expected_res": list(cfg.expected_res) if cfg.expected_res else None,
            "expected_aspect": cfg.expected_aspect,
            "aspect_tol": cfg.aspect_tol,
            "max_duration_s": cfg.max_duration_s,
            "min_duration_s": cfg.min_duration_s,
            "min_frames": cfg.min_frames,
            "skill_time_tol_s": cfg.skill_time_tol_s,
            "joint_limits_mode": cfg.joint_limits_mode,
            "joint_limit_tol_rad": cfg.joint_limit_tol_rad,
            "min_joint_motion_rad": cfg.min_joint_motion_rad,
            "min_gripper_motion": cfg.min_gripper_motion,
            "frame_count_tol": cfg.frame_count_tol,
            "sample_frames": cfg.sample_frames,
        },
        "summary": {
            "total_episodes": total,
            "passed": passed,
            "warned": warned,
            "failed": failed,
            "dataset_errors": ds_errors,
            "dataset_warnings": ds_warnings,
            "excluded_ids": excluded,
        },
        "runs": [r.to_dict() for r in runs],
    }


def format_summary_table(runs: list[RunReport], excluded_ids: list[str]) -> str:
    lines: list[str] = []
    for run in runs:
        lines.append(f"=== QA Report: {run.mode} ({run.path}) ===")
        for err in run.dataset_errors:
            lines.append(f"  [DATASET FAIL] {err.code}: {err.message}")
        for warn in run.dataset_warnings:
            lines.append(f"  [DATASET WARN] {warn.code}: {warn.message}")

        if run.episodes:
            header = (
                f"{'Episode':<24} {'Status':<6} {'Dur(s)':>7} {'Frames':>6} "
                f"{'Clip%':>6} {'Torn%':>6} {'Resolutions':<26} Issues"
            )
            lines.append(header)
            lines.append("-" * len(header) + "-" * 24)
            for ep in run.episodes:
                dur = ep.metrics.get("duration_s")
                dur_s = f"{dur:7.1f}" if isinstance(dur, (int, float)) else f"{'-':>7}"
                frames = ep.metrics.get("frame_count")
                fr_s = f"{frames:6d}" if isinstance(frames, int) else f"{'-':>6}"
                cams = ep.metrics.get("cameras") or {}
                clip_vals = [c["max_clip_ratio"] for c in cams.values() if "max_clip_ratio" in c]
                torn_vals = [c["torn_frame_rate"] for c in cams.values() if "torn_frame_rate" in c]
                clip_s = f"{max(clip_vals) * 100:5.1f}%" if clip_vals else f"{'-':>6}"
                torn_s = f"{max(torn_vals) * 100:5.1f}%" if torn_vals else f"{'-':>6}"
                res_parts = [
                    f"{cam}:{c['resolution'][0]}x{c['resolution'][1]}"
                    for cam, c in sorted(cams.items())
                    if "resolution" in c
                ]
                res_s = ",".join(res_parts) or "-"
                issue_codes = [e.code for e in ep.errors] + [f"w:{w.code}" for w in ep.warnings]
                iss_s = ", ".join(issue_codes) if issue_codes else "-"
                ep_label = ep.episode_id if len(ep.episode_id) <= 24 else ep.episode_id[:21] + "..."
                res_label = res_s if len(res_s) <= 26 else res_s[:23] + "..."
                lines.append(
                    f"{ep_label:<24} {ep.status:<6} {dur_s} {fr_s} {clip_s} {torn_s} {res_label:<26} {iss_s}"
                )
            lines.append("-" * (len(header) + 24))
            for ep in run.episodes:
                for e in ep.errors:
                    lines.append(f"  FAIL [{ep.episode_id}] {e.code}: {e.message}")
                for w in ep.warnings:
                    lines.append(f"  WARN [{ep.episode_id}] {w.code}: {w.message}")

    total = sum(len(r.episodes) for r in runs)
    passed = sum(1 for r in runs for e in r.episodes if e.status == "PASS")
    warned = sum(1 for r in runs for e in r.episodes if e.status == "WARN")
    failed = sum(1 for r in runs for e in r.episodes if e.status == "FAIL")
    ds_err = sum(len(r.dataset_errors) for r in runs)
    lines.append(
        f"Summary: {total} episodes | {passed} PASS | {warned} WARN | {failed} FAIL "
        f"| {ds_err} dataset error(s) | {len(excluded_ids)} excluded"
    )
    return "\n".join(lines)


def write_exclude_file(path: Path, excluded_ids: list[str]) -> None:
    """Write one episode folder name per line (exact format for mcap_to_lerobot.py --exclude)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(f"{name}\n" for name in excluded_ids)
    path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="qa_episodes.py",
        description="Pre-training QA validator for raw MCAP episodes and converted LeRobot v2 datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    inputs = p.add_argument_group("Inputs (provide --raw-dir and/or --lerobot-dir)")
    inputs.add_argument("--raw-dir", type=Path, help="Raw MCAP episode directory (or single episode folder)")
    inputs.add_argument("--lerobot-dir", type=Path, help="Converted LeRobot v2 dataset directory")
    inputs.add_argument(
        "--skill-logs",
        type=Path,
        help="Optional directory of <episode_id>.skills.jsonl files (matches mcap_to_lerobot.py --skill-logs)",
    )
    inputs.add_argument(
        "--cameras-config",
        type=Path,
        help="Path to cameras.json for meta/camera_views.json parity check (default: config/cameras.json)",
    )

    outputs = p.add_argument_group("Outputs & Exit Behaviour")
    outputs.add_argument("--output-json", type=Path, help="Write structured JSON QA report to this path")
    outputs.add_argument(
        "--exclude-out",
        type=Path,
        help="Write failed episode folder names (one per line) for `scripts/mcap_to_lerobot.py --exclude`",
    )
    outputs.add_argument("--exclude-warnings", action="store_true", help="Also include WARN episodes in --exclude-out")
    outputs.add_argument("--strict", action="store_true", help="Exit with code 1 if any episode or dataset check fails")
    outputs.add_argument(
        "--fail-on-warn",
        action="store_true",
        help="With --strict, also exit with code 1 if any warnings are emitted",
    )
    outputs.add_argument(
        "--sample-frames",
        type=int,
        default=30,
        help="Frames to uniformly sample per camera per episode (0 = check every frame)",
    )

    c1 = p.add_argument_group("Check 1: Highlight Overexposure / Clipping")
    c1.add_argument("--clip-v-thresh", type=int, default=248, help="HSV Value threshold (0..255)")
    c1.add_argument("--clip-s-thresh", type=int, default=25, help="HSV Saturation threshold (0..255)")
    c1.add_argument("--warn-clip-ratio", type=float, default=0.20, help="Warn when mean clipped pixel ratio exceeds this")
    c1.add_argument("--max-clip-ratio", type=float, default=0.25, help="Fail when clipped pixel ratio exceeds this")
    c1.add_argument(
        "--max-clipped-frame-rate",
        type=float,
        default=0.15,
        help="Fail when fraction of sampled frames exceeding --max-clip-ratio exceeds this",
    )

    c2 = p.add_argument_group("Check 2: GigE Torn-Row Rate")
    c2.add_argument("--torn-abs-thresh", type=float, default=14.0, help="detect_torn_rows abs_thresh")
    c2.add_argument("--torn-mult-thresh", type=float, default=5.0, help="detect_torn_rows mult_thresh")
    c2.add_argument("--min-torn-rows-per-frame", type=int, default=2, help="Min torn rows to count a frame as torn")
    c2.add_argument("--warn-torn-frame-rate", type=float, default=0.02, help="Warn when torn frame rate exceeds this")
    c2.add_argument("--max-torn-frame-rate", type=float, default=0.10, help="Fail when torn frame rate exceeds this")
    c2.add_argument("--max-torn-row-rate", type=float, default=0.02, help="Fail when mean torn row fraction exceeds this")
    c2.add_argument("--max-corrupt-frame-rate", type=float, default=0.05, help="Fail when undecodable JPEG rate exceeds this")

    c3 = p.add_argument_group("Check 3: Camera Resolution & Aspect Consistency")
    c3.add_argument("--expected-res", type=str, default=None, help="Enforce exact WxH resolution (e.g. 1024x768 or 640x480)")
    c3.add_argument("--expected-aspect", type=str, default="4:3", help="Expected aspect ratio (e.g. 4:3, 1.333, or 'any')")
    c3.add_argument("--aspect-tol", type=float, default=0.02, help="Allowed aspect ratio deviation")

    c4 = p.add_argument_group("Check 4: Flora Duration Limit & Minimum Length")
    c4.add_argument("--max-duration-s", type=float, default=FLORA_MAX_S, help="Max episode duration in seconds (Flora limit)")
    c4.add_argument("--min-duration-s", type=float, default=1.5, help="Minimum usable episode duration in seconds")
    c4.add_argument("--min-frames", type=int, default=5, help="Minimum frame count per episode")
    c4.add_argument("--fail-on-failed-outcome", action="store_true", help="Fail episodes whose episode.json outcome is failed/discard")

    c5 = p.add_argument_group("Check 5: skills.jsonl & Prompt Canonicality")
    c5.add_argument("--skill-time-tol-s", type=float, default=2.0, help="Tolerance (s) for skill timestamps vs MCAP clock")
    c5.add_argument("--require-skills", action="store_true", help="Fail raw episodes missing skills.jsonl")
    c5.add_argument("--strict-prompts", action="store_true", help="Treat non-canonical prompts as FAIL instead of WARN")

    c6 = p.add_argument_group("Check 6: State / Action / Gripper Sanity & Frame Parity")
    c6.add_argument(
        "--joint-limits-mode",
        choices=("ur12e", "symmetric", "off"),
        default="ur12e",
        help="Joint range check mode (ur12e uses forgis.fk.JOINT_LIMITS_RAD)",
    )
    c6.add_argument("--joint-limit-tol-rad", type=float, default=0.05, help="Tolerance around UR12e joint limits (rad)")
    c6.add_argument("--max-abs-joint-rad", type=float, default=round(2.0 * math.pi + 0.1, 4), help="Max |q| in symmetric mode")
    c6.add_argument("--min-joint-motion-rad", type=float, default=0.02, help="Min peak-to-peak joint motion (rad)")
    c6.add_argument("--max-joint-step-rad", type=float, default=1.5, help="Warn if single-step joint jump exceeds this (rad)")
    c6.add_argument("--min-gripper-motion", type=float, default=0.05, help="Min gripper ptp range (0..1) for non-stage-1 episodes")
    c6.add_argument("--allow-flat-gripper", action="store_true", help="Downgrade flat gripper from FAIL to WARN")
    c6.add_argument("--require-gripper-motion", action="store_true", help="Also require gripper motion on stage-1 episodes")
    c6.add_argument("--frame-count-tol", type=int, default=0, help="Allowed |video_frames - parquet_rows| mismatch in LeRobot v2")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.raw_dir is None and args.lerobot_dir is None:
        parser.error("Provide at least one of --raw-dir or --lerobot-dir")

    try:
        expected_res = parse_resolution(args.expected_res) if args.expected_res else None
        expected_aspect = parse_aspect(args.expected_aspect)
    except ValueError as exc:
        parser.error(str(exc))

    cfg = QAConfig(
        clip_v_thresh=args.clip_v_thresh,
        clip_s_thresh=args.clip_s_thresh,
        warn_clip_ratio=args.warn_clip_ratio,
        max_clip_ratio=args.max_clip_ratio,
        max_clipped_frame_rate=args.max_clipped_frame_rate,
        torn_abs_thresh=args.torn_abs_thresh,
        torn_mult_thresh=args.torn_mult_thresh,
        min_torn_rows_per_frame=args.min_torn_rows_per_frame,
        warn_torn_frame_rate=args.warn_torn_frame_rate,
        max_torn_frame_rate=args.max_torn_frame_rate,
        max_torn_row_rate=args.max_torn_row_rate,
        max_corrupt_frame_rate=args.max_corrupt_frame_rate,
        expected_res=expected_res,
        expected_aspect=expected_aspect,
        aspect_tol=args.aspect_tol,
        cameras_config=args.cameras_config,
        max_duration_s=args.max_duration_s,
        min_duration_s=args.min_duration_s,
        min_frames=args.min_frames,
        skill_time_tol_s=args.skill_time_tol_s,
        require_skills=args.require_skills,
        strict_prompts=args.strict_prompts,
        joint_limits_mode=args.joint_limits_mode,
        joint_limit_tol_rad=args.joint_limit_tol_rad,
        max_abs_joint_rad=args.max_abs_joint_rad,
        min_joint_motion_rad=args.min_joint_motion_rad,
        max_joint_step_rad=args.max_joint_step_rad,
        min_gripper_motion=args.min_gripper_motion,
        allow_flat_gripper=args.allow_flat_gripper,
        require_gripper_motion=args.require_gripper_motion,
        frame_count_tol=args.frame_count_tol,
        sample_frames=args.sample_frames,
        fail_on_failed_outcome=args.fail_on_failed_outcome,
        exclude_warnings=args.exclude_warnings,
    )

    runs: list[RunReport] = []
    if args.raw_dir is not None:
        runs.append(validate_raw_dir(args.raw_dir, cfg, skill_logs=args.skill_logs))
    if args.lerobot_dir is not None:
        runs.append(validate_lerobot_dir(args.lerobot_dir, cfg))

    excluded_ids = collect_excluded_ids(runs, include_warnings=cfg.exclude_warnings)
    report = build_json_report(runs, cfg, strict=args.strict, fail_on_warn=args.fail_on_warn)

    print(format_summary_table(runs, excluded_ids))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.exclude_out is not None:
        write_exclude_file(args.exclude_out, excluded_ids)

    if args.strict and not report["overall_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
