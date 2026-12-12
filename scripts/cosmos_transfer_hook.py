#!/usr/bin/env python3
"""Cosmos Transfer 2.5 data-augmentation hook for PR #1's scripts/pipeline.sh.

Reads a GR00T-flavoured LeRobot v2 dataset produced by scripts/mcap_to_lerobot.py
(default: <work>/dataset) and writes a standalone, schema-identical LeRobot v2
dataset to $TRANSFER_DATASET (default: <work>/transfer_dataset), ready for
scripts/pipeline.sh step 6 (gr00t/data/stats.py + launch_finetune.py --dataset-path).

Key design points (verified against origin/pr-1 and nvidia-cosmos/cosmos-transfer2.5):
  - pipeline.sh contract: invoked as `$TRANSFER_CMD "$WORK"` after `<work>/dataset`
    is created, then `pipeline.sh` appends `$TRANSFER_DATASET` (colon-separated) to
    `DATASETS` for `gr00t/data/stats.py` and `launch_finetune.py`.
  - Schema parity: identical `meta/tasks.jsonl` and `meta/modality.json`; Parquet
    columns/dtypes/timestamps/task_index preserved with contiguous `episode_index`
    and `index`; `meta/info.json`, `meta/episodes.jsonl` (+ optional
    `meta/episodes_stats.jsonl` & `meta/flora_captions.jsonl`) updated accurately.
    Cameras not selected for transfer (e.g. `cam1`/`front` when `--cameras wrist`)
    are copied verbatim so GR00T's `config/groot/ur12e_config.py` always sees all
    required video modalities.
  - Official Cosmos Transfer 2.5 CLI/JSON contract:
      * Strict Pydantic `InferenceArguments` (`extra="forbid"`): `output_dir` is
        passed via CLI `-o` (never inside JSON); `resolution` is `"480"` or `"720"`;
        `guidance` is int `0..7`; `edge/distilled` uses `num_steps=4`, edge-only
        control, and `COSMOS_EXPERIMENTAL_CHECKPOINTS=1`; base multi-control
        (`edge+vis`) uses `--model=edge` with both `edge` and `vis` blocks.
      * Chunking: episodes longer than 93 frames are split into exact <=93-frame
        chunks via ffmpeg `trim=start_frame=...` (essential for `edge/distilled`,
        which is not trained for autoregressive >93-frame rollout) and stitched
        back to the exact source frame count & fps with zero drift.
  - Modes:
      * `--dry-run`: zero GPU/network/filesystem side effects; prints planned chunks,
        JSON specs, and exact Cosmos Transfer CLI commands.
      * `--benchmark-one-clip`: runs a single <=93-frame clip, reports exact
        `sec/chunk` and extrapolated wall-clock hours for 1-cam, 2-cam, and a
        50-chunk budget, then exits cleanly without writing `$TRANSFER_DATASET`.
      * `--backend mock`: deterministic ffmpeg tint transform for GPU-free
        end-to-end testing of chunking, stitching, caching, metadata & edge-IoU.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

MAX_DISTILLED_FRAMES = 93
DEFAULT_CHUNK_FRAMES = 93
DEFAULT_SEED = 2025
DEFAULT_GUIDANCE = 3
DEFAULT_EDGE_WEIGHT = 1.0
DEFAULT_MULTICONTROL_EDGE_WEIGHT = 0.7
DEFAULT_MULTICONTROL_VIS_WEIGHT = 0.3
VALID_THRESHOLDS = ("very_low", "low", "medium", "high", "very_high")
VALID_MODELS = ("edge/distilled", "edge", "vis", "edge+vis")

# Appearance-only randomization prompts tailored to Challenge 3 switchgear kitting.
# Lighting, reflections, shadows, and surface wear vary while explicitly preserving
# terminal block colors (blue, black, beige), physical defect geometry, and arm pose.
DEFAULT_PROMPTS: tuple[str, ...] = (
    (
        "Photorealistic industrial robot workbench under cool post-sunset overhead LED lighting "
        "with subtle specular reflections on the silver UR12e arm, black Robotiq gripper, and matte "
        "grey source bin, preserving the exact colors, shapes, and fine mechanical details of all "
        "blue, black, and beige DIN-rail terminal blocks."
    ),
    (
        "Photorealistic robotics kitting cell lit by warm late-afternoon overhead workshop lamps "
        "casting soft directional shadows across the grey source bin, green kit tray, and blue "
        "reject bin, preserving the exact terminal block colors, geometry, defects, and robot pose."
    ),
    (
        "Photorealistic factory inspection station under bright diffused canopy studio illumination "
        "with crisp highlights on metallic fasteners and lightly scuffed grey plastic bin walls, "
        "keeping every terminal block color, outline, and gripper position strictly unchanged."
    ),
    (
        "Photorealistic dim evening warehouse bench under fluorescent tube lighting with mild "
        "camera sensor grain and realistic matte shadows inside the switchgear kitting bins, "
        "preserving exact terminal block colors, housings, screws, and robot kinematics."
    ),
)

DEFAULT_NEGATIVE_PROMPT = (
    "cartoon, CGI, animation, changed object color, recolored blocks, altered block shape, "
    "missing screws or snapped parts hallucinated, warped gripper, blurry geometry, flickering, "
    "text overlay, subtitles, watermark"
)


class TransferError(RuntimeError):
    """Raised when video processing, frame validation, or transfer execution fails."""


class FrameMismatchError(TransferError):
    """Raised when a chunk or stitched output video does not match expected frame count."""


class DefectSurvivalError(TransferError):
    """Raised when transferred video fails structural edge-IoU or frame integrity checks."""


@dataclass(frozen=True)
class ChunkTask:
    """One <=chunk_frames video slice to be processed by Cosmos Transfer."""

    name: str
    source_episode_index: int
    output_episode_index: int
    copy_index: int
    camera_key: str
    chunk_index: int
    start_frame: int
    end_frame: int
    expected_frames: int
    fps: float
    width: int
    height: int
    prompt: str
    seed: int
    source_video_path: Path

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame


@dataclass(frozen=True)
class EpisodeCopyPlan:
    """Planned augmented output episode (one source episode x one copy index)."""

    output_episode_index: int
    source_episode_index: int
    copy_index: int
    length: int
    tasks: list[str]
    source_label: str
    oversampled: bool
    prompt: str
    seed: int
    selected_camera_keys: tuple[str, ...]
    all_camera_keys: tuple[str, ...]
    chunks_by_camera: dict[str, list[ChunkTask]] = field(default_factory=dict)


@dataclass(frozen=True)
class TransferConfig:
    """Resolved runtime configuration for the Cosmos Transfer 2.5 hook."""

    input_dataset: Path
    output_dataset: Path
    work_dir: Path | None = None
    cache_dir: Path | None = None
    use_cache: bool = True
    cameras: tuple[str, ...] = ("wrist",)
    copies: int = 1
    max_episodes: int | None = None
    max_chunks: int | None = None
    filter_task: str | None = None
    oversample_pattern: str | None = None
    oversample_factor: int = 2
    model: str = "edge/distilled"
    resolution: str = "720"
    num_steps: int | None = None
    guidance: int = DEFAULT_GUIDANCE
    edge_weight: float | None = None
    vis_weight: float | None = None
    edge_threshold: str = "medium"
    blur_strength: str = "medium"
    chunk_frames: int = DEFAULT_CHUNK_FRAMES
    disable_guardrails: bool = False
    seed: int = DEFAULT_SEED
    prompt_template: str | None = None
    prompts: tuple[str, ...] = DEFAULT_PROMPTS
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    transfer_dir: Path = Path("~/cosmos-transfer2.5").expanduser()
    transfer_venv: Path | None = None
    runner_cmd: tuple[str, ...] | None = None
    num_gpus: int = 1
    master_port: int = 12341
    batch_size: int = 0
    backend: str = "cosmos"
    dry_run: bool = False
    benchmark_one_clip: bool = False
    benchmark_dir: Path | None = None
    report_path: Path | None = None
    on_mismatch: str = "fail"
    check_defect_survival: bool = False
    min_edge_iou: float = 0.25
    check_samples: int = 5
    ffmpeg_bin: str | None = None
    ffprobe_bin: str | None = None

    def resolved_num_steps(self) -> int:
        if self.num_steps is not None:
            return self.num_steps
        return 4 if self.is_distilled else 35

    @property
    def is_distilled(self) -> bool:
        return self.model.endswith("/distilled")

    @property
    def cli_model_arg(self) -> str:
        # Base multicontrol uses `--model=edge` while populating both `edge` and `vis`
        # in the JSON spec; Control2WorldInference auto-loads the multicontrol model
        # whenever len(batch_hint_keys) > 1.
        if self.model == "edge+vis":
            return "edge"
        return self.model

    def resolved_controls(self) -> dict[str, dict[str, Any]]:
        """Return exact InferenceArguments control blocks (`edge` / `vis`)."""
        if self.model == "edge/distilled":
            if self.vis_weight is not None and self.vis_weight > 0:
                raise ValueError(
                    "edge/distilled only has a distilled edge checkpoint in nvidia-cosmos/cosmos-transfer2.5; "
                    "do not combine with --vis-weight > 0. Use --model edge+vis (base multicontrol) instead."
                )
            ew = DEFAULT_EDGE_WEIGHT if self.edge_weight is None else self.edge_weight
            _validate_weight("edge_weight", ew)
            return {
                "edge": {
                    "control_weight": round(float(ew), 4),
                    "preset_edge_threshold": self.edge_threshold,
                }
            }

        if self.model == "edge":
            ew = DEFAULT_EDGE_WEIGHT if self.edge_weight is None else self.edge_weight
            _validate_weight("edge_weight", ew)
            controls: dict[str, dict[str, Any]] = {
                "edge": {
                    "control_weight": round(float(ew), 4),
                    "preset_edge_threshold": self.edge_threshold,
                }
            }
            if self.vis_weight is not None and self.vis_weight > 0:
                _validate_weight("vis_weight", self.vis_weight)
                controls["vis"] = {
                    "control_weight": round(float(self.vis_weight), 4),
                    "preset_blur_strength": self.blur_strength,
                }
            return controls

        if self.model == "vis":
            vw = DEFAULT_EDGE_WEIGHT if self.vis_weight is None else self.vis_weight
            _validate_weight("vis_weight", vw)
            controls = {
                "vis": {
                    "control_weight": round(float(vw), 4),
                    "preset_blur_strength": self.blur_strength,
                }
            }
            if self.edge_weight is not None and self.edge_weight > 0:
                _validate_weight("edge_weight", self.edge_weight)
                controls["edge"] = {
                    "control_weight": round(float(self.edge_weight), 4),
                    "preset_edge_threshold": self.edge_threshold,
                }
            return controls

        if self.model == "edge+vis":
            ew = DEFAULT_MULTICONTROL_EDGE_WEIGHT if self.edge_weight is None else self.edge_weight
            vw = DEFAULT_MULTICONTROL_VIS_WEIGHT if self.vis_weight is None else self.vis_weight
            _validate_weight("edge_weight", ew)
            _validate_weight("vis_weight", vw)
            return {
                "edge": {
                    "control_weight": round(float(ew), 4),
                    "preset_edge_threshold": self.edge_threshold,
                },
                "vis": {
                    "control_weight": round(float(vw), 4),
                    "preset_blur_strength": self.blur_strength,
                },
            }

        raise ValueError(f"Unsupported model {self.model!r}; expected one of {VALID_MODELS}")

    def validate(self) -> None:
        if self.model not in VALID_MODELS:
            raise ValueError(f"Unsupported model {self.model!r}; expected one of {VALID_MODELS}")
        if self.resolution not in ("480", "720"):
            raise ValueError(f"Unsupported resolution {self.resolution!r}; expected '480' or '720'")
        if self.copies < 1:
            raise ValueError(f"--copies must be >= 1, got {self.copies}")
        if self.oversample_factor < 1:
            raise ValueError(f"--oversample-factor must be >= 1, got {self.oversample_factor}")
        if self.chunk_frames < 1:
            raise ValueError(f"--chunk-frames must be >= 1, got {self.chunk_frames}")
        if self.is_distilled and self.chunk_frames > MAX_DISTILLED_FRAMES:
            raise ValueError(
                f"edge/distilled requires --chunk-frames <= {MAX_DISTILLED_FRAMES} "
                f"(got {self.chunk_frames}); distilled model is not trained for >93-frame rollout."
            )
        if not (0 <= self.guidance <= 7):
            raise ValueError(f"--guidance must be an integer in [0, 7], got {self.guidance}")
        if self.edge_threshold not in VALID_THRESHOLDS:
            raise ValueError(f"Invalid --edge-threshold {self.edge_threshold!r}")
        if self.blur_strength not in VALID_THRESHOLDS:
            raise ValueError(f"Invalid --blur-strength {self.blur_strength!r}")
        if self.num_gpus < 1:
            raise ValueError(f"--num-gpus must be >= 1, got {self.num_gpus}")
        if self.backend not in ("cosmos", "mock"):
            raise ValueError(f"Unsupported --backend {self.backend!r}")
        if self.on_mismatch not in ("fail", "drop"):
            raise ValueError(f"Unsupported --on-mismatch {self.on_mismatch!r}")
        if not (0.0 <= self.min_edge_iou <= 1.0):
            raise ValueError(f"--min-edge-iou must be in [0, 1], got {self.min_edge_iou}")
        if self.resolved_num_steps() < 1:
            raise ValueError(f"--num-steps must be >= 1, got {self.resolved_num_steps()}")
        # Validate control combination early
        self.resolved_controls()


def _validate_weight(name: str, value: float) -> None:
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value}")


def normalize_resolution(raw: str) -> str:
    """Normalize '720p'/'720' -> '720' and '480p'/'480' -> '480'."""
    val = str(raw).strip().lower()
    if val.endswith("p"):
        val = val[:-1]
    if val not in ("480", "720"):
        raise ValueError(f"Unsupported resolution {raw!r}; expected 480 or 720")
    return val


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _path_overlaps(a: Path, b: Path) -> bool:
    ra, rb = a.resolve(), b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def load_dataset_metadata(dataset_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load (info, episodes, tasks, modality) from a GR00T LeRobot v2 dataset."""
    meta = dataset_dir / "meta"
    info_path = meta / "info.json"
    episodes_path = meta / "episodes.jsonl"
    tasks_path = meta / "tasks.jsonl"
    modality_path = meta / "modality.json"
    for p in (info_path, episodes_path, tasks_path, modality_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required LeRobot v2 metadata file: {p}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    episodes = read_jsonl(episodes_path)
    tasks = read_jsonl(tasks_path)
    modality = json.loads(modality_path.read_text(encoding="utf-8"))
    return info, episodes, tasks, modality


def discover_video_features(info: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return sorted {video_key: feature_dict} for all video features in info.json."""
    features = info.get("features") or {}
    videos = {k: v for k, v in features.items() if isinstance(v, dict) and v.get("dtype") == "video"}
    return dict(sorted(videos.items()))


def resolve_camera_keys(
    requested: tuple[str, ...],
    info: dict[str, Any],
    modality: dict[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve CLI camera names (e.g. 'wrist', 'front', 'cam2', 'observation.images.cam2', 'all')
    to canonical video keys in info.json.

    Returns (selected_video_keys, all_video_keys).
    """
    video_features = discover_video_features(info)
    if not video_features:
        raise ValueError("Dataset meta/info.json defines no video features (dtype=='video')")
    all_keys = tuple(video_features.keys())

    alias_to_key: dict[str, str] = {}
    for key in all_keys:
        alias_to_key[key] = key
        if key.startswith("observation.images."):
            short = key.removeprefix("observation.images.")
            alias_to_key[short] = key
    for mod_name, spec in (modality.get("video") or {}).items():
        orig = spec.get("original_key") if isinstance(spec, dict) else None
        if orig in video_features:
            alias_to_key[mod_name] = orig

    tokens: list[str] = []
    for item in requested:
        for part in item.split(","):
            tok = part.strip()
            if tok:
                tokens.append(tok)
    if not tokens:
        raise ValueError("No cameras specified")

    if any(tok.lower() == "all" for tok in tokens):
        return all_keys, all_keys

    selected: list[str] = []
    for tok in tokens:
        if tok in alias_to_key:
            resolved = alias_to_key[tok]
            if resolved not in selected:
                selected.append(resolved)
        else:
            valid = sorted(alias_to_key.keys())
            raise ValueError(f"Unknown camera {tok!r}; available cameras/aliases: {valid}")
    return tuple(selected), all_keys


def dataset_parquet_path(dataset_dir: Path, info: dict[str, Any], episode_index: int) -> Path:
    chunks_size = int(info.get("chunks_size", 1000))
    chunk = episode_index // chunks_size
    template = info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    rel = template.format(episode_chunk=chunk, episode_index=episode_index)
    return dataset_dir / rel


def dataset_video_path(dataset_dir: Path, info: dict[str, Any], video_key: str, episode_index: int) -> Path:
    chunks_size = int(info.get("chunks_size", 1000))
    chunk = episode_index // chunks_size
    template = info.get(
        "video_path",
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    )
    rel = template.format(episode_chunk=chunk, video_key=video_key, episode_index=episode_index)
    return dataset_dir / rel


def video_shape_wh(info: dict[str, Any], video_key: str) -> tuple[int, int]:
    """Return (width, height) for a video key from meta/info.json."""
    feat = (info.get("features") or {}).get(video_key) or {}
    vinfo = feat.get("info") or {}
    if "video.width" in vinfo and "video.height" in vinfo:
        return int(vinfo["video.width"]), int(vinfo["video.height"])
    shape = feat.get("shape") or []
    if len(shape) >= 2:
        # mcap_to_lerobot writes shape as [height, width, channels]
        return int(shape[1]), int(shape[0])
    raise ValueError(f"Cannot determine video width/height for {video_key} in meta/info.json")


def compute_chunk_ranges(total_frames: int, chunk_frames: int) -> list[tuple[int, int]]:
    """Split [0, total_frames) into contiguous [start, end) slices of length <= chunk_frames."""
    if total_frames <= 0:
        raise ValueError(f"Episode must have positive frame count, got {total_frames}")
    return [(start, min(start + chunk_frames, total_frames)) for start in range(0, total_frames, chunk_frames)]


def render_prompt(
    cfg: TransferConfig,
    episode_task: str,
    camera_key: str,
    copy_index: int,
    episode_index: int,
) -> str:
    """Deterministically build an appearance-only prompt for one episode copy."""
    prompts = cfg.prompts or DEFAULT_PROMPTS
    variation = prompts[(episode_index + copy_index) % len(prompts)]
    if cfg.prompt_template:
        cam_short = camera_key.removeprefix("observation.images.")
        return cfg.prompt_template.format(
            task=episode_task,
            camera=cam_short,
            camera_key=camera_key,
            copy_index=copy_index,
            episode_index=episode_index,
            variation=variation,
        )
    return variation


def build_transfer_plan(
    cfg: TransferConfig,
    info: dict[str, Any],
    episodes: list[dict[str, Any]],
    modality: dict[str, Any],
) -> tuple[list[EpisodeCopyPlan], tuple[str, ...], tuple[str, ...]]:
    """Select episodes, apply task filtering & oversampling, and enumerate <=93-frame chunks."""
    selected_cams, all_cams = resolve_camera_keys(cfg.cameras, info, modality)
    fps = float(info["fps"])
    filter_re = re.compile(cfg.filter_task, re.IGNORECASE) if cfg.filter_task else None
    oversample_re = re.compile(cfg.oversample_pattern, re.IGNORECASE) if cfg.oversample_pattern else None

    candidates: list[tuple[bool, dict[str, Any]]] = []
    for ep in episodes:
        task_text = " | ".join(str(t) for t in (ep.get("tasks") or []))
        if filter_re and not filter_re.search(task_text):
            continue
        is_oversampled = bool(oversample_re and oversample_re.search(task_text))
        candidates.append((is_oversampled, ep))

    # When oversampling + budget-capping (--max-episodes / --max-chunks), prioritize
    # oversampled matches (e.g. rare beige blocks) first while keeping deterministic order.
    if oversample_re is not None:
        candidates.sort(key=lambda item: (0 if item[0] else 1, int(item[1]["episode_index"])))
    else:
        candidates.sort(key=lambda item: int(item[1]["episode_index"]))

    if cfg.max_episodes is not None:
        candidates = candidates[: cfg.max_episodes]

    plans: list[EpisodeCopyPlan] = []
    out_ep_idx = 0
    total_chunks = 0

    for is_oversampled, ep in candidates:
        src_idx = int(ep["episode_index"])
        length = int(ep["length"])
        ep_tasks = [str(t) for t in (ep.get("tasks") or [""])]
        primary_task = ep_tasks[0] if ep_tasks else ""
        src_label = str(ep.get("source") or f"episode_{src_idx:06d}")
        num_copies = cfg.copies * (cfg.oversample_factor if is_oversampled else 1)
        ranges = compute_chunk_ranges(length, cfg.chunk_frames)
        chunks_needed_per_copy = len(ranges) * len(selected_cams)

        for copy_idx in range(num_copies):
            if cfg.max_chunks is not None and total_chunks + chunks_needed_per_copy > cfg.max_chunks:
                break
            ep_seed = cfg.seed + src_idx * 1009 + copy_idx * 97
            ep_prompt = render_prompt(cfg, primary_task, selected_cams[0], copy_idx, src_idx)
            chunks_by_cam: dict[str, list[ChunkTask]] = {}
            for cam_offset, cam_key in enumerate(selected_cams):
                w, h = video_shape_wh(info, cam_key)
                src_video = dataset_video_path(cfg.input_dataset, info, cam_key, src_idx)
                cam_short = cam_key.removeprefix("observation.images.")
                cam_prompt = render_prompt(cfg, primary_task, cam_key, copy_idx, src_idx)
                cam_chunks: list[ChunkTask] = []
                for ch_idx, (s, e) in enumerate(ranges):
                    name = f"ep{src_idx:06d}_{cam_short}_c{copy_idx:02d}_ch{ch_idx:03d}"
                    cam_chunks.append(
                        ChunkTask(
                            name=name,
                            source_episode_index=src_idx,
                            output_episode_index=out_ep_idx,
                            copy_index=copy_idx,
                            camera_key=cam_key,
                            chunk_index=ch_idx,
                            start_frame=s,
                            end_frame=e,
                            expected_frames=e - s,
                            fps=fps,
                            width=w,
                            height=h,
                            prompt=cam_prompt,
                            seed=ep_seed + cam_offset * 13 + ch_idx,
                            source_video_path=src_video,
                        )
                    )
                chunks_by_cam[cam_key] = cam_chunks

            plans.append(
                EpisodeCopyPlan(
                    output_episode_index=out_ep_idx,
                    source_episode_index=src_idx,
                    copy_index=copy_idx,
                    length=length,
                    tasks=ep_tasks,
                    source_label=src_label,
                    oversampled=is_oversampled,
                    prompt=ep_prompt,
                    seed=ep_seed,
                    selected_camera_keys=selected_cams,
                    all_camera_keys=all_cams,
                    chunks_by_camera=chunks_by_cam,
                )
            )
            out_ep_idx += 1
            total_chunks += chunks_needed_per_copy

    return plans, selected_cams, all_cams


def build_cosmos_spec(cfg: TransferConfig, chunk: ChunkTask, chunk_video_path: Path) -> dict[str, Any]:
    """Build an official nvidia-cosmos/cosmos-transfer2.5 InferenceArguments JSON dict.

    Matches cosmos_transfer2/config.py `InferenceArguments` (Pydantic `extra="forbid"`):
      - `output_dir` is NOT included in the JSON (passed via CLI `-o` in SetupArguments).
      - `resolution` is string `"480"` or `"720"`.
      - `guidance` is int in `[0, 7]`.
      - `edge/distilled` includes only `"edge"` control and `num_steps=4`.
      - Base multicontrol (`edge+vis`) includes both `"edge"` and `"vis"` controls.
    """
    spec: dict[str, Any] = {
        "name": chunk.name,
        "video_path": str(chunk_video_path.resolve()),
        "prompt": chunk.prompt,
        "seed": int(chunk.seed),
        "guidance": int(cfg.guidance),
        "resolution": str(cfg.resolution),
        "num_steps": int(cfg.resolved_num_steps()),
        "num_video_frames_per_chunk": int(cfg.chunk_frames),
        "keep_input_resolution": True,
    }
    if not cfg.is_distilled and cfg.negative_prompt:
        spec["negative_prompt"] = cfg.negative_prompt

    for ctrl_key, ctrl_val in cfg.resolved_controls().items():
        spec[ctrl_key] = dict(ctrl_val)
    return spec


def build_cosmos_command(
    cfg: TransferConfig,
    input_spec_paths: list[Path],
    output_dir: Path,
) -> tuple[list[str], dict[str, str]]:
    """Build exact CLI argv and extra env vars for nvidia-cosmos/cosmos-transfer2.5."""
    if cfg.runner_cmd:
        runner = list(cfg.runner_cmd)
    else:
        venv_dir = cfg.transfer_venv
        if venv_dir is None and (cfg.transfer_dir / ".venv" / "bin" / "python").is_file():
            venv_dir = cfg.transfer_dir / ".venv"
        if cfg.num_gpus > 1:
            if venv_dir is not None and (venv_dir / "bin" / "torchrun").is_file():
                runner = [
                    str(venv_dir / "bin" / "torchrun"),
                    f"--nproc_per_node={cfg.num_gpus}",
                    f"--master_port={cfg.master_port}",
                ]
            else:
                runner = [
                    "uv",
                    "run",
                    "torchrun",
                    f"--nproc_per_node={cfg.num_gpus}",
                    f"--master_port={cfg.master_port}",
                ]
        else:
            if venv_dir is not None and (venv_dir / "bin" / "python").is_file():
                runner = [str(venv_dir / "bin" / "python")]
            else:
                runner = ["uv", "run", "python"]

    cmd = [
        *runner,
        "examples/inference.py",
        "-i",
        *[str(p.resolve()) for p in input_spec_paths],
        "-o",
        str(output_dir.resolve()),
        f"--model={cfg.cli_model_arg}",
    ]
    if cfg.disable_guardrails:
        cmd.append("--disable-guardrails")

    extra_env: dict[str, str] = {}
    if cfg.is_distilled:
        # Verified in cosmos_transfer2/config.py (line 168) & flags.py (line 48):
        # edge/distilled is only registered in MODEL_CHECKPOINTS when this env var is set.
        extra_env["COSMOS_EXPERIMENTAL_CHECKPOINTS"] = "1"
    return cmd, extra_env


def _resolve_tool(explicit: str | None, env_var: str, default_name: str) -> str:
    candidate = explicit or os.environ.get(env_var) or shutil.which(default_name)
    if not candidate:
        raise TransferError(
            f"Required binary {default_name!r} not found on PATH (and {env_var} is unset). "
            f"Install ffmpeg or pass --{default_name}."
        )
    return candidate


def count_video_frames(video_path: Path, ffmpeg_bin: str | None = None, ffprobe_bin: str | None = None) -> int:
    """Count exact decoded video frames in `video_path` using ffprobe, falling back to ffmpeg."""
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise TransferError(f"Video file missing or empty: {video_path}")

    probe = ffprobe_bin or os.environ.get("FFPROBE_BIN") or shutil.which("ffprobe")
    if probe:
        res = subprocess.run(
            [
                probe,
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nokey=1:noprint_wrappers=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            raw = res.stdout.strip().splitlines()
            if raw and raw[0].strip().isdigit():
                return int(raw[0].strip())

    ff = _resolve_tool(ffmpeg_bin, "FFMPEG_BIN", "ffmpeg")
    res = subprocess.run(
        [ff, "-i", str(video_path), "-map", "0:v:0", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise TransferError(f"Failed to probe frame count for {video_path}: {res.stderr.strip()}")
    matches = re.findall(r"frame=\s*(\d+)", res.stderr)
    if not matches:
        raise TransferError(f"Could not parse frame count for {video_path} from ffmpeg output")
    return int(matches[-1])


def extract_video_chunk(
    src_video: Path,
    dst_video: Path,
    start_frame: int,
    end_frame: int,
    fps: float,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> int:
    """Extract exact frame slice [start_frame, end_frame) to an H.264 MP4 without timestamp drift."""
    ff = _resolve_tool(ffmpeg_bin, "FFMPEG_BIN", "ffmpeg")
    dst_video.parent.mkdir(parents=True, exist_ok=True)
    expected = end_frame - start_frame
    vf = f"trim=start_frame={start_frame}:end_frame={end_frame},setpts=N/({fps:g}*TB)"
    cmd = [
        ff,
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src_video),
        "-vf",
        vf,
        "-r",
        f"{fps:g}",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-g",
        "15",
        str(dst_video),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise TransferError(f"ffmpeg chunk extraction failed for {src_video}[{start_frame}:{end_frame}]: {res.stderr}")
    actual = count_video_frames(dst_video, ffmpeg_bin=ff, ffprobe_bin=ffprobe_bin)
    if actual != expected:
        raise FrameMismatchError(
            f"Extracted chunk {dst_video.name} has {actual} frames, expected {expected} "
            f"(source {src_video.name}[{start_frame}:{end_frame}])"
        )
    return actual


def stitch_video_chunks(
    chunk_videos: list[Path],
    dst_video: Path,
    fps: float,
    width: int,
    height: int,
    expected_frames: int,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> int:
    """Stitch transferred chunk MP4s into one exact-length, exact-size H.264 MP4."""
    if not chunk_videos:
        raise TransferError("No chunk videos provided to stitch")
    ff = _resolve_tool(ffmpeg_bin, "FFMPEG_BIN", "ffmpeg")
    dst_video.parent.mkdir(parents=True, exist_ok=True)

    if len(chunk_videos) == 1:
        vf = f"scale={width}:{height},setsar=1,setpts=N/({fps:g}*TB)"
        cmd = [
            ff,
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(chunk_videos[0]),
            "-vf",
            vf,
            "-r",
            f"{fps:g}",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-g",
            "15",
            str(dst_video),
        ]
    else:
        inputs: list[str] = []
        filter_parts: list[str] = []
        concat_inputs: list[str] = []
        for idx, ch_path in enumerate(chunk_videos):
            inputs.extend(["-i", str(ch_path)])
            filter_parts.append(f"[{idx}:v]scale={width}:{height},setsar=1,setpts=PTS-STARTPTS[v{idx}]")
            concat_inputs.append(f"[v{idx}]")
        filter_parts.append(
            f"{''.join(concat_inputs)}concat=n={len(chunk_videos)}:v=1:a=0,setpts=N/({fps:g}*TB)[v]"
        )
        cmd = [
            ff,
            "-loglevel",
            "error",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[v]",
            "-r",
            f"{fps:g}",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-g",
            "15",
            str(dst_video),
        ]

    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise TransferError(f"ffmpeg stitch failed for {dst_video}: {res.stderr}")

    actual = count_video_frames(dst_video, ffmpeg_bin=ff, ffprobe_bin=ffprobe_bin)
    if actual != expected_frames:
        raise FrameMismatchError(
            f"Stitched video {dst_video} has {actual} frames, expected {expected_frames} (zero-drift policy)"
        )
    return actual


def _read_sampled_rgb_frames(
    video_path: Path,
    frame_indices: list[int],
    width: int,
    height: int,
    ffmpeg_bin: str | None = None,
) -> np.ndarray:
    """Decode specific frame indices as uint8 RGB array of shape (K, H, W, 3)."""
    ff = _resolve_tool(ffmpeg_bin, "FFMPEG_BIN", "ffmpeg")
    expr = "+".join(f"eq(n\\,{i})" for i in frame_indices)
    cmd = [
        ff,
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"select='{expr}',scale={width}:{height}",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        raise TransferError(f"Failed to sample frames from {video_path}: {res.stderr.decode('utf-8', 'replace')}")
    frame_bytes = width * height * 3
    n_read = len(res.stdout) // frame_bytes
    if n_read != len(frame_indices):
        raise FrameMismatchError(
            f"Sampled {n_read} RGB frames from {video_path}, expected {len(frame_indices)}"
        )
    return np.frombuffer(res.stdout[: n_read * frame_bytes], dtype=np.uint8).reshape(n_read, height, width, 3)


def _sobel_edge_mask(rgb_frame: np.ndarray, percentile: float = 85.0) -> np.ndarray:
    """Pure-numpy Sobel gradient edge mask with 3x3 max-dilation for sub-pixel tolerance."""
    grey = (
        0.299 * rgb_frame[..., 0].astype(np.float32)
        + 0.587 * rgb_frame[..., 1].astype(np.float32)
        + 0.114 * rgb_frame[..., 2].astype(np.float32)
    )
    padded = np.pad(grey, 1, mode="edge")
    gx = (
        -padded[:-2, :-2]
        + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2]
        + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2]
        + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2]
        - 2.0 * padded[:-2, 1:-1]
        - padded[:-2, 2:]
        + padded[2:, :-2]
        + 2.0 * padded[2:, 1:-1]
        + padded[2:, 2:]
    )
    mag = np.hypot(gx, gy)
    if float(mag.max()) < 1e-3:
        return np.zeros_like(mag, dtype=bool)
    thresh = max(float(np.percentile(mag, percentile)), 1e-3)
    edges = mag >= thresh
    # 1-pixel morphological dilation so tiny lighting shifts do not zero-out IoU
    ep = np.pad(edges, 1, mode="constant", constant_values=False)
    dilated = (
        ep[:-2, :-2] | ep[:-2, 1:-1] | ep[:-2, 2:]
        | ep[1:-1, :-2] | ep[1:-1, 1:-1] | ep[1:-1, 2:]
        | ep[2:, :-2] | ep[2:, 1:-1] | ep[2:, 2:]
    )
    return dilated


def compute_defect_survival_metrics(
    src_video: Path,
    dst_video: Path,
    total_frames: int,
    width: int,
    height: int,
    num_samples: int = 5,
    ffmpeg_bin: str | None = None,
) -> dict[str, Any]:
    """Compute structural edge-IoU and non-blank frame integrity between source and transferred video."""
    k = max(1, min(num_samples, total_frames))
    if k == 1:
        indices = [0]
    else:
        indices = sorted({int(round(i * (total_frames - 1) / (k - 1))) for i in range(k)})

    # Downscale probe slightly if huge for speed while keeping edges sharp
    probe_w = min(width, 320)
    probe_h = max(16, int(round(height * (probe_w / float(width)))))
    probe_w -= probe_w % 2
    probe_h -= probe_h % 2

    src_frames = _read_sampled_rgb_frames(src_video, indices, probe_w, probe_h, ffmpeg_bin=ffmpeg_bin)
    dst_frames = _read_sampled_rgb_frames(dst_video, indices, probe_w, probe_h, ffmpeg_bin=ffmpeg_bin)

    ious: list[float] = []
    min_std = float("inf")
    for sf, df in zip(src_frames, dst_frames):
        min_std = min(min_std, float(df.astype(np.float32).std()))
        se = _sobel_edge_mask(sf)
        de = _sobel_edge_mask(df)
        union = int(np.count_nonzero(se | de))
        inter = int(np.count_nonzero(se & de))
        ious.append(1.0 if union == 0 else inter / float(union))

    return {
        "sampled_indices": indices,
        "edge_iou_mean": round(float(np.mean(ious)), 4),
        "edge_iou_min": round(float(np.min(ious)), 4),
        "dst_min_pixel_std": round(min_std, 4),
        "non_blank": bool(min_std > 0.5),
    }


def compute_chunk_cache_key(cfg: TransferConfig, chunk_video: Path, spec: dict[str, Any]) -> str:
    """Stable SHA-256 cache key over source chunk bytes + model + Cosmos Transfer spec fields."""
    hasher = hashlib.sha256()
    with open(chunk_video, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            hasher.update(block)
    # Exclude absolute staging video_path & sample name so identical chunk+spec hits cache across runs
    spec_norm = {k: v for k, v in spec.items() if k not in ("video_path", "name")}
    payload = {
        "backend": cfg.backend,
        "model": cfg.model,
        "disable_guardrails": cfg.disable_guardrails,
        "spec": spec_norm,
    }
    hasher.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return hasher.hexdigest()[:24]


def run_mock_chunk_transform(
    chunk_video: Path,
    out_video: Path,
    seed: int,
    fps: float,
    ffmpeg_bin: str | None = None,
) -> None:
    """Deterministic CPU-only ffmpeg subtle lighting/hue transform for GPU-free pipeline verification."""
    ff = _resolve_tool(ffmpeg_bin, "FFMPEG_BIN", "ffmpeg")
    out_video.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic gentle appearance shift (subtle hue/saturation rotation, preserves edges & shapes)
    hue_deg = ((seed % 7) - 3) * 4  # -12..+12 deg
    sat = 0.94 + (seed % 5) * 0.03  # 0.94..1.06
    vf = f"hue=h={hue_deg}:s={sat:.2f}"
    cmd = [
        ff,
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(chunk_video),
        "-vf",
        vf,
        "-r",
        f"{fps:g}",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-g",
        "15",
        str(out_video),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise TransferError(f"Mock ffmpeg transform failed for {chunk_video}: {res.stderr}")


def run_cosmos_batch(
    cfg: TransferConfig,
    spec_paths: list[Path],
    specs: list[dict[str, Any]],
    staging_dir: Path,
    raw_output_dir: Path,
) -> list[list[str]]:
    """Invoke nvidia-cosmos/cosmos-transfer2.5 examples/inference.py in batches.

    Loads the 65 GB checkpoint once per batch (`--batch-size 0` = single batch).
    For single-item batches, passes `-i <spec.json>` directly; for multi-item
    batches, writes `<batch>.jsonl` (supported by CommonInferenceArguments._from_file)
    to stay clean and avoid OS ARG_MAX limits.
    """
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    if not spec_paths:
        return []

    batch_size = len(spec_paths) if cfg.batch_size <= 0 else cfg.batch_size
    executed_cmds: list[list[str]] = []

    for batch_idx, start in enumerate(range(0, len(spec_paths), batch_size)):
        sub_paths = spec_paths[start : start + batch_size]
        sub_specs = specs[start : start + batch_size]
        if len(sub_paths) == 1:
            cli_inputs = [sub_paths[0]]
        else:
            batch_jsonl = staging_dir / f"batch_{batch_idx:03d}.jsonl"
            write_jsonl(batch_jsonl, sub_specs)
            cli_inputs = [batch_jsonl]

        cmd, extra_env = build_cosmos_command(cfg, cli_inputs, raw_output_dir)
        executed_cmds.append(cmd)

        env = os.environ.copy()
        env.update(extra_env)
        if not cfg.transfer_dir.is_dir():
            raise TransferError(
                f"TRANSFER_DIR does not exist: {cfg.transfer_dir}. "
                f"Clone nvidia-cosmos/cosmos-transfer2.5 or pass --transfer-dir (or use --backend mock / --dry-run)."
            )
        print(
            f"[transfer] running Cosmos Transfer batch {batch_idx + 1} ({len(sub_specs)} chunk(s)): "
            f"{' '.join(shlex.quote(c) for c in cmd)}",
            flush=True,
        )
        res = subprocess.run(cmd, cwd=str(cfg.transfer_dir), env=env, check=False)
        if res.returncode != 0:
            raise TransferError(
                f"Cosmos Transfer batch {batch_idx + 1} exited with code {res.returncode}"
            )
    return executed_cmds


def _update_episode_stats_entry(
    src_entry: dict[str, Any],
    out_ep_idx: int,
    global_start_idx: int,
    length: int,
) -> dict[str, Any]:
    """Deep-copy one episodes_stats.jsonl row and update episode_index & index statistics."""
    entry = json.loads(json.dumps(src_entry))
    entry["episode_index"] = out_ep_idx
    stats = entry.get("stats")
    if isinstance(stats, dict):
        if "episode_index" in stats:
            stats["episode_index"] = {
                "min": [out_ep_idx],
                "max": [out_ep_idx],
                "mean": [float(out_ep_idx)],
                "std": [0.0],
                "count": [length],
            }
        if "index" in stats:
            idx_arr = np.arange(global_start_idx, global_start_idx + length, dtype=np.float64)
            stats["index"] = {
                "min": [int(global_start_idx)],
                "max": [int(global_start_idx + length - 1)],
                "mean": [float(idx_arr.mean())],
                "std": [float(idx_arr.std())],
                "count": [length],
            }
    return entry


def _dataset_chunk_totals(episodes: list[dict[str, Any]], chunk_frames: int) -> tuple[int, int, int]:
    """Return (total_frames, chunks_1cam, chunks_2cam) across all episodes."""
    total_frames = sum(int(ep["length"]) for ep in episodes)
    chunks_1cam = sum(int(math.ceil(int(ep["length"]) / float(chunk_frames))) for ep in episodes)
    return total_frames, chunks_1cam, chunks_1cam * 2


def locate_cosmos_output(raw_out_dir: Path, sample_name: str) -> Path:
    """Locate the generated MP4 for `sample_name` under `raw_out_dir`.

    Prefers the official `raw_out_dir / f"{sample_name}.mp4"` layout, with fallback
    to `raw_out_dir / sample_name / f"{sample_name}.mp4"` or a single non-control
    `.mp4` inside `raw_out_dir / sample_name/` in case a cosmos-transfer2.5 revision
    nests per-sample outputs in a subdirectory.
    """
    direct = raw_out_dir / f"{sample_name}.mp4"
    if direct.is_file():
        return direct

    nested_dir = raw_out_dir / sample_name
    if nested_dir.is_dir():
        nested_exact = nested_dir / f"{sample_name}.mp4"
        if nested_exact.is_file():
            return nested_exact
        mp4s = sorted(p for p in nested_dir.glob("*.mp4") if p.is_file())
        primary = [p for p in mp4s if "_control_" not in p.stem and "_mask_" not in p.stem]
        if len(primary) == 1:
            return primary[0]
        if len(mp4s) == 1:
            return mp4s[0]

    return direct


def run_benchmark_one_clip(cfg: TransferConfig) -> dict[str, Any]:
    """Extract a single <=93-frame clip, run Transfer once, and report exact timing & extrapolation."""
    cfg.validate()
    info, episodes, _tasks, modality = load_dataset_metadata(cfg.input_dataset)
    if not episodes:
        raise TransferError(f"No episodes found in {cfg.input_dataset / 'meta' / 'episodes.jsonl'}")

    plans, selected_cams, all_cams = build_transfer_plan(cfg, info, episodes, modality)
    if not plans:
        raise TransferError("No episodes matched the configured filters for --benchmark-one-clip")

    first_plan = plans[0]
    first_cam = selected_cams[0]
    clip_chunk = first_plan.chunks_by_camera[first_cam][0]

    ds_frames, ds_chunks_1cam, ds_chunks_2cam = _dataset_chunk_totals(episodes, cfg.chunk_frames)
    sel_unique_eps: dict[int, int] = {}
    for p in plans:
        sel_unique_eps[p.source_episode_index] = p.length
    sel_chunks_1cam = sum(int(math.ceil(L / float(cfg.chunk_frames))) for L in sel_unique_eps.values())

    if cfg.benchmark_dir:
        bench_dir = cfg.benchmark_dir
    elif cfg.work_dir is not None:
        bench_dir = cfg.work_dir / "transfer_benchmark"
    elif cfg.dry_run:
        bench_dir = cfg.output_dataset.parent / "transfer_benchmark"
    else:
        bench_parent = cfg.output_dataset.parent
        bench_parent.mkdir(parents=True, exist_ok=True)
        bench_dir = Path(tempfile.mkdtemp(prefix=".transfer_bench_", dir=str(bench_parent)))
    clip_input_path = bench_dir / "clips" / f"{clip_chunk.name}.mp4"
    spec_path = bench_dir / "specs" / f"{clip_chunk.name}.json"
    raw_out_dir = bench_dir / "outputs"
    spec = build_cosmos_spec(cfg, clip_chunk, clip_input_path)
    cmd, extra_env = build_cosmos_command(cfg, [spec_path], raw_out_dir)

    if cfg.dry_run:
        report: dict[str, Any] = {
            "mode": "benchmark_one_clip_dry_run",
            "backend": cfg.backend,
            "model": cfg.model,
            "resolution": cfg.resolution,
            "num_steps": cfg.resolved_num_steps(),
            "disable_guardrails": cfg.disable_guardrails,
            "clip": {
                "name": clip_chunk.name,
                "source_episode_index": clip_chunk.source_episode_index,
                "camera_key": clip_chunk.camera_key,
                "start_frame": clip_chunk.start_frame,
                "end_frame": clip_chunk.end_frame,
                "frames": clip_chunk.expected_frames,
                "fps": clip_chunk.fps,
            },
            "dataset_episodes": len(episodes),
            "dataset_total_frames": ds_frames,
            "dataset_cameras": list(all_cams),
            "chunks_1cam": ds_chunks_1cam,
            "chunks_2cam": ds_chunks_2cam,
            "selected_chunks_1cam": sel_chunks_1cam,
            "spec": spec,
            "command": cmd,
            "extra_env": extra_env,
        }
        print(json.dumps(report, indent=2))
        return report

    bench_dir.mkdir(parents=True, exist_ok=True)
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    raw_out_dir.mkdir(parents=True, exist_ok=True)

    extract_video_chunk(
        clip_chunk.source_video_path,
        clip_input_path,
        clip_chunk.start_frame,
        clip_chunk.end_frame,
        clip_chunk.fps,
        ffmpeg_bin=cfg.ffmpeg_bin,
        ffprobe_bin=cfg.ffprobe_bin,
    )
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    t0 = time.perf_counter()
    if cfg.backend == "mock":
        run_mock_chunk_transform(
            clip_input_path,
            raw_out_dir / f"{clip_chunk.name}.mp4",
            clip_chunk.seed,
            clip_chunk.fps,
            ffmpeg_bin=cfg.ffmpeg_bin,
        )
    else:
        run_cosmos_batch(cfg, [spec_path], [spec], bench_dir, raw_out_dir)
    elapsed_s = time.perf_counter() - t0

    expected_out = locate_cosmos_output(raw_out_dir, clip_chunk.name)
    if not expected_out.is_file() or expected_out.stat().st_size == 0:
        raise TransferError(f"Benchmark output video missing or empty: {expected_out}")

    out_frames = count_video_frames(expected_out, ffmpeg_bin=cfg.ffmpeg_bin, ffprobe_bin=cfg.ffprobe_bin)
    if out_frames != clip_chunk.expected_frames:
        raise FrameMismatchError(
            f"Benchmark clip {expected_out.name} returned {out_frames} frames, expected {clip_chunk.expected_frames}"
        )

    defect_metrics: dict[str, Any] | None = None
    if cfg.check_defect_survival:
        defect_metrics = compute_defect_survival_metrics(
            clip_input_path,
            expected_out,
            clip_chunk.expected_frames,
            clip_chunk.width,
            clip_chunk.height,
            num_samples=cfg.check_samples,
            ffmpeg_bin=cfg.ffmpeg_bin,
        )

    est_h_1cam = ds_chunks_1cam * elapsed_s / 3600.0
    est_h_2cam = ds_chunks_2cam * elapsed_s / 3600.0
    est_h_50 = 50.0 * elapsed_s / 3600.0
    est_h_sel_1cam = sel_chunks_1cam * elapsed_s / 3600.0

    report = {
        "mode": "benchmark_one_clip",
        "backend": cfg.backend,
        "model": cfg.model,
        "resolution": cfg.resolution,
        "num_steps": cfg.resolved_num_steps(),
        "disable_guardrails": cfg.disable_guardrails,
        "clip": {
            "name": clip_chunk.name,
            "source_episode_index": clip_chunk.source_episode_index,
            "camera_key": clip_chunk.camera_key,
            "frames": clip_chunk.expected_frames,
            "output_frames": out_frames,
            "output_path": str(expected_out),
        },
        "sec_per_chunk": round(elapsed_s, 3),
        "dataset_episodes": len(episodes),
        "dataset_total_frames": ds_frames,
        "chunks_1cam": ds_chunks_1cam,
        "chunks_2cam": ds_chunks_2cam,
        "selected_chunks_1cam": sel_chunks_1cam,
        "est_hours_1cam": round(est_h_1cam, 3),
        "est_hours_2cam": round(est_h_2cam, 3),
        "est_hours_selected_1cam": round(est_h_sel_1cam, 3),
        "est_hours_50_chunks": round(est_h_50, 3),
        "fits_5h_window_1cam": bool(est_h_1cam <= 5.0),
        "fits_5h_window_50_chunks": bool(est_h_50 <= 5.0),
        "defect_survival": defect_metrics,
        "command": cmd,
    }
    report_file = cfg.report_path or (bench_dir / "benchmark_report.json")
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[benchmark] 1-clip ({clip_chunk.name}, {clip_chunk.expected_frames} frames, {cfg.model}, "
        f"{cfg.resolution}p, {cfg.resolved_num_steps()} steps, backend={cfg.backend}): "
        f"{elapsed_s:.2f} s/chunk\n"
        f"[benchmark] Full dataset ({len(episodes)} eps, {ds_frames} frames): "
        f"1-cam={ds_chunks_1cam} chunks (~{est_h_1cam:.2f} h), "
        f"2-cam={ds_chunks_2cam} chunks (~{est_h_2cam:.2f} h), "
        f"50-chunk budget (~{est_h_50:.2f} h)\n"
        f"[benchmark] Report saved to {report_file}",
        flush=True,
    )
    return report


def run_dry_run(cfg: TransferConfig) -> dict[str, Any]:
    """Compute and print the complete transfer plan, JSON specs, and CLI commands with zero side effects."""
    cfg.validate()
    info, episodes, tasks, modality = load_dataset_metadata(cfg.input_dataset)
    plans, selected_cams, all_cams = build_transfer_plan(cfg, info, episodes, modality)

    staging_preview = (cfg.work_dir / "transfer_staging") if cfg.work_dir else (cfg.output_dataset.parent / "transfer_staging")
    raw_out_preview = staging_preview / "outputs"
    planned_specs: list[dict[str, Any]] = []
    planned_spec_paths: list[Path] = []
    for plan in plans:
        for cam_key in selected_cams:
            for ch in plan.chunks_by_camera[cam_key]:
                chunk_mp4 = staging_preview / "chunks" / f"{ch.name}.mp4"
                spec_path = staging_preview / "specs" / f"{ch.name}.json"
                planned_specs.append(build_cosmos_spec(cfg, ch, chunk_mp4))
                planned_spec_paths.append(spec_path)

    commands: list[list[str]] = []
    extra_env: dict[str, str] = {}
    if planned_spec_paths:
        batch_size = len(planned_spec_paths) if cfg.batch_size <= 0 else cfg.batch_size
        for batch_idx, start in enumerate(range(0, len(planned_spec_paths), batch_size)):
            sub_paths = planned_spec_paths[start : start + batch_size]
            cli_inputs = [sub_paths[0]] if len(sub_paths) == 1 else [staging_preview / f"batch_{batch_idx:03d}.jsonl"]
            cmd, extra_env = build_cosmos_command(cfg, cli_inputs, raw_out_preview)
            commands.append(cmd)

    summary = {
        "mode": "dry_run",
        "input_dataset": str(cfg.input_dataset),
        "output_dataset": str(cfg.output_dataset),
        "cache_dir": str(cfg.cache_dir) if (cfg.use_cache and cfg.cache_dir) else None,
        "backend": cfg.backend,
        "model": cfg.model,
        "resolution": cfg.resolution,
        "num_steps": cfg.resolved_num_steps(),
        "disable_guardrails": cfg.disable_guardrails,
        "chunk_frames": cfg.chunk_frames,
        "selected_cameras": list(selected_cams),
        "all_cameras": list(all_cams),
        "copied_unchanged_cameras": [c for c in all_cams if c not in selected_cams],
        "source_episodes": len(episodes),
        "planned_output_episodes": len(plans),
        "planned_output_frames": sum(p.length for p in plans),
        "planned_chunks": len(planned_specs),
        "preserved_tasks": len(tasks),
        "extra_env": extra_env,
        "commands": commands,
        "specs": planned_specs,
        "episodes": [
            {
                "output_episode_index": p.output_episode_index,
                "source_episode_index": p.source_episode_index,
                "copy_index": p.copy_index,
                "length": p.length,
                "oversampled": p.oversampled,
                "tasks": p.tasks,
                "chunks": {k: [c.name for c in v] for k, v in p.chunks_by_camera.items()},
            }
            for p in plans
        ],
    }
    print(json.dumps(summary, indent=2))
    return summary


def run_transfer(cfg: TransferConfig) -> dict[str, Any]:
    """Execute the full LeRobot v2 -> Cosmos Transfer 2.5 -> LeRobot v2 augmentation pipeline."""
    cfg.validate()
    if cfg.benchmark_one_clip:
        return run_benchmark_one_clip(cfg)
    if cfg.dry_run:
        return run_dry_run(cfg)

    if _path_overlaps(cfg.input_dataset, cfg.output_dataset):
        raise ValueError(
            f"Refusing overlapping input/output datasets: input={cfg.input_dataset}, output={cfg.output_dataset}"
        )

    if cfg.work_dir is not None and not os.environ.get("TRANSFER_DATASET"):
        print(
            f"[transfer] note: TRANSFER_DATASET env var is unset; writing to {cfg.output_dataset}. "
            f"When calling scripts/pipeline.sh, export TRANSFER_DATASET={cfg.output_dataset} so step 6 includes it.",
            flush=True,
        )

    info, episodes, tasks, modality = load_dataset_metadata(cfg.input_dataset)
    plans, selected_cams, all_cams = build_transfer_plan(cfg, info, episodes, modality)
    if not plans:
        raise TransferError(
            f"No episodes selected from {cfg.input_dataset} "
            f"(filter_task={cfg.filter_task!r}, max_episodes={cfg.max_episodes}, max_chunks={cfg.max_chunks})"
        )

    # Load optional episodes_stats.jsonl & flora_captions.jsonl keyed by source episode_index
    src_stats_path = cfg.input_dataset / "meta" / "episodes_stats.jsonl"
    src_stats_by_ep = {
        int(row["episode_index"]): row for row in read_jsonl(src_stats_path)
    } if src_stats_path.is_file() else {}

    src_captions_path = cfg.input_dataset / "meta" / "flora_captions.jsonl"
    src_captions_by_ep = {
        int(row["episode_index"]): row for row in read_jsonl(src_captions_path)
    } if src_captions_path.is_file() else {}

    cache_dir = cfg.cache_dir if cfg.use_cache else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    staging_parent = cfg.output_dataset.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".cosmos_transfer_stage_", dir=str(staging_parent)) as tmp_str:
        staging_dir = Path(tmp_str)
        chunks_dir = staging_dir / "chunks"
        specs_dir = staging_dir / "specs"
        raw_out_dir = staging_dir / "outputs"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        specs_dir.mkdir(parents=True, exist_ok=True)
        raw_out_dir.mkdir(parents=True, exist_ok=True)

        # Stage 1: Extract every required <=chunk_frames slice & resolve cache hits.
        # Deduplicate physical extraction when multiple copies share the same (src_ep, cam, start, end).
        extracted_cache: dict[tuple[int, str, int, int], Path] = {}
        chunk_target_map: dict[str, tuple[ChunkTask, Path, Path | None]] = {}
        uncached_spec_paths: list[Path] = []
        uncached_specs: list[dict[str, Any]] = []
        uncached_chunks: list[tuple[ChunkTask, Path, Path | None]] = []
        cache_hits = 0

        for plan in plans:
            for cam_key in selected_cams:
                for ch in plan.chunks_by_camera[cam_key]:
                    ext_key = (ch.source_episode_index, ch.camera_key, ch.start_frame, ch.end_frame)
                    if ext_key not in extracted_cache:
                        src_slice_mp4 = chunks_dir / f"src_ep{ch.source_episode_index:06d}_{ch.camera_key}_{ch.start_frame}_{ch.end_frame}.mp4"
                        extract_video_chunk(
                            ch.source_video_path,
                            src_slice_mp4,
                            ch.start_frame,
                            ch.end_frame,
                            ch.fps,
                            ffmpeg_bin=cfg.ffmpeg_bin,
                            ffprobe_bin=cfg.ffprobe_bin,
                        )
                        extracted_cache[ext_key] = src_slice_mp4
                    slice_mp4 = extracted_cache[ext_key]
                    spec = build_cosmos_spec(cfg, ch, slice_mp4)
                    spec_path = specs_dir / f"{ch.name}.json"
                    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

                    cache_file: Path | None = None
                    if cache_dir is not None:
                        cache_key = compute_chunk_cache_key(cfg, slice_mp4, spec)
                        cache_file = cache_dir / f"{cache_key}.mp4"
                        if cache_file.is_file() and cache_file.stat().st_size > 0:
                            try:
                                cached_frames = count_video_frames(
                                    cache_file, ffmpeg_bin=cfg.ffmpeg_bin, ffprobe_bin=cfg.ffprobe_bin
                                )
                                if cached_frames == ch.expected_frames:
                                    chunk_target_map[ch.name] = (ch, cache_file, cache_file)
                                    cache_hits += 1
                                    continue
                            except TransferError:
                                pass  # Corrupt cache entry; regenerate cleanly

                    raw_out_mp4 = raw_out_dir / f"{ch.name}.mp4"
                    chunk_target_map[ch.name] = (ch, raw_out_mp4, cache_file)
                    uncached_spec_paths.append(spec_path)
                    uncached_specs.append(spec)
                    uncached_chunks.append((ch, slice_mp4, cache_file))

        # Stage 2: Run Cosmos Transfer (or mock backend) on all uncached chunks.
        t_infer_start = time.perf_counter()
        executed_cmds: list[list[str]] = []
        if uncached_chunks:
            if cfg.backend == "mock":
                for ch, slice_mp4, _cache_file in uncached_chunks:
                    out_mp4 = raw_out_dir / f"{ch.name}.mp4"
                    run_mock_chunk_transform(
                        slice_mp4,
                        out_mp4,
                        ch.seed,
                        ch.fps,
                        ffmpeg_bin=cfg.ffmpeg_bin,
                    )
            else:
                executed_cmds = run_cosmos_batch(cfg, uncached_spec_paths, uncached_specs, staging_dir, raw_out_dir)
        infer_elapsed_s = time.perf_counter() - t_infer_start

        # Locate produced files (handling flat or nested per-sample layouts) & populate cache
        for ch, _slice_mp4, cache_file in uncached_chunks:
            out_mp4 = locate_cosmos_output(raw_out_dir, ch.name)
            chunk_target_map[ch.name] = (ch, out_mp4, cache_file)
            if cache_file is not None and out_mp4.is_file() and out_mp4.stat().st_size > 0:
                try:
                    if count_video_frames(out_mp4, ffmpeg_bin=cfg.ffmpeg_bin, ffprobe_bin=cfg.ffprobe_bin) == ch.expected_frames:
                        tmp_cache = cache_file.with_suffix(".tmp.mp4")
                        shutil.copy2(out_mp4, tmp_cache)
                        tmp_cache.replace(cache_file)
                except TransferError:
                    pass

        # Stage 3: Build output dataset into a temporary directory, then move cleanly into place.
        out_staging = staging_dir / "dataset_out"
        out_staging.mkdir(parents=True, exist_ok=True)
        out_episodes: list[dict[str, Any]] = []
        out_stats: list[dict[str, Any]] = []
        out_captions: list[dict[str, Any]] = []
        dropped_episodes: list[dict[str, Any]] = []
        defect_reports: list[dict[str, Any]] = []

        running_frames = 0
        out_ep_idx = 0

        for plan in plans:
            src_parquet = dataset_parquet_path(cfg.input_dataset, info, plan.source_episode_index)
            if not src_parquet.is_file():
                raise FileNotFoundError(f"Source Parquet missing: {src_parquet}")
            df = pd.read_parquet(src_parquet)
            expected_rows = len(df)
            if expected_rows != plan.length:
                msg = (
                    f"Source episode {plan.source_episode_index} episodes.jsonl length={plan.length} "
                    f"disagrees with Parquet rows={expected_rows}"
                )
                if cfg.on_mismatch == "drop":
                    dropped_episodes.append({"source_episode_index": plan.source_episode_index, "copy_index": plan.copy_index, "reason": msg})
                    continue
                raise FrameMismatchError(msg)

            # Verify and stitch all selected cameras, plus verify non-selected cameras before committing the episode
            ep_video_staging = staging_dir / f"ep_stage_{plan.source_episode_index}_{plan.copy_index}"
            ep_video_staging.mkdir(parents=True, exist_ok=True)
            staged_videos: dict[str, Path] = {}
            ep_defect_metrics: dict[str, Any] = {}
            ep_failure_reason: str | None = None

            try:
                for cam_key in all_cams:
                    src_video = dataset_video_path(cfg.input_dataset, info, cam_key, plan.source_episode_index)
                    staged_mp4 = ep_video_staging / f"{cam_key}.mp4"
                    if cam_key in selected_cams:
                        chunk_paths: list[Path] = []
                        for ch in plan.chunks_by_camera[cam_key]:
                            _c, produced_mp4, _cf = chunk_target_map[ch.name]
                            if not produced_mp4.is_file() or produced_mp4.stat().st_size == 0:
                                raise FrameMismatchError(f"Missing transferred chunk video: {produced_mp4}")
                            got_frames = count_video_frames(
                                produced_mp4, ffmpeg_bin=cfg.ffmpeg_bin, ffprobe_bin=cfg.ffprobe_bin
                            )
                            if got_frames != ch.expected_frames:
                                raise FrameMismatchError(
                                    f"Transferred chunk {ch.name} has {got_frames} frames, expected {ch.expected_frames}"
                                )
                            chunk_paths.append(produced_mp4)

                        w, h = video_shape_wh(info, cam_key)
                        stitch_video_chunks(
                            chunk_paths,
                            staged_mp4,
                            float(info["fps"]),
                            w,
                            h,
                            expected_rows,
                            ffmpeg_bin=cfg.ffmpeg_bin,
                            ffprobe_bin=cfg.ffprobe_bin,
                        )
                        if cfg.check_defect_survival:
                            metrics = compute_defect_survival_metrics(
                                src_video,
                                staged_mp4,
                                expected_rows,
                                w,
                                h,
                                num_samples=cfg.check_samples,
                                ffmpeg_bin=cfg.ffmpeg_bin,
                            )
                            ep_defect_metrics[cam_key] = metrics
                            if not metrics["non_blank"] or metrics["edge_iou_mean"] < cfg.min_edge_iou:
                                raise DefectSurvivalError(
                                    f"Defect survival check failed for ep {plan.source_episode_index} {cam_key}: "
                                    f"edge_iou_mean={metrics['edge_iou_mean']} (< {cfg.min_edge_iou}), "
                                    f"non_blank={metrics['non_blank']}"
                                )
                    else:
                        if not src_video.is_file():
                            raise FileNotFoundError(f"Missing non-transferred camera video: {src_video}")
                        non_sel_frames = count_video_frames(
                            src_video, ffmpeg_bin=cfg.ffmpeg_bin, ffprobe_bin=cfg.ffprobe_bin
                        )
                        if non_sel_frames != expected_rows:
                            raise FrameMismatchError(
                                f"Unchanged camera {cam_key} for ep {plan.source_episode_index} has "
                                f"{non_sel_frames} frames, expected {expected_rows}"
                            )
                        shutil.copy2(src_video, staged_mp4)
                    staged_videos[cam_key] = staged_mp4
            except (FrameMismatchError, DefectSurvivalError, TransferError) as exc:
                ep_failure_reason = str(exc)
                if cfg.on_mismatch == "drop":
                    dropped_episodes.append(
                        {
                            "source_episode_index": plan.source_episode_index,
                            "copy_index": plan.copy_index,
                            "reason": ep_failure_reason,
                        }
                    )
                    print(
                        f"[transfer] dropping episode src={plan.source_episode_index} copy={plan.copy_index}: "
                        f"{ep_failure_reason}",
                        flush=True,
                    )
                    continue
                raise

            # Commit verified episode videos & updated Parquet
            for cam_key, staged_mp4 in staged_videos.items():
                dst_video = dataset_video_path(out_staging, info, cam_key, out_ep_idx)
                dst_video.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(staged_mp4), str(dst_video))

            df_out = df.copy()
            df_out["episode_index"] = np.full(expected_rows, out_ep_idx, dtype=np.int64)
            df_out["index"] = np.arange(running_frames, running_frames + expected_rows, dtype=np.int64)
            dst_parquet = dataset_parquet_path(out_staging, info, out_ep_idx)
            dst_parquet.parent.mkdir(parents=True, exist_ok=True)
            df_out.to_parquet(dst_parquet)

            out_episodes.append(
                {
                    "episode_index": out_ep_idx,
                    "tasks": plan.tasks,
                    "length": expected_rows,
                    "source": f"{plan.source_label}#transfer_c{plan.copy_index}",
                    "source_episode_index": plan.source_episode_index,
                    "transfer_copy": plan.copy_index,
                    "transfer_cameras": list(selected_cams),
                    "transfer_model": cfg.model,
                    "transfer_seed": plan.seed,
                }
            )
            if plan.source_episode_index in src_stats_by_ep:
                out_stats.append(
                    _update_episode_stats_entry(
                        src_stats_by_ep[plan.source_episode_index],
                        out_ep_idx,
                        running_frames,
                        expected_rows,
                    )
                )
            if plan.source_episode_index in src_captions_by_ep:
                cap = json.loads(json.dumps(src_captions_by_ep[plan.source_episode_index]))
                cap["episode_index"] = out_ep_idx
                cap["source"] = f"{plan.source_label}#transfer_c{plan.copy_index}"
                out_captions.append(cap)
            if ep_defect_metrics:
                defect_reports.append(
                    {
                        "output_episode_index": out_ep_idx,
                        "source_episode_index": plan.source_episode_index,
                        "copy_index": plan.copy_index,
                        "cameras": ep_defect_metrics,
                    }
                )

            running_frames += expected_rows
            out_ep_idx += 1

        if out_ep_idx == 0:
            raise TransferError("Zero valid episodes produced after transfer & frame verification")

        # Write exact GR00T LeRobot v2 meta/ directory
        out_meta = out_staging / "meta"
        out_meta.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cfg.input_dataset / "meta" / "tasks.jsonl", out_meta / "tasks.jsonl")
        shutil.copy2(cfg.input_dataset / "meta" / "modality.json", out_meta / "modality.json")
        write_jsonl(out_meta / "episodes.jsonl", out_episodes)
        if out_stats:
            write_jsonl(out_meta / "episodes_stats.jsonl", out_stats)
        if out_captions:
            write_jsonl(out_meta / "flora_captions.jsonl", out_captions)

        chunks_size = int(info.get("chunks_size", 1000))
        out_info = json.loads(json.dumps(info))
        out_info["total_episodes"] = out_ep_idx
        out_info["total_frames"] = running_frames
        out_info["total_tasks"] = len(tasks)
        out_info["total_videos"] = out_ep_idx * len(all_cams)
        out_info["total_chunks"] = (out_ep_idx - 1) // chunks_size + 1 if out_ep_idx else 0
        out_info["splits"] = {"train": f"0:{out_ep_idx}"}
        (out_meta / "info.json").write_text(json.dumps(out_info, indent=2) + "\n", encoding="utf-8")

        # Crash-safe same-filesystem swap (out_staging lives under output_dataset.parent):
        # move any pre-existing output_dataset into staging_dir as a backup, rename out_staging
        # into place, and roll back if the rename fails; TemporaryDirectory cleans up the backup.
        backup_old: Path | None = None
        if cfg.output_dataset.exists():
            backup_old = staging_dir / "old_output_backup"
            cfg.output_dataset.rename(backup_old)
        try:
            out_staging.rename(cfg.output_dataset)
        except Exception:
            if backup_old is not None and backup_old.exists() and not cfg.output_dataset.exists():
                backup_old.rename(cfg.output_dataset)
            raise

    report = {
        "mode": "transfer",
        "input_dataset": str(cfg.input_dataset),
        "output_dataset": str(cfg.output_dataset),
        "backend": cfg.backend,
        "model": cfg.model,
        "resolution": cfg.resolution,
        "num_steps": cfg.resolved_num_steps(),
        "disable_guardrails": cfg.disable_guardrails,
        "selected_cameras": list(selected_cams),
        "all_cameras": list(all_cams),
        "written_episodes": out_ep_idx,
        "written_frames": running_frames,
        "dropped_episodes": dropped_episodes,
        "chunks_total": len(chunk_target_map),
        "chunks_cached": cache_hits,
        "chunks_generated": len(uncached_chunks),
        "inference_elapsed_s": round(infer_elapsed_s, 3),
        "sec_per_generated_chunk": round(infer_elapsed_s / len(uncached_chunks), 3) if uncached_chunks else 0.0,
        "defect_survival": defect_reports if cfg.check_defect_survival else None,
        "commands": executed_cmds,
    }
    report_file = cfg.report_path or ((cfg.work_dir / "transfer_report.json") if cfg.work_dir else None)
    if report_file is not None:
        report_file.parent.mkdir(parents=True, exist_ok=True)
        report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[transfer] wrote {out_ep_idx} episodes ({running_frames} frames) to {cfg.output_dataset} "
        f"(chunks={len(chunk_target_map)}, cached={cache_hits}, generated={len(uncached_chunks)}, "
        f"dropped={len(dropped_episodes)}, infer={infer_elapsed_s:.2f}s)",
        flush=True,
    )
    return report


def _load_prompts_file(path: Path) -> tuple[str, ...]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Prompts file is empty: {path}")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if not isinstance(data, list) or not all(isinstance(x, str) and x.strip() for x in data):
            raise ValueError(f"JSON prompts file must be a list of non-empty strings: {path}")
        return tuple(x.strip() for x in data)
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    if not lines:
        raise ValueError(f"Prompts file has no non-comment lines: {path}")
    return tuple(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cosmos Transfer 2.5 LeRobot v2 augmentation hook for PR #1 scripts/pipeline.sh.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "work_dir",
        nargs="?",
        help="pipeline.sh <work> directory (reads <work>/dataset, writes $TRANSFER_DATASET or <work>/transfer_dataset)",
    )
    p.add_argument("--input-dataset", help="Explicit input LeRobot v2 dataset path (default: <work_dir>/dataset)")
    p.add_argument(
        "--output-dataset",
        help="Explicit output LeRobot v2 dataset path (default: $TRANSFER_DATASET or <work_dir>/transfer_dataset)",
    )
    p.add_argument("--cache-dir", help="Directory to cache transferred video chunks across reruns")
    p.add_argument("--no-cache", action="store_true", help="Disable chunk cache lookup and storage")

    p.add_argument(
        "--cameras",
        default="wrist",
        help="Comma-separated camera aliases or keys to transfer (e.g. wrist, front,wrist, cam2, cam1,cam2, all). "
        "Non-selected cameras are copied verbatim so GR00T modality configs stay valid.",
    )
    p.add_argument("--copies", type=int, default=1, help="Base number of augmented copies per selected episode")
    p.add_argument("--max-episodes", type=int, help="Cap total source episodes selected before copy expansion")
    p.add_argument("--max-chunks", type=int, help="Cap total video chunks transferred (e.g. 50 for ~1 h budget)")
    p.add_argument("--filter-task", help="Only augment episodes whose task matches this case-insensitive regex")
    p.add_argument(
        "--oversample-pattern",
        help="Case-insensitive regex on task string to oversample (e.g. 'beige|grey|cream|white|ivory')",
    )
    p.add_argument(
        "--oversample-factor",
        type=int,
        default=2,
        help="Copy multiplier for episodes matching --oversample-pattern",
    )

    p.add_argument(
        "--model",
        default="edge/distilled",
        choices=VALID_MODELS,
        help="Cosmos Transfer 2.5 model variant (edge/distilled uses 4 steps + COSMOS_EXPERIMENTAL_CHECKPOINTS=1)",
    )
    p.add_argument("--resolution", default="720", help="Cosmos Transfer generation resolution: 480 or 720")
    p.add_argument("--num-steps", type=int, help="Diffusion steps (default: 4 for edge/distilled, 35 for base)")
    p.add_argument("--guidance", type=int, default=DEFAULT_GUIDANCE, help="CFG guidance integer in [0, 7]")
    p.add_argument("--edge-weight", type=float, help="Edge control_weight in [0.0, 1.0]")
    p.add_argument("--vis-weight", type=float, help="Vis (blur) control_weight in [0.0, 1.0] (base models only)")
    p.add_argument("--edge-threshold", default="medium", choices=VALID_THRESHOLDS, help="Canny edge preset")
    p.add_argument("--blur-strength", default="medium", choices=VALID_THRESHOLDS, help="Vis blur preset")
    p.add_argument("--chunk-frames", type=int, default=DEFAULT_CHUNK_FRAMES, help="Max frames per transfer chunk (<=93)")
    p.add_argument(
        "--disable-guardrails",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pass --disable-guardrails to cosmos-transfer2.5 examples/inference.py",
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Base RNG seed")
    p.add_argument(
        "--prompt-template",
        help="Optional prompt format template supporting {task}, {camera}, {copy_index}, {episode_index}, {variation}",
    )
    p.add_argument("--prompts-file", help="Optional text or JSON file providing custom appearance-only prompts")
    p.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT, help="Negative prompt for base models")

    p.add_argument(
        "--transfer-dir",
        default=os.environ.get("TRANSFER_DIR", "~/cosmos-transfer2.5"),
        help="Path to nvidia-cosmos/cosmos-transfer2.5 checkout (env: TRANSFER_DIR)",
    )
    p.add_argument(
        "--transfer-venv",
        default=os.environ.get("TRANSFER_VENV") or None,
        help="Optional virtualenv containing cosmos-transfer2.5 Python/torchrun (env: TRANSFER_VENV)",
    )
    p.add_argument(
        "--runner-cmd",
        default=os.environ.get("TRANSFER_RUNNER") or None,
        help="Override runner command prefix (e.g. 'uv run python'; env: TRANSFER_RUNNER)",
    )
    p.add_argument("--num-gpus", type=int, default=1, help="Number of GPUs (uses torchrun when > 1)")
    p.add_argument("--master-port", type=int, default=12341, help="torchrun --master_port when --num-gpus > 1")
    p.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Chunks per Cosmos Transfer invocation (0 = all uncached chunks in one batch so model loads once)",
    )

    p.add_argument(
        "--backend",
        default="cosmos",
        choices=("cosmos", "mock"),
        help="'cosmos' invokes cosmos-transfer2.5; 'mock' runs deterministic CPU ffmpeg tint transform",
    )
    p.add_argument("--dry-run", action="store_true", help="Print plan, specs, and commands with zero side effects")
    p.add_argument(
        "--benchmark-one-clip",
        action="store_true",
        help="Extract 1 <=93-frame clip, run once, report sec/chunk + dataset wall-clock extrapolation, and exit",
    )
    p.add_argument("--benchmark-dir", help="Optional staging directory for --benchmark-one-clip outputs")
    p.add_argument("--report-path", help="Optional path to write JSON summary/benchmark report")
    p.add_argument(
        "--on-mismatch",
        default="fail",
        choices=("fail", "drop"),
        help="Behavior on frame-count mismatch or defect-survival failure: fail fast or drop episode cleanly",
    )
    p.add_argument(
        "--check-defect-survival",
        action="store_true",
        help="Run Sobel edge-IoU and non-blank frame integrity verification on transferred videos",
    )
    p.add_argument(
        "--min-edge-iou",
        type=float,
        default=0.25,
        help="Minimum mean dilated Sobel edge-IoU required when --check-defect-survival is enabled",
    )
    p.add_argument("--check-samples", type=int, default=5, help="Frames sampled per video for edge-IoU check")
    p.add_argument("--ffmpeg", dest="ffmpeg_bin", help="Path to ffmpeg binary (env: FFMPEG_BIN)")
    p.add_argument("--ffprobe", dest="ffprobe_bin", help="Path to ffprobe binary (env: FFPROBE_BIN)")
    return p


def config_from_args(args: argparse.Namespace) -> TransferConfig:
    work_dir = Path(args.work_dir).expanduser() if args.work_dir else None
    if args.input_dataset:
        input_dataset = Path(args.input_dataset).expanduser()
    elif work_dir is not None:
        input_dataset = work_dir / "dataset"
    else:
        raise ValueError("Provide either positional <work_dir> or --input-dataset")

    env_out = os.environ.get("TRANSFER_DATASET", "").strip()
    if args.output_dataset:
        output_dataset = Path(args.output_dataset).expanduser()
    elif env_out:
        output_dataset = Path(env_out).expanduser()
    elif work_dir is not None:
        output_dataset = work_dir / "transfer_dataset"
    elif args.benchmark_one_clip:
        output_dataset = input_dataset.parent / "transfer_dataset"
    else:
        raise ValueError("Provide --output-dataset, set TRANSFER_DATASET, or pass positional <work_dir>")

    if args.cache_dir:
        cache_dir: Path | None = Path(args.cache_dir).expanduser()
    elif work_dir is not None:
        cache_dir = work_dir / "transfer_cache"
    else:
        cache_dir = output_dataset.parent / "transfer_cache"

    prompts = _load_prompts_file(Path(args.prompts_file).expanduser()) if args.prompts_file else DEFAULT_PROMPTS
    runner_cmd = tuple(shlex.split(args.runner_cmd)) if args.runner_cmd else None

    return TransferConfig(
        input_dataset=input_dataset,
        output_dataset=output_dataset,
        work_dir=work_dir,
        cache_dir=cache_dir,
        use_cache=not args.no_cache,
        cameras=(args.cameras,),
        copies=args.copies,
        max_episodes=args.max_episodes,
        max_chunks=args.max_chunks,
        filter_task=args.filter_task,
        oversample_pattern=args.oversample_pattern,
        oversample_factor=args.oversample_factor,
        model=args.model,
        resolution=normalize_resolution(args.resolution),
        num_steps=args.num_steps,
        guidance=args.guidance,
        edge_weight=args.edge_weight,
        vis_weight=args.vis_weight,
        edge_threshold=args.edge_threshold,
        blur_strength=args.blur_strength,
        chunk_frames=args.chunk_frames,
        disable_guardrails=args.disable_guardrails,
        seed=args.seed,
        prompt_template=args.prompt_template,
        prompts=prompts,
        negative_prompt=args.negative_prompt,
        transfer_dir=Path(args.transfer_dir).expanduser(),
        transfer_venv=Path(args.transfer_venv).expanduser() if args.transfer_venv else None,
        runner_cmd=runner_cmd,
        num_gpus=args.num_gpus,
        master_port=args.master_port,
        batch_size=args.batch_size,
        backend=args.backend,
        dry_run=args.dry_run,
        benchmark_one_clip=args.benchmark_one_clip,
        benchmark_dir=Path(args.benchmark_dir).expanduser() if args.benchmark_dir else None,
        report_path=Path(args.report_path).expanduser() if args.report_path else None,
        on_mismatch=args.on_mismatch,
        check_defect_survival=args.check_defect_survival,
        min_edge_iou=args.min_edge_iou,
        check_samples=args.check_samples,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=args.ffprobe_bin,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        cfg = config_from_args(args)
        run_transfer(cfg)
    except (ValueError, FileNotFoundError, TransferError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
