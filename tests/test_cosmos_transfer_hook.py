"""Comprehensive unit tests for scripts/cosmos_transfer_hook.py and scripts/cosmos_transfer_hook.sh.

Run with either:
  python3 -m unittest -v tests/test_cosmos_transfer_hook.py
  pytest -v tests/test_cosmos_transfer_hook.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import cosmos_transfer_hook as hook  # noqa: E402

FPS = 15.0
WIDTH = 64
HEIGHT = 48


def find_working_ffmpeg() -> str | None:
    """Return a working ffmpeg binary path, verifying it actually launches."""
    candidates: list[str] = []
    if os.environ.get("FFMPEG_BIN"):
        candidates.append(os.environ["FFMPEG_BIN"])
    which_ff = shutil.which("ffmpeg")
    if which_ff:
        candidates.append(which_ff)
    candidates.extend(
        [
            "/opt/homebrew/bin/ffmpeg",
            "/usr/local/bin/ffmpeg",
            "/usr/bin/ffmpeg",
            "/Applications/Webots.app/Contents/util/ffmpeg",
        ]
    )
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen or not os.path.isfile(cand):
            continue
        seen.add(cand)
        try:
            res = subprocess.run([cand, "-version"], capture_output=True, text=True, check=False, timeout=5)
            if res.returncode == 0:
                return cand
        except OSError:
            continue
    return None


def find_working_ffprobe() -> str | None:
    candidates: list[str] = []
    if os.environ.get("FFPROBE_BIN"):
        candidates.append(os.environ["FFPROBE_BIN"])
    which_fp = shutil.which("ffprobe")
    if which_fp:
        candidates.append(which_fp)
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen or not os.path.isfile(cand):
            continue
        seen.add(cand)
        try:
            res = subprocess.run([cand, "-version"], capture_output=True, text=True, check=False, timeout=5)
            if res.returncode == 0:
                return cand
        except OSError:
            continue
    return None


FFMPEG_BIN = find_working_ffmpeg()
FFPROBE_BIN = find_working_ffprobe()


def make_synthetic_mp4(
    path: Path,
    num_frames: int,
    fps: float = FPS,
    width: int = WIDTH,
    height: int = HEIGHT,
    pattern: str = "testsrc",
) -> None:
    """Create a real H.264 MP4 video with exact frame count via ffmpeg."""
    assert FFMPEG_BIN is not None, "No working ffmpeg binary found for test suite"
    path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(1.0, (num_frames + 5) / fps)
    if pattern == "black":
        src = f"color=c=black:s={width}x{height}:r={fps:g}:d={duration:.2f}"
    else:
        src = f"testsrc=duration={duration:.2f}:size={width}x{height}:rate={fps:g}"
    cmd = [
        FFMPEG_BIN,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        src,
        "-frames:v",
        str(num_frames),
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
        str(path),
    ]
    subprocess.run(cmd, check=True)


def create_pr1_lerobot_dataset(
    root: Path,
    episode_specs: list[tuple[str, int, str]],
    *,
    video_cams: tuple[str, ...] = ("cam1", "cam2"),
    modality_video_map: dict[str, str] | None = None,
    include_episodes_stats: bool = True,
    include_flora_captions: bool = True,
    fps: float = FPS,
    width: int = WIDTH,
    height: int = HEIGHT,
) -> None:
    """Create a LeRobot v2 dataset matching origin/pr-1:scripts/mcap_to_lerobot.py verbatim."""
    chunks_size = 1000
    tasks_map: dict[str, int] = {}
    episodes_rows: list[dict] = []
    stats_rows: list[dict] = []
    caption_rows: list[dict] = []
    running_frames = 0

    for ep_idx, (task_text, n_frames, source_name) in enumerate(episode_specs):
        task_idx = tasks_map.setdefault(task_text, len(tasks_map))
        chunk = ep_idx // chunks_size

        # Synthetic joints + gripper matching mcap_to_lerobot.py float32(7) schema
        t = np.arange(n_frames, dtype=np.float32) / np.float32(fps)
        state = np.column_stack(
            [np.linspace(0.0, 0.5 + 0.1 * ep_idx, n_frames, dtype=np.float32)]
            + [np.full(n_frames, -0.5, dtype=np.float32)] * 5
            + [np.concatenate([np.zeros(n_frames // 2, dtype=np.float32), np.ones(n_frames - n_frames // 2, dtype=np.float32)])]
        ).astype(np.float32)
        action = np.vstack([state[1:], state[-1:]]).astype(np.float32)

        df = pd.DataFrame(
            {
                "observation.state": list(state),
                "action": list(action),
                "timestamp": t,
                "frame_index": np.arange(n_frames, dtype=np.int64),
                "episode_index": np.full(n_frames, ep_idx, dtype=np.int64),
                "index": np.arange(running_frames, running_frames + n_frames, dtype=np.int64),
                "task_index": np.full(n_frames, task_idx, dtype=np.int64),
                "next.reward": np.zeros(n_frames, dtype=np.float32),
                "next.done": np.arange(n_frames) == n_frames - 1,
            }
        )
        pq_path = root / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(pq_path)

        for cam in video_cams:
            vid_path = root / f"videos/chunk-{chunk:03d}/observation.images.{cam}/episode_{ep_idx:06d}.mp4"
            make_synthetic_mp4(vid_path, n_frames, fps=fps, width=width, height=height)

        episodes_rows.append(
            {
                "episode_index": ep_idx,
                "tasks": [task_text],
                "length": n_frames,
                "source": source_name,
            }
        )
        if include_episodes_stats:
            idx_arr = np.arange(running_frames, running_frames + n_frames, dtype=np.float64)
            stats_rows.append(
                {
                    "episode_index": ep_idx,
                    "stats": {
                        "episode_index": {
                            "min": [ep_idx],
                            "max": [ep_idx],
                            "mean": [float(ep_idx)],
                            "std": [0.0],
                            "count": [n_frames],
                        },
                        "index": {
                            "min": [int(running_frames)],
                            "max": [int(running_frames + n_frames - 1)],
                            "mean": [float(idx_arr.mean())],
                            "std": [float(idx_arr.std())],
                            "count": [n_frames],
                        },
                        "observation.state": {
                            "min": state.min(axis=0).tolist(),
                            "max": state.max(axis=0).tolist(),
                            "mean": state.mean(axis=0).tolist(),
                            "std": state.std(axis=0).tolist(),
                            "count": [n_frames],
                        },
                    },
                }
            )
        if include_flora_captions:
            caption_rows.append(
                {
                    "episode_index": ep_idx,
                    "source": source_name,
                    "segments": [{"start_s": 0.0, "end_s": n_frames / fps, "caption": f"robot doing {task_text}"}],
                    "fps": fps,
                }
            )
        running_frames += n_frames

    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    joints = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3", "gripper"]
    features = {
        f"observation.images.{cam}": {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": height,
                "video.width": width,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": fps,
                "video.channels": 3,
                "has_audio": False,
            },
        }
        for cam in sorted(video_cams)
    }
    features.update(
        {
            "observation.state": {"dtype": "float32", "shape": [len(joints)], "names": joints},
            "action": {"dtype": "float32", "shape": [len(joints)], "names": joints},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "next.reward": {"dtype": "float32", "shape": [1], "names": None},
            "next.done": {"dtype": "bool", "shape": [1], "names": None},
        }
    )
    count = len(episodes_rows)
    info = {
        "codebase_version": "v2.1",
        "robot_type": "ur12e",
        "total_episodes": count,
        "total_frames": running_frames,
        "total_tasks": len(tasks_map),
        "total_videos": count * len(video_cams),
        "total_chunks": (count - 1) // chunks_size + 1 if count else 0,
        "chunks_size": chunks_size,
        "fps": fps,
        "splits": {"train": f"0:{count}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (meta / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    hook.write_jsonl(meta / "episodes.jsonl", episodes_rows)
    hook.write_jsonl(meta / "tasks.jsonl", [{"task_index": i, "task": t} for t, i in tasks_map.items()])
    if include_episodes_stats:
        hook.write_jsonl(meta / "episodes_stats.jsonl", stats_rows)
    if include_flora_captions:
        hook.write_jsonl(meta / "flora_captions.jsonl", caption_rows)

    default_mod = {"front": "observation.images.cam1", "wrist": "observation.images.cam2"}
    vmap = modality_video_map if modality_video_map is not None else {
        k: v for k, v in default_mod.items() if v in features
    }
    parts = {"single_arm": {"start": 0, "end": 6}, "gripper": {"start": 6, "end": 7}}
    modality = {
        "state": parts,
        "action": parts,
        "video": {mod_k: {"original_key": orig_k} for mod_k, orig_k in vmap.items()},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }
    (meta / "modality.json").write_text(json.dumps(modality, indent=2), encoding="utf-8")


@unittest.skipIf(FFMPEG_BIN is None, "Working ffmpeg binary required for video tests")
class TestCosmosTransferHook(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_transfer_hook_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _base_cfg(self, input_ds: Path, output_ds: Path, **overrides) -> hook.TransferConfig:
        params = dict(
            input_dataset=input_ds,
            output_dataset=output_ds,
            cache_dir=self.tmp / "cache",
            backend="mock",
            ffmpeg_bin=FFMPEG_BIN,
            ffprobe_bin=FFPROBE_BIN,
        )
        params.update(overrides)
        return hook.TransferConfig(**params)

    def test_lerobot_v2_schema_and_pr1_contract(self) -> None:
        """Verify 100% LeRobot v2 schema parity with PR #1 mcap_to_lerobot.py + ur12e_config.py."""
        src = self.tmp / "work" / "dataset"
        dst = self.tmp / "work" / "transfer_dataset"
        create_pr1_lerobot_dataset(
            src,
            [
                ("approach and inspect the blue terminal block", 24, "ep_001[15:39]"),
                ("pick the blue terminal block and place it in the kit tray", 30, "ep_001[39:69]"),
                ("approach and inspect the beige terminal block", 18, "ep_002[15:33]"),
            ],
        )

        cfg = self._base_cfg(src, dst, work_dir=self.tmp / "work", cameras=("wrist",), copies=1)
        report = hook.run_transfer(cfg)

        self.assertEqual(report["written_episodes"], 3)
        self.assertEqual(report["written_frames"], 72)
        self.assertEqual(report["selected_cameras"], ["observation.images.cam2"])
        self.assertEqual(report["all_cameras"], ["observation.images.cam1", "observation.images.cam2"])

        # tasks.jsonl and modality.json must be byte-for-byte identical
        self.assertEqual((dst / "meta/tasks.jsonl").read_bytes(), (src / "meta/tasks.jsonl").read_bytes())
        self.assertEqual((dst / "meta/modality.json").read_bytes(), (src / "meta/modality.json").read_bytes())

        # info.json totals & metadata
        src_info = json.loads((src / "meta/info.json").read_text())
        dst_info = json.loads((dst / "meta/info.json").read_text())
        self.assertEqual(dst_info["total_episodes"], 3)
        self.assertEqual(dst_info["total_frames"], 72)
        self.assertEqual(dst_info["total_tasks"], 3)
        self.assertEqual(dst_info["total_videos"], 6)  # 3 episodes x 2 cameras
        self.assertEqual(dst_info["total_chunks"], 1)
        self.assertEqual(dst_info["splits"], {"train": "0:3"})
        self.assertEqual(dst_info["features"], src_info["features"])
        self.assertEqual(dst_info["fps"], src_info["fps"])

        # Parquet schema, dtypes, continuity, and video frame-count 1:1 matching
        dst_eps = hook.read_jsonl(dst / "meta/episodes.jsonl")
        dst_stats = hook.read_jsonl(dst / "meta/episodes_stats.jsonl")
        dst_caps = hook.read_jsonl(dst / "meta/flora_captions.jsonl")
        self.assertEqual(len(dst_eps), 3)
        self.assertEqual(len(dst_stats), 3)
        self.assertEqual(len(dst_caps), 3)

        running = 0
        for idx in range(3):
            src_pq = src / f"data/chunk-000/episode_{idx:06d}.parquet"
            dst_pq = dst / f"data/chunk-000/episode_{idx:06d}.parquet"
            self.assertEqual(pq.read_table(dst_pq).schema, pq.read_table(src_pq).schema)

            sdf = pd.read_parquet(src_pq)
            ddf = pd.read_parquet(dst_pq)
            n = len(sdf)
            self.assertEqual(len(ddf), n)
            self.assertEqual(dst_eps[idx]["episode_index"], idx)
            self.assertEqual(dst_eps[idx]["length"], n)
            self.assertEqual(dst_stats[idx]["episode_index"], idx)
            self.assertEqual(dst_stats[idx]["stats"]["index"]["min"], [running])
            self.assertEqual(dst_stats[idx]["stats"]["index"]["max"], [running + n - 1])
            self.assertEqual(dst_caps[idx]["episode_index"], idx)

            self.assertTrue((ddf["episode_index"].to_numpy() == idx).all())
            self.assertTrue(np.array_equal(ddf["index"].to_numpy(), np.arange(running, running + n, dtype=np.int64)))
            self.assertTrue(np.array_equal(ddf["frame_index"].to_numpy(), sdf["frame_index"].to_numpy()))
            self.assertTrue(np.array_equal(ddf["task_index"].to_numpy(), sdf["task_index"].to_numpy()))
            self.assertTrue(np.allclose(ddf["timestamp"].to_numpy(), sdf["timestamp"].to_numpy()))
            self.assertTrue(np.array_equal(ddf["next.done"].to_numpy(), sdf["next.done"].to_numpy()))
            self.assertTrue(
                np.allclose(np.stack(ddf["observation.state"].to_numpy()), np.stack(sdf["observation.state"].to_numpy()))
            )
            self.assertTrue(np.allclose(np.stack(ddf["action"].to_numpy()), np.stack(sdf["action"].to_numpy())))
            running += n

            # Both cameras exist in output dataset (cam2 augmented, cam1 copied verbatim)
            for cam in ("cam1", "cam2"):
                out_v = dst / f"videos/chunk-000/observation.images.{cam}/episode_{idx:06d}.mp4"
                self.assertTrue(out_v.is_file())
                self.assertEqual(hook.count_video_frames(out_v, ffmpeg_bin=FFMPEG_BIN, ffprobe_bin=FFPROBE_BIN), n)

            # Non-selected cam1 is copied verbatim from source
            self.assertEqual(
                (dst / f"videos/chunk-000/observation.images.cam1/episode_{idx:06d}.mp4").read_bytes(),
                (src / f"videos/chunk-000/observation.images.cam1/episode_{idx:06d}.mp4").read_bytes(),
            )
            # Selected cam2 was transformed (bytes differ from source)
            self.assertNotEqual(
                (dst / f"videos/chunk-000/observation.images.cam2/episode_{idx:06d}.mp4").read_bytes(),
                (src / f"videos/chunk-000/observation.images.cam2/episode_{idx:06d}.mp4").read_bytes(),
            )

        self.assertEqual(running, 72)

    def test_direct_front_wrist_video_keys(self) -> None:
        """Datasets whose raw video keys are observation.images.front / wrist also resolve seamlessly."""
        src = self.tmp / "direct_src"
        dst = self.tmp / "direct_dst"
        create_pr1_lerobot_dataset(
            src,
            [("approach and inspect the black terminal block", 20, "ep_a[0:20]")],
            video_cams=("front", "wrist"),
            modality_video_map={"front": "observation.images.front", "wrist": "observation.images.wrist"},
            include_episodes_stats=False,
            include_flora_captions=False,
        )
        cfg = self._base_cfg(src, dst, cameras=("front,wrist",), copies=1)
        report = hook.run_transfer(cfg)
        self.assertEqual(report["selected_cameras"], ["observation.images.front", "observation.images.wrist"])
        self.assertEqual(report["written_episodes"], 1)
        for cam in ("front", "wrist"):
            v = dst / f"videos/chunk-000/observation.images.{cam}/episode_000000.mp4"
            self.assertEqual(hook.count_video_frames(v, ffmpeg_bin=FFMPEG_BIN, ffprobe_bin=FFPROBE_BIN), 20)

    def test_multi_copy_oversample_pattern_and_filtering(self) -> None:
        """Multi-copy + --oversample-pattern (beige) + --max-episodes priority + --filter-task."""
        src = self.tmp / "oversample_src"
        create_pr1_lerobot_dataset(
            src,
            [
                ("pick the blue terminal block and place it in the kit tray", 15, "ep_0[0:15]"),
                ("pick the black terminal block and place it in the kit tray", 16, "ep_1[0:16]"),
                ("pick the beige terminal block and place it in the kit tray", 17, "ep_2[0:17]"),
            ],
        )

        # Oversample beige 3x while normal episodes get 1x -> 1 + 1 + 3 = 5 output episodes
        dst1 = self.tmp / "oversample_dst1"
        cfg1 = self._base_cfg(
            src,
            dst1,
            cameras=("wrist",),
            copies=1,
            oversample_pattern="beige|grey|cream|white|ivory",
            oversample_factor=3,
        )
        rep1 = hook.run_transfer(cfg1)
        self.assertEqual(rep1["written_episodes"], 5)
        eps1 = hook.read_jsonl(dst1 / "meta/episodes.jsonl")
        beige_eps = [e for e in eps1 if "beige" in e["tasks"][0]]
        self.assertEqual(len(beige_eps), 3)
        # Distinct seeds across the 3 beige copies
        self.assertEqual(len({e["transfer_seed"] for e in beige_eps}), 3)
        # Contiguous global index check across all 5 output episodes
        total_idx = 0
        for e in eps1:
            df = pd.read_parquet(dst1 / f"data/chunk-000/episode_{e['episode_index']:06d}.parquet")
            self.assertEqual(int(df["index"].iloc[0]), total_idx)
            self.assertEqual(int(df["episode_index"].iloc[0]), e["episode_index"])
            total_idx += len(df)
        self.assertEqual(total_idx, 17 * 3 + 15 + 16)

        # Budget cap --max-episodes 2 with --oversample-pattern beige must keep beige FIRST
        dst2 = self.tmp / "oversample_dst2"
        cfg2 = self._base_cfg(
            src,
            dst2,
            cameras=("wrist",),
            copies=1,
            oversample_pattern="beige",
            oversample_factor=2,
            max_episodes=2,
        )
        rep2 = hook.run_transfer(cfg2)
        eps2 = hook.read_jsonl(dst2 / "meta/episodes.jsonl")
        self.assertEqual(rep2["written_episodes"], 3)  # beige x2 + blue x1
        self.assertEqual([e["source_episode_index"] for e in eps2], [2, 2, 0])

        # --filter-task beige keeps ONLY beige episodes
        dst3 = self.tmp / "filter_dst"
        cfg3 = self._base_cfg(src, dst3, cameras=("wrist",), copies=2, filter_task="beige")
        rep3 = hook.run_transfer(cfg3)
        self.assertEqual(rep3["written_episodes"], 2)
        eps3 = hook.read_jsonl(dst3 / "meta/episodes.jsonl")
        self.assertTrue(all("beige" in e["tasks"][0] for e in eps3))

        # --max-chunks caps total chunks cleanly
        dst4 = self.tmp / "maxchunks_dst"
        cfg4 = self._base_cfg(src, dst4, cameras=("front,wrist",), copies=1, max_chunks=4)
        rep4 = hook.run_transfer(cfg4)
        self.assertEqual(rep4["written_episodes"], 2)  # 2 eps x 2 cams = 4 chunks
        self.assertEqual(rep4["chunks_total"], 4)

    def test_over_93_frame_chunking_and_exact_stitching(self) -> None:
        """Episodes >93 frames (115 and 200 frames) split into <=93-frame chunks and stitch with zero drift."""
        src = self.tmp / "long_src"
        dst = self.tmp / "long_dst"
        create_pr1_lerobot_dataset(
            src,
            [
                ("approach and inspect the beige terminal block", 115, "ep_long1[0:115]"),
                ("pick the blue terminal block and place it in the kit tray", 200, "ep_long2[0:200]"),
            ],
        )

        # Check chunk slice math first
        self.assertEqual(hook.compute_chunk_ranges(115, 93), [(0, 93), (93, 115)])
        self.assertEqual(hook.compute_chunk_ranges(200, 93), [(0, 93), (93, 186), (186, 200)])

        cfg = self._base_cfg(src, dst, cameras=("front,wrist",), copies=1, chunk_frames=93)
        report = hook.run_transfer(cfg)
        # (2 chunks + 3 chunks) x 2 cameras = 10 total chunks
        self.assertEqual(report["chunks_total"], 10)
        self.assertEqual(report["written_episodes"], 2)
        self.assertEqual(report["written_frames"], 315)

        for ep_idx, expected_n in ((0, 115), (1, 200)):
            df = pd.read_parquet(dst / f"data/chunk-000/episode_{ep_idx:06d}.parquet")
            self.assertEqual(len(df), expected_n)
            for cam in ("cam1", "cam2"):
                v = dst / f"videos/chunk-000/observation.images.{cam}/episode_{ep_idx:06d}.mp4"
                got = hook.count_video_frames(v, ffmpeg_bin=FFMPEG_BIN, ffprobe_bin=FFPROBE_BIN)
                self.assertEqual(got, expected_n, f"Frame drift on ep {ep_idx} {cam}: got {got}, expected {expected_n}")

    def test_frame_mismatch_fail_and_drop_modes(self) -> None:
        """Zero-drift policy: frame mismatch fails in 'fail' mode and drops cleanly in 'drop' mode."""
        src = self.tmp / "mismatch_src"
        create_pr1_lerobot_dataset(
            src,
            [
                ("approach and inspect the blue terminal block", 20, "ep_0[0:20]"),
                ("approach and inspect the beige terminal block", 24, "ep_1[0:24]"),
            ],
        )

        real_mock = hook.run_mock_chunk_transform

        def short_ep0_transform(chunk_video: Path, out_video: Path, seed: int, fps: float, ffmpeg_bin=None):
            if "src_ep000000_" in chunk_video.name:
                # Deliberately emit 17 frames instead of 20 to simulate drifted Cosmos output
                make_synthetic_mp4(out_video, 17, fps=fps)
            else:
                real_mock(chunk_video, out_video, seed, fps, ffmpeg_bin=ffmpeg_bin)

        dst_fail = self.tmp / "mismatch_fail"
        cfg_fail = self._base_cfg(src, dst_fail, cameras=("wrist",), use_cache=False, on_mismatch="fail")
        with mock.patch.object(hook, "run_mock_chunk_transform", side_effect=short_ep0_transform):
            with self.assertRaises(hook.FrameMismatchError):
                hook.run_transfer(cfg_fail)
        self.assertFalse(dst_fail.exists(), "Failed transfer must not leave partial output dataset")

        dst_drop = self.tmp / "mismatch_drop"
        cfg_drop = self._base_cfg(src, dst_drop, cameras=("wrist",), use_cache=False, on_mismatch="drop")
        with mock.patch.object(hook, "run_mock_chunk_transform", side_effect=short_ep0_transform):
            rep = hook.run_transfer(cfg_drop)

        self.assertEqual(rep["written_episodes"], 1)
        self.assertEqual(rep["written_frames"], 24)
        self.assertEqual(len(rep["dropped_episodes"]), 1)
        self.assertEqual(rep["dropped_episodes"][0]["source_episode_index"], 0)
        # Surviving episode 1 must be cleanly re-indexed to episode_index=0, index=0..23
        df0 = pd.read_parquet(dst_drop / "data/chunk-000/episode_000000.parquet")
        self.assertEqual(len(df0), 24)
        self.assertTrue((df0["episode_index"].to_numpy() == 0).all())
        self.assertTrue(np.array_equal(df0["index"].to_numpy(), np.arange(24, dtype=np.int64)))

    def test_defect_survival_edge_iou_and_blank_detection(self) -> None:
        """Sobel edge-IoU passes on appearance-only mock transfer and rejects blank corrupt video."""
        src = self.tmp / "defect_src"
        dst = self.tmp / "defect_dst"
        create_pr1_lerobot_dataset(src, [("approach and inspect the beige terminal block", 20, "ep_0[0:20]")])

        cfg = self._base_cfg(
            src,
            dst,
            work_dir=self.tmp / "defect_work",
            cameras=("wrist",),
            check_defect_survival=True,
            min_edge_iou=0.40,
            check_samples=4,
        )
        rep = hook.run_transfer(cfg)
        self.assertIsNotNone(rep["defect_survival"])
        cam2_metrics = rep["defect_survival"][0]["cameras"]["observation.images.cam2"]
        self.assertTrue(cam2_metrics["non_blank"])
        self.assertGreaterEqual(cam2_metrics["edge_iou_mean"], 0.40)

        # Now verify a blank all-black corrupted output triggers DefectSurvivalError
        dst_bad = self.tmp / "defect_bad"
        cfg_bad = self._base_cfg(
            src,
            dst_bad,
            cameras=("wrist",),
            use_cache=False,
            check_defect_survival=True,
            min_edge_iou=0.25,
            on_mismatch="fail",
        )

        def blank_transform(chunk_video: Path, out_video: Path, seed: int, fps: float, ffmpeg_bin=None):
            make_synthetic_mp4(out_video, 20, fps=fps, pattern="black")

        with mock.patch.object(hook, "run_mock_chunk_transform", side_effect=blank_transform):
            with self.assertRaises(hook.DefectSurvivalError):
                hook.run_transfer(cfg_bad)

    def test_dry_run_zero_side_effects(self) -> None:
        """--dry-run prints exact specs & commands and creates zero files or subprocess calls."""
        src = self.tmp / "dry_src"
        dst = self.tmp / "dry_dst"
        cache = self.tmp / "dry_cache"
        create_pr1_lerobot_dataset(
            src,
            [
                ("approach and inspect the beige terminal block", 110, "ep_0[0:110]"),
                ("pick the blue terminal block and place it in the kit tray", 30, "ep_1[0:30]"),
            ],
        )
        cfg = self._base_cfg(
            src,
            dst,
            cache_dir=cache,
            cameras=("wrist",),
            copies=1,
            oversample_pattern="beige",
            oversample_factor=2,
            model="edge/distilled",
            resolution="720",
            disable_guardrails=True,
            backend="cosmos",
            dry_run=True,
        )
        buf = io.StringIO()
        with mock.patch.object(subprocess, "run", side_effect=AssertionError("dry-run must not spawn subprocesses")):
            with contextlib.redirect_stdout(buf):
                summary = hook.run_transfer(cfg)

        self.assertFalse(dst.exists())
        self.assertFalse(cache.exists())
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["mode"], "dry_run")
        self.assertEqual(summary["planned_output_episodes"], 3)  # beige x2 + blue x1
        # beige (110 frames -> 2 chunks) x 2 copies + blue (30 frames -> 1 chunk) x 1 = 5 chunks
        self.assertEqual(summary["planned_chunks"], 5)
        self.assertEqual(summary["extra_env"], {"COSMOS_EXPERIMENTAL_CHECKPOINTS": "1"})
        self.assertEqual(len(summary["specs"]), 5)
        self.assertIn("--model=edge/distilled", summary["commands"][0])
        self.assertIn("--disable-guardrails", summary["commands"][0])

    def test_benchmark_one_clip_timing_and_extrapolation(self) -> None:
        """--benchmark-one-clip runs 1 <=93-frame clip, reports sec/chunk & hours, skips output dataset."""
        src = self.tmp / "bench_work" / "dataset"
        dst = self.tmp / "bench_work" / "transfer_dataset"
        create_pr1_lerobot_dataset(
            src,
            [
                ("approach and inspect the blue terminal block", 120, "ep_0[0:120]"),  # 2 chunks
                ("pick the beige terminal block and place it in the kit tray", 45, "ep_1[0:45]"),  # 1 chunk
            ],
        )

        cfg = self._base_cfg(
            src,
            dst,
            work_dir=self.tmp / "bench_work",
            cameras=("wrist",),
            oversample_pattern="beige",
            benchmark_one_clip=True,
            check_defect_survival=True,
        )
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rep = hook.run_transfer(cfg)

        self.assertFalse(dst.exists(), "--benchmark-one-clip must not create TRANSFER_DATASET")
        self.assertEqual(rep["mode"], "benchmark_one_clip")
        # Oversample prioritizes beige (45 frames <= 93)
        self.assertEqual(rep["clip"]["source_episode_index"], 1)
        self.assertEqual(rep["clip"]["frames"], 45)
        self.assertEqual(rep["clip"]["output_frames"], 45)
        self.assertGreater(rep["sec_per_chunk"], 0.0)
        self.assertEqual(rep["chunks_1cam"], 3)  # 2 + 1
        self.assertEqual(rep["chunks_2cam"], 6)
        self.assertAlmostEqual(rep["est_hours_1cam"], round(3 * rep["sec_per_chunk"] / 3600.0, 3), places=2)
        self.assertAlmostEqual(rep["est_hours_2cam"], round(6 * rep["sec_per_chunk"] / 3600.0, 3), places=2)
        self.assertIsNotNone(rep["defect_survival"])
        self.assertTrue((self.tmp / "bench_work/transfer_benchmark/benchmark_report.json").is_file())
        self.assertIn("s/chunk", buf.getvalue())

    def test_cosmos_transfer25_spec_and_cli_contract(self) -> None:
        """Verify strict nvidia-cosmos/cosmos-transfer2.5 Pydantic JSON spec & CLI rules."""
        src = self.tmp / "spec_src"
        dst = self.tmp / "spec_dst"
        chunk = hook.ChunkTask(
            name="ep000000_cam2_c00_ch000",
            source_episode_index=0,
            output_episode_index=0,
            copy_index=0,
            camera_key="observation.images.cam2",
            chunk_index=0,
            start_frame=0,
            end_frame=93,
            expected_frames=93,
            fps=15.0,
            width=1024,
            height=768,
            prompt="Cool LED workshop lighting preserving terminal block colors.",
            seed=2025,
            source_video_path=self.tmp / "in.mp4",
        )
        chunk_mp4 = self.tmp / "chunk.mp4"
        out_dir = self.tmp / "out"

        # 1) edge/distilled defaults: 4 steps, edge only, no output_dir in JSON, COSMOS_EXPERIMENTAL_CHECKPOINTS=1
        cfg_dist = self._base_cfg(
            src,
            dst,
            model="edge/distilled",
            resolution="720",
            disable_guardrails=True,
            backend="cosmos",
        )
        cfg_dist.validate()
        spec_dist = hook.build_cosmos_spec(cfg_dist, chunk, chunk_mp4)
        self.assertEqual(spec_dist["name"], chunk.name)
        self.assertEqual(spec_dist["num_steps"], 4)
        self.assertEqual(spec_dist["resolution"], "720")
        self.assertIsInstance(spec_dist["guidance"], int)
        self.assertEqual(spec_dist["num_video_frames_per_chunk"], 93)
        self.assertTrue(spec_dist["keep_input_resolution"])
        self.assertIn("edge", spec_dist)
        self.assertNotIn("vis", spec_dist)
        self.assertNotIn("output_dir", spec_dist)  # forbidden by Pydantic extra="forbid"
        self.assertNotIn("negative_prompt", spec_dist)

        cmd_dist, env_dist = hook.build_cosmos_command(cfg_dist, [self.tmp / "s.json"], out_dir)
        self.assertEqual(env_dist, {"COSMOS_EXPERIMENTAL_CHECKPOINTS": "1"})
        self.assertIn("examples/inference.py", cmd_dist)
        self.assertIn("--model=edge/distilled", cmd_dist)
        self.assertIn("--disable-guardrails", cmd_dist)
        self.assertIn("-i", cmd_dist)
        self.assertIn("-o", cmd_dist)

        # 2) Base multicontrol edge+vis: 35 steps, both edge & vis blocks, --model=edge, negative_prompt set
        cfg_mc = self._base_cfg(
            src,
            dst,
            model="edge+vis",
            resolution="480",
            edge_weight=0.75,
            vis_weight=0.25,
            num_gpus=4,
            backend="cosmos",
        )
        cfg_mc.validate()
        spec_mc = hook.build_cosmos_spec(cfg_mc, chunk, chunk_mp4)
        self.assertEqual(spec_mc["num_steps"], 35)
        self.assertEqual(spec_mc["resolution"], "480")
        self.assertEqual(spec_mc["edge"]["control_weight"], 0.75)
        self.assertEqual(spec_mc["vis"]["control_weight"], 0.25)
        self.assertIn("negative_prompt", spec_mc)
        self.assertNotIn("output_dir", spec_mc)

        cmd_mc, env_mc = hook.build_cosmos_command(cfg_mc, [self.tmp / "batch.jsonl"], out_dir)
        self.assertEqual(env_mc, {})
        self.assertIn("torchrun", cmd_mc)
        self.assertIn("--nproc_per_node=4", cmd_mc)
        self.assertIn("--model=edge", cmd_mc)
        self.assertNotIn("--disable-guardrails", cmd_mc)

        # 3) Invalid combos rejected early
        with self.assertRaises(ValueError):
            self._base_cfg(src, dst, model="edge/distilled", vis_weight=0.5).validate()
        with self.assertRaises(ValueError):
            self._base_cfg(src, dst, model="edge/distilled", chunk_frames=120).validate()
        self.assertEqual(hook.normalize_resolution("720p"), "720")
        self.assertEqual(hook.normalize_resolution("480"), "480")
        with self.assertRaises(ValueError):
            hook.normalize_resolution("1080p")

    def test_cosmos_backend_batch_invocation_with_fake_repo(self) -> None:
        """End-to-end test of --backend cosmos against a fake cosmos-transfer2.5 examples/inference.py."""
        src = self.tmp / "cosmos_src"
        dst = self.tmp / "cosmos_dst"
        create_pr1_lerobot_dataset(
            src,
            [
                ("approach and inspect the blue terminal block", 20, "ep_0[0:20]"),
                ("approach and inspect the beige terminal block", 22, "ep_1[0:22]"),
            ],
        )

        # Build a fake cosmos-transfer2.5 checkout that validates CLI args, env, and Pydantic-like JSON schema
        fake_repo = self.tmp / "fake_cosmos"
        (fake_repo / "examples").mkdir(parents=True)
        record_file = self.tmp / "cosmos_invocations.jsonl"
        fake_infer = fake_repo / "examples" / "inference.py"
        fake_infer.write_text(
            f"""import json, os, shutil, sys
from pathlib import Path

args = sys.argv[1:]
assert os.environ.get("COSMOS_EXPERIMENTAL_CHECKPOINTS") == "1", "missing COSMOS_EXPERIMENTAL_CHECKPOINTS=1"
assert "--model=edge/distilled" in args
assert "--disable-guardrails" in args
i_idx = args.index("-i")
o_idx = args.index("-o")
in_path = Path(args[i_idx + 1])
out_dir = Path(args[o_idx + 1])
out_dir.mkdir(parents=True, exist_ok=True)

if in_path.suffix == ".jsonl":
    specs = [json.loads(line) for line in in_path.read_text().splitlines() if line.strip()]
else:
    specs = [json.loads(in_path.read_text())]

allowed_keys = {{
    "name", "video_path", "prompt", "negative_prompt", "seed", "guidance",
    "resolution", "num_steps", "num_video_frames_per_chunk", "keep_input_resolution",
    "edge", "vis", "depth", "seg"
}}
for s in specs:
    extra = set(s.keys()) - allowed_keys
    assert not extra, f"extra forbidden keys: {{extra}}"
    assert "output_dir" not in s
    assert s["num_steps"] == 4
    assert s["resolution"] == "720"
    assert "edge" in s and "vis" not in s
    shutil.copy2(s["video_path"], out_dir / f"{{s['name']}}.mp4")

with open({str(record_file)!r}, "a") as f:
    f.write(json.dumps({{"in": str(in_path), "count": len(specs), "names": [s["name"] for s in specs]}}) + "\\n")
""",
            encoding="utf-8",
        )

        cfg = self._base_cfg(
            src,
            dst,
            backend="cosmos",
            model="edge/distilled",
            disable_guardrails=True,
            transfer_dir=fake_repo,
            runner_cmd=(sys.executable,),
            cameras=("wrist",),
            copies=1,
            batch_size=0,  # single batch loads model once for all chunks
        )
        rep = hook.run_transfer(cfg)
        self.assertEqual(rep["written_episodes"], 2)
        self.assertEqual(rep["written_frames"], 42)
        invocations = hook.read_jsonl(record_file)
        # Single invocation processed BOTH chunks in one .jsonl batch
        self.assertEqual(len(invocations), 1)
        self.assertEqual(invocations[0]["count"], 2)
        self.assertTrue(invocations[0]["in"].endswith(".jsonl"))

    def test_chunk_cache_reuse_across_reruns(self) -> None:
        """Second run reuses 100% of cached chunks from <work>/transfer_cache."""
        work = self.tmp / "cache_work"
        src = work / "dataset"
        dst = work / "transfer_dataset"
        create_pr1_lerobot_dataset(src, [("approach and inspect the blue terminal block", 24, "ep_0[0:24]")])

        cfg = self._base_cfg(src, dst, work_dir=work, cameras=("wrist",), copies=2)
        rep1 = hook.run_transfer(cfg)
        self.assertEqual(rep1["chunks_cached"], 0)
        self.assertEqual(rep1["chunks_generated"], 2)

        rep2 = hook.run_transfer(cfg)
        self.assertEqual(rep2["chunks_cached"], 2)
        self.assertEqual(rep2["chunks_generated"], 0)
        self.assertEqual(rep2["written_episodes"], 2)

    def test_pipeline_sh_transfer_cmd_and_merge_simulation(self) -> None:
        """Simulate origin/pr-1:scripts/pipeline.sh lines 70-78 verbatim ($TRANSFER_CMD "$WORK" + DATASETS merge)."""
        work = self.tmp / "pipe_work"
        src = work / "dataset"
        transfer_dst = work / "transfer_dataset"
        create_pr1_lerobot_dataset(
            src,
            [
                ("approach and inspect the blue terminal block", 20, "ep_0[0:20]"),
                ("pick the beige terminal block and place it in the kit tray", 25, "ep_1[0:25]"),
            ],
        )
        src_tasks_before = (src / "meta/tasks.jsonl").read_bytes()
        src_info_before = (src / "meta/info.json").read_bytes()

        # Execute exact bash lines from origin/pr-1:scripts/pipeline.sh
        sim_script = f"""
set -euo pipefail
WORK={str(work)!r}
export TRANSFER_DATASET={str(transfer_dst)!r}
export TRANSFER_CMD={str(REPO / 'scripts' / 'cosmos_transfer_hook.sh')!r}
export PY={sys.executable!r}
export FFMPEG_BIN={FFMPEG_BIN!r}
{f'export FFPROBE_BIN={FFPROBE_BIN!r}' if FFPROBE_BIN else 'unset FFPROBE_BIN || true'}
export TRANSFER_BACKEND=mock
export TRANSFER_CAMERAS=wrist
export TRANSFER_COPIES=1
export TRANSFER_OVERSAMPLE_PATTERN='beige'
export TRANSFER_OVERSAMPLE_FACTOR=2

# Verbatim pipeline.sh step 4 invocation:
$TRANSFER_CMD "$WORK"

# Verbatim pipeline.sh step 5/6 dataset list assembly:
DATASETS="$WORK/dataset"
if [ -n "${{TRANSFER_DATASET:-}}" ] && [ -d "$TRANSFER_DATASET" ]; then
  DATASETS="$DATASETS:$(cd "$TRANSFER_DATASET" && pwd)"
fi
printf '%s\\n' "$DATASETS"
"""
        res = subprocess.run(["bash", "-c", sim_script], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"pipeline.sh simulation failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        datasets_line = res.stdout.strip().splitlines()[-1]
        ds_parts = datasets_line.split(":")
        self.assertEqual(len(ds_parts), 2)
        self.assertEqual(Path(ds_parts[0]).resolve(), src.resolve())
        self.assertEqual(Path(ds_parts[1]).resolve(), transfer_dst.resolve())

        # Non-destructive: source <work>/dataset untouched
        self.assertEqual((src / "meta/tasks.jsonl").read_bytes(), src_tasks_before)
        self.assertEqual((src / "meta/info.json").read_bytes(), src_info_before)

        # Output dataset ready for gr00t/data/stats.py & launch_finetune.py
        self.assertTrue((transfer_dst / "meta/info.json").is_file())
        t_info = json.loads((transfer_dst / "meta/info.json").read_text())
        self.assertEqual(t_info["total_episodes"], 3)  # beige x2 + blue x1
        self.assertEqual(t_info["total_frames"], 25 * 2 + 20)
        self.assertEqual((transfer_dst / "meta/tasks.jsonl").read_bytes(), src_tasks_before)

        # Also test direct python CLI invocation when flags precede <work> (pipeline.sh word-split form)
        transfer_dst2 = work / "transfer_dataset_2"
        rc = hook.main(
            [
                "--backend",
                "mock",
                "--cameras",
                "wrist",
                "--copies",
                "1",
                "--output-dataset",
                str(transfer_dst2),
                "--ffmpeg",
                FFMPEG_BIN,
                str(work),
            ]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads((transfer_dst2 / "meta/info.json").read_text())["total_episodes"], 2)

    def test_refuses_overlapping_input_and_output(self) -> None:
        src = self.tmp / "overlap_ds"
        create_pr1_lerobot_dataset(src, [("approach and inspect the blue terminal block", 15, "ep_0[0:15]")])
        with self.assertRaises(ValueError):
            hook.run_transfer(self._base_cfg(src, src))
        with self.assertRaises(ValueError):
            hook.run_transfer(self._base_cfg(src, src / "nested"))

    def test_staging_stays_under_output_parent_never_tmp(self) -> None:
        """Staging tempdir lives under output_dataset.parent (same volume on Brev, never /tmp)."""
        src = self.tmp / "vol_in" / "dataset"
        out_parent = self.tmp / "big_data_volume"
        dst = out_parent / "transfer_dataset"
        create_pr1_lerobot_dataset(src, [("approach and inspect the blue terminal block", 16, "ep_0[0:16]")])

        observed_dirs: list[str | None] = []
        real_tempdir = tempfile.TemporaryDirectory

        def spy_tempdir(*args, **kwargs):
            observed_dirs.append(kwargs.get("dir"))
            return real_tempdir(*args, **kwargs)

        cfg = self._base_cfg(src, dst, cameras=("wrist",), copies=1)
        with mock.patch.object(tempfile, "TemporaryDirectory", side_effect=spy_tempdir):
            hook.run_transfer(cfg)

        self.assertEqual(len(observed_dirs), 1)
        self.assertIsNotNone(observed_dirs[0])
        self.assertEqual(Path(observed_dirs[0]).resolve(), out_parent.resolve())
        # Verify staging dir was cleaned up
        leftovers = [p for p in out_parent.iterdir() if p.name.startswith(".cosmos_transfer_stage_")]
        self.assertEqual(leftovers, [])

        # Also verify benchmark_one_clip without work_dir/benchmark_dir stages under output_dataset.parent
        bench_parent = self.tmp / "bench_big_volume"
        bench_dst = bench_parent / "transfer_dataset"
        observed_mkdtemp: list[str | None] = []
        real_mkdtemp = tempfile.mkdtemp

        def spy_mkdtemp(*args, **kwargs):
            observed_mkdtemp.append(kwargs.get("dir"))
            return real_mkdtemp(*args, **kwargs)

        cfg_bench = self._base_cfg(src, bench_dst, cameras=("wrist",), benchmark_one_clip=True)
        with mock.patch.object(tempfile, "mkdtemp", side_effect=spy_mkdtemp):
            hook.run_transfer(cfg_bench)
        self.assertEqual(len(observed_mkdtemp), 1)
        self.assertEqual(Path(observed_mkdtemp[0]).resolve(), bench_parent.resolve())

    def test_crash_safe_replacement_of_existing_output_dataset(self) -> None:
        """Existing output_dataset is swapped cleanly on success and rolled back on mid-swap rename error."""
        src = self.tmp / "swap_src"
        dst = self.tmp / "swap_parent" / "transfer_dataset"
        create_pr1_lerobot_dataset(src, [("approach and inspect the beige terminal block", 18, "ep_0[0:18]")])

        # Seed a pre-existing output dataset with a sentinel
        dst.mkdir(parents=True)
        sentinel = dst / "OLD_SENTINEL.txt"
        sentinel.write_text("previous-good-dataset", encoding="utf-8")

        # 1) Simulate failure during out_staging.rename(cfg.output_dataset) -> old dataset must be restored intact
        real_rename = Path.rename
        rename_calls = 0

        def fail_second_rename(self_path: Path, target):
            nonlocal rename_calls
            if self_path.name == "dataset_out" and Path(target) == dst:
                rename_calls += 1
                raise OSError("simulated mid-swap crash")
            return real_rename(self_path, target)

        cfg_fail = self._base_cfg(src, dst, cameras=("wrist",), copies=1)
        with mock.patch.object(Path, "rename", autospec=True, side_effect=fail_second_rename):
            with self.assertRaises(OSError):
                hook.run_transfer(cfg_fail)
        self.assertEqual(rename_calls, 1)
        self.assertTrue(sentinel.is_file(), "Pre-existing output_dataset must be rolled back on swap failure")
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "previous-good-dataset")

        # 2) Clean run succeeds, removes old sentinel, and leaves zero backup dirs behind
        rep = hook.run_transfer(self._base_cfg(src, dst, cameras=("wrist",), copies=1))
        self.assertEqual(rep["written_episodes"], 1)
        self.assertFalse(sentinel.exists())
        self.assertTrue((dst / "meta/info.json").is_file())
        leftovers = [p for p in dst.parent.iterdir() if p.name.startswith(".cosmos_transfer_stage_")]
        self.assertEqual(leftovers, [])

    def test_locate_cosmos_output_flat_and_nested_layouts(self) -> None:
        """locate_cosmos_output resolves flat, nested exact, and nested single-mp4 outputs in transfer & benchmark."""
        raw = self.tmp / "raw_out"
        raw.mkdir()

        # 1) Flat layout
        flat = raw / "s_flat.mp4"
        flat.write_bytes(b"flat")
        self.assertEqual(hook.locate_cosmos_output(raw, "s_flat"), flat)

        # 2) Nested exact layout
        nested_dir = raw / "s_nested"
        nested_dir.mkdir()
        nested_exact = nested_dir / "s_nested.mp4"
        nested_exact.write_bytes(b"nested")
        self.assertEqual(hook.locate_cosmos_output(raw, "s_nested"), nested_exact)

        # 3) Nested single primary MP4 alongside _control_edge sidecar
        nested_alt_dir = raw / "s_alt"
        nested_alt_dir.mkdir()
        (nested_alt_dir / "video_control_edge.mp4").write_bytes(b"ctrl")
        alt_primary = nested_alt_dir / "generated_video.mp4"
        alt_primary.write_bytes(b"primary")
        self.assertEqual(hook.locate_cosmos_output(raw, "s_alt"), alt_primary)

        # 4) End-to-end --backend cosmos with nested outputs (both run_transfer + cache & benchmark_one_clip)
        src = self.tmp / "nested_src"
        dst = self.tmp / "nested_dst"
        create_pr1_lerobot_dataset(src, [("approach and inspect the beige terminal block", 18, "ep_0[0:18]")])

        fake_repo = self.tmp / "fake_cosmos_nested"
        (fake_repo / "examples").mkdir(parents=True)
        (fake_repo / "examples" / "inference.py").write_text(
            """import json, shutil, sys
from pathlib import Path

args = sys.argv[1:]
in_path = Path(args[args.index("-i") + 1])
out_dir = Path(args[args.index("-o") + 1])
specs = [json.loads(l) for l in in_path.read_text().splitlines() if l.strip()] if in_path.suffix == ".jsonl" else [json.loads(in_path.read_text())]
for s in specs:
    sub = out_dir / s["name"]
    sub.mkdir(parents=True, exist_ok=True)
    shutil.copy2(s["video_path"], sub / f"{s['name']}_control_edge.mp4")
    shutil.copy2(s["video_path"], sub / "render.mp4")
""",
            encoding="utf-8",
        )

        cfg = self._base_cfg(
            src,
            dst,
            backend="cosmos",
            model="edge/distilled",
            transfer_dir=fake_repo,
            runner_cmd=(sys.executable,),
            cameras=("wrist",),
            copies=1,
        )
        rep1 = hook.run_transfer(cfg)
        self.assertEqual(rep1["written_episodes"], 1)
        self.assertEqual(rep1["chunks_generated"], 1)
        # Verify cache populated from the nested output!
        rep2 = hook.run_transfer(cfg)
        self.assertEqual(rep2["chunks_cached"], 1)
        self.assertEqual(rep2["chunks_generated"], 0)

        # Verify benchmark_one_clip also resolves nested output cleanly
        bench_rep = hook.run_transfer(
            self._base_cfg(
                src,
                self.tmp / "nested_bench_unused",
                backend="cosmos",
                model="edge/distilled",
                transfer_dir=fake_repo,
                runner_cmd=(sys.executable,),
                cameras=("wrist",),
                benchmark_one_clip=True,
                benchmark_dir=self.tmp / "nested_bench_dir",
            )
        )
        self.assertEqual(bench_rep["clip"]["output_frames"], 18)
        self.assertTrue(bench_rep["clip"]["output_path"].endswith("render.mp4"))

    def test_wrapper_syntax_and_no_hardcoded_secrets(self) -> None:
        wrapper = REPO / "scripts" / "cosmos_transfer_hook.sh"
        py_script = REPO / "scripts" / "cosmos_transfer_hook.py"
        self.assertTrue(bool(wrapper.stat().st_mode & stat.S_IXUSR), "cosmos_transfer_hook.sh must be executable")
        self.assertTrue(bool(py_script.stat().st_mode & stat.S_IXUSR), "cosmos_transfer_hook.py must be executable")

        res = subprocess.run(["bash", "-n", str(wrapper)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)

        secret_pattern = re.compile(r"(hf_[A-Za-z0-9]{15,}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{35})")
        for path in (wrapper, py_script):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(secret_pattern.search(text), f"Potential hardcoded secret found in {path}")


if __name__ == "__main__":
    unittest.main()
