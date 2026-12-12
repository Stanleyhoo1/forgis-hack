"""Comprehensive unit and integration tests for scripts/qa_episodes.py."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import qa_episodes as qa  # noqa: E402
from forgis.camera_view import crop_box, load_views  # noqa: E402
from forgis.kit_state import RouteDecision, stage1_prompt, stage2_prompt  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic image, video, raw episode, and LeRobot v2 fixture builders
# ---------------------------------------------------------------------------


def make_rgb_frame(
    width: int = 320,
    height: int = 240,
    clip_fraction: float = 0.14,
    add_tear: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Create a realistic textured RGB frame with controlled highlight clipping and optional GigE tear."""
    rng = np.random.default_rng(seed)
    # Smooth gradient + gentle texture (low median row diff ~1-2, matching real UR12e_2 stills)
    yy = np.linspace(45, 165, height, dtype=np.float32)[:, None]
    xx = np.linspace(35, 155, width, dtype=np.float32)[None, :]
    r = np.clip(yy * 0.8 + xx * 0.25 + rng.normal(0, 1.5, (height, width)), 20, 210)
    g = np.clip(yy * 0.7 + xx * 0.30 + rng.normal(0, 1.5, (height, width)), 20, 210)
    b = np.clip(yy * 0.6 + xx * 0.35 + rng.normal(0, 1.5, (height, width)), 20, 210)
    img = np.stack([r, g, b], axis=-1).astype(np.uint8)

    if clip_fraction > 0:
        n_rows = int(round(height * min(1.0, max(0.0, clip_fraction))))
        if n_rows > 0:
            img[:n_rows, :, :] = 255  # V=255 > 248, S=0 < 25

    if add_tear:
        # 10-pixel horizontal GigE packet-loss strip with sharp top & bottom discontinuities
        y0 = max(20, height // 2)
        y1 = min(height - 10, y0 + 10)
        img[y0:y1, :, :] = np.array([250, 250, 250], dtype=np.uint8)
        # Keep adjacent rows darker so both boundaries have >40 gray-level jump
        img[y0 - 4 : y0, :, :] = 40
        img[y1 : y1 + 4, :, :] = 40

    return img


def rgb_to_jpeg(rgb: np.ndarray, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def encode_mp4(frames: list[np.ndarray], out_path: Path, fps: float = 15.0) -> None:
    """Encode RGB numpy frames into an h264 MP4 using ffmpeg (PATH or Webots bundle on Mac)."""
    ffmpeg = qa._find_binary("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not found")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:g}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        str(out_path),
    ]
    raw = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames)
    subprocess.run(cmd, input=raw, check=True)


def make_valid_trajectory(
    n_frames: int = 45,
    fps: float = 15.0,
    moving: bool = True,
    close_gripper: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (t, joints, gripper, action) within UR12e_2 joint limits."""
    t = np.arange(n_frames, dtype=np.float64) / fps
    if moving:
        q0 = np.linspace(-0.4, 0.4, n_frames)
        q1 = np.linspace(-1.5, -1.1, n_frames)
    else:
        q0 = np.full(n_frames, 0.1)
        q1 = np.full(n_frames, -1.2)
    joints = np.column_stack(
        [
            q0,
            q1,
            np.full(n_frames, -1.0),
            np.full(n_frames, -1.5),
            np.full(n_frames, -1.5),
            np.full(n_frames, 0.2),
        ]
    )
    if close_gripper and n_frames >= 4:
        grip = np.concatenate([np.zeros(n_frames // 2), np.ones(n_frames - n_frames // 2)])
    else:
        grip = np.zeros(n_frames)
    state = np.column_stack([joints, grip])
    action = np.vstack([state[1:], state[-1:]]) if n_frames > 0 else state.copy()
    return t, joints, grip, action


def write_raw_episode(
    folder: Path,
    *,
    n_frames: int = 45,
    fps: float = 15.0,
    width: int = 320,
    height: int = 240,
    clip_fraction: float = 0.14,
    tear_indices: set[int] | None = None,
    moving: bool = True,
    close_gripper: bool = True,
    clock_start: float = 1000.0,
    task: str | None = None,
    outcome: str = "success",
    skills: list[dict[str, Any]] | str | None = "default",
    cameras: tuple[str, ...] = ("cam1", "cam2"),
    joints_override: np.ndarray | None = None,
    action_override: np.ndarray | None = None,
    cam_meta_dims: dict[str, tuple[int, int]] | None = None,
    frame_override: dict[str, dict[int, bytes]] | None = None,
) -> Path:
    """Write a raw episode folder in read_episode --save format (episode.json + steps.npz + JPEGs + skills.jsonl)."""
    folder.mkdir(parents=True, exist_ok=True)
    if task is None:
        task = json.dumps(
            {
                "stage1": stage1_prompt("blue"),
                "stage2": stage2_prompt("blue", RouteDecision.KIT),
            }
        )
    cam_specs = []
    for c in cameras:
        spec: dict[str, Any] = {"name": c, "fps": fps}
        if cam_meta_dims and c in cam_meta_dims:
            spec["width"], spec["height"] = cam_meta_dims[c]
        cam_specs.append(spec)
    (folder / "episode.json").write_text(
        json.dumps(
            {
                "id": folder.name,
                "task": task,
                "outcome": outcome,
                "cameras": cam_specs,
                "robot": {"joint_names": [f"j{i}" for i in range(6)]},
                "gripper": {"open_width_m": 0.1384, "closed_width_m": 0.0148},
                "clock_start": clock_start,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    t, joints, grip, action = make_valid_trajectory(n_frames, fps, moving=moving, close_gripper=close_gripper)
    if joints_override is not None:
        joints = joints_override
    if action_override is not None:
        action = action_override

    np.savez(
        folder / "steps.npz",
        t=t,
        joints=joints,
        gripper=grip,
        action=action,
        fps=np.array(fps),
        clock_start=np.array(clock_start),
    )

    # Generate reusable clean/torn JPEGs so long-episode tests stay fast
    clean_jpeg = rgb_to_jpeg(make_rgb_frame(width, height, clip_fraction=clip_fraction, add_tear=False, seed=1))
    torn_jpeg = (
        rgb_to_jpeg(make_rgb_frame(width, height, clip_fraction=clip_fraction, add_tear=True, seed=2))
        if tear_indices
        else clean_jpeg
    )
    tear_set = tear_indices or set()
    for c in cameras:
        cdir = folder / c
        cdir.mkdir(exist_ok=True)
        overrides = (frame_override or {}).get(c, {})
        for i in range(n_frames):
            if i in overrides:
                data = overrides[i]
            elif i in tear_set:
                data = torn_jpeg
            else:
                data = clean_jpeg
            (cdir / f"{i:06d}.jpg").write_bytes(data)

    if skills == "default":
        dur = n_frames / fps if n_frames > 0 else 0.0
        mid = clock_start + dur * 0.5
        skill_rows = [
            {
                "skill": "approach_inspect",
                "stage": 1,
                "start": clock_start,
                "end": mid,
                "prompt": stage1_prompt("blue"),
            },
            {
                "skill": "pick_place",
                "stage": 2,
                "start": mid,
                "end": clock_start + dur,
                "prompt": stage2_prompt("blue", RouteDecision.KIT),
            },
        ]
        (folder / "skills.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in skill_rows),
            encoding="utf-8",
        )
    elif isinstance(skills, str):
        (folder / "skills.jsonl").write_text(skills, encoding="utf-8")
    elif isinstance(skills, list):
        (folder / "skills.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in skills),
            encoding="utf-8",
        )
    return folder


def build_lerobot_dataset(
    root: Path,
    episodes_spec: list[dict[str, Any]],
    *,
    fps: float = 15.0,
    declared_wh: tuple[int, int] = (640, 480),
    cameras: tuple[str, ...] = ("cam1", "cam2"),
    write_camera_views: bool = True,
    camera_views_override: dict[str, Any] | None = None,
) -> Path:
    """Create a real LeRobot v2 dataset (parquet + h264 MP4 + meta/*.json) matching mcap_to_lerobot.py."""
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)

    tasks_map: dict[str, int] = {}
    ep_rows: list[dict[str, Any]] = []
    total_frames = 0
    w_decl, h_decl = declared_wh

    for ep_idx, spec in enumerate(episodes_spec):
        n_pq = int(spec.get("parquet_frames", 30))
        n_vid = int(spec.get("video_frames", n_pq))
        meta_len = int(spec.get("meta_length", n_pq))
        task_text = spec.get("task", stage2_prompt("blue", RouteDecision.KIT))
        source = spec.get("source", f"ep_{ep_idx:03d}[0:{n_pq}]")
        vid_wh = spec.get("video_wh", declared_wh)
        clip_frac = float(spec.get("clip_fraction", 0.14))
        tear_indices = set(spec.get("tear_indices", ()))
        moving = bool(spec.get("moving", True))
        close_grip = bool(spec.get("close_gripper", True))

        tidx = tasks_map.setdefault(task_text, len(tasks_map))
        t, joints, grip, action = make_valid_trajectory(n_pq, fps, moving=moving, close_gripper=close_grip)
        state = np.column_stack([joints, grip]).astype(np.float32)
        action_arr = action.astype(np.float32)
        if "state_override" in spec:
            state = spec["state_override"].astype(np.float32)
        if "action_override" in spec:
            action_arr = spec["action_override"].astype(np.float32)

        chunk = ep_idx // 1000
        pq_path = root / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet"
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(
            {
                "observation.state": list(state),
                "action": list(action_arr),
                "timestamp": t.astype(np.float32),
                "frame_index": np.arange(n_pq, dtype=np.int64),
                "episode_index": np.full(n_pq, ep_idx, dtype=np.int64),
                "index": np.arange(total_frames, total_frames + n_pq, dtype=np.int64),
                "task_index": np.full(n_pq, tidx, dtype=np.int64),
                "next.reward": np.zeros(n_pq, dtype=np.float32),
                "next.done": np.arange(n_pq) == max(n_pq - 1, 0),
            }
        )
        df.to_parquet(pq_path)

        vw, vh = vid_wh
        clean_rgb = make_rgb_frame(vw, vh, clip_fraction=clip_frac, add_tear=False, seed=10 + ep_idx)
        torn_rgb = (
            make_rgb_frame(vw, vh, clip_fraction=clip_frac, add_tear=True, seed=20 + ep_idx)
            if tear_indices
            else clean_rgb
        )
        vid_frames = [torn_rgb if i in tear_indices else clean_rgb for i in range(n_vid)]
        for cam in cameras:
            vpath = root / f"videos/chunk-{chunk:03d}/observation.images.{cam}/episode_{ep_idx:06d}.mp4"
            if spec.get("skip_video") != cam:
                encode_mp4(vid_frames, vpath, fps=fps)

        ep_rows.append(
            {
                "episode_index": ep_idx,
                "tasks": [task_text],
                "length": meta_len,
                "source": source,
            }
        )
        total_frames += n_pq

    features: dict[str, Any] = {
        f"observation.images.{cam}": {
            "dtype": "video",
            "shape": [h_decl, w_decl, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": h_decl,
                "video.width": w_decl,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": fps,
                "video.channels": 3,
                "has_audio": False,
            },
        }
        for cam in cameras
    }
    names = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3", "gripper"]
    features |= {
        "observation.state": {"dtype": "float32", "shape": [7], "names": names},
        "action": {"dtype": "float32", "shape": [7], "names": names},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "next.reward": {"dtype": "float32", "shape": [1], "names": None},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
    }
    info = {
        "codebase_version": "v2.1",
        "robot_type": "ur12e",
        "total_episodes": len(ep_rows),
        "total_frames": total_frames,
        "total_tasks": len(tasks_map),
        "total_videos": len(ep_rows) * len(cameras),
        "total_chunks": (len(ep_rows) - 1) // 1000 + 1 if ep_rows else 0,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{len(ep_rows)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (meta / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (meta / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ep_rows), encoding="utf-8")
    (meta / "tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": idx, "task": txt}) + "\n" for txt, idx in tasks_map.items()),
        encoding="utf-8",
    )
    if write_camera_views:
        if camera_views_override is not None:
            views_data = camera_views_override
        else:
            repo_views = load_views()
            views_data = {
                cam: {
                    "crop": list(view.crop),
                    "flipped": bool(view.needs_flip),
                    "box_px": list(crop_box(view, w_decl, h_decl)),
                }
                for cam, view in repo_views.items()
                if cam in cameras
            }
        (meta / "camera_views.json").write_text(json.dumps(views_data, indent=2), encoding="utf-8")

    return root


# ---------------------------------------------------------------------------
# Unit tests: CLI, Highlight Clipping, Torn Rows
# ---------------------------------------------------------------------------


def test_cli_help_and_missing_inputs(capsys):
    with pytest.raises(SystemExit) as exc:
        qa.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for flag in (
        "--raw-dir",
        "--lerobot-dir",
        "--strict",
        "--output-json",
        "--exclude-out",
        "--max-clip-ratio",
        "--max-torn-frame-rate",
        "--max-duration-s",
    ):
        assert flag in out

    with pytest.raises(SystemExit) as exc2:
        qa.main([])
    assert exc2.value.code == 2


def test_highlight_clip_ratio_matches_pre_vs_post_1358():
    post_1358 = make_rgb_frame(320, 240, clip_fraction=0.14)
    pre_1358 = make_rgb_frame(320, 240, clip_fraction=0.33)
    saturated_yellow = np.full((120, 160, 3), [255, 255, 0], dtype=np.uint8)

    r_post = qa.compute_highlight_clip_ratio(post_1358)
    r_pre = qa.compute_highlight_clip_ratio(pre_1358)
    r_sat = qa.compute_highlight_clip_ratio(saturated_yellow)

    assert 0.12 <= r_post <= 0.16
    assert 0.31 <= r_pre <= 0.35
    assert r_sat == 0.0


def test_torn_row_detector_calls_forgis_inspector_and_fallback(monkeypatch):
    import forgis.inspector as insp

    calls: list[tuple[tuple[int, ...], float, float]] = []

    def spy_detect(bgr: np.ndarray, abs_thresh: float = 14.0, mult_thresh: float = 5.0) -> np.ndarray:
        calls.append((bgr.shape, abs_thresh, mult_thresh))
        return qa._detect_torn_rows_numpy(bgr, abs_thresh=abs_thresh, mult_thresh=mult_thresh)

    monkeypatch.setattr(insp, "detect_torn_rows", spy_detect)

    clean = make_rgb_frame(320, 240, clip_fraction=0.0, add_tear=False, seed=4)
    torn = make_rgb_frame(320, 240, clip_fraction=0.0, add_tear=True, seed=5)

    mask_clean, backend1 = qa.detect_torn_rows_compat(clean, abs_thresh=14.0, mult_thresh=5.0)
    mask_torn, backend2 = qa.detect_torn_rows_compat(torn, abs_thresh=14.0, mult_thresh=5.0)

    assert backend1 == "forgis.inspector" and backend2 == "forgis.inspector"
    assert len(calls) == 2 and calls[0] == ((240, 320, 3), 14.0, 5.0)
    assert int(np.count_nonzero(mask_clean)) == 0
    assert int(np.count_nonzero(mask_torn)) >= 8

    # Verify fallback when forgis.inspector.detect_torn_rows raises ImportError (e.g. no cv2)
    def missing_cv2(*args, **kwargs):
        raise ImportError("No module named 'cv2'")

    monkeypatch.setattr(insp, "detect_torn_rows", missing_cv2)
    mask_fb, backend_fb = qa.detect_torn_rows_compat(torn)
    assert backend_fb == "numpy_fallback"
    assert int(np.count_nonzero(mask_fb)) >= 8


# ---------------------------------------------------------------------------
# Raw MCAP directory checks (Good + Failing cases for all 6 checks)
# ---------------------------------------------------------------------------


def test_raw_dir_good_episode_passes(tmp_path):
    raw_root = tmp_path / "raw"
    write_raw_episode(raw_root / "ep_good_01", n_frames=45, width=320, height=240, clip_fraction=0.14)
    out_json = tmp_path / "report.json"
    out_excl = tmp_path / "exclude.txt"

    rc = qa.main(
        [
            "--raw-dir",
            str(raw_root),
            "--strict",
            "--output-json",
            str(out_json),
            "--exclude-out",
            str(out_excl),
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text())
    assert rep["overall_passed"] is True
    assert rep["summary"]["passed"] == 1
    assert rep["summary"]["failed"] == 0
    assert rep["summary"]["warned"] == 0
    assert out_excl.read_text() == ""


def test_raw_dir_overexposure_and_threshold_override(tmp_path):
    raw_root = tmp_path / "raw"
    write_raw_episode(raw_root / "ep_glare", n_frames=30, clip_fraction=0.33)
    out_json = tmp_path / "report.json"

    rc = qa.main(["--raw-dir", str(raw_root), "--strict", "--output-json", str(out_json)])
    assert rc == 1
    rep = json.loads(out_json.read_text())
    codes = {e["code"] for e in rep["runs"][0]["episodes"][0]["errors"]}
    assert "OVEREXPOSED" in codes

    # Raising CLI threshold allows it to pass
    rc2 = qa.main(
        [
            "--raw-dir",
            str(raw_root),
            "--strict",
            "--max-clip-ratio",
            "0.40",
            "--warn-clip-ratio",
            "0.38",
        ]
    )
    assert rc2 == 0


def test_raw_dir_gige_torn_rows_fails(tmp_path):
    raw_root = tmp_path / "raw"
    # 6 of 30 frames torn = 20% > 10% limit
    write_raw_episode(raw_root / "ep_torn", n_frames=30, clip_fraction=0.05, tear_indices={2, 6, 10, 14, 18, 22})
    out_json = tmp_path / "report.json"

    rc = qa.main(["--raw-dir", str(raw_root), "--strict", "--sample-frames", "30", "--output-json", str(out_json)])
    assert rc == 1
    rep = json.loads(out_json.read_text())
    codes = {e["code"] for e in rep["runs"][0]["episodes"][0]["errors"]}
    assert "TORN_ROWS" in codes


def test_raw_dir_resolution_and_aspect_drift(tmp_path):
    raw_root = tmp_path / "raw"
    # 2 episodes at 320x240 (4:3), 1 episode at 640x480 (cross-episode drift), 1 at 320x180 (16:9 aspect drift),
    # and 1 with intra-episode resolution switch
    write_raw_episode(raw_root / "ep_res_a", n_frames=30, width=320, height=240)
    write_raw_episode(raw_root / "ep_res_b", n_frames=30, width=320, height=240)
    write_raw_episode(raw_root / "ep_res_hi", n_frames=30, width=640, height=480)
    write_raw_episode(raw_root / "ep_aspect_bad", n_frames=30, width=320, height=180)
    alt_jpeg = rgb_to_jpeg(make_rgb_frame(160, 120, clip_fraction=0.10))
    write_raw_episode(
        raw_root / "ep_intra_drift",
        n_frames=30,
        width=320,
        height=240,
        frame_override={"cam1": {15: alt_jpeg}},
    )

    out_json = tmp_path / "report.json"
    rc = qa.main(["--raw-dir", str(raw_root), "--strict", "--sample-frames", "30", "--output-json", str(out_json)])
    assert rc == 1
    rep = json.loads(out_json.read_text())
    by_id = {ep["id"]: {e["code"] for e in ep["errors"]} for ep in rep["runs"][0]["episodes"]}
    assert by_id["ep_res_a"] == set()
    assert by_id["ep_res_b"] == set()
    assert "RESOLUTION_DRIFT_ACROSS_EPISODES" in by_id["ep_res_hi"]
    assert "ASPECT_RATIO_DRIFT" in by_id["ep_aspect_bad"]
    assert "RESOLUTION_DRIFT_INTRA_EPISODE" in by_id["ep_intra_drift"]


def test_raw_dir_flora_120s_and_short_episodes(tmp_path):
    raw_root = tmp_path / "raw"
    # 125 seconds @ 15 fps = 1875 frames (use sample_frames=10 for speed)
    write_raw_episode(raw_root / "ep_too_long", n_frames=1875, fps=15.0, width=64, height=48)
    write_raw_episode(raw_root / "ep_too_short", n_frames=8, fps=15.0, width=64, height=48)
    write_raw_episode(raw_root / "ep_empty", n_frames=0, fps=15.0, width=64, height=48, skills=[])

    out_json = tmp_path / "report.json"
    rc = qa.main(["--raw-dir", str(raw_root), "--strict", "--sample-frames", "10", "--output-json", str(out_json)])
    assert rc == 1
    rep = json.loads(out_json.read_text())
    by_id = {ep["id"]: {e["code"] for e in ep["errors"]} for ep in rep["runs"][0]["episodes"]}
    assert "FLORA_MAX_DURATION_EXCEEDED" in by_id["ep_too_long"]
    assert "EPISODE_TOO_SHORT" in by_id["ep_too_short"]
    assert "EMPTY_EPISODE" in by_id["ep_empty"]


def test_raw_dir_skills_jsonl_and_prompt_canonicality(tmp_path):
    raw_root = tmp_path / "raw"
    # 1. Invalid JSONL
    write_raw_episode(raw_root / "ep_bad_json", skills="{not valid json\n")
    # 2. Non-monotonic timestamps
    write_raw_episode(
        raw_root / "ep_non_mono",
        clock_start=1000.0,
        skills=[
            {"skill": "s1", "stage": 1, "start": 1002.0, "end": 1003.0, "prompt": stage1_prompt("blue")},
            {"skill": "s2", "stage": 2, "start": 1001.0, "end": 1002.5, "prompt": stage2_prompt("blue", RouteDecision.KIT)},
        ],
    )
    # 3. Out-of-bounds timestamps (relative 0..3 when clock is 1000..1003)
    write_raw_episode(
        raw_root / "ep_oob",
        clock_start=1000.0,
        skills=[
            {"skill": "s1", "stage": 1, "start": 0.0, "end": 1.5, "prompt": stage1_prompt("blue")},
            {"skill": "s2", "stage": 2, "start": 1.5, "end": 3.0, "prompt": stage2_prompt("blue", RouteDecision.KIT)},
        ],
    )
    # 4. Empty prompt
    write_raw_episode(
        raw_root / "ep_empty_prompt",
        clock_start=1000.0,
        skills=[
            {"skill": "s1", "stage": 1, "start": 1000.0, "end": 1001.5, "prompt": "   "},
            {"skill": "s2", "stage": 2, "start": 1001.5, "end": 1003.0, "prompt": stage2_prompt("blue", RouteDecision.KIT)},
        ],
    )
    # 5. Non-canonical prompt drift (WARN by default, FAIL under --strict-prompts)
    write_raw_episode(
        raw_root / "ep_drift_prompt",
        clock_start=1000.0,
        task="grab that shiny blue part please",
        skills=[
            {"skill": "s1", "stage": 1, "start": 1000.0, "end": 1001.5, "prompt": "hover over part"},
            {"skill": "s2", "stage": 2, "start": 1001.5, "end": 1003.0, "prompt": "grab that shiny blue part please"},
        ],
    )

    out_json = tmp_path / "report.json"
    qa.main(["--raw-dir", str(raw_root), "--output-json", str(out_json)])
    rep = json.loads(out_json.read_text())
    errs = {ep["id"]: {e["code"] for e in ep["errors"]} for ep in rep["runs"][0]["episodes"]}
    warns = {ep["id"]: {w["code"] for w in ep["warnings"]} for ep in rep["runs"][0]["episodes"]}

    assert "SKILLS_INVALID_JSON" in errs["ep_bad_json"]
    assert "SKILLS_NON_MONOTONIC" in errs["ep_non_mono"]
    assert "SKILLS_OUT_OF_BOUNDS" in errs["ep_oob"]
    assert "EMPTY_PROMPT" in errs["ep_empty_prompt"]
    assert errs["ep_drift_prompt"] == set()
    assert "NON_CANONICAL_PROMPT" in warns["ep_drift_prompt"]

    # With --strict-prompts, ep_drift_prompt becomes FAIL
    out_strict = tmp_path / "report_strict.json"
    rc = qa.main(
        [
            "--raw-dir",
            str(raw_root / "ep_drift_prompt"),
            "--strict",
            "--strict-prompts",
            "--output-json",
            str(out_strict),
        ]
    )
    assert rc == 1
    rep_s = json.loads(out_strict.read_text())
    assert "NON_CANONICAL_PROMPT" in {e["code"] for e in rep_s["runs"][0]["episodes"][0]["errors"]}


def test_raw_dir_external_skill_logs_dir(tmp_path):
    raw_root = tmp_path / "raw"
    logs_dir = tmp_path / "skills"
    logs_dir.mkdir()
    write_raw_episode(raw_root / "ep_ext", n_frames=45, clock_start=500.0, skills=None)
    (logs_dir / "ep_ext.skills.jsonl").write_text(
        json.dumps({"skill": "s1", "stage": 1, "start": 500.0, "end": 501.5, "prompt": stage1_prompt("beige")}) + "\n"
        + json.dumps({"skill": "s2", "stage": 2, "start": 501.5, "end": 503.0, "prompt": stage2_prompt("beige", RouteDecision.REJECT)}) + "\n",
        encoding="utf-8",
    )
    rc = qa.main(["--raw-dir", str(raw_root), "--skill-logs", str(logs_dir), "--strict", "--require-skills"])
    assert rc == 0


def test_raw_dir_telemetry_nan_range_zero_motion_and_flat_gripper(tmp_path):
    raw_root = tmp_path / "raw"
    _, joints, grip, action = make_valid_trajectory(45, 15.0)

    # 1. NaN in joints
    j_nan = joints.copy()
    j_nan[10, 2] = np.nan
    write_raw_episode(raw_root / "ep_nan", joints_override=j_nan)

    # 2. Out-of-range joint (e.g. degrees instead of radians, or shoulder_lift > 0)
    j_oor = joints.copy()
    j_oor[5, 0] = 45.0
    write_raw_episode(raw_root / "ep_oor", joints_override=j_oor)

    # 3. Zero motion
    write_raw_episode(raw_root / "ep_static", moving=False, close_gripper=True)

    # 4. Flat gripper on whole/stage-2 episode -> FAIL
    write_raw_episode(raw_root / "ep_flat_grip", moving=True, close_gripper=False)

    # 5. Flat gripper on stage-1-only episode -> PASS
    write_raw_episode(
        raw_root / "ep_stage1_flat_ok",
        moving=True,
        close_gripper=False,
        task=json.dumps({"stage1": stage1_prompt("black")}),
        skills=[{"skill": "approach", "stage": 1, "start": 1000.0, "end": 1003.0, "prompt": stage1_prompt("black")}],
    )

    out_json = tmp_path / "report.json"
    rc = qa.main(["--raw-dir", str(raw_root), "--strict", "--output-json", str(out_json)])
    assert rc == 1
    rep = json.loads(out_json.read_text())
    errs = {ep["id"]: {e["code"] for e in ep["errors"]} for ep in rep["runs"][0]["episodes"]}

    assert "NON_FINITE_VALUES" in errs["ep_nan"]
    assert "JOINT_OUT_OF_RANGE" in errs["ep_oor"]
    assert "ZERO_MOTION" in errs["ep_static"]
    assert "FLAT_GRIPPER" in errs["ep_flat_grip"]
    assert errs["ep_stage1_flat_ok"] == set()


# ---------------------------------------------------------------------------
# LeRobot v2 Dataset Tests (Good + Failing cases)
# ---------------------------------------------------------------------------


def test_lerobot_v2_good_dataset_passes(tmp_path):
    ds = build_lerobot_dataset(
        tmp_path / "dataset",
        [
            {
                "source": "ep_001[15:45]",
                "parquet_frames": 30,
                "task": stage1_prompt("blue"),
                "close_gripper": False,  # Stage 1 flat open gripper is valid
            },
            {
                "source": "ep_001[45:90]",
                "parquet_frames": 45,
                "task": stage2_prompt("blue", RouteDecision.KIT),
                "close_gripper": True,
            },
        ],
    )
    out_json = tmp_path / "lerobot_report.json"
    out_excl = tmp_path / "lerobot_exclude.txt"

    rc = qa.main(
        [
            "--lerobot-dir",
            str(ds),
            "--strict",
            "--fail-on-warn",
            "--output-json",
            str(out_json),
            "--exclude-out",
            str(out_excl),
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text())
    assert rep["overall_passed"] is True
    assert rep["summary"]["total_episodes"] == 2
    assert rep["summary"]["passed"] == 2
    assert rep["summary"]["dataset_errors"] == 0
    assert rep["summary"]["dataset_warnings"] == 0
    assert out_excl.read_text() == ""


def test_lerobot_v2_catches_all_failure_modes(tmp_path):
    # Create a dataset with multiple distinct failing episodes + drifted camera_views.json
    _, joints, grip, action = make_valid_trajectory(30, 15.0)
    bad_action = action.copy()
    bad_action[4, 1] = np.inf

    ds = build_lerobot_dataset(
        tmp_path / "bad_ds",
        [
            # 0: parquet vs video frame mismatch
            {"source": "ep_mismatch[0:30]", "parquet_frames": 30, "video_frames": 22},
            # 1: overexposed video (>30% clipped)
            {"source": "ep_glare[0:30]", "parquet_frames": 30, "clip_fraction": 0.34},
            # 2: GigE torn rows in video
            {
                "source": "ep_torn[0:30]",
                "parquet_frames": 30,
                "clip_fraction": 0.05,
                "tear_indices": {3, 7, 11, 15, 19, 23},
            },
            # 3: video resolution != meta/info.json (320x240 vs 640x480)
            {"source": "ep_res[0:30]", "parquet_frames": 30, "video_wh": (320, 240)},
            # 4: Inf in action
            {"source": "ep_inf[0:30]", "parquet_frames": 30, "action_override": bad_action},
            # 5: exceeds Flora 120s limit (meta_length / parquet_frames = 1850 @ 15fps = 123.3s; skip video for speed)
            {
                "source": "ep_long[0:1850]",
                "parquet_frames": 1850,
                "video_frames": 5,
                "skip_video": "cam2",
            },
        ],
        camera_views_override={
            "cam1": {
                "crop": [0.1, 0.1, 0.9, 0.9],  # drifted from config/cameras.json
                "flipped": False,
                "box_px": [0, 0, 100, 100],  # wrong box_px for 640x480
            }
        },
    )

    out_json = tmp_path / "bad_report.json"
    out_excl = tmp_path / "bad_exclude.txt"
    rc = qa.main(
        [
            "--lerobot-dir",
            str(ds),
            "--strict",
            "--sample-frames",
            "30",
            "--output-json",
            str(out_json),
            "--exclude-out",
            str(out_excl),
        ]
    )
    assert rc == 1
    rep = json.loads(out_json.read_text())
    ds_errs = {e["code"] for e in rep["runs"][0]["dataset_errors"]}
    assert "CAMERA_VIEWS_BOX_MISMATCH" in ds_errs
    assert "CAMERA_VIEWS_CONFIG_DRIFT" in ds_errs

    errs = {ep["id"]: {e["code"] for e in ep["errors"]} for ep in rep["runs"][0]["episodes"]}
    assert "PARQUET_VIDEO_FRAME_MISMATCH" in errs["ep_mismatch[0:30]"]
    assert "OVEREXPOSED" in errs["ep_glare[0:30]"]
    assert "TORN_ROWS" in errs["ep_torn[0:30]"]
    assert "VIDEO_META_RESOLUTION_MISMATCH" in errs["ep_res[0:30]"]
    assert "NON_FINITE_VALUES" in errs["ep_inf[0:30]"]
    assert "FLORA_MAX_DURATION_EXCEEDED" in errs["ep_long[0:1850]"]
    assert "MISSING_VIDEO" in errs["ep_long[0:1850]"]

    # Exclude list strips [a:b] slice suffixes so mcap_to_lerobot.py --exclude consumes it directly
    excluded = out_excl.read_text().splitlines()
    assert excluded == ["ep_glare", "ep_inf", "ep_long", "ep_mismatch", "ep_res", "ep_torn"]


# ---------------------------------------------------------------------------
# End-to-End --exclude-out Compatibility with scripts/mcap_to_lerobot.py
# ---------------------------------------------------------------------------


def test_exclude_out_consumed_directly_by_mcap_to_lerobot(tmp_path, monkeypatch):
    """Verify --exclude-out output works verbatim with `scripts/mcap_to_lerobot.py --exclude`."""
    raw_root = tmp_path / "episodes"
    write_raw_episode(raw_root / "ep_good_1", n_frames=45, clip_fraction=0.14)
    write_raw_episode(raw_root / "ep_bad_glare", n_frames=45, clip_fraction=0.35)
    write_raw_episode(raw_root / "ep_bad_static", n_frames=45, moving=False)

    excl_path = tmp_path / "qa_exclude.txt"
    # Advisory mode (no --strict) returns 0 even with failures, and still writes --exclude-out
    rc_advisory = qa.main(["--raw-dir", str(raw_root), "--exclude-out", str(excl_path)])
    assert rc_advisory == 0
    lines = excl_path.read_text().splitlines()
    assert lines == ["ep_bad_glare", "ep_bad_static"]

    # Strict mode returns 1 on the same directory
    rc_strict = qa.main(["--raw-dir", str(raw_root), "--strict"])
    assert rc_strict == 1

    # Feed excl_path directly into scripts/mcap_to_lerobot.py's exact main() --exclude pipeline
    # (stub out read_episode import if mcap isn't installed so we exercise mcap_to_lerobot.main verbatim)
    import types

    if "read_episode" not in sys.modules:
        fake_re = types.ModuleType("read_episode")
        fake_re.read = lambda folder, fps=None: {}  # type: ignore[attr-defined]
        sys.modules["read_episode"] = fake_re

    import mcap_to_lerobot as conv

    converted_names: list[str] = []

    def fake_convert(folders, out, *args, **kwargs):
        converted_names.extend(f.name for f in folders)
        return {
            "episodes_in": len(folders),
            "written": len(folders),
            "split": 0,
            "by_skill_log": 0,
            "whole": len(folders),
            "gripper_commands": 0,
            "servo_actions": 0,
            "stage1_fallback": 0,
            "stage1_only": 0,
            "task_overrides": 0,  # PR #29: main() prints it
            "skipped": [],
        }

    monkeypatch.setattr(conv, "convert", fake_convert)
    rc_conv = conv.main(
        [
            str(raw_root),
            "--out",
            str(tmp_path / "converted_out"),
            "--exclude",
            str(excl_path),
            "--no-crop",
        ]
    )
    assert rc_conv == 0
    assert converted_names == ["ep_good_1"]


def test_lerobot_v2_missing_camera_views_and_prompt_drift(tmp_path):
    ds = build_lerobot_dataset(
        tmp_path / "ds_warn",
        [
            {
                "source": "ep_drift[0:30]",
                "parquet_frames": 30,
                "task": "move the blue thing over there",
            }
        ],
        write_camera_views=False,
    )
    out_json = tmp_path / "warn.json"
    rc = qa.main(["--lerobot-dir", str(ds), "--strict", "--output-json", str(out_json)])
    assert rc == 0  # warnings alone do not fail --strict unless --fail-on-warn or --strict-prompts
    rep = json.loads(out_json.read_text())
    ds_warns = {w["code"] for w in rep["runs"][0]["dataset_warnings"]}
    ep_warns = {w["code"] for w in rep["runs"][0]["episodes"][0]["warnings"]}
    assert "CAMERA_VIEWS_MISSING" in ds_warns
    assert "NON_CANONICAL_PROMPT" in ep_warns

    # --strict --fail-on-warn fails
    rc2 = qa.main(["--lerobot-dir", str(ds), "--strict", "--fail-on-warn"])
    assert rc2 == 1


def test_raw_mcap_bag_path_and_graceful_missing_mcap(tmp_path, monkeypatch):
    # Create an episode folder with bag/bag_0.mcap and invalid skills.jsonl
    ep_dir = tmp_path / "mcap_eps" / "ep_mcap_01"
    (ep_dir / "bag").mkdir(parents=True)
    (ep_dir / "bag" / "bag_0.mcap").write_bytes(b"placeholder")
    (ep_dir / "episode.json").write_text(
        json.dumps({"task": stage2_prompt("black", RouteDecision.KIT), "outcome": "success"}),
        encoding="utf-8",
    )
    (ep_dir / "skills.jsonl").write_text("not-json\n", encoding="utf-8")

    # Force ImportError on read_episode to verify graceful error + skills.jsonl still validated
    def fail_import(folder: Path):
        raise ImportError("mcap / mcap-ros2-support required to read raw .mcap bags")

    run = qa.validate_raw_dir(tmp_path / "mcap_eps", qa.QAConfig(), reader=fail_import)
    assert len(run.episodes) == 1
    codes = {e.code for e in run.episodes[0].errors}
    assert "MCAP_READER_UNAVAILABLE" in codes
    assert "SKILLS_INVALID_JSON" in codes


def test_combined_raw_and_lerobot_and_subprocess_cli(tmp_path):
    raw_root = tmp_path / "raw"
    write_raw_episode(raw_root / "ep_raw_ok", n_frames=30, width=320, height=240, clip_fraction=0.12)
    ds = build_lerobot_dataset(
        tmp_path / "ds_ok",
        [{"source": "ep_lr_ok[0:30]", "parquet_frames": 30, "task": stage2_prompt("beige", RouteDecision.KIT)}],
    )
    out_json = tmp_path / "combined.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "qa_episodes.py"),
            "--raw-dir",
            str(raw_root),
            "--lerobot-dir",
            str(ds),
            "--strict",
            "--output-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "=== QA Report: raw" in proc.stdout
    assert "=== QA Report: lerobot" in proc.stdout
    rep = json.loads(out_json.read_text())
    assert rep["overall_passed"] is True
    assert rep["summary"]["total_episodes"] == 2
    assert rep["summary"]["passed"] == 2

