"""cd /home/yubow/forgis-hack && sim/.venv/bin/python -m pytest sim/tests/test_lerobot_writer.py -q

Synthetic episodes (random frames, smooth joints) through the sim writer, read back with pandas / pyarrow / OpenCV, and
diffed against PR #1's own converter (scripts/mcap_to_lerobot.py, or origin/pr/1's from git) on the same data.
Needs ffmpeg / ffprobe. No cell, no GPU.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from forgis.camera_view import apply_view, load_views
from sim.twin import lerobot_writer as lw

REPO = Path(__file__).resolve().parents[2]
CFG = {  # what sim/cell.yaml gives the writer
    "gripper": {"open_width_m": 0.1384, "closed_width_m": 0.0148},
    "cameras": {"cam2": {"enabled": True}, "cam1": {"enabled": True, "image_rotated_180": True}},
    "episode": {"fps": 15, "image_size": {"cam2": [640, 480], "cam1": [640, 480]}},
}
HOME = np.radians([-90.0, -90.0, 90.0, -90.0, -90.0, 0.0])
PROMPT = "approach and inspect the blue terminal block"


def random_frames(rng: np.random.Generator, n: int, size=(1024, 768)) -> list[np.ndarray]:
    """n random but smooth RGB frames drifting sideways, with a white square near the top left (orientation)."""
    w, h = size
    base = cv2.resize(rng.integers(0, 256, (6, 8, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    base[h // 10:h // 4, w // 10:w // 5] = 255
    return [np.roll(base, 3 * k, axis=1) for k in range(n)]


def episode(rng: np.random.Generator, n: int, extra: bool) -> dict:
    """Min-jerk move from near home to a random goal, then ~1 s still; joints and gripper (n or n + 1 rows)."""
    rows = n + 1 if extra else n
    s = np.clip(np.arange(rows) / (n - 15), 0.0, 1.0)
    blend = 10 * s**3 - 15 * s**4 + 6 * s**5
    start = HOME + rng.uniform(-0.1, 0.1, 6)
    goal = HOME + rng.uniform(-0.3, 0.3, 6)
    return {"joints": start + blend[:, None] * (goal - start), "gripper": np.zeros(rows),
            "cam1": random_frames(rng, n), "cam2": random_frames(rng, n)}


@pytest.fixture(scope="module")
def episodes() -> list[dict]:
    rng = np.random.default_rng(7)
    return [episode(rng, 40, extra=True), episode(rng, 47, extra=False)]


@pytest.fixture(scope="module")
def sim_ds(tmp_path_factory, episodes) -> Path:
    root = tmp_path_factory.mktemp("sim") / "ds"
    writer = lw.EpisodeWriter(root, CFG)
    for k, e in enumerate(episodes):
        assert writer.add_episode(e["cam1"], e["cam2"], e["joints"], e["gripper"], PROMPT, source=f"test_{k}") == k
    summary = writer.finalize()
    assert summary["episodes"] == 2 and summary["frames"] == 87 and summary["cameras"] == ["cam1", "cam2"]
    return root


def decode(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.array(frames)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


def meta(root: Path, name: str):
    text = (root / "meta" / name).read_text()
    return json.loads(text) if name.endswith(".json") else [json.loads(line) for line in text.splitlines()]


def test_pr1_test_expectations_hold(sim_ds):
    """What PR #1's tests/test_mcap_to_lerobot.py asserts of its output, asserted of ours."""
    info = meta(sim_ds, "info.json")
    assert info["total_episodes"] == 2 and info["features"]["observation.images.cam2"]["shape"] == [480, 640, 3]
    assert info["features"]["observation.images.cam1"]["shape"] == [480, 640, 3]
    assert info["fps"] == 15.0 and info["source"] == "sim" and info["sim"]["flip"] == ["cam1"]
    assert [t["task"] for t in meta(sim_ds, "tasks.jsonl")] == [PROMPT]
    modality = meta(sim_ds, "modality.json")
    assert modality["video"]["wrist"]["original_key"] == "observation.images.cam2"
    assert modality["video"]["front"]["original_key"] == "observation.images.cam1"
    assert modality["annotation"] == {"human.task_description": {"original_key": "task_index"}}
    assert [e["source"] for e in meta(sim_ds, "episodes.jsonl")] == ["sim:test_0", "sim:test_1"]
    total = 0
    for e in range(2):
        df = pd.read_parquet(sim_ds / f"data/chunk-000/episode_{e:06d}.parquet")
        assert len(df.iloc[0]["observation.state"]) == 7 and df["index"].iloc[0] == total
        total += len(df)
        for cam in ("cam1", "cam2"):
            assert (sim_ds / f"videos/chunk-000/observation.images.{cam}/episode_{e:06d}.mp4").stat().st_size > 0
    assert total == info["total_frames"]
    first = pd.read_parquet(sim_ds / "data/chunk-000/episode_000000.parquet")
    assert first["action"].iloc[0][0] != first["observation.state"].iloc[0][0]  # action is the next step
    assert lw.check_dataset(sim_ds) == []


def test_read_back_columns(sim_ds, episodes):
    schema = pq.read_schema(sim_ds / "data/chunk-000/episode_000000.parquet")
    types_ = {f.name: f.type for f in schema}
    assert types_ == {"observation.state": pa.list_(pa.float32()), "action": pa.list_(pa.float32()),
                      "timestamp": pa.float32(), "frame_index": pa.int64(), "episode_index": pa.int64(),
                      "index": pa.int64(), "task_index": pa.int64(), "next.reward": pa.float32(),
                      "next.done": pa.bool_()}
    open_g, closed_g = lw.gripper_to_dataset([0.0, 1.0])
    assert abs(open_g - (0.140 - 0.1384) / 0.140) < 1e-9 and abs(closed_g - (0.140 - 0.0148) / 0.140) < 1e-9
    for k, e in enumerate(episodes):
        df = pd.read_parquet(sim_ds / f"data/chunk-000/episode_{k:06d}.parquet")
        n = len(e["cam2"])
        state, action = np.stack(df["observation.state"].to_numpy()), np.stack(df["action"].to_numpy())
        assert state.dtype == np.float32 and state.shape == (n, 7) and action.shape == (n, 7)
        np.testing.assert_array_equal(state[:, :6], e["joints"][:n].astype(np.float32))
        assert np.allclose(state[:, 6], open_g)
        next_joints = e["joints"][1:n + 1] if len(e["joints"]) > n else np.vstack([e["joints"][1:], e["joints"][-1:]])
        np.testing.assert_array_equal(action[:, :6], next_joints.astype(np.float32))
        assert np.all(action[:, 6] == 0.0)  # the gripper commanded open (binary), as PR #1 takes /gripper/command
        np.testing.assert_allclose(df["timestamp"], np.arange(n) / 15.0, atol=1e-6)
        assert df["next.done"].tolist() == [False] * (n - 1) + [True] and (df["episode_index"] == k).all()
        # smooth: the joints move under the 0.5 rad/s servo cap and end still
        assert np.max(np.abs(np.diff(state[:, :6], axis=0))) * 15 < 0.5 and np.allclose(state[-10:, :6], state[-1, :6])


def test_read_back_videos(sim_ds, episodes):
    views = load_views()
    for k, e in enumerate(episodes):
        n = len(e["cam2"])
        for cam in ("cam1", "cam2"):
            path = sim_ds / f"videos/chunk-000/observation.images.{cam}/episode_{k:06d}.mp4"
            p = lw.probe_video(path)
            assert (p["codec_name"], p["pix_fmt"], p["width"], p["height"]) == ("h264", "yuv420p", 640, 480)
            assert p["r_frame_rate"] == "15/1" and p["nb_read_packets"] == n and p["audio_streams"] == 0
            assert "mp4" in p["format_name"]
            video = decode(path)
            assert video.shape == (n, 480, 640, 3)
            sent = np.array([lw.dataset_frame(f) for f in e[cam]])
            upright = sent[:, ::-1, ::-1] if cam == "cam1" else sent
            expected = np.array([apply_view(f, views[cam]) for f in upright]) if cam in views else upright
            assert psnr(video, expected) > 30, cam
            if cam == "cam1":
                assert psnr(video, sent) < psnr(video, expected) - 10  # turned 180 degrees + cropped as PR #7
    first = decode(sim_ds / "videos/chunk-000/observation.images.cam2/episode_000000.mp4")[0]
    assert first[480 // 10 + 20:480 // 4 - 20, 640 // 10 + 20:640 // 5 - 10].min() > 200  # the square, top left


def test_stats_as_gr00t_computes_them(sim_ds):
    stats, info = meta(sim_ds, "stats.json"), meta(sim_ds, "info.json")
    frames = pd.concat([pd.read_parquet(p) for p in sorted(sim_ds.glob("data/*/*.parquet"))])
    floats = ["observation.state", "action", "timestamp", "next.reward"]
    assert set(stats) == set(floats) | {"__fingerprints__"}
    for f in floats:
        x = np.vstack([np.asarray(v, dtype=np.float32) for v in frames[f]])
        np.testing.assert_allclose(stats[f]["mean"], x.mean(0), rtol=1e-6)
        np.testing.assert_allclose(stats[f]["q99"], np.quantile(x, 0.99, axis=0), rtol=1e-6)
        assert set(stats[f]) == {"mean", "std", "min", "max", "q01", "q99"}
        payload = json.dumps({"feature": f, "dtype": info["features"][f]["dtype"],
                              "shape": info["features"][f]["shape"]}, sort_keys=True, separators=(",", ":"))
        assert stats["__fingerprints__"][f] == "sha256:" + hashlib.sha256(payload.encode()).hexdigest()
    # relative_stats.json: 16-step chunks of the arm's actions minus the state at their start (gr00t stats.py)
    rel = meta(sim_ds, "relative_stats.json")
    assert set(rel) == {"single_arm"} and "__fingerprints__" not in rel
    chunks = []
    for path in sorted(sim_ds.glob("data/*/*.parquet")):
        df = pd.read_parquet(path)
        state, action = np.stack(df["observation.state"].to_numpy()), np.stack(df["action"].to_numpy())
        chunks += [action[i:i + 16, :6] - state[i, :6] for i in range(len(df) - 15)]
    assert len(chunks) == (40 - 15) + (47 - 15)
    for key, value in (("mean", np.mean(chunks, axis=0)), ("max", np.max(chunks, axis=0)),
                       ("q01", np.quantile(chunks, 0.01, axis=0))):
        assert np.array(rel["single_arm"][key]).shape == (16, 6)
        np.testing.assert_allclose(rel["single_arm"][key], value, atol=1e-6)


def pr1_converter(tmp_path: Path, monkeypatch):
    """PR #1's mcap_to_lerobot module: the repo's copy once merged, else origin/pr/1's from git."""
    local = REPO / "scripts/mcap_to_lerobot.py"
    if local.is_file():
        source = local.read_text()
    else:
        got = subprocess.run(["git", "-C", str(REPO), "show", "origin/pr/1:scripts/mcap_to_lerobot.py"],
                             capture_output=True, text=True)
        if got.returncode:
            pytest.skip("PR #1's converter isn't here (no scripts/mcap_to_lerobot.py, no origin/pr/1)")
        source = got.stdout
    path = tmp_path / "pr1_mcap_to_lerobot.py"
    path.write_text(source)
    stub = types.ModuleType("read_episode")  # its MCAP reader (needs mcap); convert() is fed arrays below
    stub.read = None
    monkeypatch.setitem(sys.modules, "read_episode", stub)
    spec = importlib.util.spec_from_file_location("pr1_mcap_to_lerobot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_vendored_code_is_pr1s(tmp_path, monkeypatch):
    """The functions and constants copied from PR #1 are still exactly PR #1's."""
    m = pr1_converter(tmp_path, monkeypatch)
    for name in ("small_grey", "torn_rows", "mend", "patch_corrupt", "mend_distinct", "encode", "image_shape"):
        assert inspect.getsource(getattr(lw, name)) == inspect.getsource(getattr(m, name)), name
    for name in ("CHUNK", "JOINTS", "VIDEO_NAMES", "SCALE"):
        assert getattr(lw, name) == getattr(m, name), name


def test_same_dataset_as_pr1(tmp_path, monkeypatch, sim_ds, episodes):
    """PR #1's converter fed the same episodes (as the recording would hold them) writes the same dataset."""
    m = pr1_converter(tmp_path, monkeypatch)
    steps = {}
    for k, e in enumerate(episodes):
        n = len(e["cam2"])
        g = lw.gripper_to_dataset(e["gripper"])  # the real recording's 0 .. 1 (episode.json widths)
        next_joints = e["joints"][1:n + 1] if len(e["joints"]) > n else np.vstack([e["joints"][1:], e["joints"][-1:]])
        told = (e["gripper"] >= 0.5).astype(float)  # /gripper/command: open (0) or close (1), carried forward
        next_g = told[1:n + 1] if len(told) > n else np.append(told[1:], told[-1])
        steps[f"ep_{k}"] = {
            "info": {"task": PROMPT, "outcome": "success"}, "fps": 15.0, "t": np.arange(n) / 15.0,
            "joints": e["joints"][:n], "gripper": g[:n], "gripper_width": None,
            "action": np.column_stack([next_joints, next_g]),
            "frames": {cam: [lw.to_jpeg(lw.dataset_frame(f)) for f in e[cam]] for cam in ("cam1", "cam2")},
        }
        (tmp_path / "in" / f"ep_{k}").mkdir(parents=True)
        (tmp_path / "in" / f"ep_{k}" / "episode.json").write_text("{}")
    monkeypatch.setattr(m, "read", lambda folder, fps=None: steps[Path(folder).name])
    real = tmp_path / "pr1"
    options = {"skip_s": 0.0} if "skip_s" in inspect.signature(m.convert).parameters else {}  # sim has no settling
    if "views" in inspect.signature(m.convert).parameters:
        options["views"] = load_views()
    report = m.convert(m.episode_folders([str(tmp_path / "in")]), real, split=False, flip={"cam1"}, **options)
    assert report["written"] == 2

    # meta: the same files (ours adds GR00T's stats) and contents, but for our "source" tags
    assert {p.name for p in (sim_ds / "meta").iterdir()} == \
        {p.name for p in (real / "meta").iterdir()} | {"stats.json", "relative_stats.json"}
    if (real / "meta/camera_views.json").is_file():
        assert meta(sim_ds, "camera_views.json") == meta(real, "camera_views.json")
    ours = meta(sim_ds, "info.json")
    assert ours.pop("source") == "sim" and ours.pop("sim")
    assert ours == meta(real, "info.json")
    assert meta(sim_ds, "modality.json") == meta(real, "modality.json")
    assert meta(sim_ds, "tasks.jsonl") == meta(real, "tasks.jsonl")
    strip = lambda rows: [{k: v for k, v in r.items() if k != "source"} for r in rows]  # noqa: E731
    assert strip(meta(sim_ds, "episodes.jsonl")) == strip(meta(real, "episodes.jsonl"))
    assert sorted(p.relative_to(sim_ds) for p in sim_ds.rglob("*") if "meta" not in p.parts) == \
        sorted(p.relative_to(real) for p in real.rglob("*") if "meta" not in p.parts)

    for k in range(2):
        name = f"data/chunk-000/episode_{k:06d}.parquet"
        assert pq.read_schema(sim_ds / name).remove_metadata() == pq.read_schema(real / name).remove_metadata()
        pd.testing.assert_frame_equal(pd.read_parquet(sim_ds / name), pd.read_parquet(real / name))
        for cam in ("cam1", "cam2"):
            name = f"videos/chunk-000/observation.images.{cam}/episode_{k:06d}.mp4"
            assert lw.probe_video(sim_ds / name) == lw.probe_video(real / name)
            np.testing.assert_array_equal(decode(sim_ds / name), decode(real / name))


def test_torn_band_mended_as_in_real_data(tmp_path):
    """A GigE-like torn band the renderer adds is mended from a neighbouring frame, as PR #1 does to real frames."""
    rng = np.random.default_rng(3)
    base = random_frames(rng, 1, size=(640, 480))[0]
    clean = [np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8) for _ in range(12)]
    frames = [f.copy() for f in clean]
    frames[5][300:312] = 128  # a 12 px grey band
    w = lw.EpisodeWriter(tmp_path / "ds", CFG)
    w.add_episode(None, frames, np.tile(HOME, (12, 1)), np.zeros(12), PROMPT)
    video = decode(tmp_path / "ds/videos/chunk-000/observation.images.cam2/episode_000000.mp4")
    assert np.abs(video[5, 300:312].astype(float) - clean[5][300:312]).mean() < 8
    assert np.abs(frames[5][300:312].astype(float) - clean[5][300:312]).mean() > 30


def test_append_resume_and_guards(tmp_path, episodes):
    root = tmp_path / "sim"
    e0, e1 = episodes
    w = lw.EpisodeWriter(root, CFG)
    w.add_episode(e0["cam1"], e0["cam2"], e0["joints"], e0["gripper"], PROMPT)
    w.finalize()
    assert (root / "meta/stats.json").is_file()

    w = lw.EpisodeWriter(root, CFG)  # another run appends
    assert w.add_episode(e1["cam1"], e1["cam2"], e1["joints"], e1["gripper"], "approach and inspect the "
                         "black terminal block") == 1
    assert not (root / "meta/stats.json").exists()  # stale while appending; GR00T's stats.py or finalize() redo it
    assert lw.check_dataset(root) == ["no meta/stats.json (finalize(), or gr00t/data/stats.py)"]
    w.add_episode(None, e0["cam2"], e0["joints"], e0["gripper"], PROMPT)  # no cam1 render: black front view
    w.finalize()
    info = meta(root, "info.json")
    assert info["total_episodes"] == 3 and info["total_frames"] == 40 + 47 + 40 and info["total_tasks"] == 2
    assert info["sim"]["cam1_placeholder_episodes"] == 1 and lw.check_dataset(root) == []
    assert [t["task_index"] for t in meta(root, "tasks.jsonl")] == [0, 1]
    assert pd.read_parquet(root / "data/chunk-000/episode_000002.parquet")["task_index"].iloc[0] == 0
    assert decode(root / "videos/chunk-000/observation.images.cam1/episode_000002.mp4").max() < 20

    with pytest.raises(ValueError):  # another fps can't join
        lw.EpisodeWriter(root, {**CFG, "episode": {**CFG["episode"], "fps": 30}})
    w = lw.EpisodeWriter(root, CFG, overwrite=True)
    assert not root.exists() and w.finalize()["episodes"] == 0

    real = tmp_path / "real"  # a real (PR #1) dataset, or anything else, is never written into
    (real / "meta").mkdir(parents=True)
    (real / "meta/info.json").write_text(json.dumps({"codebase_version": "v2.1", "fps": 15.0}))
    for kwargs in ({}, {"overwrite": True}):
        with pytest.raises(ValueError):
            lw.EpisodeWriter(real, CFG, **kwargs)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "notes.txt").write_text("x")
    with pytest.raises(ValueError):
        lw.EpisodeWriter(tmp_path / "other", CFG)
    assert (real / "meta/info.json").is_file() and (tmp_path / "other" / "notes.txt").is_file()


def test_cam1_omitted_and_bad_input(tmp_path, episodes):
    e = episodes[1]
    w = lw.EpisodeWriter(tmp_path / "wrist_only", CFG, cam1_fill="omit")
    w.add_episode(None, e["cam2"], e["joints"], e["gripper"], PROMPT)
    w.finalize()
    assert list(meta(tmp_path / "wrist_only", "modality.json")["video"]) == ["wrist"]
    with pytest.raises(ValueError):  # the camera set is fixed per dataset
        w.add_episode(e["cam1"], e["cam2"], e["joints"], e["gripper"], PROMPT)
    n = len(e["cam2"])
    bad = [
        dict(joints=e["joints"][:n - 1]), dict(gripper=np.full(n, 1.5)), dict(prompt=""),
        dict(frames_cam2=[f.astype(np.float32) for f in e["cam2"]]), dict(frames_cam1=e["cam1"][:-1]),
        dict(joints=np.where(np.arange(n)[:, None] == 3, np.nan, e["joints"])),
    ]
    w = lw.EpisodeWriter(tmp_path / "bad", CFG)
    for change in bad:
        args = dict(frames_cam1=e["cam1"], frames_cam2=e["cam2"], joints=e["joints"], gripper=e["gripper"],
                    prompt=PROMPT) | change
        with pytest.raises(ValueError):
            w.add_episode(**args)
    assert w.finalize()["episodes"] == 0


def test_frame_sizes_and_cell_yaml():
    tall = np.zeros((1000, 640, 3), np.uint8)
    tall[:, :, 0] = np.arange(1000)[:, None] % 256
    assert lw.dataset_frame(tall).shape == (480, 640, 3)  # centred 4:3 cut, then resized
    assert lw.dataset_frame(np.zeros((768, 1024, 3), np.uint8)).shape == (480, 640, 3)
    assert lw.dataset_frame(np.zeros((720, 1280, 3), np.uint8)).shape == (480, 640, 3)
    s = lw._settings(None)  # sim/cell.yaml as it stands
    assert s["fps"] == 15.0 and s["size"] == {"cam2": (640, 480), "cam1": (640, 480)} and s["flip"] == ["cam1"]
    assert s["widths"] == (0.1384, 0.0148)


def test_camera_views_crop_guards_and_no_crop(tmp_path, episodes):
    """Default applies config/cameras.json (requires flip when needs_flip); views={} disables crop; resume checks match."""
    e = episodes[0]
    with pytest.raises(ValueError, match="upright frame"):
        lw.EpisodeWriter(tmp_path / "no_flip", CFG, flip=[])

    # views={} writes uncropped upright frames and empty camera_views.json
    uncropped = tmp_path / "uncropped"
    w = lw.EpisodeWriter(uncropped, CFG, views={})
    w.add_episode(e["cam1"], e["cam2"], e["joints"], e["gripper"], PROMPT)
    w.finalize()
    assert meta(uncropped, "camera_views.json") == {}
    sent = np.array([lw.dataset_frame(f) for f in e["cam1"]])
    assert psnr(decode(uncropped / "videos/chunk-000/observation.images.cam1/episode_000000.mp4"),
                sent[:, ::-1, ::-1]) > 30

    # resuming with different views is refused
    with pytest.raises(ValueError, match="camera views"):
        lw.EpisodeWriter(uncropped, CFG)
