"""python -m pytest tests/  (synthetic episodes; no MCAP, cell or GPU needed; needs ffmpeg)"""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mcap_to_lerobot as m  # noqa: E402

FPS = 15.0


def jpeg(value: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (value, 0, 0)).save(buf, "JPEG")
    return buf.getvalue()


def synthetic(task="pick the blue terminal block and place it in the kit tray", outcome="success"):
    """Move 2 s, hold 1 s (inspection), move 1 s, close the gripper, move 1 s."""
    seg = [np.linspace(0, 0.6, 30), np.full(15, 0.6), np.linspace(0.6, 0.9, 15), np.linspace(0.9, 1.2, 15)]
    q0 = np.concatenate(seg)
    n = len(q0) + 1
    q0 = np.append(q0, q0[-1])
    joints = np.column_stack([q0] + [np.full(n, -1.0)] * 5)
    grip = np.concatenate([np.zeros(60), np.ones(n - 60)])
    return {
        "info": {"task": task, "outcome": outcome}, "fps": FPS, "t": np.arange(n - 1) / FPS,
        "joints": joints[:-1], "gripper": grip[:-1], "gripper_width": None,
        "action": np.column_stack([joints[1:], grip[1:]]),
        "frames": {"cam1": [jpeg(i % 255) for i in range(n - 1)], "cam2": [jpeg(i % 255) for i in range(n - 1)]},
    }


def test_inspection_pause():
    s = synthetic()
    first, end = m.inspection_pause(s["joints"], s["gripper"], FPS)
    assert 28 <= first <= 31 and 43 <= end <= 47
    assert m.inspection_pause(np.zeros((50, 6)), np.zeros(50), FPS) is None
    tail = np.vstack([np.linspace(0, 0.3, 20)[:, None].repeat(6, 1), np.full((20, 6), 0.3)])
    assert m.inspection_pause(tail, np.zeros(40), FPS)[1] == 40  # pause to the end keeps the final sample
    moving_last = np.vstack([tail[1:], tail[-1:] + 0.1])  # recording ends as the arm starts moving again
    assert m.inspection_pause(tail, np.zeros(40), FPS, moving_last)[1] == 39
    jitter = np.vstack([0.001 * (np.arange(100) % 2)[:, None].repeat(6, 1), tail])  # idle encoder noise first
    assert m.inspection_pause(jitter, np.zeros(140), FPS)[0] >= 100
    back = np.vstack([np.linspace(0, 0.3, 10)[:, None].repeat(6, 1), np.linspace(0.3, 0.01, 10)[:, None].repeat(6, 1),
                      np.full((20, 6), 0.01)])  # moves away, then holds near the start
    assert m.inspection_pause(back, np.zeros(40), FPS) is not None
    # stage 1's last action (the next step's joints) must not include stage 2's motion
    assert np.allclose(s["action"][end - 1, :6], s["joints"][end - 1])


def test_convert(tmp_path, monkeypatch):
    episodes = {"ep_a": synthetic(), "ep_b": synthetic(outcome="failure"), "ep_c": synthetic(task="other")}
    for name in episodes:
        (tmp_path / "in" / name).mkdir(parents=True)
        (tmp_path / "in" / name / "episode.json").write_text("{}")
    monkeypatch.setattr(m, "read", lambda folder, fps=None: episodes[Path(folder).name])
    out = tmp_path / "ds"
    report = m.convert(m.episode_folders([str(tmp_path / "in")]), out, flip={"cam1"})
    assert report["split"] == 2 and report["written"] == 4 and len(report["skipped"]) == 1

    info = json.loads((out / "meta/info.json").read_text())
    assert info["total_episodes"] == 4 and info["features"]["observation.images.cam2"]["shape"] == [48, 64, 3]
    tasks = [json.loads(l)["task"] for l in (out / "meta/tasks.jsonl").read_text().splitlines()]
    assert tasks[0] == m.STAGE1_TASK and "other" in tasks
    modality = json.loads((out / "meta/modality.json").read_text())
    assert modality["video"]["wrist"]["original_key"] == "observation.images.cam2"
    assert modality["annotation"] == {"human.task_description": {"original_key": "task_index"}}

    total = 0
    for e in range(4):
        df = pd.read_parquet(out / f"data/chunk-000/episode_{e:06d}.parquet")
        assert len(df.iloc[0]["observation.state"]) == 7 and df["index"].iloc[0] == total
        total += len(df)
        for cam in ("cam1", "cam2"):
            assert (out / f"videos/chunk-000/observation.images.{cam}/episode_{e:06d}.mp4").stat().st_size > 0
    assert total == info["total_frames"]
    first = pd.read_parquet(out / "data/chunk-000/episode_000000.parquet")
    assert first["action"].iloc[0][0] > first["observation.state"].iloc[0][0]  # action is the next step


def test_refuses_out_holding_episodes(tmp_path):
    (tmp_path / "ep").mkdir()
    (tmp_path / "ep" / "episode.json").write_text("{}")
    try:
        m.convert([tmp_path / "ep"], tmp_path)
    except ValueError:
        pass
    else:
        raise AssertionError("expected a refusal")
    assert (tmp_path / "ep" / "episode.json").exists()


def test_corrupt_frames_keep_count(tmp_path):
    import subprocess
    frames = [jpeg(i * 20) for i in range(10)]
    frames[0], frames[4], frames[9] = b"garbage", frames[4][: len(frames[4]) // 2], b""
    fixed, bad = m.patch_corrupt(frames)
    assert bad == 3 and fixed[0] == frames[1] and fixed[9] == frames[8] and len(fixed) == 10
    m.encode(fixed, tmp_path / "v.mp4", 10, False)
    n = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames",
                        "-of", "csv=p=0", str(tmp_path / "v.mp4")], capture_output=True, text=True).stdout
    assert int(n) == 10
