"""python -m pytest tests/  (synthetic episodes; no MCAP, cell or GPU needed; needs ffmpeg)"""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    assert report["stage1_fallback"] == 2  # plain-string tasks: stage 1 has no prompt of its own

    info = json.loads((out / "meta/info.json").read_text())
    assert info["total_episodes"] == 4 and info["features"]["observation.images.cam2"]["shape"] == [480, 640, 3]  # written at POLICY_SIZE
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
    fixed, bad, torn = m.patch_corrupt(frames)
    assert bad == 3 and fixed[0] == frames[1] and fixed[9] == frames[8] and len(fixed) == 10
    m.encode(fixed, tmp_path / "v.mp4", 10, False)
    n = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames",
                        "-of", "csv=p=0", str(tmp_path / "v.mp4")], capture_output=True, text=True).stdout
    assert int(n) == 10


def scene(seed=0, h=480, w=640):
    rng = np.random.default_rng(seed)
    blobs = Image.fromarray(rng.integers(30, 170, (h // 40, w // 40)).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    img = np.asarray(blobs, dtype=np.float32) + rng.normal(0, 6, (h, w))
    img[h // 2:] += 70  # a real full-width edge (table), coherent in sign
    return np.clip(img, 0, 255).astype(np.uint8)


def encoded(grey):
    buf = io.BytesIO()
    Image.fromarray(np.repeat(grey[..., None], 3, axis=2)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def test_torn_frames():
    base = scene()
    rng = np.random.default_rng(1)
    still = [np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8) for _ in range(8)]
    moving = [np.roll(base, 4 * k, axis=1) for k in range(8)]  # the wrist camera sweeping
    for clip in (still, moving):
        assert not any(mask.any() for mask in m.torn_rows([encoded(f) for f in clip]))
    filled = still[3].copy()
    filled[400:412] = 128  # a 12 px band filled with grey
    shifted = still[5].copy()
    shifted[300:312] = np.roll(still[5][300:312], 37, axis=1)  # a 12 px band shifted sideways
    frames = [encoded(f) for f in still]
    frames[3], frames[5] = encoded(filled), encoded(shifted)
    masks = m.torn_rows(frames)
    assert [i for i, mask in enumerate(masks) if mask.any()] == [3, 5]
    assert set(np.flatnonzero(masks[3]) * m.SCALE) <= set(range(392, 416))
    fixed, bad, torn = m.patch_corrupt(frames)
    assert (bad, torn) == (0, 2)
    mended = np.asarray(Image.open(io.BytesIO(fixed[3])).convert("L"), dtype=np.float32)
    assert np.abs(mended[400:412] - still[3][400:412]).mean() < 6


def test_torn_frame_repeated_by_upsampling():
    base = scene()
    rng = np.random.default_rng(2)
    still = [np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8) for _ in range(5)]
    torn = still[2].copy()
    torn[400:412] = 128
    distinct = [encoded(f) for f in still]
    distinct[2] = encoded(torn)
    frames = [f for f in distinct for _ in range(2)]  # a 7.5 fps camera on a 15 fps timeline
    fixed, bad, n = m.patch_corrupt(frames)
    assert (bad, n, len(fixed)) == (0, 1, 10) and fixed[4] == fixed[5] != frames[4]


def test_mend_skips_donor_torn_next_to_band():
    base = scene()
    rng = np.random.default_rng(3)
    still = [np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8) for _ in range(6)]
    a, b = still[2].copy(), still[1].copy()
    a[400:412] = 128
    b[388:400] = 30  # the previous frame tears on the rows just above
    frames = [encoded(f) for f in still]
    frames[2], frames[1] = encoded(a), encoded(b)
    masks = m.torn_rows(frames)
    assert masks[2].any() and masks[1].any() and not (masks[1] & masks[2]).any()
    fixed, _, _ = m.patch_corrupt(frames)
    mended = np.asarray(Image.open(io.BytesIO(fixed[2])).convert("L"), dtype=np.float32)
    assert np.abs(mended[384:416] - still[2][384:416]).mean() < 6


def test_repeated_corrupt_frame_takes_nearest_per_row():
    frames = [jpeg(10)] * 2 + [b"\xff\xd8broken"] * 4 + [jpeg(200)] * 2
    fixed, bad, _ = m.patch_corrupt(frames)
    assert bad == 1 and fixed[2:4] == [frames[0]] * 2 and fixed[4:6] == [frames[7]] * 2


def test_skill_log_commands_and_prompts(tmp_path, monkeypatch):
    s = synthetic(task=json.dumps({"stage1": "approach and inspect the blue terminal block", "stage2": "unused"}))
    folder = tmp_path / "ep"
    folder.mkdir()
    (folder / "episode.json").write_text("{}")
    clock = 100.0
    (folder / "skills.jsonl").write_text(
        json.dumps({"skill": "approach_inspect", "stage": 1, "start": clock, "end": clock + 2, "prompt": "p1"}) + "\n"
        + json.dumps({"skill": "pick", "stage": 2, "start": clock + 2.0, "end": clock + 4, "prompt": "p2"}) + "\n")
    servo_q = np.full(6, 0.5)
    told = {"start": clock, "gripper": [(clock + 3.0, 1.0)], "servo": [(clock + 2.5, servo_q)]}
    monkeypatch.setattr(m, "read", lambda folder, fps=None: s)
    monkeypatch.setattr(m, "read_commands", lambda folder, middle: told)
    out = tmp_path / "ds"
    report = m.convert([folder], out)
    assert report["by_skill_log"] == 1 and report["written"] == 2 and report["stage1_fallback"] == 0
    tasks = [json.loads(l)["task"] for l in (out / "meta/tasks.jsonl").read_text().splitlines()]
    assert tasks == ["p1", "p2"]
    one = pd.read_parquet(out / "data/chunk-000/episode_000000.parquet")
    two = pd.read_parquet(out / "data/chunk-000/episode_000001.parquet")
    assert len(one) == 29 - 15  # first second skipped; the last stage-1 action is before the stage-2 stamp
    actions = np.stack(two["action"].to_numpy())
    t = (29 + np.arange(len(two))) / FPS + 1 / FPS  # each row's action time, from the episode's first step
    assert np.all(actions[t >= 3.0, 6] == 1.0)  # commanded close carried forward
    near = (t >= 2.5) & (t - 2.5 <= 0.1)
    assert near.any() and np.allclose(actions[near, :6], servo_q)


def test_task_prompts():
    assert m.task_prompts(None) == (None, None)
    assert m.task_prompts("pick it") == (None, "pick it")
    assert m.task_prompts(json.dumps({"stage1": "a", "stage2": "b", "colour": "blue"})) == ("a", "b")


def test_real_mcap_with_skill_log(tmp_path):
    from mcap_episode import write_episode

    folder = tmp_path / "in" / "ep_001"
    write_episode(folder, "pick the blue terminal block and place it in the kit tray", servo_from=3.5)
    (folder / "skills.jsonl").write_text(
        json.dumps({"skill": "approach_inspect", "stage": 1, "start": 1000.0, "end": 1003.0, "prompt": "s1"}) + "\n"
        + json.dumps({"skill": "pick", "stage": 2, "start": 1003.0, "end": 1006.0, "prompt": "s2"}) + "\n")
    out = tmp_path / "ds"
    report = m.convert([folder], out)
    assert report["by_skill_log"] == 1 and report["gripper_commands"] == 1 and report["servo_actions"] == 1
    assert [json.loads(l)["task"] for l in (out / "meta/tasks.jsonl").read_text().splitlines()] == ["s1", "s2"]
    one = pd.read_parquet(out / "data/chunk-000/episode_000000.parquet")
    assert abs(len(one) - 2 * FPS) <= 1  # 1 s skipped, cut at 3 s
    actions = np.stack(pd.read_parquet(out / "data/chunk-000/episode_000001.parquet")["action"].to_numpy())
    assert actions[-1, 6] == 1.0 and np.allclose(actions[-1, :6], 0.5)


def test_subset_keeps_unselected_episodes(tmp_path):
    for name in ("ep_a", "out/ep_b"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "episode.json").write_text("{}")
    (tmp_path / "only.txt").write_text("ep_a\n")
    code = m.main([str(tmp_path), str(tmp_path / "out"), "--out", str(tmp_path / "out"), "--only", str(tmp_path / "only.txt")])
    assert code == 1 and (tmp_path / "out/ep_b/episode.json").exists()


def test_fit_filter_matches_live_resize():
    assert m.fit_filter(640, 480, (640, 480)) is None
    assert m.fit_filter(1024, 768, (640, 480)) == "scale=640:480:flags=area"
    assert m.fit_filter(1280, 720, (640, 480)) == "crop=960:720:160:0:exact=1,scale=640:480:flags=area"
    assert m.fit_filter(480, 480, (640, 480)) == "crop=480:360:0:60:exact=1,scale=640:480:flags=area"


def test_recorded_size_trains_at_the_live_size(tmp_path):
    """A 1024x768 cam1 frame comes out as LiveCellPolicyRunner feeds GR00T: turned, area-resized to 640x480, cropped."""
    import pytest

    cv2 = pytest.importorskip("cv2")
    from forgis.camera_view import apply_view, ffmpeg_filter, load_views

    view = load_views()["cam1"]
    yy, xx = np.mgrid[0:768, 0:1024]
    raw = np.stack([xx * 255 // 1023, yy * 255 // 767, ((xx // 64 + yy // 64) % 2) * 255], -1).astype(np.uint8)
    ok, jpeg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 95])
    mp4 = tmp_path / "cam1.mp4"
    m.encode([jpeg.tobytes()] * 3, mp4, 15.0, True, f"{m.fit_filter(1024, 768, m.POLICY_SIZE)},{ffmpeg_filter(view, 640, 480)}")
    cap = cv2.VideoCapture(str(mp4))
    ok, trained_on = cap.read()
    cap.release()
    assert ok and trained_on.shape == (480, 640, 3)
    live = cv2.resize(cv2.rotate(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.ROTATE_180), (640, 480),
                      interpolation=cv2.INTER_AREA)
    served = apply_view(live, view)
    assert np.abs(trained_on.astype(int) - served.astype(int)).mean() < 6.0


def test_stage1_only_kept_whole(tmp_path, monkeypatch):
    prompt = "approach and inspect the blue terminal block"
    s = synthetic(task=json.dumps({"stage1": prompt, "colour": "blue"}))
    (tmp_path / "ep").mkdir()
    (tmp_path / "ep" / "episode.json").write_text("{}")
    monkeypatch.setattr(m, "read", lambda folder, fps=None: s)
    for split in (True, False):
        out = tmp_path / f"ds_{split}"
        report = m.convert([tmp_path / "ep"], out, split=split)
        assert report["stage1_only"] == 1 and report["written"] == 1 and report["split"] == 0
        tasks = [json.loads(line)["task"] for line in (out / "meta" / "tasks.jsonl").read_text().splitlines()]
        assert tasks == [prompt]


def test_no_split_ignores_malformed_skill_log(tmp_path, monkeypatch):
    prompt = "approach and inspect the blue terminal block"
    s = synthetic(task=json.dumps({"stage1": prompt}))
    (tmp_path / "ep").mkdir()
    (tmp_path / "ep" / "episode.json").write_text("{}")
    (tmp_path / "ep" / "skills.jsonl").write_text("{not json\n")
    monkeypatch.setattr(m, "read", lambda folder, fps=None: s)
    report = m.convert([tmp_path / "ep"], tmp_path / "ds", split=False)
    assert report["stage1_only"] == 1 and report["written"] == 1


def test_split_skips_episode_with_malformed_skill_log(tmp_path, monkeypatch):
    s = synthetic()
    for name in ("bad", "good"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "episode.json").write_text("{}")
    (tmp_path / "bad" / "skills.jsonl").write_text("{not json\n")
    monkeypatch.setattr(m, "read", lambda folder, fps=None: s)
    report = m.convert([tmp_path / "bad", tmp_path / "good"], tmp_path / "ds")
    assert len(report["skipped"]) == 1 and report["skipped"][0].startswith("bad: skill log")
    assert report["written"] >= 1


def test_task_overrides(tmp_path, monkeypatch):
    blue = "approach and inspect the blue terminal block"
    s = synthetic(task=json.dumps({"stage1": "approach and inspect the black terminal block", "colour": "black"}))
    for name in ("ep_a", "ep_b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "episode.json").write_text("{}")
    (tmp_path / "tasks.json").write_text(json.dumps({"_about": "note", "ep_a": {"stage1": blue, "colour": "blue"}}))
    tasks = m.load_tasks(tmp_path / "tasks.json")
    assert list(tasks) == ["ep_a"]
    monkeypatch.setattr(m, "read", lambda folder, fps=None: s)
    out = tmp_path / "ds"
    report = m.convert([tmp_path / "ep_a", tmp_path / "ep_b"], out, split=False, tasks=tasks)
    assert report["task_overrides"] == 1 and report["written"] == 2
    rows = [json.loads(line)["task"] for line in (out / "meta" / "tasks.jsonl").read_text().splitlines()]
    assert sorted(rows) == ["approach and inspect the black terminal block", blue]


def test_repo_task_overrides_load():
    tasks = m.load_tasks()
    assert all(m.task_prompts(task)[0] for task in tasks.values())


def test_task_overrides_rejects_bad_values_and_out_holding_them(tmp_path):
    import pytest
    for data in ({"ep": None}, {"ep": 3}, {"ep": ""}, {"ep": {}}, []):
        (tmp_path / "tasks.json").write_text(json.dumps(data))
        with pytest.raises(ValueError):
            m.load_tasks(tmp_path / "tasks.json")
    (tmp_path / "ep").mkdir()
    (tmp_path / "ep" / "episode.json").write_text("{}")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "tasks.json").write_text(json.dumps({"ep": "approach and inspect the blue terminal block"}))
    assert m.main([str(tmp_path / "ep"), "--out", str(tmp_path / "out"), "--tasks", str(tmp_path / "out/tasks.json")]) == 1
    assert (tmp_path / "out" / "tasks.json").exists()


def test_skips_non_kitting_episodes(tmp_path, monkeypatch):
    spread = synthetic(task=json.dumps({"kind": "spread_pick_drop", "colour": "blue", "skills": ["spread_pick_drop"]}))
    old = synthetic(task=json.dumps({"stage1": "spread_pick_drop: blocked", "stage2": "spread_pick_drop"}))
    demo = synthetic(task=json.dumps({"stage1": "approach and inspect the blue terminal block"}))
    for name in ("spread", "old", "demo"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "episode.json").write_text("{}")
    (tmp_path / "old" / "skills.jsonl").write_text(json.dumps(
        {"skill": "spread_pick_drop", "stage": 1, "start": 0.0, "end": 1.0, "prompt": "blocked"}) + "\n")
    no_log = synthetic(task=json.dumps({"stage1": "spread_pick_drop: blocked", "stage2": "spread_pick_drop"}))
    (tmp_path / "no_log").mkdir()
    (tmp_path / "no_log" / "episode.json").write_text("{}")
    episodes = {"spread": spread, "old": old, "no_log": no_log, "demo": demo}
    monkeypatch.setattr(m, "read", lambda folder, fps=None: episodes[folder.name])
    for split in (True, False):
        report = m.convert([tmp_path / n for n in episodes], tmp_path / f"ds_{split}", split=split)
        assert report["skipped"] == ["spread: spread_pick_drop episode, not a demo",
                                     "old: spread_pick_drop episode, not a demo",
                                     "no_log: spread_pick_drop episode, not a demo"]
        assert report["written"] == 1 and report["stage1_only"] == 1

