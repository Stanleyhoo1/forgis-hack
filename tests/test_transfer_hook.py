"""python -m pytest tests/test_transfer_hook.py  (no GPU, no Cosmos: tests/stub_cosmos.py stands in; needs ffmpeg)"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import mcap_to_lerobot as m  # noqa: E402
import transfer_hook as t  # noqa: E402

FPS = 15
STUB = f"{sys.executable} {ROOT / 'tests' / 'stub_cosmos.py'}"
TASKS = ["approach and inspect the blue terminal block", "approach and inspect the beige terminal block",
         "pick the terminal block and place it"]


def jpeg(grey: int, size=(64, 48)) -> bytes:
    import io

    buf = io.BytesIO()
    Image.new("RGB", size, (grey, grey, grey)).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def grey(i: int, cam: str) -> int:
    return (2 * i) % 250 if cam == "cam1" else 40 + (i % 100)


def make_dataset(root: Path, lengths=(200, 100, 40), size=(64, 48)) -> Path:
    """A converter-written dataset: state[0] and each frame's grey level encode the frame number."""
    try:  # a converter that resizes every camera (policy_image_size): keep the frames' own size here
        w = m.Writer(root, None, set(), size=size)
    except TypeError:
        w = m.Writer(root, None, set())
    for e, n in enumerate(lengths):
        state = np.zeros((n, 7))
        state[:, 0] = np.arange(n)
        state[:, 1] = e
        action = state + 0.5
        frames = {cam: [jpeg(grey(i, cam), size) for i in range(n)] for cam in ("cam1", "cam2")}
        w.add(state, action, frames, FPS, TASKS[e % len(TASKS)], f"ep_{e:03d}[15:{15 + n}]")
    w.finish()
    return root


def frame_mean(video: Path, k: int) -> float:
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video), "-vf",
                          f"select=eq(n\\,{k})", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return float(np.frombuffer(raw, dtype=np.uint8).mean())


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k in list(os.environ):
        if k.startswith(("TRANSFER_", "STUB_", "COSMOS_")):
            monkeypatch.delenv(k)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("STUB_CALLS", str(tmp_path / "calls.jsonl"))
    bin_dir = tmp_path / "bin"  # an nvidia-smi that sees no GPU, unless a test writes another
    bin_dir.mkdir()
    (bin_dir / "nvidia-smi").write_text("#!/bin/sh\nexit 9\n")
    (bin_dir / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    return tmp_path


def calls(tmp_path: Path) -> list[dict]:
    return t.read_jsonl(tmp_path / "calls.jsonl")


def run(*argv) -> int:
    return t.main(["run", "--cosmos-cmd", STUB, *argv])


def test_windows_and_select(tmp_path):
    ds = t.load_dataset(make_dataset(tmp_path / "ds"))
    every = t.windows(ds)
    # 200 -> 93, 93, (14 dropped); 100 -> 93, (7 dropped); 40 -> 40
    assert [(w.episode, w.start, w.length) for w in every] == [(0, 0, 93), (0, 93, 93), (1, 0, 93), (2, 0, 40)]
    assert t.chunks_per_clip(93) == 1 and t.chunks_per_clip(40) == 1 and t.chunks_per_clip(185) == 2
    assert t.chunks_per_clip(186) == 3  # 93 + 92 + 1: Cosmos's own rule, 1 conditional frame
    prompts = t.load_prompts(t.PROMPTS)
    s = t.Settings(max_chunks=2, cosmos_cmd=["x"])
    chosen, jobs = t.select(every, ["cam2"], prompts, s, None)
    # the beige episode (1) first, then round-robin: first windows before second windows
    assert [(w.episode, w.start) for w in chosen] == [(1, 0), (0, 0)] and len(jobs) == 2
    s.max_chunks = 3
    chosen, jobs = t.select(every, ["cam1", "cam2"], prompts, s, None)
    assert len(chosen) == 1 and len(jobs) == 2  # a window is all its cameras or nothing
    # every camera of a window gets the same scene; the prompt names the colours that must stay
    a, b = (t.make_job(every[0], c, prompts, s) for c in ("cam1", "cam2"))
    assert a.scene == b.scene and a.key != b.key and "beige blocks stay beige" in b.prompt
    assert "{scene}" not in b.prompt


def test_run_writes_same_layout_with_same_rows(env):
    src = make_dataset(env / "ds")
    out = env / "aug"
    assert run("--dataset", str(src), "--out", str(out), "--max-chunks", "all") == 0
    info, src_info = (json.loads((d / "meta/info.json").read_text()) for d in (out, src))
    eps = t.read_jsonl(out / "meta/episodes.jsonl")
    assert len(eps) == 4 and info["total_episodes"] == 4 and info["total_frames"] == 93 * 3 + 40
    assert info["total_videos"] == 8 and info["splits"] == {"train": "0:4"}
    assert info["features"] == src_info["features"] and info["fps"] == src_info["fps"]
    for name in ("modality.json", "tasks.jsonl"):
        assert (out / "meta" / name).read_text() == (src / "meta" / name).read_text()
    assert all(e["synthetic"] and e["transferred"] == ["cam2"] for e in eps)
    assert eps[1]["source"] == "ep_000[15:215]+transfer[93:186]" and eps[3]["tasks"] == [TASKS[2]]
    assert json.loads((out / "meta/transfer.json").read_text())["attribution"] == "Built on NVIDIA Cosmos"
    index = 0
    for e, (src_ep, start) in zip(eps, [(0, 0), (0, 93), (1, 0), (2, 0)]):
        i, n = e["episode_index"], e["length"]
        rows = pd.read_parquet(out / f"data/chunk-000/episode_{i:06d}.parquet")
        source = pd.read_parquet(src / f"data/chunk-000/episode_{src_ep:06d}.parquet")
        assert list(rows.columns) == list(source.columns) and len(rows) == n
        assert rows.dtypes.to_dict() == source.dtypes.to_dict()
        state, action = np.stack(rows["observation.state"]), np.stack(rows["action"])
        assert np.array_equal(state[:, 0], np.arange(start, start + n)) and np.all(state[:, 1] == src_ep)
        assert np.allclose(action, state + 0.5)  # actions travel with their states
        assert (rows["task_index"] == source["task_index"].iloc[0]).all()
        assert list(rows["frame_index"]) == list(range(n)) and (rows["episode_index"] == i).all()
        assert list(rows["index"]) == list(range(index, index + n)) and rows["next.done"].tolist()[-1]
        index += n
        for cam in ("cam1", "cam2"):
            video = out / f"videos/chunk-000/observation.images.{cam}/episode_{i:06d}.mp4"
            assert t.frame_count(video) == n
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height,pix_fmt",
                                    "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout.strip()
            h, w = info["features"][f"observation.images.{cam}"]["shape"][:2]
            assert probe == f"{w},{h},yuv420p"
        for k in (0, n - 1):  # frame k of the window is frame start + k: copied cam1 as is, cam2 transferred
            cam1 = out / f"videos/chunk-000/observation.images.cam1/episode_{i:06d}.mp4"
            cam2 = out / f"videos/chunk-000/observation.images.cam2/episode_{i:06d}.mp4"
            assert abs(frame_mean(cam1, k) - grey(start + k, "cam1")) < 6
            assert abs(frame_mean(cam2, k) - (255 - grey(start + k, "cam2"))) < 6  # the stub inverts


def test_one_bad_clip_does_not_stop_the_batch(env, monkeypatch):
    src = make_dataset(env / "ds")
    monkeypatch.setenv("STUB_FAIL", "ep000001_")  # guardrail-style: no video, the process goes on
    monkeypatch.setenv("STUB_SHORT", "ep000002_")  # comes back a frame short: refused
    assert run("--dataset", str(src), "--out", str(env / "aug"), "--max-chunks", "all") == 0
    eps = t.read_jsonl(env / "aug/meta/episodes.jsonl")
    assert [e["source_episode_index"] for e in eps] == [0, 0]
    assert len(calls(env)) == 1
    report = json.loads(next((env / "transfer_run").rglob("report.json")).read_text())
    errors = {f["window"].split("@")[0]: f["error"] for f in report["failures"]}
    assert errors["ep_001[15:115]"].startswith("guardrail blocked it (see out_a1_g0/debug.log)")
    assert errors["ep_002[15:55]"] == "output is not 40 decodable frames"


def test_crash_retries_the_rest_once(env, monkeypatch):
    src = make_dataset(env / "ds")
    # order: the beige episode 1 first, then first windows (episodes 0, 2), then episode 0's second window
    monkeypatch.setenv("STUB_CRASH", "ep000000_f000000")
    work = env / "work"
    work.mkdir()
    os.symlink(src, work / "dataset")
    assert t.main(["run", "--work", str(work), "--cosmos-cmd", STUB, "--max-chunks", "all"]) == 0
    first, second = calls(env)
    assert first["names"][:2] == [n for n in first["names"] if n.startswith(("ep000001_f000000", "ep000000_f000000"))]
    assert len(second["names"]) == 2 and not any(n.startswith("ep000000_f000000") for n in second["names"])
    eps = t.read_jsonl(work / "transfer/meta/episodes.jsonl")
    assert [(e["source_episode_index"], e["source"].split("transfer")[1]) for e in eps] == [
        (0, "[93:186]"), (1, "[0:93]"), (2, "[0:40]")]
    report = json.loads((work / "pipeline_status.json").read_text())["transfer"]
    assert report["ok"] == 3 and report["failed"] == 1 and report["episodes"] == 3


def test_crash_before_any_video_stops_after_two_rounds(env, monkeypatch):
    src = make_dataset(env / "ds")
    monkeypatch.setenv("STUB_CRASH", "ep00")  # every clip crashes Cosmos (e.g. a kernel this GPU lacks)
    assert run("--dataset", str(src), "--out", str(env / "aug"), "--max-chunks", "all") == 0
    assert len(calls(env)) == 2  # one retry, not 4 model loads
    report = json.loads(next((env / "transfer_run").rglob("report.json")).read_text())
    assert report.get("ok", 0) == 0 and report["failed"] == 4 and not (env / "aug").exists()
    assert "2 rounds in a row without writing any video" in json.dumps(report["failures"])


def test_cache_reused_and_budget(env):
    src = make_dataset(env / "ds")
    cache = env / "cache"
    assert run("--dataset", str(src), "--out", str(env / "aug"), "--cache", str(cache), "--max-chunks", "2") == 0
    assert len(t.read_jsonl(env / "aug/meta/episodes.jsonl")) == 2 and len(calls(env)) == 1
    # cached windows are free: 0 new clips allowed still writes the 2 cached ones, without calling Cosmos
    assert run("--dataset", str(src), "--out", str(env / "aug"), "--cache", str(cache), "--max-chunks", "0") == 0
    assert len(t.read_jsonl(env / "aug/meta/episodes.jsonl")) == 2 and len(calls(env)) == 1
    # a busy GPU (training, serving): nothing new is generated, the cached windows are still written
    fake_nvidia_smi(env / "bin", 60000)
    work = env / "work"
    work.mkdir()
    os.symlink(src, work / "dataset")
    assert t.main(["run", "--work", str(work), "--cosmos-cmd", STUB, "--cache", str(cache), "--max-chunks", "all"]) == 0
    status = json.loads((work / "pipeline_status.json").read_text())["transfer"]
    assert status["state"] == "done" and status["episodes"] == 2 and len(calls(env)) == 1
    fake_nvidia_smi(env / "bin", 1200)
    assert run("--dataset", str(src), "--out", str(env / "aug"), "--cache", str(cache), "--max-chunks", "all") == 0
    assert len(t.read_jsonl(env / "aug/meta/episodes.jsonl")) == 4 and len(calls(env)[-1]["names"]) == 2


def test_rebuild_from_cache_without_cosmos(env):
    """The training box rebuilds the Transfer dataset from a copied cache against its own, newer dataset."""
    src = make_dataset(env / "ds")
    views = {"cam1": {"crop": [0.2, 0.4, 0.8, 1.0], "flipped": True, "box_px": [12, 18, 50, 48]}}
    (src / "meta/camera_views.json").write_text(json.dumps(views))
    cache = env / "cache"
    assert run("--dataset", str(src), "--out", str(env / "aug"), "--cache", str(cache), "--max-chunks", "all") == 0
    assert len(calls(env)) == 1
    # the same episodes, reconverted at another size (as the converter's 640x480 change would)
    big = make_dataset(env / "big", size=(96, 72))
    (big / "meta/camera_views.json").write_text(json.dumps(views))
    out = env / "aug_big"
    assert t.main(["run", "--dataset", str(big), "--out", str(out), "--cache", str(cache), "--max-chunks", "0",
                   "--cosmos-dir", str(env / "nowhere")]) == 0
    assert len(calls(env)) == 1  # Cosmos not run, and not needed
    eps = t.read_jsonl(out / "meta/episodes.jsonl")
    assert len(eps) == 4 and json.loads((out / "meta/camera_views.json").read_text()) == views
    for e in eps:
        for cam in ("cam1", "cam2"):
            video = out / f"videos/chunk-000/observation.images.{cam}/episode_{e['episode_index']:06d}.mp4"
            assert t.video_size(video) == (96, 72) and t.frame_count(video) == e["length"]
    # a different crop of a camera shows other pixels: its cached clips don't count
    prompts, w = t.load_prompts(t.PROMPTS), t.windows(t.load_dataset(src))[0]
    a = t.make_job(w, "cam2", prompts, t.Settings(views={}))
    b = t.make_job(w, "cam2", prompts, t.Settings(views={"cam2": {"crop": [0, 0, 0.5, 0.5], "flipped": False}}))
    c = t.make_job(w, "cam2", prompts, t.Settings(views={"cam1": {"crop": [0, 0, 0.5, 0.5], "flipped": True}}))
    assert a.key != b.key and a.key == c.key


def test_failures_never_stop_the_pipeline(env, capsys):
    src = make_dataset(env / "ds")
    work = env / "work"
    (work / "transfer").mkdir(parents=True)  # stale output from an earlier run must not be trained on
    os.symlink(src, work / "dataset")
    assert t.main(["run", "--work", str(work), "--cosmos-cmd", "false", "--max-chunks", "all"]) == 0
    assert not (work / "transfer").exists()
    assert "made no progress" in json.dumps(json.loads((work / "pipeline_status.json").read_text()))
    assert t.main(["run", "--work", str(work), "--cosmos-cmd", "false", "--strict"]) == 1
    # no Cosmos installed: reported, exit 0
    assert t.main(["run", "--work", str(work), "--cosmos-dir", str(env / "nowhere")]) == 0
    assert "no examples/inference.py" in capsys.readouterr().err
    # an out that would delete the dataset or the work dir is refused, and nothing is deleted
    for bad in (src, env, work):
        assert run("--dataset", str(src), "--out", str(bad)) == 0
    assert (src / "meta/info.json").is_file() and (work / "dataset").exists()
    err = capsys.readouterr().err
    assert err.count("would delete") == 2 and "is not a Transfer output" in err and not calls(env)


def test_dry_run_and_cosmos_command(env, capsys):
    src = make_dataset(env / "ds")
    cosmos = env / "cosmos"
    (cosmos / "examples").mkdir(parents=True)
    (cosmos / "examples/inference.py").write_text("")
    assert t.main(["run", "--dataset", str(src), "--out", str(env / "aug"), "--cosmos-dir", str(cosmos),
                   "--dry-run", "--max-chunks", "1"]) == 0
    out = capsys.readouterr().out
    assert f"(cd {cosmos} && COSMOS_EXPERIMENTAL_CHECKPOINTS=1 {cosmos}/.venv/bin/python examples/inference.py -i " in out
    assert "--model=edge/distilled" in out and "--disable-guardrails" not in out and not calls(env)
    specs = sorted((env / "transfer_run").rglob("specs_*.jsonl"))
    spec = json.loads(specs[0].read_text().splitlines()[0])
    assert spec["num_steps"] == 4 and spec["edge"] == {"control_weight": 1.0, "preset_edge_threshold": "medium"}
    assert "guidance" not in spec and spec["resolution"] == "720" and Path(spec["video_path"]).is_file()
    assert t.frame_count(Path(spec["video_path"])) == 93
    s = t.Settings(guardrails=False, model="edge", cosmos_dir=cosmos)
    cmd, cwd = t.cosmos_command(s, Path("s.jsonl"), Path("o"))
    assert cmd[-2:] == ["--model=edge", "--disable-guardrails"] and cwd == cosmos
    s.cosmos_args = ["--compile-tokenizer", "MODERATE"]
    assert t.cosmos_command(s, Path("s.jsonl"), Path("o"))[0][-3:] == ["--disable-guardrails", "--compile-tokenizer",
                                                                      "MODERATE"]
    assert "COSMOS_EXPERIMENTAL_CHECKPOINTS" not in t.cosmos_env(s, None)
    assert t.spec(t.make_job(t.windows(t.load_dataset(src))[0], "cam2", t.load_prompts(t.PROMPTS), s),
                  Path("c.mp4"), s)["guidance"] == 3
    with pytest.raises(SystemExit):
        t.Settings(model="edge/distilled", control="depth", cosmos_cmd=["x"]).check()


def test_timeout_keeps_what_came_back_and_stops_cosmos(env, monkeypatch):
    src = make_dataset(env / "ds")
    monkeypatch.setenv("STUB_SLEEP", "2")  # 4 clips of 2 s each, 3 s allowed: 1 back, 1 cut short, 2 never started
    work = env / "work"
    work.mkdir()
    os.symlink(src, work / "dataset")
    assert t.main(["run", "--work", str(work), "--cosmos-cmd", STUB, "--max-chunks", "all", "--timeout-s", "3"]) == 0
    report = json.loads((work / "pipeline_status.json").read_text())["transfer"]
    assert report["ok"] == 1 and report["timeout"] == 3 and report["episodes"] == 1
    with pytest.raises(ProcessLookupError):  # the stub was killed, not left running
        os.kill(calls(env)[-1]["pid"], 0)


def test_gpus_run_one_process_each(env):
    src = make_dataset(env / "ds")
    assert run("--dataset", str(src), "--out", str(env / "aug"), "--max-chunks", "all", "--gpus", "2") == 0
    got = calls(env)
    assert sorted(c["cuda"] for c in got) == ["0", "1"] and sum(len(c["names"]) for c in got) == 4
    assert len(t.read_jsonl(env / "aug/meta/episodes.jsonl")) == 4


def fake_nvidia_smi(bin_dir: Path, used_mib: int) -> None:
    (bin_dir / "nvidia-smi").write_text(f"#!/bin/sh\necho '0, NVIDIA RTX PRO 6000 Blackwell, {used_mib}, 97887'\n")
    (bin_dir / "nvidia-smi").chmod(0o755)


def test_bench_json_and_decision(env, monkeypatch, capsys):
    src = make_dataset(env / "ds")
    fake_nvidia_smi(env / "bin", 1200)
    monkeypatch.setenv("STUB_SLEEP", "0.3")
    monkeypatch.setenv("STUB_LOAD_S", "0.5")
    out = env / "bench"
    assert t.main(["bench", "--dataset", str(src), "--out", str(out), "--n", "3", "--cosmos-cmd", STUB]) == 0
    b = json.loads((out / "bench.json").read_text())
    assert b["clips_requested"] == 2 and b["clips_ok"] == 2 and b["model"] == "edge/distilled" and b["num_steps"] == 4
    assert b["guardrails"] is True and b["cameras"] == ["cam2"] and b["chunk_frames"] == 93 and b["fps"] == 15
    assert {c["frames"] for c in b["per_clip"]} == {93}  # full windows of different episodes only
    assert len({c["window"].split("[")[0] for c in b["per_clip"]}) == 2  # only 2 episodes have a full window
    assert b["s_per_chunk_method"].startswith("median wall time") and 0.2 < b["s_per_chunk"] < 5
    assert b["startup_s"] is not None and b["wall_s"] > 0
    assert all(c["gen_s"] == pytest.approx(0.31) for c in b["per_clip"])
    assert b["gpu_mem_peak_mib"] == 1200 and b["gpu"]["0"]["total_mib"] == 97887
    assert b["dataset"] == {"path": str(src), "episodes": 3, "frames": 340, "windows": 4, "generations_all": 4}
    assert b["dataset_written"]["episodes"] == 2 and (out / "dataset/meta/info.json").is_file()
    assert len(list((out / "preview").glob("*_input_vs_transfer.mp4"))) == 2
    assert (out / "decision.txt").read_text().startswith("At ") and "GO: Transfer every window" in b["decision"]
    assert "At " in capsys.readouterr().out
    one = t.main(["bench", "--dataset", str(src), "--out", str(env / "b1"), "--n", "1", "--cosmos-cmd", STUB])
    b1 = json.loads((env / "b1/bench.json").read_text())
    assert one == 0 and b1["s_per_chunk"] == pytest.approx(0.31) and "generation only" in b1["s_per_chunk_method"]
    # a GPU that is busy (training, serving) is refused
    fake_nvidia_smi(env / "bin", 60000)
    with pytest.raises(SystemExit, match="less than 65.4 GB free"):
        t.main(["bench", "--dataset", str(src), "--out", str(out), "--cosmos-cmd", STUB])
    # nothing came back: exit 1, and the decision says so
    fake_nvidia_smi(env / "bin", 1200)
    assert t.main(["bench", "--dataset", str(src), "--out", str(env / "b2"), "--cosmos-cmd", "false"]) == 1
    assert "No clip came back" in json.loads((env / "b2/bench.json").read_text())["decision"]


def test_decision_rule():
    b = {"s_per_chunk": 78.5, "startup_s": 60.0, "gpus": 1, "model": "edge/distilled", "guardrails": True,
         "cameras": ["cam2"], "chunk_frames": 93, "dataset": {"episodes": 300, "frames": 90000, "generations_all": 968}}
    text = t.decision(b, 3.5, 50)
    assert "all 968 cam2 chunks of this dataset's 300 episodes would take 21.1 h (3.2 chunks per episode)" in text
    assert "a 3.5 h window fits 159 chunks (~49 whole episodes" in text and "GO with TRANSFER_MAX_CHUNKS=159" in text
    assert "50 chunks take 1.11 h" in text
    small = b | {"dataset": {"episodes": 20, "frames": 6000, "generations_all": 64}}  # a bench at 20:00
    assert "GO: Transfer every window" in t.decision(small, 3.5, 50)
    projected = t.decision(small, 3.5, 50, plan_episodes=300)  # 300 episodes at the cutoff: 960 chunks
    assert "For 300 episodes at the cutoff (~960 chunks) that is 20.9 h" in projected
    assert "all 64 cam2 chunks of this dataset's 20 episodes would take 1.4 h" in projected
    assert "GO with TRANSFER_MAX_CHUNKS=159" in projected
    assert "NO-GO" in t.decision(b | {"s_per_chunk": 300.0}, 3.5, 50)
    assert "GO with TRANSFER_MAX_CHUNKS=318" in t.decision(b | {"gpus": 2}, 3.5, 50)


def test_pipeline_contract(env, monkeypatch):
    """pipeline.sh step 4 runs $TRANSFER_CMD <work>; step 6 trains on <work>/dataset:$TRANSFER_DATASET."""
    from mcap_episode import write_episode

    work = env / "work"
    for i in range(3):
        write_episode(work / "episodes" / f"ep_{i:03d}", TASKS[1], clock=1000.0 + 100 * i)
    gr00t, uv_log = env / "gr00t", env / "uv.log"
    gr00t.mkdir()
    (env / "bin" / "uv").write_text(f"#!/bin/sh\necho \"$*\" >> {uv_log}\n")
    (env / "bin" / "uv").chmod(0o755)
    base = dict(os.environ, GR00T_DIR=str(gr00t), PY=sys.executable, SKIP="1", HOLDOUT="1",
                TRANSFER_CMD=str(ROOT / "scripts/transfer_hook.sh"), TRANSFER_DATASET=str(work / "transfer"),
                TRANSFER_COSMOS_CMD=STUB, TRANSFER_MAX_CHUNKS="all")
    base.pop("PYTHONPATH", None)
    done = subprocess.run(["bash", str(ROOT / "scripts/pipeline.sh"), str(work)], env=base, capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    status = json.loads((work / "pipeline_status.json").read_text())
    assert status["state"] == "done" and status["transfer"]["state"] == "done" and status["transfer"]["episodes"] >= 2
    assert status["datasets"] == f"{work / 'dataset'}:{work / 'transfer'}"
    log = uv_log.read_text()
    assert f"--dataset-path {work / 'transfer'} --embodiment-tag NEW_EMBODIMENT" in log  # stats for it too
    assert f"--dataset-path {work / 'dataset'}:{work / 'transfer'} " in log
    eps = t.read_jsonl(work / "transfer/meta/episodes.jsonl")
    src_tasks = {e["source"]: e["tasks"] for e in t.read_jsonl(work / "dataset/meta/episodes.jsonl")}
    assert len(set(map(tuple, src_tasks.values()))) == 2  # stage 1 and stage 2 prompts
    assert all(e["synthetic"] and e["tasks"] == src_tasks[e["source"].split("+transfer")[0]] for e in eps)
    # run 2 on the training box: no Cosmos there, TRANSFER_MAX_CHUNKS=0 rebuilds from the (copied) cache against the
    # freshly converted <work>/dataset
    n_calls = len(calls(env))
    rebuild = {k: v for k, v in base.items() if k != "TRANSFER_COSMOS_CMD"} | {"TRANSFER_MAX_CHUNKS": "0"}
    done = subprocess.run(["bash", str(ROOT / "scripts/pipeline.sh"), str(work)], env=rebuild, capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    status = json.loads((work / "pipeline_status.json").read_text())
    assert status["transfer"]["state"] == "done", (status["transfer"], done.stderr[-2000:])
    assert status["transfer"]["episodes"] == len(eps)
    assert status["datasets"] == f"{work / 'dataset'}:{work / 'transfer'}" and len(calls(env)) == n_calls
    # Cosmos broken (and nothing cached): the pipeline still trains, on the real data only
    uv_log.unlink()
    import shutil

    shutil.rmtree(work / "transfer_cache")
    broken = dict(base, TRANSFER_COSMOS_CMD="false")
    done = subprocess.run(["bash", str(ROOT / "scripts/pipeline.sh"), str(work)], env=broken, capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    status = json.loads((work / "pipeline_status.json").read_text())
    assert status["state"] == "done" and status["datasets"] == str(work / "dataset")
    assert status["transfer"]["episodes"] == 0 and status["transfer"]["failed"] >= 2
    assert not (work / "transfer").exists()


def test_shell_scripts_parse_and_help():
    for name in ("transfer_hook.sh", "transfer_bench.sh", "setup_transfer.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / name)]).returncode == 0
    helped = subprocess.run(["bash", str(ROOT / "scripts/setup_transfer.sh"), "--help"], capture_output=True, text=True)
    assert helped.returncode == 0 and "COSMOS_EXPERIMENTAL" not in helped.stderr and "uv sync" in helped.stdout
