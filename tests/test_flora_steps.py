"""python -m pytest tests/test_flora_steps.py"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import flora_steps as f  # noqa: E402


def dataset(root: Path, sources: list[str], length=30):
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"fps": 15.0}))
    (root / "meta/episodes.jsonl").write_text("".join(
        json.dumps({"episode_index": i, "tasks": ["t"], "length": length, "source": s}) + "\n" for i, s in enumerate(sources)))
    for cam in ("cam1", "cam2"):
        d = root / "videos/chunk-000" / f"observation.images.{cam}"
        d.mkdir(parents=True)
        for i in range(len(sources)):
            (d / f"episode_{i:06d}.mp4").write_bytes(b"x")


def test_jobs_filter_captions(tmp_path):
    whole, flora, eps = tmp_path / "whole", tmp_path / "flora", tmp_path / "eps"
    dataset(whole, ["a[0:30]", "b[0:30]", "c[0:30]"])
    flora.mkdir()
    (flora / "rewards.jsonl").write_text(json.dumps({"id": "a", "expected_score": 4.6}) + "\n")
    (flora / "captions").mkdir()
    (flora / "captions/b.json").write_text(json.dumps({"segments": [{"start_s": 0, "end_s": 1, "caption": "x"}]}))
    assert f.jobs(whole, flora) == (2, 2)
    rjobs = f.read_jsonl(flora / "rewarder_jobs.jsonl")
    assert [j["id"] for j in rjobs] == ["b", "c"] and rjobs[0]["videos"][0].endswith("observation.images.cam1/episode_000001.mp4")
    assert [j["id"] for j in f.read_jsonl(flora / "captioner_jobs.jsonl")] == ["a", "c"]

    with open(flora / "rewards.jsonl", "a") as out:
        out.write(json.dumps({"id": "b", "expected_score": 1.4}) + "\n" + json.dumps({"id": "c", "score": 3}) + "\n")
    for name, outcome in (("a", "success"), ("b", "success"), ("c", "failure")):
        (eps / name).mkdir(parents=True)
        (eps / name / "episode.json").write_text(json.dumps({"outcome": outcome}))
    report = f.filter_rewards(flora, eps, 3.0)
    assert (flora / "exclude.txt").read_text() == "b\n"
    assert report["flora_dropped"] == 1 and report["flora_compared"] == 3 and report["flora_agreement"] == round(1 / 3, 3)

    final = tmp_path / "final"
    dataset(final, ["a[15:40]", "b[40:90]"])
    assert f.captions(flora, final) == 1
    assert json.loads((final / "meta/flora_captions.jsonl").read_text())["source"] == "b[40:90]"


def test_status(tmp_path):
    f.status(tmp_path / "s.json", ["step=3", "state=running", 'flora={"flora_dropped": 1}'])
    data = json.loads((tmp_path / "s.json").read_text())
    assert data["step"] == 3 and data["state"] == "running" and data["flora"]["flora_dropped"] == 1


def test_status_clears_stale_failed_step_on_rerun_and_done(tmp_path):
    p = tmp_path / "pipeline_status.json"
    f.status(p, ["started=2026-12-12T15:00:00", "state=running"])
    f.status(p, ["state=failed", "failed_step=2"])
    data = json.loads(p.read_text())
    assert data["state"] == "failed" and data["failed_step"] == 2

    # Unrelated metadata update while still failed keeps failed_step intact.
    f.status(p, ["episodes=4"])
    assert json.loads(p.read_text())["failed_step"] == 2

    # Starting a new run clears stale failed_step (and any prior finished timestamp).
    f.status(p, ["finished=2026-12-12T15:01:00"])
    f.status(p, ["started=2026-12-12T15:10:00", "state=running"])
    data = json.loads(p.read_text())
    assert data["state"] == "running" and "failed_step" not in data and "finished" not in data

    # Finishing directly after a prior failure also clears failed_step.
    f.status(p, ["state=failed", "failed_step=6"])
    f.status(p, ["state=done", "finished=2026-12-12T15:20:00"])
    data = json.loads(p.read_text())
    assert data["state"] == "done" and "failed_step" not in data and data["finished"] == "2026-12-12T15:20:00"
