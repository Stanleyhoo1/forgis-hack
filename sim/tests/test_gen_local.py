"""One-episode smoke run of sim/gen_local.py: scene -> trajectory -> rendered frames -> a valid LeRobot dataset."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from sim.twin import lerobot_writer as LW

render_local = pytest.importorskip("sim.render_local")


def test_one_episode(tmp_path):
    from sim import gen_local

    out = tmp_path / "ds"
    sheet = tmp_path / "sheet.jpg"
    try:
        summary = gen_local.main(["--n", "1", "--out", str(out), "--size", "320x240", "--cam1", "grey",
                                  "--seed", "5", "--sheet", str(sheet)])
    except RuntimeError as e:
        if "EGL" in str(e) or "OpenGL" in str(e):
            pytest.skip(f"no offscreen renderer: {e}")
        raise
    assert summary["episodes"] == 1 and summary["problems"] == []
    assert LW.check_dataset(out) == []
    info = json.loads((out / "meta/info.json").read_text())
    assert info["source"] == "sim" and info["fps"] == 15
    assert info["features"]["observation.images.cam2"]["shape"][:2] == [480, 640]
    df = pd.read_parquet(out / "data/chunk-000/episode_000000.parquet")
    assert len(df) == summary["frames"] > 30
    task = json.loads((out / "meta/tasks.jsonl").read_text().splitlines()[0])["task"]
    assert task.startswith("approach and inspect the") and task.endswith("terminal block")
    meta = json.loads((out / "sim_meta/episode_000000.json").read_text())
    assert meta["trajectory"]["target_id"] in [b["id"] for b in meta["scene"]["blocks"]]
    assert sheet.is_file()
