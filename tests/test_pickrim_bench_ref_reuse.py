"""--fast: empty_reference reuses the release check's photo (same check pose, jaws open, found EMPTY, < 30 s old)
instead of a second identical photo; otherwise the usual move + open + photo. Stubs only, no motion."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402


class _Cell:
    def __init__(self, tcp):
        self.tcp, self.calls = list(tcp), []

    def state(self):
        return {"tcp_pose": self.tcp + [1.0, 0.0, 0.0, 0.0]}

    def gripper_open(self):
        self.calls.append("open")

    def image(self, cam):
        self.calls.append("image")
        return b"new-photo"


@pytest.fixture
def env(monkeypatch, tmp_path):
    moves = []
    monkeypatch.setattr(pb, "OUT", tmp_path)
    monkeypatch.setattr(pb, "move_l", lambda *a, **k: moves.append(k.get("label")))
    monkeypatch.setattr(pb, "block_floor_points", lambda jpeg, runner, pose: [])
    monkeypatch.setattr(pb, "tip_windows", lambda jpeg: [])
    monkeypatch.setattr(pb.time, "sleep", lambda s: None)
    monkeypatch.setattr(pb, "check_pose", lambda: ([0.24, 0.59, 0.30], [0.0, 1.0, 0.0, 0.0]))
    monkeypatch.setitem(pb.FAST, "on", True)
    pb.LAST_EMPTY.clear()
    yield moves
    pb.LAST_EMPTY.clear()


def test_a_fresh_release_check_photo_at_the_pose_is_reused(env):
    pb.LAST_EMPTY.update(jpeg=b"release-check-photo", t=time.time())
    cell = _Cell([0.24, 0.59, 0.30])
    assert pb.empty_reference(cell, SimpleNamespace(), None) == b"release-check-photo"
    assert env == [] and cell.calls == [] and pb.LAST_EMPTY == {}


@pytest.mark.parametrize("age, tcp", [(40.0, [0.24, 0.59, 0.30]), (1.0, [0.24, 0.62, 0.30])])
def test_old_photo_or_arm_elsewhere_takes_a_new_one(env, age, tcp):
    pb.LAST_EMPTY.update(jpeg=b"release-check-photo", t=time.time() - age)
    cell = _Cell(tcp)
    assert pb.empty_reference(cell, SimpleNamespace(), None) == b"new-photo"
    assert env == ["empty-ref"] and cell.calls == ["open", "image"]


def test_without_fast_nothing_is_reused(env, monkeypatch):
    monkeypatch.setitem(pb.FAST, "on", False)
    pb.LAST_EMPTY.update(jpeg=b"release-check-photo", t=time.time())
    cell = _Cell([0.24, 0.59, 0.30])
    assert pb.empty_reference(cell, SimpleNamespace(), None) == b"new-photo"
