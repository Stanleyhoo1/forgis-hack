"""find_pickable's last-resort nudge (staged run 4 + dress rehearsal, 12-13): a block nudged once (so in NUDGE_FAILS)
that ends up blocked by the walls or a neighbour gets one more nudge toward the middle when nothing else can be
nudged; once per spot per run, never for cam1's keep-out or failed grips. Stubs only: no motion, no camera."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402

B0 = (0.267, 0.662)   # where the blue sat in run 4 (in NUDGE_FAILS after its first nudge)
DEST = (0.251, 0.648)  # where run 5's nudge took it (pickable there)


class _Cell:
    def state(self):
        return {"tcp_pose": [0.24, 0.59, 0.30, 1.0, 0.0, 0.0, 0.0], "position": [0.0] * 6}


@pytest.fixture
def world(monkeypatch):
    """A one-block bin. survey2 reports the block blocked (by world['by']) until a nudge reaches DEST, where it is
    pickable unless world['pickable_at_dest'] is False. plan_nudge mimics the real one's NUDGE_FAILS rule."""
    w = {"c": B0, "by": "walls", "pickable_at_dest": True, "nudges": [], "plans": []}
    monkeypatch.setattr(pb, "NUDGE_FAILS", [B0])
    monkeypatch.setattr(pb, "LAST_RESORT", [])
    monkeypatch.setattr(pb, "STATS", {**pb.STATS, "nudge": 0})

    def survey2(cell, runner, colour, ref):
        part = {"c": w["c"], "colour": "blue", "pts": None}
        if w["c"] == DEST and w["pickable_at_dest"]:
            part["why"] = ""
            return [part], [part]
        part["why"], part["by"] = "blocked", w["by"]
        return [], [part]

    def plan_nudge(runner, blobs, prefer=None, w3=0.0, yaw=0.0, ignore_fails=False):
        w["plans"].append(ignore_fails)
        for b in blobs:
            if not ignore_fails and any(math.dist(b["c"], f) < 0.015 for f in pb.NUDGE_FAILS):
                continue
            if b["c"] == DEST:  # already in the middle: the real planner finds no drag >= 1.5 cm
                continue
            return (b, b["c"], 0.0, DEST, DEST)
        return None

    def nudge(cell, runner, stop, plan):
        w["nudges"].append(plan[0]["c"])
        w["c"] = plan[4]
        return True

    monkeypatch.setattr(pb, "survey2", survey2)
    monkeypatch.setattr(pb, "plan_nudge", plan_nudge)
    monkeypatch.setattr(pb, "nudge", nudge)
    monkeypatch.setattr(pb, "empty_reference", lambda cell, runner, stop: b"ref")
    return w


def _find():
    return pb.find_pickable(_Cell(), SimpleNamespace(), None, "any", b"ref", 3)


def test_a_wall_blocked_block_nudged_before_gets_one_more_nudge(world, capsys):
    ranked, _ = _find()
    assert [p["c"] for p in ranked] == [DEST]
    assert world["nudges"] == [B0] and world["plans"] == [False, True]
    assert B0 in pb.LAST_RESORT and DEST in pb.LAST_RESORT
    assert "last resort" in capsys.readouterr().out


def test_only_once_per_spot(world):
    world["pickable_at_dest"] = False
    ranked, _ = _find()
    assert ranked == [] and world["nudges"] == [B0]  # at DEST, still blocked: no second last-resort nudge
    world["c"] = B0  # even if it ends up back where it started
    ranked, _ = _find()
    assert ranked == [] and world["nudges"] == [B0]


def test_a_neighbour_blocked_block_gets_one_too(world):
    world["by"] = "neighbours"
    ranked, _ = _find()
    assert [p["c"] for p in ranked] == [DEST] and world["nudges"] == [B0]


@pytest.mark.parametrize("by", ["cam1", "grip"])
def test_not_for_keep_out_or_failed_grips(world, by):
    world["by"] = by
    ranked, _ = _find()
    assert ranked == [] and world["nudges"] == []
