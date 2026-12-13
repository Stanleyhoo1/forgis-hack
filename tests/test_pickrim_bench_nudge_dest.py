"""nudge_destination: drags at least NUDGE_MIN_DRAG_M, to a spot that's still pickable NUDGE_UNDERSHOOT_M short of it
(Stanley 12-13: 2 cm drags often left the block unpickable -> renudged). Stub evaluate_part; no motion."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402

SB = SimpleNamespace(x_min=0.1265, x_max=0.3574, y_min=0.4221, y_max=0.7550, wall_top_z_m=0.1003)
RUNNER = SimpleNamespace(floor=SimpleNamespace(source_bin=SB))
BLOCK = {"c": np.array([0.24, 0.70]), "colour": "blue", "pts": np.zeros((0, 2))}


def _with_pickable(monkeypatch, ok):
    monkeypatch.setattr(pb, "evaluate_part", lambda runner, p, colour, w3, yaw, others:
                        ("long", 46.5, None) if ok(tuple(float(v) for v in p["c"])) else None)
    monkeypatch.setattr(pb, "cam1_zone", lambda runner, x, y: False)


def test_drags_at_least_the_minimum(monkeypatch):
    _with_pickable(monkeypatch, lambda c: c[1] < 0.69)  # pickable once ~1 cm or more toward the middle
    d = pb.nudge_destination(RUNNER, BLOCK, np.zeros((0, 2)), 0.0, 0.0)
    assert d is not None and math.dist(d, BLOCK["c"]) >= pb.NUDGE_MIN_DRAG_M - 1e-9


def test_needs_the_undershoot_margin(monkeypatch):
    """A spot pickable only in a thin band (its 1.2 cm-short point isn't) isn't the first choice."""
    _with_pickable(monkeypatch, lambda c: c[1] < 0.655)
    d = pb.nudge_destination(RUNNER, BLOCK, np.zeros((0, 2)), 0.0, 0.0)
    short = np.asarray(d) + (BLOCK["c"] - np.asarray(d)) * (pb.NUDGE_UNDERSHOOT_M / math.dist(d, BLOCK["c"]))
    assert short[1] < 0.655


def test_none_when_nothing_is_pickable(monkeypatch):
    _with_pickable(monkeypatch, lambda c: False)
    assert pb.nudge_destination(RUNNER, BLOCK, np.zeros((0, 2)), 0.0, 0.0) is None


def test_no_drag_longer_than_the_cap(monkeypatch):
    """Only a spot 14 cm away is pickable: no destination beyond NUDGE_MAX_DRAG_M (the fallback is None here)."""
    _with_pickable(monkeypatch, lambda c: c[1] < 0.565)
    d = pb.nudge_destination(RUNNER, BLOCK, np.zeros((0, 2)), 0.0, 0.0)
    assert d is None or math.dist(d, BLOCK["c"]) <= pb.NUDGE_MAX_DRAG_M + 1e-9
