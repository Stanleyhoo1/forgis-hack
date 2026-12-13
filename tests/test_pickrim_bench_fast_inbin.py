"""--fast-inbin: default-speed (non-contact) move_l legs under the rims run at FAST['inbin']; explicit speeds (contact
moves) and the fast legs are untouched; off by default. Stubs only, no motion."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402

SB = SimpleNamespace(x_min=0.1265, x_max=0.3574, y_min=0.4221, y_max=0.7550, wall_top_z_m=0.1003)
Q = [0.0] * 6


class _Runner:
    def __init__(self, start):
        self.tcp = list(start)
        self.moves = []
        self.floor = SimpleNamespace(source_bin=SB, z_at=lambda x, y: -0.0165)
        self.cell = SimpleNamespace(state=lambda: {"tcp_pose": self.tcp + [1.0, 0.0, 0.0, 0.0]})
        self.move_j_speed = 0.25

    def _safe_move_l(self, xyz, q, stop, **kw):
        self.moves.append((list(xyz), kw.get("speed")))
        self.tcp = list(xyz)


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    for k, v in pb.FAST.items():
        monkeypatch.setitem(pb.FAST, k, v)
    monkeypatch.setitem(pb.FAST, "on", True)
    monkeypatch.setitem(pb.FAST, "inbin", 0.06)


def test_a_default_speed_leg_under_the_rims_runs_at_inbin():
    r = _Runner([0.24, 0.60, 0.12])
    pb.move_l(r, [0.24, 0.60, 0.05], Q, None)
    assert r.moves == [([0.24, 0.60, 0.05], 0.06)]


@pytest.mark.parametrize("speed", [0.005, 0.01, 0.02])
def test_explicit_contact_speeds_are_untouched(speed):
    r = _Runner([0.24, 0.60, 0.05])
    pb.move_l(r, [0.24, 0.60, 0.03], Q, None, speed=speed)
    assert r.moves[-1][1] == speed


def test_a_crossing_move_is_fast_above_and_inbin_below():
    r = _Runner([0.30, 0.50, 0.32])
    pb.move_l(r, [0.20, 0.60, 0.08], Q, None)
    assert [m[1] for m in r.moves] == [pb.FAST["lin"], 0.06]


def test_off_by_default(monkeypatch):
    monkeypatch.setitem(pb.FAST, "inbin", None)
    r = _Runner([0.24, 0.60, 0.12])
    pb.move_l(r, [0.24, 0.60, 0.05], Q, None)
    assert r.moves == [([0.24, 0.60, 0.05], None)]


def test_the_cap_stays_below_every_fast_speed():
    assert pb.FAST_INBIN_MAX < 0.10


def test_no_inbin_keeps_the_runner_speed_below_and_fast_above():
    """Safety review: nudge:down (no_inbin) ends 16 mm over the floor right above a block: its part under the rims
    keeps the runner's speed, its free-air part above them still runs fast."""
    r = _Runner([0.30, 0.50, 0.32])
    pb.move_l(r, [0.20, 0.60, 0.08], Q, None, no_inbin=True)
    assert [m[1] for m in r.moves] == [pb.FAST["lin"], None]


def test_nudge_down_is_marked():
    import inspect
    assert 'label="nudge:down",\n           no_inbin=True' in inspect.getsource(pb.nudge)
