"""low_approach_target: turn the claw at hover height only when the open gripper clears the walls in every direction
at both the current and the target xy; else None (the usual high route). Stubs only, no motion."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402

GRASP_Z, ABOVE_Z, HOVER_Z = 0.0087, 0.2622, 0.1235


RIM = 0.1003
RIM_Z = RIM + 0.032 + pb.RIM_TURN_CLEAR_M


def _runner(blocked=(), blocked_at_rim=(), clear_from=None):
    calls = []

    def check(x, y, z, opening_mm=None, quat=None, color=None):
        calls.append((round(x, 3), round(y, 3), z, opening_mm, quat))
        if clear_from is not None and z >= clear_from - 1e-9:
            return True, "fingertips above bin wall top"
        bad = blocked_at_rim if z >= RIM_Z - 1e-9 else blocked
        return (False, "too close to the east wall") if (round(x, 3), round(y, 3)) in bad else (True, "ok")
    return SimpleNamespace(check_bin_wall_clearance=check,
                           floor=SimpleNamespace(source_bin=SimpleNamespace(wall_top_z_m=RIM, y_min=0.4221))), calls


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setitem(pb.LOW_APPROACH, "on", True)


def test_clear_all_round_turns_low():
    r, calls = _runner()
    assert pb.low_approach_target(r, [0.24, 0.55, HOVER_Z], 0.24, 0.60, GRASP_Z, ABOVE_Z, 74.0, "blue") == \
        (None, [0.24, 0.60, HOVER_Z])
    assert len(calls) == 2 and all(c[4] is None and c[3] == 74.0 and c[2] == HOVER_Z for c in calls)  # no quat


@pytest.mark.parametrize("blocked", [((0.24, 0.55),), ((0.24, 0.6),)])
def test_a_wall_in_reach_at_hover_height_rises_straight_up_then_turns_at_rim_height(blocked):
    r, _ = _runner(blocked)
    rise, low = pb.low_approach_target(r, [0.24, 0.55, HOVER_Z], 0.24, 0.60, GRASP_Z, ABOVE_Z, 74.0, "blue")
    assert rise == pytest.approx(RIM_Z) and low == [0.24, 0.60, pytest.approx(RIM_Z)]


def test_a_wall_in_reach_even_at_rim_height_keeps_the_high_route():
    r, _ = _runner(((0.24, 0.6),), ((0.24, 0.6),))
    assert pb.low_approach_target(r, [0.24, 0.55, HOVER_Z], 0.24, 0.60, GRASP_Z, ABOVE_Z, 74.0, "blue") is None


@pytest.mark.parametrize("z", [ABOVE_Z - 0.02, 0.30, GRASP_Z + 0.02])
def test_only_from_hover_height(z):
    r, calls = _runner()
    assert pb.low_approach_target(r, [0.24, 0.55, z], 0.24, 0.60, GRASP_Z, ABOVE_Z, 74.0, "blue") is None
    assert calls == []


def test_not_when_far_from_the_block():
    r, calls = _runner()
    assert pb.low_approach_target(r, [0.15, 0.50, HOVER_Z], 0.25, 0.62, GRASP_Z, ABOVE_Z, 74.0, "blue") is None
    assert calls == []


def test_off_switch(monkeypatch):
    monkeypatch.setitem(pb.LOW_APPROACH, "on", False)
    r, calls = _runner()
    assert pb.low_approach_target(r, [0.24, 0.55, HOVER_Z], 0.24, 0.60, GRASP_Z, ABOVE_Z, 74.0, "blue") is None


def test_steps_up_to_the_lowest_height_the_wall_check_passes():
    """Near a wall the live check wants the open tips higher than rim + 1.5 cm (~0.15-0.20): 5 mm steps up."""
    r, _ = _runner(((0.24, 0.6),), ((0.24, 0.6),), clear_from=0.175)
    rise, low = pb.low_approach_target(r, [0.24, 0.55, HOVER_Z], 0.24, 0.60, GRASP_Z, ABOVE_Z, 74.0, "blue")
    assert 0.175 <= rise < 0.18 and low[2] == rise


def test_a_low_move_through_cam1s_keep_out_rises_first(monkeypatch):
    """Both ends outside the zone but the straight line clips its corner: not at hover height (tips under the rim);
    the rise-then-turn height (tips over the rim + clearance) is outside the keep-out's reach."""
    r, _ = _runner()
    monkeypatch.setattr(pb, "cam1_crosses", lambda runner, a, b: True)
    rise, low = pb.low_approach_target(r, [0.16, 0.45, HOVER_Z], 0.20, 0.50, GRASP_Z, ABOVE_Z, 74.0, "blue")
    from forgis import tool as T
    assert rise is not None and rise - T.FINGERTIP_BELOW_TCP_M >= RIM + T.RIM_TIPS_CLEARANCE_M - 1e-9
