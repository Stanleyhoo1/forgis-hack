"""pickrim_bench --fast (opt-in): a move_l asked for at the default speed runs at FAST["lin"] only with the fingertips
(and a held block) >= max(bin rim, rim_ref_m) + clear_m at both ends, split where it crosses that height; explicit slow
speeds are never touched; --fast-descent only with the flag and never below TIPS_M. Stub runner only, no cell."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402
from forgis.tool import FINGERTIP_BELOW_TCP_M as TIPS  # noqa: E402

SB = SimpleNamespace(x_min=0.1265, x_max=0.3574, y_min=0.4221, y_max=0.7550, wall_top_z_m=0.1003)
FLOOR_Z = -0.0165
REF = 0.125  # max(the grey bin's rim 0.1003, FAST rim_ref_m: the boxes' rims)
Z_THR = REF + 0.03 + 0.008 + TIPS  # TCP z where tips + held block cross the threshold: 0.195
Q = [0.0] * 6


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    for k, v in pb.FAST.items():
        monkeypatch.setitem(pb.FAST, k, v)
    monkeypatch.setitem(pb.FAST, "on", True)


class _Runner:
    """_safe_move_l moves the stub TCP to each target and records (xyz, speed, kwargs)."""

    def __init__(self, start, rim=SB.wall_top_z_m):
        self.tcp = list(start)
        self.moves = []
        self.floor = SimpleNamespace(source_bin=SimpleNamespace(**{**vars(SB), "wall_top_z_m": rim}),
                                     z_at=lambda x, y: FLOOR_Z)
        self.cell = SimpleNamespace(state=lambda: {"tcp_pose": self.tcp + [1.0, 0.0, 0.0, 0.0]})
        self.move_j_speed = 0.15

    def _safe_move_l(self, xyz, q, stop, **kw):
        self.moves.append((list(xyz), kw.get("speed"), kw))
        self.tcp = list(xyz)


def _move(start, end, rim=SB.wall_top_z_m, **kw):
    r = _Runner(start, rim)
    pb.move_l(r, end, Q, None, **kw)
    return r.moves


# (1) fast only with both ends' tips + held block >= REF + 3 cm
@pytest.mark.parametrize("z0, z1, fast", [
    (Z_THR + 1e-4, 0.30, True),
    (0.30, Z_THR + 1e-4, True),
    (0.30, 0.40, True),
    (Z_THR - 0.001, 0.30, False),   # start just under
    (0.30, Z_THR - 0.001, False),
    (REF + 0.03 + TIPS + 0.004, 0.30, False),  # tips 3 cm over but the held block (8 mm under them) not
])
def test_fast_only_above_the_threshold_at_both_ends(z0, z1, fast):
    """Fast with both ends over; with an end under, the part touching it is slow and any fast part (a split, made
    split_margin_m above the threshold) has both ends over the threshold."""
    a, b = [0.24, 0.60, z0], [0.20, 0.55, z1]
    moves = _move(a, b, check_walls=True)
    if fast:
        assert len(moves) == 1 and moves[0][1] == pb.FAST["lin"]
        return
    low = moves[0] if z0 < z1 else moves[-1]
    assert low[1] is None
    starts = [a] + [m[0] for m in moves[:-1]]
    for st, (end, speed, _) in zip(starts, moves):
        if speed is not None:
            assert min(st[2], end[2]) >= Z_THR - 1e-9


def test_the_reference_is_the_higher_rim():
    """A bin rim above rim_ref_m raises the threshold: a move that's fast over the boxes' rims isn't over it."""
    z0 = Z_THR + 0.012  # fast with the default rim, 3 mm under the raised threshold (0.14 rim -> TCP 0.210)
    assert _move([0.24, 0.60, z0], [0.24, 0.60, 0.30])[0][1] == pb.FAST["lin"]
    raised = _move([0.24, 0.60, z0], [0.24, 0.60, 0.30], rim=0.14)
    assert raised[0][1] is None  # the part from z0 (under the raised threshold) is slow
    assert all(m[0][2] >= 0.14 + 0.03 + 0.008 + TIPS - 1e-9 for m in raised if m[1] is not None)


def test_no_tcp_reading_no_fast():
    r = _Runner([0.24, 0.60, 0.30])
    r.cell = SimpleNamespace(state=lambda: (_ for _ in ()).throw(RuntimeError("no state")))
    pb.FAST["log"] = None
    pb.move_l(r, [0.24, 0.60, 0.40], Q, None)
    assert [m[1] for m in r.moves] == [None]


# (2) explicit speeds are never changed (descents, nudges, set-downs, releases)
@pytest.mark.parametrize("speed", [0.005, 0.01, 0.02])
@pytest.mark.parametrize("z0, z1", [(0.30, 0.40), (0.30, 0.10), (0.10, 0.30)])
def test_explicit_speeds_are_untouched(speed, z0, z1):
    moves = _move([0.24, 0.60, z0], [0.24, 0.60, z1], speed=speed)
    assert [(m[0][2], m[1]) for m in moves] == [(z1, speed)]


# (3) a crossing move is split at the crossing: descending fast then default, ascending default then fast
@pytest.mark.parametrize("descending", [True, False])
def test_crossing_moves_split_at_the_threshold(descending):
    a, b = [0.30, 0.50, 0.32], [0.20, 0.60, 0.08]
    if not descending:
        a, b = b, a
    kw = dict(check_walls=True, opening_mm=60.0, monotonic_z_dir="down" if descending else "up", label="leg")
    moves = _move(a, b, **kw)
    assert len(moves) == 2
    (mid, s1, k1), (end, s2, k2) = moves
    z_split = Z_THR + pb.FAST["split_margin_m"]  # split a margin above the threshold (arm landing error)
    assert end == b and mid[2] == pytest.approx(z_split) and pb.FAST["split_margin_m"] >= 0.002
    t = (z_split - a[2]) / (b[2] - a[2])
    assert mid == pytest.approx([a[i] + t * (b[i] - a[i]) for i in range(3)])  # on the straight line
    assert (s1, s2) == ((pb.FAST["lin"], None) if descending else (None, pb.FAST["lin"]))
    for k in ("check_walls", "opening_mm", "monotonic_z_dir"):
        assert k1[k] == k2[k] == kw[k]
    assert k1["label"].startswith("leg:") and k2["label"].startswith("leg:")
    for (p, s, _), lo in ((moves[0], a), (moves[1], mid)):  # every fast part: both ends over the threshold
        if s is not None:
            assert min(lo[2], p[2]) >= Z_THR - 1e-9


def test_a_sliver_of_a_crossing_is_not_split():
    moves = _move([0.24, 0.60, Z_THR + 0.002], [0.24, 0.60, 0.05])
    assert [m[1] for m in moves] == [None]


# (4) fast:pre-descent only with --fast-descent, never below TIPS_M
class _Stop(Exception):
    pass


def _grasp(monkeypatch, *, descent, pre_tips=0.045, grasp_z=FLOOR_Z + 0.005 + TIPS):
    seen = []
    monkeypatch.setitem(pb.FAST, "descent", descent)
    monkeypatch.setitem(pb.FAST, "pre_tips_m", pre_tips)
    for g in ("LAST_SIDE", "LAST_GRIP_MM", "GRASP_LOWER_M"):
        monkeypatch.setattr(pb, g, getattr(pb, g))
    monkeypatch.setattr(pb, "GRASP_LOWER_M", 0.0)
    monkeypatch.setattr(pb, "others_than", lambda pts, *a, **k: np.zeros((0, 2)))
    monkeypatch.setattr(pb, "evaluate_part", lambda *a, **k: ("long", 46.5, (0, 0, 0.0, Q, 60.0, 0)))
    monkeypatch.setattr(pb, "open_gripper_mm", lambda *a, **k: None)
    monkeypatch.setattr(pb, "ask", lambda *a, **k: True)
    monkeypatch.setattr(pb, "move_l", lambda r, xyz, q, stop, **kw: seen.append(("move_l", list(xyz), kw)))

    def descend(r, xyz, q, stop, lift_to_z, **kw):
        seen.append(("guarded", list(xyz), kw))
        raise _Stop

    monkeypatch.setattr(pb, "guarded_descend", descend)
    runner = SimpleNamespace(
        _target_xyz=[0.25, 0.60, 0.0], floor=SimpleNamespace(source_bin=SB, z_at=lambda x, y: FLOOR_Z),
        grasp_width_mm_for_color=lambda c: 46.5, preopen_actual_mm=lambda c: 60.0,
        safe_grasp_z_m=lambda x, y, width_mm=None: grasp_z, _effective_transit_z_m=lambda: 0.25, approach_height_m=0.12)
    cell = SimpleNamespace(state=lambda: {"position": Q, "tcp_pose": [0.25, 0.60, 0.25, 0.0, 1.0, 0.0, 0.0]})
    with pytest.raises(_Stop):
        pb.grasp_and_lift(cell, runner, None, "blue", part={"c": (0.25, 0.60), "pts": np.zeros((5, 2))})
    return seen


def test_no_fast_descent_without_the_flag(monkeypatch):
    seen = _grasp(monkeypatch, descent=False)
    assert [s[0] for s in seen] == ["move_l", "guarded"]
    assert all(s[2].get("label") != "fast:pre-descent" and s[2].get("speed") is None for s in seen)


@pytest.mark.parametrize("pre_tips", [0.045, 0.06])
def test_fast_descent_stops_at_tips_m_then_guarded(monkeypatch, pre_tips):
    seen = _grasp(monkeypatch, descent=True, pre_tips=pre_tips)
    assert [s[0] for s in seen] == ["move_l", "move_l", "guarded"]
    _, xyz, kw = seen[1]
    assert kw["label"] == "fast:pre-descent" and kw["speed"] == pb.FAST["lin"] and kw["monotonic_z_dir"] == "down"
    assert xyz[2] - TIPS - FLOOR_Z == pytest.approx(pre_tips)  # the tips stop TIPS_M over the floor, not lower
    assert seen[2][1][2] < xyz[2]


def test_no_fast_descent_when_the_grasp_is_near_tips_m(monkeypatch):
    """A grasp within 1 cm under the pre-descent height (a block on another): straight to the guarded descent."""
    seen = _grasp(monkeypatch, descent=True, grasp_z=FLOOR_Z + 0.045 + TIPS - 0.009)
    assert [s[0] for s in seen] == ["move_l", "guarded"]


# (5) --fast sets move_j 0.25 rad/s, (6) without it nothing changes
def _main(monkeypatch, tmp_path, *flags):
    seen = {}

    class Runner:
        def __init__(self, **kw):
            self.floor = SimpleNamespace(source_bin=SB, z_at=lambda x, y: FLOOR_Z)
            self.check_bin_wall_clearance = lambda *a, **k: (True, "")
            self.finger_pad_margin_m = 0.005
            self.move_j_speed = 0.15

        def safe_release_z_m(self, *a):
            return 0.2

        def _require_live_calibration(self):
            return None

    def kit_cycle(cell, runner, stop, args, n):
        seen.update(move_j=runner.move_j_speed, fast=dict(pb.FAST))
        return True

    cell = SimpleNamespace(halted=None, start_watch=lambda: None, stop_once=lambda: "stopped",
                           state=lambda: {"mode": "ready"}, jog_status=lambda: {"on": False})
    monkeypatch.setattr(pb, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "cell_api", SimpleNamespace(Cell=lambda *a, **k: object()))
    monkeypatch.setenv("CELL_HOST", "stub")
    monkeypatch.setenv("CELL_TOKEN", "stub")
    monkeypatch.setenv("FORGIS_DEFECT_MODEL", "")
    monkeypatch.setattr(pb, "OUT", tmp_path)
    monkeypatch.setattr(pb, "ResilientCell", lambda *a, **k: cell)
    monkeypatch.setattr(pb, "FallbackPolicyRunner", Runner)
    monkeypatch.setattr(pb, "kit_cycle", kit_cycle)
    for g in ("AUTO", "RIM_WALL", "GRIP", "SQUEEZE_MM", "GRIP_FORCE_N", "KIT_MARGIN", "SQUEEZE_SHORT_MM",
              "GRIP_FORCE_SHORT_N", "USE_FASTSAM", "CAM1_WALL_M", "GRASP_LOWER_M", "OUTER_REACH_M"):
        monkeypatch.setattr(pb, g, getattr(pb, g))
    for k, v in pb.CAM1.items():
        monkeypatch.setitem(pb.CAM1, k, v)
    for k, v in pb.DETECTOR.items():
        monkeypatch.setitem(pb.DETECTOR, k, v)
    monkeypatch.setitem(pb.FAST, "on", False)
    monkeypatch.setattr(pb.sys, "argv", ["pickrim_bench.py", "--mode", "kit", "--repeat", "1", "--inspector-model", "",
                                         *flags])
    assert pb.main() == 0
    return seen


def test_fast_flag_sets_move_j_and_the_fast_legs(monkeypatch, tmp_path, capsys):
    seen = _main(monkeypatch, tmp_path, "--fast", "--fast-speed", "0.3")
    assert seen["move_j"] == 0.25
    assert seen["fast"]["on"] and seen["fast"]["lin"] == 0.15 and not seen["fast"]["descent"]
    assert "--fast check" in capsys.readouterr().out


def test_fast_descent_flag_is_floored_at_4_cm(monkeypatch, tmp_path):
    seen = _main(monkeypatch, tmp_path, "--fast", "--fast-descent", "0.01")
    assert seen["fast"]["descent"] and seen["fast"]["pre_tips_m"] == 0.04


def test_without_fast_nothing_changes(monkeypatch, tmp_path, capsys):
    seen = _main(monkeypatch, tmp_path)
    assert seen["move_j"] == 0.15
    assert not seen["fast"]["on"] and not seen["fast"]["descent"] and seen["fast"]["log"] is None
    assert "--fast" not in capsys.readouterr().out
    pb.FAST["on"] = False
    for z0, z1 in ((0.30, 0.40), (0.30, 0.10)):
        moves = _move([0.24, 0.60, z0], [0.24, 0.60, z1], check_walls=True)
        assert [(m[1], m[2].get("check_walls")) for m in moves] == [(None, True)]



@pytest.mark.parametrize("descending", [True, False])
def test_landing_error_at_the_split_keeps_the_fast_part_over_the_rule(descending):
    """Staged run 1 (12-13): the arm landed 0.13 mm under a commanded split point, and the fast part starts wherever
    the arm actually is. With the arm landing 1.5 mm under every commanded point, every fast part still starts and
    ends with tips + held block >= the threshold."""
    a, b = [0.30, 0.50, 0.32], [0.20, 0.60, 0.08]
    if not descending:
        a, b = b, a
    r = _Runner(a)
    seen = []

    def land_low(xyz, q, stop, **kw):
        seen.append((list(r.tcp), kw.get("speed")))
        r.tcp = [float(xyz[0]), float(xyz[1]), float(xyz[2]) - 0.0015]
        seen[-1] = seen[-1] + (list(r.tcp),)

    r._safe_move_l = land_low
    pb.move_l(r, b, Q, None, label="leg")
    fast = [(s0, s1) for s0, sp, s1 in seen if sp == pb.FAST["lin"]]
    assert len(seen) == 2 and len(fast) == 1
    for s0, s1 in fast:
        assert min(s0[2], s1[2]) >= Z_THR - 1e-9



def test_ik_fallback_keeps_its_speed_inside_move_l_and_descents():
    """--fast's move_j 0.25 is for named-pose moves: during a move_l (and a guarded descent) the runner's
    move_j_speed - fallback_pick's ik_speed - is the pre-fast value, and 0.25 again after (Yubo's review MEDIUM)."""
    r = _Runner([0.24, 0.60, 0.30])
    pb.FAST["ik_speed"], r.move_j_speed = 0.15, 0.25
    seen = []
    def _ml(xyz, q, stop, **kw):
        seen.append(r.move_j_speed)
        r.tcp = list(xyz)

    r._safe_move_l = _ml
    r._guarded_descend = lambda xyz, q, stop, **kw: seen.append(r.move_j_speed) or (True, "")
    pb.move_l(r, [0.24, 0.60, 0.05], Q, None)  # split: two _safe_move_l calls
    pb.guarded_descend(r, [0.24, 0.60, 0.03], Q, None, lift_to_z=0.30)
    assert seen and all(v == 0.15 for v in seen) and r.move_j_speed == 0.25
    pb.FAST["on"] = False  # without --fast nothing is swapped
    r.move_j_speed = 0.15
    pb.move_l(r, [0.24, 0.60, 0.29], Q, None)
    assert seen[-1] == 0.15 and r.move_j_speed == 0.15
