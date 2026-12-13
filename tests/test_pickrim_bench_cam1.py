"""pickrim_bench's cam1 keep-out: no low move within CAM1_WALL_M of the bin's near wall at x >= CAM1_X_MIN_M (the
forearm reaches cam1's stack there, PR #56). Stub runner only, no cell."""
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

SB = SimpleNamespace(x_min=0.1265, x_max=0.3574, y_min=0.4221, y_max=0.7550, wall_top_z_m=0.1003)
FLOOR_Z = -0.0165
LOW = FLOOR_Z + 0.005 + 0.032  # TCP with the tips 5 mm over the bin floor


def runner(inner_ok=True):
    calls = []

    def inner(x, y, z, *a, **k):
        calls.append((x, y, z))
        return (inner_ok, "inner")

    r = SimpleNamespace(floor=SimpleNamespace(source_bin=SB, z_at=lambda x, y: FLOOR_Z),
                        check_bin_wall_clearance=inner)
    pb.add_cam1_keep_out(r)
    return r, calls


def test_low_moves_near_the_near_wall_are_refused():
    r, calls = runner()
    for x, y in ((0.25, SB.y_min + 0.01), (0.17, SB.y_min + 0.05), (0.34, SB.y_min + 0.069)):
        ok, why = r.check_bin_wall_clearance(x, y, LOW, opening_mm=0.0, quat=[1, 0, 0, 0])
        assert not ok and "cam1 keep-out" in why
    assert calls == []


@pytest.mark.parametrize("x, y, z", [
    (0.25, SB.y_min + 0.071, LOW),                        # 7 cm out
    (0.165, SB.y_min + 0.02, LOW),                        # west of the camera box
    (0.25, SB.y_min + 0.02, SB.wall_top_z_m + 0.021 + 0.032),  # tips 2 cm over the rim
])
def test_outside_the_zone_the_wall_check_decides(x, y, z):
    r, calls = runner()
    assert r.check_bin_wall_clearance(x, y, z) == (True, "inner")
    r2, _ = runner(inner_ok=False)
    assert r2.check_bin_wall_clearance(x, y, z) == (False, "inner")
    assert calls == [(x, y, z)]


def test_hovers_are_exempt(monkeypatch):
    r, _ = runner()
    monkeypatch.setattr(pb, "CAM1_HOVER", True)
    assert r.check_bin_wall_clearance(0.25, SB.y_min + 0.01, 0.12) == (True, "inner")


def test_hover_over_is_not_raised_by_the_keep_out(monkeypatch):
    seen = []
    r, _ = runner()
    r.calib = SimpleNamespace(tcp_T_camera=np.eye(4))
    r.inspect_height_m = 0.14
    r.preopen_actual_mm = lambda c: 60.0
    monkeypatch.setattr(pb, "open_gripper_mm", lambda *a: None)
    monkeypatch.setattr(pb, "move_l", lambda runner, xyz, *a, **k: seen.append((xyz, pb.CAM1_HOVER)))
    monkeypatch.setattr(pb.time, "sleep", lambda s: None)
    pb.hover_over(None, r, None, (0.25, SB.y_min + 0.03), "blue")
    assert seen == [([0.25, SB.y_min + 0.03, FLOOR_Z + 0.14], True)]
    assert pb.CAM1_HOVER is False
    seen.clear()
    pb.hover_over(None, r, None, (0.25, SB.y_min + 0.03), "blue", dz=-0.07)
    (xyz, exempt), = seen
    assert not exempt and xyz[2] - 0.032 >= SB.wall_top_z_m + 0.02 - 1e-9


def test_cam1_wall_0_turns_it_off(monkeypatch):
    monkeypatch.setattr(pb, "CAM1_WALL_M", 0.0)
    r, _ = runner()
    assert r.check_bin_wall_clearance(0.25, SB.y_min + 0.01, LOW) == (True, "inner")


def test_a_drag_across_the_zone_corner_counts():
    r, _ = runner()
    assert pb.cam1_crosses(r, (0.16, SB.y_min + 0.03), (0.25, SB.y_min + 0.13))
    assert not pb.cam1_crosses(r, (0.16, SB.y_min + 0.03), (0.16, SB.y_min + 0.13))
    assert not pb.cam1_crosses(r, (0.20, SB.y_min + 0.11), (0.33, SB.y_min + 0.20))


def test_crossing_catches_a_corner_clip_between_samples():
    r, _ = runner()
    c = (pb.CAM1_X_MIN_M, SB.y_min + pb.CAM1_WALL_M)
    a, b = (c[0] - 0.05, c[1] - 0.0499), (c[0] + 0.0511, c[1] + 0.05)
    assert pb.cam1_zone(r, c[0] + 0.0005, c[1] - 0.0004)
    assert pb.cam1_crosses(r, a, b)
    assert pb.cam1_crosses(r, b, a)
    assert not pb.cam1_crosses(r, (c[0] - 0.05, c[1] - 0.049), (c[0] + 0.05, c[1] + 0.05))


def test_nudges_never_drag_into_the_zone(monkeypatch):
    monkeypatch.setattr(pb, "evaluate_part", lambda *a, **k: ("long", 60.0, None))
    r, _ = runner()
    b = {"c": np.array([0.25, SB.y_min + 0.05]), "colour": "blue"}
    d = pb.nudge_destination(r, b, np.empty((0, 2)), 0.0, 0.0)
    assert d is not None and not pb.cam1_zone(r, *d)


def test_rim_flips_go_to_the_east_wall(monkeypatch):
    walls = []
    monkeypatch.setattr(pb, "free_rim_along", lambda wall, xy: (walls.append(wall), (0.59, True))[1])
    assert pb.choose_rim("near", (0.24, 0.59)) == ("east", 0.59)
    assert walls == ["east"]
    monkeypatch.setattr(pb, "CAM1_WALL_M", 0.0)
    assert pb.choose_rim("near", (0.24, 0.59)) == ("near", 0.59)


def test_no_rim_spot_in_the_zone(monkeypatch):
    monkeypatch.setattr(pb, "ALONG", dict(pb.ALONG, east=(pb.SOURCE_BIN_Y_MIN + 0.06, 0.59)))
    monkeypatch.setattr(pb, "BIN_POINTS", np.empty((0, 2)))
    assert pb.free_rim_along("east", None) == (0.59, True)
    monkeypatch.setattr(pb, "ALONG", dict(pb.ALONG, east=(pb.SOURCE_BIN_Y_MIN + 0.06,)))
    assert pb.free_rim_along("east", None)[1] is False


def test_kit_cycle_ends_when_only_keep_out_blocks_are_left(monkeypatch):
    monkeypatch.setattr(pb, "empty_reference", lambda *a: b"")
    monkeypatch.setattr(pb, "find_pickable", lambda *a: ([], b""))
    monkeypatch.setattr(pb, "IN_BIN_COUNT", 2)
    monkeypatch.setattr(pb, "CAM1_LEFT", 2)
    args = SimpleNamespace(colour="any", grip="auto", nudges=3)
    assert pb.kit_cycle(None, None, None, args, 1) == "cam1"
    monkeypatch.setattr(pb, "CAM1_LEFT", 1)
    assert pb.kit_cycle(None, None, None, args, 1) is False


def test_no_knock_off_while_the_keep_out_is_on(monkeypatch):
    knocks = []
    monkeypatch.setattr(pb, "check_pose", lambda: ([0.24, 0.5, 0.3], [1, 0, 0, 0]))
    monkeypatch.setattr(pb, "move_l", lambda *a, **k: None)
    monkeypatch.setattr(pb.time, "sleep", lambda s: None)
    monkeypatch.setattr(pb, "jaws_stuck", lambda *a: 1)
    monkeypatch.setattr(pb, "knock_off", lambda *a: knocks.append(a))
    cell = SimpleNamespace(gripper_open=lambda: None)
    assert pb.release_check(cell, None, None, b"") is False
    assert knocks == []
    monkeypatch.setattr(pb, "CAM1_WALL_M", 0.0)
    pb.release_check(cell, None, None, b"")
    assert len(knocks) == 2


def _hover_runner(monkeypatch, seen):
    r, _ = runner()
    r.calib = SimpleNamespace(tcp_T_camera=np.eye(4))
    r.inspect_height_m = 0.14
    r.preopen_actual_mm = lambda c: 60.0
    monkeypatch.setattr(pb, "open_gripper_mm", lambda *a: None)
    monkeypatch.setattr(pb, "move_l", lambda runner, xyz, *a, **k: seen.append(list(xyz)))
    monkeypatch.setattr(pb.time, "sleep", lambda s: None)
    return r


def test_lowered_close_up_does_not_cut_through_the_zone(monkeypatch):
    seen = []
    r = _hover_runner(monkeypatch, seen)
    start = [0.16, SB.y_min + 0.03, FLOOR_Z + 0.07]  # a low shot just outside the zone (x < 0.17)
    cell = SimpleNamespace(state=lambda: {"tcp_pose": start + [1, 0, 0, 0]})
    dz = pb.hover_over(cell, r, None, (0.20, SB.y_min + 0.03), "blue", dz=-0.07)
    safe = SB.wall_top_z_m + 0.02 + 0.032
    path = [start] + seen
    for a, b in zip(path, path[1:]):
        for t in np.linspace(0, 1, 50):
            x, y, z = (np.array(a) + t * (np.array(b) - np.array(a))).tolist()
            assert not (pb.cam1_zone(r, x, y) and z < safe - 1e-9), (a, b)
    assert seen[-1][2] - FLOOR_Z - 0.14 == pytest.approx(dz) and dz > -0.07


def test_lowered_close_up_outside_the_zone_goes_straight(monkeypatch):
    seen = []
    r = _hover_runner(monkeypatch, seen)
    cell = SimpleNamespace(state=lambda: {"tcp_pose": [0.24, 0.60, 0.20, 1, 0, 0, 0]})
    assert pb.hover_over(cell, r, None, (0.25, 0.60), "blue", dz=-0.07) == pytest.approx(-0.07)
    assert seen == [[0.25, 0.60, FLOOR_Z + 0.07]]


@pytest.mark.parametrize("argv", [["--cam1-wall", "-0.01"], ["--cam1-wall", "nan"], ["--cam1-wall", "inf"], ["--mode", "pick"], ["--mode", "block"],
                                  ["--mode", "empty"]])
def test_refused_before_connecting(monkeypatch, argv):
    monkeypatch.setattr(pb.sys, "argv", ["pickrim_bench.py", *argv])
    _no_real_cell(monkeypatch, lambda *a, **k: pytest.fail("main connected to a cell"))
    assert pb.main() == 1


def _no_real_cell(monkeypatch, cell_factory):
    """main() never reads .env nor builds a real cell_api.Cell here."""
    monkeypatch.setattr(pb, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "cell_api", SimpleNamespace(Cell=cell_factory))
    for k in ("CELL_HOST", "CELL_TOKEN", "CELL_PORT"):
        monkeypatch.delenv(k, raising=False)


def test_repeat_reports_a_halt_before_cam1(monkeypatch, capsys):
    """--repeat N: a cycle that ends 'cam1' while the cell is halted reports the halt, not 'move them by hand'."""
    class Runner:
        def __init__(self, **kw):
            self.floor = SimpleNamespace(source_bin=SB, z_at=lambda x, y: FLOOR_Z)
            self.check_bin_wall_clearance = lambda *a, **k: (True, "")
            self.finger_pad_margin_m = 0.005

        def safe_release_z_m(self, *a):
            return 0.2

        def _require_live_calibration(self):
            return None

    cell = SimpleNamespace(halted="protective stop", start_watch=lambda: None, stop_once=lambda: "stopped",
                           state=lambda: {"mode": "ready"}, jog_status=lambda: {"on": False})
    _no_real_cell(monkeypatch, lambda *a, **k: object())
    monkeypatch.setenv("CELL_HOST", "stub")
    monkeypatch.setenv("CELL_TOKEN", "stub")
    monkeypatch.setenv("FORGIS_DEFECT_MODEL", "")
    monkeypatch.setattr(pb, "ResilientCell", lambda *a, **k: cell)
    monkeypatch.setattr(pb, "FallbackPolicyRunner", Runner)
    monkeypatch.setattr(pb, "kit_cycle", lambda *a, **k: "cam1")
    for g in ("AUTO", "RIM_WALL", "GRIP", "SQUEEZE_MM", "GRIP_FORCE_N", "KIT_MARGIN", "SQUEEZE_SHORT_MM",
              "GRIP_FORCE_SHORT_N", "USE_FASTSAM", "CAM1_WALL_M", "GRASP_LOWER_M", "OUTER_REACH_M"):
        monkeypatch.setattr(pb, g, getattr(pb, g))
    for k, v in pb.CAM1.items():
        monkeypatch.setitem(pb.CAM1, k, v)
    monkeypatch.setattr(pb.sys, "argv", ["pickrim_bench.py", "--mode", "kit", "--repeat", "2", "--inspector-model", ""])
    assert pb.main() == 1
    out = capsys.readouterr().out
    assert "aborted (protective stop)" in out and "DONE:" not in out
