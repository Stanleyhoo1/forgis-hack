"""scripts/measure_stop.py (the --fast stopping-distance measurement): stubs only, no cell.

Needs an fk.py with keep_out_clearance (main's, #56): FK_MAIN=<main checkout>/forgis/fk.py; skipped otherwise.
"""
import importlib.util
import json
import math
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "measure_stop.py"


def _fk_main():
    p = os.environ.get("FK_MAIN")
    if not p or not Path(p).exists():
        return None
    spec = importlib.util.spec_from_file_location("fk_keepout_test", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m if hasattr(m, "keep_out_clearance") else None


FKM = _fk_main()
pytestmark = pytest.mark.skipif(FKM is None, reason="FK_MAIN (main's forgis/fk.py with keep_out_clearance) not set")


def _quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]


class FakeCell:
    def __init__(self, q):
        self.q = np.asarray(q, float)
        T = FKM.fk(self.q)
        self.p, self.qt = T[:3, 3].copy(), _quat(T[:3, :3])
        self.moves = []

    def state(self):
        return {"tcp_pose": [*self.p.tolist(), *self.qt], "position": self.q.tolist(), "mode": "ready"}

    def jog_status(self):
        return {"on": False}

    def gripper_state(self):
        return {"width": 0.05}

    def move_l(self, *a, **k):
        self.moves.append(("move_l", a, k))

    def move_j(self, *a, **k):
        self.moves.append(("move_j", a, k))

    def stop(self):
        self.moves.append(("stop",))


def _run(monkeypatch, args, q):
    import cell_api
    import forgis.cell as fc

    def _no_hand_built_cell(*a, **k):  # Yubo 10:44: a hand-built Cell with the wrong argument order leaks the token
        raise AssertionError("measure_stop must connect via forgis.cell.connect, not cell_api.Cell(...)")

    monkeypatch.setattr(cell_api, "Cell", _no_hand_built_cell)
    cell = FakeCell(q)
    monkeypatch.setattr(fc, "connect", lambda timeout_s=60.0: cell)
    monkeypatch.setattr("builtins.input", lambda *a: "no")
    monkeypatch.setattr(sys, "argv", ["measure_stop.py", *args])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    return e.value.code, cell


def _home():
    poses = json.loads((ROOT / "config" / "poses.json").read_text())
    return np.radians(poses["home"]["joints_deg"])


def test_dry_run_from_home_plans_without_motion(monkeypatch, capsys):
    code, cell = _run(monkeypatch, ["--dry-run", "--dir", "y"], _home())
    out = capsys.readouterr().out
    assert code == 0 and "-> OK" in out
    assert cell.moves == []


def test_toward_cam1_is_refused(monkeypatch, capsys):
    code, cell = _run(monkeypatch, ["--dry-run", "--dir=-y"], _home())
    assert code == 1 and "REFUSED" in capsys.readouterr().out
    assert cell.moves == []


def test_refuses_away_from_home(monkeypatch, capsys):
    q = _home().copy()
    q[0] += math.radians(8)
    code, cell = _run(monkeypatch, ["--dry-run", "--dir", "y"], q)
    assert code and "start at home" in str(code)
    assert cell.moves == []


def test_no_motion_without_go(monkeypatch, capsys):
    code, cell = _run(monkeypatch, ["--dir", "y"], _home())  # not a dry run, but input() answers 'no'
    assert code == 0 and "not GO" in capsys.readouterr().out
    assert cell.moves == []


def test_caps(monkeypatch):
    code, _ = _run(monkeypatch, ["--dry-run", "--len", "0.4"], _home())
    assert "refusing" in str(code)
