"""cam1_route against Yubo's present_and_inspect contract (12-13), with a stub cam1_inspect module (no motion):
present_and_inspect(cell, colour, face='open', grip='length', confirmed=True, should_stop=...); Refused is raised
before any motion -> rim flip (None); MotionError / Stopped / anything else -> RunAborted (the run ends, the arm
stays); verdict pass -> KIT, defect -> REJECT, no_view -> None, no_model -> None and no more cam1 trips."""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402


class Refused(Exception):
    pass


class MotionError(Exception):
    pass


class Stopped(Exception):
    pass


def _mod(result=None, exc=None, calls=None):
    def present_and_inspect(cell, colour, **kw):
        calls.append((colour, kw))
        if exc is not None:
            raise exc
        return result
    return SimpleNamespace(present_and_inspect=present_and_inspect, Refused=Refused, MotionError=MotionError,
                           Stopped=Stopped)


@pytest.fixture
def setup(monkeypatch):
    moves, calls = [], []
    runner = SimpleNamespace(_move_pose=lambda name, stop: moves.append(name))
    monkeypatch.setitem(pb.CAM1, "on", True)
    monkeypatch.setitem(pb.CAM1, "state", "unknown")

    def use(**kw):
        monkeypatch.setitem(pb.CAM1, "mod", _mod(calls=calls, **kw))
    return runner, moves, calls, use


@pytest.mark.parametrize("verdict, route", [("pass", "KIT"), ("defect", "REJECT"), ("no_view", None),
                                            ("something_new", None)])
def test_verdicts(setup, verdict, route):
    runner, moves, calls, use = setup
    use(result={"verdict": verdict, "score": 0.4, "tau": 1.0})
    assert pb.cam1_route(None, runner, threading.Event(), "blue") == route
    assert moves == ["source_above"]
    (colour, kw), = calls
    assert colour == "blue" and kw["face"] == "open" and kw["grip"] == "length" and kw["confirmed"] is True
    assert callable(kw["should_stop"])
    assert pb.CAM1["state"] == "ok"


def test_no_model_stops_further_trips(setup):
    runner, moves, calls, use = setup
    use(result={"verdict": "no_model"})
    assert pb.cam1_route(None, runner, threading.Event(), "black") is None
    assert pb.CAM1["state"] == "no_model"
    assert pb.cam1_module() is None  # the next cycle rim-flips without a trip


def test_refused_before_motion_is_a_rim_flip(setup):
    runner, moves, calls, use = setup
    use(exc=Refused("black: exposure out of range"))
    assert pb.cam1_route(None, runner, threading.Event(), "black") is None


@pytest.mark.parametrize("exc", [MotionError("move_j failed"), Stopped("stop pressed"), RuntimeError("odd"),
                                 ValueError("bad pose")])
def test_anything_after_it_may_have_moved_ends_the_run(setup, exc):
    runner, moves, calls, use = setup
    use(exc=exc)
    with pytest.raises(pb.RunAborted):
        pb.cam1_route(None, runner, threading.Event(), "blue")


def test_an_object_result_works_too(setup):
    runner, moves, calls, use = setup
    use(result=SimpleNamespace(verdict="defect", score=2.1, tau=1.0, reason="clamp missing"))
    assert pb.cam1_route(None, runner, threading.Event(), "blue") == "REJECT"


def test_without_cam1_nothing_moves(monkeypatch):
    monkeypatch.setitem(pb.CAM1, "on", False)
    moves = []
    runner = SimpleNamespace(_move_pose=lambda name, stop: moves.append(name))
    assert pb.cam1_route(None, runner, threading.Event(), "blue") is None
    assert moves == []
