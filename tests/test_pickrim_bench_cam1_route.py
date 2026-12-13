"""cam1_route against Yubo's present_and_inspect contract (12-13), with a stub cam1_inspect module (no motion):
present_and_inspect(cell, colour, face='open', grip='length', confirmed=True, should_stop=...); Refused is raised
before any motion -> rim flip (None); MotionError / Stopped / anything else -> RunAborted (the run ends, the arm
stays); verdict pass -> KIT, defect -> None (rim flip: cam1 never rejects alone), no_view -> None, no_model -> None and no more cam1 trips."""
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


class Refused(Exception):  # cam1_present_test.Refused: raised before anything is sent
    pass


class MotionError(Exception):  # cam1_present_test.MotionError: after the arm moved
    pass


class Stopped(BaseException):  # cam1_inspect.Stopped is a BaseException
    pass


def _mod(result=None, exc=None, calls=None, keys=("blue_open_length",)):
    def present_and_inspect(cell, colour, **kw):
        calls.append((colour, kw))
        if exc is not None:
            raise exc
        return result
    model = SimpleNamespace(has=lambda k: k in keys)
    return SimpleNamespace(present_and_inspect=present_and_inspect, Stopped=Stopped,
                           cpt=lambda: SimpleNamespace(Refused=Refused, MotionError=MotionError),
                           model_key=lambda c, f, g: f"{c}_{f}_{g}", load_model=lambda: model)


@pytest.fixture
def setup(monkeypatch):
    moves, calls = [], []
    runner = SimpleNamespace(_move_pose=lambda name, stop: moves.append(name))
    monkeypatch.setitem(pb.CAM1, "on", True)
    monkeypatch.setitem(pb.CAM1, "state", "unknown")

    def use(**kw):
        monkeypatch.setitem(pb.CAM1, "mod", _mod(calls=calls, **kw))
    return runner, moves, calls, use


@pytest.mark.parametrize("verdict, route", [("pass", "KIT"), ("defect", None), ("no_view", None),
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


def test_a_colour_without_a_model_rim_flips_without_the_trip(setup):
    runner, moves, calls, use = setup
    use(result={"verdict": "pass"})
    assert pb.cam1_route(None, runner, threading.Event(), "black") is None
    assert moves == [] and calls == []  # nothing moved, nothing presented
    assert pb.cam1_route(None, runner, threading.Event(), "blue") == "KIT"  # blue still goes to cam1


def test_no_model_verdict_rim_flips_and_keeps_cam1_for_other_colours(setup):
    runner, moves, calls, use = setup
    use(result={"verdict": "no_model"})
    assert pb.cam1_route(None, runner, threading.Event(), "blue") is None
    assert pb.cam1_module() is not None


def test_refused_before_motion_is_a_rim_flip(setup):
    runner, moves, calls, use = setup
    use(exc=Refused("black: exposure out of range"))
    assert pb.cam1_route(None, runner, threading.Event(), "black") is None


@pytest.mark.parametrize("exc", [MotionError("move_j failed"), Stopped("stop pressed"), RuntimeError("odd"),
                                 ValueError("bad pose"), Exception("a cell error")])
def test_anything_after_it_may_have_moved_ends_the_run(setup, exc):
    runner, moves, calls, use = setup
    use(exc=exc)
    with pytest.raises(pb.RunAborted):
        pb.cam1_route(None, runner, threading.Event(), "blue")


def test_an_object_result_works_too(setup):
    runner, moves, calls, use = setup
    use(result=SimpleNamespace(verdict="pass", score=0.7, tau=1.0, reason=None))
    assert pb.cam1_route(None, runner, threading.Event(), "blue") == "KIT"
    use(result=SimpleNamespace(verdict="defect", score=2.1, tau=1.0, reason="clamp missing"))
    assert pb.cam1_route(None, runner, threading.Event(), "blue") is None  # cam1 never rejects alone: rim flip


def test_without_cam1_nothing_moves(monkeypatch):
    monkeypatch.setitem(pb.CAM1, "on", False)
    moves = []
    runner = SimpleNamespace(_move_pose=lambda name, stop: moves.append(name))
    assert pb.cam1_route(None, runner, threading.Event(), "blue") is None
    assert moves == []


def test_a_bench_abort_passes_through(setup):
    runner, moves, calls, use = setup
    use(exc=pb.RunAborted("monitor STOP"))
    with pytest.raises(pb.RunAborted):
        pb.cam1_route(None, runner, threading.Event(), "blue")


def test_the_real_module_loads_with_its_blue_model(monkeypatch):
    """Yubo's forgis/cam1_inspect.py from this checkout: loads (with its motion script), blue has a model, black and
    beige don't (12-13)."""
    monkeypatch.setitem(pb.CAM1, "on", True)
    monkeypatch.setitem(pb.CAM1, "state", "unknown")
    monkeypatch.setitem(pb.CAM1, "mod", None)
    m = pb.cam1_module()
    assert m is not None and Path(m.__file__).resolve() == ROOT / "forgis" / "cam1_inspect.py"
    assert issubclass(m.cpt().Refused, Exception) and issubclass(m.Stopped, BaseException)
    model = m.load_model()
    assert model.has(m.model_key("blue", "open", "length"))
    assert not model.has(m.model_key("black", "open", "length"))
