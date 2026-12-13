"""pickrim_bench's kit loop: a Stop, an E-stop, a protective stop or a lost cell ends the run with no further motion;
a genuine pick miss still retries. Stub cells only."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402
from cell_api import CellError  # noqa: E402
from cell_api.client import NoAnswer  # noqa: E402

POSE = [0.24, 0.59, 0.30, 1.0, 0.0, 0.0, 0.0]


@pytest.fixture(autouse=True)
def _own_stop_latch(tmp_path, monkeypatch):
    monkeypatch.setattr(pb, "STOP_LATCH", tmp_path / "stop_latch")


class StubCell:
    def __init__(self):
        self.mode = "ready"
        self.motions: list[str] = []
        self.fail: list[BaseException] = []

    def state(self):
        return {"mode": self.mode, "moving": False, "position": [0.0] * 6, "tcp_pose": POSE}

    def _motion(self, name):
        self.motions.append(name)
        if self.fail:
            raise self.fail.pop(0)
        return "ok"

    def move_l(self, pose, speed=0.0, acceleration=0.0):
        return self._motion("move_l")

    def move_j(self, joints, speed=0.0, acceleration=0.0):
        return self._motion("move_j")

    def gripper_open(self):
        return self._motion("gripper_open")

    def gripper_move(self, width, force=None):
        return self._motion("gripper_move")

    def servo_start(self):
        return self._motion("servo_start")

    def stop(self):
        return "stopped"


def _all_motion_refused(rc, stub):
    n = len(stub.motions)
    for call in (lambda: rc.move_l(POSE), lambda: rc.move_j([0.0] * 6), rc.gripper_open,
                 lambda: rc.gripper_move(0.05, 40.0), rc.servo_start):
        with pytest.raises(pb.RunAborted):
            call()
    assert len(stub.motions) == n


def test_a_cell_monitor_stop_mid_move_halts_with_no_further_motion():
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    stub.fail.append(CellError("stopped: stop requested"))  # the arm is 'ready' again right after a Stop
    with pytest.raises(pb.RunAborted):
        rc.move_l(POSE)
    assert rc.halted
    _all_motion_refused(rc, stub)


def test_an_estop_then_reset_never_moves_again():
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    stub.fail.append(CellError("move failed"))
    stub.mode = "emergency_stop"
    with pytest.raises(pb.RunAborted):
        rc.move_l(POSE)
    stub.mode = "ready"  # the operator resets the robot
    _all_motion_refused(rc, stub)


def test_an_estop_while_idle_is_seen_even_if_reset_before_the_next_move():
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    rc.start_watch(every_s=0.01)
    stub.mode = "protective_stop"
    t0 = time.monotonic()
    while not rc.halted and time.monotonic() - t0 < 2.0:
        time.sleep(0.01)
    stub.mode = "ready"
    _all_motion_refused(rc, stub)


def test_a_pose_refusal_is_still_the_callers_to_handle():
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    stub.fail.append(CellError("refused: target pose not within the safety limits"))
    with pytest.raises(CellError):
        rc.move_l(POSE)
    assert rc.halted is None
    assert rc.move_l(POSE) == "ok"


def test_no_answer_past_the_budget_halts_the_run():
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    stub.fail.append(NoAnswer("no answer from the cell in 60 s: stop sent (ok)"))
    with pytest.raises(pb.RunAborted):
        rc.gripper_move(0.05, 40.0)
    _all_motion_refused(rc, stub)


@pytest.fixture
def kit(monkeypatch):
    """kit_cycle with the survey, inspection and boxes stubbed: every motion goes through ResilientCell(stub)."""
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    seen = {"refs": 0, "grasps": 0, "placed": 0}
    part = {"c": np.array([0.24, 0.59])}

    def empty_reference(cell, runner, stop):
        seen["refs"] += 1
        cell.move_l(POSE)
        cell.gripper_open()
        return b"ref"

    monkeypatch.setattr(pb, "empty_reference", empty_reference)
    monkeypatch.setattr(pb, "find_pickable", lambda cell, runner, stop, colour, ref, nudges: ([{"c": part["c"]}], ref))
    monkeypatch.setattr(pb, "choose_and_inspect", lambda cell, runner, stop, ranked: ("KIT", dict(part), "blue"))

    def place_in_box(cell, runner, stop, route, colour, ref, empty_ref):
        seen["placed"] += 1
        cell.move_l(POSE)
        return True

    monkeypatch.setattr(pb, "place_in_box", place_in_box)
    args = SimpleNamespace(colour="blue", grip="auto", nudges=0)
    return stub, rc, seen, args


def test_stop_during_the_grasp_descent_ends_the_run(kit, monkeypatch):
    stub, rc, seen, args = kit

    def grasp_and_lift(cell, runner, stop, colour, part=None):
        seen["grasps"] += 1
        stub.fail.append(CellError("stopped: stop requested"))  # cell monitor Stop during G2's descent
        cell.move_l(POSE)

    monkeypatch.setattr(pb, "grasp_and_lift", grasp_and_lift)
    with pytest.raises(pb.RunAborted):
        pb.kit_cycle(rc, None, threading.Event(), args, 1)
    assert seen == {"refs": 1, "grasps": 1, "placed": 0}
    assert stub.motions == ["move_l", "gripper_open", "move_l"]


def test_a_stop_the_runner_wrapped_in_a_runtime_error_still_ends_the_run(kit, monkeypatch):
    stub, rc, seen, args = kit

    def grasp_and_lift(cell, runner, stop, colour, part=None):
        seen["grasps"] += 1
        try:
            raise CellError("protective stop")
        except CellError as e:
            raise RuntimeError(f"guarded descent failed: {e}") from e

    monkeypatch.setattr(pb, "grasp_and_lift", grasp_and_lift)
    with pytest.raises(pb.RunAborted):
        pb.kit_cycle(rc, None, threading.Event(), args, 1)
    assert seen["grasps"] == 1 and seen["refs"] == 1 and rc.halted
    assert stub.motions == ["move_l", "gripper_open"]


def test_a_real_pick_miss_still_retries(kit, monkeypatch):
    stub, rc, seen, args = kit

    def grasp_and_lift(cell, runner, stop, colour, part=None):
        seen["grasps"] += 1
        if seen["grasps"] == 1:
            raise RuntimeError("the gripper closed all the way: missed the block; opened and lifted clear")
        return [0.0] * 6, 0.01, ("ref",)

    monkeypatch.setattr(pb, "grasp_and_lift", grasp_and_lift)
    assert pb.kit_cycle(rc, None, threading.Event(), args, 1) is True
    assert seen == {"refs": 2, "grasps": 2, "placed": 1} and rc.halted is None


def test_a_miss_with_the_arm_not_ready_is_not_retried(kit, monkeypatch):
    stub, rc, seen, args = kit

    def grasp_and_lift(cell, runner, stop, colour, part=None):
        seen["grasps"] += 1
        stub.mode = "protective_stop"
        raise RuntimeError("the block isn't in the gripper after the lift")

    monkeypatch.setattr(pb, "grasp_and_lift", grasp_and_lift)
    with pytest.raises(pb.RunAborted):
        pb.kit_cycle(rc, None, threading.Event(), args, 1)
    assert seen["grasps"] == 1 and seen["refs"] == 1


def test_repeat_0_never_starts_another_cycle_after_a_halt(monkeypatch):
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    cycles = []

    def aborted(cell, runner, stop, args, n):
        cycles.append(n)
        raise pb.RunAborted("stopped")

    monkeypatch.setattr(pb, "kit_cycle", aborted)
    with pytest.raises(pb.RunAborted):
        pb.kit_until_empty(rc, None, threading.Event(), SimpleNamespace())
    assert cycles == [1]

    cycles.clear()

    def swallowed(cell, runner, stop, args, n):  # a halt some inner handler reported as a plain failed cycle
        cycles.append(n)
        rc.halt("arm mode 'protective_stop'")
        return False

    monkeypatch.setattr(pb, "kit_cycle", swallowed)
    assert pb.kit_until_empty(rc, None, threading.Event(), SimpleNamespace()) == 1
    assert cycles == [1]


def test_repeat_0_keeps_going_after_plain_failures(monkeypatch):
    rc = pb.ResilientCell(StubCell(), budget_s=0.0)
    results = iter([False, True, "empty"])
    monkeypatch.setattr(pb, "kit_cycle", lambda *a: next(results))
    assert pb.kit_until_empty(rc, None, threading.Event(), SimpleNamespace()) == 0


class _Runner:
    _kit_drop_count = 0
    _reject_drop_count = 0

    def __init__(self, cell):
        self.cell = cell

    def _move_pose(self, name, stop_event=None):
        return self.cell.move_l(POSE)

    def _kit_release_xy_offset_m(self):
        return 0.0, 0.0

    def safe_release_z_m(self, x, y, dec):
        return 0.30


@pytest.mark.parametrize("held,released", [(False, True), (True, False)])
def test_a_lost_block_or_still_stuck_after_a_release_ends_the_run(monkeypatch, held, released):
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    monkeypatch.setattr(pb, "held_now", lambda *a, **k: held)
    monkeypatch.setattr(pb, "release_check", lambda *a, **k: released)
    monkeypatch.setattr(pb, "open_to_release", lambda runner, stop: runner.cell.gripper_open())
    monkeypatch.setattr(pb, "move_l", lambda runner, xyz, q, stop, **kw: runner.cell.move_l([*xyz, *q]))
    with pytest.raises(pb.RunAborted):
        pb.place_in_box(rc, _Runner(rc), threading.Event(), "KIT", "blue", None, b"ref")
    assert rc.halted
    _all_motion_refused(rc, stub)


@pytest.mark.parametrize("via", ["watch", "mode"])
def test_a_gripper_command_is_not_resent_after_a_halt_during_reconnect(via):
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=60.0)
    stub.fail.append(NoAnswer("no answer from the cell in 60 s: gripper_stop sent (ok)"))
    state = stub.state

    def back():  # the cell answers again: a stop was latched (or is showing) meanwhile, then reset
        if via == "watch":
            rc.halt("arm mode 'protective_stop'")
            return state()
        return dict(state(), mode="protective_stop")

    stub.state = back
    with pytest.raises(pb.RunAborted):
        rc.gripper_move(0.05, 40.0)
    stub.state = state
    assert stub.motions == ["gripper_move"]
    _all_motion_refused(rc, stub)


def test_a_monitor_stop_during_a_gripper_motion_halts():
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    stub.fail.append(CellError("gripper_move: failed, the gripper at 61.2 mm"))  # no stop word, arm 'ready'
    with pytest.raises(pb.RunAborted):
        rc.gripper_move(0.05, 40.0)
    _all_motion_refused(rc, stub)


@pytest.mark.parametrize("mode", ["freedrive", "paused", "disabled", "error", "unknown"])
def test_the_watch_halts_on_any_mode_but_ready(mode):
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    rc.start_watch(every_s=0.01)
    stub.mode = mode
    t0 = time.monotonic()
    while not rc.halted and time.monotonic() - t0 < 2.0:
        time.sleep(0.01)
    stub.mode = "ready"
    _all_motion_refused(rc, stub)


def test_an_idle_monitor_stop_is_seen_through_its_latch(tmp_path, monkeypatch):
    from forgis.monitor import controls
    monkeypatch.setattr(controls, "STOP_LATCH", pb.STOP_LATCH)
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    assert rc.move_l(POSE) == "ok"
    controls.stop(stub)  # the monitor's STOP with nothing moving: the arm stays 'ready'
    _all_motion_refused(rc, stub)
    assert stub.motions == ["move_l"]


def test_a_stop_latch_older_than_the_run_is_ignored():
    pb.STOP_LATCH.write_text("old")
    time.sleep(0.01)
    stub = StubCell()
    rc = pb.ResilientCell(stub, budget_s=0.0)
    assert rc.move_l(POSE) == "ok" and rc.halted is None


def test_the_exit_stop_is_sent_once_without_waiting_for_the_cell():
    class Lost(StubCell):
        def stop(self):
            raise NoAnswer("no answer from the cell in 30 s")

    rc = pb.ResilientCell(Lost(), budget_s=180.0)
    t0 = time.monotonic()
    assert rc.stop_once().startswith("not answered")
    assert time.monotonic() - t0 < 1.0


def test_the_fake_monitors_stop_leaves_the_latch_alone(monkeypatch):
    from forgis.monitor import controls
    from forgis.monitor.fake_cell import FakeCell
    monkeypatch.setattr(controls, "STOP_LATCH", pb.STOP_LATCH)
    controls.stop(FakeCell())
    assert not pb.STOP_LATCH.exists()
