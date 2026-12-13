"""Learned stage 1 handover (LiveCellPolicyRunner stage1_handover) and homing before each learned stage 1."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgis.inspector import InspectionVerdict, MockInspector  # noqa: E402
from forgis.orchestrator import (  # noqa: E402
    DryRunPolicyRunner,
    KittingOrchestrator,
    LiveCellPolicyRunner,
    StageResult,
    hover_target_centred,
)

PROMPT = "approach and inspect the blue terminal block"


def frame(cx=320, cy=240, bgr=(200, 90, 20)):
    img = np.full((480, 640, 3), 170, np.uint8)
    cv2.rectangle(img, (cx - 40, cy - 25), (cx + 40, cy + 25), bgr, -1)
    return img


def test_hover_target_centred():
    assert hover_target_centred(frame(), PROMPT)[0]
    assert not hover_target_centred(frame(), "approach and inspect the black terminal block")[0]
    assert not hover_target_centred(frame(cx=560), PROMPT)[0]
    assert hover_target_centred(frame(), "approach and inspect the terminal block")[0]



def test_hover_target_centred_finds_a_small_block_like_the_inspector():
    # 26x24 px is 0.2 % of 640x480 (under find_block's 0.3 %) but 0.48 % of the inspector's CROP_FRAC centre crop
    img = np.full((480, 640, 3), 170, np.uint8)
    cv2.rectangle(img, (307, 228), (332, 251), (200, 90, 20), -1)
    assert hover_target_centred(img, "approach and inspect the Blue terminal block")[0]


class _Cell:
    """Moves 0.1 rad on joint 0 over its first states, then holds still at TCP z `z`."""

    def __init__(self, z, quat=(1, 0, 0, 0)):
        self.z, self.quat, self.n = z, list(quat), 0

    def capabilities(self):
        return {"joint_min": [-3.14] * 6, "joint_max": [3.14] * 6}

    def state(self):
        self.n += 1
        q = [min(0.1, 0.02 * self.n), 0, 0, 0, 0, 0]
        return {"position": q, "tcp_pose": [0.3, 0.5, self.z, *self.quat], "mode": "ready", "stamp": 1.0}

    def gripper_state(self):
        return {"width": 0.138}

    def image(self, _cam):
        return cv2.imencode(".jpg", frame())[1].tobytes()

    def servo_start(self):
        return "ok"

    def servo(self, _t, _p):
        return "ok"

    def servo_stop(self):
        return "ok"

    def stop(self):
        return "ok"


def run(z, handover, check=None, quat=(1, 0, 0, 0), **kw):
    runner = LiveCellPolicyRunner(
        cell=_Cell(z, quat), policy_fn=lambda obs, task: (np.tile(obs["position"], (16, 1)), None),
        fk_checker=lambda *a, **k: (True, ""), camera_views={}, every_s=0.0, still_hold_s=0.02,
        stage1_timeout_s=kw.pop("stage1_timeout_s", 0.6), stage1_handover=handover, hover_check=check, **kw)
    return runner.run_stage1(PROMPT, threading.Event())


@pytest.mark.parametrize("z,handover,check,ok", [
    (0.30, "pause", None, True),                         # pause: the first still pause ends stage 1
    (0.30, "hover", lambda f, p: (True, "c"), False),    # still, but above the hover band: runs to the timeout
    (0.12, "hover", lambda f, p: (False, "no"), False),  # at hover height, block not centred: timeout
    (0.12, "hover", lambda f, p: (True, "c"), True),
    (0.12, "hover", None, True),                         # the default check on cam2's centred blue block
])
def test_stage1_handover(z, handover, check, ok):
    res = run(z, handover, check)
    assert res.ok == ok, res.reason
    assert ok or res.error_kind == "timeout"


def _tilted(deg):
    """Tool straight down (180 deg about x), then tilted `deg` back about x."""
    half = np.radians(180 - deg) / 2
    return (float(np.sin(half)), 0.0, 0.0, float(np.cos(half)))


@pytest.mark.parametrize("quat,ok", [
    (_tilted(5), True),
    (_tilted(15), False),   # past fallback_pick's 10 deg wall-tilt limit: the grasp would refuse, so no handover
    ((), False),            # no orientation in the TCP pose
])
def test_hover_handover_needs_the_tool_near_vertical(quat, ok):
    res = run(0.12, "hover", lambda f, p: (True, "c"), quat=quat)
    assert res.ok == ok, res.reason
    assert ok or res.error_kind == "timeout"


@pytest.mark.parametrize("z,misses,calls,why", [
    (0.12, 2, 2, "at hover height 2x"),   # settled over the wrong / no block: scripted takes over early
    (0.12, 0, None, "stage 1 timeout reached"),    # 0: wait for the timeout
    (0.30, 2, 0, "stage 1 timeout reached"),       # pauses above the band don't count
])
def test_settled_hover_misses_hand_to_scripted(z, misses, calls, why):
    n = {"k": 0}

    def wrong_block(_f, _p):
        n["k"] += 1
        return False, "beige block centred in cam2, want blue"

    res = run(z, "hover", wrong_block, hover_max_misses=misses, stage1_timeout_s=2.5)  # a 1.07 s chunk runs out
    assert not res.ok and res.error_kind == "timeout" and why in res.reason, res.reason
    assert calls is None or n["k"] == calls


def test_rejects_unknown_handover():
    with pytest.raises(ValueError):
        LiveCellPolicyRunner(cell=_Cell(0.1), stage1_handover="hold", camera_views={})


def test_homes_before_every_learned_stage1():
    class Homing(DryRunPolicyRunner):
        homes = 0

        def go_home(self, *a, **k):
            Homing.homes += 1
            return super().go_home()

    script = [InspectionVerdict(c, True, 0.96, face="open") for c in ("blue", "blue", "black", "black", "beige")]
    for mode, homes in (("learned", 5), ("scripted", 0)):
        Homing.homes = 0
        orch = KittingOrchestrator(runner=DryRunPolicyRunner(step_delay_s=0.0), fallback_runner=Homing(step_delay_s=0.0),
                                   inspector=MockInspector(script=list(script), delay_s=0.0), stage1_mode=mode,
                                   stage2_mode="scripted", instruction="2 blue, 2 black, 1 beige")
        assert orch.start()
        orch.wait(timeout=5.0)
        assert orch.snapshot()["kit"]["placed"] == {"blue": 2, "black": 2, "beige": 1}
        assert Homing.homes == homes


def _orch(fallback, runner=None):
    script = [InspectionVerdict("blue", True, 0.96, face="open")] * 5
    return KittingOrchestrator(runner=runner or DryRunPolicyRunner(step_delay_s=0.0), fallback_runner=fallback,
                               inspector=MockInspector(script=script, delay_s=0.0), stage1_mode="learned",
                               stage2_mode="scripted", instruction="2 blue, 2 black, 1 beige")


@pytest.mark.parametrize("refused,estop", [(True, False), (False, True)])
def test_homing_stops_servo_first_and_only_a_non_refusal_error_estops(refused, estop):
    from forgis.cell import MoveRefused

    calls = []

    class Runner(DryRunPolicyRunner):
        def _safe_servo_stop(self):
            calls.append("servo_stop")

        def soft_stop(self):
            calls.append("soft_stop")

    class Refusing(DryRunPolicyRunner):
        def go_home(self, *a, **k):
            calls.append("go_home")
            raise MoveRefused("the arm is 'servo', not 'ready'") if refused else RuntimeError("reply lost")

    orch = _orch(Refusing(step_delay_s=0.0), Runner(step_delay_s=0.0))
    assert orch.start()
    orch.wait(timeout=5.0)
    snap = orch.snapshot()
    assert calls == ["servo_stop", "go_home", *(["soft_stop"] if refused else [])]
    assert snap["stage"] == "error" and "Homing before learned stage 1 failed" in snap["status_message"]
    assert orch._estop_latched.is_set() == estop


def test_soft_stop_during_homing_stops_without_estop():
    from forgis.cell import StopRequested

    class Stopping(DryRunPolicyRunner):
        def go_home(self, *a, **k):
            orch._stop_event.set()
            raise StopRequested("stop requested before the joint move")

    orch = _orch(Stopping(step_delay_s=0.0))
    assert orch.start()
    orch.wait(timeout=5.0)
    assert orch.snapshot()["stage"] == "stopped"
    assert not orch._estop_latched.is_set()


def test_no_homing_without_a_policy():
    class Homing(DryRunPolicyRunner):
        homes = 0

        def go_home(self, *a, **k):
            Homing.homes += 1
            return super().go_home()

    orch = _orch(Homing(step_delay_s=0.0), LiveCellPolicyRunner(cell=None, policy_fn=None, camera_views={}))
    assert orch.start()
    orch.wait(timeout=5.0)
    assert Homing.homes == 0


def test_stop_and_go_pause_needs_the_whole_chunk_still():
    import threading

    from tests.test_stop_and_go import PROMPT, TimedServoCell, runner

    cell = TimedServoCell(cam_delay_s=0.01)
    n = {"k": 0}

    def approach_then_drift(obs, _p):
        n["k"] += 1
        q = np.asarray(obs["position"], dtype=np.float64)
        out = np.repeat(q[None, :], 16, axis=0)
        if n["k"] <= 8:
            out[:, 0] += np.arange(1, 17) * 0.0004
        else:  # first target on the arm, the rest moving away: not a pause
            out[1:, 0] += np.arange(1, 16) * 0.002
        return out, 0.0

    r = runner(cell, approach_then_drift, stage1_timeout_s=12.0, stop_and_go=True, stop_and_go_settle_s=0.0,
               still_hold_s=0.05)
    res = r.run_stage1(PROMPT, threading.Event())
    assert not res.ok and "pause" not in res.reason


def test_stop_and_go_pause_ignores_targets_it_never_sends():
    import threading

    from tests.test_stop_and_go import PROMPT, TimedServoCell, runner

    cell = TimedServoCell(cam_delay_s=0.01)
    n = {"k": 0}

    def approach_then_hover(obs, _p):
        n["k"] += 1
        q = np.asarray(obs["position"], dtype=np.float64)
        out = np.repeat(q[None, :], 16, axis=0)
        if n["k"] <= 32:  # 32 chunks x 4 sent steps x 0.0004 rad
            out[:, 0] += np.arange(1, 17) * 0.0004
        else:  # still for the 4 steps sent; only the unsent tail moves
            out[4:, 0] += np.arange(1, 13) * 0.002
        return out, 0.0

    r = runner(cell, approach_then_hover, stage1_timeout_s=30.0, stop_and_go=True, stop_and_go_steps=4,
               stop_and_go_settle_s=0.0, still_hold_s=0.05)
    res = r.run_stage1(PROMPT, threading.Event())
    assert res.ok, res.reason


def test_stop_and_go_hover_handover_judges_the_settled_pose():
    import threading

    from tests.test_stop_and_go import PROMPT, TimedServoCell, runner

    cell = TimedServoCell(cam_delay_s=0.01)
    n = {"obs": 0, "policy": 0, "at_check": None}

    def approach_then_hover(obs, _p):
        n["policy"] += 1
        q = np.asarray(obs["position"], dtype=np.float64)
        out = np.repeat(q[None, :], 16, axis=0)
        if n["policy"] <= 8:
            out[:, 0] += np.arange(1, 17) * 0.0004
        return out, 0.0

    def check(_frame, _prompt):
        n["at_check"] = (n["obs"], n["policy"])
        return True, "centred"

    r = runner(cell, approach_then_hover, stage1_timeout_s=30.0, stop_and_go=True, stop_and_go_settle_s=0.0,
               still_hold_s=0.05, stage1_handover="hover", hover_check=check, hover_tcp_z_m=(0.0, 1.0))
    observe = r._observe_for_policy

    def counted():
        n["obs"] += 1
        return observe()

    r._observe_for_policy = counted
    res = r.run_stage1(PROMPT, threading.Event())
    assert res.ok, res.reason
    obs_n, policy_n = n["at_check"]
    assert obs_n == policy_n + 1  # a fresh observation after the last chunk, not the one the chunk was planned from


@pytest.mark.parametrize("floor,ok,sent", [
    (0.085, False, 0),  # the chunk's FK puts the TCP at 0.058 m: not sent, scripted takes over
    (0.05, True, None),
    (0.0, True, None),  # off
])
def test_stage1_never_sends_a_chunk_under_its_tcp_floor(floor, ok, sent):
    n = {"servo": 0}

    class Counting(_Cell):
        def servo(self, _t, _p):
            n["servo"] += 1
            return "ok"

    runner = LiveCellPolicyRunner(
        cell=Counting(0.30), policy_fn=lambda obs, task: (np.tile(obs["position"], (16, 1)), None),
        fk_checker=lambda *a, **k: (True, ""), camera_views={}, every_s=0.0, still_hold_s=0.02,
        stage1_timeout_s=0.6, stage1_min_tcp_z_m=floor)
    res = runner.run_stage1(PROMPT, threading.Event())
    assert res.ok == ok, res.reason
    assert ok or (res.error_kind == "timeout" and "floor" in res.reason)
    assert sent is None or n["servo"] == sent


def _quat_xyzw(R):
    w = np.sqrt(max(1e-12, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-3:
        return [(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]
    x = np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    return [x, (R[0, 1] + R[1, 0]) / (4 * x), (R[0, 2] + R[2, 0]) / (4 * x), (R[2, 1] - R[1, 2]) / (4 * x)]


def _descend(q, dz):
    """Joints moving the TCP dz straight down, orientation kept (damped least squares on the numerical Jacobian)."""
    from forgis.fk import fk

    T0, J = fk(q), np.zeros((6, 6))
    for j in range(6):
        dq = np.zeros(6)
        dq[j] = 1e-6
        T = fk(q + dq)
        dR = T[:3, :3] @ T0[:3, :3].T
        J[:, j] = np.r_[T[:3, 3] - T0[:3, 3], (dR[2, 1] - dR[1, 2]) / 2, (dR[0, 2] - dR[2, 0]) / 2,
                        (dR[1, 0] - dR[0, 1]) / 2] / 1e-6
    return q + J.T @ np.linalg.solve(J @ J.T + 1e-9 * np.eye(6), np.r_[0, 0, dz, 0, 0, 0])


class _DescendingCell(_Cell):
    """Runs each servo batch at once to its last target; the TCP pose is forgis.fk's."""

    def __init__(self, q):
        super().__init__(0.0)
        self.q, self.estops, self.lowest = np.asarray(q, float), 0, 9.0

    def state(self):
        from forgis.fk import fk

        T = fk(self.q)
        self.lowest = min(self.lowest, float(T[2, 3]))
        return {"position": self.q.tolist(), "tcp_pose": [*T[:3, 3], *_quat_xyzw(T[:3, :3])], "mode": "ready",
                "stamp": 1.0, "moving": False}

    def servo(self, _t, p):
        self.q = np.asarray(p[-1], float)
        return "ok"

    def stop(self):
        self.estops += 1
        return "ok"


@pytest.mark.parametrize("stop_and_go", [True, False])
@pytest.mark.parametrize("misses,why", [(2, "at hover height 2x"), (0, "floor")])
def test_a_policy_that_keeps_descending_hands_to_scripted(stop_and_go, misses, why):
    """15 mm down per chunk, never pausing (sim run v5's failure): scripted takes over at rest, no fence, no E-STOP."""
    q = np.radians([-134.89, -110.01, 105.48, -85.73, -89.86, -44.93])  # config/poses.json home, TCP z 0.445
    for _ in range(15):
        q = _descend(q, -0.015)  # start at TCP z 0.22
    cell = _DescendingCell(q)
    checks = []

    def wrong_block(_f, _p):
        checks.append(cell.state()["tcp_pose"][2])
        return False, "no blue block centred in cam2"

    def descends(obs, _p):
        end = _descend(np.asarray(obs["position"], float), -0.015)
        return obs["position"] + np.linspace(1 / 16, 1, 16)[:, None] * (end - obs["position"]), None

    runner = LiveCellPolicyRunner(
        cell=cell, policy_fn=descends, fk_checker=lambda *a, **k: (True, ""), camera_views={}, every_s=0.0,
        step_s=0.02, stage1_timeout_s=30.0, stage1_handover="hover", hover_check=wrong_block,
        hover_max_misses=misses, stage1_min_tcp_z_m=0.085, stop_and_go=stop_and_go, stop_and_go_settle_s=0.0)
    res = runner.run_stage1(PROMPT, threading.Event())
    assert not res.ok and res.error_kind == "timeout" and why in res.reason, res.reason
    assert cell.estops == 0 and cell.lowest >= 0.085
    assert all(0.08 <= z <= 0.16 for z in checks) and len(checks) == (misses or len(checks))


def test_stage1_floor_hands_over_before_the_fk_fence_estops():
    runner = LiveCellPolicyRunner(
        cell=_Cell(0.30), policy_fn=lambda obs, task: (np.tile(obs["position"], (16, 1)), None),
        fk_checker=lambda *a, **k: (False, "fingertips under the floor"), camera_views={}, every_s=0.0,
        stage1_timeout_s=0.6, stage1_min_tcp_z_m=0.085)
    res = runner.run_stage1(PROMPT, threading.Event())
    assert res.error_kind == "timeout" and "floor" in res.reason, res.reason
    assert not runner._estop_latched.is_set()


def test_stage1_floor_checks_every_waypoint_not_just_the_last():
    q = np.radians([-134.89, -110.01, 105.48, -85.73, -89.86, -44.93])
    for _ in range(23):
        q = _descend(q, -0.015)  # TCP z 0.10
    low = _descend(q, -0.025)    # 0.075, under the floor
    cell = _DescendingCell(q)
    sent = []
    cell.servo = lambda t, p: sent.append(p) or "ok"
    v = np.r_[np.linspace(0, 1, 9)[1:], np.linspace(1, 0, 9)[1:]][:, None]  # down to `low` and back up
    runner = LiveCellPolicyRunner(
        cell=cell, policy_fn=lambda obs, task: (q + v * (low - q), None), fk_checker=lambda *a, **k: (True, ""),
        camera_views={}, every_s=0.0, stage1_timeout_s=0.6, stage1_min_tcp_z_m=0.085)
    res = runner.run_stage1(PROMPT, threading.Event())
    assert res.error_kind == "timeout" and "floor" in res.reason, res.reason
    assert not sent


def _band_start():
    q = np.radians([-134.89, -110.01, 105.48, -85.73, -89.86, -44.93])
    for _ in range(18):
        q = _descend(q, -0.015)  # TCP z 0.175: the first chunks reach the band
    return q


def _descends(obs, _p):
    end = _descend(np.asarray(obs["position"], float), -0.015)
    return obs["position"] + np.linspace(1 / 16, 1, 16)[:, None] * (end - obs["position"]), None


class _ServoCell(_DescendingCell):
    """A servo the cell ends on stop()/servo_stop() and forgets: servo() without one is refused."""

    def __init__(self, q):
        super().__init__(q)
        self.active, self.batches, self.ended = False, [], "no servo_start"

    def servo_start(self):
        self.active = True
        return "ok"

    def servo(self, t, p):
        if not self.active:
            raise RuntimeError(f"not servoing: servo ended ({self.ended})")
        self.batches.append((list(t), [list(r) for r in p]))
        return super().servo(t, p)

    def servo_stop(self):
        was, self.active, self.ended = self.active, False, "servo_stop()"
        return "ok" if was else "not servoing"

    def stop(self):
        self.active, self.ended = False, "stop()"
        return super().stop()


def test_streaming_hover_check_keeps_the_servo_so_a_stop_from_elsewhere_is_not_lost():
    """The monitor's STOP (stop() then servo_stop()) lands during the at-rest hover check: no more motion, E-STOP."""
    cell = _ServoCell(_band_start())

    def stop_from_the_monitor(_f, _p):
        cell.stop()
        cell.servo_stop()
        return False, "no block"

    runner = LiveCellPolicyRunner(
        cell=cell, policy_fn=_descends, fk_checker=lambda *a, **k: (True, ""), camera_views={}, every_s=0.0,
        step_s=0.02, stage1_timeout_s=30.0, stage1_handover="hover", hover_check=stop_from_the_monitor,
        hover_max_misses=3, stage1_min_tcp_z_m=0.085, stop_and_go_settle_s=0.0)
    res = runner.run_stage1(PROMPT, threading.Event())
    assert not res.ok and res.error_kind != "timeout", res.reason
    assert runner._estop_latched.is_set()
    held = [i for i, (_t, p) in enumerate(cell.batches) if all(r == p[0] for r in p)]
    assert held and len(cell.batches) == held[0] + 1  # the hold was the last batch the cell took


def test_streaming_resume_after_a_slow_hover_check_restarts_an_idle_ended_servo():
    """The cell ended the held servo 1 s after its batch ran out ('no batch'): a new servo, no E-STOP."""

    class SlowCheck(_ServoCell):
        refused = 0

        def servo(self, t, p):
            if self.batches and all(r == self.batches[-1][1][0] for r in self.batches[-1][1]) and not self.refused:
                self.refused, self.active = 1, False
                raise RuntimeError("not servoing (no batch within 1 s)")
            return super().servo(t, p)

    cell = SlowCheck(_band_start())
    runner = LiveCellPolicyRunner(
        cell=cell, policy_fn=_descends, fk_checker=lambda *a, **k: (True, ""), camera_views={}, every_s=0.0,
        step_s=0.02, stage1_timeout_s=30.0, stage1_handover="hover", hover_check=lambda f, p: (False, "no block"),
        hover_max_misses=2, stage1_min_tcp_z_m=0.085, stop_and_go_settle_s=0.0)
    res = runner.run_stage1(PROMPT, threading.Event())
    assert res.error_kind == "timeout" and "at hover height 2x" in res.reason, res.reason
    assert cell.refused == 1 and cell.estops == 0 and not runner._estop_latched.is_set()


class _TimedCell(_ServoCell):
    """Follows each batch in time from where the arm is when it arrives."""

    def __init__(self, q):
        super().__init__(q)
        self.plan = None  # (received at, start q, times, positions)
        self.recv = []  # the arm's q as each batch arrived

    def _now_q(self):
        if self.plan is None:
            return self.q
        t0, q0, ts, ps = self.plan
        dt, prev_t, prev_q = time.monotonic() - t0, 0.0, q0
        for t, p in zip(ts, ps):
            if dt <= t:
                return prev_q + (dt - prev_t) / (t - prev_t) * (np.asarray(p) - prev_q)
            prev_t, prev_q = t, np.asarray(p, float)
        return prev_q

    def state(self):
        self.q = np.asarray(self._now_q(), float)
        return super().state()

    def servo(self, t, p):
        q0 = np.asarray(self._now_q(), float)
        self.recv.append(q0)
        super().servo(t, p)
        self.plan, self.q = (time.monotonic(), q0, list(t), [list(r) for r in p]), q0
        return "ok"


def test_streaming_resume_after_the_hover_check_is_timed_from_rest():
    """A cell that follows each batch in time and a 0.3 s policy: the first chunk after the hold starts one step from
    the held pose (not shifted by the inference time) and its first step stays under the speed cap."""
    import time as _time

    cell = _TimedCell(_band_start())
    checks = []

    def slow_policy(obs, p):
        _time.sleep(0.3)
        return _descends(obs, p)

    def wrong_block(_f, _p):
        checks.append(len(cell.batches))
        return False, "no block"

    runner = LiveCellPolicyRunner(
        cell=cell, policy_fn=slow_policy, fk_checker=lambda *a, **k: (True, ""), camera_views={}, every_s=0.0,
        step_s=0.0667, stage1_timeout_s=30.0, stage1_handover="hover", hover_check=wrong_block,
        hover_max_misses=2, stage1_min_tcp_z_m=0.085, stop_and_go_settle_s=0.0)
    res = runner.run_stage1(PROMPT, threading.Event())
    assert res.error_kind == "timeout" and "at hover height 2x" in res.reason, res.reason
    assert checks and checks[0] < len(cell.batches)
    hold_t, hold_p = cell.batches[checks[0] - 1]
    resume_t, resume_p = cell.batches[checks[0]]
    assert all(r == hold_p[0] for r in hold_p)
    # the 2nd check lands with the resumed chunk in flight: it runs out, then the hold is at its last target
    assert len(checks) == 2 and cell.batches[checks[1] - 1][1][0] == cell.batches[checks[1] - 2][1][-1]
    for c in checks:
        pull = float(np.max(np.abs(np.asarray(cell.batches[c - 1][1][0]) - cell.recv[c - 1])))
        assert pull / cell.batches[c - 1][0][0] <= runner.max_servo_speed_rad_s
        assert pull < 1e-3
    assert resume_t[0] == pytest.approx(runner.step_s, abs=1e-4)
    step = float(np.max(np.abs(np.asarray(resume_p[0]) - np.asarray(hold_p[0]))))
    assert step / resume_t[0] <= runner.max_servo_speed_rad_s
    assert cell.estops == 0 and not runner._estop_latched.is_set()


def test_stage1_never_moves_the_gripper():
    moves = []

    class GripCell(_Cell):
        def gripper_state(self):
            return {"width": 0.049}

        def gripper_move(self, width, *_a, **_kw):
            moves.append(width)
            return "ok"

    runner = LiveCellPolicyRunner(
        cell=GripCell(0.30), policy_fn=lambda obs, task: (np.tile(obs["position"], (16, 1)), 0.0),
        fk_checker=lambda *a, **k: (True, ""), camera_views={}, every_s=0.0, still_hold_s=0.02,
        stage1_timeout_s=0.6, stage1_handover="hover", hover_check=lambda f, p: (False, "no"))
    res = runner.run_stage1(PROMPT, threading.Event())
    assert res.error_kind == "timeout", res.reason
    assert moves == []


@pytest.mark.parametrize("stop_and_go", [True, False])
@pytest.mark.parametrize("where", ["policy", "hover_check"])
def test_a_monitor_stop_latch_between_chunks_estops_with_no_more_motion(_own_stop_latch, stop_and_go, where):
    """The monitor's STOP writes time.time() to FORGIS_STOP_LATCH; its stop() reached no servo. Next send: none."""
    import time as _time

    cell = _ServoCell(_band_start())
    n = {"policy": 0, "batches": None}

    def press_stop():
        if n["batches"] is None:
            _own_stop_latch.write_text(f"{_time.time()}\n")
            n["batches"] = len(cell.batches)

    def policy(obs, p):
        n["policy"] += 1
        if where == "policy" and n["policy"] == 2:
            press_stop()
        return _descends(obs, p)

    def check(_f, _p):
        if where == "hover_check":
            press_stop()
        return False, "no block"

    runner = LiveCellPolicyRunner(
        cell=cell, policy_fn=policy, fk_checker=lambda *a, **k: (True, ""), camera_views={}, every_s=0.0,
        step_s=0.02, stage1_timeout_s=30.0, stage1_handover="hover", hover_check=check, hover_max_misses=3,
        stage1_min_tcp_z_m=0.085, stop_and_go=stop_and_go, stop_and_go_settle_s=0.0)
    res = runner.run_stage1(PROMPT, threading.Event())
    assert not res.ok and res.error_kind == "estopped", res.reason
    assert n["batches"] is not None and len(cell.batches) == n["batches"]
    assert runner._estop_latched.is_set() and cell.estops >= 1


@pytest.mark.parametrize("stop_and_go", [True, False])
def test_a_monitor_stop_during_a_matching_hover_check_does_not_hand_over(_own_stop_latch, stop_and_go):
    import time as _time

    cell = _ServoCell(_band_start())

    def match_but_stopped(_f, _p):
        _own_stop_latch.write_text(f"{_time.time()}\n")
        return True, "blue centred"

    runner = LiveCellPolicyRunner(
        cell=cell, policy_fn=_descends, fk_checker=lambda *a, **k: (True, ""), camera_views={}, every_s=0.0,
        step_s=0.02, stage1_timeout_s=30.0, stage1_handover="hover", hover_check=match_but_stopped,
        hover_max_misses=3, stage1_min_tcp_z_m=0.085, stop_and_go=stop_and_go, stop_and_go_settle_s=0.0)
    res = runner.run_stage1(PROMPT, threading.Event())
    assert not res.ok and res.error_kind == "estopped", res.reason
    assert runner._estop_latched.is_set()


def test_a_runner_estop_latches_the_orchestrator_and_nothing_lifts():
    lifts = []

    class Latched(DryRunPolicyRunner):
        def run_stage1(self, prompt, stop_event, **_):
            return StageResult(ok=False, reason="stopped by operator", error_kind="estopped")

    class Fallback(DryRunPolicyRunner):
        def lift_straight_up(self, *a, **k):
            lifts.append(a)

    orch = _orch(Fallback(step_delay_s=0.0), Latched(step_delay_s=0.0))
    assert orch.start()
    orch.wait(timeout=5.0)
    assert orch._estop_latched.is_set() and orch.snapshot()["stage"] == "stopped"
    assert lifts == []


@pytest.mark.parametrize("text,trips", [("old", False), (b"\xff\xfe", True), ("nan", True), ("inf", True),
                                        ("new", True), ("unreadable", True)])
def test_stop_latch_time(_own_stop_latch, text, trips):
    import os
    import time as _time

    runner = LiveCellPolicyRunner(cell=_Cell(0.3), policy_fn=None, fk_checker=lambda *a, **k: (True, ""),
                                  camera_views={})
    if text == "old":
        _own_stop_latch.write_text(f"{runner._stop_latch_since - 5.0}")
    elif text == "new":
        _own_stop_latch.write_text(f"{_time.time()}")
    elif text == "unreadable":  # fails closed: only a missing file means no STOP
        _own_stop_latch.mkdir()
    else:  # not a finite time: the file's own time counts: the file's own time counts
        _own_stop_latch.write_bytes(text if isinstance(text, bytes) else text.encode())
        os.utime(_own_stop_latch, (runner._stop_latch_since,) * 2)
    assert runner._check_stop_latch() is trips
    assert runner._estop_latched.is_set() is trips
    if trips and text != "unreadable":  # Reset clears it until the next STOP
        _time.sleep(0.01)
        runner.clear_estop_latch()
        assert not runner._check_stop_latch() and not runner._estop_latched.is_set()


def test_a_deadline_passed_while_the_streaming_chunk_runs_out_times_out_without_a_check():
    calls = []
    runner = LiveCellPolicyRunner(
        cell=_ServoCell(_band_start()), policy_fn=_descends, fk_checker=lambda *a, **k: (True, ""), camera_views={},
        every_s=0.0, step_s=0.1, stage1_timeout_s=0.8, stage1_handover="hover",
        hover_check=lambda f, p: calls.append(1) or (True, "blue centred"), hover_max_misses=3,
        stage1_min_tcp_z_m=0.085, stop_and_go_settle_s=0.0)
    res = runner.run_stage1(PROMPT, threading.Event())  # the first chunk (1.6 s) ends in the band, past the 0.8 s
    assert not res.ok and res.error_kind == "timeout", res.reason
    assert calls == []


def test_a_streaming_chunk_that_runs_out_of_the_hover_band_is_no_miss():
    """Checked once at rest in the band, then seen in it as a rising chunk starts and out of it (above) when that has
    run out: no second check and no second miss."""
    calls, n = [], {"policy": 0}
    start = _descend(_band_start(), -0.03)  # TCP z 0.145, in the band

    def up_then_hold(obs, _p):
        n["policy"] += 1
        q = np.asarray(obs["position"], float)
        end = _descend(q, 0.04) if n["policy"] == 1 else q  # 0.145 -> 0.185, out of the band
        return q + np.linspace(1 / 16, 1, 16)[:, None] * (end - q), None

    runner = LiveCellPolicyRunner(
        cell=_TimedCell(start), policy_fn=up_then_hold, fk_checker=lambda *a, **k: (True, ""),
        camera_views={}, every_s=0.0, step_s=0.05, stage1_timeout_s=2.5, stage1_handover="hover",
        hover_check=lambda f, p: calls.append(1) or (False, "no block"), hover_max_misses=2,
        stage1_min_tcp_z_m=0.085, stop_and_go_settle_s=0.0)
    res = runner.run_stage1(PROMPT, threading.Event())
    assert res.error_kind == "timeout" and res.reason == "stage 1 timeout reached", res.reason
    assert calls == [1] and n["policy"] >= 2


def test_a_monitor_stop_then_the_deadline_ends_estopped_not_on_the_timeout(_own_stop_latch):
    """The STOP lands during the at-rest look after a chunk ran out of the band, and the deadline passes before the
    loop reads the latch again: E-STOP, not the timeout the orchestrator lifts and runs scripted stage 1 from."""
    n = {"policy": 0}
    start = _descend(_band_start(), -0.03)

    def up_then_hold(obs, _p):
        n["policy"] += 1
        q = np.asarray(obs["position"], float)
        end = _descend(q, 0.04) if n["policy"] == 1 else q
        return q + np.linspace(1 / 16, 1, 16)[:, None] * (end - q), None

    runner = LiveCellPolicyRunner(
        cell=_TimedCell(start), policy_fn=up_then_hold, fk_checker=lambda *a, **k: (True, ""),
        camera_views={}, every_s=0.0, step_s=0.05, stage1_timeout_s=1.5, stage1_handover="hover",
        hover_check=lambda f, p: (False, "no block"), hover_max_misses=2, stage1_min_tcp_z_m=0.085,
        stop_and_go_settle_s=0.0)
    observe = runner._observe_for_policy

    def stop_then_late(at_rest=False):
        out = observe(at_rest=at_rest)
        if at_rest and n["policy"] == 1:
            _own_stop_latch.write_text(f"{time.time()}\n")
            time.sleep(1.6)
        return out

    runner._observe_for_policy = stop_then_late
    res = runner.run_stage1(PROMPT, threading.Event())
    assert not res.ok and res.error_kind == "estopped", res.reason
    assert runner._estop_latched.is_set()
