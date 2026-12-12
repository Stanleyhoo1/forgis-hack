"""Stop-and-go learned execution (LiveCellPolicyRunner(stop_and_go=True), operator_ui --stop-and-go).

Over the venue Wi-Fi each cell.image() takes 2-10 s (measured 2026-12-12: ~30 KB/s for a 100-120 KB JPEG), so the
normal loop's chunk is always more than 16/15 s stale by the time it could be sent and nothing runs. Stop-and-go keeps
the arm still while it observes, then runs one chunk in its own servo session, timed from the send.

The fake cell below keeps the real cell's servo rules (cell-api 0.4.0 docs) on a scaled-down clock: a first batch is
due within `idle_s` of servo_start, a batch's times count from its arrival, the arm follows the batch and holds its
last point, and `idle_s` after a batch runs out the cell ends the servo by itself (later batches are refused).
"""

from __future__ import annotations

import threading
import time
import unittest

import cv2
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgis.orchestrator import LiveCellPolicyRunner  # noqa: E402
from forgis.inspector import InspectionVerdict  # noqa: E402

STEP_S = 0.01  # a 16-step chunk lasts 0.16 s here (1.07 s on the cell)
PROMPT = "approach and inspect the blue terminal block"
_JPEG = cv2.imencode(".jpg", np.zeros((48, 64, 3), dtype=np.uint8))[1].tobytes()


class CellError(RuntimeError):
    pass


class TimedServoCell:
    """A cell whose arm follows servo batches in real time and enforces the servo session rules."""

    def __init__(self, cam_delay_s: float = 0.0, idle_s: float = 0.2, q0: list[float] | None = None) -> None:
        self.cam_delay_s = cam_delay_s
        self.idle_s = idle_s
        self.lock = threading.RLock()
        self.mode = "ready"
        self.q_hold = np.asarray(q0 if q0 is not None else [0.0, -1.2, 1.2, -1.5, -1.57, 0.0], dtype=np.float64)
        self.batch: tuple[float, list[float], np.ndarray] | None = None  # (arrival, times, positions)
        self.started_at: float | None = None
        self.events: list[str] = []
        self.batches: list[tuple[list[float], list[list[float]]]] = []
        self.images_while_moving = 0
        self.violations: list[str] = []
        self.servo_stops = 0
        self.nudge_after_images: float = 0.0  # move joint 0 by this much when an image is read (someone else moving)

    # -- the arm --------------------------------------------------------------------------------------------------
    def _settle(self, now: float) -> None:
        """Advance the servo model to `now`: end the servo if the batch ran out more than idle_s ago."""
        if self.mode != "servo":
            return
        if self.batch is None:
            if now - (self.started_at or now) > self.idle_s:
                self.mode, self.started_at = "ready", None
                self.violations.append("no first batch within idle_s of servo_start: the cell ended the servo")
            return
        arrival, times, pos = self.batch
        if now >= arrival + times[-1] + self.idle_s:
            self.q_hold = pos[-1].copy()
            self.mode, self.batch = "ready", None
            self.violations.append("no batch for idle_s after the last ran out: the cell ended the servo")

    def _q(self, now: float) -> np.ndarray:
        if self.mode != "servo" or self.batch is None:
            return self.q_hold.copy()
        arrival, times, pos = self.batch
        t = now - arrival
        ts = np.concatenate([[0.0], np.asarray(times)])
        qs = np.vstack([self.q_hold, pos])
        return np.array([np.interp(t, ts, qs[:, j]) for j in range(qs.shape[1])])

    def _moving(self, now: float) -> bool:
        if self.mode != "servo" or self.batch is None:
            return False
        arrival, times, _ = self.batch
        return now < arrival + times[-1]

    # -- cell-api surface -----------------------------------------------------------------------------------------
    def capabilities(self):
        return {"joint_min": [-6.2] * 6, "joint_max": [6.2] * 6}

    def state(self):
        with self.lock:
            now = time.monotonic()
            self._settle(now)
            return {"position": self._q(now).tolist(), "tcp_pose": [0.3, 0.6, 0.3, 1, 0, 0, 0], "mode": self.mode,
                    "moving": self._moving(now), "stamp": now}

    def gripper_state(self):
        return {"width": 0.1384}

    def gripper_move(self, *_a, **_kw):
        return {}

    def image(self, cam: str) -> bytes:
        with self.lock:
            if self._moving(time.monotonic()):
                self.images_while_moving += 1
            self.events.append(f"image:{cam}")
        time.sleep(self.cam_delay_s)
        if self.nudge_after_images:
            with self.lock:
                self.q_hold[0] += self.nudge_after_images
        return _JPEG

    def servo_start(self):
        with self.lock:
            self._settle(time.monotonic())
            if self.mode != "ready":
                raise CellError(f"servo_start refused: mode {self.mode}")
            self.mode, self.batch, self.started_at = "servo", None, time.monotonic()
            self.events.append("servo_start")
            return "ok"

    def servo(self, times, positions):
        with self.lock:
            now = time.monotonic()
            self._settle(now)
            if self.mode != "servo":
                raise CellError("servo refused: not servoing")
            if self.batch is not None:  # the new batch replaces the rest of the old one, from where the arm is now
                self.q_hold = self._q(now)
            self.batch = (now, list(times), np.asarray(positions, dtype=np.float64))
            self.batches.append((list(times), [list(p) for p in positions]))
            self.events.append("servo")
            return "ok"

    def servo_stop(self):
        with self.lock:
            now = time.monotonic()
            self._settle(now)
            self.q_hold = self._q(now)
            self.mode, self.batch, self.started_at = "ready", None, None
            self.servo_stops += 1
            self.events.append("servo_stop")
            return "ok"

    def stop(self):
        self.events.append("stop")
        return "ok"

    def gripper_stop(self):
        self.events.append("gripper_stop")
        return "ok"


def creeping_policy(rate_rad_s: float = 0.05):
    """Joint 0 creeps at rate_rad_s from wherever the observation says the arm is (well inside the 0.5 rad/s fence)."""
    calls: list[np.ndarray] = []

    def fn(obs, _prompt):
        q = np.asarray(obs["position"], dtype=np.float64)
        calls.append(q.copy())
        steps = np.arange(1, 17)[:, None] * STEP_S * rate_rad_s
        out = np.repeat(q[None, :], 16, axis=0)
        out[:, 0:1] += steps
        return out, 0.0

    fn.calls = calls  # type: ignore[attr-defined]
    return fn


def runner(cell: TimedServoCell, policy, **kw) -> LiveCellPolicyRunner:
    fk_calls: list[dict] = []

    def fk(positions, current=None, times=None):
        fk_calls.append({"positions": positions, "current": None if current is None else list(current), "times": times})
        return True, "ok"

    r = LiveCellPolicyRunner(
        cell=cell,
        policy_fn=policy,
        cam_cells={"cam1": cell, "cam2": cell},
        fk_checker=fk,
        step_s=STEP_S,
        every_s=0.0,
        camera_views={},
        **kw,
    )
    r.fk_calls = fk_calls  # type: ignore[attr-defined]
    return r


class StopAndGoTest(unittest.TestCase):
    def test_normal_loop_sends_nothing_when_the_cameras_are_slow(self) -> None:
        """Why stop-and-go exists: an observation older than the chunk leaves no target in the future."""
        cell = TimedServoCell(cam_delay_s=0.2)  # read in parallel: 0.2 s per observation > the 0.16 s chunk
        res = runner(cell, creeping_policy(), stage1_timeout_s=0.8).run_stage1(PROMPT, threading.Event())
        self.assertFalse(res.ok)
        self.assertEqual(res.error_kind, "timeout")
        self.assertEqual(cell.batches, [])
        self.assertTrue(cell.violations)  # and the cell ended the servo for want of a batch

    def test_runs_whole_chunks_from_rest_each_in_its_own_servo(self) -> None:
        cell = TimedServoCell(cam_delay_s=0.1)
        policy = creeping_policy()
        r = runner(cell, policy, stage1_timeout_s=0.45, stop_and_go=True, stop_and_go_settle_s=0.03)
        q0 = np.asarray(cell.state()["position"])
        res = r.run_stage1(PROMPT, threading.Event())
        self.assertEqual(res.error_kind, "timeout", res.reason)  # 3 chunks x 0.16 s >= 0.45 s of policy time
        self.assertEqual(len(cell.batches), 3)
        expected_times = [round((k + 1) * STEP_S, 4) for k in range(16)]
        for times, positions in cell.batches:
            self.assertEqual(times, expected_times)  # the whole chunk, timed from the send
            self.assertEqual(len(positions), 16)
        # Each chunk: both images while still, then its own servo session, ended before the next observation.
        self.assertEqual(cell.events[:5], ["image:cam1", "image:cam2", "servo_start", "servo", "servo_stop"])
        self.assertEqual(cell.events.count("servo_start"), 3)
        self.assertEqual(cell.servo_stops, 3)
        self.assertEqual(cell.images_while_moving, 0)
        self.assertEqual(cell.violations, [])  # the cell never had to end a servo by itself
        # The arm ended where the three chunks lead: 3 x 16 x 0.0005 rad on joint 0, nothing lost to staleness.
        q_end = np.asarray(cell.state()["position"])
        self.assertAlmostEqual(q_end[0] - q0[0], 3 * 16 * STEP_S * 0.05, places=6)
        # Each observation saw the arm where the last chunk left it.
        for k in range(1, 3):
            self.assertAlmostEqual(policy.calls[k][0] - policy.calls[k - 1][0], 16 * STEP_S * 0.05, places=6)
        # FK checked each chunk from the arm's measured position, with the times as sent.
        self.assertEqual(len(r.fk_calls), 3)
        for call, (times, _) in zip(r.fk_calls, cell.batches):
            self.assertEqual(call["times"], times)
        self.assertAlmostEqual(r.fk_calls[1]["current"][0], policy.calls[1][0], places=9)

    def test_steps_option_runs_part_of_each_chunk(self) -> None:
        cell = TimedServoCell(cam_delay_s=0.02)
        r = runner(cell, creeping_policy(), stage1_timeout_s=0.16, stop_and_go=True, stop_and_go_steps=8,
                   stop_and_go_settle_s=0.0)
        r.run_stage1(PROMPT, threading.Event())
        self.assertEqual(len(cell.batches), 2)  # 2 x 0.08 s of policy time
        self.assertEqual(cell.batches[0][0], [round((k + 1) * STEP_S, 4) for k in range(8)])

    def test_wall_clock_cap(self) -> None:
        cell = TimedServoCell(cam_delay_s=0.15)
        r = runner(cell, creeping_policy(), stage1_timeout_s=60.0, stop_and_go=True, stop_and_go_wall_s=0.5,
                   stop_and_go_settle_s=0.0)
        t = time.monotonic()
        res = r.run_stage1(PROMPT, threading.Event())
        self.assertEqual(res.error_kind, "timeout")
        self.assertLess(time.monotonic() - t, 1.5)
        self.assertGreaterEqual(len(cell.batches), 1)

    def test_arm_moving_during_the_observation_refuses_the_chunk(self) -> None:
        cell = TimedServoCell(cam_delay_s=0.01)
        cell.nudge_after_images = 0.003  # something else moves the arm while we read the cameras
        res = runner(cell, creeping_policy(), stage1_timeout_s=1.0, stop_and_go=True).run_stage1(PROMPT, threading.Event())
        self.assertFalse(res.ok)
        self.assertEqual(res.error_kind, "arm_moved")
        self.assertEqual(cell.batches, [])
        self.assertNotIn("servo_start", cell.events)
        self.assertIn("stop", cell.events)  # E-STOP sent

    def test_stop_during_a_chunk_ends_it_promptly(self) -> None:
        cell = TimedServoCell(cam_delay_s=0.01)
        policy = creeping_policy()
        stop = threading.Event()
        r = runner(cell, policy, stage1_timeout_s=30.0, stop_and_go=True, stop_and_go_steps=16)
        r.step_s = 0.1  # a 1.6 s chunk
        threading.Timer(0.3, stop.set).start()
        t = time.monotonic()
        res = r.run_stage1(PROMPT, stop)
        self.assertEqual(res.error_kind, "stopped")
        self.assertLess(time.monotonic() - t, 0.8)
        self.assertEqual(len(cell.batches), 1)
        self.assertIn("servo_stop", cell.events)  # the servo was ended on the way out

    def test_speed_fence_still_applies_from_rest(self) -> None:
        cell = TimedServoCell(cam_delay_s=0.01)

        def jumpy(obs, _p):
            out = np.repeat(np.asarray(obs["position"])[None, :], 16, axis=0)
            out[:, 0] += 0.02  # 0.02 rad in the first 0.01 s step: 2 rad/s from rest
            return out, 0.0

        res = runner(cell, jumpy, stage1_timeout_s=1.0, stop_and_go=True).run_stage1(PROMPT, threading.Event())
        self.assertEqual(res.error_kind, "speed_violation", res.reason)
        self.assertEqual(cell.batches, [])

    def test_fk_refusal_sends_nothing(self) -> None:
        cell = TimedServoCell(cam_delay_s=0.01)
        r = runner(cell, creeping_policy(), stage1_timeout_s=1.0, stop_and_go=True)
        r.fk_checker = lambda positions, current=None, times=None: (False, "tips below the floor")
        res = r.run_stage1(PROMPT, threading.Event())
        self.assertEqual(res.error_kind, "fk_violation")
        self.assertEqual(cell.batches, [])
        self.assertNotIn("servo_start", cell.events)

    def test_pause_ends_stage1_with_the_arm_idle(self) -> None:
        cell = TimedServoCell(cam_delay_s=0.01)
        n = {"k": 0}

        def approach_then_hover(obs, _p):
            n["k"] += 1
            q = np.asarray(obs["position"], dtype=np.float64)
            out = np.repeat(q[None, :], 16, axis=0)
            if n["k"] <= 8:  # 8 chunks x 16 x 0.0004 rad = 0.0512 rad (past the 0.05 rad needed), then stand still
                out[:, 0] += np.arange(1, 17) * 0.0004
            return out, 0.0

        r = runner(cell, approach_then_hover, stage1_timeout_s=30.0, stop_and_go=True, stop_and_go_settle_s=0.0,
                   still_hold_s=0.05)
        res = r.run_stage1(PROMPT, threading.Event())
        self.assertTrue(res.ok, res.reason)
        self.assertEqual(cell.state()["mode"], "ready")  # no servo left running for the inspection
        self.assertEqual(cell.violations, [])
        # The inspection hold sends no batches in stop-and-go (they would be refused outside a servo).
        before = len(cell.batches)
        verdict, frame = r.hold_and_inspect(threading.Event(),
                                            lambda _f: (time.sleep(0.1), InspectionVerdict("blue", True, 0.9, "", "ok", 0.1))[1])
        self.assertEqual(len(cell.batches), before)
        self.assertTrue(frame)

    def test_operator_ui_flags_reach_the_runner(self) -> None:
        import scripts.operator_ui as ui  # noqa: F401  (the flags parse; wiring checked in the source)

        src = (Path(__file__).resolve().parents[1] / "scripts" / "operator_ui.py").read_text()
        self.assertIn("stop_and_go=args.stop_and_go", src)
        self.assertIn("stop_and_go_steps=args.stop_and_go_steps", src)


if __name__ == "__main__":
    unittest.main()



class StopRaceTest(unittest.TestCase):
    def test_stop_during_servo_start_round_trip_sends_no_chunk(self) -> None:
        """Review finding (critical): a stop that lands while servo_start is in flight must not let the chunk run."""
        stop = threading.Event()

        class Cell(TimedServoCell):
            def servo_start(self):
                out = super().servo_start()
                stop.set()  # the operator's stop arrives during the round trip; the cell has already said yes
                return out

        cell = Cell(cam_delay_s=0.01)
        res = runner(cell, creeping_policy(), stage1_timeout_s=0.45, stop_and_go=True,
                     stop_and_go_settle_s=0.03).run_stage1(PROMPT, stop)
        self.assertEqual(cell.batches, [])
        self.assertEqual(res.error_kind, "stopped", res.reason)
        self.assertIn("servo_stop", cell.events)

    def test_a_servo_the_cell_ended_by_itself_ends_the_run(self) -> None:
        class Cell(TimedServoCell):
            def servo_stop(self):
                super().servo_stop()
                return "not servoing: servo ended (protective stop)"

        cell = Cell(cam_delay_s=0.01)
        res = runner(cell, creeping_policy(), stage1_timeout_s=0.45, stop_and_go=True,
                     stop_and_go_settle_s=0.03).run_stage1(PROMPT, threading.Event())
        self.assertEqual(res.error_kind, "servo_ended", res.reason)
        self.assertEqual(len(cell.batches), 1)

    def test_the_cells_idle_end_after_a_finished_chunk_is_fine(self) -> None:
        """2026-12-12 live: a slow servo_stop reached the cell after its 1 s idle end; the run must go on."""

        class Cell(TimedServoCell):
            def servo_stop(self):
                super().servo_stop()
                return "not servoing: servo ended (no batch for 1 s): 270 periods: mean 8.0 ms"

        cell = Cell(cam_delay_s=0.01)
        r = runner(cell, creeping_policy(), stage1_timeout_s=0.45, stop_and_go=True, stop_and_go_settle_s=0.03)
        res = r.run_stage1(PROMPT, threading.Event())
        self.assertEqual(res.error_kind, "timeout", res.reason)
        self.assertEqual(len(cell.batches), 3)
        self.assertEqual(r.idle_ended_chunks, 3)


class LateBatchTest(unittest.TestCase):
    """2026-12-12 live: a Wi-Fi delay between servo_start and the chunk let the cell's 1 s idle end refuse it."""

    def make(self, refusal: str, times_refused: int):
        class Cell(TimedServoCell):
            refused = 0

            def servo(self, times, positions):
                if Cell.refused < times_refused:
                    Cell.refused += 1
                    with self.lock:
                        self.mode = "ready"  # the cell ended the servo by itself
                    raise CellError(refusal)
                return super().servo(times, positions)

        return Cell(cam_delay_s=0.01)

    def test_one_late_first_batch_is_resent_and_the_run_goes_on(self) -> None:
        cell = self.make("not servoing: servo ended (no batch for 1 s): 124 periods", 1)
        r = runner(cell, creeping_policy(), stage1_timeout_s=0.45, stop_and_go=True, stop_and_go_settle_s=0.03)
        res = r.run_stage1(PROMPT, threading.Event())
        self.assertEqual(res.error_kind, "timeout", res.reason)
        self.assertEqual(len(cell.batches), 3)
        self.assertEqual(r.last_resent_chunks, 1)
        self.assertFalse(r._estop_latched.is_set())

    def test_two_refusals_in_a_row_still_stop_the_run(self) -> None:
        cell = self.make("not servoing: servo ended (no batch for 1 s)", 2)
        res = runner(cell, creeping_policy(), stage1_timeout_s=0.45, stop_and_go=True,
                     stop_and_go_settle_s=0.03).run_stage1(PROMPT, threading.Event())
        self.assertEqual(res.error_kind, "error", res.reason)
        self.assertEqual(cell.batches, [])

    def test_other_refusals_are_not_retried(self) -> None:
        cell = self.make("servo refused: target outside the joint limits", 1)
        res = runner(cell, creeping_policy(), stage1_timeout_s=0.45, stop_and_go=True,
                     stop_and_go_settle_s=0.03).run_stage1(PROMPT, threading.Event())
        self.assertEqual(res.error_kind, "error", res.reason)
        self.assertEqual(cell.batches, [])
