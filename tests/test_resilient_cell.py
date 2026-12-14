"""Unit tests for forgis.resilient_cell (ResilientCell + wrap_resilient_cell)."""

from __future__ import annotations

import math
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from cell_api import Cell, CellError, NoAnswer, Unreachable

from forgis.cell import StopRequested, go_home
from forgis.resilient_cell import (
    DEFAULT_ALLOW_UNANSWERED_MOVE_RESUME,
    DEFAULT_MAX_AUTO_RESUME_OUTAGE_S,
    DEFAULT_MAX_STOP_RETRIES,
    DEFAULT_MOVE_TIMEOUT_S,
    DEFAULT_STOP_TIMEOUT_S,
    DEFAULT_TIMEOUT_S,
    DEFAULT_USE_MONITOR_STOP_LATCH,
    ResilientCell,
    is_real_cell_error,
    is_transient_error,
    is_unanswered_error,
    is_unsent_error,
    wrap_resilient_cell,
)


class _FakeClock:
    """Deterministic monotonic clock + sleep function for fast, exact timing tests."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = float(start)
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, dt: float) -> None:
        self.sleeps.append(float(dt))
        self.now += float(dt)


def _still_state(
    *,
    mode: str = "ready",
    moving: bool = False,
    q: list[float] | None = None,
    tcp: list[float] | None = None,
) -> dict[str, Any]:
    return {
        "mode": mode,
        "moving": moving,
        "position": list(q) if q is not None else [0.0, -1.5, 1.5, -1.5, -1.5, 0.0],
        "tcp_pose": list(tcp) if tcp is not None else [0.24, 0.55, 0.28, 0.0, 1.0, 0.0, 0.0],
    }


class TestResilientCell(unittest.TestCase):
    def setUp(self) -> None:
        # Isolate every test from host FORGIS_STOP_LATCH (e.g. test_cell_monitor import-time setdefault
        # or operator shell exports) and from real ~/.forgis/stop_latch on disk.
        self._isolated_home_td = tempfile.TemporaryDirectory(prefix="forgis_resilient_test_")
        self.addCleanup(self._isolated_home_td.cleanup)
        self._isolated_home = Path(self._isolated_home_td.name)

        env_patch = mock.patch.dict(os.environ, {}, clear=False)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        os.environ.pop("FORGIS_STOP_LATCH", None)

        home_patch = mock.patch.object(Path, "home", return_value=self._isolated_home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def test_error_classification_hierarchy(self) -> None:
        real_err = CellError("IK refused: pose out of reach")
        no_ans = NoAnswer("no answer in 15 s")
        unreach = Unreachable("not reachable: nothing sent")

        self.assertTrue(is_real_cell_error(real_err))
        self.assertFalse(is_transient_error(real_err))
        self.assertFalse(is_unsent_error(real_err))
        self.assertFalse(is_unanswered_error(real_err))

        self.assertFalse(is_real_cell_error(unreach))
        self.assertTrue(is_transient_error(unreach))
        self.assertTrue(is_unsent_error(unreach))
        self.assertFalse(is_unanswered_error(unreach))

        self.assertFalse(is_real_cell_error(no_ans))
        self.assertTrue(is_transient_error(no_ans))
        self.assertFalse(is_unsent_error(no_ans))
        self.assertTrue(is_unanswered_error(no_ans))

        self.assertTrue(is_unsent_error(ConnectionRefusedError("refused")))
        self.assertTrue(is_unanswered_error(BrokenPipeError("broken")))
        self.assertTrue(is_unanswered_error(ConnectionResetError("reset")))
        self.assertTrue(is_unanswered_error(TimeoutError("read timed out")))

    def test_timeouts_applied_on_real_cell_and_wrap_helper(self) -> None:
        raw = Cell("127.0.0.1", "super-secret-token-xyz", port=5560)
        self.assertEqual(raw.timeout_s, 30.0)
        self.assertEqual(raw.move_timeout_s, 600.0)

        rc = wrap_resilient_cell(raw)
        self.assertEqual(rc.timeout_s, DEFAULT_TIMEOUT_S)
        self.assertEqual(rc.move_timeout_s, DEFAULT_MOVE_TIMEOUT_S)
        self.assertEqual(rc.stop_timeout_s, DEFAULT_STOP_TIMEOUT_S)
        self.assertEqual(rc.max_auto_resume_outage_s, DEFAULT_MAX_AUTO_RESUME_OUTAGE_S)
        self.assertEqual(raw.timeout_s, 15.0)
        self.assertEqual(raw.move_timeout_s, 60.0)
        self.assertEqual(rc.host, "127.0.0.1")
        self.assertEqual(rc.port, 5560)
        self.assertNotIn("super-secret-token-xyz", repr(rc))

        # Re-wrapping unwraps instead of double-stacking
        rc2 = wrap_resilient_cell(rc, timeout_s=12.0, move_timeout_s=45.0)
        self.assertIs(rc2.cell, raw)
        self.assertEqual(raw.timeout_s, 12.0)
        self.assertEqual(raw.move_timeout_s, 45.0)

        with self.assertRaises(ValueError):
            ResilientCell(None)
        with self.assertRaises(ValueError):
            ResilientCell(raw, timeout_s=0.0)
        with self.assertRaises(ValueError):
            ResilientCell(raw, move_timeout_s=-1.0)
        with self.assertRaises(ValueError):
            ResilientCell(raw, max_move_retries=-1)

    def test_transient_read_retries_and_telemetry(self) -> None:
        clock = _FakeClock()

        class _FlakyReadCell:
            def __init__(self) -> None:
                self.state_calls = 0
                self.image_calls = 0
                self.gs_calls = 0

            def state(self) -> dict[str, Any]:
                self.state_calls += 1
                if self.state_calls == 1:
                    raise Unreachable("wifi blip")
                if self.state_calls == 2:
                    raise NoAnswer("packet lost")
                return _still_state()

            def image(self, cam: str) -> bytes:
                self.image_calls += 1
                if self.image_calls == 1:
                    raise TimeoutError("frame timed out")
                return f"jpeg:{cam}".encode()

            def gripper_state(self) -> dict[str, Any]:
                self.gs_calls += 1
                if self.gs_calls == 1:
                    raise ConnectionResetError("reset by peer")
                return {"width": 0.085, "busy": False}

        raw = _FlakyReadCell()
        rc = ResilientCell(raw, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, read_backoff_s=0.2)

        st = rc.state()
        self.assertEqual(st["mode"], "ready")
        self.assertEqual(raw.state_calls, 3)

        jpg = rc.image("cam2")
        self.assertEqual(jpg, b"jpeg:cam2")
        self.assertEqual(raw.image_calls, 2)

        gs = rc.gripper_state()
        self.assertAlmostEqual(gs["width"], 0.085)
        self.assertEqual(raw.gs_calls, 2)

        tel = rc.telemetry()
        self.assertEqual(tel["retries"], 4)
        self.assertEqual(tel["read_retries"], 4)
        self.assertEqual(tel["move_retries"], 0)
        self.assertIn("ConnectionResetError", tel["last_error"])

    def test_real_cell_error_never_retried(self) -> None:
        clock = _FakeClock()

        class _RefusingCell:
            def __init__(self) -> None:
                self.counts: dict[str, int] = {}

            def _hit(self, name: str, msg: str) -> None:
                self.counts[name] = self.counts.get(name, 0) + 1
                raise CellError(msg)

            def state(self) -> dict[str, Any]:
                self._hit("state", "protective stop active")
                return {}

            def move_l(self, pose, **_kw) -> str:
                self._hit("move_l", "IK refused: singularity")
                return ""

            def move_j(self, joints, **_kw) -> str:
                self._hit("move_j", "joint limit exceeded")
                return ""

            def gripper_move(self, width, force) -> dict[str, Any]:
                self._hit("gripper_move", "gripper fault 400")
                return {}

            def stop(self) -> str:
                self._hit("stop", "arm fault")
                return ""

            def servo(self, times, positions) -> str:
                self._hit("servo", "jump too large")
                return ""

        raw = _RefusingCell()
        rc = ResilientCell(raw, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic)

        with self.assertRaisesRegex(CellError, "protective stop"):
            rc.state()
        with self.assertRaisesRegex(CellError, "IK refused"):
            rc.move_l([0.2, 0.5, 0.25, 0.0, 1.0, 0.0, 0.0])
        with self.assertRaisesRegex(CellError, "joint limit"):
            rc.move_j([0.0] * 6)
        with self.assertRaisesRegex(CellError, "gripper fault"):
            rc.gripper_move(0.06, 40.0)
        with self.assertRaisesRegex(CellError, "jump too large"):
            rc.servo([0.1], [[0.0] * 6])
        with self.assertRaisesRegex(CellError, "arm fault"):
            rc.stop()

        self.assertEqual(raw.counts, {"state": 1, "move_l": 1, "move_j": 1, "gripper_move": 1, "stop": 1, "servo": 1})
        self.assertEqual(rc.retries, 0)
        self.assertEqual(rc.reconnects, 0)
        self.assertIn("arm fault", rc.last_error or "")

    def test_unsent_move_retries_once_ready_and_refuses_non_ready(self) -> None:
        clock = _FakeClock()
        target = [0.24, 0.52, 0.25, 0.0, 1.0, 0.0, 0.0]

        class _UnsentCell:
            def __init__(self, reconnect_mode: str = "ready") -> None:
                self.move_calls = 0
                self.state_calls = 0
                self.stop_calls = 0
                self.reconnect_mode = reconnect_mode

            def move_l(self, pose, speed=0.05) -> str:
                self.move_calls += 1
                if self.move_calls == 1:
                    raise Unreachable("connect timeout: nothing sent")
                return "move_l ok"

            def state(self) -> dict[str, Any]:
                self.state_calls += 1
                if self.state_calls == 1:
                    raise Unreachable("still reconnecting")
                return _still_state(mode=self.reconnect_mode)

            def stop(self) -> str:
                self.stop_calls += 1
                return "stopped"

        # 1. Reconnects quickly (< 5 s) in mode="ready" -> retries exact target without calling stop()
        raw_ok = _UnsentCell("ready")
        rc_ok = ResilientCell(raw_ok, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, poll_interval_s=0.5)
        self.assertEqual(rc_ok.move_l(target, speed=0.05), "move_l ok")
        self.assertEqual(raw_ok.move_calls, 2)
        self.assertEqual(raw_ok.stop_calls, 0)
        self.assertEqual(rc_ok.retries, 1)
        self.assertEqual(rc_ok.reconnects, 1)

        # 2. Reconnects in protective_stop -> REFUSES fail-closed without re-sending!
        raw_ps = _UnsentCell("protective_stop")
        rc_ps = ResilientCell(raw_ps, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, poll_interval_s=0.5)
        with self.assertRaisesRegex(RuntimeError, "protective_stop"):
            rc_ps.move_l(target, speed=0.05)
        self.assertEqual(raw_ps.move_calls, 1)

    def test_unanswered_move_waits_for_still_and_ready_then_resumes(self) -> None:
        clock = _FakeClock()
        target = [0.24, 0.50, 0.22, 0.0, 1.0, 0.0, 0.0]

        class _UnansweredResumeCell:
            def __init__(self) -> None:
                self.timeout_s = 30.0
                self.move_timeout_s = 600.0
                self.move_calls: list[list[float]] = []
                self.stop_timeouts_seen: list[float] = []
                self.state_seq = [
                    # 1st state after reconnect: still decelerating (moving=True)
                    _still_state(moving=True, q=[0.0, -1.5, 1.5, -1.5, -1.5, 0.0], tcp=[0.24, 0.54, 0.27, 0, 1, 0, 0]),
                    # 2nd state: moving=False, q shifted 0.005 rad (> 0.002 rad) -> NOT yet confirmed still!
                    _still_state(moving=False, q=[0.005, -1.5, 1.5, -1.5, -1.5, 0.0], tcp=[0.24, 0.53, 0.26, 0, 1, 0, 0]),
                    # 3rd state: dp shifted 0.002 m (> 0.001 m) -> STILL not confirmed still!
                    _still_state(moving=False, q=[0.0055, -1.5, 1.5, -1.5, -1.5, 0.0], tcp=[0.24, 0.528, 0.26, 0, 1, 0, 0]),
                    # 4th state: |dq|=0.0002 < 0.002 AND |dp|=0.0003 < 0.001 -> CONFIRMED STILL!
                    _still_state(moving=False, q=[0.0057, -1.5, 1.5, -1.5, -1.5, 0.0], tcp=[0.24, 0.5277, 0.26, 0, 1, 0, 0]),
                ]
                self.state_idx = 0

            def move_l(self, pose, speed=0.05) -> str:
                self.move_calls.append(list(pose))
                if len(self.move_calls) == 1:
                    raise NoAnswer("lost reply mid-move")
                return "resumed ok"

            def stop(self) -> str:
                self.stop_timeouts_seen.append(self.timeout_s)
                return "stopped"

            def state(self) -> dict[str, Any]:
                idx = min(self.state_idx, len(self.state_seq) - 1)
                self.state_idx += 1
                return self.state_seq[idx]

        raw = _UnansweredResumeCell()
        rc = ResilientCell(
            raw,
            allow_unanswered_move_resume=True,
            sleep_fn=clock.sleep,
            monotonic_fn=clock.monotonic,
            still_settle_s=0.25,
            poll_interval_s=0.5,
        )
        res = rc.move_l(target, speed=0.05)
        self.assertEqual(res, "resumed ok")
        self.assertEqual(len(raw.move_calls), 2)
        self.assertEqual(raw.move_calls[0], target)
        self.assertEqual(raw.move_calls[1], target)
        # stop() ran at 5 s timeout and restored 15 s afterwards
        self.assertGreaterEqual(len(raw.stop_timeouts_seen), 1)
        self.assertTrue(all(t == 5.0 for t in raw.stop_timeouts_seen))
        self.assertEqual(raw.timeout_s, 15.0)
        # Needed all 4 states before 2 consecutive still reads matched
        self.assertGreaterEqual(raw.state_idx, 4)
        self.assertEqual(rc.retries, 1)
        self.assertEqual(rc.reconnects, 1)

    def test_already_at_target_skips_duplicate_resend(self) -> None:
        clock = _FakeClock()
        pose_tgt = [0.24, 0.55, 0.28, 0.0, 1.0, 0.0, 0.0]
        q_tgt = [0.1, -1.4, 1.4, -1.5, -1.5, -0.8]

        class _AlreadyThereCell:
            def __init__(self) -> None:
                self.move_l_calls = 0
                self.move_j_calls = 0
                self.grip_calls = 0

            def move_l(self, pose, **_kw) -> str:
                self.move_l_calls += 1
                raise NoAnswer("reply dropped right after arrival")

            def move_j(self, joints, **_kw) -> str:
                self.move_j_calls += 1
                raise BrokenPipeError("pipe broke right after arrival")

            def gripper_move(self, width, force) -> dict[str, Any]:
                self.grip_calls += 1
                raise NoAnswer("reply dropped after gripper reached width")

            def stop(self) -> str:
                return "stopped"

            def gripper_stop(self) -> str:
                return "stopped"

            def state(self) -> dict[str, Any]:
                return _still_state(
                    q=[v + 0.0005 for v in q_tgt],
                    tcp=[pose_tgt[0] + 0.0005, pose_tgt[1], pose_tgt[2], *pose_tgt[3:]],
                )

            def gripper_state(self) -> dict[str, Any]:
                return {"width": 0.0605, "busy": False, "holding": True}

        raw = _AlreadyThereCell()
        rc = ResilientCell(
            raw, allow_unanswered_move_resume=True, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, still_settle_s=0.1
        )

        self.assertEqual(rc.move_l(pose_tgt), "reached (answer lost)")
        self.assertEqual(raw.move_l_calls, 1)

        self.assertEqual(rc.move_j(q_tgt), "reached (answer lost)")
        self.assertEqual(raw.move_j_calls, 1)

        g_res = rc.gripper_move(0.060, 40.0)
        self.assertTrue(g_res["reached_goal"])
        self.assertTrue(g_res["already_at_target"])
        self.assertEqual(raw.grip_calls, 1)
        # Zero duplicate motion retries issued!
        self.assertEqual(rc.telemetry()["move_retries"], 0)

    def test_unanswered_move_refused_if_faulted_or_still_moving(self) -> None:
        # 1. Protective stop / fault after reconnect -> fail closed immediately, never resume!
        for bad_mode in ("protective_stop", "fault", "emergency_stop", "freedrive"):
            with self.subTest(bad_mode=bad_mode):
                clock = _FakeClock()

                class _BadModeCell:
                    def __init__(self) -> None:
                        self.move_calls = 0

                    def move_l(self, pose, **_kw) -> str:
                        self.move_calls += 1
                        raise NoAnswer("dropped")

                    def stop(self) -> str:
                        return "stopped"

                    def state(self) -> dict[str, Any]:
                        return _still_state(mode=bad_mode)

                raw = _BadModeCell()
                rc = ResilientCell(
                    raw, allow_unanswered_move_resume=True, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic
                )
                with self.assertRaisesRegex(RuntimeError, bad_mode):
                    rc.move_l([0.24, 0.50, 0.20, 0, 1, 0, 0])
                self.assertEqual(raw.move_calls, 1)

        # 2. Still moving past still_timeout_s -> fail closed, never resume!
        clock2 = _FakeClock()

        class _AlwaysMovingCell:
            def __init__(self) -> None:
                self.move_calls = 0
                self.n = 0

            def move_l(self, pose, **_kw) -> str:
                self.move_calls += 1
                raise NoAnswer("dropped")

            def stop(self) -> str:
                return "stopped"

            def state(self) -> dict[str, Any]:
                self.n += 1
                # Moving even if 'moving' flag lies False: q drifts by 0.01 rad each read!
                return _still_state(moving=False, q=[0.01 * self.n, -1.5, 1.5, -1.5, -1.5, 0.0])

        raw_m = _AlwaysMovingCell()
        rc_m = ResilientCell(
            raw_m,
            allow_unanswered_move_resume=True,
            sleep_fn=clock2.sleep,
            monotonic_fn=clock2.monotonic,
            still_settle_s=0.5,
            still_timeout_s=2.0,
        )
        with self.assertRaisesRegex(RuntimeError, "still moving"):
            rc_m.move_l([0.24, 0.50, 0.20, 0, 1, 0, 0])
        self.assertEqual(raw_m.move_calls, 1)

    def test_short_outage_cap_5s_and_confirm_resume_fn(self) -> None:
        target = [0.24, 0.50, 0.20, 0.0, 1.0, 0.0, 0.0]

        def _make_outage_cell(clock: _FakeClock, outage_s: float, *, unsent: bool = False):
            class _OutageCell:
                def __init__(self) -> None:
                    self.move_calls = 0
                    self.resume_at: float | None = None

                def move_l(self, pose, **_kw) -> str:
                    self.move_calls += 1
                    if self.move_calls == 1:
                        self.resume_at = clock.now + outage_s
                        raise Unreachable("wifi down") if unsent else NoAnswer("wifi down mid-move")
                    return "ok"

                def stop(self) -> str:
                    if self.resume_at is not None and clock.now < self.resume_at:
                        clock.now += 0.5
                        raise Unreachable("stop unreachable while down")
                    return "stopped"

                def state(self) -> dict[str, Any]:
                    if self.resume_at is not None and clock.now < self.resume_at:
                        raise Unreachable("still offline")
                    return _still_state()

            return _OutageCell()

        # (a) Outage < 5 s (3.5 s) -> auto-resumes when still & ready (opt-in allow_unanswered_move_resume=True)!
        clk_short = _FakeClock()
        raw_short = _make_outage_cell(clk_short, outage_s=3.5, unsent=False)
        rc_short = ResilientCell(
            raw_short,
            allow_unanswered_move_resume=True,
            sleep_fn=clk_short.sleep,
            monotonic_fn=clk_short.monotonic,
            poll_interval_s=0.5,
            still_settle_s=0.1,
        )
        self.assertEqual(rc_short.move_l(target), "ok")
        self.assertEqual(raw_short.move_calls, 2)

        # (b) Outage >= 5 s (5.5 s) with confirm_resume_fn=None -> REFUSES fail-closed without moving!
        clk_long = _FakeClock()
        raw_long = _make_outage_cell(clk_long, outage_s=5.5, unsent=False)
        rc_long = ResilientCell(
            raw_long,
            allow_unanswered_move_resume=True,
            sleep_fn=clk_long.sleep,
            monotonic_fn=clk_long.monotonic,
            poll_interval_s=0.5,
            still_settle_s=0.1,
        )
        with self.assertRaisesRegex(RuntimeError, "refusing to auto-resume"):
            rc_long.move_l(target)
        self.assertEqual(raw_long.move_calls, 1)

        # (c) Outage >= 5 s with confirm_resume_fn returning False -> REFUSES!
        clk_deny = _FakeClock()
        raw_deny = _make_outage_cell(clk_deny, outage_s=6.0, unsent=True)
        seen_deny: list[tuple[float, str]] = []

        def _deny(outage: float, op: str) -> bool:
            seen_deny.append((outage, op))
            return False

        rc_deny = ResilientCell(
            raw_deny,
            sleep_fn=clk_deny.sleep,
            monotonic_fn=clk_deny.monotonic,
            poll_interval_s=0.5,
            confirm_resume_fn=_deny,
        )
        with self.assertRaisesRegex(RuntimeError, "declined"):
            rc_deny.move_l(target)
        self.assertEqual(raw_deny.move_calls, 1)
        self.assertEqual(len(seen_deny), 1)
        self.assertGreaterEqual(seen_deny[0][0], 5.0)
        self.assertEqual(seen_deny[0][1], "move_l")

        # (d) Outage >= 5 s with confirm_resume_fn returning True -> explicitly approves and resumes!
        clk_ok = _FakeClock()
        raw_ok = _make_outage_cell(clk_ok, outage_s=6.0, unsent=False)
        seen_ok: list[tuple[float, str]] = []

        def _approve(outage: float, op: str) -> bool:
            seen_ok.append((outage, op))
            return True

        rc_ok = ResilientCell(
            raw_ok,
            allow_unanswered_move_resume=True,
            sleep_fn=clk_ok.sleep,
            monotonic_fn=clk_ok.monotonic,
            poll_interval_s=0.5,
            still_settle_s=0.1,
            confirm_resume_fn=_approve,
        )
        self.assertEqual(rc_ok.move_l(target), "ok")
        self.assertEqual(raw_ok.move_calls, 2)
        self.assertEqual(len(seen_ok), 1)
        self.assertGreaterEqual(seen_ok[0][0], 5.0)
        self.assertEqual(seen_ok[0][1], "move_l")

        # (e) Even if confirm_resume_fn approves, if mode changed to emergency_stop during prompt -> STILL REFUSES!
        clk_post = _FakeClock()
        raw_post = _make_outage_cell(clk_post, outage_s=6.0, unsent=False)
        orig_state = raw_post.state
        approved_flag = {"done": False}

        def _state_with_late_estop() -> dict[str, Any]:
            st = orig_state()
            if approved_flag["done"]:
                st["mode"] = "emergency_stop"
            return st

        raw_post.state = _state_with_late_estop  # type: ignore[method-assign]

        def _approve_late(_outage: float, _op: str) -> bool:
            approved_flag["done"] = True
            return True

        rc_post = ResilientCell(
            raw_post,
            allow_unanswered_move_resume=True,
            sleep_fn=clk_post.sleep,
            monotonic_fn=clk_post.monotonic,
            poll_interval_s=0.5,
            still_settle_s=0.1,
            confirm_resume_fn=_approve_late,
        )
        with self.assertRaisesRegex(RuntimeError, "emergency_stop"):
            rc_post.move_l(target)
        self.assertEqual(raw_post.move_calls, 1)

    def test_non_absolute_and_relative_motions_never_auto_resume(self) -> None:
        clock = _FakeClock()

        class _RelCell:
            def __init__(self) -> None:
                self.move_c_calls = 0
                self.nudge_calls = 0
                self.stop_calls = 0

            def move_c(self, via, pose) -> str:
                self.move_c_calls += 1
                raise NoAnswer("arc unanswered")

            def nudge_delta(self, dz: float) -> str:
                self.nudge_calls += 1
                raise NoAnswer("relative nudge unanswered")

            def stop(self) -> str:
                self.stop_calls += 1
                return "stopped"

            def state(self) -> dict[str, Any]:
                return _still_state()

        raw = _RelCell()
        rc = ResilientCell(raw, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic)

        with self.assertRaisesRegex(RuntimeError, "non-absolute/relative"):
            rc.move_c([0.2, 0.5, 0.25, 0, 1, 0, 0], [0.25, 0.5, 0.25, 0, 1, 0, 0])
        self.assertEqual(raw.move_c_calls, 1)
        self.assertEqual(raw.stop_calls, 1)

        with self.assertRaisesRegex(RuntimeError, "non-absolute/relative"):
            rc.run_motion("nudge_delta", -0.01)
        self.assertEqual(raw.nudge_calls, 1)
        self.assertEqual(raw.stop_calls, 2)

    def test_servo_never_retried_and_triggers_aggressive_servo_stop(self) -> None:
        for method in ("servo", "servo_step", "servo_start", "servo_move"):
            with self.subTest(method=method):
                clock = _FakeClock()

                class _ServoCell:
                    def __init__(self) -> None:
                        self.timeout_s = 30.0
                        self.move_timeout_s = 600.0
                        self.servo_calls = 0
                        self.servo_stop_calls = 0
                        self.stop_timeouts: list[float] = []

                    def servo(self, times, positions) -> str:
                        self.servo_calls += 1
                        raise NoAnswer("servo drop")

                    def servo_step(self, q) -> str:
                        self.servo_calls += 1
                        raise Unreachable("servo step drop")

                    def servo_start(self) -> str:
                        self.servo_calls += 1
                        raise TimeoutError("servo start drop")

                    def servo_move(self, q) -> str:
                        self.servo_calls += 1
                        raise ConnectionResetError("servo move drop")

                    def servo_stop(self) -> str:
                        self.servo_stop_calls += 1
                        self.stop_timeouts.append(self.timeout_s)
                        if self.servo_stop_calls == 1:
                            raise Unreachable("first servo_stop dropped")
                        return "servo stopped"

                raw = _ServoCell()
                rc = ResilientCell(
                    raw, max_stop_retries=2, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic, stop_backoff_s=0.1
                )
                fn = getattr(rc, method)
                with self.assertRaises((NoAnswer, Unreachable, TimeoutError, ConnectionResetError)):
                    if method == "servo":
                        fn([0.1], [[0.0] * 6])
                    elif method == "servo_start":
                        fn()
                    else:
                        fn([0.0] * 6)

                # NEVER retried servo command!
                self.assertEqual(raw.servo_calls, 1)
                # Aggressively retried servo_stop() at 5 s timeout until it answered!
                self.assertEqual(raw.servo_stop_calls, 2)
                self.assertEqual(raw.stop_timeouts, [5.0, 5.0])
                self.assertEqual(raw.timeout_s, 15.0)
                self.assertEqual(rc.telemetry()["stop_retries"], 1)

    def test_stop_retries_aggressively_at_5s_even_when_stop_event_is_set(self) -> None:
        clock = _FakeClock()
        stop_ev = threading.Event()
        stop_ev.set()  # E-STOP already latched!

        class _FlakyStopCell:
            def __init__(self) -> None:
                self.timeout_s = 30.0
                self.move_timeout_s = 600.0
                self.stop_calls = 0
                self.timeouts_seen: list[float] = []

            def stop(self) -> str:
                self.stop_calls += 1
                self.timeouts_seen.append(self.timeout_s)
                if self.stop_calls < 3:
                    raise Unreachable("drop during E-STOP")
                return "stopped"

        raw = _FlakyStopCell()
        rc = ResilientCell(
            raw,
            stop_event=stop_ev,
            max_stop_retries=4,
            sleep_fn=clock.sleep,
            monotonic_fn=clock.monotonic,
            stop_backoff_s=0.1,
        )
        self.assertEqual(rc.stop(), "stopped")
        self.assertEqual(raw.stop_calls, 3)
        self.assertEqual(raw.timeouts_seen, [5.0, 5.0, 5.0])
        self.assertEqual(raw.timeout_s, 15.0)
        self.assertEqual(rc.telemetry()["stop_retries"], 2)

    def test_stop_event_cancels_read_and_move_retries_immediately(self) -> None:
        # 1. Real threading.Event interrupts sleep immediately (< 0.2 s, NOT 5 s!)
        stop_ev = threading.Event()

        class _OfflineCell:
            def __init__(self) -> None:
                self.stop_calls = 0

            def state(self) -> dict[str, Any]:
                raise Unreachable("offline")

            def move_l(self, pose, **_kw) -> str:
                raise NoAnswer("dropped")

            def stop(self) -> str:
                self.stop_calls += 1
                return "stopped"

        raw = _OfflineCell()
        rc = ResilientCell(raw, stop_event=stop_ev, read_backoff_s=5.0, poll_interval_s=5.0)

        def _trigger_stop() -> None:
            time.sleep(0.05)
            stop_ev.set()

        t = threading.Thread(target=_trigger_stop, daemon=True)
        t0 = time.monotonic()
        t.start()
        with self.assertRaises(StopRequested):
            rc.state()
        elapsed = time.monotonic() - t0
        t.join(timeout=1.0)
        self.assertLess(elapsed, 1.0)

        # 2. Pre-set stop_event aborts move_l before sending anything
        with self.assertRaises(StopRequested):
            rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])

        # 3. Stop triggered mid-unanswered move sends best-effort stop() and aborts recovery!
        stop_flag = {"on": False}

        class _DropThenStopCell:
            def __init__(self) -> None:
                self.move_calls = 0
                self.stop_calls = 0

            def move_l(self, pose, **_kw) -> str:
                self.move_calls += 1
                stop_flag["on"] = True
                raise NoAnswer("dropped while stop pressed")

            def stop(self) -> str:
                self.stop_calls += 1
                return "stopped"

        raw2 = _DropThenStopCell()
        rc2 = ResilientCell(raw2, stop_event=lambda: stop_flag["on"])
        with self.assertRaises(StopRequested):
            rc2.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
        self.assertEqual(raw2.move_calls, 1)
        self.assertEqual(raw2.stop_calls, 1)

    def test_go_home_compatibility_through_resilient_cell(self) -> None:
        clock = _FakeClock()
        home_rad = [math.radians(v) for v in (-134.89, -110.01, 105.48, -85.73, -89.86, -44.93)]

        class _GoHomeDropCell:
            def __init__(self) -> None:
                self.timeout_s = 30.0
                self.move_timeout_s = 600.0
                self.q = [v + 0.05 for v in home_rad]
                self.tcp = [0.24, 0.55, 0.15, 0.0, 1.0, 0.0, 0.0]
                self.state_calls = 0
                self.move_l_calls = 0
                self.move_j_calls = 0

            def capabilities(self) -> dict[str, Any]:
                return {
                    "joint_names": [f"j{i}" for i in range(6)],
                    "joint_min": [-6.28] * 6,
                    "joint_max": [6.28] * 6,
                }

            def state(self) -> dict[str, Any]:
                self.state_calls += 1
                if self.state_calls == 1:
                    raise Unreachable("wifi blip before go_home")
                return _still_state(q=self.q, tcp=self.tcp)

            def move_l(self, pose, speed=0.05) -> str:
                self.move_l_calls += 1
                if self.move_l_calls == 1:
                    self.tcp = [pose[0], pose[1], 0.20, *pose[3:]]
                    raise NoAnswer("wifi blip mid-lift")
                self.tcp = list(pose)
                return "lifted"

            def move_j(self, joints, speed=0.1) -> str:
                self.move_j_calls += 1
                self.q = list(joints)
                return "home"

            def stop(self) -> str:
                return "stopped"

        raw = _GoHomeDropCell()
        rc = wrap_resilient_cell(
            raw,
            allow_unanswered_move_resume=True,
            sleep_fn=clock.sleep,
            monotonic_fn=clock.monotonic,
            read_backoff_s=0.1,
            poll_interval_s=0.1,
            still_settle_s=0.1,
        )
        out = go_home(rc, pose="home", safe_z_m=0.28, verbose=False)
        self.assertTrue(out["lifted"])
        self.assertEqual(raw.move_l_calls, 2)
        self.assertEqual(raw.move_j_calls, 1)
        self.assertEqual(rc.retries, 2)
        self.assertEqual(rc.reconnects, 1)

    def test_max_move_retries_cap_and_nan_state_refusal(self) -> None:
        # 1. max_move_retries=2 caps retries at exactly 2 (3 total calls) and re-raises on exhaustion
        clock = _FakeClock()

        class _AlwaysUnreachableMoveCell:
            def __init__(self) -> None:
                self.move_calls = 0

            def move_l(self, pose, **_kw) -> str:
                self.move_calls += 1
                raise Unreachable("always offline on move")

            def state(self) -> dict[str, Any]:
                return _still_state()

        raw_u = _AlwaysUnreachableMoveCell()
        rc_u = ResilientCell(raw_u, max_move_retries=2, sleep_fn=clock.sleep, monotonic_fn=clock.monotonic)
        with self.assertRaises(Unreachable):
            rc_u.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
        self.assertEqual(raw_u.move_calls, 3)
        self.assertEqual(rc_u.telemetry()["move_retries"], 2)

        # 2. NaN position/tcp_pose cannot confirm stillness -> fails closed without resuming!
        clock2 = _FakeClock()

        class _NanStateCell:
            def __init__(self) -> None:
                self.move_calls = 0

            def move_l(self, pose, **_kw) -> str:
                self.move_calls += 1
                raise NoAnswer("dropped")

            def stop(self) -> str:
                return "stopped"

            def state(self) -> dict[str, Any]:
                return {
                    "mode": "ready",
                    "moving": False,
                    "position": [float("nan")] * 6,
                    "tcp_pose": [0.24, 0.50, 0.25, 0, 1, 0, 0],
                }

        raw_n = _NanStateCell()
        rc_n = ResilientCell(
            raw_n,
            allow_unanswered_move_resume=True,
            sleep_fn=clock2.sleep,
            monotonic_fn=clock2.monotonic,
            still_settle_s=0.5,
            still_timeout_s=1.5,
        )
        with self.assertRaisesRegex(RuntimeError, "still moving"):
            rc_n.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
        self.assertEqual(raw_n.move_calls, 1)

    def test_163_high1_outage_cap_catches_60s_noanswer_3s_unreachable_and_stillness_drop(self) -> None:
        target = [0.24, 0.50, 0.20, 0.0, 1.0, 0.0, 0.0]

        # (a1) Real 60 s move_timeout_s NoAnswer followed by immediate reconnect -> MUST REFUSE (60 s >= 5 s)!
        clk_60 = _FakeClock()

        class _Timeout60Cell:
            def __init__(self, already_there: bool = False) -> None:
                self.move_calls = 0
                self.already_there = already_there

            def move_l(self, pose, **_kw) -> str:
                self.move_calls += 1
                clk_60.now += 60.0
                raise NoAnswer("no answer in 60 s")

            def stop(self) -> str:
                return "stopped"

            def state(self) -> dict[str, Any]:
                clk_60.now += 0.02
                return _still_state(tcp=target if self.already_there else [0.24, 0.55, 0.28, 0, 1, 0, 0])

        raw_60 = _Timeout60Cell(already_there=False)
        rc_60 = ResilientCell(
            raw_60,
            allow_unanswered_move_resume=True,
            sleep_fn=clk_60.sleep,
            monotonic_fn=clk_60.monotonic,
            still_settle_s=0.1,
        )
        with self.assertRaisesRegex(RuntimeError, "refusing to auto-resume"):
            rc_60.move_l(target)
        self.assertEqual(raw_60.move_calls, 1)

        # (a2) Already-at-target after 60 s NoAnswer still returns cleanly with ZERO extra motion!
        raw_60_arr = _Timeout60Cell(already_there=True)
        rc_60_arr = ResilientCell(
            raw_60_arr,
            allow_unanswered_move_resume=True,
            sleep_fn=clk_60.sleep,
            monotonic_fn=clk_60.monotonic,
            still_settle_s=0.1,
        )
        self.assertEqual(rc_60_arr.move_l(target), "reached (answer lost)")
        self.assertEqual(raw_60_arr.move_calls, 1)

        # (b) Real 3.0 s connect_timeout_s Unreachable + 3.5 s reconnect = 6.5 s >= 5 s -> REFUSES!
        #     While 3.0 s + 1.0 s = 4.0 s < 5 s -> auto-resumes!
        for reconn_s, should_resume in ((3.5, False), (1.0, True)):
            with self.subTest(unreach_reconn_s=reconn_s):
                clk_u = _FakeClock()

                class _UnreachTimedCell:
                    def __init__(self) -> None:
                        self.move_calls = 0
                        self.online_at = 0.0

                    def move_l(self, pose, **_kw) -> str:
                        self.move_calls += 1
                        if self.move_calls == 1:
                            clk_u.now += 3.0  # connect_timeout_s
                            self.online_at = clk_u.now + reconn_s
                            raise Unreachable("not reachable in 3 s")
                        return "ok"

                    def state(self) -> dict[str, Any]:
                        if clk_u.now < self.online_at:
                            raise Unreachable("offline")
                        return _still_state()

                raw_ut = _UnreachTimedCell()
                rc_ut = ResilientCell(
                    raw_ut, sleep_fn=clk_u.sleep, monotonic_fn=clk_u.monotonic, poll_interval_s=0.5
                )
                if should_resume:
                    self.assertEqual(rc_ut.move_l(target), "ok")
                    self.assertEqual(raw_ut.move_calls, 2)
                else:
                    with self.assertRaisesRegex(RuntimeError, "refusing to auto-resume"):
                        rc_ut.move_l(target)
                    self.assertEqual(raw_ut.move_calls, 1)

        # (c1) 2nd Wi-Fi drop (6 s) during stillness check -> effective_outage_s >= 6 s >= 5 s -> REFUSES!
        clk_s2 = _FakeClock()

        class _SecondDropCell:
            def __init__(self, drop_s: float) -> None:
                self.drop_s = drop_s
                self.move_calls = 0
                self.state_calls = 0
                self.drop_until: float | None = None

            def move_l(self, pose, **_kw) -> str:
                self.move_calls += 1
                raise NoAnswer("1st drop")

            def stop(self) -> str:
                return "stopped"

            def state(self) -> dict[str, Any]:
                self.state_calls += 1
                if self.state_calls == 1:
                    return _still_state()
                if self.drop_until is None:
                    self.drop_until = clk_s2.now + self.drop_s
                if clk_s2.now < self.drop_until:
                    raise Unreachable("2nd drop during stillness check")
                return _still_state()

        raw_s6 = _SecondDropCell(drop_s=6.0)
        rc_s6 = ResilientCell(
            raw_s6,
            allow_unanswered_move_resume=True,
            sleep_fn=clk_s2.sleep,
            monotonic_fn=clk_s2.monotonic,
            read_backoff_s=0.5,
            still_settle_s=0.25,
            still_timeout_s=30.0,
        )
        with self.assertRaisesRegex(RuntimeError, "refusing to auto-resume"):
            rc_s6.move_l(target)
        self.assertEqual(raw_s6.move_calls, 1)

        # (c2) Long 35 s drop during stillness check with still_timeout_s=10 s is capped at <= 11 s (NOT 180 s!)
        clk_s35 = _FakeClock()
        raw_s35 = _SecondDropCell(drop_s=35.0)
        # Rebind state() to clk_s35
        def _state_s35() -> dict[str, Any]:
            raw_s35.state_calls += 1
            if raw_s35.state_calls == 1:
                return _still_state()
            if raw_s35.drop_until is None:
                raw_s35.drop_until = clk_s35.now + 35.0
            if clk_s35.now < raw_s35.drop_until:
                raise Unreachable("35s stillness drop")
            return _still_state()

        raw_s35.state = _state_s35  # type: ignore[method-assign]
        t_start_35 = clk_s35.now
        rc_s35 = ResilientCell(
            raw_s35,
            allow_unanswered_move_resume=True,
            sleep_fn=clk_s35.sleep,
            monotonic_fn=clk_s35.monotonic,
            read_backoff_s=0.5,
            still_settle_s=0.25,
            still_timeout_s=10.0,
            budget_s=180.0,
        )
        with self.assertRaises((Unreachable, RuntimeError)):
            rc_s35.move_l(target)
        self.assertLessEqual(clk_s35.now - t_start_35, 11.0)
        self.assertEqual(raw_s35.move_calls, 1)

    def test_163_high2_gripper_refreshes_state_after_stop_and_stops_on_stop_event(self) -> None:
        # (a) Arm enters protective_stop during _retry_stop("gripper_stop") -> refreshed state() refuses retry!
        clk = _FakeClock()

        class _GripProtectiveCell:
            def __init__(self) -> None:
                self.grip_calls = 0
                self.gstop_calls = 0
                self.arm_mode = "ready"

            def gripper_move(self, width, force) -> dict[str, Any]:
                self.grip_calls += 1
                raise NoAnswer("gripper drop")

            def gripper_stop(self) -> str:
                self.gstop_calls += 1
                if self.gstop_calls == 1:
                    raise Unreachable("best-effort gripper_stop dropped")
                self.arm_mode = "protective_stop"
                return "stopped"

            def state(self) -> dict[str, Any]:
                return _still_state(mode=self.arm_mode)

            def gripper_state(self) -> dict[str, Any]:
                return {"width": 0.085, "busy": False}

        raw_gp = _GripProtectiveCell()
        rc_gp = ResilientCell(
            raw_gp,
            allow_unanswered_move_resume=True,
            max_stop_retries=2,
            sleep_fn=clk.sleep,
            monotonic_fn=clk.monotonic,
            stop_backoff_s=0.1,
        )
        with self.assertRaisesRegex(RuntimeError, "protective_stop"):
            rc_gp.gripper_move(0.05, 40.0)
        self.assertEqual(raw_gp.grip_calls, 1)
        self.assertEqual(raw_gp.gstop_calls, 2)

        # (b) stop_event set mid-unanswered gripper_move still retries gripper_stop when max_stop_retries > 0!
        clk2 = _FakeClock()
        stop_flag = {"on": False}

        class _GripStopEventCell:
            def __init__(self) -> None:
                self.gstop_calls = 0

            def gripper_move(self, width, force) -> dict[str, Any]:
                stop_flag["on"] = True
                raise NoAnswer("dropped with stop")

            def gripper_stop(self) -> str:
                self.gstop_calls += 1
                if self.gstop_calls == 1:
                    raise Unreachable("first gstop dropped")
                return "stopped"

        raw_gs = _GripStopEventCell()
        rc_gs = ResilientCell(
            raw_gs,
            stop_event=lambda: stop_flag["on"],
            max_stop_retries=2,
            sleep_fn=clk2.sleep,
            monotonic_fn=clk2.monotonic,
            stop_backoff_s=0.1,
        )
        with self.assertRaises(StopRequested):
            rc_gs.gripper_move(0.05, 40.0)
        self.assertEqual(raw_gs.gstop_calls, 2)

    def test_163_medium3_exhausted_unanswered_move_still_retries_stop(self) -> None:
        clk = _FakeClock()

        class _ExhaustedStopCell:
            def __init__(self) -> None:
                self.move_calls = 0
                self.stop_calls = 0
                self.grip_calls = 0
                self.gstop_calls = 0

            def move_l(self, pose, **_kw) -> str:
                self.move_calls += 1
                raise NoAnswer("unanswered move_l")

            def stop(self) -> str:
                self.stop_calls += 1
                if self.stop_calls == 1:
                    raise Unreachable("first stop lost")
                return "stopped"

            def gripper_move(self, width, force) -> dict[str, Any]:
                self.grip_calls += 1
                raise NoAnswer("unanswered gripper_move")

            def gripper_stop(self) -> str:
                self.gstop_calls += 1
                if self.gstop_calls == 1:
                    raise Unreachable("first gstop lost")
                return "stopped"

        raw = _ExhaustedStopCell()
        rc = ResilientCell(
            raw,
            allow_unanswered_move_resume=True,
            max_move_retries=0,
            max_stop_retries=2,
            sleep_fn=clk.sleep,
            monotonic_fn=clk.monotonic,
            stop_backoff_s=0.1,
        )
        with self.assertRaises(NoAnswer):
            rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
        self.assertEqual(raw.move_calls, 1)
        self.assertEqual(raw.stop_calls, 2)

        with self.assertRaises(NoAnswer):
            rc.gripper_move(0.05, 40.0)
        self.assertEqual(raw.grip_calls, 1)
        self.assertEqual(raw.gstop_calls, 2)

    def test_163_medium4_generator_target_materialized_and_str_dict_rejected(self) -> None:
        from forgis.resilient_cell import _finite_vec

        self.assertIsNone(_finite_vec("1234567", 1))
        self.assertIsNone(_finite_vec(b"1234567", 1))
        self.assertIsNone(_finite_vec({0: 1.0, 1: 2.0}, 1))

        clk = _FakeClock()
        target = [0.24, 0.50, 0.20, 0.0, 1.0, 0.0, 0.0]
        q_target = [0.1, -1.4, 1.4, -1.5, -1.5, -0.8]

        class _GenCell:
            def __init__(self) -> None:
                self.poses_seen: list[list[float]] = []
                self.joints_seen: list[list[float]] = []

            def move_l(self, pose, **_kw) -> str:
                p = list(pose)
                self.poses_seen.append(p)
                if len(self.poses_seen) == 1:
                    raise Unreachable("retry generator move_l")
                return "ok"

            def move_j(self, joints, **_kw) -> str:
                q = list(joints)
                self.joints_seen.append(q)
                return "ok"

            def state(self) -> dict[str, Any]:
                return _still_state()

        raw = _GenCell()
        rc = ResilientCell(raw, sleep_fn=clk.sleep, monotonic_fn=clk.monotonic, poll_interval_s=0.1)

        # Pass one-shot generator to move_l -> BOTH 1st attempt AND retry see the full 7-float list!
        self.assertEqual(rc.move_l(x for x in target), "ok")
        self.assertEqual(raw.poses_seen, [target, target])

        # Pass one-shot generator to move_j via kwarg -> full 6-float list!
        self.assertEqual(rc.move_j(joints=(x for x in q_target)), "ok")
        self.assertEqual(raw.joints_seen, [q_target])

    def test_163_minor5_servo_honors_stop_event_while_servo_stop_still_runs(self) -> None:
        clk = _FakeClock()
        stop_ev = threading.Event()
        stop_ev.set()

        class _ServoStopEvCell:
            def __init__(self) -> None:
                self.timeout_s = 30.0
                self.servo_calls = 0
                self.servo_stop_calls = 0

            def servo(self, times, positions) -> str:
                self.servo_calls += 1
                return "ok"

            def servo_start(self) -> str:
                self.servo_calls += 1
                return "ok"

            def servo_step(self, q) -> str:
                self.servo_calls += 1
                return "ok"

            def servo_move(self, q) -> str:
                self.servo_calls += 1
                return "ok"

            def servo_stop(self) -> str:
                self.servo_stop_calls += 1
                if self.servo_stop_calls == 1:
                    raise Unreachable("drop during servo_stop")
                return "servo stopped"

        raw = _ServoStopEvCell()
        rc = ResilientCell(
            raw,
            stop_event=stop_ev,
            max_stop_retries=2,
            sleep_fn=clk.sleep,
            monotonic_fn=clk.monotonic,
            stop_backoff_s=0.1,
        )
        with self.assertRaises(StopRequested):
            rc.servo([0.1], [[0.0] * 6])
        with self.assertRaises(StopRequested):
            rc.servo_start()
        with self.assertRaises(StopRequested):
            rc.servo_step([0.0] * 6)
        with self.assertRaises(StopRequested):
            rc.servo_move([0.0] * 6)
        self.assertEqual(raw.servo_calls, 0)

        # servo_stop MUST still run aggressively even when stop_event is set!
        self.assertEqual(rc.servo_stop(), "servo stopped")
        self.assertEqual(raw.servo_stop_calls, 2)

    def test_239_n1_gripper_cell_error_without_stop_word_never_retried(self) -> None:
        # Yubo 05:38 N1 (HIGH): cell-monitor STOP during gripper_move raises
        # CellError('gripper_move: failed, the gripper at 42.0 mm') — NO stop word in text & arm mode=='ready'.
        # Must fail closed immediately on attempt 1 (0 retries) regardless of allow_unanswered_move_resume!
        for allow_resume in (False, True):
            with self.subTest(allow_unanswered_move_resume=allow_resume):
                clk = _FakeClock()

                class _MonitorGripStopCell:
                    def __init__(self) -> None:
                        self.calls: dict[str, int] = {}

                    def state(self) -> dict[str, Any]:
                        return _still_state(mode="ready")

                    def gripper_move(self, width, force) -> dict[str, Any]:
                        self.calls["gripper_move"] = self.calls.get("gripper_move", 0) + 1
                        raise CellError("gripper_move: failed, the gripper at 42.0 mm")

                    def gripper_open(self) -> dict[str, Any]:
                        self.calls["gripper_open"] = self.calls.get("gripper_open", 0) + 1
                        raise CellError("gripper_open: failed, the gripper at 42.0 mm")

                    def gripper_close(self) -> dict[str, Any]:
                        self.calls["gripper_close"] = self.calls.get("gripper_close", 0) + 1
                        raise CellError("gripper_close: failed, the gripper at 42.0 mm")

                raw = _MonitorGripStopCell()
                rc = ResilientCell(
                    raw,
                    allow_unanswered_move_resume=allow_resume,
                    sleep_fn=clk.sleep,
                    monotonic_fn=clk.monotonic,
                )
                with self.assertRaisesRegex(CellError, "the gripper at 42.0 mm"):
                    rc.gripper_move(0.0148, 60.0)
                with self.assertRaisesRegex(CellError, "the gripper at 42.0 mm"):
                    rc.gripper_open()
                with self.assertRaisesRegex(CellError, "the gripper at 42.0 mm"):
                    rc.gripper_close()

                self.assertEqual(raw.calls, {"gripper_move": 1, "gripper_open": 1, "gripper_close": 1})
                self.assertEqual(rc.retries, 0)
                self.assertEqual(rc.reconnects, 0)

    def test_239_f2_every_non_ready_mode_halted_without_string_matching(self) -> None:
        # Yubo 05:38 F2 (MEDIUM): ANY mode != 'ready' (incl. 'freedrive', 'disabled', 'error', 'paused', 'unknown',
        # '', None, or non-dict state()) MUST refuse retry/resume fail-closed (never string-matching stop words!).
        bad_states: list[tuple[str, Any]] = [
            ("freedrive", _still_state(mode="freedrive")),
            ("disabled", _still_state(mode="disabled")),
            ("error", _still_state(mode="error")),
            ("paused", _still_state(mode="paused")),
            ("unknown", _still_state(mode="unknown")),
            ("empty_str", _still_state(mode="")),
            ("none_mode", _still_state(mode=None)),  # type: ignore[arg-type]
            ("non_dict_state", None),
        ]
        target = [0.24, 0.50, 0.25, 0.0, 1.0, 0.0, 0.0]

        for lbl, st_val in bad_states:
            for op, exc_cls, allow_unans in (
                ("move_l_unsent", Unreachable, False),
                ("move_j_unsent", Unreachable, False),
                ("gripper_unsent", Unreachable, False),
                ("move_l_unanswered_optin", NoAnswer, True),
                ("gripper_unanswered_optin", NoAnswer, True),
            ):
                with self.subTest(mode=lbl, op=op):
                    clk = _FakeClock()

                    class _NonReadyCell:
                        def __init__(self) -> None:
                            self.calls = 0

                        def state(self) -> Any:
                            return st_val

                        def stop(self) -> str:
                            return "stopped"

                        def gripper_stop(self) -> str:
                            return "stopped"

                        def move_l(self, pose, **_kw) -> str:
                            self.calls += 1
                            raise exc_cls("drop")

                        def move_j(self, joints, **_kw) -> str:
                            self.calls += 1
                            raise exc_cls("drop")

                        def gripper_move(self, width, force) -> dict[str, Any]:
                            self.calls += 1
                            raise exc_cls("drop")

                    raw = _NonReadyCell()
                    rc = ResilientCell(
                        raw,
                        allow_unanswered_move_resume=allow_unans,
                        sleep_fn=clk.sleep,
                        monotonic_fn=clk.monotonic,
                        poll_interval_s=0.1,
                        still_settle_s=0.1,
                    )
                    with self.assertRaisesRegex(RuntimeError, "not 'ready'"):
                        if op.startswith("move_l"):
                            rc.move_l(target)
                        elif op.startswith("move_j"):
                            rc.move_j([0.0] * 6)
                        else:
                            rc.gripper_move(0.05, 40.0)
                    self.assertEqual(raw.calls, 1)

    def test_239_low1_default_stop_sends_exactly_one_stop_no_retry_loop(self) -> None:
        # Yubo 05:38 Low (1): default cell.stop() on shutdown/abort MUST send ONE stop at 5 s timeout with NO retry
        # loop (never hang 30 s or 180 s on a lost cell), even when stop_event is set!
        self.assertEqual(DEFAULT_MAX_STOP_RETRIES, 0)
        for exc_cls in (Unreachable, NoAnswer, TimeoutError):
            for method in ("stop", "gripper_stop", "servo_stop", "jog_stop"):
                with self.subTest(method=method, exc=exc_cls.__name__):
                    clk = _FakeClock()
                    stop_ev = threading.Event()
                    stop_ev.set()

                    class _LostCell:
                        def __init__(self) -> None:
                            self.timeout_s = 30.0
                            self.move_timeout_s = 600.0
                            self.calls = 0
                            self.timeouts_seen: list[float] = []

                        def _fail_stop(self) -> str:
                            self.calls += 1
                            self.timeouts_seen.append(self.timeout_s)
                            raise exc_cls("cell lost on shutdown")

                        stop = _fail_stop
                        gripper_stop = _fail_stop
                        servo_stop = _fail_stop
                        jog_stop = _fail_stop

                    raw = _LostCell()
                    rc = wrap_resilient_cell(
                        raw, stop_event=stop_ev, sleep_fn=clk.sleep, monotonic_fn=clk.monotonic
                    )
                    with self.assertRaises(exc_cls):
                        getattr(rc, method)()
                    self.assertEqual(raw.calls, 1, f"{method} must send ONE stop with NO retry loop by default!")
                    self.assertEqual(raw.timeouts_seen, [5.0])
                    self.assertEqual(raw.timeout_s, 15.0)
                    self.assertEqual(clk.sleeps, [])
                    self.assertEqual(rc.telemetry()["stop_retries"], 0)

    def test_239_low2_default_never_auto_resumes_motion_on_noanswer_even_when_ready(self) -> None:
        # Yubo 05:38 Low (2): if monitor STOP kills move_l/move_j/gripper_* causing NoAnswer while reconnect sees
        # mode=='ready' (outage < 0.1 s), default ResilientCell MUST send 1 best-effort stop and NEVER auto-resume!
        self.assertFalse(DEFAULT_ALLOW_UNANSWERED_MOVE_RESUME)
        target = [0.24, 0.50, 0.25, 0.0, 1.0, 0.0, 0.0]

        for op in ("move_l", "move_j", "move_c", "gripper_move", "gripper_open", "gripper_close"):
            for exc_cls in (NoAnswer, TimeoutError, BrokenPipeError):
                with self.subTest(op=op, exc=exc_cls.__name__):
                    clk = _FakeClock()

                    class _MonitorKilledMotionCell:
                        def __init__(self) -> None:
                            self.timeout_s = 30.0
                            self.move_timeout_s = 600.0
                            self.op_calls = 0
                            self.stop_calls = 0
                            self.gstop_calls = 0
                            self.state_calls = 0

                        def state(self) -> dict[str, Any]:
                            self.state_calls += 1
                            return _still_state(mode="ready", moving=False)

                        def stop(self) -> str:
                            self.stop_calls += 1
                            return "stopped"

                        def gripper_stop(self) -> str:
                            self.gstop_calls += 1
                            return "stopped"

                        def move_l(self, pose, **_kw) -> str:
                            self.op_calls += 1
                            raise exc_cls("killed by monitor STOP")

                        def move_j(self, joints, **_kw) -> str:
                            self.op_calls += 1
                            raise exc_cls("killed by monitor STOP")

                        def move_c(self, via, pose, **_kw) -> str:
                            self.op_calls += 1
                            raise exc_cls("killed by monitor STOP")

                        def gripper_move(self, width, force) -> dict[str, Any]:
                            self.op_calls += 1
                            raise exc_cls("killed by monitor STOP")

                        def gripper_open(self) -> dict[str, Any]:
                            self.op_calls += 1
                            raise exc_cls("killed by monitor STOP")

                        def gripper_close(self) -> dict[str, Any]:
                            self.op_calls += 1
                            raise exc_cls("killed by monitor STOP")

                    raw = _MonitorKilledMotionCell()
                    rc = wrap_resilient_cell(raw, sleep_fn=clk.sleep, monotonic_fn=clk.monotonic)
                    self.assertFalse(rc.allow_unanswered_move_resume)
                    with self.assertRaisesRegex(RuntimeError, "refusing to auto-resume"):
                        if op == "move_l":
                            rc.move_l(target)
                        elif op == "move_j":
                            rc.move_j([0.0] * 6)
                        elif op == "move_c":
                            rc.move_c(target, target)
                        elif op == "gripper_move":
                            rc.gripper_move(0.0148, 60.0)
                        elif op == "gripper_open":
                            rc.gripper_open()
                        else:
                            rc.gripper_close()

                    self.assertEqual(raw.op_calls, 1, f"{op} MUST NEVER re-issue on {exc_cls.__name__}!")
                    self.assertEqual(rc.telemetry()["move_retries"], 0)
                    if op.startswith("gripper"):
                        self.assertEqual(raw.gstop_calls, 1)
                    else:
                        self.assertEqual(raw.stop_calls, 1)

    def test_239_optional_stop_latch_path_blocks_all_ops_except_stop(self) -> None:
        clk = _FakeClock()

        class _LatchTestCell:
            def __init__(self) -> None:
                self.timeout_s = 30.0
                self.move_calls = 0
                self.grip_calls = 0
                self.state_calls = 0
                self.stop_calls = 0
                self.gstop_calls = 0
                self.fail_first_move_unreach = False
                self.on_first_move_drop = None

            def state(self) -> dict[str, Any]:
                self.state_calls += 1
                return _still_state(mode="ready")

            def move_l(self, pose, **_kw) -> str:
                self.move_calls += 1
                if self.fail_first_move_unreach and self.move_calls == 1:
                    if callable(self.on_first_move_drop):
                        self.on_first_move_drop()
                    raise Unreachable("drop while monitor latches stop")
                return "ok"

            def gripper_move(self, width, force) -> dict[str, Any]:
                self.grip_calls += 1
                return {"width": width}

            def stop(self) -> str:
                self.stop_calls += 1
                return "stopped"

            def gripper_stop(self) -> str:
                self.gstop_calls += 1
                return "stopped"

        with tempfile.TemporaryDirectory() as td:
            latch = Path(td) / "monitor_stop.latch"
            raw = _LatchTestCell()
            # Default use_monitor_stop_latch=True resolves ~/.forgis/stop_latch (inactive when absent).
            self.assertTrue(DEFAULT_USE_MONITOR_STOP_LATCH)
            rc_default = ResilientCell(raw, sleep_fn=clk.sleep, monotonic_fn=clk.monotonic)
            self.assertTrue(rc_default.use_monitor_stop_latch)
            self.assertEqual(rc_default.stop_latch_path, Path.home() / ".forgis" / "stop_latch")
            self.assertFalse(rc_default.telemetry()["stop_latch_active"])

            # Explicit use_monitor_stop_latch=False disables the monitor stop latch completely (even if env is set).
            with mock.patch.dict(os.environ, {"FORGIS_STOP_LATCH": str(latch)}, clear=False):
                rc_none = ResilientCell(
                    raw,
                    use_monitor_stop_latch=False,
                    sleep_fn=clk.sleep,
                    monotonic_fn=clk.monotonic,
                )
                self.assertFalse(rc_none.use_monitor_stop_latch)
                self.assertIsNone(rc_none.stop_latch_path)
                self.assertFalse(rc_none.telemetry()["stop_latch_active"])

            # Empty string latch path rejected
            with self.assertRaises(ValueError):
                ResilientCell(raw, stop_latch_path="   ")

            start_wall = 1_700_000_100.0
            rc = wrap_resilient_cell(
                raw,
                stop_latch_path=latch,
                sleep_fn=clk.sleep,
                monotonic_fn=clk.monotonic,
                wall_time_fn=lambda: start_wall,
            )
            self.assertEqual(rc.stop_latch_path, latch)
            self.assertFalse(rc.telemetry()["stop_latch_active"])

            # Absent latch -> normal operations succeed
            self.assertEqual(rc.state()["mode"], "ready")
            self.assertEqual(rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0]), "ok")
            self.assertEqual(rc.gripper_move(0.05, 40.0)["width"], 0.05)

            # Monitor writes fresh latch timestamp (> start_time) -> EVERY non-stop op fails closed immediately!
            latch.write_text(f"{start_wall + 1.0:.6f}\n", encoding="utf-8")
            self.assertTrue(rc.telemetry()["stop_latch_active"])
            prev_counts = (raw.state_calls, raw.move_calls, raw.grip_calls)
            with self.assertRaisesRegex(StopRequested, "stop latch active"):
                rc.state()
            with self.assertRaisesRegex(StopRequested, "stop latch active"):
                rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
            with self.assertRaisesRegex(StopRequested, "stop latch active"):
                rc.gripper_move(0.05, 40.0)
            self.assertEqual((raw.state_calls, raw.move_calls, raw.grip_calls), prev_counts)

            # Stop commands MUST STILL execute even while stop latch is active!
            self.assertEqual(rc.stop(), "stopped")
            self.assertEqual(rc.gripper_stop(), "stopped")
            self.assertEqual(raw.stop_calls, 1)
            self.assertEqual(raw.gstop_calls, 1)

            # Latch written mid-Unreachable drop aborts unsent move retry before re-sending!
            latch.unlink()
            raw2 = _LatchTestCell()
            raw2.fail_first_move_unreach = True
            raw2.on_first_move_drop = lambda: latch.write_text(f"{start_wall + 2.0:.6f}\n", encoding="utf-8")
            rc2 = ResilientCell(
                raw2,
                stop_latch_path=latch,
                sleep_fn=clk.sleep,
                monotonic_fn=clk.monotonic,
                wall_time_fn=lambda: start_wall,
            )
            with self.assertRaises(StopRequested):
                rc2.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
            self.assertEqual(raw2.move_calls, 1)

    def test_259_wrapper_stop_latches_and_blocks_all_subsequent_moves_and_unreachable_retries(self) -> None:
        # #259 Fix (a): calling wrapper.stop() latches _stop_latched=True (and sets stop_event) BEFORE/REGARDLESS
        # of whether the RPC raises, blocking all subsequent moves/gripper/reads/retries while allowing stop*() calls!
        for stop_exc in (None, Unreachable("cell lost on stop"), CellError("arm fault")):
            with self.subTest(stop_exc=type(stop_exc).__name__ if stop_exc else "ok"):
                clk = _FakeClock()
                stop_ev = threading.Event()

                class _LatchOnStopCell:
                    def __init__(self) -> None:
                        self.timeout_s = 30.0
                        self.move_calls = 0
                        self.grip_calls = 0
                        self.state_calls = 0
                        self.servo_calls = 0
                        self.stop_calls = 0
                        self.gstop_calls = 0
                        self.sstop_calls = 0
                        self.jstop_calls = 0
                        self.other_calls = 0
                        self.record_stop_calls = 0

                    def state(self) -> dict[str, Any]:
                        self.state_calls += 1
                        return _still_state(mode="ready")

                    def move_l(self, pose, **_kw) -> str:
                        self.move_calls += 1
                        if self.move_calls == 1:
                            raise Unreachable("lost link before move")
                        return "ok"

                    def move_j(self, joints, **_kw) -> str:
                        self.move_calls += 1
                        return "ok"

                    def gripper_move(self, width, force) -> dict[str, Any]:
                        self.grip_calls += 1
                        return {"width": width}

                    def servo(self, times, positions) -> str:
                        self.servo_calls += 1
                        return "ok"

                    def jog_start(self, *_a, **_kw) -> str:
                        self.other_calls += 1
                        return "jogging"

                    def freedrive(self, *_a, **_kw) -> str:
                        self.other_calls += 1
                        return "freedrive"

                    def enable(self) -> str:
                        self.other_calls += 1
                        return "enabled"

                    def recover(self) -> str:
                        self.other_calls += 1
                        return "recovered"

                    def set_output(self, *_a, **_kw) -> str:
                        self.other_calls += 1
                        return "ok"

                    def record_stop(self) -> str:
                        self.record_stop_calls += 1
                        return "recording stopped"

                    def stop(self) -> str:
                        self.stop_calls += 1
                        if stop_exc is not None:
                            raise stop_exc
                        return "stopped"

                    def gripper_stop(self) -> str:
                        self.gstop_calls += 1
                        return "stopped"

                    def servo_stop(self) -> str:
                        self.sstop_calls += 1
                        return "stopped"

                    def jog_stop(self) -> str:
                        self.jstop_calls += 1
                        return "stopped"

                raw = _LatchOnStopCell()
                rc = ResilientCell(
                    raw,
                    max_move_retries=0,
                    stop_event=stop_ev,
                    sleep_fn=clk.sleep,
                    monotonic_fn=clk.monotonic,
                )
                # 1. Normal servo_stop() does NOT latch wrapper stop (Stage-1 chunk end -> Stage-2 move still works!)
                self.assertEqual(rc.servo_stop(), "stopped")
                self.assertFalse(rc.stop_latched)
                self.assertFalse(stop_ev.is_set())

                # 2. Unreachable move_l fails -> caller triggers wrapper.stop()!
                with self.assertRaises(Unreachable):
                    rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
                self.assertEqual(raw.move_calls, 1)

                if stop_exc is None:
                    self.assertEqual(rc.stop(), "stopped")
                else:
                    with self.assertRaises(type(stop_exc)):
                        rc.stop()

                # Wrapper MUST be latched and stop_event set even when stop() raised!
                self.assertTrue(rc.stop_latched)
                self.assertTrue(rc.telemetry()["wrapper_stop_latched"])
                self.assertTrue(rc.telemetry()["stop_latch_active"])
                self.assertTrue(stop_ev.is_set())

                # 3. EVERY subsequent move / gripper / read / servo / control method refuses with StopRequested (0 calls)!
                with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
                    rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
                with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
                    rc.move_j([0.0] * 6)
                with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
                    rc.gripper_move(0.05, 40.0)
                with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
                    rc.state()
                with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
                    rc.servo([0.1], [[0.0] * 6])
                with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
                    rc.jog_start()
                with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
                    rc.freedrive(True)
                with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
                    rc.enable()
                with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
                    rc.recover()
                with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
                    rc.set_output(0, True)
                self.assertEqual(raw.move_calls, 1)
                self.assertEqual(raw.grip_calls, 0)
                self.assertEqual(raw.state_calls, 0)
                self.assertEqual(raw.servo_calls, 0)
                self.assertEqual(raw.other_calls, 0)

                # 4. Stop & teardown methods (stop, gripper_stop, servo_stop, jog_stop, record_stop) STILL run while latched!
                if stop_exc is None:
                    self.assertEqual(rc.stop(), "stopped")
                else:
                    with self.assertRaises(type(stop_exc)):
                        rc.stop()
                self.assertEqual(rc.gripper_stop(), "stopped")
                self.assertEqual(rc.servo_stop(), "stopped")
                self.assertEqual(rc.jog_stop(), "stopped")
                self.assertEqual(rc.record_stop(), "recording stopped")
                self.assertEqual(raw.stop_calls, 2)
                self.assertEqual(raw.gstop_calls, 1)
                self.assertEqual(raw.sstop_calls, 2)
                self.assertEqual(raw.jstop_calls, 1)
                self.assertEqual(raw.record_stop_calls, 1)

        # 5. Mid-Unreachable reconnect retry aborted immediately when wrapper.stop() is called on another callback!
        clk2 = _FakeClock()

        class _MidRetryStopCell:
            def __init__(self) -> None:
                self.move_calls = 0
                self.stop_calls = 0
                self.wrapper: ResilientCell | None = None

            def move_l(self, pose, **_kw) -> str:
                self.move_calls += 1
                raise Unreachable("dropped before send")

            def state(self) -> dict[str, Any]:
                assert self.wrapper is not None
                self.wrapper.stop()
                return _still_state(mode="ready")

            def stop(self) -> str:
                self.stop_calls += 1
                return "stopped"

        raw_mr = _MidRetryStopCell()
        rc_mr = ResilientCell(raw_mr, sleep_fn=clk2.sleep, monotonic_fn=clk2.monotonic, poll_interval_s=0.1)
        raw_mr.wrapper = rc_mr
        with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
            rc_mr.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
        self.assertEqual(raw_mr.move_calls, 1)
        self.assertEqual(raw_mr.stop_calls, 1)

    def test_259_monitor_stop_latch_timestamp_stale_vs_fresh_env_override_and_mtime_fallback(self) -> None:
        # #259 Fix (b): align stop_latch with PR #53 (FORGIS_STOP_LATCH / ~/.forgis/stop_latch):
        #   - stale latch (ts <= start_time) ALLOWED
        #   - fresh latch (ts > start_time) HALTED
        #   - non-float / empty latch falls back to st_mtime > start_time
        #   - FORGIS_STOP_LATCH env override & use_monitor_stop_latch=True default ~/.forgis/stop_latch
        #   - non-FileNotFoundError OSError fails closed!
        clk = _FakeClock()
        start_wall = 1_700_000_500.0

        class _SimpleCell:
            def __init__(self) -> None:
                self.move_calls = 0
                self.stop_calls = 0
                self.other_calls = 0

            def state(self) -> dict[str, Any]:
                return _still_state(mode="ready")

            def move_l(self, pose, **_kw) -> str:
                self.move_calls += 1
                return "ok"

            def jog_start(self) -> str:
                self.other_calls += 1
                return "jogging"

            def freedrive(self, on: bool) -> str:
                self.other_calls += 1
                return "freedrive"

            def stop(self) -> str:
                self.stop_calls += 1
                return "stopped"

        with tempfile.TemporaryDirectory() as td:
            latch = Path(td) / "stop_latch"
            raw = _SimpleCell()

            # 1. Stale float timestamp (< start_time) -> ALLOWED!
            latch.write_text(f"{start_wall - 60.0:.6f}\n", encoding="utf-8")
            rc = ResilientCell(
                raw,
                stop_latch_path=latch,
                sleep_fn=clk.sleep,
                monotonic_fn=clk.monotonic,
                wall_time_fn=lambda: start_wall,
            )
            self.assertEqual(rc.start_time, start_wall)
            self.assertFalse(rc.stop_latched)
            self.assertEqual(rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0]), "ok")
            self.assertEqual(raw.move_calls, 1)

            # 2. Fresh float timestamp (>= start_time) -> HALTED immediately with StopRequested (incl. fallback callables)!
            latch.write_text(f"{start_wall + 0.05:.6f}\n", encoding="utf-8")
            self.assertTrue(rc.stop_latched)
            with self.assertRaisesRegex(StopRequested, "stop latch active"):
                rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
            with self.assertRaisesRegex(StopRequested, "stop latch active"):
                rc.jog_start()
            with self.assertRaisesRegex(StopRequested, "stop latch active"):
                rc.freedrive(True)
            self.assertEqual(raw.move_calls, 1)
            self.assertEqual(raw.other_calls, 0)

            # Sticky trip: removing or making the latch stale AFTER it tripped MUST keep wrapper halted!
            latch.unlink()
            self.assertTrue(rc.stop_latched)
            with self.assertRaisesRegex(StopRequested, "stop latch active"):
                rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])

            # 3. Non-float / empty / non-UTF-8 latch falls back to st_mtime: stale mtime ALLOWED, fresh mtime HALTED!
            for content_bytes in (b"", b"STOP\n", b"nan\n", b"\xff\xfe\x80\n"):
                with self.subTest(non_float_content=content_bytes):
                    latch.write_bytes(content_bytes)
                    os.utime(latch, (start_wall - 5.0, start_wall - 5.0))
                    rc_nf = ResilientCell(
                        raw,
                        stop_latch_path=latch,
                        sleep_fn=clk.sleep,
                        monotonic_fn=clk.monotonic,
                        wall_time_fn=lambda: start_wall,
                    )
                    self.assertFalse(rc_nf.stop_latched)
                    os.utime(latch, (start_wall + 5.0, start_wall + 5.0))
                    self.assertTrue(rc_nf.stop_latched)
                    with self.assertRaisesRegex(StopRequested, "stop latch active"):
                        rc_nf.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])

            # 4. FORGIS_STOP_LATCH env override (both default wrap_resilient_cell and explicit use_monitor_stop_latch=True)
            env_latch = Path(td) / "env_stop_latch"
            env_latch.write_text(f"{start_wall + 10.0:.6f}\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"FORGIS_STOP_LATCH": str(env_latch)}, clear=False):
                rc_env = wrap_resilient_cell(
                    raw,
                    sleep_fn=clk.sleep,
                    monotonic_fn=clk.monotonic,
                    wall_time_fn=lambda: start_wall,
                )
                self.assertEqual(rc_env.stop_latch_path, env_latch)
                self.assertTrue(rc_env.stop_latched)
                with self.assertRaisesRegex(StopRequested, "stop latch active"):
                    rc_env.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])

                rc_env2 = ResilientCell(
                    raw,
                    use_monitor_stop_latch=True,
                    sleep_fn=clk.sleep,
                    monotonic_fn=clk.monotonic,
                    wall_time_fn=lambda: start_wall,
                )
                self.assertEqual(rc_env2.stop_latch_path, env_latch)

            # 5. use_monitor_stop_latch=True (default) with FORGIS_STOP_LATCH unset resolves to ~/.forgis/stop_latch
            with mock.patch.dict(os.environ, {"FORGIS_STOP_LATCH": ""}, clear=False):
                rc_home = ResilientCell(
                    raw,
                    sleep_fn=clk.sleep,
                    monotonic_fn=clk.monotonic,
                    wall_time_fn=lambda: start_wall,
                )
                self.assertEqual(rc_home.stop_latch_path, Path.home() / ".forgis" / "stop_latch")

            # 6. Non-FileNotFoundError OSError (e.g. PermissionError) fails closed on a fresh wrapper!
            rc_perm = ResilientCell(
                raw,
                stop_latch_path=latch,
                sleep_fn=clk.sleep,
                monotonic_fn=clk.monotonic,
                wall_time_fn=lambda: start_wall,
            )
            with mock.patch.object(Path, "stat", side_effect=PermissionError("denied")):
                self.assertTrue(rc_perm.stop_latched)
                with self.assertRaisesRegex(StopRequested, "stop latch active"):
                    rc_perm.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])

            # 7. Even with fresh latch active, stop() still sends one stop cleanly!
            latch.write_text(f"{start_wall + 20.0:.6f}\n", encoding="utf-8")
            self.assertEqual(rc.stop(), "stopped")
            self.assertEqual(raw.stop_calls, 1)

    def test_328_latch_boundary_sticky_non_utf8_no_lock_io_wrap_preserve_and_env_isolation(self) -> None:
        clk = _FakeClock()
        wall_box = [1_700_001_000.0]

        class _CellStub:
            def __init__(self) -> None:
                self.timeout_s = 30.0
                self.move_timeout_s = 600.0
                self.moves = 0
                self.stops = 0

            def state(self) -> dict[str, Any]:
                return _still_state(mode="ready")

            def move_l(self, pose, **_kw) -> str:
                self.moves += 1
                return "ok"

            def stop(self) -> str:
                self.stops += 1
                return "stopped"

        with tempfile.TemporaryDirectory() as td:
            latch = Path(td) / "stop_latch"
            other_latch = Path(td) / "other_latch"
            raw = _CellStub()

            # 1. Exact >= boundary (matches PR #53): ts < start_time allowed, ts == start_time trips!
            latch.write_text(f"{wall_box[0] - 0.001:.6f}\n", encoding="utf-8")
            rc = ResilientCell(
                raw,
                stop_latch_path=latch,
                sleep_fn=clk.sleep,
                monotonic_fn=clk.monotonic,
                wall_time_fn=lambda: wall_box[0],
            )
            self.assertFalse(rc.stop_latched)
            self.assertEqual(rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0]), "ok")
            self.assertEqual(raw.moves, 1)

            latch.write_text(f"{wall_box[0]:.6f}\n", encoding="utf-8")
            self.assertTrue(rc.stop_latched)
            with self.assertRaisesRegex(StopRequested, "stop latch active"):
                rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
            self.assertEqual(raw.moves, 1)

            # 2. Sticky file-latch trip persists even after latch file is deleted, until clear_stop_latch()!
            latch.unlink()
            self.assertTrue(rc.stop_latched)
            tel = rc.telemetry()
            self.assertTrue(tel["stop_latch_active"])
            self.assertFalse(tel["wrapper_stop_latched"])
            with self.assertRaisesRegex(StopRequested, "stop latch active"):
                rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])
            self.assertEqual(raw.moves, 1)

            wall_box[0] += 10.0
            rc.clear_stop_latch()
            self.assertFalse(rc.stop_latched)
            self.assertEqual(rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0]), "ok")
            self.assertEqual(raw.moves, 2)

            # 3. Non-UTF-8 bytes fall back to st_mtime cleanly (including exact == boundary) without UnicodeDecodeError
            latch.write_bytes(b"\xff\xfe\x80\x81\x00invalid-utf8")
            os.utime(latch, (wall_box[0] - 2.0, wall_box[0] - 2.0))
            self.assertFalse(rc.stop_latched)
            self.assertEqual(rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0]), "ok")
            os.utime(latch, (wall_box[0], wall_box[0]))
            self.assertTrue(rc.stop_latched)
            with self.assertRaisesRegex(StopRequested, "stop latch active"):
                rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])

            # 4. No _lock held during stop_latch filesystem I/O (telemetry(), stop_latched, and state() checks)!
            latch.write_text(f"{wall_box[0] - 5.0:.6f}\n", encoding="utf-8")
            rc_io = ResilientCell(
                raw,
                stop_latch_path=latch,
                sleep_fn=clk.sleep,
                monotonic_fn=clk.monotonic,
                wall_time_fn=lambda: wall_box[0],
            )
            lock_free_observations: list[tuple[str, bool]] = []
            orig_stat = Path.stat
            orig_read_bytes = Path.read_bytes

            def _assert_lock_not_held(op: str) -> None:
                res: list[bool] = []

                def _probe() -> None:
                    acquired = rc_io._lock.acquire(blocking=False)
                    if acquired:
                        rc_io._lock.release()
                    res.append(acquired)

                t = threading.Thread(target=_probe)
                t.start()
                t.join(timeout=2.0)
                lock_free_observations.append((op, bool(res and res[0])))

            def _tracked_stat(self_p: Path, *a, **kw):
                if self_p == latch:
                    _assert_lock_not_held("stat")
                return orig_stat(self_p, *a, **kw)

            def _tracked_read_bytes(self_p: Path):
                if self_p == latch:
                    _assert_lock_not_held("read_bytes")
                return orig_read_bytes(self_p)

            with (
                mock.patch.object(Path, "stat", autospec=True, side_effect=_tracked_stat),
                mock.patch.object(Path, "read_bytes", autospec=True, side_effect=_tracked_read_bytes),
            ):
                self.assertFalse(rc_io.telemetry()["stop_latch_active"])
                self.assertFalse(rc_io.stop_latched)
                self.assertEqual(rc_io.state()["mode"], "ready")

            self.assertGreaterEqual(len(lock_free_observations), 6)
            for op, was_free in lock_free_observations:
                self.assertTrue(was_free, f"_lock was held during latch file {op}()!")

            # 5. wrap_resilient_cell(rc) preserves stop_latch_path, use_monitor_stop_latch, stop_event, and active latch!
            ev = threading.Event()
            rc_custom = ResilientCell(
                raw,
                stop_latch_path=latch,
                stop_event=ev,
                sleep_fn=clk.sleep,
                monotonic_fn=clk.monotonic,
                wall_time_fn=lambda: wall_box[0],
            )
            rc_rewrap = wrap_resilient_cell(rc_custom, timeout_s=11.0)
            self.assertIs(rc_rewrap.cell, raw)
            self.assertEqual(rc_rewrap.stop_latch_path, latch)
            self.assertIs(rc_rewrap._stop_event, ev)
            self.assertEqual(rc_rewrap.timeout_s, 11.0)

            # Preserves explicit use_monitor_stop_latch=False across re-wrap
            rc_disabled = ResilientCell(
                raw,
                use_monitor_stop_latch=False,
                sleep_fn=clk.sleep,
                monotonic_fn=clk.monotonic,
            )
            rc_disabled_rewrap = wrap_resilient_cell(rc_disabled, timeout_s=9.0)
            self.assertFalse(rc_disabled_rewrap.use_monitor_stop_latch)
            self.assertIsNone(rc_disabled_rewrap.stop_latch_path)

            # Explicit override on re-wrap still works
            rc_override = wrap_resilient_cell(rc_custom, stop_latch_path=other_latch)
            self.assertEqual(rc_override.stop_latch_path, other_latch)

            # Active wrapper stop() latch MUST NOT be cleared by re-wrapping!
            rc_custom.stop()
            rc_after_stop = wrap_resilient_cell(rc_custom)
            self.assertTrue(rc_after_stop.stop_latched)
            self.assertTrue(rc_after_stop.telemetry()["wrapper_stop_latched"])
            with self.assertRaisesRegex(StopRequested, "wrapper stop latched"):
                rc_after_stop.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])

            # Active sticky file latch MUST NOT be cleared by re-wrapping (even after file removed)!
            latch.write_text(f"{wall_box[0] + 5.0:.6f}\n", encoding="utf-8")
            rc_file = ResilientCell(
                raw,
                stop_latch_path=latch,
                sleep_fn=clk.sleep,
                monotonic_fn=clk.monotonic,
                wall_time_fn=lambda: wall_box[0],
            )
            self.assertTrue(rc_file.stop_latched)
            latch.unlink()
            rc_file_rewrap = wrap_resilient_cell(rc_file)
            self.assertTrue(rc_file_rewrap.stop_latched)
            with self.assertRaisesRegex(StopRequested, "stop latch active"):
                rc_file_rewrap.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0])

            # 6. Verify test harness isolation: FORGIS_STOP_LATCH is never leaked into TestResilientCell tests
            self.assertNotIn("FORGIS_STOP_LATCH", os.environ)

    @staticmethod
    def _wait_until(pred, *, timeout: float = 2.0, poll_s: float = 0.005) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if pred():
                return True
            time.sleep(poll_s)
        return bool(pred())

    def _wait_watcher_done(self, rc: ResilientCell, *, timeout: float = 2.0) -> None:
        ok = self._wait_until(
            lambda: (not rc._inflight_watcher_running)
            and (rc._inflight_watcher_thread is None or not rc._inflight_watcher_thread.is_alive()),
            timeout=timeout,
        )
        self.assertTrue(ok, "ResilientCell in-flight watcher thread did not exit cleanly!")

    def test_365_delayed_move_j_stopped_by_rc_stop_across_timing_offsets(self) -> None:
        # Reproduce Yubo's #365 race: move_j passes _check_not_stopped(), blocks in connect/POLLOUT,
        # rc.stop() fires while blocked, then move_j finally reaches the cell AFTER the initial stop().
        # Verify 0/N trials end with an unstopped moving arm across timing offsets & failing primary stop()!
        trials = [
            # (connect_delay_s, stop_delay_s, blocking_move, fail_first_stop)
            (0.06, 0.005, False, False),
            (0.08, 0.015, True, False),
            (0.12, 0.025, False, False),
            (0.16, 0.040, True, False),
            (0.22, 0.050, False, False),
            (0.28, 0.080, True, False),
            (0.18, 0.030, False, True),   # primary rc.stop() raises Unreachable!
            (0.24, 0.060, True, True),    # primary rc.stop() raises Unreachable + blocking move!
        ]
        for idx, (connect_delay_s, stop_delay_s, blocking_move, fail_first_stop) in enumerate(trials):
            with self.subTest(
                trial=idx,
                connect_delay_s=connect_delay_s,
                stop_delay_s=stop_delay_s,
                blocking_move=blocking_move,
                fail_first_stop=fail_first_stop,
            ):
                class _DelayedMoveCell:
                    def __init__(self) -> None:
                        self.lock = threading.Lock()
                        self.move_entered = threading.Event()
                        self.stop_ev = threading.Event()
                        self.arm_moving = False
                        self.events: list[tuple[float, str]] = []
                        self.stop_attempts = 0

                    def move_j(self, joints, **_kw) -> str:
                        self.move_entered.set()
                        # Simulate cell_api connect/POLLOUT wait before packet reaches cell
                        time.sleep(connect_delay_s)
                        with self.lock:
                            self.arm_moving = True
                            self.stop_ev.clear()
                            self.events.append((time.monotonic(), "move_j_delivered"))
                        if blocking_move:
                            if self.stop_ev.wait(timeout=1.5):
                                raise CellError("stopped by follow-up")
                        return "ok"

                    def stop(self) -> str:
                        with self.lock:
                            self.stop_attempts += 1
                            if fail_first_stop and self.stop_attempts == 1:
                                raise Unreachable("transient drop on initial stop")
                            self.arm_moving = False
                            self.events.append((time.monotonic(), "stop"))
                        self.stop_ev.set()
                        return "stopped"

                raw = _DelayedMoveCell()
                rc = ResilientCell(
                    raw,
                    inflight_poll_interval_s=0.02,
                    inflight_stop_interval_s=0.04,
                    max_move_retries=0,
                )
                move_err: list[BaseException] = []

                def _run_move() -> None:
                    try:
                        rc.move_j([0.0] * 6)
                    except BaseException as exc:
                        move_err.append(exc)

                mt = threading.Thread(target=_run_move, daemon=True)
                mt.start()
                self.assertTrue(raw.move_entered.wait(timeout=1.0))
                time.sleep(stop_delay_s)

                if fail_first_stop:
                    with self.assertRaises(Unreachable):
                        rc.stop()
                else:
                    self.assertEqual(rc.stop(), "stopped")

                mt.join(timeout=2.0)
                self.assertFalse(mt.is_alive())
                self._wait_watcher_done(rc, timeout=2.0)

                with raw.lock:
                    self.assertFalse(raw.arm_moving, f"Trial {idx}: arm left moving unstopped! events={raw.events}")
                    ev_names = [e[1] for e in raw.events]
                    self.assertIn("move_j_delivered", ev_names)
                    last_move_idx = max(i for i, name in enumerate(ev_names) if name == "move_j_delivered")
                    stops_after_move = [i for i, name in enumerate(ev_names) if name == "stop" and i > last_move_idx]
                    self.assertTrue(
                        stops_after_move,
                        f"Trial {idx}: no follow-up stop() landed AFTER late move_j! events={ev_names}",
                    )
                self.assertTrue(rc.stop_latched)

    def test_365_delayed_move_j_stopped_by_external_monitor_stop_latch_without_rc_stop(self) -> None:
        # External monitor writes stop_latch (controls.stop() simulation; rc.stop() is NEVER called!).
        # Covers BOTH short flight (< 50 ms poll tick, caught at exit) and long flight (> 50 ms poll tick).
        with tempfile.TemporaryDirectory() as td:
            for label, connect_delay_s, latch_delay_s, blocking_move in (
                ("short_lt_poll", 0.025, 0.005, False),
                ("medium_nonblocking", 0.16, 0.02, False),
                ("long_blocking", 0.22, 0.03, True),
            ):
                with self.subTest(case=label):
                    latch = Path(td) / f"stop_latch_{label}"
                    start_wall = 1_700_005_000.0

                    class _MonitorRaceCell:
                        def __init__(self) -> None:
                            self.lock = threading.Lock()
                            self.move_entered = threading.Event()
                            self.stop_ev = threading.Event()
                            self.arm_moving = False
                            self.events: list[str] = []

                        def move_j(self, joints, **_kw) -> str:
                            self.move_entered.set()
                            time.sleep(connect_delay_s)
                            with self.lock:
                                self.arm_moving = True
                                self.stop_ev.clear()
                                self.events.append("move_j_delivered")
                            if blocking_move:
                                if self.stop_ev.wait(timeout=1.5):
                                    raise CellError("stopped by monitor-latch watcher")
                            return "ok"

                        def stop(self) -> str:
                            with self.lock:
                                self.arm_moving = False
                                self.events.append("stop")
                            self.stop_ev.set()
                            return "stopped"

                    raw = _MonitorRaceCell()
                    rc = ResilientCell(
                        raw,
                        stop_latch_path=latch,
                        wall_time_fn=lambda: start_wall,
                        inflight_poll_interval_s=0.04,
                        inflight_stop_interval_s=0.05,
                        max_move_retries=0,
                    )

                    def _run_move() -> None:
                        try:
                            rc.move_j([0.0] * 6)
                        except BaseException:
                            pass

                    mt = threading.Thread(target=_run_move, daemon=True)
                    mt.start()
                    self.assertTrue(raw.move_entered.wait(timeout=1.0))
                    time.sleep(latch_delay_s)

                    # Simulate external monitor controls.stop(): writes stop_latch + sends early stop on its own cell
                    latch.write_text(f"{start_wall + 1.0:.6f}\n", encoding="utf-8")
                    raw.stop()  # early monitor stop while move_j is still blocked in POLLOUT!

                    mt.join(timeout=2.0)
                    self.assertFalse(mt.is_alive())
                    self._wait_watcher_done(rc, timeout=2.0)

                    with raw.lock:
                        self.assertFalse(raw.arm_moving, f"{label}: arm left moving! events={raw.events}")
                        last_move = max(i for i, name in enumerate(raw.events) if name == "move_j_delivered")
                        self.assertTrue(
                            any(name == "stop" and i > last_move for i, name in enumerate(raw.events)),
                            f"{label}: watcher missed post-delivery stop! events={raw.events}",
                        )
                    self.assertTrue(rc.stop_latched)

    def test_365_delayed_gripper_freedrive_jog_servo_targeted_followup_stops(self) -> None:
        # Verify targeted follow-up stops fire for gripper_move, freedrive(True), jog_start, and servo
        # even when underlying stop() raises!
        with tempfile.TemporaryDirectory() as td:
            for kind in ("gripper", "freedrive", "jog", "servo"):
                with self.subTest(kind=kind):
                    latch = Path(td) / f"latch_{kind}"
                    start_wall = 1_700_006_000.0

                    class _ActuatorCell:
                        def __init__(self) -> None:
                            self.lock = threading.Lock()
                            self.entered = threading.Event()
                            self.gripper_moving = False
                            self.freedrive_on = False
                            self.jogging = False
                            self.servoing = False
                            self.events: list[str] = []

                        def gripper_move(self, width, force) -> dict[str, Any]:
                            self.entered.set()
                            time.sleep(0.14)
                            with self.lock:
                                self.gripper_moving = True
                                self.events.append("gripper_move_delivered")
                            return {"width": width}

                        def freedrive(self, on: bool) -> str:
                            if on:
                                self.entered.set()
                                time.sleep(0.14)
                                with self.lock:
                                    self.freedrive_on = True
                                    self.events.append("freedrive_on_delivered")
                                return "on"
                            with self.lock:
                                self.freedrive_on = False
                                self.events.append("freedrive_off")
                            return "off"

                        def jog_start(self, *_a, **_kw) -> str:
                            self.entered.set()
                            time.sleep(0.14)
                            with self.lock:
                                self.jogging = True
                                self.events.append("jog_start_delivered")
                            return "jogging"

                        def servo(self, times, positions) -> str:
                            self.entered.set()
                            time.sleep(0.14)
                            with self.lock:
                                self.servoing = True
                                self.events.append("servo_delivered")
                            return "ok"

                        def stop(self) -> str:
                            with self.lock:
                                self.events.append("stop_err")
                            # Force stop() to fail so we also prove per-RPC try/except isolation!
                            raise Unreachable("arm stop blipped")

                        def gripper_stop(self) -> str:
                            with self.lock:
                                self.gripper_moving = False
                                self.events.append("gripper_stop")
                            return "stopped"

                        def jog_stop(self) -> str:
                            with self.lock:
                                self.jogging = False
                                self.events.append("jog_stop")
                            return "stopped"

                        def servo_stop(self) -> str:
                            with self.lock:
                                self.servoing = False
                                self.events.append("servo_stop")
                            return "stopped"

                    raw = _ActuatorCell()
                    rc = ResilientCell(
                        raw,
                        stop_latch_path=latch,
                        wall_time_fn=lambda: start_wall,
                        inflight_poll_interval_s=0.02,
                        inflight_stop_interval_s=0.04,
                    )

                    def _invoke() -> None:
                        try:
                            if kind == "gripper":
                                rc.gripper_move(0.05, 40.0)
                            elif kind == "freedrive":
                                rc.freedrive(True)
                            elif kind == "jog":
                                rc.jog_start()
                            else:
                                rc.servo([0.1], [[0.0] * 6])
                        except BaseException:
                            pass

                    mt = threading.Thread(target=_invoke, daemon=True)
                    mt.start()
                    self.assertTrue(raw.entered.wait(timeout=1.0))
                    time.sleep(0.02)

                    if kind == "freedrive":
                        # Test monitor latch path for freedrive(True)
                        latch.write_text(f"{start_wall + 1.0:.6f}\n", encoding="utf-8")
                    else:
                        with self.assertRaises(Unreachable):
                            rc.stop()

                    mt.join(timeout=2.0)
                    self.assertFalse(mt.is_alive())
                    self._wait_watcher_done(rc, timeout=2.0)

                    with raw.lock:
                        if kind == "gripper":
                            self.assertFalse(raw.gripper_moving, raw.events)
                            d_idx = raw.events.index("gripper_move_delivered")
                            self.assertTrue(any(e == "gripper_stop" for e in raw.events[d_idx + 1 :]), raw.events)
                        elif kind == "freedrive":
                            self.assertFalse(raw.freedrive_on, raw.events)
                            d_idx = raw.events.index("freedrive_on_delivered")
                            self.assertTrue(any(e == "freedrive_off" for e in raw.events[d_idx + 1 :]), raw.events)
                        elif kind == "jog":
                            self.assertFalse(raw.jogging, raw.events)
                            d_idx = raw.events.index("jog_start_delivered")
                            self.assertTrue(any(e == "jog_stop" for e in raw.events[d_idx + 1 :]), raw.events)
                        else:
                            self.assertFalse(raw.servoing, raw.events)
                            d_idx = raw.events.index("servo_delivered")
                            self.assertTrue(any(e == "servo_stop" for e in raw.events[d_idx + 1 :]), raw.events)

    def test_365_watcher_exits_cleanly_zero_leaked_threads_and_no_lock_deadlock(self) -> None:
        # 1. Normal unstopped move: watcher exits cleanly, 0 leaked threads, 0 spurious stop() calls!
        class _CleanCell:
            def __init__(self) -> None:
                self.stop_calls = 0
                self.entered = threading.Event()
                self.release = threading.Event()
                self.stop_seen_free_lock: list[bool] = []
                self.rc_ref: ResilientCell | None = None

            def move_l(self, pose, **_kw) -> str:
                self.entered.set()
                self.release.wait(timeout=2.0)
                return "ok"

            def stop(self) -> str:
                self.stop_calls += 1
                rc = self.rc_ref
                if rc is not None:
                    # Verify neither _lock nor _inflight_lock is held during follow-up stop()!
                    res: list[bool] = []

                    def _probe() -> None:
                        a1 = rc._lock.acquire(blocking=False)
                        if a1:
                            rc._lock.release()
                        a2 = rc._inflight_lock.acquire(blocking=False)
                        if a2:
                            rc._inflight_lock.release()
                        res.append(a1 and a2)

                    pt = threading.Thread(target=_probe)
                    pt.start()
                    pt.join(timeout=1.0)
                    self.stop_seen_free_lock.append(bool(res and res[0]))
                return "stopped"

        raw = _CleanCell()
        rc = ResilientCell(raw, inflight_poll_interval_s=0.02, inflight_stop_interval_s=0.03)
        raw.rc_ref = rc
        raw.release.set()

        self.assertEqual(rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0]), "ok")
        self._wait_watcher_done(rc, timeout=2.0)
        self.assertEqual(raw.stop_calls, 0)

        # 2. Stopped move: watcher calls stop() outside both _lock and _inflight_lock and exits cleanly!
        raw.release.clear()
        raw.entered.clear()
        mt = threading.Thread(target=lambda: rc.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0]), daemon=True)
        mt.start()
        self.assertTrue(raw.entered.wait(timeout=1.0))

        # Even if a caller holds _lock while watcher sends follow-up stop(), watcher never deadlocks!
        rc.stop()
        self.assertTrue(self._wait_until(lambda: raw.stop_calls >= 2, timeout=1.0))
        self.assertTrue(raw.stop_seen_free_lock and all(raw.stop_seen_free_lock))

        raw.release.set()
        mt.join(timeout=2.0)
        self._wait_watcher_done(rc, timeout=2.0)

        # 3. Watcher is strictly bounded by move_timeout_s even if a wedged motion never returns quickly!
        raw_wedged = _CleanCell()
        rc_bounded = ResilientCell(
            raw_wedged,
            move_timeout_s=0.12,
            inflight_poll_interval_s=0.02,
            inflight_stop_interval_s=0.03,
        )
        wt = threading.Thread(target=lambda: rc_bounded.move_l([0.24, 0.50, 0.25, 0, 1, 0, 0]), daemon=True)
        wt.start()
        self.assertTrue(raw_wedged.entered.wait(timeout=1.0))
        self._wait_watcher_done(rc_bounded, timeout=1.5)
        raw_wedged.release.set()
        wt.join(timeout=2.0)
        self._wait_watcher_done(rc_bounded, timeout=1.5)
        watcher_threads = [t for t in threading.enumerate() if t.name == "ResilientCell-inflight-watcher"]
        self.assertEqual(watcher_threads, [], f"Leaked watcher threads: {watcher_threads}")


if __name__ == "__main__":
    unittest.main()
