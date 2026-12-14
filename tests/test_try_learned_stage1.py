"""scripts/try_learned_stage1.py against the timed fake cell: dry run sends nothing; a live trial runs only the learned
loop (no pause ending), records the result, and a stop ends it at once."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import try_learned_stage1 as trial  # noqa: E402
from test_stop_and_go import TimedServoCell, creeping_policy  # noqa: E402

FK_OK = lambda p, current=None, times=None: (True, "ok")  # noqa: E731


def _patch_fk(test: unittest.TestCase) -> None:
    import forgis.orchestrator as orch

    real = orch._load_forgis_fk_checker
    orch._load_forgis_fk_checker = lambda: FK_OK
    test.addCleanup(setattr, orch, "_load_forgis_fk_checker", real)


class TrialTest(unittest.TestCase):
    def setUp(self) -> None:
        _patch_fk(self)

    def test_refuses_unless_ready(self) -> None:
        cell = TimedServoCell()
        cell.mode = "disabled"
        with self.assertRaises(SystemExit):
            trial.run_trial(cell, cell, creeping_policy(), "blue", 0.2, cam_cells={"cam1": cell, "cam2": cell},
                            from_here=True, camera_views={}, say=lambda *_: None)

    def test_dry_run_sends_no_servo(self) -> None:
        cell = TimedServoCell()
        with tempfile.TemporaryDirectory() as d:
            rec = trial.run_trial(cell, cell, creeping_policy(), "blue", 0.6, cam_cells={"cam1": cell, "cam2": cell},
                                  dry_run=True, out_dir=Path(d), camera_views={}, say=lambda *_: None)
            self.assertTrue(rec["dry_run"])
            self.assertEqual(cell.batches, [])
            self.assertNotIn("servo_start", cell.events)
            line = json.loads((Path(d) / "trials.jsonl").read_text().splitlines()[-1])
            self.assertEqual(line["colour"], "blue")
            self.assertTrue((Path(d) / line["cam2"]).exists())
        with self.assertRaises(RuntimeError):
            trial.DryRunServo(cell).move_j([0] * 6)

    def test_live_runs_to_the_timeout_without_ending_on_a_pause(self) -> None:
        cell = TimedServoCell()
        calls = {"n": 0}

        def move_then_hold(obs, _p):  # moves for a while, then stands still: must NOT end the trial early
            calls["n"] += 1
            q = np.asarray(obs["position"], dtype=float)
            out = np.repeat(q[None, :], 16, axis=0)
            if calls["n"] < 3:
                out[:, 0] += np.arange(1, 17) * 0.004
            return out, 0.0

        t = time.monotonic()
        rec = trial.run_trial(cell, cell, move_then_hold, "black", 1.0, cam_cells={"cam1": cell, "cam2": cell},
                              from_here=True, camera_views={}, say=lambda *_: None)
        self.assertEqual(rec["error_kind"], "timeout")
        self.assertGreaterEqual(time.monotonic() - t, 1.0)
        self.assertTrue(cell.batches)
        self.assertEqual(cell.state()["mode"], "ready")  # the servo was ended afterwards

    def test_stop_event_ends_it(self) -> None:
        cell = TimedServoCell()
        stop = threading.Event()
        threading.Timer(0.3, stop.set).start()
        t = time.monotonic()
        rec = trial.run_trial(cell, cell, creeping_policy(), "beige", 30.0, cam_cells={"cam1": cell, "cam2": cell},
                              from_here=True, stop_event=stop, camera_views={}, say=lambda *_: None)
        self.assertEqual(rec["error_kind"], "stopped")
        self.assertLess(time.monotonic() - t, 2.0)


if __name__ == "__main__":
    unittest.main()


def test_a_dry_run_never_sends_a_stop_to_the_cell():
    """2026-12-12: a dry run's arm_moved check sent a real servo_stop/stop through the E-STOP connection and ended a
    live trial running at the same time. Dry-run stops are printed only."""
    import importlib
    import sys as _sys
    from pathlib import Path as _P

    _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "scripts"))
    mod = importlib.import_module("try_learned_stage1")
    sent = []

    class Real:
        def __getattr__(self, name):
            return lambda *a, **k: sent.append(name)

    stops = mod.DryRunStops()
    for name in ("servo_stop", "stop", "gripper_stop"):
        assert getattr(stops, name)() == "dry run"
    proxy = mod.DryRunServo(Real())
    proxy.stop()
    proxy.gripper_stop()
    proxy.servo_stop()
    proxy.servo_start()
    assert sent == [], sent


def test_exit_code_is_zero_only_for_a_normal_ending():
    """run_opening.sh moves the arm again only on exit 0: a STOP latch, E-STOP, fence refusal or Ctrl-C must not."""
    for kind in (None, "", "timeout"):
        assert trial.exit_code_for({"error_kind": kind}) == 0
    for kind in ("stop_latch", "estopped", "arm_moved", "speed_violation", "fk_violation", "wall_violation",
                 "invalid_policy_output", "stopped", "protective_stop", "servo_ended", "error"):
        assert trial.exit_code_for({"error_kind": kind}) == 3
    assert trial.exit_code_for(None) == 3
