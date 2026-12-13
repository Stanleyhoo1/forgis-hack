"""Unit tests for forgis/run_status.py and scripts/pickrim_bench.py --run-status wiring.

All tests isolate FORGIS_RUN_STATUS, FORGIS_STOP_LATCH, FORGIS_PAUSE_LATCH, and
Path.home() to per-test temporary directories so real ~/.forgis files are never touched.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from forgis.run_status import (
    ENV_RUN_STATUS,
    RunStatusHeartbeat,
    resolve_run_status_path,
    write_json_atomic,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_PR62_INACTIVE_STATES = frozenset({"idle", "done", "stopped", "error"})
_PR62_STALE_S = 10.0
_PR62_MAX_FUTURE_S = 60.0


def _pr62_read_and_eval(path: Path) -> tuple[dict, str | None, bool]:
    """Mirror PR #62 forgis/monitor/controls.py read_run_status + active_runner_reason + runner_supports_pause."""
    raw = path.read_bytes().decode("utf-8")
    assert raw.strip(), "run_status.json must never be empty"
    data = json.loads(raw)
    assert isinstance(data, dict)
    ts = data.get("updated_at")
    assert isinstance(ts, (int, float)) and not isinstance(ts, bool) and math.isfinite(float(ts))
    now = time.time()
    assert float(ts) <= now + _PR62_MAX_FUTURE_S, "updated_at must not be >60 s in future"
    age_s = max(0.0, now - float(ts))
    stale = age_s > _PR62_STALE_S
    rs = {
        "present": True,
        "stale": stale,
        "age_s": age_s,
        "stale_s": age_s,
        "advisory": stale,
        "data": data,
        "error": None,
        "parse_error": None,
    }
    pause_supported = (not stale) and (data.get("pause_supported") is True)
    if stale:
        return rs, None, pause_supported
    runner = str(data.get("runner") or "external runner")
    active = data.get("active")
    stage = data.get("stage") if data.get("stage") is not None else data.get("state")
    stage_s = str(stage).strip().lower() if stage is not None else ""
    if active is True:
        return rs, f"external runner {runner!r} is active (stage={stage})", pause_supported
    if active is False:
        return rs, None, pause_supported
    if stage_s and stage_s not in _PR62_INACTIVE_STATES:
        return rs, f"external runner {runner!r} is active (stage={stage})", pause_supported
    return rs, None, pause_supported


class TestRunStatusHeartbeat(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="forgis-run-status-test-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)
        self.status_path = self.tmp_dir / "run_status.json"
        self.stop_latch_path = self.tmp_dir / "stop_latch"
        self.pause_latch_path = self.tmp_dir / "pause_after_cycle"
        self.fake_home = self.tmp_dir / "home"
        self.fake_home.mkdir(parents=True, exist_ok=True)

        env_patch = mock.patch.dict(
            os.environ,
            {
                ENV_RUN_STATUS: str(self.status_path),
                "FORGIS_STOP_LATCH": str(self.stop_latch_path),
                "FORGIS_PAUSE_LATCH": str(self.pause_latch_path),
            },
            clear=False,
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)

        home_patch = mock.patch.object(Path, "home", return_value=self.fake_home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def test_atomic_write_schema_and_updates(self) -> None:
        hb = RunStatusHeartbeat(
            runner="pickrim_bench",
            mode="kit",
            phase="starting",
            cycle=0,
            interval_s=2.0,
            path=self.status_path,
            extra={"bad_float": float("nan"), "inf_float": float("inf")},
        )
        hb.start()
        try:
            self.assertTrue(self.status_path.is_file())
            self.assertIsNone(hb.last_error)
            # No leftover temp files in directory
            leftovers = [p for p in self.tmp_dir.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

            data = json.loads(self.status_path.read_text(encoding="utf-8"))
            self.assertIs(data["active"], True)
            self.assertEqual(data["pid"], os.getpid())
            self.assertEqual(data["runner"], "pickrim_bench")
            self.assertEqual(data["mode"], "kit")
            self.assertEqual(data["phase"], "starting")
            self.assertEqual(data["stage"], "starting")
            self.assertEqual(data["state"], "running")
            self.assertEqual(data["cycle"], 0)
            self.assertIs(data["pause_supported"], False)
            self.assertIsNone(data["bad_float"])
            self.assertIsNone(data["inf_float"])
            self.assertLess(abs(time.time() - data["updated_at"]), 5.0)

            hb.update(phase="inspect", cycle=3, kit_progress="kit 2 rej 1")
            data2 = json.loads(self.status_path.read_text(encoding="utf-8"))
            self.assertIs(data2["active"], True)
            self.assertEqual(data2["phase"], "inspect")
            self.assertEqual(data2["stage"], "inspect")
            self.assertEqual(data2["cycle"], 3)
            self.assertEqual(data2["kit_progress"], "kit 2 rej 1")
        finally:
            hb.stop(reason="done", state="done")

        stopped = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertIs(stopped["active"], False)
        self.assertEqual(stopped["stage"], "done")
        self.assertEqual(stopped["state"], "done")
        self.assertEqual(stopped["phase"], "done")
        self.assertEqual(stopped["reason"], "done")
        self.assertEqual(stopped["cycle"], 3)

        # Updating after stop must never resurrect active=True
        hb.update(phase="survey", cycle=4)
        still_stopped = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertIs(still_stopped["active"], False)
        self.assertEqual(still_stopped["cycle"], 3)

    def test_background_heartbeat_advances_under_10s_and_halts_on_stop(self) -> None:
        hb = RunStatusHeartbeat(runner="pickrim_bench", mode="kit", interval_s=0.06, path=self.status_path)
        hb.start()
        try:
            t1 = json.loads(self.status_path.read_text(encoding="utf-8"))["updated_at"]
            time.sleep(0.22)
            d2 = json.loads(self.status_path.read_text(encoding="utf-8"))
            t2 = d2["updated_at"]
            self.assertGreater(t2, t1)
            self.assertLess(time.time() - t2, 1.0)
            self.assertIs(d2["active"], True)
        finally:
            hb.stop(reason="stopped")

        t_stop = json.loads(self.status_path.read_text(encoding="utf-8"))["updated_at"]
        time.sleep(0.18)
        after = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertIs(after["active"], False)
        self.assertEqual(after["updated_at"], t_stop)

    def test_context_manager_normal_exception_and_abort(self) -> None:
        # Normal exit -> done
        with RunStatusHeartbeat(runner="pickrim_bench", mode="kit", path=self.status_path) as hb:
            self.assertTrue(json.loads(self.status_path.read_text(encoding="utf-8"))["active"])
            hb.update(phase="grip", cycle=1)
        d = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertIs(d["active"], False)
        self.assertEqual(d["state"], "done")
        self.assertEqual(d["stage"], "done")
        self.assertEqual(d["reason"], "done")

        # RuntimeError -> error
        with self.assertRaises(RuntimeError):
            with RunStatusHeartbeat(runner="pickrim_bench", mode="kit", path=self.status_path):
                raise RuntimeError("move refused")
        d_err = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertIs(d_err["active"], False)
        self.assertEqual(d_err["state"], "error")
        self.assertEqual(d_err["stage"], "error")
        self.assertIn("RuntimeError: move refused", d_err["reason"])

        # KeyboardInterrupt -> stopped / ctrl_c
        with self.assertRaises(KeyboardInterrupt):
            with RunStatusHeartbeat(runner="pickrim_bench", mode="kit", path=self.status_path):
                raise KeyboardInterrupt()
        d_int = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertIs(d_int["active"], False)
        self.assertEqual(d_int["state"], "stopped")
        self.assertEqual(d_int["reason"], "ctrl_c")

        # BaseException subclass (like pickrim_bench.RunAborted) -> stopped / aborted
        class FakeRunAborted(BaseException):
            pass

        with self.assertRaises(FakeRunAborted):
            with RunStatusHeartbeat(runner="pickrim_bench", mode="kit", path=self.status_path):
                raise FakeRunAborted("STOP pressed")
        d_ab = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertIs(d_ab["active"], False)
        self.assertEqual(d_ab["state"], "stopped")
        self.assertIn("aborted", d_ab["reason"])

    def test_disabled_and_empty_env_never_write(self) -> None:
        # enabled=False
        hb_off = RunStatusHeartbeat(path=self.status_path, enabled=False)
        self.assertFalse(hb_off.enabled)
        with hb_off:
            hb_off.update(phase="survey", cycle=1)
        self.assertFalse(self.status_path.exists())

        # FORGIS_RUN_STATUS="" disables cleanly and never touches fake_home/.forgis
        with mock.patch.dict(os.environ, {ENV_RUN_STATUS: ""}, clear=False):
            self.assertIsNone(resolve_run_status_path())
            hb_empty = RunStatusHeartbeat(runner="pickrim_bench", mode="kit")
            self.assertFalse(hb_empty.enabled)
            with hb_empty:
                hb_empty.update(phase="survey", cycle=1)
        self.assertFalse((self.fake_home / ".forgis").exists())

        # Unset FORGIS_RUN_STATUS resolves to Path.home() / ".forgis" / "run_status.json"
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_RUN_STATUS, None)
            resolved = resolve_run_status_path()
            self.assertEqual(resolved, self.fake_home / ".forgis" / "run_status.json")

    def test_unwritable_path_is_non_fatal(self) -> None:
        # Create a regular file so using it as parent dir fails with NotADirectoryError / FileExistsError
        blocker = self.tmp_dir / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")
        bad_path = blocker / "run_status.json"

        with RunStatusHeartbeat(runner="pickrim_bench", mode="kit", interval_s=0.05, path=bad_path) as hb:
            self.assertIsNotNone(hb.last_error)
            hb.update(phase="survey", cycle=1)
            self.assertIsNotNone(hb.last_error)
        self.assertIsNotNone(hb.last_error)

    def test_concurrent_stop_never_resurrects_active(self) -> None:
        for i in range(8):
            p = self.tmp_dir / f"race_{i}.json"
            hb = RunStatusHeartbeat(runner="pickrim_bench", mode="kit", interval_s=0.05, path=p)
            hb.start()
            stop_spam = threading.Event()

            def _spam() -> None:
                c = 0
                while not stop_spam.is_set():
                    c += 1
                    hb.update(phase="survey", cycle=c)

            t = threading.Thread(target=_spam, daemon=True)
            t.start()
            time.sleep(0.08)
            hb.stop(reason="done", state="done")
            stop_spam.set()
            t.join(timeout=1.0)
            time.sleep(0.08)
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertIs(data["active"], False)
            self.assertEqual(data["state"], "done")
            leftovers = [f for f in self.tmp_dir.iterdir() if f.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_monitor_controls_interlock_compatibility(self) -> None:
        """Verify active heartbeat blocks dashboard motion and __exit__ unlocks immediately."""
        import forgis.monitor.controls as controls

        has_pr62 = hasattr(controls, "read_run_status") and hasattr(controls, "active_runner_reason")

        def _check_interlock(expect_blocked: bool) -> None:
            rs, reason, pause_ok = _pr62_read_and_eval(self.status_path)
            self.assertTrue(rs["present"])
            self.assertFalse(rs["stale"])
            self.assertFalse(pause_ok)
            if expect_blocked:
                self.assertIsNotNone(reason)
                self.assertIn("pickrim_bench", reason)
            else:
                self.assertIsNone(reason)

            if has_pr62:
                with mock.patch.object(controls, "RUN_STATUS_PATH", self.status_path):
                    live_rs = controls.read_run_status()
                    self.assertTrue(live_rs["present"])
                    self.assertFalse(live_rs["stale"])
                    self.assertIsNone(live_rs.get("parse_error"))
                    self.assertIsNone(live_rs.get("error"))
                    self.assertFalse(controls.runner_supports_pause(live_rs))

                    fake_hub = SimpleNamespace(
                        state_hz=10.0,
                        snapshot=(
                            {
                                "reachable": True,
                                "staleness": {"stale": False},
                                "t": time.time(),
                                "state": {"mode": "ready", "moving": False},
                            },
                            1,
                        ),
                    )
                    err = controls.precondition(fake_hub, "go_home")
                    if expect_blocked:
                        self.assertIsNotNone(err)
                        self.assertIn("pickrim_bench", err)
                    else:
                        self.assertIsNone(err)

        with RunStatusHeartbeat(runner="pickrim_bench", mode="kit", phase="survey", cycle=1, path=self.status_path):
            _check_interlock(expect_blocked=True)
        _check_interlock(expect_blocked=False)

    def test_write_json_atomic_replaces_existing_file(self) -> None:
        write_json_atomic(self.status_path, {"active": True, "cycle": 1, "updated_at": time.time()})
        write_json_atomic(self.status_path, {"active": False, "cycle": 2, "updated_at": time.time()})
        d = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertIs(d["active"], False)
        self.assertEqual(d["cycle"], 2)


class TestPickrimBenchRunStatusWiring(unittest.TestCase):
    """Verify scripts/pickrim_bench.py defaults OFF and writes/clears cleanly with --run-status."""

    @classmethod
    def setUpClass(cls) -> None:
        scripts_dir = str(REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        cls.pb = importlib.import_module("pickrim_bench")

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="forgis-bench-rs-test-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)
        self.status_path = self.tmp_dir / "run_status.json"
        self.stop_latch_path = self.tmp_dir / "stop_latch"
        self.fake_home = self.tmp_dir / "home"
        self.fake_home.mkdir(parents=True, exist_ok=True)

        env_patch = mock.patch.dict(
            os.environ,
            {
                ENV_RUN_STATUS: str(self.status_path),
                "FORGIS_STOP_LATCH": str(self.stop_latch_path),
                "CELL_HOST": "stub",
                "CELL_TOKEN": "stub",
                "FORGIS_DEFECT_MODEL": "",
            },
            clear=False,
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)

        home_patch = mock.patch.object(Path, "home", return_value=self.fake_home)
        home_patch.start()
        self.addCleanup(home_patch.stop)

    def _run_bench_main(self, argv: list[str], kit_cycle_fn) -> int:
        pb = self.pb
        sb = SimpleNamespace(x_min=0.116, x_max=0.347, y_min=0.423, y_max=0.755, wall_top_z_m=0.101)

        class StubRunner:
            def __init__(self, **kw):
                self.floor = SimpleNamespace(source_bin=sb, z_at=lambda x, y: -0.0165)
                self.check_bin_wall_clearance = lambda *a, **k: (True, "")
                self.finger_pad_margin_m = 0.005

            def safe_release_z_m(self, *a):
                return 0.2

            def _require_live_calibration(self):
                return None

        cell = SimpleNamespace(
            halted=None,
            start_watch=lambda: None,
            stop_once=lambda: "stopped",
            state=lambda: {"mode": "ready"},
            jog_status=lambda: {"on": False},
        )
        saved_globals = {
            g: getattr(pb, g)
            for g in (
                "AUTO", "RIM_WALL", "GRIP", "SQUEEZE_MM", "GRIP_FORCE_N", "KIT_MARGIN",
                "SQUEEZE_SHORT_MM", "GRIP_FORCE_SHORT_N", "USE_FASTSAM", "CAM1_WALL_M",
                "GRASP_LOWER_M", "OUTER_REACH_M", "RUN_STATUS",
            )
        }
        try:
            with (
                mock.patch.dict(sys.modules, {"cell_api": SimpleNamespace(Cell=lambda *a, **k: object())}),
                mock.patch.object(pb, "load_dotenv", lambda *a, **k: None),
                mock.patch.object(pb, "ResilientCell", lambda *a, **k: cell),
                mock.patch.object(pb, "FallbackPolicyRunner", StubRunner),
                mock.patch.object(pb, "kit_cycle", kit_cycle_fn),
                mock.patch.object(pb.sys, "argv", argv),
            ):
                return pb.main()
        finally:
            for g, v in saved_globals.items():
                setattr(pb, g, v)

    def test_default_cli_without_run_status_writes_zero_files(self) -> None:
        seen_active = []

        def fake_cycle(cell, runner, stop, args, n):
            seen_active.append((self.pb.RUN_STATUS, self.status_path.exists()))
            self.pb._mark("survey")
            return True

        rc = self._run_bench_main(["pickrim_bench.py", "--mode", "kit", "--repeat", "1"], fake_cycle)
        self.assertEqual(rc, 0)
        self.assertEqual(seen_active, [(None, False)])
        self.assertFalse(self.status_path.exists())
        self.assertFalse((self.fake_home / ".forgis").exists())
        self.assertIsNone(self.pb.RUN_STATUS)

    def test_opt_in_run_status_writes_updates_and_clears_on_done(self) -> None:
        observed: dict = {}

        def fake_cycle(cell, runner, stop, args, n):
            self.pb.CYCLE_T.update(t0=time.time(), last=time.time(), phases={})
            self.pb._mark("inspect")
            observed["mid"] = json.loads(self.status_path.read_text(encoding="utf-8"))
            return True

        rc = self._run_bench_main(["pickrim_bench.py", "--mode", "kit", "--repeat", "1", "--run-status"], fake_cycle)
        self.assertEqual(rc, 0)
        self.assertIsNone(self.pb.RUN_STATUS)

        mid = observed["mid"]
        self.assertIs(mid["active"], True)
        self.assertEqual(mid["runner"], "pickrim_bench")
        self.assertEqual(mid["mode"], "kit")
        self.assertEqual(mid["cycle"], 1)
        self.assertEqual(mid["phase"], "inspect")
        self.assertEqual(mid["stage"], "inspect")
        self.assertIs(mid["pause_supported"], False)

        after = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertIs(after["active"], False)
        self.assertEqual(after["stage"], "done")
        self.assertEqual(after["state"], "done")
        self.assertEqual(after["reason"], "done")
        _, reason, pause_ok = _pr62_read_and_eval(self.status_path)
        self.assertIsNone(reason)
        self.assertFalse(pause_ok)

    def test_opt_in_run_status_clears_on_run_aborted(self) -> None:
        def aborting_cycle(cell, runner, stop, args, n):
            self.assertTrue(json.loads(self.status_path.read_text(encoding="utf-8"))["active"])
            raise self.pb.RunAborted("STOP pressed in cell monitor")

        rc = self._run_bench_main(
            ["pickrim_bench.py", "--mode", "kit", "--repeat", "1", "--run-status"],
            aborting_cycle,
        )
        self.assertEqual(rc, 1)
        self.assertIsNone(self.pb.RUN_STATUS)
        after = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertIs(after["active"], False)
        self.assertEqual(after["stage"], "stopped")
        self.assertEqual(after["state"], "stopped")
        self.assertIn("aborted", after["reason"])

    def test_cli_refusal_never_writes_run_status(self) -> None:
        rc = self._run_bench_main(
            ["pickrim_bench.py", "--mode", "pick", "--run-status"],
            lambda *a, **k: self.fail("must not run cycle on CLI refusal"),
        )
        self.assertEqual(rc, 1)
        self.assertFalse(self.status_path.exists())


if __name__ == "__main__":
    unittest.main()
