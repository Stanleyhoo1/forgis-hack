"""Tests for the read-only presenter view (forgis/present.py, GET /present on the operator UI server)."""

from __future__ import annotations

import json
import re
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgis.inspector import MockInspector  # noqa: E402
from forgis.orchestrator import DryRunPolicyRunner, KittingOrchestrator, LiveCellPolicyRunner  # noqa: E402
from forgis.present import PRESENT_HTML  # noqa: E402
from forgis.ui import DASHBOARD_HTML, start_server  # noqa: E402


class _CountingCell:
    """Just enough of a Cell for capture_frame: counts image() calls."""

    def __init__(self) -> None:
        self.calls = 0

    def image(self, camera: str) -> bytes:
        self.calls += 1
        return b"\xff\xd8" + camera.encode() + b"\xff\xd9"


class SharedUiFramesTest(unittest.TestCase):
    def test_tabs_share_one_fetch_per_camera_per_interval(self) -> None:
        cell = _CountingCell()
        runner = LiveCellPolicyRunner(cell=cell, cam_cells={}, fk_checker=lambda *a: (True, ""))
        frames = [runner.capture_frame("cam2") for _ in range(6)]  # console + presenter + more tabs, same second
        self.assertEqual(cell.calls, 1)
        self.assertTrue(all(f == frames[0] and f for f in frames))
        runner._cached_at["cam2"] -= runner.UI_FRAME_MIN_INTERVAL_S  # a second later: one new fetch
        runner.capture_frame("cam2")
        self.assertEqual(cell.calls, 2)
        runner.capture_frame("cam1")  # each camera has its own budget
        self.assertEqual(cell.calls, 3)


class NoDemoTimerTest(unittest.TestCase):
    def test_runs_do_not_start_a_demo_clock(self) -> None:
        # The 10-minute timer was dropped: the console shows none, and a run must not start the clock. Otherwise the
        # gate's short-clock SKIP would switch on ~9 minutes into a session, with no button left to reset it.
        orch = KittingOrchestrator(runner=DryRunPolicyRunner(step_delay_s=0.01), inspector=MockInspector(delay_s=0.0))
        self.assertTrue(orch.start())
        orch.wait(timeout=5.0)
        self.assertFalse(orch.snapshot()["demo_timer_active"])
        self.assertGreaterEqual(orch.demo_remaining_s(), orch.short_clock_s)
        for timer_bit in ("demoClock", "Reset Clock", "/api/demo_timer"):
            self.assertNotIn(timer_bit, DASHBOARD_HTML)


class PresenterViewTest(unittest.TestCase):
    def test_page_is_read_only(self) -> None:
        # The presenter view must never move the robot: no POSTs, no control endpoints.
        self.assertNotRegex(PRESENT_HTML, r"method\s*:\s*['\"]POST")
        for control in ("/api/start", "/api/stop", "/api/estop", "/api/home", "/api/reset", "/api/instruction",
                        "/api/stage_modes", "/api/confirm_recovery", "/api/demo_timer"):
            self.assertNotIn(control, PRESENT_HTML)

    def test_page_only_uses_endpoints_the_server_has(self) -> None:
        paths = set(re.findall(r"['\"`](/api/[a-z0-9_/.]+)", PRESENT_HTML))
        self.assertEqual(paths, {"/api/state", "/api/camera/cam1.jpg", "/api/camera/cam2.jpg",
                                 "/api/camera/cam1_policy.jpg", "/api/block_crop/"})

    def test_served_next_to_the_console_and_renders_a_full_run(self) -> None:
        orch = KittingOrchestrator(runner=DryRunPolicyRunner(step_delay_s=0.01), inspector=MockInspector(delay_s=0.0))
        server, _ = start_server(orch, host="127.0.0.1", port=0)
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urllib.request.urlopen(f"{base}/present", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertIn("text/html", r.headers["Content-Type"])
                self.assertIn("SWITCHGEAR KITTING", r.read().decode())
            with urllib.request.urlopen(f"{base}/", timeout=5) as r:  # the operator console is unchanged
                self.assertIn("Operator Console", r.read().decode())
            urllib.request.urlopen(urllib.request.Request(f"{base}/api/start", data=b"{}", method="POST"), timeout=5)
            orch.wait(timeout=5.0)
            with urllib.request.urlopen(f"{base}/api/state", timeout=5) as r:
                st = json.loads(r.read())
            # The keys the presenter view reads must exist in the state it polls.
            for key in ("stage", "stage1_mode", "stage2_mode", "active_prompt", "active_stage_source", "estopped",
                        "status_message", "pipeline_status", "kit"):
                self.assertIn(key, st)
            kit = st["kit"]
            for key in ("instruction", "placed", "placed_total", "target_total", "remaining", "rejected", "skipped",
                        "tries", "successful_tries", "history"):
                self.assertIn(key, kit)
            event = kit["history"][0]
            for key in ("seq", "decision", "reason", "has_crop", "verdict"):
                self.assertIn(key, event)
            for key in ("color", "face", "intact", "confidence", "anomaly_score", "anomaly_threshold", "outline_ok"):
                self.assertIn(key, event["verdict"])
        finally:
            server.shutdown()
            server.server_close()


class PolicyViewTileTest(unittest.TestCase):
    def test_ui_shows_exactly_what_the_policy_is_fed(self) -> None:
        import cv2
        import numpy as np

        from forgis.camera_view import apply_view, load_views
        from forgis.orchestrator import _as_recorded

        scene = np.zeros((768, 1024, 3), np.uint8)  # an upright 1024x768 frame with distinct quadrants
        scene[:384, :512], scene[:384, 512:], scene[384:, :512], scene[384:, 512:] = (200, 40, 40), (40, 200, 40), \
            (40, 40, 200), (220, 220, 40)
        upright = cv2.imencode(".jpg", scene, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        live = LiveCellPolicyRunner(cell=object(), cam_cells={}, fk_checker=lambda *a: (True, ""))
        live.capture_frame = lambda camera, flip_180=False, force_fresh=False: upright  # the UI's shared frame
        orch = KittingOrchestrator(runner=live, inspector=MockInspector(delay_s=0.0))
        server, _ = start_server(orch, host="127.0.0.1", port=0)
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/api/camera/cam1_policy.jpg"
            with urllib.request.urlopen(url, timeout=5) as r:
                self.assertEqual(r.headers["Content-Type"], "image/jpeg")
                shown = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
        finally:
            server.shutdown()
            server.server_close()
        decoded = cv2.imdecode(np.frombuffer(upright, np.uint8), cv2.IMREAD_COLOR)
        fed = live._policy_image("cam1", _as_recorded(decoded, 640, 480))  # what _observe_for_policy gives GR00T
        self.assertEqual(shown.shape, fed.shape)
        self.assertLess(np.abs(shown.astype(int) - fed.astype(int)).mean(), 3.0)  # only the UI's JPEG encode
        uncropped = _as_recorded(decoded, 640, 480)
        self.assertGreater(np.abs(shown.astype(int) - uncropped.astype(int)).mean(), 20.0)
        self.assertTrue(np.array_equal(fed, apply_view(uncropped, load_views()["cam1"])))


if __name__ == "__main__":
    unittest.main()
