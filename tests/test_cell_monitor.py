"""Cell monitor tests — all against FakeCell / offline data, never the real cell.

  venv/bin/python -m unittest tests.test_cell_monitor -v
"""

from __future__ import annotations

import glob
import http.client as http_client
import json
import math
import threading
import time
import unittest
from pathlib import Path

from forgis.monitor.fake_cell import FakeCell
from forgis.monitor.hub import CellHub
from forgis.monitor.kinematics import fk_tcp, pose_error
from forgis.monitor.server import MonitorServer

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = sorted(glob.glob(str(ROOT / "data/calibration/cam2_run1/sample_*.json")))


def req(port, method, path, body=None, headers=None):
    c = http_client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=json.dumps(body) if body is not None else None,
              headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def wait_reachable(hub, timeout=3.0):
    """Motion is refused until the first fresh snapshot: wait for it."""
    t0 = time.monotonic()
    while not hub.snapshot[0].get("reachable") and time.monotonic() - t0 < timeout:
        time.sleep(0.02)


def post(port, path, body=None, monitor=True):
    h = {"Content-Type": "application/json"}
    if monitor:
        h["X-Monitor"] = "1"
    return req(port, "POST", path, body or {}, h)


class SSEClient:
    """Opens /events and reads until closed; counts snapshot events."""

    def __init__(self, port, key=None):
        self.conn = http_client.HTTPConnection("127.0.0.1", port, timeout=30)
        self.events = 0
        self.data = b""
        path = "/events" + (f"?key={key}" if key else "")
        self.conn.request("GET", path, headers={"X-Monitor": "1"})
        self.resp = self.conn.getresponse()
        self.alive = True
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            while self.alive:
                chunk = self.resp.read1(4096)
                if not chunk:
                    break
                self.data += chunk
                self.events += chunk.count(b"event: snapshot")
        except Exception:
            pass

    def close(self):
        self.alive = False
        try:
            self.conn.close()
        except Exception:
            pass


class ServerFixture:
    def __init__(self, fake=None, lan=False, allow_motion=True, **hubkw):
        self.fake = fake or FakeCell()
        hubkw.setdefault("state_hz", 10)
        self.hub = CellHub(self.fake, self.fake, self.fake,
                           allow_motion=allow_motion, **hubkw)
        self.hub.start()
        self.server = MonitorServer(self.hub, port=0, lan=lan)
        self.server.start_background()
        self.port = self.server.port

    def close(self):
        self.hub.close()
        self.server.httpd.shutdown()
        self.server.httpd.server_close()


class TestFK(unittest.TestCase):
    def test_fk_vs_recorded_samples(self):
        self.assertTrue(SAMPLES, "no calibration samples found")
        errs = []
        for f in SAMPLES:
            d = json.load(open(f))
            errs.append(pose_error(fk_tcp(d["joints"]), d["tcp_pose"]))
        mm = max(e[0] for e in errs)
        deg = max(e[1] for e in errs)
        mean_mm = sum(e[0] for e in errs) / len(errs)
        mean_deg = sum(e[1] for e in errs) / len(errs)
        print(f"\nFK over {len(errs)} samples: max {mm:.4f} mm / {deg:.4f} deg, "
              f"mean {mean_mm:.4f} mm / {mean_deg:.4f} deg")
        self.assertLess(mm, 1.0)
        self.assertLess(deg, 0.1)


class TestStopLatency(unittest.TestCase):
    def _run_stop(self, with_load=False):
        fake = FakeCell()
        fake.move_duration = 5.0
        if with_load:
            fake.image_sleep = 3.0
        fx = ServerFixture(fake=fake, allow_motion=True, cam_fps=10)
        self.addCleanup(fx.close)
        try:
            clients = []
            cam_conn = None
            if with_load:
                clients = [SSEClient(fx.port) for _ in range(3)]
                cam_conn = http_client.HTTPConnection("127.0.0.1", fx.port, timeout=30)
                cam_conn.request("GET", "/cam/cam2.mjpg")
                cam_conn.getresponse()   # stream stays open
                t0 = time.monotonic()
                while fake.image_calls < 1 and time.monotonic() - t0 < 5:
                    time.sleep(0.05)
                self.assertGreaterEqual(fake.image_calls, 1, "image() never called")
            wait_reachable(fx.hub)
            status, _ = post(fx.port, "/api/action",
                             {"action": "go_home", "confirm": True})
            self.assertEqual(status, 200)
            t0 = time.monotonic()
            while not fake._moving and time.monotonic() - t0 < 5:
                time.sleep(0.02)
            self.assertTrue(fake._moving, "fake never started moving")
            send_t = time.monotonic()
            status, body = post(fx.port, "/api/stop")
            self.assertEqual(status, 200)
            latency = fake.stop_time - send_t
            print(f"\nSTOP latency: {latency * 1000:.1f} ms (load={with_load})")
            self.assertLess(latency, 0.100)
            t0 = time.monotonic()
            while fake.last_move_end is None and time.monotonic() - t0 < 3:
                time.sleep(0.02)
            self.assertIsNotNone(fake.last_move_end)
            self.assertLess(fake.last_move_end - send_t, 2.0, "move did not return early")
        finally:
            if with_load:
                for c in clients:
                    c.close()
                if cam_conn:
                    cam_conn.close()

    def test_stop_latency(self):
        self._run_stop(with_load=False)

    def test_stop_latency_under_load(self):
        self._run_stop(with_load=True)

    def test_stop_ends_go_home_sequence(self):
        """STOP during go_home's checks (nothing moving yet, so cell.stop() alone stops
        nothing) or during its lift: no move may start after the STOP."""
        low = [math.radians(v) for v in (-90, -80, 100, -110, -90, 0)]  # tool z 0.23: lifts

        class SlowChecks(FakeCell):     # a network round trip on go_home's checks
            def capabilities(self):
                time.sleep(0.3)
                return super().capabilities()

        for when in ("checks", "lift"):
            fake = SlowChecks()
            fake._q, fake._q_target = list(low), list(low)
            fake.move_duration = 2.0
            starts = []
            orig = fake._move
            fake._move = lambda t, linear=None: (starts.append(time.monotonic()),
                                                 orig(t, linear))[1]
            fx = ServerFixture(fake=fake)
            self.addCleanup(fx.close)
            wait_reachable(fx.hub)
            status, _ = post(fx.port, "/api/action", {"action": "go_home", "confirm": True})
            self.assertEqual(status, 200)
            if when == "lift":
                t0 = time.monotonic()
                while not fake._moving and time.monotonic() - t0 < 3:
                    time.sleep(0.01)
                self.assertTrue(fake._moving, "the lift never started")
            else:
                time.sleep(0.1)
            t_stop = time.monotonic()
            post(fx.port, "/api/stop")
            time.sleep(2.5)
            after = [t for t in starts if t > t_stop]
            self.assertEqual(after, [], f"a move started after STOP ({when})")
            last = fx.hub.snapshot[0]["motion"]["last"]
            self.assertIsNotNone(last, f"go_home still running after STOP ({when})")
            self.assertFalse(last["ok"], last)


class TestFanout(unittest.TestCase):
    def test_state_rate_not_per_client(self):
        fx = ServerFixture(allow_motion=False, state_hz=10)
        self.addCleanup(fx.close)
        time.sleep(0.3)
        clients = [SSEClient(fx.port) for _ in range(3)]
        time.sleep(0.2)
        n0 = fx.fake.state_calls
        time.sleep(1.5)
        rate = (fx.fake.state_calls - n0) / 1.5
        for c in clients:
            c.close()
        print(f"\nstate() rate with 3 SSE clients: {rate:.1f}/s (target 10)")
        self.assertGreater(rate, 6)
        self.assertLess(rate, 15)   # would be ~30 if per-client


class TestCameras(unittest.TestCase):
    def test_image_gating(self):
        fake = FakeCell()
        fx = ServerFixture(fake=fake, allow_motion=False, cam_fps=1.0, state_hz=10)
        self.addCleanup(fx.close)
        n0 = fake.image_calls
        time.sleep(0.8)
        self.assertEqual(fake.image_calls, n0, "image() called with no stream open")

        conn = http_client.HTTPConnection("127.0.0.1", fx.port, timeout=30)
        conn.request("GET", "/cam/cam2.mjpg")
        conn.getresponse()
        n0 = fake.image_calls
        time.sleep(2.2)
        calls = fake.image_calls - n0
        print(f"\nimage() calls in 2.2 s at 1 fps: {calls}")
        self.assertLessEqual(calls, 4)
        self.assertGreaterEqual(calls, 1)

        # a slow image must not drop the state rate
        fake.image_sleep = 3.0
        n0 = fake.state_calls
        time.sleep(1.5)
        rate = (fake.state_calls - n0) / 1.5
        self.assertGreater(rate, 6, f"state rate dropped to {rate:.1f} during image()")
        fake.image_sleep = None
        conn.close()

        # global pause stops calls
        status, _ = post(fx.port, "/api/cameras", {"paused": True})
        self.assertEqual(status, 200)
        conn2 = http_client.HTTPConnection("127.0.0.1", fx.port, timeout=30)
        conn2.request("GET", "/cam/cam1.mjpg")
        conn2.getresponse()
        n0 = fake.image_calls
        time.sleep(1.2)
        self.assertEqual(fake.image_calls, n0, "image() called while paused")
        conn2.close()


class TestUnreachable(unittest.TestCase):
    def test_offline_and_recovery(self):
        fake = FakeCell()
        fx = ServerFixture(fake=fake, allow_motion=False)
        self.addCleanup(fx.close)
        time.sleep(0.3)
        fake.set_offline(True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6:
            snap, _ = fx.hub.snapshot
            if not snap["reachable"]:
                break
            time.sleep(0.1)
        self.assertFalse(snap["reachable"])
        self.assertTrue(snap["unreachable_reason"])
        fake.set_offline(False)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8:
            snap, _ = fx.hub.snapshot
            if snap["reachable"]:
                break
            time.sleep(0.1)
        self.assertTrue(snap["reachable"], "did not recover after coming back")


class TestSecurity(unittest.TestCase):
    SENTINEL = "SENTINEL-TOKEN-9f3b2c"

    def test_motion_403_without_allow_motion(self):
        fx = ServerFixture(allow_motion=False)
        self.addCleanup(fx.close)
        status, body = post(fx.port, "/api/action",
                            {"action": "go_home", "confirm": True})
        self.assertIn(status, (200, 403))
        if status == 200:
            self.assertFalse(json.loads(body)["ok"])
        else:
            self.assertEqual(status, 403)

    def test_lan_requires_key(self):
        fx = ServerFixture(allow_motion=False, lan=True)
        self.addCleanup(fx.close)
        status, _ = req(fx.port, "GET", "/")
        self.assertIn(status, (401, 403))
        status, _ = req(fx.port, "GET", f"/?key={fx.server.key}")
        self.assertEqual(status, 200)

    def test_post_needs_header(self):
        fx = ServerFixture(allow_motion=True)
        self.addCleanup(fx.close)
        status, _ = post(fx.port, "/api/stop", monitor=False)
        self.assertIn(status, (400, 403))

    def test_token_never_leaks(self):
        fake = FakeCell(token=self.SENTINEL)
        fake.set_offline(True)   # force error messages into the snapshot
        fx = ServerFixture(fake=fake, allow_motion=True)
        self.addCleanup(fx.close)
        time.sleep(0.4)
        for path in ("/", "/static/app.js", "/static/style.css"):
            status, body = req(fx.port, "GET", path)
            self.assertNotIn(self.SENTINEL.encode(), body, f"token in {path}")
        client = SSEClient(fx.port)
        time.sleep(0.6)
        client.close()
        self.assertNotIn(self.SENTINEL.encode(), client.data, "token in /events")


class TestPreconditions(unittest.TestCase):
    def test_go_home_refused_when_not_ready_or_moving(self):
        fake = FakeCell()
        fx = ServerFixture(fake=fake, allow_motion=True)
        self.addCleanup(fx.close)
        time.sleep(0.3)
        fake.freedrive(True)
        t0 = time.monotonic()
        while fx.hub.snapshot[0].get("state", {}).get("mode") != "freedrive" \
                and time.monotonic() - t0 < 3:
            time.sleep(0.05)
        r = fx.hub.action("go_home")
        self.assertFalse(r["ok"])
        self.assertIn("ready", r["error"])
        fake.freedrive(False)
        t0 = time.monotonic()
        while fx.hub.snapshot[0].get("state", {}).get("mode") != "ready" \
                and time.monotonic() - t0 < 3:
            time.sleep(0.05)
        fake.move_duration = 3.0

        def move():   # stopped below: like the real cell, the move then raises CellError
            try:
                fake.move_j(list(fake._q))
            except Exception:
                pass
        threading.Thread(target=move, daemon=True).start()
        t0 = time.monotonic()
        while not fake._moving and time.monotonic() - t0 < 3:
            time.sleep(0.02)
        t0 = time.monotonic()
        while not fx.hub.snapshot[0].get("state", {}).get("moving") \
                and time.monotonic() - t0 < 3:
            time.sleep(0.05)
        r = fx.hub.action("go_home")
        self.assertFalse(r["ok"])
        fake.stop()

    def test_recover_only_in_protective_stop(self):
        fake = FakeCell()
        fx = ServerFixture(fake=fake, allow_motion=True)
        self.addCleanup(fx.close)
        time.sleep(0.3)
        r = fx.hub.action("recover")
        self.assertFalse(r["ok"])
        fake.trigger_protective_stop()
        time.sleep(0.2)   # let the poller see the new mode
        snap, _ = fx.hub.snapshot
        t0 = time.monotonic()
        while snap.get("state", {}).get("mode") != "protective_stop" \
                and time.monotonic() - t0 < 3:
            time.sleep(0.1)
            snap, _ = fx.hub.snapshot
        r = fx.hub.action("recover")
        self.assertTrue(r["ok"], r)     # starts; cell may refuse (<5 s) but it's accepted


class TestSnapshot(unittest.TestCase):
    def test_voltage_pickup_and_nan_null(self):
        fake = FakeCell()
        fake.extra_state["tool_voltage"] = 24.1
        fx = ServerFixture(fake=fake, allow_motion=False)
        self.addCleanup(fx.close)
        t0 = time.monotonic()
        snap = {}
        while time.monotonic() - t0 < 3:
            snap, _ = fx.hub.snapshot
            if snap.get("reachable"):
                break
            time.sleep(0.05)
        volts = snap["derived"]["voltages"]
        self.assertIsInstance(volts, dict)
        self.assertAlmostEqual(volts["tool_voltage"], 24.1)
        # NaN -> null: the snapshot must serialize cleanly and effort is null
        raw = json.dumps(snap)
        self.assertNotIn("NaN", raw)
        self.assertEqual(json.loads(raw)["state"]["effort"], [None] * 6)

    def test_voltages_not_reported(self):
        fx = ServerFixture(allow_motion=False)
        self.addCleanup(fx.close)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3:
            snap, _ = fx.hub.snapshot
            if snap.get("reachable"):
                break
            time.sleep(0.05)
        self.assertEqual(snap["derived"]["voltages"], "not reported")


if __name__ == "__main__":
    unittest.main()
