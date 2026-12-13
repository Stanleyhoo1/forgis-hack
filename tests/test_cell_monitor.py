"""Cell monitor tests — all against FakeCell / offline data, never the real cell.

  venv/bin/python -m unittest tests.test_cell_monitor -v
"""

from __future__ import annotations

import atexit
import glob
import http.client as http_client
import json
import math
import os
import shutil
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

# Isolate monitor latch/status files away from real ~/.forgis/* during tests
_TEST_STATE_DIR = Path(tempfile.mkdtemp(prefix="forgis_monitor_test_"))
atexit.register(lambda: shutil.rmtree(_TEST_STATE_DIR, ignore_errors=True))
os.environ.setdefault("FORGIS_STOP_LATCH", str(_TEST_STATE_DIR / "stop_latch"))
os.environ.setdefault("FORGIS_PAUSE_LATCH", str(_TEST_STATE_DIR / "pause_after_cycle"))
os.environ.setdefault("FORGIS_RUN_STATUS", str(_TEST_STATE_DIR / "run_status.json"))

from forgis.monitor.fake_cell import FakeCell, Unreachable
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


def wait_until(pred, timeout=3.0, interval=0.02):
    """Poll pred() until truthy or timeout; avoids brittle fixed time.sleep() in tests."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return bool(pred())


def wait_reachable(hub, timeout=3.0):
    """Motion is refused until the first fresh snapshot: wait for it."""
    wait_until(lambda: hub.snapshot[0].get("reachable"), timeout=timeout)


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
        for f in (self.resp.close, self.conn.close):
            # resp holds an fd reference: closing only conn doesn't send FIN
            try:
                f()
            except Exception:
                pass


class ServerFixture:
    """client=True (default): one SSEClient stays open, like a real dashboard,
    so the deadman doesn't fire on action tests."""

    def __init__(self, fake=None, lan=False, allow_motion=True, client=True, **hubkw):
        self.fake = fake or FakeCell()
        hubkw.setdefault("state_hz", 10)
        self.hub = CellHub(self.fake, self.fake, self.fake,
                           allow_motion=allow_motion, **hubkw)
        self.hub.start()
        self.server = MonitorServer(self.hub, port=0, lan=lan)
        self.server.start_background()
        self.port = self.server.port
        self.client = SSEClient(self.port, key=self.server.key) if client else None

    def close(self):
        if self.client:
            self.client.close()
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
            poller_stop = threading.Event()
            if with_load:
                clients = [SSEClient(fx.port) for _ in range(3)]

                def poll():   # a camera viewer at 10 Hz while image() sleeps ~3 s
                    while not poller_stop.is_set():
                        try:
                            req(fx.port, "GET", "/api/cam/cam2.jpg?v=t")
                        except Exception:
                            pass
                        poller_stop.wait(0.1)
                threading.Thread(target=poll, daemon=True).start()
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
            poller_stop.set()
            if with_load:
                for c in clients:
                    c.close()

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
    def _jpg(self, port, cam="cam2", viewer="t", etag=None):
        c = http_client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", f"/api/cam/{cam}.jpg?v={viewer}",
                  headers={"If-None-Match": etag} if etag else {})
        r = c.getresponse()
        body = r.read()
        h = dict(r.getheaders())
        c.close()
        return r.status, body, h

    def _poll(self, port, cam, stop, hz=10, viewer="t"):
        while not stop.is_set():
            try:
                self._jpg(port, cam, viewer)
            except Exception:
                pass
            stop.wait(1.0 / hz)

    def test_mjpg_route_removed(self):
        fx = ServerFixture(allow_motion=False)
        self.addCleanup(fx.close)
        status, _ = req(fx.port, "GET", "/cam/cam2.mjpg")
        self.assertEqual(status, 404)

    def test_image_gating(self):
        fake = FakeCell()
        fx = ServerFixture(fake=fake, allow_motion=False, cam_fps=1.0, state_hz=10)
        self.addCleanup(fx.close)
        n0 = fake.image_calls
        time.sleep(0.8)
        self.assertEqual(fake.image_calls, n0, "image() called with nobody polling")

        stop = threading.Event()
        threading.Thread(target=self._poll, args=(fx.port, "cam2", stop),
                         daemon=True).start()
        n0 = fake.image_calls
        time.sleep(2.2)
        calls = fake.image_calls - n0
        print(f"\nimage() calls in 2.2 s at 1 fps: {calls}")
        self.assertLessEqual(calls, 4)
        self.assertGreaterEqual(calls, 1)

        # ETag: If-None-Match with the current ETag -> 304, then a new frame -> new ETag
        status, body, h = self._jpg(fx.port)
        self.assertEqual(status, 200)
        etag = h.get("ETag")
        self.assertTrue(etag)
        status, body, _ = self._jpg(fx.port, etag=etag)
        self.assertEqual(status, 304)
        self.assertEqual(body, b"")
        seq0 = fx.hub._cam_meta["cam2"]["seq"]
        t0 = time.monotonic()
        while fx.hub._cam_meta["cam2"]["seq"] == seq0 and time.monotonic() - t0 < 4:
            time.sleep(0.1)
        status, _, h2 = self._jpg(fx.port)
        self.assertEqual(status, 200)
        self.assertNotEqual(h2.get("ETag"), etag)

        # stop polling -> image() calls cease within the lease + slack
        stop.set()
        time.sleep(fx.hub.cam_lease_s + 1.0)
        n0 = fake.image_calls
        time.sleep(1.5)
        self.assertEqual(fake.image_calls, n0,
                         "image() kept running after the viewer left")

        # global pause: polling but no image() calls
        status, _ = post(fx.port, "/api/cameras", {"paused": True})
        self.assertEqual(status, 200)
        stop.clear()
        threading.Thread(target=self._poll, args=(fx.port, "cam1", stop),
                         daemon=True).start()
        n0 = fake.image_calls
        time.sleep(1.2)
        self.assertEqual(fake.image_calls, n0, "image() called while paused")
        stop.set()
        post(fx.port, "/api/cameras", {"paused": False})

        # a slow image must not drop the state rate
        stop.clear()
        threading.Thread(target=self._poll, args=(fx.port, "cam2", stop),
                         daemon=True).start()
        fake.image_sleep = 3.0
        n0 = fake.state_calls
        time.sleep(1.5)
        rate = (fake.state_calls - n0) / 1.5
        self.assertGreater(rate, 6, f"state rate dropped to {rate:.1f} during image()")
        fake.image_sleep = None
        stop.set()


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


class TestDeadman(unittest.TestCase):
    def test_deadman_stops_when_no_dashboard(self):
        fake = FakeCell()
        fake.move_duration = 8.0
        fx = ServerFixture(fake=fake, client=False)
        self.addCleanup(fx.close)
        client = SSEClient(fx.port)
        time.sleep(0.3)
        wait_reachable(fx.hub)
        status, _ = post(fx.port, "/api/action", {"action": "go_home", "confirm": True})
        self.assertEqual(status, 200)
        t0 = time.monotonic()
        while not fake._moving and time.monotonic() - t0 < 5:
            time.sleep(0.02)
        self.assertTrue(fake._moving)
        client.close()
        t_close = time.monotonic()
        while fake.stop_time is None and time.monotonic() - t_close < 6:
            time.sleep(0.05)
        self.assertIsNotNone(fake.stop_time, "deadman never stopped the move")
        dt = fake.stop_time - t_close
        print(f"\ndeadman stop {dt:.2f} s after the last dashboard left")
        self.assertGreater(dt, 1.8)
        self.assertLess(dt, 3.2)
        t0 = time.monotonic()
        while fx.hub._busy and time.monotonic() - t0 < 4:
            time.sleep(0.05)
        snap, _ = fx.hub.snapshot
        self.assertTrue(snap["last_stop"]["reason"].startswith("deadman"))

    def test_no_deadman_while_connected(self):
        fake = FakeCell()
        fake.move_duration = 8.0
        fx = ServerFixture(fake=fake)   # client connected
        self.addCleanup(fx.close)
        wait_reachable(fx.hub)
        post(fx.port, "/api/action", {"action": "go_home", "confirm": True})
        time.sleep(3.0)
        self.assertIsNone(fake.stop_time, "STOP sent while a dashboard was connected")
        fake.stop()


class TestFreedriveStop(unittest.TestCase):
    def test_stop_exits_freedrive(self):
        fake = FakeCell()
        fx = ServerFixture(fake=fake, allow_motion=True)
        self.addCleanup(fx.close)
        fake.freedrive(True)
        t0 = time.monotonic()   # STOP decides from the latest snapshot: wait for it
        while fx.hub._state is None or fx.hub._state.get("mode") != "freedrive":
            assert time.monotonic() - t0 < 3
            time.sleep(0.05)
        status, body = post(fx.port, "/api/stop")
        self.assertEqual(status, 200)
        res = json.loads(body)["results"]
        self.assertIn("freedrive_off", res)
        self.assertEqual(fake._mode, "ready")

    def test_stop_no_freedrive_call_when_ready(self):
        fake = FakeCell()
        fx = ServerFixture(fake=fake)
        self.addCleanup(fx.close)
        calls = []
        orig = fake.freedrive
        fake.freedrive = lambda on: (calls.append(on), orig(on))[1]
        status, _ = post(fx.port, "/api/stop")
        self.assertEqual(status, 200)
        self.assertEqual(calls, [])


class TestGoHomeStopHook(unittest.TestCase):
    def test_should_stop_hook(self):
        import forgis.cell
        fake = FakeCell()
        fx = ServerFixture(fake=fake)
        self.addCleanup(fx.close)
        wait_reachable(fx.hub)
        seen = {}
        done = threading.Event()

        def fake_go_home(cell, **kw):
            seen["should_stop"] = kw.get("should_stop")
            seen["before"] = seen["should_stop"]()
            done.wait(5)
            seen["after"] = seen["should_stop"]()
            return {"ok": True}

        with unittest.mock.patch.object(forgis.cell, "go_home", fake_go_home):
            status, _ = post(fx.port, "/api/action",
                             {"action": "go_home", "confirm": True})
            self.assertEqual(status, 200)
            t0 = time.monotonic()
            while "should_stop" not in seen and time.monotonic() - t0 < 3:
                time.sleep(0.02)
            self.assertIsNotNone(seen.get("should_stop"))
            self.assertFalse(seen["before"])
            post(fx.port, "/api/stop")
            done.set()
            t0 = time.monotonic()
            while "after" not in seen and time.monotonic() - t0 < 3:
                time.sleep(0.02)
        self.assertTrue(seen["after"])


class TestLanUrl(unittest.TestCase):
    def test_lan_url(self):
        fx = ServerFixture(allow_motion=False, lan=True)
        self.addCleanup(fx.close)
        url = fx.server.url()
        self.assertNotIn("0.0.0.0", url)
        self.assertIn("?key=", url)


class TestClientCount(unittest.TestCase):
    def test_clients_drop_on_close(self):
        fx = ServerFixture(allow_motion=False, client=False)
        self.addCleanup(fx.close)
        c = SSEClient(fx.port)
        t0 = time.monotonic()
        while fx.hub._clients < 1 and time.monotonic() - t0 < 3:
            time.sleep(0.05)
        self.assertEqual(fx.hub._clients, 1)
        c.close()
        t0 = time.monotonic()
        while fx.hub._clients > 0 and time.monotonic() - t0 < 1.5:
            time.sleep(0.05)
        self.assertEqual(fx.hub._clients, 0, "client count didn't drop within 1.5 s")

    def test_clients_drop_while_offline(self):
        fake = FakeCell()
        fx = ServerFixture(fake=fake, allow_motion=False, client=False)
        self.addCleanup(fx.close)
        c = SSEClient(fx.port)
        t0 = time.monotonic()
        while fx.hub._clients < 1 and time.monotonic() - t0 < 3:
            time.sleep(0.05)
        fake.set_offline(True)   # no snapshots published: keepalive pings detect the close
        time.sleep(0.3)
        c.close()
        t0 = time.monotonic()
        while fx.hub._clients > 0 and time.monotonic() - t0 < 1.5:
            time.sleep(0.05)
        self.assertEqual(fx.hub._clients, 0)


# ---------- logs ----------

class TestLogBook(unittest.TestCase):
    def test_ring_buffer_and_since(self):
        from forgis.monitor.logbook import LogBook
        lb = LogBook(maxlen=5)
        for i in range(12):
            lb.add("info", "server", f"m{i}")
        all_ = lb.all()
        self.assertEqual(len(all_), 5)
        self.assertEqual([e["msg"] for e in all_], [f"m{i}" for i in range(7, 12)])
        self.assertEqual(all_[-1]["id"], 12)
        self.assertEqual([e["id"] for e in lb.since(10)], [11, 12])
        lb2 = LogBook(maxlen=1000)
        for i in range(1100):
            lb2.add("info", "server", "x")
        self.assertEqual(len(lb2.all()), 1000)

    def test_validation(self):
        from forgis.monitor.logbook import LogBook
        lb = LogBook()
        with self.assertRaises(ValueError):
            lb.add("bogus", "server", "x")
        with self.assertRaises(ValueError):
            lb.add("info", "bogus", "x")

    def test_scrub(self):
        from forgis.monitor.logbook import LogBook
        lb = LogBook()
        lb.add_secret("SECRETtoken123")
        lb.add_secret("ab")          # too short: ignored
        e = lb.add("info", "client", "ab stays tok SECRETtoken123 url http://x/?key=K1234567&token=T99")
        self.assertNotIn("SECRETtoken123", e["msg"])
        self.assertNotIn("K1234567", e["msg"])
        self.assertIn("key=***", e["msg"])
        self.assertIn("token=***", e["msg"])
        self.assertIn("ab", e["msg"])

    def test_file(self):
        import tempfile
        from forgis.monitor.logbook import LogBook
        with tempfile.TemporaryDirectory() as d:
            lb = LogBook(log_dir=d, file_prefix="testlog")
            e = lb.add("warn", "cam2", "hello")
            files = list(Path(d).glob(f"testlog_{e['t'][:10].replace('-', '')}.log"))
            self.assertEqual(len(files), 1)
            line = files[0].read_text().strip()
            self.assertIn("WARN", line) and self.assertIn("cam2", line) and self.assertIn("hello", line)


class TestWatch(unittest.TestCase):
    def test_torn_rows(self):
        import cv2
        import numpy as np
        from forgis.monitor import watch
        img = np.full((480, 640), 40, np.uint8)
        img += (np.linspace(0, 20, 480)[:, None]).astype(np.uint8)
        clean = cv2.imencode(".jpg", img)[1].tobytes()
        self.assertEqual(watch.torn_rows(clean), 0)
        img2 = img.copy()
        r = np.arange(60)
        img2[80:140] = (((r // 8) % 2) * 255).astype(np.uint8)[:, None] * np.ones((1, 640), np.uint8)
        torn = cv2.imencode(".jpg", img2)[1].tobytes()
        self.assertGreater(watch.torn_rows(torn), 3)

    def test_temp_hysteresis(self):
        from forgis.monitor.watch import StateWatch
        w = StateWatch()
        st = {"mode": "ready", "extras": {}}
        for j in range(6):
            st["extras"][f"joint_temperature_{j}"] = 45
        w.feed(st); w.feed(st)   # establishes prev zone
        for t, want in ((49, None), (51, "warn"), (51, None), (49.5, None), (47, "info")):
            st["extras"]["joint_temperature_0"] = t
            out = [e for e in w.feed(st) if "temperature" in e[2] and "joint 0" in e[2]]
            if want:
                self.assertEqual(out[0][0], want, t)
            else:
                self.assertEqual(out, [], t)
        st["extras"]["joint_temperature_1"] = 61
        out = w.feed(st)
        self.assertEqual([e[0] for e in out if "joint 1" in e[2]], ["error"])

    def test_current_spike_needs_home_baseline(self):
        from forgis.monitor.watch import StateWatch, CURRENT_SPIKE_FACTOR
        import numpy as np
        w = StateWatch()
        home = np.radians([-90, -90, 90, -90, -90, 0]).tolist()
        away = list(home); away[0] += 1.0
        def st(pos, cur):
            return {"mode": "ready", "moving": False, "position": pos,
                    "current": cur, "extras": {}}
        # no baseline yet: a big current away from home logs nothing
        self.assertEqual([e for e in w.feed(st(away, [9] * 6)) if "current" in e[2]], [])
        learned = w.feed(st(home, [0.5] * 6))
        self.assertTrue(any("baseline" in e[2] for e in learned))
        w.feed(st(home, [0.6] * 6))
        self.assertFalse(any("baseline" in e[2] for e in w.feed(st(home, [0.6] * 6))))
        spike = w.feed(st(away, [0.6 * CURRENT_SPIKE_FACTOR * 1.5] * 6))
        self.assertTrue(any(e[0] == "warn" and "current" in e[2] for e in spike))
        # re-armed below 1.5x, and at most once per joint per 10 s
        self.assertFalse(any("current" in e[2] for e in w.feed(st(away, [0.6 * CURRENT_SPIKE_FACTOR * 1.5] * 6))))

    def test_digital_io_int_and_list(self):
        from forgis.monitor.watch import StateWatch
        w = StateWatch()
        out = w.feed({"mode": "ready", "digital_in": 3, "digital_out": [1, 0, 0, 0, 0, 0, 0, 0]})
        w.feed({"mode": "ready", "digital_in": 3, "digital_out": [1, 0, 0, 0, 0, 0, 0, 0]})
        out = w.feed({"mode": "ready", "digital_in": 4, "digital_out": [0] * 8})
        msgs = [e[2] for e in out]
        self.assertTrue(any("digital_in 00000011 -> 00000100" in m for m in msgs))
        self.assertTrue(any("digital_out" in m and "10000000 ->" in m or "digital_out 10000000 -> 00000000" in m for m in msgs))

    def test_mode_change(self):
        from forgis.monitor.watch import StateWatch
        w = StateWatch()
        w.feed({"mode": "ready", "extras": {}})
        out = w.feed({"mode": "protective_stop", "extras": {}})
        self.assertIn(("error", "state", "mode ready -> protective_stop"), out)
        out = w.feed({"mode": "ready", "extras": {}})
        self.assertIn(("info", "state", "mode protective_stop -> ready"), out)


class TestLogEntriesEndToEnd(unittest.TestCase):
    def test_mode_stop_action_client_entries(self):
        fake = FakeCell()
        fx = ServerFixture(fake=fake)
        self.addCleanup(fx.close)
        time.sleep(0.6)
        fake.trigger_protective_stop()
        t0 = time.monotonic()
        while "protective_stop" not in " ".join(e["msg"] for e in fx.hub.logs.all()) \
                and time.monotonic() - t0 < 3:
            time.sleep(0.05)
        msgs = [(e["level"], e["source"], e["msg"]) for e in fx.hub.logs.all()]
        self.assertIn(("error", "state", "mode ready -> protective_stop"), msgs)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8:   # recover() is refused for 5 s after the stop
            try:
                fake.recover()
                break
            except Exception:
                time.sleep(0.5)
        t0 = time.monotonic()
        while "mode protective_stop -> ready" not in " ".join(e["msg"] for e in fx.hub.logs.all()) \
                and time.monotonic() - t0 < 3:
            time.sleep(0.05)
        # a STOP with a trigger + tab id logs trigger, tab, latency
        h = {"X-Monitor": "1", "X-Monitor-Tab": "tabXYZ123", "Content-Type": "application/json"}
        code, _ = req(fx.port, "POST", "/api/stop", {"trigger": "Space"}, h)
        self.assertEqual(code, 200)
        stp = [e for e in fx.hub.logs.all() if e["source"] == "stop"]
        self.assertTrue(stp)
        self.assertIn("Space", stp[-1]["msg"])
        self.assertIn("tabXYZ", stp[-1]["msg"])
        self.assertIn("ms", stp[-1]["msg"])
        self.assertIn("127.0.0.1", stp[-1]["msg"])
        # action request + result
        code, body = post(fx.port, "/api/action", {"action": "gripper_open", "confirm": True})
        self.assertTrue(json.loads(body).get("ok"))
        t0 = time.monotonic()
        while not any("gripper_open result" in e["msg"] for e in fx.hub.logs.all()) \
                and time.monotonic() - t0 < 4:
            time.sleep(0.05)
        msgs = [e["msg"] for e in fx.hub.logs.all()]
        self.assertTrue(any("gripper_open requested" in m for m in msgs))
        self.assertTrue(any("gripper_open result" in m for m in msgs))
        # client connect/disconnect
        n0 = len([e for e in fx.hub.logs.all() if e["source"] == "client"])
        c = SSEClient(fx.port)
        time.sleep(0.6)
        c.close()
        time.sleep(0.8)
        cmsgs = [e["msg"] for e in fx.hub.logs.all()[n0:] if e["source"] == "client"]
        self.assertTrue(any("connected" in m and "tabs open" in m for m in cmsgs))
        self.assertTrue(any("disconnected" in m for m in cmsgs))

    def test_unreachable_entries(self):
        fake = FakeCell()
        fx = ServerFixture(fake=fake, allow_motion=False)
        self.addCleanup(fx.close)
        time.sleep(0.4)
        fake.set_offline(True)
        t0 = time.monotonic()
        while not any(e["level"] == "error" and "unreachable" in e["msg"]
                      for e in fx.hub.logs.all()) and time.monotonic() - t0 < 3:
            time.sleep(0.05)
        fake.set_offline(False)
        t0 = time.monotonic()
        while not any("reachable again" in e["msg"]
                      for e in fx.hub.logs.all()) and time.monotonic() - t0 < 5:
            time.sleep(0.05)
        msgs = [e["msg"] for e in fx.hub.logs.all()]
        self.assertTrue(any("unreachable" in m for m in msgs))
        self.assertTrue(any("reachable again after" in m for m in msgs))

    def test_deadman_log_entry(self):
        fake = FakeCell()
        fake.move_duration = 8.0
        fx = ServerFixture(fake=fake, client=False)
        self.addCleanup(fx.close)
        wait_reachable(fx.hub)
        client = SSEClient(fx.port)
        code, body = post(fx.port, "/api/action", {"action": "go_home", "confirm": True})
        self.assertTrue(json.loads(body).get("ok"))
        t0 = time.monotonic()
        while not fake._moving and time.monotonic() - t0 < 5:
            time.sleep(0.05)
        client.close()
        t0 = time.monotonic()
        while not any("deadman" in e["msg"] for e in fx.hub.logs.all()) \
                and time.monotonic() - t0 < 6:
            time.sleep(0.05)
        self.assertTrue(any(e["level"] == "error" and e["source"] == "stop"
                            and e["msg"].startswith("deadman") for e in fx.hub.logs.all()))


class TestSSELogs(unittest.TestCase):
    def test_init_and_incremental_logs(self):
        fx = ServerFixture(allow_motion=False, client=False)
        self.addCleanup(fx.close)
        fx.hub.logs.add("warn", "server", "pre-existing entry")
        c = SSEClient(fx.port)
        t0 = time.monotonic()
        while b"event: init" not in c.data and time.monotonic() - t0 < 3:
            time.sleep(0.05)
        self.assertIn(b"pre-existing entry", c.data)
        fx.hub.logs.add("warn", "server", "fresh-entry-42")
        t0 = time.monotonic()
        while b"event: logs" not in c.data and time.monotonic() - t0 < 3:
            time.sleep(0.05)
        self.assertIn(b"event: logs", c.data)
        self.assertIn(b"fresh-entry-42", c.data)
        c.close()


class TestApiLog(unittest.TestCase):
    def test_client_log(self):
        fx = ServerFixture(allow_motion=False)
        self.addCleanup(fx.close)
        code, _ = req(fx.port, "POST", "/api/log", {"level": "warn", "msg": "hi"},
                      {"Content-Type": "application/json"})   # no X-Monitor -> 403
        self.assertEqual(code, 403)
        h = {"X-Monitor": "1", "X-Monitor-Tab": "tabA1", "Content-Type": "application/json"}
        code, _ = req(fx.port, "POST", "/api/log",
                      {"level": "bogus", "msg": "x" * 1000, "source": "cell"}, h)
        self.assertEqual(code, 200)
        e = fx.hub.logs.all()[-1]
        self.assertEqual(e["source"], "client")          # forced
        self.assertEqual(e["level"], "info")             # clamped
        self.assertLessEqual(len(e["msg"]), 510)         # tab prefix + 500-char msg
        # rate limit: 20/s
        for _ in range(30):
            req(fx.port, "POST", "/api/log", {"level": "info", "msg": "spam"}, h)
        n = len([e for e in fx.hub.logs.all() if e["msg"].endswith("spam")])
        self.assertLessEqual(n, 25)
        self.assertTrue(any("rate-limited" in e["msg"] for e in fx.hub.logs.all()))


SENTINEL_TOKEN = "SENTINELtok_DEADBEEF99"


class TestSecrets(unittest.TestCase):
    def test_token_and_key_never_in_logs_sse_or_file(self):
        import tempfile
        class LeakyCell(FakeCell):
            def __init__(self):
                super().__init__(token=SENTINEL_TOKEN)
                self._boom = True
            def state(self):
                if self._boom:
                    raise Unreachable(f"auth fail {SENTINEL_TOKEN} http://h/?key=")
                return super().state()
        fake = LeakyCell()
        with tempfile.TemporaryDirectory() as d:
            hub = CellHub(fake, fake, fake, state_hz=10, log_dir=d,
                          log_prefix="t")
            hub.logs.add_secret(SENTINEL_TOKEN)
            hub.start()
            self.addCleanup(hub.close)
            server = MonitorServer(hub, host="0.0.0.0", port=0, lan=True)
            self.addCleanup(lambda: (server.httpd.shutdown(), server.httpd.server_close()))
            server.start_background()
            hub.logs.add_secret(server.key)
            # make the cell leak the key in an error message once reachable
            key = server.key
            time.sleep(1.2)
            fake._boom = False
            time.sleep(0.5)
            # a client log carrying both secrets
            h = {"X-Monitor": "1", "X-Monitor-Tab": "t1", "Content-Type": "application/json"}
            req(server.port, "POST", f"/api/log?key={key}",
                {"level": "info", "msg": f"leak {SENTINEL_TOKEN} http://x/?key={key}"}, h)
            hub.logs.add("warn", "cell", f"again {SENTINEL_TOKEN} key={key}")
            # read raw SSE bytes
            c = SSEClient(server.port, key=key)
            time.sleep(0.8)
            c.close()
            blob = c.data
            for b in (SENTINEL_TOKEN.encode(), key.encode()):
                self.assertNotIn(b, json.dumps(hub.logs.all()).encode())
                self.assertNotIn(b, blob)
            for f in Path(d).glob("t_*.log"):
                txt = f.read_bytes()
                self.assertNotIn(SENTINEL_TOKEN.encode(), txt)
                self.assertNotIn(key.encode(), txt)


# ---------- 3D arm (page vs forgis.fk) ----------

class TestArm3D(unittest.TestCase):
    HOME = np_home = None

    def _poses(self):
        import numpy as np
        from forgis import fk
        rng = np.random.default_rng(7)
        lim = np.array(fk.JOINT_LIMITS_RAD)
        return [np.radians([-90, -90, 90, -90, -90, 0])] + \
               [rng.uniform(lim[:, 0], lim[:, 1]) for _ in range(5)]

    def test_frames_match_fk(self):
        import numpy as np
        from forgis import fk
        from forgis.monitor import kinematics
        for q in self._poses():
            sent = kinematics.link_frames(q)
            ref = fk.link_frames(q)
            for i, name in enumerate(
                    ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2",
                     "wrist_3", "tool0", "tcp"), start=1):
                d = np.abs(sent[i][:, 3] - ref[name][:, 3]).max()
                self.assertLess(d, 1e-3, name)
                np.testing.assert_allclose(sent[i][:3, :3], ref[name][:3, :3], atol=1e-9)

    def test_app_js_constants_and_home_geometry(self):
        import re
        import numpy as np
        from forgis import fk
        src = (ROOT / "forgis/monitor/static/app.js").read_text()
        def const(name):
            m = re.search(rf"\b{name}\s*=\s*(-?[0-9.]+)", src)
            self.assertIsNotNone(m, name)
            return float(m.group(1))
        self.assertEqual((const("UPPER_ARM_Z"), const("FOREARM_Z"), const("WRIST1_Z")),
                         (0.1762, 0.0393, -0.135))
        self.assertAlmostEqual(const("TCP_Z"), fk.TCP_FROM_TOOL0_M)
        f = fk.link_frames(np.radians([-90, -90, 90, -90, -90, 0]))
        ua = f["upper_arm"][:3, 3] + 0.1762 * f["upper_arm"][:3, 2]
        self.assertAlmostEqual(ua[0], -0.176, delta=0.002)
        fa = (f["wrist_1"][:3, 3] - 0.135 * f["wrist_1"][:3, 2]) - \
             (f["forearm"][:3, 3] + 0.0393 * f["forearm"][:3, 2])
        self.assertLess(abs(math.degrees(math.atan2(fa[0], fa[1]))), 0.5)

    def _extract_three_math(self):
        import re
        src = (ROOT / "forgis/monitor/static/app.js").read_text()
        def grab_function(name):
            m = re.search(rf"function {name}\([^)]*\) \{{", src)
            self.assertIsNotNone(m, name)
            i, depth = m.end() - 1, 0
            while True:
                c = src[i]
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        return src[m.start():i + 1]
                i += 1
        consts = re.search(r"const UPPER_ARM_Z[^;]+;", src).group(0)
        alongz = re.search(r"const alongZ = [^;]+;", src).group(0)
        return "\n".join([consts, alongz, grab_function("decompose"),
                          grab_function("armBodies")])

    def test_arm_bodies_node(self):
        import shutil
        if not shutil.which("node"):
            self.skipTest("node not on PATH")
        import os
        import subprocess
        import tempfile
        import numpy as np
        from forgis import fk
        from forgis.monitor import kinematics

        poses = self._poses()
        frames = [[np.asarray(m).flatten().tolist() for m in kinematics.link_frames(q)]
                  for q in poses]
        math_js = self._extract_three_math()
        stub = """
class V3 {
  constructor(x=0,y=0,z=0){this.x=x;this.y=y;this.z=z}
  clone(){return new V3(this.x,this.y,this.z)}
  copy(v){this.x=v.x;this.y=v.y;this.z=v.z;return this}
  add(v){this.x+=v.x;this.y+=v.y;this.z+=v.z;return this}
  sub(v){this.x-=v.x;this.y-=v.y;this.z-=v.z;return this}
  addScaledVector(v,s){this.x+=v.x*s;this.y+=v.y*s;this.z+=v.z*s;return this}
  length(){return Math.hypot(this.x,this.y,this.z)}
  normalize(){const l=this.length()||1;this.x/=l;this.y/=l;this.z/=l;return this}
  distanceTo(v){return Math.hypot(this.x-v.x,this.y-v.y,this.z-v.z)}
  applyQuaternion(q){
    const {x,y,z}=this; const qx=q.x,qy=q.y,qz=q.z,qw=q.w;
    const ix=qw*x+qy*z-qz*y, iy=qw*y+qz*x-qx*z, iz=qw*z+qx*y-qy*x, iw=-qx*x-qy*y-qz*z;
    this.x=ix*qw+iw*-qx+iy*-qz-iz*-qy;
    this.y=iy*qw+iw*-qy+iz*-qx-ix*-qz;
    this.z=iz*qw+iw*-qz+ix*-qy-iy*-qx;
    return this;
  }
}
class Quat { constructor(x=0,y=0,z=0,w=1){this.x=x;this.y=y;this.z=z;this.w=w} }
class M4 {
  constructor(){this.e=new Array(16).fill(0);this.e[0]=this.e[5]=this.e[10]=this.e[15]=1}
  fromArray(a){this.e=a.slice();return this}
  transpose(){const t=this.e; const m=[t[0],t[4],t[8],t[12],t[1],t[5],t[9],t[13],
    t[2],t[6],t[10],t[14],t[3],t[7],t[11],t[15]]; this.e=m; return this}
  decompose(p,q,s){
    const e=this.e;
    p.x=e[12];p.y=e[13];p.z=e[14];
    const m11=e[0],m12=e[4],m13=e[8], m21=e[1],m22=e[5],m23=e[9],
          m31=e[2],m32=e[6],m33=e[10];
    const tr=m11+m22+m33;
    if(tr>0){const S=Math.sqrt(tr+1)*2;q.w=0.25*S;q.x=(m32-m23)/S;q.y=(m13-m31)/S;q.z=(m21-m12)/S}
    else if(m11>m22&&m11>m33){const S=Math.sqrt(1+m11-m22-m33)*2;q.w=(m32-m23)/S;q.x=0.25*S;q.y=(m12+m21)/S;q.z=(m13+m31)/S}
    else if(m22>m33){const S=Math.sqrt(1+m22-m11-m33)*2;q.w=(m13-m31)/S;q.x=(m12+m21)/S;q.y=0.25*S;q.z=(m23+m32)/S}
    else{const S=Math.sqrt(1+m33-m11-m22)*2;q.w=(m21-m12)/S;q.x=(m13+m31)/S;q.y=(m23+m32)/S;q.z=0.25*S}
    s.x=Math.hypot(m11,m21,m31);s.y=Math.hypot(m12,m22,m32);s.z=Math.hypot(m13,m23,m33);
    return this;
  }
}
const THREE = {Vector3:V3, Quaternion:Quat, Matrix4:M4};
"""
        run = """
const FRAMES = %s;
const out = FRAMES.map(fr => {
  const f = fr.map(decompose);
  return armBodies(f).map(b => [b[0].x, b[0].y, b[0].z, b[1].x, b[1].y, b[1].z]);
});
console.log(JSON.stringify(out));
"""
        script = stub + math_js + run % json.dumps(frames)
        results = {}
        real_three = os.environ.get("THREE_MODULE") or \
            "/tmp/claude-1000/s/620272543287/scratchpad/arm3d/vendor/three/build/three.module.js"
        variants = {"stub": (script, False)}
        if real_three and Path(real_three).is_file():
            esm = f"import * as THREE from {json.dumps('file://' + real_three)};\n" + math_js + run % json.dumps(frames)
            variants["real"] = (esm, True)
        for tag, (code, is_mjs) in variants.items():
            with tempfile.NamedTemporaryFile("w", suffix=".mjs" if is_mjs else ".js",
                                             delete=False) as tf:
                tf.write(code)
                fname = tf.name
            try:
                r = subprocess.run(["node", fname], capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stderr)
                results[tag] = json.loads(r.stdout.strip().splitlines()[-1])
            finally:
                os.unlink(fname)
        home_ref = fk.link_frames(np.radians([-90, -90, 90, -90, -90, 0]))
        for tag, out in results.items():
            for qi, q in enumerate(poses):
                ref = fk.link_frames(q)
                b = out[qi]
                pts = [np.array(row[:3]) for row in b] + [np.array(row[3:]) for row in b]
                # joints' origins: base, shoulder, upper_arm, forearm, wrist_1..3
                origins = {
                    "shoulder": ref["shoulder"][:3, 3], "upper_arm": ref["upper_arm"][:3, 3],
                    "forearm": ref["forearm"][:3, 3], "wrist_1": ref["wrist_1"][:3, 3],
                    "wrist_2": ref["wrist_2"][:3, 3], "wrist_3": ref["wrist_3"][:3, 3]}
                expected = [np.zeros(3), origins["shoulder"], origins["upper_arm"],
                            origins["forearm"], origins["wrist_1"], origins["wrist_2"],
                            origins["wrist_3"]]
                # pts[0..7] = bodies' 'from', pts[8..15] = bodies' 'to'
                got = [pts[0], pts[8], pts[1], pts[11], pts[13], pts[14], pts[15]]
                for name, e_, g in zip(
                        ("base", "shoulder", "upper_arm", "forearm", "wrist_1",
                         "wrist_2", "wrist_3"), expected, got):
                    self.assertLess(np.abs(e_ - g).max(), 1e-3, f"{tag} {name} pose{qi}")
                # offset tube ends
                ua_z = ref["upper_arm"][:3, 2]; fa_z = ref["forearm"][:3, 2]; w1_z = ref["wrist_1"][:3, 2]
                checks = [
                    (pts[9], ref["upper_arm"][:3, 3] + 0.1762 * ua_z, "ua0"),
                    (pts[10], ref["forearm"][:3, 3] + 0.1762 * ua_z, "ua1"),
                    (pts[4], ref["forearm"][:3, 3] + 0.0393 * fa_z, "fa0"),
                    (pts[12], ref["wrist_1"][:3, 3] - 0.135 * w1_z, "fa1"),
                ]
                for g, e_, name in checks:
                    self.assertLess(np.abs(e_ - g).max(), 1e-3, f"{tag} {name} pose{qi}")


class TestStopLatch(unittest.TestCase):
    """PR #53 STOP-latch-first semantics preserved cleanly on top of yubo/monitor-wip."""

    def test_real_cell_touches_latch_before_stop_and_writes_exact_timestamp(self):
        from forgis.monitor import controls

        with tempfile.TemporaryDirectory() as td:
            latch = Path(td) / "stop_latch"
            events = []
            t_before = time.time()

            class RealLikeCell:
                is_fake = False

                def stop(self):
                    events.append(("stop", latch.is_file()))
                    return "stopped"

                def servo_stop(self):
                    return "ok"

                def gripper_stop(self):
                    return "ok"

                def freedrive(self, on):
                    events.append(("freedrive", on))
                    return f"freedrive({on})"

            with unittest.mock.patch.object(controls, "STOP_LATCH", latch):
                res = controls.stop(RealLikeCell(), freedrive_off=True)

            self.assertEqual(res["stop"], "stopped")
            self.assertEqual(res["freedrive_off"], "freedrive(False)")
            self.assertNotIn("latch", res)
            self.assertEqual(events[0], ("stop", True), "STOP_LATCH must land before control_cell.stop()")
            self.assertTrue(latch.is_file())
            ts = float(latch.read_text().strip())
            self.assertGreaterEqual(ts, t_before - 0.05)

    def test_fake_cell_never_touches_stop_latch(self):
        from forgis.monitor import controls

        with tempfile.TemporaryDirectory() as td:
            latch = Path(td) / "stop_latch"
            fake = FakeCell()
            self.assertTrue(getattr(fake, "is_fake", False))
            with unittest.mock.patch.object(controls, "STOP_LATCH", latch):
                res = controls.stop(fake)
            self.assertEqual(res["stop"], "stopped")
            self.assertNotIn("latch", res)
            self.assertFalse(latch.exists(), "FakeCell STOP must never touch bench STOP_LATCH")

    def test_latch_error_never_blocks_stop_and_surfaces_warning_and_log(self):
        from forgis.monitor import controls

        with tempfile.TemporaryDirectory() as td:
            # Make parent a regular file so mkdir/write fails with OSError
            blocker = Path(td) / "not_a_dir"
            blocker.write_text("x")
            bad_latch = blocker / "stop_latch"

            class RealLikeCell(FakeCell):
                is_fake = False

            cell = RealLikeCell()
            with unittest.mock.patch.object(controls, "STOP_LATCH", bad_latch):
                f = ServerFixture(fake=cell, allow_motion=False)
                try:
                    code, body = post(f.port, "/api/stop", {"trigger": "button"})
                    self.assertEqual(code, 200)
                    j = json.loads(body)
                    self.assertTrue(j["ok"])
                    self.assertEqual(j["results"]["stop"], "stopped")
                    self.assertIn("latch", j["results"])
                    self.assertTrue(j["results"]["latch"].startswith("error:"))
                    stop_logs = [e for e in f.hub.logs.all() if e["source"] == "stop" and e["level"] == "error"]
                    self.assertTrue(any("LATCH FAILED" in e["msg"] for e in stop_logs), stop_logs)
                finally:
                    f.close()
        app_js = (ROOT / "forgis/monitor/static/app.js").read_text()
        self.assertIn("j.results.latch", app_js)
        self.assertIn("did NOT get it", app_js)

    def test_stalled_latch_disk_holds_stop_at_most_50ms(self):
        from forgis.monitor import controls

        with tempfile.TemporaryDirectory() as td:
            latch = Path(td) / "stop_latch"
            orig_write = Path.write_text

            def slow_write(self_p, *a, **kw):
                if self_p == latch:
                    time.sleep(0.25)
                return orig_write(self_p, *a, **kw)

            t_stop_called = []

            class RealLikeCell:
                is_fake = False

                def stop(self):
                    t_stop_called.append(time.monotonic())
                    return "stopped"

                def servo_stop(self):
                    return "ok"

                def gripper_stop(self):
                    return "ok"

            with unittest.mock.patch.object(controls, "STOP_LATCH", latch), \
                    unittest.mock.patch.object(Path, "write_text", slow_write):
                t0 = time.monotonic()
                res = controls.stop(RealLikeCell())
            self.assertEqual(res["stop"], "stopped")
            self.assertLess(t_stop_called[0] - t0, 0.15, "stalled latch must hold stop() <= ~50 ms")


class TestGotoPose(unittest.TestCase):
    """Named-pose control via forgis.cell.go_home behind --allow-motion + confirm."""

    def test_snapshot_exposes_valid_poses_without_metadata(self):
        f = ServerFixture(allow_motion=True)
        try:
            wait_reachable(f.hub)
            poses = f.hub.snapshot[0].get("poses") or []
            self.assertIn("home", poses)
            self.assertIn("source_above", poses)
            self.assertFalse(any(p.startswith("_") for p in poses), poses)
        finally:
            f.close()

    def test_goto_pose_guards_and_execution(self):
        # 1. Refused without --allow-motion (403)
        f_ro = ServerFixture(allow_motion=False)
        try:
            wait_reachable(f_ro.hub)
            code, _ = post(f_ro.port, "/api/action",
                           {"action": "goto_pose", "pose": "source_above", "confirm": True})
            self.assertEqual(code, 403)
        finally:
            f_ro.close()

        # 2. With --allow-motion: confirm, pose validation, mode check, and real go_home delegation
        f = ServerFixture(allow_motion=True)
        try:
            wait_reachable(f.hub)
            # Missing confirm:true -> 400
            code, _ = post(f.port, "/api/action", {"action": "goto_pose", "pose": "source_above"})
            self.assertEqual(code, 400)

            # Invalid / metadata / missing pose names refused
            for bad_pose in ("bogus_pose", "_about", "", None):
                code, body = post(f.port, "/api/action",
                                  {"action": "goto_pose", "pose": bad_pose, "confirm": True})
                self.assertEqual(code, 200)
                j = json.loads(body)
                self.assertFalse(j["ok"], f"bad pose {bad_pose!r} should be refused")
                self.assertIn("unknown or disallowed pose", j["error"])

            # Refused when arm is not ready
            f.fake.trigger_protective_stop()
            time.sleep(0.25)
            code, body = post(f.port, "/api/action",
                              {"action": "goto_pose", "pose": "source_above", "confirm": True})
            self.assertEqual(code, 200)
            self.assertFalse(json.loads(body)["ok"])

            # Restore ready mode and verify go_home is called verbatim with pose="source_above"
            with f.fake._lock:
                f.fake._mode = "ready"
            time.sleep(0.25)

            seen = []
            import forgis.cell as cell_mod
            orig_go_home = cell_mod.go_home

            def spy_go_home(cell, *a, **kw):
                seen.append((a, kw))
                return orig_go_home(cell, *a, **kw)

            with unittest.mock.patch.object(cell_mod, "go_home", side_effect=spy_go_home):
                code, body = post(f.port, "/api/action",
                                  {"action": "goto_pose", "pose": "source_above", "confirm": True})
                self.assertEqual(code, 200)
                j = json.loads(body)
                self.assertTrue(j["ok"], j)
                self.assertEqual(j.get("pose"), "source_above")
                # Wait for worker thread completion
                t0 = time.monotonic()
                while time.monotonic() - t0 < 5.0:
                    last = (f.hub.snapshot[0].get("motion") or {}).get("last")
                    if last and last.get("action") == "goto_pose":
                        break
                    time.sleep(0.05)

            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0][1].get("pose"), "source_above")
            self.assertAlmostEqual(seen[0][1].get("speed"), 0.1)
            self.assertTrue(seen[0][1].get("lift"))
            self.assertTrue(callable(seen[0][1].get("should_stop")))
            last = f.hub.snapshot[0]["motion"]["last"]
            self.assertTrue(last["ok"], last)
            self.assertEqual(last["pose"], "source_above")
            self.assertTrue(any("goto_pose(source_above)" in e["msg"] for e in f.hub.logs.all()))
        finally:
            f.close()


class TestOverlayAndFrameServer(unittest.TestCase):
    """Read-only cam2 detect overlay (never calls cell.image) + Jetson frame server fetch & fallback."""

    def test_overlay_detect_uses_cached_jpeg_only_and_never_calls_cell_image(self):
        import cv2
        import numpy as np

        img_calls = []

        class CountingCell(FakeCell):
            def image(self, camera="cam1"):
                img_calls.append(camera)
                return super().image(camera)

        # Build a synthetic 640x480 cam2 frame containing a bright blue block near centre
        bgr = np.full((480, 640, 3), 120, np.uint8)
        cv2.rectangle(bgr, (280, 195), (360, 275), (200, 80, 20), -1)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        self.assertTrue(ok)
        raw_jpg = buf.tobytes()

        cell = CountingCell()
        f = ServerFixture(fake=cell, allow_motion=False, cam_fps=0.1)
        try:
            # Pause camera poller and seed cache directly to prove overlay never triggers cell.image()
            f.hub.set_cam_pause(True)
            time.sleep(0.15)
            calls_before = len(img_calls)
            f.hub._cam_frame["cam2"] = raw_jpg
            f.hub._cam_meta["cam2"].update(last_t=time.time(), error=None, seq=7, source="cell")

            # Raw poll
            c1 = http_client.HTTPConnection("127.0.0.1", f.port, timeout=10)
            c1.request("GET", "/api/cam/cam2.jpg?v=ovtest")
            r1 = c1.getresponse()
            raw_out = r1.read()
            etag_raw = r1.getheader("ETag")
            c1.close()
            self.assertEqual(r1.status, 200)
            self.assertEqual(raw_out, raw_jpg)

            # Overlay poll: must return valid modified JPEG with distinct ETag and ZERO new cell.image() calls
            c2 = http_client.HTTPConnection("127.0.0.1", f.port, timeout=10)
            c2.request("GET", "/api/cam/cam2.jpg?v=ovtest&overlay=detect")
            r2 = c2.getresponse()
            ov_out = r2.read()
            etag_ov = r2.getheader("ETag")
            c2.close()
            self.assertEqual(r2.status, 200)
            self.assertTrue(ov_out.startswith(b"\xff\xd8"))
            self.assertNotEqual(ov_out, raw_out)
            self.assertNotEqual(etag_ov, etag_raw)

            # Second overlay poll with If-None-Match returns 304 without re-encoding or calling cell.image()
            c3 = http_client.HTTPConnection("127.0.0.1", f.port, timeout=10)
            c3.request("GET", "/api/cam/cam2.jpg?v=ovtest&overlay=detect",
                       headers={"If-None-Match": etag_ov})
            r3 = c3.getresponse()
            r3.read()
            c3.close()
            self.assertEqual(r3.status, 304)
            self.assertEqual(len(img_calls), calls_before,
                             "overlay=detect must NEVER call cell.image()")
        finally:
            f.close()

    def test_frame_server_http_fetch_and_clean_fallback_to_cell(self):
        import struct
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from urllib.parse import parse_qs, urlparse
        from forgis.frame_client import FrameServerCams

        fs_jpg = FakeCell().image("cam2")
        fs_hits = []
        fail_fs = [False]

        class MockFrameServer(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.headers.get("Authorization") != "Bearer test-fs-tok":
                    self.send_response(401)
                    self.end_headers()
                    return
                if fail_fs[0]:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b"down")
                    return
                q = parse_qs(urlparse(self.path).query)
                cams = [c for c in (q.get("cams", [""])[0]).split(",") if c]
                fs_hits.extend(cams)
                now = time.time()
                meta = {"frames": [{"camera": c, "bytes": len(fs_jpg), "stamp": now, "age_s": 0.01} for c in cams]}
                meta_b = json.dumps(meta).encode()
                body = struct.pack(">I", len(meta_b)) + meta_b + b"".join(fs_jpg for _ in cams)
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = HTTPServer(("127.0.0.1", 0), MockFrameServer)
        fs_port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))

        cell_img_calls = []

        class CountingCell(FakeCell):
            def image(self, camera="cam1"):
                cell_img_calls.append(camera)
                return super().image(camera)

        fs_client = FrameServerCams(f"http://127.0.0.1:{fs_port}", token="test-fs-tok")
        f = ServerFixture(fake=CountingCell(), allow_motion=False, cam_fps=5.0, frame_client=fs_client)
        try:
            # Poll cam2 until frame_server delivers a frame
            t0 = time.monotonic()
            got_fs = False
            while time.monotonic() - t0 < 3.0:
                code, body = req(f.port, "GET", "/api/cam/cam2.jpg?v=fsviewer")
                if code == 200 and body == fs_jpg:
                    got_fs = True
                    break
                time.sleep(0.05)
            self.assertTrue(got_fs, "cam2 frame did not arrive from mock frame server")
            self.assertIn("cam2", fs_hits)
            self.assertEqual(cell_img_calls, [], "frame_server path must not hit cell.image()")
            self.assertEqual(f.hub._cam_meta["cam2"]["source"], "frame_server")

            # Simulate frame server failure -> clean fallback to cell.image()
            fail_fs[0] = True
            t1 = time.monotonic()
            while time.monotonic() - t1 < 3.0:
                req(f.port, "GET", "/api/cam/cam2.jpg?v=fsviewer")
                if f.hub._cam_meta["cam2"]["source"] == "cell":
                    break
                time.sleep(0.05)
            self.assertEqual(f.hub._cam_meta["cam2"]["source"], "cell")
            self.assertIn("cam2", cell_img_calls)
            self.assertTrue(any("frame server fallback" in e["msg"] for e in f.hub.logs.all()))
        finally:
            f.close()


class TestRunStatusAndPause(unittest.TestCase):
    """Cross-process run_status.json freshness + cooperative POST /api/run/pause latch."""

    def test_run_status_missing_fresh_stale_and_corrupt(self):
        from forgis.monitor import controls

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "run_status.json"
            with unittest.mock.patch.object(controls, "RUN_STATUS_PATH", sp):
                # Missing
                st0 = controls.read_run_status()
                self.assertFalse(st0["present"])
                self.assertFalse(st0["stale"])

                # Fresh
                sp.write_text(json.dumps({
                    "runner": "pickrim_bench",
                    "stage": "STAGE2_PICK",
                    "cycle": 3,
                    "kit_progress": "2/5",
                    "last_verdict": "blue open INTACT",
                    "active_block": "blue",
                    "updated_at": time.time(),
                }), encoding="utf-8")
                st1 = controls.read_run_status()
                self.assertTrue(st1["present"])
                self.assertFalse(st1["stale"])
                self.assertEqual(st1["data"]["runner"], "pickrim_bench")
                self.assertEqual(st1["data"]["cycle"], 3)

                # Stale (> 10 s)
                sp.write_text(json.dumps({
                    "runner": "pickrim_bench",
                    "stage": "IDLE",
                    "updated_at": time.time() - 25.0,
                }), encoding="utf-8")
                st2 = controls.read_run_status()
                self.assertTrue(st2["present"])
                self.assertTrue(st2["stale"])

                # Corrupt JSON fails safely
                sp.write_text("{not-json", encoding="utf-8")
                st3 = controls.read_run_status()
                self.assertTrue(st3["present"])
                self.assertTrue(st3["stale"])
                self.assertIn("invalid JSON", st3["error"])

    def test_pause_after_cycle_api_toggle_and_fake_default_isolation(self):
        from forgis.monitor import controls

        with tempfile.TemporaryDirectory() as td:
            pl = Path(td) / "pause_after_cycle"
            sp = Path(td) / "run_status.json"
            with unittest.mock.patch.object(controls, "PAUSE_LATCH", pl), \
                    unittest.mock.patch.object(controls, "RUN_STATUS_PATH", sp):
                # Works even with allow_motion=False (cooperative), still needs X-Monitor header
                f = ServerFixture(allow_motion=False)
                try:
                    wait_reachable(f.hub)
                    code_no_hdr, _ = post(f.port, "/api/run/pause", {"paused": True}, monitor=False)
                    self.assertEqual(code_no_hdr, 403)

                    # HIGH #1: Without a fresh runner reporting pause_supported=true, arming returns 409 Conflict
                    code_409, body_409 = post(f.port, "/api/run/pause", {"paused": True})
                    self.assertEqual(code_409, 409)
                    j409 = json.loads(body_409)
                    self.assertFalse(j409["ok"])
                    self.assertFalse(j409["supported"])
                    self.assertIn("pause_supported=true", j409["error"])
                    self.assertFalse(pl.exists())
                    self.assertFalse(f.hub.snapshot[0]["pause_after_cycle"]["supported"])

                    # Stale or pause_supported:false runner also returns 409
                    sp.write_text(json.dumps({
                        "runner": "pickrim_bench",
                        "stage": "STAGE2_PICK",
                        "pause_supported": False,
                        "updated_at": time.time(),
                    }), encoding="utf-8")
                    code_409b, _ = post(f.port, "/api/run/pause", {"paused": True})
                    self.assertEqual(code_409b, 409)
                    self.assertFalse(pl.exists())

                    sp.write_text(json.dumps({
                        "runner": "pickrim_bench",
                        "stage": "STAGE2_PICK",
                        "pause_supported": True,
                        "updated_at": time.time() - 25.0,
                    }), encoding="utf-8")
                    code_409c, _ = post(f.port, "/api/run/pause", {"paused": True})
                    self.assertEqual(code_409c, 409)
                    self.assertFalse(pl.exists())

                    # Fresh runner explicitly reporting pause_supported:true -> arm (200) & clear (200)
                    sp.write_text(json.dumps({
                        "runner": "pickrim_bench",
                        "stage": "STAGE2_PICK",
                        "pause_supported": True,
                        "updated_at": time.time(),
                    }), encoding="utf-8")
                    code, body = post(f.port, "/api/run/pause", {"paused": True})
                    self.assertEqual(code, 200)
                    j = json.loads(body)
                    self.assertTrue(j["ok"])
                    self.assertTrue(j["paused"])
                    self.assertTrue(j["supported"])
                    self.assertTrue(pl.is_file())
                    ts = float(pl.read_text().strip())
                    self.assertGreater(ts, 0.0)
                    self.assertTrue(f.hub.snapshot[0]["pause_after_cycle"]["paused"])
                    self.assertTrue(f.hub.snapshot[0]["pause_after_cycle"]["supported"])

                    code2, body2 = post(f.port, "/api/run/pause", {"paused": False})
                    self.assertEqual(code2, 200)
                    j2 = json.loads(body2)
                    self.assertTrue(j2["ok"])
                    self.assertFalse(j2["paused"])
                    self.assertFalse(pl.exists())
                    self.assertFalse(f.hub.snapshot[0]["pause_after_cycle"]["paused"])
                    self.assertTrue(any("pause_after_cycle enabled" in e["msg"] for e in f.hub.logs.all()))
                    self.assertTrue(any("pause_after_cycle cleared" in e["msg"] for e in f.hub.logs.all()))

                    # Clearing a stale pause latch (paused=false) succeeds even when no runner reports
                    pl.write_text(f"{time.time()!r}\n", encoding="utf-8")
                    sp.unlink(missing_ok=True)
                    code3, body3 = post(f.port, "/api/run/pause", {"paused": False})
                    self.assertEqual(code3, 200)
                    self.assertTrue(json.loads(body3)["ok"])
                    self.assertFalse(pl.exists())
                finally:
                    f.close()

        # Under --fake with default (un-overridden) path, set_pause_after_cycle simulates and never touches ~/.forgis
        fresh_supported = {"present": True, "stale": False, "error": None, "data": {"pause_supported": True}}
        with unittest.mock.patch.object(controls, "PAUSE_LATCH", controls._DEFAULT_PAUSE_LATCH), \
                unittest.mock.patch.object(controls, "_INITIAL_PAUSE_LATCH", controls._DEFAULT_PAUSE_LATCH), \
                unittest.mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FORGIS_PAUSE_LATCH", None)
            with unittest.mock.patch.object(Path, "write_text", side_effect=AssertionError("must not write")):
                res_deny = controls.set_pause_after_cycle(
                    FakeCell(), True, run_status={"present": False, "stale": False, "error": None, "data": None}
                )
                self.assertFalse(res_deny["ok"])
                self.assertEqual(res_deny["status"], 409)
                res = controls.set_pause_after_cycle(FakeCell(), True, run_status=fresh_supported)
            self.assertTrue(res["ok"])
            self.assertTrue(res["paused"])
            self.assertTrue(res["simulated"])
            self.assertTrue(res["supported"])


class TestSafetyReviewFixes(unittest.TestCase):
    """Regression tests for PR #59 safety review items (#1-#5) and L1-L3."""

    def test_ui_safety_labels_and_guards(self):
        static_dir = ROOT / "forgis" / "monitor" / "static"
        html = (static_dir / "index.html").read_text(encoding="utf-8")
        js = (static_dir / "app.js").read_text(encoding="utf-8")
        # #1: Pause button disabled by default and clearly labeled until runner opts in
        self.assertIn('id="run-pause" disabled>Pause after cycle (not wired to any runner yet)<', html)
        self.assertIn("Pause after cycle (not wired to any runner yet)", js)
        # #2: Run status never misleadingly claims "no active runner"
        self.assertIn("Run status unknown (no runner reporting)", html)
        self.assertIn("Run status unknown (no runner reporting)", js)
        self.assertNotIn("no active runner", html.lower())
        self.assertNotIn("no active runner", js.lower())
        # #3: Confirm warning tells operator to stop the bench / active script first
        self.assertIn("Stop the bench / any active script first!", js)

    def test_concurrent_runner_guard_blocks_motion_and_allows_freedrive_off(self):
        from forgis.monitor import controls

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "run_status.json"
            with unittest.mock.patch.object(controls, "RUN_STATUS_PATH", sp):
                f = ServerFixture(allow_motion=True)
                try:
                    wait_reachable(f.hub)
                    # 1. Fresh run_status with active:true refuses motion actions
                    sp.write_text(json.dumps({
                        "runner": "pickrim_bench",
                        "active": True,
                        "stage": "STAGE2_PICK",
                        "updated_at": time.time(),
                    }), encoding="utf-8")
                    for body in (
                        {"action": "go_home", "confirm": True},
                        {"action": "goto_pose", "pose": "source_above", "confirm": True},
                        {"action": "gripper_open", "confirm": True},
                    ):
                        code, resp = post(f.port, "/api/action", body)
                        self.assertEqual(code, 200)
                        j = json.loads(resp)
                        self.assertFalse(j["ok"], f"{body} should be refused while runner active")
                        self.assertIn("stop the bench / active script first", j["error"].lower())

                    # 2. Fresh run_status with non-idle stage (without explicit active key) also refuses
                    sp.write_text(json.dumps({
                        "runner": "pickrim_bench",
                        "stage": "STAGE3_INSPECT",
                        "updated_at": time.time(),
                    }), encoding="utf-8")
                    self.assertIsNotNone(controls.precondition(f.hub, "go_home"))

                    # 3. freedrive_off is STILL allowed even while an external runner is active
                    with f.fake._lock:
                        f.fake._mode = "freedrive"
                    time.sleep(0.25)
                    self.assertIsNone(controls.precondition(f.hub, "freedrive_off"))

                    # 4. Restore ready mode: idle/done/stopped/error, active:false, or stale allow motion again
                    with f.fake._lock:
                        f.fake._mode = "ready"
                    time.sleep(0.25)
                    for st_obj in (
                        {"runner": "pickrim_bench", "stage": "idle", "updated_at": time.time()},
                        {"runner": "pickrim_bench", "stage": "DONE", "updated_at": time.time()},
                        {"runner": "pickrim_bench", "stage": "stopped", "updated_at": time.time()},
                        {"runner": "pickrim_bench", "stage": "error", "updated_at": time.time()},
                        {"runner": "pickrim_bench", "active": False, "stage": "STAGE2_PICK", "updated_at": time.time()},
                        {"runner": "pickrim_bench", "active": True, "stage": "STAGE2_PICK", "updated_at": time.time() - 25.0},
                    ):
                        sp.write_text(json.dumps(st_obj), encoding="utf-8")
                        self.assertIsNone(controls.precondition(f.hub, "go_home"), st_obj)
                finally:
                    f.close()

    def test_stop_before_action_mid_stall_returns_409_and_zero_motion(self):
        """#4 repro: STOP arrives during a 0.4 s stall inside start_action() -> 409 & 0 move_j/move_l calls."""
        motion_calls = []

        class SpyCell(FakeCell):
            def move_j(self, *a, **kw):
                motion_calls.append(("move_j", a, kw))
                return super().move_j(*a, **kw)

            def move_l(self, *a, **kw):
                motion_calls.append(("move_l", a, kw))
                return super().move_l(*a, **kw)

        f = ServerFixture(fake=SpyCell(), allow_motion=True)
        try:
            wait_reachable(f.hub)
            entered_stall = threading.Event()
            orig_add = f.hub.logs.add

            def stalled_add(level, source, msg):
                if source == "action" and "requested" in msg:
                    entered_stall.set()
                    time.sleep(0.4)
                return orig_add(level, source, msg)

            result = {}

            def fire_action():
                code, body = post(f.port, "/api/action",
                                  {"action": "goto_pose", "pose": "source_above", "confirm": True})
                result["code"] = code
                result["body"] = json.loads(body)

            with unittest.mock.patch.object(f.hub.logs, "add", side_effect=stalled_add):
                t = threading.Thread(target=fire_action, daemon=True)
                t.start()
                self.assertTrue(entered_stall.wait(2.0), "start_action never reached log stall")
                time.sleep(0.05)
                f.hub.stop(reason="operator STOP mid-stall")
                t.join(5.0)

            self.assertEqual(result.get("code"), 409, result)
            self.assertFalse(result["body"]["ok"])
            self.assertIn("stopped before start", result["body"]["error"])
            time.sleep(0.2)
            self.assertEqual(motion_calls, [], f"zero motion allowed after STOP, got {motion_calls}")
            self.assertFalse(f.hub._busy)
        finally:
            f.close()

    def test_goto_pose_allowlist_excludes_low_and_non_above_poses(self):
        """#5: valid_poses() allows only 'home' or '*_above' with FK TCP z >= transit_z (>= 0.24 m)."""
        import forgis.cell as cell_mod
        from forgis.monitor import controls

        real_poses = json.loads(Path(cell_mod.POSES).read_text(encoding="utf-8"))
        # Realistic low table-level joint pose with FK TCP z ~ 0.199 m (< 0.24 m)
        low_joints = [-130.0, -84.05, 106.14, -92.54, -92.41, -21.81]
        self.assertLess(controls._pose_fk_z_m(low_joints), controls.POSE_MIN_TCP_Z_M)

        synthetic = {
            "_about": {"note": "synthetic test poses"},
            "home": real_poses["home"],
            "source_above": real_poses["source_above"],
            "bin_bottom": real_poses["source_above"],  # high joints, but name is NOT home/*_above
            "low_above": {"joints_deg": low_joints},   # *_above name, but FK z < 0.24 m
            "bad_above": {"joints_deg": [0.0, 1.0]},   # malformed joint count
        }

        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "poses.json"
            pfile.write_text(json.dumps(synthetic), encoding="utf-8")
            with unittest.mock.patch.object(cell_mod, "POSES", pfile):
                self.assertEqual(controls.valid_poses(), ("home", "source_above"))
                f = ServerFixture(allow_motion=True)
                try:
                    wait_reachable(f.hub)
                    snap_poses = f.hub.snapshot[0]["poses"]
                    self.assertEqual(snap_poses, ["home", "source_above"])
                    for forbidden in ("bin_bottom", "low_above", "bad_above", "_about"):
                        code, body = post(f.port, "/api/action",
                                          {"action": "goto_pose", "pose": forbidden, "confirm": True})
                        self.assertEqual(code, 200)
                        j = json.loads(body)
                        self.assertFalse(j["ok"], f"{forbidden} must be rejected")
                        self.assertIn("unknown or disallowed pose", j["error"])
                finally:
                    f.close()

    def test_overlay_detect_per_frame_cache_renders_once_for_multiple_clients(self):
        """L1: N concurrent overlay=detect clients render at most once per raw frame ETag."""
        import forgis.monitor.overlay as ov_mod

        orig_render = ov_mod.render_detect_overlay
        render_calls = []

        def spy_render(jpg):
            render_calls.append(len(jpg))
            time.sleep(0.05)  # widen concurrency window so simultaneous clients coalesce on render lock
            return orig_render(jpg)

        f = ServerFixture(allow_motion=False, cam_fps=5.0)
        try:
            # Wait for initial cam2 frame, then pause camera loop so seq stays fixed
            t0 = time.monotonic()
            while time.monotonic() - t0 < 3.0:
                code, _ = req(f.port, "GET", "/api/cam/cam2.jpg?v=warmup")
                if code == 200:
                    break
                time.sleep(0.05)
            f.hub.set_cam_pause(True)
            time.sleep(0.1)

            with unittest.mock.patch.object(ov_mod, "render_detect_overlay", side_effect=spy_render):
                results = []
                lock = threading.Lock()
                barrier = threading.Barrier(4)

                def fetch(idx):
                    barrier.wait(timeout=3.0)
                    c = http_client.HTTPConnection("127.0.0.1", f.port, timeout=10)
                    c.request("GET", f"/api/cam/cam2.jpg?v=c{idx}&overlay=detect")
                    r = c.getresponse()
                    data = r.read()
                    etag = r.getheader("ETag")
                    c.close()
                    with lock:
                        results.append((r.status, etag, data))

                threads = [threading.Thread(target=fetch, args=(i,), daemon=True) for i in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(5.0)

                self.assertEqual(len(results), 4)
                self.assertTrue(all(st == 200 for st, _, _ in results))
                etags = {et for _, et, _ in results}
                bodies = {b for _, _, b in results}
                self.assertEqual(len(etags), 1)
                self.assertEqual(len(bodies), 1)
                self.assertEqual(len(render_calls), 1, f"expected 1 render for 4 clients, got {len(render_calls)}")

                # 304 Not Modified must not render
                ov_etag = next(iter(etags))
                c304 = http_client.HTTPConnection("127.0.0.1", f.port, timeout=10)
                c304.request("GET", "/api/cam/cam2.jpg?v=c0&overlay=detect",
                             headers={"If-None-Match": ov_etag})
                r304 = c304.getresponse()
                r304.read()
                c304.close()
                self.assertEqual(r304.status, 304)
                self.assertEqual(len(render_calls), 1)

                # Advancing raw frame seq triggers exactly one new render across 2 viewers
                f.hub._cam_meta["cam2"]["seq"] += 1
                for idx in (10, 11):
                    c = http_client.HTTPConnection("127.0.0.1", f.port, timeout=10)
                    c.request("GET", f"/api/cam/cam2.jpg?v=c{idx}&overlay=detect")
                    r = c.getresponse()
                    r.read()
                    new_etag = r.getheader("ETag")
                    c.close()
                    self.assertEqual(r.status, 200)
                    self.assertNotEqual(new_etag, ov_etag)
                self.assertEqual(len(render_calls), 2)
        finally:
            f.close()

    def test_frame_server_fallback_is_throttled(self):
        """L2: failing frame server throttles fallback image_cell.image() to <= once per interval."""
        class FailingFrameClient:
            def image(self, cam):
                raise RuntimeError("frame server down")

        cell_img_calls = []

        class CountingCell(FakeCell):
            def image(self, camera="cam1"):
                cell_img_calls.append((camera, time.monotonic()))
                return super().image(camera)

        f = ServerFixture(
            fake=CountingCell(),
            allow_motion=False,
            cam_fps=10.0,
            frame_client=FailingFrameClient(),
            frame_server_fallback_interval_s=2.0,
        )
        try:
            # Keep cam2 active for ~0.9 s at 10 fps: without throttling this would fire ~9 cell.image() calls
            t0 = time.monotonic()
            while time.monotonic() - t0 < 0.9:
                req(f.port, "GET", "/api/cam/cam2.jpg?v=throttle")
                time.sleep(0.1)
            cam2_calls = [t for c, t in cell_img_calls if c == "cam2"]
            self.assertEqual(len(cam2_calls), 1,
                             f"expected 1 throttled fallback in 0.9 s (interval=2.0 s), got {len(cam2_calls)}")
        finally:
            f.close()

    def test_go_home_ignores_body_pose_field(self):
        """L3: go_home ignores any untrusted pose field in the JSON body; always executes & logs 'home'."""
        import forgis.cell as cell_mod

        seen = []
        orig_go_home = cell_mod.go_home

        def spy_go_home(cell, *a, **kw):
            seen.append((a, kw))
            return orig_go_home(cell, *a, **kw)

        f = ServerFixture(allow_motion=True)
        try:
            wait_reachable(f.hub)
            with unittest.mock.patch.object(cell_mod, "go_home", side_effect=spy_go_home):
                code, body = post(f.port, "/api/action",
                                  {"action": "go_home", "pose": "reject_above", "confirm": True})
                self.assertEqual(code, 200)
                j = json.loads(body)
                self.assertTrue(j["ok"], j)
                self.assertEqual(j.get("pose"), "home")
                t0 = time.monotonic()
                while time.monotonic() - t0 < 5.0:
                    last = (f.hub.snapshot[0].get("motion") or {}).get("last")
                    if last and last.get("action") == "go_home":
                        break
                    time.sleep(0.05)

            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0][1].get("pose"), "home")
            last = f.hub.snapshot[0]["motion"]["last"]
            self.assertTrue(last["ok"], last)
            self.assertEqual(last.get("pose"), "home")
            action_msgs = [e["msg"] for e in f.hub.logs.all() if e.get("source") == "action"]
            self.assertTrue(any("go_home(home)" in m for m in action_msgs), action_msgs)
            self.assertFalse(any("reject_above" in m for m in action_msgs), action_msgs)
        finally:
            f.close()


class TestMonitorFollowups(unittest.TestCase):
    """Regression tests for PR #59 follow-ups (#311 items 1-4)."""

    def test_run_status_strict_parsing_and_fail_closed(self):
        """#311 item 1: empty/corrupt/non-UTF-8 and truthy active fail closed; advisory vs live status clear."""
        from forgis.monitor import controls

        static_dir = ROOT / "forgis" / "monitor" / "static"
        html = (static_dir / "index.html").read_text(encoding="utf-8")
        js = (static_dir / "app.js").read_text(encoding="utf-8")
        self.assertIn("advisory until a runner writes ~/.forgis/run_status.json", html)
        self.assertIn("advisory until a runner writes ~/.forgis/run_status.json", js)
        self.assertIn("parseActiveFlag", js)
        self.assertIn("parse_error", js)

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "run_status.json"
            with unittest.mock.patch.object(controls, "RUN_STATUS_PATH", sp):
                # Missing -> advisory, motion allowed
                st_missing = controls.read_run_status()
                self.assertFalse(st_missing["present"])
                self.assertTrue(st_missing["advisory"])
                self.assertIsNone(st_missing["stale_s"])
                self.assertIsNone(st_missing["parse_error"])

                f = ServerFixture(allow_motion=True)
                try:
                    wait_reachable(f.hub)
                    self.assertIsNone(controls.precondition(f.hub, "go_home"))

                    # Empty, whitespace-only, invalid JSON, non-object JSON, non-UTF-8, bad/future updated_at -> FAIL CLOSED!
                    bad_payloads = [
                        b"",
                        b"   \n\t ",
                        b"{truncated",
                        b"[1, 2, 3]",
                        b"\xff\xfe\x00\x80bad-utf8",
                        json.dumps({"runner": "bench", "stage": "idle", "updated_at": "not-a-float"}).encode(),
                        json.dumps({"runner": "bench", "stage": "idle", "updated_at": True}).encode(),
                        json.dumps({"runner": "bench", "stage": "idle", "updated_at": time.time() + 180.0}).encode(),
                    ]
                    for raw in bad_payloads:
                        sp.write_bytes(raw)
                        rs = controls.read_run_status()
                        self.assertTrue(rs["present"], raw)
                        self.assertIsNotNone(rs["parse_error"], raw)
                        self.assertFalse(rs["advisory"], raw)
                        why = controls.precondition(f.hub, "go_home")
                        self.assertIsNotNone(why, f"corrupt payload {raw!r} must fail closed")
                        self.assertIn("unreadable/corrupt", why)
                        # freedrive_off and recover stay exempt even when run_status.json is corrupt
                        with f.fake._lock:
                            f.fake._mode = "freedrive"
                        self.assertTrue(wait_until(lambda: (f.hub.snapshot[0].get("state") or {}).get("mode") == "freedrive"))
                        self.assertIsNone(controls.precondition(f.hub, "freedrive_off"))
                        with f.fake._lock:
                            f.fake._mode = "protective_stop"
                        self.assertTrue(wait_until(lambda: (f.hub.snapshot[0].get("state") or {}).get("mode") == "protective_stop"))
                        self.assertIsNone(controls.precondition(f.hub, "recover"))
                        with f.fake._lock:
                            f.fake._mode = "ready"
                        self.assertTrue(wait_until(lambda: (f.hub.snapshot[0].get("state") or {}).get("mode") == "ready"))

                    # Truthy active values ('true', '1', 1, 'running', True, etc.) & empty {} -> BLOCK motion!
                    for active_val in (True, "true", "TRUE", "1", 1, 2, "running", "yes"):
                        sp.write_text(json.dumps({
                            "runner": "pickrim_bench",
                            "active": active_val,
                            "stage": "idle",
                            "updated_at": time.time(),
                        }), encoding="utf-8")
                        why = controls.precondition(f.hub, "go_home")
                        self.assertIsNotNone(why, f"active={active_val!r} must block motion")

                    # recover stays exempt even while an external runner is actively reporting
                    with f.fake._lock:
                        f.fake._mode = "protective_stop"
                    self.assertTrue(wait_until(lambda: (f.hub.snapshot[0].get("state") or {}).get("mode") == "protective_stop"))
                    self.assertIsNone(controls.precondition(f.hub, "recover"))
                    with f.fake._lock:
                        f.fake._mode = "ready"
                    self.assertTrue(wait_until(lambda: (f.hub.snapshot[0].get("state") or {}).get("mode") == "ready"))

                    sp.write_text(json.dumps({"runner": "pickrim_bench", "updated_at": time.time()}), encoding="utf-8")
                    self.assertIsNotNone(controls.precondition(f.hub, "go_home"))

                    # Explicit falsy active values -> allow motion, live status (advisory=False)
                    for active_val in (False, "false", "0", 0, "no", "idle", "stopped"):
                        sp.write_text(json.dumps({
                            "runner": "pickrim_bench",
                            "active": active_val,
                            "stage": "STAGE2_PICK",
                            "updated_at": time.time(),
                        }), encoding="utf-8")
                        rs = controls.read_run_status()
                        self.assertFalse(rs["stale"])
                        self.assertFalse(rs["advisory"])
                        self.assertIsNotNone(rs["stale_s"])
                        self.assertIsNone(rs["parse_error"])
                        self.assertIsNone(controls.precondition(f.hub, "go_home"), f"active={active_val!r} should allow")

                    # Stale (> 10 s) -> clearly marked stale + advisory, allows motion
                    sp.write_text(json.dumps({
                        "runner": "pickrim_bench",
                        "active": True,
                        "stage": "STAGE2_PICK",
                        "updated_at": time.time() - 25.0,
                    }), encoding="utf-8")
                    rs_stale = controls.read_run_status()
                    self.assertTrue(rs_stale["stale"])
                    self.assertTrue(rs_stale["advisory"])
                    self.assertGreater(rs_stale["stale_s"], 10.0)
                    self.assertIsNone(rs_stale["parse_error"])
                    self.assertIsNone(controls.precondition(f.hub, "go_home"))
                finally:
                    f.close()

    def test_non_utf8_run_status_and_poller_error_never_kill_state_loop(self):
        """#311 item 3: non-UTF-8 run_status.json and unexpected _build errors never kill state-poller thread."""
        from forgis.monitor import controls

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "run_status.json"
            sp.write_bytes(b"\xff\xfe\x80\x81not-utf8")
            with unittest.mock.patch.object(controls, "RUN_STATUS_PATH", sp):
                f = ServerFixture(allow_motion=True, state_hz=20)
                try:
                    wait_reachable(f.hub)
                    state_thread = next(t for t in f.hub._threads if t.name == "state-poller")
                    self.assertTrue(state_thread.is_alive())
                    snap0, seq0 = f.hub.snapshot
                    self.assertIsNotNone(snap0["run_status"]["parse_error"])
                    self.assertIn("UTF-8", snap0["run_status"]["parse_error"])

                    # Wait until poller advances snapshots and stays alive
                    self.assertTrue(wait_until(lambda: f.hub.snapshot[1] > seq0 + 1))
                    self.assertTrue(state_thread.is_alive(), "state-poller died on non-UTF-8 run_status.json")

                    # Recover when file becomes valid JSON
                    sp.write_text(json.dumps({"runner": "bench", "stage": "idle", "updated_at": time.time()}),
                                  encoding="utf-8")
                    self.assertTrue(wait_until(lambda: f.hub.snapshot[0]["run_status"]["parse_error"] is None))

                    # Inject transient unexpected exception inside _build -> poller logs, publishes unreachable fallback & survives!
                    boom_left = [2]
                    orig_build = f.hub._build

                    def flaky_build(*a, **kw):
                        if boom_left[0] > 0:
                            boom_left[0] -= 1
                            raise RuntimeError("transient build boom")
                        return orig_build(*a, **kw)

                    with unittest.mock.patch.object(f.hub, "_build", side_effect=flaky_build):
                        self.assertTrue(wait_until(lambda: not f.hub.snapshot[0].get("reachable"), timeout=3.0))
                        self.assertTrue((f.hub.snapshot[0].get("staleness") or {}).get("stale"))
                    self.assertTrue(state_thread.is_alive(), "state-poller died on transient _build error")
                    self.assertTrue(wait_until(lambda: f.hub.snapshot[0].get("reachable"), timeout=3.0))
                    self.assertTrue(any("state poller" in e["msg"] for e in f.hub.logs.all()))
                finally:
                    f.close()

    def test_inflight_motion_stop_followup_resends_stop_and_logs_accurately(self):
        """#311 item 2: STOP during slow in-flight move_j re-sends stop() until RPC returns + grace, and logs accurately."""
        import forgis.cell as cell_mod

        entered_move = threading.Event()
        release_move = threading.Event()
        move_returned_t = [None]
        stop_times = []
        stop_lock = threading.Lock()

        class SlowMoveJCell(FakeCell):
            def move_j(self, joints, speed=0.1, accel=0.3):
                entered_move.set()
                release_move.wait(timeout=3.0)
                move_returned_t[0] = time.monotonic()
                return {"ok": True}

            def stop(self):
                with stop_lock:
                    stop_times.append(time.monotonic())
                return super().stop()

        f = ServerFixture(
            fake=SlowMoveJCell(),
            allow_motion=True,
            inflight_stop_interval_s=0.06,
            inflight_stop_grace_s=0.06,
            inflight_stop_max_s=3.0,
        )
        try:
            wait_reachable(f.hub)
            # Patch go_home to invoke a single guarded move_j directly
            def simple_go_home(cell, **kw):
                return cell.move_j([0.0] * 6, speed=0.1)

            with unittest.mock.patch.object(cell_mod, "go_home", side_effect=simple_go_home):
                code, body = post(f.port, "/api/action", {"action": "go_home", "confirm": True})
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(body)["ok"])
                self.assertTrue(entered_move.wait(2.0), "move_j never entered in-flight state")

                t_stop0 = time.monotonic()
                res = f.hub.stop(reason="button", trigger="test")
                stop_dt = time.monotonic() - t_stop0
                self.assertLess(stop_dt, 0.2, f"STOP blocked on in-flight move_j ({stop_dt:.3f} s)")
                self.assertTrue(res.get("inflight_followup"))
                followup_thr = f.hub._inflight_stop_thread

                # Wait until periodic follow-up stops fire while move_j is still in flight
                self.assertTrue(
                    wait_until(lambda: len(stop_times) >= 3, timeout=2.0),
                    f"expected periodic follow-up stops while in flight, got {len(stop_times)}",
                )

                # Release slow RPC and wait for action + grace follow-up thread to finish cleanly
                release_move.set()
                self.assertTrue(
                    wait_until(
                        lambda: (
                            not f.hub._busy
                            and f.hub._inflight_motion == 0
                            and f.hub._inflight_stop_thread is None
                            and (followup_thr is None or not followup_thr.is_alive())
                        ),
                        timeout=3.0,
                    )
                )

            self.assertFalse(f.hub._busy)
            self.assertEqual(f.hub._inflight_motion, 0)
            self.assertIsNone(f.hub._inflight_stop_thread)
            if followup_thr is not None:
                self.assertFalse(followup_thr.is_alive(), "follow-up stop thread leaked")
            self.assertIsNotNone(move_returned_t[0])
            with stop_lock:
                stops_after_return = [t for t in stop_times if t >= move_returned_t[0]]
            self.assertGreaterEqual(
                len(stops_after_return), 1,
                "expected at least one follow-up cell.stop() AFTER slow move_j returned",
            )
            last = f.hub.snapshot[0]["motion"]["last"]
            self.assertFalse(last["ok"])
            self.assertIn("already in flight", last["error"])
            self.assertNotIn("not sent", last["error"])
            stop_msgs = [e["msg"] for e in f.hub.logs.all() if e.get("source") == "stop"]
            self.assertTrue(any("follow-up active" in m for m in stop_msgs), stop_msgs)
            self.assertTrue(any("follow-up complete" in m for m in stop_msgs), stop_msgs)

            # Contrast: STOP before send accurately reports 'not sent' and makes 0 move_j calls
            from forgis.monitor.controls import _StopGuard, StopPressed
            move_calls = []

            class NoSendCell:
                def move_j(self, *a, **kw):
                    move_calls.append(a)
                    return {"ok": True}

            g = _StopGuard(NoSendCell(), f.hub, f.hub._stop_seq - 1)
            with self.assertRaises(StopPressed) as ctx:
                g.move_j([0.0] * 6)
            self.assertIn("not sent", str(ctx.exception))
            self.assertEqual(move_calls, [])
        finally:
            release_move.set()
            f.close()

    def test_valid_poses_rejects_floor_violation_and_tilt_over_30_deg(self):
        """#311 item 4: valid_poses() runs fk.evaluate and excludes table/floor violations AND tool tilt > 30 deg."""
        import forgis.cell as cell_mod
        from forgis import fk
        from forgis.monitor import controls

        # 1. All 5 real poses in config/poses.json pass (home, source_above, kit_above, reject_above, staging_above)
        real_valid = controls.valid_poses()
        for expected in ("home", "source_above", "kit_above", "reject_above", "staging_above"):
            self.assertIn(expected, real_valid)

        real_poses = json.loads(Path(cell_mod.POSES).read_text(encoding="utf-8"))
        # High TCP z (0.2687 m) and upright tilt (0.22 deg), YET elbow violates the table plane in fk.evaluate!
        elbow_floor_joints = [-134.89, 12.0, -100.0, -2.0, -89.86, -44.93]
        ev_floor = fk.evaluate([[math.radians(v) for v in elbow_floor_joints]])
        self.assertGreaterEqual(ev_floor["rows"][0]["tcp"][2], controls._min_pose_tcp_z_m())
        self.assertLessEqual(ev_floor["rows"][0]["tilt_deg"], controls.POSE_MAX_TILT_DEG)
        self.assertTrue(any(c < m for c, m in ev_floor["rows"][0]["clearance"].values()))

        # High TCP z (0.4628 m) and zero floor violations, YET tool tilt is 44.7 deg (> 30 deg)!
        tilted_joints = [-134.89, -110.01, 105.48, -40.73, -89.86, -44.93]
        ev_tilt = fk.evaluate([[math.radians(v) for v in tilted_joints]])
        self.assertGreaterEqual(ev_tilt["rows"][0]["tcp"][2], controls._min_pose_tcp_z_m())
        self.assertGreater(ev_tilt["rows"][0]["tilt_deg"], controls.POSE_MAX_TILT_DEG)

        synthetic = {
            "home": real_poses["home"],
            "source_above": real_poses["source_above"],
            "elbow_floor_above": {"joints_deg": elbow_floor_joints},
            "tilted_above": {"joints_deg": tilted_joints},
        }
        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "poses.json"
            pfile.write_text(json.dumps(synthetic), encoding="utf-8")
            with unittest.mock.patch.object(cell_mod, "POSES", pfile):
                self.assertEqual(controls.valid_poses(), ("home", "source_above"))
                f = ServerFixture(allow_motion=True)
                try:
                    wait_reachable(f.hub)
                    self.assertEqual(f.hub.snapshot[0]["poses"], ["home", "source_above"])
                    for bad in ("elbow_floor_above", "tilted_above"):
                        code, body = post(f.port, "/api/action",
                                          {"action": "goto_pose", "pose": bad, "confirm": True})
                        self.assertEqual(code, 200)
                        j = json.loads(body)
                        self.assertFalse(j["ok"], f"{bad} must be rejected")
                finally:
                    f.close()

    def test_fake_cell_stop_is_arm_only(self):
        """M1: FakeCell.stop() stops arm only; does not stop gripper motion or clear freedrive."""
        cell = FakeCell()
        # 1. stop() does NOT clear freedrive
        cell.freedrive(True)
        self.assertEqual(cell._mode, "freedrive")
        cell.stop()
        self.assertEqual(cell._mode, "freedrive")
        cell.freedrive(False)
        self.assertEqual(cell._mode, "ready")

        # 2. stop() does NOT stop gripper_close(); gripper_stop() does
        done = threading.Event()
        res_holder = []

        def run_close():
            res_holder.append(cell.gripper_close())
            done.set()

        t = threading.Thread(target=run_close, daemon=True)
        t.start()
        self.assertTrue(wait_until(lambda: cell._gripper_busy, timeout=2.0))
        cell.stop()
        time.sleep(0.08)
        self.assertTrue(cell._gripper_busy, "arm-only stop() must NOT stop gripper")
        cell.gripper_stop()
        self.assertTrue(done.wait(2.0))
        self.assertEqual(res_holder, ["stopped"])
        self.assertFalse(cell._gripper_busy)

    def test_inflight_gripper_close_landing_after_stop_stopped_by_gripper_stop(self):
        """M1(a): gripper_close landing 205 ms after STOP gets stopped by follow-up gripper_stop()."""
        from forgis.monitor.fake_cell import GRIPPER_CLOSED_M

        entered_rpc = threading.Event()
        stop_sent = threading.Event()
        gripper_stop_times = []
        landed_t = [None]

        class DelayedGripperCell(FakeCell):
            def gripper_close(self):
                entered_rpc.set()
                # Wait until STOP has fired, then simulate 205 ms Wi-Fi arrival delay before reaching cell
                stop_sent.wait(timeout=2.0)
                time.sleep(0.205)
                landed_t[0] = time.monotonic()
                return super().gripper_close()

            def gripper_stop(self):
                gripper_stop_times.append(time.monotonic())
                return super().gripper_stop()

        f = ServerFixture(
            fake=DelayedGripperCell(),
            allow_motion=True,
            inflight_stop_interval_s=0.06,
            inflight_stop_grace_s=0.08,
            inflight_stop_max_s=3.0,
        )
        try:
            wait_reachable(f.hub)
            code, body = post(f.port, "/api/action", {"action": "gripper_close", "confirm": True})
            self.assertEqual(code, 200)
            self.assertTrue(json.loads(body)["ok"])
            self.assertTrue(entered_rpc.wait(2.0))

            res = f.hub.stop(reason="button", trigger="test")
            stop_sent.set()
            self.assertTrue(res.get("inflight_followup"))

            self.assertTrue(
                wait_until(lambda: not f.hub._busy and f.hub._inflight_stop_thread is None, timeout=3.0)
            )
            self.assertIsNotNone(landed_t[0])
            self.assertTrue(
                any(t >= landed_t[0] for t in gripper_stop_times),
                "expected follow-up gripper_stop() AFTER delayed gripper_close landed",
            )
            self.assertFalse(f.fake._gripper_busy)
            self.assertGreater(
                f.fake._gripper_width, GRIPPER_CLOSED_M + 0.01,
                "gripper should have been halted before fully closing",
            )
        finally:
            stop_sent.set()
            f.close()

    def test_inflight_freedrive_on_landing_after_stop_cleared_by_freedrive_off(self):
        """M1(b): freedrive(True) landing 25 ms after STOP gets cleared by follow-up freedrive(False)."""
        entered_rpc = threading.Event()
        stop_sent = threading.Event()

        class DelayedFreedriveCell(FakeCell):
            def freedrive(self, on: bool) -> str:
                if on:
                    entered_rpc.set()
                    stop_sent.wait(timeout=2.0)
                    time.sleep(0.025)
                return super().freedrive(on)

        f = ServerFixture(
            fake=DelayedFreedriveCell(),
            allow_motion=True,
            inflight_stop_interval_s=0.05,
            inflight_stop_grace_s=0.08,
            inflight_stop_max_s=3.0,
        )
        try:
            wait_reachable(f.hub)
            code, body = post(f.port, "/api/action", {"action": "freedrive_on", "confirm": True})
            self.assertEqual(code, 200)
            self.assertTrue(json.loads(body)["ok"])
            self.assertTrue(entered_rpc.wait(2.0))

            res = f.hub.stop(reason="button", trigger="test")
            stop_sent.set()
            self.assertTrue(res.get("inflight_followup"))

            self.assertTrue(
                wait_until(
                    lambda: not f.hub._busy and f.hub._inflight_stop_thread is None and f.fake._mode == "ready",
                    timeout=3.0,
                ),
                f"arm remained in {f.fake._mode!r} instead of returning to 'ready'",
            )
        finally:
            stop_sent.set()
            f.close()

    def test_new_action_after_drain_not_killed_by_old_stop_grace_window(self):
        """M1(c) + Low 3: new action started during old STOP's grace window is NOT killed."""
        import forgis.cell as cell_mod

        entered_1 = threading.Event()
        release_1 = threading.Event()
        stop_calls_during_2 = []
        in_action_2 = [False]

        class TrackCell(FakeCell):
            def move_j(self, joints, speed=0.1, accel=0.3):
                if not entered_1.is_set():
                    entered_1.set()
                    release_1.wait(timeout=2.0)
                    return "done"
                in_action_2[0] = True
                try:
                    time.sleep(0.18)
                    return "done"
                finally:
                    in_action_2[0] = False

            def stop(self):
                if in_action_2[0]:
                    stop_calls_during_2.append(time.monotonic())
                return super().stop()

        f = ServerFixture(
            fake=TrackCell(),
            allow_motion=True,
            inflight_stop_interval_s=0.05,
            inflight_stop_grace_s=0.30,  # wide grace window so action #2 overlaps it cleanly
            inflight_stop_max_s=3.0,
        )
        try:
            wait_reachable(f.hub)

            def quick_home(cell, **kw):
                return cell.move_j([0.0] * 6, speed=0.1)

            with unittest.mock.patch.object(cell_mod, "go_home", side_effect=quick_home):
                code1, _ = post(f.port, "/api/action", {"action": "go_home", "confirm": True})
                self.assertEqual(code1, 200)
                self.assertTrue(entered_1.wait(2.0))
                f.hub.stop(reason="button", trigger="test")
                release_1.set()
                # Wait for action #1 to finish (worker is now inside its 300 ms grace window!)
                self.assertTrue(wait_until(lambda: not f.hub._busy, timeout=2.0))
                # Immediately start action #2 within the grace window
                code2, body2 = post(f.port, "/api/action", {"action": "go_home", "confirm": True})
                self.assertEqual(code2, 200)
                self.assertTrue(json.loads(body2)["ok"], body2)
                self.assertTrue(
                    wait_until(
                        lambda: (
                            not f.hub._busy
                            and (f.hub.snapshot[0].get("motion") or {}).get("last", {}).get("ok") is True
                        ),
                        timeout=3.0,
                    )
                )

            self.assertEqual(stop_calls_during_2, [], "old STOP grace window must NOT stop action #2")
            self.assertTrue(wait_until(lambda: f.hub._inflight_stop_thread is None, timeout=2.0))
        finally:
            release_1.set()
            f.close()

    def test_inflight_stop_followup_giveup_logs_warning(self):
        """Low 1: giving up after inflight_stop_max_s with a call STILL in flight logs at WARN level."""
        import forgis.cell as cell_mod

        entered = threading.Event()
        release = threading.Event()

        class HungCell(FakeCell):
            def move_j(self, joints, speed=0.1, accel=0.3):
                entered.set()
                release.wait(timeout=3.0)
                return "done"

        f = ServerFixture(
            fake=HungCell(),
            allow_motion=True,
            inflight_stop_interval_s=0.05,
            inflight_stop_grace_s=0.05,
            inflight_stop_max_s=0.22,
        )
        try:
            wait_reachable(f.hub)
            with unittest.mock.patch.object(cell_mod, "go_home", side_effect=lambda cell, **kw: cell.move_j([0.0] * 6)):
                post(f.port, "/api/action", {"action": "go_home", "confirm": True})
                self.assertTrue(entered.wait(2.0))
                f.hub.stop(reason="button", trigger="test")
                self.assertTrue(wait_until(lambda: f.hub._inflight_stop_thread is None, timeout=2.0))

            warn_giveups = [
                e for e in f.hub.logs.all()
                if e.get("source") == "stop" and e.get("level") in ("warn", "error") and "gave up" in e.get("msg", "")
            ]
            self.assertTrue(warn_giveups, f"expected WARN/ERROR give-up log, got {f.hub.logs.all()}")
        finally:
            release.set()
            f.close()

    def test_non_utf8_pause_latch_and_stale_snapshot_precondition(self):
        """M2: non-UTF-8 pause latch never freezes snapshots; precondition refuses stale snapshot['t']."""
        from forgis.monitor import controls
        from forgis.monitor.hub import STALE_S

        with tempfile.TemporaryDirectory() as td:
            pl = Path(td) / "pause_after_cycle"
            pl.write_bytes(b"\xff\xfe\x80\x81not-utf8")
            with unittest.mock.patch.object(controls, "PAUSE_LATCH", pl):
                ps = controls.read_pause_state()
                self.assertTrue(ps["paused"])
                self.assertIsNotNone(ps["since"])

                f = ServerFixture(allow_motion=True, state_hz=20)
                try:
                    wait_reachable(f.hub)
                    seq0 = f.hub.snapshot[1]
                    self.assertTrue(wait_until(lambda: f.hub.snapshot[1] > seq0 + 1, timeout=2.0))
                    self.assertTrue(f.hub.snapshot[0]["reachable"])
                    self.assertTrue(f.hub.snapshot[0]["pause_after_cycle"]["paused"])

                    # Freeze a snapshot with stale `t` (> STALE_S) even though reachable=True & mode='ready'
                    with f.hub._cond:
                        frozen = dict(f.hub._snapshot)
                        frozen["t"] = time.time() - (STALE_S + 2.0)
                        frozen["reachable"] = True
                        frozen["staleness"] = {"age_s": 0.0, "since_ok_s": 0.0, "stale_s": 0.0, "stale": False}
                    with unittest.mock.patch.object(type(f.hub), "snapshot", new_callable=unittest.mock.PropertyMock,
                                                    return_value=(frozen, 999)):
                        why_grip = controls.precondition(f.hub, "gripper_open")
                        why_home = controls.precondition(f.hub, "go_home")
                        self.assertIsNotNone(why_grip)
                        self.assertIn("stale", why_grip.lower())
                        self.assertIsNotNone(why_home)
                        self.assertIn("stale", why_home.lower())
                        # freedrive_off stays allowed even on stale snapshot
                        frozen_fd = dict(frozen)
                        frozen_fd["state"] = {**(frozen.get("state") or {}), "mode": "freedrive"}
                    with unittest.mock.patch.object(type(f.hub), "snapshot", new_callable=unittest.mock.PropertyMock,
                                                    return_value=(frozen_fd, 999)):
                        self.assertIsNone(controls.precondition(f.hub, "freedrive_off"))
                finally:
                    f.close()


if __name__ == "__main__":
    unittest.main()
