"""scripts/jetson_frame_server.py (runs on the Jetson) and forgis/frame_client.py (the laptop side), without ROS:
the server's HTTP part on 127.0.0.1 fed by a thread standing in for the camera topics; and LiveCellPolicyRunner
reading its observations through a frame source."""

from __future__ import annotations

import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import jetson_frame_server as fs  # noqa: E402
from forgis.frame_client import FrameServerCams, FrameServerError  # noqa: E402
from forgis.orchestrator import LiveCellPolicyRunner  # noqa: E402
from test_stop_and_go import STEP_S, TimedServoCell, creeping_policy  # noqa: E402

TOKEN = "test-token-not-real"


def jpeg(value: int) -> bytes:
    return cv2.imencode(".jpg", np.full((48, 64, 3), value % 256, dtype=np.uint8))[1].tobytes()


class Feeder:
    """Stands in for the camera nodes: a frame per camera every period_s, stamped with the time it was made."""

    def __init__(self, frames: fs.LatestFrames, cameras=("cam1", "cam2"), period_s: float = 1 / 15) -> None:
        self.frames, self.cameras, self.period_s = frames, cameras, period_s
        self.n = 0
        self.last: dict[str, bytes] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.n += 1
            for cam in self.cameras:
                data = jpeg(self.n)
                self.last[cam] = data
                self.frames.put(cam, data, time.time(), "jpeg")
            time.sleep(self.period_s)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(1.0)


class FrameServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.frames = fs.LatestFrames()
        self.server = fs.serve(self.frames, "127.0.0.1", 0, TOKEN)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.feeder: Feeder | None = None

    def tearDown(self) -> None:
        if self.feeder:
            self.feeder.stop()
        self.server.shutdown()
        self.server.server_close()

    def test_refuses_every_address_and_no_token(self) -> None:
        with self.assertRaises(ValueError):
            fs.serve(self.frames, "0.0.0.0", 0, TOKEN)
        with self.assertRaises(ValueError):
            fs.make_handler(self.frames, "")

    def test_needs_the_token(self) -> None:
        self.feeder = Feeder(self.frames)
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}):
            req = urllib.request.Request(self.url + "/frames", headers=headers)
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=3)
            self.assertEqual(ctx.exception.code, 401)
        with self.assertRaises(FrameServerError):
            FrameServerCams(self.url, token="wrong").image_pair()

    def test_both_cameras_newest_frames_in_one_request(self) -> None:
        self.feeder = Feeder(self.frames)
        time.sleep(0.2)
        client = FrameServerCams(self.url, token=TOKEN)
        got = client.frames(("cam1", "cam2"))
        self.assertEqual(set(got), {"cam1", "cam2"})
        for cam in ("cam1", "cam2"):
            img = cv2.imdecode(np.frombuffer(got[cam]["jpeg"], np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(img.shape, (48, 64, 3))
            self.assertLess(got[cam]["age_s"], 0.2)
        a, b = client.image_pair()
        self.assertTrue(a and b)
        self.assertTrue(client.image("cam2"))
        conn = client._conn
        client.image_pair()
        self.assertIs(client._conn, conn)  # kept alive: no new connection per observation
        self.assertNotIn(TOKEN, repr(client))
        self.assertEqual(set(client.health()), {"cam1", "cam2"})

    def test_fresh_waits_for_frames_newer_than_the_request(self) -> None:
        self.feeder = Feeder(self.frames, period_s=0.15)
        time.sleep(0.4)
        client = FrameServerCams(self.url, token=TOKEN)
        for _ in range(3):
            asked = time.time()
            got = client.frames(("cam1", "cam2"), fresh=True)
            for cam in ("cam1", "cam2"):
                self.assertGreaterEqual(got[cam]["stamp"], asked)

    def test_a_silent_camera_is_an_error_not_an_old_frame(self) -> None:
        self.feeder = Feeder(self.frames, cameras=("cam1",))
        client = FrameServerCams(self.url, token=TOKEN)
        with self.assertRaises(FrameServerError) as ctx:
            client.frames(("cam1", "cam2"), wait_s=0.2)
        self.assertIn("503", str(ctx.exception))
        self.feeder.stop()
        self.feeder = Feeder(self.frames)
        time.sleep(0.2)
        self.feeder.stop()
        client.max_age_s = 0.3
        time.sleep(0.5)
        with self.assertRaises(FrameServerError) as ctx:  # the camera stopped: its last frame is too old
            client.image_pair()
        self.assertIn("old", str(ctx.exception))
        with self.assertRaises(FrameServerError):  # and fresh=1 gets nothing new
            client.frames(("cam1",), fresh=True, wait_s=0.2)

    def test_bad_requests(self) -> None:
        self.feeder = Feeder(self.frames)
        client = FrameServerCams(self.url, token=TOKEN)
        for cams in (("cam3",), ("cam1", "cam1")):
            with self.assertRaises(FrameServerError) as ctx:
                client.frames(cams)
            self.assertIn("400", str(ctx.exception))

    def test_a_restarted_server_is_reconnected_to(self) -> None:
        self.feeder = Feeder(self.frames)
        time.sleep(0.2)
        client = FrameServerCams(self.url, token=TOKEN)
        client.image_pair()
        port = self.server.server_address[1]
        self.server.shutdown()
        self.server.server_close()
        self.server = fs.serve(self.frames, "127.0.0.1", port, TOKEN)
        a, b = client.image_pair()  # the kept-alive connection died with the old server: one retry, fresh
        self.assertTrue(a and b)


class RecordingFrameSource:
    def __init__(self) -> None:
        self.calls: list[bool] = []

    def image_pair(self, fresh: bool = False):
        self.calls.append(fresh)
        return jpeg(1), jpeg(2)


class RunnerWithFrameSourceTest(unittest.TestCase):
    def _runner(self, cell, src, **kw) -> LiveCellPolicyRunner:
        return LiveCellPolicyRunner(
            cell=cell,
            policy_fn=creeping_policy(),
            cam_cells={"cam1": cell, "cam2": cell},
            fk_checker=lambda p, current=None, times=None: (True, "ok"),
            step_s=STEP_S,
            every_s=0.0,
            camera_views={},
            frame_source=src,
            **kw,
        )

    def test_stop_and_go_asks_for_fresh_frames_and_never_calls_image(self) -> None:
        cell, src = TimedServoCell(), RecordingFrameSource()
        self._runner(cell, src, stage1_timeout_s=0.3, stop_and_go=True, stop_and_go_settle_s=0.0).run_stage1(
            "approach and inspect the blue terminal block", threading.Event()
        )
        self.assertGreaterEqual(len(src.calls), 2)
        self.assertTrue(all(src.calls))
        self.assertFalse([e for e in cell.events if e.startswith("image:")])
        self.assertEqual(len(cell.batches), len(src.calls))

    def test_normal_loop_takes_the_newest_frames(self) -> None:
        cell, src = TimedServoCell(), RecordingFrameSource()
        self._runner(cell, src, stage1_timeout_s=0.2).run_stage1(
            "approach and inspect the blue terminal block", threading.Event()
        )
        self.assertTrue(src.calls)
        self.assertFalse(any(src.calls))
        self.assertFalse([e for e in cell.events if e.startswith("image:")])
        self.assertTrue(cell.batches)  # quick frames: the chunks are fresh enough to send

    def test_operator_ui_flag(self) -> None:
        src = (ROOT / "scripts" / "operator_ui.py").read_text()
        self.assertIn('"--frame-server"', src)
        self.assertIn("frame_source=frame_source", src)


if __name__ == "__main__":
    unittest.main()
