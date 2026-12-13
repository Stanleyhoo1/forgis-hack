"""scripts/try_learned_stage1.py with a target-conditioned model (forgis/learned_trial.py): state.target in every
GR00T request, black cam1, the offset, the detector's target, the cell monitor's STOP latch between chunks, and the
dry run's predicted TCP path. A stub cell (tests/test_stop_and_go.TimedServoCell) and a stub GR00T server (ZeroMQ +
msgpack, the real client's protocol) stand in for the robot and the GPU box: nothing here reaches either."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import zmq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import try_learned_stage1 as trial  # noqa: E402
from forgis import learned_trial as lt  # noqa: E402
from forgis.groot_client import GrootPolicy, decode_video, observation, pack, unpack  # noqa: E402
from test_stop_and_go import TimedServoCell, creeping_policy  # noqa: E402
from test_try_learned_stage1 import _patch_fk  # noqa: E402

BLOCK = (0.23, 0.60)  # inside config/floor.json's source bin
B_OFFSET = lt.B_SIM_OFFSET_XY
_GREEN = cv2.imencode(".jpg", np.full((48, 64, 3), (40, 200, 90), dtype=np.uint8))[1].tobytes()


class ColourCell(TimedServoCell):
    """The timed fake cell, with cameras that see something (a green frame), so a black cam1 is told apart."""

    def __init__(self, **kw) -> None:
        super().__init__(idle_s=1.0, **kw)
        self.on_servo = None  # called after each accepted batch (a STOP pressed while the chunk runs)

    def image(self, cam: str) -> bytes:
        super().image(cam)
        return _GREEN

    def servo(self, times, positions):
        out = super().servo(times, positions)
        if self.on_servo is not None:
            self.on_servo(len(self.batches))
        return out


class StubGroot:
    """A GR00T inference server on 127.0.0.1 (the client's ZeroMQ REQ/REP + msgpack protocol, JPEG video decoded as
    scripts/groot_server.py does): records every observation, answers with a slow creep of joint 0."""

    def __init__(self) -> None:
        self.sock = zmq.Context.instance().socket(zmq.REP)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.bind("tcp://127.0.0.1:*")
        self.port = int(self.sock.getsockopt_string(zmq.LAST_ENDPOINT).rsplit(":", 1)[1])
        self.requests: list[dict] = []
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._done.is_set():
            if not self.sock.poll(20):
                continue
            req = unpack(self.sock.recv())
            if req.get("endpoint") != "get_action":
                self.sock.send(pack({"status": "ok"}))
                continue
            o = decode_video(req["data"]["observation"])
            self.requests.append(o)
            q = np.asarray(o["state"]["single_arm"], dtype=np.float32).reshape(6)
            chunk = np.repeat(q[None, :], 16, axis=0)
            chunk[:, 0] += np.arange(1, 17, dtype=np.float32) * 0.0005
            self.sock.send(pack([{"single_arm": chunk[None], "gripper": np.zeros((1, 16, 1), np.float32)}, {}]))

    def close(self) -> None:
        self._done.set()
        self._thread.join(1.0)
        self.sock.close(linger=0)


def _run(cell, policy, latch, **kw):
    kw.setdefault("from_here", True)
    kw.setdefault("stop_and_go", True)
    kw.setdefault("timeout_s", 1.0)  # stop-and-go: one 16/15 s chunk
    lines: list[str] = []
    rec = trial.run_trial(cell, cell, policy, kw.pop("colour", "blue"), kw.pop("timeout_s"),
                          cam_cells={"cam1": cell, "cam2": cell}, camera_views={}, say=lines.append,
                          stop_latch=latch, **kw)
    return rec, lines


class Base(unittest.TestCase):
    def setUp(self) -> None:
        _patch_fk(self)
        self.tmp = Path(tempfile.mkdtemp())
        self.latch_path = self.tmp / "stop_latch"

    def latch(self, run_start: float | None = None) -> lt.StopLatch:
        return lt.StopLatch(self.latch_path, run_start)

    def write_latch(self, t: float | None = None) -> None:
        self.latch_path.write_text(f"{time.time() if t is None else t!r}\n")  # what controls.stop() writes


class TargetRequestTest(Base):
    def setUp(self) -> None:
        super().setUp()
        self.server = StubGroot()
        self.addCleanup(self.server.close)
        self.policy = GrootPolicy("127.0.0.1", self.server.port, timeout_ms=5000, jpeg_quality=90)
        self.addCleanup(self.policy.close)

    def test_every_request_carries_state_target_float32_1x1x2_minus_the_offset(self) -> None:
        rec, lines = _run(ColourCell(), self.policy, self.latch(), timeout_s=2.0, target_xy=BLOCK,
                          target_offset=B_OFFSET)
        self.assertEqual(rec["error_kind"], "timeout", rec["reason"])
        self.assertEqual(len(self.server.requests), 2)
        want = np.asarray(BLOCK) - np.asarray(B_OFFSET)
        for o in self.server.requests:
            t = o["state"]["target"]
            self.assertEqual(t.dtype, np.float32)
            self.assertEqual(t.shape, (1, 1, 2))
            np.testing.assert_allclose(t.reshape(2), want, atol=1e-6)
            self.assertEqual(o["state"]["single_arm"].shape, (1, 1, 6))
            self.assertGreater(o["video"]["front"].max(), 100)  # cam1 as seen (not black without the flag)
        self.assertEqual(rec["target_xy"], list(BLOCK))
        self.assertEqual(rec["target_offset"], [round(v, 4) for v in B_OFFSET])
        self.assertEqual(rec["target_sent"], [round(float(v), 4) for v in want])
        self.assertEqual(rec["target_source"], "cli")
        self.assertTrue(any("state.target (0.1969, 0.6078)" in s for s in lines), lines)
        self.assertEqual(len(rec["first_chunk"]["tcp_path"]), 16)

    def test_black_cam1_is_all_zero_640x480(self) -> None:
        _run(ColourCell(), self.policy, self.latch(), target_xy=BLOCK, black_cam1=True)
        self.assertTrue(self.server.requests)
        for o in self.server.requests:
            front = o["video"]["front"]
            self.assertEqual(front.shape, (1, 1, 480, 640, 3))
            self.assertEqual(int(front.max()), 0)  # zeros survive the JPEG round trip
            self.assertGreater(o["video"]["wrist"].max(), 100)  # cam2 untouched

    def test_flags_off_change_nothing(self) -> None:
        rec, _ = _run(ColourCell(), self.policy, self.latch())
        self.assertTrue(self.server.requests)
        for o in self.server.requests:
            self.assertEqual(sorted(o["state"]), ["gripper", "single_arm"])
            self.assertGreater(o["video"]["front"].max(), 100)
        for key in ("target_xy", "target_sent", "target_offset", "detector"):
            self.assertNotIn(key, rec)
        self.assertFalse(rec["black_cam1"])
        # the request a run without the flags builds is the one main's client always built
        obs = {"position": np.zeros(6), "gripper": 0.0, "images": {"cam1": np.ones((4, 4, 3), np.uint8),
                                                                    "cam2": np.ones((4, 4, 3), np.uint8)}}
        self.assertNotIn("target", observation(obs, "x")["state"])
        feed = lt.TargetFeed(lambda o, p: o, None, (0.0, 0.0), False)
        self.assertIs(feed(obs, "x"), obs)  # passed through, not copied


class SlowTest(Base):
    def test_slow_stretches_each_chunk_and_flags_off_keep_1_15(self) -> None:
        cell = ColourCell()
        _run(cell, creeping_policy(), self.latch(), slow=2.0, timeout_s=2.0)
        self.assertEqual(len(cell.batches), 1)
        self.assertEqual(cell.batches[0][0], [round((k + 1) * 2.0 / 15.0, 4) for k in range(16)])
        cell = ColourCell()
        _run(cell, creeping_policy(), self.latch())
        self.assertEqual(cell.batches[0][0], [round((k + 1) / 15.0, 4) for k in range(16)])
        with self.assertRaises(SystemExit):
            _run(ColourCell(), creeping_policy(), self.latch(), slow=3.0)


class OffsetAndParsingTest(unittest.TestCase):
    def test_offset_is_subtracted(self) -> None:
        seen = []
        feed = lt.TargetFeed(lambda o, p: seen.append(o) or ([], 0.0), BLOCK, B_OFFSET)
        feed({"position": np.zeros(6), "images": {}}, "p")
        np.testing.assert_allclose(seen[0]["target"], [0.23 - 0.0331, 0.60 + 0.0078], atol=1e-7)
        self.assertEqual(seen[0]["target"].dtype, np.float32)
        obs = observation({"position": np.zeros(6), "gripper": 0.0, "target": seen[0]["target"],
                           "images": {"cam1": np.zeros((4, 4, 3), np.uint8), "cam2": np.zeros((4, 4, 3), np.uint8)}},
                          "p", jpeg_quality=90)
        self.assertEqual((obs["state"]["target"].dtype, obs["state"]["target"].shape), (np.float32, (1, 1, 2)))

    def test_parse_xy_and_cli_refusals(self) -> None:
        self.assertEqual(lt.parse_xy("0.23,0.6"), (0.23, 0.6))
        self.assertEqual(lt.parse_xy("0.0331, -0.0078"), (0.0331, -0.0078))
        for bad in ("1", "a,b", "nan,1", "1,2,3"):
            with self.assertRaises(ValueError):
                lt.parse_xy(bad)
        for argv in (["--colour", "blue", "--target-offset", "0.03,0"],  # an offset with no target
                     ["--colour", "blue", "--target", "0.2,0.6", "--target-from-detector"],
                     ["--colour", "blue", "--target", "0.9,0.0"]):  # outside the source bin
            with self.assertRaises(SystemExit):  # argparse refuses before connecting to anything
                trial.main(argv)
        self.assertIsNone(lt.target_outside_bin(BLOCK))
        self.assertIn("outside the source bin", lt.target_outside_bin((0.9, 0.0)))


class StopLatchTest(Base):
    def test_latch_file_rules(self) -> None:
        latch = self.latch(run_start=time.time())
        self.assertIsNone(latch.tripped())  # none
        self.write_latch(latch.run_start - 5.0)
        self.assertIsNone(latch.tripped())  # a STOP from before this run
        self.write_latch(latch.run_start)
        self.assertIn("STOP latch", latch.tripped())  # at the run's start counts (>=)
        latch.run_start -= 1.0  # (file mtimes come from a coarse kernel clock: up to a tick behind time.time())
        self.latch_path.write_text("")  # half-written: falls back to the mtime (now)
        self.assertIsNotNone(latch.tripped())
        os.utime(self.latch_path, (latch.run_start - 9, latch.run_start - 9))
        self.assertIsNone(latch.tripped())  # an old, empty one
        with mock_env("FORGIS_STOP_LATCH", str(self.latch_path)):
            self.assertEqual(lt.default_latch_path(), self.latch_path)

    def test_latch_written_while_a_chunk_runs_stops_further_motion(self) -> None:
        for poll in (None, 0.01):  # the proxy alone (next observation), and with the watcher (during the chunk)
            with self.subTest(watcher=poll):
                cell = ColourCell()
                cell.on_servo = lambda n: self.write_latch() if n == 1 else None
                rec, lines = _run(cell, creeping_policy(), self.latch(), timeout_s=5.0, latch_poll_s=poll)
                self.assertEqual(rec["error_kind"], "stop_latch", rec["reason"])
                self.assertIn("STOP latch", rec["reason"])
                self.assertEqual(len(cell.batches), 1)  # the chunk running when STOP came, nothing after it
                self.assertEqual(cell.events.count("servo_start"), 1)
                self.assertIn("stop", cell.events)  # the E-STOP path ran (servo_stop, stop, gripper_stop)
                self.assertIn("gripper_stop", cell.events)
                self.assertTrue(any("STOP latch" in s for s in lines))
                self.latch_path.unlink()

    def test_latch_written_during_inference_stops_the_chunk_being_sent(self) -> None:
        cell = ColourCell()
        inner = creeping_policy()

        def policy(obs, prompt):
            self.write_latch()  # STOP pressed while GR00T thinks
            return inner(obs, prompt)

        rec, _ = _run(cell, policy, self.latch(), timeout_s=5.0, latch_poll_s=None)
        self.assertEqual(rec["error_kind"], "stop_latch")
        self.assertEqual(cell.batches, [])
        self.assertNotIn("servo_start", cell.events)

    def test_old_latch_is_ignored(self) -> None:
        self.write_latch(time.time() - 60.0)
        cell = ColourCell()
        rec, _ = _run(cell, creeping_policy(), self.latch(), timeout_s=2.0)
        self.assertEqual(rec["error_kind"], "timeout", rec["reason"])
        self.assertEqual(len(cell.batches), 2)

    def test_latch_before_go_home_moves_nothing(self) -> None:
        cell = ColourCell()
        latch = self.latch(run_start=time.time() - 1.0)
        self.write_latch()
        rec, _ = _run(cell, creeping_policy(), latch, from_here=False)  # would go home first
        self.assertEqual(rec["error_kind"], "stop_latch")
        self.assertEqual(cell.batches, [])
        self.assertIn("stop", cell.events)

    def test_stops_pass_the_guard(self) -> None:
        cell = ColourCell()
        latch = self.latch(run_start=time.time() - 1.0)
        self.write_latch()
        trips = []
        guard = lt.LatchGuardedCell(cell, latch, trips.append)
        for name in ("servo_stop", "stop", "gripper_stop"):
            getattr(guard, name)()
        for name in ("state", "servo_start", "gripper_move"):
            with self.assertRaises(lt.StopLatchTripped):
                getattr(guard, name)()
        self.assertEqual(len(trips), 1)  # on_trip once


class DryRunTest(Base):
    def test_dry_run_prints_target_offset_and_first_chunk_path_and_sends_no_motion(self) -> None:
        cell = ColourCell()
        rec, lines = _run(cell, creeping_policy(), self.latch(), dry_run=True, target_xy=BLOCK,
                          target_offset=B_OFFSET)
        self.assertEqual(cell.batches, [])
        self.assertNotIn("servo_start", cell.events)
        text = "\n".join(lines)
        self.assertIn("target: block (0.2300, 0.6000) m, offset (+0.0331, -0.0078) m", text)
        first = next(s for s in lines if s.startswith("chunk 1 (predicted, not sent): TCP ("))
        self.assertIn("[16]", first)
        self.assertIn("xy to target", first)
        self.assertTrue(rec["dry_run"])
        self.assertEqual(len(rec["first_chunk"]["tcp_path"]), 16)


class DetectorTest(Base):
    def _fallback(self, dets, xy_by_pixel):
        from forgis.fallback_pick import BlockDetection, WorkspaceBox

        calib = SimpleNamespace(pixel_to_plane_base=lambda u, v, w, h, pose, floor=None, z_offset_m=0.0:
                                np.array([*xy_by_pixel[(u, v)], -0.015]))
        self.dets = [BlockDetection(color=c, u=u, v=v, area_px=900.0, angle_deg=0.0, bbox=(0, 0, 1, 1))
                     for c, u, v in dets]
        return SimpleNamespace(
            _require_live_calibration=lambda: None, empty_bin_bgr=None, h_c_m=0.0012, floor=None, calib=calib,
            workspace=WorkspaceBox(x_min=-1.0, x_max=1.0, y_min=0.0, y_max=1.2, z_min=-0.1, z_max=0.7), safe_grasp_z_m=lambda x, y: 0.02,
            check_bin_wall_clearance=lambda x, y, z, quat=None: (y < 0.74, "wall"),
            capture_settled_cam2=lambda ev: (np.zeros((768, 1024, 3), np.uint8), b"", {"tcp_pose": [0.22, 0.46, 0.44, 1, 0, 0, 0]}),
        )

    def test_picks_the_asked_colour_the_survey_ranks_first(self) -> None:
        import forgis.fallback_pick as fp

        dets = [("black", 500.0, 380.0), ("blue", 300.0, 200.0), ("blue", 520.0, 390.0), ("blue", 900.0, 100.0)]
        xy = {(500.0, 380.0): (0.24, 0.60), (300.0, 200.0): (0.18, 0.66), (520.0, 390.0): (0.245, 0.605),
              (900.0, 100.0): (0.30, 0.75)}
        fb = self._fallback(dets, xy)
        real = fp.detect_blocks
        fp.detect_blocks = lambda bgr, calib=None, empty_bin_bgr=None: list(self.dets)
        self.addCleanup(setattr, fp, "detect_blocks", real)
        got = lt.detect_target_xy(None, "blue", fallback=fb)
        # the blue at (520, 390) sits 22 px from the black one (not isolated); (900, 100) is past the wall clearance
        self.assertEqual(got["xy"], (0.18, 0.66))
        self.assertEqual(got["colour"], "blue")
        self.assertEqual(len(got["blocks_in_bin"]), 3)
        with self.assertRaises(RuntimeError):
            lt.detect_target_xy(None, "beige", fallback=fb)

    def test_read_only_cell(self) -> None:
        ro = lt.ReadOnlyCell(ColourCell())
        ro.state()
        ro.image("cam2")
        for name in ("move_j", "move_l", "servo_start", "servo", "gripper_move", "stop"):
            with self.assertRaises(RuntimeError):
                getattr(ro, name)

    def test_trial_uses_the_detected_target(self) -> None:
        server = StubGroot()
        self.addCleanup(server.close)
        policy = GrootPolicy("127.0.0.1", server.port, timeout_ms=5000, jpeg_quality=90)
        self.addCleanup(policy.close)
        cell = ColourCell()
        calls = []

        def detect(c, colour, cam_cells=None, stop_event=None):
            calls.append(colour)
            return {"xy": (0.21, 0.58), "z": -0.015, "colour": colour, "pixel": (1.0, 2.0), "image_size": (1024, 768),
                    "survey_tcp": [0.2, 0.46, 0.44], "blocks_in_bin": []}

        rec, lines = _run(cell, policy, self.latch(), colour="black", target_from_detector=True,
                          target_offset=(0.01, -0.02), detect_fn=detect)
        self.assertEqual(calls, ["black"])
        np.testing.assert_allclose(server.requests[0]["state"]["target"].reshape(2), [0.20, 0.60], atol=1e-6)
        self.assertEqual(rec["target_source"], "detector")
        self.assertEqual(rec["detector"]["xy"], (0.21, 0.58))


class mock_env:
    def __init__(self, key: str, value: str) -> None:
        self.key, self.value, self.old = key, value, None

    def __enter__(self) -> None:
        self.old = os.environ.get(self.key)
        os.environ[self.key] = self.value

    def __exit__(self, *_a) -> None:
        if self.old is None:
            os.environ.pop(self.key, None)
        else:
            os.environ[self.key] = self.old


if __name__ == "__main__":
    unittest.main()
