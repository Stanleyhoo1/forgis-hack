"""forgis/cam1_inspect.py and scripts/cam1_inspect.py, no cell: a stub cell for present_and_inspect (checks refuse
with nothing sent; a stop mid-way sends no further move; the gripper is never moved; frames before the arrival are
never asked for and the flush / duplicate / displaced ones are skipped; the speed cap; the cell monitor's STOP latch;
the return path's re-checks), the REAL cam1 frames of 2026-12-13 (tests/data/cam1_held: the pads found in every held
shot, the crop centred on the block, the shifted / blurred 084200 shot rejected, an empty gripper never scored) and a
synthetic fit / evaluate round trip on jittered copies of the held-near frames (good presentations pass, also with
the block up to 10 mm further off the pads' axis; a clamp, a screw or the busbar painted out is a defect)."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from forgis import cam1_inspect as ci  # noqa: E402
from forgis import fk  # noqa: E402

cpt = ci.cpt()
import cam1_inspect as cli  # noqa: E402  (scripts/cam1_inspect.py)

DATA = ROOT / "tests" / "data" / "cam1_held"
REAL = ROOT / "data" / "inspector" / "cam1"         # the labelled real captures (not in git; tests skip without them)
HELD_NEAR = DATA / "20261213-084537_held-near"
TORCH = DATA / "20261213-084200_held"
BLUE = DATA / "20261213-083313_held"
BLACK_FAR = DATA / "20261213-083703_held"
EMPTY = DATA / "20261213-082957_empty-near"      # the gripper closed on nothing
RUNS = (HELD_NEAR, TORCH, BLUE, BLACK_FAR)

MOTION = {"move_j", "move_l", "servo", "servo_start", "gripper_move", "gripper_open", "gripper_close", "stop",
          "gripper_stop"}
SOURCE_DEG = cpt.load_pose_deg("source_above")
TARGET_DEG = list(cpt.STEPS["held-near"].joints_deg)
KEEPOUT_DEG = (-131.36, -76.85, 102.25, -25.38, -130.4, -90.23)   # the block face 0.12 m from cam1's lens
HOLDING_M = 0.060941                                                # the reading with a black block (39 mm)


def _frames(run: Path) -> list[np.ndarray]:
    return [cv2.imread(str(run / f"cam1_{i}.jpg")) for i in range(3)]


def _meta(run: Path) -> dict:
    return json.loads((run / "meta.json").read_text(encoding="utf-8"))


class StubCell:
    """The cell_api calls present_and_inspect uses; records every call. image('cam1') at the presenting pose returns
    the real held-near frames (raw, a little fresh noise each time: new bytes like a live camera); elsewhere a grey
    frame. Motion is instant."""

    def __init__(self, q_deg=SOURCE_DEG, mode="ready", jog_on=False, width=HOLDING_M, block=True):
        self.q = np.radians(np.asarray(q_deg, dtype=float))
        self.mode, self.moving, self.jog_on = mode, False, jog_on
        self.width, self.block = width, block
        self.calls: list[tuple] = []
        self.frames = _frames(HELD_NEAR)
        self.image_override: dict[int, object] = {}   # n-th image call (1-based) -> BGR frame or bytes
        self.on_image: dict[int, object] = {}         # n-th image call -> f(cell) after it
        self.fail_move_j: dict[int, BaseException] = {}
        self.n_move = self.n_image = 0
        self.in_move = False
        self.rng = np.random.default_rng(1)

    def state(self) -> dict:
        self.calls.append(("state",))
        return {"position": self.q.tolist(), "mode": self.mode, "moving": self.moving, "stamp": 1.0, "age_s": 0.01,
                "tcp_pose": [0.0] * 7}

    def capabilities(self) -> dict:
        self.calls.append(("capabilities",))
        return {"joint_names": list(fk.JOINT_NAMES), "joint_min": [-2 * math.pi] * 6, "joint_max": [2 * math.pi] * 6}

    def jog_status(self) -> dict:
        self.calls.append(("jog_status",))
        return {"on": self.jog_on}

    def gripper_state(self) -> dict:
        self.calls.append(("gripper_state",))
        return {"width": self.width}

    def at_target(self) -> bool:
        return float(np.abs(np.degrees(self.q) - np.asarray(TARGET_DEG)).max()) < 0.05

    def image(self, camera: str) -> bytes:
        self.n_image += 1
        self.calls.append(("image", camera, self.at_target(), self.in_move))
        o = self.image_override.get(self.n_image)
        if isinstance(o, (bytes, bytearray)):
            data = bytes(o)
        else:
            img = o if o is not None else (self.frames[(self.n_image - 1) % 3] if self.at_target()
                                           else np.full((768, 1024, 3), 90, np.uint8))
            noisy = np.clip(img.astype(np.int16) + self.rng.integers(-1, 2, img.shape), 0, 255).astype(np.uint8)
            data = cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        if self.n_image in self.on_image:
            self.on_image[self.n_image](self)
        return data

    def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
        self.n_move += 1
        self.calls.append(("move_j", [round(math.degrees(v), 2) for v in joints], speed))
        if self.n_move in self.fail_move_j:
            raise self.fail_move_j[self.n_move]
        self.in_move = True
        self.q = np.asarray(joints, dtype=float)
        self.in_move = False
        return "target reached"

    def gripper_move(self, width, force) -> dict:
        self.calls.append(("gripper_move", round(float(width), 4), float(force)))
        self.width = (HOLDING_M if self.block else 0.0159) if width < 0.02 else float(width)
        return {"width": self.width}

    def stop(self) -> str:
        self.calls.append(("stop",))
        return "stopped"

    def gripper_stop(self) -> str:
        self.calls.append(("gripper_stop",))
        return "stopped"

    def motion(self) -> list[tuple]:
        return [c for c in self.calls if c[0] in MOTION]

    def images(self) -> list[tuple]:
        return [c for c in self.calls if c[0] == "image"]


class Answers:
    def __init__(self, cell: StubCell | None, *answers: str):
        self.cell, self.answers, self.prompts = cell, list(answers), []

    def __call__(self, prompt: str) -> str:
        self.prompts.append((prompt, list(self.cell.motion()) if self.cell else []))
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.out: list[str] = []
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        real = cpt.PATH_STEP_DEG
        cpt.PATH_STEP_DEG = 2.0          # coarse path samples (the checks still run; cam1_present_test's plan test
        self.addCleanup(setattr, cpt, "PATH_STEP_DEG", real)   # runs them at 0.5 deg)
        # this test's own cell-monitor STOP latch (never the real one)
        self.latch = Path(self.tmp.name) / "stop_latch"
        old = os.environ.get("FORGIS_STOP_LATCH")
        os.environ["FORGIS_STOP_LATCH"] = str(self.latch)
        self.addCleanup(lambda: os.environ.__setitem__("FORGIS_STOP_LATCH", old) if old is not None
                        else os.environ.pop("FORGIS_STOP_LATCH", None))

    def press_stop(self, *_a) -> None:
        """What forgis/monitor/controls.stop() writes."""
        self.latch.write_text(f"{time.time()!r}\n")

    def say(self, *a, **_k) -> None:
        self.out.append(" ".join(str(x) for x in a))

    def text(self) -> str:
        return "\n".join(self.out)

    def run_pi(self, cell, **kw) -> dict:
        kw.setdefault("say", self.say)
        kw.setdefault("sleep", lambda _s: None)
        kw.setdefault("model", ci.Cam1Model())
        if kw.get("ask") is None:
            kw.setdefault("confirmed", True)
        return ci.present_and_inspect(cell, **kw)

    def patch_check_path(self, after) -> None:
        """cam1_present_test.check_path wrapped: after(n, result) runs after its n-th call (1, 2: the paths out and
        back before anything moves; 3: the return re-check at the presenting pose)."""
        real, n = cpt.check_path, [0]

        def cp(*a, **k):
            n[0] += 1
            r = real(*a, **k)
            after(n[0], r)
            return r

        cpt.check_path = cp
        self.addCleanup(setattr, cpt, "check_path", real)


# ----- present_and_inspect against a stub cell -------------------------------------------------------------------------

class LiveTest(Base):
    def test_full_run_sends_exactly_out_captures_back(self) -> None:
        cell = StubCell()
        out = Path(self.tmp.name) / "rec"
        res = self.run_pi(cell, colour="black", out_dir=out)
        moves = cell.motion()
        self.assertEqual(moves, [("move_j", TARGET_DEG, 0.10), ("move_j", [round(v, 2) for v in SOURCE_DEG], 0.10)])
        self.assertEqual(len(cell.images()), 4)                 # 1 flush + 3 shots
        self.assertTrue(all(c[2] for c in cell.images()), "an image was asked for away from the presenting pose")
        self.assertEqual(res["verdict"], "no_model")            # an empty model: never 'pass'
        self.assertFalse(res["ok"])
        self.assertEqual(res["valid_shots"], 3)
        self.assertEqual(res["colour_seen"], "black")
        self.assertEqual((res["face"], res["grip"]), ("open", "length"))
        self.assertAlmostEqual(res["opening_mm"], 39.0, delta=0.5)
        for k in ("checks_s", "move_out_s", "captures_s", "move_back_s", "score_s", "total_s"):
            self.assertIn(k, res["timing"])
        names = {Path(f).name for f in res["files"]}
        self.assertTrue({"cam1_0.jpg", "cam1_2.jpg", "crop_0.png", "overlay_1.jpg", "meta.json"} <= names, names)
        meta = json.loads((out / "meta.json").read_text())
        self.assertEqual(meta["gripper_at_capture"]["reading_m"], HOLDING_M)
        self.assertEqual(meta["captures"][0]["skipped"][:5], "flush")
        self.assertIn("requested_after_arrival_s", meta["captures"][1])
        # the saved folder reads back as a presentation (what fit / eval use)
        p = ci.read_presentation(out, label="black_good_1_open")
        self.assertEqual((len(p.frames), p.colour, p.status, p.face), (3, "black", "good", "open"))
        self.assertAlmostEqual(p.opening_mm, 39.0, delta=0.5)

    def test_never_moves_the_gripper(self) -> None:
        cell = StubCell()
        self.run_pi(cell)
        self.assertFalse([c for c in cell.calls if c[0].startswith("gripper_") and c[0] != "gripper_state"])

    def assert_refused(self, cell: StubCell, contains: str = "", **kw) -> None:
        with self.assertRaises(cpt.Refused) as cm:
            self.run_pi(cell, **kw)
        self.assertEqual(cell.motion(), [], "a refused run sent a motion")
        self.assertEqual(cell.images(), [], "a refused run took a picture")
        if contains:
            self.assertIn(contains, str(cm.exception))

    def test_preconditions_refuse_with_no_motion(self) -> None:
        self.assert_refused(StubCell(q_deg=cpt.load_pose_deg("home")), "not at source_above")
        for mode in ("protective_stop", "emergency_stop", "freedrive"):
            self.assert_refused(StubCell(mode=mode), "not 'ready'")
        self.assert_refused(StubCell(jog_on=True), "jogging is on")
        moving = StubCell()
        moving.moving = True
        self.assert_refused(moving, "moving")
        self.assert_refused(StubCell(width=0.0159), "nothing held")      # fully closed (handover's keep-block rule)
        self.assert_refused(StubCell(width=0.0975), "open")               # the 74 mm pre-open: not closed on it
        self.assert_refused(StubCell(width=0.1384), "open")               # fully open

    def test_a_failing_path_check_refuses(self) -> None:
        real = cpt.STEPS["held-near"]
        cpt.STEPS["held-near"] = cpt.Step("held-near", 0.20, True, KEEPOUT_DEG, "injected by a test")
        self.addCleanup(cpt.STEPS.__setitem__, "held-near", real)
        self.assert_refused(StubCell(), "path check failed")
        self.assertIn("cam1 keep-out", self.text())

    def test_speed_cap_and_arguments_refused_before_any_call(self) -> None:
        for kw in ({"speed": 0.16}, {"speed": 0.2}, {"speed": 0.0}, {"speed": float("nan")}, {"shots": 0},
                   {"colour": "red"}):
            cell = StubCell()
            with self.assertRaises(cpt.Refused):
                self.run_pi(cell, **kw)
            self.assertEqual(cell.calls, [], kw)
        cell = StubCell()
        self.run_pi(cell, speed=0.15)
        self.assertEqual([c[2] for c in cell.motion()], [0.15, 0.15])

    def test_confirmation_needs_yes_then_clear(self) -> None:
        cell = StubCell()
        ans = Answers(cell, "no")
        with self.assertRaises(cpt.Refused):
            self.run_pi(cell, ask=ans)
        self.assertEqual(cell.motion(), [])
        prompt = ans.prompts[0][0]
        for word in ("held-near", "0.10 rad/s", "e-stop", "'yes'"):
            self.assertIn(word, prompt)
        # finding: the keep-block path asks the reviewed handover's 'clear' after 'yes', before any motion
        cell = StubCell()
        ans = Answers(cell, "yes", "not yet")
        with self.assertRaises(cpt.Refused) as cm:
            self.run_pi(cell, ask=ans)
        self.assertIn("'clear'", str(cm.exception))
        self.assertEqual(cell.motion(), [])
        self.assertIn("'clear'", ans.prompts[1][0])
        cell = StubCell()
        ans = Answers(cell, "yes", "clear")
        self.run_pi(cell, ask=ans)
        self.assertEqual(len(cell.motion()), 2)
        self.assertEqual([p[1] for p in ans.prompts], [[], []])          # both answered before anything moved

    def test_no_ask_needs_confirmed(self) -> None:
        """finding: ask=None (automated) moves only with confirmed=True; else refused before any call."""
        for kw in ({}, {"confirmed": False}, {"confirmed": 1}):
            cell = StubCell()
            with self.assertRaises(cpt.Refused) as cm:
                ci.present_and_inspect(cell, model=ci.Cam1Model(), say=self.say, sleep=lambda _s: None, **kw)
            self.assertEqual(cell.calls, [], kw)
            self.assertIn("confirmed=True", str(cm.exception))
        cell = StubCell()
        ci.present_and_inspect(cell, model=ci.Cam1Model(), say=self.say, sleep=lambda _s: None, confirmed=True)
        self.assertEqual(len(cell.motion()), 2)

    def test_stop_latch_stops_a_plain_cell(self) -> None:
        """finding: the cell monitor's STOP latch, for a cell with no check_latch (cell_api's): pressed while the arm
        is idle at the presenting pose, the move back is never sent."""
        cell = StubCell()
        cell.on_image[2] = self.press_stop
        with self.assertRaises(ci.Stopped) as cm:
            self.run_pi(cell)
        self.assertEqual(cell.motion(), [("move_j", TARGET_DEG, 0.10)])
        self.assertTrue(cm.exception.moved)
        self.assertIn("STOP pressed in the cell monitor", str(cm.exception))
        # pressed during the 'yes' prompt: nothing moves
        cell = StubCell()

        def ask(prompt):
            self.press_stop()
            return "yes"

        with self.assertRaises(ci.Stopped):
            self.run_pi(cell, ask=ask)
        self.assertEqual(cell.motion(), [])
        # a latch older than the run (latch_since) is ignored
        self.press_stop()
        cell = StubCell()
        self.run_pi(cell, latch_since=time.time() + 1e-3)
        self.assertEqual(len(cell.motion()), 2)

    def test_should_stop_before_start_sends_nothing(self) -> None:
        cell = StubCell()
        with self.assertRaises(ci.Stopped) as cm:
            self.run_pi(cell, should_stop=lambda: True)
        self.assertEqual(cell.calls, [])
        self.assertFalse(cm.exception.moved)

    def test_should_stop_after_the_move_out_sends_no_further_move(self) -> None:
        cell = StubCell()
        with self.assertRaises(ci.Stopped) as cm:
            self.run_pi(cell, should_stop=lambda: cell.n_move >= 1)
        self.assertEqual(cell.motion(), [("move_j", TARGET_DEG, 0.10)])
        self.assertEqual(cell.images(), [])
        self.assertTrue(cm.exception.moved)
        self.assertIn("presenting pose", str(cm.exception))

    def test_should_stop_during_the_captures_sends_no_return(self) -> None:
        cell = StubCell()
        with self.assertRaises(ci.Stopped):
            self.run_pi(cell, should_stop=lambda: cell.n_image >= 2)
        self.assertEqual(cell.motion(), [("move_j", TARGET_DEG, 0.10)])
        self.assertEqual(len(cell.images()), 2)

    def test_a_halted_cell_or_stop_latch_stops(self) -> None:
        cell = StubCell()
        cell.halted = "STOP pressed in the cell monitor"
        with self.assertRaises(ci.Stopped):
            self.run_pi(cell)
        self.assertEqual(cell.motion(), [])
        # a ResilientCell-like latch that trips after the first move
        cell = StubCell()
        cell.halted = None
        halts = []

        def check_latch():
            if cell.n_move >= 1:
                cell.halted = "STOP pressed in the cell monitor"

        cell.check_latch = check_latch
        cell.halt = halts.append
        with self.assertRaises(ci.Stopped):
            self.run_pi(cell)
        self.assertEqual(len(cell.motion()), 1)

    def test_a_failed_move_sends_nothing_further(self) -> None:
        cell = StubCell()
        cell.fail_move_j[1] = RuntimeError("stopped: protective stop")
        with self.assertRaises(RuntimeError):
            self.run_pi(cell)
        self.assertEqual(len(cell.motion()), 1)
        self.assertEqual(cell.images(), [])

    def test_an_empty_or_bad_jpeg_is_a_bad_shot_and_the_arm_comes_back(self) -> None:
        """finding: an empty / undecodable frame becomes a 'no image' shot; the checked return still happens."""
        cell = StubCell()
        cell.image_override[2] = b""
        cell.image_override[3] = b"not a jpeg"
        out = Path(self.tmp.name) / "rec"
        res = self.run_pi(cell, out_dir=out)
        self.assertEqual([c[0] for c in cell.motion()], ["move_j", "move_j"])
        self.assertTrue(cell.at_target() is False)
        self.assertEqual([s["reason"] for s in res["per_shot"][:2]], ["no image", "no image"])
        self.assertEqual(res["verdict"], "no_view")
        meta = json.loads((out / "meta.json").read_text())
        self.assertEqual([c.get("decode_error") for c in meta["captures"][1:3]], ["empty", "not a decodable image"])
        self.assertFalse((out / "cam1_0.jpg").exists())                   # an empty frame isn't written

    def test_a_camera_error_ends_the_run_at_the_presenting_pose(self) -> None:
        """Decided: a read that raises (the cell / gateway) is the reviewed 'nothing further sent' (the link just
        failed): no move back; RECOVERY says how (the line keeps the TCP above go_home's lift height)."""
        cell = StubCell()

        def boom(_c):
            raise ConnectionError("gateway reset")

        cell.on_image[2] = boom
        with self.assertRaises(ConnectionError):
            self.run_pi(cell)
        self.assertEqual(cell.motion(), [("move_j", TARGET_DEG, 0.10)])

    def test_stop_during_the_return_check_sends_no_return(self) -> None:
        """(review R6) should_stop set while the return path is re-checked: Stopped, moved=True, no move back."""
        cell = StubCell()
        flag = [False]
        self.patch_check_path(lambda n, r: flag.__setitem__(0, flag[0] or n == 3))
        with self.assertRaises(ci.Stopped) as cm:
            self.run_pi(cell, should_stop=lambda: flag[0])
        self.assertTrue(cm.exception.moved)
        self.assertEqual(cell.motion(), [("move_j", TARGET_DEG, 0.10)])

    def test_arm_drift_before_the_return_is_refused(self) -> None:
        """(review R7) the arm moved after the return check (another program): gate() refuses, nothing sent."""
        cell = StubCell()

        def nudge(n, r):
            if n == 3:
                cell.q = cell.q + np.radians([0.3, 0, 0, 0, 0, 0])

        self.patch_check_path(nudge)
        with self.assertRaises(cpt.MotionError):
            self.run_pi(cell)
        self.assertEqual(len(cell.motion()), 1)

    def test_a_failing_return_check_sends_no_return(self) -> None:
        """(review R8) the return path re-check fails: MotionError, no move back."""
        cell = StubCell()
        self.patch_check_path(lambda n, r: r.problems.append("injected: cam1 keep-out") if n == 3 else None)
        with self.assertRaises(cpt.MotionError) as cm:
            self.run_pi(cell)
        self.assertIn("NOT moving back", str(cm.exception))
        self.assertEqual(len(cell.motion()), 1)

    def test_gripper_drift_before_the_move_out_is_refused(self) -> None:
        """(review R9) the reading changed > 2 mm between the checks and the move: nothing sent."""
        cell = StubCell()
        self.patch_check_path(lambda n, r: setattr(cell, "width", cell.width - 0.004) if n == 2 else None)
        with self.assertRaises(cpt.Refused) as cm:
            self.run_pi(cell)
        self.assertIn("gripper reads", str(cm.exception))
        self.assertEqual(cell.motion(), [])

    def test_a_short_arrival_sends_nothing_further(self) -> None:
        """(review R12) move_j returned but the arm stopped 2 deg short: MotionError, no captures, no return."""
        cell = StubCell()
        real = cell.move_j

        def short(joints, speed=0.0, acceleration=0.0):
            r = real(joints, speed, acceleration)
            cell.q = cell.q + np.radians([2.0, 0, 0, 0, 0, 0])
            return r

        cell.move_j = short
        with self.assertRaises(cpt.MotionError):
            self.run_pi(cell)
        self.assertEqual(len(cell.motion()), 1)
        self.assertEqual(cell.images(), [])

    def test_frames_before_arrival_are_skipped(self) -> None:
        """No image is asked for before the move_j returned (the stub tracks it); the first frame after the arrival
        (flush) is discarded whatever it shows; a byte-identical repeat is dropped; a frame still showing the arm
        elsewhere (here the shifted torch frame) is rejected by the pad consistency check."""
        cell = StubCell()
        stale = cv2.imread(str(TORCH / "cam1_0.jpg"))      # the arm ~14 mm off: what a frame grabbed moving shows
        cell.image_override[1] = np.zeros((768, 1024, 3), np.uint8)    # flush: anything (black)
        same = cv2.imencode(".jpg", _frames(HELD_NEAR)[1])[1].tobytes()
        cell.image_override[2] = same
        cell.image_override[3] = same                       # a cached frame: the same bytes again
        cell.image_override[4] = stale
        res = self.run_pi(cell)
        self.assertTrue(all(c[2] and not c[3] for c in cell.images()))
        first_image = next(i for i, c in enumerate(cell.calls) if c[0] == "image")
        first_move = next(i for i, c in enumerate(cell.calls) if c[0] == "move_j")
        self.assertLess(first_move, first_image)
        self.assertEqual(len(cell.images()), 5)             # flush + 3 used + 1 duplicate
        shots = res["per_shot"]
        self.assertEqual(len(shots), 3)
        self.assertEqual([s["valid"] for s in shots], [True, False, True])
        self.assertTrue(any(w in shots[1]["reason"] for w in ("displaced", "from where", "no pink pad")),
                        shots[1]["reason"])
        self.assertEqual(res["valid_shots"], 2)

    def test_a_dropped_block_is_no_view(self) -> None:
        cell = StubCell()
        real_move = cell.move_j

        def move_and_drop(joints, speed=0.0, acceleration=0.0):
            r = real_move(joints, speed, acceleration)
            if cell.n_move == 1:
                cell.width = 0.0159          # the block fell out on the way
            return r

        cell.move_j = move_and_drop
        res = self.run_pi(cell, model=_black_model())
        self.assertEqual(res["verdict"], "no_view")
        self.assertIn("no longer holds", res["reason"])
        self.assertEqual([c[0] for c in cell.motion()], ["move_j", "move_j"])   # still brought back, gripper untouched


# ----- the real frames ---------------------------------------------------------------------------------------------

class RealFramesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shots = {run.name: ci.analyse_presentation(ci.read_presentation(run)) for run in RUNS}

    def test_pads_found_in_every_held_shot(self) -> None:
        for run in RUNS:
            p = ci.read_presentation(run)
            for s in self.shots[run.name]:
                with self.subTest(run=run.name, shot=s.index):
                    if run == TORCH and s.index == 0:        # the stale / moving frame: ~20 mm off (see below)
                        self.assertFalse(s.pads.ok)
                        continue
                    self.assertTrue(s.pads.ok, s.pads.reason)
                    self.assertLess(abs(s.pads.axis_deg), 5.0)                     # the jaw axis ~vertical
                    self.assertTrue(0.75 <= s.pads.sep_mm / p.opening_mm <= 1.45)
                    self.assertLess(s.pads.edge_err_mm, 8.0)                       # real: 3-7 mm
                    self.assertTrue(ci.SEP_RANGE_MM[0] <= s.pads.sep_mm <= ci.SEP_RANGE_MM[1])

    def test_held_near_shots_consistent_and_valid(self) -> None:
        sh = self.shots[HELD_NEAR.name]
        self.assertTrue(all(s.valid for s in sh), [s.reason for s in sh])
        cen = np.array([s.pads.centre for s in sh])
        self.assertLess(float(np.ptp(cen, axis=0).max()), 1.5)
        self.assertAlmostEqual(sh[0].pads.sep_mm, 46.0, delta=2.0)                  # the block's ~46 mm waist

    def test_crop_centres_on_the_block(self) -> None:
        """In every valid crop: the core is block-coloured, the pads sit above and below the middle, and the metal
        (busbar + clamps, the open face) runs along the jaw axis through the middle."""
        X, Y = ci._mm_grid(ci.CANON_W, ci.CANON_H, ci.CANON_PPM)
        for run, colour, x_block in ((HELD_NEAR, "black", 0.8), (TORCH, "black", 0.2), (BLUE, "blue", -8.8),
                                     (BLACK_FAR, "black", -0.8)):
            for s in self.shots[run.name]:
                if not s.valid:
                    continue
                with self.subTest(run=run.name, shot=s.index):
                    self.assertEqual(s.colour, colour)
                    pink = ci.pink_mask(s.crop) & (np.abs(X) < 25)
                    up, down = pink & (Y < -15), pink & (Y > 15)
                    self.assertGreater(up.sum(), 100)
                    self.assertGreater(down.sum(), 100)
                    self.assertLess(abs(float(X[up].mean())), 3.0)
                    self.assertLess(abs(float(X[down].mean())), 3.0)
                    self.assertEqual(pink[np.abs(Y) < 15].sum(), 0)              # nothing pink between the pads
                    self.assertAlmostEqual(s.block_x_mm, x_block, delta=1.5)     # the block's centre across
                    core = s.core()
                    hsv = cv2.cvtColor(s.crop, cv2.COLOR_BGR2HSV)
                    ys, xs = np.nonzero(ci.metal_mask(hsv, colour, core) & core)
                    self.assertGreater(len(xs), 20)
                    self.assertLess(abs(float(X[ys, xs].mean()) - s.block_x_mm), 12.0)
                    self.assertLess(s.axis_deg, 20.0)                            # along the jaw: the 'length' grip

    def test_the_shifted_blurred_torch_shot_is_rejected(self) -> None:
        """Rejected on its own (finding: not only relative to the other shots): its pads are ~20 mm from the
        projection (the good shots' 5-6 mm), past the 12 mm limit, so even 2 stale shots of 3 can't outvote 1 good."""
        sh = self.shots[TORCH.name]
        self.assertFalse(sh[0].valid)
        self.assertTrue(any(w in sh[0].reason for w in ("from where", "no pink pad")), sh[0].reason)
        self.assertTrue(sh[1].valid and sh[2].valid)
        fr = _frames(TORCH)
        q = ci.read_presentation(TORCH).q
        alone = ci.analyse_shots([fr[0], fr[0], fr[1]], 39.0, q=q)       # two stale copies + one good
        self.assertEqual([s.valid for s in alone], [False, False, True])
        # alone with one good shot it can't be told which is right: no verdict
        res = ci.inspect_frames(_frames(TORCH)[:2], "black", 0.039, _black_model(), q=ci.read_presentation(TORCH).q)
        self.assertEqual(res["verdict"], "no_view")

    def test_blurred_shot_is_rejected(self) -> None:
        fr = _frames(HELD_NEAR)
        up = cv2.rotate(fr[1], cv2.ROTATE_180)
        k = np.zeros((1, 15), np.float32)
        k[0, :] = 1 / 15
        fr[1] = cv2.rotate(cv2.filter2D(up, -1, k.T), cv2.ROTATE_180)        # vertical motion blur, pads in place
        sh = ci.analyse_shots(fr, 39.0, q=ci.read_presentation(HELD_NEAR).q)
        self.assertEqual([s.valid for s in sh], [True, False, True])
        self.assertIn("blurred", sh[1].reason)

    def test_pads_not_where_expected_is_no_view(self) -> None:
        p = ci.read_presentation(HELD_NEAR)
        view = dict(ci.expected_view(p.q, (1024, 768), p.opening_mm))
        view["tips_px"] = [[t[0] + 200, t[1]] for t in view["tips_px"]]
        res = ci.inspect_frames(_frames(HELD_NEAR), "black", 0.039, _black_model(), view=view)
        self.assertEqual(res["verdict"], "no_view")
        self.assertTrue(all("no pink pad" in s["reason"] for s in res["per_shot"]))

    def test_a_wrong_opening_is_rejected(self) -> None:
        p = ci.read_presentation(HELD_NEAR)
        up = cv2.rotate(_frames(HELD_NEAR)[0], cv2.ROTATE_180)
        v = ci.expected_view(p.q, (1024, 768), p.opening_mm)      # tips where they are, a reading that disagrees
        self.assertIn("the gripper says 62.0 mm", ci.find_pads(up, v, 62.0).reason)
        # through inspect_frames the tips are projected from the reading too: a wrong one puts them > 12 mm from
        # the pads (the real pads sit 5-6 mm off the projection already), so no shot is valid either way
        for gw in (0.020, 0.062):
            res = ci.inspect_frames(_frames(HELD_NEAR), "black", gw, ci.Cam1Model(), q=p.q)
            self.assertEqual(res["verdict"], "no_view")
            self.assertFalse(any(s["valid"] for s in res["per_shot"]))

    def test_no_model_never_passes_and_colour_is_checked(self) -> None:
        q = ci.read_presentation(BLUE).q
        res = ci.inspect_frames(_frames(BLUE), None, 0.044, ci.Cam1Model(), q=q)
        self.assertEqual((res["verdict"], res["colour_seen"], res["face"]), ("no_model", "blue", "open"))
        self.assertFalse(res["ok"])
        res = ci.inspect_frames(_frames(BLUE), "black", 0.044, _black_model(), q=q)
        self.assertEqual(res["verdict"], "no_view")
        self.assertIn("sees a blue block", res["reason"])
        res = ci.inspect_frames(_frames(BLUE), "blue", 0.044, _black_model(), q=q)   # a model, but not for blue
        self.assertEqual(res["verdict"], "no_model")

    def test_upright_frames_too(self) -> None:
        q = ci.read_presentation(HELD_NEAR).q
        up = [cv2.rotate(f, cv2.ROTATE_180) for f in _frames(HELD_NEAR)]
        a = ci.inspect_frames(up, "black", 0.039, ci.Cam1Model(), raw=False, q=q)
        b = ci.inspect_frames(_frames(HELD_NEAR), "black", 0.039, ci.Cam1Model(), q=q)
        self.assertEqual(a["per_shot"][0]["pads"], b["per_shot"][0]["pads"])


# ----- synthetic fit / evaluate ------------------------------------------------------------------------------------

def _jitter(img: np.ndarray, rng) -> np.ndarray:
    """A good presentation: gain / offset, sensor noise and a 2 px pose wobble. (The offset is +-4 grey levels: the
    real shots' black plastic is V ~26, so +-8 would be a +-30 % lighting change, which the lighting check rejects.)"""
    out = img.astype(np.float32) * rng.uniform(0.88, 1.12) + rng.uniform(-4, 4) + rng.normal(0, 3.5, img.shape)
    dx, dy = (int(v) for v in rng.integers(-2, 3, 2))
    return cv2.warpAffine(np.clip(out, 0, 255).astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]),
                          (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def _paint_clamp(raw: np.ndarray) -> np.ndarray:
    """The upper clamp (upright ~(511, 170)) painted over in the plastic's colour: a missing clamp."""
    up = cv2.rotate(raw, cv2.ROTATE_180).copy()
    cv2.rectangle(up, (492, 160), (530, 182), (28, 30, 30), -1)
    return cv2.rotate(up, cv2.ROTATE_180)


def _write(root: Path, label: str, stamp: str, frames: list[np.ndarray], meta_from: Path = HELD_NEAR) -> Path:
    d = root / label / stamp
    d.mkdir(parents=True)
    for i, f in enumerate(frames):
        cv2.imwrite(str(d / f"cam1_{i}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
    m = _meta(meta_from)
    (d / "meta.json").write_text(json.dumps({"step": m["step"], "state_at_target": m["state_at_target"],
                                             "gripper_at_capture": m["gripper_at_capture"]}), encoding="utf-8")
    return d


_MODEL: dict = {}


def _synth_dirs() -> tuple[Path, Path, Path]:
    """(fit dir: 3 good black blocks; eval dir: a 4th good block + a defect; model path), made once."""
    if "dirs" not in _MODEL:
        tmp = Path(tempfile.mkdtemp(prefix="cam1-inspect-test-"))
        rng = np.random.default_rng(0)
        base = _frames(HELD_NEAR)
        for b in (1, 2, 3):
            _write(tmp / "fit", f"black_good_{b}_open", f"s{b}", [_jitter(f, rng) for f in base])
        _write(tmp / "eval", "black_good_4_open", "t0", [_jitter(f, rng) for f in base])
        _write(tmp / "eval", "black_defect_1_open", "d0", [_jitter(_paint_clamp(f), rng) for f in base])
        data, report = ci.fit(tmp / "fit", tmp / "model.json")
        _MODEL.update(dirs=(tmp / "fit", tmp / "eval", tmp / "model.json"), data=data, report=report, tmp=tmp)
    return _MODEL["dirs"]


def _black_model() -> ci.Cam1Model:
    _synth_dirs()
    return ci.Cam1Model(_MODEL["data"])


def tearDownModule() -> None:
    if "tmp" in _MODEL:
        shutil.rmtree(_MODEL["tmp"], ignore_errors=True)


class SyntheticFitTest(unittest.TestCase):
    def test_fit_makes_the_black_open_length_key(self) -> None:
        _, _, path = _synth_dirs()
        data = json.loads(path.read_text())
        self.assertEqual(sorted(data["keys"]), ["black_open_length"])
        e = data["keys"]["black_open_length"]
        self.assertEqual((e["count"], e["presentations"], e["blocks"]), (9, 3, ["black_1", "black_2", "black_3"]))
        self.assertTrue(all(e["tau"][k] >= ci.TAU_FLOOR[k] for k in ci.TAU_FLOOR))
        self.assertIn("leave-one-block-out", "\n".join(_MODEL["report"]))

    def test_good_passes_and_a_missing_clamp_is_a_defect(self) -> None:
        _, ev, _ = _synth_dirs()
        lines, rows = ci.evaluate(ev, _black_model())
        verdicts = {title.split("/")[0]: res for title, _, res in rows}
        good, bad = verdicts["black_good_4_open"], verdicts["black_defect_1_open"]
        self.assertEqual(good["verdict"], "pass", good["reason"])
        self.assertTrue(good["ok"])
        self.assertLess(good["score"], 1.0)
        self.assertEqual(bad["verdict"], "defect", bad["reason"])
        self.assertFalse(bad["ok"])
        self.assertGreaterEqual(bad["components"]["metal"], 1.0)          # the metal map sees the missing clamp
        self.assertGreater(bad["score"], 1.5 * good["score"])
        self.assertIn("== defect: defect 1", lines)
        self.assertIn("== good: pass 1", lines)

    def test_a_held_out_good_called_missing_refuses_the_key(self) -> None:
        """a 'good' block whose held-out shots lose a whole metal cell (here: its clamp painted out) would be called a
        defect: fit refuses the key (fail-closed: no_model, never a model that flags good blocks)."""
        _synth_dirs()
        tmp = Path(tempfile.mkdtemp(prefix="cam1-inspect-test-loo-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        rng = np.random.default_rng(1)
        base = _frames(HELD_NEAR)
        for b in (1, 2):
            _write(tmp, f"black_good_{b}_open", f"s{b}", [_jitter(f, rng) for f in base])
        _write(tmp, "black_good_3_open", "s3", [_jitter(_paint_clamp(f), rng) for f in base])
        data, report = ci.fit(tmp)
        self.assertEqual(data["keys"], {})
        self.assertIn("held-out GOOD shot scores 'missing'", data["refused"]["black_open_length"])
        self.assertIn("REFUSED", "\n".join(report))

    def test_one_presentation_is_not_enough(self) -> None:
        _synth_dirs()
        tmp = Path(tempfile.mkdtemp(prefix="cam1-inspect-test1-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        _write(tmp, "black_good_1_open", "s0", _frames(HELD_NEAR))
        data, report = ci.fit(tmp)
        self.assertEqual(data["keys"], {})
        self.assertIn("no model (fail-closed)", "\n".join(report))

    def test_model_file_and_env(self) -> None:
        _, _, path = _synth_dirs()
        import os
        old = os.environ.get("FORGIS_CAM1_MODEL")
        os.environ["FORGIS_CAM1_MODEL"] = str(path)
        try:
            self.assertTrue(ci.load_model().has("black_open_length"))
        finally:
            if old is None:
                os.environ.pop("FORGIS_CAM1_MODEL")
            else:
                os.environ["FORGIS_CAM1_MODEL"] = old
        self.assertFalse(ci.load_model(Path(tempfile.gettempdir()) / "no-such-cam1-model.json").has("black_open_length"))

    def test_live_run_with_the_model_passes(self) -> None:
        cell = StubCell()
        from unittest import mock

        with mock.patch.dict(os.environ, {"FORGIS_STOP_LATCH": str(Path(tempfile.gettempdir()) / "no-such-latch")}):
            res = ci.present_and_inspect(cell, "black", model=_black_model(), say=lambda *a, **k: None,
                                         sleep=lambda _s: None, confirmed=True, face="open")
        self.assertEqual(res["verdict"], "pass", res["reason"])
        self.assertTrue(res["ok"])
        self.assertEqual(set(res["tau"]), {"appearance", "metal", "outline"})
        self.assertEqual(set(res["components"]), {"appearance", "metal", "missing"})     # no outline for black

    def test_cli_fit_eval_show(self) -> None:
        fit_dir, ev, _ = _synth_dirs()
        out: list[str] = []
        say = lambda *a, **k: out.append(" ".join(str(x) for x in a))  # noqa: E731
        tmp = Path(tempfile.mkdtemp(prefix="cam1-inspect-cli-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        model = tmp / "m.json"
        self.assertEqual(cli.main(["fit", str(fit_dir), "--out", str(model)], say=say), 0)
        self.assertTrue(model.is_file())
        self.assertEqual(cli.main(["eval", str(ev), "--model", str(model)], say=say), 0)
        self.assertIn("== defect: defect 1", "\n".join(out))
        sheet = tmp / "sheet.jpg"
        self.assertEqual(cli.main(["show", str(DATA), "--model", str(model), "--out", str(sheet)], say=say), 0)
        img = cv2.imread(str(sheet))
        self.assertIsNotNone(img)
        self.assertGreater(img.shape[0], 4 * ci.CANON_H)                  # one row per real presentation


# ----- the CLI's live steps ----------------------------------------------------------------------------------------

def _never_connect():
    raise AssertionError("connected to the cell")


class CliLiveTest(Base):
    def run_cli(self, argv, cell, answers=None, connect=None) -> int:
        return cli.main(argv, connect=connect or (lambda: cell), ask=answers or Answers(cell), say=self.say,
                        sleep=lambda _s: None, data_root=Path(self.tmp.name) / "cam1",
                        runs_root=Path(self.tmp.name) / "runs")

    def test_refusals_before_connecting(self) -> None:
        for argv in (["collect", "--label", "black_good_1_open"],                       # no --live
                     ["collect", "--label", "purple_good_1_open", "--live"],
                     ["collect", "--label", "black_good_1", "--live"],                  # no face
                     ["collect", "--label", "black_good_1_open", "--live", "--speed", "0.2"],
                     ["inspect", "--live", "--speed", "0.16"],
                     ["inspect"]):
            self.assertEqual(self.run_cli(argv, None, connect=_never_connect), 2, argv)

    def test_collect_keep_block(self) -> None:
        cell = StubCell()
        ans = Answers(cell, "yes", "clear", "no")          # start; hands clear; don't release
        self.assertEqual(self.run_cli(["collect", "--label", "black_good_1_open", "--live", "--keep-block"], cell,
                                      ans), 0)
        self.assertEqual([c[0] for c in cell.motion()], ["move_j", "move_j"])
        self.assertEqual(ans.prompts[0][1], [])                                 # 'yes' asked before any motion
        self.assertIn("'clear'", ans.prompts[1][0])
        self.assertEqual(ans.prompts[1][1], [])                                 # 'clear' too
        self.assertIn("RELEASE", ans.prompts[2][0])
        saved = list((Path(self.tmp.name) / "cam1" / "black_good_1_open").glob("*/crop_0.png"))
        self.assertEqual(len(saved), 1)
        self.assertIn("the block stays in the gripper", self.text())

    def test_collect_with_handover_and_release(self) -> None:
        cell = StubCell(width=0.0975)             # the gripper at the 74 mm pre-open, empty
        ans = Answers(cell, "yes", "", "clear", "yes")
        self.assertEqual(self.run_cli(["collect", "--label", "black_good_2_open", "--live"], cell, ans), 0)
        kinds = [(c[0], c[1] if c[0] == "gripper_move" else None) for c in cell.motion()]
        self.assertEqual(kinds, [("gripper_move", 0.097), ("gripper_move", 0.0148), ("move_j", None),
                                 ("move_j", None), ("gripper_move", 0.097)])
        clear_prompt = next(p for p in ans.prompts if "'clear'" in p[0])
        self.assertFalse([c for c in clear_prompt[1] if c[0] == "move_j"])     # no motion before 'clear'

    def test_inspect_live(self) -> None:
        cell = StubCell()
        self.assertEqual(self.run_cli(["inspect", "--live", "--colour", "black", "--face", "open"], cell,
                                      Answers(cell, "yes", "clear")), 0)
        self.assertEqual([c[0] for c in cell.motion()], ["move_j", "move_j"])
        self.assertIn("VERDICT", self.text())

    def test_inspect_refused_and_stopped_exit_codes(self) -> None:
        cell = StubCell(jog_on=True)
        self.assertEqual(self.run_cli(["inspect", "--live"], cell, Answers(cell, "yes")), 2)
        self.assertEqual(cell.motion(), [])
        cell = StubCell()
        cell.halted = "STOP pressed"
        self.assertEqual(self.run_cli(["inspect", "--live"], cell, Answers(cell, "yes")), 3)
        self.assertEqual(cell.motion(), [])


    # ---- finding: the CLI honours the cell monitor's STOP latch (a plain cell_api Cell has none of its own)
    def test_cli_stop_latch_during_the_captures_sends_no_return(self) -> None:
        cell = StubCell()
        cell.on_image[2] = self.press_stop
        self.assertEqual(self.run_cli(["inspect", "--live"], cell, Answers(cell, "yes", "clear")), 3)
        self.assertEqual([c[0] for c in cell.motion()], ["move_j"])
        self.assertIn("STOPPED", self.text())
        self.assertIn("go_home.py --pose source_above", self.text())      # the recovery: the arm is out

    def test_cli_stop_latch_at_a_prompt_sends_nothing(self) -> None:
        cell = StubCell()

        class Pressing(Answers):
            def __call__(s2, prompt):
                self.press_stop()
                return super().__call__(prompt)

        self.assertEqual(self.run_cli(["inspect", "--live"], cell, Pressing(cell, "yes", "clear")), 3)
        self.assertEqual(cell.motion(), [])

    def test_cli_stop_latch_before_the_handover_and_during_it(self) -> None:
        # pressed while the first 'yes' waits: the handover's gripper open is never sent
        cell = StubCell(width=0.0975)

        class PressAtYes(Answers):
            def __call__(s2, prompt):
                if "Type 'yes'" in prompt:
                    self.press_stop()
                return super().__call__(prompt)

        self.assertEqual(self.run_cli(["collect", "--label", "black_good_2_open", "--live"], cell,
                                      PressAtYes(cell, "yes", "", "clear", "yes")), 3)
        self.assertEqual(cell.motion(), [])
        # pressed while the HAND OVER prompt waits: the gripper opened, it never closes, nothing else
        self.latch.unlink()
        cell = StubCell(width=0.0975)

        class PressAtHandover(Answers):
            def __call__(s2, prompt):
                if "HAND OVER" in prompt:
                    self.press_stop()
                return super().__call__(prompt)

        self.assertEqual(self.run_cli(["collect", "--label", "black_good_2_open", "--live"], cell,
                                      PressAtHandover(cell, "yes", "", "clear", "yes")), 3)
        self.assertEqual([(c[0], c[1]) for c in cell.motion()], [("gripper_move", 0.097)])
        self.assertIn("during the handover", self.text())

    def test_cli_stop_latch_before_the_release(self) -> None:
        cell = StubCell()                           # pressed as the arm arrives back at source_above
        real = cell.move_j

        def move_then_press(joints, speed=0.0, acceleration=0.0):
            r = real(joints, speed, acceleration)
            if cell.n_move == 2:
                self.press_stop()
            return r

        cell.move_j = move_then_press
        ans = Answers(cell, "yes", "clear", "yes")
        self.assertEqual(self.run_cli(["collect", "--label", "black_good_1_open", "--live", "--keep-block"], cell,
                                      ans), 3)
        self.assertEqual([c[0] for c in cell.motion()], ["move_j", "move_j"])     # no release gripper_move
        self.assertIn("CLAMPED", self.text())

    def test_cli_an_old_stop_latch_is_ignored(self) -> None:
        self.latch.write_text(f"{time.time() - 60.0!r}\n")
        cell = StubCell()
        self.assertEqual(self.run_cli(["inspect", "--live"], cell, Answers(cell, "yes", "clear")), 0)
        self.assertEqual(len(cell.motion()), 2)

    def test_cli_ctrl_c_during_the_captures(self) -> None:
        """(review R15) Ctrl-C at the presenting pose: exit 130, no move back."""
        cell = StubCell()

        def interrupt(_c):
            raise KeyboardInterrupt

        cell.on_image[2] = interrupt
        self.assertEqual(self.run_cli(["inspect", "--live"], cell, Answers(cell, "yes", "clear")), 130)
        self.assertEqual([c[0] for c in cell.motion()], ["move_j"])

    # ---- finding: collect's failures after the handover say the block is clamped; the model loads first
    def test_cli_refused_after_the_handover_says_the_block_is_clamped(self) -> None:
        cell = StubCell(width=0.0975)

        class JogAfterClear(Answers):
            def __call__(s2, prompt):
                a = super().__call__(prompt)
                if "'clear'" in prompt:
                    cell.jog_on = True
                return a

        self.assertEqual(self.run_cli(["collect", "--label", "black_good_2_open", "--live"], cell,
                                      JogAfterClear(cell, "yes", "", "clear", "yes")), 2)
        self.assertEqual([c[0] for c in cell.motion()], ["gripper_move", "gripper_move"])
        self.assertIn("jogging is on", self.text())
        self.assertIn("CLAMPED", self.text())
        self.assertIn("release --live", self.text())

    def test_cli_a_bad_model_is_refused_before_connecting(self) -> None:
        bad = Path(self.tmp.name) / "bad_model.json"
        for content in ("{not json", json.dumps({"version": 1, "keys": {}})):
            bad.write_text(content)
            for argv in (["inspect", "--live", "--model", str(bad)],
                         ["collect", "--label", "black_good_2_open", "--live", "--model", str(bad)]):
                self.assertEqual(self.run_cli(argv, None, connect=_never_connect), 2, (content, argv))
        self.assertIn("refused", self.text())


# ----- the vision findings ---------------------------------------------------------------------------------------

def _pads_view(up: np.ndarray, q, opening: float):
    v = ci.expected_view(q, (up.shape[1], up.shape[0]), opening)
    return v, ci.find_pads(up, v, opening)


def _shift_block(raw: np.ndarray, q, opening: float, dx_mm: float) -> np.ndarray:
    """The frame with everything but the pink pads moved dx_mm across the jaw: the block held further off the pads'
    axis (raw in, raw out)."""
    up = cv2.rotate(raw, cv2.ROTATE_180)
    v, p = _pads_view(up, q, opening)
    ey = np.asarray(p.axis)
    ex = np.array([ey[1], -ey[0]])
    d = np.round(ex * dx_mm * v["short_side_px"] / 46.5)
    moved = cv2.warpAffine(up, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (up.shape[1], up.shape[0]),
                           flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    m = ci.pink_mask(up).astype(np.uint8)
    n, lab, _, cen = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for k in range(1, n):
        if min(np.linalg.norm(cen[k] - np.asarray(c)) for c in (p.top_centroid, p.bottom_centroid)) < 3:
            keep[lab == k] = 1
    keep = cv2.dilate(keep, np.ones((9, 9), np.uint8)) > 0
    moved[keep] = up[keep]
    return cv2.rotate(moved, cv2.ROTATE_180)


def _paint_metal(raw: np.ndarray, q, opening: float, colour: str, sel) -> np.ndarray:
    """The block's metal where sel(X, Y) (crop mm, relative to the block's centre) painted in its plastic's colour."""
    from forgis.defect import colour_masks

    up = cv2.rotate(raw, cv2.ROTATE_180)
    v, p = _pads_view(up, q, opening)
    crop = ci.rectify(up, p, v)
    xc, _ = ci.block_centre_mm(crop, colour, p.sep_mm)
    core = ci.core_window(p.sep_mm, xc)
    met = ci.core_metal(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), colour, core)
    X, Y = ci._mm_grid(ci.CANON_W, ci.CANON_H, ci.CANON_PPM)
    m = cv2.dilate((met & sel(X - xc, Y)).astype(np.uint8), np.ones((5, 5), np.uint8))
    plastic = core & ~(cv2.dilate(met.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    if colour == "blue":
        plastic &= colour_masks(crop)["blue"]
    fill = np.median(crop[plastic], axis=0).astype(np.uint8)
    mu = cv2.warpAffine(m * 255, ci.canon_affine(p, v), (up.shape[1], up.shape[0]), flags=cv2.INTER_LINEAR) > 40
    mu = cv2.dilate(mu.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out = up.copy()
    out[mu] = fill
    return cv2.rotate(out, cv2.ROTATE_180)


HN_Q = None


def _hn() -> tuple[list[np.ndarray], np.ndarray, float]:
    p = ci.read_presentation(HELD_NEAR)
    return _frames(HELD_NEAR), p.q, p.opening_mm


class OperatingPointTest(unittest.TestCase):
    """finding (high): the metal channels can fire (an absolute rule, and fit checks it), only held-near frames are
    fitted / scored, and a block further off the pads' axis keeps its metal."""

    def test_only_held_near_presentations_are_fitted(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="cam1-pose-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        rng = np.random.default_rng(4)
        for b, run in ((1, BLACK_FAR), (2, TORCH), (3, BLACK_FAR)):            # 0.25 m 'held' runs
            _write(tmp, f"black_good_{b}_open", "s", [_jitter(f, rng) for f in _frames(run)], meta_from=run)
        data, report = ci.fit(tmp)
        self.assertEqual(data["keys"], {})
        self.assertEqual(sum("model is for 'held-near' only" in r for r in report), 3)

    def test_frames_from_another_pose_get_no_model(self) -> None:
        q = ci.read_presentation(BLACK_FAR).q
        res = ci.inspect_frames(_frames(BLACK_FAR), "black", 0.040, _black_model(), q=q, face="open")
        self.assertEqual(res["verdict"], "no_model")
        self.assertIn("held-near", res["reason"])

    def test_fit_reports_full_metal_removal_and_refuses_a_metal_free_open_key(self) -> None:
        e = _MODEL["data"]["keys"]["black_open_length"] if _synth_dirs() else None
        self.assertGreaterEqual(e["full_metal_removal"]["best"], 1.0)
        self.assertGreaterEqual(e["full_metal_removal"]["need_cells"], 4)
        self.assertIn("all metal gone", "\n".join(_MODEL["report"]))
        # good 'open' presentations whose metal is all gone: no metal channel could fire -> refused
        tmp = Path(tempfile.mkdtemp(prefix="cam1-nometal-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        frames, q, op = _hn()
        rng = np.random.default_rng(6)
        bare = [_paint_metal(f, q, op, "black", lambda X, Y: np.ones_like(X, bool)) for f in frames]
        for b in (1, 2, 3):
            _write(tmp, f"black_good_{b}_open", "s", [_jitter(f, rng) for f in bare])
        data, report = ci.fit(tmp)
        self.assertNotIn("black_open_length", data["keys"])
        self.assertIn("ALL the metal gone", data["refused"]["black_open_length"])

    def test_missing_metal_is_a_defect_whatever_tau(self) -> None:
        """A needed cell with under 30 % of the good blocks' metal scores 'missing' >= 1.0 on its own, so the verdict
        doesn't hang on a tau (the old metal tau could exceed the largest reachable score)."""
        frames, q, op = _hn()
        model = _black_model()
        e = model.entry("black_open_length")
        e = dict(e, tau=dict(e["tau"], metal=50.0))                       # a tau no metal score could reach
        data = dict(_MODEL["data"], keys={"black_open_length": e})
        res = ci.inspect_frames([_paint_metal(f, q, op, "black", lambda X, Y: Y < -6) for f in frames], "black",
                                op / 1000, ci.Cam1Model(data), q=q, face="open")
        self.assertEqual(res["verdict"], "defect", res["reason"])
        self.assertGreaterEqual(res["components"]["missing"], 1.0)

    def test_screw_busbar_clamp_and_all_metal_are_defects(self) -> None:
        frames, q, op = _hn()
        for name, sel in (("screw arm", lambda X, Y: (Y < -6) & (X > 2.5)), ("busbar", lambda X, Y: np.abs(Y) <= 6),
                          ("lower clamp", lambda X, Y: Y > 6), ("all", lambda X, Y: np.ones_like(X, bool))):
            with self.subTest(name):
                res = ci.inspect_frames([_paint_metal(f, q, op, "black", sel) for f in frames], "black", op / 1000,
                                        _black_model(), q=q, face="open")
                self.assertEqual(res["verdict"], "defect", res["reason"])
                self.assertGreaterEqual(res["components"]["metal"], 1.0)

    def test_a_block_further_off_axis_keeps_its_metal_and_passes(self) -> None:
        """finding (high): the old side filter dropped the busbar + clamps at 8-10 mm off-axis (metal_frac -> 0, grip
        -> 'height' -> no_model). Now the metal stays, the grip stays 'length', good passes and a defect stays one."""
        frames, q, op = _hn()
        base = ci.analyse_shots(frames, op, q=q)
        for dx in (-10.0, -8.0, 8.0, 10.0):
            with self.subTest(dx=dx):
                fr = [_shift_block(f, q, op, dx) for f in frames]
                sh = ci.analyse_shots(fr, op, q=q)
                for s0, s in zip(base, sh):
                    self.assertGreater(s.metal_frac, 0.8 * s0.metal_frac)
                    self.assertAlmostEqual(s.block_x_mm, s0.block_x_mm + dx, delta=1.5)
                    self.assertLess(s.axis_deg, 20.0)
                res = ci.inspect_frames(fr, "black", op / 1000, _black_model(), q=q, face="open")
                self.assertEqual(res["verdict"], "pass", res["reason"])
                bad = [_shift_block(_paint_metal(f, q, op, "black", lambda X, Y: Y < -6), q, op, dx) for f in frames]
                res = ci.inspect_frames(bad, "black", op / 1000, _black_model(), q=q, face="open")
                self.assertEqual(res["verdict"], "defect", res["reason"])


class EmptyGripperTest(unittest.TestCase):
    """finding (high): an empty gripper must never pass offline: no opening / under 20 mm, or pads closer than a
    block allows (whatever the reading), or too little of the face visible -> no_view."""

    def test_empty_gripper_frames(self) -> None:
        q = ci.read_presentation(EMPTY).q
        fr = _frames(EMPTY)
        for gw in (0.0, None, 0.02):
            res = ci.inspect_frames(fr, "black", gw, _black_model(), q=q, face="open")
            self.assertEqual(res["verdict"], "no_view", gw)
        # the closed tips split by a dark seam (two pink blobs) and a reading that claims a block: the pads are
        # ~3 mm apart, not 33-66 -> no shot valid
        seam = []
        v = ci.expected_view(q, (1024, 768), 40.0)
        y = int(round(np.mean([t[1] for t in v["tips_px"]])))
        for f in fr:
            up = cv2.rotate(f, cv2.ROTATE_180).copy()
            up[y - 2:y + 2, 440:580] = (20, 20, 20)
            seam.append(up)
        res = ci.inspect_frames(seam, "black", 0.040, _black_model(), raw=False, q=q, face="open")
        self.assertEqual(res["verdict"], "no_view")
        self.assertFalse(any(s["valid"] for s in res["per_shot"]))

    def test_the_opening_floor_takes_the_beige_grip_not_a_closed_gripper(self) -> None:
        """the beige WTN 4 grips at 25-28.5 mm (real, 2026-12-13): past the opening gate; the pads still decide (these
        are an RS PRO's, ~46 mm apart: a 26.7 mm reading disagrees, ratio 1.7 -> no shot valid -> no_view). Closed on
        nothing (0 mm) or under 20 mm -> 'no block between the tips' whatever the pads show."""
        frames, q, _ = _hn()
        self.assertEqual(ci.MIN_OPENING_MM, 20.0)
        res = ci.score_shots(ci.analyse_shots(frames, 26.7, q=q), "black", 26.7, _black_model(), face="open", q=q)
        self.assertNotIn("no block between the tips", res["reason"])
        self.assertEqual(res["verdict"], "no_view")
        for o in (0.0, 19.9):
            res = ci.score_shots(ci.analyse_shots(frames, o, q=q), "black", o, _black_model(), face="open", q=q)
            self.assertEqual(res["verdict"], "no_view", o)
            self.assertIn("no block between the tips", res["reason"])

    @unittest.skipUnless((REAL / "beige_good_1_open").is_dir(), "no real beige captures (data/inspector/cam1)")
    def test_real_beige_shots_are_valid_held_shots(self) -> None:
        """the real beige presentations (opening 26.7-28.5 mm) give valid shots: pads 33-66 mm apart, ratio to the
        opening within PAD_SEP_RATIO (they were all skipped at fit with the old 30 mm floor)."""
        pres = [p for p in ci.iter_presentations(REAL) if p.colour == "beige"]
        self.assertGreaterEqual(len(pres), 2)
        for p in pres:
            self.assertGreaterEqual(p.opening_mm, ci.MIN_OPENING_MM, p.path)
            shots = ci.analyse_presentation(p)
            self.assertGreaterEqual(sum(s.valid for s in shots), ci.MIN_VALID_SHOTS, [s.reason for s in shots])
            for s in shots:
                self.assertTrue(ci.SEP_RANGE_MM[0] <= s.pads.sep_mm <= ci.SEP_RANGE_MM[1], s.pads.sep_mm)

    def test_no_gripper_reading_is_no_view(self) -> None:
        frames, q, _ = _hn()
        res = ci.inspect_frames(frames, "black", None, _black_model(), q=q, face="open")
        self.assertEqual(res["verdict"], "no_view")
        self.assertIn("no gripper reading", res["reason"])

    def test_too_little_of_the_face_visible(self) -> None:
        frames, q, op = _hn()
        model = _black_model()
        shots = ci.analyse_shots(frames, op, q=q)
        for s in shots:
            s.planes = ci.Planes.of(s.crop, "black", s.core(), s.inside)
            s.planes.a[20:52, 30:66, 4] = 1.0                                # 'pink' over the face's middle
        res = ci.score_shots(shots, "black", op, model, face="open", q=q)
        self.assertEqual(res["verdict"], "no_view")
        self.assertIn("of the block's face is visible", res["reason"])


class ChannelsTest(unittest.TestCase):
    """findings (medium): no outline channel that can't fire (none for black; off when its tau leaves < 1.0),
    blue's metal checked at both bars, the block's silhouette its colour's largest component only."""

    def test_black_has_no_outline_channel(self) -> None:
        self.assertEqual(ci.OUTLINE_WEIGHT["black"], 0.0)
        frames, q, op = _hn()
        res = ci.inspect_frames(frames, "black", op / 1000, _black_model(), q=q, face="open")
        self.assertNotIn("outline", res["components"])

    def test_an_outline_tau_that_cant_reach_one_turns_it_off(self) -> None:
        fit_dir, _, _ = _synth_dirs()
        old_w, old_f = dict(ci.OUTLINE_WEIGHT), dict(ci.TAU_FLOOR)
        ci.OUTLINE_WEIGHT["black"] = 1.0
        ci.TAU_FLOOR["outline"] = 1.2                                      # raw outline <= 1: at most 0.83x
        try:
            data, report = ci.fit(fit_dir)
        finally:
            ci.OUTLINE_WEIGHT.clear(), ci.OUTLINE_WEIGHT.update(old_w)
            ci.TAU_FLOOR.clear(), ci.TAU_FLOOR.update(old_f)
        self.assertFalse(data["keys"]["black_open_length"]["outline_on"])
        self.assertIn("outline OFF", "\n".join(report))

    def test_blue_silhouette_is_the_largest_blue_component(self) -> None:
        img = np.full((144, 192, 3), 30, np.uint8)
        cv2.rectangle(img, (40, 20), (120, 124), (200, 60, 20), -1)       # the block (BGR blue)
        cv2.rectangle(img, (160, 30), (185, 100), (230, 120, 60), -1)     # a blue-lit window behind
        m = ci.block_mask(img, "blue")
        self.assertTrue(m[70, 80])
        self.assertFalse(m[60, 170])

    def test_blue_metal_is_checked_at_both_bars(self) -> None:
        """finding (medium): blue's metal is two short bars; the old fixed 0.08 per-cell threshold kept one cell, so
        painting the other bar out scored 0 (PASS). Now both bars' cells are needed and either one gone is a defect."""
        p = ci.read_presentation(BLUE)
        fr = _frames(BLUE)
        rng = np.random.default_rng(8)
        shots = [s for s in ci.analyse_shots([_jitter(fr[i], rng) for i in (0, 1, 0, 1)], p.opening_mm, q=p.q)
                 if s.valid]
        tpl, _ = ci.fit_template("blue", "length", [ci.Planes.of(s.crop, "blue", s.core(), s.inside) for s in shots],
                                 [s.block_x_mm for s in shots])
        rows = np.nonzero(tpl.need.any(axis=1))[0]
        self.assertTrue((rows < 6).any() and (rows >= 6).any(), tpl.need.astype(int))   # above and below the middle

        def score(raw):
            s = ci.analyse_shots([raw], p.opening_mm, q=p.q)[0]
            q, _ = tpl.align(ci.Planes.of(s.crop, "blue", s.core(), s.inside))
            return tpl.scores(q)

        self.assertLess(score(fr[2])["missing"], 0.5)
        for name, sel in (("upper bar", lambda X, Y: Y < 0), ("lower bar", lambda X, Y: Y > 0)):
            with self.subTest(name):
                self.assertGreaterEqual(score(_paint_metal(fr[2], p.q, p.opening_mm, "blue", sel))["missing"], 1.0)


class FaceGripTest(unittest.TestCase):
    """finding (medium): face and grip come from the caller; the image only checks them."""

    def test_metal_on_a_face_given_as_closed_is_no_view(self) -> None:
        frames, q, op = _hn()
        res = ci.inspect_frames(frames, "black", op / 1000, _black_model(), q=q, face="closed")
        self.assertEqual(res["verdict"], "no_view")
        self.assertIn("given as closed", res["reason"])

    def test_an_open_face_with_its_metal_gone_is_scored_not_flipped(self) -> None:
        frames, q, op = _hn()
        bare = [_paint_metal(f, q, op, "black", lambda X, Y: np.ones_like(X, bool)) for f in frames]
        res = ci.inspect_frames(bare, "black", op / 1000, _black_model(), q=q, face="open")
        self.assertEqual((res["verdict"], res["key"], res["face_source"]), ("defect", "black_open_length", "given"))
        # and given 'open', a shot the image reads as closed is scored as the open key (its missing metal is the
        # defect), never switched to the closed key's template
        model = _black_model()
        model.face = lambda colour, ff: ("closed", 0.9)
        res = ci.inspect_frames(bare, "black", op / 1000, model, q=q, face="open")
        self.assertEqual((res["verdict"], res["key"], res["face_image"]), ("defect", "black_open_length", "closed"))

    def test_metal_across_the_jaw_contradicts_a_length_grip(self) -> None:
        self.assertIsNone(ci.check_grip("length", 5.0))
        self.assertIn("across the jaw", ci.check_grip("length", 80.0))
        self.assertIsNone(ci.check_grip("length", None))
        frames, q, op = _hn()
        shots = ci.analyse_shots(frames, op, q=q)
        for s in shots:
            s.axis_deg = 85.0
        res = ci.score_shots(shots, "black", op, _black_model(), face="open", q=q)
        self.assertEqual(res["verdict"], "no_view")
        self.assertEqual(res["grip_source"], "given")


class CropTest(unittest.TestCase):
    """finding (medium): a wider crop across the jaw, and pixels from outside the frame / crop never scored."""

    def test_the_off_axis_blue_block_fits_with_room(self) -> None:
        s = next(s for s in ci.analyse_presentation(ci.read_presentation(BLUE)) if s.valid)
        half = ci.CANON_W_MM / 2
        left = s.block_x_mm - ci.BLOCK_FACE_MM["blue"][0] / 2
        self.assertGreater(left + half, 10.0)                              # >= 10 mm to spare (was 2.8)

    def test_outside_pixels_are_marked(self) -> None:
        frames, q, op = _hn()
        up = cv2.rotate(frames[0], cv2.ROTATE_180)
        v, p = _pads_view(up, q, op)
        self.assertTrue(ci.rectify_inside(up.shape, p, v).all())
        edge = ci.Pads(True, centre=(20.0, 200.0), axis=(0.0, 1.0))        # the crop hanging off the frame's edge
        ins = ci.rectify_inside(up.shape, edge, v)
        self.assertFalse(ins[:, :20].any())
        self.assertTrue(ins[:, -20:].all())
        pl = ci.Planes.of(ci.rectify(up, p, v), "black", ci.core_window(p.sep_mm), ins)
        self.assertEqual(float(pl.inside[:, :5].max()), 0.0)
        moved = ci.Planes.of(ci.rectify(up, p, v), "black", ci.core_window(p.sep_mm)).warp(0.0, 0.0, 10.0, 0.0)
        self.assertEqual(float(moved.inside[:, :10].max()), 0.0)            # shifted in: not inside, not scored
        self.assertEqual(float(moved.inside[:, 12:-12].min()), 1.0)


class PadsTest(unittest.TestCase):
    """finding (low): skin passes the pink test; the pads must be pad-sized, of similar size, where expected."""

    def _lower_pad_replaced(self, area_mm2: float, offset_mm: float) -> ci.Pads:
        frames, q, op = _hn()
        up = cv2.rotate(frames[0], cv2.ROTATE_180).copy()
        v, p = _pads_view(up, q, op)
        ppm = v["px_per_mm"]
        m = ci.pink_mask(up).astype(np.uint8)
        n, lab, _, cen = cv2.connectedComponentsWithStats(m, 8)
        k = 1 + int(np.argmin([np.linalg.norm(cen[j] - np.asarray(p.bottom_centroid)) for j in range(1, n)]))
        up[cv2.dilate((lab == k).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = (60, 60, 60)
        r = int(round(math.sqrt(area_mm2 / math.pi) * ppm))
        c = np.asarray(p.bottom) + np.array([offset_mm * ppm, r])
        cv2.circle(up, tuple(int(round(x)) for x in c), r, (120, 80, 230), -1)     # skin-ish pink (passes the test)
        return ci.find_pads(up, v, op)

    def test_a_small_skin_blob_is_not_a_pad(self) -> None:
        pads = self._lower_pad_replaced(25.0, 0.0)                          # the reviewer's 73 px blob: 25 mm^2
        self.assertFalse(pads.ok)

    def test_a_pad_far_from_its_tip_is_not_taken(self) -> None:
        self.assertTrue(self._lower_pad_replaced(150.0, 0.0).ok)            # pad-sized, where expected: fine
        far = self._lower_pad_replaced(150.0, 16.0)
        self.assertFalse(far.ok)

    def test_pads_of_very_different_size_are_not_a_pair(self) -> None:
        pads = self._lower_pad_replaced(45.0, 0.0)                          # 45 vs ~140 mm^2: ratio 0.32... ok
        self.assertTrue(pads.ok or "similar size" in pads.reason)
        old = ci.PAD_AREA_RATIO_MIN
        ci.PAD_AREA_RATIO_MIN = 0.5
        try:
            self.assertIn("similar size", self._lower_pad_replaced(45.0, 0.0).reason)
        finally:
            ci.PAD_AREA_RATIO_MIN = old


class ModelGatesTest(unittest.TestCase):
    """finding (low): shots are also checked against the fitted good shots: their pad offset (a stale frame, cam1
    bumped) and their lighting (a torch: the plastic much brighter)."""

    def test_pads_off_the_fitted_offset_are_displaced(self) -> None:
        frames, q, op = _hn()
        moved = [np.roll(f, -11, axis=0) for f in frames]                  # raw: -11 rows = 5 mm down upright
        res = ci.inspect_frames(moved, "black", op / 1000, _black_model(), q=q, face="open")
        self.assertEqual(res["verdict"], "no_view")
        self.assertIn("where the fitted good shots had them", res["reason"])

    def test_much_brighter_plastic_is_rejected_as_lighting(self) -> None:
        frames, q, op = _hn()
        lit = [np.clip(f.astype(np.float32) * 1.7, 0, 255).astype(np.uint8) for f in frames]
        res = ci.inspect_frames(lit, "black", op / 1000, _black_model(), q=q, face="open")
        self.assertEqual(res["verdict"], "no_view")
        self.assertIn("lighting", res["reason"])


if __name__ == "__main__":
    unittest.main()
