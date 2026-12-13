"""scripts/cam1_present_test.py against a stub cell: plan touches no cell; every refusal sends nothing; each live step
sends exactly [move_j(target), captures, move_j(source_above)] (held: the gripper calls first, nothing moves before
'clear'); an error stops all further motion; captures are saved; cam1.json projects recorded fingertips to within a
few px. Regressions: the arm / jogging / the cell's mode / the gripper changing while a prompt waits (or between the
check and the send) -> nothing sent; the self-clearance check (exact, vs dense sampling) and the gripper-width rule."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cam1_present_test as cpt  # noqa: E402
from forgis import fk  # noqa: E402

MOTION = {"move_j", "move_l", "servo", "servo_start", "gripper_move", "gripper_open", "gripper_close", "stop",
          "gripper_stop", "image"}
SOURCE_DEG = cpt.load_pose_deg("source_above")
HOME_DEG = cpt.load_pose_deg("home")

# Recorded cam1 frames (raw 640x480): (episode, frame, used in cam1.json's fit, joints rad, the two pink finger blobs'
# centroids px, by the cam1 study's detector: hue >= 160 or <= 2, S > 110, V > 80). Episode UR12e_2-20261213-004902
# was NOT in the fit (a hold-out recorded after it).
FRAMES = [
    ("UR12e_2-20261213-004902", 0, False, [-2.268136, -1.827202, 1.947611, -1.696551, -1.567168, -0.988391],
     [[341.4, 336.79], [421.18, 330.21]]),
    ("UR12e_2-20261213-004902", 108, False, [-2.281463, -1.756042, 2.192451, -2.012556, -1.567418, -0.999697],
     [[338.87, 239.73], [411.12, 230.34]]),
    ("UR12e_2-20261213-004902", 270, False, [-2.277532, -1.721801, 2.20423, -2.058541, -1.567542, -0.995476],
     [[336.23, 231.39], [406.44, 222.24]]),
    ("UR12e_2-20261212-172708", 0, True, [-2.342202, -1.922979, 1.842936, -1.495087, -1.568432, -0.771969],
     [[341.78, 401.83], [432.69, 394.03]]),
    ("UR12e_2-20261212-173537", 609, True, [-2.328193, -1.806993, 2.410854, -2.18007, -1.568252, -0.903283],
     [[355.71, 172.26], [429.25, 167.52]]),
    ("UR12e_2-20261212-185700", 0, True, [-2.184054, -1.564442, 1.581542, -1.591679, -1.569347, -0.613279],
     [[310.95, 375.92], [372.23, 374.79]]),
    ("UR12e_2-20261212-190229", 153, True, [-2.182542, -1.489257, 1.47194, -1.55957, -1.565318, -1.344278],
     [[309.4, 378.93], [351.94, 382.77]]),
]

# Injected targets (deg): the block face 0.12 m from cam1's lens (inside the keep-out), and the tool straight down
# under source_above with the TCP at z 0.17 m (tips ~4 cm over the bin's rim: forgis.fk's fence alone passes it).
KEEPOUT_DEG = (-131.36, -76.85, 102.25, -25.38, -130.4, -90.23)
LOW_OVER_BIN_DEG = (-130.01, -98.0, 125.25, -117.7, -92.43, -21.67)


def _jpeg(w: int, h: int) -> bytes:
    import cv2

    img = np.full((h, w, 3), 90, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class StubCell:
    """The cell_api calls the script uses. Records every call; motion is instant."""

    def __init__(self, q_deg=SOURCE_DEG, mode="ready", jog_on=False, width=0.0159, block=True, image_size=(640, 480)):
        self.q = np.radians(np.asarray(q_deg, dtype=float))
        self.mode, self.moving, self.jog_on = mode, False, jog_on
        self.width, self.block = width, block
        self.calls: list[tuple] = []
        self.jpeg = _jpeg(*image_size)
        self.cam2_jpeg = _jpeg(1024, 768)
        self.fail_move_j: dict[int, BaseException] = {}   # n-th move_j (1-based) raises this
        self.mode_after_move: dict[int, str] = {}         # n-th move_j leaves the arm in this mode
        self.on_state: dict[int, object] = {}             # n-th state() call (1-based): call this first (cell) ->
        self.on_image: dict[int, object] = {}             # ... n-th image() call: call this after it
        self.jog_fails = False
        self.n_move = self.n_state = self.n_image = 0

    # reads
    def state(self) -> dict:
        self.calls.append(("state",))
        self.n_state += 1
        if self.n_state in self.on_state:
            self.on_state[self.n_state](self)
        return {"position": self.q.tolist(), "mode": self.mode, "moving": self.moving, "stamp": 1.0, "age_s": 0.01,
                "tcp_pose": [0.0] * 7}

    def capabilities(self) -> dict:
        self.calls.append(("capabilities",))
        return {"joint_names": list(fk.JOINT_NAMES), "joint_min": [-2 * math.pi] * 6, "joint_max": [2 * math.pi] * 6}

    def jog_status(self) -> dict:
        self.calls.append(("jog_status",))
        if self.jog_fails:
            raise RuntimeError("jog_status: no jogging on this cell")
        return {"on": self.jog_on}

    def gripper_state(self) -> dict:
        self.calls.append(("gripper_state",))
        return {"width": self.width}

    def image(self, camera: str) -> bytes:
        self.calls.append(("image", camera))
        self.n_image += 1
        if self.n_image in self.on_image:
            self.on_image[self.n_image](self)
        return self.jpeg if camera == "cam1" else self.cam2_jpeg

    # motion
    def move_j(self, joints, speed=0.0, acceleration=0.0) -> str:
        self.n_move += 1
        self.calls.append(("move_j", [round(math.degrees(v), 2) for v in joints], speed))
        if self.n_move in self.fail_move_j:
            raise self.fail_move_j[self.n_move]
        self.q = np.asarray(joints, dtype=float)
        if self.n_move in self.mode_after_move:
            self.mode = self.mode_after_move[self.n_move]
        return "done"

    def gripper_move(self, width, force) -> dict:
        self.calls.append(("gripper_move", round(float(width), 4), float(force)))
        if width < 0.02:   # closing
            self.width = 0.0834 if self.block else 0.0159
        else:
            self.width = float(width)
        return {"width": self.width, "holding": self.block, "reached_goal": not self.block}

    def stop(self) -> str:
        self.calls.append(("stop",))
        return "stopped"

    def gripper_stop(self) -> str:
        self.calls.append(("gripper_stop",))
        return "stopped"

    def motion(self) -> list[tuple]:
        return [c for c in self.calls if c[0] in MOTION]


class Answers:
    """Scripted answers to the prompts; remembers how many motions had been sent at each prompt. during: {n-th prompt
    (1-based): f(cell)} runs while that prompt waits (another program moving the arm, a protective stop, the pad)."""

    def __init__(self, cell: StubCell | None, *answers: str, during: dict | None = None):
        self.cell, self.answers, self.prompts, self.during = cell, list(answers), [], during or {}

    def __call__(self, prompt: str) -> str:
        self.prompts.append((prompt, list(self.cell.motion()) if self.cell else []))
        if len(self.prompts) in self.during:
            self.during[len(self.prompts)](self.cell)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


def moved_to(q_deg):
    def f(cell: StubCell) -> None:
        cell.q = np.radians(np.asarray(q_deg, dtype=float))
    return f


def nudged(joint: int, deg: float):
    """A small move: still within source_above's 1 deg, but not where the path was checked from."""
    def f(cell: StubCell) -> None:
        cell.q = cell.q + np.radians(np.eye(6)[joint] * deg)
    return f


def set_attr(name: str, value):
    def f(cell: StubCell) -> None:
        setattr(cell, name, value)
    return f


# what can change while a prompt waits, and what the refusal says
CHANGES = {"moved low over the bin": (moved_to((-130.01, -98.0, 125.25, -117.7, -92.43, -21.67)), "moved"),
           "nudged 0.3 deg": (nudged(1, 0.3), "moved since it was checked"),
           "protective stop": (set_attr("mode", "protective_stop"), "not 'ready'"),
           "jogging on": (set_attr("jog_on", True), "jogging is on"),
           "moving": (set_attr("moving", True), "is moving"),
           "jog_status fails": (set_attr("jog_fails", True), "can't confirm jogging is off")}


def _never_connect():
    raise AssertionError("connected to the cell")


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.out: list[str] = []
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def say(self, *a, **_k) -> None:
        self.out.append(" ".join(str(x) for x in a))

    def text(self) -> str:
        return "\n".join(self.out)

    def coarse(self) -> None:
        """Sequence tests: 2 deg path samples (the checks still run; test_plan runs them at 0.5 deg)."""
        real = cpt.PATH_STEP_DEG
        cpt.PATH_STEP_DEG = 2.0
        self.addCleanup(setattr, cpt, "PATH_STEP_DEG", real)

    def run_main(self, argv, cell=None, answers=None, connect=None) -> int:
        return cpt.main(argv, connect=connect or (lambda: cell), ask=answers or Answers(cell),
                        say=self.say, sleep=lambda _s: None, out_root=Path(self.tmp.name))

    def add_step(self, name: str, joints, held: bool = False) -> None:
        cpt.STEPS[name] = cpt.Step(name, 0.25, held, tuple(joints), "injected by a test")
        self.addCleanup(cpt.STEPS.pop, name)


class PlanTest(Base):
    def test_plan_makes_no_cell_calls_and_every_step_passes(self) -> None:
        self.assertEqual(cpt.main([], connect=_never_connect, ask=_never_connect, say=self.say), 0)
        t = self.text()
        self.assertIn("PLAN: all steps pass every check", t)
        for name in cpt.STEPS:
            self.assertIn(f"== {name}:", t)
        self.assertEqual(t.count("=> OK"), len(cpt.STEPS))
        self.assertIn("60 mm side 64 px", t)            # d 0.25 m at 640x480 (the study: ~64 px)
        self.assertIn("1024x768 upright", t)

    def test_plan_refuses_an_injected_bad_target(self) -> None:
        self.coarse()
        self.add_step("test-keepout", KEEPOUT_DEG)
        self.assertEqual(cpt.main(["plan"], connect=_never_connect, say=self.say), 2)
        self.assertIn("REFUSED steps: test-keepout", self.text())

    def test_live_steps_need_live(self) -> None:
        for step in ("check", "empty-near", "held", "release"):
            self.assertEqual(cpt.main([step], connect=_never_connect, say=self.say), 2)
        self.assertIn("add --live", self.text())

    def test_speed_cap(self) -> None:
        for speed in ("0.2", "0.16", "0", "-0.1", "nan"):
            cell = StubCell()
            self.assertEqual(self.run_main(["empty-near", "--live", "--speed", speed], cell, Answers(cell, "yes"),
                                           connect=_never_connect), 2)
            self.assertEqual(cell.calls, [])
        self.assertEqual(cpt.main(["plan", "--speed", "0.3"], connect=_never_connect, say=self.say), 2)


class RefusalTest(Base):
    def assert_refused(self, cell: StubCell, argv, *answers, contains: str = "") -> None:
        self.assertEqual(self.run_main(argv, cell, Answers(cell, *answers)), 2)
        self.assertEqual(cell.motion(), [], "a refused step sent a motion (or a stop)")
        if contains:
            self.assertIn(contains, self.text())

    def test_not_at_source_above(self) -> None:
        self.assert_refused(StubCell(q_deg=HOME_DEG), ["empty-near", "--live"], "yes",
                            contains="python scripts/go_home.py --pose source_above")

    def test_slightly_off_source_above(self) -> None:
        q = list(SOURCE_DEG)
        q[1] += 1.5
        self.assert_refused(StubCell(q_deg=q), ["held", "--live"], "yes", "", "clear", contains="1.5 deg off")

    def test_not_ready(self) -> None:
        for mode in ("protective_stop", "emergency_stop", "freedrive", "disabled"):
            self.assert_refused(StubCell(mode=mode), ["empty-far", "--live"], "yes", contains="not 'ready'")

    def test_moving(self) -> None:
        cell = StubCell()
        cell.moving = True
        self.assert_refused(cell, ["empty-near", "--live"], "yes", contains="moving")

    def test_stale_state(self) -> None:
        cell = StubCell()
        real = cell.state
        cell.state = lambda: {**real(), "age_s": 5.0}
        self.assert_refused(cell, ["empty-near", "--live"], "yes", contains="s old")

    def test_jogging(self) -> None:
        self.assert_refused(StubCell(jog_on=True), ["empty-near", "--live"], "yes", contains="jogging is on")
        cell = StubCell()
        cell.jog_fails = True
        self.assert_refused(cell, ["empty-near", "--live"], "yes", contains="can't confirm jogging is off")

    def test_wrist3_cable_guard(self) -> None:
        geo = cpt.load_geometry()
        q = geo.q_source.copy()
        q[5] = math.radians(HOME_DEG[5] + 250)
        pc = cpt.check_path(geo, geo.q_source, q, step_deg=5.0)
        self.assertTrue(any("cable guard" in p for p in pc.problems))

    def test_not_confirmed(self) -> None:
        for answer in ("no", "y", ""):
            self.assert_refused(StubCell(), ["empty-near", "--live"], answer, contains="not confirmed")
        self.assert_refused(StubCell(), ["empty-near", "--live"], contains="no answer")   # EOF

    def test_injected_target_in_the_cam1_keepout(self) -> None:
        self.coarse()
        self.add_step("test-keepout", KEEPOUT_DEG)
        self.assert_refused(StubCell(), ["test-keepout", "--live"], "yes", contains="cam1 keep-out")
        self.assertIn("cam1 mount column", self.text())

    def test_injected_target_below_the_rim(self) -> None:
        self.coarse()
        self.add_step("test-low", LOW_OVER_BIN_DEG)
        ok, _ = fk.check_batch(np.radians([LOW_OVER_BIN_DEG]), dt=fk.MAX_DT_S)
        self.assertTrue(ok, "the injected target should pass forgis.fk's fence: the rim check must catch it")
        self.assert_refused(StubCell(), ["test-low", "--live"], "yes", contains="source-bin rim")

    def test_keepout_radius_is_enforced(self) -> None:
        self.coarse()
        real = cpt.CAM1_KEEPOUT_M
        cpt.CAM1_KEEPOUT_M = 0.30   # the 0.25 m target is now inside it
        self.addCleanup(setattr, cpt, "CAM1_KEEPOUT_M", real)
        self.assert_refused(StubCell(), ["empty-near", "--live"], "yes", contains="cam1 keep-out")


class SequenceTest(Base):
    def setUp(self) -> None:
        super().setUp()
        self.coarse()

    def target(self, step: str) -> list[float]:
        return [round(v, 2) for v in cpt.STEPS[step].joints_deg]

    def expected(self, step: str, speed: float = cpt.DEFAULT_SPEED) -> list[tuple]:
        return [("move_j", self.target(step), speed), ("image", "cam1"), ("image", "cam1"), ("image", "cam1"),
                ("image", "cam2"), ("move_j", [round(v, 2) for v in SOURCE_DEG], speed)]

    def only_run(self) -> Path:
        runs = list(Path(self.tmp.name).iterdir())
        self.assertEqual(len(runs), 1)
        return runs[0]

    def test_empty_steps(self) -> None:
        for step in ("empty-far", "empty-near"):
            cell = StubCell()
            self.assertEqual(self.run_main([step, "--live"], cell, Answers(cell, "yes")), 0, self.text())
            self.assertEqual(cell.motion(), self.expected(step))
            self.assertFalse([c for c in cell.calls if c[0] == "gripper_move"])

    def test_speed_at_the_cap(self) -> None:
        cell = StubCell()
        self.assertEqual(self.run_main(["empty-far", "--live", "--speed", "0.15"], cell, Answers(cell, "yes")), 0)
        self.assertEqual(cell.motion(), self.expected("empty-far", 0.15))

    def test_confirmation_names_step_speed_and_estop(self) -> None:
        cell = StubCell()
        ans = Answers(cell, "yes")
        self.run_main(["empty-near", "--live"], cell, ans)
        prompt, sent = ans.prompts[0]
        for word in ("empty-near", "0.10 rad/s", "e-stop", "'yes'"):
            self.assertIn(word, prompt)
        self.assertEqual(sent, [])

    def test_captures_saved_with_meta(self) -> None:
        cell = StubCell(image_size=(1024, 768))
        self.assertEqual(self.run_main(["empty-near", "--live"], cell, Answers(cell, "yes")), 0)
        run = self.only_run()
        self.assertTrue(run.name.endswith("_empty-near"))
        names = {p.name for p in run.iterdir()}
        for i in range(3):
            self.assertIn(f"cam1_{i}.jpg", names)
            self.assertIn(f"cam1_{i}_upright_overlay.jpg", names)
        self.assertIn("cam2.jpg", names)
        meta = json.loads((run / "meta.json").read_text())
        for key in ("step", "speed_rad_s", "target_deg", "state_before", "state_at_target", "tcp_fk_at_target_m",
                    "move_out", "move_back", "captures", "expected_640", "finished", "path_out", "path_back"):
            self.assertIn(key, meta)
        self.assertEqual(meta["step"], "empty-near")
        shots = meta["captures"]["cam1"]
        self.assertEqual([s["size"] for s in shots], [[1024, 768]] * 3)
        self.assertTrue(all("latency_s" in s for s in shots))
        v1024 = meta["captures"]["views"]["1024x768"]
        self.assertAlmostEqual(v1024["long_side_px"] / meta["expected_640"]["long_side_px"], 1.6, delta=0.02)
        self.assertIn("expected block face at 1024x768", self.text())

    def test_held_step_order_and_no_motion_before_clear(self) -> None:
        cell = StubCell()
        ans = Answers(cell, "yes", "", "clear")
        self.assertEqual(self.run_main(["held", "--live"], cell, ans), 0, self.text())
        g = cpt.gripper_plan(cpt.gripper_calib())
        self.assertEqual(cell.motion(), [("gripper_move", g["preopen_command_m"], cpt.OPEN_FORCE_N),
                                         ("gripper_move", g["close_command_m"], cpt.GRIP_FORCE_N),
                                         *self.expected("held")])
        self.assertAlmostEqual(g["preopen_command_m"], 0.097, places=3)     # 74 mm, above the 67 mm calibrated
        self.assertEqual(g["close_force_n"], 50.0)
        # the 'clear' prompt came after the close and before any arm motion
        clear_prompt, sent = ans.prompts[2]
        self.assertIn("'clear'", clear_prompt)
        self.assertEqual([c[0] for c in sent], ["gripper_move", "gripper_move"])
        # the gripper's state was read after the close, before the 'clear' prompt
        i_close = max(i for i, c in enumerate(cell.calls) if c[0] == "gripper_move")
        i_move = next(i for i, c in enumerate(cell.calls) if c[0] == "move_j")
        self.assertIn(("gripper_state",), cell.calls[i_close:i_move])
        self.assertIn("STILL IN THE GRIPPER", self.text())

    def test_held_not_clear_does_not_move(self) -> None:
        cell = StubCell()
        self.assertEqual(self.run_main(["held", "--live"], cell, Answers(cell, "yes", "", "no")), 2)
        self.assertEqual([c[0] for c in cell.motion()], ["gripper_move", "gripper_move"])
        self.assertIn("release --live", self.text())

    def test_held_handover_stopped_before_close(self) -> None:
        cell = StubCell()
        self.assertEqual(self.run_main(["held", "--live"], cell, Answers(cell, "yes", "q")), 2)
        self.assertEqual([c[0] for c in cell.motion()], ["gripper_move"])

    def test_held_miss_opens_and_aborts(self) -> None:
        cell = StubCell(block=False)
        self.assertEqual(self.run_main(["held-far", "--live"], cell, Answers(cell, "yes", "", "clear")), 2)
        m = cell.motion()
        self.assertEqual([c[0] for c in m], ["gripper_move"] * 3)
        self.assertEqual(m[2][1], m[0][1])     # opened again to the pre-open width
        self.assertIn("no block", self.text())

    def test_keep_block(self) -> None:
        cell = StubCell(width=0.0834)
        self.assertEqual(self.run_main(["held-far", "--live", "--keep-block"], cell, Answers(cell, "yes", "clear")), 0)
        self.assertEqual(cell.motion(), self.expected("held-far"))
        for empty in (0.0159, 0.097):   # fully closed / pre-opened: nothing held
            cell = StubCell(width=empty)
            self.assertEqual(self.run_main(["held-far", "--live", "--keep-block"], cell, Answers(cell, "yes", "clear")),
                             2)
            self.assertEqual(cell.motion(), [])
        self.assertEqual(cpt.main(["empty-near", "--live", "--keep-block"], connect=_never_connect, say=self.say), 2)

    def test_first_move_j_raises(self) -> None:
        cell = StubCell()
        cell.fail_move_j[1] = RuntimeError("stopped: protective stop")
        self.assertEqual(self.run_main(["empty-near", "--live"], cell, Answers(cell, "yes")), 1)
        self.assertEqual(cell.motion(), [self.expected("empty-near")[0]])
        self.assertIn("nothing further sent", self.text())

    def test_return_move_j_raises(self) -> None:
        cell = StubCell()
        cell.fail_move_j[2] = RuntimeError("stopped")
        self.assertEqual(self.run_main(["held", "--live"], cell, Answers(cell, "yes", "", "clear")), 1)
        self.assertEqual([c[0] for c in cell.motion()], ["gripper_move", "gripper_move", "move_j", "image", "image",
                                                         "image", "image", "move_j"])

    def test_not_ready_after_the_move(self) -> None:
        cell = StubCell()
        cell.mode_after_move[1] = "protective_stop"
        self.assertEqual(self.run_main(["empty-far", "--live"], cell, Answers(cell, "yes")), 1)
        self.assertEqual(cell.motion(), [self.expected("empty-far")[0]])

    def test_short_of_the_target(self) -> None:
        cell = StubCell()
        real = cell.move_j

        def short(joints, speed=0.0, acceleration=0.0):
            out = real(joints, speed, acceleration)
            cell.q = cell.q + np.radians([0, 0, 2.0, 0, 0, 0])
            return out

        cell.move_j = short
        self.assertEqual(self.run_main(["empty-near", "--live"], cell, Answers(cell, "yes")), 1)
        self.assertEqual([c[0] for c in cell.motion()], ["move_j"])

    def test_ctrl_c_during_move_j_stops(self) -> None:
        cell = StubCell()
        cell.fail_move_j[1] = KeyboardInterrupt()
        self.assertEqual(self.run_main(["empty-near", "--live"], cell, Answers(cell, "yes")), 130)
        self.assertEqual(cell.motion(), [self.expected("empty-near")[0], ("stop",)])

    def test_ctrl_c_at_a_prompt_sends_nothing(self) -> None:
        cell = StubCell()

        def interrupt(_prompt):
            raise KeyboardInterrupt

        self.assertEqual(self.run_main(["empty-near", "--live"], cell, interrupt), 130)
        self.assertEqual(cell.motion(), [])

    def test_release(self) -> None:
        cell = StubCell(width=0.0834)
        self.assertEqual(self.run_main(["release", "--live"], cell, Answers(cell, "yes")), 0)
        g = cpt.gripper_plan(cpt.gripper_calib())
        self.assertEqual(cell.motion(), [("gripper_move", g["preopen_command_m"], cpt.OPEN_FORCE_N)])
        cell = StubCell(width=0.0834)
        self.assertEqual(self.run_main(["release", "--live"], cell, Answers(cell, "no")), 2)
        self.assertEqual(cell.motion(), [])
        cell = StubCell(q_deg=HOME_DEG, width=0.0834)     # never opens anywhere but source_above
        self.assertEqual(self.run_main(["release", "--live"], cell, Answers(cell, "yes")), 2)
        self.assertEqual(cell.motion(), [])

    def test_check_is_read_only(self) -> None:
        cell = StubCell()
        self.assertEqual(self.run_main(["check", "--live"], cell, Answers(cell)), 0, self.text())
        self.assertEqual(cell.motion(), [])
        self.assertIn("ready for every step", self.text())


class PromptRaceTest(Base):
    """Review finding (high): the state must be re-read right before every move_j and every gripper move, not only
    before the prompt: whatever changes while a prompt waits (or between the check and the send) -> nothing sent."""

    def setUp(self) -> None:
        super().setUp()
        self.coarse()

    def run_changed(self, argv, answers, during, cell=None):
        cell = cell or StubCell()
        rc = self.run_main(argv, cell, Answers(cell, *answers, during=during))
        return rc, cell

    def test_empty_steps_yes_prompt(self) -> None:
        for step in ("empty-near", "empty-far"):
            for what, (change, says) in CHANGES.items():
                with self.subTest(step=step, change=what):
                    self.out.clear()
                    rc, cell = self.run_changed([step, "--live"], ["yes"], {1: change})
                    self.assertEqual(rc, 2, self.text())
                    self.assertEqual(cell.motion(), [], f"{what}: something was sent")
                    self.assertIn("just before the move_j", self.text())
                    self.assertIn(says, self.text())

    def test_held_yes_prompt_no_gripper_move(self) -> None:
        for what, (change, says) in CHANGES.items():
            with self.subTest(change=what):
                self.out.clear()
                rc, cell = self.run_changed(["held", "--live"], ["yes", "", "clear"], {1: change})
                self.assertEqual(rc, 2, self.text())
                self.assertEqual(cell.motion(), [], f"{what}: the gripper moved")
                self.assertIn("just before opening the gripper", self.text())

    def test_held_enter_prompt_no_close(self) -> None:
        g = cpt.gripper_plan(cpt.gripper_calib())
        for what, (change, says) in CHANGES.items():
            with self.subTest(change=what):
                self.out.clear()
                rc, cell = self.run_changed(["held", "--live"], ["yes", "", "clear"], {2: change})
                self.assertEqual(rc, 2, self.text())
                self.assertEqual(cell.motion(), [("gripper_move", g["preopen_command_m"], cpt.OPEN_FORCE_N)])
                self.assertIn("still OPEN: take the block back", self.text())

    def test_held_clear_prompt_no_move(self) -> None:
        for what, (change, says) in CHANGES.items():
            if what == "nudged 0.3 deg":
                continue        # within source_above's 1 deg: the path is re-checked from there and may run (below)
            with self.subTest(change=what):
                self.out.clear()
                rc, cell = self.run_changed(["held", "--live"], ["yes", "", "clear"], {3: change})
                self.assertEqual(rc, 2, self.text())
                self.assertEqual([c[0] for c in cell.motion()], ["gripper_move", "gripper_move"])
                # after 'clear' every precondition runs again: a big move fails "at source_above" there
                self.assertIn("not at source_above" if what == "moved low over the bin" else says, self.text())

    def test_held_clear_prompt_small_move_rechecked_from_there(self) -> None:
        rc, cell = self.run_changed(["held", "--live"], ["yes", "", "clear"], {3: nudged(1, 0.3)})
        self.assertEqual(rc, 0, self.text())
        meta = json.loads((next(Path(self.tmp.name).iterdir()) / "meta.json").read_text())
        self.assertAlmostEqual(meta["path_out"]["from_deg"][1], SOURCE_DEG[1] + 0.3, places=2)

    def test_changed_between_the_check_and_the_send(self) -> None:
        # state() #1: preconditions; #2: the gate right before the first move_j
        for what, (change, says) in CHANGES.items():
            if what == "jog_status fails":
                continue
            with self.subTest(change=what):
                self.out.clear()
                cell = StubCell()
                cell.on_state[2] = change
                self.assertEqual(self.run_main(["empty-far", "--live"], cell, Answers(cell, "yes")), 2, self.text())
                self.assertEqual(cell.motion(), [])
                self.assertIn(says, self.text())

    def test_gripper_changed_before_the_move(self) -> None:
        cell = StubCell()
        cell.on_state[2] = set_attr("width", 0.0300)    # 14 mm from the reading the path was checked with
        self.assertEqual(self.run_main(["empty-near", "--live"], cell, Answers(cell, "yes")), 2)
        self.assertEqual(cell.motion(), [])
        self.assertIn("when the path was checked", self.text())

    def test_return_move_gated(self) -> None:
        # state() calls on an empty step: 1 preconditions, 2 gate before move_j, 3 arrival, 4 at the target (meta),
        # 5 before the return check, 6 the gate right before the return move_j
        for what, (change, says) in CHANGES.items():
            with self.subTest(change=what):
                self.out.clear()
                cell = StubCell()
                cell.on_state[6] = change
                self.assertEqual(self.run_main(["empty-near", "--live"], cell, Answers(cell, "yes")), 1, self.text())
                self.assertEqual([c[0] for c in cell.motion()], ["move_j", "image", "image", "image", "image"])
                self.assertIn("just before the move_j to source_above", self.text())
                self.assertIn(says, self.text())

    def test_return_after_a_stop_during_the_captures(self) -> None:
        for what in ("protective stop", "jogging on", "moving", "jog_status fails"):
            change, says = CHANGES[what]
            with self.subTest(change=what):
                self.out.clear()
                cell = StubCell()
                cell.on_image[4] = change               # the last capture (cam2)
                self.assertEqual(self.run_main(["empty-near", "--live"], cell, Answers(cell, "yes")), 1, self.text())
                self.assertEqual([c[0] for c in cell.motion()], ["move_j", "image", "image", "image", "image"])
                self.assertIn(says, self.text())

    def test_release_prompt(self) -> None:
        for what, (change, says) in {**CHANGES, "moved home": (moved_to(HOME_DEG), "moved")}.items():
            with self.subTest(change=what):
                self.out.clear()
                rc, cell = self.run_changed(["release", "--live"], ["yes"], {1: change}, StubCell(width=0.0834))
                self.assertEqual(rc, 2, self.text())
                self.assertEqual(cell.motion(), [], f"{what}: the gripper opened away from source_above")
                self.assertIn("just before setting the gripper", self.text())


class SelfClearanceTest(Base):
    """Review finding (medium): no self-collision check; fully open at the 0.40 m pose the upper finger is ~2 cm from
    the forearm."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.geo = cpt.load_geometry()

    def test_fully_open_at_the_far_pose_fails(self) -> None:
        q = self.geo.target(cpt.STEPS["empty-far"])
        d, part, link, exact = cpt.self_distance(self.geo, q, self.geo.self_tool(0.0))
        self.assertTrue(exact)
        self.assertAlmostEqual(d, 0.0197, delta=0.001)
        self.assertEqual((part, link), ("left_outer_finger", "forearm_link"))
        sc = cpt.check_self(self.geo, self.geo.q_source, q, 0.1384)
        self.assertIsNotNone(sc.problem)
        self.assertIn("forearm_link", sc.problem)

    def test_allowed_openings_pass_every_step(self) -> None:
        for name, step in cpt.STEPS.items():
            q = self.geo.target(step)
            for r in (0.0159, 0.0834, cpt.MAX_MOVING_READING_M):
                sc = cpt.check_self(self.geo, self.geo.q_source, q, r)
                self.assertIsNone(sc.problem, f"{name} {r}: {sc.problem}")
                self.assertGreaterEqual(sc.bound_m, cpt.SELF_CLEARANCE_M + self.geo.tool_sample_err_m)
        far = cpt.check_self(self.geo, self.geo.q_source, self.geo.target(cpt.STEPS["empty-far"]),
                             cpt.MAX_MOVING_READING_M)
        self.assertAlmostEqual(far.min_m, 0.0354, delta=0.001)
        self.assertGreater(far.at, 0.99)        # nearest at the presenting pose

    def test_exact_distance_matches_dense_sampling(self) -> None:
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            self.skipTest("scipy not installed")
        q = self.geo.target(cpt.STEPS["empty-far"])
        F = fk.link_frames(q)
        tool = self.geo.self_tool(0.0)
        mesh = self.geo.self_meshes["forearm_link"][1]
        d, _ = cpt.mesh_distance(mesh, F["forearm"], tool, F["tool0"], 0.08)
        kt = cKDTree(cpt._apply(F["tool0"], tool.pts))
        tri = mesh.tri @ F["forearm"][:3, :3].T + F["forearm"][:3, 3]
        c = tri.mean(axis=1)
        r = np.linalg.norm(tri - c[:, None, :], axis=2).max(axis=1)
        near = tri[kt.query(c)[0] - r < 0.04]           # every triangle that could be within 40 mm
        best = float(kt.query(cpt.surface_points(near, 0.003))[0].min())
        self.assertLessEqual(d, best + 1e-9)            # exact <= any sampled distance
        self.assertLess(best - d, 0.0018)               # and 3 mm samples (<= 1.7 mm from any point) near it

    def test_point_triangle_distance(self) -> None:
        rng = np.random.default_rng(1)
        tri = rng.normal(size=(150, 3, 3)) * 0.05
        p = rng.normal(size=(150, 3)) * 0.08
        d = cpt.point_triangle_distance(p, tri[:, 0], tri[:, 1], tri[:, 2])
        uv = rng.random((20000, 2))
        uv = np.where(uv.sum(axis=1, keepdims=True) > 1, 1 - uv, uv)
        for i in range(len(p)):
            a, b, c = tri[i]
            dd = np.linalg.norm(a + uv[:, :1] * (b - a) + uv[:, 1:] * (c - a) - p[i], axis=1).min()
            self.assertLessEqual(d[i], dd + 1e-12)
            self.assertLess(dd - d[i], 0.002)

    def test_bound_holds_between_samples(self) -> None:
        q0, q1 = self.geo.q_source, self.geo.target(cpt.STEPS["empty-far"])
        sc = cpt.check_self(self.geo, q0, q1, cpt.MAX_MOVING_READING_M)
        tool = self.geo.self_tool(sc.finger_joint)
        for s in np.linspace(0.0, 1.0, 23):
            d = cpt.self_distance(self.geo, q0 + s * (q1 - q0), tool)[0]
            self.assertGreaterEqual(d + 1e-9, sc.bound_m, f"s {s:.2f}: {d} < bound {sc.bound_m}")

    def test_self_clearance_is_enforced_live(self) -> None:
        self.coarse()
        real = cpt.SELF_CLEARANCE_M
        cpt.SELF_CLEARANCE_M = 0.045        # closed (the stub's), the far pose's finger is 44.7 mm from the forearm
        self.addCleanup(setattr, cpt, "SELF_CLEARANCE_M", real)
        cell = StubCell()
        self.assertEqual(self.run_main(["empty-far", "--live"], cell, Answers(cell, "yes")), 2)
        self.assertEqual(cell.motion(), [])
        self.assertIn("self-clearance", self.text())

    def test_wide_open_gripper_refused_and_release_sets_74(self) -> None:
        self.coarse()
        for step in ("empty-far", "empty-near"):
            cell = StubCell(width=0.1384)
            self.assertEqual(self.run_main([step, "--live"], cell, Answers(cell, "yes")), 2)
            self.assertEqual(cell.motion(), [])
            self.assertIn("release --live", self.text())
        cell = StubCell(width=0.1384)
        ans = Answers(cell, "yes")
        self.assertEqual(self.run_main(["release", "--live"], cell, ans), 0, self.text())
        self.assertIn("CLOSES it to 74 mm", ans.prompts[0][0])
        g = cpt.gripper_plan(cpt.gripper_calib())
        self.assertEqual(cell.motion(), [("gripper_move", g["preopen_command_m"], cpt.OPEN_FORCE_N)])
        self.assertLessEqual(cell.width, cpt.MAX_MOVING_READING_M)
        cell.calls.clear()
        self.assertEqual(self.run_main(["empty-far", "--live"], cell, Answers(cell, "yes")), 0, self.text())
        self.assertEqual([c[0] for c in cell.motion()], ["move_j", "image", "image", "image", "image", "move_j"])

    def test_plan_prints_self_clearance(self) -> None:
        self.assertEqual(cpt.main(["plan"], connect=_never_connect, say=self.say), 0)
        t = self.text()
        self.assertIn("self (gripper reading 100.0 mm", t)
        self.assertIn("nearest left_outer_finger - forearm_link 35.4 mm", t)
        self.assertIn("FULLY OPEN at the target: left_outer_finger - forearm_link 19.7 mm", t)

    def test_joint_travel_limit(self) -> None:
        q = self.geo.q_source.copy()
        q[5] += math.radians(175)
        pc = cpt.check_path(self.geo, self.geo.q_source, q, step_deg=5.0)
        self.assertTrue(any("would turn 175 deg" in p for p in pc.problems), pc.problems)

    def test_capture_folder_checked_before_moving(self) -> None:
        self.coarse()
        blocker = Path(self.tmp.name) / "not_a_dir"
        blocker.write_text("x")
        cell = StubCell()
        rc = cpt.main(["empty-near", "--live", "--out", str(blocker / "sub")], connect=lambda: cell,
                      ask=Answers(cell, "yes"), say=self.say, sleep=lambda _s: None)
        self.assertEqual(rc, 2, self.text())
        self.assertEqual(cell.motion(), [])
        self.assertIn("can't write the captures", self.text())


class GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.geo = cpt.load_geometry()
        cls.cal = json.loads(cpt.CAM1_JSON.read_text())

    def test_recorded_fingertips_project_within_a_few_px(self) -> None:
        a, b = self.cal["fit"]["finger_blob_model_m"]["a"], self.cal["fit"]["finger_blob_model_m"]["b"]
        worst = {True: 0.0, False: 0.0}
        for ep, k, in_fit, q, blobs in FRAMES:
            T = fk.link_frames(q)["tool0"]
            p, x, z = T[:3, 3], T[:3, 0], T[:3, 2]
            uv, front = self.geo.cam1.project_raw([p + a * z + b * x, p + a * z - b * x])
            self.assertTrue(front.all())
            obs = np.asarray(blobs)
            err = min(np.linalg.norm(uv - obs, axis=1).max(), np.linalg.norm(uv[::-1] - obs, axis=1).max())
            worst[in_fit] = max(worst[in_fit], err)
            self.assertLess(err, 3.0, f"{ep} frame {k}: {err:.2f} px")
        self.assertLess(worst[False], 2.0)   # the hold-out episode (not in the fit)

    def test_projection_matches_opencv(self) -> None:
        import cv2

        c = self.geo.cam1
        P = np.array([[0.30, 0.35, 0.41], [0.2, 0.6, 0.0], [0.4, 0.5, 0.3], [0.1, 0.45, 0.2]])
        for size in ((640, 480), (1024, 768), (2048, 1536)):
            ref, _ = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), np.asarray(self.cal["rvec"]).reshape(3, 1),
                                               np.asarray(self.cal["tvec"]).reshape(3, 1), c.K(size), c.D)
            uv, _ = c.project_raw(P, size)
            np.testing.assert_allclose(uv, ref.reshape(-1, 2), atol=1e-6)
        up, _ = c.project_upright(P[:1], (640, 480))
        raw, _ = c.project_raw(P[:1], (640, 480))
        np.testing.assert_allclose(up[0], [639 - raw[0, 0], 479 - raw[0, 1]])

    def test_cam1_json(self) -> None:
        c = self.geo.cam1
        np.testing.assert_allclose(c.centre, [0.2953, 0.1022, 0.4126], atol=5e-4)
        np.testing.assert_allclose(c.axis, [0.016, 0.905, -0.425], atol=2e-3)
        K = c.K((1024, 768))
        self.assertAlmostEqual(K[0, 0], 1.6 * c.K640[0, 0])
        self.assertAlmostEqual(K[0, 2], (c.K640[0, 2] + 0.5) * 1.6 - 0.5)
        for word in ("fitted", "not hand-measured", "rotated 180", "1024x768", "VALID ONLY", "study"):
            self.assertIn(word, self.cal["_about"].replace("NOT hand-measured", "not hand-measured"))

    def test_targets_face_cam1(self) -> None:
        for step in cpt.STEPS.values():
            q = self.geo.target(step)
            v = cpt.expected_view(self.geo, q)
            self.assertAlmostEqual(v["face_distance_m"], step.distance_m, delta=0.002, msg=step.name)
            self.assertLess(v["face_tilt_deg"], 0.5)
            self.assertTrue(v["in_frame"])
            jaw = fk.link_frames(q)["tool0"][:3, 0]
            self.assertGreater(abs(jaw[2]), 0.99, "jaw axis vertical")
            ok, why = fk.check_batch(q[None], dt=fk.MAX_DT_S)
            self.assertTrue(ok, why)

    def test_densify_is_the_joint_space_line(self) -> None:
        q0, q1 = self.geo.q_source, self.geo.target(cpt.STEPS["empty-near"])
        Q = cpt.densify(q0, q1)
        np.testing.assert_allclose(Q[0], q0)
        np.testing.assert_allclose(Q[-1], q1)
        self.assertLessEqual(np.degrees(np.abs(np.diff(Q, axis=0))).max(), cpt.PATH_STEP_DEG + 1e-9)
        s = (Q - q0) @ (q1 - q0) / ((q1 - q0) @ (q1 - q0))
        np.testing.assert_allclose(Q, q0 + np.outer(s, q1 - q0), atol=1e-12)

    def test_bin_footprint(self) -> None:
        g = self.geo
        self.assertTrue(cpt.in_bin_footprint(g, np.array([[0.24, 0.59]]))[0])
        self.assertFalse(cpt.in_bin_footprint(g, np.array([[0.24, 0.30]]))[0])
        self.assertAlmostEqual(g.rim_z, 0.1003, places=3)


if __name__ == "__main__":
    unittest.main()
