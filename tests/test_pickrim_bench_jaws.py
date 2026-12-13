"""The post-release jaws check (jaws_stuck) on real cam2 photos: staged run 3 (12-13) halted on a false 'block stuck on
the left finger' after a black block's reject drop. The grey bin's shaded floor (bluish grey) crossed main's blue
saturation threshold between the cycle's empty-jaws reference and the check, and a uniform floor also 'turns with
the gripper'. Photos in tests/data/jaws_false_stuck (empty_ref, check, the 20-deg turned check)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402

DATA = ROOT / "tests" / "data" / "jaws_false_stuck"
REF = DATA / "empty_ref_124245.jpg"
CHECK = DATA / "check_after_release_124340.jpg"
TURN = DATA / "check_after_release_turn_124343.jpg"


class _Cell:
    """cam2 returns the check photo, then the turned one (jaws_stuck's two looks)."""

    def __init__(self, frames):
        self.frames = list(frames)

    def image(self, cam):
        assert cam == "cam2"
        return self.frames.pop(0)


@pytest.fixture(autouse=True)
def _no_motion(monkeypatch, tmp_path):
    monkeypatch.setattr(pb, "OUT", tmp_path)
    monkeypatch.setattr(pb, "move_l", lambda *a, **k: None)
    monkeypatch.setattr(pb.time, "sleep", lambda s: None)
    monkeypatch.setattr(pb, "check_pose", lambda: ([0.24, 0.59, 0.30], [0.0, 1.0, 0.0, 0.0]))


def _run(check: bytes, turn: bytes) -> int:
    return pb.jaws_stuck(_Cell([check, turn]), REF.read_bytes(), "t", runner=SimpleNamespace(), stop=None)


def test_the_shaded_floor_is_not_a_stuck_block():
    assert _run(CHECK.read_bytes(), TURN.read_bytes()) == 0


def test_with_mains_blue_threshold_the_false_stuck_comes_back(monkeypatch):
    """The replay reproduces the live halt: at main's S >= 55 the same photos say STUCK on the left finger."""
    monkeypatch.setattr(pb, "JAWS_BLUE_MIN_S", 55)
    assert _run(CHECK.read_bytes(), TURN.read_bytes()) == -1


def _with_block(path: Path, colour_bgr, x0=400, y0=350, w=60, h=70) -> bytes:
    """A textured block patch pasted at the same pixels (a block hooked on the left finger turns with cam2)."""
    img = cv2.imread(str(path))
    rng = np.random.default_rng(7)
    tex = rng.integers(-15, 16, size=(h, w, 1))
    img[y0:y0 + h, x0:x0 + w] = np.clip(np.array(colour_bgr)[None, None, :] + tex, 0, 255).astype(np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()  # lossless: the rest of the frame stays the live photo's pixels


@pytest.mark.parametrize("name, bgr", [("blue", (190, 70, 20)), ("black", (24, 22, 20))])
def test_a_block_hooked_on_the_left_finger_is_still_stuck(name, bgr):
    """A saturated blue block (S ~ 225) or a black one hanging in the left tip window, at the same pixels before and
    after the turn: STUCK on the left finger."""
    assert _run(_with_block(CHECK, bgr), _with_block(TURN, bgr)) == -1


def test_a_block_left_on_the_floor_does_not_turn():
    """The same block in the check but not at those pixels after the turn (it stayed on the floor): EMPTY."""
    assert _run(_with_block(CHECK, (190, 70, 20)), TURN.read_bytes()) == 0
