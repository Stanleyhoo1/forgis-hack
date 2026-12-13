"""decide(): blue's 'unsure side' line is 0.65 (blue 1, all metal missing, read 0.51-0.60 and was kitted at 0.60);
other colours keep 0.60. Today's good open blues read 0.74-1.00."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402


def _res(color, face, conf, intact=True, metal=0.002):
    return {"color": color, "face": face, "face_conf": conf, "intact": intact, "metal": metal}


@pytest.mark.parametrize("conf", [0.55, 0.60, 0.64])
def test_blue_1_readings_are_unsure(conf):
    assert pb.decide(_res("blue", "open", conf), "blue") == "UNKNOWN"


@pytest.mark.parametrize("conf", [0.74, 0.78, 0.81, 1.0])
def test_good_open_blues_still_kit(conf):
    assert pb.decide(_res("blue", "open", conf), "blue") == "KIT"


@pytest.mark.parametrize("color", ["black", "beige"])
def test_other_colours_keep_0_60(color):
    assert pb.decide(_res(color, "open", 0.62), color) == "KIT"
    assert pb.decide(_res(color, "open", 0.58), color) == "UNKNOWN"


def test_a_good_blue_with_metal_keeps_the_0_60_line():
    """antigravity's labelled good blue: face 0.645, metal 0.054 -> KIT (the 0.65 line is only for metal < 0.010)."""
    assert pb.decide(_res("blue", "open", 0.645, metal=0.054), "blue") == "KIT"


def test_a_closed_blue_read_keeps_the_0_60_line():
    """Yubo's review: a closed face has no metal by nature; a good closed blue at 0.62 still flips."""
    assert pb.decide(_res("blue", "closed", 0.62, metal=0.0), "blue") == "FLIP"
    assert pb.decide(_res("blue", "closed", 0.58, metal=0.0), "blue") == "UNKNOWN"
