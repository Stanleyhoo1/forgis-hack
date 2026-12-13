"""--black-metal-gate on the shared real test set (tests/data/blocks_real): black 1 (missing clamp screw) fires, the
good black open shots don't; off by default. Uses the bench's own copy of main's forgis/defect.py."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402

DATA = ROOT / "tests" / "data" / "blocks_real"


def _z(path):
    d = pb._main_defect()
    img = d.read_crop(path) if hasattr(d, "read_crop") else cv2.imread(str(path))
    b = d.find_block(img)
    assert b is not None, path.name
    return pb.black_metal_excess(d, img, b)


def test_off_by_default():
    assert pb.BLACK_GATE["on"] is False


@pytest.mark.parametrize("path", sorted(DATA.glob("*black_defect_1_open*.jpg")), ids=lambda p: p.name)
def test_black_1_fires(path):
    assert _z(path) >= pb.BLACK_GATE["T"]


@pytest.mark.parametrize("path", sorted(DATA.glob("*black_good_*_open*.jpg")), ids=lambda p: p.name)
def test_good_blacks_pass(path):
    assert _z(path) < pb.BLACK_GATE["T"]
