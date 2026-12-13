"""decide(): an open blue face with its metal missing (blue 1) is REJECTed at once instead of 3 side-unsure cycles.
Thresholds from today's live readings (12-13): blue 1 metal 0.001-0.003 / edges 0.190-0.213 (face 0.51-0.57 either
way); real closed blues edges 0.009-0.098; open blues with metal metal >= 0.025."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402


def _res(face, conf, metal, edges, color="blue", intact=True):
    return {"color": color, "face": face, "face_conf": conf, "metal": metal, "edges": edges, "intact": intact}


@pytest.mark.parametrize("face, conf, metal, edges", [
    ("open", 0.57, 0.003, 0.209), ("open", 0.51, 0.001, 0.206), ("closed", 0.57, 0.001, 0.190),
    ("closed", 0.51, 0.002, 0.196), ("open", 0.57, 0.002, 0.213)])
def test_blue_1_readings_reject_at_once(face, conf, metal, edges):
    assert pb.decide(_res(face, conf, metal, edges), "blue") == "REJECT"


@pytest.mark.parametrize("conf, metal, edges", [(0.85, 0.000, 0.009), (0.93, 0.000, 0.036), (0.96, 0.000, 0.044),
                                                (1.00, 0.002, 0.091), (1.00, 0.003, 0.098)])
def test_real_closed_blues_still_flip(conf, metal, edges):
    assert pb.decide(_res("closed", conf, metal, edges), "blue") == "FLIP"


@pytest.mark.parametrize("metal, edges", [(0.025, 0.245), (0.035, 0.135), (0.062, 0.239)])
def test_open_blues_with_metal_still_kit(metal, edges):
    assert pb.decide(_res("open", 1.0, metal, edges), "blue") == "KIT"


def test_not_for_black_or_beige():
    assert pb.decide(_res("open", 0.55, 0.002, 0.20, color="black"), "black") == "UNKNOWN"
    assert pb.decide(_res("closed", 0.9, 0.002, 0.20, color="beige"), "beige") == "FLIP"


def test_without_the_edges_reading_nothing_changes():
    r = _res("open", 0.55, 0.002, 0.20)
    del r["edges"]
    assert pb.decide(r, "blue") == "UNKNOWN"
