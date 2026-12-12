"""The rendered 2F-140 against a real cam2 image (fixtures/cam2_home_1024.jpg, home, gripper ~0.9 closed): the
robot model + cam2.json must put the fingers where the camera saw them. Independent of the table and bin poses (which
change when the table moves), so it keeps passing after a re-measure."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest

from sim.twin import model as M

render_local = pytest.importorskip("sim.render_local")
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_fingers_line_up_with_real_image():
    from sim import validate_cam2 as V

    cfg = M.load_config()
    img = cv2.imread(str(FIXTURES / "cam2_home_1024.jpg"))
    q = json.loads((FIXTURES / "cam2_home_state.json").read_text())["joints"]
    try:
        res = V.validate(img, q, cfg, gripper=0.9)
    except Exception as e:  # no EGL / OpenGL
        if "EGL" in str(e) or "OpenGL" in str(e):
            pytest.skip(f"no offscreen renderer: {e}")
        raise
    eo = res["gripper_edges"]
    # 1024 px wide: the inner links' centre edges within ~4 px, the outer arms' top edges within ~8 px (the 2F-140
    # model's outer links sit a few px off: sim/validation/cam2_home_metrics.json)
    assert abs(eo["inner links, centre edges"]["median_px"]) <= 5.0
    assert abs(eo["outer arms, top edges (left)"]["median_px"]) <= 9.0
    assert res["gripper"]["iou"] > 0.65
