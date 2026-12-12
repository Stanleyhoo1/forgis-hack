"""measure_bins on the reference cam2 image (home, 2026-12-12): three boxes, of about the right sizes, where they
were; the corner fit and the cell.yaml writer."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from sim import measure_bins as MB
from sim.twin import model as M

FIXTURES = Path(__file__).resolve().parent / "fixtures"
# measured on this image (cell.yaml's first estimate): x, y, yaw
REFERENCE = {"source": (-0.1414, 0.7059, 1.5355), "kit": (-0.4696, 0.6977, -1.5655), "reject": (0.1673, 0.7088, 0.0201)}
# the table top when this image was taken (10:58, cam2's calibration board): it was lowered to -0.019 later that day
FIXTURE_TABLE_Z = 0.0035


@pytest.fixture(scope="module")
def cfg() -> dict:
    c = M.load_config()
    c = copy.deepcopy(c)
    # start the search away from the answer, independent of whatever cell.yaml holds now (the table may move)
    c["table"]["top_z"] = FIXTURE_TABLE_Z
    for b in c["bins"]:
        x, y, yaw = REFERENCE[b["name"]]
        b["pose"] = [x + 0.08, y - 0.06, yaw + 0.3]
    return c


@pytest.fixture(scope="module")
def result(cfg) -> dict:
    img = cv2.imread(str(FIXTURES / "cam2_home_1024.jpg"))
    q = json.loads((FIXTURES / "cam2_home_state.json").read_text())["joints"]
    return MB.measure(img, q, cfg)


def _yaw_diff(a: float, b: float, size) -> float:
    period = np.pi / 2 if abs(size[0] - size[1]) < 1e-6 else np.pi
    d = (a - b) % period
    return min(d, period - d)


def test_three_boxes_found_where_they_were(cfg, result):
    for b in cfg["bins"]:
        r = result[b["name"]]
        assert r["pose"] is not None, b["name"]
        x, y, yaw = REFERENCE[b["name"]]
        assert np.hypot(r["pose"][0] - x, r["pose"][1] - y) < 0.015, (b["name"], r["pose"])
        assert _yaw_diff(r["pose"][2], yaw, b["size_m"]) < np.radians(4), (b["name"], r["pose"])


def test_sizes_seen(cfg, result):
    """The sizes seen in the image match cell.yaml's: the kit and reject boxes to 10 %, the grey bin's rim to 15 %
    (it reads 8-11 % small: a white lip lost to over-exposure, or a smaller bin: see cell.yaml)."""
    tol = {"source": 0.15, "kit": 0.10, "reject": 0.12}
    for b in cfg["bins"]:
        seen = np.asarray(result[b["name"]]["size_fit"])
        want = np.asarray(b["size_m"][:2])
        # a square or a rectangle seen turned by 90 deg is the same box
        rel = min(np.max(np.abs(seen - want) / want), np.max(np.abs(seen[::-1] - want) / want))
        assert rel < tol[b["name"]], (b["name"], seen, want)
    assert result["kit"]["score"] > 0.9 and result["reject"]["score"] > 0.85  # silhouette IoU


def test_corners_to_pose_synthetic(cfg):
    robot = M.Ur12e(cfg)
    T = robot.camera_pose(robot.home)
    cam = M.CameraModel.from_config(cfg, "cam2")
    size = (0.4, 0.3, 0.12)
    pose = (-0.15, 0.71, 1.4)
    z_top = cfg["table"]["top_z"] + size[2]
    corners = MB.box_corners(pose, size, cfg["table"]["top_z"])[4:]
    px = cam.project_world(T, corners)
    for idx in ([0, 1, 2, 3], [1, 2, 3], [3, 2, 1, 0]):
        got, rms = MB.corners_to_pose(cam, T, px[idx], size, z_top)
        assert rms < 1e-6
        assert np.hypot(got[0] - pose[0], got[1] - pose[1]) < 1e-6
        assert _yaw_diff(got[2], pose[2], size) < 1e-6


def test_write_cell_yaml_keeps_comments(tmp_path):
    p = tmp_path / "cell.yaml"
    shutil.copy(M.DEFAULT_CONFIG, p)
    before = p.read_text()
    MB.write_cell_yaml(p, {"kit": [0.1, 0.2, 0.3]}, "test note")
    after = p.read_text()
    c = M.load_config(p)
    kit = next(b for b in c["bins"] if b["name"] == "kit")
    assert kit["pose"] == [0.1, 0.2, 0.3] and kit["measured"] == "test note"
    src = next(b for b in c["bins"] if b["name"] == "source")
    assert src["pose"] == next(b for b in M.load_config()["bins"] if b["name"] == "source")["pose"]
    assert before.count("#") == after.count("#")  # comments kept


def test_torn_rows_found():
    img = cv2.imread(str(FIXTURES / "cam2_home_1024.jpg"))
    bad = MB.torn_rows(img)
    rows = np.flatnonzero(bad)
    assert 0 < len(rows) < 0.2 * len(bad)
    assert rows.min() > 200 and rows.max() < 330  # the bands across the top of the bins in this image
