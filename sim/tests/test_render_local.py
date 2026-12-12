"""CPU preview renderer: the fisheye warp is cv2.fisheye's model, rendered boxes land where the lens model puts
them, frames have the right shape, a disabled camera is grey. Skipped if no offscreen OpenGL (EGL) is available."""

from __future__ import annotations

import copy

import cv2
import numpy as np
import pytest

from sim.twin import model as M
from sim.twin import scene as S

render_local = pytest.importorskip("sim.render_local")


@pytest.fixture(scope="module")
def cfg() -> dict:
    return M.load_config()


@pytest.fixture(scope="module")
def renderer(cfg):
    try:
        r = render_local.LocalRenderer(cfg)
    except Exception as e:  # no EGL / OpenGL here
        pytest.skip(f"no offscreen renderer: {e}")
    yield r
    r.close()


@pytest.fixture(scope="module")
def scene(cfg) -> S.SceneSpec:
    return S.sample_scene(cfg, np.random.default_rng(7), n_blocks=8, seed=7)


def test_rig_rays_are_cv2_fisheye(cfg):
    """Every output pixel samples the ray cv2.fisheye.projectPoints maps back onto that pixel."""
    cam = M.CameraModel.from_config(cfg, "cam2", (640, 480))
    rig = render_local.CubeRig(cam)
    rays = cam.rays()[rig.valid]
    sel = rays[:: max(1, len(rays) // 5000)]
    px, _ = cv2.fisheye.projectPoints(sel.reshape(-1, 1, 3).astype(np.float64), np.zeros(3), np.zeros(3), cam.K,
                                      cam.D)
    u, v = np.meshgrid(np.arange(640), np.arange(480))
    want = np.stack([u[rig.valid], v[rig.valid]], 1)[:: max(1, len(rays) // 5000)]
    assert np.abs(px.reshape(-1, 2) - want).max() < 1e-3
    assert rig.valid.mean() > 0.99  # cam2's lens model covers the whole 4:3 frame


def test_face_maps_inside_atlas(cfg):
    cam = M.CameraModel.from_config(cfg, "cam2", (640, 480))
    rig = render_local.CubeRig(cam)
    w, h = rig.atlas_size
    mx, my = rig.map_x[rig.valid], rig.map_y[rig.valid]
    assert mx.min() >= 0 and my.min() >= 0 and mx.max() <= w - 1 and my.max() <= h - 1
    assert {f["name"] for f in rig.faces} >= {"front"}


@pytest.mark.parametrize("size", [(640, 480), (1024, 768)])
def test_box_silhouettes_match_projection(cfg, renderer, scene, size):
    """The rendered kit and reject boxes cover what the lens model projects (an independent fisheye projection of the
    same cuboids, sim/measure_bins.py): pyrender's camera conventions, the cube faces and the remap all agree."""
    from sim import measure_bins as MB

    q = renderer.robot.home
    lab = renderer.render_labels(scene, q, "cam2", size, gripper=0.0)
    cam = M.CameraModel.from_config(cfg, "cam2", size)
    base_T_cam = renderer.robot.camera_pose(q, "cam2")
    for b in scene.bins:
        if b["role"] == "source":
            continue  # blocks inside it
        want = MB.box_silhouette(cam, base_T_cam, b["pose"], b["size_m"], scene.table["top_z"],
                                 float(b.get("taper_m", 0.0)), n_edge=64)
        got = (lab == render_local.LABELS[b["role"]]).astype(np.uint8)
        inter, union = np.count_nonzero(want & got), np.count_nonzero(want | got)
        assert inter / union > 0.95, f"{b['name']}: IoU {inter / union:.3f}"
        cw = np.argwhere(want).mean(0)
        cg = np.argwhere(got).mean(0)
        assert np.abs(cw - cg).max() < 0.6, f"{b['name']}: centroid off by {cg - cw}"


def test_render_frame(cfg, renderer, scene):
    q = renderer.robot.home
    a = renderer.render(scene, q, "cam2", (320, 240), gripper=0.0, rng=np.random.default_rng(1))
    b = renderer.render(scene, q, "cam2", (320, 240), gripper=0.0, rng=np.random.default_rng(1))
    assert a.shape == (240, 320, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert a.std() > 10  # not blank
    lab = renderer.render_labels(scene, q, "cam2", (320, 240), gripper=0.0)
    present = set(np.unique(lab).tolist())
    for name in ("table", "source", "kit", "reject", "gripper"):
        assert render_local.LABELS[name] in present, name
    assert any(v >= render_local.BLOCK_LABEL0 for v in present)


def test_gripper_opening_changes_view(renderer, scene):
    q = renderer.robot.home
    a = renderer.render_labels(scene, q, "cam2", (320, 240), gripper=0.0)
    b = renderer.render_labels(scene, q, "cam2", (320, 240), gripper=1.0)
    g = render_local.LABELS["gripper"]
    assert np.count_nonzero((a == g) != (b == g)) > 200


def test_cam1(cfg, renderer, scene):
    img = renderer.render(scene, renderer.robot.home, "cam1", (160, 120))
    assert img.shape == (120, 160, 3) and img.std() > 5
    c = copy.deepcopy(cfg)
    c["cameras"]["cam1"]["enabled"] = False
    r2 = render_local.LocalRenderer.__new__(render_local.LocalRenderer)
    r2.cfg = c  # camera_enabled() and the grey frame need only the config
    grey = render_local.LocalRenderer.render(r2, scene, renderer.robot.home, "cam1", (160, 120))
    assert grey.shape == (120, 160, 3) and np.all(grey == render_local.GREY)


def test_torn_bands():
    img = np.zeros((480, 640, 3), np.uint8)
    out = render_local.torn_bands(img, np.random.default_rng(0))
    assert out.shape == img.shape and np.count_nonzero(out.any(axis=(1, 2))) >= 2
