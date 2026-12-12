"""Robot and camera model: FK against the controller, IK round trips, URDF = FK, gripper TCP, fisheye camera."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from sim.twin import model as M

REPO = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"

# A few (joints rad, controller tcp_pose) pairs from data/calibration/cam2_run1 (git-ignored) and the home capture,
# so the FK check runs without the local data too.
EMBEDDED = [
    ([-1.5705550352679651, -1.5626538622057815, 2.34295899072756, -2.6177097759642542, -1.569327179585592,
      0.00023293495178222656],
     [-0.17393347832556233, 0.6194970201103309, 0.078680778729771, -0.9910936752641974, -0.0031545884849120687,
      -0.001780063323392495, 0.1331172670894396]),
]


@pytest.fixture(scope="module")
def cfg() -> dict:
    return M.load_config()


@pytest.fixture(scope="module")
def robot(cfg) -> M.Ur12e:
    return M.Ur12e(cfg)


def _samples() -> list[tuple[list[float], list[float]]]:
    out = list(EMBEDDED)
    for f in sorted(glob.glob(str(REPO / "data/calibration/cam2_run1/sample_*.json"))):
        s = json.loads(Path(f).read_text())
        out.append((s["joints"], s["tcp_pose"]))
    st = json.loads((FIXTURES / "cam2_home_state.json").read_text())
    out.append((st["joints"], st["tcp_pose"]))
    return out


def test_fk_matches_controller(robot):
    """FK in the controller's base frame matches its reported tcp_pose (TCP 0.240 m) to < 1 mm / 0.1 deg."""
    samples = _samples()
    errs = np.array([M.pose_error(robot.fk(q), M.pose_to_matrix(p)) for q, p in samples])
    print(f"\n{len(samples)} samples: max {errs[:, 0].max() * 1e3:.4f} mm, {np.degrees(errs[:, 1].max()):.5f} deg")
    assert errs[:, 0].max() < 1e-3
    assert np.degrees(errs[:, 1].max()) < 0.1


def test_fk_all_calibration_samples_present_when_data_exists(robot):
    files = glob.glob(str(REPO / "data/calibration/cam2_run1/sample_*.json"))
    if not files:
        pytest.skip("data/calibration/cam2_run1 not on this machine")
    assert len(files) >= 20


def test_base_link_is_base_turned(robot):
    """ur_description's base_link is the controller's base turned 180 deg about z."""
    lp = robot.link_poses(robot.home)
    assert np.allclose(lp["base_link"][:3, :3], M.rot_z(np.pi)[:3, :3])
    assert np.allclose(lp["base"], np.eye(4))


def test_home_pose(robot):
    T = robot.fk(robot.home)
    assert robot.within_limits(robot.home)
    assert T[2, 2] < -0.99  # tool pointing down
    assert np.allclose(T[:3, 3], [0.2175, 0.4631, 0.4448], atol=0.01)  # config/poses.json home's tcp_pose (2026-12-12)


def _random_reachable(robot, rng, n):
    lo, hi = robot.lower.copy(), robot.upper.copy()
    lo[5], hi[5] = -np.pi, np.pi
    qs = []
    while len(qs) < n:
        q = rng.uniform(lo, hi)
        if abs(np.sin(q[4])) < 0.1 or abs(np.sin(q[2])) < 0.1:  # keep away from wrist / elbow singularities
            continue
        qs.append(q)
    return qs


def test_ik_round_trip(robot):
    """FK -> IK (seed perturbed) -> FK reaches the pose to < 0.1 mm, inside the limits."""
    rng = np.random.default_rng(0)
    worst_p, worst_r, fails = 0.0, 0.0, 0
    for q in _random_reachable(robot, rng, 150):
        T = robot.fk(q)
        qi = robot.ik(T, q + rng.normal(0, 0.2, 6))
        if qi is None:
            fails += 1
            continue
        dp, dr = M.pose_error(robot.fk(qi), T)
        worst_p, worst_r = max(worst_p, dp), max(worst_r, dr)
        assert robot.within_limits(qi)
    assert fails == 0
    assert worst_p < 1e-4 and worst_r < 1e-5


def test_ik_picks_seed_branch(robot):
    """With the seed at the solution, IK returns it (closest); from home it stays on home's branch."""
    rng = np.random.default_rng(1)
    for q in _random_reachable(robot, rng, 30):
        qi = robot.ik(robot.fk(q), q)
        assert qi is not None and np.max(np.abs(qi - q)) < 1e-6
    # a hover above the source bin, from home: same arm configuration (signs of elbow, wrist 2) as home
    T = robot.fk(robot.home)
    T[:3, 3] += [0.05, 0.03, -0.2]
    qi = robot.ik(T, robot.home)
    assert qi is not None
    assert np.sign(qi[2]) == np.sign(robot.home[2]) and np.sign(qi[4]) == np.sign(robot.home[4])


def test_ik_all_finds_several_branches(robot):
    T = robot.fk(robot.home)
    sols = robot.ik_all(T, robot.home)
    assert len(sols) >= 2
    for s in sols:
        assert M.pose_error(robot.fk(s), T)[0] < 1e-6 and robot.within_limits(s)


def test_ik_unreachable(robot):
    T = np.eye(4)
    T[:3, 3] = [3.0, 0, 0.5]
    assert robot.ik(T, robot.home) is None


def test_urdf_matches_fk(robot):
    """sim/assets/ur12e_2f140.urdf (make_urdf.py) gives the same frames as the model, gripper included."""
    joints, visuals = M.parse_urdf()
    rng = np.random.default_rng(2)
    for _ in range(10):
        q, g = rng.uniform(-3, 0, 6), rng.uniform()
        fr = M.urdf_link_poses(joints, robot.joint_values(q, g))
        base_inv = np.linalg.inv(fr["base"])
        lp = robot.link_poses(q, g)
        assert set(fr) == set(lp)
        for name, T in fr.items():
            assert np.allclose(base_inv @ T, lp[name], atol=1e-9), name
    for v in visuals:
        if v.kind == "mesh":
            assert v.mesh.exists(), v.mesh
    lic = Path(M.SIM_ROOT / "assets/third_party")
    assert (lic / "ur_description/LICENSE").exists() and (lic / "robotiq_2f_140/LICENSE").exists()


def test_urdf_is_current(cfg):
    """The committed URDF equals what make_urdf.py writes now (rerun it after changing cell.yaml)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_urdf", M.SIM_ROOT / "assets/make_urdf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.build_urdf(cfg) == (M.SIM_ROOT / "assets/ur12e_2f140.urdf").read_text()


def test_gripper(robot):
    """Closed (g = 1): the stock pads' ends would sit at the 0.240 m TCP (gripper.coupling_m is fitted to it), our
    pink fingertips' ends at 0.272 m, 32 mm past it; the opening follows the PR #1 convention."""
    pf = robot.cfg["gripper"]["pink_fingers"]
    tip = float(pf["fingertip_from_tool0_m"])                                # forgis/tool.py's 0.272, mirrored
    assert robot.tcp_offset[2] == pytest.approx(0.240)                       # the cell's TCP: unchanged
    assert abs(robot.pad_reach(1.0) - robot.tcp_offset[2]) < 1e-3
    assert robot.fingertip_offset == pytest.approx(tip)
    assert abs(robot.fingertip_reach(1.0) - tip) < 1e-6
    assert robot.fingertip_reach(0.0) < robot.fingertip_reach(1.0) - 0.02  # open fingers swing up (~23 mm)
    lp = robot.link_poses(robot.home, 1.0)
    assert {"left_pink_finger", "right_pink_finger", "left_finger_block", "right_finger_block", "fingertips"} <= set(lp)
    tool0_inv = np.linalg.inv(lp["tool0"])
    assert (tool0_inv @ lp["fingertips"])[2, 3] == pytest.approx(tip)
    b = pf["block"]
    for side, sign in (("left", -1), ("right", 1)):                      # the blocks out at 7..44 mm, 194..204 mm
        c = (tool0_inv @ lp[f"{side}_finger_block"])[:3, 3]
        assert c[0] * sign == pytest.approx((b["inner_m"] + b["outer_m"]) / 2, abs=1e-6)
        assert c[2] == pytest.approx(tip - pf["length_m"] - b["thickness_m"] / 2, abs=1e-6)
    for g in (0.0, 0.3, 1.0):
        assert abs(robot.gripper_from_width(robot.width_from_gripper(g)) - g) < 1e-9
    assert robot.gripper_from_width(0.1384) == 0.0 and robot.gripper_from_width(0.0148) == 1.0
    angles = [robot.finger_angle(g) for g in np.linspace(0, 1, 11)]
    assert np.all(np.diff(angles) >= 0) and angles[0] == pytest.approx(0.0) and angles[-1] < 0.7
    assert abs(robot._pad_width(robot.finger_angle(1.0)) - 0.0148) < 2e-4
    tips = robot.fingertip_points(robot.home, 1.0)
    tcp = robot.fk(robot.home)[:3, 3]
    assert np.linalg.norm(tips.mean(0) - (tcp + (tip - 0.240) * robot.fk(robot.home)[:3, 2])) < 0.003


def test_camera_pose(robot, cfg):
    c2 = json.loads((REPO / cfg["cameras"]["cam2"]["calibration"]).read_text())["hand_eye"]
    q = robot.home + 0.1
    assert np.allclose(robot.camera_pose(q), robot.fk(q) @ np.asarray(c2["tcp_T_camera"]), atol=1e-9)
    assert np.allclose(robot.link_poses(q)["cam2_optical"], robot.camera_pose(q))


def test_camera_projection_matches_opencv(cfg):
    cam = M.CameraModel.from_config(cfg, "cam2")
    rng = np.random.default_rng(3)
    P = rng.uniform([-1, -1, 0.2], [1, 1, 1.5], (500, 3))
    uv = cam.project(P)
    ref, _ = cv2.fisheye.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam.K, cam.D)
    assert np.abs(uv - ref.reshape(-1, 2)).max() < 1e-6
    rays = cam.unproject(uv)
    assert np.abs(rays - P / np.linalg.norm(P, axis=1, keepdims=True)).max() < 1e-9
    for w, h, s in ((1024, 768, 2.0), (640, 480, 3.2)):
        c = cam.scaled(w, h)
        assert c.size == (w, h)
        assert c.K[0, 0] == pytest.approx(cam.K[0, 0] / s)
        assert c.K[0, 2] == pytest.approx((cam.K[0, 2] + 0.5) / s - 0.5)
        # the same ray lands on the same (scaled) spot
        assert np.allclose((c.project(P) + 0.5) * s - 0.5, uv, atol=1e-6)
    rays = cam.scaled(64, 48).rays()
    assert rays.shape == (48, 64, 3) and np.allclose(np.linalg.norm(rays, axis=2), 1.0)


def test_ray_plane_hits_table(robot, cfg):
    cam = M.CameraModel.from_config(cfg, "cam2")
    T = robot.camera_pose(robot.home)
    p = np.array([[-0.15, 0.75, 0.0035]])
    uv = cam.project_world(T, p)
    back = cam.ray_plane(T, uv, 0.0035)
    assert np.allclose(back, p, atol=1e-9)
