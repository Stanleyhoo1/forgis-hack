"""Stage-1 trajectories: limits, speeds, smoothness, the rim clearance, the hover (height, centring, still hold)."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from sim.twin import model as M
from sim.twin import scene as S
from sim.twin import trajectory as TJ


@pytest.fixture(scope="module")
def cfg() -> dict:
    return M.load_config()


@pytest.fixture(scope="module")
def robot(cfg) -> M.Ur12e:
    return M.Ur12e(cfg)


@pytest.fixture(scope="module")
def episodes(cfg, robot) -> list[tuple[S.SceneSpec, dict]]:
    out = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        scene = S.sample_scene(cfg, rng, seed=seed)
        free = scene.free_blocks()
        for k in rng.permutation(len(free)):
            try:
                out.append((scene, TJ.approach_episode(robot, scene, free[int(k)].id, rng, cfg)))
                break
            except TJ.Infeasible:
                continue
    assert len(out) >= 5, "most random scenes must give a feasible episode"
    return out


def test_min_jerk():
    s = np.linspace(0, 1, 1001)
    y = TJ.min_jerk(s)
    assert y[0] == 0 and abs(y[-1] - 1) < 1e-12 and np.all(np.diff(y) >= 0)
    assert abs(np.max(np.diff(y)) * 1000 - TJ.MJ_PEAK) < 1e-3


def test_shapes_and_timing(cfg, episodes):
    fps = cfg["episode"]["fps"]
    for _, tr in episodes:
        n = len(tr["t"])
        assert tr["joints"].shape == (n, 6) and tr["gripper"].shape == (n,)
        assert np.allclose(tr["t"], np.arange(n) / fps)
        assert 3.0 < tr["t"][-1] < cfg["episode"].get("max_duration_s", 10.0) + 1.5


def test_limits_and_speeds(cfg, robot, episodes):
    fps = cfg["episode"]["fps"]
    vmax = cfg["episode"]["max_joint_speed_rad_s"]
    lo, hi = cfg["episode"]["typical_joint_speed_rad_s"]
    for _, tr in episodes:
        q = tr["joints"]
        assert all(robot.within_limits(x) for x in q)
        v = np.abs(np.diff(q, axis=0)) * fps
        assert v.max() <= vmax + 1e-9
        v_tcp = cfg["episode"].get("max_tcp_speed_m_s", 0.25)
        # it does move at a typical speed: a joint at the typical speed, or the TCP near its cap (the real jog speed)
        assert 0.7 * lo <= v.max() or tr["meta"]["max_tcp_speed_m_s"] >= 0.7 * v_tcp
        assert tr["meta"]["max_tcp_speed_m_s"] <= v_tcp * 1.05


def test_smooth(cfg, episodes):
    fps = cfg["episode"]["fps"]
    for _, tr in episodes:
        q = tr["joints"]
        acc = np.abs(np.diff(q, 2, axis=0)) * fps ** 2
        assert acc.max() < 1.5, f"joint acceleration {acc.max():.2f} rad/s^2"
        v = np.abs(np.diff(q, axis=0)) * fps
        assert v[0].max() < 1e-9  # starts still
        jerk_free = np.abs(np.diff(v, axis=0)).max() * fps
        assert jerk_free < 1.5


def test_still_start_and_hover_hold(cfg, episodes):
    fps = cfg["episode"]["fps"]
    hold = cfg["episode"]["hover_hold_s"]
    hold = min(hold) if isinstance(hold, (list, tuple)) else hold
    for _, tr in episodes:
        q = tr["joints"]
        k = int(round(hold * fps))
        assert np.all(np.abs(q[-k:] - q[-1]) < 1e-12), "holds still at the hover"
        assert np.all(np.abs(q[: int(0.2 * fps) - 1] - q[0]) < 1e-12), "still at the start"
        assert np.all(tr["gripper"] == cfg["episode"]["gripper"])  # open


def test_hover(cfg, robot, episodes):
    h_lo, h_hi = cfg["episode"]["hover_height_m"]
    for scene, tr in episodes:
        m = tr["meta"]
        blk = scene.block(tr["target_id"])
        T = robot.fk(tr["joints"][-1])
        assert h_lo - 1e-6 <= T[2, 3] - blk.top_z <= h_hi + 1e-6  # TCP above the block's top
        assert -T[2, 2] > np.cos(np.radians(0.5))  # tool straight down
        cam = robot.camera_pose(tr["joints"][-1], "cam2")
        assert 0.2 < cam[2, 3] - blk.top_z < 0.33  # cam2's calibrated range (20-39 cm)
        assert cam[2, 2] < -0.95  # cam2 looks down
        # the block's top centre near the image centre, inside the lens's validated radius
        assert m["target_px_from_centre"] < 0.15 * m["valid_radius_px"]
        assert m["aim_px_from_centre"] < 0.5
        dp, _ = M.pose_error(T, M.pose_to_matrix(m["hover_tcp_pose"]))
        assert dp < 1e-9
        # the hover's xy is over the block (camera centred, TCP within a few cm)
        assert np.hypot(*(T[:2, 3] - np.asarray(blk.centre[:2]))) < 0.05


def test_rim_clearance_and_collisions(cfg, robot, episodes):
    clear = cfg["episode"]["rim_clearance_m"]
    pf = cfg["gripper"]["pink_fingers"]["fingertip_from_tool0_m"]           # forgis/tool.py's, mirrored
    assert robot.fingertip_offset == pytest.approx(pf) and robot.tcp_offset[2] == pytest.approx(0.240)
    for scene, tr in episodes:
        src = scene.bin("source")
        rim = scene.table["top_z"] + src["size_m"][2]
        descent = next((s["t0"] for s in tr["meta"]["segments"] if s["kind"].startswith("descent")), None)
        t_end = descent if descent is not None else tr["t"][-1]
        # the pink fingertips (0.272 from the flange, 32 mm past the TCP), not the TCP, clear the rim
        tips = np.array([robot.link_poses(q, 0.0)["fingertips"][2, 3] for q in tr["joints"]])
        assert np.all(tips[tr["t"] <= t_end + 1e-9] >= rim + clear - 1e-6)
        obstacles = TJ.Obstacles(cfg, scene)
        for q in tr["joints"][::3]:
            assert not TJ.gripper_clear(robot, q, obstacles, 0.0, 0.005)


def test_ik_continuity(robot, episodes):
    for _, tr in episodes:
        q = tr["joints"]
        assert np.abs(np.diff(q, axis=0)).max() < 0.05  # no branch flips between frames


def test_prompt(cfg):
    assert TJ.stage1_prompt(cfg, "blue") == "approach and inspect the blue terminal block"
    c = copy.deepcopy(cfg)
    c["episode"]["prompt"]["colour_conditioned"] = False
    assert TJ.stage1_prompt(c, "blue") == "approach and inspect the terminal block"


def test_obstacles_catch_collisions(cfg, robot):
    """The gripper pushed through the bin floor, onto its wall or into the kit box is flagged (checks not vacuous);
    high above the bin it is clear."""
    scene = S.sample_scene(cfg, np.random.default_rng(3), n_blocks=0, seed=3)
    obstacles = TJ.Obstacles(cfg, scene)
    src, kit = scene.bin("source"), scene.bin("kit")
    z0 = scene.table["top_z"]

    def at(x: float, y: float, z: float, yaw: float = 0.0) -> dict:
        T = np.eye(4)
        T[:3, :3] = TJ.tool_down(yaw)
        T[:3, 3] = [x, y, z]
        q = robot.ik(T, robot.home)
        assert q is not None
        return TJ.gripper_clear(robot, q, obstacles)

    Tb = S.bin_frame(src, z0)
    wall = Tb @ np.array([0.0, src["size_m"][1] / 2, 0.0, 1.0])  # the middle of a long wall, at the table
    assert "source" in at(src["pose"][0], src["pose"][1], z0 - 0.03)  # through the floor
    # fingers along the wall, 3 cm below its rim (open fingers straddling a wall would pass it: not a collision)
    assert "source" in at(wall[0], wall[1], z0 + src["size_m"][2] - 0.03, yaw=src["pose"][2])
    assert "kit" in at(kit["pose"][0], kit["pose"][1], z0 + 0.03, yaw=kit["pose"][2])  # into the kit box
    assert not at(src["pose"][0], src["pose"][1], z0 + src["size_m"][2] + 0.05)  # well above the empty bin


def test_with_pauses_stays_on_the_path(robot):
    """Stop-and-go keeps every frame on the move's own path (the one checked for clearance), ends where it ended,
    never goes faster than the move, and is still during the pauses."""
    q0 = robot.home.copy()
    q1 = q0 + np.radians([10, 5, -8, 6, 3, 30])
    move = TJ.joint_move(q0, q1, 0.25)
    pauses = {"count": [3, 3], "duration_s": [1.0, 1.0], "min_leg_s": 0.3}
    T2, f2 = TJ.with_pauses(move, np.random.default_rng(0), pauses)
    assert T2 >= move[0] + 3.0 - 1e-9
    t = np.arange(0, T2, 1 / 150)
    Q = f2(t)
    s = (Q - q0) @ (q1 - q0) / np.dot(q1 - q0, q1 - q0)            # joint moves are straight lines in joint space
    assert np.abs(Q - (q0 + np.outer(s, q1 - q0))).max() < 1e-9      # on the path
    assert np.all(np.diff(s) >= -1e-9) and np.allclose(f2([T2])[0], q1, atol=1e-6)
    v = np.abs(np.diff(Q, axis=0)).max(1) * 150
    v_ref = np.abs(np.diff(move[1](np.arange(0, move[0], 1 / 150)), axis=0)).max(1) * 150
    assert v.max() <= v_ref.max() * 1.02
    assert (v < 1e-9).sum() >= 3 * 150 * 0.95                       # ~3 s still in all
    assert TJ.with_pauses(move, np.random.default_rng(0), {}) is move
