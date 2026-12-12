"""CPU checks of sim/isaac (no Isaac Sim, no GPU): stage authoring with usd-core, the URDF helpers, the hand-off
format, the generation loop with a fake backend, the dataset conversion, and runtime.py with Isaac mocked.
What these can't check (RTX output, the URDF importer, PhysX) is smoke_test.py's job on the GPU box."""

from __future__ import annotations

import argparse
import copy
import json
import py_compile
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pxr = pytest.importorskip("pxr", reason="usd-core not installed in this venv")
from pxr import Gf, Tf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from sim.isaac import episode_io as io  # noqa: E402
from sim.isaac import stage as st  # noqa: E402
from sim.twin import model as M  # noqa: E402
from sim.twin import scene as S  # noqa: E402

ISAAC_DIR = Path(__file__).resolve().parents[1] / "isaac"


@pytest.fixture(scope="module")
def cfg() -> dict:
    return M.load_config()


@pytest.fixture(scope="module")
def robot(cfg: dict) -> M.Ur12e:
    return M.Ur12e(cfg)


@pytest.fixture(scope="module")
def scene(cfg: dict) -> S.SceneSpec:
    return S.sample_scene(cfg, np.random.default_rng(5), seed=5)


@pytest.fixture(scope="module")
def built(cfg: dict, robot: M.Ur12e, scene: S.SceneSpec):
    stage = Usd.Stage.CreateInMemory()
    setups = {c: st.fisheye_setup(cfg, c, (640, 480)) for c in ("cam2", "cam1")}
    h = st.build_stage(stage, cfg, robot, scene, setups)
    return stage, h


# ----------------------------------------------------------------------------------------------- files


def test_py_compile_all() -> None:
    files = sorted(ISAAC_DIR.glob("*.py"))
    assert len(files) >= 8
    for f in files:
        py_compile.compile(str(f), doraise=True)


def test_setup_script_syntax() -> None:
    sh = ISAAC_DIR / "setup_gpu_box.sh"
    assert subprocess.run(["bash", "-n", str(sh)], capture_output=True).returncode == 0
    text = sh.read_text()
    assert "set -euo pipefail" in text and "--dry-run" in text
    for secret in ("CELL_TOKEN", "DISCORD_BOT_TOKEN", "source .env", ". .env"):
        assert secret not in text


# ----------------------------------------------------------------------------------------------- fisheye


def test_fisheye_setup_scaling_and_pad(cfg: dict) -> None:
    for size, pad in (((640, 480), 96), ((1024, 768), 144)):
        s = st.fisheye_setup(cfg, "cam2", size)
        cm = M.CameraModel.from_config(cfg, "cam2", size=size)
        assert (s.width, s.height) == size and s.pad == pad
        assert s.render_size == (size[0] + 2 * pad, size[1])
        assert np.allclose([s.fx, s.fy, s.cx, s.cy], [cm.K[0, 0], cm.K[1, 1], cm.K[0, 2], cm.K[1, 2]])
        a = s.attributes()
        assert a[f"{st.FISHEYE}cx"] == pytest.approx(s.cx + pad)
        assert a[f"{st.FISHEYE}cy"] == pytest.approx(s.cy)
        assert tuple(a[f"{st.FISHEYE}imageSize"]) == s.render_size
        # issue #838: the disc of radius render_width / 2 must cover the output image around either centre
        w, h = size
        corners = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [-0.5, h - 0.5], [w - 0.5, h - 0.5]])
        for c in ((s.cx, s.cy), ((w - 1) / 2, (h - 1) / 2)):
            assert np.hypot(*(corners - c).T).max() <= s.render_size[0] / 2
        img = np.arange(s.render_size[0])[None, :, None].repeat(h, 0).repeat(3, 2)
        crop = s.crop(img)
        assert crop.shape == (h, w, 3) and crop[0, 0, 0] == pad and crop[0, -1, 0] == pad + w - 1
        m = s.camera_model()
        assert np.allclose(m.K, cm.K) and np.allclose(m.D, cm.D)


def test_pad_covers_both_cameras_with_margin(cfg: dict) -> None:
    """Issue #838's clip disc (radius render_width / 2, measured up to 0.85 % smaller) covers cam2 and cam1."""
    for cam in ("cam2", "cam1"):
        for w, h in ((640, 480), (1024, 768)):
            s = st.fisheye_setup(cfg, cam, (w, h))
            corners = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [-0.5, h - 0.5], [w - 0.5, h - 0.5]])
            r = max(np.hypot(*(corners - c).T).max() for c in ((s.cx, s.cy), ((w - 1) / 2, (h - 1) / 2)))
            assert 1.0085 * r <= s.render_size[0] / 2, (cam, w, h, s.pad)


def test_fisheye_attributes_authored(built) -> None:
    stage, h = built
    prim = stage.GetPrimAtPath(h.cameras["cam2"])
    lop = prim.GetMetadata("apiSchemas")
    assert st.FISHEYE_API in list(lop.prependedItems) + list(lop.explicitItems)
    assert prim.GetAttribute(st.LENS_MODEL_ATTR).Get() == "opencvFisheye"
    s = h.setups["cam2"]
    assert tuple(prim.GetAttribute(f"{st.FISHEYE}imageSize").Get()) == s.render_size
    assert prim.GetAttribute(f"{st.FISHEYE}cx").Get() == pytest.approx(s.cx + s.pad, abs=1e-4)
    assert prim.GetAttribute(f"{st.FISHEYE}k1").Get() == pytest.approx(s.D[0], rel=1e-6)
    assert UsdGeom.Camera(prim).GetProjectionAttr().Get() == UsdGeom.Tokens.perspective


# ----------------------------------------------------------------------------------------------- robot + cameras


def test_stage_matches_model(built, robot: M.Ur12e) -> None:
    stage, h = built
    assert {"base_link", "tool0", "wrist_3_link", "left_inner_finger_pad"} <= set(h.robot.links)
    for q, g in ((robot.home, 0.0), (robot.home + np.array([0.3, -0.2, 0.4, 0.1, -0.5, 1.0]), 0.3)):
        st.set_robot_pose(h.robot, robot, q, g)
        errs = st.check_robot(stage, h, robot, q, g)
        assert errs["link_pos_m"] < 1e-6 and errs["link_rot_rad"] < 1e-6, errs
        assert errs["cam2_pos_m"] < 1e-6 and errs["cam2_rot_rad"] < 1e-6, errs
    st.set_robot_pose(h.robot, robot, robot.home, 0.0)


def test_camera_frame_flip(built, robot: M.Ur12e) -> None:
    """A point in front of the OpenCV camera (+z) is in front of the USD camera (-z), y flipped."""
    stage, h = built
    q = robot.home + np.array([0.2, 0.1, -0.1, 0.3, 0.2, -0.4])
    st.set_robot_pose(h.robot, robot, q, 0.0)
    for cam in ("cam2", "cam1"):
        P = robot.camera_pose(q, cam) @ np.array([0.01, 0.02, 0.3, 1.0])
        local = np.linalg.inv(st.world_matrix(stage, h.cameras[cam])) @ P
        assert np.allclose(local[:3], [0.01, -0.02, -0.3], atol=1e-6), (cam, local)
    st.set_robot_pose(h.robot, robot, robot.home, 0.0)


def test_cam2_under_tool0(built) -> None:
    _, h = built
    assert h.cameras["cam2"].startswith(h.robot.path("tool0") + "/")
    assert not h.cameras["cam1"].startswith(st.ROBOT)


# ----------------------------------------------------------------------------------------------- cell


def _bound_mid(stage: Usd.Stage, path: str) -> np.ndarray:
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    return np.array(cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange().GetMidpoint())


def test_cell_from_scene(built, scene: S.SceneSpec) -> None:
    stage, h = built
    assert set(h.cell.bins) == {b["name"] for b in scene.bins}
    assert set(h.cell.blocks) == {b.id for b in scene.blocks}
    for blk in scene.blocks:
        assert np.allclose(st.world_matrix(stage, h.cell.blocks[blk.id]), blk.matrix(), atol=1e-6)
        assert h.cell.block_parts[blk.id]
    for b in scene.bins:
        mid = _bound_mid(stage, h.cell.bins[b["name"]])
        assert np.allclose(mid[:2], S.bin_frame(b, scene.table["top_z"])[:2, 3], atol=2e-3), b["name"]


def test_moving_the_table_moves_the_stage(cfg: dict) -> None:
    """Table and bins come from cell.yaml through the SceneSpec: move them there and the stage follows."""
    d = np.array([0.10, -0.05])
    cfg2 = copy.deepcopy(cfg)
    cfg2["table"]["pose"][0] += d[0]
    cfg2["table"]["pose"][1] += d[1]
    for b in cfg2["bins"]:
        b["pose"][0] += d[0]
        b["pose"][1] += d[1]
    mids = []
    for c in (cfg, cfg2):
        sc = S.sample_scene(c, np.random.default_rng(11), seed=11, n_blocks=1)
        stage = Usd.Stage.CreateInMemory()
        st.init_stage(stage)
        cell = st.author_cell(stage, c, sc)
        mids.append({"table": _bound_mid(stage, cell.table), **{n: _bound_mid(stage, p) for n, p in cell.bins.items()}})
    for name in mids[0]:
        assert np.allclose(mids[1][name][:2] - mids[0][name][:2], d, atol=1e-5), name
        assert mids[1][name][2] == pytest.approx(mids[0][name][2], abs=1e-6)


def test_lights_and_markers(built, scene: S.SceneSpec) -> None:
    stage, h = built
    assert len(h.lights) == 1 + len(scene.lights.get("keys", []))
    paths = st.author_markers(stage, np.array([[0.1, 0.5, 0.05], [0.2, 0.6, 0.05]]))
    assert len(paths) == 2
    assert np.allclose(st.world_matrix(stage, paths[1])[:3, 3], [0.2, 0.6, 0.05], atol=1e-6)
    st.set_visible(stage, st.MARKERS, False)
    assert UsdGeom.Imageable(stage.GetPrimAtPath(st.MARKERS)).ComputeVisibility() == UsdGeom.Tokens.invisible


def test_room_floor_and_square_pixels(built, cfg: dict) -> None:
    """cell.yaml's room floor (render_local.py's backdrop) and square-pixel apertures at each render size."""
    stage, h = built
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
        stage.GetPrimAtPath(f"{st.ROOM}/Floor")).ComputeAlignedRange()
    assert box.GetMax()[2] == pytest.approx(cfg["room"]["floor_z"], abs=1e-6)
    for name, path in h.cameras.items():
        cam = UsdGeom.Camera(stage.GetPrimAtPath(path))
        w, hgt = h.setups[name].render_size
        ratio = cam.GetVerticalApertureAttr().Get() / cam.GetHorizontalApertureAttr().Get()
        assert ratio == pytest.approx(hgt / w, rel=1e-5), name


# ----------------------------------------------------------------------------------------------- URDF helpers


def test_controller_frame_urdf(tmp_path: Path, robot: M.Ur12e) -> None:
    u = st.controller_frame_urdf(M.DEFAULT_URDF, tmp_path / "r.urdf")
    joints, visuals = M.parse_urdf(u)
    meshes = [v.mesh for v in visuals if v.mesh]
    assert meshes and all(Path(m).is_absolute() and Path(m).is_file() for m in meshes)
    for q, g in ((robot.home, 0.0), (robot.home + np.array([0.3, -0.2, 0.4, 0.1, -0.5, 1.0]), 0.6)):
        a = M.urdf_link_poses(joints, robot.joint_values(q, g), root="world_base")
        b = robot.link_poses(q, g)
        common = set(a) & set(b)
        assert len(common) >= 20 and np.allclose(a["world_base"], np.eye(4))
        for n in common:
            p, r = M.pose_error(a[n], b[n])
            assert p < 1e-9 and r < 1e-7, n


def _quatf(R: np.ndarray) -> Gf.Quatf:
    T = np.eye(4)
    T[:3, :3] = R
    q = st.gf_matrix(T).ExtractRotationQuat()
    return Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(v) for v in q.GetImaginary()]))


def _x_to(axis: np.ndarray) -> np.ndarray:
    """A rotation taking +x to axis."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    x = np.array([1.0, 0.0, 0.0])
    c = np.cross(x, a)
    if np.linalg.norm(c) < 1e-9:
        return np.eye(3) if a[0] > 0 else M.axis_angle([0, 0, 1], np.pi)
    return M.axis_angle(c, float(np.arccos(np.clip(a @ x, -1, 1))))


def _physics_stage(urdf: Path) -> tuple[Usd.Stage, dict[str, np.ndarray]]:
    """A UsdPhysics articulation like the importer's: one rigid body per link (with a random offset from the link
    frame, to exercise localPos1/localRot1), joints along x with localRot0/1 turning x onto the URDF axis, joint prims
    named as USD allows (MakeValidIdentifier), a world joint with body1 only."""
    joints, _ = M.parse_urdf(urdf)
    rest = M.urdf_link_poses(joints, {}, root="world_base")
    rng = np.random.default_rng(3)
    off = {n: M.transform(rng.uniform(-0.02, 0.02, 3), rng.uniform(-0.5, 0.5, 3)) for n in rest}
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/robot")
    UsdGeom.Scope.Define(stage, "/robot/joints")
    for n, T in rest.items():
        prim = UsdGeom.Xform.Define(stage, f"/robot/{n}").GetPrim()
        st.set_local_matrix(prim, T @ off[n])
        UsdPhysics.RigidBodyAPI.Apply(prim)
    fix = UsdPhysics.FixedJoint.Define(stage, "/robot/joints/world_fix")
    fix.CreateBody1Rel().SetTargets(["/robot/world_base"])
    for j in joints:
        path = f"/robot/joints/{Tf.MakeValidIdentifier(j.name)}"
        Ra = np.eye(4)
        if j.type in ("revolute", "continuous"):
            J = UsdPhysics.RevoluteJoint.Define(stage, path)
            J.CreateAxisAttr("X")
            Ra[:3, :3] = _x_to(j.axis)
        else:
            J = UsdPhysics.FixedJoint.Define(stage, path)
        J.CreateBody0Rel().SetTargets([f"/robot/{j.parent}"])
        J.CreateBody1Rel().SetTargets([f"/robot/{j.child}"])
        T0 = np.linalg.inv(off[j.parent]) @ j.origin @ Ra
        T1 = np.linalg.inv(off[j.child]) @ Ra
        J.CreateLocalPos0Attr(Gf.Vec3f(*T0[:3, 3].tolist()))
        J.CreateLocalRot0Attr(_quatf(T0[:3, :3]))
        J.CreateLocalPos1Attr(Gf.Vec3f(*T1[:3, 3].tolist()))
        J.CreateLocalRot1Attr(_quatf(T1[:3, :3]))
    return stage, off


def test_usd_joint_fk_matches_model(tmp_path: Path, robot: M.Ur12e) -> None:
    urdf = st.controller_frame_urdf(M.DEFAULT_URDF, tmp_path / "r.urdf")
    stage, off = _physics_stage(urdf)
    for q, g in ((robot.home, 0.0), (robot.home + np.array([0.5, -0.4, 0.3, -0.6, 0.7, -1.2]), 0.7)):
        fk = st.usd_joint_fk(stage, "/robot", robot.joint_values(q, g))
        ref = robot.link_poses(q, g)
        common = set(fk) & set(ref)
        assert len(common) >= 20
        for n in common:
            p, r = M.pose_error(fk[n] @ np.linalg.inv(off[n]), ref[n])
            assert p < 1e-5 and r < 1e-5, (n, p, r)  # float32 joint attributes
    rest = st.usd_joint_fk(stage, "/robot", {}, by_path=True)
    assert all(np.allclose(st.world_matrix(stage, path), T, atol=1e-5) for path, T in rest.items())


def test_find_prims_by_name_prefers_bodies() -> None:
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/r")
    UsdGeom.Xform.Define(stage, "/r/visuals/tool0")
    body = UsdGeom.Xform.Define(stage, "/r/tool0").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdGeom.Xform.Define(stage, "/r/a/flange")
    found = st.find_prims_by_name(stage, "/r", {"tool0", "flange", "missing"})
    assert found == {"tool0": "/r/tool0", "flange": "/r/a/flange"}


# ----------------------------------------------------------------------------------------------- hand-off


def _frames(n: int, w: int = 64, h: int = 48) -> list[np.ndarray]:
    y, x = np.mgrid[0:h, 0:w]
    return [np.stack([(x * 3 + k) % 256, (y * 4) % 256, np.full_like(x, 100 + k)], -1).astype(np.uint8)
            for k in range(n)]


def test_episode_roundtrip(tmp_path: Path, scene: S.SceneSpec) -> None:
    frames = {"cam2": _frames(4), "cam1": _frames(4)}
    meta = {"prompt": "x", "joints": np.zeros((4, 6)), "gripper": np.zeros(4), "seed": np.int64(3)}
    path = io.save_episode(tmp_path, 7, frames, meta, scene)
    assert path == io.episode_dir(tmp_path, 7) and io.is_done(tmp_path, 7)
    assert io.done_indices(tmp_path) == [7]
    got, m = io.load_episode(path)
    assert m["index"] == 7 and m["frames"] == 4 and m["cams"] == ["cam1", "cam2"] and m["seed"] == 3
    assert len(got["cam2"]) == 4 and got["cam2"][0].shape == (48, 64, 3)
    assert np.abs(got["cam2"][2].astype(int) - frames["cam2"][2]).mean() < 3
    assert S.SceneSpec.from_json((path / "scene.json").read_text()).to_json() == scene.to_json()
    with pytest.raises(FileExistsError):
        io.save_episode(tmp_path, 7, frames, meta, scene)
    with pytest.raises(ValueError):
        io.save_episode(tmp_path, 8, {"cam2": _frames(3), "cam1": _frames(2)}, meta, scene)
    assert not io.is_done(tmp_path, 8)


def test_clean_stale(tmp_path: Path) -> None:
    base = tmp_path / io.EPISODES
    for name in ("episode_000001.tmp-123", "episode_000002.tmp-9", "episode_000003"):
        (base / name).mkdir(parents=True)
    assert io.clean_stale(tmp_path, [1, 3]) == 1
    assert sorted(p.name for p in base.iterdir()) == ["episode_000002.tmp-9", "episode_000003"]
    assert io.done_indices(tmp_path) == []  # no episode.json: not done


def test_camera_effects() -> None:
    img = _frames(1, 80, 60)[0]
    rng = np.random.default_rng(0)
    neutral = {"exposure_scale": 1.0, "white_balance": [1, 1, 1], "gain_noise_std": 0.0, "torn_rows": False}
    assert np.array_equal(io.camera_effects(img, neutral, rng), img)
    bright = io.camera_effects(img, {**neutral, "exposure_scale": 2.0}, rng)
    assert np.array_equal(bright, np.clip(np.round(img.astype(float) * 2), 0, 255).astype(np.uint8))
    wb = io.camera_effects(img, {**neutral, "white_balance": [1.0, 1.0, 0.5]}, rng)
    assert np.array_equal(wb[..., :2], img[..., :2]) and wb[..., 2].mean() < img[..., 2].mean()
    a = io.camera_effects(img, {**neutral, "gain_noise_std": 0.02}, np.random.default_rng(1))
    b = io.camera_effects(img, {**neutral, "gain_noise_std": 0.02}, np.random.default_rng(1))
    assert np.array_equal(a, b) and not np.array_equal(a, img)
    torn = io.camera_effects(img, {**neutral, "torn_rows": True}, np.random.default_rng(2), torn_frame_prob=1.0)
    assert torn.shape == img.shape and not np.array_equal(torn, img)


def test_recompute_blocks_matches_cpu_settle(cfg: dict, scene: S.SceneSpec) -> None:
    c = S.SceneSpec.from_json(scene.to_json())
    for b in c.blocks:
        b.centre, b.top_z, b.covered, b.support = [0, 0, 0], 0.0, 1.0, "?"
    io.recompute_blocks(cfg, c)
    for a, b in zip(scene.blocks, c.blocks, strict=True):
        assert np.allclose(a.centre, b.centre, atol=1e-3) and a.top_z == pytest.approx(b.top_z, abs=1e-3)
        assert abs(a.covered - b.covered) < 0.1 and a.support == b.support


def test_pick_target(scene: S.SceneSpec) -> None:
    rng = np.random.default_rng(0)
    picks = {io.pick_target(scene, rng).id for _ in range(50)}
    assert picks and all(scene.block(i).covered <= 0.05 for i in picks)
    c = S.SceneSpec.from_json(scene.to_json())
    for k, b in enumerate(c.blocks):
        b.covered = 0.5 + 0.01 * k
    assert io.pick_target(c, rng).id == c.blocks[0].id


# ----------------------------------------------------------------------------------------------- generation loop


class FakeBackend:
    name = "fake"

    def __init__(self, sizes: dict[str, tuple[int, int]]) -> None:
        self.sizes, self.cams, self.scenes, self.calls = sizes, list(sizes), [], []

    def set_scene(self, scene: S.SceneSpec) -> None:
        self.scenes.append(scene)

    def settle(self, scene: S.SceneSpec) -> S.SceneSpec:
        return scene

    def render(self, q, gripper: float = 0.0) -> dict[str, np.ndarray]:
        self.calls.append((np.asarray(q).copy(), gripper))
        k = len(self.calls)
        return {c: np.full((h, w, 3), (40 + 7 * k) % 256, np.uint8) for c, (w, h) in self.sizes.items()}

    def close(self) -> None:
        pass


def fake_trajectory(robot: M.Ur12e, scene: S.SceneSpec, target_id: int, rng, cfg: dict) -> dict:
    n = 5
    fps = float(cfg["episode"]["fps"])
    joints = robot.home + np.outer(np.arange(n), np.full(6, 0.01))
    return {"t": np.arange(n) / fps, "joints": joints, "gripper": np.zeros(n), "prompt": "inspect the block",
            "target_id": target_id, "meta": {"fake": True}}


def test_gen_run_resume_and_dataset(tmp_path: Path, cfg: dict, robot: M.Ur12e) -> None:
    from sim.isaac import gen_episodes as G

    out = tmp_path / "frames"
    args = G.build_parser().parse_args(["--n", "2", "--out", str(out), "--seed", "4", "--size", "160x120",
                                        "--camera-effects", "on"])
    sizes = G.camera_sizes(args, cfg)
    assert sizes == {"cam2": (160, 120), "cam1": (160, 120)}
    sim = FakeBackend(sizes)
    logs: list[str] = []
    s1 = G.run(args, cfg, robot, sim, trajectory_fn=fake_trajectory, log=logs.append)
    assert s1["episodes_done"] == 2 and s1["failed"] == [] and s1["frames"] == 10
    assert io.done_indices(out) == [0, 1] and len(sim.calls) == 10
    frames, meta = io.load_episode(io.episode_dir(out, 1))
    assert meta["backend"] == "fake" and meta["prompt"] == "inspect the block" and meta["fps"] == 15
    assert np.allclose(meta["joints"], fake_trajectory(robot, None, 0, None, cfg)["joints"])
    assert meta["sizes"] == {"cam1": [160, 120], "cam2": [160, 120]} and frames["cam1"][0].shape == (120, 160, 3)
    assert list((out / "logs").glob("gen_0of1_*.json"))
    # same seed, same episodes; a second run only skips
    s2 = G.run(args, cfg, robot, FakeBackend(sizes), trajectory_fn=fake_trajectory, log=logs.append)
    assert s2["episodes_done"] == 0 and s2["skipped_existing"] == 2
    _, _, a0 = G.make_episode(cfg, robot, 1, 4, sim, False, 3, fake_trajectory)
    assert a0 == meta["attempt"]
    sc_a, _, _ = G.make_episode(cfg, robot, 1, 4, sim, False, 3, fake_trajectory)
    assert sc_a.to_json() == (io.episode_dir(out, 1) / "scene.json").read_text()
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("no ffmpeg: dataset conversion not checked")
    from sim.isaac import write_dataset as W

    res = W.convert(out, tmp_path / "ds", cfg, log=logs.append)
    assert res["added"] == 2 and res["problems"] == [] and res["episodes"] == 2
    res2 = W.convert(out, tmp_path / "ds", cfg, log=logs.append)
    assert res2["added"] == 0 and res2["episodes"] == 2
    eps = [json.loads(line) for line in (tmp_path / "ds" / "meta" / "episodes.jsonl").read_text().splitlines()]
    assert {e.get("source") for e in eps} == {"sim:fake/seed4/episode_000000", "sim:fake/seed4/episode_000001"}


def test_gen_failures_and_checks(tmp_path: Path, cfg: dict, robot: M.Ur12e) -> None:
    from sim.isaac import gen_episodes as G

    def broken(*_a, **_k):
        raise ValueError("unreachable")

    args = G.build_parser().parse_args(["--n", "1", "--out", str(tmp_path), "--cam1", "blank", "--max-attempts", "1"])
    sizes = G.camera_sizes(args, cfg)
    assert list(sizes) == ["cam2"]
    s = G.run(args, cfg, robot, FakeBackend(sizes), trajectory_fn=broken, log=lambda _m: None)
    assert s["failed"] == [0] and io.done_indices(tmp_path) == []
    ok = fake_trajectory(robot, None, 0, None, cfg)
    assert G.check_trajectory(ok, robot, cfg) is None
    assert "gripper" in G.check_trajectory({**ok, "gripper": np.full(5, 1.5)}, robot, cfg)
    assert "speed" in G.check_trajectory({**ok, "joints": ok["joints"] * 1.0 + np.outer(np.arange(5), [0.1] * 6)},
                                         robot, cfg)
    assert "fps" in G.check_trajectory({**ok, "t": np.arange(5) / 10.0}, robot, cfg)
    assert "prompt" in G.check_trajectory({**ok, "prompt": ""}, robot, cfg)


def test_cli_parsers(tmp_path: Path) -> None:
    from sim.isaac import build_scene, gen_episodes, smoke_test, write_dataset

    assert gen_episodes.parse_size("1024x768") == (1024, 768)
    assert gen_episodes.parse_shard("2/4") == (2, 4)
    for bad in ("4/4", "x/2", "-1/3"):
        with pytest.raises(argparse.ArgumentTypeError):
            gen_episodes.parse_shard(bad)
    with pytest.raises(argparse.ArgumentTypeError):
        gen_episodes.parse_size("640")
    a = gen_episodes.build_parser().parse_args(["--n", "8", "--out", "o", "--shard", "1/4", "--start", "2"])
    assert gen_episodes.episode_indices(a) == [5, 9]
    b = build_scene.build_parser().parse_args(["--out", "x.usda", "--q-deg", "-90", "-90", "90", "-90", "-90", "0"])
    assert b.robot == "kinematic" and len(b.q_deg) == 6 and b.size == (640, 480)
    with pytest.raises(SystemExit):
        build_scene.build_parser().parse_args(["--out", "x.usda", "--seed", "1", "--scene", "s.json"])
    s = smoke_test.build_parser().parse_args(["--out", str(tmp_path)])
    assert s.frames == 100 and s.marker_tol_px == 2.0 and not s.strict_physics
    w = write_dataset.build_parser().parse_args(["--frames", "f", "--dataset", "d"])
    assert w.cam1_fill == "black"


def test_build_scene_offline(tmp_path: Path, robot: M.Ur12e) -> None:
    from sim.isaac import build_scene

    out = tmp_path / "scene.usda"
    assert build_scene.main(["--offline", "--seed", "2", "--out", str(out), "--q-deg", "-80", "-95", "85", "-90",
                             "-90", "10", "--gripper", "0.4"]) == 0
    assert out.is_file() and out.with_suffix(".scene.json").is_file()
    stage = Usd.Stage.Open(str(out))
    T = st.world_matrix(stage, f"{st.ROBOT}/tool0")
    q = np.radians([-80, -95, 85, -90, -90, 10])
    assert M.pose_error(T, robot.link_poses(q, 0.4)["tool0"])[0] < 1e-6
    assert stage.GetPrimAtPath(st.CAM_PATHS["cam2"]).IsValid()
    with pytest.raises(SystemExit):
        build_scene.main(["--offline", "--render", "--out", str(out)])


# ----------------------------------------------------------------------------------------------- smoke-test helpers


def test_smoke_helpers(cfg: dict, robot: M.Ur12e, scene: S.SceneSpec) -> None:
    from sim.isaac import smoke_test as T

    setup = st.fisheye_setup(cfg, "cam2", (640, 480))
    cm = setup.camera_model()
    cm.valid_radius_px = 900.0 * 640 / 2048
    pts = T.marker_points(scene, robot, cm, robot.home)
    assert len(pts) >= 4
    uv = cm.project_world(robot.camera_pose(robot.home, "cam2"), pts)
    img = np.zeros((480, 640, 3), np.uint8)
    for u, v in uv:
        cv = (int(round(u)), int(round(v)))
        import cv2

        cv2.circle(img, cv, 3, (255, 0, 255), -1)
    found = T.detect_markers(img)
    idx, err = T.match_markers(uv, found)
    assert len(idx) == len(uv) and np.abs(err).max() < 1.0
    shifted = T.match_markers(uv, found + [3.0, -2.0])[1]
    assert np.allclose(shifted.mean(0), [3.0, -2.0], atol=1.0)
    c = T.bin_corners(scene.bins[0], scene.table["top_z"])
    assert c.shape == (4, 3) and np.allclose(c[:, 2], scene.table["top_z"] + scene.bins[0]["size_m"][2])
    ov = T.overlay_model(np.zeros((480, 640, 3), np.uint8), scene, robot, cm, robot.home)
    assert ov.shape == (480, 640, 3) and ov.any()
    path = T.motion_path(robot, 30)
    assert path.shape == (30, 6) and all(robot.within_limits(q) for q in path)
    sbs = T.side_by_side(ov, np.zeros((240, 320, 3), np.uint8), ("a", "b"))
    assert sbs.shape == (480, 1920, 3)


# ----------------------------------------------------------------------------------------------- runtime, Isaac mocked


class _Annot:
    def __init__(self) -> None:
        self.rp = None
        self.data = None

    def attach(self, rp) -> None:
        self.rp = rp

    def get_data(self):
        return {"data": self.data}

    def detach(self) -> None:
        pass


@pytest.fixture
def fake_isaac(monkeypatch: pytest.MonkeyPatch):
    """Stand-ins for isaacsim, carb.settings and omni.replicator.core: records what runtime.py asks of them."""
    rec: dict = {"steps": [], "settings": {}, "products": []}

    class SimulationApp:
        def __init__(self, config: dict) -> None:
            rec["app_config"] = config

        def close(self, exit_code: int = 0) -> None:
            rec["closed"] = exit_code

    isaacsim = types.ModuleType("isaacsim")
    isaacsim.SimulationApp = SimulationApp
    settings = types.SimpleNamespace(set=lambda k, v: rec["settings"].__setitem__(k, v))
    carb = types.ModuleType("carb")
    carb_settings = types.ModuleType("carb.settings")
    carb_settings.get_settings = lambda: settings
    carb.settings = carb_settings
    annots: list[_Annot] = []

    def render_product(path, size, name=None):
        rp = types.SimpleNamespace(path=path, size=tuple(size), name=name, destroy=lambda: None)
        rec["products"].append(rp)
        return rp

    def get_annotator(kind):
        assert kind == "rgb"
        a = _Annot()
        annots.append(a)
        return a

    def step(rt_subframes, delta_time, pause_timeline):
        rec["steps"].append(rt_subframes)
        for a in annots:
            w, h = a.rp.size
            arr = np.zeros((h, w, 4), np.uint8)
            arr[..., 0] = (np.arange(w) % 256)[None, :]
            arr[..., 3] = 255
            a.data = arr

    rep = types.ModuleType("omni.replicator.core")
    rep.create = types.SimpleNamespace(render_product=render_product)
    rep.AnnotatorRegistry = types.SimpleNamespace(get_annotator=get_annotator)
    rep.orchestrator = types.SimpleNamespace(step=step, set_capture_on_play=lambda v: rec.__setitem__("capture", v),
                                             wait_until_complete=lambda: None)
    omni = types.ModuleType("omni")
    omni_rep = types.ModuleType("omni.replicator")
    omni_rep.core = rep
    omni.replicator = omni_rep
    for name, mod in {"isaacsim": isaacsim, "carb": carb, "carb.settings": carb_settings, "omni": omni,
                      "omni.replicator": omni_rep, "omni.replicator.core": rep}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return rec


def test_runtime_with_isaac_mocked(fake_isaac: dict, cfg: dict) -> None:
    from sim.isaac import runtime

    app = runtime.start_app("RaytracedLighting", gpu=1)
    assert fake_isaac["app_config"] == {"headless": True, "renderer": "RaytracedLighting", "multi_gpu": False,
                                        "active_gpu": 1, "create_new_stage": True}
    setups = {c: st.fisheye_setup(cfg, c, (640, 480)) for c in ("cam2", "cam1")}
    r = runtime.Renderer({"cam2": "/World/Robot/tool0/cam2", "cam1": "/World/Cam1"}, setups)
    assert [p.size for p in fake_isaac["products"]] == [setups["cam2"].render_size, setups["cam1"].render_size]
    assert fake_isaac["capture"] is False and fake_isaac["settings"]["rtx/post/dlss/execMode"] == 2
    f = r.render()
    assert f["cam2"].shape == (480, 640, 3) and f["cam2"].dtype == np.uint8
    assert f["cam2"][0, 0, 0] == setups["cam2"].pad and f["cam1"][0, 0, 0] == setups["cam1"].pad
    r.render()
    r.reset_history()
    r.render()
    assert fake_isaac["steps"] == [16, 4, 16]
    assert fake_isaac["settings"]["/rtx-transient/post/dlss/forceParamReset"] is True
    r.close()
    with pytest.raises(SystemExit) as e:
        runtime.close_app(app, 3)
    assert e.value.code == 3 and fake_isaac["closed"] == 3


def test_renderer_rejects_wrong_size(fake_isaac: dict, cfg: dict) -> None:
    from sim.isaac import runtime

    s = st.fisheye_setup(cfg, "cam2", (640, 480))
    r = runtime.Renderer({"cam2": "/c"}, {"cam2": s})
    r.annotators["cam2"].rp.size = (640, 480)  # the annotator returns the unpadded size
    with pytest.raises(RuntimeError, match="expected"):
        r.render()
