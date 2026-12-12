"""First run on the GPU box: proves the Isaac Sim install and checks the twin's geometry. Exits non-zero on failure.

Checks (each PASS / FAIL / SKIP in OUT/report.json):
  1. urdf_fk         sim/assets/ur12e_2f140.urdf through Isaac's URDF importer (root at the controller's base frame):
                     link poses from the imported UsdPhysics joints vs sim.twin.model (home + 2 random poses,
                     gripper 0 and 0.5): < 1 mm, < 0.06 deg. Also the authored rest pose vs the joints at zero.
  2. urdf_physics    the same articulation in PhysX (teleported DOFs, gravity off, one step); a hard check only
                     with --strict-physics (gen_episodes.py doesn't use physics on the robot).
  3. stage_frames    the kinematic robot and cameras as authored (gen_episodes.py's route) vs the model: < 1e-6 m.
  4. render          a cam2 frame at home is not black; frames saved (cam2.png, cam1.png).
  5. fisheye         small glowing markers at bin corners / block tops: their pixel centroids vs
                     sim.twin.model.CameraModel.project (cv2.fisheye model of cam2.json): median <= --marker-tol-px.
                     A large constant offset means a pad / half-pixel convention issue; ~180 deg or mirrored, the
                     camera frame flip.
  6. throughput      --frames frames along a moving path (both cameras): frames/s, GPU memory, episodes/hour.
Also saved: cam2_overlay.png (bin rims projected with the model), cam2_vs_local.png (sim/render_local.py's frame of
the same scene and joints, if that module exists) and cam2_vs_real.png (with --real IMAGE: a real cam2 image at the
same joints, e.g. twin_ref/cam2_now.jpg at home; for brightness, use --light-scale on gen_episodes.py).

    python sim/isaac/smoke_test.py --out ~/sim_out/smoke [--real cam2_now.jpg] [--gripper 0.85]   (~3-5 min warm)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sim.twin import model as M  # noqa: E402
from sim.twin import scene as S  # noqa: E402

FK_POS_TOL_M = 1e-3
FK_ROT_TOL_RAD = 1e-3


# ----------------------------------------------------------------------------------------------- helpers (no Isaac)


def bin_corners(bin_: dict, table_z: float, z: float | None = None) -> np.ndarray:
    """(4, 3) base-frame corners of a bin's outline at height z above its bottom (default: the rim)."""
    sx, sy, sz = bin_["size_m"]
    h = sz if z is None else z
    T = S.bin_frame(bin_, table_z)
    local = np.array([[-sx / 2, -sy / 2, h, 1], [sx / 2, -sy / 2, h, 1], [sx / 2, sy / 2, h, 1],
                      [-sx / 2, sy / 2, h, 1]])
    return (local @ T.T)[:, :3]


def marker_points(scene: S.SceneSpec, robot: M.Ur12e, cm: M.CameraModel, q: Any, min_sep_px: float = 25.0,
                  margin_px: float = 12.0) -> np.ndarray:
    """Base-frame points for the fisheye check: bin rim corners and free block tops that project inside cam2's
    validated radius, inside the image and >= min_sep_px apart."""
    table_z = float(scene.table["top_z"])
    cands = [bin_corners(b, table_z) for b in scene.bins]
    cands.append(np.array([[*b.centre[:2], b.top_z + 0.004] for b in scene.blocks if b.covered < 0.05])
                 .reshape(-1, 3))
    P = np.vstack(cands)
    T = robot.camera_pose(q, "cam2")
    uv, valid = cm.project_world(T, P, return_valid=True)
    c = np.array([cm.K[0, 2], cm.K[1, 2]])
    r = np.hypot(*(uv - c).T)
    rmax = cm.valid_radius_px if cm.valid_radius_px else np.inf
    ok = valid & (r < rmax) & (uv[:, 0] > margin_px) & (uv[:, 0] < cm.width - margin_px) & \
        (uv[:, 1] > margin_px) & (uv[:, 1] < cm.height * 0.8)  # the fingers fill the bottom of the image
    keep: list[int] = []
    for i in np.flatnonzero(ok):
        if all(np.hypot(*(uv[i] - uv[j])) >= min_sep_px for j in keep):
            keep.append(int(i))
    return P[keep]


def detect_markers(rgb: np.ndarray, min_area: int = 2) -> np.ndarray:
    """(N, 2) centroids (x, y) of magenta blobs (the markers) in an RGB frame."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    mask = ((np.abs(hue - 150) <= 15) & (sat >= 100) & (val >= 60)).astype(np.uint8)
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return np.array([cents[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]).reshape(-1, 2)


def match_markers(expected: np.ndarray, found: np.ndarray, max_px: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    """Greedy nearest pairs within max_px: (expected index, found - expected (dx, dy)) per matched marker."""
    pairs, used = [], set()
    if len(found):
        d = np.linalg.norm(expected[:, None, :] - found[None, :, :], axis=2)
        for i, j in sorted(((i, int(np.argmin(d[i]))) for i in range(len(expected))), key=lambda ij: d[ij]):
            if d[i, j] <= max_px and j not in used:
                used.add(j)
                pairs.append((i, found[j] - expected[i]))
    idx = np.array([p[0] for p in pairs], int)
    err = np.array([p[1] for p in pairs], float).reshape(-1, 2)
    return idx, err


def draw_outline(img: np.ndarray, cm: M.CameraModel, base_T_cam: np.ndarray, corners: np.ndarray,
                 colour: tuple[int, int, int], steps: int = 24) -> None:
    """Draw a closed 3D polygon (base frame) through the fisheye model, edges sampled so they curve."""
    pts = []
    for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True):
        for s in np.linspace(0, 1, steps, endpoint=False):
            pts.append(a + s * (b - a))
    uv, valid = cm.project_world(base_T_cam, np.array(pts), return_valid=True)
    for k in range(len(uv)):
        k2 = (k + 1) % len(uv)
        if valid[k] and valid[k2]:
            cv2.line(img, tuple(int(round(v)) for v in uv[k]), tuple(int(round(v)) for v in uv[k2]), colour, 1,
                     cv2.LINE_AA)


def overlay_model(rgb: np.ndarray, scene: S.SceneSpec, robot: M.Ur12e, cm: M.CameraModel, q: Any) -> np.ndarray:
    """The frame with every bin's rim (yellow) and floor (cyan) and free block tops (red) drawn from the model."""
    img = rgb.copy()
    T = robot.camera_pose(q, "cam2")
    tz = float(scene.table["top_z"])
    for b in scene.bins:
        draw_outline(img, cm, T, bin_corners(b, tz), (255, 220, 0))
        draw_outline(img, cm, T, bin_corners(b, tz, float(b.get("wall_m", 0.002))), (0, 220, 255))
    for blk in scene.blocks:
        uv, ok = cm.project_world(T, [[*blk.centre[:2], blk.top_z]], return_valid=True)
        if ok[0]:
            cv2.circle(img, tuple(int(round(v)) for v in uv[0]), 3, (255, 40, 40), 1, cv2.LINE_AA)
    return img


def side_by_side(a: np.ndarray, b: np.ndarray, labels: tuple[str, str]) -> np.ndarray:
    """a | b | 50 % blend, labelled."""
    b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    blend = cv2.addWeighted(a, 0.5, b, 0.5, 0.0)
    out = np.hstack([a, b, blend]).copy()
    for k, text in enumerate([*labels, "blend"]):
        cv2.putText(out, text, (8 + k * a.shape[1], 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1,
                    cv2.LINE_AA)
    return out


def brightness(rgb: np.ndarray) -> float:
    """Median grey level of the upper 75 % of a frame (the fingers fill the bottom)."""
    h = rgb.shape[0]
    return float(np.median(cv2.cvtColor(rgb[: int(h * 0.75)], cv2.COLOR_RGB2GRAY)))


def motion_path(robot: M.Ur12e, n: int, amp_deg: float = 6.0) -> np.ndarray:
    """(n, 6) smooth joint path around home (for timing): every joint swings by +-amp_deg at its own rate."""
    t = np.linspace(0, 2 * np.pi, n)
    rates = np.array([1.0, 0.7, 1.3, 0.9, 1.1, 1.7])
    return robot.home + np.radians(amp_deg) * np.sin(np.outer(t, rates))


def write_png(path: Path, rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def build_parser() -> argparse.ArgumentParser:
    from sim.isaac.gen_episodes import parse_size

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path.home() / "sim_out" / "smoke")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--seed", type=int, default=3, help="scene seed")
    p.add_argument("--size", type=parse_size, default=(640, 480))
    p.add_argument("--gripper", type=float, default=0.0, help="0 open .. 1 closed (the 12:00 home image: ~0.85)")
    p.add_argument("--real", type=Path, default=None, help="a real cam2 image at home to compare against")
    p.add_argument("--frames", type=int, default=100, help="frames for the throughput check")
    p.add_argument("--marker-tol-px", type=float, default=2.0, help="median marker error allowed (px at --size)")
    p.add_argument("--renderer", default="RaytracedLighting")
    p.add_argument("--light-scale", type=float, default=1.0)
    p.add_argument("--no-cam1", action="store_true")
    p.add_argument("--skip-urdf", action="store_true", help="skip checks 1-2 (URDF import)")
    p.add_argument("--strict-physics", action="store_true", help="make check 2 a hard check")
    return p


# ----------------------------------------------------------------------------------------------- the checks


class Report:
    """Collects check results; hard failures decide the exit code."""

    def __init__(self, out: Path) -> None:
        self.out, self.checks, self.info = out, [], {}

    def add(self, name: str, status: str, detail: Any, hard: bool = True) -> None:
        self.checks.append({"name": name, "status": status, "hard": hard, "detail": detail})
        print(f"[{status}] {name}: {json.dumps(detail, default=str)}", flush=True)

    def failed(self) -> list[str]:
        return [c["name"] for c in self.checks if c["status"] == "FAIL" and c["hard"]]

    def write(self) -> Path:
        path = self.out / "report.json"
        path.write_text(json.dumps({"checks": self.checks, "info": self.info, "failed": self.failed()}, indent=1,
                                   default=str))
        return path


def check_urdf(rep: Report, args: argparse.Namespace, robot: M.Ur12e) -> None:
    from pxr import Usd, UsdGeom

    from sim.isaac import runtime
    from sim.isaac import stage as st

    work = args.out / "urdf"
    urdf = st.controller_frame_urdf(M.DEFAULT_URDF, work / "ur12e_2f140_base.urdf")
    t0 = time.perf_counter()
    usd = runtime.import_urdf(urdf, work / "usd")
    rep.info["urdf_usd"] = usd
    rep.info["urdf_import_s"] = round(time.perf_counter() - t0, 1)
    ustage = Usd.Stage.Open(usd)
    # our stage is metres / z up and references this file as is (USD doesn't rescale references): must match
    rep.info["urdf_usd_units"] = {"meters_per_unit": UsdGeom.GetStageMetersPerUnit(ustage),
                                  "up_axis": str(UsdGeom.GetStageUpAxis(ustage))}
    root = str(ustage.GetDefaultPrim().GetPath()) if ustage.GetDefaultPrim() else "/"
    rng = np.random.default_rng(0)
    qs = [robot.home] + [np.clip(robot.home + rng.uniform(-0.5, 0.5, 6), robot.lower + 0.05, robot.upper - 0.05)
                         for _ in range(2)]
    worst_p = worst_r = 0.0
    common: set[str] = set()
    for q in qs:
        for g in (0.0, 0.5):
            fk = st.usd_joint_fk(ustage, root, robot.joint_values(q, g))
            ref = robot.link_poses(q, g)
            names = set(fk) & set(ref)
            common |= names
            for n in names:
                p, r = M.pose_error(fk[n], ref[n])
                worst_p, worst_r = max(worst_p, p), max(worst_r, r)
    ok = len(common) >= 20 and worst_p < FK_POS_TOL_M and worst_r < FK_ROT_TOL_RAD
    rep.add("urdf_fk", "PASS" if ok else "FAIL", {"links_compared": len(common), "max_pos_mm": worst_p * 1e3,
                                                   "max_rot_deg": np.degrees(worst_r), "missing": sorted(
                                                       set(robot.link_poses(robot.home)) - common)})
    rest = st.usd_joint_fk(ustage, root, {}, by_path=True)  # bodies at the joints' zero vs as authored
    d = max((M.pose_error(st.world_matrix(ustage, path), T)[0] for path, T in rest.items()), default=0.0)
    rep.add("urdf_rest_pose", "PASS" if d < FK_POS_TOL_M else "FAIL", {"max_pos_mm": d * 1e3}, hard=False)
    try:
        q, g = qs[1], 0.0
        phys = runtime.physics_link_poses(usd, robot.joint_values(q, g), set(robot.link_poses(q, g)))
        ref = robot.link_poses(q, g)
        errs = [M.pose_error(phys[n], ref[n]) for n in phys if n in ref]
        mp = max((e[0] for e in errs), default=np.inf)
        mr = max((e[1] for e in errs), default=np.inf)
        ok = bool(errs) and mp < FK_POS_TOL_M and mr < FK_ROT_TOL_RAD
        rep.add("urdf_physics", "PASS" if ok else "FAIL", {"bodies": len(errs), "max_pos_mm": mp * 1e3,
                                                            "max_rot_deg": np.degrees(mr)}, hard=args.strict_physics)
    except Exception as e:
        rep.add("urdf_physics", "SKIP", f"{type(e).__name__}: {e}", hard=False)


def run_checks(rep: Report, args: argparse.Namespace) -> None:
    from sim.isaac import runtime
    from sim.isaac import stage as st

    cfg = M.load_config(args.config)
    robot = M.Ur12e(cfg)
    rep.info["gpu"] = runtime.gpu_info()
    try:
        from importlib.metadata import version

        rep.info["isaacsim"] = version("isaacsim")
    except Exception:
        rep.info["isaacsim"] = "unknown (container?)"
    if not args.skip_urdf:
        try:
            check_urdf(rep, args, robot)
        except Exception as e:
            rep.add("urdf_fk", "FAIL", f"{type(e).__name__}: {e}")
            traceback.print_exc()

    # kinematic stage, as gen_episodes.py builds it
    stage = runtime.new_stage()
    scene = S.sample_scene(cfg, np.random.default_rng(args.seed), seed=args.seed)
    (args.out / "scene.json").write_text(scene.to_json())
    cams = ["cam2"] + ([] if args.no_cam1 else ["cam1"])
    setups = {c: st.fisheye_setup(cfg, c, args.size) for c in cams}
    h = st.build_stage(stage, cfg, robot, scene, setups, args.light_scale)
    q = robot.home
    st.set_robot_pose(h.robot, robot, q, args.gripper)
    errs = st.check_robot(stage, h, robot, q, args.gripper)
    worst = max(v for k, v in errs.items() if k.endswith("pos_m"))
    rep.add("stage_frames", "PASS" if worst < 1e-6 else "FAIL", {k: f"{v:.2e}" for k, v in errs.items()})
    runtime.save_stage(stage, args.out / "stage.usd")

    # render at home, with markers then without
    cm = setups["cam2"].camera_model()
    cm.valid_radius_px = 900.0 * args.size[0] / 2048
    pts = marker_points(scene, robot, cm, q)
    st.author_markers(stage, pts)
    runtime.update(2)
    renderer = runtime.Renderer(h.cameras, setups)
    t0 = time.perf_counter()
    renderer.warm_up()
    rep.info["warm_up_s"] = round(time.perf_counter() - t0, 1)
    frames = renderer.render()
    write_png(args.out / "cam2_markers.png", frames["cam2"])
    expected = cm.project_world(robot.camera_pose(q, "cam2"), pts)
    found = detect_markers(frames["cam2"])
    idx, err = match_markers(expected, found)
    if len(idx) >= 4:
        dist = np.hypot(*err.T)
        med, mx = float(np.median(dist)), float(dist.max())
        ok = med <= args.marker_tol_px and mx <= 3 * args.marker_tol_px
        rep.add("fisheye", "PASS" if ok else "FAIL", {"markers": len(pts), "matched": len(idx), "median_px": med,
                                                       "max_px": mx, "mean_dx_dy_px": err.mean(0).round(2).tolist()})
    else:
        rep.add("fisheye", "FAIL", {"markers": len(pts), "blobs_found": len(found), "matched": len(idx),
                                    "hint": "see cam2_markers.png: none / mirrored / rotated markers?"})
    st.set_visible(stage, st.MARKERS, False)
    renderer.reset_history()
    frames = renderer.render()
    for name, rgb in frames.items():
        write_png(args.out / f"{name}.png", rgb)
    cam2 = frames["cam2"]
    b_isaac = brightness(cam2)
    rep.info["brightness_isaac"] = b_isaac
    rep.add("render", "PASS" if cam2.mean() > 5 else "FAIL", {"mean": float(cam2.mean()), "median_top": b_isaac,
                                                               "saturated_pct": float((cam2 >= 250).mean() * 100)})
    write_png(args.out / "cam2_overlay.png", overlay_model(cam2, scene, robot, cm, q))
    try:
        from sim.render_local import LocalRenderer

        local = LocalRenderer(cfg).render(scene, q, cam="cam2", size=args.size)
        write_png(args.out / "cam2_vs_local.png", side_by_side(cam2, local, ("isaac", "local")))
        rep.info["brightness_local"] = brightness(local)
    except Exception as e:
        rep.info["local_renderer"] = f"not compared: {type(e).__name__}: {e}"
    if args.real is not None and args.real.is_file():
        real = cv2.cvtColor(cv2.imread(str(args.real)), cv2.COLOR_BGR2RGB)
        from sim.twin.lerobot_writer import dataset_frame

        real = dataset_frame(real, args.size)
        write_png(args.out / "cam2_vs_real.png", side_by_side(cam2, real, ("isaac", "real")))
        write_png(args.out / "real_overlay.png", overlay_model(real, scene, robot, cm, q))
        rep.info["brightness_real"] = brightness(real)
    ref = rep.info.get("brightness_real", rep.info.get("brightness_local"))
    if ref and b_isaac > 1:
        rep.info["suggested_light_scale"] = round(args.light_scale * float(ref) / b_isaac, 2)

    # throughput along a moving path
    path = motion_path(robot, args.frames)
    renderer.reset_history()
    t0 = time.perf_counter()
    for qk in path:
        st.set_robot_pose(h.robot, robot, qk, 0.0)
        renderer.render()
    dt = time.perf_counter() - t0
    fps = args.frames / dt
    gpu = runtime.gpu_info()
    rep.add("throughput", "PASS", {"frames": args.frames, "cams": cams, "frames_per_s": round(fps, 2),
                                   "episodes_per_hour_150f": round(3600 * fps / 150, 1),
                                   "gpu_mem_used_mib": gpu.get("mem_used_mib"),
                                   "gpu_mem_total_mib": gpu.get("mem_total_mib")}, hard=False)
    renderer.close()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    from sim.isaac import runtime

    t0 = time.perf_counter()
    app = runtime.start_app(args.renderer)
    rep = Report(args.out)
    rep.info["app_start_s"] = round(time.perf_counter() - t0, 1)
    code = 1
    try:
        run_checks(rep, args)
        code = 1 if rep.failed() else 0
    except Exception as e:
        rep.add("smoke_test", "FAIL", f"{type(e).__name__}: {e}")
        traceback.print_exc()
    finally:
        rep.info["total_s"] = round(time.perf_counter() - t0, 1)
        path = rep.write()
        print(f"{'PASSED' if code == 0 else 'FAILED: ' + ', '.join(rep.failed())}; report {path}", flush=True)
        runtime.close_app(app, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
