"""Solve a camera's intrinsics and, for a wrist camera, its pose on the tool (hand-eye), from calib_capture.py samples.

    python scripts/calib_solve.py data/calibration/cam2_run1                 # wrist camera: intrinsics + tcp_T_camera
    python scripts/calib_solve.py data/calibration/cam2_run1 --loo           # + a leave-one-out check of the result
    python scripts/calib_solve.py data/calibration/cam2_run1 --no-handeye    # intrinsics only

Intrinsics: OpenCV's fisheye model (k1..k4) by default. --model rational fits a pinhole model with rational distortion
(8 coefficients) instead: it fits as well where the board was seen, but it is over-parameterised and can fold outside
that area (2026-12-12 review). Board sizes come from calib_capture.BOARDS (our printed boards are smaller than labelled).

Hand-eye: cv2.calibrateHandEye (every method; keeps the one whose board pose in the base frame is most consistent) as a
start, then one least-squares fit of tcp_T_camera, the board's pose in the base frame and (unless --fixed-scale) a
board-scale factor, reprojecting every sample's corners with the intrinsics fixed. If the board was nudged during
capture, a run of consecutive samples that don't fit gets its own board pose (a "segment"); a single sample that doesn't
fit is dropped. --segments 0-4,5-24 sets the segments by hand (sample numbers as in the file names).

tcp_T_camera is relative to the cell's TCP (tool.yaml: 0.240 m from the flange along z), because the samples' poses are
state()["tcp_pose"]. Writes <dir>/result.json and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calib_capture import BOARDS, detect, make_board  # noqa: E402

TCP_Z_M = 0.240  # the cell's TCP: 0.240 m from the flange along tool z (cells/UR12e_2 tool.yaml)
METHODS = (("TSAI",cv2.CALIB_HAND_EYE_TSAI), ("PARK", cv2.CALIB_HAND_EYE_PARK), ("HORAUD", cv2.CALIB_HAND_EYE_HORAUD),
           ("ANDREFF", cv2.CALIB_HAND_EYE_ANDREFF), ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS))


def quat_to_R(q: list[float]) -> np.ndarray:
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def to_T(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def R_to_quat(R: np.ndarray) -> list[float]:
    tr = np.trace(R)
    if tr > 0:
        s = 0.5 / np.sqrt(tr + 1.0)
        q = [(R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s, 0.25 / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0, 0.0, 0.0, 0.0]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    return [float(v) for v in q]


def project(model: str, pts_cam: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Camera-frame 3D points to pixels."""
    z = np.zeros(3)
    if model == "fisheye":
        return cv2.fisheye.projectPoints(pts_cam.reshape(-1, 1, 3), z, z, K, D)[0].reshape(-1, 2)
    return cv2.projectPoints(pts_cam.reshape(-1, 1, 3), z, z, K, D)[0].reshape(-1, 2)


def rays(model: str, px: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Pixels to camera-frame ray directions (x, y, 1)."""
    p = px.reshape(-1, 1, 2).astype(np.float64)
    n = (cv2.fisheye.undistortPoints(p, K, D) if model == "fisheye" else cv2.undistortPoints(p, K, D)).reshape(-1, 2)
    return np.hstack([n, np.ones((len(n), 1))])


def pnp(model: str, obj: np.ndarray, img: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """camera_T_board for one view."""
    if model == "fisheye":
        und = cv2.fisheye.undistortPoints(img.reshape(-1, 1, 2).astype(np.float64), K, D, P=K)
        _, rv, tv = cv2.solvePnP(obj, und, K, None)
    else:
        _, rv, tv = cv2.solvePnP(obj, img, K, D)
    return to_T(cv2.Rodrigues(rv)[0], tv)


def linear_handeye(base_T_tcp: list, cam_T_board: list):
    """(method, median board spread in mm, tcp_T_camera) of the most self-consistent calibrateHandEye method."""
    best = None
    for name, method in METHODS:
        try:
            R, t = cv2.calibrateHandEye([T[:3, :3] for T in base_T_tcp], [T[:3, 3] for T in base_T_tcp],
                                        [T[:3, :3] for T in cam_T_board], [T[:3, 3] for T in cam_T_board], method=method)
        except cv2.error:
            continue
        T = to_T(R, t)
        boards = np.array([b @ T @ c for b, c in zip(base_T_tcp, cam_T_board)])[:, :3, 3]
        spread = float(np.median(np.linalg.norm(boards - np.median(boards, axis=0), axis=1)) * 1000)
        if best is None or spread < best[1]:
            best = (name, spread, T)
    return best


def refine(T0, base_T_tcp, obj_pts, img_pts, segments, K, D, model, fit_scale=True, start=None):
    """Least-squares fit of tcp_T_camera, one base_T_board per segment and (optionally) a board-scale factor, so every
    sample's corners reproject; intrinsics fixed. Returns (tcp_T_camera, {segment: base_T_board}, scale, per-sample RMS
    px, overall RMS px); the RMS values are 2-D distances per corner."""
    from scipy.optimize import least_squares

    segs = sorted(set(segments))
    if start is None:
        B0 = {s: base_T_tcp[segments.index(s)] @ T0 @ pnp(model, obj_pts[segments.index(s)],
                                                          img_pts[segments.index(s)], K, D) for s in segs}
        scale0 = 1.0
    else:
        B0, scale0 = start

    def pose(x):
        return to_T(cv2.Rodrigues(np.asarray(x[:3], float))[0], x[3:6])

    def vec(T):
        return np.concatenate([cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]])

    def unpack(x):
        Tc = pose(x[:6])
        B = {s: pose(x[6 + 6 * k:12 + 6 * k]) for k, s in enumerate(segs)}
        return Tc, B, (float(np.exp(x[-1])) if fit_scale else 1.0)

    def residuals(x):
        Tc, B, scale = unpack(x)
        out = []
        for btt, o, i, s in zip(base_T_tcp, obj_pts, img_pts, segments):
            cTb = np.linalg.inv(btt @ Tc) @ B[s]
            pc = (cTb[:3, :3] @ (scale * o.reshape(-1, 3)).T).T + cTb[:3, 3]
            out.append((project(model, pc, K, D) - i.reshape(-1, 2)).ravel())
        return np.concatenate(out)

    x0 = np.concatenate([vec(T0)] + [vec(B0[s]) for s in segs] + ([np.array([np.log(scale0)])] if fit_scale else []))
    sol = least_squares(residuals, x0, loss="huber", f_scale=2.0, x_scale="jac")
    Tc, B, scale = unpack(sol.x)
    r = residuals(sol.x).reshape(-1, 2)
    d = np.sqrt(np.sum(r ** 2, axis=1))
    per, k = [], 0
    for i in img_pts:
        n = len(i.reshape(-1, 2))
        per.append(float(np.sqrt(np.mean(d[k:k + n] ** 2))))
        k += n
    return Tc, B, scale, per, float(np.sqrt(np.mean(d ** 2)))


def plane_errors_mm(model, K, D, base_T_cam, B, scale, obj, img) -> np.ndarray:
    """Where each observed corner's ray meets the board plane vs where the corner is (mm): the error a table-plane
    localisation from this camera pose would make."""
    d = (base_T_cam[:3, :3] @ rays(model, img, K, D).T).T
    o = base_T_cam[:3, 3]
    n, p0 = B[:3, 2], B[:3, 3]
    t = ((p0 - o) @ n) / (d @ n)
    hit = o + d * t[:, None]
    true = (B[:3, :3] @ (scale * obj.reshape(-1, 3)).T).T + p0
    return np.linalg.norm(hit - true, axis=1) * 1000


def parse_segments(spec: str, numbers: list[int]) -> list[int]:
    seg_of = {}
    for k, part in enumerate(spec.split(",")):
        a, _, b = part.partition("-")
        for n in range(int(a), int(b or a) + 1):
            seg_of[n] = k
    missing = [n for n in numbers if n not in seg_of]
    if missing:
        sys.exit(f"--segments doesn't cover samples {missing}")
    return [seg_of[n] for n in numbers]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--model", choices=("fisheye", "rational", "auto"), default="fisheye",
                    help="lens model (auto: the lower RMS)")
    ap.add_argument("--no-handeye", action="store_true")
    ap.add_argument("--fixed-scale", action="store_true", help="trust calib_capture.BOARDS; don't fit a board scale")
    ap.add_argument("--segments", help="board positions by sample number, e.g. 0-4,5-24 (default: found automatically)")
    ap.add_argument("--min-segment", type=int, default=3,
                    help="consecutive misfitting samples needed to treat them as a moved board rather than outliers")
    ap.add_argument("--min-corners", type=int, default=10)
    ap.add_argument("--outlier-px", type=float, default=3.0,
                    help="a sample misfits when its reprojection RMS is above this and 3x the median")
    ap.add_argument("--loo", action="store_true", help="leave-one-out: predict each sample from the others")
    args = ap.parse_args()

    records = [json.loads(p.read_text()) for p in sorted(args.run.glob("sample_*.json"))]
    if not records:
        sys.exit(f"no samples in {args.run}")
    board_name = records[0]["board"]
    board = make_board(board_name)
    detector = cv2.aruco.CharucoDetector(board)

    obj_pts, img_pts, used = [], [], []
    size = None
    for r in records:
        bgr = cv2.imread(str(args.run / r["image"]))
        size = (bgr.shape[1], bgr.shape[0])
        _, n, corners, ids = detect(detector, bgr, board_name)
        if n < args.min_corners:
            continue
        o, i = board.matchImagePoints(corners, ids)
        obj_pts.append(o.astype(np.float32))
        img_pts.append(i.astype(np.float32))
        used.append(r)
    numbers = [int(Path(r["image"]).stem.split("_")[-1]) for r in used]
    square, marker = BOARDS[board_name]
    print(f"{len(used)} of {len(records)} samples usable ({board_name} board, {square * 1000:.2f} mm squares, "
          f"image {size[0]}x{size[1]})")
    if len(used) < 6:
        sys.exit("need at least 6 usable samples")

    # --- intrinsics
    rms_p, K_p, D_p, rv_p, tv_p = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=cv2.CALIB_RATIONAL_MODEL)
    print(f"rational: RMS {rms_p:.3f} px; fx {K_p[0, 0]:.1f} fy {K_p[1, 1]:.1f} cx {K_p[0, 2]:.1f} cy {K_p[1, 2]:.1f}")
    fisheye = None
    try:
        K0 = np.array([[size[0] / 2, 0, size[0] / 2], [0, size[0] / 2, size[1] / 2], [0, 0, 1]], float)
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-7)
        fisheye = cv2.fisheye.calibrate(
            [o.reshape(-1, 1, 3).astype(np.float64) for o in obj_pts],
            [i.reshape(-1, 1, 2).astype(np.float64) for i in img_pts], size, K0, np.zeros((4, 1)),
            flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS,
            criteria=crit)
        print(f"fisheye:  RMS {fisheye[0]:.3f} px; fx {fisheye[1][0, 0]:.1f} fy {fisheye[1][1, 1]:.1f} "
              f"cx {fisheye[1][0, 2]:.1f} cy {fisheye[1][1, 2]:.1f}")
    except cv2.error as e:
        print(f"fisheye model failed: {str(e).splitlines()[-1][:120]}")
    use_fisheye = fisheye is not None and (args.model == "fisheye" or (args.model == "auto" and fisheye[0] < rms_p))
    if args.model == "fisheye" and fisheye is None:
        print("falling back to the rational model")
    if use_fisheye:
        model, (rms, K, D, rvecs, tvecs) = "fisheye", fisheye
    else:
        model, rms, K, D, rvecs, tvecs = "pinhole_rational", rms_p, K_p, D_p, rv_p, tv_p
    print(f"-> using {model} (RMS {rms:.3f} px)")
    result = {"camera": used[0]["camera"], "board": board_name, "board_square_m": square, "board_marker_m": marker,
              "samples": len(used), "image_size": list(size), "model": model, "rms_px": float(rms),
              "K": K.tolist(), "D": np.ravel(D).tolist()}

    # --- hand-eye (camera on the tool): tcp_T_camera
    if not args.no_handeye:
        base_T_tcp = [to_T(quat_to_R(r["tcp_pose"][3:]), r["tcp_pose"][:3]) for r in used]
        cam_T_board = [to_T(cv2.Rodrigues(np.asarray(rv, float))[0], np.asarray(tv, float)) for rv, tv in zip(rvecs, tvecs)]
        lin = linear_handeye(base_T_tcp, cam_T_board)
        if lin is None:
            sys.exit("hand-eye: every calibrateHandEye method failed")
        print(f"linear hand-eye: {lin[0]} (median board spread {lin[1]:.1f} mm)")
        segment = parse_segments(args.segments, numbers) if args.segments else [0] * len(used)
        keep = list(range(len(used)))
        dropped: list[tuple[int, float]] = []
        while True:
            pick = lambda xs: [xs[i] for i in keep]  # noqa: E731
            Tc, B, scale, per, rms_he = refine(lin[2], pick(base_T_tcp), pick(obj_pts), pick(img_pts), pick(segment),
                                               K, D, model, fit_scale=not args.fixed_scale)
            limit = max(args.outlier_px, 3.0 * float(np.median(per)))
            bad = [k for k, e in enumerate(per) if e > limit]
            if not bad or len(keep) <= 8:
                break
            runs: list[list[int]] = []
            for k in bad:
                if runs and k == runs[-1][-1] + 1 and segment[keep[k]] == segment[keep[runs[-1][-1]]]:
                    runs[-1].append(k)
                else:
                    runs.append([k])
            run = max(runs, key=len)
            if not args.segments and len(run) >= args.min_segment and len(run) < len(keep) - 5:
                new = max(segment) + 1
                for k in run:
                    segment[keep[k]] = new
                print(f"   samples {numbers[keep[run[0]]]}-{numbers[keep[run[-1]]]} fit a different board position "
                      f"({min(per[k] for k in run):.1f}-{max(per[k] for k in run):.1f} px): the board was moved, so "
                      f"they get their own board pose")
                continue
            worst = max(bad, key=lambda k: per[k])
            dropped.append((numbers[keep[worst]], per[worst]))
            print(f"   dropping sample {numbers[keep[worst]]}: {per[worst]:.1f} px > {limit:.1f} px")
            del keep[worst]

        segs = [segment[i] for i in keep]
        # per-sample PnP (scaled board) vs the fitted board, and the optical axis direction
        dev = []
        for i, s in zip(keep, segs):
            cTb = pnp(model, scale * obj_pts[i], img_pts[i], K, D)
            dev.append(np.linalg.norm((base_T_tcp[i] @ Tc @ cTb)[:3, 3] - B[s][:3, 3]) * 1000)
        dev = np.array(dev)
        tilt = float(np.degrees(np.arccos(np.clip(Tc[2, 2], -1, 1))))
        print(f"-> hand-eye from {len(keep)} samples, {len(set(segs))} board position(s): RMS {rms_he:.2f} px per corner; "
              f"board scale {scale:.4f} ({square * scale * 1000:.2f} mm squares)")
        print(f"   tcp_T_camera t = {np.round(Tc[:3, 3] * 1000, 2).tolist()} mm, "
              f"q xyzw = {np.round(R_to_quat(Tc[:3, :3]), 5).tolist()}; optical axis {tilt:.1f} deg from tool z")
        print(f"   per-sample PnP board vs the fitted board: mean {dev.mean():.2f} mm, max {dev.max():.2f} mm")
        segments_out = []
        for s in sorted(set(segs)):
            members = [numbers[i] for i, si in zip(keep, segs) if si == s]
            yaw = float(np.degrees(np.arctan2(B[s][1, 0], B[s][0, 0])))
            print(f"   board position {s}: samples {members[0]}..{members[-1]} ({len(members)}), origin "
                  f"{np.round(B[s][:3, 3], 4).tolist()} m, yaw {yaw:.2f} deg")
            segments_out.append({"samples": members, "base_T_board": B[s].tolist()})
        print("   per-sample RMS (px): " + ", ".join(f"{numbers[i]}:{e:.2f}" for i, e in zip(keep, per)))
        flange_T_camera = to_T(np.eye(3), [0.0, 0.0, TCP_Z_M]) @ Tc
        he = {"method": f"{lin[0]} + joint reprojection fit (tcp_T_camera, board pose per segment, board scale)",
              "frame": f"tcp ({TCP_Z_M} m from the flange along tool z, no rotation: tool.yaml, checked against the joints)",
              "tcp_T_camera": Tc.tolist(), "translation_m": Tc[:3, 3].tolist(), "quaternion_xyzw": R_to_quat(Tc[:3, :3]),
              "flange_T_camera": flange_T_camera.tolist(),
              "optical_axis_from_tool_z_deg": tilt, "reprojection_rms_px": rms_he,
              "board_scale": scale, "board_square_m_fitted": square * scale, "segments": segments_out,
              "samples_used": [numbers[i] for i in keep],
              "per_sample_rms_px": {str(numbers[i]): e for i, e in zip(keep, per)},
              "dropped": [{"sample": n, "rms_px": e} for n, e in dropped],
              "pnp_board_deviation_mm": {"mean": float(dev.mean()), "max": float(dev.max())}}

        if args.loo:
            errs, pix = [], []
            for j in range(len(keep)):
                s = segs[j]
                if segs.count(s) < 3:
                    continue
                rest = keep[:j] + keep[j + 1:]
                pk = lambda xs: [xs[i] for i in rest]  # noqa: E731
                Tl, Bl, sl, _, _ = refine(Tc, pk(base_T_tcp), pk(obj_pts), pk(img_pts), [segment[i] for i in rest],
                                          K, D, model, fit_scale=not args.fixed_scale, start=(B, scale))
                i = keep[j]
                base_T_cam = base_T_tcp[i] @ Tl
                errs.append(plane_errors_mm(model, K, D, base_T_cam, Bl[s], sl, obj_pts[i], img_pts[i]))
                cTb = np.linalg.inv(base_T_cam) @ Bl[s]
                pc = (cTb[:3, :3] @ (sl * obj_pts[i].reshape(-1, 3)).T).T + cTb[:3, 3]
                pix.append(np.linalg.norm(project(model, pc, K, D) - img_pts[i].reshape(-1, 2), axis=1))
            e, p = np.concatenate(errs), np.concatenate(pix)
            print(f"   leave-one-out over {len(errs)} samples: in the board plane {np.sqrt(np.mean(e ** 2)):.2f} mm RMS, "
                  f"median {np.median(e):.2f}, max {e.max():.2f} mm ({np.mean(e < 1.0) * 100:.0f}% of corners < 1 mm); "
                  f"image {np.sqrt(np.mean(p ** 2)):.2f} px RMS")
            he["leave_one_out"] = {"samples": len(errs), "plane_rms_mm": float(np.sqrt(np.mean(e ** 2))),
                                   "plane_median_mm": float(np.median(e)), "plane_max_mm": float(e.max()),
                                   "pixel_rms": float(np.sqrt(np.mean(p ** 2)))}
        result["hand_eye"] = he
    (args.run / "result.json").write_text(json.dumps(result, indent=1))
    print(f"wrote {args.run / 'result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
