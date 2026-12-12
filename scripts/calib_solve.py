"""Solve a camera's intrinsics and, for a wrist camera, its pose on the tool (hand-eye), from calib_capture.py samples.

    python scripts/calib_solve.py data/calibration/cam2_run1                  # wrist camera: intrinsics + tcp_T_camera
    python scripts/calib_solve.py data/calibration/cam2_run1 --no-handeye     # intrinsics only

Fits a pinhole model with OpenCV's rational distortion (k1..k6, p1, p2: copes with wide-angle lenses) and the fisheye
model, keeps the one with the lower reprojection error, then runs cv2.calibrateHandEye with every method and keeps the
one whose board pose in the robot base frame is most consistent across samples (the board didn't move, so a good
hand-eye result puts it in the same place every time). Writes <dir>/result.json and prints a summary.

tcp_T_camera is relative to the cell's TCP (tool.yaml: 0.240 m from the flange along z), because the samples' poses are
state()["tcp_pose"].
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calib_capture import detect, make_board  # noqa: E402


def quat_to_R(q: list[float]) -> np.ndarray:
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def to_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def R_to_quat(R: np.ndarray) -> list[float]:
    q = np.empty(4)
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


def refine(T0, used, obj_pts, img_pts, K, D, model, R_g2b, t_g2b):
    """Jointly fit tcp_T_camera and base_T_board (12 numbers) so every sample's corners reproject well, with the
    intrinsics fixed: the board didn't move, so one board pose must explain every image."""
    from scipy.optimize import least_squares

    base_T_tcp = [to_T(R, t) for R, t in zip(R_g2b, t_g2b)]
    # starting board pose: average of the linear solution's per-sample estimates (first sample's is fine)
    ok, rv, tv = cv2.solvePnP(obj_pts[0], img_pts[0], K, None if model == "fisheye" else D)
    if model == "fisheye":
        und = cv2.fisheye.undistortPoints(img_pts[0].reshape(-1, 1, 2).astype(np.float64), K, D, P=K)
        ok, rv, tv = cv2.solvePnP(obj_pts[0], und, K, None)
    B0 = base_T_tcp[0] @ T0 @ to_T(cv2.Rodrigues(rv)[0], tv)

    def unpack(x):
        return to_T(cv2.Rodrigues(x[:3])[0], x[3:6]), to_T(cv2.Rodrigues(x[6:9])[0], x[9:12])

    def residuals(x):
        Tc, B = unpack(x)
        out = []
        for btt, o, i in zip(base_T_tcp, obj_pts, img_pts):
            cam_T_board = np.linalg.inv(btt @ Tc) @ B
            pc = (cam_T_board[:3, :3] @ o.reshape(-1, 3).T).T + cam_T_board[:3, 3]
            out.append((project(model, pc, K, D) - i.reshape(-1, 2)).ravel())
        return np.concatenate(out)

    x0 = np.concatenate([cv2.Rodrigues(T0[:3, :3])[0].ravel(), T0[:3, 3], cv2.Rodrigues(B0[:3, :3])[0].ravel(), B0[:3, 3]])
    sol = least_squares(residuals, x0, loss="huber", f_scale=2.0, x_scale="jac")
    Tc, B = unpack(sol.x)
    r = residuals(sol.x)
    per, k = [], 0
    for i in img_pts:
        n = 2 * len(i.reshape(-1, 2))
        per.append(float(np.sqrt(np.mean(r[k:k + n] ** 2))))
        k += n
    return Tc, B, per, float(np.sqrt(np.mean(r ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--no-handeye", action="store_true")
    ap.add_argument("--min-corners", type=int, default=10)
    ap.add_argument("--outlier-px", type=float, default=8.0,
                    help="drop a sample from the hand-eye fit when its reprojection RMS is above this and 3x the median")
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
    print(f"{len(used)} of {len(records)} samples usable ({board_name} board, image {size[0]}x{size[1]})")
    if len(used) < 6:
        sys.exit("need at least 6 usable samples")

    # --- intrinsics: rational pinhole vs fisheye
    flags = cv2.CALIB_RATIONAL_MODEL
    rms_p, K_p, D_p, rv_p, tv_p = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=flags)
    fisheye = None
    try:
        K0 = np.array([[size[0] / 2, 0, size[0] / 2], [0, size[0] / 2, size[1] / 2], [0, 0, 1]], float)
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-7)
        rms_f, K_f, D_f, rv_f, tv_f = cv2.fisheye.calibrate(
            [o.reshape(-1, 1, 3).astype(np.float64) for o in obj_pts],
            [i.reshape(-1, 1, 2).astype(np.float64) for i in img_pts], size, K0, np.zeros((4, 1)),
            flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW | cv2.fisheye.CALIB_USE_INTRINSIC_GUESS,
            criteria=crit)
        fisheye = (rms_f, K_f, D_f, rv_f, tv_f)
    except cv2.error as e:
        print(f"fisheye model failed: {str(e).splitlines()[-1][:120]}")
    print(f"pinhole+rational: RMS {rms_p:.3f} px; fx {K_p[0,0]:.1f} fy {K_p[1,1]:.1f} cx {K_p[0,2]:.1f} cy {K_p[1,2]:.1f}")
    if fisheye:
        print(f"fisheye:          RMS {fisheye[0]:.3f} px; fx {fisheye[1][0,0]:.1f} fy {fisheye[1][1,1]:.1f} "
              f"cx {fisheye[1][0,2]:.1f} cy {fisheye[1][1,2]:.1f}")
    if fisheye and fisheye[0] < rms_p:
        model, rms, K, D, rvecs, tvecs = "fisheye", *fisheye
    else:
        model, rms, K, D, rvecs, tvecs = "pinhole_rational", rms_p, K_p, D_p, rv_p, tv_p
    print(f"-> using {model} (RMS {rms:.3f} px)")
    result = {"camera": used[0]["camera"], "board": board_name, "samples": len(used), "image_size": list(size),
              "model": model, "rms_px": float(rms), "K": K.tolist(), "D": np.ravel(D).tolist()}

    # --- hand-eye (camera on the tool): tcp_T_camera
    if not args.no_handeye:
        R_g2b_all = [quat_to_R(r["tcp_pose"][3:]) for r in used]
        t_g2b_all = [np.array(r["tcp_pose"][:3]) for r in used]
        R_t2c_all = [cv2.Rodrigues(np.asarray(v, float))[0] for v in rvecs]
        t_t2c_all = [np.asarray(v, float).ravel() for v in tvecs]
        keep = list(range(len(used)))
        dropped: list[tuple[int, float]] = []
        while True:
            R_g2b = [R_g2b_all[i] for i in keep]
            t_g2b = [t_g2b_all[i] for i in keep]
            R_t2c = [R_t2c_all[i] for i in keep]
            t_t2c = [t_t2c_all[i] for i in keep]
            best = None
            for name, method in (("TSAI", cv2.CALIB_HAND_EYE_TSAI), ("PARK", cv2.CALIB_HAND_EYE_PARK),
                                 ("HORAUD", cv2.CALIB_HAND_EYE_HORAUD), ("ANDREFF", cv2.CALIB_HAND_EYE_ANDREFF),
                                 ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS)):
                try:
                    R_c2g, t_c2g = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=method)
                except cv2.error:
                    continue
                T_c2g = to_T(R_c2g, t_c2g)
                boards = np.array([to_T(Rg, tg) @ T_c2g @ to_T(Rt, tt) for Rg, tg, Rt, tt in zip(R_g2b, t_g2b, R_t2c, t_t2c)])
                spread_mm = float(np.linalg.norm(boards[:, :3, 3] - boards[:, :3, 3].mean(0), axis=1).mean() * 1000)
                if best is None or spread_mm < best[1]:
                    best = (name, spread_mm, T_c2g)
            if best is None:
                print("hand-eye: every method failed")
                break
            name, spread_mm, T = best
            T_ref, b2base, per_sample, rms_ref = refine(
                T, [used[i] for i in keep], [obj_pts[i] for i in keep], [img_pts[i] for i in keep], K, D, model,
                R_g2b, t_g2b)
            median = float(np.median(per_sample))
            limit = max(args.outlier_px, 3.0 * median)
            worst = int(np.argmax(per_sample))
            if per_sample[worst] > limit and len(keep) > 8:
                dropped.append((keep[worst], per_sample[worst]))
                print(f"   dropping sample {keep[worst]}: {per_sample[worst]:.1f} px > {limit:.1f} px "
                      f"(the board or the arm moved for it?)")
                del keep[worst]
                continue
            break
        if best is not None:
            boards = np.array([to_T(Rg, tg) @ T_ref @ to_T(Rt, tt) for Rg, tg, Rt, tt in zip(R_g2b, t_g2b, R_t2c, t_t2c)])
            dev = np.linalg.norm(boards[:, :3, 3] - b2base[:3, 3], axis=1) * 1000
            print(f"-> hand-eye from {len(keep)} samples (linear {name}, then all corners reprojected through one "
                  f"tcp_T_camera and one fixed board): RMS {rms_ref:.2f} px")
            print(f"   tcp_T_camera t = {np.round(T_ref[:3, 3] * 1000, 1).tolist()} mm, "
                  f"q = {np.round(R_to_quat(T_ref[:3, :3]), 4).tolist()}")
            print(f"   per-sample PnP board vs the fitted board: mean {dev.mean():.1f} mm, max {dev.max():.1f} mm; "
                  f"board origin in base {np.round(b2base[:3, 3], 3).tolist()} m")
            print("   per-sample RMS (px): " + ", ".join(f"{i}:{e:.1f}" for i, e in zip(keep, per_sample)))
            result["hand_eye"] = {"method": f"{name} + joint reprojection refinement",
                                  "frame": "tcp (tool.yaml: 0.240 m from the flange)",
                                  "tcp_T_camera": T_ref.tolist(), "translation_m": T_ref[:3, 3].tolist(),
                                  "quaternion_xyzw": R_to_quat(T_ref[:3, :3]),
                                  "reprojection_rms_px": rms_ref, "samples_used": keep,
                                  "per_sample_rms_px": dict(zip(map(str, keep), per_sample)),
                                  "dropped": [{"sample": i, "rms_px": e} for i, e in dropped],
                                  "board_in_base": b2base.tolist(),
                                  "board_deviation_mm": {"mean": float(dev.mean()), "max": float(dev.max())}}
    (args.run / "result.json").write_text(json.dumps(result, indent=1))
    print(f"wrote {args.run / 'result.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
