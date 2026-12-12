"""Measure the table plane or the source bin's floor from wrist-camera (cam2) photos of the big ChArUco board.
Never moves the arm or the gripper.

Lay the big board flat (tape its corners) where cam2 sees it with the arm still (e.g. at home). Each Enter takes one
photo, finds the board, and puts its corners in the robot base frame through cam2's calibration
(config/calibration/cam2.json: fisheye intrinsics + tcp_T_camera) and the arm's TCP pose at that moment. Move the board
to 2-3 spots across the work area between photos so the tilt is known; q fits a plane through all the corners and
writes it to config/floor.json under the same keys scripts/touch_off.py uses (table: table_plane_abc / table_z_m;
bin: plane_abc / bin_floor_z_m), so the other keys there are kept.

    python scripts/board_plane.py table          # the board on the table, 2-3 spots
    python scripts/board_plane.py bin            # the board flat on the source bin's floor (its back half)
    python scripts/board_plane.py check data/calibration/cam2_run1   # offline: one photo vs the full calibration fit

One photo's board pose agreed with the 25-photo calibration fit to 0.4 mm on average (1.3 mm worst) on 2026-12-12.
Only the big board (28.28 mm squares). Needs CELL_* in .env for table/bin.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from calib_capture import detect, make_board  # noqa: E402

CALIB = ROOT / "config" / "calibration" / "cam2.json"
FLOOR = ROOT / "config" / "floor.json"
MIN_CORNERS = 12
MAX_RMS_PX = 1.5
VALID_RADIUS_PX = 900.0  # at 2048 wide: where cam2's calibration was validated (cam2.json _about)
STILL_M = 0.0003


def quat_to_R(q) -> np.ndarray:
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_to_T(p) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_R(p[3:7])
    T[:3, 3] = p[:3]
    return T


def load_calib() -> dict:
    c = json.loads(CALIB.read_text(encoding="utf-8"))
    if c.get("model") != "fisheye" or c.get("board") != "big":
        raise SystemExit(f"{CALIB}: expected the fisheye model calibrated on the big board")
    return {"K": np.array(c["K"], float), "D": np.array(c["D"], float).reshape(4, 1),
            "size": tuple(c["image_size"]), "tcp_T_cam": np.array(c["hand_eye"]["tcp_T_camera"], float)}


def scaled_K(K: np.ndarray, calib_w: int, w: int) -> np.ndarray:
    s = calib_w / w  # cam2.json _about: fx/s, fy/s, c' = (c + 0.5)/s - 0.5
    K2 = K.copy()
    K2[0, 0], K2[1, 1] = K[0, 0] / s, K[1, 1] / s
    K2[0, 2], K2[1, 2] = (K[0, 2] + 0.5) / s - 0.5, (K[1, 2] + 0.5) / s - 0.5
    return K2


def board_in_base(bgr: np.ndarray, tcp_pose, cal: dict, board) -> dict:
    """The board's detected inner corners in the base frame, from one photo and the TCP pose it was taken at."""
    h, w = bgr.shape[:2]
    K = scaled_K(cal["K"], cal["size"][0], w)
    detector = cv2.aruco.CharucoDetector(board)
    n_markers, n_corners, corners, ids = detect(detector, bgr, "big")
    if n_corners < MIN_CORNERS:
        return {"ok": False, "why": f"board not found well enough: {n_markers} markers, {n_corners} corners "
                                    f"(need {MIN_CORNERS})"}
    obj = board.getChessboardCorners()[ids.ravel()].astype(np.float64)
    img = corners.reshape(-1, 2).astype(np.float64)
    und = cv2.fisheye.undistortPoints(img.reshape(-1, 1, 2), K, cal["D"], P=K).reshape(-1, 2)
    ok, rv, tv = cv2.solvePnP(obj, und, K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return {"ok": False, "why": "solvePnP failed"}
    rv, tv = cv2.solvePnPRefineLM(obj, und, K, None, rv, tv)
    proj = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rv, tv, K, cal["D"])[0].reshape(-1, 2)
    rms = float(np.sqrt(((proj - img) ** 2).sum(axis=1).mean()))
    R, _ = cv2.Rodrigues(rv)
    cam_T_board = np.eye(4)
    cam_T_board[:3, :3], cam_T_board[:3, 3] = R, tv.ravel()
    base_T_board = pose_to_T(tcp_pose) @ cal["tcp_T_cam"] @ cam_T_board
    pts = (base_T_board @ np.c_[obj, np.ones(len(obj))].T).T[:, :3]
    r = np.linalg.norm(img - K[:2, 2], axis=1).max() * (cal["size"][0] / w)
    normal = base_T_board[:3, 2]
    tilt = math.degrees(math.acos(min(1.0, abs(normal[2]))))
    return {"ok": True, "points": pts, "rms_px": rms, "corners": n_corners, "max_radius_px": float(r),
            "tilt_deg": tilt, "base_T_board": base_T_board, "centre": pts.mean(axis=0)}


def fit_plane(P: np.ndarray):
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    abc, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    return abc.tolist(), P[:, 2] - A @ abc


def check(folder: Path) -> int:
    """Offline: each calibration photo alone vs the full fit's board pose (cam2.json hand_eye.segments)."""
    cal, board = load_calib(), make_board("big")
    he = json.loads(CALIB.read_text(encoding="utf-8"))["hand_eye"]
    seg_of = {i: np.array(s["base_T_board"], float) for s in he["segments"] for i in s["samples"]}
    devs, zs = [], []
    for js in sorted(folder.glob("sample_*.json")):
        rec = json.loads(js.read_text())
        i = int(js.stem.split("_")[1])
        r = board_in_base(cv2.imread(str(folder / rec["image"])), rec["tcp_pose"], cal, board)
        if not r["ok"] or i not in seg_of:
            print(f"{js.stem}: {r.get('why', 'no fitted segment')}")
            continue
        B = seg_of[i]
        obj = board.getChessboardCorners().astype(np.float64)
        ref = (B @ np.c_[obj, np.ones(len(obj))].T).T[:, :3]
        mine = (r["base_T_board"] @ np.c_[obj, np.ones(len(obj))].T).T[:, :3]
        d = np.linalg.norm(mine - ref, axis=1)
        dz = (mine[:, 2] - ref[:, 2])
        devs.append(d.max())
        zs.append(mine[:, 2].mean())
        print(f"{js.stem}: {r['corners']:2d} corners, rms {r['rms_px']:.2f} px, r<= {r['max_radius_px']:.0f} px: "
              f"vs fit max {d.max() * 1000:.2f} mm, mean dz {dz.mean() * 1000:+.2f} mm, board z {mine[:, 2].mean() * 1000:+.2f} mm")
    if not devs:
        print("no usable samples")
        return 1
    print(f"\n{len(devs)} photos: max deviation per photo mean {np.mean(devs) * 1000:.2f} mm, worst {np.max(devs) * 1000:.2f} mm; "
          f"board z {np.mean(zs) * 1000:+.2f} mm (spread {np.ptp(zs) * 1000:.2f} mm)")
    return 0


def measure(kind: str) -> int:
    sys.path.insert(0, str(ROOT))
    from forgis.cell import connect
    cal, board = load_calib(), make_board("big")
    cell = connect(timeout_s=20.0)
    where = ("flat on the TABLE, taped, where cam2 sees it; between photos move it to 2-3 spots across the work area "
             "(left of the kit box, near the source bin, right of the reject box)" if kind == "table"
             else "flat on the source bin's FLOOR, in its back half (the fingers hide the front of the image)")
    print(f"Put the big board {where}. Keep the arm still. Enter = photo, q = fit and save.")
    shots = []
    while True:
        a = input(f"photo {len(shots) + 1}: Enter / q > ").strip().lower()
        if a == "q":
            break
        s0 = cell.state()
        if s0["mode"] not in ("ready", "freedrive") or s0.get("moving"):
            print(f"  the arm is {s0['mode']!r}{' and moving' if s0.get('moving') else ''}: hold it still and retry")
            continue
        t0 = time.time()
        jpeg = cell.image("cam2")
        s1 = cell.state()
        moved = np.linalg.norm(np.subtract(s1["tcp_pose"][:3], s0["tcp_pose"][:3]))
        if moved > STILL_M:
            print(f"  the arm moved {moved * 1000:.1f} mm during the photo: retry")
            continue
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        r = board_in_base(bgr, s0["tcp_pose"], cal, board)
        if not r["ok"]:
            print("  " + r["why"] + ": move the board into the camera's view (check the dashboard's cam2)")
            continue
        warn = []
        if r["corners"] < 18:
            warn.append(f"only {r['corners']} of 24 corners seen (partly hidden or at the edge): single photos with "
                        f"few corners were up to 1.75 mm off in the check; show the whole board")
        if r["rms_px"] > MAX_RMS_PX:
            warn.append(f"reprojection {r['rms_px']:.2f} px is high (board not flat? blurred?)")
        if r["max_radius_px"] > VALID_RADIUS_PX:
            warn.append(f"board reaches {r['max_radius_px']:.0f} px from the image centre, beyond the validated "
                        f"{VALID_RADIUS_PX:.0f}: move it nearer the middle")
        c = r["centre"]
        print(f"  {r['corners']} corners, rms {r['rms_px']:.2f} px, {time.time() - t0:.1f} s; board centre "
              f"({c[0] * 1000:.0f}, {c[1] * 1000:.0f}, {c[2] * 1000:+.1f}) mm, board tilt {r['tilt_deg']:.2f} deg"
              + "".join(f"\n  WARNING: {w}" for w in warn))
        if warn and input("  keep it anyway? [y/N] ").strip().lower() != "y":
            continue
        cv2.imwrite(str(ROOT / "data" / f"board_{kind}_{len(shots) + 1}.jpg"), bgr)
        shots.append({"tcp_pose": s0["tcp_pose"], "rms_px": r["rms_px"], "corners": r["corners"],
                      "centre_m": [round(v, 5) for v in c.tolist()], "points": r["points"]})
    if not shots:
        print("nothing measured: floor.json unchanged")
        return 1
    P = np.vstack([s["points"] for s in shots])
    abc, res = fit_plane(P)
    tilt = math.degrees(math.atan(math.hypot(abc[0], abc[1])))
    span = np.ptp(P[:, :2], axis=0)
    print(f"\nplane z = {abc[0]:+.5f} x {abc[1]:+.5f} y {abc[2]:+.5f}; tilt {tilt:.2f} deg; mean z "
          f"{P[:, 2].mean() * 1000:+.1f} mm; residual RMS {np.sqrt((res ** 2).mean()) * 1000:.2f} mm, max "
          f"{np.abs(res).max() * 1000:.2f} mm; span {span[0] * 100:.0f} x {span[1] * 100:.0f} cm, {len(shots)} photo(s)")
    if kind == "table" and span.min() < 0.15:
        print("WARNING: the board spots span < 15 cm in one direction, so the table's tilt is poorly known: add a "
              "photo with the board further away in that direction")
    if np.abs(res).max() > 0.002:
        print("WARNING: corners up to > 2 mm off one plane: a board not lying flat, or the table isn't flat")
    if input("save to config/floor.json? [y/N] ").strip().lower() != "y":
        print("not saved")
        return 1
    data = json.loads(FLOOR.read_text(encoding="utf-8")) if FLOOR.is_file() else {}
    rec = {"measured": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "method": "charuco board photos (scripts/board_plane.py)",
           "photos": [{k: v for k, v in s.items() if k != "points"} for s in shots],
           "points": [[round(v, 5) for v in p] for p in P.tolist()],
           "residual_mm": [round(v * 1000, 2) for v in res.tolist()], "tilt_deg": round(tilt, 3)}
    if kind == "table":
        data["table_plane_abc"], data["table_z_m"], data["table"] = abc, float(P[:, 2].mean()), rec
    else:
        data["plane_abc"], data["bin_floor_z_m"], data["bin_floor"] = abc, float(P[:, 2].mean()), rec
    data["_about"] = ("Planes z = a*x + b*y + c (m, robot base frame), heights of the SURFACES themselves (the "
                      "board's top face), not of the TCP: the pink fingertips end 32 mm below the TCP "
                      "(forgis/tool.py). plane_abc / bin_floor_z_m: the source bin's floor; table_plane_abc / "
                      "table_z_m: the table top (scripts/board_plane.py, cam2 photos of the ChArUco board); "
                      "source_bin: by scripts/touch_off.py rim. Redo after moving the table or a bin.")
    FLOOR.parent.mkdir(parents=True, exist_ok=True)
    tmp = FLOOR.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    tmp.replace(FLOOR)
    print(f"saved {FLOOR.relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["table", "bin", "check"])
    ap.add_argument("folder", nargs="?", default=str(ROOT / "data" / "calibration" / "cam2_run1"))
    args = ap.parse_args()
    if args.what == "check":
        return check(Path(args.folder))
    return measure(args.what)


if __name__ == "__main__":
    raise SystemExit(main())
