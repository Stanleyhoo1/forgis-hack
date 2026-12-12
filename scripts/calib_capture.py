"""Collect camera-calibration samples while someone poses the arm by hand (freedrive). Never moves the arm.

Every time the arm has been still for --still-s seconds at a pose new enough (--min-move-m / --min-turn-deg from every
sample so far), it grabs one image, looks for the ChArUco board, and keeps the sample (image + the arm's state) when
at least --min-corners corners are found. Every attempt is logged to <out>/log.txt.

    python scripts/calib_capture.py --camera cam2 --board big --out data/calibration/cam2_run1
    python scripts/calib_capture.py --camera cam1 --board small --out data/calibration/cam1_run1 --minutes 20

Boards: 5x7 ChArUco, DICT_4X4_50. Their labels (and cells/UR12e_2/calibration.yaml) say big = 30 mm squares / 22 mm
markers and small = 13.2 / 9.9 mm, but ours are printed at about 94.3 %: BOARDS below holds the real sizes. Needs CELL_*
in .env, cell-api[images] and python-dotenv.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from cell_api import Cell, CellError
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
# (square, marker) in metres. Both printed boards are smaller than their labels (30/22 and 13.2/9.9 mm), by the same
# ~94.3 % (most likely "fit to page"), measured 2026-12-12: the cam2 hand-eye fit puts the big board at scale
# 0.9428 +- 0.0006 (28.28 mm squares; a ruler gave about 140 mm across 5 squares), and a ruler gave about 62 mm across 5
# squares of the small one (12.44 mm at the same scale). calib_solve.py also fits a scale factor, which should come out
# near 1.000 with these sizes. The big board is loose paper lying on the table (its fitted top, z ~ +3.5 mm in the base
# frame at calibration time, was the table surface; the table was lowered later on 2026-12-12 and is now at about
# z -0.019: scripts/board_plane.py, config/floor.json); the small one is taped to cardboard, so its surface is ~3.7 mm
# higher (image estimate).
BOARDS = {"big": (0.02828, 0.02074), "small": (0.01244, 0.00933)}


def make_board(name: str) -> cv2.aruco.CharucoBoard:
    square, marker = BOARDS[name]
    return cv2.aruco.CharucoBoard((5, 7), square, marker, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))


def board_markers(gray: np.ndarray, board_name: str) -> tuple[tuple, np.ndarray | None]:
    """The board's markers only. Both printed boards use ids 0..16, so with both in view each id shows twice: keep the
    larger copy for the big board and the smaller for the small one, then drop markers whose size is far from the
    rest (the other board's, when only one copy of an id is visible)."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters()).detectMarkers(gray)
    if ids is None:
        return (), None
    side = [float(np.mean(np.linalg.norm(c.reshape(4, 2) - np.roll(c.reshape(4, 2), 1, 0), axis=1))) for c in corners]
    pick: dict[int, int] = {}
    for i, marker_id in enumerate(ids.ravel().tolist()):
        j = pick.get(marker_id)
        if j is None or (side[i] > side[j]) == (board_name == "big"):
            pick[marker_id] = i
    keep = list(pick.values())
    median = float(np.median([side[i] for i in keep]))
    keep = [i for i in keep if 0.6 * median <= side[i] <= 1.6 * median]
    return tuple(corners[i] for i in keep), ids[keep]


def detect(detector: cv2.aruco.CharucoDetector, bgr: np.ndarray, board_name: str = "big"
           ) -> tuple[int, int, np.ndarray | None, np.ndarray | None]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    marker_corners, marker_ids = board_markers(gray, board_name)
    if marker_ids is None or len(marker_ids) == 0:
        return 0, 0, None, None
    corners, ids, _, _ = detector.detectBoard(gray, markerCorners=marker_corners, markerIds=marker_ids)
    return len(marker_ids), (0 if ids is None else len(ids)), corners, ids


def rot_angle_deg(q1: list[float], q2: list[float]) -> float:
    """Angle between two unit quaternions [qx, qy, qz, qw]."""
    d = abs(float(np.dot(q1, q2)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--camera", default="cam2")
    ap.add_argument("--board", choices=sorted(BOARDS), default="big")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-corners", type=int, default=10)
    ap.add_argument("--still-s", type=float, default=1.0)
    ap.add_argument("--min-move-m", type=float, default=0.03)
    ap.add_argument("--min-turn-deg", type=float, default=7.0)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--target", type=int, default=25, help="stop after this many samples")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    cell = Cell(os.environ["CELL_HOST"], os.environ["CELL_TOKEN"], port=int(os.environ.get("CELL_PORT", 5560)),
                timeout_s=15.0)
    detector = cv2.aruco.CharucoDetector(make_board(args.board))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a", buffering=1)

    def say(text: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {text}"
        print(line, flush=True)
        log.write(line + "\n")

    samples = sorted(out.glob("sample_*.json"))
    kept = [json.loads(p.read_text()) for p in samples]
    say(f"start: camera {args.camera}, board {args.board}, {len(kept)} samples already in {out}")
    still_since, last_pose = None, None
    end = time.time() + args.minutes * 60
    while time.time() < end and len([k for k in kept if "image" in k]) < args.target:
        try:
            s = cell.state()
        except CellError as e:
            say(f"state: {e}")
            time.sleep(1.0)
            continue
        moving = max(abs(v) for v in s["velocity"]) > 0.004
        pose = s["tcp_pose"]
        if moving or last_pose is None or np.linalg.norm(np.subtract(pose[:3], last_pose[:3])) > 0.002:
            still_since = None if moving else (still_since or time.time())
            last_pose = pose
            time.sleep(0.2)
            continue
        still_since = still_since or time.time()
        if time.time() - still_since < args.still_s:
            time.sleep(0.2)
            continue
        novel = all(
            np.linalg.norm(np.subtract(pose[:3], k["tcp_pose"][:3])) >= args.min_move_m
            or rot_angle_deg(pose[3:], k["tcp_pose"][3:]) >= args.min_turn_deg
            for k in kept
        )
        if not novel:
            time.sleep(0.3)
            continue
        try:
            jpeg = cell.image(args.camera)
        except CellError as e:
            say(f"image: {e}")
            time.sleep(1.0)
            continue
        after = cell.state()
        if np.linalg.norm(np.subtract(after["tcp_pose"][:3], pose[:3])) > 0.002:
            say("moved while the image was taken: skipped")
            continue
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        n_markers, n_corners, _, _ = detect(detector, bgr, args.board)
        saturated = float((bgr.max(axis=2) >= 250).mean())
        xyz = [round(v, 3) for v in pose[:3]]
        if n_corners < args.min_corners:
            say(f"pose {xyz}: {n_markers} markers, {n_corners} corners (< {args.min_corners}), "
                f"{saturated:.0%} saturated: not kept")
            kept_probe = {"tcp_pose": pose}  # don't retry this same pose
            kept.append(kept_probe)
            continue
        i = len([k for k in kept if "image" in k])
        name = f"sample_{i:03d}"
        (out / f"{name}.jpg").write_bytes(jpeg)
        record = {"image": f"{name}.jpg", "camera": args.camera, "board": args.board, "tcp_pose": pose,
                  "joints": s["position"], "state_stamp": s["stamp"], "markers": n_markers, "corners": n_corners,
                  "image_size": [bgr.shape[1], bgr.shape[0]]}
        (out / f"{name}.json").write_text(json.dumps(record, indent=1))
        kept.append(record)
        n_good = len([k for k in kept if "image" in k])
        say(f"KEPT {name}: pose {xyz}, {n_markers} markers, {n_corners} corners, {saturated:.0%} saturated "
            f"({n_good}/{args.target})")
    n_good = len([k for k in kept if "image" in k])
    say(f"done: {n_good} samples in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
