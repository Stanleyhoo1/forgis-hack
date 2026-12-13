"""Overhead 'bin view': every block in one cam2 photo from the check pose, labelled colour + side up (+ the close-up
verdict if this run's kit_run.log already inspected it there). Offline: uses a saved empty_ref_*.jpg.

    python scripts/detector/bin_view.py [photo.jpg] [--frames data/pickrim_bench] [--log kit_run.log] [--out data/detector/bin_view]
"""
import argparse
import contextlib
import io
import math
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = Path(os.environ.get("DETECTOR_DATA") or (REPO_ROOT / "data" / "detector"))
DEFAULT_FRAMES_DIR = Path(
    os.environ.get("DETECTOR_FRAMES") or os.environ.get("FLIP_OUT") or (REPO_ROOT / "data" / "pickrim_bench")
)


def load_bench():
    """Import scripts/pickrim_bench.py cleanly from any working directory."""
    for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pickrim_bench as pb

    return pb


def build_parser():
    default_frames = os.environ.get("DETECTOR_FRAMES") or os.environ.get("FLIP_OUT") or str(DEFAULT_FRAMES_DIR)
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", nargs="?")
    ap.add_argument("--frames", default=default_frames,
                    help="Directory containing empty_ref_*.jpg photos (default: $DETECTOR_FRAMES / $FLIP_OUT / data/pickrim_bench)")
    ap.add_argument("--log", default=None,
                    help="Optional bench kit_run.log path (default: $DETECTOR_LOG or <frames>/kit_run.log)")
    ap.add_argument("--out", default=None,
                    help="Output directory or image path (default: $DETECTOR_BIN_VIEW_OUT or $DETECTOR_DATA/bin_view)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    pb = load_bench()

    frames_dir = a.frames
    log_path = a.log or os.environ.get("DETECTOR_LOG") or os.path.join(frames_dir, "kit_run.log")
    default_data = os.environ.get("DETECTOR_DATA") or str(DEFAULT_DATA_DIR)
    out_arg = a.out or os.environ.get("DETECTOR_BIN_VIEW_OUT") or os.path.join(default_data, "bin_view")
    if a.photo:
        photo = a.photo
    else:
        refs = sorted(f for f in os.listdir(frames_dir) if f.startswith("empty_ref_"))
        if not refs:
            raise FileNotFoundError(f"no empty_ref_* photos found in {frames_dir}")
        photo = os.path.join(frames_dir, refs[-1])
    runner = pb.FallbackPolicyRunner(cell=None, dry_run_motions=True)
    runner.finger_pad_margin_m = 0.010
    runner._orig_wall_check = runner.check_bin_wall_clearance
    runner.check_bin_wall_clearance = lambda *x, **k: pb.height_aware_clearance(runner, *x, **k)
    pose, qv = pb.check_pose()

    class C:
        def state(self):
            return {"tcp_pose": [*pose, *qv], "position": [0, 0, 0, 0, 0, math.radians(-35)]}

    with open(photo, "rb") as fp:
        jpeg = fp.read()
    pb.BIN_POINTS = pb.block_floor_points(jpeg, runner, [*pose, *qv])
    with contextlib.redirect_stdout(io.StringIO()):
        ranked, parts = pb.survey2(C(), runner, "any", jpeg)
    sb = runner.floor.source_bin
    parts = [p for p in parts if sb.x_min - 0.01 < p["c"][0] < sb.x_max + 0.01 and sb.y_min - 0.01 < p["c"][1] < sb.y_max + 0.01]

    # close-up verdicts from the log (last one per spot)
    seen = []
    if os.path.exists(log_path):
        tgt = None
        with open(log_path) as lf:
            for l in lf:
                m = re.search(r"target: (\w+) block at \(([\d.]+), ([\d.]+)\)", l)
                if m:
                    tgt = (float(m.group(2)), float(m.group(3)))
                m = re.search(r"INSPECTION: \w+ \([\d.]+\), (open|closed) side up \(([\d.]+)\).*-> (\w+)", l)
                if m and tgt:
                    seen.append((tgt, m.group(1), m.group(3)))

    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    FACE_COL = {"open": (0, 200, 0), "closed": (0, 140, 255), "?": (200, 200, 200)}
    rows = []
    for p in parts:
        face = p.get("hint") or pb.side_hint(hsv, p)  # the survey only calls it for pickable blocks
        if p["colour"] == "beige":  # beige plastic is pale: count only bluish-white metal (the open side's clamps)
            cn = cv2.findContours(p["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            fill = np.zeros_like(p["mask"])
            cv2.drawContours(fill, cn, -1, 1, cv2.FILLED)
            ins = cv2.erode(fill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
            H, S, V = (hsv[..., i].astype(int) for i in range(3))
            fr = float((ins & (H > 85) & (H < 135) & (S >= 12) & (V > 120)).sum()) / max(1, int(ins.sum()))  # bluish metal only
            face = "open" if fr >= 0.015 else ("closed" if fr <= 0.008 else "?")
        if not p.get("single"):
            face = "?"
        pick = "pickable" if p.get("why") == "" else {"merged": "not one block", "outside": "outside"}.get(
            p.get("why"), f"blocked ({p.get('by') or 'walls'})")
        verdict = next((v for (xy, f, v) in reversed(seen) if math.dist(xy, p["c"]) < 0.02), None)
        cnts = cv2.findContours(p["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(img, cnts, -1, FACE_COL[face], 3 if p.get("why") == "" else 2)
        ys, xs = np.nonzero(p["mask"])
        u, v = int(xs.mean()), int(ys.min()) - 6
        label = f"{p['colour']} {face.upper() if face != '?' else '?'}" + (f" [{verdict}]" if verdict else "")
        for t, dy in ((label, 0), (pick, 14)):
            cv2.putText(img, t, (max(0, u - 45), max(12, v + dy - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
            cv2.putText(img, t, (max(0, u - 45), max(12, v + dy - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        rows.append((p["colour"], face, pick, verdict, p["c"]))
    cv2.putText(img, "green = open side up, orange = closed, grey = can't tell | [verdict] = close-up result this run",
                (8, 760), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    if out_arg.lower().endswith((".jpg", ".jpeg", ".png")):
        out = out_arg
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    else:
        os.makedirs(out_arg, exist_ok=True)
        out = os.path.join(out_arg, f"bin_view_{os.path.basename(photo)}")
    cv2.imwrite(out, img)
    print(out)
    for c, f, pk, v, xy in sorted(rows, key=lambda r: (r[0], r[1])):
        print(f"  {c:5s} {f:6s} ({xy[0]:.3f}, {xy[1]:.3f})  {pk}" + (f"  close-up: {v}" if v else ""))


if __name__ == "__main__":
    main()
