"""Render numbered, zoomed detector overlays on real-pile photos for per-block visual audits.

    segvenv/bin/python scripts/detector/audit_render.py data/detector/best_smoke.pt
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = Path(os.environ.get("DETECTOR_DATA") or (REPO_ROOT / "data" / "detector"))
CL = ["blue_open", "blue_closed", "black_open", "black_closed", "beige_open", "beige_closed"]
COL = {"open": (0, 220, 0), "closed": (0, 140, 255)}


def _parse_device(dev):
    if isinstance(dev, str) and dev.isdigit():
        return int(dev)
    return dev


def build_parser():
    default_data = os.environ.get("DETECTOR_DATA") or str(DEFAULT_DATA_DIR)
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--data", default=default_data,
                    help="Detector data dir containing floor.png (default: $DETECTOR_DATA / data/detector)")
    ap.add_argument("--photos-dir", default=None,
                    help="Directory of real-pile .jpg photos (default: $DETECTOR_REAL_PILES or <data>/real_piles)")
    ap.add_argument("--out", default=None,
                    help="Output directory for audit_*.jpg renders (default: $DETECTOR_AUDIT_OUT or <data>/audit)")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--device", default="0", help="Inference device for Ultralytics (default: 0)")
    return ap


def main(argv=None):
    from ultralytics import YOLO

    a = build_parser().parse_args(argv)
    photos_dir = a.photos_dir or os.environ.get("DETECTOR_REAL_PILES") or os.path.join(a.data, "real_piles")
    out_dir = a.out or os.environ.get("DETECTOR_AUDIT_OUT") or os.path.join(a.data, "audit")
    floor_path = os.path.join(a.data, "floor.png")
    floor_img = cv2.imread(floor_path, 0)
    if floor_img is None:
        raise FileNotFoundError(f"floor mask not found: {floor_path}")
    floor = floor_img > 0
    m = YOLO(a.weights)
    device = _parse_device(a.device)
    os.makedirs(out_dir, exist_ok=True)

    for f in sorted(x for x in os.listdir(photos_dir) if x.endswith(".jpg")):
        p_in = os.path.join(photos_dir, f)
        img = cv2.imread(p_in)
        r = m(p_in, imgsz=1024, conf=a.conf, retina_masks=True, verbose=False, device=device)[0]
        dets = []
        if r.masks is not None:
            for mk, c, p in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                if floor[mk].mean() < 0.5:
                    continue
                ys, xs = np.nonzero(mk)
                dets.append((float(xs.mean()), float(ys.mean()), CL[int(c)], float(p), mk))
        if not dets:
            print(f"{f}: 0 detections on floor")
            continue
        ys0 = [d[1] for d in dets]
        xs0 = [d[0] for d in dets]
        x0, x1 = int(max(0, min(xs0) - 60)), int(min(1024, max(xs0) + 60))
        y0, y1 = int(max(0, min(ys0) - 60)), int(min(768, max(ys0) + 60))
        crop = img[y0:y1, x0:x1].copy()
        S = 3.0
        big = cv2.resize(crop, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
        for i, (u, v, c, p, mk) in enumerate(sorted(dets, key=lambda d: (d[1], d[0]))):
            cnts = cv2.findContours(mk[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            cnts = [(cc * S).astype(np.int32) for cc in cnts]
            cv2.drawContours(big, cnts, -1, COL[c.split("_")[1]], 2)
            cv2.putText(big, str(i + 1), (int((u - x0) * S) - 8, int((v - y0) * S) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
            cv2.putText(big, str(i + 1), (int((u - x0) * S) - 8, int((v - y0) * S) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            print(f"{f} #{i + 1}: {c} ({p:.2f})")
        cv2.imwrite(os.path.join(out_dir, f"audit_{f}"), big)


if __name__ == "__main__":
    main()
