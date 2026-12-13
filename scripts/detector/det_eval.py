"""Judge a trained block detector on REAL overhead photos (runs in segvenv: torch + ultralytics).

1. side up vs the close-up verdicts of kit_run.log / closeup_pairs.json (the target block of each inspection)
2. blocks found inside the bin per photo (vs the bench's survey count, from det_bank's real/ list if given)
3. renders: <out>/det_<photo>.jpg with every predicted block outlined + class (default: data/detector/eval/)

    segvenv/bin/python scripts/detector/det_eval.py data/detector/best_smoke.pt [--photos a.jpg b.jpg ...] [--conf 0.4]
"""
import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = Path(os.environ.get("DETECTOR_DATA") or (REPO_ROOT / "data" / "detector"))
DEFAULT_FRAMES_DIR = Path(
    os.environ.get("DETECTOR_FRAMES") or os.environ.get("FLIP_OUT") or (REPO_ROOT / "data" / "pickrim_bench")
)
CLASSES = ["blue_open", "blue_closed", "black_open", "black_closed", "beige_open", "beige_closed"]
COL = {"open": (0, 200, 0), "closed": (0, 140, 255)}


def _parse_device(dev):
    if isinstance(dev, str) and dev.isdigit():
        return int(dev)
    return dev


def predict(model, floor, path, conf=0.4, device=0):
    r = model(path, imgsz=1024, conf=conf, retina_masks=True, verbose=False, device=device)[0]
    out = []
    if r.masks is None:
        return out
    for m, c, p in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        if floor[m].mean() < 0.5:
            continue
        ys, xs = np.nonzero(m)
        out.append({"mask": m, "cls": CLASSES[int(c)], "conf": float(p), "uv": (float(xs.mean()), float(ys.mean()))})
    return out


def render(path, preds, out_dir, tag=""):
    img = cv2.imread(path)
    for p in preds:
        face = p["cls"].split("_")[1]
        cnts = cv2.findContours(p["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(img, cnts, -1, COL[face], 2)
        u, v = int(p["uv"][0]), int(p["uv"][1])
        t = f"{p['cls'].replace('_', ' ')} {p['conf']:.2f}"
        cv2.putText(img, t, (u - 40, v), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3)
        cv2.putText(img, t, (u - 40, v), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    cv2.putText(img, f"{len(preds)} blocks in the bin {tag}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "det_" + os.path.basename(path))
    cv2.imwrite(out, img)
    return out


def build_parser():
    default_data = os.environ.get("DETECTOR_DATA") or str(DEFAULT_DATA_DIR)
    default_frames = os.environ.get("DETECTOR_FRAMES") or os.environ.get("FLIP_OUT") or str(DEFAULT_FRAMES_DIR)
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--photos", nargs="*", default=None)
    ap.add_argument("--frames", default=default_frames,
                    help="Directory containing empty_ref_*.jpg photos (default: $DETECTOR_FRAMES / $FLIP_OUT / data/pickrim_bench)")
    ap.add_argument("--log", default=None,
                    help="Optional bench kit_run.log path (default: $DETECTOR_LOG or <frames>/kit_run.log)")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--data", default=default_data,
                    help="Detector data dir containing floor.png (default: $DETECTOR_DATA / data/detector)")
    ap.add_argument("--pairs", default=None,
                    help="Optional closeup_pairs.json path (default: <data>/closeup_pairs.json)")
    ap.add_argument("--out", default=None,
                    help="Output directory for det_*.jpg renders (default: $DETECTOR_EVAL_OUT or <data>/eval)")
    ap.add_argument("--device", default="0", help="Inference device for Ultralytics (default: 0)")
    return ap


def main(argv=None):
    from ultralytics import YOLO

    a = build_parser().parse_args(argv)
    frames_dir = a.frames
    out_dir = a.out or os.environ.get("DETECTOR_EVAL_OUT") or os.path.join(a.data, "eval")
    pairs_f = a.pairs or os.path.join(a.data, "closeup_pairs.json")
    floor_path = os.path.join(a.data, "floor.png")
    floor_img = cv2.imread(floor_path, cv2.IMREAD_GRAYSCALE)
    if floor_img is None:
        raise FileNotFoundError(f"floor mask not found: {floor_path}")
    floor = floor_img > 0
    device = _parse_device(a.device)
    model = YOLO(a.weights)

    # 1. side up vs close-ups: match by closeup_pairs.json if present
    if os.path.exists(pairs_f):
        with open(pairs_f) as pf:
            pairs = json.load(pf)
        ok = n = miss = 0
        for pr in pairs:
            photo_path = pr["photo"] if os.path.isabs(pr["photo"]) else os.path.join(frames_dir, pr["photo"])
            preds = predict(model, floor, photo_path, conf=a.conf, device=device)
            near = min(preds, key=lambda p: math.dist(p["uv"], pr["uv"]), default=None)
            if near is None or math.dist(near["uv"], pr["uv"]) > 25:
                miss += 1
                continue
            n += 1
            ok += near["cls"] == f"{pr['colour']}_{pr['face']}"
        print(f"close-up check: {ok}/{n} blocks right (colour AND side up), {miss} not found at the target")

    # 2/3. renders + counts
    photos = a.photos or [
        os.path.join(frames_dir, f) for f in sorted(os.listdir(frames_dir)) if f.startswith("empty_ref_")
    ][-6:]
    for p in photos:
        preds = predict(model, floor, p, conf=a.conf, device=device)
        print(render(p, preds, out_dir), len(preds), "blocks:",
              {c: sum(1 for q in preds if q["cls"] == c) for c in CLASSES if any(q["cls"] == c for q in preds)})


if __name__ == "__main__":
    main()
