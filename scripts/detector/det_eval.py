"""Judge a trained block detector on REAL overhead photos (runs in segvenv: torch + ultralytics).

1. side up vs the close-up verdicts of kit_run.log (the target block of each inspection, in that cycle's photo)
2. blocks found inside the bin per photo (vs the bench's survey count, from det_bank's real/ list if given)
3. renders: frames_mock/det_<photo>.jpg with every predicted block outlined + class

    segvenv/bin/python det_eval.py best.pt [--photos a.jpg b.jpg ...] [--log kit_run.log] [--conf 0.4]
"""
import os, re, sys, json, math, argparse
import numpy as np
import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("--photos", nargs="*", default=None)
ap.add_argument("--log", default="/tmp/claude-1000/s/023399088655/scratchpad/kit_run.log")
ap.add_argument("--conf", type=float, default=0.4)
ap.add_argument("--data", default="/tmp/claude-1000/s/023399088655/scratchpad/det/data")
a = ap.parse_args()
F = "/tmp/claude-1000/s/023399088655/scratchpad/frames/"
OUTD = "/tmp/claude-1000/s/023399088655/scratchpad/frames_mock/"
CLASSES = ["blue_open", "blue_closed", "black_open", "black_closed", "beige_open", "beige_closed"]
COL = {"open": (0, 200, 0), "closed": (0, 140, 255)}
floor = cv2.imread(os.path.join(a.data, "floor.png"), cv2.IMREAD_GRAYSCALE) > 0
model = YOLO(a.weights)


def predict(path):
    r = model(path, imgsz=1024, conf=a.conf, retina_masks=True, verbose=False, device=0)[0]
    out = []
    if r.masks is None:
        return out
    for m, c, p in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        if floor[m].mean() < 0.5:
            continue
        ys, xs = np.nonzero(m)
        out.append({"mask": m, "cls": CLASSES[int(c)], "conf": float(p), "uv": (float(xs.mean()), float(ys.mean()))})
    return out


def render(path, preds, tag=""):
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
    out = OUTD + "det_" + os.path.basename(path)
    cv2.imwrite(out, img)
    return out


# 1. side up vs close-ups (this run's log); targets are in base metres: map each to its pixel via the bench's survey
#    is not available here, so match by the bench's own record: the overhead_eval pairs (written by overhead_eval.py)
pairs_f = "/tmp/claude-1000/s/023399088655/scratchpad/det/closeup_pairs.json"
if os.path.exists(pairs_f):
    pairs = json.load(open(pairs_f))
    ok = n = miss = 0
    for pr in pairs:
        preds = predict(F + pr["photo"])
        near = min(preds, key=lambda p: math.dist(p["uv"], pr["uv"]), default=None)
        if near is None or math.dist(near["uv"], pr["uv"]) > 25:
            miss += 1
            continue
        n += 1
        ok += near["cls"] == f"{pr['colour']}_{pr['face']}"
    print(f"close-up check: {ok}/{n} blocks right (colour AND side up), {miss} not found at the target")
# 2/3. renders + counts
photos = a.photos or [F + f for f in sorted(os.listdir(F)) if f.startswith("empty_ref_")][-6:]
for p in photos:
    preds = predict(p)
    print(render(p, preds), len(preds), "blocks:", {c: sum(1 for q in preds if q["cls"] == c) for c in CLASSES if any(q["cls"] == c for q in preds)})
