"""Detector training data, step 1 (local): from the bench's real overhead photos (empty_ref_*.jpg, all at check_pose)
build
  bank/inst_XXXXX.png + bank/instances.jsonl : isolated, confidently labelled blocks (RGBA cut-outs) with class
      (blue/black/beige x open/closed), source centre pixel and local scale (px per mm there)
  bg/bg_XX.jpg       : clean empty-bin backgrounds (blocks painted out of the emptiest photos)
  scale.npy          : px-per-mm map over the image (cam2 fisheye at check_pose, on the bin floor plane)
  floor.png          : the bin floor's region in the image (where blocks can be pasted)
  real/images/*.jpg + real/labels/*.txt : real photos whose blocks are ALL isolated + confident (YOLO-seg labels):
      validation

Labels come from the bench's own survey: FastSAM outline + colour + one-block size, side up from the busbar's metal
(overhead call agreed with the close-up 12/12 when it made one). Only blocks it's sure of are kept.

    python scripts/detector/det_bank.py [--frames data/pickrim_bench] [--out data/detector] [--max N]
"""
import argparse
import contextlib
import io
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = Path(os.environ.get("DETECTOR_DATA") or (REPO_ROOT / "data" / "detector"))
DEFAULT_FRAMES_DIR = Path(
    os.environ.get("DETECTOR_FRAMES") or os.environ.get("FLIP_OUT") or (REPO_ROOT / "data" / "pickrim_bench")
)
CLASSES = ["blue_open", "blue_closed", "black_open", "black_closed", "beige_open", "beige_closed"]


def load_bench():
    """Import scripts/pickrim_bench.py cleanly from any working directory."""
    for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pickrim_bench as pb

    return pb


def beige_face(hsv, mask):
    cn = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    fill = np.zeros_like(mask)
    cv2.drawContours(fill, cn, -1, 1, cv2.FILLED)
    ins = cv2.erode(fill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    Hh, S, V = (hsv[..., i].astype(int) for i in range(3))
    fr = float((ins & (Hh > 85) & (Hh < 135) & (S >= 12) & (V > 120)).sum()) / max(1, int(ins.sum()))  # BLUISH metal only:
    return "open" if fr >= 0.015 else ("closed" if fr <= 0.008 else "?")  # pale beige plastic read as metal (eye check, 2026-12-13)


def build_parser():
    default_data = os.environ.get("DETECTOR_DATA") or str(DEFAULT_DATA_DIR)
    default_frames = os.environ.get("DETECTOR_FRAMES") or os.environ.get("FLIP_OUT") or str(DEFAULT_FRAMES_DIR)
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--frames", default=default_frames,
                    help="Directory containing empty_ref_*.jpg overhead photos (default: $DETECTOR_FRAMES / $FLIP_OUT / data/pickrim_bench)")
    ap.add_argument("--out", default=default_data,
                    help="Output directory for bank, bg, real, scale.npy, floor.png (default: $DETECTOR_DATA / data/detector)")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    pb = load_bench()

    frames_dir = a.frames
    out_dir = a.out
    for d in ("bank", "bg", "real/images", "real/labels"):
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)
    runner = pb.FallbackPolicyRunner(cell=None, dry_run_motions=True)
    runner.finger_pad_margin_m = 0.010
    runner._orig_wall_check = runner.check_bin_wall_clearance
    runner.check_bin_wall_clearance = lambda *x, **k: pb.height_aware_clearance(runner, *x, **k)
    pose, qv = pb.check_pose()
    TCP = [*pose, *qv]
    sb = runner.floor.source_bin
    W, H = 1024, 768

    # --- scale map + floor region (fixed camera pose)
    step = 8
    scale = np.zeros((H // step + 1, W // step + 1), np.float32)
    floor = np.zeros((H, W), np.uint8)
    for j, v in enumerate(range(0, H + 1, step)):
        for i, u in enumerate(range(0, W + 1, step)):
            p0 = runner.calib.pixel_to_plane_base(float(u), float(v), W, H, TCP, floor=runner.floor, z_offset_m=runner.h_c_m)
            p1 = runner.calib.pixel_to_plane_base(float(u + 4), float(v), W, H, TCP, floor=runner.floor, z_offset_m=runner.h_c_m)
            if p0 is None or p1 is None:
                continue
            d = math.dist(p0[:2], p1[:2]) * 1000.0
            scale[j, i] = 4.0 / d if d > 1e-6 else 0.0
            if sb.x_min + 0.004 < p0[0] < sb.x_max - 0.004 and sb.y_min + 0.004 < p0[1] < sb.y_max - 0.004:
                floor[v:v + step, u:u + step] = 255
    np.save(os.path.join(out_dir, "scale.npy"), scale)
    floor[pb.gripper_free_mask(H, W) == 0] = 0  # where the fingers hide the floor: no pasting
    cv2.imwrite(os.path.join(out_dir, "floor.png"), floor)
    print(f"scale map {scale.shape}, px/mm {scale[scale > 0].min():.2f}..{scale[scale > 0].max():.2f}; floor region {int((floor > 0).sum())} px")

    class C:
        def state(self):
            return {"tcp_pose": TCP, "position": [0, 0, 0, 0, 0, math.radians(-35)]}

    photos = sorted(f for f in os.listdir(frames_dir) if f.startswith("empty_ref_") and f.endswith(".jpg"))
    if a.max:
        photos = photos[:: max(1, len(photos) // a.max)][: a.max]
    n_inst, counts, emptiness = 0, {c: 0 for c in CLASSES}, []
    with open(os.path.join(out_dir, "bank", "instances.jsonl"), "w") as inst_f:
        for k, fn in enumerate(photos):
            with open(os.path.join(frames_dir, fn), "rb") as fp:
                jpeg = fp.read()
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.shape[:2] != (H, W):
                continue
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            pb.BIN_POINTS = pb.block_floor_points(jpeg, runner, TCP)
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    _, parts = pb.survey2(C(), runner, "any", jpeg)
                except Exception as e:  # noqa: BLE001
                    print(f"  {fn}: survey failed ({e})")
                    continue
            allm = pb.fastsam_masks(jpeg)
            any_obj = np.zeros((H, W), bool)
            for m in (allm if allm is not None else []):
                m = m > 0
                if 150 <= int(m.sum()) <= 20000:
                    any_obj |= m
            inbin = [p for p in parts if sb.x_min - 0.01 < p["c"][0] < sb.x_max + 0.01 and sb.y_min - 0.01 < p["c"][1] < sb.y_max + 0.01]
            emptiness.append((len(inbin), fn))
            labels, all_ok = [], True
            for p in inbin:
                m = (p["mask"] > 0).astype(np.uint8)
                face = beige_face(hsv, m) if p["colour"] == "beige" else pb.side_hint(hsv, p)
                others = any_obj & ~(cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0)
                grown = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
                isolated = int((grown & others).sum()) < 25 and not p.get("split")
                ok = p.get("single") and face in ("open", "closed") and isolated
                if not ok:
                    all_ok = False
                    continue
                cls = CLASSES.index(f"{p['colour']}_{face}")
                ys, xs = np.nonzero(m)
                x0, x1, y0, y1 = max(0, xs.min() - 6), min(W, xs.max() + 7), max(0, ys.min() - 6), min(H, ys.max() + 7)
                rgba = np.dstack([img[y0:y1, x0:x1], (m[y0:y1, x0:x1] * 255).astype(np.uint8)])
                name = f"inst_{n_inst:05d}.png"
                cv2.imwrite(os.path.join(out_dir, "bank", name), rgba)
                cu, cv_ = float(xs.mean()), float(ys.mean())
                sc = float(scale[min(scale.shape[0] - 1, int(cv_ // step)), min(scale.shape[1] - 1, int(cu // step))])
                inst_f.write(json.dumps({"file": name, "cls": cls, "name": CLASSES[cls], "u": cu, "v": cv_, "px_per_mm": sc,
                                         "src": fn}) + "\n")
                n_inst += 1
                counts[CLASSES[cls]] += 1
                cnt = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
                poly = cv2.approxPolyDP(cnt, 1.0, True).reshape(-1, 2)
                labels.append(f"{cls} " + " ".join(f"{x / W:.5f} {y / H:.5f}" for x, y in poly))
            if all_ok and labels:  # every block in the bin labelled with confidence: a real validation image
                cv2.imwrite(os.path.join(out_dir, "real/images", fn), img)
                with open(os.path.join(out_dir, "real/labels", fn[:-4] + ".txt"), "w") as lf:
                    lf.write("\n".join(labels) + "\n")
            if k % 20 == 0:
                print(f"  {k}/{len(photos)} {fn}: {len(inbin)} blocks, bank {n_inst}")

    # --- backgrounds: the emptiest photos, every object outline painted out (wide, to take the shadows too)
    # prefer photos taken after the bin was re-measured (it had moved 1 cm, 06:52): today's geometry
    emptiness.sort(key=lambda t: (t[1][10:16] < "065300", t[0]))
    used = 0
    for nb, fn in emptiness:
        if used >= 16:
            break
        if nb > 4:
            continue
        with open(os.path.join(frames_dir, fn), "rb") as fp:
            jpeg = fp.read()
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        allm = pb.fastsam_masks(jpeg)
        hole = np.zeros((H, W), np.uint8)
        for m in (allm if allm is not None else []):
            m = (m > 0)
            if 150 <= int(m.sum()) <= 20000 and (floor[m] > 0).mean() > 0.5:
                hole[m] = 255
        sbk = pb.sam_blocks(jpeg, runner, TCP, 150, 20000) or []  # block-coloured objects ANYWHERE (on the table too):
        for c in sbk:                                              # unlabelled look-alikes would teach 'ignore blocks'
            hole[c["mask"] > 0] = 255
        hole = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        clean = cv2.inpaint(img, hole, 9, cv2.INPAINT_TELEA)
        cv2.imwrite(os.path.join(out_dir, "bg", f"bg_{used:02d}.jpg"), clean)
        used += 1
    print(f"bank: {n_inst} instances {counts}; real validation images: {len(os.listdir(os.path.join(out_dir, 'real/images')))}; "
          f"backgrounds: {used}")


if __name__ == "__main__":
    main()
