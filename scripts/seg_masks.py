"""Segment-everything masks for bin photos (runs in segvenv: torch + ultralytics).

    segvenv/bin/python seg_masks.py OUT_DIR IMG [IMG ...]      # writes OUT_DIR/<img stem>.npz (masks uint8 N x H x W)
    segvenv/bin/python seg_masks.py --serve                     # stdin: one image path per line -> stdout: npz path

Model: FastSAM-s (YOLOv8-seg trained on SA-1B, everything mode), weights fetched by ultralytics on first use.
Needs a venv with torch + ultralytics (not the project venv): python3 -m venv segvenv && segvenv/bin/pip install torch
torchvision ultralytics opencv-python-headless; then FASTSAM_PY=segvenv/bin/python for scripts/pickrim_bench.py.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

MODEL = None


def model():
    global MODEL
    if MODEL is None:
        from ultralytics import FastSAM
        w = Path(__file__).resolve().parent / "FastSAM-s.pt"  # not in git: ultralytics fetches it by name if absent
        MODEL = FastSAM(str(w) if w.exists() else "FastSAM-s.pt")
    return MODEL


def masks_for(img_path: str, conf: float = 0.25, iou: float = 0.7, imgsz: int = 1024) -> np.ndarray:
    res = model()(img_path, device=0, retina_masks=True, imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]
    if res.masks is None:
        return np.zeros((0, 1, 1), np.uint8)
    return (res.masks.data.cpu().numpy() > 0.5).astype(np.uint8)


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--serve":
        out_dir = Path(argv[1]) if len(argv) > 1 else Path("data/pickrim_bench/segout")
        out_dir.mkdir(parents=True, exist_ok=True)
        model()
        print("ready", flush=True)
        for line in sys.stdin:
            p = line.strip()
            if not p:
                continue
            t0 = time.time()
            m = masks_for(p)
            out = out_dir / (Path(p).stem + ".npz")
            np.savez_compressed(out, masks=m)
            print(f"{out} {len(m)} {time.time() - t0:.2f}", flush=True)
        return 0
    out_dir = Path(argv[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in argv[1:]:
        t0 = time.time()
        m = masks_for(p)
        np.savez_compressed(out_dir / (Path(p).stem + ".npz"), masks=m)
        print(f"{Path(p).name}: {len(m)} masks in {time.time() - t0:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
