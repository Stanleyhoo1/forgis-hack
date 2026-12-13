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
DETECTOR = None  # --model PATH: our trained block detector (YOLO-seg, classes colour_face) instead of FastSAM
CLASSES = ["blue_open", "blue_closed", "black_open", "black_closed", "beige_open", "beige_closed"]


def _class_name(names, cid: int) -> str:
    if isinstance(names, dict):
        return str(names.get(cid, ""))
    if isinstance(names, (list, tuple)) and 0 <= cid < len(names):
        return str(names[cid])
    return ""


def model():
    global MODEL
    if MODEL is None:
        if DETECTOR:
            if not Path(DETECTOR).is_file():
                raise FileNotFoundError(f"detector model not found: {DETECTOR}")
            from ultralytics import YOLO
            MODEL = YOLO(DETECTOR)
        else:
            from ultralytics import FastSAM
            w = Path(__file__).resolve().parent / "FastSAM-s.pt"  # not in git: ultralytics fetches it by name if absent
            MODEL = FastSAM(str(w) if w.exists() else "FastSAM-s.pt")
    return MODEL


def masks_for(img_path: str, conf: float = 0.25, iou: float = 0.7, imgsz: int = 1024):
    """(masks N x H x W uint8, classes N int or None, confidences N or None, class names N str or None)."""
    if DETECTOR:
        res = model()(img_path, device=0, retina_masks=True, imgsz=imgsz, conf=0.4, iou=0.6,
                      agnostic_nms=True, verbose=False)[0]
        if res.masks is None:
            return (np.zeros((0, 1, 1), np.uint8), np.zeros(0, np.int32),
                    np.zeros(0, np.float32), np.zeros(0, dtype=str))
        cls_arr = res.boxes.cls.cpu().numpy().astype(np.int32)
        conf_arr = res.boxes.conf.cpu().numpy().astype(np.float32)
        names_map = getattr(res, "names", None)
        if not names_map:
            names_map = getattr(model(), "names", None) or {}
        names_arr = np.array([_class_name(names_map, int(c)) for c in cls_arr], dtype=str)
        return (res.masks.data.cpu().numpy() > 0.5).astype(np.uint8), cls_arr, conf_arr, names_arr
    res = model()(img_path, device=0, retina_masks=True, imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]
    if res.masks is None:
        return np.zeros((0, 1, 1), np.uint8), None, None, None
    return (res.masks.data.cpu().numpy() > 0.5).astype(np.uint8), None, None, None


def main(argv: list[str]) -> int:
    global DETECTOR
    if "--model" in argv:
        i = argv.index("--model")
        DETECTOR = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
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
            m, cls, conf, names = masks_for(p)
            out = out_dir / (Path(p).stem + ".npz")
            if cls is None:
                np.savez_compressed(out, masks=m)
            else:
                np.savez_compressed(out, masks=m, cls=cls, conf=conf, names=names)
            print(f"{out} {len(m)} {time.time() - t0:.2f}", flush=True)
        return 0
    out_dir = Path(argv[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in argv[1:]:
        t0 = time.time()
        m, cls, conf, names = masks_for(p)
        np.savez_compressed(out_dir / (Path(p).stem + ".npz"), masks=m,
                            **({} if cls is None else {"cls": cls, "conf": conf, "names": names}))
        print(f"{Path(p).name}: {len(m)} masks in {time.time() - t0:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
