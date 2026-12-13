"""Block detector on Modal: upload the bank (det_bank.py), synthesize copy-paste piles on CPU containers, train a
YOLO11 segmentation model on a GPU, score it on the REAL held-out photos, download the weights.

    modal run scripts/detector/det_modal.py --model yolo11s-seg.pt --epochs 8 --n-train 1500   # smoke test
    modal run scripts/detector/det_modal.py --model yolo11m-seg.pt --epochs 60 --n-train 8000  # the real one
"""
import os
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT_DATA = os.environ.get("DETECTOR_DATA") or os.path.join(REPO_ROOT, "data", "detector")
BANK_ITEMS = ("bank", "bg", "real", "scale.npy", "floor.png")
CLASSES = ["blue_open", "blue_closed", "black_open", "black_closed", "beige_open", "beige_closed"]

app = modal.App("forgis-block-detector")
vol = modal.Volume.from_name("forgis-det", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("libgl1", "libglib2.0-0")
         .pip_install("ultralytics==8.4.236", "opencv-python-headless", "numpy", "pyyaml")
         .add_local_file(os.path.join(HERE, "det_synth.py"), "/root/det_synth.py"))


@app.function(image=image, volumes={"/vol": vol}, cpu=4, memory=8192, timeout=3600)
def synth(shard: int, n: int, split: str, tag: str):
    """Synthesize on LOCAL disk, then ONE tar per shard onto the volume: the volume reads small files at ~3/s (the
    first full run spent an hour scanning 8400 labels), big files fast."""
    import sys, tarfile
    sys.path.insert(0, "/root")
    import det_synth
    vol.reload()
    if not os.path.exists("/tmp/data/bank"):
        with tarfile.open("/vol/data.tar") as t:
            t.extractall("/tmp/data")
    local = f"/tmp/syn_{split}_{shard}"
    det_synth.run("/tmp/data", local, n, (1000 if split == "val" else 0) + shard, split)
    os.makedirs(f"/vol/shards_{tag}", exist_ok=True)
    with tarfile.open(f"/vol/shards_{tag}/{split}_{shard:03d}.tar", "w") as t:
        t.add(local, arcname=".")
    vol.commit()
    return n


@app.function(image=image, volumes={"/vol": vol}, gpu="A100", cpu=8, memory=32768, timeout=6 * 3600)
def train(tag: str, model: str, epochs: int, imgsz: int, batch: int):
    import shutil, yaml
    from ultralytics import YOLO
    import tarfile, glob
    vol.reload()
    ds = "/root/ds"  # everything on the container's local disk
    for f in sorted(glob.glob(f"/vol/shards_{tag}/*.tar")):
        with tarfile.open(f) as t:
            t.extractall(ds)
    with tarfile.open("/vol/data.tar") as t:
        t.extractall("/root/data")
    for sub in ("images", "labels"):  # the real held-out photos: their own split
        dst = os.path.join(ds, sub, "real")
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(os.path.join("/root/data/real", sub), dst)
    print("local dataset:", {d: len(os.listdir(os.path.join(ds, "images", d))) for d in os.listdir(os.path.join(ds, "images"))})
    names = {i: c for i, c in enumerate(CLASSES)}
    yaml.safe_dump({"path": ds, "train": "images/train", "val": "images/val", "names": names},
                   open(f"{ds}/data.yaml", "w"))
    yaml.safe_dump({"path": ds, "train": "images/train", "val": "images/real", "names": names},
                   open(f"{ds}/real.yaml", "w"))
    m = YOLO(model)
    # the camera never moves: no mosaic, no flips (a mirrored open side is a closed side), little scale / rotation
    m.train(data=f"{ds}/data.yaml", epochs=epochs, imgsz=imgsz, batch=batch, mosaic=0.0, close_mosaic=0,
            fliplr=0.0, flipud=0.0, degrees=0.0, scale=0.12, translate=0.04, hsv_h=0.004, hsv_s=0.25, hsv_v=0.3,
            cos_lr=True, patience=25, workers=8, project="/root/runs", name=tag, exist_ok=True, plots=True,
            overlap_mask=True, verbose=False)
    best = f"/root/runs/{tag}/weights/best.pt"
    out = {}
    for split, y in (("synthetic val", "data.yaml"), ("REAL held-out", "real.yaml")):
        r = YOLO(best).val(data=f"{ds}/{y}", imgsz=imgsz, batch=8, plots=False, verbose=False)
        out[split] = {"mask mAP50": round(float(r.seg.map50), 3), "mask mAP50-95": round(float(r.seg.map), 3),
                      "box mAP50": round(float(r.box.map50), 3),
                      "per class mask mAP50-95": {CLASSES[i]: round(float(v), 3) for i, v in enumerate(r.seg.maps)}}
    os.makedirs(f"/vol/runs/{tag}/weights", exist_ok=True)
    for f in ("weights/best.pt", "weights/last.pt", "results.csv"):
        if os.path.exists(f"/root/runs/{tag}/{f}"):
            shutil.copy(f"/root/runs/{tag}/{f}", f"/vol/runs/{tag}/{f}")
    vol.commit()
    return out


@app.local_entrypoint()
def main(model: str = "yolo11s-seg.pt", epochs: int = 8, n_train: int = 1500, n_val: int = 200, shards: int = 15,
         imgsz: int = 1024, batch: int = 16, tag: str = "smoke", skip_synth: bool = False,
         data_dir: str = "", out_dir: str = ""):
    import json, tarfile, tempfile
    src_data = os.path.abspath(data_dir or os.environ.get("DETECTOR_DATA") or DEFAULT_DATA)
    weights_dir = os.path.abspath(out_dir or os.environ.get("DETECTOR_WEIGHTS_OUT") or src_data)
    if not os.path.isdir(os.path.join(src_data, "bank")):
        raise FileNotFoundError(f"detector bank not found under {src_data} (run scripts/detector/det_bank.py first)")
    with tempfile.TemporaryDirectory() as tmp:
        tar_local = os.path.join(tmp, "data.tar")
        with tarfile.open(tar_local, "w") as t:  # ONE file: the volume is slow per file, fast per byte
            for item in BANK_ITEMS:
                p = os.path.join(src_data, item)
                if os.path.exists(p):
                    t.add(p, arcname=item, filter=lambda ti: None if "before_" in ti.name else ti)
        with vol.batch_upload(force=True) as b:
            b.put_file(tar_local, "/data.tar")
    print("uploaded the bank (one tar)")
    if not skip_synth:
        per = max(1, n_train // shards)
        got = sum(synth.starmap([(s, per, "train", tag) for s in range(shards)]))
        got += sum(synth.starmap([(s, max(1, n_val // 4), "val", tag) for s in range(4)]))
        print(f"synthesized {got} images")
    res = train.remote(tag, model, epochs, imgsz, batch)
    print(json.dumps(res, indent=1))
    os.makedirs(weights_dir, exist_ok=True)
    dst = os.path.join(weights_dir, f"best_{tag}.pt")
    with open(dst, "wb") as f:
        for chunk in vol.read_file(f"runs/{tag}/weights/best.pt"):
            f.write(chunk)
    print("weights ->", dst)
