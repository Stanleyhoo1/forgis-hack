"""Detector training data, step 2: copy-paste piles. Real block cut-outs (det_bank.py) pasted onto clean bin
backgrounds at their true size for the spot (cam2's fisheye scale map), random rotation, many touching / overlapping /
lying on another, soft shadows, photometric jitter -> YOLO-seg images + labels (the VISIBLE outline of each block).
No mirroring: a block's closed side is the mirror of its open side.

    python scripts/detector/det_synth.py [DATA_DIR] [OUT_DIR] --n 300 --seed 0 [--split train]
"""
import os, json, math, random, argparse
import numpy as np
import cv2

W, H, STEP = 1024, 768, 8


def load(data_dir):
    with open(os.path.join(data_dir, "bank", "instances.jsonl")) as f:
        bank = [json.loads(l) for l in f]
    for b in bank:
        b["rgba"] = cv2.imread(os.path.join(data_dir, "bank", b["file"]), cv2.IMREAD_UNCHANGED)
    bgs = [cv2.imread(os.path.join(data_dir, "bg", f)) for f in sorted(os.listdir(os.path.join(data_dir, "bg")))]
    scale = np.load(os.path.join(data_dir, "scale.npy"))
    floor = cv2.imread(os.path.join(data_dir, "floor.png"), cv2.IMREAD_GRAYSCALE) > 0
    return bank, bgs, scale, floor


def place(rgba, ang, f):
    h, w = rgba.shape[:2]
    c = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(c, ang, f)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    M[0, 2] += nw / 2 - c[0]
    M[1, 2] += nh / 2 - c[1]
    out = cv2.warpAffine(rgba, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    return out


def synth_one(rng, bank, bgs, scale, floor, by_cls):
    img = bgs[rng.randrange(len(bgs))].astype(np.float32).copy()
    ids = np.zeros((H, W), np.int32)
    fy, fx = np.nonzero(floor)
    # the floor region's edge band (blocks lie against the walls, half up the slope, in the wall's shade: the smoke
    # model missed a black block at the far wall in 2 of Stanley's 8 exam photos)
    edge = floor & ~(cv2.erode(floor.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0)
    ey, ex = np.nonzero(edge)
    k = rng.choice([0] * 1 + list(range(1, 8)) + list(range(6, 23)) * 2)
    inst, centres = [], []
    # a third of the images: ONE dense pile (Stanley's exam photos: 14 blocks packed together, stacked, touching)
    pile = None
    if k >= 6 and rng.random() < 0.35:
        j = rng.randrange(len(fx))
        pile = (int(fx[j]), int(fy[j]), rng.uniform(0.6, 1.1) * 55.0)
    for i in range(1, k + 1):
        wall = False
        # class-balanced pick
        b = rng.choice(by_cls[rng.choice(list(by_cls))])
        mode = rng.random()
        if pile is not None and rng.random() < 0.85:
            u, v = int(rng.gauss(pile[0], pile[2])), int(rng.gauss(pile[1], pile[2]))
        elif centres and mode < 0.35:  # touching / slightly overlapping a previous block
            cu, cv_, r = centres[rng.randrange(len(centres))]
            th = rng.uniform(0, 2 * math.pi)
            d = r * rng.uniform(1.4, 1.95)
            u, v = int(cu + d * math.cos(th)), int(cv_ + d * math.sin(th))
        elif centres and mode < 0.45:  # lying on another one
            cu, cv_, r = centres[rng.randrange(len(centres))]
            u, v = int(cu + rng.uniform(-0.6, 0.6) * r), int(cv_ + rng.uniform(-0.6, 0.6) * r)
        elif len(ex) and rng.random() < 0.3:  # against a wall
            j = rng.randrange(len(ex))
            u, v = int(ex[j]), int(ey[j])
            wall = True
        else:
            j = rng.randrange(len(fx))
            u, v = int(fx[j]), int(fy[j])
        if not (0 <= u < W and 0 <= v < H) or not floor[v, u]:
            continue
        s_t = float(scale[min(scale.shape[0] - 1, v // STEP), min(scale.shape[1] - 1, u // STEP)])
        if s_t <= 0 or b["px_per_mm"] <= 0:
            continue
        f = float(np.clip(s_t / b["px_per_mm"], 0.7, 1.45)) * rng.uniform(0.97, 1.03)
        pr = place(b["rgba"], rng.uniform(0, 360), f)
        ph, pw = pr.shape[:2]
        x0, y0 = u - pw // 2, v - ph // 2
        if x0 < 0 or y0 < 0 or x0 + pw > W or y0 + ph > H:
            continue
        a = pr[..., 3].astype(np.float32) / 255.0
        m = a > 0.5
        sub_floor = floor[y0:y0 + ph, x0:x0 + pw]
        if m.sum() < 80 or sub_floor[m].mean() < (0.4 if wall else 0.7):
            continue
        pr = pr.copy()
        pr[..., :3] = np.clip(pr[..., :3].astype(np.float32) * rng.uniform(0.65, 1.1), 0, 255).astype(np.uint8)  # shade
        # soft shadow (light from above-left in the cell): darken under a shifted, blurred copy of the alpha
        sh = np.zeros((H, W), np.float32)
        dx, dy = rng.randint(2, 7), rng.randint(3, 9)
        ys, xs = y0 + dy, x0 + dx
        if ys + ph <= H and xs + pw <= W:
            sh[ys:ys + ph, xs:xs + pw] = a
            sh = cv2.GaussianBlur(sh, (0, 0), rng.uniform(2.0, 4.0))
            img *= (1.0 - rng.uniform(0.25, 0.45) * sh)[..., None]
        region = img[y0:y0 + ph, x0:x0 + pw]
        region[:] = region * (1 - a[..., None]) + pr[..., :3].astype(np.float32) * a[..., None]
        ids[y0:y0 + ph, x0:x0 + pw][m] = i
        inst.append((i, b["cls"], int(m.sum())))
        centres.append((u, v, 0.5 * math.sqrt(m.sum())))
    # photometric jitter
    img = img * rng.uniform(0.82, 1.18) + rng.uniform(-12, 12)
    g = rng.uniform(0.85, 1.15)
    img = 255.0 * np.power(np.clip(img, 0, 255) / 255.0, g)
    img += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0, 3), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(70, 95)])
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    labels = []
    for i, cls, full in inst:
        vis = (ids == i).astype(np.uint8)
        area = int(vis.sum())
        if area < max(120, 0.25 * full):
            continue
        cnts = cv2.findContours(vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cnt = max(cnts, key=cv2.contourArea)
        poly = cv2.approxPolyDP(cnt, 1.0, True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        labels.append(f"{cls} " + " ".join(f"{x / W:.5f} {y / H:.5f}" for x, y in poly))
    return img, labels


def run(data_dir, out_dir, n, seed, split="train"):
    rng = random.Random(seed)
    bank, bgs, scale, floor = load(data_dir)
    by_cls = {}
    for b in bank:
        by_cls.setdefault(b["cls"], []).append(b)
    os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)
    for j in range(n):
        img, labels = synth_one(rng, bank, bgs, scale, floor, by_cls)
        name = f"syn_{seed:03d}_{j:05d}"
        cv2.imwrite(os.path.join(out_dir, "images", split, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(out_dir, "labels", split, name + ".txt"), "w") as f:
            f.write("\n".join(labels) + ("\n" if labels else ""))
    return n


def _default_data_dir():
    env = os.environ.get("DETECTOR_DATA")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(os.path.dirname(here)), "data", "detector")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=None, help="Bank data dir (default: $DETECTOR_DATA or data/detector)")
    ap.add_argument("out", nargs="?", default=None, help="Output dataset dir (default: $DETECTOR_SYNTH_OUT or <data>/synth)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    data_dir = a.data or _default_data_dir()
    out_dir = a.out or os.environ.get("DETECTOR_SYNTH_OUT") or os.path.join(data_dir, "synth")
    print(run(data_dir, out_dir, a.n, a.seed, a.split), "images")
