"""Workstream C inspector (PLAN.md §5.2-5.3): colour, which face is up, anomaly against good blocks, outline.

`inspect(bgr)` is what `forgis.inspector.CompositeInspector` calls (it auto-loads this module). `bgr` is the centre
crop of the cam2 image taken at the stage-1 hover, where the camera is centred over the target block.

How a verdict is made:
1. **Find the block** nearest the image centre (the same colour thresholds as `fallback_pick.detect_blocks`) and its
   silhouette (the outer contour filled, so the metal parts on the open face don't punch holes in it).
2. **Colour** from the silhouette's pixels.
3. **Face**: the open face shows metal (busbar, clamps, screws) and many internal edges; the closed face is a flat
   plastic wall. Two features (metal fraction, edge density inside the silhouette) are compared with per-colour
   centres learned from data (unsupervised when the images carry no face labels); before that, fixed defaults.
4. **Align** the block: long axis horizontal, a fixed size, background set to neutral grey (so the grey bin floor and
   the staging pad look the same). Which end is which is settled by matching the GOOD blocks' silhouette template.
5. **Compare with the good blocks of the same colour and face** (never the known defective ones: they're the test
   set, PLAN.md §5.2), each as a ratio to its own tau from leave-one-out on the good images:
   - outline: the worst grid cell of |silhouette - template| (a snapped foot, a broken corner);
   - appearance: the worst grid cells of |normalised grey - template| / template std (a missing screw or clamp,
     a crack, a scratch);
   - global features (`forgis.anomaly`: colour histograms, edge energy).
   anomaly_score = max(appearance, features) and outline score, each 1.0 at tau. >= 1.0 -> defect.

No fitted model for an OPEN face -> fail closed (`intact=False`, confidence 0): the gate rejects. A CLOSED face is only
ever a reason to flip (decision 2026-12-12 20:33: classify with the open side seen; the closed-side scratch isn't
visible to cam2 at the hover anyway), so with no closed-face model it is reported as "no visible defect" and the
gate, which never kits a closed face, flips it; with a closed-face model a clear defect on it still rejects.

The model lives in `data/inspector/model.json` (env `FORGIS_DEFECT_MODEL` overrides) and is reloaded when the file
changes, so fitting while the UI runs takes effect at once (Docker mounts ./data). Fit and check it with:

    python -m forgis.defect fit data/inspect data/inspect_demo     # images + index.jsonl / labels.jsonl
    python -m forgis.defect eval data/inspect                      # verdict per image, recall on label=defect
    python -m forgis.defect debug path/to/hover.jpg --out /tmp/x.png

Accepted dataset folders (searched recursively): the orchestrator's hover log (`data/inspect/<date>/index.jsonl`:
file, label, target_color), `scripts/capture_blocks.py` output (`labels.jsonl`: file, label like
`blue_good_03_open`), and any `index.jsonl` with file + label (+ colour).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from forgis.anomaly import BlockAnomalyScorer, extract_block_features, parse_capture_label

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "data" / "inspector" / "model.json"
COLORS = ("blue", "black", "beige")
FACES = ("open", "closed")
CANON = (160, 120)  # aligned block crop (w, h), long axis horizontal
TPL = (80, 60)  # template size (w, h)
CELL = 10  # template grid cell, px (8 x 6 cells)
LOCAL_CELL = 8  # fine interior grid cell, px (10 x 7 cells, screw-head scale) for localized missing-screw / clamp defects
NEUTRAL = (128, 128, 128)
MAX_BLOB_ASPECT = 2.2  # a candidate blob longer than this x its width is a shadow along a wall, not a block
SQUARE_ASPECT = 1.15  # min-area rect closer to square than this: align it in all four 90-degree turns
SPLIT_MIN_Z = 2.5  # unlabelled data: two face clusters must be at least this far apart to count as open/closed
MIN_GOOD_PER_KEY = 3  # fewer good images than this for a colour+face -> no model for it (fail closed)
CROP_FRAC = 0.65  # CompositeInspector's centre crop; `fit` applies the same to full frames
TAU_MARGIN = 1.3  # tau = margin x the worst leave-one-out score of the good images (1.3: synthetic sweep) ...
TAU_FLOOR = {"outline": 0.25, "appearance": 1.0, "local": 1.5, "features": 1.5}  # ... but never below these. Outline 0.25:
# 1 px of edge jitter moves a 10 px cell ~0.1, a missing foot ~0.4-0.9
NORM_STD_FLOOR = 8.0  # grey levels: a near-uniform (closed) face isn't blown up into noise by the normalisation


# ----- segmentation ------------------------------------------------------------------------------------------------

def colour_masks(bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Per-colour boolean masks: forgis.fallback_pick.detect_blocks' HSV thresholds, beige slightly wider."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    glare = (v > 248) & (s < 25)
    return {
        "blue": (h >= 92) & (h <= 138) & (s >= 55) & (v >= 35) & ~glare,
        "black": (v <= 68) & (s <= 120) & ~glare,
        # beige slightly wider than detect_blocks (h 10-38, s <= 135, v <= 246): a lit closed face reaches v ~250
        "beige": (h >= 8) & (h <= 40) & (s >= 22) & (s <= 140) & (v >= 115) & (v <= 250) & ~glare,
    }


@dataclass
class Block:
    color: str
    color_conf: float
    contour: np.ndarray
    mask: np.ndarray  # uint8 0/255, full image size, filled silhouette
    center: tuple[float, float]
    rect: tuple  # cv2.minAreaRect


def find_block(bgr: np.ndarray, max_center_dist_frac: float = 0.35, min_area_frac: float = 0.003,
               max_area_frac: float = 0.12) -> Block | None:
    """The block whose silhouette is nearest the image centre (the hover centres cam2 over its target).

    At the hover (camera ~26 cm over the block) a block covers ~2-4 % of the centre crop; blobs over 12 % are the
    bin's shadowed floor or the gripper's black parts (seen on the cell, 2026-12-12), not a block."""
    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    masks = colour_masks(bgr)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cx0, cy0 = w / 2.0, h / 2.0
    best: tuple[float, str, np.ndarray] | None = None
    for color, m in masks.items():
        mu8 = m.astype(np.uint8) * 255
        # CLOSE before OPEN: the beige WTN 4's open face is thin walls + metal + gaps, and opening first shreds it
        # below min_area (0/5 beige found on the cell, 2026-12-12; 36/36 shots right with this order)
        mu8 = cv2.morphologyEx(mu8, cv2.MORPH_CLOSE, kernel)
        mu8 = cv2.morphologyEx(mu8, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mu8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if not (min_area_frac * w * h <= area <= max_area_frac * w * h):
                continue
            mom = cv2.moments(cnt)
            if mom["m00"] <= 0:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bx <= 1 or by <= 1 or bx + bw >= w - 1 or by + bh >= h - 1:
                continue  # touches the crop's edge: a wall shadow or the gripper, never the centred target
            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            if max(rw, rh) > MAX_BLOB_ASPECT * max(1.0, min(rw, rh)):
                continue  # long and thin: a shadow along a wall (blocks are <= 1.3:1)
            cx, cy = mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]
            d = math.hypot(cx - cx0, cy - cy0)
            if d > max_center_dist_frac * min(w, h):
                continue
            if best is None or d < best[0]:
                best = (d, color, cnt)
    if best is None:
        return None
    _, color, cnt = best
    sil = np.zeros((h, w), np.uint8)
    cv2.drawContours(sil, [cnt], -1, 255, thickness=cv2.FILLED)
    inside = sil > 0
    n = max(1, int(np.count_nonzero(inside)))
    own = masks[color] & inside
    share = float(np.count_nonzero(own)) / n
    # pixels another colour claims that this one doesn't: the masks overlap (dark blue is also "black"), and
    # counting the overlap against the block capped good blue/black below the gate's 0.85 (Yubo's review)
    other = max((float(np.count_nonzero(m & inside & ~own)) / n for c, m in masks.items() if c != color), default=0.0)
    color_conf = float(np.clip(share / max(1e-6, share + other), 0.0, 1.0))
    mom = cv2.moments(cnt)
    center = (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"])
    return Block(color, color_conf, cnt, sil, center, cv2.minAreaRect(cnt))


# ----- features ----------------------------------------------------------------------------------------------------

def face_features(bgr: np.ndarray, block: Block) -> np.ndarray:
    """[metal fraction, edge density] inside the (slightly eroded) silhouette."""
    inner = cv2.erode(block.mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    if np.count_nonzero(inner) < 30:
        inner = block.mask > 0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    metal = ((s < 18) & (v > 170)) if block.color == "beige" else ((s < 45) & (v > 140))
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    edges = cv2.Canny(gray, 60, 150) > 0
    n = float(np.count_nonzero(inner))
    return np.array([np.count_nonzero(metal & inner) / n, np.count_nonzero(edges & inner) / n], np.float32)


@dataclass
class Aligned:
    crop: np.ndarray  # CANON, BGR, background neutral grey
    mask: np.ndarray  # TPL, float 0..1
    gray: np.ndarray  # TPL, float, grey normalised (zero mean, unit std) inside the silhouette, 0 outside
    sat: np.ndarray  # TPL, float, saturation normalised the same way (metal is colourless, the plastic isn't)


def align(bgr: np.ndarray, block: Block) -> list[Aligned]:
    """The block rotated so its long axis is horizontal and resized to a fixed size, in both 180-degree turns; a
    near-square block (the beige WTN 4, 40.7 x 40.9 mm) has no long axis, so all four 90-degree turns."""
    (cx, cy), (rw, rh), angle = block.rect
    if rw < rh:
        angle += 90.0
        rw, rh = rh, rw
    turns = [(angle, rw, rh)]
    if rw <= SQUARE_ASPECT * max(1.0, rh):
        side = max(rw, rh)
        turns = [(angle, side, side), (angle + 90.0, side, side)]
    out: list[Aligned] = []
    for ang, tw, th in turns:
        out.extend(_align_at(bgr, block, cx, cy, ang, tw, th))
    return out


def _align_at(bgr: np.ndarray, block: Block, cx: float, cy: float, angle: float, rw: float, rh: float) -> list[Aligned]:
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=NEUTRAL)
    rmask = cv2.warpAffine(block.mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    rot[rmask == 0] = NEUTRAL
    mw, mh = rw * 1.08 + 4, rh * 1.08 + 4
    x0, y0 = int(round(cx - mw / 2)), int(round(cy - mh / 2))
    x1, y1 = int(round(cx + mw / 2)), int(round(cy + mh / 2))
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        rot = cv2.copyMakeBorder(rot, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=NEUTRAL)
        rmask = cv2.copyMakeBorder(rmask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = cv2.resize(rot[y0:y1, x0:x1], CANON, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(rmask[y0:y1, x0:x1], TPL, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    out = []
    for c, m in ((crop, mask), (cv2.rotate(crop, cv2.ROTATE_180), cv2.rotate(mask, cv2.ROTATE_180))):
        inside = m > 0.5
        chans = []
        for raw in (cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[..., 1]):
            g = cv2.resize(raw, TPL, interpolation=cv2.INTER_AREA).astype(np.float32)
            if np.count_nonzero(inside) > 10:
                g = (g - float(g[inside].mean())) / max(float(g[inside].std()), NORM_STD_FLOOR)
            g[~inside] = 0.0
            chans.append(g)
        out.append(Aligned(c, m, chans[0], chans[1]))
    return out


def _cells(a: np.ndarray, cell: int = CELL) -> np.ndarray:
    h, w = a.shape
    return a[: h // cell * cell, : w // cell * cell].reshape(h // cell, cell, w // cell, cell).mean(axis=(1, 3))


@dataclass
class Template:
    mask: np.ndarray
    gray: np.ndarray
    gray_std: np.ndarray
    sat: np.ndarray
    sat_std: np.ndarray

    FIELDS = ("mask", "gray", "gray_std", "sat", "sat_std")

    @classmethod
    def of(cls, alis: Sequence[Aligned]) -> "Template":
        g, s = np.stack([a.gray for a in alis]), np.stack([a.sat for a in alis])
        return cls(np.mean([a.mask for a in alis], axis=0), g.mean(0), np.maximum(g.std(0), 0.35), s.mean(0),
                   np.maximum(s.std(0), 0.35))

    def _align_cost(self, a: Aligned) -> float:
        mask_l1 = float(np.mean(np.abs(a.mask - self.mask)))
        union = np.maximum(a.mask, self.mask) > 0.5
        if np.any(union):
            app_l1 = float(np.mean((np.abs(a.gray - self.gray) + np.abs(a.sat - self.sat))[union]))
        else:
            app_l1 = 0.0
        return mask_l1 + 0.15 * app_l1

    def pick(self, alis: Sequence[Aligned]) -> Aligned:
        """The candidate rotation (0/180 or 0/90/180/270) whose silhouette + appearance match the template best."""
        return min(alis, key=self._align_cost)

    def outline(self, a: Aligned) -> float:
        return float(_cells(np.abs(a.mask - self.mask)).max())

    def appearance(self, a: Aligned) -> float:
        union = np.maximum(a.mask, self.mask) > 0.5
        z = np.maximum(np.abs(a.gray - self.gray) / self.gray_std, np.abs(a.sat - self.sat) / self.sat_std) * union
        cov = _cells(union.astype(np.float32))
        cz = np.where(cov >= 0.3, _cells(z) / np.maximum(cov, 1e-6), 0.0)
        return float(np.mean(np.sort(cz.ravel())[-2:]))  # the two worst cells

    def local_defect(self, a: Aligned) -> float:
        """Worst screw-scale (8x8 px) cell strictly inside the eroded silhouette: catches a single missing screw or
        clamp without being diluted by 10x10 top-2 averaging, while ignoring silhouette-boundary alignment jitter."""
        union = (np.maximum(a.mask, self.mask) > 0.5).astype(np.uint8)
        inner = cv2.erode(union, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        if not np.any(inner):
            return 0.0
        z = np.maximum(np.abs(a.gray - self.gray) / self.gray_std, np.abs(a.sat - self.sat) / self.sat_std) * inner
        cov = _cells(inner.astype(np.float32), LOCAL_CELL)
        cz = np.where(cov >= 0.6, _cells(z, LOCAL_CELL) / np.maximum(cov, 1e-6), 0.0)
        return float(cz.max())

    def to_json(self) -> dict[str, Any]:
        return {k: np.round(getattr(self, k), 3).tolist() for k in self.FIELDS}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Template":
        return cls(*(np.asarray(d[k], np.float32) for k in cls.FIELDS))


def _feature_score(scorer: BlockAnomalyScorer, key: str, a: Aligned) -> float:
    return float(scorer.score_features(key, extract_block_features(a.crop, crop_frac=1.0)))


# ----- model -------------------------------------------------------------------------------------------------------

DEFAULT_FACE = {"metal": 0.04, "edges": 0.10}  # before any fit: metal or edges above these -> open


class InspectorModel:
    def __init__(self, data: dict[str, Any] | None = None) -> None:
        self.data = data or {}
        self.scorer = BlockAnomalyScorer()
        self.templates: dict[str, Template] = {}
        for key, k in (self.data.get("keys") or {}).items():
            self.scorer.models[key] = {"mean": np.asarray(k["features"]["mean"], np.float32),
                                       "std": np.asarray(k["features"]["std"], np.float32),
                                       "count": np.array([k.get("count", 1)], np.int32)}
            self.templates[key] = Template.from_json(k["template"])

    def face(self, color: str, ff: np.ndarray) -> tuple[str, float]:
        fm = (self.data.get("face") or {}).get(color)
        if fm:
            z = (ff - np.asarray(fm["mean"], np.float32)) / np.asarray(fm["std"], np.float32)
            d_open = float(np.linalg.norm(z - np.asarray(fm["open"], np.float32)))
            d_closed = float(np.linalg.norm(z - np.asarray(fm["closed"], np.float32)))
            conf = abs(d_open - d_closed) / max(1e-6, d_open + d_closed)  # 0 = halfway, 1 = on a centre
            return ("open" if d_open < d_closed else "closed"), float(min(1.0, 0.5 + conf))
        metal, edges = float(ff[0]), float(ff[1])
        is_open = metal > DEFAULT_FACE["metal"] or edges > DEFAULT_FACE["edges"]
        margin = max(metal / DEFAULT_FACE["metal"], edges / DEFAULT_FACE["edges"])
        return ("open" if is_open else "closed"), float(min(0.8, 0.5 + 0.5 * min(1.0, abs(margin - 1.0))))

    def has(self, key: str) -> bool:
        return key in self.templates

    def scores(self, key: str, alis: Sequence[Aligned]) -> dict[str, float]:
        """Each score divided by its tau: 1.0 = at the threshold; keeps the best-matching rotation."""
        tpl, tau = self.templates[key], self.data["keys"][key]["tau"]
        has_local = "local" in tau
        best: dict[str, float] | None = None
        best_worst = float("inf")
        for a in alis:
            s = {
                "outline": tpl.outline(a) / tau["outline"],
                "appearance": tpl.appearance(a) / tau["appearance"],
                "features": _feature_score(self.scorer, key, a) / tau["features"],
            }
            if has_local:
                s["local"] = tpl.local_defect(a) / tau["local"]
            worst = max(s.values())
            if worst < best_worst:
                best_worst = worst
                best = s
        assert best is not None
        return best


_cache: dict[str, Any] = {"path": None, "mtime": None, "model": None}


def model_path() -> Path:
    return Path(os.environ.get("FORGIS_DEFECT_MODEL") or DEFAULT_MODEL)


def load_model(path: Path | None = None) -> InspectorModel:
    """The fitted model, reloaded when its file changes; an empty model (face defaults only) when there's none."""
    p = Path(path) if path else model_path()
    try:
        mtime = p.stat().st_mtime
    except OSError:
        mtime = None
    if _cache["model"] is None or _cache["path"] != str(p) or _cache["mtime"] != mtime:
        data = json.loads(p.read_text(encoding="utf-8")) if mtime is not None else {}
        _cache.update(path=str(p), mtime=mtime, model=InspectorModel(data))
    return _cache["model"]


# ----- the verdict -------------------------------------------------------------------------------------------------

def inspect(bgr: np.ndarray, model: InspectorModel | None = None) -> dict[str, Any]:
    """CompositeInspector's defect_fn: a dict with color, intact, confidence, face, anomaly_score,
    anomaly_threshold, outline_ok, defect_reason, explanation, source."""
    model = model or load_model()
    block = find_block(bgr)
    if block is None:
        return {"color": None, "intact": False, "confidence": 0.0, "face": "unknown", "outline_ok": False,
                "defect_reason": "no block found near the image centre (fail-closed)", "source": "forgis.defect"}
    ff = face_features(bgr, block)
    face, face_conf = model.face(block.color, ff)
    key = f"{block.color}_{face}"
    out: dict[str, Any] = {"color": block.color, "face": face, "source": "forgis.defect",
                           "explanation": f"{block.color} ({block.color_conf:.2f}), {face} side up ({face_conf:.2f}); "
                                          f"metal {ff[0]:.3f}, edges {ff[1]:.3f}"}
    if not model.has(key):
        if face == "closed":
            # Stanley, 2026-12-12 20:33: classify only with the OPEN side seen; a block lying closed side up is
            # flipped first. With no closed-face model there's nothing to reject it on, so report "no visible
            # defect" and let the gate flip it (it never kits a closed face: require_open_face).
            out.update(intact=True, confidence=round(block.color_conf, 3), outline_ok=True, defect_reason="",
                       explanation=out["explanation"] + "; closed side up: flip to see the open side")
            return out
        out.update(intact=False, confidence=0.0, outline_ok=True,
                   defect_reason=f"no fitted inspector model for {block.color}/{face} yet (fail-closed)")
        return out
    s = model.scores(key, align(bgr, block))
    anomaly = max(s["appearance"], s["features"], s.get("local", 0.0))
    outline_ok = s["outline"] < 1.0
    out.update(anomaly_score=round(anomaly, 3), anomaly_threshold=1.0, outline_ok=outline_ok,
               explanation=out["explanation"] + "; " + ", ".join(f"{k} {v:.2f}" for k, v in s.items()) + " (x tau)")
    if anomaly >= 1.0 or not outline_ok:
        bad = [f"{k} {v:.2f}x tau" for k, v in s.items() if v >= 1.0]
        out.update(intact=False, confidence=0.9, defect_reason="looks unlike the good blocks: " + ", ".join(bad))
        return out
    worst = max(s.values())
    anomaly_conf = 0.7 + 0.3 * min(1.0, (1.0 - worst) / 0.1)  # 0.85 at 5 % below tau: closer -> unsure (gate)
    # The face's own confidence isn't in the min: a misread face is scored against the other face's template and
    # fails it (open and closed look nothing alike), so it can't slip through; with few fitted images the face
    # centres are noisy and would turn clear cases into false rejects (seen on the cell: 0.84 for a clear open face).
    out.update(intact=True, confidence=round(float(min(block.color_conf, anomaly_conf)), 3), defect_reason="")
    return out


# ----- datasets, fit, eval -----------------------------------------------------------------------------------------

@dataclass
class Sample:
    path: Path
    label: str  # "good" | "defect" | other
    color: str | None  # expected colour if known
    face: str | None  # labelled face if known
    block_id: str | None = None  # the physical block, when the label says (capture_blocks' <colour>_<good>_<id>_...)


def iter_samples(folders: Iterable[Path | str]) -> list[Sample]:
    out: list[Sample] = []
    for folder in folders:
        for index in sorted(Path(folder).rglob("*.jsonl")):
            if index.name not in ("index.jsonl", "labels.jsonl"):
                continue
            for line in index.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                img = index.parent / rec.get("file", "")
                if not img.is_file():
                    continue
                raw = str(rec.get("label") or "")
                parsed = parse_capture_label(raw)
                if parsed:  # capture_blocks: <colour>_<good|defect>_<id>_<face>
                    color, good, bid, face, _detail = parsed
                    out.append(Sample(img, "good" if good else "defect", color, face if face in FACES else None,
                                      f"{color}_{bid}" if bid else None))
                else:
                    color = rec.get("target_color") or rec.get("colour") or rec.get("color")
                    out.append(Sample(img, raw.strip().lower() or "unlabelled", color if color in COLORS else None,
                                      rec.get("face") if rec.get("face") in FACES else None))
    return out


def read_crop(path: Path, full_frame: bool | None = None) -> np.ndarray | None:
    """An image as inspect() sees it: torn rows repaired and, for full cam2 frames, CompositeInspector's centre crop."""
    from forgis.inspector import center_crop_jpeg

    data = path.read_bytes()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    if full_frame is None:
        full_frame = img.shape[1] >= 800
    if full_frame:
        img = cv2.imdecode(np.frombuffer(center_crop_jpeg(data, CROP_FRAC, repair_tears=True), np.uint8),
                           cv2.IMREAD_COLOR)
    return img


def _clear_split(z: np.ndarray, lab: np.ndarray, c: np.ndarray,
                 ffs: np.ndarray | None = None, color: str | None = None) -> bool:
    """A 2-means split is a real open/closed split only if both groups have >= 2 images, their standardized centres
    are >= SPLIT_MIN_Z apart, AND (when raw features are supplied) the two clusters physically straddle DEFAULT_FACE
    with a real raw edge/metal gap. Prevents noisy single-face hover logs from being split into fake open/closed."""
    if not (min(np.count_nonzero(lab == 0), np.count_nonzero(lab == 1)) >= 2
            and float(np.linalg.norm(c[1] - c[0])) >= SPLIT_MIN_Z):
        return False
    if ffs is not None and color is not None:
        raw_closed = ffs[lab == 0].mean(0)
        raw_open = ffs[lab == 1].mean(0)
        default_model = InspectorModel()
        if default_model.face(color, raw_closed)[0] != "closed":
            return False
        if default_model.face(color, raw_open)[0] != "open":
            return False
        if (raw_open[1] - raw_closed[1] < 0.04) and (raw_open[0] - raw_closed[0] < 0.03):
            return False
    return True


def _two_means(z: np.ndarray, iters: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Split standardized face features into two clusters; centre 1 is the one with more edges (open)."""
    order = np.argsort(z[:, 1])
    c = np.stack([z[order[: max(1, len(z) // 2)]].mean(0), z[order[len(z) // 2:]].mean(0)])
    lab = np.zeros(len(z), int)
    for _ in range(iters):
        lab = np.argmin(np.linalg.norm(z[:, None, :] - c[None], axis=2), axis=1)
        for k in (0, 1):
            if np.any(lab == k):
                c[k] = z[lab == k].mean(0)
    if c[0][1] > c[1][1]:
        c, lab = c[::-1].copy(), 1 - lab
    return lab, c


def _robust_max(v: Sequence[float]) -> float:
    """The second-worst leave-one-out score once there are >= 4 (else the worst): one mislabelled good image
    (a defective block in the good set) can't then open its whole defect class (Yubo's review)."""
    return float(sorted(v)[-2]) if len(v) >= 4 else float(max(v))


def _fit_key(key: str, alis_list: list[list[Aligned]], groups: Sequence[str] | None = None
             ) -> tuple[dict[str, Any], list[float], list[float], list[float]]:
    """Template + feature model + taus for one colour/face from its good images (all turns of each). With `groups`
    (the physical block of each image) and >= 2 blocks, tau comes from leaving one BLOCK out at a time (PLAN.md
    §5.2), which sees how much good blocks differ from each other; else one image at a time."""
    # Align to a single sharp reference first so 0/90/180/270 deg square-block turns never blur iteration 0.
    ref = Template.of([alis_list[0][0]])
    chosen = [ref.pick(a) for a in alis_list]
    for _ in range(3):  # settle which turn is which against the evolving template
        tpl = Template.of(chosen)
        chosen = [tpl.pick(a) for a in alis_list]
    tpl = Template.of(chosen)
    feats = [extract_block_features(a.crop, crop_frac=1.0) for a in chosen]
    scorer = BlockAnomalyScorer()
    scorer.fit_features(key, feats)
    loo: dict[str, list[float]] = {"outline": [], "appearance": [], "local": [], "features": []}
    if not groups or len(set(groups)) < 2:
        groups = [str(j) for j in range(len(chosen))]
    for g in sorted(set(groups)):  # leave one block (or image) out
        keep = [k for k in range(len(chosen)) if groups[k] != g]
        if len(keep) < 2:
            continue
        t2 = Template.of([chosen[k] for k in keep])
        s2 = BlockAnomalyScorer()
        s2.fit_features(key, [feats[k] for k in keep])
        for j in (k for k in range(len(chosen)) if groups[k] == g):
            a = t2.pick(alis_list[j])
            loo["outline"].append(t2.outline(a))
            loo["appearance"].append(t2.appearance(a))
            loo["local"].append(t2.local_defect(a))
            loo["features"].append(_feature_score(s2, key, a))
    tau = {k: max(TAU_MARGIN * _robust_max(v), TAU_FLOOR[k]) for k, v in loo.items()}
    m = scorer.models[key]
    entry = {"count": len(chosen), "tau": tau, "template": tpl.to_json(),
             "features": {"mean": m["mean"].tolist(), "std": m["std"].tolist()}}
    return entry, loo["outline"], loo["appearance"], loo["features"]


def fit(samples: Sequence[Sample]) -> tuple[dict[str, Any], list[str]]:
    """Fit face centres and, per colour+face, the good-block template, feature model and taus."""
    report: list[str] = []
    rows = []  # (sample, colour, face features, alignments)
    for s in samples:
        img = read_crop(s.path)
        block = find_block(img) if img is not None else None
        if block is None:
            report.append(f"skip (no block): {s.path.name}")
            continue
        if s.color and block.color != s.color:
            report.append(f"skip (saw {block.color}, expected {s.color}): {s.path.name}")
            continue
        rows.append((s, block.color, face_features(img, block), align(img, block)))

    data: dict[str, Any] = {"version": 3, "fitted_at": time.strftime("%Y-%m-%d %H:%M:%S"), "face": {}, "keys": {},
                            "counts": {}}
    faces: dict[int, str] = {}
    for color in COLORS:
        idx = [i for i, r in enumerate(rows) if r[1] == color]
        if not idx:
            continue
        ffs = np.stack([rows[i][2] for i in idx])
        mu, sd = ffs.mean(0), np.maximum(ffs.std(0), 1e-3)
        z = (ffs - mu) / sd
        labelled = [rows[i][0].face for i in idx]
        cen = None
        if all(f in FACES for f in labelled):  # labelled: trust the labels, even when only one face was shot
            assign, how = labelled, "labels"
            if len(set(labelled)) == 2:
                cen = {f: z[[j for j, lf in enumerate(labelled) if lf == f]].mean(0) for f in FACES}
            else:
                how += f" (only {labelled[0]}: no face model, defaults classify at run time)"
        elif any(f in FACES for f in labelled):
            present = {f for f in labelled if f in FACES}
            if len(present) == 2:
                cen = {f: z[[j for j, lf in enumerate(labelled) if lf == f]].mean(0) for f in FACES}
                assign = [
                    lf if lf in FACES else (
                        "open" if np.linalg.norm(z[j] - cen["open"]) < np.linalg.norm(z[j] - cen["closed"])
                        else "closed"
                    )
                    for j, lf in enumerate(labelled)
                ]
                how = "partial labels (labelled centres for unlabelled)"
            else:
                default_model = InspectorModel()
                assign = [lf if lf in FACES else default_model.face(color, ffs[j])[0] for j, lf in enumerate(labelled)]
                how = f"partial labels (only {next(iter(present))} labelled; defaults for unlabelled, no face model)"
        elif len(idx) >= 4 and _clear_split(z, *_two_means(z), ffs=ffs, color=color):
            lab, c = _two_means(z)
            cen = {"closed": c[0], "open": c[1]}
            assign, how = ["open" if k == 1 else "closed" for k in lab], "2-means (more edges = open)"
        else:
            assign, how = [InspectorModel().face(color, f)[0] for f in ffs], "defaults (too few images)"
        if cen is not None:
            data["face"][color] = {"mean": mu.tolist(), "std": sd.tolist(), "open": cen["open"].tolist(),
                                   "closed": cen["closed"].tolist()}
        for j, i in enumerate(idx):
            faces[i] = assign[j]
        report.append(f"{color}: {len(idx)} images, face by {how}: "
                      f"{sum(a == 'open' for a in assign)} open / {sum(a == 'closed' for a in assign)} closed")

    for color in COLORS:
        for face in FACES:
            key = f"{color}_{face}"
            good = [i for i, r in enumerate(rows) if r[1] == color and faces.get(i) == face and r[0].label == "good"]
            data["counts"][key] = len(good)
            if len(good) < MIN_GOOD_PER_KEY:
                if good:
                    report.append(f"{key}: {len(good)} good image(s), need {MIN_GOOD_PER_KEY}: no model (fail-closed)")
                continue
            ids = [rows[i][0].block_id or "" for i in good]
            groups = ids if all(ids) else None
            entry, lo, la, lf = _fit_key(key, [rows[i][3] for i in good], groups)
            data["keys"][key] = entry
            t = entry["tau"]
            how = f"{len(set(groups))} blocks, leave-one-block-out" if groups and len(set(groups)) >= 2 else "leave-one-image-out"
            report.append(f"{key}: {len(good)} good ({how}); max outline {max(lo):.3f} appearance {max(la):.2f} "
                          f"features {max(lf):.2f} -> tau {t['outline']:.3f} / {t['appearance']:.2f} / {t['features']:.2f}")
    return data, report


def evaluate(samples: Sequence[Sample], model: InspectorModel) -> list[str]:
    lines, stats = [], {}
    for s in samples:
        img = read_crop(s.path)
        v = inspect(img, model) if img is not None else {"intact": False, "defect_reason": "unreadable"}
        verdict = "INTACT" if v.get("intact") else "REJECT"
        st = stats.setdefault(s.label, [0, 0])
        st[0] += 1
        st[1] += verdict == ("REJECT" if s.label == "defect" else "INTACT")
        lines.append(f"{s.label:>9} {verdict:>6} {v.get('color') or '?':>5} {v.get('face', '?'):>7} "
                     f"anomaly {v.get('anomaly_score', float('nan')):5.2f} conf {v.get('confidence', 0):.2f}  "
                     f"{s.path.name}  {v.get('defect_reason', '')}")
    for label, (n, ok) in sorted(stats.items()):
        lines.append(f"== {label}: {ok}/{n} {'rejected' if label == 'defect' else 'passed'}")
    return lines


def debug_image(bgr: np.ndarray, model: InspectorModel | None = None) -> np.ndarray:
    v = inspect(bgr, model)
    out = bgr.copy()
    block = find_block(bgr)
    if block is not None:
        cv2.drawContours(out, [block.contour], -1, (0, 255, 0) if v.get("intact") else (0, 0, 255), 2)
    text = f"{v.get('color')} {v.get('face')} {'INTACT' if v.get('intact') else 'REJECT'} {v.get('confidence', 0):.2f}"
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(out, (v.get("defect_reason") or "")[:90], (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Workstream C inspector: fit / eval / debug")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit on dataset folders (good blocks only; defect images are only scored)")
    f.add_argument("folders", nargs="+")
    f.add_argument("--out", default=None, help=f"model path (default {DEFAULT_MODEL})")
    e = sub.add_parser("eval", help="verdict per image with the current model")
    e.add_argument("folders", nargs="+")
    d = sub.add_parser("debug", help="draw the verdict on one image")
    d.add_argument("image")
    d.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "fit":
        samples = iter_samples(args.folders)
        print(f"{len(samples)} images ({sum(s.label == 'good' for s in samples)} good) in {', '.join(args.folders)}")
        data, report = fit(samples)
        out = Path(args.out) if args.out else model_path()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(out)  # atomic: a running UI never reads half a file
        print("\n".join(report))
        print(f"model -> {out}  (colour/face models: {', '.join(sorted(data['keys'])) or 'none'})")
        summary = [ln for ln in evaluate(samples, InspectorModel(data)) if ln.startswith("==")]
        print("in-sample check (goods were fitted on, so only the defect line is a real test):")
        print("\n".join(summary))
        return 0
    if args.cmd == "eval":
        print("\n".join(evaluate(iter_samples(args.folders), load_model())))
        return 0
    img = read_crop(Path(args.image))
    if img is None:
        print("unreadable image")
        return 1
    cv2.imwrite(args.out, debug_image(img))
    print(json.dumps(inspect(img), default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
