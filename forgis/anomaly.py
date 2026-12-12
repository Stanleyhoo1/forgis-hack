"""Fast local unseen-defect anomaly scorer for Challenge 3 terminal blocks (OpenCV + NumPy only).

Designed for Workstream C (Inspector):
  - Fits per-colour reference statistics ONLY on good blocks (e.g. Stanley's data/blocks/labels.jsonl).
  - Scores any new wrist-cam crop in ~10 ms on CPU using multi-cue features (normalized LAB/HSV histograms +
    Sobel edge-orientation/energy grid + downsampled luminance structural signature).
  - High anomaly distance flags even UNSEEN judge-introduced defects (Challenge 3 stretch goal), working either
    standalone or combined with Cosmos Reason 2 for a recall-biased ensemble.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

VALID_COLORS = ("blue", "black", "beige")

_LABEL_RE = re.compile(
    r"^(?P<color>blue|black|beige)_(?P<status>good|defect)(?:_(?P<id>[a-z0-9]+))?(?:_(?P<face>open|closed|top|bottom|side|front|back))?(?:_(?P<detail>.+))?$"
)


@dataclass(frozen=True)
class BlockSample:
    path: Path
    label: str
    color: str
    intact: bool
    block_id: str
    face: str
    detail: str


def parse_capture_label(label: str) -> tuple[str, bool, str, str, str] | None:
    """Parse scripts/capture_blocks.py label format: <colour>_<good|defect>_<id>_<face>[_<what>]."""
    m = _LABEL_RE.match(label.strip().lower())
    if not m:
        return None
    return (
        m.group("color"),
        m.group("status") == "good",
        m.group("id") or "",
        m.group("face") or "unknown",
        m.group("detail") or "",
    )


def load_capture_dataset(folder: Path | str) -> list[BlockSample]:
    """Load labelled images captured by scripts/capture_blocks.py (labels.jsonl in folder)."""
    root = Path(folder)
    index = root / "labels.jsonl"
    if not index.is_file():
        raise FileNotFoundError(f"No labels.jsonl found in {root}")
    samples: list[BlockSample] = []
    for line in index.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        parsed = parse_capture_label(rec.get("label", ""))
        if parsed is None:
            continue
        color, intact, bid, face, detail = parsed
        img_path = root / rec["file"]
        if img_path.is_file():
            samples.append(BlockSample(img_path, rec["label"], color, intact, bid, face, detail))
    return samples


def extract_block_features(
    bgr: np.ndarray,
    crop_frac: float = 0.65,
    bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Compute a compact, exposure-resilient feature vector for a block ROI.

    If `bbox` = (x, y, w, h) from a detector is provided, crops directly around that box (with 10% padding);
    otherwise falls back to a centered `crop_frac` crop (assuming the wrist camera centred the block).
    Feature layout: [0:48] LAB histograms, [48:144] 16 spatial cells x 6 gradient features, [144:208] 8x8 luminance.
    """
    if bgr is None or bgr.size == 0:
        raise ValueError("Empty image")
    h, w = bgr.shape[:2]
    if bbox is not None:
        bx, by, bw, bh = bbox
        pad_x, pad_y = int(0.1 * bw), int(0.1 * bh)
        x0, y0 = max(0, bx - pad_x), max(0, by - pad_y)
        x1, y1 = min(w, bx + bw + pad_x), min(h, by + bh + pad_y)
        roi = bgr[y0:y1, x0:x1] if (x1 > x0 + 8 and y1 > y0 + 8) else bgr
    elif 0.1 <= crop_frac < 1.0:
        cw, ch = max(16, int(w * crop_frac)), max(16, int(h * crop_frac))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        roi = bgr[y0 : y0 + ch, x0 : x0 + cw]
    else:
        roi = bgr

    roi_s = cv2.resize(roi, (128, 128), interpolation=cv2.INTER_AREA)

    # 1. Normalized LAB colour histograms (16 bins per channel -> 48 dims), excluding blown-out highlights
    lab = cv2.cvtColor(roi_s, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(roi_s, cv2.COLOR_BGR2HSV)
    valid = ~((hsv[..., 2] > 248) & (hsv[..., 1] < 25))
    mask = (valid.astype(np.uint8) * 255) if int(np.count_nonzero(valid)) > 50 else None
    hist_parts = []
    for ch in range(3):
        hist = cv2.calcHist([lab], [ch], mask, [16], [0, 256]).ravel().astype(np.float32)
        s = float(hist.sum())
        hist_parts.append(hist / s if s > 0 else hist)

    # 2. Local contrast-normalized grayscale (CLAHE reduces exposure drift) + 4x4 Sobel gradient energy/orientation
    gray = cv2.cvtColor(roi_s, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray).astype(np.float32) / 255.0
    gx = cv2.Sobel(clahe, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(clahe, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi)  # 0..1

    grid_feats = []
    cell = 32  # 4x4 cells across 128x128
    for r in range(4):
        for c in range(4):
            m_cell = mag[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            a_cell = ang[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell]
            # Mean/std edge energy + 4 orientation bins weighted by magnitude
            ori_hist, _ = np.histogram(a_cell, bins=4, range=(0.0, 1.0), weights=m_cell)
            ori_sum = float(ori_hist.sum()) + 1e-6
            grid_feats.extend([float(m_cell.mean()), float(m_cell.std()), *(ori_hist / ori_sum).tolist()])

    # 3. Structural 8x8 downsampled CLAHE luminance patch (64 dims)
    patch = cv2.resize(clahe, (8, 8), interpolation=cv2.INTER_AREA).ravel()
    patch = (patch - patch.mean()) / (patch.std() + 1e-5)

    return np.concatenate([*hist_parts, np.asarray(grid_feats, dtype=np.float32), patch.astype(np.float32)])


class BlockAnomalyScorer:
    """Per-colour good-block reference model using standardized diagonal distance (fast, zero-GPU)."""

    def __init__(self, crop_frac: float = 0.65, z_threshold: float = 2.6, floor_std: float = 0.08) -> None:
        self.crop_frac = float(crop_frac)
        self.z_threshold = float(z_threshold)
        self.floor_std = float(floor_std)
        self.models: dict[str, dict[str, np.ndarray]] = {}

    def fit_features(self, color: str, features: Sequence[np.ndarray]) -> None:
        if not features:
            return
        mat = np.vstack([np.asarray(f, dtype=np.float32) for f in features])
        mean = mat.mean(axis=0)
        std = np.maximum(mat.std(axis=0), self.floor_std)
        self.models[color] = {"mean": mean, "std": std, "count": np.array([len(mat)], dtype=np.int32)}

    def fit_images(self, color: str, images_bgr: Sequence[np.ndarray]) -> None:
        feats = [extract_block_features(img, crop_frac=self.crop_frac) for img in images_bgr]
        self.fit_features(color, feats)

    def score_features(self, color: str, feat: np.ndarray) -> float:
        """Return combined global RMS + local top-2 spatial cell z-score (higher = more anomalous).

        Combining local cell peak with global RMS prevents small localized defects (e.g., 1 missing M3 screw
        affecting 1-2 of the 16 4x4 grid cells) from being diluted across all 208 features.
        """
        if color not in self.models:
            return float("inf")
        ref = self.models[color]
        z = (np.asarray(feat, dtype=np.float32) - ref["mean"]) / ref["std"]
        global_rms = float(np.sqrt(np.mean(z * z)))
        # Indices [48:144] are 16 spatial cells x 6 gradient features each
        if z.size >= 144:
            cells = z[48:144].reshape(16, 6)
            cell_rms = np.sqrt(np.mean(cells * cells, axis=1))
            top2_local = float(np.mean(np.sort(cell_rms)[-2:]))
            return 0.5 * global_rms + 0.5 * top2_local
        return global_rms

    def score_image(
        self, color: str, bgr: np.ndarray, bbox: tuple[int, int, int, int] | None = None
    ) -> tuple[float, bool]:
        """Return (anomaly_score, is_intact) where is_intact=True iff score <= z_threshold."""
        feat = extract_block_features(bgr, crop_frac=self.crop_frac, bbox=bbox)
        score = self.score_features(color, feat)
        return round(score, 4), bool(score <= self.z_threshold)

    def save(self, path: Path | str) -> None:
        payload: dict[str, Any] = {
            "crop_frac": self.crop_frac,
            "z_threshold": self.z_threshold,
            "floor_std": self.floor_std,
            "models": {
                c: {
                    "mean": m["mean"].tolist(),
                    "std": m["std"].tolist(),
                    "count": int(m["count"][0]),
                }
                for c, m in self.models.items()
            },
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "BlockAnomalyScorer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        scorer = cls(
            crop_frac=data.get("crop_frac", 0.65),
            z_threshold=data.get("z_threshold", 2.6),
            floor_std=data.get("floor_std", 0.08),
        )
        for c, m in data.get("models", {}).items():
            scorer.models[c] = {
                "mean": np.asarray(m["mean"], dtype=np.float32),
                "std": np.asarray(m["std"], dtype=np.float32),
                "count": np.array([m.get("count", 1)], dtype=np.int32),
            }
        return scorer
