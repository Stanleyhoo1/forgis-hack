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

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
import numpy as np

VALID_COLORS = ("blue", "black", "beige")

COLOR_ALIASES: dict[str, str] = {
    "blue": "blue",
    "blues": "blue",
    "black": "black",
    "blacks": "black",
    "beige": "beige",
    "beiges": "beige",
    "tan": "beige",
    "grey": "beige",
    "gray": "beige",
    "cream": "beige",
    "white": "beige",
    "ivory": "beige",
    "light": "beige",
}

KNOWN_FACES: tuple[str, ...] = ("open", "closed", "top", "bottom", "side", "front", "back")
_KNOWN_FACES_SET = frozenset(KNOWN_FACES)
_GOOD_STATUS_TOKENS = frozenset({"good", "intact", "ok"})
_DEFECT_STATUS_TOKENS = frozenset({"defect", "defective", "bad"})
_ID_TOKEN_RE = re.compile(r"^(?:[a-z]{0,5}\d+[a-z0-9]*|\d+[a-z0-9]*)$")
_ID_PREFIX_TOKENS = frozenset({"b", "blk", "block", "id", "rs", "wtn"})


def normalize_block_color(raw: str | None) -> str | None:
    """Normalize a colour name or light-colour alias (grey/gray/tan/cream/white/ivory) to VALID_COLORS."""
    if not raw:
        return None
    return COLOR_ALIASES.get(raw.strip().lower())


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
    """Parse scripts/capture_blocks.py label format: <colour>_<good|defect>[_<id>][_<face>][_<what>].

    Also handles hyphens (preserved by capture_blocks.py), light-colour aliases (grey/gray/tan/cream/white/ivory),
    status aliases (intact/ok, bad/defective), omitted <id> (e.g. blue_good_open), and blocks.csv-style
    <colour>_<id>_<good|defect>[_<face>][_<what>] (e.g. blue_01_good_open).
    """
    cleaned = (label or "").strip().lower()
    if not cleaned:
        return None
    tokens = [t for t in re.split(r"[_-]+", cleaned) if t]
    if len(tokens) < 2:
        return None

    color = normalize_block_color(tokens[0])
    if color is None:
        return None

    prefix_id = ""
    if tokens[1] in _GOOD_STATUS_TOKENS or tokens[1] in _DEFECT_STATUS_TOKENS:
        intact = tokens[1] in _GOOD_STATUS_TOKENS
        rest = tokens[2:]
    elif (
        len(tokens) >= 3
        and _ID_TOKEN_RE.match(tokens[1])
        and (tokens[2] in _GOOD_STATUS_TOKENS or tokens[2] in _DEFECT_STATUS_TOKENS)
    ):
        prefix_id = tokens[1]
        intact = tokens[2] in _GOOD_STATUS_TOKENS
        rest = tokens[3:]
    else:
        return None

    face_idx = next((i for i, tok in enumerate(rest) if tok in _KNOWN_FACES_SET), None)
    if face_idx is not None:
        face = rest[face_idx]
        pre = rest[:face_idx]
        post = rest[face_idx + 1 :]
        if prefix_id:
            block_id = prefix_id
            detail_tokens = pre + post
        elif not pre:
            block_id = ""
            detail_tokens = post
        elif len(pre) == 1:
            block_id = pre[0]
            detail_tokens = post
        elif len(pre) == 2 and (
            ((pre[0] in COLOR_ALIASES or pre[0] in _ID_PREFIX_TOKENS) and _ID_TOKEN_RE.match(pre[1]))
            or (_ID_TOKEN_RE.match(pre[0]) and len(pre[1]) <= 2)
        ):
            block_id = "_".join(pre)
            detail_tokens = post
        else:
            block_id = ""
            detail_tokens = pre + post
        detail = "_".join(detail_tokens)
    else:
        face = "unknown"
        if prefix_id:
            block_id = prefix_id
            detail = "_".join(rest)
        elif not rest:
            block_id = ""
            detail = ""
        elif (
            len(rest) >= 2
            and (rest[0] in COLOR_ALIASES or rest[0] in _ID_PREFIX_TOKENS)
            and _ID_TOKEN_RE.match(rest[1])
        ):
            block_id = f"{rest[0]}_{rest[1]}"
            detail = "_".join(rest[2:])
        elif _ID_TOKEN_RE.match(rest[0]):
            block_id = rest[0]
            detail = "_".join(rest[1:])
        else:
            block_id = ""
            detail = "_".join(rest)

    return color, intact, block_id, face, detail


def _parse_capture_record(rec: dict[str, Any], root: Path) -> BlockSample | None:
    """Parse one labels.jsonl / manifest JSONL record into a BlockSample (None if unparseable or missing file)."""
    raw_file = rec.get("file") or rec.get("path") or rec.get("image")
    if not raw_file:
        return None
    img_path = Path(str(raw_file))
    if not img_path.is_absolute():
        img_path = root / img_path
    if not img_path.is_file():
        return None

    raw_label = str(rec.get("label") or "").strip()
    parsed = parse_capture_label(raw_label) if raw_label else None
    if parsed is not None:
        color, intact, bid, face, detail = parsed
        if not bid and rec.get("block_id"):
            bid = str(rec["block_id"]).strip()
        if face == "unknown" and rec.get("face"):
            cand_face = str(rec["face"]).strip().lower()
            if cand_face in _KNOWN_FACES_SET:
                face = cand_face
        if not detail and (rec.get("defect_type") or rec.get("detail")):
            detail = str(rec.get("defect_type") or rec.get("detail") or "").strip()
        return BlockSample(img_path, raw_label, color, intact, bid, face, detail)

    # Fallback for explicit manifest records (eval_cosmos_gate.py schema: color/colour + intact/status/label)
    color = normalize_block_color(str(rec.get("color") or rec.get("colour") or ""))
    if color is None:
        return None
    if "intact" in rec and rec["intact"] is not None:
        intact = bool(rec["intact"])
    else:
        status_tok = (raw_label or str(rec.get("status") or rec.get("ground_truth") or "")).strip().lower()
        if status_tok in _GOOD_STATUS_TOKENS:
            intact = True
        elif status_tok in _DEFECT_STATUS_TOKENS:
            intact = False
        else:
            return None
    bid = str(rec.get("block_id") or "").strip()
    face_raw = str(rec.get("face") or "").strip().lower()
    face = face_raw if face_raw in _KNOWN_FACES_SET else "unknown"
    detail = str(rec.get("defect_type") or rec.get("detail") or "").strip()
    label = raw_label or f"{color}_{'good' if intact else 'defect'}"
    return BlockSample(img_path, label, color, intact, bid, face, detail)


def load_capture_dataset_with_stats(folder: Path | str) -> tuple[list[BlockSample], dict[str, int]]:
    """Load labelled images from labels.jsonl (or a direct .jsonl manifest path) plus skip counters."""
    p = Path(folder)
    if p.is_file():
        index = p
        root = p.parent
    else:
        root = p
        index = root / "labels.jsonl"
    if not index.is_file():
        raise FileNotFoundError(f"No labels.jsonl found in {root}")

    samples: list[BlockSample] = []
    stats = {"total_lines": 0, "loaded": 0, "skipped_unparseable": 0, "skipped_missing_file": 0}
    for line in index.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        stats["total_lines"] += 1
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            stats["skipped_unparseable"] += 1
            continue
        if not isinstance(rec, dict):
            stats["skipped_unparseable"] += 1
            continue
        raw_file = rec.get("file") or rec.get("path") or rec.get("image")
        if raw_file:
            img_path = Path(str(raw_file))
            if not img_path.is_absolute():
                img_path = root / img_path
            if not img_path.is_file():
                stats["skipped_missing_file"] += 1
                continue
        sample = _parse_capture_record(rec, root)
        if sample is None:
            stats["skipped_unparseable"] += 1
            continue
        samples.append(sample)
        stats["loaded"] += 1
    return samples, stats


def load_capture_dataset(folder: Path | str) -> list[BlockSample]:
    """Load labelled images captured by scripts/capture_blocks.py (labels.jsonl in folder)."""
    samples, _ = load_capture_dataset_with_stats(folder)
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
    if cv2 is None:
        raise ImportError("OpenCV (cv2) is required for extract_block_features")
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
        norm_color = normalize_block_color(color) or color
        if not features:
            return
        mat = np.vstack([np.asarray(f, dtype=np.float32) for f in features])
        mean = mat.mean(axis=0)
        std = np.maximum(mat.std(axis=0), self.floor_std)
        self.models[norm_color] = {"mean": mean, "std": std, "count": np.array([len(mat)], dtype=np.int32)}

    def fit_images(self, color: str, images_bgr: Sequence[np.ndarray]) -> None:
        feats = [extract_block_features(img, crop_frac=self.crop_frac) for img in images_bgr]
        self.fit_features(color, feats)

    def score_features(self, color: str, feat: np.ndarray) -> float:
        """Return combined global RMS + local top-2 spatial cell z-score (higher = more anomalous).

        Combining local cell peak with global RMS prevents small localized defects (e.g., 1 missing M3 screw
        affecting 1-2 of the 16 4x4 grid cells) from being diluted across all 208 features.
        """
        norm_color = normalize_block_color(color) or color
        if norm_color not in self.models:
            return float("inf")
        ref = self.models[norm_color]
        arr = np.asarray(feat, dtype=np.float32)
        if arr.shape != ref["mean"].shape or ref["std"].shape != ref["mean"].shape:
            return float("inf")
        std = np.maximum(ref["std"], 1e-6)
        z = (arr - ref["mean"]) / std
        if not np.all(np.isfinite(z)):
            return float("inf")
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
        """Return (anomaly_score, is_intact) where is_intact=True iff finite score < z_threshold (PLAN.md §5.3)."""
        feat = extract_block_features(bgr, crop_frac=self.crop_frac, bbox=bbox)
        score = self.score_features(color, feat)
        is_intact = bool(np.isfinite(score) and score < self.z_threshold)
        return (round(score, 4) if np.isfinite(score) else float("inf")), is_intact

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
            norm_c = normalize_block_color(c) or c
            scorer.models[norm_c] = {
                "mean": np.asarray(m["mean"], dtype=np.float32),
                "std": np.maximum(np.asarray(m["std"], dtype=np.float32), 1e-6),
                "count": np.array([m.get("count", 1)], dtype=np.int32),
            }
        return scorer
