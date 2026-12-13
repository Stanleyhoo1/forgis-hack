#!/usr/bin/env python3
"""Reference-comparison Cosmos Reason 2 PLAN.md §5.3 vote-promotion gate evaluator.

Evaluates an OpenAI-compatible Cosmos Reason 2 vision endpoint (Brev vLLM or NVIDIA NIM)
in either 2-image reference-comparison mode (`--mode ref-compare`, default) or 1-image
zero-shot baseline mode (`--mode single`) against the exact PLAN.md §5.3 vote-promotion gate:

  - Good false rejects == 0 (PLAN.md §5.3: 0 false rejects on 13 good blocks x 2 faces, incl. beige)
  - Per-colour false-reject budgets: beige <= 0, black <= 1, blue <= 2
  - Per-call latency strictly < 3.0 s
  - Defect recall (and unseen-defect recall when tagged)

Examples:
    python scripts/eval_cosmos_gate.py data/blocks --base-url http://localhost:8000/v1 \\
        --mode ref-compare --repair-torn-rows \\
        --output-json reports/cosmos_gate.json --output-md reports/cosmos_gate.md --strict

    python scripts/eval_cosmos_gate.py --manifest data/manifest.jsonl \\
        --base-url https://integrate.api.nvidia.com/v1 --model nvidia/Cosmos-Reason2-8B
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    from PIL import Image as PILImage  # type: ignore[import-not-found]
except ImportError:
    PILImage = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forgis.inspector import detect_torn_rows, repair_torn_rows  # noqa: E402
from forgis.kit_state import VALID_COLORS  # noqa: E402

try:
    from forgis.anomaly import parse_capture_label  # noqa: E402
except ImportError:
    _FALLBACK_LABEL_RE = re.compile(
        r"^(?P<color>blue|black|beige)_(?P<status>good|defect)"
        r"(?:_(?P<id>[a-z0-9]+))?"
        r"(?:_(?P<face>open|closed|top|bottom|side|front|back))?"
        r"(?:_(?P<detail>.+))?$"
    )

    def parse_capture_label(label: str) -> tuple[str, bool, str, str, str] | None:  # type: ignore[misc]
        m = _FALLBACK_LABEL_RE.match(label.strip().lower())
        if not m:
            return None
        return (
            m.group("color"),
            m.group("status") == "good",
            m.group("id") or "",
            m.group("face") or "unknown",
            m.group("detail") or "",
        )

# ---------------------------------------------------------------------------
# PLAN.md §5.3 exact gate constants
# ---------------------------------------------------------------------------
PLAN_5_3_MAX_GOOD_FALSE_REJECTS = 0
PLAN_5_3_FALSE_REJECT_BUDGET: dict[str, int] = {
    "beige": 0,
    "black": 1,
    "blue": 2,
}
PLAN_5_3_LATENCY_CAP_S = 3.0
PLAN_5_3_TARGET_GOOD_VIEWS = 26  # 13 good blocks x 2 faces (including beige)

DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_MODEL = "nvidia/Cosmos-Reason2-8B"
DEFAULT_TIMEOUT_S = 15.0
DEFAULT_MAX_TOKENS = 512
DEFAULT_MIN_CONFIDENCE = 0.5
DEFAULT_MIN_DEFECT_RECALL = 1.0
DEFAULT_MIN_UNSEEN_RECALL = 1.0

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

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

KNOWN_FACES = ("open", "closed", "top", "bottom", "side", "front", "back")

GOOD_VERDICT_TOKENS = {"good", "intact", "ok", "pass", "passed", "clean", "normal"}
DEFECT_VERDICT_TOKENS = {"defect", "defective", "bad", "fail", "failed", "reject", "damaged", "broken"}

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
REF_COMPARE_SYSTEM_PROMPT = (
    "You are an industrial quality-control vision inspector for DIN-rail terminal blocks "
    "(RS PRO 878-7496 and Wieland WTN 4) in blue, black, or beige plastic housings.\n"
    "You will receive TWO images of the SAME colour terminal block:\n"
    "  - Image 1 (INTACT REFERENCE): a verified undamaged, complete reference block.\n"
    "  - Image 2 (CANDIDATE): the block to inspect.\n"
    "Compare Image 2 directly against Image 1 to detect ANY physical defect, including missing clamp screw, "
    "cracked or chipped housing, snapped or bent DIN-rail mounting foot, missing metal clamp/busbar, "
    "deformation, foreign marks, or ANY unseen/novel structural anomaly.\n"
    "IMPORTANT: Ignore normal variations in camera angle, position, rotation, lighting brightness, reflections, "
    "or background clutter. Only mark verdict as 'defect' when Image 2 shows concrete physical damage or "
    "missing/altered hardware compared to Image 1. Do NOT falsely reject intact blocks.\n"
    "Respond ONLY with a single JSON object (no extra prose after the JSON) with keys:\n"
    '  "verdict": "good" or "defect"\n'
    '  "confidence": float in [0.0, 1.0]\n'
    '  "defect_type": short snake_case label ("none" if good, e.g. "missing_screw", "crack", "snapped_foot", "unseen_damage")\n'
    '  "reason": concise 1-sentence visual comparison explaining why the candidate matches or differs from the reference'
)

SINGLE_SYSTEM_PROMPT = (
    "You are an industrial quality-control vision inspector for DIN-rail terminal blocks "
    "(RS PRO 878-7496 and Wieland WTN 4) in blue, black, or beige plastic housings.\n"
    "Inspect the terminal block in the image for ANY physical defect: missing clamp screw, cracked or chipped "
    "housing, snapped or bent DIN-rail mounting foot, missing metal clamp/busbar, deformation, foreign marks, "
    "or any unseen/novel structural anomaly.\n"
    "Ignore normal camera angle, lighting, or background differences. If you are unsure whether the block is "
    "intact, set verdict to 'defect' with lower confidence.\n"
    "Respond ONLY with a single JSON object (no extra prose after the JSON) with keys:\n"
    '  "verdict": "good" or "defect"\n'
    '  "confidence": float in [0.0, 1.0]\n'
    '  "defect_type": short snake_case label ("none" if good)\n'
    '  "reason": concise 1-sentence visual explanation'
)


# ---------------------------------------------------------------------------
# Secret redaction & URL helpers
# ---------------------------------------------------------------------------
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{4,}", flags=re.I)
_AUTH_HEADER_RE = re.compile(r"(Authorization\s*[:=]\s*)([^\r\n,\"']+)", flags=re.I)
_KNOWN_KEY_PREFIX_RE = re.compile(r"\b(?:nvapi|sk)-[A-Za-z0-9_\-]{6,}\b")
_QUERY_SECRET_RE = re.compile(r"([?&](?:api[_-]?key|token|secret|key)=)([^&\s\"']+)", flags=re.I)
_URL_USERINFO_RE = re.compile(r"(https?://)([^/@\s]+)@")


def resolve_api_key(env: Mapping[str, str] | None = None) -> tuple[str, str]:
    """Read API key from COSMOS_REASON_API_KEY or NVIDIA_API_KEY. Returns (key, source_name)."""
    source = os.environ if env is None else env
    for var in ("COSMOS_REASON_API_KEY", "NVIDIA_API_KEY"):
        val = source.get(var, "").strip()
        if val:
            return val, var
    return "", "none"


def sanitize_url(url: str) -> str:
    """Strip any embedded credentials or secret query parameters from a URL before logging/saving."""
    cleaned = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", url)
    cleaned = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
    return cleaned


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact API keys, Bearer tokens, Authorization headers, and URL credentials from text."""
    if not text:
        return text
    out = text
    secrets_to_mask: list[str] = []
    for var in ("COSMOS_REASON_API_KEY", "NVIDIA_API_KEY"):
        v = os.environ.get(var, "").strip()
        if v:
            secrets_to_mask.append(v)
    for s in extra_secrets:
        if s and s.strip():
            secrets_to_mask.append(s.strip())
    # Mask longest secrets first to avoid partial matches.
    for secret in sorted(set(secrets_to_mask), key=len, reverse=True):
        out = out.replace(secret, "[REDACTED]")
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", out)
    out = _KNOWN_KEY_PREFIX_RE.sub("[REDACTED]", out)
    out = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", out)
    out = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", out)
    return out


def normalize_chat_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible base URL into a /chat/completions endpoint URL (preserving query/fragment)."""
    url = base_url.strip()
    if not url:
        url = DEFAULT_BASE_URL
    parsed = urllib.parse.urlsplit(url)
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        new_path = path
    elif path.endswith("/v1") or re.search(r"/v\d+[a-z0-9_-]*$", path):
        new_path = f"{path}/chat/completions"
    else:
        new_path = f"{path}/v1/chat/completions"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, new_path, parsed.query, parsed.fragment))


# ---------------------------------------------------------------------------
# Dataset & Reference Selection
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EvalSample:
    path: Path
    color: str
    intact: bool
    face: str = "unknown"
    block_id: str = ""
    defect_type: str = ""
    unseen_defect: bool = False
    label: str = ""


@dataclass(frozen=True)
class SampleOutcome:
    path: str
    color: str
    face: str
    block_id: str
    ground_truth_intact: bool
    unseen_defect: bool
    reference_path: str | None
    reference_mode: str
    torn_rows_detected: int
    torn_rows_repaired: int
    pred_verdict: str
    pred_intact: bool
    confidence: float
    defect_type: str
    reason: str
    latency_s: float
    error: str
    outcome: str


def normalize_color(raw: str | None) -> str | None:
    if not raw:
        return None
    return COLOR_ALIASES.get(raw.strip().lower())


def _infer_face_from_text(text: str) -> str:
    tokens = re.split(r"[^a-z0-9]+", text.lower())
    for face in KNOWN_FACES:
        if face in tokens:
            return face
    return "unknown"


def _infer_unseen_from_record(rec: Mapping[str, Any], path: Path | None = None, detail: str = "") -> bool:
    if rec.get("unseen_defect") is True or rec.get("unseen") is True:
        return True
    for key in ("category", "defect_category", "split", "defect_type", "detail"):
        val = str(rec.get(key) or "").strip().lower()
        if val in ("unseen_defect", "unseen", "novel_defect", "novel") or "unseen" in val:
            return True
    tags = rec.get("tags")
    if isinstance(tags, (list, tuple, set)):
        for tag in tags:
            t = str(tag).strip().lower()
            if t in ("unseen_defect", "unseen", "novel_defect") or "unseen" in t:
                return True
    if "unseen" in detail.lower():
        return True
    if path is not None:
        parts_lower = [p.lower() for p in path.parts]
        if any("unseen" in p for p in parts_lower):
            return True
    return False


def _parse_manifest_line(
    rec: Mapping[str, Any],
    base_dir: Path,
    line_no: int,
) -> EvalSample:
    raw_path = rec.get("path") or rec.get("file") or rec.get("image")
    if not raw_path:
        raise ValueError(f"Manifest line {line_no}: missing 'path' / 'file' / 'image' field")
    img_path = Path(str(raw_path))
    if not img_path.is_absolute():
        img_path = (base_dir / img_path).resolve()
    if not img_path.is_file():
        raise FileNotFoundError(f"Manifest line {line_no}: image not found: {img_path}")

    raw_label = str(rec.get("label") or "").strip()
    parsed_capture = parse_capture_label(raw_label) if raw_label else None

    # Determine colour
    color = normalize_color(str(rec.get("color") or rec.get("colour") or ""))
    if color is None and parsed_capture is not None:
        color = parsed_capture[0]
    if color is None:
        for parent_name in (img_path.parent.name, img_path.parent.parent.name):
            color = normalize_color(parent_name)
            if color is not None:
                break
    if color is None:
        raise ValueError(f"Manifest line {line_no}: could not determine valid colour for {img_path}")

    # Determine ground-truth intact
    if "intact" in rec and rec["intact"] is not None:
        intact = bool(rec["intact"])
    elif parsed_capture is not None:
        intact = parsed_capture[1]
    elif raw_label.lower() in GOOD_VERDICT_TOKENS:
        intact = True
    elif raw_label.lower() in DEFECT_VERDICT_TOKENS:
        intact = False
    else:
        status_field = str(rec.get("status") or rec.get("ground_truth") or "").strip().lower()
        if status_field in GOOD_VERDICT_TOKENS:
            intact = True
        elif status_field in DEFECT_VERDICT_TOKENS:
            intact = False
        else:
            raise ValueError(f"Manifest line {line_no}: could not determine good/bad label for {img_path}")

    block_id = str(rec.get("block_id") or (parsed_capture[2] if parsed_capture else "") or "").strip()
    face = str(rec.get("face") or (parsed_capture[3] if parsed_capture else "") or "").strip().lower()
    if not face or face == "unknown":
        face = _infer_face_from_text(img_path.stem)
    detail = str(rec.get("defect_type") or rec.get("detail") or (parsed_capture[4] if parsed_capture else "") or "").strip()
    unseen = (not intact) and _infer_unseen_from_record(rec, path=img_path, detail=detail)
    label = raw_label or f"{color}_{'good' if intact else 'defect'}"

    return EvalSample(
        path=img_path,
        color=color,
        intact=intact,
        face=face,
        block_id=block_id,
        defect_type=detail,
        unseen_defect=unseen,
        label=label,
    )


def load_manifest(
    manifest_path: Path,
    dataset_dir: Path | None = None,
    *,
    skip_unparseable: bool = False,
) -> list[EvalSample]:
    """Load evaluation samples from a JSONL manifest file."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    base_dir = dataset_dir.resolve() if dataset_dir is not None else manifest_path.resolve().parent
    samples: list[EvalSample] = []
    skipped = 0
    for idx, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
            samples.append(_parse_manifest_line(rec, base_dir=base_dir, line_no=idx))
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            if not skip_unparseable:
                raise
            skipped += 1
    if skipped:
        print(
            f"Note: skipped {skipped} non-block/unparseable record(s) in {manifest_path.name}",
            file=sys.stderr,
        )
    return samples


def _scan_class_dir(class_dir: Path, intact: bool) -> list[EvalSample]:
    samples: list[EvalSample] = []
    if not class_dir.is_dir():
        return samples
    for color_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
        color = normalize_color(color_dir.name)
        if color is None:
            continue
        for img_path in sorted(p for p in color_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            rel_parts = img_path.relative_to(color_dir).parts
            stem = img_path.stem
            parsed = parse_capture_label(stem)
            if parsed is not None:
                _, _, block_id, face, detail = parsed
            else:
                block_id = ""
                face = _infer_face_from_text(" ".join(rel_parts))
                detail = rel_parts[0] if len(rel_parts) > 1 else ""
                m_id = re.search(r"(?:^|[_-])(?:id|blk|block)?(\d{1,3})(?:[_-]|$)", stem.lower())
                if m_id:
                    block_id = m_id.group(1)
            unseen = (not intact) and (
                any("unseen" in part.lower() for part in rel_parts) or "unseen" in detail.lower()
            )
            samples.append(
                EvalSample(
                    path=img_path.resolve(),
                    color=color,
                    intact=intact,
                    face=face,
                    block_id=block_id,
                    defect_type=detail,
                    unseen_defect=unseen,
                    label=f"{color}_{'good' if intact else 'defect'}_{stem}",
                )
            )
    return samples


def load_dataset(dataset_dir: Path | None = None, manifest_path: Path | None = None) -> list[EvalSample]:
    """Load samples from --manifest JSONL, good/<colour> & bad/<colour> dirs, or capture_blocks labels.jsonl."""
    if manifest_path is not None:
        samples = load_manifest(manifest_path, dataset_dir=dataset_dir)
        if not samples:
            raise ValueError(f"No samples found in manifest: {manifest_path}")
        return samples

    if dataset_dir is None:
        raise ValueError("Provide either a dataset directory or --manifest <path.jsonl>.")
    root = dataset_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    good_dir = root / "good"
    bad_dirs = [d for d in (root / "bad", root / "defect", root / "defects") if d.is_dir()]
    if good_dir.is_dir() or bad_dirs:
        samples = _scan_class_dir(good_dir, intact=True)
        for bd in bad_dirs:
            samples.extend(_scan_class_dir(bd, intact=False))
        if not samples:
            raise ValueError(f"Found good/bad folders in {root}, but no valid <colour>/*.jpg|png images.")
        return samples

    labels_jsonl = root / "labels.jsonl"
    if labels_jsonl.is_file():
        samples = load_manifest(labels_jsonl, dataset_dir=root, skip_unparseable=True)
        if not samples:
            raise ValueError(f"No parseable samples found in {labels_jsonl}")
        return samples

    raise ValueError(
        f"No supported dataset layout found in {root}. Expected good/<colour>/ & bad/<colour>/ "
        "subdirectories or labels.jsonl."
    )


def load_reference_dir(ref_dir: Path) -> list[EvalSample]:
    """Load explicit intact reference photos from --ref-dir."""
    root = ref_dir.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Reference directory not found: {root}")

    refs: list[EvalSample] = []
    if (root / "good").is_dir():
        refs.extend(_scan_class_dir(root / "good", intact=True))
    if not refs:
        refs.extend(_scan_class_dir(root, intact=True))
    if not refs and (root / "labels.jsonl").is_file():
        refs.extend(
            s for s in load_manifest(root / "labels.jsonl", dataset_dir=root, skip_unparseable=True) if s.intact
        )
    if not refs:
        for img_path in sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
            stem_tokens = re.split(r"[^a-z0-9]+", img_path.stem.lower())
            color = next((normalize_color(tok) for tok in stem_tokens if normalize_color(tok) is not None), None)
            if color is None:
                continue
            refs.append(
                EvalSample(
                    path=img_path.resolve(),
                    color=color,
                    intact=True,
                    face=_infer_face_from_text(img_path.stem),
                    label=f"ref_{color}_{img_path.stem}",
                )
            )
    if not refs:
        raise ValueError(f"No intact reference images found in {root}")
    return refs


def select_reference(
    sample: EvalSample,
    good_pool: Sequence[EvalSample],
    ref_pool: Sequence[EvalSample] | None = None,
) -> EvalSample | None:
    """Select an intact reference photo of the same colour using leave-one-out (NEVER self-paired)."""
    sample_resolved = sample.path.resolve()

    def _pick_from(pool: Sequence[EvalSample]) -> EvalSample | None:
        candidates = [
            g
            for g in pool
            if g.intact and g.color == sample.color and g.path.resolve() != sample_resolved
        ]
        if not candidates:
            return None

        def _rank(g: EvalSample) -> tuple[int, int, str]:
            same_face = 0 if (sample.face != "unknown" and g.face == sample.face) else 1
            diff_block = 0 if (sample.block_id and g.block_id and g.block_id != sample.block_id) else 1
            return (same_face, diff_block, str(g.path.resolve()))

        candidates.sort(key=_rank)
        return candidates[0]

    if ref_pool:
        picked = _pick_from(ref_pool)
        if picked is not None:
            return picked
    return _pick_from(good_pool)


# ---------------------------------------------------------------------------
# Image preprocessing (OpenCV primary; Pillow + NumPy fallback when cv2 absent)
# ---------------------------------------------------------------------------
def _detect_torn_rows_numpy(bgr: np.ndarray, abs_thresh: float = 14.0, mult_thresh: float = 5.0) -> np.ndarray:
    """Pure-NumPy mirror of forgis.inspector.detect_torn_rows when cv2 is not installed."""
    if bgr is None or bgr.shape[0] < 8:
        return np.zeros(0 if bgr is None else bgr.shape[0], dtype=bool)
    # Match OpenCV BGR2GRAY weights: 0.114*B + 0.587*G + 0.299*R
    gray = (
        0.114 * bgr[..., 0].astype(np.float32)
        + 0.587 * bgr[..., 1].astype(np.float32)
        + 0.299 * bgr[..., 2].astype(np.float32)
    )
    row_diff = np.mean(np.abs(np.diff(gray, axis=0)), axis=1)
    med = float(np.median(row_diff))
    thresh = max(abs_thresh, med * mult_thresh)
    spikes = np.flatnonzero(row_diff > thresh)
    mask = np.zeros(bgr.shape[0], dtype=bool)
    if spikes.size == 0:
        return mask
    bands: list[tuple[int, int]] = []
    start = int(spikes[0])
    prev = start
    for idx in spikes[1:]:
        idx_i = int(idx)
        if idx_i - prev <= 16:
            prev = idx_i
        else:
            bands.append((start, prev + 1))
            start = prev = idx_i
    bands.append((start, prev + 1))
    for a, b in bands:
        if b - a >= 2:
            mask[max(0, a) : min(bgr.shape[0], b + 1)] = True
    return mask


def _repair_torn_rows_with_fallback(bgr: np.ndarray, max_band_rows: int = 32) -> tuple[np.ndarray, int, int]:
    """Reuse forgis.inspector.detect_torn_rows/repair_torn_rows (falling back to pure NumPy if cv2 absent)."""
    try:
        mask = detect_torn_rows(bgr)
        detected = int(np.count_nonzero(mask))
        if detected == 0:
            return bgr, 0, 0
        repaired_bgr, num_repaired = repair_torn_rows(bgr, max_band_rows=max_band_rows)
        return repaired_bgr, detected, int(num_repaired)
    except ImportError:
        mask = _detect_torn_rows_numpy(bgr)
        detected = int(np.count_nonzero(mask))
        if detected == 0:
            return bgr, 0, 0
        out = bgr.copy()
        h = bgr.shape[0]
        repaired = 0
        r = 0
        while r < h:
            if not mask[r]:
                r += 1
                continue
            end = r
            while end < h and mask[end]:
                end += 1
            band_len = end - r
            if band_len <= max_band_rows:
                top = r - 1 if r > 0 else end
                bot = end if end < h else r - 1
                if 0 <= top < h and 0 <= bot < h:
                    top_row = out[top].astype(np.float32)
                    bot_row = out[bot].astype(np.float32)
                    for k in range(band_len):
                        alpha = (k + 1) / float(band_len + 1)
                        out[r + k] = np.clip((1.0 - alpha) * top_row + alpha * bot_row, 0, 255).astype(np.uint8)
                    repaired += band_len
            r = end
        return out, detected, repaired


def _read_bgr_image(path: Path) -> np.ndarray:
    if cv2 is not None:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError(f"Could not decode image: {path}")
        return bgr
    if PILImage is not None:
        with PILImage.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if rgb.size == 0:
            raise ValueError(f"Could not decode image: {path}")
        return rgb[..., ::-1].copy()
    raise RuntimeError("Neither OpenCV (cv2) nor Pillow (PIL) is installed to decode images.")


def _encode_bgr_jpeg(bgr: np.ndarray, jpeg_quality: int) -> bytes:
    if cv2 is not None:
        ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            raise ValueError("Failed to JPEG-encode image via cv2")
        return encoded.tobytes()
    if PILImage is not None:
        rgb = bgr[..., ::-1]
        buf = io.BytesIO()
        PILImage.fromarray(rgb).save(buf, format="JPEG", quality=int(jpeg_quality))
        return buf.getvalue()
    raise RuntimeError("Neither OpenCV (cv2) nor Pillow (PIL) is installed to encode JPEG images.")


def _resize_bgr(bgr: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if PILImage is not None:
        rgb = bgr[..., ::-1]
        resized = PILImage.fromarray(rgb).resize((new_w, new_h), PILImage.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.uint8)[..., ::-1].copy()
    raise RuntimeError("Neither OpenCV (cv2) nor Pillow (PIL) is installed to resize images.")


def prepare_image_jpeg(
    path: Path,
    repair_tears: bool = False,
    crop_frac: float = 1.0,
    max_image_dim: int = 0,
    jpeg_quality: int = 92,
) -> tuple[bytes, int, int]:
    """Read image, optionally run GigE torn-row repair / crop / resize, and return (jpeg_bytes, detected, repaired)."""
    if (
        not repair_tears
        and not (0.1 <= crop_frac < 1.0)
        and max_image_dim <= 0
        and cv2 is None
        and PILImage is None
        and path.suffix.lower() in (".jpg", ".jpeg")
    ):
        return path.read_bytes(), 0, 0

    bgr = _read_bgr_image(path)

    torn_detected = 0
    torn_repaired = 0
    if repair_tears:
        bgr, torn_detected, torn_repaired = _repair_torn_rows_with_fallback(bgr)

    if 0.1 <= crop_frac < 1.0:
        h, w = bgr.shape[:2]
        cw, ch = max(16, int(w * crop_frac)), max(16, int(h * crop_frac))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        bgr = bgr[y0 : y0 + ch, x0 : x0 + cw]

    if max_image_dim > 0:
        h, w = bgr.shape[:2]
        longest = max(h, w)
        if longest > max_image_dim:
            scale = max_image_dim / float(longest)
            bgr = _resize_bgr(bgr, max(1, int(round(w * scale))), max(1, int(round(h * scale))))

    return _encode_bgr_jpeg(bgr, jpeg_quality=jpeg_quality), torn_detected, torn_repaired


# ---------------------------------------------------------------------------
# Prompt payload builder & strict VLM JSON parser
# ---------------------------------------------------------------------------
def build_chat_payload(
    *,
    mode: str,
    color: str,
    candidate_jpeg: bytes,
    reference_jpeg: bytes | None,
    model: str,
    temperature: float = 0.0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    face: str = "unknown",
) -> tuple[dict[str, Any], str]:
    """Build OpenAI-compatible chat/completions JSON payload. Returns (payload, effective_mode)."""
    cand_b64 = base64.b64encode(candidate_jpeg).decode("ascii")
    face_note = f" ({face} face)" if face and face != "unknown" else ""

    if mode == "ref-compare" and reference_jpeg is not None:
        ref_b64 = base64.b64encode(reference_jpeg).decode("ascii")
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": f"Image 1 (INTACT REFERENCE - known-good {color} terminal block{face_note}):",
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"},
            },
            {
                "type": "text",
                "text": f"Image 2 (CANDIDATE - inspect this {color} terminal block{face_note} against Image 1):",
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{cand_b64}"},
            },
            {
                "type": "text",
                "text": (
                    f"Compare Image 2 (candidate {color} block) to Image 1 (intact reference {color} block). "
                    'Return ONLY valid JSON: {"verdict":"good|defect","confidence":0.0..1.0,'
                    '"defect_type":"none|<type>","reason":"<short explanation>"}'
                ),
            },
        ]
        payload = {
            "model": model,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "messages": [
                {"role": "system", "content": REF_COMPARE_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        return payload, "ref-compare"

    effective_mode = "single" if mode == "single" else "ref-compare-fallback-single"
    user_content_single: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Inspect this {color} DIN-rail terminal block{face_note} for any physical defect. "
                'Return ONLY valid JSON: {"verdict":"good|defect","confidence":0.0..1.0,'
                '"defect_type":"none|<type>","reason":"<short explanation>"}'
            ),
        },
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{cand_b64}"},
        },
    ]
    payload = {
        "model": model,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "messages": [
            {"role": "system", "content": SINGLE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content_single},
        ],
    }
    return payload, effective_mode


def _strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning tags (and trailing unclosed <think>...) from Cosmos Reason 2 output."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    # If output was truncated inside an unclosed <think> tag, drop the unclosed thought tail.
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.S | re.I)
    return cleaned.strip()


def _extract_json_dict(text: str) -> dict[str, Any]:
    """Extract the final valid JSON object from cleaned VLM output."""
    cleaned = _strip_think_blocks(text)
    if not cleaned:
        raise ValueError("Empty content after stripping <think> blocks")

    # 1. Direct JSON object
    try:
        direct = json.loads(cleaned)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass

    # 2. Markdown ```json ... ``` fenced block(s)
    fences = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S | re.I)
    for candidate in reversed(fences):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    # 3. Balanced JSON object scan via JSONDecoder.raw_decode
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    pos = 0
    while True:
        idx = cleaned.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                found.append(obj)
            pos = max(idx + 1, end_idx)
        except json.JSONDecodeError:
            pos = idx + 1

    if not found:
        raise ValueError(f"No JSON object found in response: {cleaned[:140]!r}")

    # Prefer the last object containing verdict or intact key.
    for obj in reversed(found):
        if "verdict" in obj or "intact" in obj:
            return obj
    return found[-1]


def parse_verdict_json(
    raw_content: str,
    *,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> tuple[str, bool, float, str, str]:
    """Parse and validate Cosmos Reason 2 JSON output into (verdict, intact, confidence, defect_type, reason).

    Raises ValueError on missing/invalid schema so the caller fails closed.
    """
    if not isinstance(raw_content, str):
        raise ValueError(f"Expected string content, got {type(raw_content).__name__}")

    obj = _extract_json_dict(raw_content)

    # Verdict resolution (supports canonical `verdict` and fallback boolean `intact`).
    if "verdict" in obj and obj["verdict"] is not None:
        raw_verdict = str(obj["verdict"]).strip().lower()
        if raw_verdict in GOOD_VERDICT_TOKENS:
            pred_intact = True
        elif raw_verdict in DEFECT_VERDICT_TOKENS:
            pred_intact = False
        else:
            raise ValueError(f"Unrecognized verdict value: {obj['verdict']!r}")
    elif "intact" in obj and isinstance(obj["intact"], bool):
        pred_intact = obj["intact"]
    else:
        raise ValueError("Response JSON missing valid 'verdict' (or boolean 'intact') field")

    # Confidence validation
    raw_conf = obj.get("confidence")
    if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
        raise ValueError(f"Response JSON missing numeric 'confidence': {raw_conf!r}")
    confidence = float(raw_conf)
    if not np.isfinite(confidence):
        raise ValueError(f"Non-finite confidence value: {raw_conf!r}")
    confidence = max(0.0, min(1.0, confidence))

    defect_type = str(obj.get("defect_type") or "").strip()
    reason = str(obj.get("reason") or obj.get("defect_reason") or "").strip()

    # Fail-closed when model claims 'good' with low confidence
    if pred_intact and confidence < min_confidence:
        pred_intact = False
        defect_type = defect_type if defect_type and defect_type.lower() != "none" else "low_confidence"
        suffix = f"confidence {confidence:.2f} < min_confidence {min_confidence:.2f} (fail-closed)"
        reason = f"{reason}; {suffix}" if reason else suffix

    verdict = "good" if pred_intact else "defect"
    if pred_intact:
        defect_type = "none"
    elif not defect_type or defect_type.lower() == "none":
        defect_type = "unspecified"
    return verdict, pred_intact, round(confidence, 4), defect_type, reason


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP client (fail-closed)
# ---------------------------------------------------------------------------
def query_cosmos_endpoint(
    *,
    chat_url: str,
    payload: Mapping[str, Any],
    api_key: str,
    timeout_s: float,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> tuple[str, bool, float, str, str, float, str]:
    """POST payload to OpenAI-compatible endpoint.

    Always fails closed on HTTP/network/timeout/parse errors.
    Returns: (verdict, pred_intact, confidence, defect_type, reason, latency_s, error_str)
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(chat_url, data=body, headers=headers, method="POST")

    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            resp_bytes = resp.read()
        latency_s = time.monotonic() - t0
    except urllib.error.HTTPError as exc:
        latency_s = time.monotonic() - t0
        err_msg = redact_secrets(f"HTTPError {exc.code}: {exc.reason}", extra_secrets=(api_key,))
        return "defect", False, 0.0, "api_error", f"fail-closed ({err_msg})", round(latency_s, 4), err_msg
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        latency_s = time.monotonic() - t0
        err_msg = redact_secrets(f"{type(exc).__name__}: {exc}", extra_secrets=(api_key,))
        kind = "timeout" if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower() else "api_error"
        return "defect", False, 0.0, kind, f"fail-closed ({err_msg})", round(latency_s, 4), err_msg

    try:
        raw = json.loads(resp_bytes.decode("utf-8"))
        choices = raw["choices"]
        if not choices or not isinstance(choices, list):
            raise ValueError("Empty 'choices' in API response")
        msg = choices[0]["message"]
        content = msg.get("content")
        if isinstance(content, list):
            # Support structured content chunks if an OpenAI-compatible server returns them
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict) and part.get("type") == "text"
            )
        if not content:
            raise ValueError("Empty message content in API response")
        verdict, pred_intact, conf, defect_type, reason = parse_verdict_json(
            content, min_confidence=min_confidence
        )
        reason = redact_secrets(reason, extra_secrets=(api_key,))
        defect_type = redact_secrets(defect_type, extra_secrets=(api_key,))
        return verdict, pred_intact, conf, defect_type, reason, round(latency_s, 4), ""
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        err_msg = redact_secrets(f"ParseError: {exc}", extra_secrets=(api_key,))
        return "defect", False, 0.0, "parse_error", f"fail-closed ({err_msg})", round(latency_s, 4), err_msg


# ---------------------------------------------------------------------------
# Evaluation loop & PLAN.md §5.3 Gate Computation
# ---------------------------------------------------------------------------
def evaluate_dataset(
    samples: Sequence[EvalSample],
    *,
    base_url: str,
    model: str,
    mode: str = "ref-compare",
    api_key: str = "",
    ref_pool: Sequence[EvalSample] | None = None,
    repair_tears: bool = False,
    crop_frac: float = 1.0,
    max_image_dim: int = 0,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    temperature: float = 0.0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> list[SampleOutcome]:
    """Run Cosmos Reason 2 evaluation over all samples."""
    chat_url = normalize_chat_url(base_url)
    good_pool = [s for s in samples if s.intact]
    jpeg_cache: dict[Path, tuple[bytes, int, int]] = {}

    def _get_jpeg(p: Path) -> tuple[bytes, int, int]:
        rp = p.resolve()
        if rp not in jpeg_cache:
            jpeg_cache[rp] = prepare_image_jpeg(
                rp,
                repair_tears=repair_tears,
                crop_frac=crop_frac,
                max_image_dim=max_image_dim,
            )
        return jpeg_cache[rp]

    outcomes: list[SampleOutcome] = []
    for sample in samples:
        cand_jpeg, torn_det, torn_rep = _get_jpeg(sample.path)
        ref_sample: EvalSample | None = None
        ref_jpeg: bytes | None = None
        if mode == "ref-compare":
            ref_sample = select_reference(sample, good_pool=good_pool, ref_pool=ref_pool)
            if ref_sample is not None:
                ref_jpeg, _, _ = _get_jpeg(ref_sample.path)

        payload, effective_mode = build_chat_payload(
            mode=mode,
            color=sample.color,
            candidate_jpeg=cand_jpeg,
            reference_jpeg=ref_jpeg,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            face=sample.face,
        )
        verdict, pred_intact, conf, defect_type, reason, latency_s, err = query_cosmos_endpoint(
            chat_url=chat_url,
            payload=payload,
            api_key=api_key,
            timeout_s=timeout_s,
            min_confidence=min_confidence,
        )

        if sample.intact:
            outcome_code = "TN" if pred_intact else "FP"
        else:
            outcome_code = "TP" if not pred_intact else "FN"

        outcomes.append(
            SampleOutcome(
                path=str(sample.path),
                color=sample.color,
                face=sample.face,
                block_id=sample.block_id,
                ground_truth_intact=sample.intact,
                unseen_defect=sample.unseen_defect,
                reference_path=str(ref_sample.path) if ref_sample is not None else None,
                reference_mode=effective_mode,
                torn_rows_detected=torn_det,
                torn_rows_repaired=torn_rep,
                pred_verdict=verdict,
                pred_intact=pred_intact,
                confidence=conf,
                defect_type=defect_type,
                reason=reason,
                latency_s=latency_s,
                error=err,
                outcome=outcome_code,
            )
        )
    return outcomes


def evaluate_gate(
    outcomes: Sequence[SampleOutcome],
    *,
    mode: str,
    base_url: str,
    model: str,
    api_key_configured: bool,
    repair_torn_rows_enabled: bool = False,
    crop_frac: float = 1.0,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    max_good_false_rejects: int = PLAN_5_3_MAX_GOOD_FALSE_REJECTS,
    per_color_budget: Mapping[str, int] | None = None,
    latency_cap_s: float = PLAN_5_3_LATENCY_CAP_S,
    min_defect_recall: float = DEFAULT_MIN_DEFECT_RECALL,
    min_unseen_recall: float = DEFAULT_MIN_UNSEEN_RECALL,
    require_full_coverage: bool = False,
) -> dict[str, Any]:
    """Compute exact PLAN.md §5.3 vote-promotion gate verdict, confusion tables, and PIPELINE.md row."""
    budgets = dict(PLAN_5_3_FALSE_REJECT_BUDGET)
    if per_color_budget:
        budgets.update(per_color_budget)

    good_outcomes = [o for o in outcomes if o.ground_truth_intact]
    bad_outcomes = [o for o in outcomes if not o.ground_truth_intact]
    unseen_bad_outcomes = [o for o in bad_outcomes if o.unseen_defect]

    tn = sum(1 for o in good_outcomes if o.pred_intact)
    fp = sum(1 for o in good_outcomes if not o.pred_intact)
    tp = sum(1 for o in bad_outcomes if not o.pred_intact)
    fn = sum(1 for o in bad_outcomes if o.pred_intact)

    unseen_tp = sum(1 for o in unseen_bad_outcomes if not o.pred_intact)
    unseen_fn = sum(1 for o in unseen_bad_outcomes if o.pred_intact)

    defect_recall = round(tp / len(bad_outcomes), 4) if bad_outcomes else None
    unseen_recall = round(unseen_tp / len(unseen_bad_outcomes), 4) if unseen_bad_outcomes else None
    good_keep_rate = round(tn / len(good_outcomes), 4) if good_outcomes else None

    api_errors = sum(1 for o in outcomes if o.error and not o.error.startswith("ParseError:"))
    parse_errors = sum(1 for o in outcomes if o.error and o.error.startswith("ParseError:"))
    torn_det_total = sum(o.torn_rows_detected for o in outcomes)
    torn_rep_total = sum(o.torn_rows_repaired for o in outcomes)

    self_paired = sum(
        1
        for o in outcomes
        if o.reference_path is not None and Path(o.reference_path).resolve() == Path(o.path).resolve()
    )

    latencies = [float(o.latency_s) for o in outcomes]
    if latencies:
        lat_min = round(float(min(latencies)), 4)
        lat_p50 = round(float(np.percentile(latencies, 50)), 4)
        lat_p95 = round(float(np.percentile(latencies, 95)), 4)
        lat_max = round(float(max(latencies)), 4)
        lat_mean = round(float(np.mean(latencies)), 4)
        over_cap = sum(1 for x in latencies if x >= latency_cap_s)
    else:
        lat_min = lat_p50 = lat_p95 = lat_max = lat_mean = 0.0
        over_cap = 0

    # Per-colour confusion breakdown
    colors_seen = list(VALID_COLORS) + sorted(
        {o.color for o in outcomes if o.color not in VALID_COLORS}
    )
    by_color: dict[str, dict[str, Any]] = {}
    for color in colors_seen:
        c_good = [o for o in good_outcomes if o.color == color]
        c_bad = [o for o in bad_outcomes if o.color == color]
        c_unseen = [o for o in unseen_bad_outcomes if o.color == color]
        c_tn = sum(1 for o in c_good if o.pred_intact)
        c_fp = sum(1 for o in c_good if not o.pred_intact)
        c_tp = sum(1 for o in c_bad if not o.pred_intact)
        c_fn = sum(1 for o in c_bad if o.pred_intact)
        c_unseen_tp = sum(1 for o in c_unseen if not o.pred_intact)
        c_budget = budgets.get(color)
        by_color[color] = {
            "good_total": len(c_good),
            "good_accepted": c_tn,
            "good_false_rejects": c_fp,
            "false_reject_budget": c_budget,
            "budget_passed": (c_fp <= c_budget) if c_budget is not None else True,
            "bad_total": len(c_bad),
            "bad_caught": c_tp,
            "bad_leaked": c_fn,
            "defect_recall": round(c_tp / len(c_bad), 4) if c_bad else None,
            "unseen_bad_total": len(c_unseen),
            "unseen_bad_caught": c_unseen_tp,
            "unseen_defect_recall": round(c_unseen_tp / len(c_unseen), 4) if c_unseen else None,
        }

    # Per-face breakdown
    face_map: dict[str, dict[str, int]] = defaultdict(
        lambda: {"good_total": 0, "good_accepted": 0, "good_false_rejects": 0, "bad_total": 0, "bad_caught": 0, "bad_leaked": 0}
    )
    for o in outcomes:
        f = face_map[o.face]
        if o.ground_truth_intact:
            f["good_total"] += 1
            if o.pred_intact:
                f["good_accepted"] += 1
            else:
                f["good_false_rejects"] += 1
        else:
            f["bad_total"] += 1
            if not o.pred_intact:
                f["bad_caught"] += 1
            else:
                f["bad_leaked"] += 1

    # Itemized PLAN.md §5.3 criteria
    criteria: list[dict[str, Any]] = []

    def _add_criterion(name: str, passed: bool | None, threshold: str, actual: Any, detail: str) -> None:
        status = "N/A" if passed is None else ("PASS" if passed else "FAIL")
        criteria.append(
            {
                "name": name,
                "status": status,
                "passed": passed,
                "threshold": threshold,
                "actual": actual,
                "detail": detail,
            }
        )

    # 1. Overall good false-reject gate (PLAN.md §5.3: 0 false rejects on good blocks)
    good_fr_ok = (len(good_outcomes) > 0) and (fp <= max_good_false_rejects)
    _add_criterion(
        "good_false_rejects",
        good_fr_ok,
        f"<= {max_good_false_rejects} (with good_samples > 0)",
        fp,
        f"{fp}/{len(good_outcomes)} good blocks falsely rejected (PLAN.md §5.3 requires 0 for Cosmos vote)",
    )

    # 2. Per-colour false-reject budgets (PLAN.md §5.3: beige 0, black <= 1, blue <= 2)
    for color in ("beige", "black", "blue"):
        c_stats = by_color[color]
        c_budget = budgets[color]
        c_fp = c_stats["good_false_rejects"]
        c_ok = c_fp <= c_budget
        _add_criterion(
            f"false_reject_budget_{color}",
            c_ok,
            f"<= {c_budget}",
            c_fp,
            f"{color} false rejects: {c_fp}/{c_stats['good_total']} (budget <= {c_budget})",
        )

    # 3. Latency gate (PLAN.md §5.3: < 3.0 s per call)
    lat_ok = (len(latencies) > 0) and (lat_max < latency_cap_s)
    _add_criterion(
        "latency_cap",
        lat_ok,
        f"< {latency_cap_s:.2f} s per call",
        lat_max,
        f"max={lat_max:.3f}s, p95={lat_p95:.3f}s, p50={lat_p50:.3f}s ({over_cap}/{len(latencies)} calls >= {latency_cap_s:.2f}s)",
    )

    # 4. Overall defect recall
    if bad_outcomes:
        recall_ok = (defect_recall is not None) and (defect_recall >= min_defect_recall)
        _add_criterion(
            "defect_recall",
            recall_ok,
            f">= {min_defect_recall:.2%}",
            defect_recall,
            f"caught {tp}/{len(bad_outcomes)} defects (leaked={fn})",
        )
    else:
        _add_criterion(
            "defect_recall",
            None,
            f">= {min_defect_recall:.2%}",
            None,
            "No defective samples in dataset",
        )

    # 5. Unseen-defect recall (when tagged)
    if unseen_bad_outcomes:
        unseen_ok = (unseen_recall is not None) and (unseen_recall >= min_unseen_recall)
        _add_criterion(
            "unseen_defect_recall",
            unseen_ok,
            f">= {min_unseen_recall:.2%}",
            unseen_recall,
            f"caught {unseen_tp}/{len(unseen_bad_outcomes)} unseen defects (leaked={unseen_fn})",
        )
    else:
        _add_criterion(
            "unseen_defect_recall",
            None,
            f">= {min_unseen_recall:.2%}",
            None,
            "No samples tagged unseen_defect in dataset",
        )

    # 6. Endpoint / parse reliability (prevents broken fail-closed server from masking errors)
    total_errors = api_errors + parse_errors
    _add_criterion(
        "endpoint_reliability",
        total_errors == 0,
        "0 API/parse errors",
        total_errors,
        f"api_errors={api_errors}, parse_errors={parse_errors}",
    )

    # 7. Leave-one-out non-self pairing invariant
    _add_criterion(
        "no_self_paired_references",
        self_paired == 0,
        "0 self-paired references",
        self_paired,
        "Verified no candidate image was paired with itself as reference",
    )

    # 8. Optional PLAN.md §5.3 full coverage check (13 good blocks x 2 faces = 26 views incl. beige)
    beige_good = by_color["beige"]["good_total"]
    meets_26_target = len(good_outcomes) >= PLAN_5_3_TARGET_GOOD_VIEWS and beige_good > 0
    if require_full_coverage:
        _add_criterion(
            "plan_5_3_coverage",
            meets_26_target,
            f">= {PLAN_5_3_TARGET_GOOD_VIEWS} good views & beige >= 1",
            {"good_samples": len(good_outcomes), "beige_good": beige_good},
            f"good_samples={len(good_outcomes)}, beige_good={beige_good}",
        )
    else:
        _add_criterion(
            "plan_5_3_coverage",
            None,
            f"target >= {PLAN_5_3_TARGET_GOOD_VIEWS} good views & beige >= 1 (info)",
            {"good_samples": len(good_outcomes), "beige_good": beige_good},
            f"informational: good_samples={len(good_outcomes)}, beige_good={beige_good} "
            "(pass --require-full-coverage to enforce)",
        )

    cosmos_has_vote = all(c["passed"] is True for c in criteria if c["status"] != "N/A")
    gate_status = "PASS" if cosmos_has_vote else "FAIL"

    # Build PIPELINE.md row (PLAN.md §7.5 format)
    recall_str = f"{tp}/{len(bad_outcomes)} ({defect_recall:.0%})" if bad_outcomes else "N/A"
    unseen_str = (
        f", unseen {unseen_tp}/{len(unseen_bad_outcomes)} ({unseen_recall:.0%})"
        if unseen_bad_outcomes
        else ""
    )
    served_col = "yes (vote enabled)" if cosmos_has_vote else "indirect (explainer only)"
    numbers_col = (
        f"FR {fp}/{len(good_outcomes)} (beige {by_color['beige']['good_false_rejects']}, "
        f"black {by_color['black']['good_false_rejects']}, blue {by_color['blue']['good_false_rejects']}); "
        f"recall {recall_str}{unseen_str}; "
        f"latency p50 {lat_p50:.2f}s / p95 {lat_p95:.2f}s / max {lat_max:.2f}s; "
        f"`cosmos_has_vote={str(cosmos_has_vote).lower()}`"
    )
    pipeline_md_row = (
        f"| Cosmos Reason (creativity) | "
        f"`eval_cosmos_gate.py --mode {mode}` on `{model}` | "
        f"{numbers_col} | "
        f"{served_col} | "
        f"`scripts/eval_cosmos_gate.py` |"
    )

    return {
        "schema_version": "1.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan_reference": "PLAN.md §5.3",
        "cosmos_has_vote": cosmos_has_vote,
        "gate_status": gate_status,
        "config": {
            "mode": mode,
            "base_url": sanitize_url(base_url),
            "model": model,
            "api_key_configured": bool(api_key_configured),
            "repair_torn_rows": bool(repair_torn_rows_enabled),
            "crop_frac": float(crop_frac),
            "timeout_s": float(timeout_s),
            "min_confidence": float(min_confidence),
            "thresholds": {
                "max_good_false_rejects": int(max_good_false_rejects),
                "per_color_false_reject_budget": dict(budgets),
                "latency_cap_s": float(latency_cap_s),
                "min_defect_recall": float(min_defect_recall),
                "min_unseen_recall": float(min_unseen_recall),
                "require_full_coverage": bool(require_full_coverage),
            },
        },
        "criteria": criteria,
        "summary": {
            "total_samples": len(outcomes),
            "good_samples": len(good_outcomes),
            "bad_samples": len(bad_outcomes),
            "unseen_bad_samples": len(unseen_bad_outcomes),
            "good_accepted": tn,
            "good_false_rejects": fp,
            "bad_caught": tp,
            "bad_leaked": fn,
            "unseen_bad_caught": unseen_tp,
            "unseen_bad_leaked": unseen_fn,
            "good_keep_rate": good_keep_rate,
            "defect_recall": defect_recall,
            "unseen_defect_recall": unseen_recall,
            "api_errors": api_errors,
            "parse_errors": parse_errors,
            "torn_rows_detected_total": torn_det_total,
            "torn_rows_repaired_total": torn_rep_total,
            "self_paired_references": self_paired,
            "coverage": {
                "good_samples": len(good_outcomes),
                "beige_good_samples": beige_good,
                "colours_present": sorted({o.color for o in outcomes}),
                "meets_plan_5_3_26_view_target": meets_26_target,
            },
        },
        "latency_s": {
            "count": len(latencies),
            "min": lat_min,
            "p50": lat_p50,
            "p95": lat_p95,
            "max": lat_max,
            "mean": lat_mean,
            "cap_s": float(latency_cap_s),
            "over_cap_count": over_cap,
        },
        "by_color": by_color,
        "by_face": dict(sorted(face_map.items())),
        "pipeline_md_row": pipeline_md_row,
        "samples": [asdict(o) for o in outcomes],
    }


# ---------------------------------------------------------------------------
# Report Rendering
# ---------------------------------------------------------------------------
def _fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.1%}"


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a PIPELINE.md-ready Markdown report from an evaluation report dict."""
    cfg = report["config"]
    summary = report["summary"]
    lat = report["latency_s"]
    vote = report["cosmos_has_vote"]
    status = report["gate_status"]
    role_desc = (
        "eligible for reject vote (`CompositeInspector(..., cosmos_has_vote=True)`)"
        if vote
        else "explainer-only (`CompositeInspector(..., cosmos_has_vote=False)`)"
    )

    lines: list[str] = [
        "# Cosmos Reason 2 Vote-Promotion Gate Report (`PLAN.md §5.3`)",
        "",
        f"- **Gate Status:** **{status}** (`cosmos_has_vote = {str(vote).lower()}`) — {role_desc}",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Mode / Model:** `{cfg['mode']}` / `{cfg['model']}`",
        f"- **Endpoint:** `{cfg['base_url']}` (auth configured: `{cfg['api_key_configured']}`)",
        f"- **Pre-processing:** `repair_torn_rows={cfg['repair_torn_rows']}`, `crop_frac={cfg['crop_frac']}`, "
        f"`min_confidence={cfg['min_confidence']}`",
        f"- **Samples:** {summary['total_samples']} total ({summary['good_samples']} good, "
        f"{summary['bad_samples']} bad, {summary['unseen_bad_samples']} unseen-defect tagged)",
        "",
        "## Gate Criteria (`PLAN.md §5.3`)",
        "",
        "| Criterion | Status | Actual | Threshold | Detail |",
        "|---|---|---|---|---|",
    ]
    for c in report["criteria"]:
        actual_str = "N/A" if c["actual"] is None else str(c["actual"])
        lines.append(
            f"| `{c['name']}` | **{c['status']}** | `{actual_str}` | {c['threshold']} | {c['detail']} |"
        )

    lines.extend(
        [
            "",
            "## Latency Summary",
            "",
            "| Calls | Min (s) | p50 (s) | p95 (s) | Max (s) | Mean (s) | Cap (s) | Over Cap |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| {lat['count']} | {lat['min']:.3f} | {lat['p50']:.3f} | {lat['p95']:.3f} | "
            f"{lat['max']:.3f} | {lat['mean']:.3f} | < {lat['cap_s']:.2f} | {lat['over_cap_count']} |",
            "",
            "## Confusion Table by Colour",
            "",
            "| Colour | Good (TN/Total) | False Rejects (FP / Budget) | Bad Caught (TP/Total) | Leaked (FN) | Defect Recall | Unseen Recall |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for color, stats in report["by_color"].items():
        budget_str = f"<= {stats['false_reject_budget']}" if stats["false_reject_budget"] is not None else "N/A"
        lines.append(
            f"| `{color}` | {stats['good_accepted']}/{stats['good_total']} | "
            f"{stats['good_false_rejects']} ({budget_str}) | "
            f"{stats['bad_caught']}/{stats['bad_total']} | {stats['bad_leaked']} | "
            f"{_fmt_pct(stats['defect_recall'])} | {_fmt_pct(stats['unseen_defect_recall'])} |"
        )

    if report.get("by_face"):
        lines.extend(
            [
                "",
                "## Breakdown by Face",
                "",
                "| Face | Good Kept (TN/Total) | False Rejects (FP) | Defects Caught (TP/Total) | Leaked (FN) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for face, stats in report["by_face"].items():
            lines.append(
                f"| `{face}` | {stats['good_accepted']}/{stats['good_total']} | {stats['good_false_rejects']} | "
                f"{stats['bad_caught']}/{stats['bad_total']} | {stats['bad_leaked']} |"
            )

    lines.extend(
        [
            "",
            "## `PIPELINE.md` Row (`PLAN.md §7.5`)",
            "",
            "| tool | what we ran | numbers | in the served checkpoint? | evidence |",
            "|---|---|---|---|---|",
            report["pipeline_md_row"],
        ]
    )

    flagged = [s for s in report["samples"] if s["outcome"] in ("FP", "FN") or s["error"]]
    if flagged:
        lines.extend(
            [
                "",
                "## Flagged Samples (False Rejects, Leaked Defects, or Errors)",
                "",
                "| File | Colour | Face | Outcome | Pred | Conf | Latency (s) | Reason / Error |",
                "|---|---|---|---|---|---:|---:|---|",
            ]
        )
        for s in flagged:
            note = s["error"] or s["reason"] or s["defect_type"]
            note = note.replace("|", "/").replace("\n", " ")
            lines.append(
                f"| `{Path(s['path']).name}` | `{s['color']}` | `{s['face']}` | **{s['outcome']}** | "
                f"`{s['pred_verdict']}` | {s['confidence']:.2f} | {s['latency_s']:.3f} | {note} |"
            )

    lines.append("")
    return "\n".join(lines)


def format_console_summary(report: Mapping[str, Any]) -> str:
    """Format concise terminal output summarizing the gate evaluation."""
    cfg = report["config"]
    summary = report["summary"]
    lat = report["latency_s"]
    lines = [
        f"Cosmos Reason 2 Gate ({report['plan_reference']}): {report['gate_status']} "
        f"| cosmos_has_vote={str(report['cosmos_has_vote']).lower()}",
        f"  Endpoint: {cfg['base_url']} | model={cfg['model']} | mode={cfg['mode']} | "
        f"repair_torn_rows={cfg['repair_torn_rows']}",
        f"  Samples:  {summary['total_samples']} total ({summary['good_samples']} good, "
        f"{summary['bad_samples']} bad, {summary['unseen_bad_samples']} unseen)",
        f"  Good FR:  {summary['good_false_rejects']}/{summary['good_samples']} "
        f"(beige={report['by_color']['beige']['good_false_rejects']}, "
        f"black={report['by_color']['black']['good_false_rejects']}, "
        f"blue={report['by_color']['blue']['good_false_rejects']})",
        f"  Defects:  caught={summary['bad_caught']}/{summary['bad_samples']} "
        f"(leaked={summary['bad_leaked']}, recall={_fmt_pct(summary['defect_recall'])}, "
        f"unseen_recall={_fmt_pct(summary['unseen_defect_recall'])})",
        f"  Latency:  p50={lat['p50']:.3f}s  p95={lat['p95']:.3f}s  max={lat['max']:.3f}s  "
        f"(cap < {lat['cap_s']:.2f}s, over_cap={lat['over_cap_count']})",
        "  Criteria:",
    ]
    for c in report["criteria"]:
        lines.append(f"    [{c['status']:4s}] {c['name']:26s} -> {c['detail']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="eval_cosmos_gate.py",
        description=(
            "Evaluate Cosmos Reason 2 against the PLAN.md §5.3 vote-promotion gate "
            "(2-image ref-compare or 1-image single baseline)."
        ),
    )
    ap.add_argument(
        "dataset_dir",
        nargs="?",
        default=None,
        help="Dataset directory (good/<colour> & bad/<colour> images, or capture_blocks labels.jsonl).",
    )
    ap.add_argument(
        "--dataset-dir",
        dest="dataset_dir_opt",
        default=None,
        help="Optional explicit alias for dataset_dir.",
    )
    ap.add_argument(
        "--manifest",
        default=None,
        help="Optional JSONL manifest with image paths, labels/colours, and optional unseen_defect tags.",
    )
    ap.add_argument(
        "--ref-dir",
        default=None,
        help="Optional directory of explicit intact reference photos (by colour) for ref-compare mode.",
    )
    ap.add_argument(
        "--base-url",
        default=None,
        help=f"OpenAI-compatible vision endpoint base URL (default: $COSMOS_REASON_URL or {DEFAULT_BASE_URL}).",
    )
    ap.add_argument(
        "--model",
        default=None,
        help=f"Model ID (default: $COSMOS_REASON_MODEL or {DEFAULT_MODEL}).",
    )
    ap.add_argument(
        "--mode",
        choices=("ref-compare", "single"),
        default="ref-compare",
        help="Evaluation prompt mode: 2-image reference comparison (default) or 1-image zero-shot baseline.",
    )
    ap.add_argument(
        "--repair-torn-rows",
        action="store_true",
        help="Run forgis.inspector GigE torn-row detection & repair before encoding images.",
    )
    ap.add_argument(
        "--crop-frac",
        type=float,
        default=1.0,
        help="Optional center crop fraction in [0.1, 1.0] (default: 1.0 = full image).",
    )
    ap.add_argument(
        "--max-image-dim",
        type=int,
        default=0,
        help="Optional max image dimension (px) for downscaling large stills (0 = keep original).",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"HTTP request timeout in seconds (default: {DEFAULT_TIMEOUT_S}).",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 for deterministic QC).",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Max completion tokens (default: {DEFAULT_MAX_TOKENS}; leaves room for <think> blocks).",
    )
    ap.add_argument(
        "--min-confidence",
        type=float,
        default=DEFAULT_MIN_CONFIDENCE,
        help=f"Minimum confidence required to accept a 'good' verdict (default: {DEFAULT_MIN_CONFIDENCE}).",
    )
    # PLAN.md §5.3 thresholds (defaulting to exact plan values)
    ap.add_argument(
        "--max-good-false-rejects",
        type=int,
        default=PLAN_5_3_MAX_GOOD_FALSE_REJECTS,
        help=f"PLAN.md §5.3 max total good false rejects for vote promotion (default: {PLAN_5_3_MAX_GOOD_FALSE_REJECTS}).",
    )
    ap.add_argument(
        "--max-fr-beige",
        type=int,
        default=PLAN_5_3_FALSE_REJECT_BUDGET["beige"],
        help=f"PLAN.md §5.3 beige false-reject budget (default: {PLAN_5_3_FALSE_REJECT_BUDGET['beige']}).",
    )
    ap.add_argument(
        "--max-fr-black",
        type=int,
        default=PLAN_5_3_FALSE_REJECT_BUDGET["black"],
        help=f"PLAN.md §5.3 black false-reject budget (default: {PLAN_5_3_FALSE_REJECT_BUDGET['black']}).",
    )
    ap.add_argument(
        "--max-fr-blue",
        type=int,
        default=PLAN_5_3_FALSE_REJECT_BUDGET["blue"],
        help=f"PLAN.md §5.3 blue false-reject budget (default: {PLAN_5_3_FALSE_REJECT_BUDGET['blue']}).",
    )
    ap.add_argument(
        "--latency-cap-s",
        type=float,
        default=PLAN_5_3_LATENCY_CAP_S,
        help=f"PLAN.md §5.3 strict per-call latency cap in seconds (default: {PLAN_5_3_LATENCY_CAP_S}).",
    )
    ap.add_argument(
        "--min-defect-recall",
        type=float,
        default=DEFAULT_MIN_DEFECT_RECALL,
        help=f"Minimum overall defect recall when bad samples exist (default: {DEFAULT_MIN_DEFECT_RECALL}).",
    )
    ap.add_argument(
        "--min-unseen-recall",
        type=float,
        default=DEFAULT_MIN_UNSEEN_RECALL,
        help=f"Minimum unseen-defect recall when unseen_defect tags exist (default: {DEFAULT_MIN_UNSEEN_RECALL}).",
    )
    ap.add_argument(
        "--require-full-coverage",
        action="store_true",
        help=f"Require >= {PLAN_5_3_TARGET_GOOD_VIEWS} good views (13 blocks x 2 faces) including beige.",
    )
    ap.add_argument(
        "--output-json",
        default="",
        help="Write structured gate report JSON to this path.",
    )
    ap.add_argument(
        "--output-md",
        default="",
        help="Write PIPELINE.md-ready Markdown report to this path.",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero code (1) if the PLAN.md §5.3 vote-promotion gate fails.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    dataset_dir_raw = args.dataset_dir_opt or args.dataset_dir
    dataset_dir = Path(dataset_dir_raw) if dataset_dir_raw else None
    manifest_path = Path(args.manifest) if args.manifest else None
    ref_dir = Path(args.ref_dir) if args.ref_dir else None

    if dataset_dir is None and manifest_path is None:
        ap.error("Provide a dataset_dir (positional or --dataset-dir) and/or --manifest <path.jsonl>.")

    base_url = (args.base_url or os.environ.get("COSMOS_REASON_URL") or DEFAULT_BASE_URL).strip()
    model = (args.model or os.environ.get("COSMOS_REASON_MODEL") or DEFAULT_MODEL).strip()
    api_key, _ = resolve_api_key()

    try:
        samples = load_dataset(dataset_dir=dataset_dir, manifest_path=manifest_path)
        ref_pool = load_reference_dir(ref_dir) if ref_dir is not None else None
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error loading dataset: {redact_secrets(str(exc), extra_secrets=(api_key,))}", file=sys.stderr)
        return 2

    outcomes = evaluate_dataset(
        samples,
        base_url=base_url,
        model=model,
        mode=args.mode,
        api_key=api_key,
        ref_pool=ref_pool,
        repair_tears=args.repair_torn_rows,
        crop_frac=args.crop_frac,
        max_image_dim=args.max_image_dim,
        timeout_s=args.timeout,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        min_confidence=args.min_confidence,
    )

    report = evaluate_gate(
        outcomes,
        mode=args.mode,
        base_url=base_url,
        model=model,
        api_key_configured=bool(api_key),
        repair_torn_rows_enabled=args.repair_torn_rows,
        crop_frac=args.crop_frac,
        timeout_s=args.timeout,
        min_confidence=args.min_confidence,
        max_good_false_rejects=args.max_good_false_rejects,
        per_color_budget={
            "beige": args.max_fr_beige,
            "black": args.max_fr_black,
            "blue": args.max_fr_blue,
        },
        latency_cap_s=args.latency_cap_s,
        min_defect_recall=args.min_defect_recall,
        min_unseen_recall=args.min_unseen_recall,
        require_full_coverage=args.require_full_coverage,
    )

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        json_text = redact_secrets(json.dumps(report, indent=2) + "\n", extra_secrets=(api_key,))
        out_json.write_text(json_text, encoding="utf-8")

    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        md_text = redact_secrets(render_markdown_report(report), extra_secrets=(api_key,))
        out_md.write_text(md_text, encoding="utf-8")

    print(redact_secrets(format_console_summary(report), extra_secrets=(api_key,)))

    if args.strict and not report["cosmos_has_vote"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
