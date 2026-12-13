"""Colour and open-set defect inspection adapters for the two-stage kitting orchestrator.

Provides:
  - classify_color_hsv(): fast HSV colour classifier for blue / black / beige terminal blocks (glare-resistant).
  - AnomalyInspector: adapter wrapping a fitted forgis.anomaly.BlockAnomalyScorer JSON for live inspection.
  - CosmosReason2Inspector (alias CosmosReasonInspector): OpenAI-compatible HTTP client for
    nvidia/Cosmos-Reason2-8B (Brev or build.nvidia.com), supporting both 2-image reference comparison
    (intact reference per colour + candidate, PLAN.md §5.2) and 1-image fallback, failing CLOSED
    (intact=False, confidence=0.0 -> REJECT) on any transport/parse error and redacting API keys.
  - CompositeInspector: PLAN.md §2.2/§5.3 gate combining a local defect/anomaly scorer with an optional
    Cosmos Reason 2 explainer (`cosmos_has_vote=False` by default).
  - MockInspector: scripted verdicts for offline dry-run testing and UI demos.
"""

from __future__ import annotations

import base64
import inspect as py_inspect
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from forgis.kit_state import VALID_COLORS, InspectionVerdict

if TYPE_CHECKING:
    from forgis.anomaly import BlockAnomalyScorer

COSMOS_SYSTEM_PROMPT = (
    "You are an industrial quality-control vision inspector for DIN-rail terminal blocks "
    "(RS PRO 878-7496 and Wieland WTN 4) in blue, black, or beige plastic housings. "
    "Examine the block carefully for ANY defect, including missing clamp screw, cracked or chipped housing, "
    "snapped or bent DIN-rail mounting foot, missing metal clamp/busbar, deformation, foreign marks, or any "
    "unseen/unusual damage. A defective block placed in the kit is a critical failure; if you are unsure, "
    "set intact to false and lower confidence."
)

COSMOS_USER_PROMPT = (
    "Inspect the primary DIN-rail terminal block near the center of this wrist-camera image. "
    "Respond ONLY with a single JSON object (no markdown fences) with keys:\n"
    '  "color": one of "blue", "black", "beige", or "unknown"\n'
    '  "intact": boolean (true ONLY if the block is clearly undamaged and complete)\n'
    '  "confidence": float between 0.0 and 1.0\n'
    '  "defect_reason": short string describing any defect or uncertainty (empty string if intact)'
)

COSMOS_REF_COMPARE_SYSTEM_PROMPT = (
    "You are an industrial quality-control vision inspector for DIN-rail terminal blocks "
    "(RS PRO 878-7496 and Wieland WTN 4) in blue, black, or beige plastic housings.\n"
    "You will receive TWO images of the SAME colour terminal block:\n"
    "  - Image 1 (INTACT REFERENCE): a verified undamaged, complete reference block.\n"
    "  - Image 2 (CANDIDATE): the block to inspect.\n"
    "Compare Image 2 directly against Image 1 to detect ANY physical defect, including missing clamp screw, "
    "cracked or chipped housing, snapped or bent DIN-rail mounting foot, missing metal clamp/busbar, "
    "deformation, foreign marks, or ANY unseen/novel structural anomaly.\n"
    "IMPORTANT: Ignore normal variations in camera angle, position, rotation, lighting brightness, reflections, "
    "or background clutter. Only mark intact=false / verdict='defect' when Image 2 shows concrete physical damage "
    "or missing/altered hardware compared to Image 1, or when you cannot confirm the block is undamaged."
)

_COLOR_ALIASES: dict[str, str] = {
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
_GOOD_VERDICT_TOKENS = frozenset({"good", "intact", "ok", "pass", "passed", "clean", "normal"})
_DEFECT_VERDICT_TOKENS = frozenset({"defect", "defective", "bad", "fail", "failed", "reject", "damaged", "broken"})
_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{4,}", flags=re.I)
_AUTH_HEADER_RE = re.compile(r"(Authorization\s*[:=]\s*)([^\r\n,\"']+)", flags=re.I)
_KNOWN_KEY_PREFIX_RE = re.compile(r"\b(?:nvapi|sk)-[A-Za-z0-9_\-]{6,}\b")
_QUERY_SECRET_RE = re.compile(r"([?&](?:api[_-]?key|token|secret|key)=)([^&\s\"']+)", flags=re.I)
_URL_USERINFO_RE = re.compile(r"(https?://)([^/@\s]+)@")


def _normalize_color(raw: str | None) -> str | None:
    if not raw:
        return None
    return _COLOR_ALIASES.get(str(raw).strip().lower())


def _fn_accepts_kwarg(fn: Callable[..., Any], kwarg: str) -> bool | None:
    """Return True if `fn` accepts `kwarg` or `**kwargs`, False if it does not, None if signature is unavailable."""
    try:
        sig = py_inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    for param in sig.parameters.values():
        if param.kind == py_inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg and param.kind in (
            py_inspect.Parameter.POSITIONAL_OR_KEYWORD,
            py_inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact API keys, Bearer tokens, Authorization headers, and URL credentials from text."""
    if not text:
        return text
    out = text
    secrets_to_mask: list[str] = []
    for var in ("COSMOS_REASON_API_KEY", "NVIDIA_API_KEY", "GROOT_API_TOKEN", "CELL_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val:
            secrets_to_mask.append(val)
    for sec in extra_secrets:
        if sec and str(sec).strip():
            secrets_to_mask.append(str(sec).strip())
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
    url = (base_url or "").strip()
    if not url:
        return ""
    parsed = urllib.parse.urlsplit(url)
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        new_path = path
    elif path.endswith("/v1") or re.search(r"/v\d+[a-z0-9_-]*$", path):
        new_path = f"{path}/chat/completions"
    else:
        new_path = f"{path}/v1/chat/completions"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, new_path, parsed.query, parsed.fragment))


class Inspector(Protocol):
    def inspect(self, image_jpeg: bytes) -> InspectionVerdict: ...


def detect_torn_rows(bgr: np.ndarray, abs_thresh: float = 14.0, mult_thresh: float = 5.0) -> np.ndarray:
    """Return boolean mask of rows affected by GigE horizontal packet-loss tearing.

    Tuned on UR12e_2 2048x1536 stills (clean row-diff median ~2.4, p99 ~6.9; torn rows spike to 20-55).
    """
    import cv2

    if bgr is None or bgr.shape[0] < 8:
        return np.zeros(0 if bgr is None else bgr.shape[0], dtype=bool)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    row_diff = np.mean(np.abs(np.diff(gray, axis=0)), axis=1)
    med = float(np.median(row_diff))
    thresh = max(abs_thresh, med * mult_thresh)
    spikes = np.flatnonzero(row_diff > thresh)
    mask = np.zeros(bgr.shape[0], dtype=bool)
    if spikes.size == 0:
        return mask
    # Group closely spaced spike boundaries (<= 16 rows apart) into contiguous torn bands.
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
        # Ignore a single isolated sharp horizontal edge (e.g. table border); a tear has >= 2 spike transitions
        # (top and bottom of the corrupted packet strip) within a narrow band.
        if b - a >= 2:
            mask[max(0, a) : min(bgr.shape[0], b + 1)] = True
    return mask


def repair_torn_rows(bgr: np.ndarray, max_band_rows: int = 32) -> tuple[np.ndarray, int]:
    """Linearly interpolate narrow GigE torn horizontal row bands from adjacent clean rows.

    Returns (repaired_bgr, num_repaired_rows). Bands wider than max_band_rows are left untouched to avoid
    hallucinating large regions.
    """
    mask = detect_torn_rows(bgr)
    total_torn = int(np.count_nonzero(mask))
    if total_torn == 0:
        return bgr, 0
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
    return out, repaired


def center_crop_jpeg(image_jpeg: bytes, frac: float = 0.6, repair_tears: bool = True) -> bytes:
    """Crop the central fraction of a JPEG for higher-detail VLM/HSV inspection (repairs narrow GigE tears)."""
    if not 0.1 <= frac < 1.0:
        return image_jpeg
    try:
        import cv2
    except ImportError:
        return image_jpeg
    arr = np.frombuffer(image_jpeg, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return image_jpeg
    if repair_tears:
        bgr, _ = repair_torn_rows(bgr)
    h, w = bgr.shape[:2]
    cw, ch = max(1, int(w * frac)), max(1, int(h * frac))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    ok, enc = cv2.imencode(".jpg", bgr[y0 : y0 + ch, x0 : x0 + cw], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return enc.tobytes() if ok else image_jpeg


def classify_color_hsv(bgr: np.ndarray) -> tuple[str | None, float]:
    """Classify a BGR ROI containing a terminal block into ('blue' | 'black' | 'beige' | None, confidence).

    Ignores clipped overexposed highlights (V > 248 and S < 25) because UR12e_2 cameras run hot under daylight.
    """
    import cv2

    if bgr is None or bgr.size == 0:
        return None, 0.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Exclude blown-out white glare pixels when non-glare pixels exist.
    valid = ~((v > 248) & (s < 25))
    if np.count_nonzero(valid) < max(20, int(0.02 * valid.size)):
        valid = np.ones_like(v, dtype=bool)

    vh, vs, vv = h[valid], s[valid], v[valid]
    n = float(vh.size)

    # OpenCV Hue is [0, 179]: blue ~ 95..135; beige/tan ~ 10..35 with moderate-low sat & bright value; black = low V.
    blue_mask = (vh >= 92) & (vh <= 138) & (vs >= 55) & (vv >= 35)
    black_mask = (vv <= 68) & (vs <= 120)
    beige_mask = (vh >= 10) & (vh <= 38) & (vs >= 20) & (vs <= 135) & (vv >= 115) & (vv <= 248)

    scores = {
        "blue": float(np.count_nonzero(blue_mask)) / n,
        "black": float(np.count_nonzero(black_mask)) / n,
        "beige": float(np.count_nonzero(beige_mask)) / n,
    }
    best_color, best_frac = max(scores.items(), key=lambda kv: kv[1])
    if best_frac < 0.12:
        return None, round(best_frac, 3)

    ordered = sorted(scores.values(), reverse=True)
    margin = best_frac - ordered[1]
    conf = min(0.98, max(0.5, 0.55 + 0.5 * best_frac + 0.4 * margin))
    return best_color, round(conf, 3)


def parse_vlm_json(text: str) -> dict:
    """Extract a JSON object from a VLM response that may include <think> blocks or markdown fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.S | re.I).strip()
    if not cleaned:
        raise ValueError("Empty content after stripping <think> blocks")

    try:
        direct = json.loads(cleaned)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass

    fences = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S | re.I)
    for candidate in reversed(fences):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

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
        raise ValueError(f"No JSON object found in VLM response: {cleaned[:160]!r}")
    for obj in reversed(found):
        if "intact" in obj or "verdict" in obj:
            return obj
    return found[-1]


def _read_as_jpeg_bytes(path: Path) -> bytes:
    """Read an image file as JPEG bytes (raw passthrough for .jpg/.jpeg, re-encoded for PNG/BMP/WEBP)."""
    if path.suffix.lower() in (".jpg", ".jpeg"):
        data = path.read_bytes()
        if not data:
            raise ValueError(f"Empty JPEG reference file: {path}")
        return data
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Could not decode reference image: {path}")
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise ValueError(f"Could not JPEG-encode reference image: {path}")
    return enc.tobytes()


def load_cosmos_reference_images(ref_dir: Path | str) -> dict[str, bytes]:
    """Load one intact reference JPEG per colour from a reference folder or capture_blocks.py directory.

    Supported layouts (matching scripts/eval_cosmos_gate.py and scripts/capture_blocks.py):
      1. `ref_dir/labels.jsonl` (capture_blocks.py dataset -> picks intact samples, preferring open face)
      2. `ref_dir/good/<colour>/*.jpg|png`
      3. `ref_dir/<colour>/*.jpg|png`
      4. Flat `ref_dir/*<colour>*.jpg|png` (skips defect-named files)
    """
    root = Path(ref_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Reference directory not found: {root}")

    candidates: dict[str, list[tuple[int, str, Path]]] = {c: [] for c in VALID_COLORS}

    def _add_candidate(color: str, path: Path, face: str = "") -> None:
        face_rank = 0 if (face == "open" or "open" in re.split(r"[^a-z0-9]+", path.stem.lower())) else 1
        candidates[color].append((face_rank, str(path.resolve()), path))

    # Layout 1: capture_blocks.py labels.jsonl
    labels_jsonl = root / "labels.jsonl"
    if labels_jsonl.is_file():
        from forgis.anomaly import load_capture_dataset

        for sample in load_capture_dataset(root):
            if sample.intact and sample.color in candidates:
                _add_candidate(sample.color, sample.path, face=sample.face)

    # Layouts 2 & 3: good/<colour>/ or <colour>/ subdirectories
    if not any(candidates.values()):
        has_good_dir = (root / "good").is_dir()
        search_bases = [root / "good"] if has_good_dir else [root]
        for base in search_bases:
            for sub in sorted(p for p in base.iterdir() if p.is_dir()):
                color = _normalize_color(sub.name)
                if color not in candidates:
                    continue
                for img_path in sorted(
                    p for p in sub.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
                ):
                    if not has_good_dir:
                        stem_tokens = re.split(r"[^a-z0-9]+", img_path.stem.lower())
                        if any(tok in _DEFECT_VERDICT_TOKENS for tok in stem_tokens):
                            continue
                    _add_candidate(color, img_path)

    # Layout 4: flat files named with colour tokens (e.g. blue.jpg, beige_good_01_open.jpg)
    if not any(candidates.values()):
        for img_path in sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS):
            tokens = re.split(r"[^a-z0-9]+", img_path.stem.lower())
            if any(tok in _DEFECT_VERDICT_TOKENS for tok in tokens):
                continue
            color = next((_normalize_color(tok) for tok in tokens if _normalize_color(tok) in candidates), None)
            if color is not None:
                _add_candidate(color, img_path)

    refs: dict[str, bytes] = {}
    for color, entries in candidates.items():
        if not entries:
            continue
        entries.sort(key=lambda item: (item[0], item[1]))
        refs[color] = _read_as_jpeg_bytes(entries[0][2])

    if not refs:
        raise ValueError(
            f"No intact reference images found in {root} "
            "(expected labels.jsonl, good/<colour>/, <colour>/, or <colour>*.jpg)"
        )
    return refs


class AnomalyInspector:
    """Live inspection adapter wrapping a fitted forgis.anomaly.BlockAnomalyScorer.

    Satisfies both `Inspector.inspect(image_jpeg)` and `CompositeInspector`'s `defect_fn(bgr)` callable.
    Sets `expects_full_frame = True` so `CompositeInspector` passes the tear-repaired full frame and avoids
    double-cropping against the scorer's own saved `crop_frac`.

    Recall-biased fail-closed invariants (PLAN.md §5.3):
      - Empty/corrupt image, unrecognized colour, uncalibrated colour, non-finite score, or error ->
        `intact=False, confidence=0.0, face="unknown", outline_ok=False` (REJECT).
      - Strict `score < z_threshold` matches PLAN.md §5.3 (`anomaly < tau`) and `KitStateManager.decide`.
    """

    expects_full_frame: bool = True

    def __init__(
        self,
        scorer: BlockAnomalyScorer,
        *,
        color_fn: Callable[[np.ndarray], tuple[str | None, float]] | None = None,
        face_fn: Callable[[np.ndarray], str] | None = None,
        default_face: str = "open",
        repair_tears: bool = True,
    ) -> None:
        self.scorer = scorer
        self.color_fn = color_fn or classify_color_hsv
        self.face_fn = face_fn
        self.default_face = default_face
        self.repair_tears = bool(repair_tears)

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        *,
        color_fn: Callable[[np.ndarray], tuple[str | None, float]] | None = None,
        face_fn: Callable[[np.ndarray], str] | None = None,
        default_face: str = "open",
        repair_tears: bool = True,
    ) -> "AnomalyInspector":
        from forgis.anomaly import BlockAnomalyScorer

        scorer = BlockAnomalyScorer.load(path)
        return cls(
            scorer,
            color_fn=color_fn,
            face_fn=face_fn,
            default_face=default_face,
            repair_tears=repair_tears,
        )

    def _crop_roi(self, bgr: np.ndarray, *, already_cropped: bool) -> np.ndarray:
        if already_cropped:
            return bgr
        frac = float(self.scorer.crop_frac)
        if 0.1 <= frac < 1.0:
            h, w = bgr.shape[:2]
            cw, ch = max(16, int(w * frac)), max(16, int(h * frac))
            x0, y0 = (w - cw) // 2, (h - ch) // 2
            return bgr[y0 : y0 + ch, x0 : x0 + cw]
        return bgr

    def inspect_bgr(self, bgr: np.ndarray | None, *, already_cropped: bool = False) -> InspectionVerdict:
        from forgis.anomaly import extract_block_features

        t0 = time.monotonic()
        if bgr is None or bgr.size == 0:
            return InspectionVerdict(
                color=None,
                intact=False,
                confidence=0.0,
                defect_reason="empty image (fail-closed)",
                source="anomaly-error",
                latency_s=round(time.monotonic() - t0, 3),
                face="unknown",
                outline_ok=False,
            )

        try:
            roi = self._crop_roi(bgr, already_cropped=already_cropped)
            raw_color, color_conf = self.color_fn(roi)
            color = _normalize_color(raw_color)
            if color not in VALID_COLORS:
                return InspectionVerdict(
                    color=None,
                    intact=False,
                    confidence=0.0,
                    defect_reason="unrecognized colour (fail-closed)",
                    source="anomaly-scorer",
                    latency_s=round(time.monotonic() - t0, 3),
                    face="unknown",
                    anomaly_threshold=round(float(self.scorer.z_threshold), 4),
                    outline_ok=False,
                )

            if color not in self.scorer.models:
                return InspectionVerdict(
                    color=color,
                    intact=False,
                    confidence=0.0,
                    defect_reason=f"no fitted anomaly model for {color} (fail-closed)",
                    source="anomaly-uncalibrated",
                    latency_s=round(time.monotonic() - t0, 3),
                    face="unknown",
                    anomaly_threshold=round(float(self.scorer.z_threshold), 4),
                    outline_ok=False,
                )

            crop_frac = 1.0 if already_cropped else float(self.scorer.crop_frac)
            feat = extract_block_features(bgr, crop_frac=crop_frac)
            score = float(self.scorer.score_features(color, feat))
            tau = float(self.scorer.z_threshold)
            if not np.isfinite(score) or not np.isfinite(tau) or tau <= 0.0:
                return InspectionVerdict(
                    color=color,
                    intact=False,
                    confidence=0.0,
                    defect_reason="non-finite anomaly score (fail-closed)",
                    source="anomaly-error",
                    latency_s=round(time.monotonic() - t0, 3),
                    face="unknown",
                    outline_ok=False,
                )

            intact = bool(score < tau)
            if intact:
                margin_ratio = max(0.0, (tau - score) / max(tau, 1e-6))
                anom_conf = min(0.98, 0.55 + 0.43 * min(1.0, margin_ratio / 0.35))
                conf = round(max(0.0, min(1.0, min(anom_conf, float(color_conf)))), 3)
                reason = ""
            else:
                excess_ratio = max(0.0, (score - tau) / max(tau, 1e-6))
                conf = round(min(0.99, 0.70 + 0.29 * min(1.0, excess_ratio / 0.5)), 3)
                reason = f"anomaly score {score:.2f} >= tau {tau:.2f} ({color})"

            face = str(self.face_fn(roi)).strip().lower() if self.face_fn is not None else self.default_face
            return InspectionVerdict(
                color=color,
                intact=intact,
                confidence=conf,
                defect_reason=reason,
                source="anomaly-scorer",
                latency_s=round(time.monotonic() - t0, 3),
                face=face,
                anomaly_score=round(score, 4),
                anomaly_threshold=round(tau, 4),
                outline_ok=True,
            )
        except Exception as exc:
            return InspectionVerdict(
                color=None,
                intact=False,
                confidence=0.0,
                defect_reason=f"anomaly scorer error (fail-closed): {type(exc).__name__}",
                source="anomaly-error",
                latency_s=round(time.monotonic() - t0, 3),
                face="unknown",
                outline_ok=False,
            )

    def __call__(self, bgr: np.ndarray) -> InspectionVerdict:
        return self.inspect_bgr(bgr, already_cropped=False)

    def inspect(self, image_jpeg: bytes) -> InspectionVerdict:
        import cv2

        t0 = time.monotonic()
        if not image_jpeg:
            return InspectionVerdict(
                color=None,
                intact=False,
                confidence=0.0,
                defect_reason="empty JPEG bytes (fail-closed)",
                source="anomaly-error",
                latency_s=round(time.monotonic() - t0, 3),
                face="unknown",
                outline_ok=False,
            )
        arr = np.frombuffer(image_jpeg, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return InspectionVerdict(
                color=None,
                intact=False,
                confidence=0.0,
                defect_reason="corrupt JPEG image (fail-closed)",
                source="anomaly-error",
                latency_s=round(time.monotonic() - t0, 3),
                face="unknown",
                outline_ok=False,
            )
        if self.repair_tears:
            bgr, _ = repair_torn_rows(bgr)
        return self.inspect_bgr(bgr, already_cropped=False)


class CosmosReason2Inspector:
    """OpenAI-compatible vision client for Cosmos Reason 2 (Brev vLLM server or NVIDIA NIM endpoint).

    Supports both:
      - 2-image reference comparison (`reference_images` / `reference_dir`): sends Image 1 (intact good-block
        reference of matching colour) + Image 2 (candidate), matching PLAN.md §5.2 and scripts/eval_cosmos_gate.py.
      - 1-image zero-shot fallback when no reference image is provided for the detected colour.

    Safety invariant: any network timeout, HTTP error, or unparseable output returns intact=False, confidence=0.0
    so the KitStateManager routes the block to REJECT rather than risking a defective block in the kit.
    All error/explanation strings are secret-redacted so API keys never leak into verdicts, logs, or UI cards.
    """

    def __init__(
        self,
        endpoint_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 15.0,
        crop_frac: float = 0.65,
        hsv_color_fallback: bool = True,
        reference_images: Mapping[str, bytes] | None = None,
        reference_dir: Path | str | None = None,
        max_tokens: int = 512,
    ) -> None:
        self.endpoint_url = (endpoint_url or os.environ.get("COSMOS_REASON_URL", "")).strip().rstrip("/")
        self.model = model or os.environ.get("COSMOS_REASON_MODEL", "nvidia/Cosmos-Reason2-8B")
        if api_key is not None:
            self.api_key = str(api_key).strip()
        else:
            self.api_key = (
                os.environ.get("COSMOS_REASON_API_KEY") or os.environ.get("NVIDIA_API_KEY") or ""
            ).strip()
        self.timeout_s = float(timeout_s)
        self.crop_frac = float(crop_frac)
        self.hsv_color_fallback = bool(hsv_color_fallback)
        self.max_tokens = int(max_tokens)

        refs: dict[str, bytes] = {}
        if reference_dir is not None:
            refs.update(load_cosmos_reference_images(reference_dir))
        if reference_images is not None:
            for raw_color, raw_bytes in reference_images.items():
                norm_c = _normalize_color(raw_color)
                if norm_c not in VALID_COLORS:
                    continue
                if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
                    raise ValueError(f"Reference image for {norm_c!r} must be non-empty bytes")
                refs[norm_c] = bytes(raw_bytes)
        self.reference_images: dict[str, bytes] = refs
        self._cropped_ref_cache: dict[str, bytes] = {}

    def __repr__(self) -> str:
        safe_url = redact_secrets(self.endpoint_url, extra_secrets=(self.api_key,))
        return (
            f"CosmosReason2Inspector(endpoint_url={safe_url!r}, model={self.model!r}, "
            f"api_key_set={bool(self.api_key)}, ref_colors={sorted(self.reference_images)})"
        )

    def _chat_url(self) -> str:
        return normalize_chat_url(self.endpoint_url)

    def _get_reference_jpeg(self, color: str | None) -> tuple[str | None, bytes | None]:
        norm_c = _normalize_color(color)
        if norm_c is None or norm_c not in self.reference_images:
            return None, None
        if norm_c not in self._cropped_ref_cache:
            self._cropped_ref_cache[norm_c] = center_crop_jpeg(
                self.reference_images[norm_c], self.crop_frac, repair_tears=True
            )
        return norm_c, self._cropped_ref_cache[norm_c]

    def build_payload(
        self,
        candidate_jpeg: bytes,
        *,
        color: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Build OpenAI-compatible chat/completions payload (2-image ref-compare if reference exists, else 1-image)."""
        cand_b64 = base64.b64encode(candidate_jpeg).decode("ascii")
        ref_color, ref_jpeg = self._get_reference_jpeg(color)

        if ref_color is not None and ref_jpeg is not None:
            ref_b64 = base64.b64encode(ref_jpeg).decode("ascii")
            payload: dict[str, Any] = {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": COSMOS_REF_COMPARE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Image 1 (INTACT REFERENCE - known-good {ref_color} terminal block):",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"},
                            },
                            {
                                "type": "text",
                                "text": f"Image 2 (CANDIDATE - inspect this {ref_color} terminal block against Image 1):",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{cand_b64}"},
                            },
                            {
                                "type": "text",
                                "text": (
                                    f"Compare Image 2 (candidate {ref_color} block) to Image 1 "
                                    f"(intact reference {ref_color} block). Return ONLY valid JSON: "
                                    '{"color":"blue|black|beige|unknown","verdict":"good|defect",'
                                    '"intact":true|false,"confidence":0.0..1.0,'
                                    '"defect_type":"none|<type>","defect_reason":"<short explanation>"}'
                                ),
                            },
                        ],
                    },
                ],
            }
            return payload, "ref-compare"

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": COSMOS_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": COSMOS_USER_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{cand_b64}"}},
                    ],
                },
            ],
        }
        return payload, "single"

    def inspect(self, image_jpeg: bytes, *, color_hint: str | None = None) -> InspectionVerdict:
        t0 = time.monotonic()
        crop = center_crop_jpeg(image_jpeg, self.crop_frac, repair_tears=True)
        hsv_color: str | None = None
        if self.hsv_color_fallback:
            try:
                import cv2

                bgr = cv2.imdecode(np.frombuffer(crop, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None:
                    hsv_color, _ = classify_color_hsv(bgr)
            except Exception:
                hsv_color = None
        resolved_hint = _normalize_color(color_hint) or hsv_color

        if not self.endpoint_url:
            return InspectionVerdict(
                color=resolved_hint,
                intact=False,
                confidence=0.0,
                defect_reason="COSMOS_REASON_URL not configured (fail-closed reject)",
                source="cosmos-unconfigured",
                latency_s=round(time.monotonic() - t0, 3),
            )

        payload, _mode = self.build_payload(crop, color=resolved_hint)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self._chat_url(),
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            content = raw["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Empty message content in Cosmos response")
            parsed = parse_vlm_json(content)

            # Resolve intact from either canonical `intact` bool or eval_cosmos_gate `verdict` string
            if "intact" in parsed and isinstance(parsed["intact"], bool):
                intact = parsed["intact"]
            elif "verdict" in parsed and parsed["verdict"] is not None:
                v_tok = str(parsed["verdict"]).strip().lower()
                if v_tok in _GOOD_VERDICT_TOKENS:
                    intact = True
                elif v_tok in _DEFECT_VERDICT_TOKENS:
                    intact = False
                else:
                    raise ValueError(f"Unrecognized verdict value: {parsed['verdict']!r}")
            else:
                raise ValueError("Response JSON missing boolean 'intact' or valid 'verdict'")

            raw_conf = parsed.get("confidence", 0.0)
            if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)) or not np.isfinite(float(raw_conf)):
                raise ValueError(f"Invalid confidence value: {raw_conf!r}")
            conf = max(0.0, min(1.0, float(raw_conf)))

            color = _normalize_color(parsed.get("color"))
            if color not in VALID_COLORS:
                color = resolved_hint

            reason = str(parsed.get("defect_reason") or parsed.get("reason") or "").strip()
            if not reason and not intact:
                dtype = str(parsed.get("defect_type") or "").strip()
                if dtype and dtype.lower() != "none":
                    reason = dtype
            reason = redact_secrets(reason, extra_secrets=(self.api_key,))

            return InspectionVerdict(
                color=color,
                intact=intact,
                confidence=conf,
                defect_reason=reason,
                source="cosmos-reason2",
                latency_s=round(time.monotonic() - t0, 3),
            )
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            safe_err = redact_secrets(f"inspector error (fail-closed): {type(exc).__name__}", extra_secrets=(self.api_key,))
            return InspectionVerdict(
                color=resolved_hint,
                intact=False,
                confidence=0.0,
                defect_reason=safe_err,
                source="cosmos-error",
                latency_s=round(time.monotonic() - t0, 3),
            )


# Alias matching PLAN.md §2.2 naming
CosmosReasonInspector = CosmosReason2Inspector


class CompositeInspector:
    """PLAN.md §2.2 item 2 inspector: WS C defect/anomaly decides intact; Cosmos Reason explains (vote gated).

    - Runs GigE tear repair before inspection.
    - Calls `defect_fn(bgr)` (e.g. AnomalyInspector or auto-loaded `forgis.defect.inspect` once WS C commits it)
      for colour, face, anomaly score vs tau, and outline check. Fails CLOSED (`intact=False, confidence=0.0`)
      if unconfigured or on error.
    - Optionally calls `explainer` (e.g. CosmosReason2Inspector) to populate `explanation` for the Operator UI.
      Only applies a Cosmos reject vote when `cosmos_has_vote=True` (after passing the 0-false-reject gate in §5.3).
    """

    def __init__(
        self,
        defect_fn: Callable[[np.ndarray], InspectionVerdict | dict[str, Any]] | None = None,
        explainer: Inspector | None = None,
        cosmos_has_vote: bool = False,
        crop_frac: float = 0.65,
    ) -> None:
        self._defect_fn = defect_fn
        self.explainer = explainer
        self.cosmos_has_vote = bool(cosmos_has_vote)
        self.crop_frac = float(crop_frac)

    def _resolve_defect_fn(self) -> Callable[[np.ndarray], InspectionVerdict | dict[str, Any]] | None:
        if self._defect_fn is not None:
            return self._defect_fn
        try:
            import forgis.defect as defect_mod  # type: ignore[import-not-found]

            for name in ("inspect", "inspect_block", "evaluate"):
                fn = getattr(defect_mod, name, None)
                if callable(fn):
                    self._defect_fn = fn
                    return fn
        except ImportError:
            return None
        return None

    def inspect(self, image_jpeg: bytes, *, expected_color: str | None = None) -> InspectionVerdict:
        import cv2

        t0 = time.monotonic()
        norm_expected = _normalize_color(expected_color)
        # Keep exact bit-for-bit 0.65 centre-crop parity with forgis/defect.py:read_crop()
        # and origin/main CompositeInspector (tears repaired before cropping).
        crop_bytes = center_crop_jpeg(image_jpeg, self.crop_frac, repair_tears=True) if image_jpeg else b""
        crop_bgr = (
            cv2.imdecode(np.frombuffer(crop_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if crop_bytes
            else None
        )
        if crop_bgr is not None and crop_bgr.size == 0:
            crop_bgr = None

        hsv_color: str | None = None
        if crop_bgr is not None:
            hsv_color, _ = classify_color_hsv(crop_bgr)

        fn = self._resolve_defect_fn()
        need_full = bool(
            image_jpeg
            and (
                (fn is not None and getattr(fn, "expects_full_frame", False))
                or isinstance(self.explainer, CosmosReason2Inspector)
            )
        )
        full_bgr: np.ndarray | None = None
        repaired_full_bytes: bytes = image_jpeg
        if need_full:
            arr = np.frombuffer(image_jpeg, dtype=np.uint8)
            dec_full = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size > 0 else None
            if dec_full is not None and dec_full.size > 0:
                full_bgr, _ = repair_torn_rows(dec_full)
                if isinstance(self.explainer, CosmosReason2Inspector):
                    ok_full, enc_full = cv2.imencode(".jpg", full_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    repaired_full_bytes = enc_full.tobytes() if ok_full else image_jpeg

        if fn is None or crop_bgr is None:
            base = InspectionVerdict(
                color=hsv_color,
                intact=False,
                confidence=0.0,
                defect_reason="forgis.defect inspector not available (fail-closed reject)",
                source="defect-unconfigured",
                latency_s=round(time.monotonic() - t0, 3),
                face="unknown",
                outline_ok=False,
            )
        else:
            try:
                target_bgr = full_bgr if getattr(fn, "expects_full_frame", False) and full_bgr is not None else crop_bgr
                if norm_expected is not None:
                    accepts = _fn_accepts_kwarg(fn, "expected_color")
                    if accepts is True:
                        raw = fn(target_bgr, expected_color=norm_expected)
                    elif accepts is False:
                        raw = fn(target_bgr)
                    else:
                        try:
                            raw = fn(target_bgr, expected_color=norm_expected)
                        except TypeError:
                            raw = fn(target_bgr)
                else:
                    raw = fn(target_bgr)
                if isinstance(raw, InspectionVerdict):
                    base = raw
                elif isinstance(raw, dict):
                    full_center_px: tuple[float, float] | None = None
                    raw_center = raw.get("block_center_px")
                    if isinstance(raw_center, (list, tuple)) and len(raw_center) >= 2:
                        try:
                            cu, cv = float(raw_center[0]), float(raw_center[1])
                            if math.isfinite(cu) and math.isfinite(cv):
                                if getattr(fn, "expects_full_frame", False) or not (0.1 <= self.crop_frac < 1.0):
                                    full_center_px = (cu, cv)
                                else:
                                    full_shape_bgr = full_bgr
                                    if full_shape_bgr is None and image_jpeg:
                                        full_shape_bgr = cv2.imdecode(
                                            np.frombuffer(image_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                                        )
                                    if full_shape_bgr is not None and full_shape_bgr.size > 0:
                                        fh, fw = full_shape_bgr.shape[:2]
                                        cw = max(1, int(fw * self.crop_frac))
                                        ch = max(1, int(fh * self.crop_frac))
                                        x0 = (fw - cw) // 2
                                        y0 = (fh - ch) // 2
                                        full_center_px = (float(x0) + cu, float(y0) + cv)
                                    else:
                                        full_center_px = (cu, cv)
                        except (TypeError, ValueError):
                            full_center_px = None
                    raw_color = raw.get("color")
                    if raw_color is None and norm_expected is not None and "color" in raw:
                        resolved_color = None
                    else:
                        resolved_color = raw_color or hsv_color
                    base = InspectionVerdict(
                        color=resolved_color,
                        intact=bool(raw.get("intact", False)),
                        confidence=float(raw.get("confidence", 0.0)),
                        defect_reason=str(raw.get("defect_reason") or raw.get("reason") or ""),
                        source=str(raw.get("source") or "forgis.defect"),
                        latency_s=round(time.monotonic() - t0, 3),
                        face=str(raw.get("face") or "unknown"),
                        anomaly_score=raw.get("anomaly_score"),
                        anomaly_threshold=raw.get("anomaly_threshold", raw.get("tau")),
                        outline_ok=bool(raw.get("outline_ok", True)),
                        explanation=str(raw.get("explanation") or ""),
                        block_center_px=full_center_px,
                    )
                else:
                    raise TypeError(f"Unexpected defect_fn return type: {type(raw).__name__}")
            except Exception as exc:
                base = InspectionVerdict(
                    color=hsv_color,
                    intact=False,
                    confidence=0.0,
                    defect_reason=f"forgis.defect error (fail-closed): {type(exc).__name__}",
                    source="defect-error",
                    latency_s=round(time.monotonic() - t0, 3),
                    face="unknown",
                    outline_ok=False,
                )

        if self.explainer is not None:
            expl_secret = str(getattr(self.explainer, "api_key", "") or "")
            try:
                if isinstance(self.explainer, CosmosReason2Inspector):
                    exp = self.explainer.inspect(
                        repaired_full_bytes,
                        color_hint=base.normalized_color() or norm_expected or hsv_color,
                    )
                else:
                    exp = self.explainer.inspect(crop_bytes)
                expl_text = redact_secrets(
                    exp.defect_reason
                    or (
                        f"Cosmos Reason: {exp.color or '?'} {'intact' if exp.intact else 'defect'} "
                        f"({exp.confidence:.0%})"
                    ),
                    extra_secrets=(expl_secret,),
                )
                if self.cosmos_has_vote and not exp.intact and exp.source == "cosmos-reason2":
                    base = replace(
                        base,
                        intact=False,
                        defect_reason=redact_secrets(
                            base.defect_reason or f"Cosmos Reason reject: {exp.defect_reason}",
                            extra_secrets=(expl_secret,),
                        ),
                        explanation=expl_text,
                        latency_s=round(time.monotonic() - t0, 3),
                    )
                else:
                    base = replace(
                        base,
                        explanation=expl_text,
                        latency_s=round(time.monotonic() - t0, 3),
                    )
            except Exception as exc:
                base = replace(base, explanation=f"explainer unavailable ({type(exc).__name__})")
        return base


class MockInspector:
    """Cycles through realistic Challenge 3 inspection verdicts for offline testing and UI demos."""

    DEFAULT_SCRIPT: tuple[InspectionVerdict, ...] = (
        InspectionVerdict("blue", True, 0.96, "", "mock-defect", 0.12, face="open", anomaly_score=0.82,
                          anomaly_threshold=2.4, outline_ok=True, explanation="Both M3 screws & rail feet intact."),
        InspectionVerdict("black", False, 0.93, "missing clamp screw", "mock-defect", 0.14, face="open",
                          anomaly_score=3.85, anomaly_threshold=2.4, outline_ok=True,
                          explanation="Left clamp screw shaft appears empty."),
        InspectionVerdict("black", True, 0.94, "", "mock-defect", 0.11, face="open", anomaly_score=0.91,
                          anomaly_threshold=2.4, outline_ok=True, explanation="Housing & clamps intact."),
        InspectionVerdict("blue", True, 0.95, "", "mock-defect", 0.10, face="closed", anomaly_score=0.75,
                          anomaly_threshold=2.4, outline_ok=True, explanation="Closed wall up; skipping non-scarce."),
        InspectionVerdict("beige", True, 0.95, "", "mock-defect", 0.13, face="open", anomaly_score=0.88,
                          anomaly_threshold=2.4, outline_ok=True, explanation="Open side intact beige block."),
        InspectionVerdict("blue", True, 0.97, "", "mock-defect", 0.10, face="open", anomaly_score=0.79,
                          anomaly_threshold=2.4, outline_ok=True, explanation="Clean blue block."),
        InspectionVerdict("blue", True, 0.96, "", "mock-defect", 0.10, face="open", anomaly_score=0.81,
                          anomaly_threshold=2.4, outline_ok=True, explanation="Quota full -> skip."),
        InspectionVerdict("black", False, 0.89, "unseen defect: snapped rail foot", "mock-defect", 0.15, face="open",
                          anomaly_score=4.20, anomaly_threshold=2.4, outline_ok=False,
                          explanation="Lower DIN-rail foot silhouette truncated."),
        InspectionVerdict("black", True, 0.95, "", "mock-defect", 0.11, face="open", anomaly_score=0.95,
                          anomaly_threshold=2.4, outline_ok=True, explanation="Intact black block completes kit."),
    )

    def __init__(self, script: Sequence[InspectionVerdict] | None = None, delay_s: float = 0.25) -> None:
        self.script = list(script) if script is not None else list(self.DEFAULT_SCRIPT)
        self.delay_s = float(delay_s)
        self._idx = 0

    def inspect(self, image_jpeg: bytes) -> InspectionVerdict:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        verdict = self.script[self._idx % len(self.script)]
        self._idx += 1
        return verdict
