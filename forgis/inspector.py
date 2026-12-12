"""Colour and open-set defect inspection adapters for the two-stage kitting orchestrator.

Provides:
  - classify_color_hsv(): fast HSV colour classifier for blue / black / beige terminal blocks (glare-resistant).
  - CosmosReason2Inspector: OpenAI-compatible HTTP client for nvidia/Cosmos-Reason2-8B (Brev or build.nvidia.com),
    failing CLOSED (intact=False, confidence=0.0 -> REJECT) on any transport/parse error so defects never enter the kit.
  - MockInspector: scripted verdicts for offline dry-run testing and UI demos.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Protocol, Sequence

import numpy as np

from forgis.kit_state import VALID_COLORS, InspectionVerdict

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
    """Extract a JSON object from a VLM response that may include think tags or markdown fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    if fence:
        return json.loads(fence.group(1))
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        return json.loads(cleaned[start : end + 1])
    raise ValueError(f"No JSON object found in VLM response: {text[:160]!r}")


class CosmosReason2Inspector:
    """OpenAI-compatible vision client for Cosmos Reason 2 (Brev vLLM server or NVIDIA NIM endpoint).

    Safety invariant: any network timeout, HTTP error, or unparseable output returns intact=False, confidence=0.0
    so the KitStateManager routes the block to REJECT rather than risking a defective block in the kit.
    """

    def __init__(
        self,
        endpoint_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 15.0,
        crop_frac: float = 0.65,
        hsv_color_fallback: bool = True,
    ) -> None:
        self.endpoint_url = (endpoint_url or os.environ.get("COSMOS_REASON_URL", "")).rstrip("/")
        self.model = model or os.environ.get("COSMOS_REASON_MODEL", "nvidia/Cosmos-Reason2-8B")
        self.api_key = api_key if api_key is not None else os.environ.get("COSMOS_REASON_API_KEY", "")
        self.timeout_s = float(timeout_s)
        self.crop_frac = float(crop_frac)
        self.hsv_color_fallback = bool(hsv_color_fallback)

    def _chat_url(self) -> str:
        if self.endpoint_url.endswith("/chat/completions"):
            return self.endpoint_url
        return f"{self.endpoint_url}/v1/chat/completions"

    def inspect(self, image_jpeg: bytes) -> InspectionVerdict:
        t0 = time.monotonic()
        crop = center_crop_jpeg(image_jpeg, self.crop_frac)
        hsv_color: str | None = None
        if self.hsv_color_fallback:
            try:
                import cv2

                bgr = cv2.imdecode(np.frombuffer(crop, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None:
                    hsv_color, _ = classify_color_hsv(bgr)
            except Exception:
                hsv_color = None

        if not self.endpoint_url:
            return InspectionVerdict(
                color=hsv_color,
                intact=False,
                confidence=0.0,
                defect_reason="COSMOS_REASON_URL not configured (fail-closed reject)",
                source="cosmos-unconfigured",
                latency_s=round(time.monotonic() - t0, 3),
            )

        b64 = base64.b64encode(crop).decode("ascii")
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": COSMOS_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": COSMOS_USER_PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
        }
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
            parsed = parse_vlm_json(content)
            color = parsed.get("color")
            if color not in VALID_COLORS:
                color = hsv_color
            intact = bool(parsed.get("intact", False))
            conf = float(parsed.get("confidence", 0.0))
            conf = max(0.0, min(1.0, conf))
            reason = str(parsed.get("defect_reason") or "").strip()
            return InspectionVerdict(
                color=color,
                intact=intact,
                confidence=conf,
                defect_reason=reason,
                source="cosmos-reason2",
                latency_s=round(time.monotonic() - t0, 3),
            )
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
            return InspectionVerdict(
                color=hsv_color,
                intact=False,
                confidence=0.0,
                defect_reason=f"inspector error (fail-closed): {type(exc).__name__}",
                source="cosmos-error",
                latency_s=round(time.monotonic() - t0, 3),
            )


class MockInspector:
    """Cycles through realistic Challenge 3 inspection verdicts for offline testing and UI demos."""

    DEFAULT_SCRIPT: tuple[InspectionVerdict, ...] = (
        InspectionVerdict("blue", True, 0.96, "", "mock-cosmos", 0.35),
        InspectionVerdict("black", False, 0.93, "missing clamp screw", "mock-cosmos", 0.42),
        InspectionVerdict("black", True, 0.94, "", "mock-cosmos", 0.31),
        InspectionVerdict("blue", True, 0.72, "glare near rail foot (uncertain)", "mock-cosmos", 0.39),
        InspectionVerdict("beige", True, 0.95, "", "mock-cosmos", 0.33),
        InspectionVerdict("blue", True, 0.97, "", "mock-cosmos", 0.29),
        InspectionVerdict("blue", True, 0.96, "", "mock-cosmos", 0.30),  # tests quota-full SKIP
        InspectionVerdict("black", False, 0.89, "unseen defect: cracked side wall", "mock-cosmos", 0.44),
        InspectionVerdict("black", True, 0.95, "", "mock-cosmos", 0.32),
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
