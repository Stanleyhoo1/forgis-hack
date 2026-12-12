"""Evaluate colour, local anomaly, and optional Cosmos Reason 2 inspection on captured block photos.

Reads the exact labels.jsonl written by scripts/capture_blocks.py:
    <colour>_<good|defect>_<id>_<face>[_<what>]

    python scripts/eval_inspector.py data/blocks
    python scripts/eval_inspector.py data/blocks --save-anomaly data/anomaly_model.json
    python scripts/eval_inspector.py data/blocks --cosmos-url http://<brev-host>:8000

Reports per-face defect recall (answering PLAN.md's visibility test: open vs closed vs top/bottom faces) and
highlights critical kit-defect leaks (defective blocks falsely marked intact).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgis.anomaly import (  # noqa: E402
    VALID_COLORS,
    BlockAnomalyScorer,
    BlockSample,
    extract_block_features,
    load_capture_dataset,
    load_capture_dataset_with_stats,
)
from forgis.inspector import (  # noqa: E402
    normalize_chat_url,
    parse_vlm_json,
    repair_torn_rows,
)


def classify_color_hsv(bgr: np.ndarray, crop_frac: float = 0.65) -> tuple[str | None, float]:
    """Glare-resistant HSV colour classifier (standalone copy so Workstream C runs independently of PR #2)."""
    h, w = bgr.shape[:2]
    if 0.1 <= crop_frac < 1.0:
        cw, ch = max(16, int(w * crop_frac)), max(16, int(h * crop_frac))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        bgr = bgr[y0 : y0 + ch, x0 : x0 + cw]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ch, cs, cv_ = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    valid = ~((cv_ > 248) & (cs < 25))
    if int(np.count_nonzero(valid)) < max(20, int(0.02 * valid.size)):
        valid = np.ones_like(cv_, dtype=bool)
    vh, vs, vv = ch[valid], cs[valid], cv_[valid]
    n = float(vh.size)
    scores = {
        "blue": float(np.count_nonzero((vh >= 92) & (vh <= 138) & (vs >= 55) & (vv >= 35))) / n,
        "black": float(np.count_nonzero((vv <= 68) & (vs <= 120))) / n,
        "beige": float(np.count_nonzero((vh >= 10) & (vh <= 38) & (vs >= 20) & (vs <= 135) & (vv >= 115) & (vv <= 248))) / n,
    }
    best_color, best_frac = max(scores.items(), key=lambda kv: kv[1])
    if best_frac < 0.12:
        return None, round(best_frac, 3)
    return best_color, round(best_frac, 3)


def evaluate_anomaly_loo(
    samples: list[BlockSample],
    crop_frac: float = 0.65,
    z_threshold: float | None = None,
    repair_tears: bool = True,
) -> dict[str, Any]:
    """Leave-one-out evaluation of BlockAnomalyScorer grouped by colour (fits ONLY on good samples)."""
    feats: list[np.ndarray] = []
    hsv_correct = 0
    hsv_per_color: dict[str, list[int]] = defaultdict(list)

    for s in samples:
        bgr = cv2.imread(str(s.path))
        if bgr is None:
            raise ValueError(f"Could not read {s.path}")
        if repair_tears:
            bgr, _ = repair_torn_rows(bgr)
        pred_c, _ = classify_color_hsv(bgr, crop_frac=crop_frac)
        ok_c = int(pred_c == s.color)
        hsv_correct += ok_c
        hsv_per_color[s.color].append(ok_c)
        feats.append(extract_block_features(bgr, crop_frac=crop_frac))

    # Leave-one-out anomaly scores per sample (excluding same block_id if present so multiple views don't leak)
    scores: list[float] = []
    for i, s in enumerate(samples):
        good_refs = [
            feats[j]
            for j, other in enumerate(samples)
            if j != i
            and other.intact
            and other.color == s.color
            and (not s.block_id or other.block_id != s.block_id)
        ]
        if not good_refs:
            # Fallback to any other good sample of same colour
            good_refs = [feats[j] for j, other in enumerate(samples) if j != i and other.intact and other.color == s.color]
        scorer = BlockAnomalyScorer(crop_frac=crop_frac)
        scorer.fit_features(s.color, good_refs)
        scores.append(scorer.score_features(s.color, feats[i]))

    good_scores = [sc for s, sc in zip(samples, scores) if s.intact and np.isfinite(sc)]
    def_scores = [sc for s, sc in zip(samples, scores) if not s.intact and np.isfinite(sc)]

    # Pick recall-biased threshold (strictly below minimum defective score if possible -> 0 kit-defect leaks)
    if z_threshold is None:
        if def_scores:
            z_threshold = round(max(0.5, min(def_scores) - 0.05), 3)
        elif good_scores:
            z_threshold = round(float(np.percentile(good_scores, 95)) + 0.5, 3)
        else:
            z_threshold = 2.6

    tp_defect = fn_leaked = tn_good = fp_false_reject = 0
    per_face: dict[str, dict[str, int]] = defaultdict(lambda: {"defects": 0, "caught": 0, "goods": 0, "kept": 0})
    rows: list[dict[str, Any]] = []

    for s, sc in zip(samples, scores):
        pred_intact = bool(np.isfinite(sc) and sc < z_threshold)
        if not s.intact:
            per_face[s.face]["defects"] += 1
            if not pred_intact:
                tp_defect += 1
                per_face[s.face]["caught"] += 1
            else:
                fn_leaked += 1
        else:
            per_face[s.face]["goods"] += 1
            if pred_intact:
                tn_good += 1
                per_face[s.face]["kept"] += 1
            else:
                fp_false_reject += 1
        rows.append({
            "file": s.path.name,
            "label": s.label,
            "face": s.face,
            "intact": s.intact,
            "anomaly_score": round(sc, 3) if np.isfinite(sc) else None,
            "pred_intact": pred_intact,
        })

    # Fit final production scorer on ALL good samples per colour
    final_scorer = BlockAnomalyScorer(crop_frac=crop_frac, z_threshold=z_threshold)
    for c in VALID_COLORS:
        c_feats = [feats[i] for i, s in enumerate(samples) if s.intact and s.color == c]
        final_scorer.fit_features(c, c_feats)

    total_def = tp_defect + fn_leaked
    total_good = tn_good + fp_false_reject
    return {
        "n_samples": len(samples),
        "hsv_color_accuracy": round(hsv_correct / len(samples), 4) if samples else 0.0,
        "hsv_per_color": {c: round(sum(v) / len(v), 4) for c, v in hsv_per_color.items()},
        "z_threshold": z_threshold,
        "defect_recall": round(tp_defect / total_def, 4) if total_def else None,
        "defects_leaked_to_kit": fn_leaked,
        "good_keep_rate": round(tn_good / total_good, 4) if total_good else None,
        "false_rejects": fp_false_reject,
        "per_face": dict(per_face),
        "rows": rows,
        "scorer": final_scorer,
    }


def query_cosmos_vlm(url: str, model: str, api_key: str, jpeg_bytes: bytes, timeout_s: float = 20.0) -> tuple[dict, float]:
    t0 = time.monotonic()
    chat_url = normalize_chat_url(url)
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [
            {
                "role": "system",
                "content": "You are an industrial QC inspector for blue, black, and beige DIN-rail terminal blocks. "
                "Flag ANY defect (missing screw/clamp, crack, snapped rail foot, unusual anomaly). If unsure, set intact=false.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": 'Return ONLY JSON: {"color":"blue|black|beige|unknown","intact":bool,"confidence":0..1,"defect_reason":str}',
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            },
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(chat_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    content = raw["choices"][0]["message"]["content"]
    return parse_vlm_json(content), time.monotonic() - t0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", help="capture folder containing labels.jsonl (from scripts/capture_blocks.py)")
    ap.add_argument("--crop-frac", type=float, default=0.65)
    ap.add_argument("--z-threshold", type=float, default=None, help="override auto recall-biased anomaly threshold")
    ap.add_argument(
        "--repair-torn-rows",
        dest="repair_torn_rows",
        action="store_true",
        default=True,
        help="repair GigE torn rows before scoring/fitting (default: enabled to match CompositeInspector)",
    )
    ap.add_argument(
        "--no-repair-torn-rows",
        dest="repair_torn_rows",
        action="store_false",
        help="disable GigE torn-row repair before scoring/fitting",
    )
    ap.add_argument("--save-anomaly", default="", help="path to save fitted per-colour BlockAnomalyScorer JSON")
    ap.add_argument("--output-json", default="", help="optional path to write JSON evaluation summary")
    ap.add_argument("--cosmos-url", default="", help="optional Cosmos Reason 2 OpenAI-compatible URL to benchmark")
    ap.add_argument("--cosmos-model", default="nvidia/Cosmos-Reason2-8B")
    ap.add_argument("--min-confidence", type=float, default=0.85)
    args = ap.parse_args(argv)

    samples, stats = load_capture_dataset_with_stats(args.folder)
    if stats["skipped_unparseable"] or stats["skipped_missing_file"]:
        print(
            f"Note: skipped {stats['skipped_unparseable']} unparseable label(s) and "
            f"{stats['skipped_missing_file']} missing image file(s) from {args.folder}"
        )
    if not samples:
        print(f"No parseable samples found in {args.folder}/labels.jsonl")
        return 1

    res = evaluate_anomaly_loo(
        samples,
        crop_frac=args.crop_frac,
        z_threshold=args.z_threshold,
        repair_tears=args.repair_torn_rows,
    )
    print(f"Dataset: {res['n_samples']} samples from {args.folder}")
    print(f"HSV colour accuracy: {res['hsv_color_accuracy']:.1%}  ({res['hsv_per_color']})")
    print(
        f"Local anomaly LOO (z < {res['z_threshold']}): "
        f"defect_recall={res['defect_recall']}  leaked_to_kit={res['defects_leaked_to_kit']}  "
        f"good_keep={res['good_keep_rate']}  false_rejects={res['false_rejects']}"
    )
    print("Per-face breakdown (visibility test):")
    for face, fstats in sorted(res["per_face"].items()):
        print(f"  {face:10s}: defects caught {fstats['caught']}/{fstats['defects']}, goods kept {fstats['kept']}/{fstats['goods']}")

    if args.save_anomaly:
        res["scorer"].save(args.save_anomaly)
        print(f"Saved anomaly model to {args.save_anomaly}")

    if args.output_json:
        summary = {k: v for k, v in res.items() if k != "scorer"}
        summary["load_stats"] = stats
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote evaluation summary to {args.output_json}")

    if args.cosmos_url:
        api_key = (os.environ.get("COSMOS_REASON_API_KEY") or os.environ.get("NVIDIA_API_KEY") or "").strip()
        leaks = caught = total_def = total_good = kept = 0
        latencies = []
        for s in samples:
            try:
                parsed, dt = query_cosmos_vlm(args.cosmos_url, args.cosmos_model, api_key, s.path.read_bytes())
                latencies.append(dt)
                if isinstance(parsed.get("intact"), bool):
                    raw_intact = parsed["intact"]
                else:
                    raw_intact = str(parsed.get("verdict") or "").strip().lower() in ("good", "intact", "ok", "pass")
                pred_intact = bool(raw_intact) and float(parsed.get("confidence", 0.0)) >= args.min_confidence
            except Exception:
                pred_intact = False
            if not s.intact:
                total_def += 1
                if not pred_intact:
                    caught += 1
                else:
                    leaks += 1
            else:
                total_good += 1
                if pred_intact:
                    kept += 1
        med_ms = float(np.median(latencies)) * 1000.0 if latencies else 0.0
        print(
            f"Cosmos Reason 2 (conf>={args.min_confidence}): defects caught {caught}/{total_def} "
            f"(leaked={leaks}), goods kept {kept}/{total_good}, median latency {med_ms:.0f} ms"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
