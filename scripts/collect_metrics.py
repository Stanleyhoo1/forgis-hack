#!/usr/bin/env python3
"""Collect pipeline, perception, gate, and live-run metrics for PIPELINE.md and slides.

Pure Python (standard library only). Reads optional paths to:
  - pipeline_status.json   (scripts/pipeline.sh)
  - rewards.jsonl          (Flora Rewarder cache, <work>/flora/rewards.jsonl)
  - eval.log               (GR00T open-loop eval output, <work>/eval.log)
  - transfer bench.json    (scripts/transfer_bench.sh / transfer_hook.py bench)
  - eval_inspector JSON    (scripts/eval_inspector.py summary JSON)
  - eval_cosmos_gate JSON  (scripts/eval_cosmos_gate.py --output-json)
  - orchestrator run logs  (KittingOrchestrator.snapshot() JSON, BlockEvent JSONL, or *.skills.jsonl)

Prints a clean Markdown metrics summary (plus PLAN.md §7.5 self-assessment rows) and a JSON summary
so overnight results can be dropped straight into PIPELINE.md and presentation slides in one command.
Never invents missing numbers (marks missing inputs [TBD]) and redacts any secret/token patterns.

Examples:
    python scripts/collect_metrics.py --work-dir "$DATA_ROOT/work" \\
        --transfer-bench "$DATA_ROOT/transfer_bench/latest/bench.json" \\
        --eval-inspector reports/inspector.json \\
        --eval-cosmos-gate reports/cosmos_gate.json \\
        --orchestrator-log data/runs/live_kit.json

    python scripts/collect_metrics.py --work-dir "$DATA_ROOT/work" \\
        --format markdown --output-md reports/metrics.md --output-json reports/metrics.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Secret redaction (mirrors scripts/eval_cosmos_gate.py security invariants)
# ---------------------------------------------------------------------------
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{4,}", flags=re.I)
_AUTH_HEADER_RE = re.compile(r"(Authorization\s*[:=]\s*)([^\r\n,\"']+)", flags=re.I)
_KNOWN_KEY_PREFIX_RE = re.compile(r"\b(?:nvapi|sk|hf)_[A-Za-z0-9_\-]{6,}\b|\b(?:nvapi|sk)-[A-Za-z0-9_\-]{6,}\b")
_QUERY_SECRET_RE = re.compile(r"([?&](?:api[_-]?key|token|secret|key)=)([^&\s\"']+)", flags=re.I)
_URL_USERINFO_RE = re.compile(r"(https?://)([^/@\s]+)@")

_ENV_SECRET_VARS = (
    "GROOT_API_TOKEN",
    "COSMOS_REASON_API_KEY",
    "NVIDIA_API_KEY",
    "HF_TOKEN",
    "CELL_TOKEN",
    "DISCORD_BOT_TOKEN",
)


def redact_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Mask tokens, API keys, and URL credentials before printing or writing files."""
    if not text:
        return text
    out = text
    secrets_to_mask: list[str] = []
    for var in _ENV_SECRET_VARS:
        val = os.environ.get(var, "").strip()
        if val:
            secrets_to_mask.append(val)
    for item in extra_secrets:
        if item and item.strip():
            secrets_to_mask.append(item.strip())
    for secret in sorted(set(secrets_to_mask), key=len, reverse=True):
        out = out.replace(secret, "[REDACTED]")
    out = _BEARER_RE.sub(r"\1[REDACTED]", out)
    out = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", out)
    out = _KNOWN_KEY_PREFIX_RE.sub("[REDACTED]", out)
    out = _URL_USERINFO_RE.sub(r"\1[REDACTED]@", out)
    out = _QUERY_SECRET_RE.sub(r"\1[REDACTED]", out)
    return out


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _to_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"line {idx} is not a JSON object")
        rows.append(item)
    return rows


def _fmt_float(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.{digits}f}%"


def _esc_md(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ").strip()


def _tail_name(path_str: str | None) -> str | None:
    if not path_str:
        return None
    cleaned = str(path_str).rstrip("/")
    if not cleaned or cleaned.lower() == "none":
        return None
    return Path(cleaned).name or cleaned


# ---------------------------------------------------------------------------
# Per-artifact parsers
# ---------------------------------------------------------------------------
def parse_pipeline_status(path: Path | None) -> dict[str, Any]:
    """Parse scripts/pipeline.sh's pipeline_status.json."""
    if path is None:
        return {"status": "not_provided"}
    if not path.is_file():
        return {"status": "missing", "path": str(path), "error": "file not found"}
    try:
        data = _read_json(path)
        if not isinstance(data, dict):
            return {"status": "error", "path": str(path), "error": "root JSON value is not an object"}
    except (OSError, ValueError) as exc:
        return {"status": "error", "path": str(path), "error": str(exc)}

    datasets_raw = str(data.get("datasets") or "").strip()
    datasets = [d for d in datasets_raw.split(":") if d] if datasets_raw else []
    flora = data.get("flora") if isinstance(data.get("flora"), dict) else {}
    transfer = data.get("transfer") if isinstance(data.get("transfer"), dict) else {}

    checkpoint = data.get("checkpoint")
    if isinstance(checkpoint, str) and checkpoint.strip().lower() in ("", "none", "null"):
        checkpoint = None
    served = data.get("served")
    if isinstance(served, str) and served.strip().lower() in ("", "none", "null"):
        served = None

    return {
        "status": "ok",
        "path": str(path),
        "pipeline_state": data.get("state"),
        "step": _to_int(data.get("step")),
        "step_name": data.get("step_name"),
        "failed_step": data.get("failed_step"),
        "started": data.get("started"),
        "finished": data.get("finished"),
        "updated": data.get("updated"),
        "episodes": _to_int(data.get("episodes")),
        "datasets": datasets,
        "checkpoint": checkpoint,
        "checkpoint_name": _tail_name(checkpoint),
        "served": served,
        "served_name": _tail_name(served),
        "server_port": _to_int(data.get("server_port")),
        "eval_mae": _to_float(data.get("eval_mae")),
        "eval_mse": _to_float(data.get("eval_mse")),
        "flora": {
            "scored": _to_int(flora.get("flora_scored")),
            "dropped": _to_int(flora.get("flora_dropped")),
            "compared": _to_int(flora.get("flora_compared")),
            "agreement": _to_float(flora.get("flora_agreement")),
        }
        if flora
        else None,
        "transfer": {
            "state": transfer.get("state"),
            "episodes": _to_int(transfer.get("episodes")),
            "frames": _to_int(transfer.get("frames")),
            "clips_ok": _to_int(transfer.get("ok")),
            "clips_failed": _to_int(transfer.get("failed")),
            "clips_timeout": _to_int(transfer.get("timeout")),
            "wall_s": _to_float(transfer.get("wall_s")),
            "out": transfer.get("out"),
            "error": transfer.get("error") or transfer.get("first_error"),
        }
        if transfer
        else None,
    }


def parse_rewards_jsonl(path: Path | None, flora_min: float = 3.0) -> dict[str, Any]:
    """Parse Flora Rewarder rewards.jsonl (deduplicated by id, last entry wins like flora_steps.py)."""
    if path is None:
        return {"status": "not_provided"}
    if not path.is_file():
        return {"status": "missing", "path": str(path), "error": "file not found"}
    try:
        rows = _read_jsonl(path)
    except (OSError, ValueError) as exc:
        return {"status": "error", "path": str(path), "error": str(exc)}

    by_id: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(rows):
        ep_id = str(row.get("id") or f"row_{idx}")
        by_id[ep_id] = row

    scores: list[float] = []
    passed = 0
    dropped = 0
    missing_score = 0
    per_episode: list[dict[str, Any]] = []
    for ep_id in sorted(by_id):
        row = by_id[ep_id]
        score = _to_float(row.get("expected_score"))
        if score is None:
            score = _to_float(row.get("score"))
        if score is None:
            missing_score += 1
            dropped += 1
            ep_passed = False
        else:
            scores.append(score)
            ep_passed = score >= flora_min
            if ep_passed:
                passed += 1
            else:
                dropped += 1
        per_episode.append(
            {
                "id": ep_id,
                "score": round(score, 4) if score is not None else None,
                "passed": ep_passed,
            }
        )

    return {
        "status": "ok",
        "path": str(path),
        "flora_min": float(flora_min),
        "raw_rows": len(rows),
        "scored_episodes": len(by_id),
        "valid_scores": len(scores),
        "missing_scores": missing_score,
        "passed_count": passed,
        "dropped_count": dropped,
        "pass_rate": round(passed / len(by_id), 4) if by_id else None,
        "min_score": round(min(scores), 4) if scores else None,
        "median_score": round(float(statistics.median(scores)), 4) if scores else None,
        "mean_score": round(float(statistics.mean(scores)), 4) if scores else None,
        "max_score": round(max(scores), 4) if scores else None,
        "episodes": per_episode,
    }


_AVG_MSE_RE = re.compile(r"Average\s+MSE\s+across\s+all\s+trajs\s*:\s*([0-9.eE+-]+)", flags=re.I)
_AVG_MAE_RE = re.compile(r"Average\s+MAE\s+across\s+all\s+trajs\s*:\s*([0-9.eE+-]+)", flags=re.I)
_TRAJ_LINE_RE = re.compile(
    r"(?:traj(?:ectory)?\s*(?:id)?\s*[=:#]?\s*(\d+))[^\n]*?(?:mse\s*[=:]\s*([0-9.eE+-]+))[^\n]*?(?:mae\s*[=:]\s*([0-9.eE+-]+))",
    flags=re.I,
)
_TRAJ_LINE_REV_RE = re.compile(
    r"(?:traj(?:ectory)?\s*(?:id)?\s*[=:#]?\s*(\d+))[^\n]*?(?:mae\s*[=:]\s*([0-9.eE+-]+))[^\n]*?(?:mse\s*[=:]\s*([0-9.eE+-]+))",
    flags=re.I,
)
_CKPT_RE = re.compile(r"(checkpoint-\d+)")


def parse_eval_log(path: Path | None) -> dict[str, Any]:
    """Parse GR00T open-loop eval log (scripts/pipeline.sh step 7 -> <work>/eval.log)."""
    if path is None:
        return {"status": "not_provided"}
    if not path.is_file():
        return {"status": "missing", "path": str(path), "error": "file not found"}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"status": "error", "path": str(path), "error": str(exc)}

    mse_matches = _AVG_MSE_RE.findall(text)
    mae_matches = _AVG_MAE_RE.findall(text)
    avg_mse = _to_float(mse_matches[-1]) if mse_matches else None
    avg_mae = _to_float(mae_matches[-1]) if mae_matches else None

    per_traj: list[dict[str, Any]] = []
    seen_trajs: set[int] = set()
    for line in text.splitlines():
        m = _TRAJ_LINE_RE.search(line)
        if m:
            tid = int(m.group(1))
            mse_v, mae_v = _to_float(m.group(2)), _to_float(m.group(3))
        else:
            m2 = _TRAJ_LINE_REV_RE.search(line)
            if not m2:
                continue
            tid = int(m2.group(1))
            mae_v, mse_v = _to_float(m2.group(2)), _to_float(m2.group(3))
        if tid not in seen_trajs:
            seen_trajs.add(tid)
            per_traj.append({"traj_id": tid, "mse": mse_v, "mae": mae_v})

    if avg_mse is None and per_traj:
        vals = [t["mse"] for t in per_traj if t["mse"] is not None]
        if vals:
            avg_mse = round(float(statistics.mean(vals)), 6)
    if avg_mae is None and per_traj:
        vals = [t["mae"] for t in per_traj if t["mae"] is not None]
        if vals:
            avg_mae = round(float(statistics.mean(vals)), 6)

    ckpts = _CKPT_RE.findall(text)
    return {
        "status": "ok",
        "path": str(path),
        "avg_mae": avg_mae,
        "avg_mse": avg_mse,
        "trajectories_count": len(per_traj),
        "checkpoint_hint": ckpts[-1] if ckpts else None,
        "per_traj": per_traj,
    }


def parse_transfer_bench(path: Path | None) -> dict[str, Any]:
    """Parse Cosmos Transfer 2.5 benchmark output (scripts/transfer_bench.sh -> bench.json)."""
    if path is None:
        return {"status": "not_provided"}
    if not path.is_file():
        return {"status": "missing", "path": str(path), "error": "file not found"}
    try:
        data = _read_json(path)
        if not isinstance(data, dict):
            return {"status": "error", "path": str(path), "error": "root JSON value is not an object"}
    except (OSError, ValueError) as exc:
        return {"status": "error", "path": str(path), "error": str(exc)}

    ds = data.get("dataset") if isinstance(data.get("dataset"), dict) else {}
    return {
        "status": "ok",
        "path": str(path),
        "when": data.get("when"),
        "model": data.get("model"),
        "control": data.get("control"),
        "num_steps": _to_int(data.get("num_steps")),
        "resolution": data.get("resolution"),
        "guardrails": data.get("guardrails"),
        "gpus": _to_int(data.get("gpus")),
        "cameras": data.get("cameras") if isinstance(data.get("cameras"), list) else [],
        "chunk_frames": _to_int(data.get("chunk_frames")),
        "clips_requested": _to_int(data.get("clips_requested")),
        "clips_ok": _to_int(data.get("clips_ok")),
        "wall_s": _to_float(data.get("wall_s")),
        "startup_s": _to_float(data.get("startup_s")),
        "s_per_chunk": _to_float(data.get("s_per_chunk")),
        "s_per_chunk_method": data.get("s_per_chunk_method"),
        "gpu_mem_peak_mib": _to_int(data.get("gpu_mem_peak_mib")),
        "dataset_episodes": _to_int(ds.get("episodes")),
        "dataset_windows": _to_int(ds.get("windows")),
        "decision": data.get("decision"),
    }


def parse_eval_inspector(path: Path | None) -> dict[str, Any]:
    """Parse eval_inspector JSON summary (from scripts/eval_inspector.py evaluate_anomaly_loo)."""
    if path is None:
        return {"status": "not_provided"}
    if not path.is_file():
        return {"status": "missing", "path": str(path), "error": "file not found"}
    try:
        data = _read_json(path)
        if not isinstance(data, dict):
            return {"status": "error", "path": str(path), "error": "root JSON value is not an object"}
    except (OSError, ValueError) as exc:
        return {"status": "error", "path": str(path), "error": str(exc)}

    summary = data.get("summary") if isinstance(data.get("summary"), dict) else data
    per_face_raw = summary.get("per_face") if isinstance(summary.get("per_face"), dict) else {}
    per_face: dict[str, dict[str, int]] = {}
    for face, stats in sorted(per_face_raw.items()):
        if isinstance(stats, dict):
            per_face[str(face)] = {
                "defects": _to_int(stats.get("defects")) or 0,
                "caught": _to_int(stats.get("caught")) or 0,
                "goods": _to_int(stats.get("goods")) or 0,
                "kept": _to_int(stats.get("kept")) or 0,
            }

    total_def = sum(v["defects"] for v in per_face.values()) if per_face else None
    total_caught = sum(v["caught"] for v in per_face.values()) if per_face else None
    total_good = sum(v["goods"] for v in per_face.values()) if per_face else None
    total_kept = sum(v["kept"] for v in per_face.values()) if per_face else None

    return {
        "status": "ok",
        "path": str(path),
        "n_samples": _to_int(summary.get("n_samples", summary.get("total_samples"))),
        "hsv_color_accuracy": _to_float(summary.get("hsv_color_accuracy", summary.get("color_accuracy"))),
        "hsv_per_color": summary.get("hsv_per_color") if isinstance(summary.get("hsv_per_color"), dict) else {},
        "z_threshold": _to_float(summary.get("z_threshold", summary.get("tau"))),
        "defect_recall": _to_float(summary.get("defect_recall")),
        "defects_caught": total_caught,
        "defects_total": total_def,
        "defects_leaked_to_kit": _to_int(summary.get("defects_leaked_to_kit", summary.get("bad_leaked"))),
        "good_keep_rate": _to_float(summary.get("good_keep_rate")),
        "goods_kept": total_kept,
        "goods_total": total_good,
        "false_rejects": _to_int(summary.get("false_rejects", summary.get("good_false_rejects"))),
        "per_face": per_face,
    }


def parse_eval_cosmos_gate(path: Path | None) -> dict[str, Any]:
    """Parse scripts/eval_cosmos_gate.py --output-json report."""
    if path is None:
        return {"status": "not_provided"}
    if not path.is_file():
        return {"status": "missing", "path": str(path), "error": "file not found"}
    try:
        data = _read_json(path)
        if not isinstance(data, dict):
            return {"status": "error", "path": str(path), "error": "root JSON value is not an object"}
    except (OSError, ValueError) as exc:
        return {"status": "error", "path": str(path), "error": str(exc)}

    cfg = data.get("config") if isinstance(data.get("config"), dict) else {}
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    lat = data.get("latency_s") if isinstance(data.get("latency_s"), dict) else {}
    by_color_raw = data.get("by_color") if isinstance(data.get("by_color"), dict) else {}

    by_color: dict[str, dict[str, Any]] = {}
    for color in ("beige", "black", "blue"):
        stats = by_color_raw.get(color)
        if isinstance(stats, dict):
            by_color[color] = {
                "good_total": _to_int(stats.get("good_total")) or 0,
                "good_false_rejects": _to_int(stats.get("good_false_rejects")) or 0,
                "false_reject_budget": _to_int(stats.get("false_reject_budget")),
                "budget_passed": stats.get("budget_passed"),
                "bad_caught": _to_int(stats.get("bad_caught")) or 0,
                "bad_total": _to_int(stats.get("bad_total")) or 0,
                "defect_recall": _to_float(stats.get("defect_recall")),
            }

    return {
        "status": "ok",
        "path": str(path),
        "timestamp_utc": data.get("timestamp_utc"),
        "gate_status": data.get("gate_status"),
        "cosmos_has_vote": bool(data["cosmos_has_vote"]) if "cosmos_has_vote" in data else None,
        "mode": cfg.get("mode"),
        "model": cfg.get("model"),
        "repair_torn_rows": cfg.get("repair_torn_rows"),
        "total_samples": _to_int(summary.get("total_samples")),
        "good_samples": _to_int(summary.get("good_samples")),
        "bad_samples": _to_int(summary.get("bad_samples")),
        "unseen_bad_samples": _to_int(summary.get("unseen_bad_samples")),
        "good_false_rejects": _to_int(summary.get("good_false_rejects")),
        "bad_caught": _to_int(summary.get("bad_caught")),
        "bad_leaked": _to_int(summary.get("bad_leaked")),
        "defect_recall": _to_float(summary.get("defect_recall")),
        "unseen_bad_caught": _to_int(summary.get("unseen_bad_caught")),
        "unseen_defect_recall": _to_float(summary.get("unseen_defect_recall")),
        "good_keep_rate": _to_float(summary.get("good_keep_rate")),
        "api_errors": _to_int(summary.get("api_errors")),
        "parse_errors": _to_int(summary.get("parse_errors")),
        "latency_p50_s": _to_float(lat.get("p50")),
        "latency_p95_s": _to_float(lat.get("p95")),
        "latency_max_s": _to_float(lat.get("max")),
        "latency_cap_s": _to_float(lat.get("cap_s")),
        "over_cap_count": _to_int(lat.get("over_cap_count")),
        "by_color": by_color,
        "pipeline_md_row": redact_secrets(str(data.get("pipeline_md_row") or "")) or None,
    }


def _expand_log_paths(paths: Sequence[Path]) -> list[Path]:
    expanded: list[Path] = []
    for p in paths:
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in (".json", ".jsonl"):
                    expanded.append(child)
        else:
            expanded.append(p)
    return expanded


def _ingest_snapshot(snap: Mapping[str, Any], agg: dict[str, Any]) -> None:
    agg["runs_parsed"] += 1
    kit = snap.get("kit") if isinstance(snap.get("kit"), dict) else {}
    stage1_mode = snap.get("stage1_mode")
    stage2_mode = snap.get("stage2_mode")
    if isinstance(stage1_mode, str) and stage1_mode:
        agg["stage1_modes"].add(stage1_mode)
    if isinstance(stage2_mode, str) and stage2_mode:
        agg["stage2_modes"].add(stage2_mode)

    tries = _to_int(kit.get("tries"))
    succ = _to_int(kit.get("successful_tries"))
    complete = bool(kit.get("complete") or snap.get("stage") == "complete")
    agg["tries"] += tries if tries is not None else 1
    if succ is not None:
        agg["successful_tries"] += succ
    elif complete:
        agg["successful_tries"] += 1
    if complete:
        agg["complete_kits"] += 1

    agg["blocks_placed"] += _to_int(kit.get("placed_total")) or 0
    agg["blocks_rejected"] += _to_int(kit.get("rejected")) or 0
    agg["blocks_skipped"] += _to_int(kit.get("skipped")) or 0
    agg["blocks_flipped"] += _to_int(kit.get("flipped")) or 0
    agg["missed_grasps"] += _to_int(kit.get("missed_grasps")) or 0
    agg["recoveries"] += _to_int(snap.get("recoveries")) or 0
    if snap.get("estopped") or snap.get("estop_latched"):
        agg["estops"] += 1

    history = kit.get("history") if isinstance(kit.get("history"), list) else []
    timestamps: list[float] = []
    for ev in history:
        if not isinstance(ev, dict):
            continue
        ts = _to_float(ev.get("timestamp"))
        if ts is not None:
            timestamps.append(ts)
        grasp_ok = ev.get("grasp_ok")
        if isinstance(grasp_ok, bool):
            agg["grasp_attempts"] += 1
            if grasp_ok:
                agg["grasp_successes"] += 1
    if len(timestamps) >= 2:
        timestamps.sort()
        for a, b in zip(timestamps, timestamps[1:]):
            dt = b - a
            if 0.0 < dt < 600.0:
                agg["cycle_times_s"].append(dt)


def _ingest_block_events(events: Sequence[Mapping[str, Any]], agg: dict[str, Any]) -> None:
    agg["runs_parsed"] += 1
    timestamps: list[float] = []
    for ev in events:
        decision = str(ev.get("decision") or "").lower()
        placed_ok = bool(ev.get("placed_ok", False))
        grasp_ok = ev.get("grasp_ok")
        ts = _to_float(ev.get("timestamp"))
        if ts is not None:
            timestamps.append(ts)
        if isinstance(grasp_ok, bool):
            agg["grasp_attempts"] += 1
            if grasp_ok:
                agg["grasp_successes"] += 1
            else:
                agg["missed_grasps"] += 1
        if decision == "skip":
            agg["blocks_skipped"] += 1
        elif decision == "flip":
            agg["blocks_flipped"] += 1
        elif decision == "kit" and placed_ok:
            agg["blocks_placed"] += 1
        elif decision == "reject" and placed_ok:
            agg["blocks_rejected"] += 1
    if len(timestamps) >= 2:
        timestamps.sort()
        for a, b in zip(timestamps, timestamps[1:]):
            dt = b - a
            if 0.0 < dt < 600.0:
                agg["cycle_times_s"].append(dt)


def _ingest_skill_log(rows: Sequence[Mapping[str, Any]], agg: dict[str, Any]) -> None:
    agg["skill_episodes"] += 1
    starts: list[float] = []
    ends: list[float] = []
    for row in rows:
        st = _to_float(row.get("start"))
        en = _to_float(row.get("end"))
        stage = _to_int(row.get("stage"))
        if stage == 1:
            agg["stage1_skills"] += 1
        elif stage == 2:
            agg["stage2_skills"] += 1
        if st is not None:
            starts.append(st)
        if en is not None:
            ends.append(en)
    if starts and ends:
        dur = max(ends) - min(starts)
        if 0.0 < dur < 600.0:
            agg["cycle_times_s"].append(dur)


def parse_orchestrator_logs(paths: Sequence[Path]) -> dict[str, Any]:
    """Parse orchestrator snapshot JSONs, BlockEvent JSONLs, or DataEngineRecorder *.skills.jsonl logs."""
    if not paths:
        return {"status": "not_provided"}

    expanded = _expand_log_paths(paths)
    if not expanded:
        return {"status": "missing", "paths": [str(p) for p in paths], "error": "no JSON/JSONL files found"}

    agg: dict[str, Any] = {
        "files_ok": 0,
        "files_missing": [],
        "files_error": [],
        "runs_parsed": 0,
        "tries": 0,
        "successful_tries": 0,
        "complete_kits": 0,
        "blocks_placed": 0,
        "blocks_rejected": 0,
        "blocks_skipped": 0,
        "blocks_flipped": 0,
        "missed_grasps": 0,
        "grasp_attempts": 0,
        "grasp_successes": 0,
        "recoveries": 0,
        "estops": 0,
        "stage1_modes": set(),
        "stage2_modes": set(),
        "cycle_times_s": [],
        "skill_episodes": 0,
        "stage1_skills": 0,
        "stage2_skills": 0,
    }

    for p in expanded:
        if not p.is_file():
            agg["files_missing"].append(str(p))
            continue
        try:
            if p.suffix.lower() == ".jsonl":
                rows = _read_jsonl(p)
                if not rows:
                    agg["files_ok"] += 1
                    continue
                sample = rows[-1]
                if "kit" in sample and "stage" in sample:
                    # Streaming snapshots from one run -> use the terminal snapshot to avoid double counting.
                    _ingest_snapshot(sample, agg)
                elif "skill" in sample and "start" in sample:
                    _ingest_skill_log(rows, agg)
                elif "decision" in sample:
                    _ingest_block_events(rows, agg)
                else:
                    raise ValueError("unrecognized JSONL log schema")
                agg["files_ok"] += 1
            else:
                obj = _read_json(p)
                if isinstance(obj, dict) and ("kit" in obj or "stage" in obj):
                    _ingest_snapshot(obj, agg)
                elif isinstance(obj, list):
                    if obj and isinstance(obj[0], dict) and ("kit" in obj[0] or "stage" in obj[0]):
                        for snap in obj:
                            if isinstance(snap, dict):
                                _ingest_snapshot(snap, agg)
                    elif obj and isinstance(obj[0], dict) and "decision" in obj[0]:
                        _ingest_block_events([x for x in obj if isinstance(x, dict)], agg)
                    elif obj and isinstance(obj[0], dict) and "skill" in obj[0]:
                        _ingest_skill_log([x for x in obj if isinstance(x, dict)], agg)
                    elif not obj:
                        pass
                    else:
                        raise ValueError("unrecognized JSON list log schema")
                else:
                    raise ValueError("unrecognized JSON log schema")
                agg["files_ok"] += 1
        except (OSError, ValueError) as exc:
            agg["files_error"].append({"path": str(p), "error": str(exc)})

    if agg["files_ok"] == 0:
        status = "missing" if agg["files_missing"] and not agg["files_error"] else "error"
    else:
        status = "ok"

    cycle_times = agg["cycle_times_s"]
    grasp_rate = (
        round(agg["grasp_successes"] / agg["grasp_attempts"], 4) if agg["grasp_attempts"] > 0 else None
    )
    kit_success_rate = round(agg["successful_tries"] / agg["tries"], 4) if agg["tries"] > 0 else None

    return {
        "status": status,
        "files_ok": agg["files_ok"],
        "files_missing": agg["files_missing"],
        "files_error": agg["files_error"],
        "runs_parsed": agg["runs_parsed"],
        "tries": agg["tries"],
        "successful_tries": agg["successful_tries"],
        "kit_success_rate": kit_success_rate,
        "complete_kits": agg["complete_kits"],
        "blocks_placed": agg["blocks_placed"],
        "blocks_rejected": agg["blocks_rejected"],
        "blocks_skipped": agg["blocks_skipped"],
        "blocks_flipped": agg["blocks_flipped"],
        "missed_grasps": agg["missed_grasps"],
        "grasp_attempts": agg["grasp_attempts"],
        "grasp_successes": agg["grasp_successes"],
        "grasp_success_rate": grasp_rate,
        "recoveries": agg["recoveries"],
        "estops": agg["estops"],
        "stage1_modes": sorted(agg["stage1_modes"]),
        "stage2_modes": sorted(agg["stage2_modes"]),
        "cycle_time_median_s": round(float(statistics.median(cycle_times)), 2) if cycle_times else None,
        "cycle_time_mean_s": round(float(statistics.mean(cycle_times)), 2) if cycle_times else None,
        "cycle_samples": len(cycle_times),
        "skill_episodes": agg["skill_episodes"],
        "stage1_skills": agg["stage1_skills"],
        "stage2_skills": agg["stage2_skills"],
    }


# ---------------------------------------------------------------------------
# Aggregation & Markdown rendering
# ---------------------------------------------------------------------------
def collect_all(
    *,
    work_dir: Path | None = None,
    pipeline_status_path: Path | None = None,
    rewards_path: Path | None = None,
    flora_min: float = 3.0,
    eval_log_path: Path | None = None,
    transfer_bench_path: Path | None = None,
    eval_inspector_path: Path | None = None,
    eval_cosmos_gate_path: Path | None = None,
    orchestrator_log_paths: Sequence[Path] = (),
    label: str = "",
) -> dict[str, Any]:
    """Collect and normalize all available hackathon metrics into a single JSON-ready dict."""
    if work_dir is not None:
        if pipeline_status_path is None and (work_dir / "pipeline_status.json").is_file():
            pipeline_status_path = work_dir / "pipeline_status.json"
        if rewards_path is None and (work_dir / "flora" / "rewards.jsonl").is_file():
            rewards_path = work_dir / "flora" / "rewards.jsonl"
        if eval_log_path is None and (work_dir / "eval.log").is_file():
            eval_log_path = work_dir / "eval.log"

    pipeline = parse_pipeline_status(pipeline_status_path)
    flora = parse_rewards_jsonl(rewards_path, flora_min=flora_min)
    groot_eval = parse_eval_log(eval_log_path)
    transfer_bench = parse_transfer_bench(transfer_bench_path)
    inspector = parse_eval_inspector(eval_inspector_path)
    cosmos_gate = parse_eval_cosmos_gate(eval_cosmos_gate_path)
    orchestrator = parse_orchestrator_logs(orchestrator_log_paths)

    # Reconcile GR00T eval MAE/MSE across eval.log and pipeline_status.json (eval.log takes precedence).
    resolved_mae = groot_eval.get("avg_mae") if groot_eval.get("status") == "ok" else None
    resolved_mse = groot_eval.get("avg_mse") if groot_eval.get("status") == "ok" else None
    if resolved_mae is None and pipeline.get("status") == "ok":
        resolved_mae = pipeline.get("eval_mae")
    if resolved_mse is None and pipeline.get("status") == "ok":
        resolved_mse = pipeline.get("eval_mse")

    resolved_ckpt = None
    if pipeline.get("status") == "ok":
        resolved_ckpt = pipeline.get("served_name") or pipeline.get("checkpoint_name")
    if resolved_ckpt is None and groot_eval.get("status") == "ok":
        resolved_ckpt = groot_eval.get("checkpoint_hint")

    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": label or None,
        "work_dir": str(work_dir) if work_dir is not None else None,
        "resolved": {
            "checkpoint": resolved_ckpt,
            "eval_mae": resolved_mae,
            "eval_mse": resolved_mse,
        },
        "pipeline_status": pipeline,
        "flora_rewards": flora,
        "groot_eval": groot_eval,
        "transfer_bench": transfer_bench,
        "eval_inspector": inspector,
        "eval_cosmos_gate": cosmos_gate,
        "orchestrator": orchestrator,
    }


def _status_cell(section: Mapping[str, Any], flag: str) -> str:
    st = section.get("status")
    if st == "not_provided":
        return f"[TBD — pass `{flag}`]"
    if st == "missing":
        return f"[missing: `{_esc_md(section.get('path', ''))}`]"
    return f"[error: {_esc_md(section.get('error', 'parse failed'))}]"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a judge-ready Markdown metrics summary + PLAN.md §7.5 self-assessment table."""
    pipe = report["pipeline_status"]
    flora = report["flora_rewards"]
    geval = report["groot_eval"]
    tbench = report["transfer_bench"]
    insp = report["eval_inspector"]
    cgate = report["eval_cosmos_gate"]
    orch = report["orchestrator"]
    resolved = report["resolved"]

    title = "# Metrics Summary" + (f" — {report['label']}" if report.get("label") else "")
    lines: list[str] = [
        title,
        "",
        f"_Generated UTC: `{report['generated_utc']}` via `scripts/collect_metrics.py`_",
        "",
        "## Pipeline & Evaluation Metrics",
        "",
        "| Component | Metric | Value | Source |",
        "|---|---|---|---|",
    ]

    # 1. Pipeline status
    if pipe["status"] == "ok":
        ds_count = len(pipe.get("datasets") or [])
        ep_val = pipe["episodes"] if pipe["episodes"] is not None else "N/A"
        ckpt = pipe.get("served_name") or pipe.get("checkpoint_name") or "none"
        state_str = f"`{pipe.get('pipeline_state') or 'unknown'}` (step {pipe.get('step')}: {pipe.get('step_name') or '?'})"
        lines.append(
            f"| Pipeline (`pipeline.sh`) | State / Episodes / Checkpoint | "
            f"{state_str}; {ep_val} raw episodes; {ds_count} dataset(s); ckpt `{_esc_md(ckpt)}` | "
            f"`{Path(pipe['path']).name}` |"
        )
    else:
        lines.append(f"| Pipeline (`pipeline.sh`) | State / Episodes / Checkpoint | {_status_cell(pipe, '--pipeline-status')} | — |")

    # 2. Flora Rewarder
    if flora["status"] == "ok":
        score_range = (
            f"{_fmt_float(flora['min_score'], 2)}–{_fmt_float(flora['max_score'], 2)} "
            f"(median {_fmt_float(flora['median_score'], 2)}, mean {_fmt_float(flora['mean_score'], 2)})"
            if flora["valid_scores"]
            else "no numeric scores"
        )
        agree_str = ""
        if pipe["status"] == "ok" and isinstance(pipe.get("flora"), dict) and pipe["flora"].get("agreement") is not None:
            agree_str = f"; agreement {_fmt_pct(pipe['flora']['agreement'])} ({pipe['flora'].get('compared') or 0} compared)"
        lines.append(
            f"| Flora Rewarder | Scored / Passed (≥ {flora['flora_min']:g}) / Scores | "
            f"{flora['scored_episodes']} scored, {flora['passed_count']} passed, {flora['dropped_count']} dropped; "
            f"range {score_range}{agree_str} | `{Path(flora['path']).name}` |"
        )
    elif pipe["status"] == "ok" and isinstance(pipe.get("flora"), dict):
        pf = pipe["flora"]
        lines.append(
            f"| Flora Rewarder | Scored / Dropped / Agreement | "
            f"{pf.get('scored')} scored, {pf.get('dropped')} dropped, "
            f"agreement {_fmt_pct(pf.get('agreement'))} ({pf.get('compared') or 0} compared) | "
            f"`{Path(pipe['path']).name}` |"
        )
    else:
        lines.append(f"| Flora Rewarder | Scored / Passed / Scores | {_status_cell(flora, '--rewards')} | — |")

    # 3. GR00T open-loop eval
    if resolved["eval_mae"] is not None or resolved["eval_mse"] is not None:
        src_name = Path(geval["path"]).name if geval["status"] == "ok" else Path(pipe["path"]).name
        trajs_part = f" ({geval['trajectories_count']} trajs)" if geval["status"] == "ok" and geval["trajectories_count"] else ""
        ckpt_part = f" on `{_esc_md(resolved['checkpoint'])}`" if resolved.get("checkpoint") else ""
        lines.append(
            f"| GR00T N1.7 Open-Loop Eval | Held-out MAE / MSE | "
            f"MAE `{_fmt_float(resolved['eval_mae'], 4)}`, MSE `{_fmt_float(resolved['eval_mse'], 6)}`{trajs_part}{ckpt_part} | "
            f"`{src_name}` |"
        )
    else:
        lines.append(f"| GR00T N1.7 Open-Loop Eval | Held-out MAE / MSE | {_status_cell(geval, '--eval-log')} | — |")

    # 4. Cosmos Transfer 2.5
    if tbench["status"] == "ok":
        guard_str = "on" if tbench.get("guardrails") else "off"
        peak_str = f", peak {tbench['gpu_mem_peak_mib']} MiB" if tbench.get("gpu_mem_peak_mib") else ""
        lines.append(
            f"| Cosmos Transfer 2.5 | Speed / Clips / Guardrails | "
            f"`{_fmt_float(tbench['s_per_chunk'], 1)} s/chunk` (startup `{_fmt_float(tbench['startup_s'], 0)} s`), "
            f"{tbench['clips_ok']}/{tbench['clips_requested']} clips ok, `{tbench.get('model')}` "
            f"(guardrails {guard_str}{peak_str}) | `{Path(tbench['path']).name}` |"
        )
    elif pipe["status"] == "ok" and isinstance(pipe.get("transfer"), dict):
        pt = pipe["transfer"]
        lines.append(
            f"| Cosmos Transfer 2.5 | Synthetic Episodes / Frames | "
            f"state `{pt.get('state')}`, {pt.get('episodes') or 0} episodes ({pt.get('frames') or 0} frames), "
            f"{pt.get('clips_ok') or 0} new clips ok | `{Path(pipe['path']).name}` |"
        )
    else:
        lines.append(f"| Cosmos Transfer 2.5 | Speed / Synthetic Episodes | {_status_cell(tbench, '--transfer-bench')} | — |")

    # 5. Local Defect Inspector
    if insp["status"] == "ok":
        lines.append(
            f"| Defect Inspector (Local) | Colour Acc / Defect Recall / Leaks / FR | "
            f"HSV {_fmt_pct(insp['hsv_color_accuracy'])}, recall {_fmt_pct(insp['defect_recall'])} "
            f"(leaked={insp['defects_leaked_to_kit']}), good keep {_fmt_pct(insp['good_keep_rate'])} "
            f"(FR={insp['false_rejects']}, z≤{_fmt_float(insp['z_threshold'], 3)}, n={insp['n_samples']}) | "
            f"`{Path(insp['path']).name}` |"
        )
    else:
        lines.append(f"| Defect Inspector (Local) | Colour Acc / Defect Recall / Leaks / FR | {_status_cell(insp, '--eval-inspector')} | — |")

    # 6. Cosmos Reason 2 Gate
    if cgate["status"] == "ok":
        bc = cgate.get("by_color") or {}
        fr_detail = ", ".join(
            f"{c} {bc[c]['good_false_rejects']}" for c in ("beige", "black", "blue") if c in bc
        )
        unseen_str = (
            f", unseen {_fmt_pct(cgate['unseen_defect_recall'])}"
            if cgate.get("unseen_bad_samples")
            else ""
        )
        lines.append(
            f"| Cosmos Reason 2 Gate (§5.3) | Status / FR / Recall / Latency | "
            f"**{cgate.get('gate_status')}** (`cosmos_has_vote={str(cgate.get('cosmos_has_vote')).lower()}`); "
            f"FR {cgate['good_false_rejects']}/{cgate['good_samples']}"
            + (f" ({fr_detail})" if fr_detail else "")
            + f"; recall {_fmt_pct(cgate['defect_recall'])}{unseen_str}; "
            f"latency p50 {_fmt_float(cgate['latency_p50_s'], 2)}s / max {_fmt_float(cgate['latency_max_s'], 2)}s | "
            f"`{Path(cgate['path']).name}` |"
        )
    else:
        lines.append(f"| Cosmos Reason 2 Gate (§5.3) | Status / FR / Recall / Latency | {_status_cell(cgate, '--eval-cosmos-gate')} | — |")

    # 7. Orchestrator / Live Kit Runs
    if orch["status"] == "ok":
        parts = []
        if orch["runs_parsed"] > 0:
            parts.append(f"kits {orch['successful_tries']}/{orch['tries']} ({_fmt_pct(orch['kit_success_rate'])})")
            parts.append(
                f"placed={orch['blocks_placed']}, rejected={orch['blocks_rejected']}, "
                f"skipped={orch['blocks_skipped']}, flipped={orch['blocks_flipped']}"
            )
            if orch["grasp_attempts"] > 0:
                parts.append(
                    f"grasp {orch['grasp_successes']}/{orch['grasp_attempts']} ({_fmt_pct(orch['grasp_success_rate'])})"
                )
            parts.append(f"recoveries={orch['recoveries']}, estops={orch['estops']}")
        if orch["skill_episodes"] > 0:
            parts.append(
                f"skill logs: {orch['skill_episodes']} eps (S1={orch['stage1_skills']}, S2={orch['stage2_skills']})"
            )
        if orch["cycle_time_median_s"] is not None:
            parts.append(f"median cycle {orch['cycle_time_median_s']:.1f}s")
        lines.append(
            f"| Orchestrator / Live Runs | Kits / Grasp / Cycle / Recoveries | "
            f"{'; '.join(parts) or 'no events'} | {orch['files_ok']} log file(s) |"
        )
    else:
        lines.append(f"| Orchestrator / Live Runs | Kits / Grasp / Cycle / Recoveries | {_status_cell(orch, '--orchestrator-log')} | — |")

    # PLAN.md §7.5 Self-Assessment table (drop-in for PIPELINE.md)
    lines.extend(
        [
            "",
            "## Self-Assessment Rows (`PLAN.md §7.5`)",
            "",
            "| Tool | What we ran | Numbers | In the served checkpoint? | Evidence |",
            "|---|---|---|---|---|",
        ]
    )

    datasets = pipe.get("datasets") or [] if pipe["status"] == "ok" else []
    has_transfer_in_ds = any("transfer" in d.lower() for d in datasets)
    has_sim_in_ds = any("sim" in d.lower() for d in datasets)

    # Row: Data engine / conversion
    if pipe["status"] == "ok" and pipe.get("episodes") is not None:
        lines.append(
            f"| Data Engine & Converter | `mcap_to_lerobot.py --flip cam1` on UR12e_2 MCAP episodes | "
            f"{pipe['episodes']} episodes synced"
            + (f"; {orch['skill_episodes']} skill logs" if orch["status"] == "ok" and orch["skill_episodes"] else "")
            + " | yes | `scripts/mcap_to_lerobot.py`, `pipeline_status.json` |"
        )
    else:
        lines.append(
            "| Data Engine & Converter | `mcap_to_lerobot.py --flip cam1` on UR12e_2 MCAP episodes | "
            "[TBD — pass `--pipeline-status`] | [TBD] | `scripts/mcap_to_lerobot.py` |"
        )

    # Row: Flora
    if flora["status"] == "ok":
        lines.append(
            f"| NVIDIA Flora (Rewarder) | `flora_steps.py` + `nvidia/Flora-Rewarder` (min={flora['flora_min']:g}) | "
            f"{flora['scored_episodes']} scored, {flora['passed_count']} kept, {flora['dropped_count']} dropped; "
            f"median {_fmt_float(flora['median_score'], 2)} | "
            f"{'yes (filtered training set)' if pipe['status'] == 'ok' else '[TBD]'} | "
            f"`scripts/flora_steps.py`, `{Path(flora['path']).name}` |"
        )
    else:
        lines.append(
            "| NVIDIA Flora (Rewarder) | `flora_steps.py` + `nvidia/Flora-Rewarder` | "
            "[TBD — pass `--rewards`] | [TBD] | `scripts/flora_steps.py` |"
        )

    # Row: Cosmos Transfer 2.5
    if tbench["status"] == "ok":
        served_t = "yes" if has_transfer_in_ds else "no (explored)"
        lines.append(
            f"| NVIDIA Cosmos Transfer 2.5 | `transfer_hook.py` (`{tbench.get('model')}`, guardrails "
            f"{'on' if tbench.get('guardrails') else 'off'}) | "
            f"{tbench['clips_ok']}/{tbench['clips_requested']} clips, {_fmt_float(tbench['s_per_chunk'], 1)} s/chunk | "
            f"{served_t} | `scripts/transfer_hook.py`, `{Path(tbench['path']).name}` |"
        )
    elif pipe["status"] == "ok" and isinstance(pipe.get("transfer"), dict):
        pt = pipe["transfer"]
        served_t = "yes" if has_transfer_in_ds else "no (explored)"
        lines.append(
            f"| NVIDIA Cosmos Transfer 2.5 | `transfer_hook.sh` inside `pipeline.sh` step 4 | "
            f"{pt.get('episodes') or 0} synthetic episodes ({pt.get('frames') or 0} frames) | "
            f"{served_t} | `scripts/transfer_hook.py`, `pipeline_status.json` |"
        )
    else:
        lines.append(
            "| NVIDIA Cosmos Transfer 2.5 | `transfer_bench.sh` / `transfer_hook.sh` (`edge/distilled`) | "
            "[TBD — pass `--transfer-bench`] | [TBD] | `scripts/transfer_hook.py` |"
        )

    # Row: Isaac Sim
    sim_served = ("yes" if has_sim_in_ds else "no (explored)") if pipe["status"] == "ok" else "[TBD]"
    lines.append(
        f"| NVIDIA Isaac Sim Twin (`sim/`) | Stage-1 UR12e_2 CAD digital twin | "
        f"{'co-trained via SIM_DATASET' if has_sim_in_ds else '[TBD — optional WS F]'} | "
        f"{sim_served} | `sim/README.md`, `sim/isaac/` |"
    )

    # Row: GR00T N1.7
    if resolved["eval_mae"] is not None or resolved["checkpoint"] is not None:
        lines.append(
            f"| NVIDIA GR00T N1.7 3B | `pipeline.sh` step 6–7 (`config/groot/ur12e_config.py`) | "
            f"ckpt `{_esc_md(resolved['checkpoint'] or 'unknown')}`, held-out MAE `{_fmt_float(resolved['eval_mae'], 4)}`, "
            f"MSE `{_fmt_float(resolved['eval_mse'], 6)}` | "
            f"{'yes (Stage 1)' if pipe.get('served') else '[TBD]'} | `scripts/pipeline.sh`, `scripts/groot_server.py` |"
        )
    else:
        lines.append(
            "| NVIDIA GR00T N1.7 3B | `pipeline.sh` step 6–7 (`config/groot/ur12e_config.py`) | "
            "[TBD — pass `--eval-log` / `--pipeline-status`] | [TBD] | `scripts/pipeline.sh` |"
        )

    # Row: Cosmos Reason 2
    if cgate["status"] == "ok":
        if cgate.get("pipeline_md_row"):
            lines.append(cgate["pipeline_md_row"])
        else:
            served_c = "yes (vote enabled)" if cgate.get("cosmos_has_vote") else "indirect (explainer only)"
            lines.append(
                f"| NVIDIA Cosmos Reason 2 | `eval_cosmos_gate.py --mode {cgate.get('mode') or 'ref-compare'}` | "
                f"FR {cgate['good_false_rejects']}/{cgate['good_samples']}; recall {_fmt_pct(cgate['defect_recall'])}; "
                f"p50 {_fmt_float(cgate['latency_p50_s'], 2)}s / max {_fmt_float(cgate['latency_max_s'], 2)}s; "
                f"`cosmos_has_vote={str(cgate.get('cosmos_has_vote')).lower()}` | {served_c} | "
                f"`scripts/eval_cosmos_gate.py`, `{Path(cgate['path']).name}` |"
            )
    else:
        lines.append(
            "| NVIDIA Cosmos Reason 2 | `eval_cosmos_gate.py --mode ref-compare` (`Cosmos-Reason2-8B`) | "
            "[TBD — pass `--eval-cosmos-gate`] | indirect (explainer only by default) | `scripts/eval_cosmos_gate.py` |"
        )

    lines.append("")
    return redact_secrets("\n".join(lines))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="collect_metrics.py",
        description="Collect pipeline, Flora, GR00T, Transfer, Inspector, Cosmos Gate, and live-run metrics.",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional scripts/pipeline.sh work directory (auto-detects pipeline_status.json, flora/rewards.jsonl, eval.log).",
    )
    ap.add_argument("--pipeline-status", type=Path, default=None, help="Path to pipeline_status.json.")
    ap.add_argument("--rewards", type=Path, default=None, help="Path to Flora rewards.jsonl.")
    ap.add_argument("--flora-min", type=float, default=3.0, help="Flora Rewarder pass threshold (default: 3.0).")
    ap.add_argument("--eval-log", type=Path, default=None, help="Path to GR00T open-loop eval.log.")
    ap.add_argument("--transfer-bench", type=Path, default=None, help="Path to Cosmos Transfer bench.json.")
    ap.add_argument("--eval-inspector", type=Path, default=None, help="Path to eval_inspector JSON summary.")
    ap.add_argument("--eval-cosmos-gate", type=Path, default=None, help="Path to eval_cosmos_gate.py --output-json report.")
    ap.add_argument(
        "--orchestrator-log",
        type=Path,
        action="append",
        default=[],
        help="Path to an orchestrator snapshot JSON, BlockEvent JSONL, *.skills.jsonl, or directory (repeatable).",
    )
    ap.add_argument("--label", default="", help="Optional run label for the Markdown heading and JSON report.")
    ap.add_argument(
        "--format",
        choices=("both", "markdown", "json"),
        default="both",
        help="Stdout output format (default: both).",
    )
    ap.add_argument("--output-md", type=Path, default=None, help="Write clean Markdown report to this file.")
    ap.add_argument("--output-json", type=Path, default=None, help="Write structured JSON summary to this file.")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero (1) if any explicitly provided input path is missing or fails to parse.",
    )
    return ap


def _has_input_errors(report: Mapping[str, Any]) -> bool:
    for key in (
        "pipeline_status",
        "flora_rewards",
        "groot_eval",
        "transfer_bench",
        "eval_inspector",
        "eval_cosmos_gate",
        "orchestrator",
    ):
        sec = report.get(key)
        if not isinstance(sec, Mapping):
            continue
        if sec.get("status") in ("missing", "error"):
            return True
        if key == "orchestrator" and (sec.get("files_missing") or sec.get("files_error")):
            return True
    return False


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    report = collect_all(
        work_dir=args.work_dir,
        pipeline_status_path=args.pipeline_status,
        rewards_path=args.rewards,
        flora_min=args.flora_min,
        eval_log_path=args.eval_log,
        transfer_bench_path=args.transfer_bench,
        eval_inspector_path=args.eval_inspector,
        eval_cosmos_gate_path=args.eval_cosmos_gate,
        orchestrator_log_paths=args.orchestrator_log,
        label=args.label,
    )

    md_text = render_markdown(report)
    json_text = redact_secrets(json.dumps(report, indent=2) + "\n")

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md_text, encoding="utf-8")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json_text, encoding="utf-8")

    if args.format == "markdown":
        sys.stdout.write(md_text)
    elif args.format == "json":
        sys.stdout.write(json_text)
    else:
        sys.stdout.write(md_text)
        sys.stdout.write("\n## JSON Summary\n\n```json\n")
        sys.stdout.write(json_text)
        sys.stdout.write("```\n")

    if args.strict and _has_input_errors(report):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
