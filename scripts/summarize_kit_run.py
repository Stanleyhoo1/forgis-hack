#!/usr/bin/env python3
"""Summarize one or more pickrim_bench.py kit-mode run logs into terminal, JSON, and Markdown reports.

Stdlib-only; parses live or archived logs emitted by scripts/pickrim_bench.py (cycles, survey counts,
INSPECTION/CAM1 verdicts, KIT/REJECT/FLIP/NUDGE/ISOLATE/DONE outcomes, per-cycle & per-phase durations,
--fast check tip clearance vs 0.155 m rule, gripper readings, and safety/STOP/RunAborted/StuckBlock events).

Usage:
    python scripts/summarize_kit_run.py kit_run.log [--json out.json] [--md out.md] [--budget-min 10.0]
    cat kit_run.log | python scripts/summarize_kit_run.py - --budget-min 10.0
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

# ---- Log line patterns matching scripts/pickrim_bench.py ----

_RE_CYCLE_HDR = re.compile(
    r"^=+\s+(?:kit cycle|pick \+ rim flip|rim flip|pick \+ flip|flip)\s+(\d+)(?:\s+\(([^)]+)\))?\s+=+$"
)
_RE_CYCLE_TIME = re.compile(
    r"^\s*cycle\s+(\d+)\s+took\s+([0-9]+(?:\.[0-9]+)?)\s+s:\s*(.+)$"
)
_RE_PHASE_KV = re.compile(r"\b(photo|survey|nudge|inspect|grip|place)\s+([0-9]+(?:\.[0-9]+)?)")

_RE_SURVEY_PICKABLE = re.compile(r"^\s*(blue|black|beige)\s+\([^)]+\)\s+[^:]+:\s+PICKABLE\b")
_RE_SURVEY_BLOCKED = re.compile(
    r"^\s*(blue|black|beige)\s+\([^)]+\)(?:\s+[^:]+)?:\s+"
    r"(not pickable|not one block's size|skipped -|ungrippable|failed to grip)"
)

_RE_TARGET = re.compile(r"^\s*target:\s+(\w+)\s+block\s+at\s+\(([0-9.-]+),\s*([0-9.-]+)\)")
_RE_INSPECTION = re.compile(
    r"^\s*INSPECTION:\s+(.*?)\s*\|\s*intact\s+(True|False)\s+\(conf\s+([^)]+)\)(.*?)\s*->\s*(\w+)\s*$"
)
_RE_EXPL_HEAD = re.compile(
    r"^(blue|black|beige)\s+\(([0-9.]+)\),\s+(open|closed)\s+side up\s+\(([0-9.]+)\)"
)
_RE_SCORE_RATIO = re.compile(r"\b(outline|appearance|features)\s+([0-9]+(?:\.[0-9]+)?)")

_RE_CAM1 = re.compile(
    r"^\s*CAM1:\s+(\S+)\s+\(score\s+([^,]+),\s*tau\s+([^)]+)\)\s*(.*)$"
)
_RE_CAM1_REFUSED = re.compile(r"^\s*cam1 check refused\s+\((.+)\):\s+rim flip instead")

_RE_BOX_DONE = re.compile(
    r"^\s*(KIT|REJECT)\s+done\s+\((\w+)\);\s*kit drops\s+(\d+),\s*reject drops\s+(\d+)"
)
_RE_FLIP_EXEC = re.compile(
    r"^\s*(?:closed side up and nothing else can go into a box:\s*rim flip|R4\)\s*OPEN over the rim)"
)
_RE_NUDGE_EVENT = re.compile(
    r"^\s*(?:nothing pickable:\s*nudge\s+\d+/\d+|nudging it clear of its neighbour)"
)
_RE_ISOLATE = re.compile(r"^\s*ISOLATE:\s+setting it down on its own")

_RE_SO_FAR = re.compile(
    r"^\s*so far:\s*kit\s+(\d+),\s*reject\s+(\d+),\s*flips\s+(\d+),\s*set apart\s+(\d+),\s*nudges\s+(\d+)"
    r"(?:\s*\|\s*det calls\s+(\d+),\s*dets\s+(\d+),\s*phantoms\s+(\d+),\s*vetoes\s+(\d+))?"
)

_RE_DONE_EMPTY = re.compile(r"^\s*DONE:\s+the bin is empty")
_RE_DONE_CAM1 = re.compile(r"^\s*DONE:\s+(\d+)\s+block\(s\)\s+left within\s+([0-9.]+)\s+cm.*cam1")
_RE_STOPPING = re.compile(r"^\s*stopping:\s+(.+)$")
_RE_NORMAL_STOPPING = re.compile(
    r"^(?:\d+\s+cycles\s+in\s+a\s+row\s+failed\b|\d+\s+cycles\s*$)",
    re.IGNORECASE,
)

_RE_FAST_HDR = re.compile(r"^\s*--fast check:\s+(\d+)\s+moves logged\s+->\s+(.+)$")
_RE_FAST_LEGS = re.compile(
    r"^\s*fast move_l legs\s+(\d+):\s+lowest tips \(held block incl\.\)\s+([+-]?[0-9.]+|nan|inf|-inf)\s+m over\s+"
    r"the reference rim\s+([0-9.]+)\s+\(rule >=\s+([0-9.]+)\);\s+below the rule:\s+(\d+)"
    r"(?:\s+->\s+(PASS|FAIL))?"
    r"(?:\s+->\s+(\[.*\]))?"
)
_RE_FAST_DESCENT = re.compile(
    r"^\s*fast grasp descents:\s+(\d+)\s+\(([^)]+)\);\s+move_j at\s+([0-9.]+)\s+rad/s"
)

_RE_GRIP_CLOSED = re.compile(
    r"^\s*closed:\s*~([0-9.]+)\s+mm between the tips.*->\s*(stopped ON something|closed all the way: MISSED)"
)
_RE_GRIP_CHECK = re.compile(
    r"^\s*GRIPPER CHECK\s+(\S+):\s*~([0-9.]+)\s+mm between the tips\s+->\s*(HELD|EMPTY)"
)
_RE_GRIP_READ = re.compile(r"^\s*gripper reading\s+([0-9.]+)\s+mm\s+\((holding|EMPTY)\)")
_RE_JAWS_STUCK = re.compile(r"^\s*JAWS CHECK\s+(\S+):\s*->\s*BLOCK STUCK ON THE\s+(.+?)\s+FINGER")

_RE_HALT = re.compile(r"^\s*!!\s+HALT:\s+(.+?)(?::\s+no further motion this run.*)?$")
_RE_RUN_ABORTED = re.compile(r"^\s*RUN ABORTED:\s+(.+?)(?:\s+\|\s+stop\(\):.*)?$")
_RE_STOPPED = re.compile(r"^\s*STOPPED:\s+(.+?)(?:\s+\|\s+stop\(\):.*)?$")
_RE_CTRL_C = re.compile(r"^\s*Ctrl-C:\s+STOP:\s*(.*)$")
_RE_ABORTED = re.compile(r"^\s*aborted(?:\s+\(([^)]+)\))?:\s+the arm stays where it is")
_RE_STUCK_MSG = re.compile(r"jaws not clear after the release|STILL STUCK|StuckBlock", re.IGNORECASE)
_RE_LOST_BLOCK = re.compile(r"no longer in the gripper before its release", re.IGNORECASE)
_RE_RECONNECT = re.compile(r"^\s*!!\s+connection problem\s+\((.+)\);")
_RE_RECONNECTED = re.compile(r"^\s*!!\s+cell answering again after\s+(\d+)\s+s")


def _safe_float(val: str) -> float | None:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _percentile(sorted_vals: list[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[int(k)]
    frac = k - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _empty_colour_entry() -> dict[str, int]:
    return {
        "kit": 0,
        "reject": 0,
        "inspected_pass": 0,
        "inspected_defect": 0,
        "inspected_closed": 0,
        "inspected_unknown": 0,
        "cam1_pass": 0,
        "cam1_defect": 0,
    }


def _parse_single_log(text: str, source: str) -> dict[str, Any]:
    cycles: list[dict[str, Any]] = []
    cur_cycle: dict[str, Any] | None = None
    cur_target_colour: str | None = None
    cycle_had_flip = False
    cycle_had_stuck = False

    counts = {
        "kit": 0,
        "reject": 0,
        "flip": 0,
        "nudge": 0,
        "isolate": 0,
        "cam1": 0,
        "cam1_fallback": 0,
        "abort": 0,
    }
    survey = {"pickable_sightings": 0, "blocked_sightings": 0}
    per_colour: dict[str, dict[str, int]] = {}
    inspections: list[dict[str, Any]] = []
    fast_checks: list[dict[str, Any]] = []
    cur_fast: dict[str, Any] | None = None
    gripper_widths_mm: list[float] = []
    gripper_misses = 0
    stuck_events = 0
    reconnects = 0
    safety_events: list[dict[str, Any]] = []
    outcomes: list[str] = []
    last_so_far: dict[str, int] | None = None
    last_det_stats: dict[str, int] | None = None

    def _col_bucket(col: str) -> dict[str, int]:
        key = col.lower()
        if key not in per_colour:
            per_colour[key] = _empty_colour_entry()
        return per_colour[key]

    def _ensure_cycle(num: int | None = None, req_colour: str | None = None) -> dict[str, Any]:
        nonlocal cur_cycle, cycle_had_flip, cycle_had_stuck
        if cur_cycle is None or (num is not None and cur_cycle.get("cycle") != num):
            cur_cycle = {
                "cycle": num if num is not None else len(cycles) + 1,
                "requested_colour": req_colour,
                "duration_s": None,
                "phases_s": {},
                "outcome": None,
                "source": source,
            }
            cycles.append(cur_cycle)
            cycle_had_flip = False
            cycle_had_stuck = False
        return cur_cycle

    def _note_stuck() -> None:
        nonlocal stuck_events, cycle_had_stuck
        if not cycle_had_stuck:
            stuck_events += 1
            cycle_had_stuck = True

    def _add_safety(kind: str, message: str, line_no: int) -> None:
        safety_events.append({
            "kind": kind,
            "message": message.strip(),
            "cycle": cur_cycle["cycle"] if cur_cycle else None,
            "line": line_no,
            "source": source,
        })

    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue

        # 1. Cycle header
        m = _RE_CYCLE_HDR.match(line.strip())
        if m:
            _ensure_cycle(int(m.group(1)), m.group(2))
            cur_target_colour = None
            continue

        # 2. Survey sightings
        if _RE_SURVEY_PICKABLE.match(line):
            survey["pickable_sightings"] += 1
            continue
        if _RE_SURVEY_BLOCKED.match(line):
            survey["blocked_sightings"] += 1
            continue

        # 3. Target colour
        m = _RE_TARGET.match(line)
        if m:
            cur_target_colour = m.group(1).lower()
            continue

        # 4. Inspection verdict
        m = _RE_INSPECTION.match(line)
        if m:
            expl, intact_s, conf_s, extra, route = m.groups()
            intact = intact_s == "True"
            conf = _safe_float(conf_s.strip())
            em = _RE_EXPL_HEAD.match(expl.strip())
            colour = em.group(1).lower() if em else (cur_target_colour or "unknown")
            face = em.group(3).lower() if em else None
            scores = {k: float(v) for k, v in _RE_SCORE_RATIO.findall(expl)}
            worst_score = max(scores.values()) if scores else None
            inspections.append({
                "cycle": cur_cycle["cycle"] if cur_cycle else None,
                "colour": colour,
                "face": face,
                "intact": intact,
                "confidence": conf,
                "worst_ratio_tau": worst_score,
                "route": route,
                "reason": extra.strip(),
            })
            if colour != "unknown":
                b = _col_bucket(colour)
                if route == "KIT":
                    b["inspected_pass"] += 1
                elif route == "REJECT":
                    b["inspected_defect"] += 1
                elif route == "FLIP":
                    b["inspected_closed"] += 1
                else:
                    b["inspected_unknown"] += 1
            continue

        # 5. CAM1 inspection verdict
        m = _RE_CAM1.match(line)
        if m:
            verdict, score_s, tau_s, reason = m.groups()
            v_low = verdict.lower()
            if v_low in ("pass", "defect"):
                counts["cam1"] += 1
                if cur_target_colour:
                    b = _col_bucket(cur_target_colour)
                    b["cam1_pass" if v_low == "pass" else "cam1_defect"] += 1
            else:
                counts["cam1_fallback"] += 1
            inspections.append({
                "cycle": cur_cycle["cycle"] if cur_cycle else None,
                "colour": cur_target_colour or "unknown",
                "face": "cam1_underside",
                "intact": v_low == "pass",
                "confidence": None,
                "score": _safe_float(score_s.strip()),
                "tau": _safe_float(tau_s.strip()),
                "route": {"pass": "KIT", "defect": "REJECT"}.get(v_low, "FALLBACK"),
                "reason": reason.strip(),
            })
            continue
        m = _RE_CAM1_REFUSED.match(line)
        if m:
            counts["cam1_fallback"] += 1
            continue

        # 6. Action / box outcomes
        m = _RE_BOX_DONE.match(line)
        if m:
            route, colour = m.group(1), m.group(2).lower()
            key = "kit" if route == "KIT" else "reject"
            counts[key] += 1
            _col_bucket(colour)[key] += 1
            if cur_cycle is not None:
                cur_cycle["outcome"] = route
            continue

        if _RE_FLIP_EXEC.match(line):
            if not cycle_had_flip:
                counts["flip"] += 1
                cycle_had_flip = True
                if cur_cycle is not None and cur_cycle["outcome"] is None:
                    cur_cycle["outcome"] = "FLIP"
            continue

        if _RE_NUDGE_EVENT.match(line):
            counts["nudge"] += 1
            if cur_cycle is not None and cur_cycle["outcome"] is None:
                cur_cycle["outcome"] = "NUDGE"
            continue

        if _RE_ISOLATE.match(line):
            counts["isolate"] += 1
            if cur_cycle is not None and cur_cycle["outcome"] is None:
                cur_cycle["outcome"] = "ISOLATE"
            continue

        # 7. Cycle timing line
        m = _RE_CYCLE_TIME.match(line)
        if m:
            cnum = int(m.group(1))
            dur = float(m.group(2))
            phases = {k: float(v) for k, v in _RE_PHASE_KV.findall(m.group(3))}
            c = _ensure_cycle(cnum)
            c["duration_s"] = dur
            c["phases_s"] = phases
            continue

        # 8. Cumulative so-far STATS line
        m = _RE_SO_FAR.match(line)
        if m:
            last_so_far = {
                "kit": int(m.group(1)),
                "reject": int(m.group(2)),
                "flip": int(m.group(3)),
                "isolate": int(m.group(4)),
                "nudge": int(m.group(5)),
            }
            if m.group(6) is not None:
                last_det_stats = {
                    "calls": int(m.group(6)),
                    "detections": int(m.group(7)),
                    "phantoms": int(m.group(8)),
                    "vetoes": int(m.group(9)),
                }
            continue

        # 9. DONE / stopping terminal status
        if _RE_DONE_EMPTY.match(line):
            outcomes.append("DONE_EMPTY")
            continue
        m = _RE_DONE_CAM1.match(line)
        if m:
            outcomes.append(f"DONE_CAM1_KEEPOUT({m.group(1)} left)")
            continue
        m = _RE_STOPPING.match(line)
        if m:
            reason = m.group(1).strip()
            outcomes.append(f"STOPPING({reason})")
            if not _RE_NORMAL_STOPPING.match(reason):
                counts["abort"] += 1
                _add_safety("stopping", reason, line_no)
            continue

        # 10. --fast check report lines
        m = _RE_FAST_HDR.match(line)
        if m:
            cur_fast = {
                "moves_logged": int(m.group(1)),
                "log_file": m.group(2).strip(),
                "fast_move_l_legs": 0,
                "lowest_tips_over_ref_m": None,
                "ref_rim_m": 0.125,
                "rule_margin_m": 0.030,
                "rule_abs_z_m": 0.155,
                "lowest_tips_abs_z_m": None,
                "below_rule_count": 0,
                "violations": [],
                "fast_grasp_descents": 0,
                "fast_descent_enabled": False,
                "fast_descent_pre_tips_m": None,
                "move_j_rad_s": None,
                "logged_status": None,
                "fast_check_status": None,
                "passed": None,
                "source": source,
            }
            fast_checks.append(cur_fast)
            continue
        m = _RE_FAST_LEGS.match(line)
        if m:
            if cur_fast is None:
                cur_fast = {
                    "moves_logged": None,
                    "log_file": None,
                    "fast_move_l_legs": 0,
                    "lowest_tips_over_ref_m": None,
                    "ref_rim_m": 0.125,
                    "rule_margin_m": 0.030,
                    "rule_abs_z_m": 0.155,
                    "lowest_tips_abs_z_m": None,
                    "below_rule_count": 0,
                    "violations": [],
                    "fast_grasp_descents": 0,
                    "fast_descent_enabled": False,
                    "fast_descent_pre_tips_m": None,
                    "move_j_rad_s": None,
                    "logged_status": None,
                    "fast_check_status": None,
                    "passed": None,
                    "source": source,
                }
                fast_checks.append(cur_fast)
            legs = int(m.group(1))
            margin = _safe_float(m.group(2))
            ref_rim = float(m.group(3))
            rule_margin = float(m.group(4))
            below = int(m.group(5))
            logged_status = m.group(6)
            viol_raw = m.group(7)
            viols: list[str] = []
            if viol_raw:
                try:
                    parsed_v = ast.literal_eval(viol_raw)
                    if isinstance(parsed_v, list):
                        viols = [str(x) for x in parsed_v]
                except (SyntaxError, ValueError):
                    viols = [viol_raw]
            rule_abs = round(ref_rim + rule_margin, 4)
            low_abs = round(ref_rim + margin, 4) if margin is not None else None
            passed = below == 0 and (low_abs is None or low_abs >= rule_abs - 1e-4) and logged_status != "FAIL"
            status_str = "PASS" if passed else "FAIL"
            cur_fast.update(
                fast_move_l_legs=legs,
                lowest_tips_over_ref_m=round(margin, 4) if margin is not None else None,
                ref_rim_m=round(ref_rim, 4),
                rule_margin_m=round(rule_margin, 4),
                rule_abs_z_m=rule_abs,
                lowest_tips_abs_z_m=low_abs,
                below_rule_count=below,
                violations=viols,
                logged_status=logged_status,
                fast_check_status=status_str,
                passed=passed,
            )
            continue
        m = _RE_FAST_DESCENT.match(line)
        if m and cur_fast is not None:
            desc_count = int(m.group(1))
            desc_mode = m.group(2).strip()
            if re.search(r"\boff\b", desc_mode, re.IGNORECASE):
                desc_on = False
                desc_pre_m = None
            else:
                num_m = re.search(r"([0-9]+(?:\.[0-9]+)?)", desc_mode)
                desc_pre_m = _safe_float(num_m.group(1)) if num_m else None
                desc_on = bool(re.search(r"\bon\b", desc_mode, re.IGNORECASE)) or (desc_pre_m is not None) or (desc_count > 0)
            cur_fast["fast_grasp_descents"] = desc_count
            cur_fast["fast_descent_enabled"] = desc_on
            cur_fast["fast_descent_pre_tips_m"] = desc_pre_m
            cur_fast["move_j_rad_s"] = float(m.group(3))
            continue

        # 11. Gripper / jaws lines
        m = _RE_GRIP_CLOSED.match(line)
        if m:
            gripper_widths_mm.append(float(m.group(1)))
            if "MISSED" in m.group(2):
                gripper_misses += 1
            continue
        m = _RE_GRIP_CHECK.match(line)
        if m:
            gripper_widths_mm.append(float(m.group(2)))
            continue
        m = _RE_GRIP_READ.match(line)
        if m:
            gripper_widths_mm.append(float(m.group(1)))
            continue
        m = _RE_JAWS_STUCK.match(line)
        if m:
            _note_stuck()
            _add_safety("stuck_block", f"jaws check {m.group(1)}: stuck on {m.group(2)} finger", line_no)
            continue

        # 12. Safety / abort / reconnect events
        m = _RE_HALT.match(line)
        if m:
            msg = m.group(1)
            kind = "stuck_block" if _RE_STUCK_MSG.search(msg) else (
                "lost_block" if _RE_LOST_BLOCK.search(msg) else "halt"
            )
            if kind == "stuck_block":
                _note_stuck()
            _add_safety(kind, msg, line_no)
            continue
        m = _RE_RUN_ABORTED.match(line)
        if m:
            msg = m.group(1)
            counts["abort"] += 1
            if cur_cycle is not None and cur_cycle["outcome"] is None:
                cur_cycle["outcome"] = "ABORT"
            kind = "stuck_block" if _RE_STUCK_MSG.search(msg) else (
                "lost_block" if _RE_LOST_BLOCK.search(msg) else "run_aborted"
            )
            if kind == "stuck_block":
                _note_stuck()
            outcomes.append(f"ABORT({msg})")
            _add_safety(kind, msg, line_no)
            continue
        m = _RE_STOPPED.match(line)
        if m:
            msg = m.group(1)
            counts["abort"] += 1
            if cur_cycle is not None and cur_cycle["outcome"] is None:
                cur_cycle["outcome"] = "STOPPED"
            outcomes.append(f"STOPPED({msg})")
            _add_safety("stopped", msg, line_no)
            continue
        m = _RE_CTRL_C.match(line)
        if m:
            counts["abort"] += 1
            outcomes.append("CTRL_C")
            _add_safety("ctrl_c", f"Ctrl-C STOP ({m.group(1).strip()})", line_no)
            continue
        m = _RE_ABORTED.match(line)
        if m:
            counts["abort"] += 1
            why = m.group(1) or "cycle failed"
            outcomes.append(f"ABORT({why})")
            _add_safety("aborted", why, line_no)
            continue
        m = _RE_RECONNECT.match(line)
        if m:
            reconnects += 1
            _add_safety("connection_problem", m.group(1), line_no)
            continue
        if _RE_RECONNECTED.match(line):
            continue

    # If a partial/summary-only log has so-far STATS without individual event lines, backfill counts cleanly
    if last_so_far is not None:
        for k in ("kit", "reject", "flip", "isolate", "nudge"):
            if counts[k] == 0 and last_so_far[k] > 0:
                counts[k] = last_so_far[k]

    return {
        "source": source,
        "cycles": cycles,
        "counts": counts,
        "survey": survey,
        "per_colour": per_colour,
        "inspections": inspections,
        "fast_checks": fast_checks,
        "gripper_widths_mm": gripper_widths_mm,
        "gripper_misses": gripper_misses,
        "stuck_events": stuck_events,
        "reconnects": reconnects,
        "safety_events": safety_events,
        "outcomes": outcomes,
        "last_so_far": last_so_far,
        "last_det_stats": last_det_stats,
    }


def parse_kit_log(text: str, source: str = "<stdin>", budget_min: float = 10.0) -> dict[str, Any]:
    """Parse a single log string and return the full structured summary dict."""
    return summarize_logs([(source, text)], budget_min=budget_min)


def summarize_logs(sources: list[tuple[str, str]], budget_min: float = 10.0) -> dict[str, Any]:
    """Aggregate one or more (source_name, log_text) pairs into a unified summary dict."""
    if not math.isfinite(budget_min) or budget_min <= 0:
        raise ValueError(f"budget_min must be a positive finite number, got {budget_min!r}")

    parsed = [_parse_single_log(text, name) for name, text in sources]

    all_cycles: list[dict[str, Any]] = []
    totals = {
        "cycles": 0,
        "kit": 0,
        "reject": 0,
        "flip": 0,
        "nudge": 0,
        "isolate": 0,
        "cam1": 0,
        "cam1_fallback": 0,
        "abort": 0,
    }
    survey = {"pickable_sightings": 0, "blocked_sightings": 0}
    per_colour: dict[str, dict[str, int]] = {}
    all_inspections: list[dict[str, Any]] = []
    all_fast: list[dict[str, Any]] = []
    all_widths: list[float] = []
    gripper_misses = 0
    stuck_events = 0
    reconnects = 0
    safety_events: list[dict[str, Any]] = []
    outcomes: list[str] = []
    last_so_far: dict[str, int] | None = None
    last_det_stats: dict[str, int] | None = None

    for p in parsed:
        all_cycles.extend(p["cycles"])
        for k in ("kit", "reject", "flip", "nudge", "isolate", "cam1", "cam1_fallback", "abort"):
            totals[k] += p["counts"][k]
        survey["pickable_sightings"] += p["survey"]["pickable_sightings"]
        survey["blocked_sightings"] += p["survey"]["blocked_sightings"]
        for col, vals in p["per_colour"].items():
            dst = per_colour.setdefault(col, _empty_colour_entry())
            for k, v in vals.items():
                dst[k] += v
        all_inspections.extend(p["inspections"])
        all_fast.extend(p["fast_checks"])
        all_widths.extend(p["gripper_widths_mm"])
        gripper_misses += p["gripper_misses"]
        stuck_events += p["stuck_events"]
        reconnects += p["reconnects"]
        safety_events.extend(p["safety_events"])
        outcomes.extend(p["outcomes"])
        if p["last_so_far"] is not None:
            last_so_far = p["last_so_far"]
        if p["last_det_stats"] is not None:
            last_det_stats = p["last_det_stats"]

    totals["cycles"] = len(all_cycles)

    # Cycle duration statistics & per-phase averages
    durations = [float(c["duration_s"]) for c in all_cycles if c["duration_s"] is not None]
    sorted_durs = sorted(durations)
    mean_s = round(statistics.fmean(sorted_durs), 2) if sorted_durs else None
    median_s = round(statistics.median(sorted_durs), 2) if sorted_durs else None
    p95_raw = _percentile(sorted_durs, 95.0)
    p95_s = round(p95_raw, 2) if p95_raw is not None else None

    phase_means: dict[str, float] = {}
    for ph in ("photo", "survey", "nudge", "inspect", "grip", "place"):
        vals = [c["phases_s"][ph] for c in all_cycles if ph in c["phases_s"]]
        if vals:
            phase_means[ph] = round(statistics.fmean(vals), 2)

    budget_s = budget_min * 60.0
    blocks_boxed = totals["kit"] + totals["reject"]
    elapsed_total_s = round(sum(sorted_durs), 1) if sorted_durs else 0.0
    elapsed_total_min = round(elapsed_total_s / 60.0, 2)
    assumption_note = "assumes a 5-block stop (demo has no hardcoded block quota; runs until bin is empty or stopped)"
    if mean_s is not None:
        proj_7_s = round(7.0 * mean_s, 1)
        proj_9_s = round(9.0 * mean_s, 1)
        projection = {
            "blocks_boxed": blocks_boxed,
            "elapsed_total_s": elapsed_total_s,
            "elapsed_total_min": elapsed_total_min,
            "assumption": assumption_note,
            "budget_min": round(budget_min, 2),
            "budget_s": round(budget_s, 1),
            "projected_7_cycles_s": proj_7_s,
            "projected_7_cycles_min": round(proj_7_s / 60.0, 2),
            "projected_9_cycles_s": proj_9_s,
            "projected_9_cycles_min": round(proj_9_s / 60.0, 2),
            "within_budget_7": proj_7_s <= budget_s,
            "within_budget_9": proj_9_s <= budget_s,
            "margin_9_cycles_s": round(budget_s - proj_9_s, 1),
        }
    else:
        projection = {
            "blocks_boxed": blocks_boxed,
            "elapsed_total_s": elapsed_total_s,
            "elapsed_total_min": elapsed_total_min,
            "assumption": assumption_note,
            "budget_min": round(budget_min, 2),
            "budget_s": round(budget_s, 1),
            "projected_7_cycles_s": None,
            "projected_7_cycles_min": None,
            "projected_9_cycles_s": None,
            "projected_9_cycles_min": None,
            "within_budget_7": None,
            "within_budget_9": None,
            "margin_9_cycles_s": None,
        }

    # Aggregate --fast check summary
    if all_fast:
        abs_lows = [f["lowest_tips_abs_z_m"] for f in all_fast if f["lowest_tips_abs_z_m"] is not None]
        margin_lows = [f["lowest_tips_over_ref_m"] for f in all_fast if f["lowest_tips_over_ref_m"] is not None]
        rule_abs_vals = [f["rule_abs_z_m"] for f in all_fast if f["rule_abs_z_m"] is not None]
        move_j_vals = [f["move_j_rad_s"] for f in all_fast if f["move_j_rad_s"] is not None]
        pre_tips_vals = [f["fast_descent_pre_tips_m"] for f in all_fast if f["fast_descent_pre_tips_m"] is not None]
        total_fast_legs = sum(f["fast_move_l_legs"] for f in all_fast)
        total_below = sum(f["below_rule_count"] for f in all_fast)
        all_viols = [v for f in all_fast for v in f["violations"]]
        check_passes = [f["passed"] for f in all_fast]
        if any(p is False for p in check_passes):
            agg_passed: bool | None = False
            fast_status: str | None = "FAIL"
        elif check_passes and all(p is True for p in check_passes):
            agg_passed = True
            fast_status = "PASS"
        else:
            agg_passed = None
            fast_status = None
        fast_summary = {
            "present": True,
            "checks": len(all_fast),
            "fast_move_l_legs": total_fast_legs,
            "fast_grasp_descents": sum(f["fast_grasp_descents"] for f in all_fast),
            "fast_descent_enabled": any(f["fast_descent_enabled"] for f in all_fast),
            "fast_descent_pre_tips_m": min(pre_tips_vals) if pre_tips_vals else None,
            "move_j_rad_s": max(move_j_vals) if move_j_vals else None,
            "min_tip_clearance_abs_z_m": min(abs_lows) if abs_lows else None,
            "min_tip_margin_over_ref_m": min(margin_lows) if margin_lows else None,
            "rule_abs_z_m": max(rule_abs_vals) if rule_abs_vals else 0.155,
            "below_rule_count": total_below,
            "violations": all_viols,
            "fast_check_status": fast_status,
            "passed": agg_passed,
        }
    else:
        fast_summary = {
            "present": False,
            "checks": 0,
            "fast_move_l_legs": 0,
            "fast_grasp_descents": 0,
            "fast_descent_enabled": False,
            "fast_descent_pre_tips_m": None,
            "move_j_rad_s": None,
            "min_tip_clearance_abs_z_m": None,
            "min_tip_margin_over_ref_m": None,
            "rule_abs_z_m": 0.155,
            "below_rule_count": 0,
            "violations": [],
            "fast_check_status": None,
            "passed": None,
        }

    gripper_summary = {
        "readings": len(all_widths),
        "min_width_mm": round(min(all_widths), 1) if all_widths else None,
        "max_width_mm": round(max(all_widths), 1) if all_widths else None,
        "mean_width_mm": round(statistics.fmean(all_widths), 1) if all_widths else None,
        "misses": gripper_misses,
        "stuck_events": stuck_events,
    }

    return {
        "sources": [name for name, _ in sources],
        "totals": totals,
        "outcomes": outcomes,
        "survey": survey,
        "per_colour": dict(sorted(per_colour.items())),
        "timing": {
            "timed_cycles": len(sorted_durs),
            "total_s": round(sum(sorted_durs), 1) if sorted_durs else 0.0,
            "min_s": round(sorted_durs[0], 2) if sorted_durs else None,
            "max_s": round(sorted_durs[-1], 2) if sorted_durs else None,
            "mean_s": mean_s,
            "median_s": median_s,
            "p95_s": p95_s,
            "phase_mean_s": phase_means,
            "per_cycle_s": [c["duration_s"] for c in all_cycles if c["duration_s"] is not None],
        },
        "budget_projection": projection,
        "fast_check_status": fast_summary["fast_check_status"],
        "fast_check": fast_summary,
        "gripper": gripper_summary,
        "safety": {
            "event_count": len(safety_events),
            "reconnects": reconnects,
            "stuck_events": stuck_events,
            "events": safety_events,
        },
        "inspections_count": len(all_inspections),
        "last_so_far": last_so_far,
        "detector_stats": last_det_stats,
        "cycles": all_cycles,
    }


def format_terminal(summary: dict[str, Any]) -> str:
    """Format a concise human-readable terminal report."""
    t = summary["totals"]
    tm = summary["timing"]
    bp = summary["budget_projection"]
    fc = summary["fast_check"]
    sf = summary["safety"]
    gr = summary["gripper"]

    lines = [
        f"=== Kit Run Summary ({', '.join(summary['sources'])}) ===",
        (
            f"Cycles: {t['cycles']} | KIT: {t['kit']} | REJECT (defect or borderline): {t['reject']} | FLIP: {t['flip']} | "
            f"NUDGE: {t['nudge']} | ISOLATE: {t['isolate']} | CAM1: {t['cam1']} | ABORT: {t['abort']}"
        ),
    ]
    if summary["outcomes"]:
        lines.append("Run outcome(s): " + ", ".join(summary["outcomes"]))

    if summary["per_colour"]:
        lines.append("Per-colour breakdown:")
        for col, d in summary["per_colour"].items():
            lines.append(
                f"  {col:6s}: kit={d['kit']} reject(defect or borderline)={d['reject']} "
                f"(inspected pass={d['inspected_pass']} reject={d['inspected_defect']} "
                f"closed={d['inspected_closed']} unknown={d['inspected_unknown']}"
                + (f"; cam1 pass={d['cam1_pass']} defect={d['cam1_defect']}"
                   if (d["cam1_pass"] or d["cam1_defect"]) else "")
                + ")"
            )

    if tm["timed_cycles"]:
        lines.append(
            f"Cycle timing ({tm['timed_cycles']} timed, {bp['blocks_boxed']} block(s) boxed): mean={tm['mean_s']:.1f}s, "
            f"median={tm['median_s']:.1f}s, p95={tm['p95_s']:.1f}s "
            f"(min={tm['min_s']:.1f}s, max={tm['max_s']:.1f}s, total={tm['total_s']:.1f}s / {bp['elapsed_total_min']:.2f} min)"
        )
        if tm["phase_mean_s"]:
            ph_s = ", ".join(f"{k}={v:.1f}s" for k, v in tm["phase_mean_s"].items())
            lines.append(f"  Mean phases: {ph_s}")
        verdict_9 = "PASS" if bp["within_budget_9"] else ("WARN (7 ok, 9 over)" if bp["within_budget_7"] else "OVER")
        lines.append(
            f"Reference projection (7-9 cycles assuming a 5-block stop vs {bp['budget_min']:.1f} min budget): "
            f"{bp['projected_7_cycles_min']:.2f}-{bp['projected_9_cycles_min']:.2f} min "
            f"({bp['projected_7_cycles_s']:.0f}-{bp['projected_9_cycles_s']:.0f}s) -> {verdict_9}"
        )
    else:
        lines.append(
            f"Cycle timing: no timed cycles recorded ({bp['blocks_boxed']} block(s) boxed; "
            f"reference budget: {bp['budget_min']:.1f} min assuming a 5-block stop)"
        )

    if fc["present"]:
        status = fc["fast_check_status"] or "UNKNOWN"
        low_s = f"{fc['min_tip_clearance_abs_z_m']:.3f} m" if fc["min_tip_clearance_abs_z_m"] is not None else "N/A"
        mj_s = f" | move_j={fc['move_j_rad_s']:.2f} rad/s" if fc["move_j_rad_s"] is not None else ""
        lines.append(
            f"--fast check: {status} | legs={fc['fast_move_l_legs']} | "
            f"min tip z={low_s} (rule >= {fc['rule_abs_z_m']:.3f} m) | "
            f"below rule={fc['below_rule_count']}{mj_s}"
            + (f" violations={fc['violations']}" if fc["violations"] else "")
        )
    else:
        lines.append("--fast check: not present in log")

    if gr["readings"] or gr["misses"] or gr["stuck_events"]:
        w_s = (f"width {gr['min_width_mm']:.1f}-{gr['max_width_mm']:.1f} mm (mean {gr['mean_width_mm']:.1f} mm)"
               if gr["readings"] else "no width readings")
        lines.append(f"Gripper: {w_s} | misses={gr['misses']} | stuck={gr['stuck_events']}")

    if summary["detector_stats"]:
        ds = summary["detector_stats"]
        lines.append(
            f"Detector stats: calls={ds['calls']}, dets={ds['detections']}, "
            f"phantoms={ds['phantoms']}, vetoes={ds['vetoes']}"
        )

    if sf["event_count"]:
        lines.append(f"Safety/abort events ({sf['event_count']}, reconnects={sf['reconnects']}):")
        for ev in sf["events"][:10]:
            cyc = f"cycle {ev['cycle']}" if ev["cycle"] is not None else "run"
            lines.append(f"  - [{ev['kind']}] ({cyc}, L{ev['line']}): {ev['message']}")
        if sf["event_count"] > 10:
            lines.append(f"  ... ({sf['event_count'] - 10} more)")
    else:
        lines.append("Safety/abort events: 0 (clean)")

    return "\n".join(lines)


def format_markdown(summary: dict[str, Any]) -> str:
    """Format a judge-ready Markdown report with structured tables."""
    t = summary["totals"]
    tm = summary["timing"]
    bp = summary["budget_projection"]
    fc = summary["fast_check"]
    sf = summary["safety"]

    lines = [
        "# Kit Run Summary",
        "",
        f"**Log source(s):** {', '.join(f'`{s}`' for s in summary['sources'])}",
        "",
        "## Run Outcomes",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Cycles | {t['cycles']} |",
        f"| KIT (pass) | {t['kit']} |",
        f"| REJECT (defect or borderline) | {t['reject']} |",
        f"| Rim flips | {t['flip']} |",
        f"| Nudges | {t['nudge']} |",
        f"| Isolations | {t['isolate']} |",
        f"| cam1 verdicts | {t['cam1']} |",
        f"| Aborts / safety stops | {t['abort']} |",
    ]
    if summary["outcomes"]:
        lines += ["", "**Final status:** " + ", ".join(f"`{o}`" for o in summary["outcomes"])]

    lines += ["", "## Per-Colour Breakdown", ""]
    if summary["per_colour"]:
        lines += [
            "| Colour | KIT | REJECT (defect or borderline) | Inspected Pass | Inspected REJECT (defect or borderline) | Inspected Closed | cam1 Pass | cam1 Defect |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for col, d in summary["per_colour"].items():
            lines.append(
                f"| {col} | {d['kit']} | {d['reject']} | {d['inspected_pass']} | "
                f"{d['inspected_defect']} | {d['inspected_closed']} | {d['cam1_pass']} | {d['cam1_defect']} |"
            )
    else:
        lines.append("_No per-colour verdicts recorded._")

    lines += ["", "## Cycle Timing & Demo Budget", ""]
    if tm["timed_cycles"]:
        verdict = "PASS" if bp["within_budget_9"] else ("MARGINAL (7 ok, 9 over)" if bp["within_budget_7"] else "OVER BUDGET")
        lines += [
            "| Metric | Value |",
            "|---|---:|",
            f"| Timed cycles | {tm['timed_cycles']} |",
            f"| Blocks boxed (KIT + REJECT) | {bp['blocks_boxed']} ({t['kit']} KIT, {t['reject']} REJECT) |",
            f"| Elapsed timed total | {tm['total_s']:.1f} s ({bp['elapsed_total_min']:.2f} min) |",
            f"| Mean / Median / p95 | {tm['mean_s']:.1f} s / {tm['median_s']:.1f} s / {tm['p95_s']:.1f} s |",
            f"| Min / Max | {tm['min_s']:.1f} s / {tm['max_s']:.1f} s |",
            f"| Projected 7–9 cycles (assuming a 5-block stop; demo has no block quota) | {bp['projected_7_cycles_min']:.2f}–{bp['projected_9_cycles_min']:.2f} min |",
            f"| Reference budget ({bp['budget_min']:.1f} min, assuming a 5-block stop) | **{verdict}** (9-cycle margin: {bp['margin_9_cycles_s']:+.1f} s) |",
        ]
    else:
        lines.append(
            f"_No timed cycles recorded ({bp['blocks_boxed']} block(s) boxed; "
            f"reference budget: {bp['budget_min']:.1f} min assuming a 5-block stop)._"
        )

    lines += ["", "## `--fast` Clearance Verification", ""]
    if fc["present"]:
        status = f"**{fc['fast_check_status']}**" if fc["fast_check_status"] else "**UNKNOWN**"
        low_s = f"{fc['min_tip_clearance_abs_z_m']:.3f} m" if fc["min_tip_clearance_abs_z_m"] is not None else "N/A"
        desc_s = f"`--fast-descent` on ({fc['fast_descent_pre_tips_m']:.3f} m)" if (fc["fast_descent_enabled"] and fc["fast_descent_pre_tips_m"] is not None) else (
            "`--fast-descent` on" if fc["fast_descent_enabled"] else "`--fast-descent` off"
        )
        lines += [
            "| Check | Value |",
            "|---|---|",
            f"| Verdict | {status} |",
            f"| Fast `move_l` legs | {fc['fast_move_l_legs']} |",
            f"| Min tip clearance (held block incl.) | {low_s} (rule >= {fc['rule_abs_z_m']:.3f} m) |",
            f"| Legs below rule | {fc['below_rule_count']} |",
            f"| Fast grasp descents | {fc['fast_grasp_descents']} ({desc_s}) |",
        ]
        if fc["move_j_rad_s"] is not None:
            lines.append(f"| `move_j` speed | {fc['move_j_rad_s']:.2f} rad/s |")
        if fc["violations"]:
            lines += ["", "**Violating leg labels:** " + ", ".join(f"`{v}`" for v in fc["violations"])]
    else:
        lines.append("_No `--fast check` section found in log._")

    lines += ["", "## Safety & Abort Events", ""]
    if sf["event_count"]:
        lines += [
            "| Kind | Cycle | Line | Detail |",
            "|---|---:|---:|---|",
        ]
        for ev in sf["events"]:
            cyc = str(ev["cycle"]) if ev["cycle"] is not None else "-"
            detail = ev["message"].replace("|", "\\|")
            lines.append(f"| `{ev['kind']}` | {cyc} | {ev['line']} | {detail} |")
    else:
        lines.append("_No safety or abort events recorded._")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Summarize pickrim_bench.py kit run log(s) into terminal, JSON, and Markdown reports."
    )
    ap.add_argument("log_paths", nargs="+", help="One or more log file paths, or '-' to read from stdin")
    ap.add_argument("--json", dest="json_out", default=None, help="Optional path to write structured JSON summary")
    ap.add_argument("--md", dest="md_out", default=None, help="Optional path to write judge-ready Markdown report")
    ap.add_argument("--budget-min", type=float, default=10.0,
                    help="Reference time budget in minutes for hypothetical 7-9 cycle projection assuming a 5-block stop (default: 10.0)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not math.isfinite(args.budget_min) or args.budget_min <= 0:
        print(f"error: --budget-min must be a positive finite number (got {args.budget_min!r})", file=sys.stderr)
        return 2

    sources: list[tuple[str, str]] = []
    for p in args.log_paths:
        if p == "-":
            sources.append(("<stdin>", sys.stdin.read()))
        else:
            fp = Path(p)
            if not fp.is_file():
                print(f"error: log file not found: {p}", file=sys.stderr)
                return 1
            sources.append((p, fp.read_text(encoding="utf-8", errors="replace")))

    summary = summarize_logs(sources, budget_min=args.budget_min)
    print(format_terminal(summary))

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if args.md_out:
        out_p = Path(args.md_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(format_markdown(summary), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
