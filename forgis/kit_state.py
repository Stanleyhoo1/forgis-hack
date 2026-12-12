"""Instruction parsing, §5.3 recall-biased gate, §4 grasp-type width check, and kit state tracking (Challenge 3).

Pure Python (standard library only) so it can be imported on the laptop, in tests, or on Brev without cell_api.
Canonical GR00T task strings match scripts/mcap_to_lerobot.py (PR #1) and PLAN.md (§2.2, §5.3, §9.3):
  - Stage 1 (colour-conditioned, recommended): "approach and inspect the <color> terminal block"
  - Stage 1 (colour-agnostic fallback):        "approach and inspect the terminal block"
  - Stage 2 (kit):                             "pick the <color> terminal block and place it in the kit tray"
  - Stage 2 (reject):                          "pick the <color> terminal block and place it in the reject bin"
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Callable

VALID_COLORS: tuple[str, ...] = ("blue", "black", "beige")
# Standard 20-block set: 10 blue (3 defect), 8 black (3 defect), 2 beige (1 defect).
STANDARD_GOOD_COUNTS: dict[str, int] = {"blue": 7, "black": 5, "beige": 1}
DEFAULT_KIT_SIZE = 5

STAGE1_PROMPT = "approach and inspect the terminal block"

# UR12e_2 Robotiq 2F-140 empirical readings (PLAN.md §4):
# reading ≈ 14.8 mm + 0.88 * actual_width until config/gripper.json width map replaces it.
DEFAULT_EMPTY_CLOSE_M = 0.0148
DEFAULT_OPEN_WIDTH_M = 0.1384
DEFAULT_EMPTY_THRESHOLD_M = 0.0170  # readings below 17 mm indicate empty fingers
DEFAULT_MIN_BLOCK_DELTA_M = 0.0025
DEFAULT_MAX_HELD_WIDTH_M = 0.065

# Expected cell readings (m) per grasp type (PLAN.md §4 & §6: within ±3 mm of expected reading).
GRASP_EXPECTED_READING_M: dict[str, tuple[float, float]] = {
    "pinch": (0.0175, 0.0245),    # on-edge pinch: 18-23 mm (± margin)
    "flat_rs": (0.0530, 0.0590),  # flat RS PRO 878-7496 (46.5 mm): ~56 ± 3 mm
    "flat_wtn": (0.0480, 0.0540), # flat Wieland WTN 4 (40.7 mm): ~51 ± 3 mm
}

# PLAN.md §2.2 item 3: map light-colour aliases to beige.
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


class RouteDecision(str, Enum):
    KIT = "kit"
    REJECT = "reject"
    SKIP = "skip"
    FLIP = "flip"
    SECOND_LOOK = "second_look"


@dataclass(frozen=True)
class KitInstruction:
    raw: str
    counts: dict[str, int]
    warnings: tuple[str, ...] = ()

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def canonical_text(self) -> str:
        parts = [f"{self.counts[c]} {c}" for c in VALID_COLORS if self.counts.get(c, 0) > 0]
        return ", ".join(parts) if parts else "empty"

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.raw,
            "canonical": self.canonical_text(),
            "counts": dict(self.counts),
            "total": self.total,
            "warnings": list(self.warnings),
        }


def parse_instruction(text: str, expected_total: int | None = DEFAULT_KIT_SIZE) -> KitInstruction:
    """Parse a kitting instruction such as '2 blue, 2 black, 1 beige' or 'blue: 3, grey: 2'.

    Maps light colour aliases (grey, gray, cream, white, ivory, tan) to 'beige' per PLAN.md §2.2.
    """
    if not text or not text.strip():
        raise ValueError("Instruction is empty (example: '2 blue, 2 black, 1 beige').")

    cleaned = text.strip().lower()
    counts: dict[str, int] = {c: 0 for c in VALID_COLORS}
    matched_spans: list[tuple[int, int]] = []

    color_pat = "|".join(sorted(_COLOR_ALIASES, key=len, reverse=True))
    pattern = re.compile(
        rf"(?:(?P<n1>\d+)\s*(?:x\s*)?(?P<c1>{color_pat})\b)|(?:(?P<c2>{color_pat})\s*[:=]?\s*(?P<n2>\d+)\b)"
    )

    for m in pattern.finditer(cleaned):
        if m.group("n1") is not None:
            n, raw_color = int(m.group("n1")), m.group("c1")
        else:
            n, raw_color = int(m.group("n2")), m.group("c2")
        color = _COLOR_ALIASES[raw_color]
        counts[color] += n
        matched_spans.append(m.span())

    if not matched_spans:
        raise ValueError(
            f"Could not parse colour counts from {text!r}. Expected e.g. '2 blue, 2 black, 1 beige'."
        )

    total = sum(counts.values())
    if total <= 0:
        raise ValueError(f"Instruction must ask for at least 1 block (got {total}).")
    if expected_total is not None and total != expected_total:
        raise ValueError(
            f"Instruction asks for {total} blocks ({', '.join(f'{v} {k}' for k, v in counts.items() if v)}), "
            f"but a kit must contain exactly {expected_total} blocks."
        )

    warnings: list[str] = []
    for color, need in counts.items():
        avail = STANDARD_GOOD_COUNTS[color]
        if need > avail:
            warnings.append(
                f"Needs {need} good {color} block(s), but the standard 20-block set only has {avail} good {color} "
                f"(ask organisers for extra {color} blocks)."
            )

    return KitInstruction(raw=text.strip(), counts=counts, warnings=tuple(warnings))


@dataclass(frozen=True)
class InspectionVerdict:
    color: str | None
    intact: bool
    confidence: float
    defect_reason: str = ""
    source: str = "unknown"
    latency_s: float = 0.0
    face: str = "open"  # "open" | "closed" | "unknown" (PLAN.md §5.3 open-face rule)
    anomaly_score: float | None = None
    anomaly_threshold: float | None = None
    outline_ok: bool = True
    explanation: str = ""  # Cosmos Reason UI explanation (does not override verdict unless cosmos_has_vote)

    def normalized_color(self) -> str | None:
        if not self.color:
            return None
        return _COLOR_ALIASES.get(self.color.strip().lower())

    def normalized_face(self) -> str:
        f = (self.face or "unknown").strip().lower()
        return f if f in ("open", "closed") else "unknown"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["color"] = self.normalized_color()
        d["face"] = self.normalized_face()
        return d


@dataclass(frozen=True)
class RouteAction:
    decision: RouteDecision
    prompt: str | None
    reason: str
    color: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "prompt": self.prompt,
            "reason": self.reason,
            "color": self.color,
        }


def stage1_prompt(color: str | None = None, color_conditioned: bool = True) -> str:
    """Canonical Stage-1 GR00T language prompt (PLAN.md §9.3 decision 1).

    Matches PR #1's converter skill-log / task prompt strings.
    """
    if color_conditioned and color in VALID_COLORS:
        return f"approach and inspect the {color} terminal block"
    return STAGE1_PROMPT


def stage2_prompt(color: str | None, decision: RouteDecision) -> str | None:
    """Canonical Stage-2 GR00T language prompt matching scripts/mcap_to_lerobot.py and PLAN.md."""
    if decision in (RouteDecision.SKIP, RouteDecision.SECOND_LOOK):
        return None
    label = f"{color} " if color in VALID_COLORS else ""
    if decision == RouteDecision.KIT:
        return f"pick the {label}terminal block and place it in the kit tray"
    if decision == RouteDecision.FLIP:
        return f"pick the {label}terminal block and flip it on the staging pad"
    return f"pick the {label}terminal block and place it in the reject bin"


def check_grasp_width(
    width_m: float | None,
    grasp_type: str = "any",
    empty_close_m: float = DEFAULT_EMPTY_CLOSE_M,
    min_delta_m: float = DEFAULT_MIN_BLOCK_DELTA_M,
    max_held_m: float = DEFAULT_MAX_HELD_WIDTH_M,
    expected_m: float | None = None,
    tolerance_m: float = 0.003,
    width_to_reading: Callable[[float], float] | None = None,
) -> tuple[bool, str]:
    """Calibrated Robotiq 2F-140 grasp check (PLAN.md §4 & §6).

    Supports per-grasp-type expected reading bands ('pinch', 'flat_rs', 'flat_wtn', or 'any'), plus an explicit
    expected_m ± tolerance_m (converted through width_to_reading when provided from config/gripper.json).
    """
    if width_m is None:
        return False, "no gripper width reading"
    mm = width_m * 1000.0
    empty_cut = max(DEFAULT_EMPTY_THRESHOLD_M, empty_close_m + min_delta_m)
    if width_m < empty_cut:
        return False, f"empty grasp ({mm:.1f} mm < {empty_cut * 1000:.1f} mm)"

    if expected_m is not None:
        exp_reading = width_to_reading(expected_m) if width_to_reading is not None else expected_m
        lo, hi = exp_reading - tolerance_m, exp_reading + tolerance_m
        if lo <= width_m <= hi:
            return True, f"block held ({mm:.1f} mm, expected {exp_reading * 1000:.1f}±{tolerance_m * 1000:.1f} mm)"
        return False, f"width mismatch ({mm:.1f} mm outside {lo * 1000:.1f}..{hi * 1000:.1f} mm)"

    gtype = (grasp_type or "any").lower()
    if gtype in GRASP_EXPECTED_READING_M:
        lo, hi = GRASP_EXPECTED_READING_M[gtype]
        if lo <= width_m <= hi:
            return True, f"{gtype} grasp held ({mm:.1f} mm)"
        return False, f"{gtype} grasp mismatch ({mm:.1f} mm outside {lo * 1000:.1f}..{hi * 1000:.1f} mm)"

    if width_m > max_held_m:
        return False, f"gripper still open ({mm:.1f} mm > {max_held_m * 1000:.1f} mm max)"
    return True, f"block held ({mm:.1f} mm)"


@dataclass
class BlockEvent:
    seq: int
    timestamp: float
    verdict: dict[str, Any]
    decision: str
    reason: str
    prompt: str | None
    grasp_ok: bool | None
    grasp_note: str
    placed_ok: bool
    note: str = ""
    has_crop: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KitStateManager:
    """Deterministic kit counter and PLAN.md §5.3 recall-biased defect router.

    Rule asymmetry (kitting_description.docx & PLAN.md §5.3):
      - KIT only if: open face seen (when require_open_face), intact & anomaly < tau, outline OK, colour confident & needed.
      - SKIP (no grasp): colour quota full, OR closed side up on non-scarce colour, OR visibly defective on short clock.
      - FLIP: closed side up on a scarce colour (beige, or last 1-2 remaining supply) up to max_flips=3.
      - SECOND_LOOK: uncertain verdict on a scarce colour on attempt 1, then REJECT.
      - Everything else picked -> REJECT.
    """

    def __init__(
        self,
        instruction: KitInstruction | str,
        min_confidence: float = 0.85,
        skip_unneeded_intact: bool = True,
        require_open_face: bool = True,
        max_flips: int = 3,
        expected_total: int | None = DEFAULT_KIT_SIZE,
        scarce_colors: tuple[str, ...] = ("beige",),
    ) -> None:
        self.expected_total = expected_total
        self.min_confidence = float(min_confidence)
        self.skip_unneeded_intact = bool(skip_unneeded_intact)
        self.require_open_face = bool(require_open_face)
        self.max_flips = int(max_flips)
        self.scarce_colors = set(scarce_colors)
        self.tries = 0
        self.successful_tries = 0
        self.instruction: KitInstruction = (
            parse_instruction(instruction, expected_total=expected_total)
            if isinstance(instruction, str)
            else instruction
        )
        self.placed: dict[str, int] = {c: 0 for c in VALID_COLORS}
        self.rejected: int = 0
        self.skipped: int = 0
        self.flipped: int = 0
        self.missed_grasps: int = 0
        self.history: list[BlockEvent] = []

    def set_instruction(self, instruction: KitInstruction | str) -> KitInstruction:
        parsed = (
            parse_instruction(instruction, expected_total=self.expected_total)
            if isinstance(instruction, str)
            else instruction
        )
        self.instruction = parsed
        self.reset_run()
        return parsed

    def reset_run(self) -> None:
        """Reset per-run counters for a fresh try while preserving demo-wide try/success totals."""
        self.placed = {c: 0 for c in VALID_COLORS}
        self.rejected = 0
        self.skipped = 0
        self.flipped = 0
        self.missed_grasps = 0
        self.history = []

    def begin_try(self) -> int:
        self.tries += 1
        return self.tries

    def mark_try_succeeded(self) -> int:
        if self.is_complete():
            self.successful_tries += 1
        return self.successful_tries

    def remaining(self) -> dict[str, int]:
        return {
            c: max(0, self.instruction.counts.get(c, 0) - self.placed.get(c, 0))
            for c in VALID_COLORS
        }

    def needed_colors(self) -> list[str]:
        rem = self.remaining()
        # Prioritize scarce colours first when needed, then largest remaining count.
        return sorted(
            [c for c in VALID_COLORS if rem[c] > 0],
            key=lambda c: (0 if self.is_scarce(c) else 1, -rem[c]),
        )

    def next_needed_color(self) -> str | None:
        needed = self.needed_colors()
        return needed[0] if needed else None

    def is_scarce(self, color: str | None) -> bool:
        """True for beige, or when remaining estimated good supply of `color` is <= 2."""
        if color not in VALID_COLORS:
            return False
        if color in self.scarce_colors:
            return True
        est_left_good = STANDARD_GOOD_COUNTS[color] - self.placed[color]
        return est_left_good <= 2

    def placed_total(self) -> int:
        return sum(self.placed.values())

    def is_complete(self) -> bool:
        return sum(self.remaining().values()) == 0

    def decide(
        self,
        verdict: InspectionVerdict,
        *,
        attempt: int = 1,
        flip_count: int = 0,
        short_clock: bool = False,
        judge_dropped: bool = False,
    ) -> RouteAction:
        """Apply PLAN.md §5.3 recall-biased routing gate and return the canonical Stage-2 prompt."""
        color = verdict.normalized_color()
        face = verdict.normalized_face()
        need = self.remaining().get(color, 0) if color in VALID_COLORS else 0
        scarce = self.is_scarce(color)

        # 1. Explicit hard defects (outline broken, anomaly >= tau, or intact=False)
        anomaly_fail = (
            verdict.anomaly_score is not None
            and verdict.anomaly_threshold is not None
            and verdict.anomaly_score >= verdict.anomaly_threshold
        )
        hard_defect = (not verdict.outline_ok) or anomaly_fail or (not verdict.intact)

        if hard_defect:
            reason = verdict.defect_reason
            if not verdict.outline_ok:
                reason = reason or "outline check failed (snapped foot / broken contour)"
            elif anomaly_fail:
                reason = reason or (
                    f"anomaly score {verdict.anomaly_score:.2f} >= τ {verdict.anomaly_threshold:.2f}"
                )
            else:
                reason = reason or "defect detected"

            # Uncertain/borderline anomaly on a scarce colour gets one second look before rejecting (unless outline failed).
            if (
                scarce
                and need > 0
                and attempt == 1
                and verdict.outline_ok
                and not judge_dropped
                and verdict.confidence < self.min_confidence
            ):
                return RouteAction(
                    decision=RouteDecision.SECOND_LOOK,
                    prompt=None,
                    reason=f"uncertain scarce {color} ({reason}); taking one second look",
                    color=color,
                )

            if short_clock and not judge_dropped:
                return RouteAction(
                    decision=RouteDecision.SKIP,
                    prompt=None,
                    reason=f"visibly defective on short clock ({reason}); skipping without grasp",
                    color=color,
                )
            return RouteAction(
                decision=RouteDecision.REJECT,
                prompt=stage2_prompt(color, RouteDecision.REJECT),
                reason=f"defective: {reason}",
                color=color,
            )

        # 2. Low confidence (uncertain): scarce colour gets 1 second look, else recall-biased REJECT
        if verdict.confidence < self.min_confidence:
            if scarce and need > 0 and attempt == 1 and not judge_dropped:
                return RouteAction(
                    decision=RouteDecision.SECOND_LOOK,
                    prompt=None,
                    reason=f"low confidence on scarce {color} ({verdict.confidence:.2f} < {self.min_confidence:.2f}); second look",
                    color=color,
                )
            return RouteAction(
                decision=RouteDecision.REJECT,
                prompt=stage2_prompt(color, RouteDecision.REJECT),
                reason=f"low confidence ({verdict.confidence:.2f} < {self.min_confidence:.2f}; recall-biased reject)",
                color=color,
            )

        # 3. Unknown colour -> recall-biased REJECT
        if color not in VALID_COLORS:
            return RouteAction(
                decision=RouteDecision.REJECT,
                prompt=stage2_prompt(None, RouteDecision.REJECT),
                reason=f"unrecognized colour ({verdict.color!r}; recall-biased reject)",
                color=None,
            )

        # 4. Colour quota already full -> SKIP (no grasp) unless skip disabled
        if need <= 0:
            if self.skip_unneeded_intact:
                return RouteAction(
                    decision=RouteDecision.SKIP,
                    prompt=None,
                    reason=f"intact {color} quota already full ({self.placed[color]}/{self.instruction.counts[color]})",
                    color=color,
                )
            return RouteAction(
                decision=RouteDecision.REJECT,
                prompt=stage2_prompt(color, RouteDecision.REJECT),
                reason=f"intact {color} quota full; clearing to reject bin",
                color=color,
            )

        # 5. Open-face rule (PLAN.md §5.3): never kit a block without seeing its open face
        if self.require_open_face and face != "open":
            if face == "closed":
                if scarce:
                    if flip_count < self.max_flips:
                        return RouteAction(
                            decision=RouteDecision.FLIP,
                            prompt=stage2_prompt(color, RouteDecision.FLIP),
                            reason=f"closed face up on scarce {color}; flipping on staging pad ({flip_count + 1}/{self.max_flips})",
                            color=color,
                        )
                    return RouteAction(
                        decision=RouteDecision.REJECT,
                        prompt=stage2_prompt(color, RouteDecision.REJECT),
                        reason=f"closed face up on scarce {color} after {flip_count} flips; rejecting",
                        color=color,
                    )
                return RouteAction(
                    decision=RouteDecision.SKIP,
                    prompt=None,
                    reason=f"closed face up on non-scarce {color}; skipping without grasp",
                    color=color,
                )
            # face == "unknown"
            if scarce and attempt == 1:
                return RouteAction(
                    decision=RouteDecision.SECOND_LOOK,
                    prompt=None,
                    reason=f"face unclear on scarce {color}; taking one second look",
                    color=color,
                )
            return RouteAction(
                decision=RouteDecision.REJECT,
                prompt=stage2_prompt(color, RouteDecision.REJECT),
                reason=f"open face not confirmed ({face}); recall-biased reject",
                color=color,
            )

        # 6. All checks passed -> KIT
        return RouteAction(
            decision=RouteDecision.KIT,
            prompt=stage2_prompt(color, RouteDecision.KIT),
            reason=f"open face intact {color} needed ({need} remaining)",
            color=color,
        )

    def record_outcome(
        self,
        verdict: InspectionVerdict,
        action: RouteAction,
        grasp_ok: bool | None = True,
        grasp_note: str = "",
        placed_ok: bool = True,
        note: str = "",
        has_crop: bool = False,
    ) -> BlockEvent:
        """Record the outcome of one inspection/pick cycle."""
        if action.decision == RouteDecision.SKIP:
            self.skipped += 1
        elif action.decision == RouteDecision.FLIP:
            self.flipped += 1
        elif action.decision == RouteDecision.SECOND_LOOK:
            pass
        elif grasp_ok is False:
            self.missed_grasps += 1
            placed_ok = False
        elif placed_ok:
            if action.decision == RouteDecision.KIT and action.color in VALID_COLORS:
                self.placed[action.color] += 1
            elif action.decision == RouteDecision.REJECT:
                self.rejected += 1

        event = BlockEvent(
            seq=len(self.history) + 1,
            timestamp=time.time(),
            verdict=verdict.to_dict(),
            decision=action.decision.value,
            reason=action.reason,
            prompt=action.prompt,
            grasp_ok=grasp_ok,
            grasp_note=grasp_note,
            placed_ok=placed_ok,
            note=note,
            has_crop=has_crop,
        )
        self.history.append(event)
        return event

    def snapshot(self) -> dict[str, Any]:
        return {
            "instruction": self.instruction.to_dict(),
            "placed": dict(self.placed),
            "placed_total": self.placed_total(),
            "target_total": self.instruction.total,
            "remaining": self.remaining(),
            "needed_colors": self.needed_colors(),
            "complete": self.is_complete(),
            "rejected": self.rejected,
            "skipped": self.skipped,
            "flipped": self.flipped,
            "missed_grasps": self.missed_grasps,
            "tries": self.tries,
            "successful_tries": self.successful_tries,
            "min_confidence": self.min_confidence,
            "require_open_face": self.require_open_face,
            "history": [e.to_dict() for e in self.history[-50:]],
        }
