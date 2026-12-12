"""Instruction parsing, recall-biased defect gating, grasp check, and kit state tracking for Challenge 3.

Pure Python (standard library only) so it can be imported on the laptop, in tests, or on Brev without cell_api.
Canonical GR00T task strings match scripts/mcap_to_lerobot.py and PLAN.md:
  - Stage 1: "approach and inspect the terminal block"
  - Stage 2 (kit): "pick the <color> terminal block and place it in the kit tray"
  - Stage 2 (reject): "pick the <color> terminal block and place it in the reject bin"
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

VALID_COLORS: tuple[str, ...] = ("blue", "black", "beige")
# Standard 20-block set: 10 blue (3 defect), 8 black (3 defect), 2 beige (1 defect).
STANDARD_GOOD_COUNTS: dict[str, int] = {"blue": 7, "black": 5, "beige": 1}
DEFAULT_KIT_SIZE = 5

STAGE1_PROMPT = "approach and inspect the terminal block"

# UR12e_2 Robotiq 2F-140 empirical widths (m): empty close stops at POS 228 = 14.8 mm, open = 138.4 mm.
# Terminal blocks are 5.1 mm (RS PRO 878-7496) or 6.1 mm (Wieland WTN 4) wide -> held width ~19-22 mm.
DEFAULT_EMPTY_CLOSE_M = 0.0148
DEFAULT_OPEN_WIDTH_M = 0.1384
DEFAULT_MIN_BLOCK_DELTA_M = 0.0025  # width must exceed empty close by at least 2.5 mm
DEFAULT_MAX_HELD_WIDTH_M = 0.065    # still holding even if gripped diagonally/sideways (max block length ~60 mm)

_COLOR_ALIASES: dict[str, str] = {
    "blue": "blue",
    "blues": "blue",
    "black": "black",
    "blacks": "black",
    "beige": "beige",
    "beiges": "beige",
    "tan": "beige",
    "grey": "beige",  # guard against common verbal phrasing; still warns/canonicalizes
}


class RouteDecision(str, Enum):
    KIT = "kit"
    REJECT = "reject"
    SKIP = "skip"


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
    """Parse a kitting instruction such as '2 blue, 2 black, 1 beige' or 'blue: 3, black: 2'.

    Raises ValueError if no valid colour counts are found, if counts are negative, or if expected_total is set
    and the parsed total does not match.
    """
    if not text or not text.strip():
        raise ValueError("Instruction is empty (example: '2 blue, 2 black, 1 beige').")

    cleaned = text.strip().lower()
    counts: dict[str, int] = {c: 0 for c in VALID_COLORS}
    matched_spans: list[tuple[int, int]] = []

    # Match "<count> <color>" (e.g., "2 blue", "1 beige block") OR "<color>[:= ] <count>" (e.g., "blue: 2")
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

    def normalized_color(self) -> str | None:
        if not self.color:
            return None
        return _COLOR_ALIASES.get(self.color.strip().lower())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["color"] = self.normalized_color()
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


def stage2_prompt(color: str | None, decision: RouteDecision) -> str | None:
    """Canonical Stage-2 GR00T language prompt matching scripts/mcap_to_lerobot.py and PLAN.md."""
    if decision == RouteDecision.SKIP:
        return None
    label = f"{color} " if color in VALID_COLORS else ""
    if decision == RouteDecision.KIT:
        return f"pick the {label}terminal block and place it in the kit tray"
    return f"pick the {label}terminal block and place it in the reject bin"


def check_grasp_width(
    width_m: float | None,
    empty_close_m: float = DEFAULT_EMPTY_CLOSE_M,
    min_delta_m: float = DEFAULT_MIN_BLOCK_DELTA_M,
    max_held_m: float = DEFAULT_MAX_HELD_WIDTH_M,
) -> tuple[bool, str]:
    """Calibrated Robotiq 2F-140 grasp check for 5-6 mm terminal blocks.

    On UR12e_2, empty close reads 14.8 mm (POS 228) and grip_detected (> 5 mm) is unreliable.
    Returns (grasped, human_readable_reason).
    """
    if width_m is None:
        return False, "no gripper width reading"
    mm = width_m * 1000.0
    low_m = empty_close_m + min_delta_m
    if width_m < low_m:
        return False, f"empty grasp ({mm:.1f} mm <= {low_m * 1000:.1f} mm threshold)"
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KitStateManager:
    """Deterministic kit counter and recall-biased defect router.

    Rule asymmetry (kitting_description.docx):
      - A defective block in the kit bin FAILS the try.
      - A good block in the reject bin is noted but does NOT fail the try.
    Therefore, only blocks that are intact, above min_confidence, of a recognized needed colour go to KIT.
    """

    def __init__(
        self,
        instruction: KitInstruction | str,
        min_confidence: float = 0.85,
        skip_unneeded_intact: bool = True,
        expected_total: int | None = DEFAULT_KIT_SIZE,
    ) -> None:
        self.expected_total = expected_total
        self.min_confidence = float(min_confidence)
        self.skip_unneeded_intact = bool(skip_unneeded_intact)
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

    def placed_total(self) -> int:
        return sum(self.placed.values())

    def is_complete(self) -> bool:
        return sum(self.remaining().values()) == 0

    def decide(self, verdict: InspectionVerdict) -> RouteAction:
        """Apply recall-biased routing gate and return the canonical Stage-2 prompt."""
        color = verdict.normalized_color()

        if not verdict.intact:
            reason = verdict.defect_reason or "defect detected"
            return RouteAction(
                decision=RouteDecision.REJECT,
                prompt=stage2_prompt(color, RouteDecision.REJECT),
                reason=f"defective: {reason}",
                color=color,
            )

        if verdict.confidence < self.min_confidence:
            return RouteAction(
                decision=RouteDecision.REJECT,
                prompt=stage2_prompt(color, RouteDecision.REJECT),
                reason=f"low confidence ({verdict.confidence:.2f} < {self.min_confidence:.2f}; recall-biased reject)",
                color=color,
            )

        if color not in VALID_COLORS:
            return RouteAction(
                decision=RouteDecision.REJECT,
                prompt=stage2_prompt(None, RouteDecision.REJECT),
                reason=f"unrecognized colour ({verdict.color!r}; recall-biased reject)",
                color=None,
            )

        need = self.remaining()[color]
        if need > 0:
            return RouteAction(
                decision=RouteDecision.KIT,
                prompt=stage2_prompt(color, RouteDecision.KIT),
                reason=f"intact {color} needed ({need} remaining)",
                color=color,
            )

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

    def record_outcome(
        self,
        verdict: InspectionVerdict,
        action: RouteAction,
        grasp_ok: bool | None = True,
        grasp_note: str = "",
        placed_ok: bool = True,
        note: str = "",
    ) -> BlockEvent:
        """Record the outcome of one Stage-1 -> Inspect -> Stage-2 cycle."""
        if action.decision == RouteDecision.SKIP:
            self.skipped += 1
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
            "complete": self.is_complete(),
            "rejected": self.rejected,
            "skipped": self.skipped,
            "missed_grasps": self.missed_grasps,
            "tries": self.tries,
            "successful_tries": self.successful_tries,
            "min_confidence": self.min_confidence,
            "history": [e.to_dict() for e in self.history[-50:]],
        }
