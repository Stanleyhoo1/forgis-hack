"""Source-bin wall fence for the learned servo loop (LiveCellPolicyRunner): every waypoint of a chunk, and the path to
it from the measured pose, must keep the gripper's parts off the source bin's walls.

forgis/fk.py's fence keeps the tool off the floor and table planes; it doesn't know the bin's walls. A learned policy
can steer the open fingertips into them: live trial 3 (2026-12-13) descended toward a block near the far wall, open
tips 1.6 mm from it at TCP z 0.13.

Geometry: config/floor.json's source_bin (scripts/touch_off.py rim): wall_lines are the 4 inner wall faces at the bin
floor (x = a + s*y for the x walls, y = a + s*x for the y walls); the walls lean out by draft_deg going up; their top
is wall_top_z_m. The tool's parts (forgis/tool.py: pink fingers, aluminium blocks, the 2F-140's inner and outer
fingers, its body) open along tool0's x by half the live tip gap. A part's corner lower than wall_top_z_m +
WALL_TOP_MARGIN_M (or where an edge crosses that height) must be at least WALL_CLEARANCE_M inside every wall face at
its height; below the rim, parts more than WALL_BAND_M past the bin are beside it, clear, unless others are inside
it (the tool straddles a wall)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from forgis import tool

FLOOR_JSON = Path(__file__).resolve().parents[1] / "config" / "floor.json"
WALL_CLEARANCE_M = 0.010     # each part's corner at least this inside a wall face (fk.BIN_WALL_PAD_M's 10 mm)
WALL_TOP_MARGIN_M = 0.005    # corners up to this above the rim still count as among the walls
WALL_BAND_M = 0.050          # a part this far past an inner face is beside the bin (unless others are inside)
MAX_STEP_RAD = 0.01          # the path between waypoints is checked at least this finely (any joint)
READING_AT_ZERO_M = 0.0148   # gripper reading ~ 14.8 mm + 0.88 x the actual tip gap (PLAN.md; forgis/kit_state.py)
READING_SLOPE = 0.88
WALLS = ("x_min", "x_max", "y_min", "y_max")


def tip_gap_m(width_reading_m: float | None) -> float:
    """The pink tips' gap for a gripper width reading (None: fully open), within 0..tool.OPEN_TIP_GAP_M."""
    if width_reading_m is None or not math.isfinite(float(width_reading_m)):
        return tool.OPEN_TIP_GAP_M
    gap = (float(width_reading_m) - READING_AT_ZERO_M) / READING_SLOPE
    return max(0.0, min(tool.OPEN_TIP_GAP_M, gap))


def load_walls(source: Any = None) -> dict[str, Any]:
    """{'lines', 'tan_draft', 'top_z', 'floor_abc'} from config/floor.json (default), a path or a loaded dict.
    Raises ValueError when the source bin's walls aren't there (scripts/touch_off.py rim not run)."""
    if isinstance(source, dict):
        data = source
    else:
        data = json.loads(Path(source or FLOOR_JSON).read_text(encoding="utf-8"))
    sb = data.get("source_bin") if isinstance(data, dict) else None
    lines = sb.get("wall_lines") if isinstance(sb, dict) else None
    if not isinstance(lines, dict) or any(k not in lines for k in WALLS) or sb.get("wall_top_z_m") is None:
        raise ValueError("no source_bin wall_lines / wall_top_z_m in config/floor.json: run scripts/touch_off.py rim")
    abc = data.get("plane_abc") or [0.0, 0.0, float(data.get("bin_floor_z_m", 0.0))]
    out = {
        "lines": {k: (float(lines[k][0]), float(lines[k][1])) for k in WALLS},
        "tan_draft": math.tan(math.radians(float(sb.get("draft_deg", 0.0)))),
        "top_z": float(sb["wall_top_z_m"]),
        "floor_abc": tuple(float(v) for v in abc),
    }
    vals = [v for ab in out["lines"].values() for v in ab] + [out["tan_draft"], out["top_z"], *out["floor_abc"]]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("non-finite source_bin wall numbers in config/floor.json")
    return out


def tool_edges(tool0: np.ndarray, gap_m: float) -> list[tuple[str, list[np.ndarray]]]:
    """(part, points low to high) for each vertical edge of the fingers' parts and each point of the body's ring (base
    frame) for a base_T_tool0 and a tip gap. Each finger's parts reach gap/2 + their reach along +-tool x and +-their
    half-width along tool y; an edge's points are its corners at the parts' lowest heights, tip first."""
    X, Y, Z = tool0[:3, 0], tool0[:3, 1], tool0[:3, 2]
    tips = tool0[:3, 3] + tool.FINGERTIP_FROM_TOOL0_M * Z
    half = 0.5 * float(gap_m)
    pink_top_h = tool.PINK_FINGER_LENGTH_M - tool.FINGERTIP_UNCERTAINTY_M
    levels = sorted([(0.0, tool.PINK_TIP_OUTER_M, tool.PINK_DEPTH_M / 2, "pink fingertips"),
                     (pink_top_h, tool.PINK_TOP_OUTER_M, tool.PINK_DEPTH_M / 2, "pink fingers' tops"),
                     *[(h, a, c, n) for h, a, c, n in tool.TOOL_PARTS[1:] if n != "2F-140 body"]])
    out = []
    for s in (1.0, -1.0):
        for t in (1.0, -1.0):
            pts = [tips - h * Z + s * (half + along) * X + t * across * Y for h, along, across, _ in levels]
            out.extend((name, pts[i:i + 2]) for i, (_, _, _, name) in enumerate(levels))
    for h, r, _, name in (p for p in tool.TOOL_PARTS if p[3] == "2F-140 body"):  # on the axis: it doesn't open
        for k in range(8):
            ang = k * math.pi / 4
            out.append((name, [tips - h * Z + r * (math.cos(ang) * X + math.sin(ang) * Y)]))
    return out


def tool_corners(tool0: np.ndarray, gap_m: float) -> list[tuple[str, np.ndarray]]:
    """(part, point): each part's corners at its lowest point."""
    return [(name, pts[0]) for name, pts in tool_edges(tool0, gap_m)]


def _wall_clearances(p: np.ndarray, walls: dict[str, Any]) -> dict[str, float]:
    x, y, z = (float(v) for v in p)
    a, b, c = walls["floor_abc"]
    out_by = max(0.0, z - (a * x + b * y + c)) * walls["tan_draft"]
    at = lambda k, v: walls["lines"][k][0] + walls["lines"][k][1] * v  # noqa: E731
    return {"x_min": x - (at("x_min", y) - out_by), "x_max": (at("x_max", y) + out_by) - x,
            "y_min": y - (at("y_min", x) - out_by), "y_max": (at("y_max", x) + out_by) - y}


def _below_gate(edges, gate: float):
    """(part, point) for every edge point below the gate, plus where an edge crosses it: clearance is linear along an
    edge, so its lowest point, the crossing and the corners below the gate bound it."""
    for name, pts in edges:
        for p in pts:
            if p[2] <= gate:
                yield name, p
        if len(pts) == 2 and (pts[0][2] - gate) * (pts[1][2] - gate) < 0:
            f = (gate - pts[0][2]) / (pts[1][2] - pts[0][2])
            yield name, pts[0] + f * (pts[1] - pts[0])


def check_frames(tool0_frames, gap_m: float, walls: dict[str, Any], clearance_m: float = WALL_CLEARANCE_M,
                 top_margin_m: float = WALL_TOP_MARGIN_M, band_m: float = WALL_BAND_M) -> tuple[bool, str]:
    """(ok, why) for a sequence of base_T_tool0 at one tip gap: the first corner too close to (or into) a wall."""
    gate = walls["top_z"] + top_margin_m
    tightest = None
    for i, T in enumerate(tool0_frames):
        T = np.asarray(T, dtype=float)
        low = []
        for name, p in _below_gate(tool_edges(T, gap_m), gate):
            cl = _wall_clearances(p, walls)
            wall = min(cl, key=cl.get)
            low.append((name, p, cl[wall], wall))
        # below the rim, parts past the bin are clear beside it, unless others are inside it (straddling the wall)
        inside = any(c >= clearance_m for _, _, c, _ in low)
        for name, p, c, wall in low:
            if c < -band_m and not inside:
                continue
            cl = {wall: c}
            if tightest is None or cl[wall] < tightest[0]:
                tightest = (cl[wall], wall, name)
            if cl[wall] < clearance_m:
                return False, (f"wall: {name} {cl[wall] * 1000:.1f} mm from the source bin's {wall} wall "
                               f"(< {clearance_m * 1000:.0f} mm) at z {p[2]:.3f} m, pose {i} of {len(tool0_frames)}, "
                               f"tip gap {gap_m * 1000:.0f} mm")
    if tightest is None:
        return True, "ok: clear of the source bin's walls (above the rim or past the bin)"
    return True, f"ok: tightest {tightest[2]} {tightest[0] * 1000:.0f} mm from the {tightest[1]} wall"


def check_batch(positions, current=None, width_m: Any = None, floor: Any = None,
                clearance_m: float = WALL_CLEARANCE_M) -> tuple[bool, str]:
    """(ok, why) for one servo batch (N rows of 6 joint targets, rad) sent from `current` (the measured pose: the path
    from it to the first row is checked too), at the tip gap of the gripper reading width_m (None: fully open), or at
    every gap between two readings (lo, hi) the gripper may pass through meanwhile (a corner's clearance is linear in
    the gap, so both ends bound it). Never raises: an error refuses the batch."""
    try:
        from forgis import fk

        walls = load_walls(floor)
        rows = np.asarray(positions, dtype=float).reshape(-1, 6)
        if current is not None:
            rows = np.vstack([np.asarray(current, dtype=float).reshape(1, 6), rows])
        qs = [rows[0]]
        for q0, q1 in zip(rows[:-1], rows[1:]):
            n = max(1, int(math.ceil(float(np.max(np.abs(q1 - q0))) / MAX_STEP_RAD)))
            qs.extend(q0 + (q1 - q0) * (k / n) for k in range(1, n + 1))
        frames = [fk.link_frames(q)["tool0"] for q in qs]
        widths = list(width_m) if isinstance(width_m, (tuple, list)) else [width_m]
        for gap in sorted({tip_gap_m(w) for w in widths}, reverse=True):
            ok, why = check_frames(frames, gap, walls, clearance_m)
            if not ok:
                return ok, why
        return ok, why
    except Exception as exc:
        return False, f"wall: bin wall check failed ({type(exc).__name__}: {exc}): batch refused"
