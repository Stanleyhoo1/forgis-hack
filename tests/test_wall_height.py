"""Height-aware source-bin wall check (forgis/fallback_pick.py FallbackPolicyRunner._bin_wall_clearance): each part
of the tool is held against the bin's walls at its own height, the walls sloping OUT going up as touch_off.py rim
measured them (floor.json source_bin.walls), instead of against the floor-level box at every height; a part counts
when its LOWEST point is under the rim + 5 mm, a tilted tool's dip included (fallback_pick.wall_check_levels).

Run:  venv/bin/python -m pytest -q tests/test_wall_height.py
Nothing here talks to the cell. REAL is a copy of config/floor.json's bin floor and source_bin as measured on
2026-12-12 (so these tests keep meaning the same after a re-measurement); one test reads the live config/floor.json.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import random
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from forgis import tool
from forgis.fallback_pick import (BIN_WALL_NAMES, BinFootprint, FallbackPolicyRunner, FloorConfig, GripperCalibration,
                                  parse_wall_slopes, quat_xyzw_to_rotmat, rotmat_to_quat_xyzw)
from tests.test_touch_off import BIN as TO_BIN, BIN_ABC as TO_ABC, floor_json, rim_touches, t as touch_off, \
    wall_touches, zf

ROOT = Path(__file__).resolve().parents[1]
UP = tool.FINGERTIP_BELOW_TCP_M

# config/floor.json, 2026-12-12 (board_plane.py bin floor 13:51:59, touch_off.py rim 17:41:31), trimmed to what the
# wall check reads
REAL = json.loads("""
{"plane_abc": [0.0023922964442873824, 0.00311461397885736, -0.01892234664011641],
 "bin_floor_z_m": -0.016454046693229755, "bin_floor": {"measured": "2026-12-12 13:51:59 GMT"},
 "table_plane_abc": [-0.0010521838102393378, 0.0005942188693207028, -0.01972594233963808],
 "table_z_m": -0.019844152117941223,
 "source_bin": {"x_min": 0.1265096027687123, "x_max": 0.35743360166064947, "y_min": 0.4220818285314792,
  "y_max": 0.7565064959562005, "wall_top_z_m": 0.10034404427228916, "measured": "2026-12-12 17:41:31 GMT",
  "bin_floor_measured": "2026-12-12 13:51:59 GMT",
  "walls": {
   "x_min": {"turn_deg": -1.631, "touches": [
     {"tcp": [0.148957, 0.70851, 0.052802, -0.999317, 0.001141, -0.000497, 0.036932],
      "contact_above_floor_mm": 105.1, "slope_in_mm": 9.19},
     {"tcp": [0.144187, 0.562239, 0.051614, -0.999296, 0.022712, 0.00877, 0.028531],
      "contact_above_floor_mm": 104.4, "slope_in_mm": 9.13}]},
   "x_max": {"turn_deg": -1.89, "touches": [
     {"tcp": [0.341865, 0.592773, 0.052145, -0.999211, 0.018536, -0.034501, 0.006549],
      "contact_above_floor_mm": 104.3, "slope_in_mm": 9.13},
     {"tcp": [0.344257, 0.728272, 0.04558, -0.998229, 0.00388, -0.018805, 0.056307],
      "contact_above_floor_mm": 97.2, "slope_in_mm": 8.5}]},
   "y_min": {"turn_deg": -1.381, "touches": [
     {"tcp": [0.190116, 0.444473, 0.050439, -0.657493, 0.753357, -0.01209, 0.002996],
      "contact_above_floor_mm": 103.5, "slope_in_mm": 9.06},
     {"tcp": [0.297299, 0.439757, 0.046567, 0.672587, -0.738954, 0.035874, 0.016926],
      "contact_above_floor_mm": 99.3, "slope_in_mm": 8.69}]},
   "y_max": {"turn_deg": -1.61, "touches": [
     {"tcp": [0.317166, 0.73319, 0.046548, -0.712012, 0.702009, -0.010612, 0.010477],
      "contact_above_floor_mm": 98.4, "slope_in_mm": 8.61},
     {"tcp": [0.180781, 0.737648, 0.052697, -0.700513, 0.713571, -0.008277, 0.005422],
      "contact_above_floor_mm": 104.9, "slope_in_mm": 9.18}]}},
  "wall_lines": {"x_min": [0.102817, 0.028473], "x_max": [0.345673, 0.032994], "y_min": [0.422966, -0.024116],
                 "y_max": [0.768768, -0.028107]},
  "inset_mm": 2.0, "draft_deg": 5.0, "contact_above_tips_m": 0.068, "fingertip_from_tool0_m": 0.272,
  "depth_m": 0.11685}}
""")
TAN5 = math.tan(math.radians(5.0))


def load(data: dict) -> FloorConfig:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "floor.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return FloorConfig.load(p)


def without_walls(fc: FloorConfig) -> FloorConfig:
    """The same floor with the floor-level box only (what the check did before the height-aware walls)."""
    return dataclasses.replace(fc, source_bin=dataclasses.replace(fc.source_bin, wall_slopes=None))


def runner(fc: FloorConfig, pad: float = 0.020) -> FallbackPolicyRunner:
    return FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=GripperCalibration(source="gripper.json"),
                                dry_run_motions=True, finger_pad_margin_m=pad)


def level_quat(yaw_deg: float, tilt_deg: float = 0.0, tilt_toward_deg: float = 0.0) -> list[float]:
    """Tool straight down with its closing direction (tool x) at yaw_deg in base XY (select_grasp_quat's R_level),
    then tilted tilt_deg about the horizontal axis at tilt_toward_deg + 90 (about base y when 0)."""
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    R = np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])
    b, g = math.radians(tilt_deg), math.radians(tilt_toward_deg)
    Ry = np.array([[math.cos(b), 0.0, math.sin(b)], [0.0, 1.0, 0.0], [-math.sin(b), 0.0, math.cos(b)]])
    Rz = np.array([[math.cos(g), -math.sin(g), 0.0], [math.sin(g), math.cos(g), 0.0], [0.0, 0.0, 1.0]])
    return [float(v) for v in rotmat_to_quat_xyzw(Rz @ Ry @ Rz.T @ R)]


def old_wall_check(r: FallbackPolicyRunner, x, y, z, opening_mm=None, quat=None, color=None):
    """check_bin_wall_clearance / _wall_clearance_margin_m as they were before the height-aware walls (9c44d48):
    (ok, margin, reason), the whole tool below the rim against the floor-level box."""
    sb = r.floor.source_bin
    if sb is None:
        return True, float("inf"), "no source_bin bounds in floor.json (workspace box only)"
    if quat is not None:
        R = quat_xyzw_to_rotmat(*[float(v) for v in quat])
        tips_z = float(z) + UP * float(R[2, 2])
    else:
        R, tips_z = None, float(z) - UP
    if tips_z >= sb.wall_top_z_m + tool.RIM_TIPS_CLEARANCE_M:
        return True, float("inf"), "fingertips above bin wall top"
    below_rim = sb.wall_top_z_m + 0.005 - tips_z
    along, across = r.gripper_wall_clearance_m(opening_mm, below_rim_m=below_rim, color=color)
    if R is None:
        mx = my = max(along, across)
    else:
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 2])))))
        if tilt > r.MAX_WALL_TILT_DEG:
            return False, -1.0, (f"tool tilted {tilt:.1f} deg from straight down with the fingertips under the bin's "
                                 f"rim (max {r.MAX_WALL_TILT_DEG:g} deg there)")
        side = max(UP, below_rim - UP) * math.sin(math.radians(tilt))
        mx = along * abs(float(R[0, 0])) + across * abs(float(R[0, 1])) + side
        my = along * abs(float(R[1, 0])) + across * abs(float(R[1, 1])) + side
    ok, reason = sb.contains_with_margin(x, y, mx, my)
    if not ok:
        return False, -1.0, reason
    return True, min(float(x) - (sb.x_min + mx), (sb.x_max - mx) - float(x), float(y) - (sb.y_min + my),
                     (sb.y_max - my) - float(y)), reason


def by_bottom_wall_check(r: FallbackPolicyRunner, x, y, z, opening_mm=None, quat=None, color=None):
    """_bin_wall_clearance as it was before the tilt's dip was counted (the first height-aware version, measured walls
    only): a part counted when its bottom ALONG THE TOOL AXIS was under the rim + 5 mm, the topmost level's reach at
    that height, the tilt's side offset up to it. (ok, margin, reason)."""
    sb = r.floor.source_bin
    ref = r._bin_wall_height_ref()
    assert sb is not None and ref is not None, "only for measured walls"
    if quat is not None:
        R = quat_xyzw_to_rotmat(*[float(v) for v in quat])
        tips_z = float(z) + UP * float(R[2, 2])
    else:
        R, tips_z = None, float(z) - UP
    if tips_z >= sb.wall_top_z_m + tool.RIM_TIPS_CLEARANCE_M:
        return True, float("inf"), "fingertips above bin wall top"
    below_rim = sb.wall_top_z_m + 0.005 - tips_z
    tilt = side = 0.0
    if R is not None:
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 2])))))
        if tilt > r.MAX_WALL_TILT_DEG:
            return False, -1.0, (f"tool tilted {tilt:.1f} deg from straight down with the fingertips under the "
                                 f"bin's rim (max {r.MAX_WALL_TILT_DEG:g} deg there)")
        side = max(UP, below_rim - UP) * math.sin(math.radians(tilt))
    levels = sorted({0.0, *(float(p[0]) for p in tool.TOOL_PARTS[1:] if float(p[0]) < below_rim)})
    open_half_m = 0.5 * (r.preopen_actual_mm(color) if opening_mm is None else float(opening_mm)) / 1000.0
    sin_t, cos_t = math.sin(math.radians(tilt)), math.cos(math.radians(tilt))
    least, fail = float("inf"), None
    for i, bottom in enumerate(levels):
        top = levels[i + 1] if i + 1 < len(levels) else below_rim
        along, across = r.gripper_wall_clearance_m(opening_mm, below_rim_m=top, color=color)
        if R is None:
            mx = my = max(along, across)
        else:
            mx = along * abs(float(R[0, 0])) + across * abs(float(R[0, 1])) + side
            my = along * abs(float(R[1, 0])) + across * abs(float(R[1, 1])) + side
        floor_z, rim_h = ref
        reach_along, reach_across, _ = tool.reach_below_m(top)
        low_z = (tips_z + bottom * cos_t - (open_half_m + reach_along + reach_across) * sin_t
                 - tool.FINGERTIP_UNCERTAINTY_M)
        h_floor = low_z - floor_z
        out = tuple(sb.wall_out_m(w, h_floor, rim_h) for w in BIN_WALL_NAMES)
        names = "/".join(p[3] for p in tool.TOOL_PARTS if abs(float(p[0]) - bottom) < 1e-12)
        where = (f" at the {names} ({bottom * 1000:.0f} mm above the tips, ~{h_floor * 1000:.0f} mm above the "
                 f"bin floor: walls {min(out) * 1000:.1f}-{max(out) * 1000:.1f} mm further out than at the floor)")
        lo_x, hi_x = (sb.x_min - out[0]) + mx, (sb.x_max + out[1]) - mx
        lo_y, hi_y = (sb.y_min - out[2]) + my, (sb.y_max + out[3]) - my
        slacks = (float(x) - lo_x, hi_x - float(x), float(y) - lo_y, hi_y - float(y))
        bad = [sl for sl in slacks if not sl >= 0.0]
        if not bad:
            least = min(least, min(slacks))
            continue
        worst_here = min(sl if math.isfinite(sl) else -float("inf") for sl in bad)
        if not (slacks[0] >= 0.0 and slacks[1] >= 0.0):
            why = f"x={float(x):.3f} m violates bin wall clearance [{lo_x:.3f}, {hi_x:.3f}]"
        else:
            why = f"y={float(y):.3f} m violates bin wall clearance [{lo_y:.3f}, {hi_y:.3f}]"
        if fail is None or worst_here < fail[0]:
            fail = (worst_here, why + where)
    if fail is not None:
        return False, -1.0, fail[1]
    return True, least, "inside bin with wall clearance"


def flat_walls(fc: FloorConfig) -> FloorConfig:
    """The same floor and the height-aware check's cut of the tool, but walls that don't slope (tan 0 at every
    height): the floor-level box with the tilt's dip counted."""
    sb = fc.source_bin
    return dataclasses.replace(fc, source_bin=dataclasses.replace(
        sb, wall_slopes=tuple((0.0, cap) for _tan, cap in sb.wall_slopes)))


def least_air_under_rim_m(x, y, z, quat, open_mm, count_below_z, lines, out_at, top_m=0.25) -> float:
    """Independent check in 3D that counts EVERY point of the tool whose base z is under count_below_z (the rim top:
    truly under the rim; or the rim + 5 mm), whatever its height along the tool axis: the least air (m) between those
    points and the walls. Every part (forgis.tool.TOOL_PARTS, the pink fingers tapered) is a box in the tool's frame
    from its lowest point up to top_m along the axis, the half opening + its reach along the closing direction (tool
    x), its half-width across (tool y); along its 4 corner lines (0.5 mm steps, plus where each line crosses
    count_below_z) the points under count_below_z, put in the base frame, are held against the 4 wall lines (floor
    level: x = a + s*y, y = a + s*x) moved out along their normals by out_at(name, z, x, y) (numpy arrays)."""
    R = quat_xyzw_to_rotmat(*[float(v) for v in quat])
    taper = (tool.PINK_TOP_OUTER_M - tool.PINK_TIP_OUTER_M) / tool.PINK_FINGER_LENGTH_M
    least = float("inf")

    def corner(hs, bottom, reach, half_w, sa, sc):
        r_along = tool.PINK_TIP_OUTER_M + taper * np.minimum(hs, tool.PINK_FINGER_LENGTH_M) if bottom == 0.0 \
            else np.full_like(hs, reach)
        local = np.vstack([sa * (open_mm / 2000.0 + r_along), np.full_like(hs, sc * half_w), UP - hs])
        return np.array([[x], [y], [z]]) + R @ local                        # tool frame: z down from the TCP

    for bottom, reach, half_w, _name in tool.TOOL_PARTS:
        hs0 = np.r_[np.arange(bottom, top_m, 0.0005), top_m]
        for sa in (-1, 1):
            for sc in (-1, 1):
                _cx, _cy, cz0 = corner(hs0, bottom, reach, half_w, sa, sc)
                # where this corner line crosses count_below_z (z is piecewise linear in h): either side of it
                za, zb = cz0[:-1] - count_below_z, cz0[1:] - count_below_z
                cross = za * zb < 0.0
                hc = hs0[:-1][cross] + (hs0[1:] - hs0[:-1])[cross] * za[cross] / (za - zb)[cross]
                hs = np.unique(np.r_[hs0, np.clip(np.r_[hc - 1e-9, hc + 1e-9], bottom, top_m)])
                cx, cy, cz = corner(hs, bottom, reach, half_w, sa, sc)
                under = cz < count_below_z
                if not under.any():
                    continue
                cx, cy, cz = cx[under], cy[under], cz[under]
                for name, (la, ls) in lines.items():
                    n = math.sqrt(1.0 + ls * ls)
                    if name == "x_min":
                        d = (cx - la - ls * cy) / n
                    elif name == "x_max":
                        d = (la + ls * cy - cx) / n
                    elif name == "y_min":
                        d = (cy - la - ls * cx) / n
                    else:
                        d = (la + ls * cx - cy) / n
                    least = min(least, float(np.min(d + out_at(name, cz, cx, cy))))
    return least


def real_walls_out_at(fc: FloorConfig):
    """out_at for the real bin (REAL): the turned floor-level wall lines moved out by tan(5 deg) * the height over the
    bin floor plane at that point, up to each wall's lowest touch (what touch_off.py rim measured)."""
    a, b, c = fc.plane_abc
    caps = {name: min(tt["contact_above_floor_mm"] for tt in w["touches"]) / 1000
            for name, w in REAL["source_bin"]["walls"].items()}

    def out_at(name, z_abs, cx, cy):
        return TAN5 * np.clip(z_abs - (a * cx + b * cy + c), 0.0, caps[name])

    return out_at


REAL_LINES = {k: tuple(v) for k, v in REAL["source_bin"]["wall_lines"].items()}


def least_air_m(x, y, z, quat, open_mm, wall_top, lines, out_at) -> float:
    """Independent check in 3D: the least air (m) between any part of the tool (TCP at x, y, z, orientation quat) and
    the walls. Every part (forgis.tool.TOOL_PARTS, the pink fingers tapered) is a box in the tool's frame from its
    lowest point up to 5 mm over the rim (along the tool axis, as the check counts them), the half opening + its reach
    along the closing direction (tool x), its half-width across (tool y); at every height (0.5 mm steps) its 4 corners,
    put in the base frame, are held against the 4 wall lines (floor level: x = a + s*y, y = a + s*x) moved out along
    their normals by out_at(name, corner_z, corner_x, corner_y) (numpy arrays): the wall at that corner's own height."""
    R = quat_xyzw_to_rotmat(*[float(v) for v in quat])
    tips = z + UP * float(R[2, 2])
    below = wall_top + 0.005 - tips
    if tips >= wall_top + tool.RIM_TIPS_CLEARANCE_M or below <= 0.0:
        return float("inf")
    taper = (tool.PINK_TOP_OUTER_M - tool.PINK_TIP_OUTER_M) / tool.PINK_FINGER_LENGTH_M
    least = float("inf")
    for bottom, reach, half_w, _name in tool.TOOL_PARTS:
        if bottom >= below:
            continue
        hs = np.unique(np.r_[np.arange(bottom, below, 0.0005), below])
        r_along = tool.PINK_TIP_OUTER_M + taper * np.minimum(hs, tool.PINK_FINGER_LENGTH_M) if bottom == 0.0 \
            else np.full_like(hs, reach)
        along = open_mm / 2000.0 + r_along
        for sa in (-1, 1):
            for sc in (-1, 1):
                local = np.vstack([sa * along, np.full_like(hs, sc * half_w), UP - hs])   # tool frame, z down
                cx, cy, cz = np.array([[x], [y], [z]]) + R @ local
                for name, (la, ls) in lines.items():
                    n = math.sqrt(1.0 + ls * ls)
                    if name == "x_min":
                        d = (cx - la - ls * cy) / n
                    elif name == "x_max":
                        d = (la + ls * cy - cx) / n
                    elif name == "y_min":
                        d = (cy - la - ls * cx) / n
                    else:
                        d = (la + ls * cx - cy) / n
                    least = min(least, float(np.min(d + out_at(name, cz, cx, cy))))
    return least


class WallSlopeModelTest(unittest.TestCase):
    """The wall-at-height model (parse_wall_slopes, BinFootprint.wall_out_m) on the real 2026-12-12 numbers."""

    def setUp(self):
        self.sb = load(REAL).source_bin
        self.walls = REAL["source_bin"]["walls"]

    def test_real_walls_parse(self):
        self.assertIsNotNone(self.sb.wall_slopes, self.sb.wall_slopes_note)
        self.assertEqual(self.sb.wall_slopes_note, "")
        caps = {"x_min": 0.1044, "x_max": 0.0972, "y_min": 0.0993, "y_max": 0.0984}   # each wall's lowest touch
        for name, (tan_out, cap) in zip(BIN_WALL_NAMES, self.sb.wall_slopes):
            self.assertAlmostEqual(cap, caps[name], places=9, msg=name)
            self.assertLessEqual(tan_out, TAN5 + 1e-12, name)                 # never more than draft_deg says
            self.assertGreater(tan_out, TAN5 * 0.99, name)                    # (the mm in the file are rounded)

    def test_wall_out_at_heights(self):
        sb = self.sb
        for name in BIN_WALL_NAMES:
            self.assertEqual(sb.wall_out_m(name, 0.0), 0.0)                    # the floor: the saved box itself
            self.assertEqual(sb.wall_out_m(name, -0.02), 0.0)                  # under the floor: no credit
            self.assertEqual(sb.wall_out_m(name, float("nan")), 0.0)
            self.assertAlmostEqual(sb.wall_out_m(name, 0.080), 0.080 * TAN5, delta=2e-5)   # ~7.0 mm at 80 mm
            tan_out, cap = sb.wall_slopes[BIN_WALL_NAMES.index(name)]
            top = sb.wall_out_m(name, cap)
            self.assertEqual(sb.wall_out_m(name, 0.5), top)                    # not extrapolated past the touches
            self.assertEqual(sb.wall_out_m(name, 0.5, rim_above_floor_m=0.05), tan_out * 0.05)   # nor the rim
            hs = np.linspace(-0.01, 0.2, 400)
            outs = [sb.wall_out_m(name, h) for h in hs]
            self.assertTrue(all(b >= a for a, b in zip(outs, outs[1:])), name)  # only ever out going up
        expect_mm = {"x_min": 9.13, "x_max": 8.50, "y_min": 8.69, "y_max": 8.61}   # at the lowest touch, 2026-12-12
        for name, mm in expect_mm.items():
            self.assertAlmostEqual(sb.wall_out_m(name, 1.0) * 1000, mm, delta=0.01, msg=name)

    def test_never_further_out_than_a_measured_touch(self):
        """At each touch's own contact height the height-aware wall (the saved box moved out) is no further out than
        the wall that touch measured (its floor line moved back out by its slope_in_mm) at the touch's place."""
        sb, lines = self.sb, REAL["source_bin"]["wall_lines"]
        for name in BIN_WALL_NAMES:
            a, s = lines[name]
            for tt in self.walls[name]["touches"]:
                h = tt["contact_above_floor_mm"] / 1000
                out = sb.wall_out_m(name, h)
                self.assertLessEqual(out, tt["slope_in_mm"] / 1000 + 1e-12, name)
                x_t, y_t = tt["tcp"][:2]
                if name == "x_min":
                    self.assertGreaterEqual(sb.x_min - out, a + s * y_t - tt["slope_in_mm"] / 1000)
                elif name == "x_max":
                    self.assertLessEqual(sb.x_max + out, a + s * y_t + tt["slope_in_mm"] / 1000)
                elif name == "y_min":
                    self.assertGreaterEqual(sb.y_min - out, a + s * x_t - tt["slope_in_mm"] / 1000)
                else:
                    self.assertLessEqual(sb.y_max + out, a + s * x_t + tt["slope_in_mm"] / 1000)

    def test_a_slope_steeper_than_draft_deg_is_capped(self):
        sb = copy.deepcopy(REAL["source_bin"])
        sb["walls"]["x_min"]["touches"][0]["slope_in_mm"] = 30.0             # 16 deg: junk, or a typo
        slopes, note = parse_wall_slopes(sb)
        self.assertEqual(note, "")
        self.assertLessEqual(slopes[0][0], TAN5 + 1e-12)
        sb["draft_deg"] = 2.0                                                 # a smaller assumed draft wins too
        slopes, _ = parse_wall_slopes(sb)
        self.assertTrue(all(tan_out <= math.tan(math.radians(2.0)) + 1e-12 for tan_out, _ in slopes))

    def test_live_floor_json_walls_obey_the_model(self):
        """config/floor.json as it is now (whenever rim last ran): if it has walls, they parse, and the model never
        puts a wall further out than one of its touches or past its lowest touch."""
        p = ROOT / "config" / "floor.json"
        if not p.is_file():
            self.skipTest("no config/floor.json")
        data = json.loads(p.read_text(encoding="utf-8"))
        sbd = data.get("source_bin")
        if not isinstance(sbd, dict) or "walls" not in sbd:
            self.skipTest("config/floor.json has no source_bin.walls")
        sb = FloorConfig.load(p).source_bin
        self.assertIsNotNone(sb.wall_slopes, sb.wall_slopes_note)
        for name in BIN_WALL_NAMES:
            touches = sbd["walls"][name]["touches"]
            cap = min(tt["contact_above_floor_mm"] for tt in touches) / 1000
            for tt in touches:
                self.assertLessEqual(sb.wall_out_m(name, tt["contact_above_floor_mm"] / 1000),
                                     tt["slope_in_mm"] / 1000 + 1e-12)
            self.assertEqual(sb.wall_out_m(name, cap + 0.05), sb.wall_out_m(name, cap))
            self.assertLess(sb.wall_out_m(name, 1.0), 0.020)                   # sanity: a few mm, not cm


class RealBinCheckTest(unittest.TestCase):
    """The check itself on the real bin."""

    def setUp(self):
        self.fc = load(REAL)
        self.sb = self.fc.source_bin
        self.cy = 0.5 * (self.sb.y_min + self.sb.y_max)

    def test_diagonal_mid_bin_refused_for_no_physical_reason_is_now_accepted(self):
        """Stanley's case: an RS PRO (pre-open 60.5 mm) lying diagonally in the middle of the bin, the claw closing
        across it at 139 deg (its long side at 49 deg), at 108 mm from x_min the floor-level box refused it with the
        twin's 64 mm outer fingers (it needed 112 mm; with the measured 58 it needs 107.7, so 108 passes it now), and
        at 2 mm closer to x_min than whatever that box needs (whatever OUTER_FINGERS_FROM_AXIS_M is);
        every part of the gripper has >= 20 mm of air from the measured walls at its own height (independent 3D corner
        check against the turned wall lines, the 5 deg slope only up to each wall's lowest touch): accepted now."""
        new, old = runner(self.fc), runner(without_walls(self.fc))
        q = level_quat(139.0)
        R = quat_xyzw_to_rotmat(*q)
        tips = self.fc.z_at(self.sb.x_min + 0.108, self.cy) - 0.005
        along, across = old.gripper_wall_clearance_m(60.5, below_rim_m=self.sb.wall_top_z_m + 0.005 - tips)
        x_needed = along * abs(float(R[0, 0])) + across * abs(float(R[0, 1]))   # what the floor-level box needs
        for from_x_min in [d for d in (0.108, x_needed - 0.002) if d < x_needed]:   # 108 mm: while the box
            # refuses it there (it did with the twin's 64 mm outer fingers: 112 mm; not with the measured 58: 107.7)
            x, y = self.sb.x_min + from_x_min, self.cy
            gz = self.fc.z_at(x, y) - 0.005 + UP   # closed tips 5 mm under the floor plane: lower than the calibrated
            with self.subTest(from_x_min=from_x_min):   # RS PRO grasp puts them (-4.5 mm, open tips at mid-block)
                ok_old, _m, why_old = old_wall_check(old, x, y, gz, quat=q, color="blue")
                self.assertFalse(ok_old, "the floor-level box refused it")
                self.assertIn("x=", why_old)
                self.assertFalse(old.check_bin_wall_clearance(x, y, gz, quat=q, color="blue")[0])
                ok, why = new.check_bin_wall_clearance(x, y, gz, quat=q, color="blue")
                self.assertTrue(ok, why)
                floor_z = max(self.fc.z_at(bx, by) for bx in (self.sb.x_min, self.sb.x_max)
                              for by in (self.sb.y_min, self.sb.y_max))
                caps = dict(zip(BIN_WALL_NAMES, (c for _t, c in self.sb.wall_slopes)))
                air = least_air_m(x, y, gz, q, 60.5, self.sb.wall_top_z_m,
                                  {k: tuple(v) for k, v in REAL["source_bin"]["wall_lines"].items()},
                                  lambda name, z_abs, cx, cy: TAN5 * np.minimum(np.maximum(z_abs - floor_z, 0.0),
                                                                                caps[name]))
                self.assertGreaterEqual(air, new.finger_pad_margin_m)

    def test_outer_fingers_too_close_at_their_height_still_refused(self):
        """Closing straight at a wall, the 2F-140's outer fingers (OUTER_FINGERS_FROM_AXIS_M beyond the half
        opening) 1 mm short of finger_pad_margin_m from the wall even placed where its farthest-out touch measured
        it: refused, for every wall and margin, and with no margin at all when they would be 1 mm into it."""
        for pad in (0.020, 0.010, 0.0):
            r = runner(self.fc, pad)
            for color, open_mm in (("blue", 60.5), ("beige", 54.9)):
                self.assertAlmostEqual(r.preopen_actual_mm(color), open_mm, places=6)
                reach = open_mm / 2000 + tool.OUTER_FINGERS_FROM_AXIS_M + pad - 0.001
                for name in BIN_WALL_NAMES:
                    most_out = max(tt["slope_in_mm"] for tt in REAL["source_bin"]["walls"][name]["touches"]) / 1000
                    if name == "x_min":
                        x, y, yaw = self.sb.x_min - most_out + reach, self.cy, 0.0
                    elif name == "x_max":
                        x, y, yaw = self.sb.x_max + most_out - reach, self.cy, 0.0
                    elif name == "y_min":
                        x, y, yaw = 0.5 * (self.sb.x_min + self.sb.x_max), self.sb.y_min - most_out + reach, 90.0
                    else:
                        x, y, yaw = 0.5 * (self.sb.x_min + self.sb.x_max), self.sb.y_max + most_out - reach, 90.0
                    gz = r.safe_grasp_z_m(x, y, color=color)
                    with self.subTest(pad=pad, color=color, wall=name):
                        ok, m, why = r._wall_clearance_margin_m(x, y, gz, quat=level_quat(yaw), color=color)
                        self.assertFalse(ok)
                        self.assertEqual(m, -1.0)
                        self.assertIn("outer fingers", why)
                        self.assertFalse(r.check_bin_wall_clearance(x, y, gz, quat=level_quat(yaw), color=color)[0])

    def test_tilt_only_takes_margin_away(self):
        r = runner(self.fc)
        x, y = self.sb.x_min + 0.115, self.cy
        gz = r.safe_grasp_z_m(x, y, color="blue")
        ok0, m0, _ = r._wall_clearance_margin_m(x, y, gz, quat=level_quat(90.0), color="blue")
        self.assertTrue(ok0)
        prev = m0
        for tilt in (2.0, 5.0, 10.0):
            ok, m, why = r._wall_clearance_margin_m(x, y, gz, quat=level_quat(90.0, tilt), color="blue")
            self.assertLessEqual(m, prev, tilt)
            prev = m
        ok, _m, why = r._wall_clearance_margin_m(x, y, gz, quat=level_quat(90.0, r.MAX_WALL_TILT_DEG + 1), color="blue")
        self.assertFalse(ok)
        self.assertIn("tilted", why)

    def test_new_check_never_refuses_what_the_floor_box_accepted(self):
        """The walls only move out going up, so with the same parts counted the height-aware check accepts
        everything the floor-level box did. Straight down it counts the same parts: it accepts all the box did, and
        with flat walls it IS the box. Tilted it also counts the parts whose low side dips under the rim (the box
        never did): there the same cut against flat walls is never looser than the box, and the real walls never
        tighter than flat ones."""
        new, flat, old = runner(self.fc), runner(flat_walls(self.fc)), runner(without_walls(self.fc))
        rng = random.Random(7)
        sb = self.sb
        n_dip = 0
        for _ in range(3000):
            x, y = rng.uniform(sb.x_min - 0.01, sb.x_max + 0.01), rng.uniform(sb.y_min - 0.01, sb.y_max + 0.01)
            z = rng.uniform(-0.01, sb.wall_top_z_m + 0.06)
            tilted = rng.random() < 0.6
            if tilted:
                q = level_quat(rng.uniform(0, 180), rng.uniform(0.2, 11), rng.uniform(0, 360))
            else:
                q = None if rng.random() < 0.25 else level_quat(rng.uniform(0, 180))
            ok_old, m_old, _ = old_wall_check(old, x, y, z, quat=q)
            ok_flat, m_flat, _ = flat._wall_clearance_margin_m(x, y, z, quat=q)
            ok_new, m_new, _ = new._wall_clearance_margin_m(x, y, z, quat=q)
            if ok_flat:
                self.assertTrue(ok_new, (x, y, z, q))
                self.assertGreaterEqual(m_new, m_flat - 1e-12)
                self.assertTrue(ok_old, (x, y, z, q))
                self.assertLessEqual(m_flat, m_old + 1e-12)
            if not tilted:
                self.assertEqual((ok_flat, m_flat), (ok_old, m_old), (x, y, z, q))
                if ok_old:
                    self.assertTrue(ok_new, (x, y, z, q))
                    self.assertGreaterEqual(m_new, m_old - 1e-12)
            else:
                n_dip += ok_old and not ok_flat
        self.assertGreater(n_dip, 0, "tilted, some poses the box accepted are refused for a part dipping under")

    def test_straight_down_unchanged_by_counting_the_dip(self):
        """Straight down nothing dips: exactly the first height-aware check's answers (ok, margin, reason) at both
        margins, any opening, colour and height. Tilted, never looser than it, and stricter somewhere."""
        sb = self.sb
        for pad in (0.020, 0.010):
            r = runner(self.fc, pad)
            rng = random.Random(5)
            n_straight = n_stricter = 0
            for _ in range(2500):
                x, y = rng.uniform(sb.x_min - 0.01, sb.x_max + 0.01), rng.uniform(sb.y_min - 0.01, sb.y_max + 0.01)
                z = rng.uniform(-0.01, sb.wall_top_z_m + 0.06)
                tilted = rng.random() < 0.5
                if tilted:
                    q = level_quat(rng.uniform(0, 180), rng.uniform(0.2, 10), rng.uniform(0, 360))
                else:
                    q = None if rng.random() < 0.25 else level_quat(rng.uniform(0, 180))
                op = None if rng.random() < 0.5 else rng.uniform(20.0, 80.0)
                color = rng.choice((None, "blue", "beige"))
                got = r._wall_clearance_margin_m(x, y, z, opening_mm=op, quat=q, color=color)
                want = by_bottom_wall_check(r, x, y, z, opening_mm=op, quat=q, color=color)
                self.assertEqual(r.check_bin_wall_clearance(x, y, z, op, q, color=color), (got[0], got[2]))
                if not tilted:
                    n_straight += 1
                    self.assertEqual(got, want, (x, y, z, q, op, color))
                elif got[0]:
                    self.assertTrue(want[0], (x, y, z, q, op, color))
                    self.assertLessEqual(got[1], want[1] + 1e-12)
                else:
                    n_stricter += want[0]
            self.assertGreater(n_straight, 1000)
            self.assertGreater(n_stricter, 0)

    def test_tilted_outer_fingers_dipping_under_the_rim_count(self):
        """The safety review's repro (2026-12-13): tilted 7.4 and 5.4 deg, the 2F-140's outer fingers' bottom
        along the tool axis (80 mm over the tips) over the rim + 5 mm (75 and 77 mm over the tips), so the first
        height-aware check left them out, while their low side dips (half the opening + reach + half-width) *
        sin(tilt), 10-14 mm, under their height on the axis: under the rim. With 10 mm of margin it accepted both,
        the outer fingers past the wall (twin's 64 mm) or ~1-2 mm from it (measured 58); the old floor box's 8-9 mm
        hid it. They count now, at their lowest point: refused, as the 3D check of every point under the rim says."""
        r = runner(self.fc, 0.010)
        wall_top = self.sb.wall_top_z_m
        for x, y, z, q in ((0.2316, 0.5035, 0.0618, [0.698, 0.7131, 0.0259, -0.0593]),
                           (0.3064, 0.6736, 0.0599, [0.7923, -0.6082, 0.0259, 0.0397])):
            with self.subTest(x=x, y=y):
                R = quat_xyzw_to_rotmat(*q)
                tips = z + UP * float(R[2, 2])
                self.assertGreater(tool.OUTER_FINGERS_ABOVE_TIPS_M, wall_top + 0.005 - tips)   # over the rim + 5 mm
                a, c, h = 0.0605 / 2 + tool.OUTER_FINGERS_FROM_AXIS_M, 0.0137, tool.OUTER_FINGERS_ABOVE_TIPS_M
                low = min(z + float(R[2] @ np.array([sa * a, sc * c, UP - h])) for sa in (-1, 1) for sc in (-1, 1))
                self.assertLess(low, wall_top)                          # ... but their low side under the rim
                self.assertTrue(by_bottom_wall_check(r, x, y, z, opening_mm=60.5, quat=q)[0])    # was accepted
                ok, m, why = r._wall_clearance_margin_m(x, y, z, opening_mm=60.5, quat=q)
                self.assertFalse(ok)
                self.assertEqual(m, -1.0)
                self.assertIn("2F-140 outer fingers (80 mm above the tips, tilted under the rim", why)
                self.assertFalse(r.check_bin_wall_clearance(x, y, z, 60.5, q)[0])
                air = least_air_under_rim_m(x, y, z, q, 60.5, wall_top, REAL_LINES, real_walls_out_at(self.fc))
                self.assertLess(air, r.finger_pad_margin_m)             # rightly: less than the margin of air


class FallbackToFloorBoxTest(unittest.TestCase):
    """Missing or malformed walls: exactly the old floor-level check, never something looser."""

    def malformed(self):
        def edit(fn):
            d = copy.deepcopy(REAL)
            fn(d["source_bin"])
            return d

        def nan_touch(sb):
            sb["walls"]["y_min"]["touches"][1]["contact_above_floor_mm"] = float("nan")

        return {
            "no walls": edit(lambda sb: sb.pop("walls")),
            "walls not an object": edit(lambda sb: sb.__setitem__("walls", [1, 2])),
            "a wall missing": edit(lambda sb: sb["walls"].pop("x_max")),
            "one touch only": edit(lambda sb: sb["walls"]["y_max"]["touches"].pop()),
            "no draft_deg": edit(lambda sb: sb.pop("draft_deg")),
            "draft 12 deg": edit(lambda sb: sb.__setitem__("draft_deg", 12.0)),
            "draft a string": edit(lambda sb: sb.__setitem__("draft_deg", "5")),
            "contact height a string": edit(
                lambda sb: sb["walls"]["x_min"]["touches"][0].__setitem__("contact_above_floor_mm", "105")),
            "contact height NaN": edit(nan_touch),
            "contact height 0": edit(
                lambda sb: sb["walls"]["x_min"]["touches"][0].__setitem__("contact_above_floor_mm", 0.0)),
            "slope negative": edit(lambda sb: sb["walls"]["x_max"]["touches"][1].__setitem__("slope_in_mm", -1.0)),
            "slope missing": edit(lambda sb: sb["walls"]["x_max"]["touches"][1].pop("slope_in_mm")),
            "slope a bool": edit(lambda sb: sb["walls"]["x_max"]["touches"][1].__setitem__("slope_in_mm", True)),
            "touch not an object": edit(lambda sb: sb["walls"]["y_min"]["touches"].__setitem__(0, 9.0)),
        }

    def poses(self, sb, n=600, seed=3):
        rng = random.Random(seed)
        for _ in range(n):
            x, y = rng.uniform(sb.x_min - 0.01, sb.x_max + 0.01), rng.uniform(sb.y_min - 0.01, sb.y_max + 0.01)
            z = rng.uniform(-0.01, sb.wall_top_z_m + 0.06)
            q = None if rng.random() < 0.15 else level_quat(rng.uniform(0, 180), rng.uniform(0, 12))
            op = None if rng.random() < 0.5 else rng.uniform(20.0, 80.0)
            yield x, y, z, q, op

    def assert_same_as_old(self, fc):
        r = runner(fc)
        for x, y, z, q, op in self.poses(fc.source_bin):
            self.assertEqual(r._wall_clearance_margin_m(x, y, z, quat=q, opening_mm=op),
                             old_wall_check(r, x, y, z, quat=q, opening_mm=op))

    def test_malformed_walls_keep_the_floor_box(self):
        for label, data in self.malformed().items():
            with self.subTest(label):
                fc = load(data)
                self.assertNotEqual(fc.source.split(":")[0], "corrupt")         # the rest of floor.json still loads
                self.assertIsNone(fc.source_bin.wall_slopes)
                self.assertTrue(fc.source_bin.wall_slopes_note)
                self.assertEqual(fc.source_bin.x_min, REAL["source_bin"]["x_min"])
                self.assert_same_as_old(fc)

    def test_malformed_walls_warn(self):
        d = copy.deepcopy(REAL)
        d["source_bin"]["walls"].pop("y_min")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "floor.json"
            p.write_text(json.dumps(d), encoding="utf-8")
            with self.assertWarnsRegex(RuntimeWarning, "floor-level box"):
                FloorConfig.load(p)

    def test_walls_not_trusted_with_another_floor_or_fingertip_length(self):
        stale = copy.deepcopy(REAL)
        stale["bin_floor"]["measured"] = "2026-12-12 19:00:00 GMT"            # bin floor measured again after rim
        rim_older = copy.deepcopy(REAL)
        rim_older["source_bin"].pop("bin_floor_measured")                     # an older rim file, then the bin floor
        rim_older["bin_floor"]["measured"] = "2026-12-12 18:00:00 GMT"         # measured after it
        old_tips = copy.deepcopy(REAL)
        old_tips["source_bin"]["fingertip_from_tool0_m"] = 0.240              # rim made with TCP heights
        no_tips = copy.deepcopy(REAL)
        no_tips["source_bin"].pop("fingertip_from_tool0_m")
        no_rim_top = copy.deepcopy(REAL)
        no_rim_top["source_bin"].pop("wall_top_z_m")
        no_floor = copy.deepcopy(REAL)
        for k in ("plane_abc", "bin_floor_z_m", "bin_floor"):
            no_floor.pop(k)
        for label, data in (("stale", stale), ("rim older", rim_older), ("old tips", old_tips), ("no tips", no_tips),
                            ("no rim top", no_rim_top), ("no bin floor", no_floor)):
            with self.subTest(label):
                fc = load(data)
                self.assertIsNone(runner(fc)._bin_wall_height_ref())
                self.assert_same_as_old(fc)

    def test_bins_without_walls_in_the_other_suites_unchanged(self):
        """BinFootprint built in code (test_fingertips, test_workstream_d) has no walls: the old check exactly."""
        sb = BinFootprint(-0.34, 0.04, 0.56, 0.84, wall_top_z_m=0.1085, has_wall_top_z=True,
                          fingertip_from_tool0_m=tool.FINGERTIP_FROM_TOOL0_M)
        fc = FloorConfig(plane_abc=(0.0, 0.0, -0.0165), table_z_m=-0.019, source_bin=sb, source="floor.json",
                         has_bin_floor=True, has_plane_abc=True, has_bin_floor_z=True, has_table_z=True)
        self.assert_same_as_old(fc)


class MarginAgreesWithCheckTest(unittest.TestCase):
    def test_margin_and_check_agree_on_a_grid(self):
        fc = load(REAL)
        sb = fc.source_bin
        for pad in (0.020, 0.010):
            r = runner(fc, pad)
            n_ok = n_bad = 0
            for x in np.linspace(sb.x_min - 0.005, sb.x_max + 0.005, 9):
                for y in np.linspace(sb.y_min - 0.005, sb.y_max + 0.005, 9):
                    for tips_above in (-0.006, 0.02, 0.07, 0.11, 0.125):
                        z = fc.z_at(x, y) + tips_above + UP
                        for q in (None, level_quat(0), level_quat(30, 4), level_quat(90, 9), level_quat(139),
                                  level_quat(160, 12)):
                            for op in (None, 54.9):
                                ok, reason = r.check_bin_wall_clearance(x, y, z, opening_mm=op, quat=q)
                                ok_m, m, reason_m = r._wall_clearance_margin_m(x, y, z, opening_mm=op, quat=q)
                                self.assertEqual((ok, reason), (ok_m, reason_m))
                                if not ok:
                                    n_bad += 1
                                    self.assertEqual(m, -1.0)
                                    continue
                                n_ok += 1
                                self.assertGreaterEqual(m, 0.0)
                                if not math.isfinite(m):
                                    continue
                                # m is the least slack: m - 1 um in any direction stays accepted, m + 1 um in one
                                # of them is refused
                                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                                    s = max(0.0, m - 1e-6)
                                    self.assertTrue(r.check_bin_wall_clearance(x + dx * s, y + dy * s, z,
                                                                               opening_mm=op, quat=q)[0])
                                self.assertTrue(any(
                                    not r.check_bin_wall_clearance(x + dx * (m + 1e-6), y + dy * (m + 1e-6), z,
                                                                   opening_mm=op, quat=q)[0]
                                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))))
            self.assertGreater(n_ok, 100)
            self.assertGreater(n_bad, 100)


class TiltDipOracleTest(unittest.TestCase):
    """The real bin (REAL), tilted up to MAX_WALL_TILT_DEG, margins 10 and 20 mm: the last pose the check accepts
    toward a wall (bisected to 0.05 mm) leaves >= finger_pad_margin_m of air between the walls and EVERY point of the
    tool under the rim + 5 mm, so also every point truly under the rim, whatever its height along the tool axis
    (least_air_under_rim_m: the low side of a tilted part whose bottom along the axis is over the rim counts). The
    walls as touch_off.py rim measured them: the turned floor-level lines moved out by tan(5 deg) * the height over
    the bin floor plane, up to each wall's lowest touch."""

    def setUp(self):
        self.fc = load(REAL)
        self.sb = self.fc.source_bin
        self.out_at = real_walls_out_at(self.fc)

    def last_accepted(self, r, x0, y0, tx, ty, z, q, open_mm):
        """Bisect from (x0, y0) toward (tx, ty): the last accepted pose (None if not even (x0, y0) is)."""
        if not r.check_bin_wall_clearance(x0, y0, z, open_mm, q)[0]:
            return None
        lo, hi = 0.0, 1.0
        if r.check_bin_wall_clearance(tx, ty, z, open_mm, q)[0]:
            lo = hi
        else:
            while (hi - lo) * math.hypot(tx - x0, ty - y0) > 5e-5:
                mid = 0.5 * (lo + hi)
                if r.check_bin_wall_clearance(x0 + mid * (tx - x0), y0 + mid * (ty - y0), z, open_mm, q)[0]:
                    lo = mid
                else:
                    hi = mid
        return x0 + lo * (tx - x0), y0 + lo * (ty - y0)

    def assert_clear(self, r, x, y, z, q, open_mm, label):
        top = self.sb.wall_top_z_m
        air5 = least_air_under_rim_m(x, y, z, q, open_mm, top + 0.005, REAL_LINES, self.out_at)
        air0 = least_air_under_rim_m(x, y, z, q, open_mm, top, REAL_LINES, self.out_at)
        self.assertGreaterEqual(air0, 0.0, label)
        self.assertGreaterEqual(air5, r.finger_pad_margin_m - 1e-9, label)
        return min(air0, air5)

    def test_random_tilted_boundary_poses(self):
        sb = self.sb
        cx0, cy0 = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)
        for pad in (0.010, 0.020):
            r = runner(self.fc, pad)
            rng = random.Random(11 + int(pad * 1000))
            checked = 0
            for _ in range(150):
                z = rng.uniform(-0.02, 0.12)
                q = level_quat(rng.uniform(0, 360), rng.uniform(0.5, r.MAX_WALL_TILT_DEG), rng.uniform(0, 360))
                op = rng.choice((60.5, 54.9))
                th = rng.uniform(0, 2 * math.pi)
                end = self.last_accepted(r, cx0, cy0, cx0 + 0.3 * math.cos(th), cy0 + 0.3 * math.sin(th), z, q, op)
                if end is None:
                    continue
                checked += 1
                self.assert_clear(r, *end, z, q, op, (pad, end, z, q, op))
            self.assertGreater(checked, 100)

    def test_closing_at_each_wall_where_the_outer_fingers_cross_the_rim(self):
        """Closing straight at each wall (and at 45 deg), tilted 3-10 deg in 8 directions, the fingertips where the
        2F-140's outer fingers' bottom along the axis is from 8 mm under to 12 mm over the rim + 5 mm (where the first
        height-aware check missed their dip)."""
        sb = self.sb
        cx0, cy0 = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)
        targets = {"x_min": (sb.x_min - 0.05, cy0, 0.0), "x_max": (sb.x_max + 0.05, cy0, 0.0),
                   "y_min": (cx0, sb.y_min - 0.05, 90.0), "y_max": (cx0, sb.y_max + 0.05, 90.0)}
        for pad in (0.010, 0.020):
            r = runner(self.fc, pad)
            worst = float("inf")
            for wall, (tx, ty, yaw) in targets.items():
                for d_yaw in (0.0, 45.0):
                    for tilt in (3.0, 6.0, 10.0):
                        for toward in range(0, 360, 45):
                            q = level_quat(yaw + d_yaw, tilt, toward)
                            for over_mm in (-8, -3, 0, 2, 5, 8, 12):
                                below_rim = tool.OUTER_FINGERS_ABOVE_TIPS_M - over_mm / 1000
                                tips = sb.wall_top_z_m + 0.005 - below_rim
                                R = quat_xyzw_to_rotmat(*q)
                                z = tips - UP * float(R[2, 2])
                                end = self.last_accepted(r, cx0, cy0, tx, ty, z, q, 60.5)
                                if end is not None:
                                    worst = min(worst, self.assert_clear(r, *end, z, q, 60.5, (pad, wall, d_yaw,
                                                                                                tilt, toward, over_mm)))
            self.assertLess(worst, pad + 0.010)        # the sweep does reach the walls


class SyntheticBinOracleTest(unittest.TestCase):
    """A bin whose true walls are known (tests.test_touch_off's: floor 380 x 280 mm, 125 mm deep, walls sloping out
    0/3/5 deg), measured the way touch_off.py rim does (5 deg assumed, 2 mm inset). From the bin's centre toward a
    random point on a wall, the last pose the new check accepts (bisected to 0.05 mm: for one orientation and height
    the accepted set is a rectangle) leaves every part of the tool >= finger_pad_margin_m from the TRUE walls at every
    height, straight down or tilted up to MAX_WALL_TILT_DEG."""

    def floor(self, true_draft_deg: float) -> FloorConfig:
        fp = touch_off.bin_footprint([p[:3] for p in rim_touches()], wall_touches(draft_deg=true_draft_deg), TO_ABC)
        return load(floor_json(source_bin=fp))

    def test_last_accepted_pose_toward_a_wall_clears_the_true_walls(self):
        lines = {"x_min": (TO_BIN["x_min"], 0.0), "x_max": (TO_BIN["x_max"], 0.0),
                 "y_min": (TO_BIN["y_min"], 0.0), "y_max": (TO_BIN["y_max"], 0.0)}
        where = {"x_min": lambda cx, cy: (TO_BIN["x_min"], cy), "x_max": lambda cx, cy: (TO_BIN["x_max"], cy),
                 "y_min": lambda cx, cy: (cx, TO_BIN["y_min"]), "y_max": lambda cx, cy: (cx, TO_BIN["y_max"])}
        rng = random.Random(11)
        for true_draft in (0.0, 3.0, 5.0):
            fc = self.floor(true_draft)
            sb = fc.source_bin
            self.assertIsNotNone(sb.wall_slopes, sb.wall_slopes_note)
            tan_t = math.tan(math.radians(true_draft))
            cx0, cy0 = 0.5 * (sb.x_min + sb.x_max), 0.5 * (sb.y_min + sb.y_max)

            def out_at(name, z_abs, cx, cy, tan_t=tan_t):
                return tan_t * np.maximum(0.0, z_abs - zf(TO_ABC, *where[name](cx, cy)))

            for pad in (0.020, 0.010):
                new, old = runner(fc, pad), runner(without_walls(fc), pad)
                gained = checked = 0
                for _ in range(120):
                    yaw = rng.uniform(0.0, 180.0)
                    color = rng.choice(("blue", "beige"))
                    tilt = rng.choice((0.0, rng.uniform(0.0, new.MAX_WALL_TILT_DEG)))
                    q = level_quat(yaw, tilt, rng.uniform(0.0, 360.0))
                    z = fc.z_at(cx0, cy0) + rng.uniform(-0.006, 0.12) + UP     # one height along the whole ray
                    wall = rng.choice(BIN_WALL_NAMES)
                    tx, ty = rng.uniform(sb.x_min, sb.x_max), rng.uniform(sb.y_min, sb.y_max)
                    tx = {"x_min": sb.x_min - 0.01, "x_max": sb.x_max + 0.01}.get(wall, tx)
                    ty = {"y_min": sb.y_min - 0.01, "y_max": sb.y_max + 0.01}.get(wall, ty)

                    def at(f):
                        return cx0 + f * (tx - cx0), cy0 + f * (ty - cy0)

                    if not new.check_bin_wall_clearance(*at(0.0), z, quat=q, color=color)[0]:
                        continue
                    lo, hi = 0.0, 1.0
                    if new.check_bin_wall_clearance(*at(hi), z, quat=q, color=color)[0]:
                        lo = hi
                    else:
                        while (hi - lo) * math.hypot(tx - cx0, ty - cy0) > 5e-5:
                            mid = 0.5 * (lo + hi)
                            if new.check_bin_wall_clearance(*at(mid), z, quat=q, color=color)[0]:
                                lo = mid
                            else:
                                hi = mid
                    x, y = at(lo)
                    checked += 1
                    gained += not old.check_bin_wall_clearance(x, y, z, quat=q, color=color)[0]
                    air = least_air_m(x, y, z, q, new.preopen_actual_mm(color), sb.wall_top_z_m, lines, out_at)
                    self.assertGreaterEqual(air, pad - 1e-9, (true_draft, pad, x, y, z, yaw, tilt, color))
                    # and every point under the rim + 5 mm (vertically: a tilted part's low side too)
                    air5 = least_air_under_rim_m(x, y, z, q, new.preopen_actual_mm(color), sb.wall_top_z_m + 0.005,
                                                 lines, out_at)
                    self.assertGreaterEqual(air5, pad - 1e-9, (true_draft, pad, x, y, z, yaw, tilt, color))
                self.assertGreater(checked, 60)
                if true_draft == 5.0:
                    self.assertGreater(gained, 10, "the height-aware walls accept poses the box refused")


if __name__ == "__main__":
    unittest.main()
