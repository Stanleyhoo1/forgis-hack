"""cam1 inspection at 0.20 m: show the held block's tip-end face to cam1 (the fixed camera), photograph it, score it.

    from forgis.cam1_inspect import present_and_inspect
    res = present_and_inspect(cell, "black", face="closed", ask=input)   # at source_above, a block in the gripper
    res["verdict"]                                    # 'pass' | 'defect' | 'no_model' | 'no_view'

WHAT MOVES (present_and_inspect): exactly what `scripts/cam1_present_test.py held-near --keep-block` does, through
that script's reviewed functions, imported unchanged: its preconditions (ready, not moving, fresh state, jogging off,
at source_above within 1 deg, wrist 3 cable guard, the cell's joint limits), its handover(keep_block=True) (the
gripper holds something: reading above fully closed + 8 mm, below a 66 mm opening; with an operator, then its
'clear' prompt), every path check (forgis.fk fence, cam1 keep-out, mount column, bin rim, self-clearance with the
gripper's real reading) on the line out AND the line back, all BEFORE anything is sent; then one move_j to the
'held-near' pose (the block face 0.20 m from cam1's lens) via its move_j_checked (re-reads the cell right before
sending, speed capped at its MAX_SPEED 0.15 rad/s), captures, the return path re-checked from where the arm really
is, and one move_j back to source_above. The gripper is never moved (the block stays in it).
CONFIRMATION: ask=input (or any prompt function) asks for a typed 'yes' after the checks and 'clear' before the
motion. ask=None moves with no prompt and is refused unless confirmed=True: an automated caller must have its own
operator confirmation and someone at the e-stop.
STOPS: should_stop(), the cell monitor's STOP latch (FORGIS_STOP_LATCH, default ~/.forgis/stop_latch, written by
forgis/monitor/controls.py on every STOP: newer than latch_since, default this call's start) and a ResilientCell's
halt are polled before every move and capture: once one is set, nothing more is sent and Stopped is raised (a
BaseException, as pickrim_bench's RunAborted, so no `except Exception` retries it). A blocking move_j can't be
interrupted from here: the cell monitor's STOP / the e-stop stop the arm itself, and this function then sends nothing
further. A camera read that raises (the cell / gateway) also ends the run with the arm at the presenting pose (the
reviewed "nothing further sent" rule: the link just failed); an empty or undecodable frame is only a bad shot.

WHAT CAM1 SEES: the held block's face at the TIP ENDS (the face that lay on the bin floor when it was picked from
above: the opposite of the face cam2 saw on top), the two pink tips at its ends (above and below it in the upright
image: the jaw axis is about vertical), the gripper's black body behind it. The other face is never visible.

FACE AND GRIP come from the caller (face: the face toward cam1, i.e. NOT the one cam2 saw on top; grip: 'length',
what the handover and the pick always do). The image only checks them: a face given as 'closed' that shows metal, or
metal running across the jaw axis for a 'length' grip -> 'no_view'. A face given as 'open' that shows no metal is
scored (missing metal is a defect). With face=None the image decides (less reliable: a defect can flip it).

POSE: the model is fitted and used at the held-near pose only (every joint within 1 deg of it); frames from any
other pose -> 'no_model'. One lighting setup: a shot whose plastic is much brighter / darker than the fitted good
shots' (a torch, daylight) -> rejected. The camera's exposure should be fixed for cam1 captures.

RECTIFICATION (inspect_frames): the two pink pads are searched for near where cam1.json + forgis.fk put the tips at
the presenting pose: each pad's inner edge within 12 mm of its projected tip (the real offsets are 3-7 mm; a frame
grabbed while moving or a stale one is ~20 mm off), blob areas 40-320 mm^2 of similar size (a hand's skin passes the
pink test in small blobs). Their inner edges (where they touch the block) define the jaw axis and the crop's centre;
they must be 33-66 mm apart (an RS PRO block holds them ~46 mm apart at its waist, a WTN 4 ~41: an empty gripper
closes them) and agree with the gripper's opening, which must be given and at least 20 mm (MIN_OPENING_MM: the beige
WTN 4 grips at 25-28.5 mm, blue / black at 38-40; fully closed on nothing reads 0). The crop is 96 mm across x
72 mm along the jaw at 2 px/mm, the scale from the projection at that pose (anisotropic: along / across the jaw);
pixels from outside the frame are marked and never scored. A shot is rejected ('no_view' for it) if the pads aren't
found as above, if it is blurred (sharpness far below the other shots') or displaced versus them, or (with a model)
if its pads are > 4 mm from the fitted good shots' offset to the projection or its plastic's brightness is off theirs
by more than max(10 grey levels, 40 %).

THE BLOCK IN THE CROP: hand-placed blocks sit up to ~12 mm off the pads' axis across the jaw (the blue one of 083313
by ~10 mm). Its centre across: blue / beige from their colour's extent (largest component), black from its busbar
(at the RS PRO face's centre). Templates are anchored on that centre and every shot is aligned to the template
(the better 180-degree turn, +-3 deg, +-12 mm across / +-2 mm along the jaw), so the scored regions are the block's:
the face rectangle (60 x 46.5 mm RS PRO, 40.7 x 40.9 WTN 4, 3 mm inset) for appearance, its middle 28 mm across for
metal. The busy room beside the gripper is outside both. Pink pads are never scored.

SCORING, like forgis/defect.py (templates fitted on GOOD blocks only; defects are only ever scored), per colour + face
+ grip at 1 px/mm on 6 mm cells:
  - appearance: grey (and saturation for blue / beige: black's is noise) normalised over the face between the pads
    (+-18 mm along: next to the pads the finger and the block's ends change with its offset), the two worst cells'
    z vs the template's std;
  - metal: the cells where the good blocks have metal ('needed': >= 3 template px of it and >= 25 % of their busiest
    cell, so blue's two short bars both count); in each, the share of the good blocks' metal pixels this shot has
    metal at (+-1 mm); the score is the worst cell's LOSS (1 - share), / tau (a whole cell gone = 1 / tau);
  - missing (absolute, no tau): that loss / 0.7: a needed cell keeping under 30 % of its metal -> a missing clamp,
    screw, busbar or bar scores >= 1.0 whatever tau is;
  Metal: bright (above a threshold from the core's own brightness: clip(0.6 x p99.5, median + 45 / at least 70, 200),
  so an exposure change moves it with the image) and colourless (S < 70; blue: under half its plastic's S).
  - outline (blue / beige only): the good blocks' outline (their mean silhouette's boundary +-2 mm, inside the face
    rectangle + 3 mm): per cell |block-ness (the colour's largest component, holes filled) - the template's|, the
    worst cell. Not for black: black on the black gripper and the dark room has no usable outline (black 2's broken
    outline is cam2's to find). A fit whose outline tau leaves no reachable ratio >= 1 turns it off and says so.
Appearance, metal and outline are ratios to their tau (leave-one-block-out on the good shots x 1.3, floors);
score = max(appearance, metal, missing, outline); >= 1.0 -> defect. The verdict uses the median score of the valid
shots; fewer than 2 valid shots -> 'no_view'; no model for the colour + face + grip -> 'no_model' (never 'pass').
fit() refuses an open-face key whose metal channels could not reach 1.0 even with all the metal gone, and any key whose
leave-one-out scores a held-out GOOD shot 'missing' >= 1.0 (absolute, no tau: a good block would be called a defect).

Model: data/inspector/cam1_model.json (env FORGIS_CAM1_MODEL overrides). Data: data/inspector/cam1/<label>/<stamp>/
cam1_*.jpg + meta.json, label <colour>_<good|defect>_<id>_<face> as tests/data/blocks_real. scripts/cam1_inspect.py
collects, fits, evaluates and shows them.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "data" / "inspector" / "cam1_model.json"
DATA_DIR = ROOT / "data" / "inspector" / "cam1"
PRESENT_SCRIPT = ROOT / "scripts" / "cam1_present_test.py"
MODEL_VERSION = 2

STEP = "held-near"              # cam1_present_test's 0.20 m presenting pose
POSE_TOL_DEG = 1.0              # frames count as held-near if every joint is this close to it
COLOURS = ("blue", "black", "beige")
FACES = ("open", "closed")
GRIPS = ("length", "height")    # which block side the jaws close across; the handover and the pick: 'length'
BLOCK_FACE_MM = {"blue": (46.5, 60.0), "black": (46.5, 60.0), "beige": (40.9, 40.7)}  # (across, along the jaw)

# ----- the canonical crop and the templates
CANON_W_MM = 96                 # across the jaw (X): the block +-23.25 mm, up to +-12 mm off the pads' axis, + margin
CANON_H_MM = 72                 # along the jaw (Y), centred between the pads' inner edges
CANON_PPM = 2.0                 # crop px per mm -> 192 x 144
TPL_PPM = 1.0                   # template px per mm -> 96 x 72
CELL_PX = 6                     # template cell (6 mm) -> 16 x 12 cells
MIN_CELL_COVER = 0.3            # a cell counts if at least this much of it is valid
SHIFT_ACROSS_MM = 12            # alignment search: across the jaw +-12 mm (a hand-placed block sits off the pads'
SHIFT_ALONG_MM = 2              # axis: the blue one of 083313 by ~10 mm), along it +-2 mm (the pads hold it there),
ROTS_DEG = (-3.0, 0.0, 3.0)     # +-3 deg; coarse 2 mm steps, then +-1 mm round the best
RECT_INSET_MM = 3.0             # the face rectangle (appearance) inset from the block's edges
METAL_ZONE_HALF_X_MM = 14.0     # block metal lies within this of the block's centre (RS PRO clamps: +8.5 mm)
METAL_BAND_HALF_X_MM = 40.0     # the metal plane's extent in the crop (only the template's zone is ever scored)
NORM_STD_FLOOR = 8.0            # grey levels (as forgis/defect.py)
TPL_STD_FLOOR = 0.35            # normalised units (as forgis/defect.py)
NEED_MIN_PX = 3                 # a template cell needs metal if its good blocks have >= 3 metal px (mm^2) there ...
NEED_REL = 0.25                 # ... and >= 25 % of their busiest cell's
PRESENT_MIN = 0.3               # 'missing': a needed cell with metal at under 30 % of the good blocks' metal pixels
PRESENT_DILATE_PX = 1           # ... counting this shot's metal +-1 mm (alignment slop)
MIN_BODY_FRAC = 0.6             # at least this much of the face rectangle must be visible (not pink / off-frame)
APPEAR_HALF_ALONG_MM = 18.0     # appearance: the face between the pads only (+-18 mm along the jaw)
PINK_MARGIN_PX = 3              # template px round the pink pads (theirs or the shot's) never scored

# ----- pads and shot checks
PAD_AREA_MM2 = (40.0, 320.0)    # a pad's pink blob (face-plane mm^2): real 63-201 (a torch whitens the upper one)
PAD_AREA_RATIO_MIN = 0.3        # the smaller pad / the larger (real 0.39-0.89)
PAD_OFFSET_MAX_MM = 12.0        # each pad's inner edge within this of its projected tip (real 3-7 mm; stale 20)
PAD_CENTROID_OUT_MM = 10.0      # blob centroids sit up to this outward of the tips (the finger tapers away)
PAD_AXIS_MAX_DEG = 20.0         # the pads' axis within this of the projected jaw axis
PAD_SEP_RATIO = (0.75, 1.45)    # inner-edge separation / the gripper's opening (cell: 1.06-1.14; soft tips, blur)
SEP_RANGE_MM = (33.0, 66.0)     # inner-edge separation with a block between the tips (RS PRO ~46, WTN 4 ~41)
MIN_OPENING_MM = 20.0           # the gripper's opening: below this nothing (no block) is held. Real grips (2026-12-13):
                                # beige WTN 4 25.0-28.5 mm (pads 34.6-34.9 mm apart), blue / black 38-40; closed on
                                # nothing: 0. The pads' 33-66 mm separation stays the proof that a block is held.
PAD_BIAS_TOL_MM = 4.0           # a shot's pad offset this far from the fitted good shots': 'displaced'
BLUR_RATIO = 0.55               # sharper than this x the median of the shots, else 'blurred'
DISPLACED_MM = 3.0              # pad midpoint this far from the shots' median: 'displaced' (moving / stale frame)
LIGHT_TOL = (10.0, 0.4)         # a shot's plastic brightness within max(10 grey levels, 40 %) of the good shots'
CLOSED_MAX_METAL = 0.015        # a face given as 'closed' showing more metal than this (core fraction): 'no_view'
MIN_VALID_SHOTS = 2

# ----- scoring
TAU_MARGIN = 1.3
TAU_FLOOR = {"appearance": 1.5, "metal": 0.25, "outline": 0.8}   # metal: a needed cell losing >= 25 % of its metal
# appearance 1.5 (cam2's is 1.0): on the one held-near presentation, good shots with the block 8-10 mm further off the
# pads' axis than the fitted ones reach 0.98x a 1.0 floor (the finger and the room round the block change)
OUTLINE_WEIGHT = {"blue": 1.0, "beige": 1.0, "black": 0.0}   # black: no outline (see the module docstring)
MIN_GOOD_SHOTS = 3
MIN_GOOD_PRESENTATIONS = 2
DEFAULT_FACE = {"metal": 0.010, "edges": 0.08}   # before a fit: metal or edges above these -> open


class Stopped(BaseException):
    """should_stop() (or the cell's halt / STOP latch) became true: nothing further was sent. A BaseException like
    pickrim_bench's RunAborted, so no `except Exception` turns it into a retry. .moved: the arm had left source_above
    (it is at the presenting pose with the block: recover by hand / pendant, then go_home.py --pose source_above)."""

    def __init__(self, why: str, moved: bool):
        super().__init__(why)
        self.moved = moved


class ModelError(ValueError):
    """The model file can't be used (unreadable, not JSON, another version)."""


# ----- the cell monitor's STOP latch (forgis/monitor/controls.py writes it on every STOP) ------------------------------

def stop_latch_path() -> Path:
    """Where the cell monitor's STOP writes time.time() (its default; FORGIS_STOP_LATCH overrides, read now)."""
    return Path(os.environ.get("FORGIS_STOP_LATCH") or Path.home() / ".forgis" / "stop_latch")


def stop_latch_time() -> float | None:
    """The latch's time (its content: the monitor writes time.time(); else its mtime), None if there is none."""
    p = stop_latch_path()
    try:
        text = p.read_text().strip()
    except OSError:
        return None
    try:
        return float(text)
    except ValueError:
        try:
            return p.stat().st_mtime
        except OSError:
            return None


def latch_stop(since: float) -> Callable[[], bool]:
    """should_stop for a run that started at `since` (time.time()): true once a STOP newer than that was pressed."""
    def tripped() -> bool:
        t = stop_latch_time()
        return t is not None and t >= since
    return tripped


# ----- the reviewed presenting script, imported unchanged ------------------------------------------------------------

def cpt():
    """scripts/cam1_present_test.py as a module (the same object tests import as `cam1_present_test`)."""
    mod = sys.modules.get("cam1_present_test")
    if mod is None:
        spec = importlib.util.spec_from_file_location("cam1_present_test", PRESENT_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["cam1_present_test"] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop("cam1_present_test", None)
            raise
    return mod


_LIGHT: dict[str, Any] = {}


def _light_geo():
    """What cam1_present_test.expected_view reads from its Geometry: only cam1 (no meshes needed offline)."""
    if "geo" not in _LIGHT:
        _LIGHT["geo"] = SimpleNamespace(cam1=cpt().Cam1())
    return _LIGHT["geo"]


def held_near_q() -> np.ndarray:
    return np.radians(np.asarray(cpt().STEPS[STEP].joints_deg, dtype=float))


def pose_error_deg(q) -> float | None:
    """The largest joint difference (deg) between q and the held-near pose; None if q isn't 6 finite values."""
    try:
        qq = np.asarray(q, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if qq.shape != (6,) or not np.all(np.isfinite(qq)):
        return None
    return float(np.degrees(np.abs(qq - held_near_q())).max())


def at_held_near(q) -> bool:
    e = pose_error_deg(q)
    return e is not None and e <= POSE_TOL_DEG


def expected_view(q=None, size: tuple[int, int] = (1024, 768), opening_mm: float | None = None) -> dict:
    """cam1_present_test.expected_view at joint position q (default the held-near pose) for an upright image of
    `size`: tips, face quad, px/mm, pose uncertainty."""
    q = held_near_q() if q is None else np.asarray(q, dtype=float)
    return cpt().expected_view(_light_geo(), q, tuple(int(v) for v in size), opening_mm)


# ----- pads --------------------------------------------------------------------------------------------------------

def pink_mask(bgr: np.ndarray) -> np.ndarray:
    """The pink fingertips (the cam1 study's detector: hue >= 160 or <= 4, S > 100, V > 90). Skin passes it in
    places (~10 % of a hand's pixels): find_pads' area, size-ratio and position checks keep it out."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h >= 160) | (h <= 4)) & (s > 100) & (v > 90)


@dataclass
class Pads:
    ok: bool
    reason: str = ""
    top: tuple[float, float] | None = None          # the upper pad's inner edge (upright px)
    bottom: tuple[float, float] | None = None
    top_centroid: tuple[float, float] | None = None
    bottom_centroid: tuple[float, float] | None = None
    areas: tuple[int, int] | None = None
    centre: tuple[float, float] | None = None       # between the inner edges
    axis: tuple[float, float] | None = None         # unit vector, top -> bottom pad
    axis_deg: float | None = None                   # the jaw axis' tilt from the image vertical
    sep_px: float | None = None
    sep_mm: float | None = None
    offset_px: tuple[float, float] | None = None    # centre - the projected tips' midpoint
    offset_mm: tuple[float, float] | None = None    # the same in face-plane mm
    edge_err_mm: float | None = None                # the worse pad's inner edge from its projected tip (mm)

    def to_json(self) -> dict:
        out = {}
        for k, v in self.__dict__.items():
            if isinstance(v, tuple):
                v = [round(float(x), 2) for x in v]
            elif isinstance(v, float):
                v = round(v, 3)
            out[k] = v
        return out


def find_pads(upright: np.ndarray, view: dict, opening_mm: float | None) -> Pads:
    """The two pink pads near where the projection puts the tips (view: expected_view at the frame's size)."""
    tips = np.asarray(view["tips_px"], dtype=float)
    top_exp, bot_exp = (tips[0], tips[1]) if tips[0][1] <= tips[1][1] else (tips[1], tips[0])
    ppm = float(view["px_per_mm"])
    R = (PAD_OFFSET_MAX_MM + PAD_CENTROID_OUT_MM) * ppm
    h, w = upright.shape[:2]
    x0 = int(max(0, math.floor(min(top_exp[0], bot_exp[0]) - R - 40)))
    x1 = int(min(w, math.ceil(max(top_exp[0], bot_exp[0]) + R + 40)))
    y0 = int(max(0, math.floor(top_exp[1] - R - 40)))
    y1 = int(min(h, math.ceil(bot_exp[1] + R + 40)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return Pads(False, "the projected tips are outside the frame")
    m = pink_mask(upright[y0:y1, x0:x1]).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    a_lo, a_hi = (a * ppm * ppm for a in PAD_AREA_MM2)
    blobs = [k for k in range(1, n) if a_lo <= st[k, cv2.CC_STAT_AREA] <= a_hi]
    cen = cen + np.array([x0, y0])
    near_top = [k for k in blobs if np.linalg.norm(cen[k] - top_exp) <= R]
    near_bot = [k for k in blobs if np.linalg.norm(cen[k] - bot_exp) <= R]
    if not near_top or not near_bot:
        which = " and ".join(nm for nm, c in (("upper", near_top), ("lower", near_bot)) if not c)
        return Pads(False, f"no pink pad ({PAD_AREA_MM2[0]:g}-{PAD_AREA_MM2[1]:g} mm^2) within {R:.0f} px of where "
                           f"cam1.json + FK put the {which} tip")
    exp_vec = bot_exp - top_exp
    exp_len = float(np.linalg.norm(exp_vec))
    exp_mid = (top_exp + bot_exp) / 2
    best = None
    for a in near_top:
        for b in near_bot:
            if a == b:
                continue
            v = cen[b] - cen[a]
            if v[1] <= 0:
                continue
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(v @ exp_vec) / max(1e-9, np.linalg.norm(v) * exp_len)))))
            if ang > PAD_AXIS_MAX_DEG:
                continue
            aa, ab = st[a, cv2.CC_STAT_AREA], st[b, cv2.CC_STAT_AREA]
            if min(aa, ab) < PAD_AREA_RATIO_MIN * max(aa, ab):
                continue
            cost = float(np.linalg.norm(v - exp_vec) + 0.5 * np.linalg.norm((cen[a] + cen[b]) / 2 - exp_mid)
                         - 0.02 * math.sqrt(aa * ab))
            if best is None or cost < best[0]:
                best = (cost, a, b)
    if best is None:
        return Pads(False, f"pink blobs near the tips, but no pair of similar size (>= {PAD_AREA_RATIO_MIN:g}) along "
                           f"the jaw axis (within {PAD_AXIS_MAX_DEG:g} deg)")
    _, a, b = best
    u = cen[b] - cen[a]
    u = u / np.linalg.norm(u)
    edges = []
    for k, q in ((a, 95), (b, 5)):
        ys, xs = np.nonzero(lab == k)
        P = np.c_[xs + x0, ys + y0].astype(float)
        proj = (P - cen[k]) @ u
        edges.append(cen[k] + u * float(np.percentile(proj, q)))
    top, bot = edges
    sep_px = float(np.linalg.norm(bot - top))
    sep_mm = sep_px / ppm
    centre = (top + bot) / 2
    off = centre - exp_mid
    edge_err = max(float(np.linalg.norm(top - top_exp)), float(np.linalg.norm(bot - bot_exp))) / ppm
    pads = Pads(True, "", tuple(top), tuple(bot), tuple(cen[a]), tuple(cen[b]),
                (int(st[a, cv2.CC_STAT_AREA]), int(st[b, cv2.CC_STAT_AREA])), tuple(centre), tuple(u),
                math.degrees(math.atan2(-u[0], u[1])), sep_px, sep_mm, tuple(off), tuple(off / ppm), edge_err)
    if edge_err > PAD_OFFSET_MAX_MM:
        pads.ok = False
        pads.reason = (f"the pads are {edge_err:.1f} mm from where cam1.json + FK put the tips (max "
                       f"{PAD_OFFSET_MAX_MM:g}: a frame grabbed while moving, a stale one, or cam1 moved)")
    elif not SEP_RANGE_MM[0] <= sep_mm <= SEP_RANGE_MM[1]:
        pads.ok = False
        pads.reason = (f"the pads' inner edges are {sep_mm:.1f} mm apart: no block between them (a block holds them "
                       f"{SEP_RANGE_MM[0]:g}-{SEP_RANGE_MM[1]:g} mm apart)")
    elif opening_mm is not None and opening_mm > 5.0:
        r = sep_mm / float(opening_mm)
        if not PAD_SEP_RATIO[0] <= r <= PAD_SEP_RATIO[1]:
            pads.ok = False
            pads.reason = (f"the pads' inner edges are {sep_mm:.1f} mm apart, the gripper says {opening_mm:.1f} mm "
                           f"(ratio {r:.2f}, allowed {PAD_SEP_RATIO[0]}-{PAD_SEP_RATIO[1]})")
    return pads


# ----- rectification -----------------------------------------------------------------------------------------------

CANON_W = int(round(CANON_W_MM * CANON_PPM))
CANON_H = int(round(CANON_H_MM * CANON_PPM))
TPL_W = int(round(CANON_W_MM * TPL_PPM))
TPL_H = int(round(CANON_H_MM * TPL_PPM))


def canon_affine(pads: Pads, view: dict) -> np.ndarray:
    """2x3 affine: canonical crop px -> upright frame px (jaw axis vertical, top pad up; along / across scales from
    the projection's quad: 60 mm side along tool x = the jaw axis, 46.5 mm side across)."""
    ey = np.asarray(pads.axis, dtype=float)
    ex = np.array([ey[1], -ey[0]])
    k_along = float(view["long_side_px"]) / 60.0 / CANON_PPM
    k_across = float(view["short_side_px"]) / 46.5 / CANON_PPM
    cx, cy = pads.centre
    A = np.c_[ex * k_across, ey * k_along]
    return np.c_[A, np.array([cx, cy]) - A @ np.array([(CANON_W - 1) / 2.0, (CANON_H - 1) / 2.0])]


def rectify(upright: np.ndarray, pads: Pads, view: dict) -> np.ndarray:
    """The canonical 192 x 144 crop (BGR; outside the frame: edge pixels, see rectify_inside)."""
    M = canon_affine(pads, view)
    return cv2.warpAffine(upright, M, (CANON_W, CANON_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def rectify_inside(shape: tuple[int, ...], pads: Pads, view: dict) -> np.ndarray:
    """Which crop pixels come from inside the frame (bool)."""
    M = canon_affine(pads, view)
    ones = np.ones(shape[:2], np.float32)
    return cv2.warpAffine(ones, M, (CANON_W, CANON_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.99


def to_upright(frame: np.ndarray, raw: bool) -> np.ndarray:
    return cv2.rotate(frame, cv2.ROTATE_180) if raw else frame


def sharpness_hf(crop: np.ndarray) -> float:
    """Contrast-free sharpness of the crop's middle (the central 86 x 86 px): high-frequency / mid-frequency energy
    (blur, motion lowers it; lighting doesn't). On the cell's frames: 0.53-0.68 sharp, 0.35 the motion-blurred
    084200 shot 0."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = g.shape
    q = h // 5
    x0 = (w - h) // 2
    g = g[q:h - q, x0 + q:x0 + h - q]
    b = cv2.GaussianBlur(g, (0, 0), 1.5)
    hf = float(np.mean((g - b) ** 2))
    mf = float(np.mean((b - cv2.GaussianBlur(g, (0, 0), 4.0)) ** 2))
    return hf / max(mf, 1e-6)


SHARP_FLOOR = 0.40              # sharpness_hf below this: blurred whatever the other shots show


# ----- per-shot features (on the canonical crop) ---------------------------------------------------------------------

def _mm_grid(w: int, h: int, ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """(X, Y) in mm from the crop's centre for an h x w image at ppm (X across the jaw, Y along it)."""
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - (w - 1) / 2.0) / ppm, (yy - (h - 1) / 2.0) / ppm


def _half_along(sep_mm: float | None) -> float:
    return min(22.0, 0.45 * sep_mm) if sep_mm else 18.0


def core_window(sep_mm: float | None, x_mm: float = 0.0) -> np.ndarray:
    """The block's middle (its metal is there; no background): +-14 mm across round the block's centre x_mm, between
    the pads along the jaw. Crop resolution."""
    X, Y = _mm_grid(CANON_W, CANON_H, CANON_PPM)
    return (np.abs(X - x_mm) <= METAL_ZONE_HALF_X_MM) & (np.abs(Y) <= _half_along(sep_mm))


def metal_threshold(v: np.ndarray, ref: np.ndarray | None) -> float:
    """The brightness metal must exceed: 0.6 x the reference region's 99.5th percentile (it follows the light), at
    least the plastic's median + 45 (and 70), at most 200. A dim shot (x0.6) keeps its metal; a saturated one can
    only gain a little halo (fix cam1's exposure for captures)."""
    vals = v[ref] if ref is not None and ref.any() else v.ravel()
    lo = max(70.0, float(np.median(vals)) + 45.0)
    return float(np.clip(0.6 * np.percentile(vals, 99.5), lo, 200.0))


def metal_mask(hsv: np.ndarray, colour: str | None, ref: np.ndarray | None = None) -> np.ndarray:
    """Bright, colourless pixels (busbar, clamps, screws), brightness threshold from metal_threshold over ref.
    Colourless: S < 70; for blue (plastic S ~220) S < half the plastic's, so a thin bar blurred into the blue round
    it (S 60-100 at 0.25 m) still counts; beige S < 30 and brighter than 160."""
    s, v = hsv[..., 1], hsv[..., 2]
    thr = metal_threshold(v, ref)
    if colour == "beige":
        return (s < 30) & (v > max(thr, 160))
    s_max = 70.0
    if colour == "blue":
        sv = s[ref] if ref is not None and ref.any() else s.ravel()
        s_max = float(np.clip(0.5 * np.median(sv), 70.0, 120.0))
    return (s < s_max) & (v > thr)


def _fill_holes(m: np.ndarray) -> np.ndarray:
    """m with every region it encloses filled (the open face's metal inside the plastic)."""
    ff = np.pad(1 - m.astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 2)
    return ff[1:-1, 1:-1] != 2


def _largest(m: np.ndarray) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 1:
        return np.zeros(m.shape, bool)
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def block_mask(bgr: np.ndarray, colour: str | None, hsv: np.ndarray | None = None) -> np.ndarray:
    """'Block-ness' for the outline (blue / beige): the colour's pixels, closed, the largest component only (not a
    blue-lit window behind), holes filled. Black (or no colour): the dark pixels, which the gripper and the room
    behind also are: never used for scoring (no outline for black)."""
    from forgis.defect import colour_masks

    if colour == "black" or colour is None:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV) if hsv is None else hsv
        return (hsv[..., 2] <= 80) & (hsv[..., 1] <= 130)
    m = colour_masks(bgr)[colour]
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return _fill_holes(_largest(m > 0))


def colour_of(crop: np.ndarray, core: np.ndarray) -> tuple[str | None, dict]:
    """The block's colour from the core's plastic (non-metal) pixels: median hue / saturation / value. On the cell
    (2026-12-13): blue S ~218; black S 44-74, V 17-61 (a torch makes it bluish: hue ~115 but S stays low)."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    met = metal_mask(hsv, None, core)
    pl = core & ~met & ~pink_mask(crop)
    if np.count_nonzero(pl) < 50:
        return None, {"why": "too few plastic pixels"}
    h, s, v = (float(np.median(hsv[..., k][pl])) for k in range(3))
    info = {"h": h, "s": s, "v": v}
    if s >= 120 and 92 <= h <= 138:
        return "blue", info
    if 8 <= h <= 40 and 22 <= s <= 140 and v >= 100:
        return "beige", info
    if v <= 90 and s < 120:
        return "black", info
    return None, info


BUSBAR_MAX_W_MM = 5.0           # the busbar seen face-on is ~2 mm wide (a window or a lamp behind is wider)
BUSBAR_MIN_COVER = 0.6          # ... and bright over most of the middle rows (|Y| <= 7 mm, between the clamps)


def busbar_x_mm(crop: np.ndarray, colour: str | None, sep_mm: float | None) -> float | None:
    """The busbar's position across the jaw (mm), None if none: a run of columns (<= 5 mm wide) metal over >= 60 %
    of the middle rows, within 16 mm of the pads' axis; the nearest one to the axis."""
    X, Y = _mm_grid(CANON_W, CANON_H, CANON_PPM)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    rows = np.abs(Y[:, 0]) <= 7.0
    cols = np.abs(X[0]) <= 16.0
    met = metal_mask(hsv, colour, core_window(sep_mm, 0.0))
    cover = met[rows][:, cols].mean(axis=0)
    xs = X[0][cols]
    on = cover >= BUSBAR_MIN_COVER
    best = None
    i = 0
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(on) and on[j + 1]:
            j += 1
        if (j - i + 1) / CANON_PPM <= BUSBAR_MAX_W_MM:
            w = cover[i:j + 1]
            xc = float((xs[i:j + 1] * w).sum() / w.sum())
            if best is None or abs(xc) < abs(best):
                best = xc
        i = j + 1
    return best


def block_centre_mm(crop: np.ndarray, colour: str | None, sep_mm: float | None) -> tuple[float, str]:
    """The block's centre across the jaw (mm from the pads' axis) and how it was found: blue / beige from their
    colour's extent (largest component, the rows between the pads), black (or unknown) from its busbar (the metal in
    the middle rows, at the RS PRO face's centre); 0 (the pads' axis) if neither is found."""
    from forgis.defect import colour_masks

    X, Y = _mm_grid(CANON_W, CANON_H, CANON_PPM)
    rows = np.abs(Y) <= min(20.0, 0.4 * sep_mm) if sep_mm else np.abs(Y) <= 18.0
    if colour in ("blue", "beige"):
        m = colour_masks(crop)[colour] & ~pink_mask(crop)
        comp = _largest(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0)
        sel = comp & rows
        if np.count_nonzero(sel) < 200:
            return 0.0, f"pads' axis (too little {colour} between the pads)"
        lo, hi = (float(np.percentile(X[sel], p)) for p in (2, 98))
        width = BLOCK_FACE_MM[colour][0]
        if not 0.7 * width <= hi - lo <= 1.3 * width:
            return 0.0, f"pads' axis ({colour} extent {hi - lo:.0f} mm, not ~{width:g})"
        x, how = (lo + hi) / 2.0, f"{colour} extent {lo:.0f}..{hi:.0f} mm"
    else:
        x = busbar_x_mm(crop, colour, sep_mm)
        if x is None:
            return 0.0, "pads' axis (no busbar seen)"
        how = "busbar"
    if abs(x) > SHIFT_ACROSS_MM:
        return float(np.clip(x, -SHIFT_ACROSS_MM, SHIFT_ACROSS_MM)), how + f" ({x:.1f} mm, clipped)"
    return x, how


def core_metal(hsv: np.ndarray, colour: str | None, core: np.ndarray) -> np.ndarray:
    """The block's metal: metal_mask inside the core window (centred on the block, so its busbar and clamps are
    inside it wherever the block sits; what crosses the window's edge is clipped, never dropped)."""
    return metal_mask(hsv, colour, core) & core


def face_features(crop: np.ndarray, core: np.ndarray, colour: str | None) -> np.ndarray:
    """[metal fraction, edge density] in the core window."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    met = core_metal(hsv, colour, core)
    grey = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    edges = cv2.Canny(grey, 60, 150) > 0
    n = float(max(1, np.count_nonzero(core)))
    return np.array([np.count_nonzero(met) / n, np.count_nonzero(edges & core) / n], np.float32)


def metal_axis(crop: np.ndarray, core: np.ndarray, colour: str | None) -> tuple[float | None, float]:
    """The metal's long axis in the core (deg from the jaw axis, 0 = along it) and its elongation (sqrt of the
    eigenvalue ratio); None if there's too little metal or no clear axis."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ys, xs = np.nonzero(core_metal(hsv, colour, core))
    if len(xs) < 20:
        return None, 0.0
    P = np.c_[xs, ys].astype(float)
    ev, vec = np.linalg.eigh(np.cov((P - P.mean(axis=0)).T))
    elong = math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))
    if elong < 1.6:
        return None, elong
    e = vec[:, 1]
    return abs(math.degrees(math.atan2(abs(e[0]), abs(e[1])))), elong


def check_grip(grip: str, axis_deg: float | None) -> str | None:
    """None if the image agrees with the grip given (or can't tell), else why not. The busbar and clamps run along
    the block's length: along the jaw axis for the 'length' grip."""
    if axis_deg is None:
        return None
    if grip == "length" and axis_deg >= 60.0:
        return f"the metal runs across the jaw axis ({axis_deg:.0f} deg): not held by its length as given"
    if grip == "height" and axis_deg <= 30.0:
        return f"the metal runs along the jaw axis ({axis_deg:.0f} deg): not held by its height as given"
    return None


# ----- templates ---------------------------------------------------------------------------------------------------

def _cells(a: np.ndarray) -> np.ndarray:
    nh, nw = a.shape[0] // CELL_PX, a.shape[1] // CELL_PX
    return a[: nh * CELL_PX, : nw * CELL_PX].reshape(nh, CELL_PX, nw, CELL_PX).mean(axis=(1, 3))


def _cells_sum(a: np.ndarray) -> np.ndarray:
    return _cells(a.astype(np.float32)) * (CELL_PX * CELL_PX)


def _grow(m: np.ndarray, px: int) -> np.ndarray:
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0 if px > 0 else m


BORDER_PX = 2                   # template px next to the crop's edge are never scored
_REGION = np.zeros((TPL_H, TPL_W), bool)
_REGION[BORDER_PX:-BORDER_PX, BORDER_PX:-BORDER_PX] = True
_TX, _TY = _mm_grid(TPL_W, TPL_H, TPL_PPM)


def face_rect(colour: str, extra_mm: float = -RECT_INSET_MM, along_max_mm: float | None = None) -> np.ndarray:
    """The block's face in template coordinates (centred: templates are anchored on the block's centre), grown by
    extra_mm (negative: inset), along the jaw at most along_max_mm from the centre."""
    w, l = BLOCK_FACE_MM.get(colour, BLOCK_FACE_MM["black"])
    half_l = l / 2 + extra_mm if along_max_mm is None else min(l / 2 + extra_mm, along_max_mm)
    return (np.abs(_TX) <= w / 2 + extra_mm) & (np.abs(_TY) <= half_l) & _REGION


def appearance_rect(colour: str) -> np.ndarray:
    """The face between the pads (their inner edges sit ~20-23 mm from the centre; next to them the finger and the
    block's concave end change with the block's offset across the jaw)."""
    return face_rect(colour, -RECT_INSET_MM, APPEAR_HALF_ALONG_MM)


def metal_zone(colour: str) -> np.ndarray:
    return face_rect(colour) & (np.abs(_TX) <= METAL_ZONE_HALF_X_MM)


def outline_band(sil: np.ndarray, colour: str) -> np.ndarray:
    """The good blocks' outline (their mean silhouette's boundary) +-2 mm, inside the face rectangle + 3 mm: where a
    snapped foot or a broken corner shows."""
    m = (sil > 0.5).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    edge = (m - cv2.erode(m, k)) > 0
    band = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return band & face_rect(colour, RECT_INSET_MM)


@dataclass
class Planes:
    """One shot at template resolution, canonical frame: [grey, sat, metal (the crop's middle 80 mm: background too;
    only the template's metal zone is scored), block-ness, pink, inside the frame] (72 x 96 x 6)."""
    a: np.ndarray

    @classmethod
    def of(cls, crop: np.ndarray, colour: str | None, core: np.ndarray,
           inside: np.ndarray | None = None) -> "Planes":
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        X, Y = _mm_grid(crop.shape[1], crop.shape[0], CANON_PPM)
        band = (np.abs(X) <= METAL_BAND_HALF_X_MM) & (np.abs(Y) <= 27.0)
        ins = np.ones(crop.shape[:2], bool) if inside is None else inside
        stack = np.dstack([cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32), hsv[..., 1].astype(np.float32),
                           (metal_mask(hsv, colour, core) & band).astype(np.float32),
                           block_mask(crop, colour, hsv).astype(np.float32), pink_mask(crop).astype(np.float32),
                           ins.astype(np.float32)])
        a = cv2.resize(stack, (TPL_W, TPL_H), interpolation=cv2.INTER_AREA)
        a[..., 5] = (a[..., 5] > 0.99).astype(np.float32)
        return cls(a)

    def warp(self, turn: float, rot: float, dx: float, dy: float) -> "Planes":
        """Turned / rotated about the centre, then moved by (dx, dy) template px; what comes from outside is 0 and
        not 'inside'."""
        if not (turn or rot or dx or dy):
            return self
        M = cv2.getRotationMatrix2D(((TPL_W - 1) / 2.0, (TPL_H - 1) / 2.0), float(turn + rot), 1.0)
        M[:, 2] += (dx, dy)
        a = cv2.warpAffine(self.a, M, (TPL_W, TPL_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                           borderValue=0.0)
        a[..., 5] = (a[..., 5] > 0.99).astype(np.float32)
        return Planes(a)

    grey = property(lambda self: self.a[..., 0])
    sat = property(lambda self: self.a[..., 1])
    metal = property(lambda self: self.a[..., 2])
    sil = property(lambda self: self.a[..., 3])
    pink = property(lambda self: self.a[..., 4])
    inside = property(lambda self: self.a[..., 5])


def _norm(a: np.ndarray, region: np.ndarray) -> np.ndarray:
    """(a - mean) / std, the statistics over region (everywhere else too: the caller masks)."""
    if np.count_nonzero(region) < 10:
        return np.zeros_like(a, dtype=np.float32)
    m, s = float(a[region].mean()), max(float(a[region].std()), NORM_STD_FLOOR)
    return ((a - m) / s).astype(np.float32)


def _masked_stats(stack: np.ndarray, masks: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel mean / std (>= floor) over the shots where the mask is set (0 / floor where none is)."""
    n = masks.sum(0)
    mean = np.where(n > 0, (stack * masks).sum(0) / np.maximum(n, 1), 0.0)
    var = np.where(n > 0, (((stack - mean) ** 2) * masks).sum(0) / np.maximum(n, 1), 0.0)
    return mean.astype(np.float32), np.maximum(np.sqrt(var), floor).astype(np.float32)


def _cell_frac(a: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(per-cell mean of a over the valid pixels, per-cell valid cover)."""
    cov = _cells(valid.astype(np.float32))
    return _cells(a * valid) / np.maximum(cov, 1e-6), cov


@dataclass
class Template:
    colour: str
    grip: str
    pink: np.ndarray
    grey: np.ndarray
    grey_std: np.ndarray
    sat: np.ndarray
    sat_std: np.ndarray
    metal_px: np.ndarray    # per pixel: the share of the good shots with metal there
    sil: np.ndarray
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    ARRAYS = ("pink", "grey", "grey_std", "sat", "sat_std", "metal_px", "sil")

    region = _REGION

    def _c(self, k: str, f: Callable[[], Any]) -> Any:
        if k not in self._cache:
            self._cache[k] = f()
        return self._cache[k]

    @property
    def rect(self) -> np.ndarray:
        return self._c("rect", lambda: appearance_rect(self.colour))

    @property
    def pink_zone(self) -> np.ndarray:
        return self._c("pz", lambda: _grow(self.pink >= 0.5, PINK_MARGIN_PX))

    @property
    def band(self) -> np.ndarray:
        return self._c("band", lambda: outline_band(self.sil, self.colour))

    @property
    def expected_metal(self) -> np.ndarray:
        """The good blocks' metal pixels (in most of their shots) inside the metal zone."""
        return self._c("em", lambda: (self.metal_px >= 0.5) & metal_zone(self.colour) & ~self.pink_zone)

    @property
    def need(self) -> np.ndarray:
        """Cells where the good blocks have metal: >= NEED_MIN_PX metal px and >= NEED_REL of the busiest cell's."""
        def f():
            n = _cells_sum(self.expected_metal)
            if n.max() <= 0:
                return np.zeros(n.shape, bool)
            return n >= max(NEED_MIN_PX, NEED_REL * float(n.max()))
        return self._c("need", f)

    def valid(self, p: Planes) -> np.ndarray:
        return self.region & ~_grow(p.pink >= 0.5, PINK_MARGIN_PX) & ~self.pink_zone & (p.inside > 0.5)

    def body(self, p: Planes) -> np.ndarray:
        """The block's face between the pads (the rectangle round the anchored centre), where this shot is valid."""
        return self.valid(p) & self.rect

    @classmethod
    def of(cls, colour: str, grip: str, shots: Sequence[Planes]) -> "Template":
        pink = np.mean([p.pink for p in shots], axis=0).astype(np.float32)
        sil = np.mean([p.sil for p in shots], axis=0).astype(np.float32)
        z_px = np.zeros((TPL_H, TPL_W), np.float32)
        tpl = cls(colour, grip, pink, z_px, z_px, z_px, z_px, z_px, sil)
        vals = np.stack([tpl.valid(p) for p in shots]).astype(np.float32)
        bodies = [tpl.body(p) for p in shots]
        g = np.stack([_norm(p.grey, b) for p, b in zip(shots, bodies)])
        s = np.stack([_norm(p.sat, b) for p, b in zip(shots, bodies)])
        m = np.stack([p.metal for p in shots])
        tpl.grey, tpl.grey_std = _masked_stats(g, vals, TPL_STD_FLOOR)
        tpl.sat, tpl.sat_std = _masked_stats(s, vals, TPL_STD_FLOOR)
        tpl.metal_px = _masked_stats((m >= 0.5).astype(np.float32), vals, 0.0)[0]
        tpl._cache = {}
        return tpl

    def align(self, p: Planes) -> tuple[Planes, dict]:
        """The shot turned (0 / 180 deg), rotated and shifted to match the template best (mean |normalised grey
        difference| over the template's face rectangle)."""
        best = None

        def trial(turn: float, rot: float, dx: float, dy: float) -> None:
            nonlocal best
            q = p.warp(turn, rot, dx, dy)
            v = self.body(q)
            if np.count_nonzero(v) < 50:
                return
            cost = float(np.mean(np.abs(_norm(q.grey, v) - self.grey)[v]))
            if best is None or cost < best[0]:
                best = (cost, q, {"turn": turn, "rot": rot, "dx": dx, "dy": dy, "cost": round(cost, 4)})

        sx, sy = int(SHIFT_ACROSS_MM * TPL_PPM), int(SHIFT_ALONG_MM * TPL_PPM)
        for turn in (0.0, 180.0):
            for rot in ROTS_DEG:
                for dy in range(-sy, sy + 1, 2):
                    for dx in range(-sx, sx + 1, 2):
                        trial(turn, rot, dx, dy)
        if best is not None:
            b = best[2]
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx or dy:
                        trial(b["turn"], b["rot"], b["dx"] + dx, b["dy"] + dy)
        if best is None:
            return p, {"turn": 0.0, "rot": 0.0, "dx": 0, "dy": 0, "cost": None}
        return best[1], best[2]

    def scores(self, q: Planes) -> dict[str, float]:
        """Raw scores of an aligned shot: appearance (z of the two worst face cells; grey and saturation, grey only
        for black: a near-black pixel's saturation is noise), metal (lost: the worst needed cell's share of the good
        blocks' metal pixels with no metal here within PRESENT_DILATE_PX; 0..1, divided by tau later), missing (the
        same share, absolute: / (1 - PRESENT_MIN), so a cell with under PRESENT_MIN of its metal -> >= 1.0), outline
        (the worst band cell's |block-ness - template|; 0 for black), area (the visible share of the face rectangle),
        metal_present (over all needed cells)."""
        v = self.valid(q)
        b = v & self.rect
        area = float(np.count_nonzero(b)) / max(1, int(np.count_nonzero(self.rect)))
        z = np.abs(_norm(q.grey, b) - self.grey) / self.grey_std
        if self.colour != "black":
            z = np.maximum(z, np.abs(_norm(q.sat, b) - self.sat) / self.sat_std)
        cz, cov = _cell_frac(z, b)
        cz = np.where(cov >= MIN_CELL_COVER, cz, 0.0)
        appearance = float(np.mean(np.sort(cz.ravel())[-2:]))
        E = self.expected_metal
        have = _grow(q.metal >= 0.5, PRESENT_DILATE_PX)
        n_all, n_vis, n_hit = _cells_sum(E), _cells_sum(E & v), _cells_sum(E & v & have)
        seen = self.need & (n_vis >= 0.6 * np.maximum(n_all, 1))
        if seen.any():
            lost = float(np.max(1.0 - n_hit[seen] / np.maximum(n_vis[seen], 1)))
            present = float(n_hit[seen].sum() / max(1.0, float(n_vis[seen].sum())))
        else:
            lost, present = 0.0, None
        metal, missing = lost, lost / (1.0 - PRESENT_MIN)
        outline = 0.0
        if OUTLINE_WEIGHT.get(self.colour, 1.0) > 0:
            bv = self.band & v
            cd, bcov = _cell_frac(np.abs(q.sil - self.sil), bv)
            cd = np.where(bcov >= MIN_CELL_COVER, cd, 0.0)
            outline = float(cd.max()) if cd.size else 0.0
        return {"appearance": appearance, "metal": metal, "missing": missing, "outline": outline, "area": area,
                "metal_present": present}

    def full_removal(self, tau_metal: float) -> dict:
        """What removing ALL the block's metal would score (the metal channels' best reachable ratio)."""
        need = self.need
        if not need.any():
            return {"need_cells": 0, "metal": 0.0, "missing": 0.0, "best": 0.0}
        m = 1.0 / tau_metal
        miss = 1.0 / (1.0 - PRESENT_MIN)
        return {"need_cells": int(need.sum()), "metal": round(m, 3), "missing": round(miss, 3),
                "best": round(max(m, miss), 3)}

    def to_json(self) -> dict:
        return {"colour": self.colour, "grip": self.grip,
                **{k: np.round(getattr(self, k), 3).tolist() for k in self.ARRAYS}}

    @classmethod
    def from_json(cls, d: dict) -> "Template":
        return cls(d["colour"], d["grip"], *(np.asarray(d[k], np.float32) for k in cls.ARRAYS))


def _centre_after(anchor: float, al: dict) -> float:
    """Where a shot's block centre (anchor, mm in its crop) lands in template coordinates after the alignment al."""
    return (-anchor if al["turn"] else anchor) + al["dx"] / TPL_PPM


def fit_template(colour: str, grip: str, shots: Sequence[Planes],
                 anchors: Sequence[float] | None = None) -> tuple[Template, list[Planes]]:
    """A template from good shots, anchored on the block's centre: the first shot moved so its block centre
    (anchors[0], mm) is in the middle, then every shot aligned to the evolving template (3 rounds), then all moved
    so the median block centre is in the middle."""
    a0 = float(anchors[0]) if anchors else 0.0
    tpl = Template.of(colour, grip, [shots[0].warp(0.0, 0.0, -a0 * TPL_PPM, 0.0)])
    res = [(p, {"turn": 0.0, "rot": 0.0, "dx": 0, "dy": 0}) for p in shots]
    for _ in range(3):
        res = [tpl.align(p) for p in shots]
        tpl = Template.of(colour, grip, [r[0] for r in res])
    aligned = [r[0] for r in res]
    if anchors:
        m = float(np.median([_centre_after(a, r[1]) for a, r in zip(anchors, res)]))
        if abs(m) >= 0.5:
            aligned = [p.warp(r[1]["turn"], r[1]["rot"], r[1]["dx"] - m * TPL_PPM, r[1]["dy"])
                       for p, r in zip(shots, res)]
            tpl = Template.of(colour, grip, aligned)
    return tpl, aligned


# ----- the model ---------------------------------------------------------------------------------------------------

def model_key(colour: str, face: str, grip: str) -> str:
    return f"{colour}_{face}_{grip}"


class Cam1Model:
    def __init__(self, data: dict | None = None):
        self.data = data or {}
        if self.data and self.data.get("version") != MODEL_VERSION:
            raise ModelError(f"cam1 model version {self.data.get('version')!r}, this code needs {MODEL_VERSION}: "
                             f"refit it (scripts/cam1_inspect.py fit)")
        self.templates = {k: Template.from_json(v["template"]) for k, v in (self.data.get("keys") or {}).items()}

    def has(self, key: str) -> bool:
        return key in self.templates

    def entry(self, key: str) -> dict:
        return self.data["keys"][key]

    def tau(self, key: str) -> dict[str, float]:
        return dict(self.data["keys"][key]["tau"])

    def face(self, colour: str | None, ff: np.ndarray) -> tuple[str, float]:
        fm = (self.data.get("face") or {}).get(colour or "")
        if fm:
            z = (ff - np.asarray(fm["mean"], np.float32)) / np.asarray(fm["std"], np.float32)
            d_open = float(np.linalg.norm(z - np.asarray(fm["open"], np.float32)))
            d_closed = float(np.linalg.norm(z - np.asarray(fm["closed"], np.float32)))
            conf = abs(d_open - d_closed) / max(1e-6, d_open + d_closed)
            return ("open" if d_open < d_closed else "closed"), float(min(1.0, 0.5 + conf))
        metal, edges = float(ff[0]), float(ff[1])
        is_open = metal > DEFAULT_FACE["metal"] or edges > DEFAULT_FACE["edges"]
        margin = max(metal / DEFAULT_FACE["metal"], edges / DEFAULT_FACE["edges"])
        return ("open" if is_open else "closed"), float(min(0.8, 0.5 + 0.5 * min(1.0, abs(margin - 1.0))))


_cache: dict[str, Any] = {"path": None, "mtime": None, "model": None}


def model_path(path: Path | str | None = None) -> Path:
    return Path(path) if path else Path(os.environ.get("FORGIS_CAM1_MODEL") or DEFAULT_MODEL)


def load_model(path: Path | str | None = None) -> Cam1Model:
    """The fitted model (reloaded when its file changes); an empty one (every key 'no_model') if there's none.
    ModelError if the file exists but can't be used."""
    p = model_path(path)
    try:
        mtime = p.stat().st_mtime
    except OSError:
        mtime = None
    if _cache["model"] is None or _cache["path"] != str(p) or _cache["mtime"] != mtime:
        data = {}
        if mtime is not None:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise ModelError(f"cam1 model {p}: {e}") from None
            if not isinstance(data, dict):
                raise ModelError(f"cam1 model {p}: not a JSON object")
        try:
            model = Cam1Model(data)
        except ModelError:
            raise
        except (KeyError, TypeError, ValueError) as e:
            raise ModelError(f"cam1 model {p}: {type(e).__name__}: {e}") from None
        _cache.update(path=str(p), mtime=mtime, model=model)
    return _cache["model"]


# ----- scoring frames ----------------------------------------------------------------------------------------------

@dataclass
class ShotResult:
    index: int
    valid: bool = False
    reason: str = ""
    pads: Pads | None = None
    sharpness: float | None = None
    colour: str | None = None
    colour_info: dict = field(default_factory=dict)
    face: str | None = None         # what the image alone says
    face_conf: float | None = None
    metal_frac: float | None = None
    edges: float | None = None
    axis_deg: float | None = None
    axis_elong: float | None = None
    block_x_mm: float | None = None     # the block's centre across the jaw (mm from the pads' axis)
    block_x_how: str = ""
    plastic_v: float | None = None      # the plastic's median brightness in the core (lighting check)
    scores: dict | None = None
    align: dict | None = None
    crop: np.ndarray | None = None
    inside: np.ndarray | None = None
    planes: Planes | None = None
    ppm: float | None = None        # the projection's px/mm at the face plane

    def core(self) -> np.ndarray:
        return core_window(self.pads.sep_mm if self.pads else None, self.block_x_mm or 0.0)

    def to_json(self) -> dict:
        r = lambda v, n=3: None if v is None else round(float(v), n)  # noqa: E731
        return {"index": self.index, "valid": self.valid, "reason": self.reason,
                "pads": self.pads.to_json() if self.pads else None, "sharpness": r(self.sharpness),
                "colour": self.colour, "colour_info": {k: (round(v, 1) if isinstance(v, float) else v)
                                                       for k, v in self.colour_info.items()},
                "face_image": self.face, "face_conf": r(self.face_conf, 2), "metal_frac": r(self.metal_frac, 4),
                "edges": r(self.edges), "metal_axis_deg": r(self.axis_deg, 1), "metal_elongation": r(self.axis_elong, 2),
                "block_x_mm": r(self.block_x_mm, 1), "block_x_how": self.block_x_how,
                "plastic_v": r(self.plastic_v, 1),
                "scores": None if self.scores is None else {k: (None if v is None else round(v, 3))
                                                            for k, v in self.scores.items()},
                "align": self.align}


def _majority(vals: Sequence[Any]) -> Any:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    best = max(set(vals), key=vals.count)
    return best if vals.count(best) * 2 > len(vals) else None


def analyse_shots(frames_bgr: Sequence[np.ndarray | None], opening_mm: float | None, *, raw: bool = True,
                  view: dict | None = None, q=None) -> list[ShotResult]:
    """Pads, crop, quality, colour, the block's centre, face features, metal axis per frame; then shots displaced or
    blurred versus the others marked invalid. No model needed."""
    out: list[ShotResult] = []
    views: dict[tuple[int, int], dict] = {}
    for i, fr in enumerate(frames_bgr):
        sr = ShotResult(i)
        out.append(sr)
        if fr is None or getattr(fr, "size", 0) == 0:
            sr.reason = "no image"
            continue
        h, w = fr.shape[:2]
        if abs(h * 4 - w * 3) > 4:
            sr.reason = f"{w}x{h} is not 4:3 (cam1.json is for 640x480 and its multiples)"
            continue
        v = view if view is not None and tuple(view["size"]) == (w, h) else None
        if v is None:
            v = views.get((w, h)) or expected_view(q, (w, h), opening_mm)
            views[(w, h)] = v
        up = to_upright(fr, raw)
        sr.pads = find_pads(up, v, opening_mm)
        if not sr.pads.ok:
            sr.reason = sr.pads.reason
            if sr.pads.centre is None:
                continue
        sr.crop = rectify(up, sr.pads, v)
        sr.inside = rectify_inside(up.shape, sr.pads, v)
        sr.sharpness = sharpness_hf(sr.crop)
        sr.colour, sr.colour_info = colour_of(sr.crop, core_window(sr.pads.sep_mm, 0.0))
        sr.block_x_mm, sr.block_x_how = block_centre_mm(sr.crop, sr.colour, sr.pads.sep_mm)
        core = sr.core()
        ff = face_features(sr.crop, core, sr.colour)
        sr.metal_frac, sr.edges = float(ff[0]), float(ff[1])
        sr.axis_deg, sr.axis_elong = metal_axis(sr.crop, core, sr.colour)
        hsv = cv2.cvtColor(sr.crop, cv2.COLOR_BGR2HSV)
        pl = core & ~metal_mask(hsv, sr.colour, core) & ~pink_mask(sr.crop)
        sr.plastic_v = float(np.median(hsv[..., 2][pl])) if pl.any() else None
        sr.valid = sr.pads.ok
        sr.ppm = float(v["px_per_mm"])
    ok = [s for s in out if s.valid]
    if ok:
        cen = np.array([s.pads.centre for s in ok])
        med = np.median(cen, axis=0)
        sh = float(np.median([s.sharpness for s in ok]))
        for s in ok:
            d_mm = float(np.linalg.norm(np.asarray(s.pads.centre) - med)) / s.ppm
            if len(ok) >= 2 and d_mm > DISPLACED_MM:
                s.valid, s.reason = False, (f"displaced: the pads are {d_mm:.1f} mm from the other shots' (a frame "
                                            f"grabbed while moving, or a stale one)")
            elif s.sharpness < SHARP_FLOOR or (len(ok) >= 2 and s.sharpness < BLUR_RATIO * sh):
                s.valid, s.reason = False, (f"blurred: sharpness {s.sharpness:.2f} (median of the shots {sh:.2f}, "
                                            f"floor {SHARP_FLOOR})")
    return out


def _empty_result(colour: str | None, seen: str | None, n_valid: int) -> dict[str, Any]:
    return {"ok": False, "verdict": "no_view", "score": None, "tau": None, "face": None, "face_source": None,
            "face_image": None, "colour_seen": seen, "colour": colour, "grip": None, "grip_source": None,
            "key": None, "components": None, "valid_shots": n_valid, "reason": ""}


def _invalidate(s: ShotResult, why: str) -> None:
    s.valid, s.reason = False, why


def score_shots(shots: Sequence[ShotResult], colour: str | None, opening_mm: float | None, model: Cam1Model, *,
                face: str | None = None, grip: str = "length", q=None) -> dict:
    """The verdict from analysed shots (see the module docstring). face: the face toward cam1 if known (cam2 saw the
    other one on top); grip: as held ('length'); q: the joints the frames were taken at (None: the held-near pose)."""
    valid = [s for s in shots if s.valid]
    seen = _majority([s.colour for s in valid])
    col = colour or seen
    res = _empty_result(col, seen, len(valid))
    res["grip"], res["grip_source"] = grip, "given"
    for s in valid:
        if col:
            s.face, s.face_conf = model.face(col, np.array([s.metal_frac, s.edges], np.float32))
    face_img = _majority([s.face for s in valid])
    res["face_image"] = face_img
    res["face"], res["face_source"] = (face, "given") if face else (face_img, "image")
    if opening_mm is None:
        res["reason"] = "no gripper reading: can't tell that a block is held (fail-closed)"
        return res
    if opening_mm < MIN_OPENING_MM:
        res["reason"] = f"the gripper's opening is {opening_mm:.1f} mm: no block between the tips"
        return res
    if len(valid) < MIN_VALID_SHOTS:
        bad = "; ".join(f"shot {s.index}: {s.reason}" for s in shots if not s.valid)
        res["reason"] = f"{len(valid)} valid shot(s), need {MIN_VALID_SHOTS}" + (f" ({bad})" if bad else "")
        return res
    if col is None:
        res["reason"] = "no colour: the shots don't agree on one and none was given"
        return res
    if colour and seen and seen != colour:
        res["reason"] = f"cam1 sees a {seen} block, {colour} was expected (wrong block or a bad view): no verdict"
        return res
    if res["face"] is None:
        res["reason"] = "the shots don't agree on the face (and none was given)"
        return res
    metal_med = float(np.median([s.metal_frac for s in valid]))
    if face == "closed" and metal_med > CLOSED_MAX_METAL:
        res["reason"] = (f"cam1 sees metal (core fraction {metal_med:.3f}) on a face given as closed: the block is "
                         f"turned over, or the face given is wrong: no verdict")
        return res
    axis = [s.axis_deg for s in valid if s.axis_deg is not None]
    why = check_grip(grip, float(np.median(axis)) if axis else None)
    if why:
        res["reason"] = why + ": no verdict"
        return res
    if q is not None and not at_held_near(q):
        e = pose_error_deg(q)
        res["verdict"] = "no_model"
        res["reason"] = (f"the frames were taken {'at an unknown pose' if e is None else f'{e:.1f} deg from'} the "
                         f"held-near pose; the model is for held-near only (fail-closed: never 'pass')")
        return res
    key = model_key(col, res["face"], grip)
    res["key"] = key
    if not model.has(key):
        res["verdict"] = "no_model"
        res["reason"] = f"no fitted cam1 model for {key} (fail-closed: never 'pass')"
        return res
    tpl, tau, entry = model.templates[key], model.tau(key), model.entry(key)
    bias = entry.get("pad_offset_mm")
    light = entry.get("plastic_v")
    for s in valid:
        if bias is not None and s.pads.offset_mm is not None:
            d = float(np.linalg.norm(np.asarray(s.pads.offset_mm) - np.asarray(bias)))
            if d > PAD_BIAS_TOL_MM:
                _invalidate(s, f"displaced: the pads are {d:.1f} mm from where the fitted good shots had them "
                               f"(max {PAD_BIAS_TOL_MM:g}: a stale frame, or cam1 / the arm moved)")
                continue
        if light and s.plastic_v is not None:
            tol = max(LIGHT_TOL[0], LIGHT_TOL[1] * float(light))
            if abs(s.plastic_v - float(light)) > tol:
                _invalidate(s, f"lighting: the plastic's brightness is {s.plastic_v:.0f}, {light:.0f} in the fitted good "
                               f"shots (+-{tol:.0f} allowed: a torch, daylight, another exposure)")
    w_out = OUTLINE_WEIGHT.get(col, 1.0) if entry.get("outline_on", True) else 0.0
    for s in [s for s in valid if s.valid]:
        if s.planes is None:
            s.planes = Planes.of(s.crop, col, s.core(), s.inside)
        qa, s.align = tpl.align(s.planes)
        raw_s = tpl.scores(qa)
        if raw_s["area"] < MIN_BODY_FRAC:
            _invalidate(s, f"only {raw_s['area']:.0%} of the block's face is visible (pads / frame edge; min "
                           f"{MIN_BODY_FRAC:.0%})")
            continue
        s.scores = {"appearance": raw_s["appearance"] / tau["appearance"], "metal": raw_s["metal"] / tau["metal"],
                    "missing": raw_s["missing"], "outline": raw_s["outline"] / tau["outline"],
                    "area": raw_s["area"], "metal_present": raw_s["metal_present"]}
        s.scores["score"] = max(s.scores["appearance"], s.scores["metal"], s.scores["missing"],
                                w_out * s.scores["outline"])
    valid = [s for s in valid if s.valid]
    res["valid_shots"] = len(valid)
    if len(valid) < MIN_VALID_SHOTS:
        bad = "; ".join(f"shot {s.index}: {s.reason}" for s in shots if not s.valid)
        res["reason"] = f"{len(valid)} valid shot(s) for {key}, need {MIN_VALID_SHOTS} ({bad})"
        return res
    names = ("appearance", "metal", "missing") + (("outline",) if w_out > 0 else ())
    comp = {k: float(np.median([s.scores[k] for s in valid])) for k in names}
    score = float(np.median([s.scores["score"] for s in valid]))
    res.update(score=round(score, 3), tau={k: round(v, 4) for k, v in tau.items()},
               components={k: round(v, 3) for k, v in comp.items()})
    if score >= 1.0:
        worst = max(comp, key=lambda k: comp[k] * (w_out if k == "outline" else 1.0))
        res.update(verdict="defect", reason=f"unlike the good {key} blocks: " +
                   ", ".join(f"{k} {v:.2f}x" for k, v in comp.items()) + f" (worst: {worst})")
    else:
        res.update(verdict="pass", ok=True, reason="like the good blocks: " +
                   ", ".join(f"{k} {v:.2f}x" for k, v in comp.items()))
    return res


def inspect_frames(frames_bgr: Sequence[np.ndarray | None], colour: str | None, grip_width_m: float | None,
                   model: Cam1Model | None = None, *, raw: bool = True, view: dict | None = None, q=None,
                   face: str | None = None, grip: str = "length") -> dict:
    """Offline scoring of cam1 frames (raw = upside down as cell.image gives them, else already upright) of the block
    presented at the held-near pose (q: the joints they were taken at, default that pose; view overrides the
    projection). grip_width_m: the opening between the tips (m; the gripper reading through config/gripper.json):
    None -> 'no_view' (no proof a block is held). face: the face toward cam1 (the one cam2 did NOT see on top), None:
    from the image. Returns verdict, score, tau, face, colour_seen, grip, per_shot, reason."""
    model = model if model is not None else load_model()
    opening = None if grip_width_m is None else float(grip_width_m) * 1000.0
    shots = analyse_shots(frames_bgr, opening, raw=raw, view=view, q=q)
    res = score_shots(shots, colour, opening, model, face=face, grip=grip, q=q)
    res["per_shot"] = [s.to_json() for s in shots]
    return res


# ----- drawing -----------------------------------------------------------------------------------------------------

def draw_overlay(upright: np.ndarray, sr: ShotResult, view: dict | None) -> np.ndarray:
    """The upright frame with the projected tips (magenta rings), the found pads' inner edges (green / red) and the
    crop's outline."""
    out = upright.copy()
    if view is not None:
        for t in view["tips_px"]:
            cv2.circle(out, tuple(int(round(v)) for v in t), 6, (255, 0, 255), 1, cv2.LINE_AA)
    p = sr.pads
    if p is not None and p.top is not None:
        col = (0, 200, 0) if sr.valid else (0, 0, 255)
        for e in (p.top, p.bottom):
            cv2.drawMarker(out, tuple(int(round(v)) for v in e), col, cv2.MARKER_CROSS, 10, 1)
        if view is not None:
            M = canon_affine(p, view)
            c = np.array([[0, 0], [CANON_W - 1, 0], [CANON_W - 1, CANON_H - 1], [0, CANON_H - 1]], float)
            box = c @ M[:, :2].T + M[:, 2]
            cv2.polylines(out, [np.round(box).astype(np.int32)], True, col, 1, cv2.LINE_AA)
    txt = f"shot {sr.index}: " + ("valid" if sr.valid else sr.reason[:70])
    cv2.putText(out, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def contact_sheet(rows: Sequence[tuple[str, Sequence[ShotResult], dict]], scale: int = 2) -> np.ndarray:
    """One row per presentation: its shots' crops (x scale) with validity / score, and the verdict."""
    tw, th = CANON_W * scale, CANON_H * scale
    head = 38
    lines = []
    for title, shots, res in rows:
        tiles = []
        for s in shots:
            t = np.full((th + head, tw, 3), 40, np.uint8)
            if s.crop is not None:
                t[head:] = cv2.resize(s.crop, (tw, th), interpolation=cv2.INTER_NEAREST)
            if s.valid and s.scores:
                txt, col = f"{s.scores['score']:.2f}x", (0, 220, 0) if s.scores["score"] < 1 else (0, 0, 255)
            elif s.valid:
                txt, col = "valid", (220, 220, 220)
            else:
                txt, col = "REJ " + s.reason.split(":")[0][:22], (0, 140, 255)
            cv2.putText(t, f"#{s.index} {txt}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            extra = f"{s.colour or '?'} m{(s.metal_frac or 0):.3f} e{(s.edges or 0):.2f} x{(s.block_x_mm or 0):+.0f}"
            cv2.putText(t, extra, (4, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
            tiles.append(t)
        if not tiles:
            tiles = [np.full((th + head, tw, 3), 40, np.uint8)]
        row = np.hstack(tiles)
        bar = np.full((24, row.shape[1], 3), 20, np.uint8)
        v = res.get("verdict", "?")
        sc = res.get("score")
        txt = f"{title}: {v}" + (f" {sc:.2f}" if isinstance(sc, (int, float)) else "") + f" [{res.get('key') or ''}]"
        cv2.putText(bar, txt[:120], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        lines.append(np.vstack([bar, row]))
    w = max(r.shape[1] for r in lines) if lines else tw
    lines = [np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 20, np.uint8)]) if r.shape[1] < w else r
             for r in lines]
    return np.vstack(lines) if lines else np.full((th, tw, 3), 20, np.uint8)


# ----- datasets: data/inspector/cam1/<label>/<stamp>/cam1_*.jpg + meta.json -----------------------------------------

@dataclass
class Presentation:
    path: Path
    label: str              # the folder label (or "unlabelled")
    status: str             # "good" | "defect" | "unlabelled"
    colour: str | None
    face: str | None
    block_id: str | None
    q: np.ndarray | None    # joints at the capture (rad)
    opening_mm: float | None
    frames: list[Path]
    step: str | None = None  # meta's step (cam1_present_test / cam1_inspect: 'held-near' for the model's pose)

    @property
    def group(self) -> str:
        return self.block_id or str(self.path)

    def pose_problem(self) -> str | None:
        """None if this was taken at the held-near pose (the model's), else why not."""
        if self.step is not None and self.step != STEP:
            return f"taken at step {self.step!r}, the model is for {STEP!r} only"
        e = None if self.q is None else pose_error_deg(self.q)
        if e is None:
            return "no joints at the capture in meta.json (state_at_target)"
        if e > POSE_TOL_DEG:
            return f"taken {e:.1f} deg from the {STEP} pose (max {POSE_TOL_DEG:g})"
        return None


def _opening_from_meta(meta: dict) -> float | None:
    g = meta.get("gripper_at_capture") or {}
    if isinstance(g.get("opening_mm"), (int, float)):
        return float(g["opening_mm"])
    if isinstance(g.get("reading_m"), (int, float)):
        try:
            return float(cpt().gripper_calib().actual_mm_for_reading_m(float(g["reading_m"])))
        except Exception:  # noqa: BLE001 - no calibration: no opening (scored 'no_view', never fitted)
            return None
    return None


def read_presentation(folder: Path, label: str | None = None) -> Presentation:
    from forgis.anomaly import parse_capture_label

    folder = Path(folder)
    try:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    frames = sorted(folder.glob("cam1_[0-9]*.jpg"), key=lambda p: p.name)
    frames = [p for p in frames if p.stem.split("_")[-1].isdigit()]
    if label is None:       # meta's label, else the folder's or its parent's name (<label>/<stamp>/)
        label = meta.get("label")
        for anc in (folder, folder.parent):
            if not label and parse_capture_label(anc.name):
                label = anc.name
    parsed = parse_capture_label(label or "")
    colour = face = bid = None
    status = "unlabelled"
    if parsed:
        colour, good, bid_, face_, _ = parsed
        status = "good" if good else "defect"
        face = face_ if face_ in FACES else None
        bid = f"{colour}_{bid_}" if bid_ else None
    st = meta.get("state_at_target") or {}
    q = np.asarray(st["position"], dtype=float) if isinstance(st.get("position"), list) else None
    step = meta.get("step") if isinstance(meta.get("step"), str) else None
    return Presentation(folder, label or "unlabelled", status, colour, face, bid, q, _opening_from_meta(meta), frames,
                        step)


def iter_presentations(root: Path | str) -> list[Presentation]:
    """Every folder under root holding meta.json and cam1_<n>.jpg frames."""
    out = []
    for meta in sorted(Path(root).rglob("meta.json")):
        p = read_presentation(meta.parent)
        if p.frames:
            out.append(p)
    return out


def _read_frames(p: Presentation) -> list[np.ndarray | None]:
    return [cv2.imread(str(f), cv2.IMREAD_COLOR) for f in p.frames]


def analyse_presentation(p: Presentation, colour: str | None = None) -> list[ShotResult]:
    return analyse_shots(_read_frames(p), p.opening_mm, raw=True, q=p.q)


def _robust_max(v: Sequence[float]) -> float:
    return float(sorted(v)[-2]) if len(v) >= 4 else float(max(v))


def fit(root: Path | str, out: Path | str | None = None) -> tuple[dict, list[str]]:
    """Fit the cam1 model on the GOOD presentations under root taken at the held-near pose (defects are only scored by
    evaluate; other poses are skipped). Writes it to out (atomic) when given. Returns (model data, report lines)."""
    report: list[str] = []
    pres = iter_presentations(root)
    rows = []          # (presentation, grip, valid shots, all shots)
    for p in pres:
        if p.colour is None or p.face is None:
            report.append(f"skip (no <colour>_<good|defect>_<id>_<face> label): {p.path}")
            continue
        why = p.pose_problem()
        if why:
            report.append(f"skip ({why}): {p.path}")
            continue
        if p.opening_mm is None or p.opening_mm < MIN_OPENING_MM:
            report.append(f"skip (gripper opening {p.opening_mm} mm: no block proven held): {p.path}")
            continue
        shots = analyse_presentation(p)
        valid = [s for s in shots if s.valid]
        seen = _majority([s.colour for s in valid])
        if seen and seen != p.colour:
            report.append(f"skip (cam1 sees {seen}, labelled {p.colour}): {p.path}")
            continue
        grip = "length"         # the handover and the pick always grip by length
        axis = [s.axis_deg for s in valid if s.axis_deg is not None]
        g_why = check_grip(grip, float(np.median(axis)) if axis else None)
        if g_why:
            report.append(f"skip ({g_why}): {p.path}")
            continue
        for s in valid:
            s.planes = Planes.of(s.crop, p.colour, s.core(), s.inside)
        rows.append((p, grip, valid, shots))
        bad = [f"#{s.index} {s.reason}" for s in shots if not s.valid]
        if bad:
            report.append(f"{p.path.name} ({p.label}): rejected shots: " + "; ".join(bad))
    data: dict[str, Any] = {"version": MODEL_VERSION, "kind": "forgis.cam1_inspect", "step": STEP,
                            "fitted_at": time.strftime("%Y-%m-%d %H:%M:%S"), "root": str(root),
                            "params": {"canon_mm": [CANON_W_MM, CANON_H_MM], "tpl_ppm": TPL_PPM, "cell_px": CELL_PX},
                            "face": {}, "keys": {}, "counts": {}, "refused": {}}
    # face centres per colour (only the image check / face=None use them), from the GOOD presentations
    for col in COLOURS:
        ff = [(np.array([s.metal_frac, s.edges], np.float32), p.face) for p, _, v, _ in rows
              if p.colour == col and p.status == "good" for s in v]
        faces = {f for _, f in ff}
        if len(faces) == 2:
            X = np.stack([f for f, _ in ff])
            mu, sd = X.mean(0), np.maximum(X.std(0), 1e-3)
            z = (X - mu) / sd
            cen = {fc: z[[j for j, (_, f) in enumerate(ff) if f == fc]].mean(0) for fc in FACES}
            data["face"][col] = {"mean": mu.tolist(), "std": sd.tolist(), "open": cen["open"].tolist(),
                                 "closed": cen["closed"].tolist()}
            report.append(f"{col}: face centres from {len(ff)} good labelled shots")
    for col in COLOURS:
        for face in FACES:
            for grip in GRIPS:
                key = model_key(col, face, grip)
                good = [(p, s) for p, g, v, _ in rows if p.status == "good" and p.colour == col and p.face == face
                        and g == grip for s in v]
                npres = len({str(p.path) for p, _ in good})
                data["counts"][key] = {"shots": len(good), "presentations": npres}
                if not good:
                    continue
                if len(good) < MIN_GOOD_SHOTS or npres < MIN_GOOD_PRESENTATIONS:
                    report.append(f"{key}: {len(good)} good shot(s) in {npres} presentation(s), need "
                                  f"{MIN_GOOD_SHOTS} in {MIN_GOOD_PRESENTATIONS}: no model (fail-closed)")
                    continue
                entry, lines, refuse = _fit_key(col, face, grip, key, good)
                report.extend(lines)
                if refuse:
                    data["refused"][key] = refuse
                    report.append(f"{key}: REFUSED, no model (fail-closed): {refuse}")
                    continue
                data["keys"][key] = entry
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(out)
        report.append(f"model -> {out} ({', '.join(sorted(data['keys'])) or 'no keys'})")
    return data, report


def _fit_key(colour: str, face: str, grip: str, key: str,
             good: list[tuple[Presentation, ShotResult]]) -> tuple[dict, list[str], str | None]:
    """(model entry, report lines, why refused or None)."""
    planes = [s.planes for _, s in good]
    anchors = [s.block_x_mm or 0.0 for _, s in good]
    blocks = [p.block_id for p, _ in good]
    groups = blocks if all(blocks) and len(set(blocks)) >= 2 else [str(p.path) for p, _ in good]
    how = "leave-one-block-out" if groups is blocks else "leave-one-presentation-out (one block only)"
    tpl, _ = fit_template(colour, grip, planes, anchors)
    loo: dict[str, list[float]] = {"appearance": [], "metal": [], "outline": [], "missing": []}
    for g in sorted(set(groups)):
        keep = [k for k in range(len(planes)) if groups[k] != g]
        if not keep:
            continue
        t2, _ = fit_template(colour, grip, [planes[k] for k in keep], [anchors[k] for k in keep])
        for j in (k for k in range(len(planes)) if groups[k] == g):
            q, _ = t2.align(planes[j])
            sc = t2.scores(q)
            for k in loo:
                loo[k].append(sc[k])
    tau = {k: max(TAU_MARGIN * _robust_max(loo[k]), TAU_FLOOR[k]) if loo[k] else TAU_FLOOR[k] * 2
           for k in ("appearance", "metal", "outline")}
    lines = []
    w_out = OUTLINE_WEIGHT.get(colour, 1.0)
    outline_on = w_out > 0 and w_out / tau["outline"] >= 1.0
    if w_out > 0 and not outline_on:
        lines.append(f"{key}: outline OFF: tau {tau['outline']:.2f} leaves at most {w_out / tau['outline']:.2f}x "
                     f"(a channel that can't reach 1.0 is not scored)")
    full = tpl.full_removal(tau["metal"])
    refuse = None
    if face == "open" and full["best"] < 1.0:
        refuse = (f"the open face's metal channels can't reach 1.0 even with ALL the metal gone (best "
                  f"{full['best']:.2f}x, {full['need_cells']} needed metal cells): collect clearer captures")
    miss_loo = max(loo["missing"]) if loo["missing"] else 0.0
    if miss_loo >= 1.0:
        refuse = refuse or (f"a held-out GOOD shot scores 'missing' {miss_loo:.2f} (>= 1.0, absolute: a good block "
                            f"would be called a defect): the metal is not stable between the good presentations "
                            f"(background behind the block, a different face or turn, lighting): collect more")
    offs = np.array([s.pads.offset_mm for _, s in good], float)
    pv = [s.plastic_v for _, s in good if s.plastic_v is not None]
    pres_v = {}
    for p, s in good:
        if s.plastic_v is not None:
            pres_v.setdefault(str(p.path), []).append(s.plastic_v)
    pm = [float(np.median(v)) for v in pres_v.values()]
    if pm:
        mid = float(np.median(pm))
        tol = max(LIGHT_TOL[0], LIGHT_TOL[1] * mid)
        if max(abs(v - mid) for v in pm) > tol:
            mixed = (f"mixed lighting: the good presentations' plastic brightness ranges {min(pm):.0f}.."
                     f"{max(pm):.0f} (more than +-{tol:.0f} round {mid:.0f}): one lighting setup per model")
            refuse = f"{refuse}; also {mixed}" if refuse else mixed
    entry = {"count": len(planes), "presentations": len({str(p.path) for p, _ in good}),
             "blocks": sorted({b for b in blocks if b}), "tau": tau,
             "loo_max": {k: (max(v) if v else None) for k, v in loo.items()}, "outline_on": outline_on,
             "full_metal_removal": full, "pad_offset_mm": np.median(offs, axis=0).round(2).tolist(),
             "plastic_v": round(float(np.median(pv)), 1) if pv else None, "template": tpl.to_json()}
    lines.append(f"{key}: {len(planes)} good shots, {entry['presentations']} presentations, {len(set(groups))} groups "
                 f"({how}); LOO max " + ", ".join(f"{k} {max(v):.2f}" for k, v in loo.items() if v) +
                 " -> tau " + ", ".join(f"{k} {v:.2f}" for k, v in tau.items()) +
                 f"; all metal gone -> {full['best']:.2f}x ({full['need_cells']} metal cells)")
    return entry, lines, refuse


def evaluate(root: Path | str, model: Cam1Model | None = None) -> tuple[list[str], list[tuple[str, list, dict]]]:
    """Verdict per presentation under root (its labelled face given, as cam2 would give it). Returns (lines, rows
    for contact_sheet)."""
    model = model if model is not None else load_model()
    lines, rows, stats = [], [], {}
    for p in iter_presentations(root):
        shots = analyse_presentation(p)
        res = score_shots(shots, p.colour, p.opening_mm, model, face=p.face, q=p.q)
        st = stats.setdefault(p.status, {})
        st[res["verdict"]] = st.get(res["verdict"], 0) + 1
        sc = res["score"]
        lines.append(f"{p.status:>10} {res['verdict']:>8} {('%.2f' % sc) if sc is not None else '  - ':>5}  "
                     f"{res['colour_seen'] or '?':>5} {res['face'] or '?':>6} {res['grip'] or '?':>6}  "
                     f"{p.label}/{p.path.name}  {res['reason']}")
        rows.append((f"{p.label}/{p.path.name}", shots, res))
    for status, counts in sorted(stats.items()):
        lines.append(f"== {status}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return lines, rows


# ----- live: present the held block to cam1 at 0.20 m and inspect it ---------------------------------------------------

RECOVERY = (" The arm is at the presenting pose with the block: look at it and the pendant, then (once safe) "
            "'python scripts/go_home.py --pose source_above' moves it back along the checked line.")


def _answer_clear(prompt: str) -> str:
    """The automated caller's (confirmed=True) answer to handover(keep_block=True)'s 'clear' prompt only."""
    if "'clear'" in prompt:
        return "clear"
    raise cpt().Refused(f"unexpected prompt in the keep-block check: {prompt.strip()[:80]}")


def _prepare_dir(out_dir: Path | str | None) -> Path | None:
    if out_dir is None:
        return None
    d = Path(out_dir)
    try:
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text("{}", encoding="utf-8")
    except OSError as e:
        raise cpt().Refused(f"can't write the captures to {d} ({e}): nothing sent") from None
    return d


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def _decode(data: bytes, rec: dict) -> np.ndarray | None:
    """The frame, or None (an empty or undecodable JPEG is a bad shot, not a fault: noted in rec)."""
    if not data:
        rec["decode_error"] = "empty"
        return None
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as e:
        rec["decode_error"] = str(e).strip().splitlines()[-1][:120]
        return None
    if img is None:
        rec["decode_error"] = "not a decodable image"
    return img


def present_and_inspect(cell, colour: str | None = None, *, face: str | None = None, grip: str = "length",
                        model_path: Path | str | None = None, speed: float = 0.10, shots: int = 3,
                        out_dir: Path | str | None = None, should_stop: Callable[[], bool] | None = None,
                        say: Callable[..., Any] = print, ask: Callable[[str], str] | None = None,
                        confirmed: bool = False, sleep: Callable[[float], Any] = time.sleep, flush: int = 1,
                        model: Cam1Model | None = None, label: str | None = None,
                        latch_since: float | None = None) -> dict:
    """At source_above with a block in the gripper: present it to cam1 at 0.20 m, capture `shots` frames, come back,
    score. See the module docstring for what moves and what is checked first.

    face: the face toward cam1 (the opposite of cam2's top face), None: from the image. grip: as held ('length').
    ask: a prompt function (a typed 'yes' after the checks, then handover's 'clear'), or None with confirmed=True
    (automated: the caller has its own operator confirmation and someone at the e-stop); ask=None without it is
    refused before anything is read or sent. latch_since: a cell-monitor STOP latch at least this new (time.time())
    stops the run (default: this call's start). flush: frames requested and discarded first at the presenting pose
    (cell.image has no timestamp: the gateway may hand back a frame grabbed before the arm stopped). Raises
    cam1_present_test.Refused (nothing sent), cam1_present_test.MotionError (after the arm moved: nothing further
    sent), Stopped (a stop), or the cell's own errors; else returns {ok (True only for 'pass'), verdict, score, tau,
    face, colour_seen, colour, grip, key, per_shot, reason, files, timing, ...}."""
    c = cpt()
    t0 = time.monotonic()
    since = time.time() if latch_since is None else float(latch_since)
    timing: dict[str, Any] = {}
    if colour is not None and colour not in COLOURS:
        raise c.Refused(f"colour {colour!r}: one of {', '.join(COLOURS)} or None")
    if face is not None and face not in FACES:
        raise c.Refused(f"face {face!r}: one of {', '.join(FACES)} or None")
    if grip not in GRIPS:
        raise c.Refused(f"grip {grip!r}: one of {', '.join(GRIPS)}")
    if not (isinstance(speed, (int, float)) and not isinstance(speed, bool) and math.isfinite(speed)
            and 0 < float(speed) <= c.MAX_SPEED):
        raise c.Refused(f"move_j speed {speed} rad/s refused: must be > 0 and <= {c.MAX_SPEED}")
    if not (isinstance(shots, int) and 1 <= shots <= 10) or not (isinstance(flush, int) and 0 <= flush <= 3):
        raise c.Refused(f"shots {shots!r} (1..10) / flush {flush!r} (0..3)")
    if ask is None and confirmed is not True:
        raise c.Refused("no ask and not confirmed=True: the arm only moves after a typed 'yes' (ask=input), or for an "
                        "automated caller that confirmed with its operator itself (confirmed=True): nothing sent")
    moved = [False]

    def check_stop(when: str) -> None:
        if hasattr(cell, "check_latch"):
            cell.check_latch()
        why = None
        if should_stop is not None and should_stop():
            why = "stop requested"
        elif getattr(cell, "halted", None):
            why = f"the run halted ({cell.halted})"
        else:
            t = stop_latch_time()
            if t is not None and t >= since:
                why = "STOP pressed in the cell monitor"
        if why:
            if hasattr(cell, "halt"):
                cell.halt(why)
            raise Stopped(f"{why} {when}: nothing further sent." + (RECOVERY if moved[0] else ""), moved[0])

    def ask_checked(prompt: str) -> str:
        check_stop("before a prompt")
        a = ask(prompt)
        check_stop("while waiting for an answer")
        return a

    check_stop("before starting")
    try:
        mdl = model if model is not None else load_model(model_path)
    except ModelError as e:
        raise c.Refused(f"{e}: nothing sent") from None
    geo = c.load_geometry()
    step = c.STEPS[STEP]
    q_t = geo.target(step)
    # ---- every check before anything is sent (read-only)
    st0 = c.preconditions(cell, geo, [q_t], say)
    q0 = c._position(st0)
    g = c.gripper_calib()
    # handover(keep_block=True) is read-only (the gripper reading against its held-block limits) up to its 'clear'
    # prompt: here answered by _answer_clear, so the limits are checked before the paths and the 'yes'
    r0 = float(c.handover(cell, geo, q0, _answer_clear, (lambda *a, **k: None) if ask is not None else say, sleep,
                          keep_block=True)["reading_m"])
    out_chk = c.check_path(geo, q0, q_t, gripper_reading_m=r0)
    back_chk = c.check_path(geo, q_t, geo.q_source, gripper_reading_m=r0)
    for line in (c.describe_path("from here -> held-near", out_chk, speed)
                 + c.describe_path("held-near -> source_above", back_chk, speed)):
        say(line)
    if not (out_chk.ok and back_chk.ok):
        raise c.Refused("a path check failed (above): nothing sent")
    say(f"  holding ~{g.actual_mm_for_reading_m(r0):.1f} mm between the tips (reading {r0 * 1000:.1f} mm); the gripper "
        f"is not moved")
    if ask is not None:
        c.confirm(ask_checked, step, speed, out_chk.seconds(speed),
                  " The block in the gripper is presented as is; the gripper is not moved.")
        # the reviewed keep-block step with the operator: the reading checked again, then 'clear'
        c.handover(cell, geo, q0, ask_checked, say, sleep, keep_block=True)
    rec_dir = _prepare_dir(out_dir)
    timing["checks_s"] = round(time.monotonic() - t0, 3)
    meta: dict[str, Any] = {"kind": "forgis.cam1_inspect", "label": label, "step": STEP, "distance_m": step.distance_m,
                            "colour_given": colour, "face_given": face, "grip": grip, "speed_rad_s": speed,
                            "target_deg": list(step.joints_deg), "source_above_deg": c.load_pose_deg(c.START_POSE),
                            "started": time.time(), "state_before": c._state_meta(st0),
                            "gripper_reading_before_m": r0, "path_out": c._path_meta(out_chk),
                            "cam1_json": str(c.CAM1_JSON)}
    # ---- out
    check_stop("before the move to the presenting pose")
    meta["move_out"] = c.move_j_checked(cell, geo, q_t, speed, f"presenting pose ({STEP})", say, q_checked=q0,
                                        reading_checked=r0, at_source=True)
    moved[0] = True
    t_arr = time.monotonic()
    timing["move_out_s"] = meta["move_out"]["duration_s"]
    check_stop("at the presenting pose")
    r_cap = c.gripper_reading(cell, c.MotionError, "at the presenting pose: ")
    st_t = cell.state()
    q_cap = c._position(st_t, c.MotionError)
    opening = float(g.actual_mm_for_reading_m(r_cap))
    held = r_cap > float(g.reading_m_for_actual_mm(0.0)) + c.GRIP_STOP_MARGIN_M
    meta.update(state_at_target=c._state_meta(st_t),
                gripper_at_capture={"reading_m": r_cap, "opening_mm": round(opening, 1), "holding": held})
    # ---- captures: only after the move ended and the settle; the first `flush` frames are discarded. A camera read
    # that raises ends the run here (nothing further sent); an empty / undecodable frame is a bad shot (None)
    sleep(c.SETTLE_S)
    frames: list[np.ndarray | None] = []
    jpegs: list[bytes] = []
    shot_meta: list[dict] = []
    seen_bytes: set[int] = set()
    n_req = 0
    while len(frames) < shots and n_req < shots + flush + 3:
        if n_req:
            sleep(c.CAM1_GAP_S)
        check_stop("during the captures")
        tr = time.monotonic()
        got = cell.image("cam1")
        tg = time.monotonic()
        data = bytes(got) if isinstance(got, (bytes, bytearray, memoryview)) else b""
        rec = {"request": n_req, "requested_after_arrival_s": round(tr - t_arr, 3), "latency_s": round(tg - tr, 3),
               "bytes": len(data)}
        if not isinstance(got, (bytes, bytearray, memoryview)):
            rec["decode_error"] = f"cell.image returned {type(got).__name__}, not bytes"
        n_req += 1
        h = hash(data)
        if n_req <= flush:
            rec["skipped"] = "flush: may predate the arrival (cell.image has no timestamp)"
        elif h in seen_bytes:
            rec["skipped"] = "the same bytes as an earlier frame (a cached frame)"
        else:
            img = _decode(data, rec)
            rec["shot"] = len(frames)
            rec["size"] = None if img is None else [int(img.shape[1]), int(img.shape[0])]
            frames.append(img)
            jpegs.append(data)
        seen_bytes.add(h)
        shot_meta.append(rec)
    timing["captures_s"] = round(time.monotonic() - t_arr, 3)
    meta["captures"] = shot_meta
    # ---- back: re-checked from where the arm really is, with the gripper as it reads now
    check_stop("before the move back")
    st_b = c._live_state(cell, c.MotionError, "at the presenting pose: ")
    q_back = c._position(st_b, c.MotionError)
    r_back = c.gripper_reading(cell, c.MotionError, "at the presenting pose: ")
    back = c.check_path(geo, q_back, geo.q_source, gripper_reading_m=r_back)
    if not back.ok:
        raise c.MotionError("the return path check failed, NOT moving back (bring the arm back by hand / pendant): "
                            + "; ".join(back.problems))
    meta["path_back"] = c._path_meta(back)
    check_stop("before the move back")
    meta["move_back"] = c.move_j_checked(cell, geo, geo.q_source, speed, c.START_POSE, say, q_checked=q_back,
                                         reading_checked=r_back, at_source=False, exc=c.MotionError)
    moved[0] = False
    timing["move_back_s"] = meta["move_back"]["duration_s"]
    # ---- score (the arm is back; a scoring error is a 'no_view', never a pass)
    ts = time.monotonic()
    shot_results: list[ShotResult] = []
    try:
        size = next(((f.shape[1], f.shape[0]) for f in frames if f is not None), (1024, 768))
        view = expected_view(q_cap, size, opening)
        shot_results = analyse_shots(frames, opening, raw=True, view=view)
        res = score_shots(shot_results, colour, opening, mdl, face=face, grip=grip, q=q_cap)
        if not held:
            res.update(ok=False, verdict="no_view", reason="the gripper no longer holds the block at the presenting "
                                                             "pose (dropped?): " + res["reason"])
    except Exception as e:  # noqa: BLE001
        view = None
        res = _empty_result(colour, None, 0)
        res["reason"] = f"scoring failed ({type(e).__name__}: {e})"
    timing["score_s"] = round(time.monotonic() - ts, 3)
    timing["total_s"] = round(time.monotonic() - t0, 3)
    res["per_shot"] = [s.to_json() for s in shot_results]
    res["opening_mm"] = round(opening, 1)
    res["timing"] = timing
    files: list[str] = []
    if rec_dir is not None:
        for i, jp in enumerate(jpegs):
            if jp:
                (rec_dir / f"cam1_{i}.jpg").write_bytes(jp)
                files.append(str(rec_dir / f"cam1_{i}.jpg"))
        for s in shot_results:
            if s.crop is not None:
                cv2.imwrite(str(rec_dir / f"crop_{s.index}.png"), s.crop)
                files.append(str(rec_dir / f"crop_{s.index}.png"))
            if frames[s.index] is not None:
                cv2.imwrite(str(rec_dir / f"overlay_{s.index}.jpg"),
                            draw_overlay(to_upright(frames[s.index], True), s, view))
                files.append(str(rec_dir / f"overlay_{s.index}.jpg"))
        meta.update(finished=time.time(), result={k: v for k, v in res.items() if k != "per_shot"},
                    per_shot=res["per_shot"])
        (rec_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=_jsonable), encoding="utf-8")
        files.append(str(rec_dir / "meta.json"))
    res["files"] = files
    res["dir"] = str(rec_dir) if rec_dir is not None else None
    say(f"  cam1 inspection: {res['verdict']}" + (f" (score {res['score']:.2f} x tau)" if res.get("score") is not None
                                                  else "") + f": {res['reason']}")
    return res
