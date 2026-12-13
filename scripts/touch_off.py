"""Measure the cell by touch: source-bin walls and rim, the gripper, the fingertip length; and save named arm poses.

The source bin's inner floor bounds and wall top, the gripper's width map and fingertip rise, a check of the
fingertip length, and joint poses placed by hand. The table and bin-floor planes come from cam2 now:
scripts/board_plane.py (the ChArUco board's photos, +-1 mm) supersedes touching them with the soft pink fingertips
(+-3 mm on their length, and they squash); `table` / `bin` here refuse to overwrite a board_plane.py plane
without --force.

The program never drives the arm. It switches freedrive on, someone guides the arm by hand until the fingertips just
touch the surface (no pressing), and Enter records the tool point (TCP) once the arm is still. The only thing it
moves by itself is the gripper (in `gripper`, after a confirm; `table`, `bin`, `rim` and `tips` offer to close it).
Freedrive is switched off again (the arm then holds where it is) on exit, on Ctrl-C, on errors, on SIGTERM / SIGHUP (a
killed or closed terminal) and when the keyboard input ends. It only runs in a terminal with a person at the keyboard.

    python scripts/touch_off.py rim                # source bin: rim top, then 2 points on the inside of each wall
    python scripts/touch_off.py gripper            # per opening: gripper reading, ruler gap, fingertip rise
    python scripts/touch_off.py tips               # closed tips on the camera-measured table: their length (no save)
    python scripts/touch_off.py pose source_above  # save where the arm is (placed by hand) as a named pose
    python scripts/touch_off.py show               # what's saved, and whether the scripted picker may run live
    python scripts/touch_off.py table [--force]    # SUPERSEDED by scripts/board_plane.py table
    python scripts/touch_off.py bin [--force]      # SUPERSEDED by scripts/board_plane.py bin

Writes config/floor.json (table_plane_abc, table_z_m, plane_abc = the bin floor, source_bin = the bin's inner floor
bounds and wall top, as forgis.fallback_pick.FloorConfig reads them), config/gripper.json (empty_close_m,
open_width_m, width_map, delta_w_m, as GripperCalibration reads it) and entries of config/poses.json (as
forgis.cell.load_pose reads them).
Heights: z in the robot's base frame, metres, OF THE SURFACE (planes z = a*x + b*y + c, the rim top), as
board_plane.py writes them. The cell reports the TCP, 0.240 m from the flange (the stock 2F-140's fingertips; cam2's
calibration and every recording use it, so it stays), but our pink fingertips end 0.272 m from the flange, 32 mm
further along the tool's z axis (forgis/tool.py): every touch here is converted to that point (tip_point) before it is
used. Fingertip rise: the 2F-140's tips sit higher (nearer the flange) when open, so with open fingers touching the
table the closed tips' point is below the surface: rise(w) = table_z(x, y) - closed tips' z.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forgis.cell as cellmod  # noqa: E402
from forgis import tool  # noqa: E402
from forgis.cell import CellError, connect  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FLOOR = ROOT / "config" / "floor.json"
GRIPPER = ROOT / "config" / "gripper.json"
CLOSED_MAX_M = 0.016          # a reading below this counts as closed (an empty close reads ~0.0148)
STILL_RAD_S = 0.003           # every joint slower than this
STILL_SPREAD_M = 0.0003       # TCP spread over the sampling window
TILT_WARN_DEG, TILT_MAX_DEG = 3.0, 10.0
GRIP_FORCE_N = 20.0
DEFAULT_WIDTHS_M = [0.0148, 0.030, 0.045, 0.060, 0.075, 0.090, 0.110, 0.1384]

# rim, walls: WHAT touches each wall. Not the pink fingertips: they are soft (a touch someone can feel squashes them
# 1-3 mm, which puts the wall that much too far OUT, the unsafe side), tapered (5 mm from the tool axis at the tip, 22
# mm at the top, so the contact point moves with the height) and their width across is unmeasured. Instead the closed
# gripper's rigid aluminium finger block (its flat outer face 36-40 mm from the tool axis along the closing direction,
# tool x, in the ruler photos; from 68 to 78 mm above the pink tips) goes against the wall: the fingers close TOWARD
# the wall. Nothing lower sticks out further that way. The 2F-140's outer fingers higher up do (~58 mm beyond the pink
# tip's inner face, measured 2026-12-13: tool.OUTER_FINGERS_FROM_AXIS_M; from ~80 mm above the tips): if they are under
# the rim too they touch first and the wall comes out further IN (safe, the picker loses room), so rim prints a window
# of fingertip heights that keeps them over it.
# CONTACT_MM: the touching part's size, mm, along tool x and across tool y, each a LOWER bound (the safe side: the
# axis is at least that far from the wall; a bigger real part only puts the wall further in): along, 2 x
# tool.FINGER_BLOCK_OUTER_MIN_M (35 mm, under the photos' 36-40; NOT the 2F-140 CAD's 44.4 mm, which is its inner
# finger's knuckle higher up); across, 15.4 mm, the 2F-140 inner finger's rigid width (a touch with the fingers' side
# toward a wall comes out up to ~10 mm too far in). Calipers across both blocks' outer faces, gripper closed, give
# the first number (--contact-mm; never round up).
CONTACT_MM = (round(2000 * tool.FINGER_BLOCK_OUTER_MIN_M, 1), round(2000 * tool.INNER_FINGER_HALF_WIDTH_M, 1))
CONTACT_ABOVE_TIPS_M = tool.BLOCK_FACE_ABOVE_TIPS_M   # (0.068, 0.078): the touching face's bottom and top
FACE_UNDER_RIM_M = 0.005      # a wall touch's block face bottom at least this far under the rim (else PROBLEM)
OUTER_OVER_RIM_M = 0.003      # rim's window: the 2F-140's outer fingers at least this far over the rim (else WARNING)
WINDOW_SPARE_M = 0.010        # rim's window: the fingertips at least this far off the bin floor
DRAFT_DEG = 5.0               # the walls slope out going up (sim/cell.yaml guesses a 10 mm taper over 120 mm, 4.8
                              # deg): a wall touched h above the floor is taken to stand h * tan(this) further in there
                              # (h: the touching face's bottom, where a vertical face meets an outward-sloping wall)
INSET_MM = 2.0                # the saved rectangle is pulled in this much more on every side: touch scatter (0.5 mm
                              # per touch puts a corner up to ~1.5 mm out), rounded block corners, a steeper wall
AXIS_WARN_DEG = 3.0           # BinFootprint is axis-aligned: warn when the bin is turned more than this
WALL_AGREE_DEG = 2.0          # opposite / adjacent walls should agree on the turn to within this
WALL_SPREAD_M = 0.10          # the 2+ points on a wall at least this far apart along it (closer, and the wall's
                              # angle is too uncertain at the bin's far end)
OPPOSITE_MIN_M = 0.10         # opposite walls' touches at least this far apart (else one wall was touched twice)
SIDE_FACE_COS = math.cos(math.radians(45))    # a touch with the fingers' side (tool y) more toward the wall than this
BIN_SIDE_M = (0.20, 0.45)     # plausible inner floor side
BIN_DEPTH_M = (0.08, 0.16)    # plausible bin floor -> wall top
# poses: an *_above pose's fingertips must clear what fallback_pick's transit height clears (_effective_transit_z_m)
ABOVE_WALL_M = tool.TRANSIT_TIPS_ABOVE_WALL_M     # 0.12: fingertips over the source-bin wall top
ABOVE_TABLE_M = tool.TRANSIT_TIPS_ABOVE_TABLE_M   # 0.25: fingertips over the table
POSE_TILT_MAX_DEG = 10.0
POSE_NAME = re.compile(r"[a-z_]+")
FLOOR_ABOUT = ("Planes z = a*x + b*y + c (m, robot base frame), heights of the SURFACES themselves (not of the TCP). "
               "plane_abc / bin_floor_z_m: the source bin's floor; table_plane_abc / table_z_m: the table top (both by "
               "scripts/board_plane.py, cam2 photos of the ChArUco board; scripts/touch_off.py table / bin only with "
               "--force); source_bin: the source bin's inner floor bounds (x/y min/max, axis-aligned) and "
               "wall_top_z_m (its rim's highest point), by scripts/touch_off.py rim, touches converted from the TCP "
               "(0.240 m from the flange) to the pink fingertips (fingertip_from_tool0_m). Redo after moving the "
               "table or a bin.")
BOARD_PLANE = "board_plane"   # in a plane record's "method": measured by scripts/board_plane.py (cam2)
CHANGE_TIP_LENGTH = ("(1) FINGERTIP_FROM_TOOL0_M in forgis/tool.py AND gripper.pink_fingers.fingertip_from_tool0_m "
                     "in sim/cell.yaml (tests/test_fingertips.py fails while they differ), (2) rerun "
                     "sim/assets/make_urdf.py, (3) run both test suites; then `touch_off.py rim` again (source_bin "
                     "records the length it was measured with)")


def now_local() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def ask(prompt: str) -> str:
    """A line typed by the person. The input ending (stdin closed, Ctrl-D) is never an answer: it stops the program,
    and freedrive is switched off on the way out."""
    try:
        return input(prompt).strip()
    except (EOFError, OSError):         # Ctrl-D, stdin closed, or the terminal gone (EIO)
        raise SystemExit("\nno keyboard input (stdin ended): stopped, nothing more measured or saved") from None


def _say(*parts, err: bool = False) -> None:
    """print that never raises (a closed terminal must not stop freedrive being switched off)."""
    try:
        print(*parts, file=sys.stderr if err else sys.stdout, flush=True)
    except (OSError, ValueError):
        pass


def tool_tilt_deg(q: list[float]) -> float:
    """Angle between the tool's z axis and straight down."""
    x, y, z, w = q
    zx, zy, zz = 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, -zz / math.sqrt(zx * zx + zy * zy + zz * zz)))))


def tool_xy_axes(q) -> tuple[np.ndarray, np.ndarray]:
    """The tool's x (the fingers' closing direction) and y axes in the base frame, from tcp_pose's [qx, qy, qz, qw]."""
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    tx = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    ty = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])
    return tx, ty


def tool_z_axis(q) -> np.ndarray:
    """The tool's z axis (flange -> fingertips) in the base frame, from tcp_pose's [qx, qy, qz, qw]."""
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def tip_point(tcp_pose) -> np.ndarray:
    """The closed pink fingertips' ends (base frame, m) for a tcp_pose [x y z qx qy qz qw]: the TCP plus
    forgis.tool.FINGERTIP_BELOW_TCP_M (0.032) along the tool's z axis. A bare [x y z] is taken as tool straight down."""
    p = np.asarray(tcp_pose, dtype=float)
    axis = tool_z_axis(p[3:7]) if len(p) >= 7 else np.array([0.0, 0.0, -1.0])
    return p[:3] + tool.FINGERTIP_BELOW_TCP_M * axis


def still_sample(cell, seconds: float = 0.6, rate_hz: float = 20.0) -> dict | None:
    """Average TCP over a short window, or None if the arm moved during it."""
    poses, wrench = [], []
    for _ in range(int(seconds * rate_hz)):
        s = cell.state()
        if max(abs(v) for v in s["velocity"]) > STILL_RAD_S:
            return None
        poses.append(s["tcp_pose"])
        wrench.append(s.get("wrench") or [math.nan] * 6)
        time.sleep(1.0 / rate_hz)
    p = np.array(poses)
    if np.ptp(p[:, :3], axis=0).max() > STILL_SPREAD_M:
        return None
    return {"tcp_pose": p.mean(axis=0).tolist(), "joints": s["position"], "wrench": np.nanmean(wrench, axis=0).tolist(),
            "tilt_deg": tool_tilt_deg(p[-1, 3:].tolist()), "stamp": s["stamp"]}


def touch(cell, label: str) -> dict | None:
    """Wait for Enter with the fingertips touching, then a still sample. None = user quit."""
    while True:
        a = ask(f"  {label}: fingertips just touching (no pressing), hand still -> Enter  (q = done) ")
        if a.lower() == "q":
            return None
        r = still_sample(cell)
        if r is None:
            print("    the arm moved while sampling: hold it still and press Enter again")
            continue
        if r["tilt_deg"] > TILT_MAX_DEG:
            print(f"    the tool is tilted {r['tilt_deg']:.1f} deg from vertical (max {TILT_MAX_DEG}): straighten it, again")
            continue
        warn = f"  (tilted {r['tilt_deg']:.1f} deg)" if r["tilt_deg"] > TILT_WARN_DEG else ""
        x, y, z = r["tcp_pose"][:3]
        print(f"    TCP ({x * 1000:7.1f}, {y * 1000:7.1f}, {z * 1000:6.1f}) mm, fingertips z "
              f"{tip_point(r['tcp_pose'])[2] * 1000:6.1f} mm{warn}")
        return r


def fit_plane(pts: np.ndarray) -> tuple[list[float], np.ndarray]:
    A = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
    abc, *_ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    return abc.tolist(), pts[:, 2] - A @ abc


def plane_z(abc, x: float, y: float) -> float:
    return float(abc[0]) * x + float(abc[1]) * y + float(abc[2])


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _shown(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _write(path: Path, text: str) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    print(f"  saved {_shown(path)}")


def save(path: Path, data: dict) -> None:
    _write(path, json.dumps(data, indent=1) + "\n")


class Freedrive:
    """Freedrive on inside the block, off (the arm holds where it is) on the way out, whatever happens: an error,
    Ctrl-C (also a second one while switching off), SIGTERM / SIGHUP (main() turns them into Ctrl-C), the input
    ending."""

    def __init__(self, cell):
        self.cell, self.on = cell, False

    def __enter__(self):
        mode = self.cell.state()["mode"]
        if mode not in ("ready", "freedrive"):
            raise SystemExit(f"the arm is {mode!r}, not 'ready': fix that first (nothing was moved)")
        a = ask("  Someone holding the arm, someone at the e-stop? Enter switches freedrive ON (q = cancel) ")
        if a.lower() == "q":
            raise SystemExit("cancelled: freedrive not switched on, nothing measured")
        self.on = True                  # from here on, switch it off again whatever happens (also mid-call)
        try:
            _say("  freedrive:", self.cell.freedrive(True))
        except BaseException:
            self.off()                  # __exit__ isn't called when __enter__ fails
            raise
        return self

    def off(self) -> bool:
        """Switch freedrive off, retrying when a Ctrl-C lands during the call. True if a Ctrl-C was swallowed."""
        interrupted = False
        for _ in range(3):
            try:
                msg = self.cell.freedrive(False)
                self.on = False
                _say("  freedrive off:", msg)
                return interrupted
            except KeyboardInterrupt:
                interrupted = True
                _say("  (interrupted: switching freedrive off again)", err=True)
            except Exception as e:  # noqa: BLE001  (a timeout, the cell gone: say so, loudly)
                _say("  COULD NOT SWITCH FREEDRIVE OFF:", e, "-> switch it off on the pendant", err=True)
                return interrupted
        _say("  FREEDRIVE MAY STILL BE ON -> switch it off on the pendant", err=True)
        return interrupted

    def __exit__(self, exc_type, exc, tb):
        if self.on and self.off() and exc_type is None:
            raise KeyboardInterrupt     # the Ctrl-C swallowed while switching off still stops the program
        return False


def ensure_closed(cell) -> None:
    w = cell.gripper_state()["width"]
    if w <= CLOSED_MAX_M:
        return
    if ask(f"  The gripper reads {w * 1000:.1f} mm. Close it now (keep fingers clear)? [y/N] ").lower() != "y":
        raise SystemExit("needs the gripper closed: nothing measured")
    print("  gripper_close:", cell.gripper_close())


def camera_measured(rec) -> bool:
    """A floor.json plane record made by scripts/board_plane.py (cam2), which touches must not overwrite."""
    return isinstance(rec, dict) and BOARD_PLANE in str(rec.get("method", ""))


def refuse_superseded(kind: str, force: bool = False, quiet: bool = False) -> None:
    """table / bin: say board_plane.py supersedes touching; refuse (SystemExit) when floor.json already holds a
    board_plane.py plane for it, unless force. Reads only the file: call it before connecting or freedrive."""
    key, cmd = ("table", "table") if kind == "table" else ("bin_floor", "bin")
    if not quiet:
        print(f"NOTE: `scripts/board_plane.py {cmd}` (cam2 photos of the ChArUco board, +-1 mm) supersedes touching "
              "this plane with the soft pink fingertips (their length is known to +-3 mm and they squash).")
    rec = load(FLOOR).get(key)
    if camera_measured(rec) and not force:
        raise SystemExit(f"config/floor.json's {'table' if kind == 'table' else 'bin floor'} plane is from "
                         f"scripts/board_plane.py ({rec.get('measured', '?')}): not overwritten by touches. --force "
                         "replaces it anyway; `touch_off.py tips` checks the fingertip length against it instead")


def surface(cell, kind: str, min_points: int, force: bool = False) -> None:
    refuse_superseded(kind, force)
    where = ("the table top around the bins (spread out, >= 10 cm apart, not on tape or paper)" if kind == "table"
             else "the source bin's floor: its 4 corners (~3 cm in from the walls) and the centre")
    print(f"Touch {where} with the closed pink fingertips' ends. At least {min_points} points; q when done.")
    ensure_closed(cell)
    pts = []
    with Freedrive(cell):
        while True:
            r = touch(cell, f"point {len(pts) + 1}")
            if r is None:
                if len(pts) >= min_points:
                    break
                print(f"    need at least {min_points} points, have {len(pts)}")
                continue
            pts.append(r)
    P = np.array([tip_point(p["tcp_pose"]) for p in pts])      # the surface: the fingertips, not the TCP
    abc, res = fit_plane(P)
    tilt = math.degrees(math.atan(math.hypot(abc[0], abc[1])))
    span = np.ptp(P[:, :2], axis=0)
    print(f"  plane z = {abc[0]:+.5f} x {abc[1]:+.5f} y {abc[2]:+.5f}; tilt {tilt:.2f} deg; "
          f"mean z {P[:, 2].mean() * 1000:+.1f} mm; residual RMS {np.sqrt((res ** 2).mean()) * 1000:.2f} mm, "
          f"max {np.abs(res).max() * 1000:.2f} mm; span {span[0] * 100:.0f} x {span[1] * 100:.0f} cm")
    if np.abs(res).max() > 0.0015:
        print("  WARNING: a point is > 1.5 mm off the plane (pressed too hard, or not touching?): consider redoing")
    if span.min() < 0.08:
        print("  WARNING: points span < 8 cm in one direction: the tilt is poorly known")
    data = load(FLOOR)
    if camera_measured(data.get("table" if kind == "table" else "bin_floor")) and not force:   # written meanwhile
        raise SystemExit("board_plane.py saved this plane while you were touching: not overwritten (--force)")
    data["_about"] = FLOOR_ABOUT
    rec = {"measured": now_local(), "method": "fingertip touches (scripts/touch_off.py)",
           "fingertip_from_tool0_m": tool.FINGERTIP_FROM_TOOL0_M,
           "points": [[round(v, 5) for v in p] for p in P.tolist()],
           "tcp_points": [[round(v, 5) for v in p["tcp_pose"][:3]] for p in pts],
           "residual_mm": [round(v * 1000, 2) for v in res.tolist()], "tilt_deg": round(tilt, 3)}
    if kind == "table":
        data["table_plane_abc"] = abc
        data["table_z_m"] = float(P[:, 2].mean())
        data["table"] = rec
    else:
        data["plane_abc"] = abc
        data["bin_floor_z_m"] = float(P[:, 2].mean())
        data["bin_floor"] = rec
    save(FLOOR, data)
    if isinstance(data.get("source_bin"), dict):
        print(f"  note: source_bin (walls, rim) is from {data['source_bin'].get('measured', '?')}: if the bin or the "
              "table moved since, run `touch_off.py rim` again"
              + (" (`show` says NOT READY until rim is run with this bin floor)" if kind == "bin" else ""))


# ----- rim: the source bin's walls and wall top ---------------------------------------------------------------------

def bin_footprint(rim_tcp, walls, plane_abc, contact_mm=CONTACT_MM, draft_deg: float = DRAFT_DEG,
                  inset_mm: float = INSET_MM, contact_above_tips_m: float = CONTACT_ABOVE_TIPS_M[0]) -> dict:
    """The source bin's inner floor rectangle from touches (pure: no cell, no files).

    rim_tcp: tcp_poses [x, y, z, qx, qy, qz, qw] (or [x, y, z]: tool straight down) of the closed fingertips' ends
    touching the rim / handles from above. walls: 4 lists (one per wall, any order) of tcp_poses with the closed
    gripper's touching part (CONTACT_MM: an aluminium finger block's outer face) against the wall's inside face.
    plane_abc: the bin floor plane (its surface). contact_mm: the touching part's size along tool x and across tool y;
    contact_above_tips_m: its bottom's height above the fingertips. Every TCP is first moved to the pink fingertips
    (tip_point). Each touch is then moved up the tool axis to the touching part's bottom, out by how far that part
    reaches from the axis toward the wall (the axis is inside the wall by that much: too large a contact_mm puts the
    walls too far out), then in by the wall slope allowance (that point's height above the floor * tan(draft_deg)); a
    line is fitted per wall; the rectangle is the largest axis-aligned one inside the 4 lines over the bin's length
    (smaller than the bin when it is turned), then pulled in by inset_mm on every side. Raises ValueError when the
    walls can't be told apart."""
    if len(walls) != 4:
        raise ValueError(f"need 4 walls, got {len(walls)}")
    if not rim_tcp:
        raise ValueError("need at least one touch on the rim top")
    half = (contact_mm[0] / 2000.0, contact_mm[1] / 2000.0)
    tan_d = math.tan(math.radians(draft_deg))
    groups = []
    for i, pts in enumerate(walls):
        P = np.array([p[:7] for p in pts], dtype=float)
        if len(P) < 2:
            raise ValueError(f"wall {i + 1}: need 2+ points, have {len(P)}")
        c = P[:, :2].mean(axis=0)
        d = np.linalg.svd(P[:, :2] - c)[2][0]
        if np.ptp((P[:, :2] - c) @ d) < WALL_SPREAD_M:
            raise ValueError(f"wall {i + 1}: points less than {WALL_SPREAD_M * 100:.0f} cm apart along the wall")
        groups.append({"i": i, "P": P, "c": c, "d": d, "along_y": abs(d[1]) > abs(d[0])})
    xw = sorted((g for g in groups if g["along_y"]), key=lambda g: g["c"][0])
    yw = sorted((g for g in groups if not g["along_y"]), key=lambda g: g["c"][1])
    if len(xw) != 2 or len(yw) != 2:
        raise ValueError(f"the walls touched are {len(xw)} running along y and {len(yw)} along x; need 2 and 2 "
                         "(touch each of the 4 walls once, 2 points near its ends)")
    for axis, (lo, hi) in (("x", xw), ("y", yw)):
        k = 0 if axis == "x" else 1
        if hi["c"][k] - lo["c"][k] < OPPOSITE_MIN_M:
            raise ValueError(f"the two walls across {axis} were touched only {(hi['c'][k] - lo['c'][k]) * 1000:.0f} mm "
                             f"apart: one wall touched twice and its opposite not at all? (walls {lo['i'] + 1} and "
                             f"{hi['i'] + 1})")
    named = {"x_min": xw[0], "x_max": xw[1], "y_min": yw[0], "y_max": yw[1]}
    centre = np.mean([g["c"] for g in groups], axis=0)
    out: dict = {"walls": {}}
    lines = {}
    for name, g in named.items():
        d = g["d"]
        for _ in range(2):    # the wall's direction from the TCPs, then again from the wall points they give
            n = np.array([-d[1], d[0]])
            if n @ (g["c"] - centre) < 0:
                n = -n                                    # outward, into the wall
            floor_pts, touches = [], []
            for p in g["P"]:
                tx, ty = tool_xy_axes(p[3:7])
                tips = tip_point(p)
                face = tips - contact_above_tips_m * tool_z_axis(p[3:7])   # up the tool axis to the touching part
                reach = half[0] * abs(n @ tx[:2]) + half[1] * abs(n @ ty[:2])
                tips_above = tips[2] - plane_z(plane_abc, tips[0], tips[1])
                above = face[2] - plane_z(plane_abc, face[0], face[1])
                slope_in = max(0.0, above) * tan_d
                xy = face[:2] + (reach - slope_in) * n
                floor_pts.append(xy)
                ty_n = abs(float(n @ ty[:2])) / max(1e-9, float(np.linalg.norm(ty[:2])))
                touches.append({"tcp": [round(float(v), 6) for v in p[:7]], "reach_mm": round(reach * 1000, 2),
                                "above_floor_mm": round(tips_above * 1000, 1),
                                "contact_above_floor_mm": round(above * 1000, 1),
                                "slope_in_mm": round(slope_in * 1000, 2),
                                "tilt_deg": round(tool_tilt_deg(p[3:7].tolist()), 2),
                                "side_to_wall": bool(ty_n > SIDE_FACE_COS)})
            F = np.array(floor_pts)
            d = np.linalg.svd(F - F.mean(axis=0))[2][0]
        u, v = (F[:, 1], F[:, 0]) if name[0] == "x" else (F[:, 0], F[:, 1])
        s, a = np.polyfit(u, v, 1)                         # x = a + s*y (x walls), y = a + s*x (y walls)
        turn = math.degrees(-math.atan(s) if name[0] == "x" else math.atan(s))   # + = counter-clockwise from above
        lines[name] = (float(a), float(s))
        out["walls"][name] = {"turn_deg": round(turn, 3), "touches": touches}
    out["wall_lines"] = {k: [round(a, 6), round(s, 6)] for k, (a, s) in lines.items()}
    xc = float(np.mean(np.r_[named["x_min"]["P"][:, 0], named["x_max"]["P"][:, 0]]))
    yc = float(np.mean(np.r_[named["y_min"]["P"][:, 1], named["y_max"]["P"][:, 1]]))
    at = lambda name, t: lines[name][0] + lines[name][1] * t  # noqa: E731
    nominal = {"x_min": at("x_min", yc), "x_max": at("x_max", yc), "y_min": at("y_min", xc), "y_max": at("y_max", xc)}
    ys, xs = (nominal["y_min"], nominal["y_max"]), (nominal["x_min"], nominal["x_max"])
    safe = {"x_min": max(at("x_min", t) for t in ys), "x_max": min(at("x_max", t) for t in ys),
            "y_min": max(at("y_min", t) for t in xs), "y_max": min(at("y_max", t) for t in xs)}
    inset = float(inset_mm) / 1000.0
    final = {"x_min": safe["x_min"] + inset, "x_max": safe["x_max"] - inset,
             "y_min": safe["y_min"] + inset, "y_max": safe["y_max"] - inset}
    turns = [w["turn_deg"] for w in out["walls"].values()]
    rim_tips = [tip_point(p) for p in rim_tcp]
    wall_top = max(float(p[2]) for p in rim_tips)
    cx, cy = 0.5 * (final["x_min"] + final["x_max"]), 0.5 * (final["y_min"] + final["y_max"])
    out.update({
        **{k: float(v) for k, v in final.items()},
        "wall_top_z_m": wall_top,
        "unshrunk": {k: round(float(v), 5) for k, v in nominal.items()},
        "shrink_mm": {k: round(abs(safe[k] - nominal[k]) * 1000, 2) for k in safe},
        "inset_mm": float(inset_mm),
        "turn_deg": round(float(np.mean(turns)), 3),
        "inner_size_m": [round(final["x_max"] - final["x_min"], 5), round(final["y_max"] - final["y_min"], 5)],
        "depth_m": round(wall_top - plane_z(plane_abc, cx, cy), 5),
        "rim_points": [[round(float(v), 5) for v in p] for p in rim_tips],
        "contact_mm": [float(contact_mm[0]), float(contact_mm[1])],
        "contact_above_tips_m": float(contact_above_tips_m),
        "fingertip_from_tool0_m": tool.FINGERTIP_FROM_TOOL0_M,
        "draft_deg": float(draft_deg),
    })
    return out


def fingertip_window(depth_m: float) -> tuple[float, float]:
    """rim, walls: (lowest, highest) height of the closed fingertips' ends above the bin floor for a wall touch with
    the blocks' faces. hi (a hard limit: higher is a PROBLEM): the touching face's bottom FACE_UNDER_RIM_M under the
    rim. lo (advice: lower is safe but costs room): the 2F-140's outer fingers (further out than the blocks)
    OUTER_OVER_RIM_M over the rim, the tips at least WINDOW_SPARE_M off the floor. The window is only a few mm
    (the outer fingers are ~80 mm above the tips in the photos, the face's bottom 68): aim for hi. Empty (lo > hi)
    for a bin too shallow for it."""
    lo = max(WINDOW_SPARE_M, depth_m - tool.OUTER_FINGERS_ABOVE_TIPS_M + OUTER_OVER_RIM_M)
    hi = depth_m - CONTACT_ABOVE_TIPS_M[0] - FACE_UNDER_RIM_M
    return lo, hi


def footprint_checks(fp: dict, floor: dict) -> tuple[list[str], list[str]]:
    """(problems, warnings) for a bin_footprint() result against the rest of floor.json. A problem needs a yes to
    save; a warning is printed."""
    problems, warns = [], []
    for axis, size in zip("xy", fp["inner_size_m"]):
        if not BIN_SIDE_M[0] <= size <= BIN_SIDE_M[1]:
            problems.append(f"inner floor is {size * 1000:.0f} mm along {axis}, expected {BIN_SIDE_M[0] * 1000:.0f}-"
                            f"{BIN_SIDE_M[1] * 1000:.0f} mm")
    if not BIN_DEPTH_M[0] <= fp["depth_m"] <= BIN_DEPTH_M[1]:
        problems.append(f"the wall top is {fp['depth_m'] * 1000:.0f} mm above the bin floor plane, expected "
                        f"{BIN_DEPTH_M[0] * 1000:.0f}-{BIN_DEPTH_M[1] * 1000:.0f} mm (rim top touched? bin moved "
                        "since `bin`?)")
    turned = {k: w["turn_deg"] for k, w in fp["walls"].items()}
    worst = max(turned.values(), key=abs)
    if abs(worst) > AXIS_WARN_DEG:
        warns.append(f"the bin is turned {fp['turn_deg']:+.1f} deg (a wall {worst:+.1f} deg) from the robot's base "
                     f"axes (max {AXIS_WARN_DEG:g}): the picker's footprint is axis-aligned, so it was shrunk by "
                     f"{max(fp['shrink_mm']['x_min'], fp['shrink_mm']['x_max']):.1f} mm (x) and "
                     f"{max(fp['shrink_mm']['y_min'], fp['shrink_mm']['y_max']):.1f} mm (y) per side. Square the bin "
                     "to the robot and run rim again")
    spread = max(turned.values()) - min(turned.values())
    if spread > WALL_AGREE_DEG:
        each = ", ".join(f"{k} {v:+.1f}" for k, v in turned.items())
        warns.append(f"the walls disagree on the turn by {spread:.1f} deg ({each}): a bulging wall or a touch that "
                     "pressed? consider redoing")
    touches = [t for w in fp["walls"].values() for t in w["touches"]]
    depth = fp["depth_m"]
    lo, hi = fingertip_window(depth)
    face_bottom = fp.get("contact_above_tips_m", CONTACT_ABOVE_TIPS_M[0])
    if any(t["above_floor_mm"] < -3 for t in touches):
        problems.append("a wall touch is below the bin floor plane: the bin moved since `bin`, or a bad touch")
    over = [k for k, w in fp["walls"].items()
            if any((t["above_floor_mm"] / 1000 + face_bottom) > depth - FACE_UNDER_RIM_M for t in w["touches"])]
    if over:
        problems.append(f"wall(s) {', '.join(over)}: the fingertips were so high that the aluminium blocks' faces "
                        f"were not under the rim, so something narrower touched the wall and it comes out too far "
                        f"OUT. Touch with the fingertips {lo * 1000:.0f}-{hi * 1000:.0f} mm above the floor")
    low = [k for k, w in fp["walls"].items()
           if any(t["above_floor_mm"] / 1000 + tool.OUTER_FINGERS_ABOVE_TIPS_M < depth for t in w["touches"])]
    if low:
        warns.append(f"wall(s) {', '.join(low)} touched with the fingertips so low that the 2F-140's outer fingers "
                     f"({tool.OUTER_FINGERS_FROM_AXIS_M * 1000:.0f} mm out, from "
                     f"{tool.OUTER_FINGERS_ABOVE_TIPS_M * 1000:.0f} mm above the tips) were under the rim: they may "
                     f"have touched first, so these walls come out up to "
                     f"~{(tool.OUTER_FINGERS_FROM_AXIS_M - tool.FINGER_BLOCK_OUTER_MIN_M) * 1000:.0f} mm too far in "
                     f"(safe, the picker loses room). The window is {lo * 1000:.0f}-{hi * 1000:.0f} mm above the "
                     f"floor (aim for the top)")
    if any(t["tilt_deg"] > TILT_WARN_DEG for t in touches):
        warns.append(f"a wall touch had the tool tilted > {TILT_WARN_DEG:g} deg: up to a few mm off")
    side = [k for k, w in fp["walls"].items() if any(t.get("side_to_wall") for t in w["touches"])]
    if side:
        warns.append(f"wall(s) {', '.join(side)} touched with the fingers' side toward the wall (tool y): that "
                     f"side's width is unmeasured, so only {fp.get('contact_mm', CONTACT_MM)[1] / 2:.1f} mm is "
                     "credited and these walls come out up to ~10 mm too far in (safe, the picker loses room). Turn "
                     "the wrist so the fingers close TOWARD the wall (an aluminium block's flat face against it) and "
                     "run rim again")
    pts = (floor.get("bin_floor") or {}).get("points") or []
    out = [p for p in pts if not inside_walls(fp["wall_lines"], p, 0.005)]
    if out:
        problems.append(f"{len(out)} of the bin-floor touch points ({_xy_mm(out[0])} ...) are not inside these walls: "
                        "the bin moved since `bin`?")
    return problems, warns


def inside_walls(wall_lines: dict, p, margin_m: float = 0.0) -> bool:
    """(x, y) inside the 4 fitted wall lines at floor level (x = a + s*y for the x walls, y = a + s*x for the y
    walls), at least margin_m from each: the walls themselves, not the axis-aligned rectangle (which a turned bin
    shrinks at its corners)."""
    x, y = float(p[0]), float(p[1])
    at = lambda k, v: wall_lines[k][0] + wall_lines[k][1] * v  # noqa: E731
    return (at("x_min", y) + margin_m <= x <= at("x_max", y) - margin_m
            and at("y_min", x) + margin_m <= y <= at("y_max", x) - margin_m)


def _xy_mm(p) -> str:
    return f"({p[0] * 1000:.0f}, {p[1] * 1000:.0f}) mm"


def _collect(cell, label: str, min_points: int, spread_m: float = 0.0, note=None) -> list[dict]:
    """Touches until q, at least min_points (spread_m apart overall). q three times in a row with too few aborts.
    note(sample) -> str: printed after each touch."""
    pts, short = [], 0
    while True:
        r = touch(cell, f"{label} point {len(pts) + 1}")
        if r is None:
            P = np.array([p["tcp_pose"][:2] for p in pts]) if pts else np.zeros((0, 2))
            spread = float(np.ptp(P, axis=0).max()) if len(P) else 0.0
            if len(pts) >= min_points and spread >= spread_m:
                return pts
            short += 1
            if short >= 3:
                raise SystemExit("stopped: nothing saved")
            need = f"{min_points}+ points" + (f" >= {spread_m * 100:.0f} cm apart" if spread_m else "")
            print(f"    need {need} here, have {len(pts)} (q twice more to give up)")
            continue
        short = 0
        pts.append(r)
        if note is not None:
            print(f"    {note(r)}")


def rim(cell, contact_mm=CONTACT_MM, draft_deg: float = DRAFT_DEG, inset_mm: float = INSET_MM) -> None:
    floor = load(FLOOR)
    if floor.get("plane_abc") is None:
        raise SystemExit("measure the bin floor first (scripts/board_plane.py bin, or `touch_off.py bin`): the walls "
                         "are measured down to the bin floor plane")
    abc = floor["plane_abc"]
    print("Source bin, empty, gripper closed, tool straight down. Two parts, all in one freedrive:\n"
          "  1. the rim's HIGHEST point (a handle, or the rim's top edge): touch it from above with the pink\n"
          "     fingertips' ends; 1-3 points (both handles + a corner), q when done.\n"
          "  2. each of the 4 walls (any order), from inside the bin: turn the wrist so the fingers close TOWARD the\n"
          "     wall, then one aluminium finger block's flat outer face just touching the wall's inside face (NOT\n"
          "     the soft pink fingertips: they squash and taper); 2 points ~5 cm in from the wall's two ends (>= 10\n"
          "     cm apart), the fingertips' ends at the height printed after the rim (the 2F-140's outer fingers,\n"
          "     further out than the blocks, over the rim; the block under it). That is a 90 deg wrist turn between\n"
          "     the long and the short walls. q after each wall.")
    ensure_closed(cell)
    with Freedrive(cell):
        rims = _collect(cell, "rim top", 1)
        tops = [tip_point(r["tcp_pose"]) for r in rims]
        top = max(p[2] for p in tops)
        x, y = tops[0][:2]
        depth = top - plane_z(abc, x, y)
        lo, hi = fingertip_window(depth)
        if lo <= hi:
            print(f"  rim top z {top * 1000:.1f} mm, {depth * 1000:.0f} mm above the bin floor: touch the walls with "
                  f"the fingertips' ends {lo * 1000:.0f}-{hi * 1000:.0f} mm above the floor, as near {hi * 1000:.0f} "
                  f"as you can (never higher: the block's face must be under the rim; lower is safe but the 2F-140's "
                  "outer fingers may touch first)")
        else:
            print(f"  rim top z {top * 1000:.1f} mm, {depth * 1000:.0f} mm above the bin floor: too shallow for the "
                  "block's face to reach under the rim with the tips off the floor. Touch with the fingertips "
                  f"{WINDOW_SPARE_M * 1000:.0f} mm above the floor; rim will flag the walls (PROBLEM)")

        def height(r: dict) -> str:
            px, py, pz = tip_point(r["tcp_pose"])
            h = pz - plane_z(abc, px, py)
            where = ("low: the outer fingers may be under the rim (safe, costs room)" if h < lo else
                     ("too HIGH: the block's face is not under the rim, touch again lower" if h > hi else "ok"))
            return f"fingertips {h * 1000:.0f} mm above the floor ({where})"

        walls = []
        for i in range(4):
            print(f"  wall {i + 1} of 4")
            walls.append([p["tcp_pose"] for p in _collect(cell, f"wall {i + 1}", 2, WALL_SPREAD_M, height)])
    try:
        fp = bin_footprint([r["tcp_pose"] for r in rims], walls, abc, contact_mm, draft_deg, inset_mm)
    except ValueError as e:
        raise SystemExit(f"{e}: nothing saved") from None
    print(f"  rim top z {fp['wall_top_z_m'] * 1000:.1f} mm, {fp['depth_m'] * 1000:.0f} mm above the bin floor")
    print(f"  walls at the floor (touching part {contact_mm[0]:g} x {contact_mm[1]:g} mm, slope allowance "
          f"{draft_deg:g} deg):")
    for name, w in fp["walls"].items():
        t = w["touches"]
        print(f"    {name}: {fp['unshrunk'][name] * 1000:7.1f} mm, turned {w['turn_deg']:+.2f} deg; "
              f"{len(t)} points {min(v['above_floor_mm'] for v in t):.0f}-{max(v['above_floor_mm'] for v in t):.0f} mm "
              f"(fingertips) above the floor, reach {t[0]['reach_mm']:.1f} mm, slope in "
              f"{max(v['slope_in_mm'] for v in t):.1f} mm")
    sh = fp["shrink_mm"]
    print(f"  bin turned {fp['turn_deg']:+.2f} deg: rectangle shrunk by x {sh['x_min']:.1f} / {sh['x_max']:.1f} mm, "
          f"y {sh['y_min']:.1f} / {sh['y_max']:.1f} mm to stay inside the walls, then {fp['inset_mm']:g} mm more "
          "on every side (safety inset)")
    print(f"  inner floor x {fp['x_min'] * 1000:.1f} .. {fp['x_max'] * 1000:.1f} mm, y {fp['y_min'] * 1000:.1f} .. "
          f"{fp['y_max'] * 1000:.1f} mm ({fp['inner_size_m'][0] * 1000:.0f} x {fp['inner_size_m'][1] * 1000:.0f} mm)")
    problems, warns = footprint_checks(fp, floor)
    for w in warns:
        print("  WARNING:", w)
    for p in problems:
        print("  PROBLEM:", p)
    if problems and ask("  Save it anyway? [y/N] ").lower() != "y":
        raise SystemExit("not saved")
    data = load(FLOOR)
    data["_about"] = FLOOR_ABOUT
    rec = {k: fp[k] for k in ("x_min", "x_max", "y_min", "y_max", "wall_top_z_m")}
    rec["_about"] = ("Inner floor bounds (m, base frame, axis-aligned; shrunk to stay inside the walls if the bin is "
                     "turned, then inset_mm more on every side) and wall_top_z_m (z of the rim's highest point itself: "
                     "the pink fingertips' ends on it, fingertip_from_tool0_m from the flange). By "
                     "scripts/touch_off.py rim; walls: the raw touches (tcp [x y z qx qy qz qw], the cell's TCP), "
                     "each with an aluminium finger block's face (contact_mm) against the wall; bin_floor_measured: "
                     "the bin-floor measurement it was made with (bin floor redone since -> rerun rim).")
    rec["measured"] = now_local()
    rec["bin_floor_measured"] = (floor.get("bin_floor") or {}).get("measured")
    rec.update({k: v for k, v in fp.items() if k not in rec})
    data["source_bin"] = rec
    save(FLOOR, data)


# ----- named poses ----------------------------------------------------------------------------------------------------

def poses_path() -> Path:
    """config/poses.json, the very file forgis.cell.load_pose reads."""
    return cellmod.POSES


def save_poses(path: Path, poses: dict) -> None:
    """In config/poses.json's own layout: one key per line, each pose's values on one line."""
    items = list(poses.items())
    rows = []
    for i, (k, v) in enumerate(items):
        end = "," if i < len(items) - 1 else ""
        key = json.dumps(k, ensure_ascii=False)
        if isinstance(v, dict) and v:
            inner = ",\n".join(f"    {json.dumps(ik, ensure_ascii=False)}: {json.dumps(iv, ensure_ascii=False)}"
                               for ik, iv in v.items())
            rows.append(f"  {key}: {{\n{inner}\n  }}{end}")
        else:
            rows.append(f"  {key}: {json.dumps(v, ensure_ascii=False)}{end}")
    text = "{\n" + "\n".join(rows) + "\n}\n"
    if json.loads(text) != poses:
        raise RuntimeError("poses.json would not read back the same: not written")
    _write(path, text)


def above_z_needed(floor: dict, x: float, y: float) -> tuple[float, str] | None:
    """The lowest TCP z an *_above pose may have at (x, y), and why; None when neither table nor rim is measured.
    As fallback_pick's _effective_transit_z_m: the highest of (the fingertips) wall top + 0.12, table + 0.25, each
    + 0.032 from the fingertips up to the TCP, and forgis.cell.SAFE_Z_M (a TCP height)."""
    needs = []
    up = tool.FINGERTIP_BELOW_TCP_M
    sb = floor.get("source_bin") if isinstance(floor.get("source_bin"), dict) else {}
    if sb.get("wall_top_z_m") is not None:
        wt = float(sb["wall_top_z_m"])
        needs.append((tool.tcp_z_for_tips(wt + ABOVE_WALL_M),
                      f"source-bin wall top {wt:.3f} + {ABOVE_WALL_M:g} + fingertips {up:g}"))
    if floor.get("table_plane_abc") is not None:
        tz = plane_z(floor["table_plane_abc"], x, y)
        needs.append((tool.tcp_z_for_tips(tz + ABOVE_TABLE_M),
                      f"table {tz:.3f} + {ABOVE_TABLE_M:g} + fingertips {up:g}"))
    if not needs:
        return None
    needs.append((float(cellmod.SAFE_Z_M), f"forgis.cell.SAFE_Z_M {cellmod.SAFE_Z_M:g}"))
    return max(needs)


def pose(cell, name: str, force: bool = False, force_home: bool = False, here: bool = False) -> None:
    if not POSE_NAME.fullmatch(name) or name.startswith("_"):
        raise SystemExit(f"pose name {name!r}: lower-case letters and _ only, not starting with _ (e.g. source_above)")
    path = poses_path()
    if not path.is_file():
        raise SystemExit(f"{path} not found: it holds 'home' too, so it isn't started afresh here (git checkout it)")
    poses = load(path)
    if name == "home" and not force_home:
        raise SystemExit("refusing to replace 'home' (every program goes back there): --force-home if you mean it")
    if name in poses and name != "home" and not force:
        raise SystemExit(f"pose {name!r} exists ({poses[name].get('joints_deg')} deg): --force to replace it")
    above = name.endswith("_above")
    floor = load(FLOOR)
    if above and above_z_needed(floor, 0.0, 0.0) is None:
        raise SystemExit("an *_above pose is checked against the table and the source-bin rim: run "
                         "`scripts/board_plane.py table` (and `touch_off.py rim`) first")
    if not here:
        with Freedrive(cell):
            a = ask(f"  Guide the arm to '{name}' (tool straight down" + (", high over the bin" if above else "")
                    + "), let go -> Enter: freedrive goes off and the arm holds there  (q = cancel) ")
            if a.lower() == "q":
                print("  cancelled: nothing saved")
                return
    r = None
    for _ in range(5):
        mode = cell.state()["mode"]
        if mode != "ready":
            raise SystemExit(f"the arm is {mode!r}, not 'ready' (freedrive still on?): nothing saved")
        r = still_sample(cell)
        if r is not None:
            break
        time.sleep(0.5)
    if r is None:
        raise SystemExit("the arm kept moving: nothing saved")
    jd = [math.degrees(v) for v in r["joints"]]
    x, y, z = r["tcp_pose"][:3]
    tilt = r["tilt_deg"]
    print(f"  joints {[round(v, 2) for v in jd]} deg")
    print(f"  TCP ({x:.4f}, {y:.4f}, {z:.4f}) m, fingertips z {tip_point(r['tcp_pose'])[2]:.4f} m, tool {tilt:.1f} deg "
          "from straight down")
    problems = []
    try:
        caps = cell.capabilities()
        lo, hi = caps["joint_min"], caps["joint_max"]
        for n, v, a, b in zip(caps.get("joint_names") or range(6), r["joints"], lo, hi):
            if not a <= v <= b:
                problems.append(f"{n} {math.degrees(v):.1f} deg outside the cell's limits")
    except (CellError, AttributeError, KeyError) as e:
        print(f"  (joint limits not checked: {e})")
    if above:
        need, why = above_z_needed(floor, x, y)
        ok = z >= need
        print(f"  TCP z {z:.3f} m, needs >= {need:.3f} m ({why}): {'ok' if ok else 'TOO LOW'}")
        if not ok:
            problems.append(f"TCP z {z:.3f} m is {(need - z) * 1000:.0f} mm too low")
        ok = tilt <= POSE_TILT_MAX_DEG
        print(f"  tool {tilt:.1f} deg from straight down, max {POSE_TILT_MAX_DEG:g}: {'ok' if ok else 'TOO TILTED'}")
        if not ok:
            problems.append(f"tool tilted {tilt:.1f} deg")
    if problems:
        raise SystemExit("not saved: " + "; ".join(problems))
    poses = load(path)
    poses[name] = {"joints_deg": [round(v, 2) for v in jd],
                   "note": f"{now_local()}: placed by hand (scripts/touch_off.py pose); TCP ({x:.4f}, {y:.4f}, "
                           f"{z:.4f}) m, tool {tilt:.1f} deg from straight down."}
    save_poses(path, poses)


# ----- show ---------------------------------------------------------------------------------------------------------

def readiness() -> tuple[bool, list[tuple[str, str]]]:
    """The live gate of forgis.fallback_pick, item by item, from its own loaders: (ready, [(status, text)]).
    status: 'ok', 'MISSING' (blocks a live run), 'opt' (optional, not there), 'info'."""
    from forgis import fk
    from forgis.fallback_pick import FallbackPolicyRunner, FloorConfig, GripperCalibration

    items: list[tuple[str, str]] = []

    def add(ok: bool, text: str, required: bool = True) -> None:
        items.append(("ok" if ok else ("MISSING" if required else "opt"), text))

    try:
        fc = FloorConfig.load(FLOOR)
        gc = GripperCalibration.load(GRIPPER)
        runner = FallbackPolicyRunner(cell=None, floor=fc, gripper_calib=gc)
    except Exception as e:  # a broken file: the picker would fail the same way
        items.append(("MISSING", f"loading floor.json / gripper.json / the picker failed: {type(e).__name__}: {e}"))
        return False, items
    add(fc.has_table_z, "table plane, table_z_m (scripts/board_plane.py table)"
        + (f": {fc.table_z_m * 1000:+.1f} mm" if fc.has_table_z else ""))
    add(fc.has_plane_abc and fc.has_bin_floor_z, "bin floor plane, plane_abc + bin_floor_z_m (scripts/board_plane.py "
        "bin)" + (f": {fc.bin_floor_z_m * 1000:+.1f} mm" if fc.has_bin_floor_z else ""))
    sb = fc.source_bin
    add(sb is not None, "source_bin inner floor x/y bounds (touch_off.py rim)"
        + (f": x {sb.x_min * 1000:.0f}..{sb.x_max * 1000:.0f}, y {sb.y_min * 1000:.0f}..{sb.y_max * 1000:.0f} mm"
           if sb else ""))
    add(sb is not None and sb.has_wall_top_z, "source_bin wall_top_z_m (touch_off.py rim)"
        + (f": {sb.wall_top_z_m * 1000:+.1f} mm" if sb is not None and sb.has_wall_top_z else ""))
    floor = load(FLOOR)
    raw_sb = floor.get("source_bin")
    if isinstance(raw_sb, dict) and raw_sb.get("wall_top_z_m") is not None:
        made = raw_sb.get("fingertip_from_tool0_m")
        add(made == tool.FINGERTIP_FROM_TOOL0_M,
            "source_bin measured with the pink fingertips' length" if made == tool.FINGERTIP_FROM_TOOL0_M else
            ("source_bin's heights are TCP heights (measured before forgis/tool.py's fingertip correction): run "
             "`touch_off.py rim` again" if made is None else
             f"source_bin was measured with fingertips {made} m from the flange, forgis/tool.py now says "
             f"{tool.FINGERTIP_FROM_TOOL0_M}: run `touch_off.py rim` again"))
    if sb is not None and fc.bin_points:
        lines = raw_sb.get("wall_lines") if isinstance(raw_sb, dict) else None
        if isinstance(lines, dict) and set(lines) == {"x_min", "x_max", "y_min", "y_max"}:
            inside = all(inside_walls(lines, p) for p in fc.bin_points)
        else:
            inside = all(sb.x_min <= p[0] <= sb.x_max and sb.y_min <= p[1] <= sb.y_max for p in fc.bin_points)
        add(inside, "the bin-floor touch points lie inside the source bin's walls (else the bin moved between `bin` "
            "and `rim`)")
    if sb is not None and isinstance(raw_sb, dict) and "bin_floor_measured" in raw_sb:
        now_bf = (floor.get("bin_floor") or {}).get("measured")
        add(raw_sb["bin_floor_measured"] == now_bf,
            "source_bin made with the current bin-floor touch-off" if raw_sb["bin_floor_measured"] == now_bf else
            f"source_bin was made with the bin floor of {raw_sb['bin_floor_measured']}, the bin floor is now from "
            f"{now_bf}: did the bin move? run `touch_off.py rim` again")
    add(gc.source != "default", "gripper.json (touch_off.py gripper)")
    add(len(gc.width_table) >= 2, f"gripper widths by ruler (width_map with actual_mm): {len(gc.width_table)} "
        "(needs 2+; else the picker uses the PLAN.md formula)")
    gate = runner._require_live_calibration()
    add(gate is None, "fallback_pick live gate (_require_live_calibration): " + (gate or "passes"))
    joints: dict[str, list[float]] = {}
    for pname, required in ((runner.source_pose, True), (runner.kit_pose, True), (runner.reject_pose, True),
                            (runner.staging_pose, False)):
        what = f"pose {pname} (touch_off.py pose {pname})" + ("" if required else ", only for flips")
        try:
            j = cellmod.load_pose(pname)
        except (KeyError, OSError, ValueError) as e:
            add(False, f"{what}: {(e.args[0] if isinstance(e, KeyError) and e.args else e)}", required)
            continue
        if len(j) != 6:
            add(False, f"{what}: {len(j)} joints, not 6", required)
            continue
        joints[pname] = j
        T = fk.fk(np.radians(j))
        x, y, z = T[:3, 3]
        tilt = fk.tool_tilt_deg(T)
        need = above_z_needed(floor, x, y)
        ok = (need is None or z >= need[0]) and tilt <= POSE_TILT_MAX_DEG
        add(ok, f"{what}: TCP z {z:.3f} m" + (f" (needs >= {need[0]:.3f}: {need[1]})" if need else "")
            + f", tool {tilt:.1f} deg from down", required)
    if runner.source_pose in joints and len(joints) > 1:
        # the picker goes source_above -> (grasp, lift) -> kit/reject/staging with forgis.cell.go_home, whose
        # max_jump_deg refuses a joint travelling further than this (then with a block in the gripper)
        max_jump = float(inspect.signature(cellmod.go_home).parameters["max_jump_deg"].default)
        src = joints[runner.source_pose]
        jump, dest = max((max(abs(a - b) for a, b in zip(src, j)), n)
                         for n, j in joints.items() if n != runner.source_pose)
        add(jump <= max_jump, f"largest joint travel {runner.source_pose} <-> {dest}: {jump:.0f} deg "
            f"(forgis.cell.go_home refuses > {max_jump:g})")
    try:
        fk.load_floor(FLOOR)
        items.append(("info", "forgis.fk fence (learned policy) reads floor.json: ok"))
    except fk.FenceError as e:
        items.append(("info", f"forgis.fk fence (learned policy) refuses: {e}"))
    items.append(("info", f"picker transit height {runner._effective_transit_z_m():.3f} m"))
    return all(s != "MISSING" for s, _ in items), items


def show(raw: bool = False) -> bool:
    try:
        floor, grip, poses = load(FLOOR), load(GRIPPER), load(poses_path())
    except (OSError, ValueError) as e:
        print(f"a config file can't be read ({type(e).__name__}: {e}): fix or remove it\nNOT READY")
        return False
    if raw:
        for p, d in ((FLOOR, floor), (GRIPPER, grip), (poses_path(), poses)):
            print(_shown(p), json.dumps(d, indent=1) if p.is_file() else "(none yet)")
    print(f"{_shown(FLOOR)}:" + ("" if floor else " (none yet)"))
    for key, rec_key, label in (("table_plane_abc", "table", "table"), ("plane_abc", "bin_floor", "bin floor")):
        if floor.get(key) is not None:
            rec = floor.get(rec_key) or {}
            a, b, c = floor[key]
            print(f"  {label:9s} z = {a:+.5f} x {b:+.5f} y {c:+.5f}; {len(rec.get('points') or [])} points, tilt "
                  f"{rec.get('tilt_deg', '?')} deg, measured {rec.get('measured', '?')} by "
                  f"{rec.get('method', 'TCP touches (before the fingertip correction?)')}")
    sb = floor.get("source_bin")
    if isinstance(sb, dict):
        size = sb.get("inner_size_m") or [math.nan, math.nan]
        print(f"  source bin: x {sb.get('x_min', math.nan) * 1000:.1f} .. {sb.get('x_max', math.nan) * 1000:.1f} mm, "
              f"y {sb.get('y_min', math.nan) * 1000:.1f} .. {sb.get('y_max', math.nan) * 1000:.1f} mm "
              f"({size[0] * 1000:.0f} x {size[1] * 1000:.0f}); wall top "
              + (f"{sb['wall_top_z_m'] * 1000:.1f} mm" if sb.get("wall_top_z_m") is not None else "NOT MEASURED")
              + (f", depth {sb['depth_m'] * 1000:.0f} mm" if "depth_m" in sb else "")
              + (f", turned {sb['turn_deg']:+.2f} deg" if "turn_deg" in sb else "")
              + (f", shrink {sb['shrink_mm']} mm" if "shrink_mm" in sb else "")
              + (f", inset {sb['inset_mm']:g} mm" if "inset_mm" in sb else "")
              + f"; measured {sb.get('measured', '?')}")
    print(f"{_shown(GRIPPER)}:" + ("" if grip else " (none yet)"))
    if grip:
        wm = grip.get("width_map") or []
        print(f"  measured {grip.get('measured', '?')}; empty close {grip.get('empty_close_m', math.nan) * 1000:.1f} "
              f"mm, open {grip.get('open_width_m', math.nan) * 1000:.1f} mm; width map {len(wm)} (with ruler "
              f"{sum('actual_mm' in e for e in wm)}); fingertip rise {len(grip.get('delta_by_reading') or [])} points")
    print(f"{_shown(poses_path())}:")
    for k, v in poses.items():
        if not k.startswith("_") and isinstance(v, dict):
            print(f"  {k}: {v.get('joints_deg')} deg  ({v.get('note', '')})")
    ready, items = readiness()
    print("\nScripted picker (forgis.fallback_pick), live:")
    for status, text in items:
        print(f"  [{status:^7s}] {text}")
    print("READY" if ready else "NOT READY")
    return ready


def gripper(cell, widths: list[float]) -> None:
    floor = load(FLOOR)
    if "table_plane_abc" not in floor:
        raise SystemExit("measure the table first (scripts/board_plane.py table): the fingertip rise is measured "
                         "against the table plane")
    pa, pb, pc = floor["table_plane_abc"]
    print("For each opening: the gripper moves to it, you measure the gap between the pink fingertips with a ruler or "
          "calipers, then touch BOTH open pink fingertips to the table (flat area, tool vertical, no pressing: they "
          "squash).")
    width_map, rise = [], []
    for w in widths:
        a = ask(f"\n  Gripper to {w * 1000:.1f} mm (command). Hands clear of the fingers? Enter (s = skip, q = stop) ")
        if a.lower() == "q":
            break
        if a.lower() == "s":
            continue
        res = cell.gripper_move(w, GRIP_FORCE_N)
        time.sleep(0.3)
        reading = cell.gripper_state()["width"]
        print(f"    reached {res.get('width', math.nan) * 1000:.1f} mm, reading {reading * 1000:.1f} mm")
        entry = {"command_m": w, "reading_m": reading}
        while True:
            gap = ask("    ruler gap between the pink fingertips in mm (Enter = skip): ")
            try:
                if gap:
                    g = float(gap)
                    if not 0.0 <= g <= 160.0:
                        raise ValueError(gap)
                    entry["actual_mm"] = g
                break
            except ValueError:
                print("    a number of mm, 0-160 (or Enter to skip)")
        width_map.append(entry)
        with Freedrive(cell):
            r = touch(cell, f"open {reading * 1000:.0f} mm on the table")
        if r is None:
            continue
        x, y, z = tip_point(r["tcp_pose"])          # where the CLOSED tips' ends would be: under the surface
        d = (pa * x + pb * y + pc) - z
        print(f"    fingertip rise {d * 1000:+.1f} mm")
        rise.append({"reading_m": reading, "rise_m": d, "actual_mm": entry.get("actual_mm")})
    if not width_map:
        print(f"  nothing measured: {_shown(GRIPPER)} unchanged")
        return
    data = load(GRIPPER)
    data["_about"] = ("Robotiq 2F-140 with the pink fingertips on UR12e_2, by scripts/touch_off.py. width_map: "
                      "command_m sent to gripper_move, reading_m from gripper_state, actual_mm by ruler between the "
                      "pink fingertips. delta_w_m: fingertip rise (m) at each opening = how much higher the tips sit "
                      "than closed; TCP z for the open fingertips at height h over a surface z_s: z_s + h + "
                      "fingertip_below_tcp_m - rise.")
    data["fingertip_below_tcp_m"] = tool.FINGERTIP_BELOW_TCP_M
    data["measured"] = now_local()
    readings = [e["reading_m"] for e in width_map]
    if readings:
        data["empty_close_m"] = min(readings)
        data["open_width_m"] = max(readings)
    data["width_map"] = [e for e in width_map if "actual_mm" in e] or data.get("width_map", [])
    data["width_map_raw"] = width_map
    # a run with no table touches (or no ruler gaps) keeps the fingertip rise measured before, never an empty table
    data["delta_w_m"] = ([{"actual_mm": e["actual_mm"], "rise_m": e["rise_m"]} for e in rise
                          if e["actual_mm"] is not None] or data.get("delta_w_m", []))
    data["delta_by_reading"] = ([{"reading_m": e["reading_m"], "rise_m": e["rise_m"]} for e in rise]
                                or data.get("delta_by_reading", []))
    save(GRIPPER, data)


def implied_fingertip_m(tcp_pose, plane_abc) -> float:
    """The fingertip length (flange to the closed tips' ends, m) a touch of the plane z = a x + b y + c implies: the
    TCP's distance to the plane along the tool's z axis, plus the TCP's own 0.240."""
    p = np.asarray(tcp_pose, dtype=float)
    a, b, c = (float(v) for v in plane_abc)
    zx, zy, zz = tool_z_axis(p[3:7])
    d = (a * p[0] + b * p[1] + c - p[2]) / (zz - a * zx - b * zy)
    return tool.TCP_FROM_TOOL0_M + float(d)


def tips(cell, min_points: int) -> None:
    """Closed pink fingertips touching the camera-measured table (scripts/board_plane.py): the fingertip length the
    touches imply, against forgis/tool.py's. Saves nothing."""
    floor = load(FLOOR)
    if floor.get("table_plane_abc") is None or not camera_measured(floor.get("table")):
        raise SystemExit("needs the table measured by the camera first (scripts/board_plane.py table): checking the "
                         "fingertips against a plane they touched themselves proves nothing")
    abc = floor["table_plane_abc"]
    print(f"Touch the table (clear of the ChArUco board and tape, spread out) with the closed pink fingertips' ends, "
          f"tool straight down, JUST touching (they squash). At least {min_points} points; q when done.")
    ensure_closed(cell)
    with Freedrive(cell):
        pts = _collect(cell, "table", min_points,
                       note=lambda r: f"fingertips {implied_fingertip_m(r['tcp_pose'], abc) * 1000:.1f} mm from the "
                                      "flange")
    L = np.array([implied_fingertip_m(r["tcp_pose"], abc) for r in pts])
    now = tool.FINGERTIP_FROM_TOOL0_M
    print(f"  fingertips {L.mean() * 1000:.1f} mm from the flange (spread {np.ptp(L) * 1000:.1f} mm over {len(L)} "
          f"touches, longest {L.max() * 1000:.1f}); forgis/tool.py FINGERTIP_FROM_TOOL0_M = {now * 1000:.1f} mm, i.e. "
          f"{(L.mean() - now) * 1000:+.1f} mm off")
    print("  a LOWER bound: the soft tips squash when they touch (1-2 mm), which reads as shorter. Round UP (a longer "
          "number keeps the tips higher, the safe side); never adopt a shorter one from light touches alone")
    if abs(L.mean() - now) > 0.002:
        print(f"  more than 2 mm off. To change it: {CHANGE_TIP_LENGTH}")
    print("  nothing saved")


def _contact_mm(text: str) -> tuple[float, float]:
    t, w = (float(v) for v in text.split(","))
    if not (5 <= t <= 150 and 5 <= w <= 150):
        raise argparse.ArgumentTypeError("--contact-mm ALONG,ACROSS in mm, each 5-150")
    return t, w


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["table", "bin", "rim", "gripper", "tips", "pose", "show"])
    ap.add_argument("name", nargs="?", help="pose: the pose's name in config/poses.json, e.g. source_above")
    ap.add_argument("--points", type=int, default=5, help="minimum touch points for a plane")
    ap.add_argument("--widths", default=",".join(f"{w:g}" for w in DEFAULT_WIDTHS_M), help="gripper commands, m")
    ap.add_argument("--contact-mm", "--tip-mm", dest="contact_mm", type=_contact_mm, default=CONTACT_MM,
                    metavar="X,Y",
                    help=f"rim: the closed gripper's size where it touches the walls, mm, along the closing direction "
                         f"(across both aluminium blocks' outer faces) and across it (default {CONTACT_MM[0]:g},"
                         f"{CONTACT_MM[1]:g}: lower bounds from photos and the 2F-140 CAD; calipers are better, "
                         "never round up)")
    ap.add_argument("--draft-deg", type=float, default=DRAFT_DEG,
                    help="rim: how far the walls slope out going up, deg (0 = vertical walls)")
    ap.add_argument("--inset-mm", type=float, default=INSET_MM,
                    help=f"rim: pull the saved rectangle in this much more on every side, mm (default {INSET_MM:g})")
    ap.add_argument("--here", action="store_true", help="pose: take the arm where it stands (no freedrive)")
    ap.add_argument("--force", action="store_true",
                    help="pose: replace an existing pose; table / bin: replace a scripts/board_plane.py plane")
    ap.add_argument("--force-home", action="store_true", help="pose: allow replacing 'home'")
    ap.add_argument("--raw", action="store_true", help="show: also print the files as they are")
    args = ap.parse_args()
    if args.what == "show":
        show(args.raw)
        return 0
    if args.what == "pose" and not args.name:
        ap.error("pose needs a NAME, e.g. `touch_off.py pose source_above`")
    if not 0 <= args.draft_deg <= 10:
        ap.error("--draft-deg must be 0-10")
    if not 0 <= args.inset_mm <= 10:
        ap.error("--inset-mm must be 0-10")
    if args.what in ("table", "bin"):
        refuse_superseded(args.what, args.force, quiet=True)   # before connecting: a board_plane.py plane stays
    if not (args.what == "pose" and args.here) and not _stdin_is_terminal():
        ap.error("needs a person at this keyboard (stdin is not a terminal): run it in a terminal yourself, not from a "
                 "script or an agent's shell (it switches freedrive on and waits for Enter)")
    old = _signals_to_ctrl_c()
    try:
        cell = connect(timeout_s=30)
        if args.what in ("table", "bin"):
            surface(cell, args.what, max(3, args.points), args.force)
        elif args.what == "rim":
            rim(cell, args.contact_mm, args.draft_deg, args.inset_mm)
        elif args.what == "tips":
            tips(cell, max(3, args.points))
        elif args.what == "pose":
            pose(cell, args.name, args.force, args.force_home, args.here)
        else:
            gripper(cell, [float(v) for v in args.widths.split(",")])
    except KeyboardInterrupt as e:
        _say(f"\n  stopped ({e or 'Ctrl-C'})")
        return 1
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    return 0


def _stdin_is_terminal() -> bool:
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _signals_to_ctrl_c() -> dict:
    """SIGTERM (kill, a timeout) and SIGHUP (the terminal closed) act like Ctrl-C, so freedrive is switched off on the
    way out instead of the process just ending with the arm free. Returns the old handlers."""
    def interrupt(signum, frame):
        raise KeyboardInterrupt(signal.Signals(signum).name)

    old = {}
    for name in ("SIGTERM", "SIGHUP"):
        s = getattr(signal, name, None)
        if s is not None:
            old[s] = signal.signal(s, interrupt)
    return old


if __name__ == "__main__":
    raise SystemExit(main())
