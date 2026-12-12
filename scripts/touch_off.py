"""Measure the cell by touch: table and source-bin floor planes, and the gripper's width map and fingertip rise.

The program never drives the arm. It switches freedrive on, someone guides the arm by hand until the fingertips just
touch the surface (no pressing), and Enter records the tool point (TCP) once the arm is still. The only thing it
moves by itself is the gripper (in `gripper`, after a confirm). Freedrive is switched off again (the arm then holds
where it is) on exit, on Ctrl-C and on errors.

    python scripts/touch_off.py table              # 5+ points on the table top around the bins, gripper closed
    python scripts/touch_off.py bin                # 5+ points on the source bin's floor (corners + centre), closed
    python scripts/touch_off.py gripper            # per opening: gripper reading, ruler gap, fingertip rise
    python scripts/touch_off.py show               # print what's saved

Writes config/floor.json (table_plane_abc, table_z_m, plane_abc = the bin floor, as PR #2's FloorConfig reads it) and
config/gripper.json (empty_close_m, open_width_m, width_map, delta_w_m, as PR #2's GripperCalibration reads it).
Plane: z = a*x + b*y + c in the robot's base frame, metres, z of the TCP (the closed fingertips' ends, 0.240 m from
the flange) when the closed fingertips touch. Fingertip rise: the 2F-140's tips sit higher (nearer the flange) when
open, so with open fingers touching the table the TCP is below the surface: rise(w) = table_z(x, y) - tcp_z.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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


def now_local() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return "q"


def tool_tilt_deg(q: list[float]) -> float:
    """Angle between the tool's z axis and straight down."""
    x, y, z, w = q
    zx, zy, zz = 2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, -zz / math.sqrt(zx * zx + zy * zy + zz * zz)))))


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
        print(f"    TCP ({x * 1000:7.1f}, {y * 1000:7.1f}, {z * 1000:6.1f}) mm{warn}")
        return r


def fit_plane(pts: np.ndarray) -> tuple[list[float], np.ndarray]:
    A = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
    abc, *_ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    return abc.tolist(), pts[:, 2] - A @ abc


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"  saved {path.relative_to(ROOT)}")


class Freedrive:
    """Freedrive on inside the block, off (the arm holds where it is) on the way out, whatever happens."""

    def __init__(self, cell):
        self.cell, self.on = cell, False

    def __enter__(self):
        mode = self.cell.state()["mode"]
        if mode not in ("ready", "freedrive"):
            raise SystemExit(f"the arm is {mode!r}, not 'ready': fix that first (nothing was moved)")
        ask("  Someone holding the arm, someone at the e-stop? Enter switches freedrive ON ")
        print("  freedrive:", self.cell.freedrive(True))
        self.on = True
        return self

    def __exit__(self, *exc):
        if self.on:
            try:
                print("  freedrive off:", self.cell.freedrive(False))
            except CellError as e:
                print("  COULD NOT SWITCH FREEDRIVE OFF:", e, "-> switch it off on the pendant", file=sys.stderr)
        return False


def ensure_closed(cell) -> None:
    w = cell.gripper_state()["width"]
    if w <= CLOSED_MAX_M:
        return
    if ask(f"  The gripper reads {w * 1000:.1f} mm. Close it now (keep fingers clear)? [y/N] ").lower() != "y":
        raise SystemExit("needs the gripper closed: nothing measured")
    print("  gripper_close:", cell.gripper_close())


def surface(cell, kind: str, min_points: int) -> None:
    where = ("the table top around the bins (spread out, >= 10 cm apart, not on tape or paper)" if kind == "table"
             else "the source bin's floor: its 4 corners (~3 cm in from the walls) and the centre")
    print(f"Touch {where}. At least {min_points} points; q when done.")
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
    P = np.array([p["tcp_pose"][:3] for p in pts])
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
    data["_about"] = ("Touch-off planes z = a*x + b*y + c (m, robot base frame, z of the TCP = closed fingertips' "
                      "ends). plane_abc / bin_floor_z_m: the source bin's floor; table_plane_abc / table_z_m: the "
                      "table top. Made by scripts/touch_off.py; redo after moving the table or a bin.")
    rec = {"measured": now_local(), "points": [[round(v, 5) for v in p] for p in P.tolist()],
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


def gripper(cell, widths: list[float]) -> None:
    floor = load(FLOOR)
    if "table_plane_abc" not in floor:
        raise SystemExit("run `touch_off.py table` first: the fingertip rise is measured against the table plane")
    pa, pb, pc = floor["table_plane_abc"]
    print("For each opening: the gripper moves to it, you measure the gap between the finger pads with a ruler or "
          "calipers, then touch BOTH open fingertips to the table (flat area, tool vertical).")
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
        gap = ask("    ruler gap between the pads in mm (Enter = skip): ")
        entry = {"command_m": w, "reading_m": reading}
        if gap:
            entry["actual_mm"] = float(gap)
        width_map.append(entry)
        with Freedrive(cell):
            r = touch(cell, f"open {reading * 1000:.0f} mm on the table")
        if r is None:
            continue
        x, y, z = r["tcp_pose"][:3]
        d = (pa * x + pb * y + pc) - z
        print(f"    fingertip rise {d * 1000:+.1f} mm")
        rise.append({"reading_m": reading, "rise_m": d, "actual_mm": entry.get("actual_mm")})
    data = load(GRIPPER)
    data["_about"] = ("Robotiq 2F-140 on UR12e_2, by scripts/touch_off.py. width_map: command_m sent to "
                      "gripper_move, reading_m from gripper_state, actual_mm by ruler between the pads. delta_w_m: "
                      "fingertip rise (m) at each opening = how much higher the tips sit than closed; TCP z for "
                      "fingertips at height h over a surface z_s: z_s + h - rise.")
    data["measured"] = now_local()
    readings = [e["reading_m"] for e in width_map]
    if readings:
        data["empty_close_m"] = min(readings)
        data["open_width_m"] = max(readings)
    data["width_map"] = [e for e in width_map if "actual_mm" in e] or data.get("width_map", [])
    data["width_map_raw"] = width_map
    data["delta_w_m"] = [{"actual_mm": e["actual_mm"], "rise_m": e["rise_m"]} for e in rise if e["actual_mm"] is not None]
    data["delta_by_reading"] = [{"reading_m": e["reading_m"], "rise_m": e["rise_m"]} for e in rise]
    save(GRIPPER, data)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["table", "bin", "gripper", "show"])
    ap.add_argument("--points", type=int, default=5, help="minimum touch points for a plane")
    ap.add_argument("--widths", default=",".join(f"{w:g}" for w in DEFAULT_WIDTHS_M), help="gripper commands, m")
    args = ap.parse_args()
    if args.what == "show":
        for p in (FLOOR, GRIPPER):
            print(p.relative_to(ROOT), json.dumps(load(p), indent=1) if p.is_file() else "(none yet)")
        return 0
    cell = connect(timeout_s=30)
    try:
        if args.what in ("table", "bin"):
            surface(cell, args.what, max(3, args.points))
        else:
            gripper(cell, [float(v) for v in args.widths.split(",")])
    except KeyboardInterrupt:
        print("\n  stopped (Ctrl-C)")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
