"""--fast review, item 2 (Yubo 09:51): measure the arm's STOPPING DISTANCE high in free space.

A straight move_l of --len (20 cm) at --speed (0.15 m/s) from where the arm is, sideways (--dir), runs on one thread;
this thread watches the TCP and, once it has gone --at (8 cm) and is at speed, calls cell.stop(). The overshoot is the
TCP's travel from the moment of the stop() call to where it comes to rest. --joint instead: a move_j of the BASE joint
by --deg at --jspeed (0.25 rad/s), stopped 40 % of the way; overshoot in TCP mm and base degrees. --trigger monitor:
no stop() from here - press STOP in the cell monitor during the move (its latch file's time is the 'call').
(The pendant e-stop has no timestamp here: time it with --trigger monitor's numbers as the reference.)

Before ANY motion it refuses unless: the arm is 'ready' with jogging off, the TCP is >= --min-z (0.35 m) high, the tool
points straight down (<= 10 deg), and every point of the planned path (IK every 5 mm / every 0.5 deg, main's fk.py
keep_out_clearance) keeps the arm >= --min-gap (0.10 m) from the keep-out boxes (cam1 + bucket, stack) and the TCP over
the table (z >= --min-z). Between repeats it goes back to the start at 0.05 m/s (0.1 rad/s). --dry-run: the plan and
the checks, no motion. Someone at the e-stop (CLAUDE.md: a new way of moving the arm).

    python scripts/measure_stop.py --dry-run --dir y
    python scripts/measure_stop.py --dir y --repeat 3                    # move_l 0.15 m/s, stop() at 8 cm
    python scripts/measure_stop.py --joint --deg 25 --repeat 3            # move_j 0.25 rad/s, base joint
    python scripts/measure_stop.py --dir y --trigger monitor              # press STOP in the cell monitor
    (a negative direction: --dir=-y, with the '=')
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STOP_LATCH = Path(os.environ.get("FORGIS_STOP_LATCH") or Path.home() / ".forgis" / "stop_latch")


def load_fk_keepout():
    """main's forgis/fk.py (#56 keep-out boxes): FK_MAIN or this checkout's forgis/fk.py if it has keep_out_clearance."""
    for p in (os.environ.get("FK_MAIN"), str(ROOT / "forgis" / "fk.py")):
        if not p or not Path(p).exists():
            continue
        spec = importlib.util.spec_from_file_location("fk_keepout", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        if hasattr(m, "keep_out_clearance"):
            return m
    raise SystemExit("no fk.py with keep_out_clearance: set FK_MAIN=<checkout of main>/forgis/fk.py")


def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def check_path(fkm, ik, q_start, pose_start, pose_end=None, q_end=None, min_gap=0.10, min_z=0.35):
    """(ok, worst gap m, worst part, lowest tcp z) along a move_l (pose_start -> pose_end, IK) or move_j (joints)."""
    qs = []
    if q_end is not None:
        qs = [q_start + (q_end - q_start) * t for t in np.linspace(0, 1, 60)]
    else:
        a, b = np.asarray(pose_start[:3]), np.asarray(pose_end[:3])
        n = max(2, int(np.linalg.norm(b - a) / 0.005) + 1)
        q = q_start
        for t in np.linspace(0, 1, n):
            q = ik.solve_pose_ik(q, [*(a + (b - a) * t), *pose_start[3:7]])
            qs.append(q)
    worst, low = (9.0, "", ""), 9.0
    for q in qs:
        f = fkm.link_frames(q)
        g = min(fkm.keep_out_clearance(f))
        worst = min(worst, g)
        low = min(low, float(f["tcp"][2, 3]))
    return worst[0] >= min_gap and low >= min_z, worst, low


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", choices=("x", "-x", "y", "-y", "-z"), default="y",
                    help="move_l direction (base frame); -z: straight DOWN (the vertical stop for --fast-descent; give "
                    "--min-z for the lowest TCP z allowed, e.g. 0.25)")
    ap.add_argument("--len", type=float, default=0.20, help="move_l length, m")
    ap.add_argument("--speed", type=float, default=0.15, help="move_l speed, m/s")
    ap.add_argument("--at", type=float, default=0.08, help="stop() once the TCP has gone this far, m")
    ap.add_argument("--joint", action="store_true", help="move_j of the base joint instead")
    ap.add_argument("--deg", type=float, default=25.0, help="--joint: base joint travel, deg (sign = direction)")
    ap.add_argument("--jspeed", type=float, default=0.25, help="--joint: speed, rad/s")
    ap.add_argument("--trigger", choices=("script", "monitor", "manual"), default="script")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--min-z", type=float, default=0.35)
    ap.add_argument("--min-gap", type=float, default=0.10)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.speed > 0.15 or a.jspeed > 0.30:
        raise SystemExit("refusing: --speed <= 0.15 m/s, --jspeed <= 0.30 rad/s")
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from cell_api import Cell
    from forgis import ik_move
    fkm = load_fk_keepout()
    cell = Cell(os.environ["CELL_HOST"], int(os.environ["CELL_PORT"]), os.environ["CELL_TOKEN"])
    st = cell.state()
    jog = cell.jog_status().get("on") if hasattr(cell, "jog_status") else False
    p0 = [float(v) for v in st["tcp_pose"]]
    q0 = np.asarray(st["position"], float)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(quat_to_R(p0[3:7])[2, 2])))))
    print(f"arm mode {st['mode']}, jogging {jog}; TCP {np.round(p0[:3], 3).tolist()}, tool tilt {tilt:.1f} deg")
    if st["mode"] != "ready" or jog:
        raise SystemExit("not moving: the arm must be 'ready' with jogging off")
    if p0[2] < a.min_z + (a.len if a.dir == "-z" and not a.joint else 0.0) or tilt > 10:
        raise SystemExit(f"not moving: put the TCP >= {a.min_z} m up with the tool pointing down first")
    try:
        if a.joint:
            q1 = q0.copy()
            q1[0] += math.radians(a.deg)
            ok, worst, low = check_path(fkm, ik_move, q0, p0, q_end=q1, min_gap=a.min_gap, min_z=a.min_z)
        else:
            d = {"x": (1, 0, 0), "-x": (-1, 0, 0), "y": (0, 1, 0), "-y": (0, -1, 0), "-z": (0, 0, -1)}[a.dir]
            p1 = [p0[0] + d[0] * a.len, p0[1] + d[1] * a.len, p0[2] + d[2] * a.len, *p0[3:]]
            ok, worst, low = check_path(fkm, ik_move, q0, p0, pose_end=p1, min_gap=a.min_gap, min_z=a.min_z)
    except Exception as e:  # noqa: BLE001 - IK off the arm's reach / branch: no motion
        raise SystemExit(f"not moving: the path can't be checked ({type(e).__name__}: {e})")
    if a.joint:
        plan = f"move_j base {math.degrees(q0[0]):.1f} -> {math.degrees(q1[0]):.1f} deg at {a.jspeed} rad/s"
    else:
        plan = f"move_l {a.len * 100:.0f} cm along {a.dir} at {a.speed} m/s, stop at {a.at * 100:.0f} cm"
    print(f"plan: {plan}; trigger {a.trigger}; worst keep-out gap {worst[0] * 1000:.0f} mm ({worst[1]} vs {worst[2]}), "
          f"lowest TCP z {low:.3f} -> {'OK' if ok else 'REFUSED'}")
    if not ok or a.dry_run:
        return 0 if ok else 1
    results = []
    for k in range(a.repeat):
        err = {}

        def run():
            try:
                if a.joint:
                    cell.move_j([float(v) for v in q1], speed=a.jspeed)
                else:
                    cell.move_l(p1, speed=a.speed)
            except Exception as e:  # noqa: BLE001 - 'stopped ...' is the expected ending
                err["e"] = str(e)

        latch0 = STOP_LATCH.stat().st_mtime if STOP_LATCH.exists() else 0.0
        th = threading.Thread(target=run, daemon=True)
        t0 = time.time()
        th.start()
        trail, called = [], None
        while th.is_alive() and time.time() - t0 < 30:
            s = cell.state()
            p = np.asarray(s["tcp_pose"][:3], float)
            trail.append((time.time(), p, float(s["position"][0])))
            gone = float(np.linalg.norm(p - np.asarray(p0[:3])))
            if called is None:
                if a.trigger == "script" and ((not a.joint and gone >= a.at) or
                                              (a.joint and abs(trail[-1][2] - q0[0]) >= abs(math.radians(a.deg)) * 0.4)):
                    called = trail[-1]
                    cell.stop()
                elif a.trigger == "monitor" and STOP_LATCH.exists() and STOP_LATCH.stat().st_mtime > latch0:
                    called = trail[-1]
        th.join(timeout=10)
        time.sleep(0.5)
        s = cell.state()
        pf = np.asarray(s["tcp_pose"][:3], float)
        if called is None:
            print(f"  run {k + 1}: no stop was triggered ({err.get('e', 'move finished')}) - nothing measured")
        else:
            before = [t for t in trail if called[0] - 0.15 <= t[0] <= called[0] - 0.05]  # speed over ~0.1 s
            v = (float(np.linalg.norm(called[1] - before[0][1])) / max(1e-3, called[0] - before[0][0])) if before else 0.0
            over = float(np.linalg.norm(pf - called[1]))
            jover = math.degrees(abs(float(s["position"][0]) - called[2]))
            results.append({"overshoot_mm": over * 1000, "base_deg": jover, "speed_at_call": v, "ended": err.get("e")})
            print(f"  run {k + 1}: TCP went {over * 1000:.1f} mm after the stop (speed then ~{v:.3f} m/s"
                  + (f", base {jover:.2f} deg" if a.joint else "") + f"); move ended: {err.get('e', 'finished')}")
        if k < a.repeat - 1:  # back to the start, slowly - only if the arm is 'ready' again
            if cell.state()["mode"] != "ready":
                print(f"  the arm is '{cell.state()['mode']}' after the stop: not going back on my own - stopping here")
                break
            if a.joint:
                cell.move_j([float(v) for v in q0], speed=0.10)
            else:
                cell.move_l(p0, speed=0.05)
    if results:
        worst_mm = max(r["overshoot_mm"] for r in results)
        print(f"\nstopping distance: worst {worst_mm:.1f} mm over {len(results)} run(s) "
              f"({'move_j %.2f rad/s' % a.jspeed if a.joint else 'move_l %.2f m/s' % a.speed}, trigger {a.trigger})")
        out = ROOT / "data" / "measure_stop.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "plan": plan, "trigger": a.trigger,
                                "runs": results}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
