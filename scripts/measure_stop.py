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

    Yubo's review (10:44): connect via forgis.cell.connect (NEVER Cell(...) by hand: a wrong argument order puts
    the token into the error text); the start is pinned to home (+-1 cm); typed GO before each run; no automatic return
    after a monitor / e-stop trigger; braking measured from the deceleration onset, latency (send -> onset) separately;
    a run is INVALID unless the speed at the send was >= 95 % of the commanded one; move_l at the bench's 0.8 m/s^2.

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


def speed_at(trail, t):
    """TCP speed (m/s) over ~0.1 s ending at time t, from (time, xyz, base) samples."""
    win = [x for x in trail if t - 0.12 <= x[0] <= t]
    if len(win) < 2:
        return 0.0
    return float(np.linalg.norm(win[-1][1] - win[0][1])) / max(1e-3, win[-1][0] - win[0][0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", choices=("x", "-x", "y", "-y", "-z"), default="y",
                    help="move_l direction (base frame); -z: straight DOWN (give --min-z, e.g. 0.25). "
                    "A negative one needs the '=': --dir=-y")
    ap.add_argument("--len", type=float, default=0.20, help="move_l length, m (max 0.25)")
    ap.add_argument("--speed", type=float, default=0.15, help="move_l speed, m/s (max 0.15)")
    ap.add_argument("--accel", type=float, default=0.8, help="move_l acceleration, m/s^2 (the bench's)")
    ap.add_argument("--at", type=float, default=0.5, help="send stop() at this fraction of the move (mid-cruise)")
    ap.add_argument("--joint", action="store_true", help="move_j of the base joint by --deg instead")
    ap.add_argument("--to", default=None, help="move_j to this named pose instead (e.g. reject_above: shoulder-led)")
    ap.add_argument("--deg", type=float, default=25.0, help="--joint: base joint travel, deg (max 30)")
    ap.add_argument("--jspeed", type=float, default=0.25, help="--joint/--to: speed, rad/s (max 0.30)")
    ap.add_argument("--trigger", choices=("script", "monitor"), default="script",
                    help="script: stop() from here; monitor: press STOP in the cell monitor during the move")
    ap.add_argument("--held", action="store_true", help="a block is held (logged; needs the gripper stopped on it)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--min-z", type=float, default=0.35)
    ap.add_argument("--min-gap", type=float, default=0.10)
    ap.add_argument("--home-tol", type=float, default=0.01, help="start within this of home's TCP, m")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.speed > 0.15 or a.jspeed > 0.30 or a.len > 0.25 or abs(a.deg) > 30:
        raise SystemExit("refusing: --speed <= 0.15 m/s, --jspeed <= 0.30 rad/s, --len <= 0.25 m, |--deg| <= 30")
    from forgis import ik_move
    from forgis.cell import connect, load_pose
    fkm = load_fk_keepout()
    cell = connect(timeout_s=2.0)
    st = cell.state()
    jog = cell.jog_status().get("on") if hasattr(cell, "jog_status") else False
    p0 = [float(v) for v in st["tcp_pose"]]
    q0 = np.asarray(st["position"], float)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, -float(quat_to_R(p0[3:7])[2, 2])))))
    T_home = fkm.fk(np.radians(load_pose("home")))
    off_home = float(np.linalg.norm(np.asarray(p0[:3]) - T_home[:3, 3]))
    print(f"arm mode {st['mode']}, jogging {jog}; TCP {np.round(p0[:3], 3).tolist()} ({off_home * 1000:.0f} mm from "
          f"home), tool tilt {tilt:.1f} deg")
    if st["mode"] != "ready" or jog:
        raise SystemExit("not moving: the arm must be 'ready' with jogging off")
    if off_home > a.home_tol or tilt > 10:
        raise SystemExit("not moving: start at home (python scripts/go_home.py), tool pointing down")
    if a.held:
        gs = cell.gripper_state()
        print(f"gripper reading {float(gs.get('width') or 0) * 1000:.1f} (a held block: the fingers stopped on it)")
    q1 = p1 = None
    try:
        if a.to:
            q1 = np.radians(load_pose(a.to))
            ok, worst, low = check_path(fkm, ik_move, q0, p0, q_end=q1, min_gap=a.min_gap, min_z=0.0)
            plan = f"move_j home -> {a.to} at {a.jspeed} rad/s"
        elif a.joint:
            q1 = q0.copy()
            q1[0] += math.radians(a.deg)
            ok, worst, low = check_path(fkm, ik_move, q0, p0, q_end=q1, min_gap=a.min_gap, min_z=a.min_z)
            plan = f"move_j base {math.degrees(q0[0]):.1f} -> {math.degrees(q1[0]):.1f} deg at {a.jspeed} rad/s"
        else:
            d = {"x": (1, 0, 0), "-x": (-1, 0, 0), "y": (0, 1, 0), "-y": (0, -1, 0), "-z": (0, 0, -1)}[a.dir]
            p1 = [p0[0] + d[0] * a.len, p0[1] + d[1] * a.len, p0[2] + d[2] * a.len, *p0[3:]]
            ok, worst, low = check_path(fkm, ik_move, q0, p0, pose_end=p1, min_gap=a.min_gap, min_z=a.min_z)
            plan = f"move_l {a.len * 100:.0f} cm along {a.dir} at {a.speed} m/s ({a.accel} m/s^2), stop at {a.at:.0%}"
    except Exception as e:  # noqa: BLE001 - IK off the arm's reach / branch: no motion
        raise SystemExit(f"not moving: the path can't be checked ({type(e).__name__}: {e})")
    print(f"plan: {plan}; trigger {a.trigger}{'; held block' if a.held else ''}; worst keep-out gap "
          f"{worst[0] * 1000:.0f} mm ({worst[1]} vs {worst[2]}), lowest TCP z {low:.3f} -> {'OK' if ok else 'REFUSED'}")
    if not ok or a.dry_run:
        return 0 if ok else 1
    v_cmd = a.speed if p1 is not None else None
    results = []
    for k in range(a.repeat):
        if input(f"run {k + 1}/{a.repeat}: someone at the e-stop? type GO: ").strip() != "GO":
            print("not GO: stopping")
            break
        err = {}

        def run():
            try:
                if q1 is not None:
                    cell.move_j([float(v) for v in q1], speed=a.jspeed)
                else:
                    cell.move_l(p1, speed=a.speed, acceleration=a.accel)
            except Exception as e:  # noqa: BLE001 - 'stopped ...' is the expected ending
                err["e"] = str(e)

        latch0 = STOP_LATCH.stat().st_mtime if STOP_LATCH.exists() else 0.0
        if p1 is not None:  # the move's own timing: ramp up, cruise, ramp down; send at --at of the way, mid-cruise
            ramp = a.speed / a.accel
            t_send = ramp + max(0.0, a.at * a.len - 0.5 * a.speed * ramp) / a.speed
        else:
            t_send = None
        th = threading.Thread(target=run, daemon=True)
        t0 = time.time()
        th.start()
        trail, sent = [], None
        while th.is_alive() and time.time() - t0 < 30:
            s_ = cell.state()
            stamp = float(s_.get("stamp") or time.time())
            trail.append((stamp, np.asarray(s_["tcp_pose"][:3], float), float(s_["position"][0])))
            if sent is None:
                if a.trigger == "script" and (
                        (t_send is not None and time.time() - t0 >= t_send) or
                        (t_send is None and abs(trail[-1][2] - q0[0]) >= abs(q1[0] - q0[0]) * 0.5 and q1[0] != q0[0]) or
                        (t_send is None and a.to and float(np.linalg.norm(trail[-1][1] - np.asarray(p0[:3]))) > 0.10)):
                    sent = (stamp, trail[-1][1], trail[-1][2])
                    cell.stop()
                elif a.trigger == "monitor" and STOP_LATCH.exists() and STOP_LATCH.stat().st_mtime > latch0:
                    sent = (stamp, trail[-1][1], trail[-1][2])
        th.join(timeout=10)
        time.sleep(0.5)
        s_ = cell.state()
        pf = np.asarray(s_["tcp_pose"][:3], float)
        if sent is None:
            print(f"  run {k + 1}: INVALID - no stop was triggered ({err.get('e', 'move finished')})")
            results.append({"valid": False, "why": "no stop"})
        else:
            v_send = speed_at(trail, sent[0])
            # deceleration onset: the first sample after the send where the speed falls under 90 % of the send's
            onset = next((x for x in trail if x[0] > sent[0] and speed_at(trail, x[0]) < 0.9 * v_send), None)
            braking = float(np.linalg.norm(pf - onset[1])) if onset is not None else float("nan")
            latency = (onset[0] - sent[0]) if onset is not None else float("nan")
            valid = onset is not None and (v_cmd is None or v_send >= 0.95 * v_cmd) and "stopped" in (err.get("e") or "")
            total = float(np.linalg.norm(pf - sent[1]))
            results.append({"valid": valid, "braking_mm": braking * 1000, "latency_s": latency,
                            "from_send_mm": total * 1000, "speed_at_send": v_send, "ended": err.get("e"),
                            "held": a.held})
            print(f"  run {k + 1}: {'VALID' if valid else 'INVALID'} - braking {braking * 1000:.1f} mm from the onset, "
                  f"latency {latency:.2f} s, {total * 1000:.1f} mm from the send; speed then {v_send:.3f} m/s; "
                  f"move ended: {err.get('e', 'finished')}")
        if a.trigger == "monitor":
            print("  monitor trigger: not going back by myself - home the arm (go_home.py), then rerun")
            break
        if k < a.repeat - 1:
            if cell.state()["mode"] != "ready":
                print(f"  the arm is '{cell.state()['mode']}': not going back by myself - stopping")
                break
            if input("back to the start slowly? type GO: ").strip() != "GO":
                break
            if q1 is not None:
                cell.move_j([float(v) for v in q0], speed=0.10)
            else:
                cell.move_l(p0, speed=0.05)
    good = [r for r in results if r.get("valid")]
    if good:
        worst_b = max(r["braking_mm"] for r in good)
        worst_l = max(r["latency_s"] for r in good)
        v = a.speed if p1 is not None else max(r["speed_at_send"] for r in good)
        print(f"\nVALID runs {len(good)}/{len(results)}: worst braking {worst_b:.1f} mm, worst latency {worst_l:.2f} s "
              f"-> margin = braking + latency x v = {worst_b + worst_l * v * 1000:.1f} mm")
    out = ROOT / "data" / "measure_stop.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "plan": plan, "trigger": a.trigger,
                            "runs": results}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
