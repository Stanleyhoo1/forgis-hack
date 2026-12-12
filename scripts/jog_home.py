"""Jog with the gamepad, plus laptop keys to send the arm home.

    python scripts/jog_home.py              # jogging on; type a key + Enter
    python scripts/jog_home.py --pose source_above

Keys (type the letter, then Enter):
    h   stop jogging -> raise the tool (straight up; if the cell refuses, straight up while turning the tool like
        the pose; then a smaller lift; skipped if already >= 0.20 m) -> if the gripper is spun > 200 deg from the
        pose, spin ONLY wrist_3 back (unwinds the cables) -> joint-move to the pose -> jogging back on
    d   dry run of the home move: prints the joint travel and checks, moves nothing
    r   set the recording task for the pad's Start button: asks the colour (blue/black/beige), then
        record_start(JSON {"stage1": "approach and inspect the <colour> terminal block", "colour": ...})
        + record_stop(keep=False). Do it before each colour change: Start reuses the LAST task.
    j   turn jogging back on (e.g. after a stop)
    s   STOP: cell.stop() (ends jogging and any move)
    q   stop jogging and quit

The home move is forgis.cell.go_home (Yubo's): refuses if the arm isn't 'ready', the pose is outside the joint
limits or a joint would travel > 200 deg; Ctrl-C during the move stops the arm. Poses come from config/poses.json.
Keep someone at the e-stop: nothing checks collisions while jogging.
"""

from __future__ import annotations

import argparse
import math
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forgis.cell as _fc  # noqa: E402
from forgis.cell import POSES, CellError, MoveRefused, connect, go_home, load_pose  # noqa: E402

LIFT_SPEED = getattr(_fc, "LIFT_SPEED", 0.05)  # tolerate renames in forgis.cell (e.g. the fingertip PR #22)
SAFE_Z_M = getattr(_fc, "SAFE_Z_M", 0.25)
try:  # the team's transit height (tips well above the bin rims), when forgis/tool.py has it
    from forgis.tool import transit_tcp_z_m as _transit  # noqa: E402
    SAFE_Z_M = max(SAFE_Z_M, float(_transit()))
except Exception:  # noqa: BLE001 - older main, or a different signature: keep 0.25
    pass

CLEAR_Z_M = 0.20  # TCP z: fingertips (32 mm lower) ~6 cm above the 120 mm bin rims; joint-move home from here is OK


def wait_ready(cell, timeout_s: float = 5.0) -> str:
    """Wait until the arm reports 'ready' after jog_stop(); returns the last mode seen."""
    end, mode = time.monotonic() + timeout_s, "?"
    while time.monotonic() < end:
        mode = cell.state().get("mode", "?")
        if mode == "ready":
            break
        time.sleep(0.2)
    return mode


def unwind_wrist3(cell, pose: str, speed: float = 0.25, max_jump_deg: float = 200.0) -> bool:
    """If only the gripper's spin (wrist_3) is too far from the pose for go_home, spin it back first.

    Lifts the tool straight up to SAFE_Z_M if it's low (same orientation), then a joint move that changes ONLY
    wrist_3, to the pose's wrist_3 angle (other joints stay where they are). Turning toward the pose's angle unwinds
    the gripper/camera cables. Returns True if it moved. Ctrl-C stops the arm.
    """
    state = cell.state()
    if state["mode"] != "ready":
        raise MoveRefused(f"the arm is {state['mode']!r}, not 'ready'")
    now = list(state["position"])
    target_w3 = math.radians(load_pose(pose)[5])
    others = max(abs(math.degrees(t) - math.degrees(c)) for t, c in zip([math.radians(v) for v in load_pose(pose)[:5]], now[:5]))
    w3_travel = abs(math.degrees(target_w3 - now[5]))
    if w3_travel <= max_jump_deg:
        return False
    if others > max_jump_deg:
        raise MoveRefused(f"other joints also travel {others:.0f} deg; not unwinding automatically")
    print(f"  unwinding wrist_3: {math.degrees(now[5]):.0f} -> {math.degrees(target_w3):.0f} deg "
          f"({w3_travel:.0f} deg at {speed} rad/s, ~{math.radians(w3_travel) / speed:.0f} s); Ctrl-C stops")
    try:
        tcp = list(state["tcp_pose"])
        if tcp[2] < CLEAR_Z_M:  # smart_home has already raised it; only lifts when called on its own
            print("  lift:", cell.move_l(tcp[:2] + [SAFE_Z_M] + tcp[3:], speed=LIFT_SPEED))
            now = list(cell.state()["position"])
        print("  move_j:", cell.move_j(now[:5] + [target_w3], speed=speed))
    except KeyboardInterrupt:
        print("  Ctrl-C:", cell.stop())
        raise
    return True


def _refused(e: Exception) -> bool:
    """A move the cell rejected (nothing moved), as opposed to a lost connection."""
    msg = str(e).lower()
    return "refused" in msg and "reachable:" not in msg and "isn't reachable" not in msg


def joint_lift_target(q_now, z_target: float):
    """Joint angles (rad) that put the TCP straight above where it is now at z_target, same orientation, solved with
    the arm's factory kinematics (forgis.fk), starting from q_now so the arm keeps its configuration. Returns
    (q, max_err_m) or raises MoveRefused if the solve fails or the joint path doesn't rise monotonically."""
    import numpy as np
    from forgis import fk as F

    def jac(q):
        T = F.fk(q)
        J = np.zeros((6, 6))
        for i in range(6):
            dq = q.copy()
            dq[i] += 1e-6
            T2 = F.fk(dq)
            Rd = T2[:3, :3] @ T[:3, :3].T
            J[:, i] = np.r_[(T2[:3, 3] - T[:3, 3]) / 1e-6,
                            np.array([Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]]) / 2e-6]
        return T, J

    q0 = np.array(q_now, dtype=float)
    T0 = F.fk(q0)
    q, err = q0.copy(), 1.0
    for z in np.linspace(T0[2, 3], z_target, 12)[1:]:  # walk up in steps so the solve stays on this branch
        Tg = T0.copy()
        Tg[2, 3] = z
        for _ in range(100):
            T, J = jac(q)
            Re = Tg[:3, :3] @ T[:3, :3].T
            e = np.r_[Tg[:3, 3] - T[:3, 3], np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / 2]
            err = float(np.linalg.norm(e))
            if err < 1e-9:
                break
            q = q + np.linalg.solve(J.T @ J + 1e-9 * np.eye(6), J.T @ e)
    if err > 1e-4:
        raise MoveRefused(f"joint lift: no IK solution (err {err:.1e})")
    zs, xy0 = [], T0[:2, 3]
    for t in np.linspace(0, 1, 21):  # the joint-space path move_j will take: must only rise and stay over the spot
        Tt = F.fk(q0 + t * (q - q0))
        zs.append(Tt[2, 3])
        if np.linalg.norm(Tt[:2, 3] - xy0) > 0.02:
            raise MoveRefused("joint lift: the joint path would drift > 2 cm sideways")
    if any(b < a - 1e-4 for a, b in zip(zs, zs[1:])):
        raise MoveRefused("joint lift: the joint path would dip on the way up")
    lim = [(-3.2289, 3.2289), (-3.1416, 0.0), (-3.0543, 3.0543), (-3.1416, 0.0), (-3.1416, 3.1416), (-1e9, 1e9)]
    if any(not (lo + 0.02 <= v <= hi - 0.02) for v, (lo, hi) in zip(q, lim)):
        raise MoveRefused("joint lift: target outside the joint limits")
    return [float(v) for v in q], err


def raise_tool(cell, pose: str) -> bool:
    """Get the tool up before the joint move home. Tries, in order, until the cell accepts one:
    1. straight up to SAFE_Z_M keeping the current tool orientation;
    2. straight up to SAFE_Z_M while turning the tool to the pose's orientation (usually pointing down);
    3. straight up 8 cm (or to SAFE_Z_M), current orientation.
    If all are refused but the tool is already above CLEAR_Z_M, carries on without lifting. Returns True when the
    tool is high enough for the joint move; raises MoveRefused if not (then jog up with the pad)."""
    tcp = list(cell.state()["tcp_pose"])
    if tcp[2] >= SAFE_Z_M:
        return True
    tries = [("straight up, same tilt", tcp[:2] + [SAFE_Z_M] + tcp[3:])]
    import json
    target_tcp = (json.loads(POSES.read_text(encoding="utf-8")).get(pose) or {}).get("tcp_pose")
    if target_tcp and len(target_tcp) == 7:
        tries.append(("straight up, tool turned like the pose", tcp[:2] + [SAFE_Z_M] + list(target_tcp[3:])))
    tries.append(("8 cm up, same tilt", tcp[:2] + [min(tcp[2] + 0.08, SAFE_Z_M)] + tcp[3:]))
    for name, target in tries:
        try:
            print(f"  lift ({name}) to z {target[2]:.3f}:", cell.move_l(target, speed=LIFT_SPEED))
        except CellError as e:
            if not _refused(e):
                raise
            print(f"  lift ({name}) refused: {e}")
            continue
        except KeyboardInterrupt:
            print("  Ctrl-C:", cell.stop())
            raise
        z = cell.state()["tcp_pose"][2]
        if z >= CLEAR_Z_M:
            return True
        tcp = list(cell.state()["tcp_pose"])
    state = cell.state()
    z = state["tcp_pose"][2]
    if z >= CLEAR_Z_M:
        print(f"  no lift accepted, but the tool is at z {z:.3f} >= {CLEAR_Z_M} m: going home without lifting")
        return True
    try:  # last resort: the same straight-up lift, solved here and sent as a joint move (only its end is checked)
        q_up, _ = joint_lift_target(state["position"], SAFE_Z_M)
        print(f"  joint lift to z {SAFE_Z_M:.2f} (straight up, solved with forgis.fk):",
              cell.move_j(q_up, speed=0.1))
        z = cell.state()["tcp_pose"][2]
        if z >= CLEAR_Z_M:
            return True
    except CellError as e:
        if not _refused(e):
            raise
        print(f"  joint lift refused: {e}")
    except MoveRefused as e:
        print(f"  {e}")
    except KeyboardInterrupt:
        print("  Ctrl-C:", cell.stop())
        raise
    raise MoveRefused(f"couldn't lift the tool (z {z:.3f} m < {CLEAR_Z_M} m): jog it up with the pad, then press h")


def smart_home(cell, pose: str, speed: float) -> None:
    """Whatever it takes to reach the pose: raise the tool, unwind the gripper's spin if needed, then go_home."""
    state = cell.state()
    if state["mode"] != "ready":
        raise MoveRefused(f"the arm is {state['mode']!r}, not 'ready'")
    raise_tool(cell, pose)
    unwind_wrist3(cell, pose)
    go_home(cell, pose=pose, speed=speed, lift=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pose", default="home", help="pose in config/poses.json (default home)")
    ap.add_argument("--speed", type=float, default=0.1, help="joint speed for the home move, rad/s (max 0.3)")
    ap.add_argument("--gripper-force", type=float, default=None, help="jog grip force in N (default: gripper's)")
    args = ap.parse_args()

    cell = connect(timeout_s=60)
    def jog() -> str:
        try:
            if args.gripper_force is None:
                return cell.jog_start()
            return cell.jog_start(gripper_force=args.gripper_force)
        except CellError as e:
            return f"jog_start refused: {e}  (hands off the sticks, check the pad, then press j)"

    print(jog())
    print("status:", cell.jog_status())
    help_line = f"[h] home ({args.pose})  [d] dry run  [r] set task colour  [j] jog on  [s] STOP  [q] quit > "
    try:
        while True:
            key = input(help_line).strip().lower()
            try:
                if key == "h":
                    print(cell.jog_stop())
                    mode = wait_ready(cell)
                    if mode != "ready":
                        print(f"arm is {mode!r}, not 'ready': not moving. Fix it (recover?) then press j or h.")
                        continue
                    smart_home(cell, args.pose, args.speed)
                    print(jog())
                elif key == "d":
                    print(cell.jog_stop())
                    wait_ready(cell)
                    go_home(cell, pose=args.pose, speed=args.speed, dry_run=True)
                    print(jog())
                elif key == "r":
                    colour = input("colour (blue/black/beige) > ").strip().lower()
                    if colour not in ("blue", "black", "beige"):
                        print("not changed: give blue, black or beige")
                        continue
                    task = json.dumps({"stage1": f"approach and inspect the {colour} terminal block",
                                       "colour": colour})
                    print("record_start:", cell.record_start(task))
                    print("record_stop:", cell.record_stop(keep=False))
                    print(f"pad Start now records: {task}")
                elif key == "j":
                    print(jog())
                elif key == "s":
                    print("STOP:", cell.stop())
                elif key == "q":
                    print(cell.jog_stop())
                    return 0
                elif key:
                    print("unknown key")
            except CellError as e:
                print("cell refused:", e)
            except MoveRefused as e:
                print("refused, nothing moved:", e)
                if "travels" in str(e):
                    try:
                        w3 = math.degrees(cell.state()["position"][5])
                        print(f"  wrist_3 (gripper spin) is at {w3:.0f} deg; home has it at 0. Unwind it with the pad "
                              "(click right stick / LB + click) to within ~150 deg of 0, then press h.")
                    except Exception:  # noqa: BLE001
                        pass
                print("jogging is OFF; press j to turn it back on")
    except (KeyboardInterrupt, EOFError):
        print("\nCtrl-C: STOP:", cell.stop())
        return 1


if __name__ == "__main__":
    sys.exit(main())
