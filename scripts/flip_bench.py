"""Test of the flat-pad flip: PR #37's 90 deg tilt-release (the block lands standing on its end), then a push that
topples it onto its closed face so the open face ends up up.

    python scripts/flip_bench.py --mode plan                                  # no motion
    python scripts/flip_bench.py --mode block --tilt 105 --auto --repeat 5   # hand the block over each time
    python scripts/flip_bench.py --mode pick --colour blue --auto --repeat 3 # PR #34's bin pick, then the flip

After each drop it photographs the pad from staging_above, diffs against an empty-pad photo taken just before (same
pose), and classifies the block: flat (report the face), standing on its end (push it over with the closed tips
4 cm above the pad, toward the face that was on top in the bin, so the open face ends up up), or none (bounced).

--auto: every move runs by itself; the ONLY pause is handing the block over (someone stays at the e-stop).
Without --auto each move waits for Enter. Ctrl-C stops the arm at any time.
Uses PR #37's planner (plan_tilt_release_flip: IK + every arm link checked by forgis.fk) and its guarded _safe_move_l
(IK move_j fallback, floor guard, monotonic descent). Flat pad: staging_pad_height_m=0, pad_overhang_clear=False.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WT = REPO
sys.path.insert(0, str(REPO))
from forgis.cell import connect  # noqa: E402  (reads CELL_HOST/PORT/TOKEN from the repo's .env)
from forgis.fallback_pick import FallbackPolicyRunner  # noqa: E402

OUT = REPO / "data" / "flip_bench"
AUTO = False


def ask(msg: str, required: bool = False) -> bool:
    """In --auto mode only `required` steps wait for Enter; the rest just print and go."""
    if AUTO and not required:
        print(f"-> {msg}", flush=True)
        return True
    return input(f"{msg}  [Enter = go, q = abort] ").strip().lower() != "q"


def show(wps) -> None:
    for i, wp in enumerate(wps):
        print(f"  {i}. {wp.name:18s} tcp {[round(v, 3) for v in wp.xyz]}  tilt {wp.tilt_deg:5.1f}  "
              f"tips {wp.tips_above_pad_m * 100:5.1f} cm above the pad  gripper {wp.gripper_action or '-'}")


def rot(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def move(runner, stop, xyz, quat, mono, label) -> None:
    runner._safe_move_l([float(v) for v in xyz], list(quat), stop, check_walls=False, check_platform=False,
                        monotonic_z_dir=mono, label=label)


def push_over(cell, runner, stop, wps, args, at_xy=None) -> bool:
    """Topple a block standing on its end onto the face that faced the flange in the grip (the closed face, when it
    was handed over open side down): push toward the horizontal part of -tool_z at release, closed fingertips
    ~4 cm above the pad (above the standing block's centre of mass). A block already lying flat (5 mm tall) is
    passed over untouched."""
    rel = next(w for w in wps if w.name == "release_tilted")
    up = next(w for w in wps if w.name == "restore_vertical")
    u = -rot(rel.quat)[:2, 2]
    u = u / max(1e-9, float(np.linalg.norm(u)))
    block = np.array(at_xy if at_xy is not None else rel.tips_xyz[:2])
    push_tcp_z = float(runner.floor.table_z_m) + args.push_height + 0.032  # tips 32 mm below the TCP (tool.py)
    start, end, high = block - 0.045 * u, block + 0.025 * u, float(up.xyz[2])
    print(f"   push toward {u.round(2)}, block expected near {block.round(3)}, tips {args.push_height * 100:.0f} cm up")
    if not ask("P1) close the gripper (the closed tips push)"):
        return False
    cell.gripper_move(0.0148, 18.0)
    for label, xyz, mono in (("P2) over the push start", [*start, high], None),
                             ("P3) down beside the block", [*start, push_tcp_z], "down"),
                             ("P4) PUSH across", [*end, push_tcp_z], None),
                             ("P5) straight up", [*end, high], "up")):
        if not ask(f"{label}: tcp {[round(float(v), 3) for v in xyz]}"):
            return False
        move(runner, stop, xyz, up.quat, mono, f"push:{label[:3]}")
    return True


def which_side_up(jpeg: bytes) -> str:
    """The inspector's face guess for the block nearest the image centre (main's fitted model, else defaults)."""
    try:
        import cv2
        try:
            from forgis import defect
        except ImportError:
            return "face: see the photo (forgis/defect.py isn't on this branch yet)"
        from forgis.inspector import center_crop_jpeg
        img = cv2.imdecode(np.frombuffer(center_crop_jpeg(jpeg, 0.65, repair_tears=True), np.uint8), cv2.IMREAD_COLOR)
        b = defect.find_block(img)
        if b is None:
            return "no block found near the centre (look at the photo)"
        face, conf = defect.load_model(REPO / "data" / "inspector" / "model.json").face(b.color, defect.face_features(img, b))
        return f"{b.color}, {face.upper()} side up ({conf:.2f})"
    except Exception as e:  # the photo is what counts
        return f"(face check failed: {type(e).__name__})"


PAD_XY, PAD_HALF = (0.561, 0.343), 0.15  # the taped pad (16.6 cm) and where a bounce lands; static things are diffed out


class _Masks:
    """forgis.defect when it's on this branch, else detect_blocks' HSV thresholds (beige widened as in defect.py)."""

    @staticmethod
    def colour_masks(bgr):
        try:
            from forgis import defect
            return defect.colour_masks(bgr)
        except ImportError:
            import cv2
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            glare = (v > 248) & (s < 25)
            return {"blue": (h >= 92) & (h <= 138) & (s >= 55) & (v >= 35) & ~glare,
                    "black": (v <= 68) & (s <= 120) & ~glare,
                    "beige": (h >= 8) & (h <= 40) & (s >= 22) & (s <= 140) & (v >= 115) & (v <= 250) & ~glare}


def _main_defect():
    return _Masks


def look(cell, runner, ref=None):
    """Photo of the pad from above -> ('flat' | 'standing' | 'none', xy on the pad or None, jpeg). A block lying
    flat shows its whole face (a blob < 2.2:1); standing on its end it shows only the end, a sliver >= 3:1. Only
    blobs whose position lies on the pad count, so the blue ruler / scissors next to it can't trigger a push."""
    import cv2
    st = cell.state()
    jpeg = cell.image("cam2")
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    masks = _main_defect().colour_masks(img)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if ref is not None and ref.shape == img.shape:  # only what changed since the empty-pad photo (same pose)
        diff = cv2.absdiff(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)) > 30
        diff = cv2.dilate(diff.astype(np.uint8), k, iterations=2) > 0
        masks = {c: m & diff for c, m in masks.items()}
    best = None
    for m in masks.values():
        mu = cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
        for c in cv2.findContours(mu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            area = float(cv2.contourArea(c))
            if not (60 <= area <= 5000):
                continue  # a block ~50 cm below the camera is ~1500 px flat, ~100-300 px standing
            bx, by, bw, bh = cv2.boundingRect(c)
            if bx <= 1 or by <= 1 or bx + bw >= w - 1 or by + bh >= h - 1 or by + bh > 0.62 * h:
                continue  # touches the frame / reaches into the gripper's own fingers at the bottom
            (cx, cy), (rw, rh), _ = cv2.minAreaRect(c)
            aspect = max(rw, rh) / max(1.0, min(rw, rh))
            xyz = runner.calib.pixel_to_plane_base(cx, cy, w, h, st["tcp_pose"],
                                                   plane_z_m=float(runner.floor.table_z_m) + 0.03)
            if xyz is None or max(abs(xyz[0] - PAD_XY[0]), abs(xyz[1] - PAD_XY[1])) > PAD_HALF:
                continue
            kind = "flat" if (aspect < 2.2 and area >= 500) else ("standing" if (aspect >= 3.0 and area <= 1500) else None)
            if kind and (best is None or area > best[2]):
                best = (kind, (float(xyz[0]), float(xyz[1])), area, round(aspect, 1))
    if best is None:
        return "none", None, jpeg
    print(f"   look: {best[0]} block at {np.round(best[1], 3)} (blob {best[2]:.0f} px, {best[3]}:1)")
    return best[0], best[1], jpeg


def one_flip(cell, runner, stop, args, n: int) -> bool:
    print(f"\n===== flip {n} =====")
    ask("1) to staging_above")
    print("  ", runner._move_pose("staging_above", stop_event=stop))
    if args.mode == "block":
        cell.gripper_move(0.1384, 18.0)
        if not ask("2) HAND IT THE BLOCK: open side DOWN, fingers on its two long edges (take the last one off the pad)",
                   required=True):
            return False
        cell.gripper_move(0.0148, 18.0)
        time.sleep(1.0)
        w = cell.gripper_state().get("width", 0.0)
        ref = __import__("cv2").imdecode(np.frombuffer(cell.image("cam2"), np.uint8), 1)  # the pad, empty
        print(f"   gripper reading {w * 1000:.1f} mm ({'holding' if w > 0.025 else 'EMPTY'})")
        if w <= 0.025 and not ask("   no block held; carry on anyway?", required=True):
            return False
    else:
        cell.gripper_move(0.0148, 18.0)
        ref = __import__("cv2").imdecode(np.frombuffer(cell.image("cam2"), np.uint8), 1)
    s = cell.state()
    wps = runner.plan_tilt_release_flip(list(s["tcp_pose"]), q_start=list(s["position"]), require_fk=True)
    show(wps)
    for i, wp in enumerate(wps):
        if not ask(f"{i + 3}) {wp.name}: tcp {[round(v, 3) for v in wp.xyz]}, tilt {wp.tilt_deg:.0f} deg"):
            return False
        mono = "down" if wp.name == "release_tilted" else ("up" if wp.name == "retreat_tilted" else None)
        move(runner, stop, wp.xyz, wp.quat, mono, f"flip:{wp.name}")
        if wp.gripper_action == "open":
            ask("   open (release)")
            cell.gripper_open()
            time.sleep(1.0)
    ask("back to staging_above to look at the pad")
    print("  ", runner._move_pose("staging_above", stop_event=stop))
    time.sleep(0.6)
    kind, xy, _ = look(cell, runner, ref)
    if kind == "standing":
        print("   the block is STANDING on its end: pushing it over")
        if not push_over(cell, runner, stop, wps, args, at_xy=xy):
            return False
        ask("back to staging_above, photo")
        print("  ", runner._move_pose("staging_above", stop_event=stop))
        time.sleep(0.6)
    elif kind == "none":
        print("   no block seen on the pad: it may have bounced off (check the table)")
    OUT.mkdir(parents=True, exist_ok=True)
    jpeg = cell.image("cam2")
    p = OUT / f"flip_result_{time.strftime('%H%M%S')}.jpg"
    p.write_bytes(jpeg)
    print(f"   photo: {p}\n   RESULT: {which_side_up(jpeg)}")
    return True


def pick_and_flip(cell, runner, stop, args, n: int) -> bool:
    """PR #34's scripted pick from the source bin (survey -> hover -> grasp -> lift) and PR #37's flip (stage 2 with
    RouteDecision.FLIP: staging_above -> tilt -> drop on the pad), then look and push it over if it stands."""
    from forgis.kit_state import RouteDecision

    print(f"\n===== pick + flip {n} ({args.colour}) =====")
    ask("1) to staging_above: photo of the empty pad (clear the pad first)")
    print("  ", runner._move_pose("staging_above", stop_event=stop))
    time.sleep(0.6)
    ref = __import__("cv2").imdecode(np.frombuffer(cell.image("cam2"), np.uint8), 1)
    prompt = f"approach and inspect the {args.colour} terminal block"
    ask(f"2) survey the bin from source_above and hover over a {args.colour} block")
    r1 = runner.run_stage1(prompt, stop, needed_colors=(args.colour,))
    print(f"   stage 1: ok={r1.ok} {r1.reason}")
    if not r1.ok:
        return False
    if not ask(f"3) GRASP: go down into the bin to the {args.colour} block, grasp, lift, then flip on the pad",
               required=(n == 1)):
        return False
    r2 = runner.run_stage2(prompt, RouteDecision.FLIP, stop, expected_color=args.colour)
    print(f"   stage 2 (grasp + flip): ok={r2.ok} {r2.reason}")
    if not r2.ok:
        return False
    s = cell.state()
    wps = runner.plan_tilt_release_flip(list(s["tcp_pose"]), q_start=list(s["position"]), require_fk=True)
    ask("4) back to staging_above to look at the pad")
    print("  ", runner._move_pose("staging_above", stop_event=stop))
    time.sleep(0.6)
    kind, xy, _ = look(cell, runner, ref)
    if kind == "standing":
        print("   STANDING on its end: pushing it over")
        if not push_over(cell, runner, stop, wps, args, at_xy=xy):
            return False
        print("  ", runner._move_pose("staging_above", stop_event=stop))
        time.sleep(0.6)
    elif kind == "none":
        print("   no block seen near the pad: it may have bounced further (check the table)")
    jpeg = cell.image("cam2")
    p = OUT / f"flip_result_{time.strftime('%H%M%S')}.jpg"
    p.write_bytes(jpeg)
    print(f"   photo: {p}\n   RESULT: {kind}; {which_side_up(jpeg)}")
    return True


def main() -> int:
    global AUTO
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("plan", "empty", "block", "pick"), default="plan")
    ap.add_argument("--colour", default="blue", help="pick mode: the colour to pick from the bin")
    ap.add_argument("--tilt", type=float, default=90.0)
    ap.add_argument("--push-height", type=float, default=0.04, help="fingertips above the pad while pushing, m")
    ap.add_argument("--speed", type=float, default=0.04, help="move_l speed, m/s")
    ap.add_argument("--auto", action="store_true", help="no Enter between moves; only the block hand-over waits")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()
    AUTO = args.auto

    cell = connect(timeout_s=60)
    runner = FallbackPolicyRunner(cell=cell, dry_run_motions=False, flip_tilt_deg=args.tilt, staging_pad_height_m=0.0,
                                  pad_overhang_clear=False, move_l_speed=args.speed)
    stop = threading.Event()
    st = cell.state()
    print(f"arm mode {st['mode']}, jogging {cell.jog_status().get('on')}")
    poses = json.loads((WT / "config" / "poses.json").read_text())
    q_stage = [math.radians(v) for v in poses["staging_above"]["joints_deg"]]
    from forgis import fk
    from forgis.fallback_pick import rotmat_to_quat_xyzw
    T = fk.fk(q_stage)
    wps = runner.plan_tilt_release_flip([*T[:3, 3].tolist(), *rotmat_to_quat_xyzw(T[:3, :3])], q_start=q_stage,
                                        require_fk=True)
    print(f"plan from staging_above, tilt {args.tilt:g} deg, flat pad (all links checked):")
    show(wps)
    if args.mode == "plan":
        return 0
    if st["mode"] != "ready" or cell.jog_status().get("on"):
        print("not moving: the arm must be 'ready' with jogging off")
        return 1
    try:
        if args.mode == "pick":
            err = runner._require_live_calibration()
            if err:
                print(f"not moving: {err}")
                return 1
        for n in range(1, args.repeat + 1):
            ok = pick_and_flip(cell, runner, stop, args, n) if args.mode == "pick" else one_flip(cell, runner, stop, args, n)
            if not ok:
                print("aborted: the arm stays where it is (jog_home.py h lifts first, then goes home)")
                return 1
        return 0
    except KeyboardInterrupt:
        print("\nCtrl-C: STOP:", cell.stop())
        return 1
    except Exception as e:  # a refused or guarded move: report, stop, stay put
        print(f"\nSTOPPED: {type(e).__name__}: {e}  | stop(): {cell.stop()}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
