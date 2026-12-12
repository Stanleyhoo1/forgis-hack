"""Test bench for the flat-pad flip: tilt-release (default 105 deg), then look and push over if standing on its end.

    python scripts/flip_bench.py --mode plan                                  # no motion
    python scripts/flip_bench.py --mode block --tilt 105 --auto --repeat 5    # hand the block over each time
    python scripts/flip_bench.py --mode pick --colour blue --auto --repeat 3  # scripted bin pick, then flip

After each drop it photographs the pad from staging_above, diffs against an empty-pad photo taken just before (same
pose), and classifies the block: flat (report the face), standing on its end (push it over with the closed tips
3 cm above the pad at <= 2 cm/s, toward the face that was on top in the bin, so the open face ends up up), or none.

--auto: every move runs by itself; the ONLY pause is handing the block over (someone stays at the e-stop).
Without --auto each move waits for Enter (typing 'q' at ANY prompt aborts immediately without moving).
Ctrl-C triggers lock-free E-STOP (arm + gripper) via a dedicated 1.5 s Cell handle.
Uses PR #37's planner (`plan_tilt_release_flip`: IK + every arm link checked by `forgis.fk`) and guarded `_safe_move_l`
(IK `move_j` fallback, floor guard, monotonic descent). Flat pad: `staging_pad_height_m=0`, `pad_overhang_clear=False`.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WT = REPO
sys.path.insert(0, str(REPO))

from forgis.cell import connect  # noqa: E402  (reads CELL_HOST/PORT/TOKEN from the repo's .env)
from forgis.fallback_pick import (  # noqa: E402
    DEFAULT_FLIP_TILT_DEG,
    DEFAULT_PUSH_OVER_HEIGHT_M,
    DEFAULT_REAL_STAGING_PAD_XY_M,
    DEFAULT_RIM_WALL,
    MAX_PUSH_OVER_SPEED_M_S,
    STAGING_PAD_PUSH_HALF_M,
    VALID_FLIP_MODES,
    VALID_RIM_WALLS,
    FallbackPolicyRunner,
    _decode_jpeg_safe,
    classify_pad_drop_bgr,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
)

OUT = REPO / "data" / "flip_bench"
AUTO = False
PAD_XY = DEFAULT_REAL_STAGING_PAD_XY_M
PAD_HALF = STAGING_PAD_PUSH_HALF_M  # 0.09 m (actual 16.6 cm orange pad; prevents north bounce into blue reject box)


def ask(msg: str, required: bool = False) -> bool:
    """In --auto mode only `required` steps wait for Enter; the rest just print and go. 'q' always aborts."""
    if AUTO and not required:
        print(f"-> {msg}", flush=True)
        return True
    return input(f"{msg}  [Enter = go, q = abort] ").strip().lower() != "q"


def show(wps: Any) -> None:
    for i, wp in enumerate(wps):
        print(
            f"  {i}. {wp.name:18s} tcp {[round(v, 3) for v in wp.xyz]}  tilt {wp.tilt_deg:5.1f}  "
            f"tips {wp.tips_above_pad_m * 100:5.1f} cm above the pad  gripper {wp.gripper_action or '-'}"
        )


def rot(q: Any) -> np.ndarray:
    return quat_xyzw_to_rotmat(float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def move(runner: FallbackPolicyRunner, stop: threading.Event, xyz: Any, quat: Any, mono: str | None, label: str, *, speed: float | None = None) -> None:
    runner._safe_move_l(
        [float(v) for v in xyz],
        list(quat),
        stop,
        speed=speed,
        check_walls=False,
        check_platform=False,
        monotonic_z_dir=mono,
        label=label,
    )


def push_over(
    cell: Any,
    runner: FallbackPolicyRunner,
    stop: threading.Event,
    wps: Any,
    args: argparse.Namespace,
    at_xy: tuple[float, float] | None = None,
) -> bool:
    """Topple a standing block onto its closed face (leaving open face UP) with hard reject-box/pad/bin/speed guards.

    Enforces PAD_HALF <= 0.09 m, reject_box >= 18 cm for start/mid/end, outside source_bin, inside workspace,
    closed-tip floor guard >= 5 mm, contact-safe push speed <= 0.02 m/s, and checks every `ask()` prompt.
    """
    plan = runner.plan_push_over_standing_block(
        wps,
        at_xy=at_xy,
        push_height_m=args.push_height,
        pad_half_m=PAD_HALF,
    )
    u = np.asarray(plan["u"], dtype=float)
    block = np.asarray(plan["block_xy"], dtype=float)
    push_speed = min(float(args.speed), MAX_PUSH_OVER_SPEED_M_S)
    print(
        f"   push toward {u.round(2)}, block expected near {block.round(3)}, "
        f"tips {args.push_height * 100:.1f} cm up, speed {push_speed * 100:.1f} cm/s"
    )

    step_prompts = {
        "P1": "P1) close the gripper (the closed tips push)",
        "P2": "P2) over the push start",
        "P3": "P3) down beside the block",
        "P4": "P4) PUSH across",
        "P5": "P5) straight up",
    }

    def _hook(tag: str, xyz: list[float] | None) -> bool:
        label = step_prompts.get(tag, tag)
        if xyz is not None:
            return ask(f"{label}: tcp {[round(float(v), 3) for v in xyz]}")
        return ask(label)

    return runner.push_over_standing_block(
        wps,
        stop,
        at_xy=at_xy,
        push_height_m=args.push_height,
        pad_half_m=PAD_HALF,
        step_hook=_hook,
        reopen_after=False,
    )


def which_side_up(jpeg: bytes) -> str:
    """The inspector's face guess for the block nearest the image centre (main's fitted model, else defaults)."""
    if not jpeg:
        return "(empty cam2 frame)"
    try:
        from forgis import defect
    except ImportError:
        return "face: see the photo (forgis/defect.py isn't on this branch yet)"
    try:
        from forgis.inspector import center_crop_jpeg

        cropped = center_crop_jpeg(jpeg, 0.65, repair_tears=True)
        img = _decode_jpeg_safe(cropped)
        if img is None:
            return "(corrupt cam2 frame)"
        b = defect.find_block(img)
        if b is None:
            return "no block found near the centre (look at the photo)"
        face, conf = defect.load_model(REPO / "data" / "inspector" / "model.json").face(
            b.color, defect.face_features(img, b)
        )
        return f"{b.color}, {face.upper()} side up ({conf:.2f})"
    except Exception as e:  # the photo is what counts
        return f"(face check failed: {type(e).__name__})"


def look(cell: Any, runner: FallbackPolicyRunner, ref: np.ndarray | None = None) -> tuple[str, tuple[float, float] | None, bytes]:
    """Photo of the pad from above -> ('flat' | 'standing' | 'none', xy on the pad or None, jpeg).

    Guarded against empty or corrupt JPEG bytes; only blobs within PAD_HALF (0.09 m) of PAD_XY count.
    """
    st = cell.state()
    jpeg = cell.image("cam2")
    img = _decode_jpeg_safe(jpeg)
    if img is None or not isinstance(st, dict) or len(st.get("tcp_pose") or []) < 7:
        print("   look: empty/corrupt cam2 frame (treating as none)")
        return "none", None, jpeg or b""
    kind, xy, meta = classify_pad_drop_bgr(
        img,
        runner.calib,
        st["tcp_pose"],
        runner.staging_pad_z_m(),
        PAD_XY,
        ref_bgr=ref,
        pad_half_m=PAD_HALF,
        source_bin=runner.floor.source_bin,
    )
    if kind != "none" and xy is not None:
        print(f"   look: {kind} block at {np.round(xy, 3)} (blob {meta.get('area_px', 0):.0f} px, {meta.get('aspect', 0)}:1)")
    return kind, xy, jpeg


def one_flip(
    cell: Any,
    runner: FallbackPolicyRunner,
    stop: threading.Event,
    args: argparse.Namespace,
    n: int,
) -> bool:
    print(f"\n===== flip {n} =====")
    if not ask("1) to staging_above"):
        return False
    print("  ", runner._move_pose("staging_above", stop_event=stop))
    if args.mode == "block":
        cell.gripper_open()
        if not ask(
            "2) HAND IT THE BLOCK: open side DOWN, fingers on its two long edges (take the last one off the pad)",
            required=True,
        ):
            return False
        cell.gripper_move(runner.gripper_calib.empty_close_m, runner.gripper_force_n)
        time.sleep(1.0)
        w = cell.gripper_state().get("width", 0.0)
        ref = _decode_jpeg_safe(cell.image("cam2"))  # the pad, empty
        print(f"   gripper reading {w * 1000:.1f} mm ({'holding' if w > 0.025 else 'EMPTY'})")
        if w <= 0.025 and not ask("   no block held; carry on anyway?", required=True):
            return False
    else:
        cell.gripper_move(runner.gripper_calib.empty_close_m, runner.gripper_force_n)
        time.sleep(0.4)
        ref = _decode_jpeg_safe(cell.image("cam2"))
    s = cell.state()
    w3_err = runner.check_wrist3_cable_guard(s)
    if w3_err:
        print(f"   REFUSED: {w3_err}")
        return False
    wps = runner.plan_tilt_release_flip(list(s["tcp_pose"]), q_start=list(s["position"]), require_fk=True)
    show(wps)
    for i, wp in enumerate(wps):
        if not ask(f"{i + 3}) {wp.name}: tcp {[round(v, 3) for v in wp.xyz]}, tilt {wp.tilt_deg:.0f} deg"):
            return False
        mono = "down" if wp.name == "release_tilted" else ("up" if wp.name == "retreat_tilted" else None)
        move(runner, stop, wp.xyz, wp.quat, mono, f"flip:{wp.name}")
        if wp.gripper_action == "open":
            if not ask("   open (release)"):
                return False
            cell.gripper_open()
            time.sleep(1.0)
    if not ask("back to staging_above to look at the pad"):
        return False
    print("  ", runner._move_pose("staging_above", stop_event=stop))
    time.sleep(0.6)
    kind, xy, _ = look(cell, runner, ref)
    if kind == "standing":
        print("   the block is STANDING on its end: pushing it over")
        if not push_over(cell, runner, stop, wps, args, at_xy=xy):
            return False
        if not ask("back to staging_above, photo"):
            return False
        print("  ", runner._move_pose("staging_above", stop_event=stop))
        time.sleep(0.6)
    elif kind == "none":
        print("   no block seen on the pad: it may have bounced off (check the table)")
    OUT.mkdir(parents=True, exist_ok=True)
    jpeg = cell.image("cam2") or b""
    p = OUT / f"flip_result_{time.strftime('%H%M%S')}.jpg"
    if jpeg:
        p.write_bytes(jpeg)
    print(f"   photo: {p}\n   RESULT: {kind}; {which_side_up(jpeg)}")
    return True


def pick_and_flip(
    cell: Any,
    runner: FallbackPolicyRunner,
    stop: threading.Event,
    args: argparse.Namespace,
    n: int,
    staging_wps: Any = None,
) -> bool:
    """Scripted pick from the source bin (survey -> hover -> grasp -> lift) and flip (RouteDecision.FLIP:
    staging_above -> tilt -> drop on the pad), then look and push it over if it stands."""
    from forgis.kit_state import RouteDecision

    print(f"\n===== pick + flip {n} ({args.colour}) =====")
    if not ask("1) to staging_above: photo of the empty pad (clear the pad first)"):
        return False
    print("  ", runner._move_pose("staging_above", stop_event=stop))
    time.sleep(0.6)
    ref = _decode_jpeg_safe(cell.image("cam2"))
    prompt = f"approach and inspect the {args.colour} terminal block"
    if not ask(f"2) survey the bin from source_above and hover over a {args.colour} block"):
        return False
    r1 = runner.run_stage1(prompt, stop, needed_colors=(args.colour,))
    print(f"   stage 1: ok={r1.ok} {r1.reason}")
    if not r1.ok:
        return False
    if not ask(
        f"3) GRASP: go down into the bin to the {args.colour} block, grasp, lift, then flip on the pad",
        required=(n == 1),
    ):
        return False
    r2 = runner.run_stage2(prompt, RouteDecision.FLIP, stop, expected_color=args.colour)
    print(f"   stage 2 (grasp + flip): ok={r2.ok} {r2.reason}")
    if not r2.ok:
        return False
    # Reuse the actual staging_above flip plan (never re-plan at an arbitrary post-flip pose!).
    wps = list(runner._last_flip_waypoints) if runner._last_flip_waypoints else staging_wps
    if not wps:
        print("   refused: missing staging_above flip waypoints for push-over")
        return False
    if not ask("4) back to staging_above to look at the pad"):
        return False
    print("  ", runner._move_pose("staging_above", stop_event=stop))
    time.sleep(0.6)
    kind, xy, _ = look(cell, runner, ref)
    if kind == "standing":
        print("   STANDING on its end: pushing it over")
        if not push_over(cell, runner, stop, wps, args, at_xy=xy):
            return False
        if not ask("5) back to staging_above for post-push photo"):
            return False
        print("  ", runner._move_pose("staging_above", stop_event=stop))
        time.sleep(0.6)
    elif kind == "none":
        print("   no block seen near the pad: it may have bounced further (check the table)")
    OUT.mkdir(parents=True, exist_ok=True)
    jpeg = cell.image("cam2") or b""
    p = OUT / f"flip_result_{time.strftime('%H%M%S')}.jpg"
    if jpeg:
        p.write_bytes(jpeg)
    print(f"   photo: {p}\n   RESULT: {kind}; {which_side_up(jpeg)}")
    return True


def _show_rim_plan(plan: Any) -> None:
    w3 = f"{plan.wrist3_deg:+.2f} deg" if plan.wrist3_deg is not None else "n/a"
    print(
        f"  rim_wall={plan.rim_wall}, xy=({plan.x_m:.4f}, {plan.y_m:.4f}), "
        f"release_z={plan.release_tcp_z_m:.4f} m, transit_z={plan.transit_z_m:.4f} m, "
        f"theta={math.degrees(plan.theta_wall_rad):+.2f} deg, tilt={plan.tilt_deg:.1f} deg, wrist_3={w3}, "
        f"held_tips_above_rim={plan.held_tips_above_rim_m * 1000:+.1f} mm, "
        f"open_tips_above_rim={plan.open_tips_above_rim_m * 1000:+.1f} mm, "
        f"landing_xy=({plan.landing_xy[0]:.3f}, {plan.landing_xy[1]:.3f}), "
        f"fk_ok={plan.fk_verified}, min_tip_floor={plan.min_tip_floor_clearance_m * 1000:.1f} mm"
    )
    for wp in plan.waypoints:
        print(
            f"    {wp.name:18s} tcp=({wp.xyz[0]:+.4f}, {wp.xyz[1]:+.4f}, {wp.xyz[2]:+.4f}) "
            f"v={wp.speed_m_s:.3f} m/s {wp.gripper_action or ''}"
        )


def pick_and_rim_flip(
    cell: Any,
    runner: FallbackPolicyRunner,
    stop: threading.Event,
    args: argparse.Namespace,
    n: int,
) -> bool:
    """Grasp from source bin via grasp_and_lift_from_bin(), then execute rim_ledge_flip_held_block()."""
    print(f"\n===== pick + rim flip {n} ({args.colour}, wall={args.rim_wall}) =====")
    if not ask(f"1) survey & GRASP {args.colour} block from source bin (grasp_and_lift_from_bin)", required=(n == 1)):
        return False
    grasp_res = runner.grasp_and_lift_from_bin(
        stop,
        expected_color=args.colour,
        survey_if_needed=True,
    )
    print(f"   grasp: ok={grasp_res.ok} {grasp_res.reason}")
    if not grasp_res.ok:
        return False
    if not ask(f"2) RIM LEDGE FLIP on {args.rim_wall} wall (0 deg vertical, 10 mm/s final 3 cm)", required=(n == 1)):
        return False
    flip_res = runner.rim_ledge_flip_held_block(
        stop,
        rim_wall=args.rim_wall,
        color=args.colour,
        held_width_m=grasp_res.min_gripper_width_m,
    )
    print(f"   rim flip: ok={flip_res.ok} {flip_res.reason}")
    return bool(flip_res.ok)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("plan", "empty", "block", "pick"), default="plan")
    ap.add_argument(
        "--flip-mode",
        choices=VALID_FLIP_MODES,
        default="tilt",
        help="flip method: tilt (staging-pad bench default) or rim (source-bin rim ledge flip)",
    )
    ap.add_argument(
        "--rim-wall",
        choices=VALID_RIM_WALLS,
        default=DEFAULT_RIM_WALL,
        help="source bin wall for --flip-mode rim (near|east|west, default near)",
    )
    ap.add_argument("--colour", default="blue", help="pick mode: the colour to pick from the bin")
    ap.add_argument("--tilt", type=float, default=DEFAULT_FLIP_TILT_DEG, help="tilt angle deg [85..125] (default 105)")
    ap.add_argument(
        "--push-height",
        type=float,
        default=DEFAULT_PUSH_OVER_HEIGHT_M,
        help="fingertips above the pad while pushing, m (default 0.030)",
    )
    ap.add_argument("--speed", type=float, default=0.04, help="move_l speed, m/s (P4 push capped at <= 0.02 m/s)")
    ap.add_argument("--auto", action="store_true", help="no Enter between moves; only the block hand-over waits")
    ap.add_argument("--repeat", type=int, default=1)
    return ap


def main(argv: list[str] | None = None) -> int:
    global AUTO
    args = _build_parser().parse_args(argv)
    AUTO = args.auto

    cell = connect(timeout_s=60.0)
    estop_cell = connect(timeout_s=1.5)
    runner = FallbackPolicyRunner(
        cell=cell,
        estop_cell=estop_cell,
        dry_run_motions=False,
        flip_mode=args.flip_mode,
        rim_wall=args.rim_wall,
        flip_tilt_deg=args.tilt,
        staging_pad_height_m=0.0,
        pad_overhang_clear=False,
        move_l_speed=args.speed,
        push_over_standing=False,  # flip_bench drives interactive ask() prompts for look() + push_over()
        push_over_height_m=args.push_height,
    )
    stop = threading.Event()

    def _on_sigint(_signum: int, _frame: Any) -> None:
        stop.set()
        msg = runner.emergency_stop()
        print(f"\nCtrl-C: E-STOP triggered ({msg})", flush=True)
        raise KeyboardInterrupt

    prev_sigint = signal.signal(signal.SIGINT, _on_sigint)
    try:
        st = cell.state()
        print(f"arm mode {st['mode']}, jogging {cell.jog_status().get('on')}")
        poses = json.loads((WT / "config" / "poses.json").read_text(encoding="utf-8"))
        q_stage = [math.radians(v) for v in poses["staging_above"]["joints_deg"]]
        q_source = [math.radians(v) for v in poses["source_above"]["joints_deg"]]
        from forgis import fk

        if args.flip_mode == "rim":
            rim_plan = runner.plan_rim_ledge_flip(
                rim_wall=args.rim_wall,
                color=args.colour,
                q_start=q_source,
                require_fk=True,
            )
            print(f"rim ledge flip plan from source_above ({args.rim_wall} wall, colour={args.colour}, FK-verified):")
            _show_rim_plan(rim_plan)
            wps = None
        else:
            T = fk.fk(q_stage)
            wps = runner.plan_tilt_release_flip(
                [*T[:3, 3].tolist(), *rotmat_to_quat_xyzw(T[:3, :3])],
                q_start=q_stage,
                require_fk=True,
            )
            print(f"plan from staging_above, tilt {args.tilt:g} deg, flat pad (all links checked):")
            show(wps)
        if args.mode == "plan":
            return 0
        if st["mode"] != "ready" or cell.jog_status().get("on"):
            print("not moving: the arm must be 'ready' with jogging off")
            return 1
        # Enforce full live calibration & wrist_3 cable-wrap guard for ALL live modes (empty, block, pick)!
        err = runner._require_live_calibration()
        if err:
            print(f"not moving: {err}")
            return 1
        w3_err = runner.check_wrist3_cable_guard(st)
        if w3_err:
            print(f"not moving: {w3_err}")
            return 1
        for n in range(1, args.repeat + 1):
            if args.flip_mode == "rim":
                if args.mode == "pick":
                    ok = pick_and_rim_flip(cell, runner, stop, args, n)
                else:
                    if not ask(f"1) rim ledge flip #{n} on {args.rim_wall} wall (hold block ready)", required=True):
                        ok = False
                    else:
                        r_rim = runner.rim_ledge_flip_held_block(stop, rim_wall=args.rim_wall, color=args.colour)
                        print(f"   rim flip: ok={r_rim.ok} {r_rim.reason}")
                        ok = bool(r_rim.ok)
            else:
                ok = (
                    pick_and_flip(cell, runner, stop, args, n, staging_wps=wps)
                    if args.mode == "pick"
                    else one_flip(cell, runner, stop, args, n)
                )
            if not ok:
                print("aborted: the arm stays where it is (jog_home.py h lifts first, then goes home)")
                return 1
        return 0
    except KeyboardInterrupt:
        stop.set()
        if not runner._estop_latched.is_set():
            print(f"\nCtrl-C: E-STOP: {runner.emergency_stop()}")
        return 1
    except Exception as e:  # a refused or guarded move: report, E-STOP, stay put
        stop.set()
        print(f"\nSTOPPED: {type(e).__name__}: {e}  | E-STOP: {runner.emergency_stop()}")
        return 1
    finally:
        signal.signal(signal.SIGINT, prev_sigint)


if __name__ == "__main__":
    sys.exit(main())
