#!/usr/bin/env python3
"""Supervised trial of the LEARNED stage 1 on the real arm, and nothing else: GR00T approaches and hovers over the
named block; no inspection, no grasp, no scripted motion afterwards. Someone must be at the e-stop.

    python scripts/try_learned_stage1.py --colour blue --groot-port 5556 \\
        --frame-server http://192.168.252.41:5570 --dry-run        # rehearsal: cameras + GR00T + fences, NO motion
    python scripts/try_learned_stage1.py --colour blue --groot-port 5556 --frame-server http://192.168.252.41:5570

GR00T is reached at --groot-host:--groot-port (an ssh tunnel to the GPU box: run 2 is served on gpu-a:5556, run 2+sim
on gpu-f:5556; token GROOT_API_TOKEN from .env). Steps:
1. Refuses unless the arm is 'ready'. Moves home first (forgis.cell.go_home: lift if low, then move_j) unless
   --from-here; the demos all start near home.
2. Runs LiveCellPolicyRunner's learned loop: every chunk through the joint-limit clamp, the speed / first-jump fence
   and forgis.fk's floor / wall / workspace check (any violation E-STOPs). It ends after --timeout seconds of policy
   motion (wall time without --stop-and-go), on Ctrl-C (stops the servo at once), or on any error. It does not end on
   a pause: run 2's demos pause mid-approach (0.3-26 s), so a pause says nothing about being done.
3. Leaves the arm where the policy put it, prints the TCP pose and saves cam2's view + a JSON line in
   data/stage1_trials/. Go home afterwards with scripts/go_home.py.
Stop-and-go by default (each chunk runs from standstill, timed from its send; ~2.4 s per 1.07 s chunk): main's
continuous loop drops the steps due during the observe+infer latency, so from standstill its first batch asks for
that much motion in 1/15 s, and its speed fence credits the latency instead of catching it (2026-12-12: a 3 deg
step in 0.06 s from home with 0.8 s latency).
--dry-run: everything live (state, cameras, GR00T, fences, timing) except servo_start/servo/servo_stop, which are
only printed: the arm doesn't move (and the policy keeps seeing the arm where it is). Each chunk's predicted TCP path
(forgis.fk of its joint targets) is printed, dry or live; --dry-run --timeout 1 runs exactly one chunk.

Target-conditioned model (GR00T B on gpu-f:5559: ssh -N -L 5559:localhost:5559 gpu-f, then --groot-port 5559):
  --target X,Y              the block's (x, y) in the base frame, m (inside the source bin)
  --target-from-detector    the asked-colour block the scripted survey would pick, from cam2 where the arm stands
                            after going home (read-only: no motion of its own; forgis.learned_trial.detect_target_xy)
  --target-offset DX,DY     state.target = (X, Y) - offset (default 0, 0). B's sim offset is (0.0331, -0.0078); the
                            real one is unmeasured: calibrate it (after a run that settles at E: offset += E - (X, Y))
  --black-cam1              video.front is an all-zero 640x480 frame (as in B's sim demos; untested live)
  --slow FACTOR             each chunk runs FACTOR x slower (1-2.75; for first trials: B with a black cam1 moves
                            ~50-110 mm per chunk on recorded frames, 3x what the real-data models did)
Every request then carries state.target, float32 (1, 1, 2). Without these flags nothing changes.

STOP latch (always on): before every observation, every chunk's servo_start/servo and go_home's moves, and every
50 ms in between, the trial reads the cell monitor's STOP latch ($FORGIS_STOP_LATCH, else ~/.forgis/stop_latch; line 1
= time.time() of the STOP, written by forgis/monitor/controls.stop()). One written since this run started E-STOPs the
run (servo_stop, stop, gripper_stop on the E-STOP connection) and nothing more is sent; older ones are ignored.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forgis.learned_trial import (  # noqa: E402
    B_SIM_OFFSET_XY,
    LatchGuardedCell,
    LatchWatcher,
    StopLatch,
    StopLatchTripped,
    TargetFeed,
    chunk_tcp_path,
    describe_chunk,
    detect_target_xy,
    parse_xy,
    target_outside_bin,
)

COLOURS = ("blue", "black", "beige")
SLOW_MAX = 2.75  # 16 steps x 2.75 / 15 s = 2.93 s: the last target stays under the servo's 2.95 s horizon


def prompt_for(colour: str) -> str:
    return f"approach and inspect the {colour} terminal block"


class DryRunStops:
    """The E-STOP connection in a dry run: stops are printed, never sent. A dry run moves nothing, so it has nothing to
    stop, and a real stop would end whatever someone else is running on the arm (2026-12-12: a dry run's arm_moved
    check stopped a live trial that was running at the same time)."""

    def __getattr__(self, name: str) -> Any:
        def printed(*_a: Any, **_kw: Any) -> str:
            print(f"  [dry run] {name} (not sent)", flush=True)
            return "dry run"

        return printed


class DryRunServo:
    """A Cell whose servo commands are printed, not sent; everything else goes to the real cell (read-only use)."""

    def __init__(self, cell: Any) -> None:
        self._cell = cell
        self.batches = 0

    def __getattr__(self, name: str) -> Any:
        if name in ("move_j", "move_l", "freedrive_start", "gripper_open", "gripper_close"):
            raise RuntimeError(f"dry run: {name} refused")
        return getattr(self._cell, name)

    def gripper_move(self, width: float, *_a: Any, **_kw: Any) -> dict:
        print(f"  [dry run] gripper_move to {width * 1000:.1f} mm (not sent)", flush=True)
        return {}

    def stop(self) -> str:  # nothing of ours is moving; a real stop would halt someone else's motion
        print("  [dry run] stop (not sent)", flush=True)
        return "dry run"

    def gripper_stop(self) -> str:
        print("  [dry run] gripper_stop (not sent)", flush=True)
        return "dry run"

    def servo_start(self) -> str:
        print("  [dry run] servo_start (not sent)", flush=True)
        return "dry run"

    def servo(self, times: list[float], positions: list[list[float]]) -> str:
        self.batches += 1
        q = np.asarray(self._cell.state()["position"], dtype=float)
        p = np.asarray(positions, dtype=float)
        print(
            f"  [dry run] batch {self.batches}: {len(times)} points over {times[0]:.3f}-{times[-1]:.3f} s, "
            f"first step {np.degrees(np.abs(p[0] - q)).max():.2f} deg, whole batch {np.degrees(np.abs(p[-1] - q)).max():.2f} deg",
            flush=True,
        )
        return "dry run"

    def servo_stop(self) -> str:
        return "dry run"


def run_trial(
    ctrl_cell: Any,
    estop_cell: Any,
    policy_fn: Any,
    colour: str,
    timeout_s: float,
    frame_source: Any = None,
    cam_cells: dict[str, Any] | None = None,
    stop_and_go: bool = False,
    dry_run: bool = False,
    from_here: bool = False,
    stop_event: threading.Event | None = None,
    out_dir: Path | None = None,
    camera_views: dict[str, Any] | None = None,
    say: Any = print,
    target_xy: tuple[float, float] | None = None,
    target_from_detector: bool = False,
    target_offset: tuple[float, float] = (0.0, 0.0),
    black_cam1: bool = False,
    stop_latch: StopLatch | None = None,
    latch_poll_s: float | None = 0.05,
    detect_fn: Any = None,
    slow: float = 1.0,
    steps: int = 16,
) -> dict[str, Any]:
    from forgis.orchestrator import LiveCellPolicyRunner

    stop_event = stop_event or threading.Event()
    latch = stop_latch if stop_latch is not None else StopLatch()  # this run starts now: older STOPs don't count
    if not 1.0 <= float(slow) <= SLOW_MAX:
        raise SystemExit(f"--slow must be 1..{SLOW_MAX} (the cell drops servo targets more than 2.95 s ahead)")
    if not 1 <= int(steps) <= 16:
        raise SystemExit("--steps must be 1..16 (targets sent per stop-and-go chunk)")
    if target_xy is not None and target_from_detector:
        raise SystemExit("give --target or --target-from-detector, not both")
    if target_xy is not None:
        why = target_outside_bin(target_xy)
        if why:
            raise SystemExit(f"refusing: {why}")
    st = ctrl_cell.state()
    if str(st.get("mode")) != "ready" and not dry_run:  # a dry run moves nothing: it may rehearse on a disabled arm
        raise SystemExit(f"refusing: the arm is '{st.get('mode')}', not 'ready' (enable it on the pendant first)")
    holder: dict[str, Any] = {}

    def on_latch(why: str) -> None:  # once, from the loop's thread or the watcher's
        stop_event.set()
        say(f"STOP latch: {why}: E-STOP, no more motion")
        r = holder.get("runner")
        if r is not None:
            r.emergency_stop()

    guard = LatchGuardedCell(DryRunServo(ctrl_cell) if dry_run else ctrl_cell, latch, on_latch)
    cell = guard
    trace: list[tuple[float, Any]] = []  # (s since the stage started, joints) at each observation
    chunks: list[dict[str, Any]] = []  # each chunk's predicted TCP path (forgis.fk of the targets it runs)
    feed = TargetFeed(policy_fn, None, target_offset, black_cam1)  # its target is set below (after the survey)

    def traced_policy(obs: dict, prompt: str) -> Any:
        trace.append((time.monotonic(), np.asarray(obs["position"], dtype=float).copy()))
        out = feed(obs, prompt)
        try:
            steps = holder["runner"].stop_and_go_steps if stop_and_go else None
            path = chunk_tcp_path(out[0], steps)
            chunks.append({"tcp_now": chunk_tcp_path([obs["position"]])[0].round(4).tolist(),
                           "tcp_path": path.round(4).tolist()})
            line = describe_chunk(obs["position"], out[0], steps, feed.asked, every=4 if len(chunks) == 1 else 99)
            say(f"chunk {len(chunks)}{' (predicted, not sent)' if dry_run else ''}: {line}")
        except Exception as exc:  # a print: the runner's own checks decide about the chunk
            say(f"chunk {len(chunks) + 1}: no TCP path ({exc})")
        return out

    runner = LiveCellPolicyRunner(
        cell=cell,
        estop_cell=estop_cell,
        policy_fn=traced_policy,
        cam_cells=cam_cells,
        frame_source=frame_source,
        stop_and_go=stop_and_go,
        stage1_timeout_s=timeout_s,
        still_hold_s=1e9,  # never end on a pause (see the docstring)
        camera_views=camera_views,
        step_s=float(slow) / 15.0,  # --slow: each chunk's 16 steps run over slow x 16/15 s (same path, slower)
        stop_and_go_steps=int(steps),  # --steps: only the first N targets of each chunk are sent (B3: 12)
    )
    holder["runner"] = runner
    prompt = prompt_for(colour)
    detected: dict[str, Any] | None = None
    t0 = time.monotonic()
    res = None
    with LatchWatcher(guard, latch_poll_s) if latch_poll_s else _nothing():
        try:
            if not from_here and not dry_run:
                say("moving home first ...")
                say(runner.go_home(stop_event))
            if target_from_detector:
                guard.check()
                say(f"surveying for the {colour} block from here (cam2, read-only) ...")
                detected = (detect_fn or detect_target_xy)(ctrl_cell, colour, cam_cells=cam_cells,
                                                           stop_event=stop_event)
                say(f"detector: {colour} block at {detected['xy']} m (pixel {detected['pixel']} of "
                    f"{detected['image_size']}; in the bin: {detected['blocks_in_bin']})")
                target_xy = detected["xy"]
        except Exception as exc:
            if guard.trip_reason is None and not isinstance(exc, StopLatchTripped):
                if target_from_detector and isinstance(exc, RuntimeError) and "detector" in str(exc):
                    raise SystemExit(f"refusing: {exc}") from None  # the arm stands where go_home put it
                raise
            runner.emergency_stop()  # a STOP during go_home or the survey: nothing more is sent
            from forgis.orchestrator import StageResult

            res = StageResult(ok=False, reason=guard.trip_reason or str(exc), error_kind="stop_latch")
        if res is None and target_xy is not None:
            feed = TargetFeed(policy_fn, target_xy, target_offset, black_cam1)
            say(f"target: block ({target_xy[0]:.4f}, {target_xy[1]:.4f}) m, offset ({target_offset[0]:+.4f}, "
                f"{target_offset[1]:+.4f}) m -> state.target ({feed.sent[0]:.4f}, {feed.sent[1]:.4f}) "
                f"[{'detector' if target_from_detector else '--target'}]; cam1 {'BLACK' if black_cam1 else 'real'}")
        elif res is None and black_cam1:
            feed = TargetFeed(policy_fn, None, target_offset, black_cam1)
            say("no target; cam1 BLACK")
        if res is None:
            say(f"learned stage 1: '{prompt}' ({'DRY RUN, no motion' if dry_run else 'LIVE'}; "
                f"{'stop-and-go, ' if stop_and_go else ''}{timeout_s:g} s; Ctrl-C stops)")
            t0 = time.monotonic()
            res = runner.run_stage1(prompt, stop_event)
    runner._safe_servo_stop()  # the loop keeps a servo alive only for an inspection pause; none follows here
    if guard.trip_reason and res.error_kind != "stop_latch":
        res.reason, res.error_kind = f"{guard.trip_reason} (loop: {res.reason})", "stop_latch"
    st = ctrl_cell.state()
    record = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "colour": colour,
        "prompt": prompt,
        "dry_run": dry_run,
        "stop_and_go": stop_and_go,
        "ok": res.ok,
        "reason": res.reason,
        "error_kind": res.error_kind,
        "steps": res.steps,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "tcp_pose": [round(float(v), 4) for v in st.get("tcp_pose", [])],
        "joints_deg": [round(float(np.degrees(v)), 2) for v in st.get("position", [])],
        "mode": st.get("mode"),
        # Wi-Fi trouble the run rode out: chunks resent after a late first batch, chunks the cell idle-ended
        "resent_chunks": int(getattr(runner, "last_resent_chunks", 0)),
        "idle_ended_chunks": int(getattr(runner, "idle_ended_chunks", 0)),
        "black_cam1": bool(black_cam1),
        "stop_latch": str(latch.path),
    }
    if feed.sent is not None:
        record["target_xy"] = [round(float(v), 4) for v in feed.asked]
        record["target_offset"] = [round(float(v), 4) for v in feed.offset]
        record["target_sent"] = [round(float(v), 4) for v in feed.sent]
        record["target_source"] = "detector" if target_from_detector else "cli"
        if len(record["tcp_pose"]) >= 2:
            record["end_xy_minus_target_m"] = [round(record["tcp_pose"][i] - float(feed.asked[i]), 4) for i in (0, 1)]
    if detected is not None:
        record["detector"] = detected
    if chunks:
        record["first_chunk"] = chunks[0]
    if trace:
        from forgis.fk import fk

        xyz = np.array([fk(q)[:3, 3] for _, q in trace] + [np.asarray(record["tcp_pose"][:3], dtype=float)])
        ts = [round(t - t0, 2) for t, _ in trace] + [record["elapsed_s"]]
        record["trace"] = [[t, *np.round(p, 4).tolist()] for t, p in zip(ts, xyz)]
        far = np.linalg.norm(xyz - xyz[-1], axis=1) > 0.005  # more than 5 mm from where it ended
        settled = int(np.nonzero(far)[0][-1]) + 1 if far.any() else 0
        record["settled_at_s"] = ts[settled]
        record["settled_at_chunk"] = settled
        record["travel_m"] = round(float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()), 3)
    say(f"result: {res.error_kind or 'ok'}: {res.reason} ({res.steps} steps, {record['elapsed_s']} s); "
        f"TCP {record['tcp_pose'][:3]} m, mode {record['mode']}")
    if "end_xy_minus_target_m" in record:
        dx, dy = record["end_xy_minus_target_m"]
        say(f"TCP ends {1000 * math.hypot(dx, dy):.0f} mm from the target (end - target = ({dx:+.4f}, {dy:+.4f}) m; "
            f"if this run settled over the block: next --target-offset "
            f"{record['target_offset'][0] + dx:.4f},{record['target_offset'][1] + dy:.4f})")
    if "settled_at_s" in record:
        say(f"within 5 mm of the end from chunk {record['settled_at_chunk']} ({record['settled_at_s']} s) on; "
            f"tool travelled {record['travel_m']} m")
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d-%H%M%S") + f"_{colour}" + ("_dry" if dry_run else "")
        try:
            jpeg = frame_source.image("cam2") if frame_source is not None else ctrl_cell.image("cam2")
            (out_dir / f"{stem}_cam2.jpg").write_bytes(jpeg)
            record["cam2"] = f"{stem}_cam2.jpg"
        except Exception as exc:  # the record matters more than the picture
            say(f"(no cam2 picture: {exc})")
        with open(out_dir / "trials.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        say(f"saved to {out_dir}")
    return record


class _nothing:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_a: Any) -> None:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--colour", "--color", required=True, choices=COLOURS)
    ap.add_argument("--groot-host", default="localhost")
    ap.add_argument("--groot-port", type=int, default=5556)
    ap.add_argument("--frame-server", default="", help="e.g. http://192.168.252.41:5570 (else cell.image(), ~3 s)")
    ap.add_argument(
        "--continuous",
        action="store_true",
        help="main's normal loop instead of stop-and-go (NOT for trials yet: from standstill it skips the steps due "
        "during the observe+infer latency, so its first batch jumps that far ahead in one 1/15 s step)",
    )
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds of policy motion (default 60)")
    ap.add_argument("--dry-run", action="store_true", help="no motion: servo commands only printed")
    ap.add_argument("--from-here", action="store_true", help="don't go home first")
    ap.add_argument("--yes", action="store_true", help="skip the e-stop confirmation (someone IS at the e-stop)")
    ap.add_argument("--out", default=str(ROOT / "data" / "stage1_trials"))
    tg = ap.add_mutually_exclusive_group()
    tg.add_argument("--target", type=parse_xy, default=None, metavar="X,Y",
                    help="target-conditioned model: the block's (x, y) in the base frame, m")
    tg.add_argument("--target-from-detector", action="store_true",
                    help="target = the asked-colour block the scripted survey picks from cam2 here (read-only)")
    ap.add_argument("--target-offset", type=parse_xy, default=(0.0, 0.0), metavar="DX,DY",
                    help="state.target = target - offset (default 0,0; B's SIM offset is %g,%g: calibrate live; "
                    "a negative DX needs the = form: --target-offset=-0.01,0.02)" % B_SIM_OFFSET_XY)
    ap.add_argument("--black-cam1", action="store_true", help="send video.front as an all-zero 640x480 frame")
    ap.add_argument("--slow", type=float, default=1.0, metavar="FACTOR",
                    help=f"run each chunk FACTOR x slower (1..{SLOW_MAX}; stop-and-go: same path, the policy only "
                    "sees the arm at rest; --timeout then counts the slowed seconds)")
    ap.add_argument("--steps", type=int, default=16, metavar="N",
                    help="stop-and-go: send only the first N (1..16) targets of each chunk (B3: 12; its speed spikes "
                    "sit at steps 10-15)")
    args = ap.parse_args(argv)
    if not 1 <= args.steps <= 16:
        ap.error("--steps must be 1..16")
    if args.target_offset != (0.0, 0.0) and args.target is None and not args.target_from_detector:
        ap.error("--target-offset needs --target or --target-from-detector")
    if args.target is not None:
        why = target_outside_bin(args.target)
        if why:
            ap.error(why)

    from forgis.cell import connect
    from forgis.groot_client import GrootPolicy

    ctrl_cell = connect(timeout_s=15.0)  # also loads .env
    estop_cell = DryRunStops() if args.dry_run else connect(timeout_s=1.5)
    token = os.environ.get("GROOT_API_TOKEN") or None
    policy = GrootPolicy(host=args.groot_host, port=args.groot_port, api_token=token, jpeg_quality=90)
    frame_source = None
    cam_cells = None
    if args.frame_server:
        from forgis.frame_client import FrameServerCams

        frame_source = FrameServerCams(args.frame_server, token=os.environ.get("CELL_TOKEN", ""))
        frame_source.image_pair()  # fails here, before any motion, if the frame server isn't running
    else:
        cam_cells = {"cam1": connect(timeout_s=15.0), "cam2": connect(timeout_s=15.0)}
    if not args.dry_run and not args.yes:
        if input("The arm will move (home, then GR00T). Someone at the e-stop? Type 'go': ").strip() != "go":
            print("not moving")
            return 1
    stop_event = threading.Event()

    def on_sigint(*_a: Any) -> None:
        stop_event.set()
        for fn in ("servo_stop", "stop"):
            try:
                getattr(estop_cell, fn)()
            except Exception:
                pass
        print("\nCtrl-C: servo stopped", flush=True)

    signal.signal(signal.SIGINT, on_sigint)
    rec = run_trial(
        ctrl_cell, estop_cell, policy, args.colour, args.timeout, frame_source=frame_source, cam_cells=cam_cells,
        stop_and_go=not args.continuous, dry_run=args.dry_run, from_here=args.from_here, stop_event=stop_event,
        out_dir=Path(args.out),
        target_xy=args.target, target_from_detector=args.target_from_detector, target_offset=args.target_offset,
        black_cam1=args.black_cam1, slow=args.slow, steps=args.steps,
    )
    return exit_code_for(rec)


NORMAL_ENDINGS = (None, "", "timeout")  # hovered (ok) or the stage-1 timeout ended a quiet hover


def exit_code_for(rec: Optional[dict]) -> int:
    """0 only for a normal ending; 3 for a STOP latch, E-STOP, fence refusal, bad policy output, Ctrl-C or anything
    else, so a wrapper (groot_target/run_opening.sh) never moves the arm again after a stop."""
    return 0 if rec is not None and rec.get("error_kind") in NORMAL_ENDINGS else 3


if __name__ == "__main__":
    raise SystemExit(main())
