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
only printed: the arm doesn't move (and the policy keeps seeing the arm where it is).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COLOURS = ("blue", "black", "beige")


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
    min_tcp_z_m: float = 0.085,
    dry_run: bool = False,
    from_here: bool = False,
    stop_event: threading.Event | None = None,
    out_dir: Path | None = None,
    camera_views: dict[str, Any] | None = None,
    say: Any = print,
) -> dict[str, Any]:
    from forgis.orchestrator import LiveCellPolicyRunner

    stop_event = stop_event or threading.Event()
    st = ctrl_cell.state()
    if str(st.get("mode")) != "ready" and not dry_run:  # a dry run moves nothing: it may rehearse on a disabled arm
        raise SystemExit(f"refusing: the arm is '{st.get('mode')}', not 'ready' (enable it on the pendant first)")
    cell = DryRunServo(ctrl_cell) if dry_run else ctrl_cell
    trace: list[tuple[float, Any]] = []  # (s since the stage started, joints) at each observation

    def traced_policy(obs: dict, prompt: str) -> Any:
        trace.append((time.monotonic(), np.asarray(obs["position"], dtype=float).copy()))
        return policy_fn(obs, prompt)

    runner = LiveCellPolicyRunner(
        cell=cell,
        estop_cell=estop_cell,
        policy_fn=traced_policy,
        cam_cells=cam_cells,
        frame_source=frame_source,
        stop_and_go=stop_and_go,
        stage1_timeout_s=timeout_s,
        stage1_min_tcp_z_m=min_tcp_z_m,
        still_hold_s=1e9,  # never end on a pause (see the docstring)
        camera_views=camera_views,
    )
    if not from_here and not dry_run:
        say("moving home first ...")
        say(runner.go_home(stop_event))
    prompt = prompt_for(colour)
    say(f"learned stage 1: '{prompt}' ({'DRY RUN, no motion' if dry_run else 'LIVE'}; "
        f"{'stop-and-go, ' if stop_and_go else ''}{timeout_s:g} s; Ctrl-C stops)")
    t0 = time.monotonic()
    res = runner.run_stage1(prompt, stop_event)
    runner._safe_servo_stop()  # the loop keeps a servo alive only for an inspection pause; none follows here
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
    }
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
    ap.add_argument("--min-tcp-z", type=float, default=0.085,
                    help="end the trial instead of sending a chunk whose FK takes the TCP under this z, m (0: off)")
    ap.add_argument("--dry-run", action="store_true", help="no motion: servo commands only printed")
    ap.add_argument("--from-here", action="store_true", help="don't go home first")
    ap.add_argument("--yes", action="store_true", help="skip the e-stop confirmation (someone IS at the e-stop)")
    ap.add_argument("--out", default=str(ROOT / "data" / "stage1_trials"))
    args = ap.parse_args(argv)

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
    run_trial(
        ctrl_cell, estop_cell, policy, args.colour, args.timeout, frame_source=frame_source, cam_cells=cam_cells,
        stop_and_go=not args.continuous, min_tcp_z_m=args.min_tcp_z, dry_run=args.dry_run, from_here=args.from_here, stop_event=stop_event,
        out_dir=Path(args.out),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
