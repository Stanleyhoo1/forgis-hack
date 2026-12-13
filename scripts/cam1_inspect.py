#!/usr/bin/env python3
"""cam1 inspection at 0.20 m (forgis/cam1_inspect.py): collect labelled shots, inspect a held block, fit, evaluate.

    python scripts/cam1_inspect.py collect --label black_good_1_open --live      # hand a block over, present, save
    python scripts/cam1_inspect.py collect --label black_good_1_open --live --keep-block   # the block already held
    python scripts/cam1_inspect.py inspect --live [--colour black] [--face closed]   # present the held block: verdict
    python scripts/cam1_inspect.py fit [data/inspector/cam1] [--out data/inspector/cam1_model.json]
    python scripts/cam1_inspect.py eval [data/inspector/cam1] [--model PATH]
    python scripts/cam1_inspect.py show DIR [--out sheet.jpg] [--model PATH]    # contact sheet of the crops + scores

LIVE STEPS move the arm exactly as `scripts/cam1_present_test.py held-near` does (its reviewed checks and moves,
imported unchanged; read its docstring): source_above -> the 0.20 m presenting pose -> source_above, move_j only, at
--speed (default 0.10, refused above 0.15 rad/s). Each prints what it will do and needs a typed 'yes' (someone at the
e-stop). collect without --keep-block hands the block over at source_above exactly like cam1_present_test's held step
(the gripper opens to 74 mm, you hold the block between the tips - tips on its two ends, the face to photograph DOWN,
level with the tip ends - Enter, it closes at 50 N, then 'clear'); at the end it asks whether to release the block
(cam1_present_test's release: opens to 74 mm at source_above; hold the block). inspect never moves the gripper.
--face: the face toward cam1, i.e. the OPPOSITE of the face cam2 saw on top (a 'closed' face showing metal -> no_view);
without it the image decides. Every live step takes the held block's grip as 'length' (the handover's).
STOP: the cell monitor's STOP (its latch file, FORGIS_STOP_LATCH, default ~/.forgis/stop_latch) pressed any time after
this command started ends it before its next motion or gripper move, also while a prompt waits (exit 3).
HANDOVER from another program: stop it first, then `python scripts/go_home.py --pose source_above` (not checked here:
watch it), then a live step here.

LABELS: <colour>_<good|defect>_<id>_<face> (tests/data/blocks_real's: blue/black/beige, good blocks blue 1-3, black
1-3, beige 1; the known defects as in its README). Saved under data/inspector/cam1/<label>/<YYYYmmdd-HHMMSS>/:
cam1_<n>.jpg (raw, upside down), crop_<n>.png (rectified, 2 px/mm, jaw axis vertical), overlay_<n>.jpg, meta.json.
inspect's captures go to data/inspector/cam1_runs/<stamp>/ (outside the labelled tree).

Exit codes: 0 done, 2 refused before any motion (a bad or unreadable --model too, before connecting), 1 an error
(nothing further sent), 3 stopped (the cell monitor's STOP), 130 Ctrl-C.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from forgis import cam1_inspect as ci  # noqa: E402

DATA_ROOT = ci.DATA_DIR
RUNS_ROOT = ROOT / "data" / "inspector" / "cam1_runs"
SHEET = ROOT / "data" / "inspector" / "cam1_contact_sheet.jpg"


def parse_label(label: str) -> tuple[str, str, str, str]:
    """(colour, good|defect, id, face) or ValueError."""
    from forgis.anomaly import parse_capture_label

    p = parse_capture_label(label or "")
    if not p or p[3] not in ci.FACES or not p[2]:
        raise ValueError(f"label {label!r}: need <colour>_<good|defect>_<id>_<open|closed>, e.g. black_good_1_open")
    colour, good, bid, face, _ = p
    if colour not in ci.COLOURS:
        raise ValueError(f"label {label!r}: colour {colour!r} is not one of {', '.join(ci.COLOURS)}")
    return colour, "good" if good else "defect", bid, face


def _default_connect():
    from forgis.cell import connect

    return connect()


def _stamp_dir(root: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d, n = root / stamp, 1
    while d.exists():
        n += 1
        d = root / f"{stamp}_{n}"
    return d


def _summary(res: dict, say: Callable[..., Any]) -> None:
    say(f"\n  VERDICT: {res['verdict']}" + (f", score {res['score']:.2f} x tau" if res.get("score") is not None else "")
        + f" | colour seen {res.get('colour_seen')}, face {res.get('face')}, grip {res.get('grip')} "
          f"({res.get('grip_source')}), opening {res.get('opening_mm')} mm")
    say(f"  {res['reason']}")
    for s in res.get("per_shot", []):
        p = s.get("pads") or {}
        sc = s.get("scores") or {}
        say(f"   shot {s['index']}: {'valid' if s['valid'] else 'REJECTED: ' + s['reason']}"
            + (f" | pads {p.get('sep_mm')} mm apart, offset {p.get('offset_px')} px, sharpness {s.get('sharpness')}"
               if p.get("sep_mm") is not None else "")
            + (f" | score {sc.get('score')}" if sc else ""))
    if res.get("dir"):
        say(f"  saved {res['dir']}")
    t = res.get("timing") or {}
    if t:
        say("  timing: " + ", ".join(f"{k} {v}" for k, v in t.items()))


CLAMPED = ("The block is CLAMPED in the gripper at source_above: 'python scripts/cam1_present_test.py release --live' "
           "opens it there (hold the block).")


def stop_guard(should_stop: Callable[[], bool], when: str) -> None:
    """Raise ci.Stopped (nothing further sent) if the cell monitor's STOP was pressed since this command started."""
    if should_stop():
        raise ci.Stopped(f"STOP pressed in the cell monitor ({when}): nothing further sent", False)


def guarded_ask(ask: Callable[[str], str], should_stop: Callable[[], bool]) -> Callable[[str], str]:
    """ask, with the STOP latch checked before the prompt and after the answer (before whatever the answer starts)."""
    def ask2(prompt: str) -> str:
        stop_guard(should_stop, "before a prompt")
        a = ask(prompt)
        stop_guard(should_stop, "while a prompt waited")
        return a
    return ask2


def run_collect(cell, args, *, ask, say, sleep, data_root: Path, model, should_stop, t0: float) -> int:
    c = ci.cpt()
    colour, status, bid, face = parse_label(args.label)
    rec_dir = _stamp_dir(data_root / args.label)
    say(f"cam1 collect '{args.label}' ({colour}, {status}, block {bid}, {face} face toward cam1): "
        + ("the block already in the gripper" if args.keep_block else "hand the block over at source_above")
        + f", present it at 0.20 m, {args.shots} shots, back to source_above; saved in {rec_dir}")
    common = dict(face=face, out_dir=rec_dir, shots=args.shots, speed=args.speed, say=say, sleep=sleep, model=model,
                  label=args.label, should_stop=should_stop, latch_since=t0)
    if args.keep_block:
        res = ci.present_and_inspect(cell, colour, ask=ask, **common)
    else:
        # as cam1_present_test.run_step does for a held step: preconditions and both paths checked (the gripper at
        # the widest it may move with) before the handover, 'yes', the handover (open, Enter, close, 'clear'); then
        # present_and_inspect checks everything again with the gripper's real reading
        geo = c.load_geometry()
        step = c.STEPS[ci.STEP]
        q_t = geo.target(step)
        st0 = c.preconditions(cell, geo, [q_t], say)
        q0 = c._position(st0)
        out_chk = c.check_path(geo, q0, q_t, gripper_reading_m=c.MAX_MOVING_READING_M)
        back_chk = c.check_path(geo, q_t, geo.q_source, gripper_reading_m=c.MAX_MOVING_READING_M)
        for line in (c.describe_path("from here -> held-near", out_chk, args.speed)
                     + c.describe_path("held-near -> source_above", back_chk, args.speed)):
            say(line)
        if not (out_chk.ok and back_chk.ok):
            raise c.Refused("a path check failed (above): nothing sent")
        c.confirm(ask, step, args.speed, out_chk.seconds(args.speed),
                  f" The gripper OPENS first (to {c.LONG_GRIP_PREOPEN_MM:.0f} mm): if a block is in it, hold it.")
        stop_guard(should_stop, "before the handover")
        try:
            c.handover(cell, geo, q0, guarded_ask(ask, should_stop), say, sleep, keep_block=False)
        except ci.Stopped as e:
            raise ci.Stopped(f"{e} during the handover: the gripper may be open or closed on the block, look before "
                             f"reaching in ('python scripts/cam1_present_test.py release --live' opens it)",
                             False) from None
        # the handover's 'clear' was the operator's confirmation: present_and_inspect asks nothing more
        try:
            res = ci.present_and_inspect(cell, colour, ask=None, confirmed=True, **common)
        except c.Refused as e:
            raise c.Refused(f"{e}. {CLAMPED}") from None
        except ci.Stopped as e:
            if e.moved:
                raise
            raise ci.Stopped(f"{e} {CLAMPED}", False) from None
    _summary(res, say)
    try:
        stop_guard(should_stop, "before the release")
        c.run_release(cell, ask=guarded_ask(ask, should_stop), say=say)
    except c.Refused as e:
        say(f"  {e}: the block stays in the gripper at source_above (collect --keep-block presents it again; "
            f"'python scripts/cam1_present_test.py release --live' opens it)")
    except ci.Stopped as e:
        raise ci.Stopped(f"{e}. {CLAMPED}", False) from None
    return 0


def run_inspect(cell, args, *, ask, say, sleep, runs_root: Path, model, should_stop, t0: float) -> int:
    out = Path(args.out) if args.out else _stamp_dir(runs_root)
    say(f"cam1 inspect: present the block in the gripper at 0.20 m ({args.shots} shots), back to source_above, "
        f"verdict; the gripper is not moved; captures in {out}")
    res = ci.present_and_inspect(cell, args.colour, face=args.face, ask=ask, out_dir=out, shots=args.shots,
                                 speed=args.speed, say=say, sleep=sleep, model=model, should_stop=should_stop,
                                 latch_since=t0)
    _summary(res, say)
    say("  The block is STILL IN THE GRIPPER at source_above ('python scripts/cam1_present_test.py release --live' "
        "opens it there; hold the block).")
    return 0


def main(argv: list[str] | None = None, *, connect: Callable[[], Any] | None = None,
         ask: Callable[[str], str] = input, say: Callable[..., Any] = print, sleep: Callable[[float], Any] = time.sleep,
         data_root: Path | None = None, runs_root: Path | None = None) -> int:
    t0 = time.time()        # a cell-monitor STOP pressed after this ends a live step (its latch is compared with it)
    c = ci.cpt()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog="\n".join(__doc__.splitlines()[1:]),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("collect", "inspect"):
        p = sub.add_parser(name)
        p.add_argument("--live", action="store_true", help="talk to the cell (needed)")
        p.add_argument("--shots", type=int, default=3)
        p.add_argument("--speed", type=float, default=c.DEFAULT_SPEED,
                       help=f"move_j speed, rad/s (default {c.DEFAULT_SPEED}, refused above {c.MAX_SPEED})")
        p.add_argument("--model", default=None, help=f"model (default {ci.DEFAULT_MODEL} or $FORGIS_CAM1_MODEL)")
        if name == "collect":
            p.add_argument("--label", required=True, help="<colour>_<good|defect>_<id>_<face>")
            p.add_argument("--keep-block", action="store_true", help="present the block already in the gripper")
        else:
            p.add_argument("--colour", choices=ci.COLOURS, default=None)
            p.add_argument("--face", choices=ci.FACES, default=None,
                           help="the face toward cam1 = the opposite of the face cam2 saw on top (default: the image's)")
            p.add_argument("--out", default=None, help=f"captures folder (default {RUNS_ROOT}/<stamp>)")
    p = sub.add_parser("fit")
    p.add_argument("dir", nargs="?", default=str(DATA_ROOT))
    p.add_argument("--out", default=None, help=f"model path (default {ci.DEFAULT_MODEL} or $FORGIS_CAM1_MODEL)")
    for name in ("eval", "show"):
        p = sub.add_parser(name)
        p.add_argument("dir", nargs="?" if name == "eval" else None, default=str(DATA_ROOT) if name == "eval" else None)
        p.add_argument("--model", default=None)
        if name == "show":
            p.add_argument("--out", default=str(SHEET))
    args = ap.parse_args(argv)

    if args.cmd == "fit":
        out = ci.model_path(args.out)
        data, report = ci.fit(args.dir, out)
        say("\n".join(report))
        lines, _ = ci.evaluate(args.dir, ci.Cam1Model(data))
        say("in-sample check (the goods were fitted on, so only the defect line is a real test):")
        say("\n".join(ln for ln in lines if ln.startswith("==")))
        return 0
    if args.cmd in ("eval", "show"):
        try:
            model = ci.load_model(args.model)
        except ci.ModelError as e:
            say(f"refused: {e}")
            return 2
        lines, rows = ci.evaluate(args.dir, model)
        say("\n".join(lines) if lines else f"no presentations (meta.json + cam1_<n>.jpg) under {args.dir}")
        if args.cmd == "show":
            import cv2

            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.out), ci.contact_sheet(rows))
            say(f"contact sheet -> {args.out}")
        return 0

    # live steps
    if not (math.isfinite(args.speed) and 0 < args.speed <= c.MAX_SPEED):
        say(f"refused: --speed {args.speed} rad/s, must be in (0, {c.MAX_SPEED}]")
        return 2
    if not 1 <= args.shots <= 10:
        say(f"refused: --shots {args.shots}, 1..10")
        return 2
    if args.cmd == "collect":
        try:
            parse_label(args.label)
        except ValueError as e:
            say(f"refused: {e}")
            return 2
    if not args.live:
        say(f"refused: '{args.cmd}' moves the arm: add --live (fit / eval / show need no cell)")
        return 2
    try:   # the model before the cell: a bad file must not surface after the gripper closed on a block
        model = ci.load_model(args.model)
    except ci.ModelError as e:
        say(f"refused: {e} (nothing sent; fix or move the file, or give --model)")
        return 2
    should_stop = ci.latch_stop(t0)
    try:
        cell = (connect or _default_connect)()
        stop_guard(should_stop, "before starting")
        kw = dict(ask=ask, say=say, sleep=sleep, model=model, should_stop=should_stop, t0=t0)
        if args.cmd == "collect":
            return run_collect(cell, args, data_root=data_root or DATA_ROOT, **kw)
        return run_inspect(cell, args, runs_root=runs_root or RUNS_ROOT, **kw)
    except c.Refused as e:
        say(f"REFUSED: {e}")
        return 2
    except ci.Stopped as e:
        say(f"STOPPED: {e}" + (c.RECOVERY if e.moved else ""))
        return 3
    except KeyboardInterrupt:
        say("Ctrl-C: nothing further sent." + c.RECOVERY)
        return 130
    except Exception as e:  # the top level only: nothing below catches around a motion
        say(f"ERROR ({type(e).__name__}): {e}\n  nothing further sent." + c.RECOVERY)
        return 1


if __name__ == "__main__":
    sys.exit(main())
