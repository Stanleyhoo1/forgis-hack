"""Flip + kitting bench. --mode kit = THE TASK, unattended: survey (touching blocks split) -> nudge only if nothing is
pickable (to the nearest clear spot it can be picked from) -> hover -> forgis.defect.inspect on the close-up (only
the target left in) -> open+intact: kit box / defect: reject box (#34 release heights) / closed side up: rim flip.
    FORGIS_REPO=~/forgis-hack python scripts/pickrim_bench.py --mode kit --colour any --rim-wall east --auto \
        --air-margin 0.010 --repeat 10
Order (Stanley: clear whatever we can first): looks open side up (silver busbar from the survey) > unknown > looks
closed; isolated before touching; a block found closed side up is skipped while other candidates remain and flipped
last. A block touching another of its colour: KIT stands (a cut outline only looks worse); REJECT/unreadable -> set
down on its own (same side up), inspected right there and finished in the same cycle.
--repeat 0: until the bin is empty (stops after 3 failed cycles in a row). A Stop, E-stop, protective stop, lost
cell, STILL STUCK or a block lost before its release ends the run with no further motion (restart it by hand). --mode capture --label
blue_good_2_open: labelled inspector shots of one known block (4 hover positions) into data/inspector/live/.
Other main mode: --mode pickrim = bin pick + RIM-LEDGE FLIP, fully unattended with --auto (worked live
2026-12-13 00:36: held open side up, landed closed side up).

    # from a checkout of this branch; FORGIS_REPO = a checkout holding .env (the cell address/token, never copied)
    FORGIS_REPO=~/forgis-hack python scripts/pickrim_bench.py --mode pickrim --colour blue --rim-wall east --auto \
        --air-margin 0.010

pickrim: our own survey from a bin-wide photo (touching blocks split apart by block size; pickable = a grip whose
fingertips clear the walls AND the neighbours) -> hover -> measure the block from the close-up (corners deprojected) -> grip across
its short side (or its long side; --grip auto tries short first, long on the retry), the claw up to 30 deg off the block
when the exact angle clips a wall (pre-open widened; closing squares it up) -> close 20 mm INSIDE the block's width at
40 N (our soft pink tips absorb a 7 mm close-stop and hold nothing) -> cam2 checks it is held (blob area + patch NCC
vs a reference taken closed at the bottom; the width can't tell with soft tips) -> lift -> lay it over a wall's rim
(near/east/west; east/west land it in the flat-pick zone), centre 8 mm inside the rim edge, underside 5 mm over the
rim -> open: it tips over into the bin, flipped -> photo of the landing spot, OPEN/CLOSED side up.
--wall-model height (operator option): each gripper part vs the bin wall AT ITS HEIGHT (floor.json wall_lines; the walls
flare 5-8 mm outward toward the rim) with --outer-reach (0.045: Stanley measured 23 cm across fully open) instead of #34's floor-level box + 64 mm.
Each survey saves survey_<time>.jpg: green pickable, red walls, orange neighbours, magenta not one block.
--air-margin: the wall check's air round the 2F-140 parts under the rim (runner default 0.020 m; Stanley ran 0.010).
Other modes: rim (hand-over + rim flip), pick/block/empty/plan (the older tilt-release flip; needs #37's planner).
--auto: no Enter between moves (someone stays at the e-stop). Ctrl-C stops the arm at any time.
Before letting go it picks a rim spot whose landing area is clear of other blocks (block-coloured pixels of the
cycle-start photo over the bin, deprojected; middle of the wall first, then along it, then the opposite wall).
Nothing pickable (blocks near walls / touching): --nudges (3) press-and-drag one block toward the free middle
with the CLOSED gripper (fits ~3 cm from a wall), feeling the block's top through the wrench (stacked too).
Blocks are found with FastSAM (segment-everything; FASTSAM_PY = a torch+ultralytics venv, see scripts/seg_masks.py)
when available, else colour thresholds (--no-fastsam forces them).
Wi-Fi drops / random timeouts: reads are polled again and moves resumed (same target, from where the arm
stopped, only if it is still and ready) for up to --reconnect-s (180 s).
Photos go to data/pickrim_bench/ (FLIP_OUT to change).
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

import os  # noqa: E402
# which checkout's forgis/ to run: wt_flip (#37's flip branch) by default, FLIP_WT=.../wt_pick for #34's latest
WT = Path(os.environ.get("FLIP_WT", Path(__file__).resolve().parents[1]))  # the checkout whose forgis/ runs
# .env and forgis/defect.py (main's inspector): this checkout, else FORGIS_REPO (a main checkout)
REPO = WT if (WT / "forgis" / "defect.py").exists() else Path(os.environ.get("FORGIS_REPO", WT))
sys.path.insert(0, str(WT))
from dotenv import load_dotenv  # noqa: E402

for _env in (WT / ".env", REPO / ".env", Path(os.environ.get("FORGIS_REPO", WT)) / ".env"):
    if _env.exists():  # the cell address/token (never copied here)
        load_dotenv(_env)
        break
from forgis.cell import connect  # noqa: E402
from forgis.fallback_pick import FallbackPolicyRunner  # noqa: E402

OUT = Path(os.environ.get("FLIP_OUT", WT / "data" / "pickrim_bench"))  # photos: bottom/ref/checks/results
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
        import importlib.util
        # PR #37's branch predates forgis/defect.py: load main's copy by path (it only needs forgis.anomaly)
        spec = importlib.util.spec_from_file_location("main_defect", REPO / "forgis" / "defect.py")
        defect = importlib.util.module_from_spec(spec)
        sys.modules["main_defect"] = defect
        spec.loader.exec_module(defect)
        from forgis.inspector import center_crop_jpeg
        img = cv2.imdecode(np.frombuffer(center_crop_jpeg(jpeg, 0.65, repair_tears=True), np.uint8), cv2.IMREAD_COLOR)
        b = defect.find_block(img)
        if b is None:
            return "no block found near the centre (look at the photo)"
        face, conf = defect.load_model().face(b.color, defect.face_features(img, b))
        return f"{b.color}, {face.upper()} side up ({conf:.2f})"
    except Exception as e:  # the photo is what counts
        return f"(face check failed: {type(e).__name__})"


PAD_XY, PAD_HALF = (0.561, 0.343), 0.15  # the taped pad (16.6 cm) and where a bounce lands; static things are diffed out


def _main_defect():
    import importlib.util
    if "main_defect" not in sys.modules:
        spec = importlib.util.spec_from_file_location("main_defect", REPO / "forgis" / "defect.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["main_defect"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["main_defect"]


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


# Near wall of the grey source bin (config/floor.json source_bin, Yubo's touch-off): inner face line at the touch height
# y = 0.422966 - 0.024116 x; the wall drafts ~1 mm outward up to the rim and the touches sat slightly inside the real
# wall, so the rim's inner edge is taken 1.5 mm further out. The rim's flat top is ~15 mm wide (Stanley, measured).
RIM_X = 0.24  # middle of the near wall, away from the corners (inner floor x 0.127..0.357)


class RunAborted(BaseException):
    """A Stop (cell monitor / Ctrl-C), an E-stop, a protective stop or a lost connection: the whole run ends, with no
    further motion; the operator restarts it. A BaseException like Ctrl-C's, so no `except RuntimeError` pick retry
    and no `except Exception` in the runner can turn it into another try."""


# in a move's CellError or the arm's mode: a stop of some kind, never a pick failure (a pose refusal has none of these)
HALT_TOKENS = ("stop", "emergency", "estop", "e-stop", "protective", "safeguard", "fault", "violation")


# the cell monitor (forgis/monitor/controls.py STOP_LATCH, same default) touches this on every STOP: a STOP pressed
# while the arm is idle leaves the cell 'ready' and latched nowhere else (only when the monitor runs on this computer)
STOP_LATCH = Path(os.environ.get("FORGIS_STOP_LATCH") or Path.home() / ".forgis" / "stop_latch")


def _halt_like(text) -> bool:
    t = str(text or "").lower()
    return any(k in t for k in HALT_TOKENS)


def retryable(cell, stop, e: BaseException) -> None:
    """First thing in every pick-retry handler: raises RunAborted unless `e` is a genuine pick failure - no stop
    requested, no earlier halt, no Stop / E-stop / protective stop / lost connection anywhere in its chain, and the arm
    'ready' right now. Only then may the caller try again."""
    from cell_api import CellError
    from cell_api.client import NoAnswer
    why = None
    if hasattr(cell, "check_latch"):
        cell.check_latch()
    if stop is not None and stop.is_set():
        why = "stop requested"
    elif getattr(cell, "halted", None):
        why = cell.halted
    else:
        x, seen = e, set()
        while x is not None and id(x) not in seen and why is None:
            seen.add(id(x))
            if isinstance(x, NoAnswer):
                why = f"no answer from the cell ({x})"
            elif isinstance(x, CellError) and _halt_like(x):
                why = f"the cell stopped ({x})"
            x = x.__cause__ or x.__context__
    if why is None:
        mode = cell.state().get("mode")
        if mode != "ready":
            why = f"arm mode {mode!r} after: {e}"
    if why is not None:
        if hasattr(cell, "halt"):
            cell.halt(why)
        raise RunAborted(why) from e


def end_run(cell, why: str, exc: type = None):
    """A block stuck on a tip, or one no longer held before its release: someone has to reach in, so the run ends here
    like a stop (never the next cycle's moves while they do)."""
    if hasattr(cell, "halt"):
        cell.halt(why)
    raise (exc or RunAborted)(why)


class ResilientCell:
    """The cell, riding out Wi-Fi drops and random timeouts for up to budget_s (cell_api: Unreachable = nothing sent;
    NoAnswer = sent, unanswered; a motion left unanswered gets a stop from the client first).
    - reads (state, image, gripper_state, jog_status, capabilities) and stops: polled again until they answer;
    - move_l / move_j: if nothing was sent, sent again once the cell answers; if it was sent, waits for the cell, for
      the arm to be still and 'ready', then: target reached -> done, else the SAME target again from where it stopped
      (a stop decelerates along the path, so it carries on along the same line). Not resumed in any other mode;
    - gripper motions: the same command again (an absolute width or open/close).
    A CellError the cell actually gave (refused, failed, 'stopped' by us or a protective stop) is never retried."""

    READS = {"state", "image", "gripper_state", "jog_status", "capabilities", "stop", "gripper_stop"}
    MOVES = {"move_l", "move_j"}
    GRIPS = {"gripper_move", "gripper_open", "gripper_close"}

    def __init__(self, cell, budget_s: float = 180.0):
        self._c, self._budget = cell, float(budget_s)
        self.halted: str | None = None  # once set (a stop, E-stop, protective stop, lost cell): no motion at all
        self._t_start = time.time()  # a cell-monitor STOP latch newer than this halts the run

    def halt(self, why: str) -> None:
        if self.halted is None:
            self.halted = str(why)
            print(f"\n   !! HALT: {why}: no further motion this run (restart it once the cell is safe)", flush=True)

    def check_latch(self) -> None:
        try:
            text = STOP_LATCH.read_text().strip()
            try:
                t = float(text)  # the monitor writes time.time() (an mtime can lag it by a clock tick)
            except ValueError:
                t = STOP_LATCH.stat().st_mtime
        except OSError:
            return
        if t >= self._t_start:
            self.halt("STOP pressed in the cell monitor")

    def stop_once(self) -> str:
        """One stop, no reconnect wait (main()'s exit path, also after a lost cell)."""
        try:
            return self._c.stop()
        except Exception as e:  # noqa: BLE001
            return f"not answered ({type(e).__name__}: {e})"

    def _guard(self, name: str) -> None:
        self.check_latch()
        if self.halted is not None:
            raise RunAborted(f"{name} not sent: the run halted earlier ({self.halted})")

    def start_watch(self, every_s: float = 0.5) -> None:
        """Polls the arm's mode and the monitor's STOP latch in the background (cell_api: one socket per call, so it
        runs beside a move): anything but 'ready' (an E-stop, a protective or safeguard stop, freedrive, ...) seen
        while nothing is moving still halts the run, even if the cell is reset before the next move."""
        def watch():
            while self.halted is None:
                try:
                    mode = self._c.state().get("mode")
                except Exception:  # noqa: BLE001 - the moves ride out / end on a lost connection themselves
                    mode = None
                if mode is not None and mode != "ready":  # freedrive, paused, disabled, error, a stop of any kind
                    self.halt(f"arm mode {mode!r}")
                self.check_latch()
                time.sleep(every_s)
        threading.Thread(target=watch, name="cell-mode-watch", daemon=True).start()

    def _halt_on(self, name: str, e: Exception) -> None:
        """A CellError the cell gave for a motion: a stop of any kind (or the arm no longer 'ready') ends the run;
        anything else (a pose refusal, say) goes back to the caller as before."""
        why = f"{name}: {e}" if _halt_like(e) else None
        if why is None:
            try:
                mode = self._c.state().get("mode")
            except Exception as se:  # noqa: BLE001
                mode = f"unknown ({se})"
            if mode != "ready":
                why = f"{name}: {e} (arm mode {mode!r})"
        if why is not None:
            self.halt(why)
            raise RunAborted(why) from e

    def __getattr__(self, name):
        attr = getattr(self._c, name)
        if not callable(attr):
            return attr
        if name in self.READS:
            return lambda *a, **k: self._retry(name, attr, a, k)
        if name in self.MOVES:
            return lambda *a, **k: self._move(name, attr, a, k)
        if name in self.GRIPS:
            return lambda *a, **k: self._grip(name, attr, a, k)

        def guarded(*a, **k):  # any other command (servo, freedrive, enable, ...): never after a halt
            self._guard(name)
            return attr(*a, **k)
        return guarded

    def _state_when_back(self, why: str, t0: float) -> dict:
        from cell_api.client import NoAnswer
        print(f"\n   !! connection problem ({why}); polling the cell for up to {self._budget:.0f} s ...", flush=True)
        last = 0.0
        while True:
            try:
                st = self._c.state()
                print(f"   !! cell answering again after {time.monotonic() - t0:.0f} s", flush=True)
                return st
            except NoAnswer as e:
                waited = time.monotonic() - t0
                if waited > self._budget:
                    self.halt(f"no connection to the cell for {waited:.0f} s")
                    raise RunAborted(f"no connection to the cell for {waited:.0f} s ({e})") from None
                if waited - last >= 10.0:
                    print(f"   .. still no answer ({waited:.0f} s)", flush=True)
                    last = waited
                time.sleep(2.0)

    def _retry(self, name, fn, a, k):
        from cell_api.client import NoAnswer
        t0 = time.monotonic()
        motion = name not in self.READS
        while True:
            if motion:  # a gripper command sent again after reconnecting: never once the run halted meanwhile
                self._guard(name)
            try:
                return fn(*a, **k)
            except NoAnswer as e:
                if time.monotonic() - t0 > self._budget:
                    self.halt(f"{name}: no answer from the cell")
                    raise RunAborted(f"{name}: no answer from the cell ({e})") from e
                st = self._state_when_back(f"{name}: {e}", t0)
                if motion and _halt_like(st.get("mode")):
                    self.halt(f"{name}: arm mode {st.get('mode')!r} after reconnecting")

    def _grip(self, name, fn, a, k):
        from cell_api import CellError
        from cell_api.client import NoAnswer
        self._guard(name)
        try:
            return self._retry(name, fn, a, k)  # absolute targets: sending again is the same command
        except NoAnswer:
            raise
        except CellError as e:  # the 2F-140 aborts a motion only on a stop, a fault or a timeout: always the end
            self.halt(f"{name}: {e}")
            raise RunAborted(f"{name}: {e}") from e

    @staticmethod
    def _reached(name: str, target, st: dict) -> bool:
        if name == "move_j":
            q = st.get("position") or []
            return len(q) == len(target) and max(abs(float(x) - float(y)) for x, y in zip(q, target)) < math.radians(0.5)
        p = st.get("tcp_pose") or []
        if len(p) < 7:
            return False
        dpos = math.dist([float(v) for v in p[:3]], [float(v) for v in target[:3]])
        dot = abs(sum(float(x) * float(y) for x, y in zip(p[3:7], target[3:7])))
        return dpos < 0.002 and 2.0 * math.acos(min(1.0, dot)) < math.radians(1.0)

    def _move(self, name, fn, a, k):
        from cell_api import CellError
        from cell_api.client import NoAnswer, Unreachable
        target = list(a[0]) if a else list(k.get("pose") or k.get("joints"))
        t0 = time.monotonic()
        while True:
            self._guard(name)
            try:
                return fn(*a, **k)
            except Unreachable as e:  # nothing sent: send it again once the cell answers
                if time.monotonic() - t0 > self._budget:
                    self.halt(f"{name}: cell unreachable")
                    raise RunAborted(f"{name}: cell unreachable ({e})") from e
                self._state_when_back(f"{name} not sent: {e}", t0)
            except NoAnswer as e:  # sent but unanswered: the client stopped the arm (or tried to)
                if time.monotonic() - t0 > self._budget:
                    self.halt(f"{name}: no answer from the cell")
                    raise RunAborted(f"{name}: no answer from the cell ({e})") from e
                st = self._state_when_back(f"{name} unanswered: {e}", t0)
                t1 = time.monotonic()
                while st.get("moving") is True and time.monotonic() - t1 < 30.0:
                    time.sleep(0.5)
                    st = self._retry("state", self._c.state, (), {})
                if st.get("moving") is True:
                    self.halt(f"{name}: the arm is still moving 30 s after reconnecting")
                    raise RunAborted(f"{name}: the arm is still moving 30 s after reconnecting: not resuming")
                if st.get("mode") != "ready":
                    self.halt(f"{name}: arm mode {st.get('mode')!r} after reconnecting")
                    raise RunAborted(f"{name}: arm mode {st.get('mode')!r} after reconnecting: not resuming")
                if self._reached(name, target, st):
                    print(f"   !! {name} had already arrived", flush=True)
                    return "reached (answer lost)"
                print(f"   !! resuming {name} to the same target from where it stopped", flush=True)
            except CellError as e:  # the cell's own answer: a stop ends the run, a refusal goes to the caller
                self._halt_on(name, e)
                raise


def quat_from_R(R) -> list[float]:
    """[qx, qy, qz, qw] of a rotation matrix (Shepperd)."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        k = 2.0 * math.sqrt(t + 1.0)
        q = [(R[2, 1] - R[1, 2]) / k, (R[0, 2] - R[2, 0]) / k, (R[1, 0] - R[0, 1]) / k, 0.25 * k]
    else:
        i = int(np.argmax(np.diag(R)))
        j, m = (i + 1) % 3, (i + 2) % 3
        k = 2.0 * math.sqrt(1.0 + R[i, i] - R[j, j] - R[m, m])
        q = [0.0, 0.0, 0.0, (R[m, j] - R[j, m]) / k]
        q[i] = 0.25 * k
        q[j] = (R[j, i] + R[i, j]) / k
        q[m] = (R[m, i] + R[i, m]) / k
    n = math.sqrt(sum(v * v for v in q))
    return [float(v / n) for v in q]


def _kw_ok(fn, kw: dict) -> dict:
    import inspect
    params = inspect.signature(fn).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kw)
    return {k: v for k, v in kw.items() if k in params}


FAST = {"on": False, "lin": 0.15, "clear_m": 0.03, "held_m": 0.008, "rim_ref_m": 0.125, "pre_tips_m": 0.045,
        "descent": False, "log": None, "split_margin_m": 0.002, "ik_speed": None, "inbin": None}
# --fast (Yubo's review 09:51: approach OK in principle, opt-in, every contact move unchanged): a move_l asked for at
# the default speed runs at FAST["lin"] only when the fingertips - and a held block, held_m below them - stay at least
# clear_m above max(the grey bin's rim, rim_ref_m: the boxes' rims) at BOTH ends: a straight line between two such
# points stays above it. Explicit slow speeds (descents, nudges, set-downs, releases) are never touched.


def _fast_speed(runner, xyz):
    from forgis import tool as _T
    try:
        cur = runner.cell.state()["tcp_pose"][:3]
    except Exception:  # noqa: BLE001
        return None
    ref = max(float(runner.floor.source_bin.wall_top_z_m), FAST["rim_ref_m"])
    low_tips = min(float(cur[2]), float(xyz[2])) - _T.FINGERTIP_BELOW_TCP_M - FAST["held_m"]
    return FAST["lin"] if low_tips >= ref + FAST["clear_m"] else None


def _fast_split(runner, xyz):
    """A default-speed move that crosses the fast threshold height (descending into the bin from above, or lifting out
    of it): the crossing point on the straight line, so the part above runs fast and the part below as before. None if
    the move doesn't cross it."""
    from forgis import tool as _T
    try:
        cur = [float(v) for v in runner.cell.state()["tcp_pose"][:3]]
    except Exception:  # noqa: BLE001
        return None
    ref = max(float(runner.floor.source_bin.wall_top_z_m), FAST["rim_ref_m"])
    z_thr = ref + FAST["clear_m"] + FAST["held_m"] + _T.FINGERTIP_BELOW_TCP_M  # TCP z where the tips cross it
    # split split_margin_m above it: the arm lands ~0.1 mm off a commanded point (staged run 1, 12-13: a lift's slow
    # part ended 0.13 mm under the threshold, so its fast part started 29.87 mm over the rim); 2 mm keeps every fast
    # part's start over the rule
    z_thr += FAST["split_margin_m"]
    z0, z1 = cur[2], float(xyz[2])
    if (z0 - z_thr) * (z1 - z_thr) >= 0 or abs(z1 - z0) < 1e-6:
        return None
    t = (z_thr - z0) / (z1 - z0)
    if not 0.05 < t < 0.95:  # a sliver either way: not worth two moves
        return None
    return [cur[i] + t * (float(xyz[i]) - cur[i]) for i in range(3)], z1 < z0


class _ik_speed:
    """--fast sets runner.move_j_speed 0.25 for the named-pose move_j's; inside a move_l or guarded descent the IK
    fallback (fallback_pick's ik_speed=self.move_j_speed: its in-bin rotations) keeps the speed it had before --fast
    (Yubo's --fast review MEDIUM, 12-13)."""

    def __init__(self, runner):
        self.r, self.saved = runner, None

    def __enter__(self):
        if FAST["on"] and FAST["ik_speed"] is not None:
            self.saved, self.r.move_j_speed = self.r.move_j_speed, FAST["ik_speed"]

    def __exit__(self, *exc):
        if self.saved is not None:
            self.r.move_j_speed = self.saved
        return False


def move_l(runner, xyz, q, stop, **kw):
    """runner._safe_move_l, dropping keywords this checkout's version doesn't take (check_platform is #37's).
    --fast: free-space legs at FAST["lin"] (see FAST); a move crossing the threshold height is split there."""
    no_inbin = bool(kw.pop("no_inbin", False))  # --fast-inbin: not for this move (it ends right above a block)
    if FAST["on"] and kw.get("speed") is None:
        fs = _fast_speed(runner, xyz)
        if fs is not None:
            kw["speed"] = fs
        else:
            sp = _fast_split(runner, xyz)
            if sp is not None:
                mid, descending = sp
                k1, k2 = dict(kw), dict(kw)
                (k1 if descending else k2)["speed"] = FAST["lin"]
                k1["no_inbin"] = k2["no_inbin"] = no_inbin
                k1["label"] = f"{kw.get('label') or 'move'}:{'fast' if descending else 'slow'}-part"
                k2["label"] = f"{kw.get('label') or 'move'}:{'slow' if descending else 'fast'}-part"
                move_l(runner, mid, q, stop, **k1)
                return move_l(runner, xyz, q, stop, **k2)
    if FAST["on"] and FAST["inbin"] and kw.get("speed") is None and not no_inbin:
        # --fast-inbin (Stanley 12-13, 'quite slow'): a default-speed move_l the --fast rule keeps slow (under the
        # rims) is a NON-contact move by construction - every contact move passes its own explicit speed (feel 5 mm/s,
        # drag 2 cm/s, set-downs 1 cm/s) and the guarded descent is the runner's own (runner.move_l_speed, untouched)
        kw["speed"] = FAST["inbin"]
    if FAST["log"] is not None:
        try:
            start = list(runner.cell.state()["tcp_pose"])
        except Exception:  # noqa: BLE001
            start = None
        FAST["log"].append({"kind": "move_l", "label": kw.get("label"), "speed": kw.get("speed"), "start": start,
                            "end": [float(v) for v in xyz] + [float(v) for v in q],
                            "opening_mm": kw.get("opening_mm")})
    with _ik_speed(runner):
        return runner._safe_move_l([float(v) for v in xyz], list(q), stop, **_kw_ok(runner._safe_move_l, kw))


def guarded_descend(runner, xyz, q, stop, lift_to_z: float, **kw) -> None:
    """runner._guarded_descend; #34's newer version returns (ok, reason): on a failed descent lift straight up, raise."""
    with _ik_speed(runner):
        res = runner._guarded_descend([float(v) for v in xyz], list(q), stop, **_kw_ok(runner._guarded_descend, kw))
    if isinstance(res, tuple) and not res[0]:
        move_l(runner, [xyz[0], xyz[1], lift_to_z], q, stop, check_walls=False, monotonic_z_dir="up",
               label="descent-abort:up")
        raise RuntimeError(f"guarded descent stopped: {res[1]}; lifted straight up")


def rim_yaw(cell, wall_theta: float) -> float:
    """Of the two claw angles along the wall, the one that leaves wrist_3 nearest home's (no cable wind-up). A tool
    pointing down turns opposite to wrist_3, and move_l turns the short way round (checked against IK)."""
    st = cell.state()
    R = rot(st["tcp_pose"][3:7])
    yaw_now = math.atan2(R[1, 0], R[0, 0])
    w3_now = float(st["position"][5])
    home_w3 = math.radians(json.loads((WT / "config" / "poses.json").read_text())["home"]["joints_deg"][5])
    def w3_after(t: float) -> float:
        return w3_now - math.atan2(math.sin(t - yaw_now), math.cos(t - yaw_now))
    best = min((wall_theta, wall_theta + math.pi), key=lambda t: abs(w3_after(t) - home_w3))
    print(f"   claw along the wall at {math.degrees(best) % 360:.0f} deg: wrist_3 {math.degrees(w3_now):.0f} -> "
          f"{math.degrees(w3_after(best)):.0f} deg (home {math.degrees(home_w3):.0f})")
    return best


def _bin_walls():
    """config/floor.json source_bin (scripts/touch_off.py rim): wall_lines = each wall's inner face at FLOOR level
    (the touches ~100 mm up moved down the draft: line = touch face + slope_in), draft_deg, depth_m."""
    sb = json.loads((WT / "config" / "floor.json").read_text())["source_bin"]
    return ({k: (float(v[0]), float(v[1])) for k, v in sb["wall_lines"].items()},
            math.tan(math.radians(float(sb.get("draft_deg", 5.0)))), float(sb.get("depth_m", 0.117)))


WALL_LINES, DRAFT_TAN, BIN_DEPTH_M = _bin_walls()
SOURCE_BIN_Y_MIN = float(json.loads((WT / "config" / "floor.json").read_text())["source_bin"]["y_min"])


def wall_at(wall: str, s: float, h: float) -> float:
    """The wall's inner face at h (m) above the floor: x (x_min / x_max walls, s = y) or y (y_min / y_max, s = x).
    The walls lean outward (draft): the rim's inner edge (h = depth) lies ~10 mm outside the floor-level line. Checked
    on the cell 2026-12-13: cam2 put the west rim's inner edge at x 0.0959 at y 0.512; this gives 0.0961. (The lines
    used to be typed in here and taken as the RIM edge: 10 mm inside it, and the bin had since moved 1 cm west.)"""
    a, b = WALL_LINES[wall]
    return a + b * s + (-1.0 if wall in ("x_min", "y_min") else 1.0) * h * DRAFT_TAN


def rim_edge_y(x: float) -> float:
    return wall_at("y_min", x, BIN_DEPTH_M)


RIM_WALL = "near"  # --rim-wall: near (y_min, closest to the robot), east (x_max) or west (x_min)


def rim_spot(inside: float, wall: str | None = None, along: float | None = None) -> tuple[np.ndarray, float, np.ndarray]:
    """(block centre xy over the rim, the wall's direction angle, unit vector into the bin) for the middle of a wall.
    Walls from floor.json wall_lines (floor level) + the draft up to the rim: wall_at(..., BIN_DEPTH_M).
    East/west flips land the block with its long side along x, inside the y-closing pick zone (x 0.17-0.31,
    y 0.54-0.64); the near wall lands it at y ~0.49, outside it."""
    wall = wall or RIM_WALL
    if wall == "near":
        x = 0.24 if along is None else float(along)
        edge = np.array([x, rim_edge_y(x)])
        return edge + [0.0, inside], math.atan(WALL_LINES["y_min"][1]), np.array([0.0, 1.0])
    y = 0.59 if along is None else float(along)  # middle of the 33 cm side walls
    if wall == "east":
        edge = np.array([wall_at("x_max", y, BIN_DEPTH_M), y])
        return edge - [inside, 0.0], math.atan2(1.0, WALL_LINES["x_max"][1]), np.array([-1.0, 0.0])
    if wall == "west":
        edge = np.array([wall_at("x_min", y, BIN_DEPTH_M), y])
        return edge + [inside, 0.0], math.atan2(1.0, WALL_LINES["x_min"][1]), np.array([1.0, 0.0])
    raise ValueError(wall)


def vertical_quat_tool_x(theta: float) -> list[float]:
    """Tool pointing straight down with its closing axis (tool x) at base-xy angle theta."""
    x = np.array([math.cos(theta), math.sin(theta), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return quat_from_R(np.column_stack([x, y, z]))


def rim_flip(cell, runner, stop, args, n: int) -> bool:
    """Stanley's ledge flip: lay the block across the bin's rim, long side pointing into the bin, its centre a little
    INSIDE the rim's inner edge, and let go just above the rim: it tips over the edge and lands flipped in the bin."""
    print(f"\n===== rim flip {n} =====")
    ask("1) to staging_above")
    print("  ", runner._move_pose("staging_above", stop_event=stop))
    cell.gripper_move(0.1384, 18.0)
    if not ask("2) HAND IT THE BLOCK: open side DOWN, fingers on its two LONG edges, its underside level with the "
               "fingertip ends", required=True):
        return False
    cell.gripper_move(0.0148, 18.0)
    time.sleep(1.0)
    w = cell.gripper_state().get("width", 0.0)
    print(f"   gripper reading {w * 1000:.1f} mm ({'holding' if w > 0.025 else 'EMPTY'})")
    if w <= 0.025:
        print("   no block held: stopping")
        return False
    rise = runner.gripper_calib.delta_m(46.5 if args.colour != "beige" else 40.9)
    (bx, by), wall_theta, inward = rim_spot(args.rim_inside)
    cur = cell.state()
    cur_x = rot(cur["tcp_pose"][3:7])[:, 0]
    theta = rim_yaw(cell, wall_theta)
    q = vertical_quat_tool_x(theta)
    rim_z = float(runner.floor.source_bin.wall_top_z_m)
    tcp_release = rim_z + args.rim_above + 0.032 - rise  # block underside = tips at the block width
    high = 0.30
    print(f"   {RIM_WALL} wall: block centre ({bx:.4f}, {by:.4f}) ({args.rim_inside * 1000:.0f} mm inside the rim edge), "
          f"underside {args.rim_above * 1000:.0f} mm above the rim (z {rim_z:.4f}) -> TCP z {tcp_release:.4f}")
    for label, xyz, mono, spd in (("3) high above the rim spot, claw turned along the wall", [bx, by, high], None, None),
                                  ("4) down to 3 cm above the release height", [bx, by, tcp_release + 0.03], "down", None),
                                  ("5) slowly down to the release height", [bx, by, tcp_release], "down", 0.01)):
        if not ask(f"{label}: tcp {[round(v, 4) for v in xyz]}"):
            return False
        move_l(runner, [float(v) for v in xyz], q, stop, speed=spd, check_walls=False, check_platform=False,
                            monotonic_z_dir=mono, label=f"rim:{label[:2]}")
    if not ask("6) OPEN: let go, the block should tip over the edge into the bin"):
        return False
    cell.gripper_open()
    time.sleep(1.2)
    ask("7) straight up")
    move_l(runner, [bx, by, high], q, stop, check_walls=False, check_platform=False, monotonic_z_dir="up",
                        label="rim:up")
    # photo from above the landing area (camera, not the claw, over it), tool straight down as at staging_above
    qv = list(cur["tcp_pose"][3:7])  # the vertical orientation the arm had at staging_above
    Rv = rot(qv)
    cam = Rv @ runner.calib.tcp_T_camera[:3, 3]
    land = np.array([bx, by]) + inward * 0.06
    hover = [float(land[0] - cam[0]), float(land[1] - cam[1]), 0.20]
    ask(f"8) to a photo hover over the landing spot: tcp {[round(v, 3) for v in hover]}")
    move_l(runner, hover, qv, stop, check_walls=False, check_platform=False, label="rim:photo")
    time.sleep(0.6)
    jpeg = cell.image("cam2")
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"rim_result_{time.strftime('%H%M%S')}.jpg"
    p.write_bytes(jpeg)
    print(f"   photo: {p}\n   RESULT: {which_side_up(jpeg)}")
    ask("9) back to staging_above")
    print("  ", runner._move_pose("staging_above", stop_event=stop))
    return True


def find_colour_block(bgr, colour: str):
    """forgis.defect.find_block (its filters unchanged) but only for <colour>: the nearest block of THAT colour to the
    image centre. find_block alone returns the nearest block of any colour, which with several blocks in the bin was
    a black one next to the blue target (live, 2026-12-13 01:50). Black excludes what the blue mask claims (dark blue
    also reads as black)."""
    mod = _main_defect()
    orig = mod.colour_masks

    def only(img):
        m = orig(img)
        own = m[colour] & ~m["blue"] if colour == "black" else m[colour]
        return {colour: own}

    mod.colour_masks = only
    try:
        return mod.find_block(bgr)
    finally:
        mod.colour_masks = orig


def refine_with_prior(runner, jpeg: bytes, tcp_pose, parts: list[dict], expect: dict):
    """Blocks touching along a whole side don't fall apart by erosion at close range (live 03:04: two blue blocks end
    to end stayed one 121 x 66 mm blob, centre between them). Keep only the close-up pixels inside the footprint the
    survey measured for the target (its centre, long axis and size, + 6 mm) and measure those."""
    import cv2
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    c = np.asarray(expect["c"], float)
    p = min(parts, key=lambda q: float(np.min(np.hypot(*(q["pts"] - c).T))) if len(q["pts"]) else 9.0)
    vs, us = np.nonzero(p["mask"])
    vs, us = vs[::2], us[::2]
    keep_v, keep_u = [], []
    u = np.array([math.cos(expect["long_yaw"]), math.sin(expect["long_yaw"])])
    v = np.array([-u[1], u[0]])
    ha, hb = expect["long"] / 2000.0 + 0.010, expect["short"] / 2000.0 + 0.010
    nbrs = [np.asarray(n, float) for n in expect.get("nbrs", [])]
    for uu, vv in zip(us, vs):
        q = runner.calib.pixel_to_plane_base(float(uu), float(vv), w, h, tcp_pose, floor=runner.floor, z_offset_m=runner.h_c_m)
        if q is None:
            continue
        pt = np.asarray(q, float)[:2]
        if nbrs:  # the target's side of the line halfway to each neighbour: two touching blocks meet about there
            ok = all(float((pt - (c + n) / 2) @ ((c - n) / max(1e-6, float(np.linalg.norm(c - n))))) >= 0.001 for n in nbrs)
        else:  # no neighbour known: the survey's footprint, 10 mm of slack
            rel = pt - c
            ok = abs(rel @ u) <= ha and abs(rel @ v) <= hb
        if ok:
            keep_v.append(vv)
            keep_u.append(uu)
    if len(keep_u) < 200:
        return None
    sub = np.zeros_like(p["mask"])
    sub[np.array(keep_v), np.array(keep_u)] = 1
    sub = cv2.dilate(sub, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))) & p["mask"]
    sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    inf = _part_info(runner, sub, w, h, tcp_pose)
    if inf is None:
        return None
    vs2, us2 = np.nonzero(sub)
    return {"colour": p["colour"], "mask": sub, "c": inf[0], "long": inf[1], "short": inf[2], "long_yaw": inf[3],
            "single": 40.0 <= inf[1] <= 80.0 and 30.0 <= inf[2] <= 62.0, "split": True, "refined": True,
            "pts": _deproject(runner, us2[::4], vs2[::4], w, h, tcp_pose)}


def block_at_hover(cell, runner, colour: str, hit, expect: dict | None = None) -> dict:
    """From the hover close-up: the <colour> block nearest the target, touching neighbours split off (find_block
    alone drops a blob of two touching blocks and took a block 74 mm away, live 02:4x)."""
    import cv2
    st = cell.state()
    jpeg = cell.image("cam2")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"hover_{time.strftime('%H%M%S')}.jpg").write_bytes(jpeg)
    parts = colour_parts(jpeg, runner, st["tcp_pose"], colour, min_px=3000, pts_step=4, max_px=150000, use_detector=False)
    ref_xy = expect["c"] if (expect is not None and "c" in expect) else hit[:2]
    if not parts:
        if DETECTOR["path"] or (expect is not None and expect.get("from_det")):
            record_det_veto(ref_xy, colour, f"no {colour} block in the hover photo")
        raise RuntimeError(f"no {colour} block in the hover photo")
    p = min(parts, key=lambda q: math.dist(q["c"], hit[:2]))
    off = math.dist(p["c"], hit[:2])
    if expect is not None and (not p["single"] or off > 0.015):
        r = refine_with_prior(runner, jpeg, st["tcp_pose"], parts, expect)
        if r is not None:
            print(f"   close-up blob {p['long']:.0f} x {p['short']:.0f} mm (touching blocks): kept the survey's footprint "
                  f"for the target -> {r['long']:.0f} x {r['short']:.0f} mm")
            p, off = r, math.dist(r["c"], hit[:2])
    print(f"   block {colour}: {p['long']:.0f} x {p['short']:.0f} mm, centre ({p['c'][0]:.4f}, {p['c'][1]:.4f}), "
          f"{off * 1000:.0f} mm from the target; long axis at {math.degrees(p['long_yaw']):.0f} deg"
          f"{' (split from a touching block)' if p['split'] else ''}")
    if off > 0.025:
        if DETECTOR["path"] or (expect is not None and expect.get("from_det")):
            record_det_veto(ref_xy, colour, f"nearest {colour} block {off * 1000:.0f} mm away")
        raise RuntimeError(f"the nearest {colour} block in the close-up is {off * 1000:.0f} mm from the target")
    if not p["single"]:
        raise RuntimeError("the block under the camera isn't one block's size (lying on another?)")
    p["jpeg"] = jpeg
    allb = sam_blocks(jpeg, runner, st["tcp_pose"], 1500, 150000, use_detector=False)  # cached: FastSAM already ran on this photo
    if allb:
        own = p["mask"] > 0
        others = np.zeros_like(own)
        for c in allb:
            cm_ = c["mask"] > 0
            if float((cm_ & own).sum()) / max(1, int(cm_.sum())) < 0.5:
                others |= cm_
        p["others_mask"] = others
        # touching ANY other block (Yubo's run 09:15: a black one against a good blue - painted out, it cut the blue's
        # outline straight: 'outline 2.41' -> REJECT; only same-colour neighbours counted as touching)
        big, small = touching_neighbours(own, [c["mask"] > 0 for c in allb], colour)
        if big:
            p["touching_any"] = True
            print("   it touches another block in the close-up")
        elif small:
            print(f"   {small} block-coloured segment(s) touch it in the close-up that aren't block-sized (a shadow, a "
                  f"broken-off bit, the wall: < {TOUCH_MIN_FRAC:.0%} or > {TOUCH_MAX_FRAC:.0f}x a block): not a neighbour")
    return p


TOUCH_MIN_FRAC = 0.4  # a touching segment counts as a neighbouring BLOCK only at >= this share of the block's area
TOUCH_MAX_FRAC = 4.0  # ... and at most this many times it: bigger is the bin's wall / its shadow, not a block (antigravity's
                      # replay, 12-13: black 2's 'neighbour' in 4/4 close-ups was a dark wall/shadow segment of 4.75-9.33x
                      # the block's area; two touching blocks merged into one segment are ~2x)


TOUCH_BEIGE_SCALE = (60.0 * 46.5) / (40.7 * 40.9)  # Yubo's review: a beige is ~1.68x smaller than an RS PRO block, so
                                                   # its ratio to a merged RS PRO pair is 1.68x higher


def touching_neighbours(own, masks, colour: str | None = None) -> tuple[int, int]:
    """Segments touching the block (within 6 px, >= 40 px of contact) that aren't the block itself (< 50 % inside it):
    (block-sized ones, smaller ones). Staged run 6 (12-13): black 2 (broken outline) was 'touching' in 3 of 4
    close-ups with no block within 8 cm - a small dark piece next to it (its shadow or a broken-off bit) - so its
    REJECT was never applied (nudged twice, set down once). A real neighbour is a whole block."""
    import cv2
    grown = cv2.dilate(own.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    area = max(1, int(own.sum()))
    big = small = 0
    for cm_ in masks:
        n = int(cm_.sum())
        if not n or float((cm_ & own).sum()) / n >= 0.5:
            continue
        if int((grown & cm_ & ~own).sum()) < 40:
            continue
        if n > TOUCH_MAX_FRAC * (TOUCH_BEIGE_SCALE if colour == "beige" else 1.0) * area:
            small += 1  # a wall / shadow segment: logged with the small ones, never a neighbour
        elif n >= TOUCH_MIN_FRAC * area:
            big += 1
        else:
            small += 1
    return big, small


SINGLE_MAX_MM = (70.0, 58.0)  # a blob longer/wider than this is several blocks touching: split it (RS PRO measures
                              # 60-66 x 46-55; a 75 x 49 'block' was a black + a touching beige, live 05:31)


def is_single(colour: str, long_mm: float, short_mm: float) -> bool:
    if colour == "beige":
        return 32.0 <= long_mm <= 55.0 and 28.0 <= short_mm <= 55.0
    return 45.0 <= long_mm <= 70.0 and 35.0 <= short_mm <= 58.0


def _rect_on_plane(runner, rect, w, h, tcp_pose, top_z):
    import cv2
    cs = [runner.calib.pixel_to_plane_base(float(u), float(v), w, h, tcp_pose, plane_z_m=top_z)
          for u, v in cv2.boxPoints(rect)]
    if any(c is None for c in cs):
        return None
    c = np.array([np.asarray(p, float)[:2] for p in cs])
    sides = [c[(i + 1) % 4] - c[i] for i in range(4)]
    lens = [float(np.linalg.norm(v)) for v in sides]
    lv = sides[int(np.argmax(lens))]
    return c.mean(axis=0), max(lens) * 1000.0, min(lens) * 1000.0, math.atan2(lv[1], lv[0])


def _part_info(runner, mask, w, h, tcp_pose):
    import cv2
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not cnts:
        return None
    rect = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
    g = runner.calib.pixel_to_plane_base(float(rect[0][0]), float(rect[0][1]), w, h, tcp_pose, floor=runner.floor,
                                         z_offset_m=runner.h_c_m)
    if g is None:
        return None
    return _rect_on_plane(runner, rect, w, h, tcp_pose, float(runner.floor.z_at(float(g[0]), float(g[1]))) + 0.005)


def _split(mask):
    """Blocks touching: erode until the blob falls apart into >= 2 big pieces, then hand every pixel back to its
    nearest piece. Blocks lying ON each other don't fall apart: the blob stays whole (too big = nudge it)."""
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m, total = mask.copy(), int(mask.sum())
    for _ in range(30):
        m = cv2.erode(m, k)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            break
        big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.06 * total]
        if len(big) >= 2:
            d = np.stack([cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 3) for i in big])
            owner = np.argmin(d, axis=0)
            return [((owner == j) & (mask > 0)).astype(np.uint8) for j in range(len(big))]
    return [mask]


FASTSAM_PY = os.environ.get("FASTSAM_PY", "")  # a venv with torch + ultralytics (see scripts/seg_masks.py)
FASTSAM_SCRIPT = os.environ.get("FASTSAM_SCRIPT", str(WT / "scripts" / "seg_masks.py"))
USE_FASTSAM = True   # --no-fastsam: the colour thresholds only
_SEG = None          # the FastSAM server process (None: not started; False: unavailable)
_SEG_CACHE: dict = {}


def fastsam_masks(jpeg: bytes):
    """Instance masks (N x H x W uint8) from FastSAM-s, a segment-everything model (separate venv with torch;
    ~0.3 s an image on the laptop GPU, loaded once). It outlines every object by its edges, not its colour: black
    blocks under bright light, touching blocks and wall shading stop being colour problems. None if unavailable."""
    global _SEG
    if not USE_FASTSAM or _SEG is False:
        return None
    key = hash(jpeg)
    if key in _SEG_CACHE:
        return _SEG_CACHE[key]
    import subprocess
    import tempfile
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        if _SEG is None:
            if not (Path(FASTSAM_PY).exists() and Path(FASTSAM_SCRIPT).exists()):
                raise FileNotFoundError("FastSAM venv/script not found")
            _SEG = subprocess.Popen([FASTSAM_PY, FASTSAM_SCRIPT, "--serve", str(OUT / "segout")], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=open(OUT / "fastsam.log", "a"), text=True, bufsize=1,
                                    cwd=str(Path(FASTSAM_SCRIPT).resolve().parent))
            line = _SEG.stdout.readline().strip()
            if line != "ready":
                raise RuntimeError(f"FastSAM server said {line!r}")
            print("   FastSAM ready (segment-everything detector)")
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False, dir=str(OUT)) as f:
            f.write(jpeg)
        _SEG.stdin.write(f.name + "\n")
        _SEG.stdin.flush()
        out = _SEG.stdout.readline().split()
        os.unlink(f.name)
        masks = np.load(out[0])["masks"]
        if len(_SEG_CACHE) > 8:
            _SEG_CACHE.clear()
        _SEG_CACHE[key] = masks
        return masks
    except Exception as e:
        print(f"   !! FastSAM unavailable ({type(e).__name__}: {e}): colour thresholds instead")
        _SEG = False
        return None


DETECTOR = {"path": None, "proc": None, "names": None}  # --detector: our trained block detector (YOLO-seg), overhead photos only
DET_CLASSES = ["blue_open", "blue_closed", "black_open", "black_closed", "beige_open", "beige_closed"]
_VALID_DET_COLOURS = ("blue", "black", "beige")
_VALID_DET_FACES = ("open", "closed")
DET_VETOES: list[tuple[tuple[float, float], str]] = []  # ((x, y), colour): close-up vetoed this (xy, colour)
DET_VETO_RADIUS_M = 0.030  # 30 mm spatial tolerance for remembering a close-up colour veto
DET_FACE_CONF_MIN = 0.55   # below this det_conf, don't override side_hint's heuristic with face_det
DETECTOR_START_TIMEOUT_S = 30.0
DETECTOR_CALL_TIMEOUT_S = 15.0
DET_STATS = {"calls": 0, "detections": 0, "phantoms": 0, "vetoes": 0, "unknown_cls": 0,
             "empty_fallbacks": 0, "errors": 0}
_DET_CACHE: dict = {}
_DET_AUDIT_SEEN: set[tuple[int, int]] = set()


def is_det_vetoed(xy, colour: str) -> bool:
    """True if a recent close-up vetoed `colour` within DET_VETO_RADIUS_M of `xy`."""
    x, y = float(xy[0]), float(xy[1])
    return any(c == colour and math.dist((x, y), vxy) < DET_VETO_RADIUS_M for vxy, c in DET_VETOES)


def record_det_veto(xy, colour: str, reason: str = "") -> None:
    """Remember a close-up colour disagreement at (xy, colour) so the survey skips re-hovering it."""
    x, y = float(xy[0]), float(xy[1])
    if is_det_vetoed((x, y), colour):
        return
    DET_VETOES.append(((x, y), str(colour)))
    DET_STATS["vetoes"] += 1
    print(f"   detector veto remembered: not {colour} at ({x:.3f}, {y:.3f})"
          + (f" ({reason})" if reason else ""))


def clear_det_vetoes(near_xy=None, radius_m: float = 0.040) -> None:
    """Clear detector colour vetoes globally (near_xy is None) or within radius_m of a moved block."""
    if near_xy is None:
        DET_VETOES.clear()
        return
    x, y = float(near_xy[0]), float(near_xy[1])
    DET_VETOES[:] = [(vxy, c) for vxy, c in DET_VETOES if math.dist((x, y), vxy) >= radius_m]


def _is_colour_veto_error(e: BaseException, colour: str | None = None) -> bool:
    msg = str(e).lower()
    if "colour disagreement in close-up" in msg:
        return True
    if colour:
        c = colour.lower()
        return (f"no {c} block in the hover photo" in msg
                or f"the nearest {c} block in the close-up is " in msg)
    return ("block in the hover photo" in msg or "block in the close-up is " in msg)


def _parse_det_class(cls_id, cls_name=None, names_map=None) -> tuple[str, str] | None:
    """Map detector class ID / model.names entry to (colour, face), or None for unknown/out-of-range IDs."""
    raw = None
    if cls_name is not None:
        raw = str(cls_name).strip()
    elif names_map is not None:
        try:
            cid = int(cls_id)
        except (TypeError, ValueError):
            return None
        if isinstance(names_map, dict):
            raw = str(names_map.get(cid, "")).strip()
        elif isinstance(names_map, (list, tuple)) and 0 <= cid < len(names_map):
            raw = str(names_map[cid]).strip()
        else:
            return None
    else:
        try:
            cid = int(cls_id)
        except (TypeError, ValueError):
            return None
        if 0 <= cid < len(DET_CLASSES):
            raw = DET_CLASSES[cid]
        else:
            return None
    if not raw:
        return None
    toks = [t for t in raw.lower().replace("-", "_").replace(" ", "_").split("_") if t]
    colour = next((t for t in toks if t in _VALID_DET_COLOURS), None)
    face = next((t for t in toks if t in _VALID_DET_FACES), None)
    if colour is None or face is None:
        return None
    return colour, face


def _det_colour_ok(col: str, hsv: np.ndarray, blk: dict, mask: np.ndarray) -> bool:
    """Colour sanity check for a detector mask: rejects grey bin floor, shadows, and pink fingertips
    without rejecting shaded/lit real blocks."""
    h, s, v = hsv[..., 0][mask], hsv[..., 1][mask], hsv[..., 2][mask]
    if len(h) == 0:
        return False
    # Reject pink gripper fingertips (tip_windows: H >= 150, S > 110, V > 110)
    if float(((h >= 145) & (s >= 80) & (v >= 80)).mean()) >= 0.25:
        return False
    fr = {k: float(m[mask].mean()) for k, m in blk.items()}
    if col == "blue":
        return fr["blue"] >= 0.15 or float(((h >= 90) & (h <= 142) & (s >= 40) & (v >= 25)).mean()) >= 0.20
    if col == "black":
        return fr["black"] >= 0.15 and fr["blue"] < 0.50 and fr["beige"] < 0.50
    if col == "beige":
        hh, ss, vv = float(np.median(h)), float(np.median(s)), float(np.median(v))
        warm = 8 <= hh <= 38 and 12 <= ss <= 110 and vv >= 45 and fr["blue"] < 0.20
        return fr["beige"] >= 0.15 or warm
    return False


def _readline_timeout(stream, timeout_s: float) -> str:
    """Read one line from a subprocess pipe with a bounded timeout (no hang on stalled model load/inference)."""
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):
        return stream.readline()
    import select
    ready, _, _ = select.select([fd], [], [], timeout_s)
    if not ready:
        raise TimeoutError(f"detector timed out after {timeout_s:.1f} s")
    return stream.readline()


def _kill_detector_proc() -> None:
    proc = DETECTOR.get("proc")
    if proc and proc is not False:
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
    DETECTOR["proc"] = False


def check_detector_ready(path: str | None) -> tuple[bool, str]:
    """Startup check for --detector: verifies model file and FastSAM/detector runner exist before launching."""
    if not path:
        return False, "no detector model path"
    p = Path(path)
    if not p.is_file():
        return False, f"detector model not found: {p}"
    if not FASTSAM_PY or not Path(FASTSAM_PY).exists():
        return False, f"FASTSAM_PY not found ({FASTSAM_PY or 'unset'})"
    if not Path(FASTSAM_SCRIPT).is_file():
        return False, f"detector server script not found: {FASTSAM_SCRIPT}"
    return True, "ok"


def _det_audit_once(jpeg: bytes, det, *, phantoms: int = 0, unknown_cls: int = 0, empty_fallback: bool = False) -> None:
    """Record per-photo detector stats once even when survey2 queries blue/black/beige on the same image."""
    key = (DETECTOR["path"], hash(jpeg))
    tok = (key, id(det))
    if tok in _DET_AUDIT_SEEN:
        return
    if len(_DET_AUDIT_SEEN) > 16:
        _DET_AUDIT_SEEN.clear()
    _DET_AUDIT_SEEN.add(tok)
    if key not in _DET_CACHE:
        DET_STATS["calls"] += 1
        DET_STATS["detections"] += int(len(det[0]))
    DET_STATS["phantoms"] += phantoms
    DET_STATS["unknown_cls"] += unknown_cls
    if empty_fallback:
        DET_STATS["empty_fallbacks"] += 1


def detector_blocks(jpeg: bytes):
    """(masks N x H x W, class ids N, confidences N[, names N]) from the trained detector (seg_masks.py --model,
    segvenv), or None. Trained 2026-12-13 on copy-paste piles of real cut-outs from the bench's overhead photos."""
    if not DETECTOR["path"] or DETECTOR["proc"] is False:
        return None
    key = (DETECTOR["path"], hash(jpeg))
    if key in _DET_CACHE:
        return _DET_CACHE[key]
    import subprocess
    import tempfile
    tmp_path = None
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        if DETECTOR["proc"] is None:
            ok, why = check_detector_ready(DETECTOR["path"])
            if not ok:
                raise FileNotFoundError(why)
            with open(OUT / "detector.log", "a") as errf:
                DETECTOR["proc"] = subprocess.Popen(
                    [FASTSAM_PY, FASTSAM_SCRIPT, "--serve", str(OUT / "detout"), "--model", DETECTOR["path"]],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True,
                    bufsize=1, cwd=str(Path(FASTSAM_SCRIPT).resolve().parent))
            line = _readline_timeout(DETECTOR["proc"].stdout, DETECTOR_START_TIMEOUT_S).strip()
            if line != "ready":
                raise RuntimeError(f"detector server said {line!r}")
            print(f"   block detector ready ({Path(DETECTOR['path']).name})")
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False, dir=str(OUT)) as f:
            f.write(jpeg)
            tmp_path = f.name
        DETECTOR["proc"].stdin.write(tmp_path + "\n")
        DETECTOR["proc"].stdin.flush()
        out = _readline_timeout(DETECTOR["proc"].stdout, DETECTOR_CALL_TIMEOUT_S).split()
        if not out:
            raise RuntimeError("detector server closed stdout without output")
        with np.load(out[0]) as d:
            if "names" in d:
                res = (d["masks"], d["cls"], d["conf"], d["names"])
            else:
                res = (d["masks"], d["cls"], d["conf"])
        DET_STATS["calls"] += 1
        DET_STATS["detections"] += int(len(res[0]))
        if len(_DET_CACHE) > 8:
            _DET_CACHE.clear()
        _DET_CACHE[key] = res
        return res
    except Exception as e:  # noqa: BLE001 - the bench goes on with FastSAM + colour rules
        DET_STATS["errors"] += 1
        print(f"   !! block detector unavailable ({type(e).__name__}: {e}): FastSAM + colour rules instead")
        _kill_detector_proc()
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _extract_fastsam_cands(masks, img, hsv, blk, keep, runner, w: int, h: int, tcp_pose, min_px: int, max_px: int):
    cands = []
    for m in masks:
        m = (m > 0) & keep
        a = int(m.sum())
        if not min_px <= a <= max_px:
            continue
        fr = {k: float(v[m].mean()) for k, v in blk.items()}
        col = max(fr, key=fr.get)
        hh, ss, vv = (float(np.median(hsv[..., i][m])) for i in range(3))
        warm = 8 <= hh <= 38 and 12 <= ss <= 110 and vv >= 45 and fr["blue"] < 0.2
        if fr[col] < 0.35 and not warm:
            continue
        inf = _part_info(runner, m.astype(np.uint8), w, h, tcp_pose)
        if inf is None:
            continue
        if warm and is_single("beige", inf[1], inf[2]):
            # the WTN 4 under the cell's light: beige thresholds caught 34 % of one, the other (in the wall's shadow)
            # read 45 % 'black' - but its outline is the WTN 4's size and its median hue warm (H 19-24, S 30-37;
            # black/blue blocks H 112-120, the grey bin ~110): beige (Yubo's run 05:58, both missed)
            col = "beige"
        elif fr[col] < 0.35:
            continue
        single = is_single(col, inf[1], inf[2])
        err = abs(inf[1] - BLOCK_LONG_MM.get(col, 60.0)) + abs(inf[2] - runner.grasp_width_mm_for_color(col))
        cands.append({"mask": m.astype(np.uint8), "colour": col, "info": inf, "single": single, "err": err, "px": a})
    return cands


def sam_blocks(jpeg: bytes, runner, tcp_pose, min_px: int, max_px: int, *, use_detector: bool = True):
    """FastSAM (or overhead --detector) masks -> blocks: block-coloured inside the gripper-free view, min..max px.
    Each: (mask, colour, info) where info = _part_info (centre, long, short, long yaw); 'single' = one block's size.
    Nested duplicates keep the highest-confidence (detector, class-agnostic NMS) or best-sized (FastSAM). None if
    FastSAM is unavailable."""
    import cv2
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    cm = _main_defect().colour_masks(img)
    blk = {"blue": cm["blue"], "black": cm["black"] & ~cm["blue"], "beige": cm["beige"]}
    keep = gripper_free_mask(h, w).astype(bool)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    det = detector_blocks(jpeg) if (use_detector and DETECTOR["path"] and float(tcp_pose[2]) > 0.25) else None  # overhead view only
    use_det = False
    cands = []
    if det is not None and len(det[0]) > 0 and det[0].shape[1:] == (h, w):
        use_det = True
        det_names = det[3] if len(det) >= 4 else None
        names_map = det_names if isinstance(det_names, dict) else DETECTOR.get("names")
        phantoms = unknown_cls = 0
        for j, m in enumerate(det[0]):
            m = (m > 0) & keep
            a = int(m.sum())
            if not min_px <= a <= max_px:
                continue
            cls_name = det_names[j] if (det_names is not None and not isinstance(det_names, dict) and j < len(det_names)) else None
            parsed = _parse_det_class(det[1][j], cls_name=cls_name, names_map=names_map)
            if parsed is None:
                unknown_cls += 1
                continue
            col, face = parsed
            if not _det_colour_ok(col, hsv, blk, m):
                phantoms += 1
                continue
            inf = _part_info(runner, m.astype(np.uint8), w, h, tcp_pose)
            if inf is None:
                continue
            cands.append({"mask": m.astype(np.uint8), "colour": col, "info": inf, "single": is_single(col, inf[1], inf[2]),
                          "err": abs(inf[1] - BLOCK_LONG_MM.get(col, 60.0)) + abs(inf[2] - runner.grasp_width_mm_for_color(col)),
                          "px": a, "face_det": face, "det_conf": float(det[2][j]), "from_det": True})
        _det_audit_once(jpeg, det, phantoms=phantoms, unknown_cls=unknown_cls, empty_fallback=(len(cands) == 0))
        if not cands:
            # L3: if every detector mask was filtered out (unknown/phantom), let FastSAM check before declaring empty
            fmasks = fastsam_masks(jpeg)
            if fmasks is not None and fmasks.shape[1:] == (h, w):
                use_det = False
                cands = _extract_fastsam_cands(fmasks, img, hsv, blk, keep, runner, w, h, tcp_pose, min_px, max_px)
    else:
        if det is not None:
            # L3: 0 detector detections -> fall back cleanly to FastSAM (not straight to colour thresholds)
            _det_audit_once(jpeg, det, empty_fallback=True)
        masks = fastsam_masks(jpeg)
        if masks is None or masks.shape[1:] != (h, w):
            return None
        cands = _extract_fastsam_cands(masks, img, hsv, blk, keep, runner, w, h, tcp_pose, min_px, max_px)

    if use_det:
        # L1: class-agnostic post-NMS — highest detector confidence always wins overlapping masks across classes
        cands.sort(key=lambda c: (-c["det_conf"], not c["single"], c["err"]))
    else:
        cands.sort(key=lambda c: (not c["single"], c["err"]))
    kept = []
    for c in cands:  # duplicates: keep highest-conf (detector) or best-sized (FastSAM) of overlapping masks
        if use_det:
            if any(float((c["mask"] & k["mask"]).sum()) / max(1, min(c["px"], k["px"])) > 0.5 for k in kept):
                continue
        else:
            if any(float((c["mask"] & k["mask"]).sum()) / c["px"] > 0.5 for k in kept):
                continue
        kept.append(c)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    for c in kept:  # touching another block of its colour: a REJECT on it gets a second look on its own
        grown = cv2.dilate(c["mask"], k5) > 0
        c["touching"] = any((grown & (k["mask"] > 0)).any() for k in kept
                            if k is not c and k["colour"] == c["colour"] and k["single"])
    return kept


def _split_rec(runner, mask, w, h, tcp_pose, depth: int = 0) -> list:
    """Split until every piece is one block's size (3+ blocks touching need more than one split)."""
    info = _part_info(runner, mask, w, h, tcp_pose)
    if info is None:
        return []
    if depth >= 4 or (info[1] <= SINGLE_MAX_MM[0] and info[2] <= SINGLE_MAX_MM[1]):  # (beige: smaller, same rule)
        return [(mask, info)]
    pieces = _split(mask)
    if len(pieces) == 1:
        return [(mask, info)]
    out = []
    for pc in pieces:
        out += _split_rec(runner, pc, w, h, tcp_pose, depth + 1)
    return out


def _axes_from_busbar(img, parts, runner, w, h, tcp_pose, min_px):
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if min_px < 2000:  # bin-wide: the busbar is a few px, its axis unreliable (1 deg vs 81-96 up close): outline axis
        return
    need = 40
    for p in parts:
        if p["colour"] == "beige":  # WTN 4: square, its own rules
            continue
        y = busbar_yaw(hsv, p["mask"], runner, w, h, tcp_pose, need)
        if y is not None:
            p["long_yaw"], p["axis"] = y, "busbar"


def busbar_yaw(hsv, mask, runner, w: int, h: int, tcp_pose, min_px: int):
    """The block's LONG axis from its metal (busbar + clamps run along the RS PRO's 60 mm length, assets/cad): the
    outline can't tell - with clamps, hooks and shadow it measures ~60 x 58 mm up close, and its bounding rectangle
    flipped 90 deg in 3 of 4 close-ups (live 05:10: the 'long grip' clamped the long sides, 4x). None: too little metal
    (closed side up)."""
    import cv2
    cnts = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not cnts:
        return None
    fill = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(fill, cnts, -1, 1, cv2.FILLED)
    inside = cv2.erode(fill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    vs, us = np.nonzero(inside & (hsv[..., 2] > 150) & (hsv[..., 1] < 70))
    if len(us) < min_px:
        return None
    pts = _deproject(runner, us[::2], vs[::2], w, h, tcp_pose)
    if len(pts) < 8:
        return None
    ev, vec = np.linalg.eigh(np.cov((pts - pts.mean(axis=0)).T))
    if ev.max() < 1.15 * max(1e-12, ev.min()):  # no axis (busbar + clamps + screws: variance ratio 1.2-1.8 seen)
        return None
    e = vec[:, int(np.argmax(ev))]
    return math.atan2(e[1], e[0])


def colour_parts(jpeg: bytes, runner, tcp_pose, colour: str, min_px: int = 300, pts_step: int = 3,
                 max_px: int = 15000, *, use_detector: bool = True) -> list[dict]:
    """Every <colour> block in a photo, blocks that touch split apart by block size. Each part: centre (base xy, on
    the block-top plane), long/short side (mm), long axis yaw, its floor points, single (one block's size)."""
    import cv2
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    sb_ = sam_blocks(jpeg, runner, tcp_pose, max(200, min_px // 2), max_px, use_detector=use_detector)
    if sb_ is not None:
        parts = []
        for c in sb_:
            if c["colour"] != colour:
                continue
            pieces = [(c["mask"], c["info"])]
            if not c["single"]:
                # a different-colour neighbour inside the outline (black + touching beige, live 05:31): keep this colour
                cmk = _main_defect().colour_masks(img)
                own = (cmk[colour] & ~cmk["blue"]) if colour == "black" else cmk[colour]
                sub = ((c["mask"] > 0) & own).astype(np.uint8)
                k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                sub = cv2.morphologyEx(cv2.morphologyEx(sub, cv2.MORPH_CLOSE, k7), cv2.MORPH_OPEN, k7)
                ncc_, lab_, st_, _ = cv2.connectedComponentsWithStats(sub)
                if ncc_ > 1:
                    big = 1 + int(np.argmax(st_[1:, cv2.CC_STAT_AREA]))
                    sub = (lab_ == big).astype(np.uint8)
                    sinf = _part_info(runner, sub, w, h, tcp_pose)
                    if sinf is not None and is_single(colour, sinf[1], sinf[2]):
                        pieces = [(sub, sinf)]
            if not is_single(colour, pieces[0][1][1], pieces[0][1][2]):  # touching same-colour blocks: split by size
                pieces = _split_rec(runner, pieces[0][0], w, h, tcp_pose) or pieces
            for pm, inf in pieces:
                if any(math.dist(q["c"], inf[0]) < 0.015 for q in parts):  # the same block from another outline
                    continue
                vs, us = np.nonzero(pm)
                parts.append({"colour": colour, "mask": pm, "c": inf[0], "long": inf[1], "short": inf[2],
                              "long_yaw": inf[3], "single": is_single(colour, inf[1], inf[2]),
                              "split": c["touching"] or len(pieces) > 1, "sam": True, "face_det": c.get("face_det"),
                              "det_conf": c.get("det_conf"), "from_det": bool(c.get("from_det")),
                              "pts": _deproject(runner, us[::pts_step], vs[::pts_step], w, h, tcp_pose)})
        _axes_from_busbar(img, parts, runner, w, h, tcp_pose, min_px)
        return parts
    mm = _main_defect().colour_masks(img)
    m = ((mm[colour] & ~mm["blue"]) if colour == "black" else mm[colour]).astype(np.uint8) * gripper_free_mask(h, w)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k5), cv2.MORPH_OPEN, k5)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    parts = []
    for i in range(1, n):
        if not min_px <= st[i, cv2.CC_STAT_AREA] <= max_px:
            continue
        comp = (lab == i).astype(np.uint8)
        pieces = _split_rec(runner, comp, w, h, tcp_pose)
        for pc, inf in pieces:
            if pc.sum() < 0.5 * min_px:
                continue
            vs, us = np.nonzero(pc)
            parts.append({"colour": colour, "mask": pc, "c": inf[0], "long": inf[1], "short": inf[2], "long_yaw": inf[3],
                          "single": is_single(colour, inf[1], inf[2]), "split": len(pieces) > 1,
                          "pts": _deproject(runner, us[::pts_step], vs[::pts_step], w, h, tcp_pose)})
    _axes_from_busbar(img, parts, runner, w, h, tcp_pose, min_px)
    return parts


def others_than(own_pts, r: float = 0.008) -> np.ndarray:
    """BIN_POINTS (every block's floor pixels) without the ones of this block."""
    if len(BIN_POINTS) == 0 or own_pts is None or len(own_pts) == 0:
        return BIN_POINTS
    o = np.asarray(own_pts)[::3]
    d = np.min(np.hypot(BIN_POINTS[:, None, 0] - o[None, :, 0], BIN_POINTS[:, None, 1] - o[None, :, 1]), axis=1)
    return BIN_POINTS[d > r]


OUTER_REACH_M = 0.045  # --outer-reach: the widest part past the tips' gap. Stanley measured 23 cm across fully open
                       # (2026-12-13): 115 mm from the axis - 70 mm half gap = 45 mm (photos 54-60, Yubo's model 64)


# cam1 and the loose stack it stands on (bucket, tray, crate) are next to the base: on low moves near the bin's near
# (robot-side, y_min) wall the forearm reaches them (forgis.fk keep-out, PR #56: 340/480 grasp poses within 5 cm of
# that wall inside the 3 cm margin box, 44/480 at 5-10 cm, none further; none in the west 5 cm, the box starts at
# x 0.19). Until the bench checks its planned poses against fk's keep-out: no TCP xy within CAM1_WALL_M of the near
# wall at x >= CAM1_X_MIN_M with the tips under the rim (grasps, nudge presses and drags, set-downs, and so their
# descent columns). --cam1-wall 0 turns it off.
CAM1_WALL_M = 0.07
CAM1_X_MIN_M = 0.17
CAM1_LEFT = 0  # blocks the last survey skipped for it
CAM1_HOVER = False  # set by hover_over: inspection hovers are exempt (they clear cam1's real stack; raising gains nothing)


def cam1_zone(runner, x: float, y: float) -> bool:
    y_min = SOURCE_BIN_Y_MIN if runner is None else runner.floor.source_bin.y_min
    return CAM1_WALL_M > 0 and x >= CAM1_X_MIN_M and y < y_min + CAM1_WALL_M


def cam1_crosses(runner, a, b) -> bool:
    """A low straight move from xy a to xy b passes through the zone (exact; the wall check sees its ends only)."""
    if CAM1_WALL_M <= 0:
        return False
    a, b = np.asarray(a, float), np.asarray(b, float)
    y_max = (SOURCE_BIN_Y_MIN if runner is None else runner.floor.source_bin.y_min) + CAM1_WALL_M
    lo, hi = 0.0, 1.0
    for p0, dp, bound, ge in ((a[0], b[0] - a[0], CAM1_X_MIN_M, True), (a[1], b[1] - a[1], y_max, False)):
        if abs(dp) < 1e-12:
            if (p0 < bound) if ge else (p0 >= bound):
                return False
            continue
        t = (bound - p0) / dp
        if (dp > 0) == ge:
            lo = max(lo, t)
        else:
            hi = min(hi, t)
    return lo <= hi and any(cam1_zone(runner, *(a + t * (b - a))) for t in (lo, 0.5 * (lo + hi), hi))


def cam1_refusal(runner, x: float, y: float, z: float) -> str | None:
    """Why a TCP at (x, y, z) is in cam1's keep-out zone, or None."""
    from forgis import tool as T
    sb = runner.floor.source_bin
    if sb is None or not cam1_zone(runner, float(x), float(y)):
        return None
    if float(z) - T.FINGERTIP_BELOW_TCP_M >= float(sb.wall_top_z_m) + T.RIM_TIPS_CLEARANCE_M:
        return None
    return (f"cam1 keep-out: ({float(x):.3f}, {float(y):.3f}) is within {CAM1_WALL_M * 100:.0f} cm of the near wall "
            f"at x >= {CAM1_X_MIN_M} with the tips under the rim (the forearm reaches cam1's stack there)")


def add_cam1_keep_out(runner) -> None:
    """Every wall check the bench and the runner make (grasps, nudges, set-downs, check_walls moves) also refuses
    cam1's keep-out zone."""
    inner = runner.check_bin_wall_clearance

    def check(x, y, z, *a, **k):
        why = None if CAM1_HOVER else cam1_refusal(runner, x, y, z)
        return (False, why) if why else inner(x, y, z, *a, **k)

    runner.check_bin_wall_clearance = check


def height_aware_clearance(runner, x: float, y: float, z: float, opening_mm: float | None = None, quat=None, *,
                           color: str | None = None):
    """runner.check_bin_wall_clearance, but each gripper part (forgis.tool.TOOL_PARTS) is checked against the bin's
    wall AT ITS HEIGHT: the floor-level box at the floor, the wall 100 mm up (floor.json wall_lines, floor level, +
    the draft: wall_at) higher, linearly between. The outer fingers
    reach OUTER_REACH_M past the tips' gap; finger_pad_margin_m of air everywhere. Tilted tools: the runner's check."""
    from forgis import tool as T
    sb = runner.floor.source_bin
    if quat is None:
        return runner._orig_wall_check(x, y, z, opening_mm, quat, color=color)
    R = rot(list(quat))
    if math.degrees(math.acos(max(-1.0, min(1.0, -float(R[2, 2]))))) > 3.0:
        return runner._orig_wall_check(x, y, z, opening_mm, quat, color=color)
    tips_z = float(z) - T.FINGERTIP_BELOW_TCP_M
    rim = float(sb.wall_top_z_m)
    if tips_z >= rim + T.RIM_TIPS_CLEARANCE_M:
        return True, "fingertips above bin wall top"
    open_mm = runner.preopen_actual_mm(color) if opening_mm is None else float(opening_mm)
    floor_z = float(runner.floor.z_at(float(x), float(y)))
    th = math.atan2(R[1, 0], R[0, 0])
    c, s_ = abs(math.cos(th)), abs(math.sin(th))
    mrg = float(runner.finger_pad_margin_m)
    parts = [(0.0, T.PINK_TIP_OUTER_M, T.PINK_DEPTH_M / 2, "pink tips"),
             (T.PINK_FINGER_LENGTH_M - 0.004, T.PINK_TOP_OUTER_M, T.PINK_DEPTH_M / 2, "pink finger tops")]
    for bottom, along, across, name in T.TOOL_PARTS[1:]:
        parts.append((bottom, OUTER_REACH_M if "outer" in name else along, across, name))
    for bottom, along, across, name in parts:
        bz = tips_z + bottom
        if bz >= rim + 0.005:
            continue
        f = min(1.0, max(0.0, (bz - floor_z) / 0.100))
        xmin = sb.x_min + (wall_at("x_min", y, 0.100) - sb.x_min) * f  # the wall 100 mm up (floor-level line + draft)
        xmax = sb.x_max + (wall_at("x_max", y, 0.100) - sb.x_max) * f
        ymin = sb.y_min + (wall_at("y_min", x, 0.100) - sb.y_min) * f
        ymax = sb.y_max + (wall_at("y_max", x, 0.100) - sb.y_max) * f
        ra, rc = open_mm / 2000.0 + along + mrg, across + mrg
        mx, my = ra * c + rc * s_, ra * s_ + rc * c
        if x - mx < xmin or x + mx > xmax or y - my < ymin or y + my > ymax:
            return False, (f"{name} ({(bz - floor_z) * 1000:.0f} mm up) would reach x {x - mx:.3f}..{x + mx:.3f}, "
                           f"y {y - my:.3f}..{y + my:.3f}; wall there x {xmin:.3f}..{xmax:.3f}, y {ymin:.3f}..{ymax:.3f}")
    return True, "clear of the walls at every part's height"


def fingers_clear(x: float, y: float, th: float, open_mm: float, obstacles) -> bool:
    """The two open fingertips' footprints (each ~5 mm thick past the opening, 20 mm pink depth across, +3 mm of air)
    hold no other block: the fingers come down to 2.5 mm over the floor, below a neighbour's top."""
    if obstacles is None or len(obstacles) == 0:
        return True
    u = np.array([math.cos(th), math.sin(th)])
    v = np.array([-math.sin(th), math.cos(th)])
    rel = np.asarray(obstacles) - np.array([x, y])
    a, b = rel @ u, rel @ v
    for sgn in (1.0, -1.0):
        # a pink tip is ~5 mm thick just outside the opening (PINK_TIP_OUTER_M) and ~20 mm deep: its footprint
        # 2.5 mm +- 5.5 mm (5 mm + 3 mm air) past the opening's edge, +-13 mm across
        ac = sgn * (open_mm / 2000.0 + 0.0025)
        if int(((np.abs(a - ac) <= 0.0055) & (np.abs(b) <= 0.013)).sum()) >= 3:
            return False
    return True


def evaluate_part(runner, part: dict, colour: str, w3: float, yaw: float, obstacles, verbose: bool = False):
    """The grip for this block: short side first (live: it held every time), then the long side; each up to
    ALIGN_MAX_DEG off with the pre-open widened; walls (runner's check) and neighbours (finger footprints) clear.
    (side, grip width mm, aligning_grasp tuple) or None."""
    x, y = float(part["c"][0]), float(part["c"][1])
    short_w = runner.grasp_width_mm_for_color(colour)
    long_nom = BLOCK_LONG_MM.get(colour, 60.0)
    across = part["long_yaw"] + math.pi / 2
    square = colour == "beige"  # the RS PRO measures near-square (clamps, shadow) but isn't: 60 x 46.5
    # beige: closing ALONG its longer outline axis first (fingers on its ends, ~47 mm apart), as the long grip does for
    # the RS PRO. Yubo's run 07:11-07:12: two grips across it (fingers on the long sides) stopped at 25-27 mm and the
    # block slid out on the lift; the one along it held. Across only where along doesn't fit.
    yaws = [across + t for t in ((math.pi / 2, -math.pi / 2, 0.0, math.pi) if square else (0.0, math.pi))]
    long_mm = min(max(part["long"], long_nom), long_nom + 8.0)
    options = []
    # the LONG grip first (fingers on the flatter short ends): closing fully at 60 N, the short grip's tips wrapped
    # round the notched long sides (24 mm on a 46.5 mm block) and it slipped out on the lift, twice (live 05:00);
    # the long grip held every time. The short grip only where the long one can't clear.
    if GRIP in ("long", "auto") and long_nom > short_w + 5:
        options.append(("long", long_nom, [t + math.pi / 2 for t in yaws[:2]] + [t - math.pi / 2 for t in yaws[:2]],
                        {"grip_mm": long_nom, "other_mm": short_w}))
    if square:
        # aligning_grasp ranks angles by wrist travel, not by order: the along / across preference needs two options.
        # After a slip here, the other one first (on a ~44 x 44 mm outline the 'long' axis can flip between looks)
        pair = [("short", short_w, yaws[:2], {}), ("short", short_w, yaws[2:], {})]
        options.extend(pair[::-1] if grip_fails_at((x, y)) % 2 == 1 else pair)
    elif GRIP in ("short", "auto") or long_nom <= short_w + 5:
        options.append(("short", short_w, yaws, {}))
    best = None
    for name, w_mm, bases, kw in options:
        gz = runner.safe_grasp_z_m(x, y, width_mm=w_mm) - GRASP_LOWER_M
        b = aligning_grasp(runner, x, y, gz, bases, long_mm, colour, w3, yaw, obstacles=obstacles, **kw)
        if verbose:
            print(f"   {name} grip (across {w_mm:.1f} mm): "
                  + (f"claw {b[5]:+d} deg off, pre-open {b[4]:.0f} mm" if b else "no angle clears the walls/neighbours"))
        if b is not None and best is None:  # first that fits, in preference order
            best = (name, w_mm, b)
    return best


DEFERRED: list = []  # where blocks found CLOSED side up sit (flipped only once nothing can go into a box)
IN_BIN_COUNT = -1  # blocks the last survey saw inside the bin (any state)
STATS = {"kit": 0, "reject": 0, "flip": 0, "isolate": 0, "nudge": 0, "detector": DET_STATS}
SURVEY_EXTRA_AIR_M = 0.003  # the survey's pickable verdict keeps this much more air than the grasp itself
UNSURE_AT: list = []  # whole run: where an inspection gave no verdict (a block stays put while set aside)


def unsure_at(xy) -> int:
    return sum(1 for f in UNSURE_AT if math.dist(f, (float(xy[0]), float(xy[1]))) < 0.012)


GRIP_FAILS: list = []  # whole run: where a grip failed; a block that failed twice is set aside (Yubo 06:30: one beige
                       # retried for 2 cycles until the run stopped, the other blocks never nudged)


def grip_fails_at(xy) -> int:
    return sum(1 for f in GRIP_FAILS if math.dist(f, (float(xy[0]), float(xy[1]))) < 0.012)


SKIPPED: list = []   # this cycle: blocks the close-up found ungrippable (walls/neighbours): not candidates, nudgeable
OPEN_METAL_FRAC = 0.008  # silver (V > 150, S < 70) inside a blue/black block's outline from the bin-wide view:
                         # open side up 3.9-6.6 %, closed 0 % (02:56 photo); beige is pale itself: no hint


def side_hint(hsv, part: dict) -> str:
    """'open' / 'closed' / '?' from the bin-wide photo: the open side shows the busbar and screws."""
    import cv2
    if part.get("face_det"):  # the trained detector's call (overhead photos with --detector)
        if part.get("det_conf") is None or float(part["det_conf"]) >= DET_FACE_CONF_MIN:
            return part["face_det"]
    if part["colour"] == "beige":
        return "?"
    cnts = cv2.findContours(part["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    fill = np.zeros_like(part["mask"])
    cv2.drawContours(fill, cnts, -1, 1, cv2.FILLED)
    inside = cv2.erode(fill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    frac = float((inside & (hsv[..., 2] > 150) & (hsv[..., 1] < 70)).sum()) / max(1, int(inside.sum()))
    part["metal"] = frac
    return "open" if frac >= OPEN_METAL_FRAC else ("closed" if frac == 0.0 else "?")


def known_closed(xy) -> bool:
    return any(math.dist(xy, d) < 0.02 for d in DEFERRED)


def survey2(cell, runner, colour: str, ref_jpeg: bytes):
    """Our own survey from the bin-wide photo (check_pose): every <colour> block, touching ones split apart; pickable =
    one block's size and a grip whose fingers clear the walls and the neighbours. (the best part or None, all parts)."""
    import cv2
    hsv = cv2.cvtColor(cv2.imdecode(np.frombuffer(ref_jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2HSV)
    pose, qv = check_pose()
    parts = []
    for col in (("blue", "black", "beige") if colour == "any" else (colour,)):
        parts += colour_parts(ref_jpeg, runner, [*pose, *qv], col, min_px=300, pts_step=3)
    for p in parts:  # same-colour blocks close by: where a close-up blob of touching blocks gets cut
        p["nbrs"] = [q["c"] for q in parts if q is not p and q["colour"] == p["colour"] and math.dist(q["c"], p["c"]) < 0.09]
    st = cell.state()
    R = rot(st["tcp_pose"][3:7])
    yaw, w3 = math.atan2(R[1, 0], R[0, 0]), float(st["position"][5])
    sb = runner.floor.source_bin
    cands = []
    for p in parts:
        x, y = float(p["c"][0]), float(p["c"][1])
        if not (sb.x_min < x < sb.x_max and sb.y_min < y < sb.y_max):
            p["why"] = "outside"
            continue
        if is_det_vetoed((x, y), p["colour"]):
            p["why"], p["by"] = "vetoed", "closeup"
            print(f"   {p['colour']} ({x:.3f}, {y:.3f}): skipped - close-up vetoed this colour here")
            continue
        if any(math.dist((x, y), d) < 0.02 for d in SKIPPED):
            p["why"], p["by"] = "blocked", "walls"
            print(f"   {p['colour']} ({x:.3f}, {y:.3f}): ungrippable up close earlier this cycle")
            continue
        if cam1_zone(runner, x, y):
            p["why"], p["by"] = "blocked", "cam1"
            print(f"   {p['colour']} ({x:.3f}, {y:.3f}): skipped - within {CAM1_WALL_M * 100:.0f} cm of the near wall, "
                  "the forearm would reach cam1's stack (cam1 keep-out; a nudge from outside it may free it)")
            continue
        if grip_fails_at((x, y)) >= 2:
            p["why"], p["by"] = "blocked", "grip"
            print(f"   {p['colour']} ({x:.3f}, {y:.3f}): failed to grip twice here: set aside (a nudge may move it)")
            continue
        tag = f"{p['colour']} ({x:.3f}, {y:.3f}) {p['long']:.0f} x {p['short']:.0f} mm{' (split from touching blocks)' if p['split'] else ''}"
        if not p["single"]:
            p["why"] = "merged"
            print(f"   {tag}: not one block's size (lying on/in another?)")
            continue
        # 3 mm of extra air in the survey: a block that clears the walls only by a hair here gets refused at the
        # close-up (1 mm elsewhere, live 04:48) - call it blocked now and nudge it into the clear instead
        runner.finger_pad_margin_m += SURVEY_EXTRA_AIR_M
        try:
            ev = evaluate_part(runner, p, p["colour"], w3, yaw, others_than(p["pts"]))
        finally:
            runner.finger_pad_margin_m -= SURVEY_EXTRA_AIR_M
        if ev is None:
            p["why"] = "blocked"
            by = "neighbours" if evaluate_part(runner, p, p["colour"], w3, yaw, None) is not None else "walls"
            p["by"] = by
            print(f"   {tag}: not pickable - no grip clears the {by}")
            continue
        p["why"] = ""
        p["hint"] = "closed" if known_closed((x, y)) else side_hint(hsv, p)
        # box-able first: looks open > unknown > looks closed; isolated before touching (those need setting apart
        # before a verdict); known closed side up last
        rank = {"open": 0, "?": 1, "closed": 2}[p["hint"]] + (0.5 if p["split"] else 0.0) + (3 if known_closed((x, y)) else 0)
        det_tie = -float(p["det_conf"]) if p.get("det_conf") is not None else 0.0
        cands.append((rank, ev[2][0], det_tie, math.dist((x, y), (0.242, 0.589)), p))
        print(f"   {tag}: PICKABLE ({ev[0]} grip, claw {ev[2][5]:+d} deg off)"
              + {"open": ", looks OPEN side up", "closed": ", looks closed side up", "?": ""}[p["hint"]]
              + (f" [det {p['det_conf']:.2f}]" if p.get("det_conf") is not None else "")
              + (" [inspected: closed side up, later]" if known_closed((x, y)) else ""))
    global IN_BIN_COUNT, CAM1_LEFT
    IN_BIN_COUNT = sum(1 for p in parts if p.get("why") not in ("outside", "vetoed"))
    CAM1_LEFT = sum(1 for p in parts if p.get("by") == "cam1")
    cands.sort(key=lambda c: c[:4])
    ranked = [c[4] for c in cands]
    annotate_survey(ref_jpeg, parts, ranked[0] if ranked else None)
    return ranked, parts


def annotate_survey(jpeg: bytes, parts: list[dict], chosen) -> None:
    """survey_<time>.jpg: each part outlined - green pickable (thick: the chosen one), red walls, orange neighbours,
    magenta not one block's size; small yellow dots: what counts as other blocks (obstacles)."""
    try:
        import cv2
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        for p in parts:
            col = {"": (0, 220, 0), "merged": (255, 0, 255), "outside": (128, 128, 128)}.get(
                p.get("why", ""), (0, 0, 255) if p.get("by") == "walls" else (0, 165, 255))
            cnts = cv2.findContours(p["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(img, cnts, -1, col, 5 if p is chosen else 2)
        OUT.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT / f"survey_{time.strftime('%H%M%S')}.jpg"), img)
    except Exception as e:
        print(f"   (no survey picture: {e})")


def hover_over(cell, runner, stop, xy, colour: str, dz: float = 0.0) -> float:
    """cam2 straight over the block at the inspection height (source_above's orientation), gripper pre-opened.
    Returns the hover's actual offset from the usual height (dz, plus any rise to clear a wall or cam1's zone)."""
    from forgis import fk
    T = fk.fk(np.radians(json.loads((WT / "config" / "poses.json").read_text())["source_above"]["joints_deg"]))
    qs = quat_from_R(T[:3, :3])
    cam = T[:3, :3] @ runner.calib.tcp_T_camera[:3, 3]
    x, y = float(xy[0]), float(xy[1])
    fz = float(runner.floor.z_at(x, y))
    pre = runner.preopen_actual_mm(colour)
    hx, hy = x - float(cam[0]), y - float(cam[1])
    hz = fz + runner.inspect_height_m + dz
    # cam2 is 5.4 cm off the claw: over a block near a wall the claw sits nearer that wall, its tips below the rim at
    # the usual height (live 03:5x: refused). Rise until it clears (as #34's survey does); else skip this block.
    global CAM1_HOVER
    CAM1_HOVER = dz >= 0  # capture's lowered close-ups (dz < 0) still keep out
    try:
        while not runner.check_bin_wall_clearance(hx, hy, hz, opening_mm=pre, quat=qs, color=colour)[0]:
            hz += 0.01
            if hz > fz + runner.inspect_height_m + 0.10:
                raise RuntimeError("no hover height over this block clears the walls")
        if hz > fz + runner.inspect_height_m + 1e-6:
            print(f"   hover raised {(hz - fz - runner.inspect_height_m) * 1000:.0f} mm to clear the wall")
        open_gripper_mm(runner, pre, stop)
        if not CAM1_HOVER and cell is not None:
            # a lowered close-up: the wall check sees the move's ends only, so a straight move that crosses cam1's
            # zone goes up to rim-clearing height first, across, then straight down
            from forgis import tool as Tl
            cx, cy, cz = (float(v) for v in cell.state()["tcp_pose"][:3])
            if cam1_crosses(runner, (cx, cy), (hx, hy)):
                sb = runner.floor.source_bin
                safe = max(cz, hz, float(sb.wall_top_z_m) + Tl.RIM_TIPS_CLEARANCE_M + Tl.FINGERTIP_BELOW_TCP_M)
                if safe > cz + 1e-6:
                    move_l(runner, [cx, cy, safe], qs, stop, check_walls=True, opening_mm=pre,
                           monotonic_z_dir="up", label="hover lift (cam1 zone)")
                move_l(runner, [hx, hy, safe], qs, stop, check_walls=True, opening_mm=pre, label="hover across")
        move_l(runner, [hx, hy, hz], qs, stop, check_walls=True, opening_mm=pre, label="hover")
    finally:
        CAM1_HOVER = False
    time.sleep(0.5)
    runner._target_xyz = [x, y, fz]
    return hz - fz - runner.inspect_height_m


ALIGN_MAX_DEG = 30  # jaws this far off a flat block's short axis still turn it square onto that side (< 45)
BLOCK_LONG_MM = {"beige": 40.7}  # flat housings: RS PRO 60.0 x 46.5, Wieland WTN 4 40.7 x 40.9 (assets/cad)


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def aligning_grasp(runner, x: float, y: float, grasp_z: float, bases: list[float], long_mm: float, colour: str,
                   w3_now: float, yaw_now: float, grip_mm: float | None = None, other_mm: float | None = None,
                   obstacles=None):
    """Closing directions from the block's short axis out to +-ALIGN_MAX_DEG (each base: the short axis, both ways
    round; 4 for a square block). The pre-open is widened to the block's width along that direction (+ the usual
    margin) so the jaws clear its corners; closing then turns the block square onto its short side. Returns the
    smallest angle that the runner's own wall check (unchanged) accepts with that opening and that keeps wrist_3
    within 170 deg of home: (|angle| deg, wrist distance, theta, quat, pre-open mm, signed angle deg) or None."""
    short_mm = runner.grasp_width_mm_for_color(colour)
    margin_mm = runner.preopen_actual_mm(colour) - short_mm
    long_mm = max(float(long_mm), short_mm)
    if grip_mm is not None:  # closing across another side (e.g. the 60 mm length)
        short_mm, long_mm = float(grip_mm), float(other_mm)
    home_w3 = math.radians(json.loads((WT / "config" / "poses.json").read_text())["home"]["joints_deg"][5])
    best = None
    for a_deg in range(-ALIGN_MAX_DEG, ALIGN_MAX_DEG + 1, 2):
        a = math.radians(a_deg)
        open_mm = short_mm * math.cos(a) + long_mm * abs(math.sin(a)) + margin_mm
        for base in bases:
            th = base + a
            q = vertical_quat_tool_x(th)
            ok, _ = runner.check_bin_wall_clearance(x, y, grasp_z, opening_mm=open_mm, quat=q, color=colour)
            if ok and obstacles is not None:
                ok = fingers_clear(x, y, th, open_mm, obstacles)
            w3_dist = abs(w3_now - _wrap(th - yaw_now) - home_w3)
            if ok and w3_dist <= math.radians(170):
                cand = (abs(a_deg), w3_dist, th, q, open_mm, a_deg)
                if best is None or cand[:2] < best[:2]:
                    best = cand
    return best


def survey(runner, stop, colour: str):
    """runner.run_stage1, but a block whose exactly-aligned grasp the wall check refuses still counts when an
    aligning grasp (up to ALIGN_MAX_DEG off) passes it: #34's survey otherwise drops diagonal blocks mid-bin."""
    orig = runner.select_grasp_quat

    def sel(x, y, z, base_quat, **kw):
        force = kw.pop("_force", False)  # --grip long: judge by the long grip even if the short one passes
        res = orig(x, y, z, base_quat, **kw)
        short_yaw, col = kw.get("block_short_yaw_rad"), kw.get("color") or colour
        if (res[1] and not force) or short_yaw is None:
            return res
        R = rot(list(base_quat))
        lng, sht = BLOCK_LONG_MM.get(col, 60.0), runner.grasp_width_mm_for_color(col)
        w3, yaw = float(kw.get("current_wrist3_rad") or 0.0), math.atan2(R[1, 0], R[0, 0])
        best = None
        if GRIP in ("short", "auto"):
            best = aligning_grasp(runner, float(x), float(y), float(z), [short_yaw, short_yaw + math.pi], lng, col, w3, yaw)
        if best is None and GRIP in ("long", "auto"):
            best = aligning_grasp(runner, float(x), float(y), float(z),
                                  [short_yaw + math.pi / 2, short_yaw - math.pi / 2], lng, col, w3, yaw, grip_mm=lng,
                                  other_mm=sht)
        if best is None:
            return res
        return best[3], True, f"aligning grasp {best[5]:+d} deg off the short axis, pre-open {best[4]:.0f} mm"

    runner.select_grasp_quat = sel if GRIP != "long" else (lambda *a, **k: sel(*a, **{**k, "_force": True}))
    try:
        return runner.run_stage1(f"approach and inspect the {colour} terminal block", stop, needed_colors=(colour,))
    finally:
        del runner.select_grasp_quat  # back to the class's method


HELD_ROI = (0.30, 0.70, 0.30, 0.62)  # u0, u1, v0, v1 (fractions): between the tips, above the 2F-140's black finger
                                    # links (they and the gripper body fill the image below ~v 0.62 and to the sides)


def colour_blob(jpeg: bytes, colour: str, near_uv=None, roi_frac=None):
    """(area px, centroid u, v, bbox (x, y, w, h), grey image) of the <colour> blob inside HELD_ROI: nearest near_uv if
    given, else the largest (where the block sits between the tips at the bottom of a grasp)."""
    import cv2
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    m = _main_defect().colour_masks(img)[colour].astype(np.uint8)
    roi = np.zeros_like(m)
    r = roi_frac or HELD_ROI
    roi[int(r[2] * h):int(r[3] * h), int(r[0] * w):int(r[1] * w)] = 1
    m = cv2.morphologyEx(m * roi, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, _, stats, cents = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 300:
            continue
        u, v = float(cents[i][0]), float(cents[i][1])
        key = -math.hypot(u - near_uv[0], v - near_uv[1]) if near_uv is not None else area
        if best is None or key > best[0]:
            best = (key, area, u, v, tuple(int(t) for t in stats[i, :4]))
    if best is None:
        return None
    return best[1], best[2], best[3], best[4], cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _ncc(a, b) -> float:
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    return float((a * b).sum() / (math.sqrt(float((a * a).sum() * (b * b).sum())) + 1e-6))


GRIP_STOP_MARGIN_M = 0.008  # the fingers stopped this far (reading) short of fully closed: something is between them


def gripper_closed_reading(runner) -> float:
    return float(runner.gripper_calib.reading_m_for_actual_mm(0.0))


def gripper_has_block(runner, reading_m: float) -> bool:
    return float(reading_m) > gripper_closed_reading(runner) + GRIP_STOP_MARGIN_M


def held_now(cell, runner, colour: str, ref, tag: str) -> bool:
    """Held = the fully-closing gripper is still stopped short of closed (a slipped-out block lets it close: colour-free,
    black blocks too). The camera check runs alongside for the log."""
    gs = cell.gripper_state()
    r = float(gs.get("width") or 0.0)
    grip = gripper_has_block(runner, r)
    try:
        cam = held_by_camera(cell, colour, ref, tag)
    except Exception:
        cam = None
    print(f"   GRIPPER CHECK {tag}: ~{runner.gripper_calib.actual_mm_for_reading_m(r):.1f} mm between the tips -> "
          f"{'HELD' if grip else 'EMPTY (closed all the way)'}"
          + ("" if cam is None or cam == grip else f"  (camera disagrees: {'held' if cam else 'not held'})"))
    return grip


def held_by_camera(cell, colour: str, ref, tag: str) -> bool:
    """cam2 rides on the wrist: a HELD block looks the same as in the reference (taken closed, at the bottom of the
    grasp). Two cues, both needed: its <colour> blob keeps its area (0.6-1.6x; one left on the floor shrinks to
    ~0.25x from transit) and the grey patch where it was still matches (NCC >= 0.2; real frames: held +0.4..+0.6,
    left behind -0.4). The patch cue keeps black blocks honest next to the black fingers and dark backgrounds."""
    jpeg = cell.image("cam2")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"check_{tag}_{time.strftime('%H%M%S')}.jpg").write_bytes(jpeg)
    b = colour_blob(jpeg, colour, near_uv=ref[1:3])
    x, y, bw, bh = ref[3]
    pad = 6
    sl = (slice(max(0, y - pad), y + bh + pad), slice(max(0, x - pad), x + bw + pad))
    import cv2
    grey = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
    ncc = _ncc(ref[4][sl], grey[sl])
    if b is None:
        print(f"   CAMERA CHECK {tag}: no {colour} blob between the tips (patch NCC {ncc:+.2f}) -> NOT HELD")
        return False
    ratio, shift = b[0] / ref[0], math.hypot(b[1] - ref[1], b[2] - ref[2])
    # a block left behind SHRINKS (x0.25, NCC -0.35); a held one can GROW when it leaves the bin's shade for the lit
    # rim (live 02:13: x1.68, NCC +0.80, held). So: a strong patch match alone, or a fair one and no shrinking.
    ok = ncc >= 0.5 or (ratio >= 0.6 and ncc >= 0.2 and shift <= 120)
    print(f"   CAMERA CHECK {tag}: {colour} blob x{ratio:.2f} of the grasp's, moved {shift:.0f} px, patch NCC {ncc:+.2f} "
          f"-> {'HELD' if ok else 'NOT HELD'}")
    return ok


CHECK_XYZ = [0.24, 0.59, 0.30]  # over the middle of the grey bin: empty-jaws reference and the post-release check
STUCK_PX = 1500  # changed pixels next to the tips (vs the empty reference) that mean a block is hanging there


def check_pose():
    """CHECK_XYZ with staging_above's straight-down orientation (identical every time, so the gripper's own parts
    project to the same pixels in the reference and the check)."""
    from forgis import fk
    T = fk.fk(np.radians(json.loads((WT / "config" / "poses.json").read_text())["staging_above"]["joints_deg"]))
    return list(CHECK_XYZ), quat_from_R(T[:3, :3])


def tip_windows(jpeg: bytes) -> list[tuple[int, int, int, int]]:
    """Image windows just inside and above each pink fingertip (gripper open): where a block hooked on a tip hangs."""
    import cv2
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] >= 150) & (hsv[..., 1] > 110) & (hsv[..., 2] > 110)).astype(np.uint8)
    m[: int(0.4 * h)] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    tips = sorted([tuple(int(t) for t in st[i, :4]) for i in range(1, n) if st[i, 4] > 1500],
                  key=lambda b: -b[2] * b[3])[:2]
    tips.sort(key=lambda b: b[0])  # left, right: the -tool_x finger, the +tool_x finger (cam2's x axis is tool x)
    wins = []
    for x, y, bw, bh in tips:
        x0, x1 = (x + bw - 10, x + bw + 110) if x + bw / 2 < w / 2 else (x - 110, x + 10)
        wins.append((max(0, x0), max(0, y - 90), min(w, x1), min(h, y + int(0.6 * bh))))
    return wins


JAWS_BLUE_MIN_S = 90  # the jaws check's blue: saturation at least this (main's colour_masks: 55)


def _block_colour_mask(img):
    """Block-coloured pixels for the jaws check. Blue needs S >= JAWS_BLUE_MIN_S: the grey bin's shaded floor is a
    bluish grey (H ~113) whose saturation drifts with cam2's exposure (S 45 -> 66, V 97 -> 109 between a cycle's
    reference and its check), so it crossed main's S >= 55 and gave a false STUCK (staged run 3, 12-13: 2942 px
    in the left window, and a uniform floor 'turns with the gripper' too). Held blue blocks: 90-96 % of their
    pixels at S >= 90 (5 live photos, 12-13)."""
    import cv2
    m = _main_defect().colour_masks(img)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1] >= JAWS_BLUE_MIN_S
    mk = ((m["blue"] & sat) | (m["black"] & ~m["blue"]) | m["beige"]).astype(np.uint8)
    return cv2.morphologyEx(mk, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0


def jaws_stuck(cell, empty_ref: bytes, tag: str, runner=None, stop=None) -> int:
    """At check_pose, gripper fully open: block-coloured pixels that APPEARED next to a tip since the empty-jaws
    reference (a block taken off the floor below only makes them fewer: the plain pixel diff called that 'stuck',
    live 03:19). If some appeared, the wrist turns 20 deg and looks again: a block hooked on a finger turns with the
    camera (same pixels), a block on the floor doesn't. 0 = empty; -1 / +1 = stuck on the -tool_x (image left) /
    +tool_x finger; 2 = can't tell."""
    import cv2
    jpeg = cell.image("cam2")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"check_{tag}_{time.strftime('%H%M%S')}.jpg").write_bytes(jpeg)
    A = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    Rf = cv2.imdecode(np.frombuffer(empty_ref, np.uint8), cv2.IMREAD_COLOR)
    wins = tip_windows(empty_ref)
    if len(wins) < 2:
        print(f"   JAWS CHECK {tag}: tips not found -> can't tell")
        return 2
    new = _block_colour_mask(A) & ~_block_colour_mask(Rf)
    inc = [int(new[y0:y1, x0:x1].sum()) for x0, y0, x1, y1 in wins]
    if max(inc) < STUCK_PX:
        print(f"   JAWS CHECK {tag}: block-coloured px appeared next to the [left, right] tip {inc} -> EMPTY")
        LAST_EMPTY.update(jpeg=jpeg, t=time.time())  # the next cycle's empty-jaws reference (empty_reference)
        return 0
    side = -1 if inc[0] >= inc[1] else 1
    if runner is not None:  # rigidity: does it turn with the camera?
        pose, qv = check_pose()
        R = rot(qv)
        th = math.atan2(R[1, 0], R[0, 0])
        move_l(runner, pose, vertical_quat_tool_x(th + math.radians(20)), stop, check_walls=False, check_platform=False,
               label="jaws:turn")
        time.sleep(0.6)
        cj = cell.image("cam2")
        (OUT / f"check_{tag}_turn_{time.strftime('%H%M%S')}.jpg").write_bytes(cj)
        C = cv2.imdecode(np.frombuffer(cj, np.uint8), cv2.IMREAD_COLOR)
        move_l(runner, pose, qv, stop, check_walls=False, check_platform=False, label="jaws:back")
        x0, y0, x1, y1 = wins[0 if side == -1 else 1]
        a = new[y0:y1, x0:x1]
        c = _block_colour_mask(C)[y0:y1, x0:x1]
        overlap = float((a & c).sum()) / max(1, int(a.sum()))
        # Yubo's run 06:25: a false STUCK at overlap 0.65-0.70 - the flipped block had landed in view of the tip window
        # and the crowded bin fills the turned view with block colour too. So: overlap well above the window's block-
        # colour density after the turn (chance), and the appeared pixels must LOOK the same (a hooked block is the
        # same pixels; the floor seen after a turn isn't)
        dens = float(c.mean())
        ga = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
        gc = cv2.cvtColor(C, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
        ncc = _ncc(ga[a], gc[a]) if int(a.sum()) > 50 else 0.0
        rigid = overlap >= max(0.5, dens + 0.25) and ncc >= 0.6
        if not rigid:
            print(f"   JAWS CHECK {tag}: {inc} px appeared, but they didn't turn with the gripper (overlap {overlap:.2f}, "
                  f"chance {dens:.2f}, same look NCC {ncc:+.2f}): a block on the floor -> EMPTY")
            return 0
        print(f"   JAWS CHECK {tag}: {inc} px appeared and turned with the gripper (overlap {overlap:.2f}, chance "
              f"{dens:.2f}, NCC {ncc:+.2f})")
    print(f"   JAWS CHECK {tag}: -> BLOCK STUCK ON THE {'LEFT (-tool_x)' if side == -1 else 'RIGHT (+tool_x)'} FINGER")
    return side


LANDING_IN_M = 0.068    # a rim-flipped block lands ~68 mm inside the rim edge (measured, near wall)
LANDING_R_M = 0.05      # keep other blocks this far from that spot
ALONG = {"near": (0.24, 0.20, 0.28), "east": (0.59, 0.55, 0.63, 0.51, 0.67), "west": (0.59, 0.55, 0.63, 0.51, 0.67)}
BIN_POINTS = np.zeros((0, 2))  # block pixels on the bin floor (base xy), from this cycle's empty-jaws photo


def gripper_free_mask(h: int, w: int) -> np.ndarray:
    """At check_pose the gripper fills the bottom of cam2's frame and both sides below the tips; keep the rest
    (including the bin's near-wall strip between the tips)."""
    keep = np.ones((h, w), np.uint8)
    keep[int(0.73 * h):] = 0
    keep[int(0.54 * h):, : int(0.37 * w)] = 0
    keep[int(0.54 * h):, int(0.63 * w):] = 0
    return keep


def _deproject(runner, us, vs, w, h, tcp_pose) -> np.ndarray:
    pts = []
    for u, v in zip(us, vs):
        p = runner.calib.pixel_to_plane_base(float(u), float(v), w, h, tcp_pose, floor=runner.floor, z_offset_m=runner.h_c_m)
        if p is not None:
            pts.append((float(p[0]), float(p[1])))
    return np.array(pts) if pts else np.zeros((0, 2))


def colour_blobs_on_floor(jpeg: bytes, runner, tcp_pose, colour: str) -> list[dict]:
    """Every <colour> blob in the bin-wide photo (touching walls or other blocks too), on the bin floor: centroid and
    its floor points (every 3rd px). The survey's detector drops clusters and misses blocks near walls."""
    import cv2
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    mm = _main_defect().colour_masks(img)
    m = (mm[colour] & ~mm["blue"]) if colour == "black" else mm[colour]
    m = m.astype(np.uint8) * gripper_free_mask(h, w)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    sb = runner.floor.source_bin
    out = []
    for i in range(1, n):
        if not 400 <= st[i, cv2.CC_STAT_AREA] <= 15000:  # a block is ~1.5-3k px from here; ~4 touching ~12k
            continue
        vs, us = np.nonzero(lab == i)
        pts = _deproject(runner, us[::3], vs[::3], w, h, tcp_pose)
        if len(pts) == 0:
            continue
        pts = pts[(pts[:, 0] > sb.x_min - 0.01) & (pts[:, 0] < sb.x_max + 0.01) & (pts[:, 1] > sb.y_min - 0.01)
                  & (pts[:, 1] < sb.y_max + 0.01)]
        if len(pts) < 20:
            continue
        out.append({"c": pts.mean(axis=0), "pts": pts, "px": int(st[i, cv2.CC_STAT_AREA])})
    return out


def block_floor_points(jpeg: bytes, runner, tcp_pose) -> np.ndarray:
    """Every block-coloured pixel (blue | black | beige; every 4th px; the gripper's bottom of the frame left out)
    deprojected onto the bin floor: an occupancy map that doesn't depend on detect_blocks (which missed 3 of 8 blocks
    in the bin from this pose, live 02:12)."""
    import cv2
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    m = _main_defect().colour_masks(img)
    keep = gripper_free_mask(h, w)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    blk = np.zeros((h, w), np.uint8)
    sb_sam = sam_blocks(jpeg, runner, tcp_pose, 200, 15000, use_detector=False)
    for c in (sb_sam or []):  # FastSAM: every block-coloured object of a block's size or a cluster's
        blk[c["mask"] > 0] = 1
    if sb_sam is not None:  # ... and every block-SIZED outline whatever its colour: under bright light beige blocks fail
        fsm = fastsam_masks(jpeg)
        for mk in (fsm if fsm is not None else []):  # the colour test (live 05:31: a
            mk = (mk > 0) & (keep > 0)               # fingertip landed on one)
            a = int(mk.sum())
            if not 400 <= a <= 12000:
                continue
            inf = _part_info(runner, mk.astype(np.uint8), w, h, tcp_pose)
            if inf is not None and 35.0 <= inf[1] <= 90.0 and 25.0 <= inf[2] <= 65.0:
                blk[mk] = 1
    for col in (() if sb_sam is not None else ("blue", "black", "beige")):
        mc = ((m[col] & ~m["blue"]) if col == "black" else m[col]).astype(np.uint8) * keep
        mc = cv2.morphologyEx(mc, cv2.MORPH_OPEN, k5)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mc)
        for i in range(1, n):
            # block-sized only: the bin's shaded walls pass the black mask as huge regions (seen 02:39), and the
            # far wall's shade leaves blue speckle; a block is ~1.5-3k px from check_pose, touching ones <~15k
            if 250 <= st[i, cv2.CC_STAT_AREA] <= 15000:
                comp = (lab == i).astype(np.uint8)
                inf = _part_info(runner, comp, w, h, tcp_pose)
                # block-shaped: >= ~2 cm across. A block's own shadow passes the black mask as a thin strip right
                # where its fingers go (false 'neighbour'), and wall shading as slivers.
                if inf is not None and inf[2] >= 18.0 and inf[1] >= 25.0:
                    blk[comp > 0] = 1
    if DETECTOR["path"] and float(tcp_pose[2]) > 0.25:
        # M1: the detector ONLY ADDS obstacles on top of FastSAM / colour-threshold masks (never drops missed blocks)
        sb_det = sam_blocks(jpeg, runner, tcp_pose, 200, 15000, use_detector=True)
        for c in (sb_det or []):
            if c.get("from_det"):
                blk[c["mask"] > 0] = 1
    vs, us = np.nonzero(blk[::4, ::4])
    pts = []
    for u, v in zip(us * 4, vs * 4):
        p = runner.calib.pixel_to_plane_base(float(u), float(v), w, h, tcp_pose, floor=runner.floor, z_offset_m=runner.h_c_m)
        if p is not None:
            pts.append((float(p[0]), float(p[1])))
    pts = np.array(pts) if pts else np.zeros((0, 2))
    sb = runner.floor.source_bin
    keep = (pts[:, 0] > sb.x_min) & (pts[:, 0] < sb.x_max) & (pts[:, 1] > sb.y_min) & (pts[:, 1] < sb.y_max)
    return pts[keep]


def free_rim_along(wall: str, picked_xy, quiet_fallback: bool = False):
    """The first spot along the wall (middle first) whose landing area holds no other block: (along, True); else
    (the emptiest, False)."""
    others = BIN_POINTS
    if len(others) and picked_xy is not None:
        others = others[np.hypot(*(others - np.asarray(picked_xy[:2], float)).T) > 0.04]  # the block being moved
    best = None
    for along in ALONG[wall]:
        spot, _, inward = rim_spot(0.0, wall, along)
        land = spot + inward * LANDING_IN_M
        if cam1_zone(None, *spot) or cam1_zone(None, *land):  # the release goes there without the wall check
            print(f"   {wall} wall at {along:.2f}: in cam1's keep-out, skipped")
            continue
        cnt = int((np.hypot(*(others - land).T) < LANDING_R_M).sum()) if len(others) else 0
        print(f"   landing area on the {wall} wall at {along:.2f} ({land[0]:.3f}, {land[1]:.3f}): "
              f"{cnt} block px {'-> FREE' if cnt < 15 else '(occupied)'}")
        if cnt < 15:
            return along, True
        if best is None or cnt < best[0]:
            best = (cnt, along)
    if best is None:
        return ALONG[wall][0], False
    if not quiet_fallback:
        print(f"   !! no free landing area on the {wall} wall: the emptiest is at {best[1]:.2f}")
    return best[1], False


def landing_free(picked_xy) -> bool:
    """A rim flip has somewhere to land: a free landing area on the asked wall or the opposite one."""
    import io as _io, contextlib as _cl
    with _cl.redirect_stdout(_io.StringIO()):
        return choose_rim(RIM_WALL, picked_xy) is not None


def choose_rim(wall: str, picked_xy):
    """The asked wall if it has a free landing area, else the opposite side wall (east <-> west; near -> east, whose
    landing is also in the pick zone), else None: never onto another block (Yubo's run 06:24 dropped one on the
    emptiest occupied spot). Not the near wall while cam1's keep-out is on: its rim and landing are in it."""
    if wall == "near" and CAM1_WALL_M > 0:
        print("   the near wall's rim is in cam1's keep-out: the east wall")
        wall = "east"
    along, ok = free_rim_along(wall, picked_xy)
    if ok:
        return wall, along
    other = {"east": "west", "west": "east", "near": "east"}[wall]
    print(f"   trying the {other} wall instead")
    along2, ok2 = free_rim_along(other, picked_xy)
    if ok2:
        return other, along2
    print("   no free landing area on either wall (Stanley: never drop a block on another one)")
    return None


NUDGE_DEST = [(x, y) for x in (0.215, 0.24, 0.265) for y in (0.565, 0.59, 0.615)]  # the flat-pick zone's middle
CONTACT_N = 3.0       # force change that means the closed tips touched something
PRESS_M = 0.0015      # pressed this much further after contact
MAX_PRESS_N = 20.0


def nudge_destination(runner, b: dict, others, w3: float, yaw: float):
    """The nearest spot (1.5 cm grid over the bin floor, nearest first) where this block, dragged there as it lies,
    would be PICKABLE: no other block within 3.5 cm of it and a grip whose fingers clear the walls and the neighbours
    (Stanley: not toward the middle, just somewhere clear it can be picked)."""
    sb = runner.floor.source_bin
    grid = [(float(x), float(y)) for x in np.arange(sb.x_min + 0.03, sb.x_max - 0.029, 0.015)
            for y in np.arange(sb.y_min + 0.03, sb.y_max - 0.029, 0.015) if not cam1_zone(runner, float(x), float(y))]
    grid.sort(key=lambda d: math.dist(d, b["c"]))
    fallback = None
    colour = b.get("colour", "blue")

    def pick_ok(pt):
        ev = evaluate_part(runner, dict(b, c=np.asarray(pt)), colour, w3, yaw, others)
        return ev is not None and (ev[0] == "long" or colour == "beige"), ev
    for d in grid:
        # Stanley (12-13): the drags were ~2 cm and the block often still wasn't pickable -> nudged again. At least
        # NUDGE_MIN_DRAG_M, and only to a spot that's still pickable NUDGE_UNDERSHOOT_M short of it (a dragged block
        # lands a little short)
        dist = math.dist(d, b["c"])
        if dist < NUDGE_MIN_DRAG_M:
            continue
        if dist > NUDGE_MAX_DRAG_M:  # full-pile run 15:23: a 14 cm drag across the bin ploughs through other blocks
            break                    # (the grid is nearest-first: nothing nearer qualified -> the fallback)
        if len(others) and int((np.hypot(*(others - np.asarray(d)).T) < 0.035).sum()) >= 5:
            continue
        ok, ev = pick_ok(d)
        if ok:
            short = np.asarray(d) + (np.asarray(b["c"], float) - np.asarray(d)) * (NUDGE_UNDERSHOOT_M / dist)
            if not cam1_zone(runner, float(short[0]), float(short[1])) and pick_ok(short)[0]:
                return d
        if ev is not None and fallback is None:
            fallback = d
    return fallback  # only the short grip (or no undershoot margin) fits anywhere near: better than nothing


NUDGE_MIN_DRAG_M = 0.035   # nudge_destination: drag at least this far (was 2 cm)
NUDGE_UNDERSHOOT_M = 0.012  # ... to a spot still pickable this much short of it
NUDGE_MAX_DRAG_M = 0.08     # ... and at most this far


NUDGE_FAILS: list = []  # where a nudge felt nothing (missed the block): not planned again this run
LAST_RESORT: list = []  # whole run: where a last-resort nudge started and was aimed (once per spot, find_pickable)


def plan_nudge(runner, blobs: list[dict], prefer=None, w3: float = 0.0, yaw: float = 0.0, ignore_fails: bool = False):
    """For each blob: a free destination in the middle, the press point on the blob (from its centroid toward the
    destination until the CLOSED claw clears the walls, narrow side leading), the drag vector. The shortest drag wins.
    Returns (blob, press_xy, theta, end_xy, dest) or None. ignore_fails: plan for blobs in NUDGE_FAILS too (the
    last-resort nudge, find_pickable)."""
    best = None
    for b in blobs:
        if not ignore_fails and any(math.dist(b["c"], f) < 0.015 for f in NUDGE_FAILS):
            continue
        own = b["pts"]
        others = BIN_POINTS
        if len(others):
            dmin = np.min(np.hypot(others[:, None, 0] - own[None, ::5, 0], others[:, None, 1] - own[None, ::5, 1]), axis=1)
            others = others[dmin > 0.006]
        def occ(pt):
            return int((np.hypot(*(others - np.asarray(pt)).T) < LANDING_R_M).sum()) if len(others) else 0
        dest = nudge_destination(runner, b, others, w3, yaw)
        if dest is None:
            continue
        vec = np.asarray(dest) - b["c"]
        dist = float(np.linalg.norm(vec))
        if dist < 0.015:
            continue
        d = vec / dist
        th0 = math.atan2(d[1], d[0]) + math.pi / 2  # closing axis across the drag: the claw's narrow side leads
        # Yubo's run 05:58: 5 blocks against the walls, none nudgeable - the drags ran diagonally off the wall, so the
        # closed claw's WIDE side (needs 50 mm to the wall's foot; the narrow side 24-26 mm) faced it. Pressing works
        # at any claw angle: try them, the narrow-side-leading one first.
        yaws = [th0 + math.radians(t) for t in (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90)]
        import cv2
        hull = cv2.convexHull(np.asarray(own, np.float32).reshape(-1, 1, 2))
        depth = lambda t: cv2.pointPolygonTest(hull, (float(t[0]), float(t[1])), True)
        # on the block, at least 7 mm inside its outline (two presses 3-6 mm from the edge felt nothing: missed it),
        # nearest its centre first; the closed claw must clear the walls there and at the end of the drag
        press = th = None
        for min_depth in (0.007, 0.004):
            for pt in sorted(own[::4], key=lambda t: math.dist(t, b["c"])):
                if depth(pt) < min_depth:
                    continue
                end = np.asarray(pt, float) + vec
                # every height the press goes through (tips 16 mm down to the 2 mm floor stop) - checked at 5 mm only,
                # a press point at the limit was refused by the move itself and stopped the run (Yubo 07:24)
                zs = [float(runner.floor.z_at(float(pt[0]), float(pt[1]))) + tip + 0.032 for tip in (0.016, 0.008, 0.002)]
                zs_end = [float(runner.floor.z_at(float(end[0]), float(end[1]))) + tip + 0.032 for tip in (0.008, 0.002)]
                if cam1_crosses(runner, pt, end):
                    continue
                for t in yaws:
                    q = vertical_quat_tool_x(t)
                    if (all(runner.check_bin_wall_clearance(float(pt[0]), float(pt[1]), z, opening_mm=0.0, quat=q)[0]
                            for z in zs)
                            and all(runner.check_bin_wall_clearance(float(end[0]), float(end[1]), z, opening_mm=0.0,
                                                                    quat=q)[0] for z in zs_end)):
                        press, th = np.asarray(pt, float), t
                        break
                if press is not None:
                    break
            if press is not None:
                break
        if press is None:
            continue
        end = press + vec
        key = math.dist(b["c"], prefer) if prefer is not None else dist  # keep at the block nudged last
        if best is None or key < best[0]:
            best = (key, b, press, th, end, dest)
    return None if best is None else best[1:]


def _force(cell) -> np.ndarray:
    w = np.mean([np.asarray(cell.state()["wrench"][:3], float) for _ in range(3)], axis=0)
    return w


def nudge(cell, runner, stop, plan) -> bool:
    """Press-and-drag one <colour> block toward the free middle of the bin with the CLOSED gripper (it fits within
    ~3 cm of a wall; the open one needs ~10 cm). Contact is felt through the wrench, so a block lying on another one
    (5 mm higher) is pressed the same 1.5 mm. False if there was nothing to nudge or nothing was felt."""
    b, press, th, end, dest = plan
    q = vertical_quat_tool_x(rim_yaw_like(cell, th))
    fz = float(runner.floor.z_at(float(press[0]), float(press[1])))
    tcp_for_tips = lambda tips_above_floor: fz + tips_above_floor + 0.032 - runner.gripper_calib.delta_m(0.0)
    print(f"   nudge: press the block at ({press[0]:.3f}, {press[1]:.3f}), drag {np.linalg.norm(end - press) * 100:.1f} cm to "
          f"({end[0]:.3f}, {end[1]:.3f}) (block centre -> ({dest[0]:.3f}, {dest[1]:.3f}))")
    cell.gripper_close()
    transit = runner._effective_transit_z_m()
    move_l(runner, [float(press[0]), float(press[1]), transit], q, stop, check_walls=True, opening_mm=0.0, label="nudge:above")
    move_l(runner, [float(press[0]), float(press[1]), tcp_for_tips(0.016)], q, stop, check_walls=True, opening_mm=0.0,
           monotonic_z_dir="down", label="nudge:down",
           no_inbin=True)  # ends 16 mm over the floor right above a block (a stacked pair is 10-12 mm): never at
           # --fast-inbin's speed (safety review 12-13); the --fast split above the rims still applies
    f0 = _force(cell)
    tips = 0.016
    touched = False
    while tips > 0.0026:
        tips = round(tips - 0.001, 4)
        move_l(runner, [float(press[0]), float(press[1]), tcp_for_tips(tips)], q, stop, speed=0.005, check_walls=True,
               opening_mm=0.0, monotonic_z_dir="down", min_fingertip_floor_m=0.002, label="nudge:feel")
        df = float(np.linalg.norm(_force(cell) - f0))
        if df > CONTACT_N:
            touched = True
            print(f"   nudge: touched at tips {tips * 1000:.0f} mm over the floor (force +{df:.1f} N)")
            break
    if not touched:
        print("   nudge: felt nothing down to a single block's top: not dragging")
        move_l(runner, [float(press[0]), float(press[1]), transit], q, stop, check_walls=True, opening_mm=0.0,
               monotonic_z_dir="up", label="nudge:up")
        return False
    tips = max(0.002, tips - PRESS_M)
    move_l(runner, [float(press[0]), float(press[1]), tcp_for_tips(tips)], q, stop, speed=0.005, check_walls=True,
           opening_mm=0.0, monotonic_z_dir="down", min_fingertip_floor_m=0.002, label="nudge:press")
    df = float(np.linalg.norm(_force(cell) - f0))
    if df > MAX_PRESS_N:
        tips += 0.001
        move_l(runner, [float(press[0]), float(press[1]), tcp_for_tips(tips)], q, stop, check_walls=True, opening_mm=0.0,
               label="nudge:ease")
    move_l(runner, [float(end[0]), float(end[1]), tcp_for_tips(tips)], q, stop, speed=0.02, check_walls=True,
           opening_mm=0.0, min_fingertip_floor_m=0.002, label="nudge:drag")
    move_l(runner, [float(end[0]), float(end[1]), transit], q, stop, check_walls=True, opening_mm=0.0,
           monotonic_z_dir="up", label="nudge:up")
    for pt in (b["c"], press, end, dest):
        clear_det_vetoes(pt, radius_m=0.050)
    return True


def rim_yaw_like(cell, theta: float) -> float:
    """theta or theta + 180 deg, whichever leaves wrist_3 nearest home's."""
    st = cell.state()
    R = rot(st["tcp_pose"][3:7])
    yaw_now = math.atan2(R[1, 0], R[0, 0])
    w3 = float(st["position"][5])
    home_w3 = math.radians(json.loads((WT / "config" / "poses.json").read_text())["home"]["joints_deg"][5])
    return min((theta, theta + math.pi), key=lambda t: abs(w3 - math.atan2(math.sin(t - yaw_now), math.cos(t - yaw_now)) - home_w3))


LAST_EMPTY: dict = {}  # --fast: the release check's photo (check pose, jaws fully open and found EMPTY), for reuse


def empty_reference(cell, runner, stop) -> bytes:
    pose, qv = check_pose()
    jpeg = None
    if FAST["on"] and LAST_EMPTY.get("jpeg") is not None and time.time() - LAST_EMPTY.get("t", 0.0) < 30.0:
        # time-sink analysis (12-13): the next cycle went straight back to the same pose for the same photo (~4-5 s)
        try:
            tcp = cell.state()["tcp_pose"][:3]
        except Exception:  # noqa: BLE001
            tcp = None
        if tcp is not None and math.dist([float(v) for v in tcp], pose) < 0.003:
            jpeg = LAST_EMPTY["jpeg"]
            print("   empty-jaws reference: reusing the release check's photo (same pose, jaws open and empty)")
    LAST_EMPTY.clear()
    if jpeg is None:
        move_l(runner, pose, qv, stop, check_walls=False, check_platform=False, label="empty-ref")
        cell.gripper_open()
        time.sleep(0.8)
        jpeg = cell.image("cam2")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"empty_ref_{time.strftime('%H%M%S')}.jpg").write_bytes(jpeg)
    global BIN_POINTS
    BIN_POINTS = block_floor_points(jpeg, runner, [*pose, *qv])
    print(f"   empty-jaws reference taken over the bin (tip windows found: {len(tip_windows(jpeg))}; "
          f"{len(BIN_POINTS)} block px on the bin floor)")
    return jpeg


NEAR_WALL_THETA = math.atan(WALL_LINES["y_min"][1])  # the near wall's direction (floor.json wall_lines y_min)
NEAR_WALL_IN = np.array([-math.sin(NEAR_WALL_THETA), math.cos(NEAR_WALL_THETA)])  # its normal into the bin (~ +y)


def knock_off(cell, runner, stop, side: int, tips_above_rim: float) -> None:
    """Strip a block stuck on one finger against the NEAR wall (beyond it: open table toward the robot; the east wall
    has the blue reject box behind it, higher than the tips). The claw turns so the stuck finger points into the bin
    and the other one at the wall; both tips come down to tips_above_rim over the rim, the block (hanging on the stuck
    tip's inner side, below it) 4 cm inside the wall; then 7 cm toward the wall at 2 cm/s: the other finger passes
    over the rim, the block meets the inside of the wall and is pushed off the tip, which ends 5 mm past the wall's
    inner face, still over the rim."""
    n = NEAR_WALL_IN
    tool_x = side * n                          # stuck finger (side * tool_x) -> +n, into the bin
    q = vertical_quat_tool_x(math.atan2(tool_x[1], tool_x[0]))
    x_mid = 0.24
    wall = np.array([x_mid, wall_at("y_min", x_mid, BIN_DEPTH_M)])   # the wall's inner face, rim height
    start = wall - n * 0.01                    # block ~ TCP + 5 cm along n -> 4 cm inside the wall
    end = start - n * 0.07
    rim = float(runner.floor.source_bin.wall_top_z_m)
    z = rim + tips_above_rim + 0.032 - runner.gripper_calib.delta_m(140.0)  # open tips rise ~12 mm
    print(f"   knock: stuck finger into the bin, other finger at the near wall; tips {tips_above_rim * 1000:.0f} mm over "
          f"the rim (TCP z {z:.4f}); push {np.round(start, 3)} -> {np.round(end, 3)}")
    for label, xy, zz, mono, spd in (("knock:above", start, 0.30, None, None), ("knock:down", start, z, "down", None),
                                     ("knock:push", end, z, None, 0.02), ("knock:up", end, 0.30, "up", None)):
        move_l(runner, [float(xy[0]), float(xy[1]), zz], q, stop, speed=spd, check_walls=False, check_platform=False,
               monotonic_z_dir=mono, label=label)


def release_check(cell, runner, stop, empty_ref: bytes) -> bool:
    """After a release: back to check_pose, fully open, compare with the empty reference. A block stuck on a finger is
    knocked off against the near wall's rim (tips 12 mm over it, then 6 mm), re-checking after each; not while cam1's
    keep-out is on (that rim is in it): then any stuck block returns False at once. True if the jaws end up empty."""
    pose, qv = check_pose()
    move_l(runner, pose, qv, stop, check_walls=False, check_platform=False, label="release-check")
    cell.gripper_open()
    time.sleep(0.8)
    side = jaws_stuck(cell, empty_ref, "after_release", runner, stop)
    if side in (-1, 1) and CAM1_WALL_M > 0:
        print("   knock-off is in cam1's keep-out (the forearm reaches cam1's stack at the near wall): not knocking")
        return False
    for k, above in enumerate((0.012, 0.006)):
        if side == 0:
            return True
        if side == 2:
            print("   can't see the tips to tell which finger: not knocking")
            return False
        knock_off(cell, runner, stop, side, above)
        move_l(runner, pose, qv, stop, check_walls=False, check_platform=False, label="release-check")
        time.sleep(0.8)
        side = jaws_stuck(cell, empty_ref, f"after_knock{k + 1}", runner, stop)
    return side == 0


STUCK_MSG = ("jaws not clear after the release (STILL STUCK after the knocks, or the tips can't be seen): the arm "
             "stays over the bin; take the block off by hand, then rerun")


class StuckBlock(RunAborted):
    """A block stays on a finger after the release (after the knocks, or at once while cam1's keep-out is on: no
    knock-off there): the run stops (someone takes it off by hand). A RunAborted, so no pick-retry handler catches it."""


GRASP_LOWER_M = 0.0  # --grasp-lower: tips this much under #34's mid-block height (2.5 mm over the floor)
LAST_SIDE = ""
LAST_GRIP_MM = 46.5
RELEASE_EXTRA_MM = 25.0  # releases open to the gripped width + this, not fully (Stanley: narrower near walls and boxes)


def open_gripper_mm(runner, actual_mm: float, stop=None) -> None:
    """Open to actual_mm between the pink tips. config/gripper.json is calibrated only up to 67 mm (command 0.090) and
    #34 clamps every command there: the 74-85 mm pre-opens of the long / angled grips came out ~67 mm. Above the table:
    the last two points' slope (1.0), up to fully open (reading 0.1384, 140 mm, forgis.tool)."""
    g = runner.gripper_calib
    tbl = sorted(getattr(g, "width_table", []) or [])
    if len(tbl) < 2 or actual_mm <= tbl[-1][0]:
        runner._command_gripper_mm(actual_mm, stop_event=stop)
        return
    (x0, y0), (x1, y1) = tbl[-2], tbl[-1]
    cmd = min(0.1384, y1 + (actual_mm - x1) * (y1 - y0) / max(1e-9, x1 - x0))
    runner._check_not_stopped(stop)
    if runner.dry_run_motions:
        runner._planned_motions.append(f"dry-run: gripper_move({cmd:.4f} m <- {actual_mm:.1f} mm actual, extrapolated)")
        return
    runner.cell.gripper_move(cmd, runner.gripper_force_n)


def open_to_release(runner, stop) -> None:
    open_gripper_mm(runner, LAST_GRIP_MM + RELEASE_EXTRA_MM, stop)
GRIP = "long"  # --grip: close across the block's short side (46.5 mm), its long side (60 mm), or whichever fits
SQUEEZE_MM = 20.0  # --squeeze: close target this far INSIDE the block's width (our soft tips give way: 7 mm held nothing)
GRIP_FORCE_N = 50.0  # --grip-force (long grip)
SQUEEZE_SHORT_MM = 28.0  # (unused since closing fully at a force limit)
GRIP_FORCE_SHORT_N = 60.0  # --grip-force-short: the short grip (fingers on the notched long sides) slipped at 40 N
RECLOSE_STEP_M = 0.001  # on a miss at the bottom: open, step down this much, close again


LOW_APPROACH = {"on": True}  # --no-low-approach turns it off


def low_approach_target(runner, cur, x: float, y: float, grasp_z: float, above_z: float, preopen: float, colour: str):
    """Stanley (12-13): 'it's quite slow redoing a lot of moves'. After the hover close-up the TCP is low (z ~0.12, tips
    ~9 cm over the floor, under the rim) a few cm from the block; G1 went back UP to above_z (the transit height, 0.26)
    only to turn the claw, then G2 came down 25 cm under guard: ~7 s a cycle. Turn lower instead:
    - at hover height, when the open gripper clears the walls in EVERY direction (check_bin_wall_clearance without a
      quat: the largest reach all round) at both the current and the target xy - the turn and the short straight move
      between can't reach a (straight) wall; blocks are 5-12 mm tall, the tips 9 cm over the floor;
    - else at rim height: rise STRAIGHT UP first (no turn) until the tips are RIM_TURN_CLEAR_M over the rim, then turn
      there (nothing below the rim to reach; checked the same way).
    Returns (rise_z or None, [x, y, turn z]) or None: the usual high route."""
    if not LOW_APPROACH["on"]:
        return None
    hz = float(cur[2])
    if not (grasp_z + 0.03 < hz < above_z - 0.03):
        return None
    if math.dist((float(cur[0]), float(cur[1])), (x, y)) > 0.08:  # not hovering over this block: the high route
        return None
    from forgis import tool as _T

    def clear(z):
        for px, py in ((float(cur[0]), float(cur[1])), (x, y)):
            ok, why = runner.check_bin_wall_clearance(px, py, z, opening_mm=preopen, quat=None, color=colour)
            if not ok:
                return False, why
        # cam1's keep-out (#58): the wall checks above see the two ends only; with the tips under the rim the straight
        # move between them must not pass through the zone either (Devin's review, 12-13)
        if (z - _T.FINGERTIP_BELOW_TCP_M < float(runner.floor.source_bin.wall_top_z_m) + _T.RIM_TIPS_CLEARANCE_M
                and cam1_crosses(runner, (float(cur[0]), float(cur[1])), (x, y))):
            return False, "the move would pass through cam1's keep-out"
        return True, ""
    ok, why = clear(hz)
    if ok:
        return None, [x, y, hz]
    # the lowest height (5 mm steps from just over the rim) where the wall check passes all round: it has its own
    # margin for the open tips (live model: near the walls ~0.15-0.20)
    rz = max(hz + 0.005, float(runner.floor.source_bin.wall_top_z_m) + _T.FINGERTIP_BELOW_TCP_M + RIM_TURN_CLEAR_M)
    why2 = ""
    while rz < above_z - 0.03:
        ok2, why2 = clear(rz)
        if ok2:
            return rz, [x, y, rz]
        rz += 0.005
    print(f"   claw turns up high: no lower height clears the walls all round ({str(why2)[:80]})")
    return None


FAST_INBIN_MAX = 0.08  # --fast-inbin cap (m/s): below every --fast speed used (0.10-0.15), so the after-run check
                       # (fast legs = speed == FAST['lin']) never confuses the two
RIM_TURN_CLEAR_M = 0.015  # low approach: tips this far over the grey bin's rim for a turn near the walls


def grasp_and_lift(cell, runner, stop, colour: str, part: dict | None = None,
                   expect: dict | None = None) -> tuple[list[float], float, tuple]:
    """After run_stage1's hover: yaw from the block itself, pre-open, approach, guarded descent, partial close-stop,
    CHECK held, lift, CHECK still held. Returns (grasp quat, TCP height above the block's underside while held).
    Raises on any failed check, with the arm left above the bin."""
    hit = runner._target_xyz
    if hit is None:
        raise RuntimeError("no target from stage 1")
    part = part or block_at_hover(cell, runner, colour, hit, expect=expect)
    x, y = float(part["c"][0]), float(part["c"][1])
    st = cell.state()
    q_now = np.asarray(st["position"], float)
    R_now = rot(st["tcp_pose"][3:7])
    yaw_now = math.atan2(R_now[1, 0], R_now[0, 0])
    others = others_than(part["pts"])
    if part.get("survey_pts") is not None and len(part["survey_pts"]) and len(others):
        # the block's own footprint in the bin-wide photo isn't quite where the close-up puts it: without this its own
        # pixels count as a neighbour right at its fingers (live 04:48: 'pickable' in the survey, refused up close)
        sp = np.asarray(part["survey_pts"])[::3]
        op = np.asarray(part["pts"])[::3]
        d = np.min(np.hypot(others[:, None, 0] - sp[None, :, 0], others[:, None, 1] - sp[None, :, 1]), axis=1)
        near_own = np.min(np.hypot(others[:, None, 0] - op[None, :, 0], others[:, None, 1] - op[None, :, 1]), axis=1)
        # only where the close-up also sees this block: a neighbour merged into the survey outline stays an obstacle
        others = others[(d > 0.008) | (near_own > 0.015)]
    ev = evaluate_part(runner, part, colour, float(q_now[5]), yaw_now, others, verbose=True)
    best, grasp_w, side = (ev[2], ev[1], ev[0]) if ev else (None, runner.grasp_width_mm_for_color(colour), "")
    preopen = runner.preopen_actual_mm(colour)
    grasp_z = runner.safe_grasp_z_m(x, y, width_mm=grasp_w) - GRASP_LOWER_M
    transit = runner._effective_transit_z_m()
    above = [x, y, max(grasp_z + runner.approach_height_m, transit)]
    if best is None:
        raise RuntimeError(f"no claw angle within {ALIGN_MAX_DEG} deg clears the walls and the neighbours: skip this block")
    _, _, th, q, preopen, a_deg = best
    global LAST_SIDE, LAST_GRIP_MM
    LAST_SIDE, LAST_GRIP_MM = side, float(grasp_w)
    print(f"   grasp: {side} grip, claw {a_deg:+d} deg off (at {math.degrees(th) % 360:.0f} deg), pre-open "
          f"{preopen:.0f} mm{' - the jaws turn it square as they close' if a_deg else ''}")
    open_gripper_mm(runner, preopen, stop)
    cur = cell.state()["tcp_pose"]
    plan_low = low_approach_target(runner, cur[:3], x, y, grasp_z, float(above[2]), preopen, colour)
    low = None
    if plan_low is not None:
        rise_z, low = plan_low
        try:
            if rise_z is not None:  # near a wall: straight up first, no turn, until the tips clear the rim
                ask(f"G1a) straight up to rim height: TCP z {rise_z:.4f}")
                move_l(runner, [float(cur[0]), float(cur[1]), rise_z], [float(v) for v in cur[3:7]], stop,
                       check_walls=True, opening_mm=preopen, monotonic_z_dir="up", label="pick:rise-to-rim")
            ask(f"G1) turn the claw to the grasp angle {'at rim height' if rise_z else 'at hover height'}: "
                f"{[round(v, 4) for v in low]}")
            move_l(runner, low, q, stop, check_walls=True, opening_mm=preopen, label="pick:approach-low")
        except ValueError as e:  # refused before moving: the usual high route
            print(f"   low approach refused ({str(e)[:90]}): up to the transit height instead")
            low = None
    if low is None:
        ask(f"G1) above the block at the grasp angle: {[round(v, 4) for v in above]}")
        move_l(runner, above, q, stop, check_walls=True, opening_mm=preopen, label="pick:approach")
    if FAST["on"] and FAST["descent"]:  # --fast-descent: fast straight down to pre_tips_m over the floor, then guarded
        from forgis import tool as _T
        pre_z = float(runner.floor.z_at(x, y)) + FAST["pre_tips_m"] + _T.FINGERTIP_BELOW_TCP_M
        if grasp_z + 0.01 < pre_z < float(above[2]) - 0.01:
            move_l(runner, [x, y, pre_z], q, stop, speed=FAST["lin"], check_walls=True, opening_mm=preopen,
                   color=colour, monotonic_z_dir="down", label="fast:pre-descent")
    ask(f"G2) guarded descent to the grasp height: TCP z {grasp_z:.4f}")
    guarded_descend(runner, [x, y, grasp_z], q, stop, above[2], opening_mm=preopen, color=colour, check_walls=True)
    z_close = float(cell.state()["tcp_pose"][2])
    under = float(runner.floor.z_at(x, y))
    if abs(z_close - grasp_z) > 0.010:  # the release height is built on this reading: refuse a stale/odd one
        move_l(runner, above, q, stop, check_walls=True, opening_mm=preopen, monotonic_z_dir="up", label="odd-z:up")
        raise RuntimeError(f"TCP z after the descent {z_close:.4f} is {abs(z_close - grasp_z) * 1000:.0f} mm off the "
                           f"planned grasp z {grasp_z:.4f}; lifted without closing")
    g = runner.gripper_calib
    print(f"   at the bottom: TCP z {z_close:.4f}, tips ~{(z_close - 0.032 + g.delta_m(grasp_w) - under) * 1000:.1f} mm over "
          f"the floor at the block's width (block {5.1 if colour != 'beige' else 6.1} mm tall)")
    try:  # what the camera sees between the fingers just before closing (for diagnosing a miss)
        OUT.mkdir(parents=True, exist_ok=True)
        pb = OUT / f"bottom_{time.strftime('%H%M%S')}.jpg"
        pb.write_bytes(cell.image("cam2"))
        print(f"   photo before closing: {pb}")
    except Exception as e:
        print(f"   (no bottom photo: {e})")
    force = GRIP_FORCE_SHORT_N if side == "short" else GRIP_FORCE_N
    # Stanley: close all the way until it feels the force. A width target got reached by squashing the soft tips
    # (holding False, reached_goal True: whatever force the tips gave); fully closed at a force limit, the 2F-140
    # stops ON the block at that force - and if the block slips out it closes the rest of the way (the held check)
    target_m = g.command_m_for_actual_mm(0.0)
    res = cell.gripper_move(target_m, force)
    print(f"   close fully at {force:.0f} N ({side} grip) -> "
          f"holding {res.get('holding') if isinstance(res, dict) else '?'}, reached_goal "
          f"{res.get('reached_goal') if isinstance(res, dict) else '?'}")
    time.sleep(0.5)
    gs = cell.gripper_state()
    r = float(gs.get("width") or 0.0)
    stopped = gripper_has_block(runner, r)
    print(f"   closed: ~{g.actual_mm_for_reading_m(r):.1f} mm between the tips (fully closed reads "
          f"{gripper_closed_reading(runner) * 1000:.1f}) -> {'stopped ON something' if stopped else 'closed all the way: MISSED'}")
    if not stopped:
        open_gripper_mm(runner, preopen, stop)
        time.sleep(0.4)
        move_l(runner, above, q, stop, check_walls=True, opening_mm=preopen, monotonic_z_dir="up", label="miss:up")
        raise RuntimeError("the gripper closed all the way: missed the block; opened and lifted clear")
    ref_jpeg = cell.image("cam2")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"ref_{time.strftime('%H%M%S')}.jpg").write_bytes(ref_jpeg)
    ref = colour_blob(ref_jpeg, colour)
    if ref is None and colour == "beige":
        # Yubo's run 06:27: a beige lying closed side up looks near-white between the tips; the colour test (a
        # beige mask) found nothing, so 3 good grips (40.7 mm block, tips stopped at 26.7 mm) were let go. The
        # gripper stopped ON it - the held checks go by the gripper anyway: lift. The camera keeps a grey patch
        # between the tips as its reference (its checks only log).
        import cv2
        hh, ww = cv2.imdecode(np.frombuffer(ref_jpeg, np.uint8), cv2.IMREAD_GRAYSCALE).shape
        x0, x1 = int(HELD_ROI[0] * ww), int(HELD_ROI[1] * ww)
        y0, y1 = int(HELD_ROI[2] * hh), int(HELD_ROI[3] * hh)
        bw, bh = (x1 - x0) // 2, (y1 - y0) // 2
        bx, by = x0 + (x1 - x0 - bw) // 2, y0 + (y1 - y0 - bh) // 2
        grey = cv2.imdecode(np.frombuffer(ref_jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        ref = (bw * bh, bx + bw / 2, by + bh / 2, (bx, by, bw, bh), grey)
        print(f"   the camera can't pick a beige out between the tips (pale, closed side up?); the gripper stopped on "
              f"something at ~{g.actual_mm_for_reading_m(r):.1f} mm: lifting, the gripper decides")
    if ref is None:
        open_gripper_mm(runner, preopen, stop)
        time.sleep(0.4)
        move_l(runner, above, q, stop, check_walls=True, opening_mm=preopen, monotonic_z_dir="up", label="miss:up")
        raise RuntimeError(f"no {colour} block between the tips in the camera after closing; opened and lifted clear")
    print(f"   reference: {colour} blob {ref[0]} px at ({ref[1]:.0f}, {ref[2]:.0f}) between the closed tips")
    rise = min(0.013, max(0.0, runner.gripper_calib.delta_m(runner.gripper_calib.actual_mm_for_reading_m(float(r)))))
    ask("G3) lift straight up")
    move_l(runner, [x, y, transit], q, stop, check_walls=True, opening_mm=preopen, monotonic_z_dir="up",
                        label="pick:lift", gripper_tip_rise_m=rise, min_fingertip_floor_m=0.001 if rise > 0 else None)
    if not held_now(cell, runner, colour, ref, "after_lift"):
        open_gripper_mm(runner, preopen, stop)
        raise RuntimeError("the block isn't in the gripper after the lift; gripper opened above the bin")
    return q, z_close - under, ref


LAST_ALONG = None
LAST_WALL = None


def photo_landing(cell, runner, stop, tag: str) -> str:
    """Hover the camera (not the claw) over where a rim-flipped block lands and classify it."""
    from forgis import fk
    T = fk.fk(np.radians(json.loads((WT / "config" / "poses.json").read_text())["staging_above"]["joints_deg"]))
    qv = quat_from_R(T[:3, :3])
    cam = T[:3, :3] @ runner.calib.tcp_T_camera[:3, 3]
    spot, _, inward = rim_spot(0.0, LAST_WALL, LAST_ALONG)
    land = spot + inward * LANDING_IN_M
    hover = [float(land[0] - cam[0]), float(land[1] - cam[1]), 0.20]
    ask(f"P1) photo hover over the landing spot: tcp {[round(v, 3) for v in hover]}")
    move_l(runner, hover, qv, stop, check_walls=False, check_platform=False, label="rim:photo")
    time.sleep(0.6)
    jpeg = cell.image("cam2")
    OUT.mkdir(parents=True, exist_ok=True)
    pth = OUT / f"{tag}_{time.strftime('%H%M%S')}.jpg"
    pth.write_bytes(jpeg)
    res = which_side_up(jpeg)
    print(f"   photo: {pth}\n   RESULT: {res}")
    return res


INSPECT_CROP = 0.65  # the inspector's model was fitted on the hover photo's central 65 % (forgis.inspector)


def inspect_part(part: dict) -> dict:
    """forgis.defect.inspect on the hover close-up with everything but THIS block painted out in the floor's colour
    (inspect() takes the block nearest the image centre, of any colour: a touching neighbour would be judged
    instead), cropped like the model's training shots."""
    import cv2
    from forgis.inspector import repair_torn_rows
    img = cv2.imdecode(np.frombuffer(part["jpeg"], np.uint8), cv2.IMREAD_COLOR)
    img, _ = repair_torn_rows(img)
    m = part["mask"].astype(np.uint8)
    # fill the outline: FastSAM can outline the silver busbar as an object of its own, leaving a hole that the paint-
    # out would cover - the block then looks CLOSED side up (live 04:36: the same open block read closed, then open)
    cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if cnts:
        m = np.zeros_like(m)
        cv2.drawContours(m, cnts, -1, 1, thickness=cv2.FILLED)
    k = 9 if part.get("sam") else 19  # a FastSAM outline is exact: a tight halo keeps a touching neighbour out
    inner = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    ring = (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))) > 0) & ~inner
    fill = np.median(img[ring], axis=0) if ring.any() else np.array([128, 128, 128])
    out = img.copy()
    out[~inner] = fill.astype(np.uint8)
    if part.get("others_mask") is not None:  # a neighbour's sliver inside the halo (live 04:53: blue edge on a black block)
        out[part["others_mask"] & (m == 0)] = fill.astype(np.uint8)
    h, w = out.shape[:2]
    cw, ch = int(w * INSPECT_CROP), int(h * INSPECT_CROP)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    crop = out[y0:y0 + ch, x0:x0 + cw]
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / f"inspect_{time.strftime('%H%M%S')}.jpg"), crop)
    d = _main_defect()
    model = d.load_model()  # FORGIS_DEFECT_MODEL (--inspector-model) or the team's data/inspector/model.json
    blk = None
    if part.get("sam"):  # hand it FastSAM's outline: its colour-threshold finder misses lit black blocks (live 04:37)
        cm = (m[y0:y0 + ch, x0:x0 + cw] > 0).astype(np.uint8) * 255
        cnts = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            sil = np.zeros_like(cm)
            cv2.drawContours(sil, [cnt], -1, 255, thickness=cv2.FILLED)
            mo = cv2.moments(cnt)
            if mo["m00"] > 0:
                blk = d.Block(part["colour"], 1.0, cnt, sil, (mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]), cv2.minAreaRect(cnt))
    orig_find = d.find_block
    if blk is not None:
        d.find_block = lambda *a, **k: blk
    try:
        res = d.inspect(crop, model)
        b = d.find_block(crop)
    finally:
        d.find_block = orig_find
    if b is not None and BLACK_GATE["on"] and res.get("color") == "black" and res.get("face") == "open" \
            and res.get("intact"):
        z = black_metal_excess(d, crop, b)
        res["metal_excess"] = z
        if z is not None and z >= BLACK_GATE["T"]:
            print(f"   black metal check: excess metal {z:.2f} >= {BLACK_GATE['T']} in one clamp cell: a screw missing")
            res.update(intact=False, confidence=0.9, defect_reason=f"metal excess {z:.2f}: clamp screw missing?")
        elif z is not None:
            print(f"   black metal check: worst cell {z:.2f} (< {BLACK_GATE['T']}): clamps look complete")
    if b is not None:  # the face call's confidence and the metal share, for decide()'s tie-break
        ff = d.face_features(crop, b)
        res["face_conf"] = float(model.face(b.color, ff)[1])
        res["metal"] = float(ff[0])
        res["edges"] = float(ff[1])
    part["face_seen"] = res.get("face")
    return res


BLACK_GATE = {"on": False, "T": 4.0, "stats": None}  # --black-metal-gate


def black_metal_excess(d, crop, block):
    """--black-metal-gate (offline experiment 12-13, scratch inspector_refit): the aligned BLACK open face (defect.align,
    both 180-deg turns) in a 4x6 grid; each cell's metal share (HSV sat < 45 & v > 140, inside the block) as a z-score
    against the good blocks' (config/inspector/metal_black_open.json: mean/std per cell, fit on data/inspector/live +
    tests/data/blocks_real, std floored 0.05); the lower of the two turns' worst cell. A missing clamp screw (black 1)
    shows the clamp's bright inside: all 5 black 1 shots >= 4.24 (same cell); 38 good black open shots <= 3.71."""
    import cv2
    if BLACK_GATE["stats"] is None:
        g = json.loads((Path(__file__).resolve().parents[1] / "config" / "inspector" / "metal_black_open.json").read_text())
        BLACK_GATE.update(stats=g, T=float(g["T"]))
    g = BLACK_GATE["stats"]
    GH, GW = g["grid"]
    mu, sd = np.asarray(g["mean"], np.float32), np.asarray(g["std"], np.float32)
    best = None
    try:
        for a in d.align(crop, block):
            hsv = cv2.cvtColor(a.crop, cv2.COLOR_BGR2HSV)
            inside = cv2.resize(a.mask, d.CANON) > 0.5
            metal = ((hsv[..., 1] < 45) & (hsv[..., 2] > 140) & inside).astype(np.float32)
            z = float(np.max((cv2.resize(metal, (GW, GH), interpolation=cv2.INTER_AREA) - mu) / sd))
            best = z if best is None else min(best, z)
    except Exception as e:  # noqa: BLE001 - the check only ever adds a REJECT: on any trouble, no verdict change
        print(f"   black metal check skipped ({e})")
        return None
    return best


# decide(): a side call below this confidence is 'unsure' (look again; 3 unsure cycles -> the can't-classify REJECT).
# Blue 0.65 (Stanley, 12-13): blue 1 (all metal missing) has no busbar, so its side reads 0.51-0.60 every look; at
# 0.60 it passed as open and was KITTED (flip test flip5mm_c, 14:57). Today's good open blues: 0.74-1.00.
FACE_UNSURE = {"blue": 0.65}
FACE_UNSURE_BLUE_METAL = 0.010  # ... only with metal under this (antigravity's sweep, 12-13: blue 1 18/18 at metal
                                # <= 0.0032 and face <= 0.606; good open blues 0/28, one at face 0.645 has metal 0.054)


def decide(res: dict, colour: str) -> str:
    """PLAN.md 5.3: classify only with the open side seen. open+intact KIT, open+defect REJECT, closed FLIP (closed
    with a visible defect REJECT), anything unreadable UNKNOWN."""
    face, intact = res.get("face"), bool(res.get("intact"))
    if res.get("color") is None or face not in ("open", "closed"):
        return "UNKNOWN"
    # NO metal-based override of the side: an open block with its metal MISSING (a defect) has no busbar either -
    # treating that as 'closed' flipped a visible defect, again and again (live 04:5x). An unsure side: look again.
    unsure_at = FACE_UNSURE.get(res.get("color"), 0.6)
    if res.get("color") == "blue" and (face != "open" or res.get("metal", 1.0) >= FACE_UNSURE_BLUE_METAL):
        unsure_at = 0.6  # the higher line only for a blue face read OPEN with (almost) no metal: blue 1's signature
        # (a closed face never shows metal: Yubo's review - a good closed blue at 0.62 must still FLIP)
    if res.get("face_conf", 1.0) < unsure_at:
        print(f"   unsure which side is up ({face} {res.get('face_conf'):.2f}): look again")
        return "UNKNOWN"
    if (face == "closed" and res.get("face_conf", 1.0) < 0.75 and res.get("metal", 0.0) >= 0.015
            and res.get("color") in ("blue", "black")):  # live 04:36: closed 0.53 with the busbar showing -> look again
        print(f"   unsure 'closed' ({res.get('face_conf'):.2f}) but the busbar shows (metal {res.get('metal'):.3f}): look again")
        return "UNKNOWN"
    if res.get("color") != colour:
        print(f"   !! the inspector sees {res.get('color')}, the survey {colour}")
    if face == "closed":
        return "FLIP" if intact else "REJECT"
    return "KIT" if intact else "REJECT"


KIT_MARGIN = 1.0  # --kit-margin: a KIT needs every inspector score under this x tau (else a second look). Off (1.0,
                  # the inspector's own line) since Yubo's run 07:40: 0.85 rejected a GOOD blue (0.96 / 0.94), and the
                  # defect it was meant for (black 1, missing screw) scores ~0.67: it never caught anything


def worst_ratio(res: dict) -> float:
    """The inspector's worst score (outline / appearance / features, x tau) from its explanation; 0 if absent."""
    import re
    m = re.findall(r"(outline|appearance|features) ([0-9.]+)", res.get("explanation", "") or "")
    return max((float(v) for _, v in m), default=0.0)


ISOLATE_CLEAR_M = 0.045  # an isolated block: no other block within this of its centre


def isolate_in_bin(cell, runner, stop, part: dict, colour: str, q, tcp_over_underside: float, ref,
                   empty_ref: bytes) -> bool:
    """A block that was touching another of its colour can't be inspected reliably (their jagged ends interlock: any
    cut leaves a damaged-looking outline, live 03:07). Set it down, same side up, in the nearest clear spot where it
    is pickable on its own; the next cycle inspects it there."""
    global BIN_POINTS
    st = cell.state()
    R = rot(st["tcp_pose"][3:7])
    # only THIS block's own footprint is left out of the obstacles - not part["pts"]: up close a touching neighbour can
    # be in that outline, and the spot 3 cm away 'looked clear' right against it (Yubo's run 07:04: set down still
    # touching, no clean look, twice)
    others = BIN_POINTS
    if len(others):
        L = min(float(part.get("long", 60.0)), 66.0) / 2000.0 + 0.004
        W = min(float(part.get("short", 46.5)), 52.0) / 2000.0 + 0.004
        yaw = float(part.get("long_yaw", 0.0))
        d = others - np.asarray(part["c"][:2], float)
        u = d[:, 0] * math.cos(yaw) + d[:, 1] * math.sin(yaw)
        v = -d[:, 0] * math.sin(yaw) + d[:, 1] * math.cos(yaw)
        others = others[(np.abs(u) > L) | (np.abs(v) > W)]
    sb = runner.floor.source_bin
    grid = [(float(x), float(y)) for x in np.arange(sb.x_min + 0.03, sb.x_max - 0.029, 0.015)
            for y in np.arange(sb.y_min + 0.03, sb.y_max - 0.029, 0.015) if not cam1_zone(runner, float(x), float(y))]
    grid.sort(key=lambda d: math.dist(d, part["c"]))
    dest = None
    for d in grid:
        if math.dist(d, part["c"]) < 0.03:
            continue
        if len(others) and int((np.hypot(*(others - np.asarray(d)).T) < ISOLATE_CLEAR_M).sum()) >= 3:
            continue
        if evaluate_part(runner, dict(part, c=np.asarray(d)), colour, float(st["position"][5]),
                         math.atan2(R[1, 0], R[0, 0]), others) is None:
            continue
        # the set-down itself goes at the angle the block is HELD at: that must clear the walls there too (mock after
        # the 06:52 re-measure: a spot 8 cm from the east wall passed for a fresh grip, the held angle was refused)
        zd = float(runner.floor.z_at(d[0], d[1])) + tcp_over_underside + 0.008
        prd = runner.preopen_actual_mm(colour)
        if all(runner.check_bin_wall_clearance(d[0], d[1], z, opening_mm=prd, quat=q)[0] for z in (zd, zd + 0.03)):
            dest = d
            break
    if dest is None:
        print("   no clear spot in the bin to set it down: putting it back where it was")
        dest = (float(part["c"][0]), float(part["c"][1]))
    fz = float(runner.floor.z_at(dest[0], dest[1]))
    z_set = fz + tcp_over_underside + 0.008  # block underside 8 mm over the floor
    transit = runner._effective_transit_z_m()
    pre = runner.preopen_actual_mm(colour)
    print(f"   ISOLATE: setting it down on its own at ({dest[0]:.3f}, {dest[1]:.3f}), same side up, to look at it there")
    move_l(runner, [dest[0], dest[1], transit], q, stop, check_walls=True, opening_mm=pre, label="isolate:above")
    move_l(runner, [dest[0], dest[1], z_set + 0.03], q, stop, check_walls=True, opening_mm=pre, monotonic_z_dir="down",
           label="isolate:down")
    move_l(runner, [dest[0], dest[1], z_set], q, stop, speed=0.01, check_walls=True, opening_mm=pre,
           monotonic_z_dir="down", label="isolate:set")
    open_gripper_mm(runner, pre, stop)
    time.sleep(0.6)
    move_l(runner, [dest[0], dest[1], transit], q, stop, check_walls=True, opening_mm=pre, monotonic_z_dir="up",
           label="isolate:up")
    if not release_check(cell, runner, stop, empty_ref):
        end_run(cell, STUCK_MSG, StuckBlock)
    BIN_POINTS = others_than(part["pts"])  # it no longer sits at its old spot
    clear_det_vetoes(part["c"], radius_m=0.040)
    clear_det_vetoes(dest, radius_m=0.040)
    return dest


def place_in_box(cell, runner, stop, route: str, colour: str, ref, empty_ref: bytes) -> bool:
    """Carry the held block to kit_above / reject_above and drop it from #34's heights (kit: tips 85 mm over the table
    + 6 mm a drop, spread <= 15 mm; reject: 145 mm + 4 mm a drop), checking it's still held first and the jaws empty
    after."""
    from forgis.kit_state import RouteDecision
    dec = RouteDecision.KIT if route == "KIT" else RouteDecision.REJECT
    pose_name = "kit_above" if route == "KIT" else "reject_above"
    print(f"   -> {route}: to {pose_name}")
    print("  ", runner._move_pose(pose_name, stop_event=stop))
    tcp = list(cell.state()["tcp_pose"])
    q = tcp[3:7]
    rx, ry = float(tcp[0]), float(tcp[1])
    if route == "KIT":
        dx, dy = runner._kit_release_xy_offset_m()
        if abs(dx) + abs(dy) > 1e-6:
            rx, ry = rx + dx, ry + dy
            move_l(runner, [rx, ry, float(tcp[2])], q, stop, check_walls=False, label="kit spread offset")
    rz = runner.safe_release_z_m(rx, ry, dec)
    if rz < float(tcp[2]):
        move_l(runner, [rx, ry, rz], q, stop, check_walls=False, monotonic_z_dir="down", label="release descent")
    if not held_now(cell, runner, colour, ref, "before_release"):
        end_run(cell, "the block is no longer in the gripper before its release: not releasing")
    open_to_release(runner, stop)
    time.sleep(0.8)
    attr = "_kit_drop_count" if route == "KIT" else "_reject_drop_count"
    setattr(runner, attr, getattr(runner, attr, 0) + 1)
    move_l(runner, [rx, ry, float(tcp[2])], q, stop, check_walls=False, monotonic_z_dir="up", label="release lift")
    if not release_check(cell, runner, stop, empty_ref):
        end_run(cell, STUCK_MSG, StuckBlock)
    STATS["kit" if route == "KIT" else "reject"] += 1
    tgt_xyz = getattr(runner, "_target_xyz", None)
    if tgt_xyz is not None:
        clear_det_vetoes(tgt_xyz[:2], radius_m=0.040)
    print(f"   {route} done ({colour}); kit drops {getattr(runner, '_kit_drop_count', 0)}, "
          f"reject drops {getattr(runner, '_reject_drop_count', 0)}")
    return True


def inspect_at_hover(cell, runner, stop, cand: dict):
    colour = cand["colour"]
    det_tag = f" [det {cand['det_conf']:.2f}]" if cand.get("det_conf") is not None else ""
    print(f"   target: {colour} block at ({cand['c'][0]:.3f}, {cand['c'][1]:.3f}){det_tag} -> hover and inspect")
    hover_over(cell, runner, stop, cand["c"], colour)
    try:
        part = block_at_hover(cell, runner, colour, runner._target_xyz, expect=cand)
    except RuntimeError as e:
        if (DETECTOR["path"] or cand.get("from_det")) and _is_colour_veto_error(e, colour):
            record_det_veto(cand["c"], colour, str(e))
        raise
    part["survey_pts"] = cand.get("pts")
    res = inspect_part(part)
    if res.get("color") not in (None, colour) and (DETECTOR["path"] or cand.get("from_det")):
        record_det_veto(cand["c"], colour, f"inspector sees {res.get('color')}, not {colour}")
        raise RuntimeError(f"colour disagreement in close-up: inspector sees {res.get('color')}, not {colour}")
    route = decide(res, colour)
    if route == "UNKNOWN":  # one more look
        time.sleep(0.5)
        part = block_at_hover(cell, runner, colour, runner._target_xyz, expect=cand)
        part["survey_pts"] = cand.get("pts")
        res = inspect_part(part)
        route = decide(res, colour)
    print(f"   INSPECTION: {res.get('explanation', '')} | intact {res.get('intact')} "
          f"(conf {res.get('confidence')}) {res.get('defect_reason') or ''} -> {route}")
    if route == "KIT" and worst_ratio(res) >= KIT_MARGIN:
        # Yubo's run 05:51: a defective black went into the kit with scores up to 0.90 x tau (the good blacks that
        # run: 0.56-0.82). Near the line, look again re-centred; KIT only if that look is clearly good. A good block
        # in the reject box costs less than a defect in a kit.
        print(f"   borderline KIT (worst score {worst_ratio(res):.2f} x tau >= {KIT_MARGIN:.2f}): a second look")
        hover_over(cell, runner, stop, part["c"], colour)
        part2 = block_at_hover(cell, runner, colour, runner._target_xyz, expect=dict(cand, c=part["c"]))
        part2["survey_pts"] = cand.get("pts")
        res2 = inspect_part(part2)
        route2 = decide(res2, colour)
        w2 = worst_ratio(res2)
        print(f"   SECOND LOOK: {res2.get('explanation', '')[-60:]} | intact {res2.get('intact')} -> {route2}")
        if route2 == "KIT" and w2 < KIT_MARGIN:
            return "KIT", part2, colour
        if route2 in ("KIT", "REJECT"):
            print(f"   still borderline / defective (worst {w2:.2f} x tau): REJECT")
            return "REJECT", part2, colour
        return route2, part2, colour
    if route == "REJECT" and not (part.get("refined") or part.get("split") or part.get("touching_any")):
        # a reject wastes a block if it's wrong (live 04:53: a good black block rejected): confirm it from a hover
        # re-centred on the block as measured; disagreement -> set aside for this cycle
        hover_over(cell, runner, stop, part["c"], colour)
        part2 = block_at_hover(cell, runner, colour, runner._target_xyz, expect=dict(cand, c=part["c"]))
        part2["survey_pts"] = cand.get("pts")
        res2 = inspect_part(part2)
        route2 = decide(res2, colour)
        print(f"   SECOND LOOK: {res2.get('explanation', '')[-60:]} | intact {res2.get('intact')} -> {route2}")
        if route2 == "REJECT":
            return route, part2, colour
        part3 = block_at_hover(cell, runner, colour, runner._target_xyz, expect=dict(cand, c=part["c"]))
        part3["survey_pts"] = cand.get("pts")
        res3 = inspect_part(part3)
        route3 = decide(res3, colour)
        print(f"   the looks disagree (REJECT / {route2}); THIRD LOOK: {res3.get('explanation', '')[-60:]} -> {route3}")
        if route3 == "REJECT":
            return "REJECT", part3, colour
        if route3 == route2:
            return route2, part3, colour
        print("   no majority: setting it aside for this cycle")
        return "UNSURE", part3, colour
    return route, part, colour


CAM1 = {"on": False, "mod": None, "state": "unknown", "speed": 0.10}  # --cam1, --cam1-speed; state: unknown/ok/no_model/off


def cam1_module():
    """forgis/cam1_inspect.py (Yubo, branch yubo/cam1-inspect, merged here): None until it exists / imports. Looked for
    in THIS checkout first (it finds its model, data/inspector/cam1_model.json, and the reviewed motion script,
    scripts/cam1_present_test.py, next to itself), then REPO. It imports forgis.defect, which the arm library the
    demo runs (FLIP_WT, #34 aa594ff) doesn't have: the bench's own copy (_main_defect, main's forgis/defect.py,
    byte-identical to the one cam1_inspect was fitted with, md5 07401414) is registered under that name first."""
    if not CAM1["on"] or CAM1["state"] in ("off", "no_model"):
        return None
    if CAM1["mod"] is None:
        import importlib.util
        here = Path(__file__).resolve().parents[1] / "forgis" / "cam1_inspect.py"
        f = here if here.exists() else REPO / "forgis" / "cam1_inspect.py"
        if not f.exists():
            print(f"   cam1: {f} isn't there yet: rim flips as before")
            CAM1["state"] = "off"
            return None
        try:
            try:
                importlib.import_module("forgis.defect")
            except ImportError:
                sys.modules["forgis.defect"] = _main_defect()
            spec = importlib.util.spec_from_file_location("forgis_cam1_inspect", f)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["forgis_cam1_inspect"] = mod  # its dataclasses look their module up there while it loads
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                sys.modules.pop("forgis_cam1_inspect", None)
                raise
            mod.cpt()  # the motion script (Refused / MotionError live there): load it now, before any motion
            CAM1["mod"] = mod
            print(f"   cam1: {f} loaded (model {mod.DEFAULT_MODEL})")
        except Exception as e:  # noqa: BLE001 - any import problem: no cam1, the bench goes on (nothing moved yet)
            print(f"   cam1: can't load {f} ({e}): rim flips as before")
            CAM1["state"] = "off"
            return None
    return CAM1["mod"]


def cam1_usable() -> bool:
    return cam1_module() is not None


def cam1_route(cell, runner, stop, colour: str):
    """The block HELD: move_j to source_above, cam1_inspect.present_and_inspect shows cam1 the face that was down
    (closed side up -> its open face) and brings it back, still held. 'KIT' / 'REJECT', or None: no verdict (no model
    for the colour, no view, Refused) -> the caller rim-flips as before. Stanley: no flips / set-downs where cam1 can
    judge. Yubo's contract (12-13): present_and_inspect(cell, colour, face='open', grip='length', confirmed=True,
    should_stop=...). cam1_present_test.Refused is raised BEFORE any motion -> rim flip. cam1_present_test.MotionError,
    cam1_inspect.Stopped (a BaseException), the cell's errors, anything else -> RunAborted: the run ends with the arm
    where it is - possibly at cam1's presenting pose holding the block - and a person takes over."""
    m = cam1_module()
    if m is None:
        return None
    try:
        refused = m.cpt().Refused
    except Exception:  # noqa: BLE001
        refused = None
    try:  # no fitted model for this colour (black / beige today): rim flip without the trip (~30 s)
        key = m.model_key(colour, "open", "length")
        if not m.load_model().has(key):
            print(f"   cam1: no model for {key} yet: rim flip")
            return None
    except Exception as e:  # noqa: BLE001 - an unreadable model: no cam1 this run, nothing moved
        print(f"   cam1: model unusable ({e}): rim flips as before")
        CAM1["state"] = "off"
        return None
    runner._move_pose("source_above", stop)
    try:
        r = m.present_and_inspect(cell, colour, face="open", grip="length", confirmed=True, speed=CAM1["speed"],
                                  should_stop=stop.is_set, say=lambda *a, **k: print("   cam1:", *a))
    except RunAborted:
        raise
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:  # noqa: BLE001 - Stopped is a BaseException
        if refused is not None and isinstance(e, refused):
            print(f"   cam1 refused before moving ({e}): rim flip instead")
            return None
        print(f"   !! cam1 presentation stopped or failed ({type(e).__name__}: {e}): ending the run, the arm stays")
        raise RunAborted(f"cam1 presentation: {type(e).__name__}: {e}") from e
    r = r if isinstance(r, dict) else {"verdict": getattr(r, "verdict", None), "score": getattr(r, "score", None),
                                         "tau": getattr(r, "tau", None), "reason": getattr(r, "reason", None)}
    v = r.get("verdict")
    print(f"   CAM1: {v} (score {r.get('score')}, tau {r.get('tau')}) {r.get('reason') or ''}")
    if v == "no_model":
        return None  # no model for THIS colour (black / beige today): rim flip; blue still goes to cam1
    CAM1["state"] = "ok"
    if v == "defect":  # 12-13 15:00 (Yubo): cam1 never REJECTS on its own. Its blue model (3 blocks, one way round in
        # the jaws) called 2 of 3 NEW good blues 'defect' live (blue_good_4/5, held turned 180 deg: 3.5x, 4.0x tau);
        # a 6-block refit fails leave-one-block-out. So a cam1 'defect' -> rim flip, and cam2 judges the open face
        # as before (it rejects blue 1). Only a cam1 'pass' goes to a box (KIT): that saves the flip.
        print("   cam1 says defect, not final on its own (new good blues held turned score defect): rim flip, cam2 decides")
        return None
    return {"pass": "KIT"}.get(v)  # no_view, refused colours, anything else: rim flip

SEPARATED: list = []  # whole run: touching blocks nudged clear of their neighbour (once each, then a set-down)


def separate_by_nudge(cell, runner, stop, part: dict) -> bool:
    """Stanley: no pick-up-and-set-down in the grey bin. A block whose outline is cut by a touching neighbour gets
    nudged into the clear instead (the closed claw, no grip); the next cycle looks at it on its own. False: no nudge
    fits or it was tried already."""
    c = (float(part["c"][0]), float(part["c"][1]))
    if any(math.dist(c, s_) < 0.02 for s_ in SEPARATED):
        return False
    st = cell.state()
    R = rot(st["tcp_pose"][3:7])
    plan = plan_nudge(runner, [part], None, float(st["position"][5]), math.atan2(R[1, 0], R[0, 0]))
    if plan is None:
        return False
    SEPARATED.extend([c, (float(plan[4][0]), float(plan[4][1]))])
    print("   nudging it clear of its neighbour instead of picking it up and setting it down")
    STATS["nudge"] += 1
    try:
        return bool(nudge(cell, runner, stop, plan))
    except ValueError as e:  # a guarded move refused it before moving
        print(f"   nudge refused before moving ({str(e)[:90]})")
        return False


def choose_and_inspect(cell, runner, stop, ranked: list):
    """Clear what can go into a box first (Stanley): candidates in rank order (looks open side up first); one found
    CLOSED side up is remembered and skipped while untried candidates remain; it is flipped only when nothing else
    can go into a box. (route, measured part, colour)."""
    untried = [c for c in ranked if not known_closed(c["c"])]
    if not untried:  # every pickable block is known closed side up: flip the best one
        route, part, colour = inspect_at_hover(cell, runner, stop, ranked[0])
        return route, part, colour
    for k, cand in enumerate(untried):
        try:
            route, part, colour = inspect_at_hover(cell, runner, stop, cand)
        except (RuntimeError, ValueError) as e:
            retryable(cell, stop, e)
            if k == len(untried) - 1:
                raise RuntimeError(f"no candidate could be looked at ({e})") from e
            print(f"   can't look at this one ({e}): next candidate")
            continue
        if route == "FLIP" and k < len(untried) - 1 and not cam1_usable():
            DEFERRED.append((float(part["c"][0]), float(part["c"][1])))
            print("   closed side up: later - first the blocks that can go into a box")
            continue
        return route, part, colour
    return route, part, colour


CAPTURE_DIR = REPO / "data" / "inspector" / "live"
SNAP_DIR = REPO / "data" / "detector" / "real_piles"


def snap_bin(cell, runner, stop, args) -> bool:
    """--mode snap: ONE photo of the bin from check_pose - the kit run's own first move, nothing else - saved with what's
    in the bin (--label, e.g. '2 black open, 5 blue closed, ...') for the block detector's real test set."""
    jpeg = empty_reference(cell, runner, stop)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    name = time.strftime("%H%M%S") + ".jpg"
    (SNAP_DIR / name).write_bytes(jpeg)
    with open(SNAP_DIR / "labels.jsonl", "a") as f:
        f.write(json.dumps({"file": name, "contents": args.label or "", "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "tcp_pose": list(cell.state()["tcp_pose"])}) + "\n")
    print(f"   saved {SNAP_DIR / name}  ({args.label or 'no contents given'})")
    return True


def capture_block(cell, runner, stop, args) -> bool:
    """Labelled inspector shots of ONE known block (--label colour_good|defect_id_open|closed, e.g. blue_good_2_open),
    lying anywhere in the bin as the only block of its colour, or the one nearest the middle: hover shots at the usual
    height, raised 20 mm (as near a wall) and 12 mm off-centre both ways, saved as the inspector's 0.65 centre crop
    (the training format of tests/data/blocks_real) into data/inspector/live/. labels.jsonl's offset_m z is the height
    the shot was taken at over the usual hover (mm-rounded): it includes any raise to clear a wall, so it can differ
    from dz_requested_m."""
    import re as _re
    from forgis.inspector import center_crop_jpeg
    m = _re.fullmatch(r"(blue|black|beige)_(good|defect)_(\d+)_(open|closed)", args.label or "")
    if not m:
        print("   --label must look like blue_good_2_open / black_defect_3_open / beige_good_1_closed")
        return False
    colour = m.group(1)
    ref = empty_reference(cell, runner, stop)
    pose, qv = check_pose()
    sb = runner.floor.source_bin
    parts = [p for p in colour_parts(ref, runner, [*pose, *qv], colour)
             if sb.x_min < p["c"][0] < sb.x_max and sb.y_min < p["c"][1] < sb.y_max and p["single"]]
    if not parts:
        print(f"   no single {colour} block found in the bin")
        return False
    p = min(parts, key=lambda q: math.dist(q["c"], (0.242, 0.589)))
    print(f"   {args.label}: the {colour} block at ({p['c'][0]:.3f}, {p['c'][1]:.3f})"
          + (f" (nearest the middle of {len(parts)})" if len(parts) > 1 else ""))
    out_dir = CAPTURE_DIR
    shots = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), (0.012, 0.0, 0.0), (0.0, -0.012, 0.0))
    low = float(getattr(args, "capture_dz", 0.0) or 0.0)
    if low:
        # close-ups to see if a missing clamp screw (black defect 1: scores like a good block at the usual height,
        # each clamp ~12 px there) shows from nearer: kept apart from the inspector's training shots
        if not -0.08 <= low < 0.0:
            print("   --capture-dz must be between -0.08 and 0 (m): the open tips stay >= ~2 cm over the blocks")
            return False
        out_dir = CAPTURE_DIR.parent / "live_low"
        shots = ((0.0, 0.0, low), (0.006, 0.0, low), (0.0, -0.006, low), (0.0, 0.0, low / 2))
        print(f"   close-ups: camera {-low * 100:.0f} cm lower than the usual hover -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for dx, dy, dz in shots:
        try:
            dz_actual = hover_over(cell, runner, stop, (p["c"][0] + dx, p["c"][1] + dy), colour, dz=dz)
        except RuntimeError as e:
            retryable(cell, stop, e)
            print(f"   (skip a shot: {e})")
            continue
        time.sleep(0.6)
        jpeg = cell.image("cam2")
        stamp = time.strftime("%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
        (out_dir / f"{stamp}_{args.label}.jpg").write_bytes(center_crop_jpeg(jpeg, INSPECT_CROP, repair_tears=True))
        if low:
            (out_dir / f"{stamp}_{args.label}_full.jpg").write_bytes(jpeg)
        st = cell.state()
        with open(out_dir / "labels.jsonl", "a") as f:
            f.write(json.dumps({"file": f"{stamp}_{args.label}.jpg", "label": args.label, "camera": "cam2",
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "tcp_pose": list(st["tcp_pose"]),
                                "crop": "CompositeInspector 0.65 centre crop", "offset_m": [dx, dy, round(dz_actual, 3)],
                                "dz_requested_m": dz}) + "\n")
        saved += 1
    print(f"   saved {saved} shots to {out_dir}")
    return saved > 0


CYCLE_T = {"t0": 0.0, "last": 0.0, "phases": {}}  # per-cycle phase seconds, printed by kit_until_empty
RUN_STATUS = None  # active RunStatusHeartbeat during a live bench run (main())


def _load_run_status_cls():
    """Load forgis.run_status.RunStatusHeartbeat (supports FLIP_WT pointing at a branch without it)."""
    try:
        from forgis.run_status import RunStatusHeartbeat
        return RunStatusHeartbeat
    except ImportError:
        f = Path(__file__).resolve().parents[1] / "forgis" / "run_status.py"
        if not f.is_file():
            return None
        import importlib.util
        spec = importlib.util.spec_from_file_location("forgis_run_status", f)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, "RunStatusHeartbeat", None)


def _mark(name: str) -> None:
    now = time.time()
    CYCLE_T["phases"][name] = CYCLE_T["phases"].get(name, 0.0) + now - CYCLE_T["last"]
    CYCLE_T["last"] = now
    if RUN_STATUS is not None:
        RUN_STATUS.update(phase=name)


def cycle_times() -> str:
    """'64 s: photo 3, survey 4, nudge 0, inspect 12, grip 15, place 30' for the cycle that just ended."""
    total = time.time() - CYCLE_T["t0"]
    ph = dict(CYCLE_T["phases"])
    ph["place"] = ph.get("place", 0.0) + max(0.0, time.time() - CYCLE_T["last"])
    order = ("photo", "survey", "nudge", "inspect", "grip", "place")
    return f"{total:.0f} s: " + ", ".join(f"{k} {ph.get(k, 0.0):.0f}" for k in order)


def kit_cycle(cell, runner, stop, args, n: int) -> bool:
    """The task: survey (touching blocks split) -> nudge if nothing is pickable -> hover -> INSPECT -> grip -> kit box
    (open, intact) / reject box (defect) / rim flip (closed side up; a later cycle inspects it open side up)."""
    global GRIP
    print(f"\n===== kit cycle {n} ({args.colour}) =====")
    CYCLE_T.update(t0=time.time(), last=time.time(), phases={})
    if RUN_STATUS is not None:
        kp = f"kit {STATS['kit']} rej {STATS['reject']} flip {STATS['flip']} nudge {STATS['nudge']}"
        RUN_STATUS.update(phase="photo", cycle=int(n), kit_progress=kp)
    GRIP = args.grip
    empty_ref = empty_reference(cell, runner, stop)
    _mark("photo")
    route, tcp_over_underside, ref, colour = None, None, None, args.colour
    SKIPPED.clear()
    grip_tries = 0
    for attempt in range(1, 7):
        part = None
        ranked, empty_ref = find_pickable(cell, runner, stop, args.colour, empty_ref, args.nudges)
        _mark("survey")
        if not ranked:
            if IN_BIN_COUNT == 0:
                print(f"   no {args.colour if args.colour != 'any' else ''} blocks left in the bin")
                return "empty"
            if CAM1_LEFT and CAM1_LEFT == IN_BIN_COUNT:
                print(f"   only blocks in cam1's keep-out are left ({CAM1_LEFT}), and no nudge from outside it moved them")
                return "cam1"
            print(f"   no pickable {args.colour} block")
            return False
        try:
            route, part, colour = choose_and_inspect(cell, runner, stop, ranked[:4])
            _mark("inspect")
            if part.get("refined") or part.get("split") or part.get("touching_any"):
                if route in ("REJECT", "UNKNOWN"):
                    print(f"   it touches another block: a cut-out outline looks damaged, so no {route} on it")
                    if part.get("face_seen") == "closed" and cam1_usable():
                        print("   closed side up: pick it and show cam1 its open face (no set-down, no flip)")
                        route = "FLIP"
                    elif separate_by_nudge(cell, runner, stop, part):
                        _mark("nudge")  # (it was counted as 'place': staged runs 3-4)
                        return True  # the next cycle looks at it on its own
                    else:
                        print("   no nudge clears it: set it down on its own and look again")
                        route = "ISOLATE"
                elif route == "KIT":
                    print("   it touches another block, but a cut-out outline only ever looks worse: KIT stands")
            elif route in ("UNKNOWN", "UNSURE") and unsure_at(part["c"]) >= 2:
                # 3rd cycle without a verdict on the same block (Yubo's run 07:16-07:23: one blue, 3 looks a cycle,
                # cycles 9-11, side 0.53-0.60): the reject box - a good block lost costs less than a stalled run
                print("   still no verdict after 3 cycles of looking: REJECT (can't classify it)")
                route = "REJECT"
            elif route in ("UNKNOWN", "UNSURE"):  # no clear verdict: set it aside, go on with the others
                UNSURE_AT.append((float(part["c"][0]), float(part["c"][1])))
                SKIPPED.append((float(part["c"][0]), float(part["c"][1])))
                print("   " + ("still can't tell which side is up" if route == "UNKNOWN" else "the looks don't agree")
                      + ": setting it aside for this cycle")
                continue
            if route == "FLIP" and not landing_free(part["c"]):
                SKIPPED.append((float(part["c"][0]), float(part["c"][1])))
                print("   closed side up, but no free landing area on either rim wall: setting it aside (boxing and "
                      "nudging the others frees one)")
                continue
            q_grasp, tcp_over_underside, ref = grasp_and_lift(cell, runner, stop, colour, part=part)
            _mark("grip")
            break
        except RuntimeError as e:
            retryable(cell, stop, e)
            print(f"   pick try {attempt} failed: {e}")
            if "descent stopped" in str(e) or attempt == 6:
                return False
            if (DETECTOR["path"] or DET_VETOES) and part is None and _is_colour_veto_error(e):
                continue
            if "clears the walls" in str(e) and part is not None:  # this block can't be gripped here: the next one
                SKIPPED.append((float(part["c"][0]), float(part["c"][1])))
                print("   setting this block aside for this cycle: the next candidate (or a nudge)")
                continue
            if part is not None:
                GRIP_FAILS.append((float(part["c"][0]), float(part["c"][1])))
                if grip_fails_at(part["c"]) >= 2:
                    SKIPPED.append((float(part["c"][0]), float(part["c"][1])))
                    print("   failed to grip this block twice: setting it aside - the next candidate (or a nudge)")
                    grip_tries += 1
                    if grip_tries >= 4:
                        return False
                    empty_ref = empty_reference(cell, runner, stop)
                    continue
            grip_tries += 1
            if grip_tries >= 4:
                return False
            if args.grip == "auto" and LAST_SIDE:
                GRIP = "long" if LAST_SIDE == "short" else "short"
                print(f"   looking again for a second try, gripping the other way ({GRIP} grip)")
            empty_ref = empty_reference(cell, runner, stop)
    if route == "ISOLATE":
        STATS["isolate"] += 1
        dest = isolate_in_bin(cell, runner, stop, part, colour, q_grasp, tcp_over_underside, ref, empty_ref)
        if dest is None:
            return False
        try:  # look at it right where it now lies on its own, and finish it in this cycle
            route, part, colour = inspect_at_hover(cell, runner, stop, dict(part, c=np.asarray(dest), nbrs=[]))
            if route == "UNKNOWN" or ((part.get("refined") or part.get("split") or part.get("touching_any")) and route != "KIT"):
                print(f"   still no clean look ({route}): leaving it for the next cycle")
                return True
            q_grasp, tcp_over_underside, ref = grasp_and_lift(cell, runner, stop, colour, part=part)
        except RuntimeError as e:
            retryable(cell, stop, e)
            print(f"   re-pick after setting it down failed: {e} (it's on its own now; the next cycle tries again)")
            return True
    if route == "FLIP":
        r1 = cam1_route(cell, runner, stop, colour)
        if r1 is not None:
            STATS["cam1"] = STATS.get("cam1", 0) + 1
            DEFERRED[:] = [d for d in DEFERRED if math.dist(d, runner._target_xyz[:2]) >= 0.02]
            return place_in_box(cell, runner, stop, r1, colour, ref, empty_ref)
        print("   closed side up and nothing else can go into a box: rim flip (a later cycle inspects it open side up)")
        DEFERRED[:] = [d for d in DEFERRED if math.dist(d, runner._target_xyz[:2]) >= 0.02]
        STATS["flip"] += 1
        return rim_flip_held(cell, runner, stop, args, colour, tcp_over_underside, ref, empty_ref)
    return place_in_box(cell, runner, stop, route, colour, ref, empty_ref)


def find_pickable(cell, runner, stop, colour: str, ref: bytes, max_nudges: int):
    """Our survey; when nothing is pickable, nudge (press-and-drag) and look again from the bin-wide view only -
    no full survey/hover in between - staying at the same block until something is pickable. (part, ref)."""
    prefer = nudged_from = None
    for k in range(max_nudges + 1):
        ranked, parts = survey2(cell, runner, colour, ref)
        if prefer is not None and not any(math.dist(p["c"], prefer) < 0.025 for p in ranked):
            # the nudged block still isn't pickable: no progress - don't nudge it again this run (Yubo's run 09:2x: two
            # stacked blues dragged 2 cm back and forth, cycles 18-19, 21 nudges; the blocks at the walls never got one)
            NUDGE_FAILS.append((float(prefer[0]), float(prefer[1])))
            if nudged_from is not None:
                NUDGE_FAILS.append(nudged_from)
            near = [p for p in parts if math.dist(p["c"], prefer) < 0.03]
            if near:
                NUDGE_FAILS.append((float(near[0]["c"][0]), float(near[0]["c"][1])))
            print("   the nudge didn't make it pickable: a different block next")
        if ranked:
            if prefer is not None:  # the block just nudged into a pickable spot goes first (Yubo: it moved on to
                near = [p for p in ranked if math.dist(p["c"], prefer) < 0.025]  # another block after nudging)
                if near:
                    ranked = [near[0]] + [p for p in ranked if p is not near[0]]
                    print(f"   the nudged block first: ({near[0]['c'][0]:.3f}, {near[0]['c'][1]:.3f})")
            return ranked, ref
        if k == max_nudges:
            break
        todo = [p for p in parts if p.get("why") in ("blocked", "merged")]
        st = cell.state()
        R = rot(st["tcp_pose"][3:7])
        plan = plan_nudge(runner, todo, prefer, float(st["position"][5]), math.atan2(R[1, 0], R[0, 0]))
        if plan is None:
            # staged run 4 (12-13): a blue nudged once while it touched a black (NUDGE_FAILS: no more nudges this run)
            # ended up blocked by the WALLS only (a long grip's open fingers span ~+-9 cm), and the run stopped with
            # it in the bin; a fresh run nudged it 2 cm toward the middle and it was pickable. So, when nothing else
            # can be nudged: one more nudge of a block only the walls block, once per spot per run (start and aim
            # are remembered, so it can't drag back and forth)
            # dress rehearsal (12-13): the run ended with 4 blocks left - 2 in cam1's keep-out (never reachable) and 2
            # blacks blocked by NEIGHBOURS (one next to a keep-out block, which can't move), each nudged once already.
            # A judge's random layout puts blocks there: neighbour-blocked ones get the same one last nudge (toward
            # the middle, so away from an unmovable neighbour); still never for cam1's keep-out or failed grips
            last = [p for p in todo if p.get("by") in ("walls", "neighbours")
                    and not any(math.dist(p["c"], f) < 0.02 for f in LAST_RESORT)]
            if last:
                plan = plan_nudge(runner, last, None, float(st["position"][5]), math.atan2(R[1, 0], R[0, 0]),
                                  ignore_fails=True)
                if plan is not None:
                    LAST_RESORT.extend([tuple(float(v) for v in plan[0]["c"]), tuple(float(v) for v in plan[4])])
                    print(f"   last resort: {plan[0].get('by')} block ({plan[0]['c'][0]:.3f}, {plan[0]['c'][1]:.3f}), "
                          "nudged before this run: one more nudge toward the middle")
        if plan is None:
            print(f"   no {colour} block the closed claw can nudge")
            break
        print(f"   nothing pickable: nudge {k + 1}/{max_nudges}")
        STATS["nudge"] += 1
        try:
            _t_n = time.time()
            ok = nudge(cell, runner, stop, plan)
            CYCLE_T["phases"]["nudge"] = CYCLE_T["phases"].get("nudge", 0.0) + time.time() - _t_n
            CYCLE_T["phases"]["survey"] = CYCLE_T["phases"].get("survey", 0.0) - (time.time() - _t_n)
        except ValueError as e:  # a guarded move refused it (walls): nothing moved; another block next
            print(f"   nudge refused before moving ({str(e)[:90]}): another block")
            ok = False
        if not ok:
            NUDGE_FAILS.append(tuple(float(v) for v in plan[0]["c"]))  # felt nothing / refused: another block next
            continue
        prefer = plan[4]
        nudged_from = (float(plan[0]["c"][0]), float(plan[0]["c"][1]))
        ref = empty_reference(cell, runner, stop)
    return [], ref


def pick_rim_flip(cell, runner, stop, args, n: int) -> bool:
    """Survey -> hover over a <colour> block -> grasp across its short side (checked) -> rim-ledge flip on the near
    wall -> photo of the landing spot. With --auto nothing waits for Enter."""
    print(f"\n===== pick + rim flip {n} ({args.colour}) =====")
    ask(f"S1) survey the bin and hover over a {args.colour} block")
    global GRIP
    GRIP = args.grip  # reset each cycle (try 2 may switch sides)
    empty_ref = empty_reference(cell, runner, stop)
    tcp_over_underside = None
    for attempt in (1, 2):
        ranked, empty_ref = find_pickable(cell, runner, stop, args.colour, empty_ref, args.nudges)
        if not ranked:
            print(f"   no pickable {args.colour} block (try {attempt})")
            return False
        cand = ranked[0]
        print(f"   target: {args.colour} block at ({cand['c'][0]:.3f}, {cand['c'][1]:.3f}) -> hover")
        hover_over(cell, runner, stop, cand["c"], args.colour)
        try:
            _, tcp_over_underside, ref = grasp_and_lift(cell, runner, stop, args.colour, expect=cand)
            break
        except RuntimeError as e:
            retryable(cell, stop, e)
            print(f"   pick try {attempt} failed: {e}")
            if attempt == 2 or "clears the walls" in str(e) or "descent stopped" in str(e):
                return False
            if args.grip == "auto" and LAST_SIDE:
                GRIP = "long" if LAST_SIDE == "short" else "short"
                print(f"   looking again for a second try, gripping the other way ({GRIP} grip)")
            else:
                print("   looking again for a second try")
            empty_ref = empty_reference(cell, runner, stop)
    return rim_flip_held(cell, runner, stop, args, args.colour, tcp_over_underside, ref, empty_ref)


def rim_flip_held(cell, runner, stop, args, colour: str, tcp_over_underside: float, ref, empty_ref: bytes) -> bool:
    """The held block over a wall's rim (a free landing spot), let go, jaws checked, landing photographed."""
    global LAST_ALONG, LAST_WALL
    choice = choose_rim(RIM_WALL, runner._target_xyz)
    if choice is None:
        tx, ty = float(runner._target_xyz[0]), float(runner._target_xyz[1])
        print(f"   setting it back down where it was ({tx:.3f}, {ty:.3f}) instead")
        st = cell.state()
        q = st["tcp_pose"][3:7]
        z_set = float(runner.floor.z_at(tx, ty)) + tcp_over_underside + 0.008
        transit = runner._effective_transit_z_m()
        pre = runner.preopen_actual_mm(colour)
        move_l(runner, [tx, ty, transit], q, stop, check_walls=True, opening_mm=pre, label="putback:above")
        move_l(runner, [tx, ty, z_set + 0.03], q, stop, check_walls=True, opening_mm=pre, monotonic_z_dir="down",
               label="putback:down")
        move_l(runner, [tx, ty, z_set], q, stop, speed=0.01, check_walls=True, opening_mm=pre, monotonic_z_dir="down",
               label="putback:set")
        open_gripper_mm(runner, pre, stop)
        time.sleep(0.6)
        move_l(runner, [tx, ty, transit], q, stop, check_walls=True, opening_mm=pre, monotonic_z_dir="up",
               label="putback:up")
        if not release_check(cell, runner, stop, empty_ref):
            end_run(cell, STUCK_MSG, StuckBlock)
        SKIPPED.append((tx, ty))
        return False
    wall, along = choice
    LAST_WALL, LAST_ALONG = wall, along
    # the WTN 4 is smaller across the wall than the RS PRO (40.8 vs 46.5 mm): at the RS PRO's 8 mm it lay 12 mm on
    # the rim instead of 15 and fell straight in, unflipped (Yubo 06:37). Its own setting puts it further out.
    rim_in = float(getattr(args, "rim_inside_beige", 0.003)) if colour == "beige" else float(args.rim_inside)
    (bx, by), wall_theta, _ = rim_spot(rim_in, wall, along)
    theta = rim_yaw(cell, wall_theta)
    q = vertical_quat_tool_x(theta)
    rim_z = float(runner.floor.source_bin.wall_top_z_m)
    tcp_release = rim_z + args.rim_above + tcp_over_underside
    print(f"   held with the TCP {tcp_over_underside * 1000:.1f} mm above the block's underside -> release TCP z "
          f"{tcp_release:.4f} (underside {args.rim_above * 1000:.0f} mm over the rim), block centre "
          f"({bx:.4f}, {by:.4f}), {rim_in * 1000:.0f} mm inside the {wall} wall's rim edge")
    for label, xyz, mono, spd in (("R1) high above the rim spot, claw along the wall", [bx, by, 0.30], None, None),
                                  ("R2) down to 3 cm above the release height", [bx, by, tcp_release + 0.03], "down", None),
                                  ("R3) slowly down to the release height", [bx, by, tcp_release], "down", 0.01)):
        ask(f"{label}: tcp {[round(v, 4) for v in xyz]}")
        move_l(runner, [float(v) for v in xyz], q, stop, speed=spd, check_walls=False, check_platform=False,
                            monotonic_z_dir=mono, label=f"rim:{label[:2]}")
    if not held_now(cell, runner, colour, ref, "before_release"):
        end_run(cell, "the block is no longer in the gripper before its release over the rim: not releasing")
    ask("R4) OPEN over the rim")
    open_to_release(runner, stop)
    time.sleep(1.2)
    ask("R5) straight up")
    move_l(runner, [bx, by, 0.30], q, stop, check_walls=False, check_platform=False, monotonic_z_dir="up",
                        label="rim:up")
    if not release_check(cell, runner, stop, empty_ref):
        end_run(cell, STUCK_MSG, StuckBlock)
    tgt_xyz = getattr(runner, "_target_xyz", None)
    if tgt_xyz is not None:
        clear_det_vetoes(tgt_xyz[:2], radius_m=0.040)
    spot_land, _, inward_land = rim_spot(0.0, wall, along)
    clear_det_vetoes(spot_land + inward_land * LANDING_IN_M, radius_m=0.050)
    photo_landing(cell, runner, stop, "pickrim_result")
    return True  # stays over the bin: the next cycle starts there (no trip to the old staging pad)


def kit_until_empty(cell, runner, stop, args) -> int:
    """--mode kit --repeat 0: kit cycles until the bin is empty; 3 failed cycles in a row end it. A stop of any kind
    (RunAborted, or a halt a cycle reported as a plain failure) ends it at once: never resumed by itself."""
    fails, n = 0, 0
    while n < 60:
        n += 1
        res = kit_cycle(cell, runner, stop, args, n)
        print(f"   cycle {n} took {cycle_times()}")
        det_s = ""
        if DETECTOR["path"] or DET_STATS["calls"]:
            det_s = (f" | det calls {DET_STATS['calls']}, dets {DET_STATS['detections']}, "
                     f"phantoms {DET_STATS['phantoms']}, vetoes {DET_STATS['vetoes']}")
        print(f"   so far: kit {STATS['kit']}, reject {STATS['reject']}, flips {STATS['flip']}, "
              f"set apart {STATS['isolate']}, nudges {STATS['nudge']}{det_s}")
        if getattr(cell, "halted", None) or stop.is_set():
            print(f"\nstopping: {getattr(cell, 'halted', None) or 'stop requested'}")
            return 1
        if res == "empty":
            print("\nDONE: the bin is empty - every block classified")
            return 0
        if res == "cam1":
            print(f"\nDONE: {CAM1_LEFT} block(s) left within {CAM1_WALL_M * 100:.0f} cm of the near wall (cam1 "
                  "keep-out): move them toward the middle by hand to go on")
            return 1
        fails = 0 if res else fails + 1
        if fails >= 3:
            print(f"\nstopping: 3 cycles in a row failed ({IN_BIN_COUNT} block(s) still in the bin)")
            return 1
    print("\nstopping: 60 cycles")
    return 1


def main() -> int:
    global AUTO
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("plan", "empty", "block", "pick", "rim", "pickrim", "kit", "capture", "snap"), default="plan")
    ap.add_argument("--label", default=None, help="capture mode: e.g. blue_good_2_open, black_defect_3_open")
    ap.add_argument("--capture-dz", type=float, default=0.0, help="capture mode: close-ups with the camera this much "
                    "LOWER than the usual hover (m, -0.08..0, e.g. -0.07), saved apart in data/inspector/live_low/")
    ap.add_argument("--rim-wall", choices=("near", "east", "west"), default="near",
                    help="rim modes: which wall of the grey bin to flip over (east/west land it in the pick zone)")
    ap.add_argument("--rim-inside", type=float, default=0.008, help="rim mode: block centre this far inside the rim edge, m")
    ap.add_argument("--rim-above", type=float, default=0.005, help="rim mode: block underside this far above the rim, m")
    ap.add_argument("--rim-inside-beige", type=float, default=0.003, help="rim flips of a beige (WTN 4, smaller): its "
                    "centre this far inside the rim edge, m (8 mm, the RS PRO's, left it falling in unflipped)")
    ap.add_argument("--colour", default="blue", help="pick mode: the colour to pick from the bin")
    ap.add_argument("--tilt", type=float, default=90.0)
    ap.add_argument("--push-height", type=float, default=0.04, help="fingertips above the pad while pushing, m")
    ap.add_argument("--speed", type=float, default=0.04, help="move_l speed, m/s")
    ap.add_argument("--auto", action="store_true", help="no Enter between moves; only the block hand-over waits")
    ap.add_argument("--repeat", type=int, default=1, help="cycles; kit mode: 0 = until the bin is empty")
    ap.add_argument("--grasp-lower", type=float, default=None, help="tips this much (m) under #34's mid-block grasp "
                    "height (default 0.001)")
    ap.add_argument("--grip", choices=("auto", "short", "long"), default="long",
                    help="long (default): fingers on the block's ends only, a block where that can't fit is nudged; "
                    "the short grip (fingers on the notched long sides) slipped out every time live (05:00-05:33, 6/6). "
                    "auto: long, else short. Beige (square) either way.")
    ap.add_argument("--squeeze", type=float, default=20.0, help="close target this many mm inside the block's width")
    ap.add_argument("--grip-force", type=float, default=50.0, help="gripper force, N (long grip)")
    ap.add_argument("--fast", action="store_true", help="kit: free-space move_l at --fast-speed (only where the tips stay "
                    ">= 3 cm above the bin's / boxes' rims at both ends), the grasp descent fast down to 4.5 cm over "
                    "the floor then guarded as before, move_j at 0.25 rad/s. Contact moves unchanged. Off by default: "
                    "Yubo's review (stub dry run, stopping distance, hold check, staged runs) before a live run.")
    ap.add_argument("--fast-speed", type=float, default=0.15, help="--fast free-space move_l speed, m/s (max 0.15)")
    ap.add_argument("--fast-descent", type=float, default=None, metavar="TIPS_M",
                    help="with --fast: the grasp descent at --fast-speed down to the tips TIPS_M over the floor, then "
                    "guarded. Off by default: below the rim it needs the measured VERTICAL stopping distance (Devin, "
                    "10:30): TIPS_M >= stop + 2 cm + 12 mm (a block on another)")
    ap.add_argument("--detector", default=None, help="kit / snap: our trained block detector (YOLO-seg .pt, det/) for the "
                    "overhead survey photo: outlines + colour + side up in one pass (exam piles: 12-14 of 14 found vs "
                    "3-13). Close-ups keep FastSAM. Off by default.")
    ap.add_argument("--cam1", action="store_true", help="kit mode: a block lying closed side up is picked and shown to "
                    "cam1 (forgis/cam1_inspect.py, Yubo) instead of rim-flipped; a cam1 pass is kitted, a cam1 defect is "
                    "rim-flipped for cam2 to judge (cam1 never rejects on its own); touching blocks it can't "
                    "judge are nudged apart, not set down. Falls back to rim flips while cam1 has no model.")
    ap.add_argument("--cam1-speed", type=float, default=0.10, help="cam1 trip joint speed, rad/s (reviewed cap 0.15)")
    ap.add_argument("--inspector-model", default=None, help="kit / capture: forgis.defect model file. Default "
                    "data/inspector/model_live.json if it exists (refit 2026-12-13 with Yubo's capture-mode shots, framed as "
                    "the bench's hover frames blocks: today's falsely rejected good blocks pass, the caught defects still "
                    "caught), else the team's data/inspector/model.json. '' = the team's")
    ap.add_argument("--fast-inbin", type=float, default=None, metavar="M_PER_S",
                    help=f"with --fast: default-speed (non-contact) move_l legs under the rims at this speed (max "
                         f"{FAST_INBIN_MAX}); contact moves and the guarded descent unchanged. Off by default")
    ap.add_argument("--no-low-approach", action="store_true",
                    help="turn the claw to the grasp angle up at the transit height (the old route), never at hover height")
    ap.add_argument("--black-metal-gate", action="store_true",
                    help="kit mode: also REJECT a black open face with excess metal in a clamp cell (a missing screw, "
                         "black 1); offline 5/5 black 1, 0/38 good blacks - opt-in until validated live")
    ap.add_argument("--kit-margin", type=float, default=1.0, help="kit mode: KIT only with every inspector score "
                    "under this x tau, else a second look; still borderline -> REJECT. Default 1.0 = the inspector's own "
                    "line (0.85 rejected a good blue, 07:40)")
    ap.add_argument("--squeeze-short", type=float, default=28.0, help="short grip: close this many mm inside the block")
    ap.add_argument("--grip-force-short", type=float, default=60.0, help="short grip: gripper force, N")
    ap.add_argument("--reconnect-s", type=float, default=180.0,
                    help="ride out Wi-Fi drops / timeouts for this long (s) before giving up")
    ap.add_argument("--cam1-wall", type=float, default=0.07,
                    help="no low move within this many m of the bin's near wall at x >= 0.17 (cam1's stack; 0: off)")
    ap.add_argument("--nudges", type=int, default=3, help="press-and-drag nudges toward the middle when nothing is pickable")
    ap.add_argument("--wall-model", choices=("runner", "height"), default="runner",
                    help="runner: #34's check (Yubo's, floor-level bin box at every height); height: each gripper part "
                         "vs the bin's measured wall at its height + --outer-reach (operator option)")
    ap.add_argument("--outer-reach", type=float, default=0.045,
                    help="height model: the widest part past the tips' gap, m (measured: 23 cm across fully open -> 0.045)")
    ap.add_argument("--no-fastsam", action="store_true", help="find blocks by colour thresholds only (no FastSAM)")
    ap.add_argument("--air-margin", type=float, default=None,
                    help="m of air the wall check keeps round the gripper's parts under the bin rim (runner default "
                         "0.020; the outer-finger reach 64 mm and the floor-level wall box are conservative too)")
    ap.add_argument("--run-status", action="store_true",
                    help="write <10 s ~/.forgis/run_status.json heartbeats (FORGIS_RUN_STATUS) for the cell monitor interlock (off by default)")
    args = ap.parse_args()
    AUTO = args.auto
    global RIM_WALL
    RIM_WALL = args.rim_wall
    if not math.isfinite(args.cam1_wall) or args.cam1_wall < 0:
        print("not moving: --cam1-wall must be a finite number >= 0 (0 turns cam1's keep-out off)")
        return 1
    if args.cam1_wall > 0 and args.mode in ("empty", "block", "pick"):
        print(f"not moving: --mode {args.mode} (the tilt flip) puts the upper arm in cam1's keep-out margin; "
              "use --mode kit/pickrim/rim (or --cam1-wall 0)")
        return 1

    from cell_api import Cell
    load_dotenv(REPO / ".env")
    # quick calls answered within 15 s, moves within 60 s (cell_api's 600 s would hang 10 min on a lost answer)
    cell = ResilientCell(Cell(os.environ["CELL_HOST"], os.environ["CELL_TOKEN"], port=int(os.environ.get("CELL_PORT", 5560)),
                              timeout_s=15.0, move_timeout_s=60.0), budget_s=args.reconnect_s)
    # flip_tilt_deg / staging_pad_height_m / pad_overhang_clear only exist on #37's branch: pass what this checkout takes
    rkw = _kw_ok(FallbackPolicyRunner.__init__, dict(flip_tilt_deg=args.tilt, staging_pad_height_m=0.0,
                                                     pad_overhang_clear=False, move_l_speed=args.speed))
    runner = FallbackPolicyRunner(cell=cell, dry_run_motions=False, **rkw)
    if args.mode in ("kit", "capture", "pickrim") and not hasattr(runner, "safe_release_z_m"):
        print(f"not moving: {WT} is an old checkout (no #34 release / safety code). Run from wt_pick: "
              "cd .../scratchpad/wt_pick && FLIP_WT=$PWD ...")
        return 1
    global GRASP_LOWER_M, GRIP, SQUEEZE_MM, GRIP_FORCE_N
    GRIP, SQUEEZE_MM, GRIP_FORCE_N = args.grip, float(args.squeeze), float(args.grip_force)
    globals()["KIT_MARGIN"] = float(args.kit_margin)
    if getattr(args, "no_low_approach", False):
        LOW_APPROACH["on"] = False
    if getattr(args, "black_metal_gate", False):
        BLACK_GATE["on"] = True
        print("black metal check ON: a black open face with excess metal in a clamp cell (missing screw) -> REJECT")
    CAM1["on"], CAM1["speed"] = bool(args.cam1), min(0.15, float(args.cam1_speed))
    if args.fast:
        FAST["on"], FAST["lin"] = True, min(0.15, float(args.fast_speed))
        if args.fast_descent is not None:
            FAST["descent"], FAST["pre_tips_m"] = True, max(0.04, float(args.fast_descent))
        if getattr(args, "fast_inbin", None):
            FAST["inbin"] = min(FAST_INBIN_MAX, max(0.01, float(args.fast_inbin)))
            print(f"--fast-inbin: non-contact move_l legs under the rims at {FAST['inbin']:.2f} m/s (contact moves and "
                  "the guarded descent keep their own speeds)")
        FAST["ik_speed"] = runner.move_j_speed  # the IK fallback inside move_l keeps it (_ik_speed)
        runner.move_j_speed = 0.25
        FAST["log"] = []  # every move, checked after the run (fast_log_report)
        print(f"--fast: free-space move_l {FAST['lin']:.2f} m/s (tips >= {FAST['clear_m'] * 100:.0f} cm over the rims), "
              f"move_j {runner.move_j_speed:.2f} rad/s - review build")
    if args.detector:
        det_path = str(Path(args.detector).resolve())
        ok_det, why_det = check_detector_ready(det_path)
        if ok_det:
            DETECTOR["path"] = det_path
            print(f"block detector: {DETECTOR['path']} (overhead survey photos)")
        else:
            DET_STATS["errors"] += 1
            DETECTOR["path"] = None
            print(f"   !! block detector disabled ({why_det}): FastSAM + colour rules instead")
    im = args.inspector_model
    if im is None:
        live = REPO / "data" / "inspector" / "model_live.json"
        im = str(live) if live.exists() else ""
    if im:
        os.environ["FORGIS_DEFECT_MODEL"] = im  # forgis.defect reads it on (re)load
        print(f"inspector model: {im}")
    global SQUEEZE_SHORT_MM, GRIP_FORCE_SHORT_N
    SQUEEZE_SHORT_MM, GRIP_FORCE_SHORT_N = float(args.squeeze_short), float(args.grip_force_short)
    if args.grasp_lower is not None:
        GRASP_LOWER_M = float(args.grasp_lower)
    global USE_FASTSAM
    USE_FASTSAM = not args.no_fastsam
    if args.wall_model == "height":
        global OUTER_REACH_M
        OUTER_REACH_M = float(args.outer_reach)
        runner._orig_wall_check = runner.check_bin_wall_clearance
        runner.check_bin_wall_clearance = lambda *a, **k: height_aware_clearance(runner, *a, **k)
        print(f"wall model: height-aware (bin wall at each part's height, outer fingers {OUTER_REACH_M * 1000:.0f} mm) "
              "- operator option")
    global CAM1_WALL_M
    CAM1_WALL_M = float(args.cam1_wall)
    add_cam1_keep_out(runner)
    print(f"cam1 keep-out: no low move within {CAM1_WALL_M * 100:.0f} cm of the near wall at x >= {CAM1_X_MIN_M}"
          if CAM1_WALL_M > 0 else "cam1 keep-out: OFF (--cam1-wall 0)")
    if CAM1_WALL_M > 0 and args.mode == "rim" and args.rim_wall == "near":
        print("not moving: the near wall's rim is in cam1's keep-out; use --rim-wall east or west (or --cam1-wall 0)")
        return 1
    if args.air_margin is not None:
        print(f"wall check air margin {runner.finger_pad_margin_m * 1000:.0f} -> {args.air_margin * 1000:.0f} mm (operator)")
        runner.finger_pad_margin_m = float(args.air_margin)
    print(f"forgis from {WT} ({', '.join(f'{k}={v}' for k, v in rkw.items())})")
    stop = threading.Event()
    cell.start_watch()
    st = cell.state()
    print(f"arm mode {st['mode']}, jogging {cell.jog_status().get('on')}")
    if args.mode not in ("rim", "pickrim", "kit", "capture", "snap"):  # the tilt flip (#37's planner)
        poses = json.loads((WT / "config" / "poses.json").read_text())
        q_stage = [math.radians(v) for v in poses["staging_above"]["joints_deg"]]
        from forgis import fk
        T = fk.fk(q_stage)
        wps = runner.plan_tilt_release_flip([*T[:3, 3].tolist(), *quat_from_R(T[:3, :3])], q_start=q_stage,
                                            require_fk=True)
        print(f"plan from staging_above, tilt {args.tilt:g} deg, flat pad (all links checked):")
        show(wps)
        if args.mode == "plan":
            return 0
    if st["mode"] != "ready" or cell.jog_status().get("on"):
        print("not moving: the arm must be 'ready' with jogging off")
        return 1
    global RUN_STATUS
    hb = None
    exit_reason, exit_state = "stopped", "stopped"
    try:
        if args.mode in ("pick", "pickrim", "kit", "capture", "snap"):
            err = runner._require_live_calibration()
            if err:
                print(f"not moving: {err}")
                return 1
        rs_cls = _load_run_status_cls() if args.run_status else None
        if rs_cls is not None:
            hb = rs_cls(runner="pickrim_bench", mode=args.mode, phase="starting", cycle=0, enabled=True)
            hb.start()
            RUN_STATUS = hb
        if args.mode == "kit" and args.repeat == 0:  # until the bin is empty
            rc = kit_until_empty(cell, runner, stop, args)
            if rc == 0:
                exit_reason, exit_state = "done", "done"
            return rc
        if args.mode == "capture":
            ok_cap = capture_block(cell, runner, stop, args)
            if ok_cap:
                exit_reason, exit_state = "done", "done"
            return 0 if ok_cap else 1
        if args.mode == "snap":
            ok_snap = snap_bin(cell, runner, stop, args)
            if ok_snap:
                exit_reason, exit_state = "done", "done"
            return 0 if ok_snap else 1
        for n in range(1, args.repeat + 1):
            if hb is not None:
                hb.update(phase=args.mode, cycle=n)
            ok = (kit_cycle(cell, runner, stop, args, n) if args.mode == "kit"
                  else pick_rim_flip(cell, runner, stop, args, n) if args.mode == "pickrim"
                  else pick_and_flip(cell, runner, stop, args, n) if args.mode == "pick"
                  else rim_flip(cell, runner, stop, args, n) if args.mode == "rim" else one_flip(cell, runner, stop, args, n))
            if getattr(cell, "halted", None) or stop.is_set():
                exit_reason = f"aborted: {getattr(cell, 'halted', None) or 'stop requested'}"
                print(f"aborted ({getattr(cell, 'halted', None) or 'stop requested'}): the arm stays where it is "
                      "(jog_home.py h lifts first, then goes home)")
                return 1
            if ok == "cam1":
                exit_reason, exit_state = "cam1_keep_out", "done"
                print(f"\nDONE: {CAM1_LEFT} block(s) left within {CAM1_WALL_M * 100:.0f} cm of the near wall (cam1 "
                      "keep-out): move them toward the middle by hand to go on")
                return 1
            if not ok:
                exit_reason = "cycle_aborted"
                print("aborted: the arm stays where it is (jog_home.py h lifts first, then goes home)")
                return 1
        exit_reason, exit_state = "done", "done"
        return 0
    except KeyboardInterrupt:
        exit_reason, exit_state = "ctrl_c", "stopped"
        print("\nCtrl-C: STOP:", cell.stop_once())
        return 1
    except RunAborted as e:  # a stop / E-stop / protective stop / lost cell: nothing moves again in this run
        exit_reason, exit_state = f"aborted: {e}", "stopped"
        print(f"\nRUN ABORTED: {e}  | stop(): {cell.stop_once()}\nthe arm stays where it is; restart the run once the "
              "cell is safe (jog_home.py h lifts first, then goes home)")
        return 1
    except Exception as e:  # a refused or guarded move: report, stop, stay put
        exit_reason, exit_state = f"{type(e).__name__}: {e}", "error"
        print(f"\nSTOPPED: {type(e).__name__}: {e}  | stop(): {cell.stop_once()}")
        return 1
    finally:
        RUN_STATUS = None
        if hb is not None:
            hb.stop(reason=exit_reason, state=exit_state)
        if FAST["on"]:
            fast_log_report(runner)


def fast_log_report(runner) -> None:
    """--fast: every move of the run (speed, start, end) to OUT/fast_moves_<time>.json, and Yubo's after-run check:
    the lowest fingertips (and held block) of the fast move_l legs against the threshold; none below it."""
    from forgis import tool as _T
    log = FAST["log"] or []
    ref = max(float(runner.floor.source_bin.wall_top_z_m), FAST["rim_ref_m"])
    thr = ref + FAST["clear_m"]
    fast = [m for m in log if m["kind"] == "move_l" and m.get("speed") == FAST["lin"] and m.get("start")
            and m.get("label") != "fast:pre-descent"]
    lows = [min(float(m["start"][2]), float(m["end"][2])) - _T.FINGERTIP_BELOW_TCP_M - FAST["held_m"] for m in fast]
    bad = [m for m, lo in zip(fast, lows) if lo < thr - 1e-4]
    pre = [m for m in log if m.get("label") == "fast:pre-descent"]
    inbin = [m for m in log if m["kind"] == "move_l" and FAST["inbin"] and m.get("speed") == FAST["inbin"]]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"fast_moves_{time.strftime('%H%M%S')}.json"
    f.write_text(json.dumps(log, default=float))
    print(f"\n--fast check: {len(log)} moves logged -> {f}")
    print(f"  fast move_l legs {len(fast)}: lowest tips (held block incl.) {min(lows, default=float('nan')) - ref:.3f} m over "
          f"the reference rim {ref:.3f} (rule >= {FAST['clear_m']:.3f}); below the rule: {len(bad)}{' -> FAIL' if bad else ' -> PASS'}"
          + (f" -> {[m.get('label') for m in bad]}" if bad else " (none)"))
    print(f"  fast grasp descents: {len(pre)} ({'--fast-descent on' if FAST['descent'] else 'off'}); "
          f"move_j at {runner.move_j_speed} rad/s")
    if FAST["inbin"]:
        print(f"  in-bin non-contact move_l legs at {FAST['inbin']} m/s (--fast-inbin): {len(inbin)}")


if __name__ == "__main__":
    sys.exit(main())
