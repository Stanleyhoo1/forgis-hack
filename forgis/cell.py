"""Connecting to our cell and moving to named poses, safely.

    from forgis.cell import connect, go_home
    cell = connect()
    go_home(cell)                    # lift the tool clear of the table if it's low, then joint-move to home
    go_home(cell, dry_run=True)      # only check and print the plan

Poses are in config/poses.json (degrees). The cell's address and token come from .env (CELL_HOST, CELL_PORT,
CELL_TOKEN). Someone at the cell's emergency stop whenever this moves the arm.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from cell_api import Cell, CellError
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
POSES = ROOT / "config" / "poses.json"

MAX_JOINT_SPEED = 0.3  # rad/s: the cell's default; the cell itself refuses above 1.0
LIFT_SPEED = 0.05  # m/s for the straight lift (the cell's default tool speed)
SAFE_Z_M = 0.25  # base-frame z of the tool tip; the table top is at about z = +0.0035 m (cam2 calibration, 2026-12-12)


class MoveRefused(RuntimeError):
    """A move this module won't send: out of limits, too far, the arm not ready."""


class StopRequested(MoveRefused):
    """The caller's stop signal (should_stop) was set before the next move: nothing further was sent."""


def connect(timeout_s: float = 60.0) -> Cell:
    """A Cell for our cell, from .env."""
    load_dotenv(ROOT / ".env")
    return Cell(os.environ["CELL_HOST"], os.environ["CELL_TOKEN"], port=int(os.environ.get("CELL_PORT", 5560)),
                timeout_s=timeout_s)


def load_pose(name: str = "home") -> list[float]:
    """A named joint pose from config/poses.json, in degrees."""
    poses = json.loads(POSES.read_text(encoding="utf-8"))
    if name.startswith("_") or name not in poses:
        names = ", ".join(k for k in poses if not k.startswith("_"))
        raise KeyError(f"no pose {name!r} in {POSES}; have: {names}")
    return [float(v) for v in poses[name]["joints_deg"]]


def joints_deg(cell: Cell) -> list[float]:
    return [math.degrees(v) for v in cell.state()["position"]]


def go_home(cell: Cell | None = None, pose: str = "home", speed: float = 0.1, lift: bool = True,
            safe_z_m: float = SAFE_Z_M, max_jump_deg: float = 200.0, dry_run: bool = False,
            verbose: bool = True, should_stop=None) -> dict:
    """Move the arm to a named pose (default "home"), checked first.

    1. Refuses unless the arm is 'ready' (not in freedrive, a stop or jogging), the pose is inside the cell's live
       joint limits (capabilities()), and no joint travels more than max_jump_deg.
    2. If lift and the tool tip is below safe_z_m, first moves the tool straight up to safe_z_m (same orientation),
       so the joint move doesn't sweep the gripper across the table.
    3. Joint-moves (move_j) to the pose at `speed` rad/s.

    Returns {"from_deg", "to_deg", "final_deg", "lifted", "messages"}; raises MoveRefused before moving anything that
    fails a check, and CellError if the cell refuses or a move fails. Ctrl-C during a move stops the arm.

    should_stop: a threading.Event or a no-argument callable. It is checked before each move is sent (also between
    the lift and the joint move), and StopRequested is raised instead of sending it. Use it with your own STOP
    button: cell.stop() only ends a move that is running, so a stop that lands between two moves would otherwise
    be lost and the next move would still go out.
    """
    say = print if verbose else (lambda *a, **k: None)
    stop_set = getattr(should_stop, "is_set", should_stop)

    def check_stop(before: str) -> None:
        if stop_set is not None and stop_set():
            raise StopRequested(f"stop requested: {before} not sent")

    check_stop("anything")
    if not 0 < speed <= MAX_JOINT_SPEED:
        raise MoveRefused(f"speed must be in (0, {MAX_JOINT_SPEED}] rad/s, got {speed}")
    cell = cell or connect()
    target = load_pose(pose)
    caps, state = cell.capabilities(), cell.state()
    names = caps["joint_names"]
    if len(target) != len(names):
        raise MoveRefused(f"pose {pose!r} has {len(target)} joints, the cell has {len(names)}")
    now = [math.degrees(v) for v in state["position"]]
    lo = [math.degrees(v) for v in caps["joint_min"]]
    hi = [math.degrees(v) for v in caps["joint_max"]]
    problems = []
    for n, c, t, a, b in zip(names, now, target, lo, hi):
        flag = "" if a <= t <= b else "  OUT OF LIMITS"
        say(f"  {n:20s} {c:7.1f} -> {t:7.1f} deg   limits [{a:7.1f}, {b:7.1f}]{flag}")
        if flag:
            problems.append(f"{n} {t:g} deg outside [{a:.1f}, {b:.1f}]")
    jump = max(abs(t - c) for t, c in zip(target, now))
    if jump > max_jump_deg:
        problems.append(f"a joint travels {jump:.0f} deg (> max_jump_deg {max_jump_deg:g})")
    if state["mode"] != "ready":
        problems.append(f"the arm is {state['mode']!r}, not 'ready'" +
                        (": cell.freedrive(False) first" if state["mode"] == "freedrive" else ""))
    if problems:
        raise MoveRefused("; ".join(problems))

    tcp = list(state["tcp_pose"])
    needs_lift = lift and tcp[2] < safe_z_m
    say(f"  largest joint travel {jump:.1f} deg at {speed} rad/s; tool tip z {tcp[2]:.3f} m"
        + (f" -> lift straight up to {safe_z_m:.2f} m first" if needs_lift else ""))
    result = {"from_deg": now, "to_deg": target, "final_deg": None, "lifted": False, "messages": []}
    if dry_run:
        say("  dry run: not moving")
        return result

    try:
        if needs_lift:
            check_stop("the lift")
            msg = cell.move_l(tcp[:2] + [safe_z_m] + tcp[3:], speed=LIFT_SPEED)
            say(f"  lift: {msg}")
            result["lifted"] = True
            result["messages"].append(msg)
        check_stop("the joint move")
        msg = cell.move_j([math.radians(t) for t in target], speed=speed)
        say(f"  move_j: {msg}")
        result["messages"].append(msg)
    except KeyboardInterrupt:
        say(f"  Ctrl-C: {cell.stop()}")
        raise
    result["final_deg"] = joints_deg(cell)
    say(f"  now at {[round(v, 2) for v in result['final_deg']]} deg")
    return result


__all__ = ["Cell", "CellError", "MoveRefused", "StopRequested", "connect", "go_home", "joints_deg", "load_pose"]
