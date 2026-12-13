"""STOP and the (allow_motion-gated) motion actions.

stop(): touches STOP_LATCH (a local file, in a thread, waiting 50 ms at most),
then calls control_cell.stop() — no lock, no queue, no waiting on anything —
then (optionally) freedrive(False), then servo_stop()/gripper_stop()/stop()
best effort. Motion actions run in a worker thread; the busy lock covers only
the flag, never a motion call.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from forgis.monitor.hub import to_jsonable

ACTIONS = ("go_home", "gripper_open", "gripper_close",
           "freedrive_on", "freedrive_off", "recover")
# cell commands that move something: an action sends none of them once STOP was pressed
MOTION_COMMANDS = frozenset({"move_j", "move_l", "move_c", "gripper_open", "gripper_close",
                             "gripper_move", "freedrive", "recover", "enable",
                             "servo_start", "servo", "jog_start"})


class StopPressed(RuntimeError):
    """STOP was pressed while an action ran: its next motion command is not sent."""


class _StopGuard:
    """The cell as a running action sees it. Every motion command first checks that
    STOP wasn't pressed since the action started, and checks again when it returns,
    so a sequence (go_home: checks, lift, move_j) ends at the first STOP even when
    the STOP lands between two commands, where cell.stop() alone has nothing to stop."""

    def __init__(self, cell, hub, seq):
        self._cell, self._hub, self._seq = cell, hub, seq

    def _check(self, name):
        if self._hub._stop_seq != self._seq:
            raise StopPressed(f"STOP pressed: {name} not sent / sequence ended")

    def __getattr__(self, name):
        attr = getattr(self._cell, name)
        if name not in MOTION_COMMANDS:
            return attr

        def guarded(*a, **k):
            self._check(name)
            out = attr(*a, **k)
            self._check(name)
            return out
        return guarded


# touched before every real-cell STOP: a program on this computer (scripts/pickrim_bench.py / ResilientCell) sees a
# STOP pressed while the arm was idle, which the cell itself latches nowhere (its mode stays 'ready')
STOP_LATCH = Path(os.environ.get("FORGIS_STOP_LATCH") or Path.home() / ".forgis" / "stop_latch")
_INITIAL_STOP_LATCH = STOP_LATCH


def _stop_latch_path() -> Path:
    if STOP_LATCH != _INITIAL_STOP_LATCH:
        return STOP_LATCH
    env = os.environ.get("FORGIS_STOP_LATCH")
    return Path(env) if env else STOP_LATCH


def stop(control_cell, freedrive_off: bool = False) -> dict:
    results = {}
    latch, latch_err = None, []
    if not getattr(control_cell, "is_fake", False):  # a simulator's STOP must not end a live bench run
        latch_path = _stop_latch_path()

        def touch():
            try:
                latch_path.parent.mkdir(parents=True, exist_ok=True)
                latch_path.write_text(f"{time.time()!r}\n")  # exact: compared with a run's start
            except OSError as e:
                latch_err.append(str(e))

        # written before the stop (a bench between two moves sees it before its next one: a local write takes well
        # under a ms), in a thread so a stalled disk holds the stop back 50 ms at most
        try:
            latch = threading.Thread(target=touch, name="stop-latch", daemon=True)
            latch.start()
            latch.join(0.05)
        except Exception as e:  # noqa: BLE001 - no thread: the stop goes out anyway
            latch = None
            results["latch"] = f"error: {e}"
    try:
        results["stop"] = control_cell.stop()
    except Exception as e:  # noqa: BLE001
        results["stop"] = f"error: {e}"
    if freedrive_off:
        # a freedrive arm stays limp after stop(): put it back in position hold
        try:
            results["freedrive_off"] = control_cell.freedrive(False)
        except Exception as e:  # noqa: BLE001
            results["freedrive_off"] = f"error: {e}"
    for name in ("servo_stop", "gripper_stop", "stop"):
        # the second stop catches a move whose request reached the cell just after the first
        key = "stop_again" if name == "stop" else name
        try:
            results[key] = getattr(control_cell, name)()
        except Exception as e:  # noqa: BLE001 - servo may not be active; fine
            results[key] = f"error: {e}"
    if latch is not None:
        latch.join(0.5)
        if latch_err or latch.is_alive():
            results["latch"] = f"error: {latch_err[0] if latch_err else 'not written within 0.5 s'}"
    return results


def precondition(hub, name: str):
    """A refusal reason, or None, re-checked from the latest snapshot."""
    snap, _ = hub.snapshot
    if name != "freedrive_off":  # (that one only makes the arm hold: never refused for stale data)
        if not snap.get("reachable"):
            return "the cell is unreachable: " + str(snap.get("unreachable_reason"))
        if (snap.get("staleness") or {}).get("stale"):
            return "the cell's state is stale"
    st = snap.get("state") or {}
    mode, moving = st.get("mode"), st.get("moving")
    if name in ("go_home", "gripper_open", "gripper_close", "freedrive_on"):
        if mode != "ready":
            return f"the arm is {mode!r}, not 'ready'"
        if moving:
            return "the arm is moving"
    elif name == "freedrive_off":
        if mode != "freedrive":
            return f"the arm is {mode!r}, not 'freedrive'"
    elif name == "recover":
        if mode != "protective_stop":
            return f"the arm is {mode!r}, not 'protective_stop'"
    return None


def _log(hub, level, msg):
    try:
        hub.logs.add(level, "action", msg)
    except ValueError:
        pass


def start_action(hub, name: str, tab=None) -> dict:
    who = f" by tab {str(tab)[:6]}" if tab else ""
    _log(hub, "info", f"{name} requested{who}")
    def refused(why):
        _log(hub, "warn", f"{name} refused{who}: {why}")
        return {"ok": False, "error": why}
    if not hub.allow_motion:
        return refused("motion disabled (no --allow-motion)")
    if name not in ACTIONS:
        return refused(f"unknown action {name!r}")
    why = precondition(hub, name)
    if why:
        return refused(why)
    with hub._busy_lock:
        if hub._busy:
            return refused("another action is running")
        hub._busy = True
    seq = hub._stop_seq  # a STOP from now on ends this action
    threading.Thread(target=_run, args=(hub, name, seq), daemon=True).start()
    _log(hub, "info", f"{name} started")
    return {"ok": True, "started": name}


def _run(hub, name, seq):
    ok, out, err = True, None, None
    cell = _StopGuard(hub.control_cell, hub, seq)
    hub._running_action = name
    hub._action_start = time.monotonic()
    try:
        if name == "go_home":
            from forgis.cell import go_home
            out = go_home(cell, verbose=False,
                          should_stop=lambda: hub._stop_seq != seq)
        elif name == "gripper_open":
            out = cell.gripper_open()
        elif name == "gripper_close":
            out = cell.gripper_close()
        elif name == "freedrive_on":
            out = cell.freedrive(True)
        elif name == "freedrive_off":
            out = cell.freedrive(False)
        elif name == "recover":
            out = cell.recover()
    except Exception as e:  # noqa: BLE001
        ok, err = False, str(e)
    hub._running_action = None
    if ok:
        _log(hub, "info", f"{name} result: {out}")
    else:
        _log(hub, "error", f"{name} failed: {err}")
    with hub._busy_lock:
        hub._busy = False
        hub._last_action = {"action": name, "ok": ok,
                            "result": to_jsonable(out), "error": err,
                            "t": time.time()}
    hub._publish()
