"""STOP and the (allow_motion-gated) motion actions.

stop(): touches STOP_LATCH (a local file, in a thread, waiting 50 ms at most),
then calls control_cell.stop() — no lock, no queue, no waiting on anything —
then (optionally) freedrive(False), then servo_stop()/gripper_stop()/stop()
best effort. Motion actions run in a worker thread; the busy lock covers only
the flag, never a motion call.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from forgis.monitor.hub import to_jsonable

ACTIONS = ("go_home", "goto_pose", "gripper_open", "gripper_close",
           "freedrive_on", "freedrive_off", "recover")
# cell commands that move something: an action sends none of them once STOP was pressed
MOTION_COMMANDS = frozenset({"move_j", "move_l", "move_c", "gripper_open", "gripper_close",
                             "gripper_move", "freedrive", "recover", "enable",
                             "servo_start", "servo", "jog_start"})

# Pause-after-cycle latch & cross-process run status (matching STOP_LATCH conventions)
_DEFAULT_PAUSE_LATCH = Path.home() / ".forgis" / "pause_after_cycle"
PAUSE_LATCH = Path(os.environ.get("FORGIS_PAUSE_LATCH") or _DEFAULT_PAUSE_LATCH)
_INITIAL_PAUSE_LATCH = PAUSE_LATCH

_DEFAULT_RUN_STATUS = Path.home() / ".forgis" / "run_status.json"
RUN_STATUS_PATH = Path(os.environ.get("FORGIS_RUN_STATUS") or _DEFAULT_RUN_STATUS)
_INITIAL_RUN_STATUS = RUN_STATUS_PATH
RUN_STATUS_STALE_S = 10.0


def valid_poses() -> tuple[str, ...]:
    """Named poses defined in config/poses.json (excluding metadata keys starting with '_')."""
    try:
        from forgis.cell import POSES
        data = json.loads(Path(POSES).read_text(encoding="utf-8"))
        names = tuple(k for k in data if isinstance(k, str) and not k.startswith("_")
                      and isinstance(data[k], dict) and "joints_deg" in data[k])
        return names or ("home",)
    except Exception:  # noqa: BLE001
        return ("home",)


def _pause_latch_path() -> tuple[Path, bool]:
    """Return (pause_latch_path, is_overridden_from_default)."""
    if PAUSE_LATCH != _INITIAL_PAUSE_LATCH:
        return PAUSE_LATCH, True
    env = os.environ.get("FORGIS_PAUSE_LATCH")
    if env:
        return Path(env), True
    return PAUSE_LATCH, PAUSE_LATCH != _DEFAULT_PAUSE_LATCH


def _run_status_path() -> Path:
    if RUN_STATUS_PATH != _INITIAL_RUN_STATUS:
        return RUN_STATUS_PATH
    env = os.environ.get("FORGIS_RUN_STATUS")
    return Path(env) if env else RUN_STATUS_PATH


def read_run_status() -> dict:
    """Read optional local bench/orchestrator status JSON; never raises."""
    p = _run_status_path()
    try:
        raw = p.read_text(encoding="utf-8")
        mtime = p.stat().st_mtime
    except FileNotFoundError:
        return {"present": False, "stale": False, "age_s": None, "data": None, "error": None}
    except OSError as e:
        return {"present": True, "stale": True, "age_s": None, "data": None, "error": str(e)}
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("status JSON root must be an object")
    except Exception as e:  # noqa: BLE001
        return {"present": True, "stale": True, "age_s": None, "data": None, "error": f"invalid JSON: {e}"}
    ts = data.get("updated_at")
    try:
        ref_t = float(ts) if ts is not None else float(mtime)
    except (TypeError, ValueError):
        ref_t = float(mtime)
    age_s = max(0.0, time.time() - ref_t)
    return {
        "present": True,
        "stale": age_s > RUN_STATUS_STALE_S,
        "age_s": age_s,
        "data": to_jsonable(data),
        "error": None,
    }


def read_pause_state(control_cell=None, fake_paused: bool = False) -> dict:
    """Return current pause-after-cycle latch state."""
    p, overridden = _pause_latch_path()
    if getattr(control_cell, "is_fake", False) and not overridden:
        return {"paused": bool(fake_paused), "since": None, "simulated": True}
    try:
        if not p.is_file():
            return {"paused": False, "since": None, "simulated": False}
        text = p.read_text(encoding="utf-8").strip()
        try:
            since = float(text)
        except ValueError:
            since = float(p.stat().st_mtime)
        return {"paused": True, "since": since, "simulated": False}
    except OSError as e:
        return {"paused": False, "since": None, "simulated": False, "error": str(e)}


def set_pause_after_cycle(control_cell, paused: bool) -> dict:
    """Create or remove the pause-after-cycle latch file (never touches real ~/.forgis under --fake)."""
    want = bool(paused)
    p, overridden = _pause_latch_path()
    if getattr(control_cell, "is_fake", False) and not overridden:
        return {"ok": True, "paused": want, "simulated": True}
    try:
        if want:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"{time.time()!r}\n", encoding="utf-8")
        else:
            p.unlink(missing_ok=True)
        return {"ok": True, "paused": want, "simulated": False}
    except OSError as e:
        return {"ok": False, "paused": not want, "error": str(e)}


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
    if name in ("go_home", "goto_pose", "gripper_open", "gripper_close", "freedrive_on"):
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


def start_action(hub, name: str, tab=None, pose: str | None = None) -> dict:
    label = f"{name}({pose})" if name == "goto_pose" and pose else name
    who = f" by tab {str(tab)[:6]}" if tab else ""
    _log(hub, "info", f"{label} requested{who}")
    def refused(why):
        _log(hub, "warn", f"{label} refused{who}: {why}")
        return {"ok": False, "error": why}
    if not hub.allow_motion:
        return refused("motion disabled (no --allow-motion)")
    if name not in ACTIONS:
        return refused(f"unknown action {name!r}")
    if name == "goto_pose":
        poses = valid_poses()
        if not isinstance(pose, str) or pose not in poses:
            return refused(f"unknown pose {pose!r}; valid: {', '.join(poses)}")
    why = precondition(hub, name)
    if why:
        return refused(why)
    with hub._busy_lock:
        if hub._busy:
            return refused("another action is running")
        hub._busy = True
    seq = hub._stop_seq  # a STOP from now on ends this action
    threading.Thread(target=_run, args=(hub, name, seq, pose), daemon=True).start()
    _log(hub, "info", f"{label} started")
    out = {"ok": True, "started": name}
    if name == "goto_pose":
        out["pose"] = pose
    return out


def _run(hub, name, seq, pose=None):
    ok, out, err = True, None, None
    label = f"{name}({pose})" if name == "goto_pose" and pose else name
    cell = _StopGuard(hub.control_cell, hub, seq)
    hub._running_action = label
    hub._action_start = time.monotonic()
    try:
        if name == "go_home":
            from forgis.cell import go_home
            out = go_home(cell, verbose=False,
                          should_stop=lambda: hub._stop_seq != seq)
        elif name == "goto_pose":
            from forgis.cell import go_home
            out = go_home(cell, pose=pose, speed=0.1, lift=True, verbose=False,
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
        _log(hub, "info", f"{label} result: {out}")
    else:
        _log(hub, "error", f"{label} failed: {err}")
    with hub._busy_lock:
        hub._busy = False
        last = {"action": name, "ok": ok,
                "result": to_jsonable(out), "error": err,
                "t": time.time()}
        if pose is not None:
            last["pose"] = pose
        hub._last_action = last
    hub._publish()
