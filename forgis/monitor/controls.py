"""STOP and the (allow_motion-gated) motion actions.

stop(): touches STOP_LATCH (a local file, in a thread, waiting 50 ms at most),
then calls control_cell.stop() — no lock, no queue, no waiting on anything —
then (optionally) freedrive(False), then servo_stop()/gripper_stop()/stop()
best effort. Motion actions run in a worker thread; the busy lock covers only
the flag, never a motion call.
"""

from __future__ import annotations

import json
import math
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

POSE_MIN_TCP_Z_M = 0.24
_INACTIVE_RUNNER_STATES = frozenset({"idle", "done", "stopped", "error"})


def _min_pose_tcp_z_m() -> float:
    try:
        from forgis.tool import transit_tcp_z_from_floor_json
        return max(POSE_MIN_TCP_Z_M, float(transit_tcp_z_from_floor_json(0.25)))
    except Exception:  # noqa: BLE001
        return POSE_MIN_TCP_Z_M


def _pose_fk_z_m(joints_deg) -> float | None:
    """Return TCP z (m) from FK for a 6-joint pose in degrees, NaN if malformed, or None if FK is unavailable."""
    if not isinstance(joints_deg, (list, tuple)) or len(joints_deg) != 6:
        return float("nan")
    try:
        q = [math.radians(float(v)) for v in joints_deg]
    except (TypeError, ValueError):
        return float("nan")
    if not all(math.isfinite(x) for x in q):
        return float("nan")
    try:
        from forgis import fk
        if hasattr(fk, "fk"):
            T = fk.fk(q)
            return float(T[2, 3])
    except Exception:  # noqa: BLE001
        pass
    try:
        from forgis.monitor.kinematics import fk_tcp
        return float(fk_tcp(q)[2])
    except Exception:  # noqa: BLE001
        return None


def valid_poses() -> tuple[str, ...]:
    """Safe high named poses from config/poses.json: only 'home' or '*_above' with FK TCP z >= transit_z (>= 0.24 m)."""
    try:
        from forgis.cell import POSES
        data = json.loads(Path(POSES).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return ()
        min_z = _min_pose_tcp_z_m()
        names: list[str] = []
        for k, entry in data.items():
            if not isinstance(k, str) or k.startswith("_"):
                continue
            if not (k == "home" or k.endswith("_above")):
                continue
            if not isinstance(entry, dict) or "joints_deg" not in entry:
                continue
            fk_z = _pose_fk_z_m(entry["joints_deg"])
            if fk_z is not None and (not math.isfinite(fk_z) or fk_z < min_z):
                continue
            names.append(k)
        return tuple(names)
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


def runner_supports_pause(run_status: dict | None = None) -> bool:
    """True only when a fresh run_status.json explicitly declares pause_supported: true."""
    rs = read_run_status() if run_status is None else run_status
    if not rs or not rs.get("present") or rs.get("stale") or rs.get("error"):
        return False
    data = rs.get("data")
    return isinstance(data, dict) and data.get("pause_supported") is True


def active_runner_reason(run_status: dict | None = None) -> str | None:
    """Return refusal reason if a fresh run_status.json reports an active external runner, else None."""
    rs = read_run_status() if run_status is None else run_status
    if not rs or not rs.get("present") or rs.get("stale") or rs.get("error"):
        return None
    data = rs.get("data")
    if not isinstance(data, dict):
        return None
    runner = str(data.get("runner") or "external runner")
    active_flag = data.get("active")
    stage_raw = data.get("stage") if data.get("stage") is not None else data.get("state")
    stage_s = str(stage_raw).strip().lower() if stage_raw is not None else ""
    if active_flag is True:
        detail = f" (stage={stage_raw})" if stage_s else ""
        return f"external runner {runner!r} is active{detail}: stop the bench / active script first"
    if active_flag is False:
        return None
    if stage_s and stage_s not in _INACTIVE_RUNNER_STATES:
        return f"external runner {runner!r} is active (stage={stage_raw}): stop the bench / active script first"
    return None


def read_pause_state(control_cell=None, fake_paused: bool = False, run_status: dict | None = None) -> dict:
    """Return current pause-after-cycle latch state plus whether an active runner supports it."""
    supported = runner_supports_pause(run_status)
    p, overridden = _pause_latch_path()
    if getattr(control_cell, "is_fake", False) and not overridden:
        return {"paused": bool(fake_paused), "since": None, "simulated": True, "supported": supported}
    try:
        if not p.is_file():
            return {"paused": False, "since": None, "simulated": False, "supported": supported}
        text = p.read_text(encoding="utf-8").strip()
        try:
            since = float(text)
        except ValueError:
            since = float(p.stat().st_mtime)
        return {"paused": True, "since": since, "simulated": False, "supported": supported}
    except OSError as e:
        return {"paused": False, "since": None, "simulated": False, "supported": supported, "error": str(e)}


def set_pause_after_cycle(control_cell, paused: bool, run_status: dict | None = None) -> dict:
    """Create or remove the pause-after-cycle latch file.

    Refuses with status=409 when paused=True and no fresh runner reports pause_supported=true
    (never arms a no-op pause); clearing a stale latch (paused=False) is always allowed.
    """
    want = bool(paused)
    supported = runner_supports_pause(run_status)
    if want and not supported:
        return {
            "ok": False,
            "status": 409,
            "paused": False,
            "supported": False,
            "error": "no runner reporting pause_supported=true",
        }
    p, overridden = _pause_latch_path()
    if getattr(control_cell, "is_fake", False) and not overridden:
        return {"ok": True, "paused": want, "simulated": True, "supported": supported}
    try:
        if want:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"{time.time()!r}\n", encoding="utf-8")
        else:
            p.unlink(missing_ok=True)
        return {"ok": True, "paused": want, "simulated": False, "supported": supported}
    except OSError as e:
        return {"ok": False, "paused": not want, "supported": supported, "error": str(e)}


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
        ext = active_runner_reason()
        if ext is not None:
            return ext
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
    # Capture _stop_seq FIRST THING before any log write, pose lookup, or precondition check so a STOP
    # arriving while start_action() is still running (e.g. stalled log write) ALWAYS aborts before motion!
    seq = hub._stop_seq
    # L3: go_home ignores any untrusted pose field in the JSON body; non-pose actions carry pose=None.
    if name == "go_home":
        eff_pose: str | None = "home"
        label = "go_home(home)"
    elif name == "goto_pose":
        eff_pose = pose
        label = f"goto_pose({pose})" if pose else "goto_pose"
    else:
        eff_pose = None
        label = name
    who = f" by tab {str(tab)[:6]}" if tab else ""
    _log(hub, "info", f"{label} requested{who}")

    def refused(why, status=None):
        _log(hub, "warn", f"{label} refused{who}: {why}")
        res = {"ok": False, "error": why}
        if status is not None:
            res["status"] = status
        return res

    if hub._stop_seq != seq:
        return refused("stopped before start", status=409)
    if not hub.allow_motion:
        return refused("motion disabled (no --allow-motion)")
    if name not in ACTIONS:
        return refused(f"unknown action {name!r}")
    if name == "goto_pose":
        poses = valid_poses()
        if not isinstance(eff_pose, str) or eff_pose not in poses:
            return refused(f"unknown or disallowed pose {eff_pose!r}; valid: {', '.join(poses)}")
    why = precondition(hub, name)
    if why:
        return refused(why)
    lock = getattr(hub, "_action_lock", hub._busy_lock)
    refuse_why, refuse_status = None, None
    with lock:
        if hub._stop_seq != seq:
            refuse_why, refuse_status = "stopped before start", 409
        elif hub._busy:
            refuse_why = "another action is running"
        else:
            hub._busy = True
    if refuse_why is not None:
        return refused(refuse_why, status=refuse_status)
    threading.Thread(target=_run, args=(hub, name, seq, eff_pose), daemon=True).start()
    _log(hub, "info", f"{label} started")
    out = {"ok": True, "started": name}
    if name in ("go_home", "goto_pose"):
        out["pose"] = eff_pose
    return out


def _run(hub, name, seq, pose=None):
    ok, out, err = True, None, None
    label = f"{name}({pose})" if name in ("go_home", "goto_pose") and pose else name
    cell = _StopGuard(hub.control_cell, hub, seq)
    hub._running_action = label
    hub._action_start = time.monotonic()
    try:
        if hub._stop_seq != seq:
            raise StopPressed("stopped before start")
        if name == "go_home":
            from forgis.cell import go_home
            out = go_home(cell, pose="home", verbose=False,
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
    lock = getattr(hub, "_action_lock", hub._busy_lock)
    with lock:
        hub._busy = False
        last = {"action": name, "ok": ok,
                "result": to_jsonable(out), "error": err,
                "t": time.time()}
        if name in ("go_home", "goto_pose") and pose is not None:
            last["pose"] = pose
        hub._last_action = last
    hub._publish()
