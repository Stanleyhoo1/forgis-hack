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

from forgis.monitor.hub import STALE_S, to_jsonable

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
RUN_STATUS_MAX_FUTURE_S = 60.0
SNAPSHOT_STALE_S = STALE_S

POSE_MIN_TCP_Z_M = 0.24
POSE_MAX_TILT_DEG = 30.0
_INACTIVE_RUNNER_STATES = frozenset({"idle", "done", "stopped", "error"})
_FALSY_ACTIVE_STRINGS = frozenset({"false", "0", "no", "off", "inactive", "idle", "done", "stopped", "error"})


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


_VALID_POSES_CACHE_LOCK = threading.Lock()
_VALID_POSES_CACHE: tuple[tuple, tuple[str, ...]] | None = None


def _pose_fk_is_safe(joints_deg, min_z: float) -> bool:
    """Return True iff 6-joint pose (deg) satisfies TCP z >= min_z, tool tilt <= 30 deg, and zero fk.evaluate floor/table violations."""
    if not isinstance(joints_deg, (list, tuple)) or len(joints_deg) != 6:
        return False
    try:
        q = [math.radians(float(v)) for v in joints_deg]
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(x) for x in q):
        return False
    try:
        from forgis import fk
        if hasattr(fk, "evaluate"):
            try:
                ev = fk.evaluate([q])
                rows = ev.get("rows") or []
                if not rows:
                    return False
                row = rows[0]
                tcp_z = float((row.get("tcp") or [0.0, 0.0, float("nan")])[2])
                tilt_deg = float(row.get("tilt_deg", float("nan")))
                if not math.isfinite(tcp_z) or tcp_z < min_z:
                    return False
                if not math.isfinite(tilt_deg) or tilt_deg > POSE_MAX_TILT_DEG:
                    return False
                for clr, margin in (row.get("clearance") or {}).values():
                    if not (math.isfinite(float(clr)) and math.isfinite(float(margin))) or float(clr) < float(margin):
                        return False
                for v in ev.get("violations") or ():
                    vl = str(v).lower()
                    if any(tok in vl for tok in ("plane", "table", "floor", "outside its limits")):
                        return False
                return True
            except Exception:  # noqa: BLE001 - fall back to fk.fk + tool_tilt_deg if floor.json unavailable
                pass
        if hasattr(fk, "fk"):
            T = fk.fk(q)
            tcp_z = float(T[2, 3])
            if not math.isfinite(tcp_z) or tcp_z < min_z:
                return False
            if hasattr(fk, "tool_tilt_deg"):
                tilt_deg = float(fk.tool_tilt_deg(T))
                if not math.isfinite(tilt_deg) or tilt_deg > POSE_MAX_TILT_DEG:
                    return False
            return True
    except Exception:  # noqa: BLE001
        pass
    fk_z = _pose_fk_z_m(joints_deg)
    return fk_z is None or (math.isfinite(fk_z) and fk_z >= min_z)


def _stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def valid_poses() -> tuple[str, ...]:
    """Safe high named poses from config/poses.json: only 'home' or '*_above' passing TCP z >= transit_z, tilt <= 30 deg, and fk.evaluate floor clearance.

    Cached by (poses.json path/stat, floor.json path/stat, fk.evaluate identity) so 10-20 Hz snapshot builds
    never re-run FK or disk reads unless config files actually change.
    """
    global _VALID_POSES_CACHE
    try:
        from forgis.cell import POSES
        poses_path = Path(POSES)
        poses_sig = _stat_sig(poses_path)
        fk_eval_id = None
        floor_path_s = None
        floor_sig = None
        try:
            from forgis import fk
            fk_eval_id = id(getattr(fk, "evaluate", None))
            fp_attr = getattr(fk, "FLOOR_JSON", None)
            if fp_attr is not None:
                fp_path = Path(fp_attr)
                floor_path_s = str(fp_path)
                floor_sig = _stat_sig(fp_path)
        except Exception:  # noqa: BLE001
            pass
        cache_key = (str(poses_path), poses_sig, floor_path_s, floor_sig, fk_eval_id)
        with _VALID_POSES_CACHE_LOCK:
            if _VALID_POSES_CACHE is not None and _VALID_POSES_CACHE[0] == cache_key:
                return _VALID_POSES_CACHE[1]

        data = json.loads(poses_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            result: tuple[str, ...] = ()
        else:
            min_z = _min_pose_tcp_z_m()
            names: list[str] = []
            for k, entry in data.items():
                if not isinstance(k, str) or k.startswith("_"):
                    continue
                if not (k == "home" or k.endswith("_above")):
                    continue
                if not isinstance(entry, dict) or "joints_deg" not in entry:
                    continue
                if not _pose_fk_is_safe(entry["joints_deg"], min_z):
                    continue
                names.append(k)
            result = tuple(names)
        with _VALID_POSES_CACHE_LOCK:
            _VALID_POSES_CACHE = (cache_key, result)
        return result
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
    """Read optional local bench/orchestrator status JSON; never raises (including on non-UTF-8/empty/corrupt files).

    Expected `~/.forgis/run_status.json` schema (runners MUST write atomically via temp file + `os.replace`):
      - `runner` (str): runner name, e.g. `"pickrim_bench"`.
      - `stage` / `state` (str): current stage; inactive values are `idle`, `done`, `stopped`, `error`.
      - `active` (bool, optional): explicit active flag (truthy strings/ints treated conservatively as active).
      - `pause_supported` (bool, optional): must be `true` to enable cooperative pause-after-cycle.
      - `updated_at` (float, Unix epoch seconds): heartbeat timestamp; fresh when `<= 10 s` old and rejected
        (fail-closed `parse_error`) if more than `60 s` in the future.
    """
    p = _run_status_path()
    try:
        raw_bytes = p.read_bytes()
        mtime = p.stat().st_mtime
    except FileNotFoundError:
        return {
            "present": False,
            "stale": False,
            "age_s": None,
            "stale_s": None,
            "advisory": True,
            "data": None,
            "error": None,
            "parse_error": None,
        }
    except OSError as e:
        msg = str(e)
        return {
            "present": True,
            "stale": True,
            "age_s": None,
            "stale_s": None,
            "advisory": False,
            "data": None,
            "error": msg,
            "parse_error": msg,
        }
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as e:
        msg = f"invalid UTF-8: {e}"
        return {
            "present": True,
            "stale": True,
            "age_s": None,
            "stale_s": None,
            "advisory": False,
            "data": None,
            "error": msg,
            "parse_error": msg,
        }
    if not raw.strip():
        msg = "empty run_status.json"
        return {
            "present": True,
            "stale": True,
            "age_s": None,
            "stale_s": None,
            "advisory": False,
            "data": None,
            "error": msg,
            "parse_error": msg,
        }
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("status JSON root must be an object")
    except Exception as e:  # noqa: BLE001
        msg = f"invalid JSON: {e}"
        return {
            "present": True,
            "stale": True,
            "age_s": None,
            "stale_s": None,
            "advisory": False,
            "data": None,
            "error": msg,
            "parse_error": msg,
        }
    ts = data.get("updated_at")
    if ts is not None:
        if isinstance(ts, bool):
            msg = f"invalid updated_at: {ts!r}"
            return {
                "present": True,
                "stale": True,
                "age_s": None,
                "stale_s": None,
                "advisory": False,
                "data": None,
                "error": msg,
                "parse_error": msg,
            }
        try:
            ref_t = float(ts)
            if not math.isfinite(ref_t):
                raise ValueError("non-finite")
        except (TypeError, ValueError):
            msg = f"invalid updated_at: {ts!r}"
            return {
                "present": True,
                "stale": True,
                "age_s": None,
                "stale_s": None,
                "advisory": False,
                "data": None,
                "error": msg,
                "parse_error": msg,
            }
    else:
        ref_t = float(mtime)
    now_t = time.time()
    if ref_t > now_t + RUN_STATUS_MAX_FUTURE_S:
        msg = f"future updated_at (+{ref_t - now_t:.1f}s > {RUN_STATUS_MAX_FUTURE_S:.0f}s)"
        return {
            "present": True,
            "stale": True,
            "age_s": None,
            "stale_s": None,
            "advisory": False,
            "data": None,
            "error": msg,
            "parse_error": msg,
        }
    age_s = max(0.0, now_t - ref_t)
    is_stale = age_s > RUN_STATUS_STALE_S
    return {
        "present": True,
        "stale": is_stale,
        "age_s": age_s,
        "stale_s": age_s,
        "advisory": is_stale,
        "data": to_jsonable(data),
        "error": None,
        "parse_error": None,
    }


def _parse_active_flag(val) -> bool | None:
    """Strictly parse `active` field, treating truthy values ('true', '1', 1, 'running', True) conservatively as True."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return False if (math.isfinite(val) and val == 0) else True
    if isinstance(val, str):
        s = val.strip().lower()
        if not s:
            return None
        if s in _FALSY_ACTIVE_STRINGS:
            return False
        return True
    return bool(val)


def runner_supports_pause(run_status: dict | None = None) -> bool:
    """True only when a fresh run_status.json explicitly declares pause_supported: true."""
    rs = read_run_status() if run_status is None else run_status
    if not rs or not rs.get("present") or rs.get("stale") or rs.get("error") or rs.get("parse_error"):
        return False
    data = rs.get("data")
    return isinstance(data, dict) and data.get("pause_supported") is True


def active_runner_reason(run_status: dict | None = None) -> str | None:
    """Return refusal reason if run_status.json is corrupt/unreadable or reports an active external runner, else None."""
    rs = read_run_status() if run_status is None else run_status
    if not rs or not rs.get("present"):
        return None
    parse_err = rs.get("parse_error") or rs.get("error")
    if parse_err:
        return (
            f"run_status.json is unreadable/corrupt ({parse_err}): "
            "fix/remove it and stop the bench / active script first"
        )
    if rs.get("stale"):
        return None
    data = rs.get("data")
    if not isinstance(data, dict):
        return "run_status.json has invalid data: stop the bench / active script first"
    runner = str(data.get("runner") or "external runner")
    active_parsed = _parse_active_flag(data.get("active"))
    stage_raw = data.get("stage") if data.get("stage") is not None else data.get("state")
    stage_s = str(stage_raw).strip().lower() if stage_raw is not None else ""
    if active_parsed is True:
        detail = f" (stage={stage_raw})" if stage_s else ""
        return f"external runner {runner!r} is active{detail}: stop the bench / active script first"
    if active_parsed is False:
        return None
    if stage_s and stage_s not in _INACTIVE_RUNNER_STATES:
        return f"external runner {runner!r} is active (stage={stage_raw}): stop the bench / active script first"
    if not stage_s:
        return (
            f"external runner {runner!r} reported fresh status with unknown state: "
            "stop the bench / active script first"
        )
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
        raw_bytes = p.read_bytes()
        try:
            text = raw_bytes.decode("utf-8").strip()
            since = float(text)
            if not math.isfinite(since):
                raise ValueError("non-finite")
        except ValueError:  # covers UnicodeDecodeError & malformed timestamp text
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
    """The cell as a running action sees it. Every motion command checks _stop_seq before
    sending, publishes an in-flight counter so a concurrent STOP keeps re-sending cell.stop()
    until the RPC returns, and distinguishes blocked-before-send from already-in-flight."""

    def __init__(self, cell, hub, seq):
        self._cell, self._hub, self._seq = cell, hub, seq

    def _check_before(self, name):
        if self._hub._stop_seq != self._seq:
            raise StopPressed(f"STOP pressed before send: {name} not sent")

    def _check_after(self, name):
        if self._hub._stop_seq != self._seq:
            raise StopPressed(f"STOP pressed while {name} was already in flight (follow-up stop active; sequence ended)")

    def __getattr__(self, name):
        attr = getattr(self._cell, name)
        if name not in MOTION_COMMANDS:
            return attr

        def guarded(*a, **k):
            self._check_before(name)
            tag = name
            if name == "freedrive":
                is_on = bool(a[0]) if a else bool(k.get("on", True))
                tag = "freedrive_on" if is_on else "freedrive_off"
            begin = getattr(self._hub, "_begin_inflight_motion", None)
            end = getattr(self._hub, "_end_inflight_motion", None)
            call_id = begin(tag, self._seq) if callable(begin) else None
            try:
                # Re-check after publishing in-flight state so STOP either sees inflight > 0
                # or we see _stop_seq != _seq before invoking the underlying cell RPC.
                self._check_before(name)
                out = attr(*a, **k)
            finally:
                if callable(end):
                    end(call_id)
            self._check_after(name)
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
        snap_t = snap.get("t")
        try:
            snap_t_f = float(snap_t) if snap_t is not None else float("nan")
        except (TypeError, ValueError):
            snap_t_f = float("nan")
        max_snap_age = max(SNAPSHOT_STALE_S, 2.0 / max(0.1, float(getattr(hub, "state_hz", 10.0))))
        if not math.isfinite(snap_t_f) or (time.time() - snap_t_f) > max_snap_age:
            return "the monitor snapshot is stale"
        if name != "recover":  # recover (and freedrive_off) stay exempt from run_status interlock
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
            if hasattr(hub, "_action_seq"):
                hub._action_seq += 1
            notify_act = getattr(hub, "_notify_new_action", None)
            if callable(notify_act):
                notify_act()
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
