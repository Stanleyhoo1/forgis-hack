"""CellHub: one poller per concern, fan-out to every browser via snapshots.

Threads: one state poller (~state_hz), one gripper poller (~gripper_hz), one per
camera that calls image() only while a browser is streaming that camera and the
global pause is off. Errors mark the snapshot unreachable and retry with
backoff; nothing here ever holds a lock across a cell call.
"""

from __future__ import annotations

import math
import secrets
import threading
import time
from collections import deque

from forgis.monitor import kinematics, watch
from forgis.monitor.logbook import LogBook

TEMP_WARM_C = 45.0
TEMP_HOT_C = 60.0
STALE_S = 1.0
HISTORY_HZ = 1.0
HISTORY_S = 300.0
CAMS = ("cam1", "cam2")


def to_jsonable(o):
    """Recursively convert to JSON-safe: NaN/inf -> None, numpy -> python."""
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if hasattr(o, "item"):  # numpy scalar
        return to_jsonable(o.item())
    return o


class CellHub:
    def __init__(self, state_cell, image_cell=None, control_cell=None,
                 state_hz: float = 10.0, gripper_hz: float = 2.0,
                 cam_fps: float = 1.0, allow_motion: bool = False,
                 deadman_s: float = 2.0, cams=CAMS,
                 log_dir=None, log_prefix="cell_monitor",
                 frame_client=None, frame_server_fallback_interval_s: float = 2.0,
                 inflight_stop_interval_s: float = 0.15,
                 inflight_stop_grace_s: float = 0.15,
                 inflight_stop_max_s: float = 10.0):
        self.state_cell = state_cell
        self.image_cell = image_cell or state_cell
        self.control_cell = control_cell or state_cell
        self.frame_client = frame_client
        self.frame_server_fallback_interval_s = float(frame_server_fallback_interval_s)
        self.inflight_stop_interval_s = max(0.02, float(inflight_stop_interval_s))
        self.inflight_stop_grace_s = max(0.0, float(inflight_stop_grace_s))
        self.inflight_stop_max_s = max(0.2, float(inflight_stop_max_s))
        self.logs = LogBook(log_dir=log_dir, file_prefix=log_prefix)
        self._w_cell = watch.ReachWatch("cell")
        self._w_grip_reach = watch.ReachWatch("gripper")
        self._w_state = watch.StateWatch()
        self._w_grip = watch.GripperWatch()
        self._w_cam = {c: watch.CamWatch(c) for c in cams}
        self.state_hz = state_hz
        self.gripper_hz = gripper_hz
        self.cam_fps = cam_fps
        self.allow_motion = allow_motion
        self.deadman_s = deadman_s
        self.cams = tuple(cams)
        self.cam_lease_s = max(2.5, 2.5 / cam_fps)
        self._boot_id = secrets.token_urlsafe(6)

        self._cond = threading.Condition()
        self._version = 0
        self._snapshot = {"reachable": False, "unreachable_reason": "starting"}
        self._stop = threading.Event()
        self._threads = []

        self._caps = None
        self._caps_lock = threading.Lock()
        self._last_ok = None          # last successful state() monotonic time
        self._state = None            # last raw state
        self._gripper = None
        self._gripper_err = None
        self._history = deque(maxlen=int(HISTORY_S * HISTORY_HZ))
        self._last_hist = 0.0

        self._cam_viewers = {c: {} for c in self.cams}   # viewer_id -> last poll (monotonic)
        self._cam_pause = False
        self._cam_lock = threading.Lock()
        self._cam_frame = {c: None for c in self.cams}     # jpeg bytes
        self._cam_meta = {c: {"last_t": None, "error": None, "seq": 0, "source": None} for c in self.cams}
        self._fs_warn_t = {c: None for c in self.cams}
        self._fs_last_fallback_t = {c: None for c in self.cams}
        self._overlay_cache_lock = threading.Lock()
        self._overlay_render_locks = {c: threading.Lock() for c in self.cams}
        self._overlay_cache: dict[tuple[str, str], tuple[str, bytes]] = {}

        self._busy_lock = threading.Lock()
        self._action_lock = self._busy_lock
        self._busy = False
        self._last_action = None
        self._stop_seq = 0            # bumped by every STOP: ends a running action
        self._inflight_lock = threading.Lock()
        self._inflight_motion = 0     # guarded motion RPCs currently inside control_cell
        self._inflight_cmds: list[str] = []
        self._inflight_idle = threading.Event()
        self._inflight_idle.set()
        self._inflight_stop_lock = threading.Lock()
        self._inflight_stop_thread: threading.Thread | None = None
        self._inflight_stop_deadline = 0.0
        self._running_action = None   # name of the action in flight (plain attribute, no lock)
        self._action_start = None     # monotonic time it started
        self._last_stop = None        # {"t", "reason", "results"} of the last STOP
        self._clients = 0             # connected dashboard (SSE) clients
        self._deadman_fired = None    # action-start stamp the deadman already stopped
        self._fake_pause_after_cycle = False

    # ---------- lifecycle
    def start(self):
        for target, name in (
            (self._state_loop, "state-poller"),
            (self._gripper_loop, "gripper-poller"),
            (self._deadman_loop, "deadman"),
        ) + tuple((lambda c=c: self._cam_loop(c), f"cam-{c}") for c in self.cams):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def close(self):
        self._stop.set()
        self._inflight_idle.set()
        if self.frame_client is not None and hasattr(self.frame_client, "close"):
            try:
                self.frame_client.close()
            except Exception:  # noqa: BLE001
                pass
        with self._cond:
            self._cond.notify_all()

    # ---------- pollers
    def _capabilities(self):
        with self._caps_lock:
            if self._caps is None:
                self._caps = self.state_cell.capabilities()
            return self._caps

    def _state_loop(self):
        backoff = 0.5
        period = 1.0 / max(0.1, self.state_hz)
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                try:
                    st = self.state_cell.state()
                    self._last_ok = t0
                    self._state = st
                    self._record_history(st)
                    self._publish()
                    self._log(self._w_cell.ok() + self._w_state.feed(st))
                    backoff = 0.5
                except Exception as e:  # noqa: BLE001 - any cell error -> unreachable
                    try:
                        self._publish(unreachable=str(e))
                    except Exception as pe:  # noqa: BLE001
                        try:
                            self.logs.add("error", "cell", f"state poller publish error: {pe}")
                        except Exception:  # noqa: BLE001
                            pass
                    self._log(self._w_cell.error(str(e), backoff))
                    self._stop.wait(backoff)
                    backoff = min(5.0, backoff * 2)
                    continue
            except Exception as outer_e:  # noqa: BLE001 - never let state poller thread die
                try:
                    self.logs.add("error", "cell", f"state poller unexpected error: {outer_e}")
                except Exception:  # noqa: BLE001
                    pass
                self._stop.wait(backoff)
                backoff = min(5.0, backoff * 2)
                continue
            dt = period - (time.monotonic() - t0)
            if dt > 0:
                self._stop.wait(dt)

    def _gripper_loop(self):
        backoff = 0.5
        while not self._stop.is_set():
            try:
                gs = self.state_cell.gripper_state()
                self._gripper = gs
                self._gripper_err = None
                self._log(self._w_grip_reach.ok() + self._w_grip.feed(gs))
                backoff = 0.5
            except Exception as e:  # noqa: BLE001
                self._gripper_err = str(e)
                self._log(self._w_grip_reach.error(str(e), backoff))
                time.sleep(backoff)
                backoff = min(5.0, backoff * 2)
                continue
            self._stop.wait(1.0 / max(0.1, self.gripper_hz))

    def _cam_active(self, cam):
        with self._cam_lock:
            self._prune_viewers(cam)
            return bool(self._cam_viewers[cam]) and not self._cam_pause

    def _prune_viewers(self, cam):
        # drop viewer leases older than cam_lease_s (call under _cam_lock)
        cutoff = time.monotonic() - self.cam_lease_s
        v = self._cam_viewers[cam]
        for vid in [vid for vid, t in v.items() if t < cutoff]:
            del v[vid]

    def _cam_loop(self, cam):
        period = 1.0 / max(0.05, self.cam_fps)
        next_t = 0.0                  # earliest start of the next image() call
        while not self._stop.is_set():
            if not self._cam_active(cam):
                time.sleep(0.1)
                continue
            t0 = time.monotonic()
            if t0 < next_t:           # fps cap, re-checking viewers every 0.25 s
                time.sleep(min(next_t - t0, 0.25))
                continue
            next_t = t0 + period
            try:
                source = "cell"
                if self.frame_client is not None:
                    try:
                        data = self.frame_client.image(cam)
                        source = "frame_server"
                    except Exception as fe:  # noqa: BLE001 - throttled fallback to image_cell (L2)
                        now_m = time.monotonic()
                        if self._fs_warn_t[cam] is None or (now_m - self._fs_warn_t[cam]) >= 15.0:
                            self._fs_warn_t[cam] = now_m
                            self.logs.add("warn", cam, f"frame server fallback to cell.image(): {fe}")
                        if (self._fs_last_fallback_t[cam] is not None
                                and (now_m - self._fs_last_fallback_t[cam]) < self.frame_server_fallback_interval_s):
                            self._cam_meta[cam]["error"] = str(fe)
                            continue
                        self._fs_last_fallback_t[cam] = now_m
                        data = self.image_cell.image(cam)
                else:
                    data = self.image_cell.image(cam)
                dt_s = time.monotonic() - t0
                meta = self._cam_meta[cam]
                meta["last_t"] = time.time()
                meta["error"] = None
                meta["source"] = source
                self._cam_frame[cam] = data
                meta["seq"] += 1
                self._log(self._w_cam[cam].ok(dt_s, data))
            except Exception as e:  # noqa: BLE001
                self._cam_meta[cam]["error"] = str(e)
                self._log(self._w_cam[cam].error(str(e)))
                time.sleep(0.5)

    def _deadman_loop(self):
        # an action with no dashboard connected gets stopped after deadman_s;
        # makes no cell calls except via hub.stop()
        zero_since = None
        while not self._stop.is_set():
            if self._busy and self._clients <= 0:
                start = self._action_start
                if zero_since is None:
                    # first tick with zero clients; if no client was ever
                    # connected that's ~the action's start, so the countdown
                    # covers its whole run
                    zero_since = time.monotonic()
                if (time.monotonic() - zero_since > self.deadman_s
                        and self._deadman_fired != start):
                    self._deadman_fired = start
                    try:
                        act = self._running_action or "action"
                        res = self.stop(reason="deadman: no dashboard connected")
                        self.logs.add("error", "stop",
                                      f"deadman: no dashboard for {self.deadman_s} s during "
                                      f"{act}: STOP sent -> {res.get('stop')!r}")
                    except Exception:
                        pass
            else:
                zero_since = None
            self._stop.wait(0.1)

    # ---------- snapshot
    def _record_history(self, st):
        now = time.monotonic()
        if now - self._last_hist < 1.0 / HISTORY_HZ:
            return
        self._last_hist = now
        extras = st.get("extras") or {}
        temps = [extras.get(f"joint_temperature_{i}") for i in range(6)]
        self._history.append(to_jsonable({   # NaN -> None: the init event must be valid JSON
            "t": time.time(),
            "temp": temps,
            "cur": st.get("current"),
        }))

    def _publish(self, unreachable=None):
        snap = self._build(unreachable)
        with self._cond:
            self._snapshot = snap
            self._version += 1
            self._cond.notify_all()

    def _build(self, unreachable):
        st = self._state or {}
        now = time.monotonic()
        caps = None
        if unreachable is None:
            try:
                caps = self._capabilities()
            except Exception:
                caps = self._caps

        derived = {}
        pos = st.get("position")
        if pos is not None:
            lo = caps.get("joint_min") if caps else None
            hi = caps.get("joint_max") if caps else None
            names = (caps or {}).get("joint_names") or [f"joint_{i}" for i in range(len(pos))]
            extras = st.get("extras") or {}
            tgt = st.get("target_position")
            joints = []
            for i, p in enumerate(pos):
                temp = extras.get(f"joint_temperature_{i}")
                joints.append({
                    "name": names[i] if i < len(names) else f"joint_{i}",
                    "deg": math.degrees(p),
                    "target_deg": math.degrees(tgt[i]) if tgt else None,
                    "vel": (st.get("velocity") or [None] * 6)[i],
                    "current": (st.get("current") or [None] * 6)[i],
                    "temp": temp,
                    "temp_level": ("hot" if temp and temp > TEMP_HOT_C else
                                   "warm" if temp and temp > TEMP_WARM_C else "normal"),
                    "lim_lo": math.degrees(lo[i]) if lo else None,
                    "lim_hi": math.degrees(hi[i]) if hi else None,
                })
            derived["joints"] = joints
            tcp = st.get("tcp_pose")
            if tcp:
                derived["tcp"] = {
                    "mm": [v * 1000.0 for v in tcp[:3]],
                    "rpy_deg": list(kinematics.quat_to_rpy_deg(*tcp[3:7])),
                }
                try:
                    fk = kinematics.fk_tcp(pos)
                    mm, deg = kinematics.pose_error(fk, tcp)
                    derived["fk_error"] = {"mm": mm, "deg": deg}
                except Exception as e:  # noqa: BLE001
                    derived["fk_error"] = {"error": str(e)}
            try:
                derived["frames_actual"] = [m.flatten().tolist()
                                            for m in kinematics.link_frames(pos)]
            except Exception:
                derived["frames_actual"] = None
            if tgt and tgt != pos:
                try:
                    derived["frames_target"] = [m.flatten().tolist()
                                                for m in kinematics.link_frames(tgt)]
                except Exception:
                    derived["frames_target"] = None
            volts = {k: v for k, v in extras.items() if "volt" in k.lower()}
            derived["voltages"] = volts if volts else "not reported"
            derived["digital_in"] = st.get("digital_in")
            derived["digital_out"] = st.get("digital_out")
            derived["wrench"] = st.get("wrench")

        age = st.get("age_s")
        since_ok = (now - self._last_ok) if self._last_ok else None
        stale_s = max(age or 0.0, since_ok or 0.0)
        cam_meta = {}
        for c in self.cams:
            m = self._cam_meta[c]
            with self._cam_lock:
                self._prune_viewers(c)
                subs = len(self._cam_viewers[c])
            cam_meta[c] = {
                "last_t": m["last_t"],
                "age_s": (time.time() - m["last_t"]) if m["last_t"] else None,
                "subscribers": subs,
                "error": m["error"],
                "paused": self._cam_pause,
                "source": m.get("source"),
            }
        with self._busy_lock:
            busy, last = self._busy, self._last_action
        from forgis.monitor import controls
        run_status = controls.read_run_status()
        return to_jsonable({
            "t": time.time(),
            "reachable": unreachable is None,
            "unreachable_reason": unreachable,
            "allow_motion": self.allow_motion,
            "poses": list(controls.valid_poses()),
            "state": st,
            "gripper": self._gripper,
            "gripper_error": self._gripper_err,
            "derived": derived,
            "staleness": {"age_s": age, "since_ok_s": since_ok,
                          "stale_s": stale_s, "stale": stale_s > STALE_S},
            "cameras": cam_meta,
            "cam_fps": self.cam_fps,
            "clients": self._clients,
            "motion": {"busy": busy, "last": last},
            "last_stop": self._last_stop,
            "run_status": run_status,
            "pause_after_cycle": controls.read_pause_state(
                self.control_cell, fake_paused=self._fake_pause_after_cycle, run_status=run_status
            ),
        })

    # ---------- browser-facing API
    @property
    def snapshot(self):
        with self._cond:
            return dict(self._snapshot), self._version

    @property
    def history(self):
        return list(self._history)

    def wait_version(self, version: int, timeout: float = 30.0):
        """Block until the snapshot version advances; returns (snapshot, version)."""
        end = time.monotonic() + timeout
        with self._cond:
            while self._version == version and not self._stop.is_set():
                left = end - time.monotonic()
                if left <= 0:
                    break
                self._cond.wait(min(left, 1.0))
            return dict(self._snapshot), self._version

    # cameras
    def cam_poll(self, cam, viewer):
        # a browser's short poll: refresh its lease, return (jpeg, etag, age_s);
        # (None, None, None) when no frame exists yet
        if cam not in self.cams:
            raise KeyError(cam)
        with self._cam_lock:
            self._cam_viewers[cam][viewer] = time.monotonic()
            self._prune_viewers(cam)
        meta = self._cam_meta[cam]
        if not meta["seq"] or self._cam_frame[cam] is None:
            return None, None, None
        etag = '"%s-%s"' % (self._boot_id, meta["seq"])
        age = (time.time() - meta["last_t"]) if meta["last_t"] else None
        return self._cam_frame[cam], etag, age

    def cam_poll_overlay(self, cam, viewer, overlay: str = "detect", if_none_match: str | None = None):
        """Per-frame cached read-only overlay poll: renders AT MOST ONCE per (cam, raw_etag)."""
        raw_data, raw_etag, age = self.cam_poll(cam, viewer)
        if raw_data is None or raw_etag is None:
            return None, None, None, False
        ov_etag = (raw_etag[:-1] + f'-{overlay}"') if raw_etag.endswith('"') else f"{raw_etag}-{overlay}"
        if if_none_match and if_none_match == ov_etag:
            return None, ov_etag, age, True
        cache_key = (cam, overlay)
        with self._overlay_cache_lock:
            cached = self._overlay_cache.get(cache_key)
            if cached is not None and cached[0] == raw_etag:
                return cached[1], ov_etag, age, False
        with self._overlay_render_locks[cam]:
            with self._overlay_cache_lock:
                cached = self._overlay_cache.get(cache_key)
                if cached is not None and cached[0] == raw_etag:
                    return cached[1], ov_etag, age, False
            from forgis.monitor.overlay import render_detect_overlay
            rendered = render_detect_overlay(raw_data)
            with self._overlay_cache_lock:
                self._overlay_cache[cache_key] = (raw_etag, rendered)
        return rendered, ov_etag, age, False

    def _log(self, entries):
        for level, source, msg in entries:
            try:
                self.logs.add(level, source, msg)
            except ValueError:
                pass

    def client_connected(self, tab=None):
        with self._cam_lock:
            self._clients += 1
            n = self._clients
        self.logs.add("info", "client", f"tab {str(tab or '?')[:6]} connected ({n} tabs open)")

    def client_disconnected(self, tab=None):
        with self._cam_lock:
            self._clients = max(0, self._clients - 1)
            n = self._clients
        self.logs.add("info", "client", f"tab {str(tab or '?')[:6]} disconnected ({n} tabs open)")

    def set_cam_pause(self, paused: bool):
        with self._cam_lock:
            self._cam_pause = bool(paused)

    def _begin_inflight_motion(self, name: str):
        with self._inflight_lock:
            self._inflight_motion += 1
            self._inflight_cmds.append(name)
            self._inflight_idle.clear()

    def _end_inflight_motion(self, name: str):
        with self._inflight_lock:
            self._inflight_motion = max(0, self._inflight_motion - 1)
            try:
                self._inflight_cmds.remove(name)
            except ValueError:
                pass
            if self._inflight_motion == 0:
                self._inflight_idle.set()

    def _start_inflight_stop_followup(self, reason: str):
        """When STOP fires while a guarded motion RPC is in flight, periodically re-send cell.stop()
        in a bounded daemon thread until all in-flight RPCs return plus a short grace window."""
        now_m = time.monotonic()
        with self._inflight_stop_lock:
            self._inflight_stop_deadline = max(self._inflight_stop_deadline, now_m + self.inflight_stop_max_s)
            if self._inflight_stop_thread is not None and self._inflight_stop_thread.is_alive():
                return
            cmds = list(self._inflight_cmds)

            def _worker():
                sent = 0
                try:
                    try:
                        self.logs.add(
                            "warn", "stop",
                            f"STOP ({reason}) follow-up active: guarded motion already in flight ({', '.join(cmds) or 'motion'})",
                        )
                    except ValueError:
                        pass
                    while not self._stop.is_set() and time.monotonic() < self._inflight_stop_deadline:
                        self._inflight_idle.wait(timeout=self.inflight_stop_interval_s)
                        if self._stop.is_set():
                            break
                        try:
                            self.control_cell.stop()
                            sent += 1
                        except Exception:  # noqa: BLE001
                            pass
                        if self._inflight_motion == 0:
                            if self.inflight_stop_grace_s > 0.0:
                                self._stop.wait(self.inflight_stop_grace_s)
                            if not self._stop.is_set():
                                try:
                                    self.control_cell.stop()
                                    sent += 1
                                except Exception:  # noqa: BLE001
                                    pass
                            if self._inflight_motion == 0:
                                break
                finally:
                    try:
                        self.logs.add(
                            "info", "stop",
                            f"STOP ({reason}) follow-up complete: sent {sent} follow-up stop(s), inflight={self._inflight_motion}",
                        )
                    except ValueError:
                        pass

            t = threading.Thread(target=_worker, name="stop-inflight-followup", daemon=True)
            self._inflight_stop_thread = t
            t.start()

    # ---------- control (implementation in controls.py)
    def stop(self, reason="button", trigger=None, tab=None, ip=None, t_start=None):
        """STOP: control_cell.stop() first, then servo/gripper stops, best effort.
        t_start: monotonic time the request was received, for the logged latency."""
        from forgis.monitor import controls
        self._stop_seq += 1   # a plain write, no lock: a running action sends nothing more
        # read plain attributes, no lock: STOP must never wait on anything
        inflight_at_stop = self._inflight_motion > 0
        freedrive_off = ((self._state or {}).get("mode") == "freedrive"
                         or self._running_action == "freedrive_on")
        results = controls.stop(self.control_cell, freedrive_off=freedrive_off)
        if inflight_at_stop or self._inflight_motion > 0:
            self._start_inflight_stop_followup(reason)
            results["inflight_followup"] = True
        self._last_stop = {"t": time.time(), "reason": reason,
                           "results": to_jsonable(results)}
        if reason == "button":
            ms = (time.monotonic() - t_start) * 1000 if t_start else None
            fd = f" (freedrive_off -> {results.get('freedrive_off')!r})" if freedrive_off else ""
            latch_note = f" [LATCH FAILED: {results['latch']}]" if results.get("latch") else ""
            who = f" from tab {str(tab)[:6]}" + (f" [{ip}]" if ip else "") if tab else ""
            lvl = ("error" if str(results.get("stop", "")).startswith("error") or results.get("latch")
                   else "info")
            try:
                self.logs.add(lvl, "stop",
                              f"STOP ({trigger or 'unknown'}){who}: stop -> {results.get('stop')!r}{fd}{latch_note}"
                              + (f" in {ms:.1f} ms" if ms is not None else ""))
            except ValueError:
                pass
        elif results.get("latch"):
            try:
                self.logs.add("error", "stop", f"STOP ({reason}) latch failed: {results['latch']}")
            except ValueError:
                pass
        return results

    def action(self, name: str, tab=None, pose: str | None = None) -> dict:
        """Run a motion action in a worker thread (needs allow_motion)."""
        from forgis.monitor import controls
        return controls.start_action(self, name, tab=tab, pose=pose)

    def set_pause_after_cycle(self, paused: bool, tab=None) -> dict:
        """Toggle pause-after-cycle latch (refuses 409 when arming without a pause_supported runner)."""
        from forgis.monitor import controls
        res = controls.set_pause_after_cycle(self.control_cell, paused, run_status=controls.read_run_status())
        who = f" by tab {str(tab)[:6]}" if tab else ""
        if res.get("ok"):
            self._fake_pause_after_cycle = bool(res.get("paused"))
            state_s = "enabled" if res["paused"] else "cleared"
            sim_s = " (fake)" if res.get("simulated") else ""
            self.logs.add("info", "action", f"pause_after_cycle {state_s}{sim_s}{who}")
            self._publish()
        elif res.get("status") == 409:
            self.logs.add("warn", "action", f"pause_after_cycle refused{who}: {res.get('error')}")
        else:
            self.logs.add("error", "action", f"pause_after_cycle failed: {res.get('error')}")
        return res
