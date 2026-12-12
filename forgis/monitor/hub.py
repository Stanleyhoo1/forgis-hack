"""CellHub: one poller per concern, fan-out to every browser via snapshots.

Threads: one state poller (~state_hz), one gripper poller (~gripper_hz), one per
camera that calls image() only while a browser is streaming that camera and the
global pause is off. Errors mark the snapshot unreachable and retry with
backoff; nothing here ever holds a lock across a cell call.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque

from forgis.monitor import kinematics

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
                 cams=CAMS):
        self.state_cell = state_cell
        self.image_cell = image_cell or state_cell
        self.control_cell = control_cell or state_cell
        self.state_hz = state_hz
        self.gripper_hz = gripper_hz
        self.cam_fps = cam_fps
        self.allow_motion = allow_motion
        self.cams = tuple(cams)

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

        self._cam_subs = {c: 0 for c in self.cams}
        self._cam_pause = False
        self._cam_lock = threading.Lock()
        self._cam_cond = {c: threading.Condition() for c in self.cams}
        self._cam_frame = {c: None for c in self.cams}     # jpeg bytes
        self._cam_meta = {c: {"last_t": None, "error": None, "seq": 0} for c in self.cams}

        self._busy_lock = threading.Lock()
        self._busy = False
        self._last_action = None
        self._stop_seq = 0            # bumped by every STOP: ends a running action

    # ---------- lifecycle
    def start(self):
        for target, name in (
            (self._state_loop, "state-poller"),
            (self._gripper_loop, "gripper-poller"),
        ) + tuple((lambda c=c: self._cam_loop(c), f"cam-{c}") for c in self.cams):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def close(self):
        self._stop.set()
        with self._cam_lock:
            for c in self.cams:
                with self._cam_cond[c]:
                    self._cam_cond[c].notify_all()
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
                st = self.state_cell.state()
                self._last_ok = t0
                self._state = st
                self._record_history(st)
                self._publish()
                backoff = 0.5
            except Exception as e:  # noqa: BLE001 - any cell error -> unreachable
                self._publish(unreachable=str(e))
                time.sleep(backoff)
                backoff = min(5.0, backoff * 2)
                continue
            dt = period - (time.monotonic() - t0)
            if dt > 0:
                self._stop.wait(dt)

    def _gripper_loop(self):
        backoff = 0.5
        while not self._stop.is_set():
            try:
                self._gripper = self.state_cell.gripper_state()
                self._gripper_err = None
                backoff = 0.5
            except Exception as e:  # noqa: BLE001
                self._gripper_err = str(e)
                time.sleep(backoff)
                backoff = min(5.0, backoff * 2)
                continue
            self._stop.wait(1.0 / max(0.1, self.gripper_hz))

    def _cam_loop(self, cam):
        period = 1.0 / max(0.05, self.cam_fps)
        next_t = 0.0                  # earliest start of the next image() call
        while not self._stop.is_set():
            with self._cam_lock:
                active = self._cam_subs[cam] > 0 and not self._cam_pause
            if not active:
                time.sleep(0.1)
                continue
            t0 = time.monotonic()
            if t0 < next_t:           # fps cap, re-checking subscribers every 0.25 s
                time.sleep(min(next_t - t0, 0.25))
                continue
            next_t = t0 + period
            try:
                data = self.image_cell.image(cam)
                meta = self._cam_meta[cam]
                meta["last_t"] = time.time()
                meta["error"] = None
                with self._cam_cond[cam]:
                    self._cam_frame[cam] = data
                    meta["seq"] += 1
                    self._cam_cond[cam].notify_all()
            except Exception as e:  # noqa: BLE001
                self._cam_meta[cam]["error"] = str(e)
                time.sleep(0.5)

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
                subs = self._cam_subs[c]
            cam_meta[c] = {
                "last_t": m["last_t"],
                "age_s": (time.time() - m["last_t"]) if m["last_t"] else None,
                "subscribers": subs,
                "error": m["error"],
                "paused": self._cam_pause,
            }
        with self._busy_lock:
            busy, last = self._busy, self._last_action
        return to_jsonable({
            "t": time.time(),
            "reachable": unreachable is None,
            "unreachable_reason": unreachable,
            "allow_motion": self.allow_motion,
            "state": st,
            "gripper": self._gripper,
            "gripper_error": self._gripper_err,
            "derived": derived,
            "staleness": {"age_s": age, "since_ok_s": since_ok,
                          "stale_s": stale_s, "stale": stale_s > STALE_S},
            "cameras": cam_meta,
            "motion": {"busy": busy, "last": last},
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
    def cam_subscribe(self, cam):
        if cam not in self.cams:
            raise KeyError(cam)
        with self._cam_lock:
            self._cam_subs[cam] += 1

    def cam_unsubscribe(self, cam):
        with self._cam_lock:
            self._cam_subs[cam] = max(0, self._cam_subs[cam] - 1)

    def cam_wait_frame(self, cam, seq: int, timeout: float = 30.0):
        """Return (jpeg, seq) once a newer frame exists."""
        end = time.monotonic() + timeout
        with self._cam_cond[cam]:
            while self._cam_meta[cam]["seq"] == seq and not self._stop.is_set():
                left = end - time.monotonic()
                if left <= 0:
                    return None, seq
                self._cam_cond[cam].wait(min(left, 1.0))
            return self._cam_frame[cam], self._cam_meta[cam]["seq"]

    def set_cam_pause(self, paused: bool):
        with self._cam_lock:
            self._cam_pause = bool(paused)

    # ---------- control (implementation in controls.py)
    def stop(self):
        """STOP: control_cell.stop() first, then servo/gripper stops, best effort."""
        from forgis.monitor import controls
        self._stop_seq += 1   # a plain write, no lock: a running action sends nothing more
        return controls.stop(self.control_cell)

    def action(self, name: str) -> dict:
        """Run a motion action in a worker thread (needs allow_motion)."""
        from forgis.monitor import controls
        return controls.start_action(self, name)
