"""A fake cell with the same surface as cell_api.Cell, for development and tests.

Never talks to hardware. Mimics: state()/capabilities()/gripper_state()/image(),
blocking move_j/move_l interrupted by stop() from another thread, freedrive,
protective stop + recover (refused for 5 s), an animating gripper, and an
offline / fail_next() failure injection.
"""

from __future__ import annotations

import io
import math
import random
import threading
import time

try:
    import cv2
    import numpy as np
except ImportError:  # image() just won't be used without cv2
    cv2 = None
    np = None

try:
    from cell_api import CellError, Unreachable
except ImportError:  # keep the fake usable without cell-api installed
    class CellError(Exception):
        pass

    class Unreachable(CellError):
        pass

HOME = [math.radians(v) for v in (-90, -90, 90, -90, -90, 0)]
GRIPPER_CLOSED_M = 0.0148
GRIPPER_OPEN_M = 0.1384


class FakeCell:
    """The monitor (and forgis.cell.go_home) use these method names."""

    is_fake = True  # controls.stop() leaves the bench's STOP latch alone

    def __init__(self, host: str = "fake", token: str = "fake-token", port: int = 0,
                 timeout_s: float = 30.0, **_ignored):
        self.host, self.port = host, port
        self._token = token
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._offline = False
        self._fail_next = 0

        self._q = list(HOME)
        self._q_target = list(HOME)
        self._vel = [0.0] * 6
        self._mode = "ready"
        self._moving = False
        self._speed_scaling = 1.0
        self._temps = [34.0, 36.0, 52.0, 38.0, 33.0, 31.0]  # joint 2 warm
        self._gripper_width = GRIPPER_OPEN_M
        self._gripper_target = GRIPPER_OPEN_M
        self._gripper_busy = False
        self._stopped = threading.Event()
        self.stop_time = None          # set when stop() lands, s (monotonic)
        self.last_move_end = None
        self.image_calls = 0
        self.state_calls = 0
        self.gripper_state_calls = 0
        self.image_sleep = None        # test override: fixed image() sleep
        self.move_duration = None      # test override: fixed move duration
        self._ps_time = None           # last protective-stop time
        self.extra_state = {}          # test hook: merged into state()["extras"]

    # ----- failure injection
    def set_offline(self, off: bool = True):
        self._offline = off

    def fail_next(self, n: int = 1):
        self._fail_next = n

    def _check(self):
        if self._offline:
            raise Unreachable(f"the cell at {self.host}:{self.port} isn't reachable: nothing sent")
        if self._fail_next > 0:
            self._fail_next -= 1
            raise Unreachable("injected failure")

    # ----- queries
    def capabilities(self) -> dict:
        self._check()
        with self._lock:
            return {
                "joint_names": ["shoulder_pan", "shoulder_lift", "elbow",
                                "wrist_1", "wrist_2", "wrist_3"],
                "joint_min": [-2 * math.pi] * 6,
                "joint_max": [2 * math.pi] * 6,
                "joint_velocity_max": [3.14, 3.14, 3.14, 6.28, 6.28, 6.28],
                "rates": {"state_hz": 500},
            }

    def state(self) -> dict:
        self._check()
        with self._lock:
            self.state_calls += 1
            # slow drift when idle
            if not self._moving and self._mode == "ready":
                for i in range(6):
                    self._q[i] += math.sin(time.monotonic() * 0.05 + i) * 2e-5
            for i in range(6):
                self._temps[i] = min(60.0, max(28.0, self._temps[i] + random.uniform(-0.02, 0.02)))
            extras = {
                **{f"joint_temperature_{i}": self._temps[i] for i in range(6)},
                "tool_digital_in": [False, False],
                "tool_digital_out": [False, False],
                **self.extra_state,
            }
            return {
                "position": list(self._q),
                "velocity": list(self._vel),
                "current": [0.4 + 0.2 * math.sin(time.monotonic() + i) for i in range(6)],
                "target_position": list(self._q_target),
                "target_velocity": [0.1] * 6 if self._moving else [0.0] * 6,
                "tcp_pose": self._tcp(),
                "tcp_twist": [0.0] * 6,
                "wrench": [1.2, -0.4, -9.8, 0.05, 0.02, -0.01],
                "mode": self._mode,
                "moving": self._moving,
                "speed_scaling": self._speed_scaling,
                "digital_in": [False] * 8,
                "digital_out": [False] * 8,
                "stamp": time.time(),
                "age_s": 0.004,
                "controller_time": time.monotonic(),
                "effort": [float("nan")] * 6,
                "extras": extras,
            }

    def _tcp(self):
        from forgis.monitor.kinematics import fk_tcp
        return fk_tcp(self._q)

    def gripper_state(self) -> dict:
        self._check()
        with self._lock:
            self.gripper_state_calls += 1
            return {
                "width": self._gripper_width,
                "busy": self._gripper_busy,
                "grip_detected": False,
                "status": "moving" if self._gripper_busy else "ready",
            }

    def image(self, camera: str) -> bytes:
        self._check()
        with self._lock:
            self.image_calls += 1
        if self.image_sleep is not None:
            delay = self.image_sleep
        else:
            delay = random.uniform(0.3, 0.75)
            if random.random() < 0.05:
                delay = 3.0
        # interruptible-ish sleep (stop doesn't cut images, but tests stay short)
        t0 = time.monotonic()
        while time.monotonic() - t0 < delay:
            if self._offline:
                raise Unreachable("went offline during image()")
            time.sleep(min(0.05, delay))
        if cv2 is None:
            return b"\xff\xd8\xff\xd9"  # a bare JPEG marker pair
        img = np.zeros((480, 640, 3), np.uint8)
        img[:] = (30, 40, 60) if camera == "cam1" else (20, 60, 40)
        # a mild vertical gradient so consecutive rows differ smoothly (no torn rows)
        img += (np.linspace(0, 20, 480)[:, None, None]).astype(np.uint8)
        if random.random() < 0.1:  # a torn band: stale block of contrasting stripes
            row = random.randint(50, 380)
            r = np.arange(60)
            img[row:row + 60] = (((r // 8) % 2) * 255).astype(np.uint8)[:, None, None]
        cv2.putText(img, f"{camera} {time.time():.2f}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (140, 140, 140), 1)
        if camera == "cam1":            # mounted upside down, like the real one
            img = cv2.rotate(img, cv2.ROTATE_180)
        ok, buf = cv2.imencode(".jpg", img)
        return buf.tobytes() if ok else b""

    # ----- motion
    def _move(self, target, linear=None):
        """Block while interpolating to target; on stop() raises CellError("stopped ...")
        like the real cell-api (a caller must never carry on as if it arrived)."""
        with self._lock:
            if self._mode != "ready":
                raise CellError(f"the arm is {self._mode!r}, not 'ready'")
            start = list(self._q)
            self._q_target = list(target)
            travel = max(abs(t - s) for t, s in zip(target, start))
            duration = self.move_duration if self.move_duration is not None \
                else max(1.0, travel / 0.5)
            if linear is not None:
                duration = max(duration, 0.8)
            self._moving = True
            self._stopped.clear()
        t0 = time.monotonic()
        try:
            while True:
                f = (time.monotonic() - t0) / duration
                with self._lock:
                    if self._stopped.is_set() or self._mode == "protective_stop":
                        raise CellError("stopped before reaching the target")
                    if f >= 1.0:
                        self._q = list(target)
                        self._vel = [0.0] * 6
                        return "done"
                    self._q = [s + (t - s) * f for s, t in zip(start, target)]
                    self._vel = [(t - s) / duration for s, t in zip(start, target)]
                time.sleep(0.02)
        finally:
            with self._lock:
                self._moving = False
                self.last_move_end = time.monotonic()

    def move_j(self, joints, speed: float = 0.0, acceleration: float = 0.0) -> str:
        self._check()
        return self._move([float(v) for v in joints])

    def move_l(self, pose, speed: float = 0.0, acceleration: float = 0.0) -> str:
        self._check()
        # fake: lift = a short joint nudge toward upright, still blocking/stoppable
        with self._lock:
            target = list(self._q)
            target[1] -= 0.05
        return self._move(target, linear=pose)

    def stop(self) -> str:
        with self._lock:
            self.stop_time = time.monotonic()
            self._stopped.set()
            self._moving = False
            self._vel = [0.0] * 6
        return "stopped"

    def servo_stop(self) -> str:
        self._check()
        return "servo stopped"

    def gripper_stop(self) -> str:
        self._check()
        with self._lock:
            self._gripper_busy = False
        return "gripper stopped"

    def recover(self) -> str:
        self._check()
        with self._lock:
            if self._mode != "protective_stop":
                raise CellError(f"nothing to recover from ({self._mode!r})")
            if self._ps_time and time.monotonic() - self._ps_time < 5.0:
                raise CellError("protective stop too recent: wait")
            self._mode = "ready"
            return "recovered"

    def freedrive(self, on: bool) -> str:
        self._check()
        with self._lock:
            if on:
                if self._mode != "ready":
                    raise CellError(f"the arm is {self._mode!r}, not 'ready'")
                self._mode = "freedrive"
                return "freedrive on"
            if self._mode != "freedrive":
                raise CellError("not in freedrive")
            self._mode = "ready"
            return "freedrive off"

    # ----- gripper
    def _gripper_to(self, width):
        with self._lock:
            if self._mode != "ready":
                raise CellError(f"the arm is {self._mode!r}, not 'ready'")
            self._gripper_target = width
            self._gripper_busy = True
            self._stopped.clear()      # an earlier STOP doesn't latch (as in _move)
        while True:
            with self._lock:
                if self._stopped.is_set() or not self._gripper_busy:  # stop() / gripper_stop()
                    self._gripper_busy = False
                    return "stopped"
                d = self._gripper_target - self._gripper_width
                if abs(d) < 0.002:
                    self._gripper_width = self._gripper_target
                    self._gripper_busy = False
                    return "done"
                # never overshoot (a 0.01 step against a 0.002 tolerance oscillated forever)
                self._gripper_width += min(0.01, abs(d)) * (1 if d > 0 else -1)
            time.sleep(0.03)

    def gripper_open(self) -> str:
        self._check()
        return self._gripper_to(GRIPPER_OPEN_M)

    def gripper_close(self) -> str:
        self._check()
        return self._gripper_to(GRIPPER_CLOSED_M)

    def gripper_move(self, width: float, force: float) -> dict:
        self._check()
        msg = self._gripper_to(float(width))
        return {"message": msg, "width": self._gripper_width}

    def trigger_protective_stop(self):
        with self._lock:
            self._mode = "protective_stop"
            self._moving = False
            self._stopped.set()
            self._ps_time = time.monotonic()

    def __repr__(self):
        return f"FakeCell({self.host!r}, port={self.port})"
