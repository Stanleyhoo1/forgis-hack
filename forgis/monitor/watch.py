"""Change detectors fed by the hub's poller threads. Each feed* returns (level, source, msg)
tuples; nothing here ever calls the cell."""
import time

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

CURRENT_SPIKE_FACTOR = 1.8    # warn when a joint current exceeds 80% over the largest seen at home
CURRENT_REARM_FACTOR = 1.5
HOME_DEG = (-90, -90, 90, -90, -90, 0)
HOME_TOL_DEG = 2.0
SPIKE_EVERY_S = 10.0
TEMP_WARM = 50.0
TEMP_HOT = 60.0
TEMP_HYST = 2.0
CAM_SLOW_S = 1.5
CAM_TORN_EVERY_S = 10.0
CAM_SUMMARY_S = 60.0


def _bin8(v):
    """digital_in/out: int bitmask (real cell) or list of bools (fake) -> 8-bit string."""
    if isinstance(v, (int, np.integer)):
        return format(int(v) & 0xFF, "08b")
    return "".join("1" if x else "0" for x in (v or [])).rjust(8, "0")[-8:]


class ReachWatch:
    """reachable/unreachable transitions for one poller (source 'cell' or 'gripper')."""
    def __init__(self, source):
        self.source = source
        self.down_t = None
        self.reason = None
        self.maxed = False

    def ok(self):
        if self.down_t is None:
            return []
        dt = time.monotonic() - self.down_t
        self.down_t = self.reason = None
        self.maxed = False
        return [("info", self.source, f"{self.source} reachable again after {dt:.0f} s")]

    def error(self, reason, backoff):
        reason = str(reason)
        out = []
        if self.down_t is None:
            self.down_t = time.monotonic()
            self.reason = reason
            out.append(("error", self.source, f"{self.source} unreachable: {reason} (retry in {backoff:.1f} s)"))
        elif reason != self.reason:
            self.reason = reason
            out.append(("warn", self.source, f"{self.source} still unreachable: {reason}"))
        if backoff >= 5.0 and not self.maxed:
            self.maxed = True
            out.append(("warn", self.source, f"{self.source} unreachable: retry backoff at max ({backoff:.1f} s)"))
        return out


class StateWatch:
    """mode/moving/speed-scaling/IO/temp/current changes from the ~10 Hz state poller."""
    def __init__(self):
        self.prev = {}
        self.temp_zone = {}       # joint -> last emitted zone (0 ok, 1 warm, 2 hot)
        self.baseline = None      # [6] largest |A| per joint seen near-home and stationary
        self.baseline_logged = False
        self.spike = {}           # joint -> {"spiked": bool, "last": t}

    def feed(self, st):
        out = []
        p, n = self.prev, {}
        mode = st.get("mode")
        if mode is not None and "mode" in p and p["mode"] != mode:
            lvl = "error" if mode == "protective_stop" else "info"
            out.append((lvl, "state", f"mode {p['mode']} -> {mode}"))
        n["mode"] = mode
        moving = bool(st.get("moving"))
        if "moving" in p and p["moving"] != moving:
            out.append(("info", "state", "moving started" if moving else "moving stopped"))
        n["moving"] = moving
        sc = st.get("speed_scaling")
        if sc is not None and "scaling" in p and abs(sc - p["scaling"]) > 0.01:
            out.append(("info", "state", f"speed_scaling {p['scaling'] * 100:.0f}% -> {sc * 100:.0f}%"))
        if sc is not None:
            n["scaling"] = sc
        for key, label in (("digital_in", "digital_in"), ("digital_out", "digital_out")):
            b = _bin8(st.get(key))
            if key in p and p[key] != b:
                out.append(("info", "state", f"{label} {p[key]} -> {b}"))
            n[key] = b
        self.prev = n

        pos, cur = st.get("position") or [], st.get("current") or []
        temps = [st.get(f"extras", {}).get(f"joint_temperature_{j}") for j in range(6)]
        if all(t is None for t in temps):
            temps = [st.get(f"joint_temperature_{j}") for j in range(6)]
        for j, t in enumerate(temps):
            if t is None:
                continue
            zone = 2 if t > TEMP_HOT else (1 if t > TEMP_WARM else 0)
            prev_z = self.temp_zone.get(j, 0)
            if zone > prev_z:
                lvl = "error" if zone == 2 else "warn"
                out.append((lvl, "state", f"joint {j} temperature {t:.0f} C" +
                            (" (hot)" if zone == 2 else " (warm)")))
                self.temp_zone[j] = zone
            elif zone < prev_z:
                thr = TEMP_HOT if prev_z == 2 else TEMP_WARM
                if t < thr - TEMP_HYST:
                    out.append(("info", "state", f"joint {j} temperature back to {t:.0f} C"))
                    self.temp_zone[j] = zone

        if len(pos) == 6 and len(cur) >= 6:
            near_home = all(abs(np.degrees(a - b)) <= HOME_TOL_DEG for a, b in zip(pos, np.radians(HOME_DEG)))
            if near_home and not moving:
                a = np.abs(np.asarray(cur[:6], float))
                if self.baseline is None:
                    self.baseline = a.copy()
                    if not self.baseline_logged:
                        self.baseline_logged = True
                        out.append(("info", "state", "current baseline at home learned: [" +
                                    ", ".join(f"{x:.2f}" for x in a) + "] A"))
                else:
                    np.maximum(self.baseline, a, out=self.baseline)
            if self.baseline is not None:
                now = time.monotonic()
                for j in range(6):
                    if self.baseline[j] <= 0:
                        continue
                    a = abs(cur[j])
                    s = self.spike.setdefault(j, {"spiked": False, "last": 0.0})
                    if a > CURRENT_SPIKE_FACTOR * self.baseline[j]:
                        if now - s["last"] > SPIKE_EVERY_S:
                            s["last"] = now
                            s["spiked"] = True
                            out.append(("warn", "state",
                                        f"joint {j} current {a:.2f} A > {CURRENT_SPIKE_FACTOR}x home baseline {self.baseline[j]:.2f} A"))
                    elif a < CURRENT_REARM_FACTOR * self.baseline[j]:
                        s["spiked"] = False
        return out


class GripperWatch:
    def __init__(self):
        self.prev = {}

    def feed(self, gs):
        out, p = [], self.prev
        gd = gs.get("grip_detected")
        if gd is not None and "grip_detected" in p and p["grip_detected"] != gd:
            out.append(("info", "gripper", "holding" if gd else "released"))
        busy = bool(gs.get("busy"))
        if "busy" in p and p["busy"] != busy:
            if busy:
                out.append(("info", "gripper", "busy started"))
            else:
                w = gs.get("width")
                out.append(("info", "gripper", f"busy finished" + (f" at {w * 1000:.1f} mm" if w is not None else "")))
        for k, v in gs.items():
            if not k.endswith("_status"):
                continue
            nz = bool(v) and v != 0
            if k in p and bool(p[k]) != nz:
                out.append(("warn" if nz else "info", "gripper", f"{k} {p[k]} -> {v}"))
        for k in ("holding", "reached_goal"):
            if k in gs and k in p and p[k] != gs[k]:
                out.append(("info", "gripper", f"{k} {p[k]} -> {gs[k]}"))
        self.prev = {k: gs.get(k) for k in
                     ("grip_detected", "busy", "holding", "reached_goal") if k in gs or k in p}
        self.prev.update({k: v for k, v in gs.items() if k.endswith("_status")})
        return out


def torn_rows(jpeg_bytes):
    """Rows (at 1/4 scale) whose mean |row - previous row| exceeds 30; 0 = clean, None = no OpenCV."""
    if cv2 is None:
        return None
    img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if img is None or img.shape[0] < 2:
        return 0
    d = np.abs(img.astype(np.int16)[1:] - img.astype(np.int16)[:-1]).mean(axis=1)
    return int((d > 30).sum())


class CamWatch:
    """Per-camera, fed by that camera's poller thread only."""
    def __init__(self, name):
        self.name = name          # 'cam1' / 'cam2' (= log source)
        self.err = None
        self.slow = None          # was the last fetch slow?
        self.torn_last = 0.0
        self.cv_noted = False
        self.minute = {"t": time.monotonic(), "frames": 0, "torn": 0, "torn_max": 0, "slow": 0, "slow_max": 0.0}

    def _summary(self):
        m = self.minute
        out = []
        if time.monotonic() - m["t"] >= CAM_SUMMARY_S:
            if m["torn"] or m["slow"]:
                out.append(("info", self.name,
                            f"{self.name}: last 60 s: {m['frames']} frames, {m['torn']} torn (max {m['torn_max']} rows), "
                            f"{m['slow']} slow (max {m['slow_max']:.1f} s)"))
            self.minute = {"t": time.monotonic(), "frames": 0, "torn": 0, "torn_max": 0, "slow": 0, "slow_max": 0.0}
        return out

    def ok(self, dt_s, jpeg):
        out = []
        if self.err is not None:
            out.append(("info", self.name, f"{self.name}: fetching again (was: {self.err})"))
            self.err = None
        m = self.minute
        m["frames"] += 1
        slow = dt_s > CAM_SLOW_S
        if slow != self.slow:
            out.append(("warn" if slow else "info", self.name,
                        f"{self.name}: fetches slow ({dt_s:.1f} s)" if slow else
                        f"{self.name}: fetches back to normal ({dt_s:.1f} s)"))
            self.slow = slow
        if slow:
            m["slow"] += 1
            m["slow_max"] = max(m["slow_max"], dt_s)
        n = torn_rows(jpeg)
        if n is None:
            if not self.cv_noted:
                self.cv_noted = True
                out.append(("info", self.name, f"{self.name}: torn-frame check off: no OpenCV"))
        elif n > 3:
            m["torn"] += 1
            m["torn_max"] = max(m["torn_max"], n)
            now = time.monotonic()
            if now - self.torn_last > CAM_TORN_EVERY_S:
                self.torn_last = now
                out.append(("warn", self.name, f"{self.name}: torn frame ({n} rows at 1/4 scale)"))
        return out + self._summary()

    def error(self, err):
        err = str(err)
        self.slow = None
        if self.err == err:
            return self._summary()
        self.err = err
        return [("warn", self.name, f"{self.name}: fetch error: {err}")] + self._summary()
