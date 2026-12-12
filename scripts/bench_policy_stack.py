#!/usr/bin/env python3
"""Policy stack health check, latency gate, and offline FK safety replay (PLAN.md §5.3, §6, §7, §8).

Subcommands:
  health         Verify GR00T ZMQ server (ping, auth, JPEG q90 RTT, finite action shape) and optional
                 Cosmos Reason 2 OpenAI-compatible endpoint (/v1/models + single-image inference vs < 3.0 s gate).
  replay-safety  Replay held-out LeRobot v2 episodes through GrootPolicy (or mock policy), compute per-joint &
                 gripper MAE/MSE, and run forgis.fk.check_batch() on every predicted chunk before touching UR12e.
  latency-gate   Benchmark sequential vs parallel (ThreadPoolExecutor(max_workers=2)) 2-camera capture +
                 forgis.camera_view crop/resize + JPEG encode + GR00T ZMQ RTT (+ optional --dry-servo hold),
                 with p50/p95 breakdown and PASS/FAIL against < 0.50 s target and < 1.07 s chunk horizon.

Security invariant: API tokens and secrets (GROOT_API_TOKEN, COSMOS_REASON_API_KEY, CELL_TOKEN, CLI tokens)
are NEVER printed to stdout/stderr or written to --json-out.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import types
from typing import Any, Callable, Iterable
import urllib.error
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _ensure_msgpack_numpy() -> None:
    """Provide a wire-compatible msgpack_numpy fallback only when the package is not installed."""
    if importlib.util.find_spec("msgpack_numpy") is not None:
        return
    mod = types.ModuleType("msgpack_numpy")

    def encode(obj: Any, chain: Any = None) -> Any:
        if isinstance(obj, np.ndarray):
            return {
                b"nd": True,
                b"type": obj.dtype.str.encode("ascii"),
                b"kind": b"",
                b"shape": obj.shape,
                b"data": np.ascontiguousarray(obj).tobytes(),
            }
        if isinstance(obj, np.generic):
            return {
                b"nd": False,
                b"type": obj.dtype.str.encode("ascii"),
                b"kind": b"",
                b"data": obj.tobytes(),
            }
        return obj if chain is None else chain(obj)

    def decode(obj: Any, chain: Any = None) -> Any:
        if isinstance(obj, dict) and (b"nd" in obj or "nd" in obj):
            is_nd = obj.get(b"nd", obj.get("nd"))
            raw_type = obj.get(b"type", obj.get("type"))
            raw_data = obj.get(b"data", obj.get("data"))
            raw_shape = obj.get(b"shape", obj.get("shape"))
            dtype = np.dtype(raw_type.decode("ascii") if isinstance(raw_type, (bytes, bytearray)) else raw_type)
            if is_nd:
                return np.frombuffer(raw_data, dtype=dtype).reshape(raw_shape).copy()
            return np.frombuffer(raw_data, dtype=dtype)[0]
        return obj if chain is None else chain(obj)

    mod.encode = encode  # type: ignore[attr-defined]
    mod.decode = decode  # type: ignore[attr-defined]
    sys.modules["msgpack_numpy"] = mod


_ensure_msgpack_numpy()

from forgis import fk  # noqa: E402
from forgis.camera_view import View, apply_view, crop_box, load_views  # noqa: E402
from forgis.groot_client import GrootPolicy, VIDEO, decode_video, jpeg, observation, pack, unpack  # noqa: E402
from forgis.inspector import CosmosReason2Inspector  # noqa: E402

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
HOME_JOINTS_RAD = np.radians([-90.0, -90.0, 90.0, -90.0, -90.0, 0.0])
DEFAULT_TASK = "approach and inspect the terminal block"
DEFAULT_POLICY_SIZE = (640, 480)
DEFAULT_HORIZON = 16
DEFAULT_DOF = 6
DEFAULT_FPS = 15.0
DEFAULT_TARGET_LATENCY_S = 0.50
DEFAULT_HORIZON_LATENCY_S = 16.0 / 15.0  # 1.0667 s (~1.07 s, 16 steps @ 15 Hz)
DEFAULT_REASON_LATENCY_S = 3.0


# ---------------------------------------------------------------------------
# Security / secret redaction helpers
# ---------------------------------------------------------------------------

def redact_secrets(text: str, secrets: Iterable[str | None]) -> str:
    """Scrub any known secret strings and Bearer/token patterns from free-form text."""
    out = str(text)
    for secret in secrets:
        if secret and len(secret) >= 2:
            out = out.replace(secret, "[REDACTED]")
    out = re.sub(r"(?i)(Bearer\s+)[^\s\"',;]+", r"\1[REDACTED]", out)
    out = re.sub(r"(?i)(api[_-]?token|api[_-]?key|cell[_-]?token)(\s*[:=]\s*)[^\s\"',;}]+", r"\1\2[REDACTED]", out)
    return out


def sanitize_obj(obj: Any, secrets: Iterable[str | None]) -> Any:
    """Recursively redact secrets from a JSON-serializable object."""
    secret_list = [s for s in secrets if s]
    if isinstance(obj, str):
        return redact_secrets(obj, secret_list)
    if isinstance(obj, dict):
        clean: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(tok in kl for tok in ("api_token", "api_key", "cell_token", "secret", "password")):
                clean[k] = "[REDACTED]" if v else None
            else:
                clean[k] = sanitize_obj(v, secret_list)
        return clean
    if isinstance(obj, (list, tuple)):
        return [sanitize_obj(v, secret_list) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Statistics & image helpers
# ---------------------------------------------------------------------------

def percentile_stats(samples_s: list[float]) -> dict[str, float]:
    """Compute latency summary statistics in seconds (and milliseconds)."""
    if not samples_s:
        return {"n": 0, "min_s": 0.0, "p50_s": 0.0, "p95_s": 0.0, "max_s": 0.0, "mean_s": 0.0,
                "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(samples_s, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    mx = float(arr.max())
    return {
        "n": int(arr.size),
        "min_s": round(float(arr.min()), 6),
        "p50_s": round(p50, 6),
        "p95_s": round(p95, 6),
        "max_s": round(mx, 6),
        "mean_s": round(float(arr.mean()), 6),
        "p50_ms": round(p50 * 1000.0, 2),
        "p95_ms": round(p95 * 1000.0, 2),
        "max_ms": round(mx * 1000.0, 2),
    }


def make_synthetic_bgr(width: int = 640, height: int = 480, color_bgr: tuple[int, int, int] = (180, 90, 40)) -> np.ndarray:
    """Create a realistic patterned synthetic BGR uint8 test frame (non-uniform so JPEG size is realistic)."""
    yy, xx = np.mgrid[0:height, 0:width]
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[..., 0] = np.clip(color_bgr[0] + (xx % 40) - 20, 0, 255).astype(np.uint8)
    img[..., 1] = np.clip(color_bgr[1] + (yy % 40) - 20, 0, 255).astype(np.uint8)
    img[..., 2] = np.clip(color_bgr[2] + ((xx + yy) % 30) - 15, 0, 255).astype(np.uint8)
    # Draw a central dark-blue rectangular "terminal block" patch for inspection realism.
    y0, y1 = height // 3, (2 * height) // 3
    x0, x1 = width // 3, (2 * width) // 3
    img[y0:y1, x0:x1] = (200, 80, 25)
    return img


def as_recorded(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Center-crop to match aspect ratio and resize (matches forgis/orchestrator._as_recorded; Pillow fallback)."""
    h, w = image.shape[:2]
    if w * height > h * width:
        keep = round(h * width / height)
        image = image[:, (w - keep) // 2 : (w - keep) // 2 + keep]
    elif w * height < h * width:
        keep = round(w * height / width)
        image = image[(h - keep) // 2 : (h - keep) // 2 + keep]
    if (image.shape[1], image.shape[0]) != (width, height):
        try:
            import cv2

            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        except ImportError:
            from PIL import Image

            resamp = getattr(Image, "Resampling", Image).BOX
            image = np.asarray(Image.fromarray(image).resize((width, height), resample=resamp), dtype=np.uint8)
    return image


def apply_view_portable(image: np.ndarray, view: View) -> np.ndarray:
    """Apply forgis.camera_view crop/scale using OpenCV when installed, else Pillow with exact crop_box()."""
    try:
        return apply_view(image, view)
    except ImportError:
        from PIL import Image

        height, width = image.shape[:2]
        x, y, w, h = crop_box(view, width, height)
        resamp = getattr(Image, "Resampling", Image).BILINEAR
        return np.asarray(
            Image.fromarray(image[y : y + h, x : x + w]).resize((width, height), resample=resamp),
            dtype=np.uint8,
        )


def decode_and_preprocess_frame(
    raw_jpeg: bytes,
    camera: str,
    policy_size: tuple[int, int],
    views: dict[str, View],
    flip_cam1: bool = True,
) -> np.ndarray:
    """Decode JPEG bytes -> optional 180-deg flip (cam1) -> policy resize -> forgis.camera_view.apply_view."""
    try:
        import cv2

        bgr = cv2.imdecode(np.frombuffer(raw_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode JPEG from {camera}")
    except ImportError:
        from PIL import Image

        rgb = np.asarray(Image.open(io.BytesIO(raw_jpeg)).convert("RGB"), dtype=np.uint8)
        bgr = np.ascontiguousarray(rgb[..., ::-1])

    view = views.get(camera)
    should_flip = (view.needs_flip if view is not None else False) or (flip_cam1 and camera == "cam1")
    if should_flip:
        bgr = np.ascontiguousarray(bgr[::-1, ::-1])
    resized = as_recorded(bgr, policy_size[0], policy_size[1])
    if view is not None:
        return apply_view_portable(resized, view)
    return resized


def validate_action_chunk(
    targets: Any,
    gripper: Any,
    expected_horizon: int = DEFAULT_HORIZON,
    expected_dof: int = DEFAULT_DOF,
) -> tuple[bool, list[str], np.ndarray | None]:
    """Validate GR00T action chunk shape and finiteness."""
    errors: list[str] = []
    try:
        arr = np.asarray(targets, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        return False, [f"action targets not numeric: {exc}"], None
    if arr.ndim != 2 or arr.shape != (expected_horizon, expected_dof):
        errors.append(f"unexpected action shape {tuple(arr.shape)}, expected ({expected_horizon}, {expected_dof})")
    if not np.all(np.isfinite(arr)):
        n_bad = int(np.count_nonzero(~np.isfinite(arr)))
        errors.append(f"non-finite action targets ({n_bad} NaN/Inf values)")
    if gripper is None:
        errors.append("gripper command is None")
    else:
        try:
            g_arr = np.asarray(gripper, dtype=np.float64)
            if not np.all(np.isfinite(g_arr)):
                errors.append("non-finite gripper command")
        except (TypeError, ValueError) as exc:
            errors.append(f"gripper command not numeric: {exc}")
    return len(errors) == 0, errors, arr


# ---------------------------------------------------------------------------
# Pluggable local mock servers & mock cell (deterministic offline testing)
# ---------------------------------------------------------------------------

class MockGrootServer:
    """In-process ZMQ REP server speaking the exact scripts/groot_server.py + forgis.groot_client protocol."""

    def __init__(
        self,
        api_token: str | None = None,
        delay_s: float = 0.005,
        horizon: int = DEFAULT_HORIZON,
        dof: int = DEFAULT_DOF,
        fault_mode: str = "ok",
    ) -> None:
        self.api_token = api_token
        self.delay_s = float(delay_s)
        self.horizon = int(horizon)
        self.dof = int(dof)
        self.fault_mode = fault_mode
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._socket = None
        self.port: int = 0
        self.requests_seen: int = 0
        self.jpeg_frames_decoded: int = 0
        self.last_state_gripper: float | None = None

    def start(self) -> int:
        import zmq

        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.REP)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 100)
        self.port = sock.bind_to_random_port("tcp://127.0.0.1")
        self._socket = sock
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self.port

    def _serve(self) -> None:
        import zmq

        assert self._socket is not None
        while not self._stop.is_set():
            try:
                raw = self._socket.recv()
            except zmq.error.Again:
                continue
            except zmq.error.ZMQError:
                break
            self.requests_seen += 1
            try:
                req = unpack(raw)
            except Exception as exc:
                self._socket.send(pack({"error": f"bad request: {exc}"}))
                continue

            if self.api_token and req.get("api_token") != self.api_token:
                self._socket.send(pack({"error": "invalid api_token"}))
                continue

            endpoint = req.get("endpoint")
            if endpoint == "ping":
                if self.fault_mode == "ping_error":
                    self._socket.send(pack({"error": "unhealthy"}))
                else:
                    self._socket.send(pack({"status": "ok"}))
                continue
            if endpoint == "reset":
                self._socket.send(pack({"status": "ok"}))
                continue
            if endpoint == "get_action":
                if self.delay_s > 0:
                    time.sleep(self.delay_s)
                if self.fault_mode == "server_error":
                    self._socket.send(pack({"error": "inference crashed"}))
                    continue
                obs = req.get("data", {}).get("observation", {})
                video = obs.get("video", {})
                had_jpeg = any(isinstance(v, (bytes, bytearray)) for v in video.values())
                decode_video(obs)
                if had_jpeg:
                    self.jpeg_frames_decoded += len(video)
                if "gripper" in obs.get("state", {}):
                    self.last_state_gripper = float(np.asarray(obs["state"]["gripper"], dtype=np.float64).reshape(-1)[0])
                state_arm = np.asarray(obs["state"]["single_arm"], dtype=np.float32).reshape(1, 1, -1)
                base_q = state_arm[0, 0]
                if self.fault_mode == "bad_shape":
                    arm = np.zeros((1, max(1, self.horizon - 2), self.dof), dtype=np.float32)
                else:
                    # Smooth, slow, FK-safe trajectory near current position (~0.003 rad/step = 0.045 rad/s).
                    deltas = np.arange(1, self.horizon + 1, dtype=np.float32)[:, None] * 0.002
                    ramp = np.zeros((self.horizon, self.dof), dtype=np.float32)
                    ramp[:, 5] = deltas[:, 0]  # gentle wrist_3 rotation, keeps TCP/arm safely in place
                    arm = (base_q[None, : self.dof] + ramp)[None, :, :]
                    if self.fault_mode == "nan":
                        arm[0, 3, 1] = np.nan
                grips = np.full((1, self.horizon, 1), 0.1, dtype=np.float32)
                self._socket.send(pack([{"single_arm": arm, "gripper": grips}, {}]))
                continue

            self._socket.send(pack({"error": f"unknown endpoint {endpoint!r}"}))

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None

    def __enter__(self) -> "MockGrootServer":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


class MockReasonServer:
    """In-process OpenAI-compatible HTTP stub for Cosmos Reason 2 health checks."""

    def __init__(
        self,
        model: str = "nvidia/Cosmos-Reason2-8B",
        api_key: str | None = None,
        delay_s: float = 0.02,
        fault_mode: str = "ok",
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.delay_s = float(delay_s)
        self.fault_mode = fault_mode
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _check_auth(self) -> bool:
                if not parent.api_key:
                    return True
                return self.headers.get("Authorization") == f"Bearer {parent.api_key}"

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if not self._check_auth():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                if self.path.rstrip("/") == "/v1/models":
                    if parent.fault_mode == "models_500":
                        self._send_json(500, {"error": "internal error"})
                        return
                    self._send_json(200, {"object": "list", "data": [{"id": parent.model, "object": "model"}]})
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if not self._check_auth():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if parent.delay_s > 0:
                    time.sleep(parent.delay_s)
                if self.path.rstrip("/") == "/v1/chat/completions":
                    if parent.fault_mode == "infer_500":
                        self._send_json(500, {"error": "inference error"})
                        return
                    if parent.fault_mode == "bad_json":
                        content = "not valid json at all"
                    else:
                        content = json.dumps({
                            "color": "blue",
                            "intact": True,
                            "confidence": 0.96,
                            "defect_reason": "",
                        })
                    self._send_json(
                        200,
                        {
                            "id": "mock-reason-1",
                            "object": "chat.completion",
                            "model": parent.model,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                        },
                    )
                    return
                self._send_json(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "MockReasonServer":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


class MockCell:
    """Thread-safe offline stand-in for cell_api.Cell supporting realistic camera capture latency and dry servo."""

    def __init__(
        self,
        cam_delay_s: float = 0.04,
        cam_size: tuple[int, int] = (1024, 768),
        servo_delay_s: float = 0.002,
        joints_rad: np.ndarray | None = None,
        gripper_width_m: float = 0.1384,
    ) -> None:
        self.cam_delay_s = float(cam_delay_s)
        self.servo_delay_s = float(servo_delay_s)
        self.joints_rad = np.asarray(HOME_JOINTS_RAD if joints_rad is None else joints_rad, dtype=np.float64)
        self.gripper_width_m = float(gripper_width_m)
        self._mode = "ready"
        w, h = cam_size
        self._frames = {
            "cam1": jpeg(make_synthetic_bgr(w, h, (160, 110, 60))[..., ::-1], quality=90),
            "cam2": jpeg(make_synthetic_bgr(w, h, (190, 95, 45))[..., ::-1], quality=90),
        }
        self.servo_calls: list[tuple[list[float], list[list[float]]]] = []
        self.servo_events: list[str] = []
        self.servo_stops: int = 0

    def image(self, camera: str) -> bytes:
        if self.cam_delay_s > 0:
            time.sleep(self.cam_delay_s)
        if camera not in self._frames:
            raise KeyError(f"unknown camera {camera!r}")
        return self._frames[camera]

    def state(self) -> dict[str, Any]:
        return {
            "mode": self._mode,
            "moving": False,
            "stamp": time.time(),
            "position": self.joints_rad.tolist(),
            "tcp_pose": [-0.19, 0.68, 0.46, 0.0, 1.0, 0.0, 0.0],
        }

    def gripper_state(self) -> dict[str, Any]:
        return {"width": self.gripper_width_m, "grip_detected": False}

    def servo_start(self) -> str:
        self._mode = "servo"
        self.servo_events.append("servo_start")
        return "started"

    def servo(self, times: list[float], positions: list[list[float]]) -> str:
        if self._mode != "servo":
            raise RuntimeError("cell.servo() refused: arm is not in 'servo' mode (call servo_start() first)")
        if self.servo_delay_s > 0:
            time.sleep(self.servo_delay_s)
        self.servo_events.append("servo")
        self.servo_calls.append((list(times), [list(p) for p in positions]))
        return "ok"

    def servo_stop(self) -> str:
        self._mode = "ready"
        self.servo_stops += 1
        self.servo_events.append("servo_stop")
        return "stopped"


# ---------------------------------------------------------------------------
# Subcommand 1: health
# ---------------------------------------------------------------------------

def _normalize_reason_base_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1/models", "/v1"):
        if clean.endswith(suffix):
            clean = clean[: -len(suffix)]
            break
    return clean.rstrip("/")


def check_groot_health(
    host: str,
    port: int,
    token: str | None = None,
    timeout_ms: int = 5000,
    jpeg_quality: int | None = 90,
    image_size: tuple[int, int] = DEFAULT_POLICY_SIZE,
    task: str = DEFAULT_TASK,
    runs: int = 3,
    expected_horizon: int = DEFAULT_HORIZON,
    expected_dof: int = DEFAULT_DOF,
    max_latency_s: float = DEFAULT_TARGET_LATENCY_S,
) -> dict[str, Any]:
    """Verify GR00T ZMQ server via forgis.groot_client.GrootPolicy."""
    secrets = [token]
    report: dict[str, Any] = {
        "host": host,
        "port": int(port),
        "auth_configured": bool(token),
        "jpeg_quality": jpeg_quality,
        "image_size": list(image_size),
        "expected_shape": [expected_horizon, expected_dof],
        "max_latency_s": float(max_latency_s),
        "ping_ok": False,
        "ping_latency_ms": None,
        "runs": int(runs),
        "action_shape": None,
        "finite_ok": False,
        "shape_ok": False,
        "latency_ok": False,
        "latency": {},
        "passed": False,
        "errors": [],
    }
    policy = GrootPolicy(
        host=host,
        port=port,
        timeout_ms=timeout_ms,
        api_token=token,
        jpeg_quality=jpeg_quality,
    )
    try:
        t0 = time.monotonic()
        ping_ok = policy.ping()
        report["ping_latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
        report["ping_ok"] = bool(ping_ok)
        if not ping_ok:
            # Capture sanitized reason from a single ping call without leaking token.
            try:
                policy.call("ping")
            except Exception as exc:
                report["errors"].append(redact_secrets(f"ping failed: {exc}", secrets))
            else:
                report["errors"].append("ping returned False")
            return report

        w, h = image_size
        obs = {
            "position": HOME_JOINTS_RAD.copy(),
            "gripper": 0.0,
            "images": {cam: make_synthetic_bgr(w, h) for cam in VIDEO},
        }

        latencies: list[float] = []
        all_shape_ok = True
        all_finite_ok = True
        last_shape: list[int] | None = None
        last_gripper: float | None = None

        for idx in range(max(1, runs)):
            t_start = time.monotonic()
            try:
                targets, grip = policy(obs, task)
            except Exception as exc:
                report["errors"].append(redact_secrets(f"get_action run {idx} failed: {exc}", secrets))
                all_shape_ok = False
                all_finite_ok = False
                continue
            latencies.append(time.monotonic() - t_start)
            ok_act, errs, arr = validate_action_chunk(targets, grip, expected_horizon, expected_dof)
            if arr is not None:
                last_shape = list(arr.shape)
            if grip is not None and isinstance(grip, (int, float)) and math.isfinite(float(grip)):
                last_gripper = round(float(grip), 4)
            if not ok_act:
                for e in errs:
                    if "shape" in e:
                        all_shape_ok = False
                    if "non-finite" in e or "None" in e or "not numeric" in e:
                        all_finite_ok = False
                    report["errors"].append(f"run {idx}: {e}")

        stats = percentile_stats(latencies)
        report["latency"] = stats
        report["action_shape"] = last_shape
        report["last_gripper"] = last_gripper
        report["shape_ok"] = bool(latencies) and all_shape_ok
        report["finite_ok"] = bool(latencies) and all_finite_ok
        report["latency_ok"] = bool(latencies) and (stats["p95_s"] < max_latency_s)
        if latencies and not report["latency_ok"]:
            report["errors"].append(f"p95 latency {stats['p95_s']:.3f} s >= {max_latency_s:.3f} s gate")
        report["passed"] = (
            report["ping_ok"]
            and report["shape_ok"]
            and report["finite_ok"]
            and report["latency_ok"]
            and not report["errors"]
        )
        return report
    finally:
        policy.close()


def check_reason_health(
    endpoint_url: str,
    model: str = "nvidia/Cosmos-Reason2-8B",
    api_key: str | None = None,
    timeout_s: float = 15.0,
    max_latency_s: float = DEFAULT_REASON_LATENCY_S,
    run_infer: bool = True,
    image_path: Path | None = None,
) -> dict[str, Any]:
    """Verify Cosmos Reason 2 OpenAI-compatible endpoint (/v1/models + optional single-image inference)."""
    secrets = [api_key]
    base_url = _normalize_reason_base_url(endpoint_url)
    report: dict[str, Any] = {
        "endpoint_url": base_url,
        "model": model,
        "auth_configured": bool(api_key),
        "max_latency_s": float(max_latency_s),
        "models_ok": False,
        "models_latency_s": None,
        "available_models": [],
        "model_listed": False,
        "infer_checked": bool(run_infer),
        "infer_ok": None if not run_infer else False,
        "infer_latency_s": None,
        "latency_ok": None if not run_infer else False,
        "verdict": None,
        "passed": False,
        "errors": [],
    }
    if not base_url:
        report["errors"].append("COSMOS_REASON_URL / --reason-url is empty")
        return report

    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(f"{base_url}/v1/models", headers=headers, method="GET")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = getattr(resp, "status", 200)
            payload = json.loads(resp.read().decode("utf-8"))
        report["models_latency_s"] = round(time.monotonic() - t0, 4)
        if status == 200 and isinstance(payload, dict) and isinstance(payload.get("data"), list):
            models = [str(item.get("id")) for item in payload["data"] if isinstance(item, dict) and item.get("id")]
            report["available_models"] = models
            report["models_ok"] = True
            report["model_listed"] = (model in models) if models else False
        else:
            report["errors"].append(f"unexpected /v1/models response (status {status})")
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        report["models_latency_s"] = round(time.monotonic() - t0, 4)
        report["errors"].append(redact_secrets(f"GET /v1/models failed: {exc}", secrets))
        return report

    if not run_infer:
        report["passed"] = report["models_ok"] and not report["errors"]
        return report

    if image_path is not None:
        img_bytes = Path(image_path).read_bytes()
    else:
        img_bytes = jpeg(make_synthetic_bgr(640, 480)[..., ::-1], quality=90)

    inspector = CosmosReason2Inspector(
        endpoint_url=base_url,
        model=model,
        api_key=api_key or "",
        timeout_s=timeout_s,
    )
    t_inf = time.monotonic()
    verdict = inspector.inspect(img_bytes)
    elapsed_s = time.monotonic() - t_inf
    report["infer_latency_s"] = round(elapsed_s, 4)
    report["verdict"] = {
        "color": verdict.color,
        "intact": verdict.intact,
        "confidence": verdict.confidence,
        "source": verdict.source,
        "defect_reason": redact_secrets(verdict.defect_reason, secrets),
    }
    infer_ok = verdict.source == "cosmos-reason2"
    latency_ok = elapsed_s < max_latency_s
    report["infer_ok"] = infer_ok
    report["latency_ok"] = latency_ok
    if not infer_ok:
        report["errors"].append(
            redact_secrets(f"Reason 2 inference failed (source={verdict.source}: {verdict.defect_reason})", secrets)
        )
    if not latency_ok:
        report["errors"].append(f"Reason 2 latency {elapsed_s:.3f} s >= {max_latency_s:.3f} s gate")
    report["passed"] = report["models_ok"] and infer_ok and latency_ok and not report["errors"]
    return report


def run_health(args: argparse.Namespace) -> dict[str, Any]:
    groot_token = args.token if args.token is not None else (os.environ.get("GROOT_API_TOKEN") or None)
    reason_key = args.reason_api_key if args.reason_api_key is not None else (os.environ.get("COSMOS_REASON_API_KEY") or None)
    secrets = [groot_token, reason_key]

    groot_report: dict[str, Any] | None = None
    reason_report: dict[str, Any] | None = None

    jpeg_q = None if (args.no_jpeg or args.jpeg == 0) else int(args.jpeg)

    if not args.skip_groot:
        if args.mock_groot:
            with MockGrootServer(
                api_token=groot_token,
                delay_s=args.mock_groot_delay_ms / 1000.0,
                horizon=args.expected_horizon,
                dof=args.expected_dof,
                fault_mode=args.mock_groot_fault,
            ) as srv:
                groot_report = check_groot_health(
                    host="127.0.0.1",
                    port=srv.port,
                    token=groot_token,
                    timeout_ms=args.timeout_ms,
                    jpeg_quality=jpeg_q,
                    image_size=(args.size[0], args.size[1]),
                    task=args.task,
                    runs=args.runs,
                    expected_horizon=args.expected_horizon,
                    expected_dof=args.expected_dof,
                    max_latency_s=args.groot_max_latency_s,
                )
                groot_report["mock"] = True
                groot_report["jpeg_frames_decoded"] = srv.jpeg_frames_decoded
        else:
            groot_report = check_groot_health(
                host=args.host,
                port=args.port,
                token=groot_token,
                timeout_ms=args.timeout_ms,
                jpeg_quality=jpeg_q,
                image_size=(args.size[0], args.size[1]),
                task=args.task,
                runs=args.runs,
                expected_horizon=args.expected_horizon,
                expected_dof=args.expected_dof,
                max_latency_s=args.groot_max_latency_s,
            )
            groot_report["mock"] = False

    want_reason = bool(args.mock_reason or args.reason_url or args.check_reason)
    if want_reason:
        if args.mock_reason:
            with MockReasonServer(
                model=args.reason_model,
                api_key=reason_key,
                delay_s=args.mock_reason_delay_ms / 1000.0,
                fault_mode=args.mock_reason_fault,
            ) as rsrv:
                reason_report = check_reason_health(
                    endpoint_url=rsrv.base_url,
                    model=args.reason_model,
                    api_key=reason_key,
                    timeout_s=args.reason_timeout_s,
                    max_latency_s=args.reason_max_latency_s,
                    run_infer=not args.reason_skip_infer,
                    image_path=Path(args.reason_image) if args.reason_image else None,
                )
                reason_report["mock"] = True
        else:
            url = args.reason_url or os.environ.get("COSMOS_REASON_URL", "")
            reason_report = check_reason_health(
                endpoint_url=url,
                model=args.reason_model,
                api_key=reason_key,
                timeout_s=args.reason_timeout_s,
                max_latency_s=args.reason_max_latency_s,
                run_infer=not args.reason_skip_infer,
                image_path=Path(args.reason_image) if args.reason_image else None,
            )
            reason_report["mock"] = False

    checks = [c for c in (groot_report, reason_report) if c is not None]
    passed = bool(checks) and all(c["passed"] for c in checks)
    return sanitize_obj(
        {
            "command": "health",
            "passed": passed,
            "groot": groot_report,
            "cosmos_reason": reason_report,
        },
        secrets,
    )


def print_health_summary(report: dict[str, Any]) -> None:
    print("=== Policy Stack Health Check ===")
    g = report.get("groot")
    if g is not None:
        lat = g.get("latency") or {}
        status = "PASS" if g["passed"] else "FAIL"
        print(
            f"[GR00T]  {status}  target={g['host']}:{g['port']} mock={g.get('mock', False)} "
            f"auth={g['auth_configured']} jpeg={g['jpeg_quality']} ping={g['ping_ok']} "
            f"shape={g['action_shape']} finite={g['finite_ok']} "
            f"p50={lat.get('p50_ms', 0.0):.1f}ms p95={lat.get('p95_ms', 0.0):.1f}ms "
            f"(gate < {g['max_latency_s'] * 1000:.0f}ms)"
        )
        for err in g.get("errors") or []:
            print(f"  ERROR: {err}")
    r = report.get("cosmos_reason")
    if r is not None:
        status = "PASS" if r["passed"] else "FAIL"
        inf_str = (
            f"infer_ok={r['infer_ok']} latency={r['infer_latency_s']}s (gate < {r['max_latency_s']:.2f}s)"
            if r["infer_checked"]
            else "infer=skipped"
        )
        print(
            f"[Reason] {status}  url={r['endpoint_url']} mock={r.get('mock', False)} "
            f"auth={r['auth_configured']} models_ok={r['models_ok']} {inf_str}"
        )
        for err in r.get("errors") or []:
            print(f"  ERROR: {err}")
    print(f"OVERALL health: {'PASS' if report['passed'] else 'FAIL'}")


# ---------------------------------------------------------------------------
# Subcommand 2: replay-safety
# ---------------------------------------------------------------------------

def classify_fk_violation(message: str) -> str:
    """Bucket a forgis.fk violation message into a standard safety category."""
    low = message.lower()
    if "no config/floor.json" in low or "touch_off.py" in low or "kinematics file" in low or "camera calibration" in low:
        return "config_or_fence_error"
    if "above the table plane" in low or "above the bin floor plane" in low or "plane near" in low:
        return "floor_clearance"
    if "outside the workspace box" in low or "workspace ceiling" in low:
        return "workspace_bounds"
    if "rad/s cap" in low or "rad/s >" in low:
        return "servo_speed_cap"
    if "outside its limits" in low:
        return "joint_limits"
    if "non-finite" in low or "have shape" in low or "rows, need" in low or "not numbers" in low:
        return "shape_or_non_finite"
    return "other"


def _read_video_frames(video_path: Path, expected_frames: int) -> list[np.ndarray]:
    """Read BGR frames from a LeRobot v2 video file (OpenCV primary, ffmpeg/Pillow fallbacks)."""
    if video_path.suffix.lower() in (".tif", ".tiff", ".gif"):
        from PIL import Image, ImageSequence

        frames_pil: list[np.ndarray] = []
        with Image.open(video_path) as im:
            for frame in ImageSequence.Iterator(im):
                rgb = np.asarray(frame.convert("RGB"), dtype=np.uint8)
                frames_pil.append(np.ascontiguousarray(rgb[..., ::-1]))
                if expected_frames > 0 and len(frames_pil) >= expected_frames:
                    break
        if not frames_pil:
            raise ValueError(f"no frames decoded from {video_path}")
        return frames_pil

    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"cannot open video {video_path}")
        frames: list[np.ndarray] = []
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
                if expected_frames > 0 and len(frames) >= expected_frames:
                    break
        finally:
            cap.release()
        if not frames:
            raise ValueError(f"no frames decoded from {video_path}")
        return frames
    except ImportError:
        pass

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg and ffprobe:
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
             "-of", "csv=s=x:p=0", str(video_path)],
            capture_output=True, text=True, check=True,
        )
        w, h = (int(v) for v in probe.stdout.strip().splitlines()[0].split("x"))
        cmd = [ffmpeg, "-loglevel", "error", "-i", str(video_path), "-f", "rawvideo", "-pix_fmt", "bgr24"]
        if expected_frames > 0:
            cmd += ["-frames:v", str(expected_frames)]
        cmd.append("-")
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        frame_bytes = w * h * 3
        count = len(raw) // frame_bytes
        if count <= 0:
            raise ValueError(f"no frames decoded from {video_path} via ffmpeg")
        arr = np.frombuffer(raw[: count * frame_bytes], dtype=np.uint8).reshape(count, h, w, 3)
        return [arr[i].copy() for i in range(count)]

    raise RuntimeError(
        f"cannot decode {video_path}: neither OpenCV (cv2) nor ffmpeg is installed; "
        "install opencv-python/ffmpeg or pass --allow-blank-video for offline smoke tests"
    )


def load_lerobot_episodes(dataset_dir: Path, max_episodes: int | None = None, allow_blank_video: bool = False) -> tuple[float, list[dict[str, Any]]]:
    """Load episodes from a LeRobot v2 dataset written by scripts/mcap_to_lerobot.py."""
    import pandas as pd

    meta = dataset_dir / "meta"
    info_path = meta / "info.json"
    episodes_path = meta / "episodes.jsonl"
    tasks_path = meta / "tasks.jsonl"
    if not info_path.is_file() or not episodes_path.is_file():
        raise FileNotFoundError(f"not a LeRobot v2 dataset (missing meta/info.json or meta/episodes.jsonl): {dataset_dir}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    fps = float(info.get("fps") or DEFAULT_FPS)
    chunks_size = int(info.get("chunks_size") or 1000)
    data_tpl = str(info.get("data_path") or "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    video_tpl = str(info.get("video_path") or "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4")

    task_map: dict[int, str] = {}
    if tasks_path.is_file():
        for line in tasks_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                task_map[int(rec["task_index"])] = str(rec["task"])

    ep_records = [json.loads(line) for line in episodes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_episodes is not None:
        ep_records = ep_records[: max(0, int(max_episodes))]

    episodes: list[dict[str, Any]] = []
    for rec in ep_records:
        ep_idx = int(rec["episode_index"])
        chunk = ep_idx // chunks_size
        pq_path = dataset_dir / data_tpl.format(episode_chunk=chunk, episode_index=ep_idx)
        if not pq_path.is_file():
            raise FileNotFoundError(f"missing parquet for episode {ep_idx}: {pq_path}")
        df = pd.read_parquet(pq_path)
        states = np.vstack([np.asarray(x, dtype=np.float64) for x in df["observation.state"]])
        actions = np.vstack([np.asarray(x, dtype=np.float64) for x in df["action"]])
        n = len(states)
        task_indices = df["task_index"].to_numpy(dtype=np.int64) if "task_index" in df.columns else np.zeros(n, dtype=np.int64)
        fallback_task = (rec.get("tasks") or [DEFAULT_TASK])[0]
        tasks = [task_map.get(int(ti), fallback_task) for ti in task_indices]

        cam_frames: dict[str, list[np.ndarray]] = {}
        for cam in VIDEO:
            vkey = f"observation.images.{cam}"
            vpath = dataset_dir / video_tpl.format(episode_chunk=chunk, episode_index=ep_idx, video_key=vkey)
            if vpath.is_file():
                frames = _read_video_frames(vpath, expected_frames=n)
                # Pad last frame if video has slightly fewer frames than parquet rows.
                while len(frames) < n:
                    frames.append(frames[-1])
                cam_frames[cam] = frames[:n]
            elif allow_blank_video:
                blank = make_synthetic_bgr(DEFAULT_POLICY_SIZE[0], DEFAULT_POLICY_SIZE[1])
                cam_frames[cam] = [blank] * n
            else:
                raise FileNotFoundError(f"missing video for episode {ep_idx} ({cam}): {vpath}")

        episodes.append({
            "episode_index": ep_idx,
            "source": rec.get("source") or f"episode_{ep_idx:06d}",
            "length": n,
            "states": states,
            "actions": actions,
            "tasks": tasks,
            "frames": cam_frames,
        })
    return fps, episodes


def make_mock_replay_policy(
    mode: str,
    horizon: int = DEFAULT_HORIZON,
    noise_rad: float = 0.0,
    seed: int = 0,
) -> Callable[[dict[str, Any], str, np.ndarray], tuple[list[list[float]], float]]:
    """Create a deterministic offline policy function for replay-safety tests."""
    rng = np.random.default_rng(seed)

    def _policy(obs: dict[str, Any], task: str, gt_chunk: np.ndarray) -> tuple[list[list[float]], float]:
        del task
        cur = np.asarray(obs["position"], dtype=np.float64).reshape(6)
        grip0 = float(gt_chunk[0, 6]) if len(gt_chunk) > 0 else float(obs.get("gripper", 0.0))

        if mode == "gt":
            if len(gt_chunk) >= horizon:
                arm = gt_chunk[:horizon, :6].copy()
            else:
                pad = np.repeat(gt_chunk[-1:, :6], horizon - len(gt_chunk), axis=0)
                arm = np.vstack([gt_chunk[:, :6], pad])
            if noise_rad > 0:
                arm = arm + rng.normal(0.0, noise_rad, size=arm.shape)
            return arm.tolist(), grip0

        if mode == "hold":
            arm = np.repeat(cur[None, :], horizon, axis=0)
            return arm.tolist(), float(obs.get("gripper", 0.0))

        if mode == "unsafe-floor":
            # Pitch shoulder_lift down aggressively so wrist/TCP plunges below the table plane.
            arm = np.repeat(cur[None, :], horizon, axis=0)
            for k in range(horizon):
                arm[k, 1] = min(-0.08, cur[1] + 0.03 * (k + 1))
                arm[k, 2] = max(0.05, cur[2] - 0.02 * (k + 1))
                arm[k, 3] = max(-3.05, cur[3] - 0.02 * (k + 1))
            # Force deep into floor on later rows while keeping inside joint limits.
            arm[-1] = np.radians([-90.0, -5.0, 5.0, -90.0, -90.0, 0.0])
            return arm.tolist(), grip0

        if mode == "unsafe-speed":
            arm = np.repeat(cur[None, :], horizon, axis=0)
            arm[0, 5] = cur[5] + 0.35  # 0.35 rad in 1/15 s = 5.25 rad/s >> 0.5 rad/s cap
            return arm.tolist(), grip0

        if mode == "unsafe-workspace":
            # Rotate shoulder_pan by 180 deg so TCP sits behind the base (y < 0.25 m).
            bad = HOME_JOINTS_RAD.copy()
            bad[0] = math.radians(90.0)
            arm = np.repeat(bad[None, :], horizon, axis=0)
            return arm.tolist(), grip0

        if mode == "nan":
            arm = np.repeat(cur[None, :], horizon, axis=0)
            arm[2, 0] = float("nan")
            return arm.tolist(), grip0

        raise ValueError(f"unknown mock policy mode: {mode!r}")

    return _policy


def evaluate_replay_safety(
    dataset_dir: Path,
    policy_fn: Callable[..., tuple[list[list[float]], float | None]],
    *,
    policy_takes_gt: bool = False,
    stride: int = DEFAULT_HORIZON,
    max_episodes: int | None = None,
    max_chunks: int | None = None,
    floor: Any = None,
    expected_horizon: int = DEFAULT_HORIZON,
    expected_dof: int = DEFAULT_DOF,
    min_fk_pass_rate: float = 1.0,
    max_joint_mae_rad: float | None = None,
    allow_blank_video: bool = False,
) -> dict[str, Any]:
    """Replay LeRobot v2 dataset episodes, compute MAE/MSE, and run forgis.fk.check_batch() on every chunk."""
    fps, episodes = load_lerobot_episodes(dataset_dir, max_episodes=max_episodes, allow_blank_video=allow_blank_video)
    dt = 1.0 / fps

    abs_joint_errs: list[np.ndarray] = []
    sq_joint_errs: list[np.ndarray] = []
    abs_grip_errs: list[float] = []
    sq_grip_errs: list[float] = []
    infer_latencies: list[float] = []

    total_chunks = 0
    safe_chunks = 0
    unsafe_chunks = 0
    non_finite_chunks = 0
    bad_shape_chunks = 0
    violation_counts: Counter[str] = Counter()
    chunks_with_category: Counter[str] = Counter()
    sample_violations: list[dict[str, Any]] = []
    per_episode_summary: list[dict[str, Any]] = []

    stop_early = False
    for ep in episodes:
        ep_chunks = 0
        ep_safe = 0
        ep_errs: list[np.ndarray] = []
        n = ep["length"]
        step_stride = max(1, int(stride))

        for t in range(0, n, step_stride):
            if max_chunks is not None and total_chunks >= max_chunks:
                stop_early = True
                break
            cur_q = ep["states"][t, :6]
            cur_g = float(ep["states"][t, 6])
            task = ep["tasks"][t]
            obs = {
                "position": cur_q,
                "gripper": cur_g,
                "images": {cam: ep["frames"][cam][t] for cam in VIDEO},
            }
            gt_slice = ep["actions"][t : min(n, t + expected_horizon)]

            t0 = time.monotonic()
            try:
                if policy_takes_gt:
                    pred_targets, pred_grip = policy_fn(obs, task, gt_slice)
                else:
                    pred_targets, pred_grip = policy_fn(obs, task)
            except Exception as exc:
                infer_latencies.append(time.monotonic() - t0)
                total_chunks += 1
                ep_chunks += 1
                unsafe_chunks += 1
                violation_counts["policy_error"] += 1
                chunks_with_category["policy_error"] += 1
                if len(sample_violations) < 10:
                    sample_violations.append({
                        "episode_index": ep["episode_index"],
                        "frame_index": t,
                        "reason": f"policy error: {exc}",
                        "categories": ["policy_error"],
                    })
                continue
            infer_latencies.append(time.monotonic() - t0)

            total_chunks += 1
            ep_chunks += 1

            valid_act, act_errs, pred_arr = validate_action_chunk(
                pred_targets, pred_grip, expected_horizon=expected_horizon, expected_dof=expected_dof
            )
            if not valid_act:
                if any("non-finite" in e for e in act_errs):
                    non_finite_chunks += 1
                if any("shape" in e for e in act_errs):
                    bad_shape_chunks += 1

            # Open-loop MAE/MSE on finite overlap with ground truth.
            if pred_arr is not None and pred_arr.ndim == 2 and pred_arr.shape[1] == 6 and np.all(np.isfinite(pred_arr)):
                overlap = min(len(pred_arr), len(gt_slice))
                if overlap > 0:
                    diff = pred_arr[:overlap] - gt_slice[:overlap, :6]
                    abs_joint_errs.append(np.abs(diff))
                    sq_joint_errs.append(diff ** 2)
                    ep_errs.append(np.abs(diff))
            if pred_grip is not None and len(gt_slice) > 0:
                g_arr = np.asarray(pred_grip, dtype=np.float64).reshape(-1)
                if np.all(np.isfinite(g_arr)):
                    g_overlap = min(len(g_arr), len(gt_slice))
                    g_diff = g_arr[:g_overlap] - gt_slice[:g_overlap, 6]
                    abs_grip_errs.extend(np.abs(g_diff).tolist())
                    sq_grip_errs.extend((g_diff ** 2).tolist())

            # Authoritative UR12e safety fence check via forgis.fk.check_batch().
            ok_fk, reason_fk = fk.check_batch(pred_targets, current=cur_q, dt=dt, floor=floor)
            if ok_fk:
                safe_chunks += 1
                ep_safe += 1
            else:
                unsafe_chunks += 1
                chunk_cats: set[str] = set()
                try:
                    detail = fk.evaluate(pred_targets, current=cur_q, dt=dt, floor=floor)
                    viols = detail.get("violations") or [reason_fk]
                except fk.FenceError as exc:
                    viols = [str(exc)]
                except Exception:
                    viols = [reason_fk]

                for msg in viols:
                    cat = classify_fk_violation(msg)
                    violation_counts[cat] += 1
                    chunk_cats.add(cat)
                for cat in chunk_cats:
                    chunks_with_category[cat] += 1
                if len(sample_violations) < 10:
                    sample_violations.append({
                        "episode_index": ep["episode_index"],
                        "frame_index": t,
                        "reason": reason_fk,
                        "categories": sorted(chunk_cats),
                    })

        ep_mae = float(np.concatenate(ep_errs, axis=0).mean()) if ep_errs else None
        per_episode_summary.append({
            "episode_index": ep["episode_index"],
            "source": ep["source"],
            "length": n,
            "chunks": ep_chunks,
            "fk_safe_chunks": ep_safe,
            "fk_pass_rate": round(ep_safe / ep_chunks, 4) if ep_chunks else 0.0,
            "joint_mae_rad": round(ep_mae, 6) if ep_mae is not None else None,
        })
        if stop_early:
            break

    if abs_joint_errs:
        all_abs = np.concatenate(abs_joint_errs, axis=0)
        all_sq = np.concatenate(sq_joint_errs, axis=0)
        per_joint_mae = {name: round(float(all_abs[:, i].mean()), 6) for i, name in enumerate(JOINT_NAMES)}
        per_joint_mse = {name: round(float(all_sq[:, i].mean()), 6) for i, name in enumerate(JOINT_NAMES)}
        overall_joint_mae = round(float(all_abs.mean()), 6)
        overall_joint_mse = round(float(all_sq.mean()), 6)
        overall_joint_mae_deg = round(math.degrees(overall_joint_mae), 4)
    else:
        per_joint_mae = {}
        per_joint_mse = {}
        overall_joint_mae = None
        overall_joint_mse = None
        overall_joint_mae_deg = None

    gripper_mae = round(float(np.mean(abs_grip_errs)), 6) if abs_grip_errs else None
    gripper_mse = round(float(np.mean(sq_grip_errs)), 6) if sq_grip_errs else None
    fk_pass_rate = round(safe_chunks / total_chunks, 6) if total_chunks > 0 else 0.0

    errors: list[str] = []
    if total_chunks == 0:
        errors.append("no chunks evaluated")
    if non_finite_chunks > 0:
        errors.append(f"{non_finite_chunks} chunk(s) had non-finite action values")
    if bad_shape_chunks > 0:
        errors.append(f"{bad_shape_chunks} chunk(s) had unexpected action shape")
    if fk_pass_rate < min_fk_pass_rate:
        errors.append(f"FK safety pass rate {fk_pass_rate:.1%} < required {min_fk_pass_rate:.1%}")
    if max_joint_mae_rad is not None and (overall_joint_mae is None or overall_joint_mae > max_joint_mae_rad):
        errors.append(f"joint MAE {overall_joint_mae} rad > max {max_joint_mae_rad} rad")

    passed = len(errors) == 0
    return {
        "command": "replay-safety",
        "dataset": str(dataset_dir),
        "fps": fps,
        "dt_s": round(dt, 6),
        "episodes_evaluated": len(per_episode_summary),
        "total_chunks": total_chunks,
        "fk_safe_chunks": safe_chunks,
        "fk_unsafe_chunks": unsafe_chunks,
        "fk_pass_rate": fk_pass_rate,
        "min_fk_pass_rate": float(min_fk_pass_rate),
        "non_finite_chunks": non_finite_chunks,
        "bad_shape_chunks": bad_shape_chunks,
        "violation_breakdown": {
            "total_violations_by_category": dict(sorted(violation_counts.items())),
            "unsafe_chunks_by_category": dict(sorted(chunks_with_category.items())),
            "samples": sample_violations,
        },
        "open_loop_metrics": {
            "joint_mae_rad": overall_joint_mae,
            "joint_mae_deg": overall_joint_mae_deg,
            "joint_mse_rad2": overall_joint_mse,
            "per_joint_mae_rad": per_joint_mae,
            "per_joint_mse_rad2": per_joint_mse,
            "gripper_mae": gripper_mae,
            "gripper_mse": gripper_mse,
        },
        "inference_latency": percentile_stats(infer_latencies),
        "per_episode": per_episode_summary,
        "passed": passed,
        "errors": errors,
    }


def _resolve_floor_arg(floor_path: str | None, table_z: float | None) -> Any:
    if floor_path:
        return Path(floor_path)
    if table_z is not None:
        z = float(table_z)
        return {"table_plane_abc": [0.0, 0.0, z], "table_z_m": z}
    return None


def run_replay_safety(args: argparse.Namespace) -> dict[str, Any]:
    groot_token = args.token if args.token is not None else (os.environ.get("GROOT_API_TOKEN") or None)
    secrets = [groot_token]
    floor = _resolve_floor_arg(args.floor, args.table_z)
    dataset_dir = Path(args.dataset)
    jpeg_q = None if (args.no_jpeg or args.jpeg == 0) else int(args.jpeg)

    if args.mock_policy:
        policy_fn = make_mock_replay_policy(
            mode=args.mock_policy,
            horizon=args.expected_horizon,
            noise_rad=args.mock_noise_rad,
            seed=args.seed,
        )
        report = evaluate_replay_safety(
            dataset_dir=dataset_dir,
            policy_fn=policy_fn,
            policy_takes_gt=True,
            stride=args.stride,
            max_episodes=args.max_episodes,
            max_chunks=args.max_chunks,
            floor=floor,
            expected_horizon=args.expected_horizon,
            expected_dof=args.expected_dof,
            min_fk_pass_rate=args.min_fk_pass_rate,
            max_joint_mae_rad=args.max_joint_mae_rad,
            allow_blank_video=args.allow_blank_video,
        )
        report["policy_source"] = f"mock:{args.mock_policy}"
        report["auth_configured"] = False
    else:
        policy = GrootPolicy(
            host=args.host,
            port=args.port,
            timeout_ms=args.timeout_ms,
            api_token=groot_token,
            jpeg_quality=jpeg_q,
        )
        try:
            report = evaluate_replay_safety(
                dataset_dir=dataset_dir,
                policy_fn=policy,
                policy_takes_gt=False,
                stride=args.stride,
                max_episodes=args.max_episodes,
                max_chunks=args.max_chunks,
                floor=floor,
                expected_horizon=args.expected_horizon,
                expected_dof=args.expected_dof,
                min_fk_pass_rate=args.min_fk_pass_rate,
                max_joint_mae_rad=args.max_joint_mae_rad,
                allow_blank_video=args.allow_blank_video,
            )
            report["policy_source"] = f"groot://{args.host}:{args.port}"
            report["auth_configured"] = bool(groot_token)
        finally:
            policy.close()

    report["floor_source"] = (
        str(args.floor)
        if args.floor
        else (f"synthetic_flat_table_z={args.table_z}" if args.table_z is not None else str(fk.FLOOR_JSON))
    )
    return sanitize_obj(report, secrets)


def print_replay_safety_summary(report: dict[str, Any]) -> None:
    m = report["open_loop_metrics"]
    vb = report["violation_breakdown"]
    print("=== Offline FK Safety Replay ===")
    print(f"Dataset: {report['dataset']}  policy={report.get('policy_source')}  floor={report.get('floor_source')}")
    print(
        f"Chunks: {report['fk_safe_chunks']}/{report['total_chunks']} FK-safe "
        f"({report['fk_pass_rate'] * 100:.1f}%, required >= {report['min_fk_pass_rate'] * 100:.1f}%)"
    )
    print(
        f"Open-loop error: joint MAE={m['joint_mae_rad']} rad ({m['joint_mae_deg']} deg), "
        f"joint MSE={m['joint_mse_rad2']} rad^2, gripper MAE={m['gripper_mae']}, MSE={m['gripper_mse']}"
    )
    if m["per_joint_mae_rad"]:
        parts = ", ".join(f"{k}={v:.4f}" for k, v in m["per_joint_mae_rad"].items())
        print(f"Per-joint MAE (rad): {parts}")
    if vb["unsafe_chunks_by_category"]:
        cats = ", ".join(f"{k}={v}" for k, v in vb["unsafe_chunks_by_category"].items())
        print(f"FK violation chunks by category: {cats}")
        for sample in vb["samples"][:5]:
            print(f"  ep {sample['episode_index']} frame {sample['frame_index']}: {sample['reason']}")
    for err in report.get("errors") or []:
        print(f"  ERROR: {err}")
    print(f"OVERALL replay-safety: {'PASS' if report['passed'] else 'FAIL'}")


# ---------------------------------------------------------------------------
# Subcommand 3: latency-gate
# ---------------------------------------------------------------------------

def _connect_live_cells(timeout_control_s: float = 2.0, timeout_cam_s: float = 15.0) -> tuple[Any, dict[str, Any]]:
    """Create dedicated Cell objects per PLAN.md §4 / PR #6 (control timeout=2s, cam1/cam2 timeout=15s)."""
    from forgis.cell import connect

    control = connect(timeout_s=timeout_control_s)
    cam_cells = {
        "cam1": connect(timeout_s=timeout_cam_s),
        "cam2": connect(timeout_s=timeout_cam_s),
    }
    return control, cam_cells


def _run_latency_mode(
    mode: str,
    control_cell: Any,
    cam_cells: dict[str, Any],
    policy: GrootPolicy,
    views: dict[str, View],
    policy_size: tuple[int, int],
    jpeg_quality: int | None,
    task: str,
    runs: int,
    warmup: int,
    expected_horizon: int,
    expected_dof: int,
) -> dict[str, Any]:
    """Run one benchmark mode ('sequential' or 'parallel') and collect per-stage timings."""
    capture_s: list[float] = []
    preprocess_s: list[float] = []
    jpeg_encode_s: list[float] = []
    groot_rtt_s: list[float] = []
    total_s: list[float] = []
    payload_kb: list[float] = []
    errors: list[str] = []

    pool = ThreadPoolExecutor(max_workers=2) if mode == "parallel" else None
    try:
        for i in range(warmup + runs):
            t_iter0 = time.monotonic()

            # Stage 1: 2-camera capture (+ state/gripper read)
            t_cap0 = time.monotonic()
            if pool is not None:
                f1 = pool.submit(cam_cells["cam1"].image, "cam1")
                f2 = pool.submit(cam_cells["cam2"].image, "cam2")
                st = control_cell.state()
                gs = control_cell.gripper_state()
                raw1, raw2 = f1.result(), f2.result()
            else:
                st = control_cell.state()
                gs = control_cell.gripper_state()
                raw1 = cam_cells["cam1"].image("cam1")
                raw2 = cam_cells["cam2"].image("cam2")
            dt_cap = time.monotonic() - t_cap0

            # Stage 2: decode + flip + resize + forgis.camera_view crop/scale
            t_pre0 = time.monotonic()
            img1 = decode_and_preprocess_frame(raw1, "cam1", policy_size, views, flip_cam1=True)
            img2 = decode_and_preprocess_frame(raw2, "cam2", policy_size, views, flip_cam1=True)
            width_m = gs.get("width") if isinstance(gs, dict) else None
            obs: dict[str, Any] = {
                "position": np.asarray(st["position"], dtype=np.float64),
                "gripper_width": width_m,
                "images": {"cam1": img1, "cam2": img2},
            }
            if width_m is None:
                obs["gripper"] = 0.0
            dt_pre = time.monotonic() - t_pre0

            # Stage 3: RGB conversion + JPEG encode (via exact forgis.groot_client.observation)
            t_jpg0 = time.monotonic()
            sent = observation(obs, task, policy.open_m, policy.closed_m, jpeg_quality)
            dt_jpg = time.monotonic() - t_jpg0
            vbytes = sum(
                len(v) if isinstance(v, (bytes, bytearray)) else int(np.asarray(v).nbytes)
                for v in sent["video"].values()
            )

            # Stage 4: GR00T ZMQ get_action round-trip
            t_rtt0 = time.monotonic()
            try:
                action, _info = policy.call("get_action", {"observation": sent, "options": None})
                targets = np.asarray(action["single_arm"], dtype=np.float64)[0].tolist()
                grips = np.asarray(action["gripper"]).reshape(-1)
                grip = float(np.clip(grips[0], 0.0, 1.0)) if len(grips) else None
            except Exception as exc:
                errors.append(f"{mode} iter {i}: get_action failed: {exc}")
                continue
            dt_rtt = time.monotonic() - t_rtt0

            dt_total = time.monotonic() - t_iter0
            ok_act, act_errs, _ = validate_action_chunk(targets, grip, expected_horizon, expected_dof)
            if not ok_act:
                errors.extend(f"{mode} iter {i}: {e}" for e in act_errs)

            if i >= warmup:
                capture_s.append(dt_cap)
                preprocess_s.append(dt_pre)
                jpeg_encode_s.append(dt_jpg)
                groot_rtt_s.append(dt_rtt)
                total_s.append(dt_total)
                payload_kb.append(vbytes / 1024.0)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return {
        "mode": mode,
        "runs": len(total_s),
        "warmup": warmup,
        "payload_kb_mean": round(float(np.mean(payload_kb)), 2) if payload_kb else 0.0,
        "stages": {
            "capture": percentile_stats(capture_s),
            "preprocess": percentile_stats(preprocess_s),
            "jpeg_encode": percentile_stats(jpeg_encode_s),
            "groot_rtt": percentile_stats(groot_rtt_s),
            "total": percentile_stats(total_s),
        },
        "errors": errors,
    }


def _run_dry_servo_check(
    control_cell: Any,
    floor: Any,
    fps: float = DEFAULT_FPS,
    horizon: int = DEFAULT_HORIZON,
) -> dict[str, Any]:
    """Start servo (when ready), send one FK-checked stationary hold batch, and always servo_stop() in finally."""
    st = control_cell.state()
    mode = str(st.get("mode", ""))
    cur_q = [float(v) for v in st["position"]]
    times = [round((k + 1) / fps, 4) for k in range(horizon)]
    positions = [cur_q] * horizon

    fk_ok, fk_reason = fk.check_batch(positions, current=cur_q, times=times, floor=floor)
    result: dict[str, Any] = {
        "arm_mode": mode,
        "fk_ok": fk_ok,
        "fk_reason": fk_reason,
        "servo_start_ok": False,
        "sent": False,
        "servo_latency_ms": None,
        "servo_stop_ok": False,
        "passed": False,
        "error": None,
    }
    if not fk_ok:
        result["error"] = f"stationary hold refused by forgis.fk: {fk_reason}"
        return result
    if mode not in ("ready", "servo"):
        result["error"] = f"arm mode is {mode!r}, expected 'ready' or 'servo'"
        return result

    started_here = False
    try:
        if mode == "ready":
            control_cell.servo_start()
            started_here = True
            result["servo_start_ok"] = True
        else:
            result["servo_start_ok"] = True
        t0 = time.monotonic()
        control_cell.servo(times, positions)
        result["servo_latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
        result["sent"] = True
        result["passed"] = True
    except Exception as exc:
        result["error"] = f"cell.servo failed: {exc}"
    finally:
        if started_here or mode == "servo":
            try:
                control_cell.servo_stop()
                result["servo_stop_ok"] = True
            except Exception as exc:
                result["servo_stop_ok"] = False
                if result["error"] is None:
                    result["error"] = f"cell.servo_stop failed: {exc}"
                result["passed"] = False
    return result


def run_latency_gate(args: argparse.Namespace) -> dict[str, Any]:
    groot_token = args.token if args.token is not None else (os.environ.get("GROOT_API_TOKEN") or None)
    secrets = [groot_token, os.environ.get("CELL_TOKEN")]
    views = {} if args.no_crop else load_views(args.cameras_config)
    policy_size = (args.size[0], args.size[1])
    jpeg_q = None if (args.no_jpeg or args.jpeg == 0) else int(args.jpeg)
    floor = _resolve_floor_arg(args.floor, args.table_z)

    if args.mock_cell:
        mock_cell = MockCell(
            cam_delay_s=args.mock_cam_delay_ms / 1000.0,
            cam_size=(args.mock_cam_size[0], args.mock_cam_size[1]),
        )
        control_cell: Any = mock_cell
        cam_cells: dict[str, Any] = {"cam1": mock_cell, "cam2": mock_cell}
    else:
        control_cell, cam_cells = _connect_live_cells(
            timeout_control_s=args.cell_timeout_control_s,
            timeout_cam_s=args.cell_timeout_cam_s,
        )

    modes = ["sequential", "parallel"] if args.mode == "both" else [args.mode]
    results_by_mode: dict[str, Any] = {}
    dry_servo_res: dict[str, Any] | None = None

    mock_srv = (
        MockGrootServer(
            api_token=groot_token,
            delay_s=args.mock_groot_delay_ms / 1000.0,
            horizon=args.expected_horizon,
            dof=args.expected_dof,
            fault_mode=args.mock_groot_fault,
        )
        if args.mock_groot
        else None
    )
    try:
        if mock_srv is not None:
            host = "127.0.0.1"
            port = mock_srv.start()
        else:
            host = args.host
            port = args.port

        policy = GrootPolicy(
            host=host,
            port=port,
            timeout_ms=args.timeout_ms,
            api_token=groot_token,
            open_m=0.140,
            closed_m=0.0,
            jpeg_quality=jpeg_q,
        )
        try:
            for m in modes:
                results_by_mode[m] = _run_latency_mode(
                    mode=m,
                    control_cell=control_cell,
                    cam_cells=cam_cells,
                    policy=policy,
                    views=views,
                    policy_size=policy_size,
                    jpeg_quality=jpeg_q,
                    task=args.task,
                    runs=args.runs,
                    warmup=args.warmup,
                    expected_horizon=args.expected_horizon,
                    expected_dof=args.expected_dof,
                )
        finally:
            policy.close()

        if args.dry_servo:
            dry_servo_res = _run_dry_servo_check(control_cell, floor=floor, fps=DEFAULT_FPS, horizon=args.expected_horizon)
    finally:
        if mock_srv is not None:
            mock_srv.stop()

    primary_mode = "parallel" if "parallel" in results_by_mode else modes[0]
    primary_total = results_by_mode[primary_mode]["stages"]["total"]
    stat_key = f"{args.gate_stat}_s"
    has_samples = primary_total.get("n", 0) > 0
    measured_s = float(primary_total[stat_key])

    target_pass = has_samples and (measured_s < args.target_s)
    horizon_pass = has_samples and (measured_s < args.horizon_s)
    mode_errors = [e for r in results_by_mode.values() for e in r["errors"]]

    speedup: dict[str, float] | None = None
    if "sequential" in results_by_mode and "parallel" in results_by_mode:
        seq_cap = results_by_mode["sequential"]["stages"]["capture"]["p50_s"]
        par_cap = results_by_mode["parallel"]["stages"]["capture"]["p50_s"]
        seq_tot = results_by_mode["sequential"]["stages"]["total"]["p50_s"]
        par_tot = results_by_mode["parallel"]["stages"]["total"]["p50_s"]
        speedup = {
            "capture_p50_x": round(seq_cap / par_cap, 3) if par_cap > 0 else 0.0,
            "total_p50_x": round(seq_tot / par_tot, 3) if par_tot > 0 else 0.0,
        }

    dry_ok = True if dry_servo_res is None else bool(dry_servo_res["passed"])
    passed = target_pass and horizon_pass and (len(mode_errors) == 0) and dry_ok

    return sanitize_obj(
        {
            "command": "latency-gate",
            "mock_cell": bool(args.mock_cell),
            "mock_groot": bool(args.mock_groot),
            "auth_configured": bool(groot_token),
            "jpeg_quality": jpeg_q,
            "policy_size": list(policy_size),
            "camera_views_applied": sorted(views.keys()),
            "primary_mode": primary_mode,
            "gate_stat": args.gate_stat,
            "gates": {
                "target_s": float(args.target_s),
                "horizon_s": round(float(args.horizon_s), 4),
                "measured_s": round(measured_s, 6),
                "target_pass": target_pass,
                "horizon_pass": horizon_pass,
                "p50_target_pass": float(primary_total["p50_s"]) < args.target_s,
                "p50_horizon_pass": float(primary_total["p50_s"]) < args.horizon_s,
                "p95_target_pass": float(primary_total["p95_s"]) < args.target_s,
                "p95_horizon_pass": float(primary_total["p95_s"]) < args.horizon_s,
            },
            "speedup": speedup,
            "modes": results_by_mode,
            "dry_servo": dry_servo_res,
            "errors": mode_errors + ([dry_servo_res["error"]] if dry_servo_res and dry_servo_res.get("error") else []),
            "passed": passed,
        },
        secrets,
    )


def print_latency_gate_summary(report: dict[str, Any]) -> None:
    print("=== Policy Stack Latency Gate ===")
    print(
        f"Views={report['camera_views_applied']}  size={report['policy_size']}  "
        f"jpeg={report['jpeg_quality']}  mock_cell={report['mock_cell']}  mock_groot={report['mock_groot']}"
    )
    for mode_name, mdata in report["modes"].items():
        print(f"\nMode: {mode_name} (n={mdata['runs']}, payload={mdata['payload_kb_mean']:.1f} KB)")
        print(f"  {'stage':12s} {'p50 (ms)':>10s} {'p95 (ms)':>10s} {'max (ms)':>10s}")
        for stg in ("capture", "preprocess", "jpeg_encode", "groot_rtt", "total"):
            s = mdata["stages"][stg]
            print(f"  {stg:12s} {s['p50_ms']:10.2f} {s['p95_ms']:10.2f} {s['max_ms']:10.2f}")
    if report.get("speedup"):
        sp = report["speedup"]
        print(f"\nParallel vs Sequential speedup (p50): capture={sp['capture_p50_x']:.2f}x, total={sp['total_p50_x']:.2f}x")
    if report.get("dry_servo") is not None:
        ds = report["dry_servo"]
        print(
            f"Dry-servo stationary hold: {'PASS' if ds['passed'] else 'FAIL'} "
            f"(fk_ok={ds['fk_ok']}, servo_start={ds['servo_start_ok']}, "
            f"latency={ds['servo_latency_ms']} ms, servo_stop={ds['servo_stop_ok']})"
        )
    g = report["gates"]
    print(
        f"\nTarget gate  (< {g['target_s']:.2f} s, {report['primary_mode']} {report['gate_stat']}={g['measured_s']:.3f} s): "
        f"{'PASS' if g['target_pass'] else 'FAIL'}"
    )
    print(
        f"Horizon gate (< {g['horizon_s']:.2f} s, {report['primary_mode']} {report['gate_stat']}={g['measured_s']:.3f} s): "
        f"{'PASS' if g['horizon_pass'] else 'FAIL'}"
    )
    print(f"OVERALL latency-gate: {'PASS' if report['passed'] else 'FAIL'}")


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------

def _add_common_json_arg(parser: argparse.ArgumentParser, *, default: Any = None) -> None:
    parser.add_argument("--json-out", default=default, metavar="PATH", help="Write structured JSON report (secrets redacted)")


def _add_groot_conn_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default=os.environ.get("GROOT_HOST", "localhost"), help="GR00T server host")
    parser.add_argument("--port", type=int, default=int(os.environ.get("GROOT_PORT", "5555")), help="GR00T server port")
    parser.add_argument("--token", default=None, help="GR00T API token (defaults to GROOT_API_TOKEN env; never printed)")
    parser.add_argument("--timeout-ms", type=int, default=5000, help="ZMQ request timeout in ms (default 5000)")
    parser.add_argument("--jpeg", type=int, default=90, metavar="QUALITY", help="JPEG quality for GR00T frames (default 90)")
    parser.add_argument("--no-jpeg", action="store_true", help="Send raw uint8 RGB frames instead of JPEG")
    parser.add_argument("--expected-horizon", type=int, default=DEFAULT_HORIZON, help="Expected action chunk steps (default 16)")
    parser.add_argument("--expected-dof", type=int, default=DEFAULT_DOF, help="Expected arm joints per step (default 6)")


def build_parser() -> argparse.ArgumentParser:
    top_common = argparse.ArgumentParser(add_help=False)
    _add_common_json_arg(top_common, default=None)
    sub_common = argparse.ArgumentParser(add_help=False)
    _add_common_json_arg(sub_common, default=argparse.SUPPRESS)

    ap = argparse.ArgumentParser(
        prog="bench_policy_stack.py",
        description="GR00T + Cosmos Reason 2 health check, latency gate, and offline FK safety replay.",
        parents=[top_common],
    )
    sub = ap.add_subparsers(dest="subcommand", required=True)

    # 1. health
    p_health = sub.add_parser("health", help="Verify GR00T ZMQ server and optional Cosmos Reason 2 endpoint", parents=[sub_common])
    _add_groot_conn_args(p_health)
    p_health.add_argument("--size", type=int, nargs=2, default=list(DEFAULT_POLICY_SIZE), metavar=("W", "H"))
    p_health.add_argument("--task", default=DEFAULT_TASK)
    p_health.add_argument("-n", "--runs", type=int, default=3, help="Number of get_action probes (default 3)")
    p_health.add_argument("--groot-max-latency-s", type=float, default=DEFAULT_TARGET_LATENCY_S, help="GR00T p95 gate (s)")
    p_health.add_argument("--skip-groot", action="store_true", help="Skip GR00T ZMQ check")
    p_health.add_argument("--mock-groot", action="store_true", help="Run against local in-process mock GR00T ZMQ server")
    p_health.add_argument("--mock-groot-delay-ms", type=float, default=5.0, help="Mock GR00T inference delay (ms)")
    p_health.add_argument(
        "--mock-groot-fault",
        default="ok",
        choices=("ok", "nan", "bad_shape", "ping_error", "server_error"),
        help="Fault injection mode for --mock-groot",
    )
    p_health.add_argument("--check-reason", action="store_true", help="Also verify Cosmos Reason 2 endpoint (uses COSMOS_REASON_URL)")
    p_health.add_argument("--reason-url", default=None, help="Cosmos Reason 2 OpenAI-compatible base URL")
    p_health.add_argument("--reason-model", default=os.environ.get("COSMOS_REASON_MODEL", "nvidia/Cosmos-Reason2-8B"))
    p_health.add_argument("--reason-api-key", default=None, help="Cosmos Reason 2 Bearer key (defaults to COSMOS_REASON_API_KEY; never printed)")
    p_health.add_argument("--reason-timeout-s", type=float, default=15.0)
    p_health.add_argument("--reason-max-latency-s", type=float, default=DEFAULT_REASON_LATENCY_S, help="Reason 2 latency gate (default 3.0 s)")
    p_health.add_argument("--reason-skip-infer", action="store_true", help="Check GET /v1/models only; skip single-image inference")
    p_health.add_argument("--reason-image", default=None, help="Optional JPEG/PNG image path for Reason 2 inference check")
    p_health.add_argument("--mock-reason", action="store_true", help="Run against local in-process mock Cosmos Reason 2 HTTP server")
    p_health.add_argument("--mock-reason-delay-ms", type=float, default=20.0, help="Mock Reason 2 inference delay (ms)")
    p_health.add_argument(
        "--mock-reason-fault",
        default="ok",
        choices=("ok", "models_500", "infer_500", "bad_json"),
        help="Fault injection mode for --mock-reason",
    )

    # 2. replay-safety
    p_replay = sub.add_parser("replay-safety", help="Replay held-out LeRobot v2 episodes with MAE/MSE and forgis.fk safety checks", parents=[sub_common])
    p_replay.add_argument("dataset", help="Path to LeRobot v2 dataset directory (e.g. $WORK/heldout)")
    _add_groot_conn_args(p_replay)
    p_replay.add_argument("--stride", type=int, default=DEFAULT_HORIZON, help="Frame stride between queried chunks (default 16)")
    p_replay.add_argument("--max-episodes", type=int, default=None, help="Limit number of episodes to replay")
    p_replay.add_argument("--max-chunks", type=int, default=None, help="Limit total chunks to evaluate")
    p_replay.add_argument("--floor", default=None, help="Path to floor.json (defaults to config/floor.json; fails closed if missing)")
    p_replay.add_argument("--table-z", type=float, default=None, help="Synthetic flat table plane z (m) for offline replay when config/floor.json is absent")
    p_replay.add_argument("--min-fk-pass-rate", type=float, default=1.0, help="Required fraction of FK-safe chunks (default 1.0)")
    p_replay.add_argument("--max-joint-mae-rad", type=float, default=None, help="Optional open-loop joint MAE ceiling (rad)")
    p_replay.add_argument(
        "--mock-policy",
        default=None,
        choices=("gt", "hold", "unsafe-floor", "unsafe-speed", "unsafe-workspace", "nan"),
        help="Offline mock policy instead of live GR00T ZMQ server",
    )
    p_replay.add_argument("--mock-noise-rad", type=float, default=0.0, help="Gaussian noise std (rad) added in --mock-policy gt")
    p_replay.add_argument("--seed", type=int, default=0, help="RNG seed for --mock-noise-rad")
    p_replay.add_argument("--allow-blank-video", action="store_true", help="Synthesize blank frames if MP4s are absent")

    # 3. latency-gate
    p_lat = sub.add_parser("latency-gate", help="Benchmark sequential vs parallel 2-camera capture + crop + JPEG + GR00T RTT", parents=[sub_common])
    _add_groot_conn_args(p_lat)
    p_lat.add_argument("--mode", default="both", choices=("both", "sequential", "parallel"), help="Capture benchmark mode (default both)")
    p_lat.add_argument("-n", "--runs", type=int, default=10, help="Measured iterations per mode (default 10)")
    p_lat.add_argument("--warmup", type=int, default=1, help="Warmup iterations per mode (default 1)")
    p_lat.add_argument("--size", type=int, nargs=2, default=list(DEFAULT_POLICY_SIZE), metavar=("W", "H"), help="Policy image W H (default 640 480)")
    p_lat.add_argument("--cameras-config", default=None, help="Path to cameras.json (default config/cameras.json)")
    p_lat.add_argument("--no-crop", action="store_true", help="Disable forgis.camera_view crop")
    p_lat.add_argument("--task", default=DEFAULT_TASK)
    p_lat.add_argument("--target-s", type=float, default=DEFAULT_TARGET_LATENCY_S, help="Target latency gate in seconds (default 0.50)")
    p_lat.add_argument("--horizon-s", type=float, default=DEFAULT_HORIZON_LATENCY_S, help="Chunk horizon gate in seconds (default 16/15 = 1.07)")
    p_lat.add_argument("--gate-stat", default="p95", choices=("p50", "p95"), help="Statistic checked against gates (default p95)")
    p_lat.add_argument("--dry-servo", action="store_true", help="Send one FK-checked stationary hold servo batch and immediately servo_stop()")
    p_lat.add_argument("--floor", default=None, help="Path to floor.json for --dry-servo FK check")
    p_lat.add_argument("--table-z", type=float, default=None, help="Synthetic flat table plane z (m) for --dry-servo FK check")
    p_lat.add_argument("--cell-timeout-control-s", type=float, default=2.0, help="Live control Cell timeout in seconds (default 2.0)")
    p_lat.add_argument("--cell-timeout-cam-s", type=float, default=15.0, help="Live camera Cell timeout in seconds (default 15.0, PR #6)")
    p_lat.add_argument("--mock-cell", action="store_true", help="Use offline mock 2-camera cell")
    p_lat.add_argument("--mock-cam-delay-ms", type=float, default=40.0, help="Simulated per-camera image() delay (ms) for --mock-cell")
    p_lat.add_argument("--mock-cam-size", type=int, nargs=2, default=[1024, 768], metavar=("W", "H"), help="Simulated raw camera resolution")
    p_lat.add_argument("--mock-groot", action="store_true", help="Run against local in-process mock GR00T ZMQ server")
    p_lat.add_argument("--mock-groot-delay-ms", type=float, default=15.0, help="Mock GR00T inference delay (ms)")
    p_lat.add_argument(
        "--mock-groot-fault",
        default="ok",
        choices=("ok", "nan", "bad_shape", "server_error"),
        help="Fault injection mode for --mock-groot",
    )

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    # Support --json-out placed either before or after the subcommand without losing top-level value.
    args = parser.parse_args(argv)
    json_out = args.json_out

    if args.subcommand == "health":
        report = run_health(args)
        print_health_summary(report)
    elif args.subcommand == "replay-safety":
        report = run_replay_safety(args)
        print_replay_safety_summary(report)
    elif args.subcommand == "latency-gate":
        report = run_latency_gate(args)
        print_latency_gate_summary(report)
    else:
        parser.error(f"unknown subcommand: {args.subcommand}")
        return 2

    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
