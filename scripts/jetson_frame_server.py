#!/usr/bin/env python3
"""Runs ON the cell's Jetson: hands our laptop the cameras' newest JPEGs, quickly. Read-only: it subscribes to two
image topics and serves HTTP; it publishes nothing, calls no service and never touches the robot.

Why: the gateway's image() takes a full snapshot from the camera node per call, one call at a time; measured on the
Jetson itself (2026-12-12) that took 0.03-4.15 s, and 3-6.6 s from the laptop. The camera nodes already publish every
frame as a JPEG on /cameras/<cam>/image (640 x 480, 15 fps) and those are the very bytes our
recordings, and so the policy's training data, hold. This keeps the newest one per camera and answers a request for
both in one reply (~100 KB, ~0.1 s over the venue Wi-Fi), optionally waiting for frames newer than the request.

The camera nodes publish that topic only in DATASET mode. They start in full mode (after a Jetson, cell or camera-node
restart) and a recording switches them to dataset mode, where they stay. So after a restart, start and stop a short
recording (or set the mode) before using this; until then every request answers 503 and /health says so.

    source /opt/ros/jazzy/setup.bash; source ~/cell/ros2_ws/install/setup.bash
    export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
    python3 jetson_frame_server.py --bind 192.168.252.41          # the Jetson's Wi-Fi address; never 0.0.0.0

GET /frames?cams=cam1,cam2&fresh=0|1&timeout=S   (Authorization: Bearer <the cell's gateway token>)
  200: 4-byte big-endian length, that many bytes of JSON
       {"frames": [{camera, bytes, format, stamp, age_s, capture_age_s}, ...]}, then each frame's JPEG bytes in that
       order. fresh=1 waits (up to timeout, at most 5 s) for a frame on each camera CAPTURED after the request
       arrived (its header stamp, on the Jetson's clock; by arrival if the stamps are on another clock). age_s: since
       the server received the frame; capture_age_s: since it was captured (None if the stamps aren't Jetson time).
  401 without the token, 400 for an unknown camera, 503 when a camera sent nothing (new) in time.
GET /health: the same token; JSON with each camera's frame count and the age of its newest frame.

Laptop side: forgis/frame_client.py (FrameServerCams); scripts/operator_ui.py --frame-server http://<jetson>:5570.
Standard library + rclpy only (the Jetson's ROS Python), so it runs from a plain copy of this one file.
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

CAMERAS = ("cam1", "cam2")
DEFAULT_PORT = 5570
MAX_WAIT_S = 5.0
MAX_CONNECTIONS = 8  # our laptop needs 1-2; anything beyond is refused at once (no thread, no fd kept)
IDLE_TIMEOUT_S = 10.0  # a connection that sends nothing (or half a request) for this long is closed
MAX_CLOCK_SKEW_S = 2.0  # stamps further than this from the Jetson's clock aren't Jetson time: fall back to arrival
CAMERA_MODE_HINT = (
    "the cameras publish /cameras/<cam>/image only in dataset mode, and start in full mode after a restart: "
    "start and stop a short recording (or set the cameras to dataset mode)"
)


class LatestFrames:
    """The newest frame per camera, and a count of frames so a request can wait for one newer than itself."""

    def __init__(self, cameras: tuple[str, ...] = CAMERAS) -> None:
        self._cond = threading.Condition()
        # (jpeg, header stamp s, monotonic receipt, format, wall-clock receipt minus stamp)
        self._frames: dict[str, tuple[bytes, float, float, str, float] | None] = {c: None for c in cameras}
        self._count = {c: 0 for c in cameras}

    @property
    def cameras(self) -> tuple[str, ...]:
        return tuple(self._frames)

    def put(self, camera: str, data: Any, stamp_s: float, fmt: str = "jpeg") -> None:
        """A new frame (its bytes, its header stamp in s) from a camera's topic."""
        frame = (bytes(data), float(stamp_s), time.monotonic(), str(fmt), time.time() - float(stamp_s))
        with self._cond:
            self._frames[camera] = frame
            self._count[camera] += 1
            self._cond.notify_all()

    def get(
        self, cameras: list[str], fresh: bool, timeout_s: float
    ) -> tuple[dict[str, dict[str, Any]] | None, list[str]]:
        """({camera: {jpeg, format, stamp, age_s, capture_age_s}}, []) or (None, the cameras with nothing (new) in time).

        fresh: a frame captured after this call (by its stamp, when the stamps are on this clock), not merely one
        received after it: the camera pipeline takes 40-480 ms from capture to publish.
        """
        deadline = time.monotonic() + max(0.0, timeout_s)
        asked = time.time()

        def is_new(c: str, seen: int) -> bool:
            f = self._frames[c]
            if f is None or self._count[c] <= seen:
                return False
            return not fresh or abs(f[4]) > MAX_CLOCK_SKEW_S or f[1] >= asked

        with self._cond:
            seen = {c: self._count[c] if fresh else 0 for c in cameras}
            while True:
                missing = [c for c in cameras if not is_new(c, seen[c])]
                if not missing:
                    break
                left = deadline - time.monotonic()
                if left <= 0:
                    return None, missing
                self._cond.wait(left)
            now, wall = time.monotonic(), time.time()
            out = {}
            for c in cameras:
                data, stamp, received, fmt, skew = self._frames[c]  # type: ignore[misc]
                capture_age = round(wall - stamp, 4) if abs(skew) <= MAX_CLOCK_SKEW_S else None
                out[c] = {"jpeg": data, "format": fmt, "stamp": stamp, "age_s": round(now - received, 4),
                          "capture_age_s": capture_age}
            return out, []

    def health(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._cond:
            out: dict[str, Any] = {
                c: {"frames": self._count[c], "age_s": None if f is None else round(now - f[2], 3),
                    "stamp_skew_s": None if f is None else round(f[4], 3)}
                for c, f in self._frames.items()
            }
        stale = [c for c, h in out.items() if h["age_s"] is None or h["age_s"] > 1.0]
        if stale:
            out["problem"] = f"no recent frames from {stale}: {CAMERA_MODE_HINT}"
        return out


def encode_reply(frames: dict[str, dict[str, Any]]) -> bytes:
    meta = {
        "frames": [
            {"camera": c, "bytes": len(f["jpeg"]), "format": f["format"], "stamp": f["stamp"], "age_s": f["age_s"],
             "capture_age_s": f.get("capture_age_s")}
            for c, f in frames.items()
        ]
    }
    head = json.dumps(meta).encode()
    return struct.pack(">I", len(head)) + head + b"".join(f["jpeg"] for f in frames.values())


def make_handler(frames: LatestFrames, token: str) -> type[BaseHTTPRequestHandler]:
    if not token:
        raise ValueError("refusing to serve without a token")
    expected = f"Bearer {token}".encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive: no new connection per observation
        timeout = IDLE_TIMEOUT_S  # idle or half-sent connections (and keep-alives Wi-Fi lost) don't hold a thread

        def log_message(self, *_args: Any) -> None:  # quiet (and never logs headers)
            pass

        def _send(self, code: int, body: bytes, kind: str = "text/plain") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            if not hmac.compare_digest(self.headers.get("Authorization", "").encode(), expected):
                return self._send(401, b"unauthorised\n")
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/health":
                return self._send(200, json.dumps(frames.health()).encode(), "application/json")
            if url.path != "/frames":
                return self._send(404, b"not found: /frames or /health\n")
            cams = [c for c in query.get("cams", [",".join(frames.cameras)])[0].split(",") if c]
            unknown = [c for c in cams if c not in frames.cameras]
            if unknown or not cams or len(set(cams)) != len(cams):
                return self._send(400, f"cameras must be distinct names from {list(frames.cameras)}\n".encode())
            fresh = query.get("fresh", ["0"])[0].lower() in ("1", "true", "yes")
            try:
                wait_s = min(MAX_WAIT_S, max(0.0, float(query.get("timeout", ["2"])[0])))
            except ValueError:
                return self._send(400, b"timeout must be a number of seconds\n")
            got, missing = frames.get(cams, fresh, wait_s)
            if got is None:
                what = "frame captured after the request" if fresh else "frame"
                return self._send(503, f"no {what} from {missing} within {wait_s:g} s ({CAMERA_MODE_HINT}?)\n".encode())
            return self._send(200, encode_reply(got), "application/octet-stream")

    return Handler


class CappedServer(ThreadingHTTPServer):
    """At most max_connections at once (the rest are closed on accept, so they hold no thread or fd), optionally only
    from allowed networks; the disconnects of a flaky Wi-Fi aren't logged as tracebacks."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], handler: Any, max_connections: int = MAX_CONNECTIONS,
                 allow: list[str] | None = None) -> None:
        self._slots = threading.BoundedSemaphore(max_connections)
        self._held: set[int] = set()
        self._held_lock = threading.Lock()
        self._allow = [ipaddress.ip_network(a, strict=False) for a in (allow or [])]
        super().__init__(address, handler)

    def verify_request(self, request: Any, client_address: Any) -> bool:
        if self._allow and not any(ipaddress.ip_address(client_address[0]) in net for net in self._allow):
            return False
        if not self._slots.acquire(blocking=False):
            return False
        with self._held_lock:
            self._held.add(id(request))
        return True

    def shutdown_request(self, request: Any) -> None:
        with self._held_lock:
            held = id(request) in self._held
            self._held.discard(id(request))
        try:
            super().shutdown_request(request)
        finally:
            if held:
                self._slots.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        import sys

        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError, socket.timeout)):
            return
        print(f"frame server: error from {client_address[0]}: {exc!r}", flush=True)


def is_every_address(bind: str) -> bool:
    try:
        return ipaddress.ip_address(socket.gethostbyname(bind)).is_unspecified
    except (OSError, ValueError):
        return bind in ("", "::")


def serve(frames: LatestFrames, bind: str, port: int, token: str, allow: list[str] | None = None,
          max_connections: int = MAX_CONNECTIONS) -> ThreadingHTTPServer:
    """Start the HTTP server in a thread of its own; returns it (shutdown() ends it)."""
    if not bind or bind == "::" or is_every_address(bind):
        raise ValueError("refusing to listen on every address: pass the Jetson's Wi-Fi address (as the gateway does)")
    server = CappedServer((bind, port), make_handler(frames, token), max_connections=max_connections, allow=allow)
    threading.Thread(target=server.serve_forever, name="frame-server", daemon=True).start()
    return server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bind", required=True, help="the Jetson's Wi-Fi address (never 0.0.0.0)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--token-file", default="~/cell_data/gateway_token", help="the token our laptop must send")
    ap.add_argument("--allow", action="append", default=[], help="only answer these addresses/networks (repeatable), "
                    "e.g. --allow 192.168.252.90; default any (the token still applies)")
    args = ap.parse_args(argv)
    token = Path(args.token_file).expanduser().read_text().strip()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage

    rclpy.init()
    node = Node("forgis_frame_server")
    frames = LatestFrames(CAMERAS)
    for cam in CAMERAS:
        node.create_subscription(
            CompressedImage,
            f"/cameras/{cam}/image",
            lambda msg, cam=cam: frames.put(
                cam, msg.data, msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, msg.format
            ),
            # best effort like the publisher, depth 1: after a stall only the newest frame arrives, not a backlog
            QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                       durability=DurabilityPolicy.VOLATILE),
        )
    server = serve(frames, args.bind, args.port, token, allow=args.allow)
    print(f"serving {list(CAMERAS)} on http://{args.bind}:{args.port}/frames (read-only)", flush=True)
    try:
        from rclpy.executors import ExternalShutdownException
    except ImportError:  # pragma: no cover (older rclpy)
        ExternalShutdownException = KeyboardInterrupt  # type: ignore[misc,assignment]  # noqa: N806
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):  # Ctrl-C or SIGTERM: a clean exit
        pass
    finally:
        server.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
