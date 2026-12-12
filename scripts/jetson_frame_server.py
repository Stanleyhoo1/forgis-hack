#!/usr/bin/env python3
"""Runs ON the cell's Jetson: hands our laptop the cameras' newest JPEGs, quickly. Read-only: it subscribes to two
image topics and serves HTTP; it publishes nothing, calls no service and never touches the robot.

Why: the gateway's image() takes a full snapshot from the camera node per call, one call at a time; measured on the
Jetson itself (2026-12-12) that took 0.03-4.15 s, and 3-6.6 s from the laptop. The camera nodes already publish every
frame as a JPEG on /cameras/<cam>/image (dataset mode: 1024 x 768, 15 fps) and those are the very bytes our
recordings, and so the policy's training data, hold. This keeps the newest one per camera and answers a request for
both in one reply (~100 KB, ~0.2 s over the venue Wi-Fi), optionally waiting for frames newer than the request.

    source /opt/ros/jazzy/setup.bash; source ~/cell/ros2_ws/install/setup.bash
    export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
    python3 jetson_frame_server.py --bind 192.168.252.41          # the Jetson's Wi-Fi address; never 0.0.0.0

GET /frames?cams=cam1,cam2&fresh=0|1&timeout=S   (Authorization: Bearer <the cell's gateway token>)
  200: 4-byte big-endian length, that many bytes of JSON {"frames": [{camera, bytes, format, stamp, age_s}, ...]},
       then each frame's JPEG bytes in that order. fresh=1 waits (up to timeout, at most 5 s) for a frame on each
       camera that arrived after the request did; age_s is how long ago the server received the frame it sends.
  401 without the token, 400 for an unknown camera, 503 when a camera sent nothing (new) in time.
GET /health: the same token; JSON with each camera's frame count and the age of its newest frame.

Laptop side: forgis/frame_client.py (FrameServerCams); scripts/operator_ui.py --frame-server http://<jetson>:5570.
Standard library + rclpy only (the Jetson's ROS Python), so it runs from a plain copy of this one file.
"""

from __future__ import annotations

import argparse
import hmac
import json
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


class LatestFrames:
    """The newest frame per camera, and a count of frames so a request can wait for one newer than itself."""

    def __init__(self, cameras: tuple[str, ...] = CAMERAS) -> None:
        self._cond = threading.Condition()
        self._frames: dict[str, tuple[bytes, float, float, str] | None] = {c: None for c in cameras}
        self._count = {c: 0 for c in cameras}

    @property
    def cameras(self) -> tuple[str, ...]:
        return tuple(self._frames)

    def put(self, camera: str, data: Any, stamp_s: float, fmt: str = "jpeg") -> None:
        """A new frame (its bytes, its header stamp in s) from a camera's topic."""
        frame = (bytes(data), float(stamp_s), time.monotonic(), str(fmt))
        with self._cond:
            self._frames[camera] = frame
            self._count[camera] += 1
            self._cond.notify_all()

    def get(
        self, cameras: list[str], fresh: bool, timeout_s: float
    ) -> tuple[dict[str, dict[str, Any]] | None, list[str]]:
        """({camera: {jpeg, format, stamp, age_s}}, []) or (None, the cameras that sent nothing (new) in time)."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cond:
            seen = {c: self._count[c] if fresh else 0 for c in cameras}
            while True:
                missing = [c for c in cameras if self._frames[c] is None or self._count[c] <= seen[c]]
                if not missing:
                    break
                left = deadline - time.monotonic()
                if left <= 0:
                    return None, missing
                self._cond.wait(left)
            now = time.monotonic()
            out = {}
            for c in cameras:
                data, stamp, received, fmt = self._frames[c]  # type: ignore[misc]
                out[c] = {"jpeg": data, "format": fmt, "stamp": stamp, "age_s": round(now - received, 4)}
            return out, []

    def health(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._cond:
            return {
                c: {"frames": self._count[c], "age_s": None if f is None else round(now - f[2], 3)}
                for c, f in self._frames.items()
            }


def encode_reply(frames: dict[str, dict[str, Any]]) -> bytes:
    meta = {
        "frames": [
            {"camera": c, "bytes": len(f["jpeg"]), "format": f["format"], "stamp": f["stamp"], "age_s": f["age_s"]}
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
            fresh = query.get("fresh", ["0"])[0] == "1"
            try:
                wait_s = min(MAX_WAIT_S, max(0.0, float(query.get("timeout", ["2"])[0])))
            except ValueError:
                return self._send(400, b"timeout must be a number of seconds\n")
            got, missing = frames.get(cams, fresh, wait_s)
            if got is None:
                what = "a frame newer than the request" if fresh else "any frame"
                return self._send(503, f"no {what} from {missing} within {wait_s:g} s\n".encode())
            return self._send(200, encode_reply(got), "application/octet-stream")

    return Handler


def serve(frames: LatestFrames, bind: str, port: int, token: str) -> ThreadingHTTPServer:
    """Start the HTTP server in a thread of its own; returns it (shutdown() ends it)."""
    if bind in ("", "0.0.0.0", "::"):
        raise ValueError("refusing to listen on every address: pass the Jetson's Wi-Fi address (as the gateway does)")
    server = ThreadingHTTPServer((bind, port), make_handler(frames, token))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="frame-server", daemon=True).start()
    return server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bind", required=True, help="the Jetson's Wi-Fi address (never 0.0.0.0)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--token-file", default="~/cell_data/gateway_token", help="the token our laptop must send")
    args = ap.parse_args(argv)
    token = Path(args.token_file).expanduser().read_text().strip()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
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
            qos_profile_sensor_data,  # as the camera node publishes them: the newest matter, none re-sent
        )
    server = serve(frames, args.bind, args.port, token)
    print(f"serving {list(CAMERAS)} on http://{args.bind}:{args.port}/frames (read-only)", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
