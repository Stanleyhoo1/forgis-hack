"""HTTP + SSE + MJPEG server for the cell monitor (stdlib only).

Routes:
  GET  /                       index.html
  GET  /static/<file>          static assets
  GET  /events                 Server-Sent Events: 'init' (history) + 'snapshot'
  GET  /cam/<cam1|cam2>.mjpg   multipart stream (an open stream = a subscriber)
  POST /api/stop               STOP (always available)
  POST /api/action {action, confirm:true}   (needs --allow-motion)
  POST /api/cameras {paused}   global camera pause

POSTs require header 'X-Monitor: 1' and a same-origin Origin/Referer (blocks
drive-by posts). With --lan an access key (?key=) is required on every route.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

STATIC = Path(__file__).resolve().parent / "static"
JSON_CT = "application/json"
LOOPBACK = ("127.0.0.1", "localhost", "::1")
MAX_BODY = 64 * 1024


class MonitorServer:
    def __init__(self, hub, host="127.0.0.1", port=8090, lan=False):
        self.hub = hub
        # any non-loopback bind is reachable from the network: always require the key
        lan = lan or host not in LOOPBACK
        self.lan = lan
        self.key = secrets.token_urlsafe(12) if lan else None
        self.httpd = ThreadingHTTPServer((host, port), self._handler_cls())
        self.httpd.daemon_threads = True

    @property
    def port(self):
        return self.httpd.server_address[1]

    def url(self):
        u = f"http://{self.httpd.server_address[0]}:{self.port}/"
        return u + (f"?key={self.key}" if self.key else "")

    def _handler_cls(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            # socket timeout: an idle or stalled connection can't pin a thread forever
            timeout = 30

            def log_message(self, *a):  # quiet
                pass

            # ----- helpers
            def _key_ok(self):
                if not outer.key:
                    # loopback only: refuse foreign Host names (DNS rebinding)
                    host = urlparse("//" + self.headers.get("Host", "")).hostname
                    return host in LOOPBACK
                if urlparse(self.path).path.startswith("/static/"):
                    return True  # public code/CSS; index.html loads them without ?key=
                q = parse_qs(urlparse(self.path).query)
                return secrets.compare_digest(q.get("key", [""])[0], outer.key)

            def _send(self, code, body=b"", ct="text/plain; charset=utf-8", extra=None):
                if isinstance(body, str):
                    body = body.encode()
                self.send_response(code)
                self.send_header("Content-Type", ct)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def _deny(self, code=403, msg="forbidden"):
                self._send(code, json.dumps({"ok": False, "error": msg}), JSON_CT)

            def _post_ok(self):
                if self.headers.get("X-Monitor") != "1":
                    self._deny(403, "missing X-Monitor header")
                    return False
                # same-origin: Origin/Referer (when present) must match Host
                host = self.headers.get("Host", "")
                for h in ("Origin", "Referer"):
                    v = self.headers.get(h)
                    if v and urlparse(v).netloc != host:
                        self._deny(403, f"cross-origin {h}")
                        return False
                return True

            def _json_body(self):
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = 0
                n = max(0, min(n, MAX_BODY))
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                except Exception:
                    return {}
                return body if isinstance(body, dict) else {}

            # ----- routes
            def do_GET(self):
                if not self._key_ok():
                    self._deny(401, "bad or missing key")
                    return
                path = urlparse(self.path).path
                if path in ("/", "/index.html"):
                    self._send(200, (STATIC / "index.html").read_bytes(),
                               "text/html; charset=utf-8")
                elif path.startswith("/static/"):
                    try:
                        f = (STATIC / path[len("/static/"):]).resolve()
                        ok = f.is_file() and STATIC in f.parents
                    except (OSError, ValueError):  # e.g. an embedded NUL byte
                        ok = False
                    if ok:
                        ct = {".js": "text/javascript", ".css": "text/css",
                              ".html": "text/html"}.get(f.suffix, "application/octet-stream")
                        self._send(200, f.read_bytes(), ct)
                    else:
                        self._send(404, "not found")
                elif path == "/events":
                    self._sse()
                elif path.startswith("/cam/") and path.endswith(".mjpg"):
                    cam = path[len("/cam/"):-len(".mjpg")]
                    if cam not in outer.hub.cams:
                        self._send(404, "unknown camera")
                    else:
                        self._mjpg(cam)
                else:
                    self._send(404, "not found")

            def do_POST(self):
                if not self._key_ok():
                    self._deny(401, "bad or missing key")
                    return
                if not self._post_ok():
                    return
                path = urlparse(self.path).path
                body = self._json_body()
                if path == "/api/stop":
                    res = outer.hub.stop()
                    # ok only when the cell answered the arm's stop (else the page says so)
                    ok = not str(res.get("stop", "")).startswith("error:")
                    self._send(200 if ok else 502, json.dumps({"ok": ok, "results": res}),
                               JSON_CT)
                elif path == "/api/cameras":
                    outer.hub.set_cam_pause(bool(body.get("paused")))
                    self._send(200, json.dumps({"ok": True,
                                                "paused": bool(body.get("paused"))}), JSON_CT)
                elif path == "/api/action":
                    if not outer.hub.allow_motion:
                        self._deny(403, "motion disabled (no --allow-motion)")
                        return
                    if not body.get("confirm"):
                        self._deny(400, "confirm:true required")
                        return
                    self._send(200, json.dumps(outer.hub.action(str(body.get("action")))),
                               JSON_CT)
                else:
                    self._send(404, "not found")

            # ----- streaming
            def _sse(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                hub = outer.hub
                snap, ver = hub.snapshot
                try:
                    init = {"history": hub.history, "snapshot": snap}
                    self.wfile.write(b"event: init\ndata: " +
                                     json.dumps(init).encode() + b"\n\n")
                    self.wfile.flush()
                    while True:
                        snap, ver = hub.wait_version(ver)
                        if self.wfile.closed:
                            break
                        self.wfile.write(b"event: snapshot\ndata: " +
                                         json.dumps(snap).encode() + b"\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _mjpg(self, cam):
                self.send_response(200)
                self.send_header("Content-Type",
                                 "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                hub = outer.hub
                hub.cam_subscribe(cam)
                seq = 0
                try:
                    while True:
                        data, seq = hub.cam_wait_frame(cam, seq)
                        if data is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         b"Content-Length: " + str(len(data)).encode() +
                                         b"\r\n\r\n" + data + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    hub.cam_unsubscribe(cam)

        return Handler

    def serve_forever(self):
        self.httpd.serve_forever()

    def start_background(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
