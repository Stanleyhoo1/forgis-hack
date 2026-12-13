"""HTTP + SSE + camera-poll server for the cell monitor (stdlib only).

Routes:
  GET  /                       index.html
  GET  /static/<file>          static assets
  GET  /events                 Server-Sent Events: 'init' (history) + 'snapshot'
  GET  /api/cam/<cam>.jpg?v=<viewer>[&overlay=detect]  latest frame (ETag/304/204), short request
  POST /api/stop {trigger}     STOP (always available)
  POST /api/action {action, [pose], confirm:true}   (needs --allow-motion)
  POST /api/run/pause {paused} toggle pause-after-cycle latch (cooperative, no --allow-motion)
  POST /api/cameras {paused}   global camera pause
  POST /api/log {level, msg}   client-side event into the log buffer

POSTs require header 'X-Monitor: 1' and a same-origin Origin/Referer (blocks
drive-by posts). With --lan an access key (?key=) is required on every route.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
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
        self._clog = {"n": 0, "t": 0.0, "noted": 0.0}   # /api/log rate limiter

    @property
    def port(self):
        return self.httpd.server_address[1]

    def url(self):
        host = self.httpd.server_address[0]
        if host in ("0.0.0.0", ""):
            host = lan_address()   # 0.0.0.0 isn't an address to open
        u = f"http://{host}:{self.port}/"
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
                elif path.startswith("/api/cam/") and path.endswith(".jpg"):
                    cam = path[len("/api/cam/"):-len(".jpg")]
                    self._cam_jpg(cam)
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
                tab = (self.headers.get("X-Monitor-Tab") or "")[:6]
                if path == "/api/stop":
                    trigger = str(body.get("trigger"))
                    if trigger not in ("button", "Space", "Escape"):
                        trigger = "unknown"
                    t_recv = time.monotonic()
                    res = outer.hub.stop(trigger=trigger, tab=tab,
                                         ip=self.client_address[0], t_start=t_recv)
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
                    res = outer.hub.action(str(body.get("action")), tab=tab, pose=body.get("pose"))
                    code = int(res.get("status", 200)) if not res.get("ok") else 200
                    self._send(code, json.dumps(res), JSON_CT)
                elif path == "/api/run/pause":
                    res = outer.hub.set_pause_after_cycle(bool(body.get("paused")), tab=tab)
                    if res.get("ok"):
                        code = 200
                    else:
                        code = int(res.get("status", 500))
                    self._send(code, json.dumps(res), JSON_CT)
                elif path == "/api/log":
                    self._client_log(body)
                else:
                    self._send(404, "not found")

            def _client_log(self, body):
                """A page-posted event: source forced 'client', level clamped, ≤ 20/s."""
                now = time.monotonic()
                if now - outer._clog["t"] > 1.0:
                    outer._clog["t"], outer._clog["n"] = now, 0
                outer._clog["n"] += 1
                if outer._clog["n"] > 20:
                    if now - outer._clog["noted"] > 10.0:
                        outer._clog["noted"] = now
                        outer.hub.logs.add("warn", "client", "client log rate-limited")
                    self._send(204, b"")
                    return
                level = str(body.get("level"))
                if level not in ("info", "warn", "error"):
                    level = "info"
                msg = str(body.get("msg", ""))[:500]
                tab = (self.headers.get("X-Monitor-Tab") or "")[:6]
                if tab:
                    msg = f"tab {tab}: {msg}"[:500]
                outer.hub.logs.add(level, "client", msg)
                self._send(200, json.dumps({"ok": True}), JSON_CT)

            def _cam_jpg(self, cam):
                """A short poll: never blocks, the ?v= viewer id leases the feed."""
                if cam not in outer.hub.cams:
                    self._send(404, "unknown camera")
                    return
                q = parse_qs(urlparse(self.path).query)
                viewer = q.get("v", [""])[0]
                overlay = (q.get("overlay", [""])[0] or "").strip().lower()
                if cam == "cam2" and overlay == "detect":
                    data, etag, age, not_mod = outer.hub.cam_poll_overlay(
                        cam, viewer, "detect", if_none_match=self.headers.get("If-None-Match")
                    )
                    if not_mod:
                        self._send(304, b"")
                        return
                    if data is None:
                        self._send(204, b"")
                        return
                else:
                    data, etag, age = outer.hub.cam_poll(cam, viewer)
                    if data is None:
                        self._send(204, b"")
                        return
                    if self.headers.get("If-None-Match") == etag:
                        self._send(304, b"")
                        return
                self._send(200, data, "image/jpeg",
                           {"ETag": etag,
                            "X-Frame-Age": f"{age:.3f}" if age is not None else ""})

            # ----- streaming
            def _sse(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                hub = outer.hub
                q = parse_qs(urlparse(self.path).query)
                tab = (q.get("v", [""])[0] or "")[:6]
                hub.client_connected(tab)
                snap, ver = hub.snapshot
                last_id = 0
                try:
                    logs = hub.logs.all()
                    if logs:
                        last_id = logs[-1]["id"]
                    init = {"history": hub.history, "snapshot": snap, "logs": logs}
                    self.wfile.write(b"event: init\ndata: " +
                                     json.dumps(init).encode() + b"\n\n")
                    self.wfile.flush()
                    while True:
                        prev = ver
                        snap, ver = hub.wait_version(ver, timeout=0.5)
                        if self.wfile.closed:
                            break
                        # a ping even with no new snapshot: a closed tab is detected
                        # within ~1 s of its last write, also when the cell is down
                        line = (b"event: snapshot\ndata: " + json.dumps(snap).encode()
                                if ver != prev else b": ping")
                        self.wfile.write(line + b"\n\n")
                        new = hub.logs.since(last_id)
                        if new:
                            last_id = new[-1]["id"]
                            self.wfile.write(b"event: logs\ndata: " +
                                             json.dumps(new).encode() + b"\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    hub.client_disconnected(tab)

        return Handler

    def serve_forever(self):
        self.httpd.serve_forever()

    def start_background(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()


def lan_address():
    """This laptop's LAN IP: a UDP 'connect' picks the route's source address
    without sending a packet; falls back to hostname, then loopback."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect((os.environ.get("CELL_HOST") or "10.255.255.255", 1))
            return s.getsockname()[0]
        finally:
            s.close()
    except OSError:
        pass
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"
