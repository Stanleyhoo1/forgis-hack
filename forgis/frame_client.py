"""Laptop side of scripts/jetson_frame_server.py: both cameras' newest JPEGs from the cell in one quick request.

    from forgis.frame_client import FrameServerCams
    cams = FrameServerCams("http://192.168.252.41:5570", token=os.environ["CELL_TOKEN"])
    cam1_jpeg, cam2_jpeg = cams.image_pair()             # the newest frames (each at most max_age_s old)
    cam1_jpeg, cam2_jpeg = cams.image_pair(fresh=True)   # frames that reached the Jetson after this request did

The JPEGs are the camera nodes' own /cameras/<cam>/image messages, the ones our recordings (and so the policy's
training data) hold, as they were published: decode them exactly like cell.image()'s. image(camera) makes this a
drop-in for a Cell handle wherever only image() is used. Read-only, standard library only.
"""

from __future__ import annotations

import http.client
import json
import struct
import threading
from typing import Any
from urllib.parse import quote, urlparse


class FrameServerError(RuntimeError):
    pass


class FrameServerCams:
    def __init__(self, url: str, token: str, timeout_s: float = 3.0, max_age_s: float = 1.0) -> None:
        parsed = urlparse(url if "://" in url else f"http://{url}")
        if not parsed.hostname:
            raise ValueError(f"frame server URL without a host: {url!r}")
        if not token:
            raise ValueError("the frame server needs the cell's token")
        self.host = parsed.hostname
        self.port = parsed.port or 5570
        self._token = token
        self.timeout_s = float(timeout_s)
        self.max_age_s = float(max_age_s)
        self._lock = threading.Lock()
        self._conn: http.client.HTTPConnection | None = None

    def __repr__(self) -> str:  # never shows the token
        return f"FrameServerCams(http://{self.host}:{self.port})"

    def _close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def close(self) -> None:
        with self._lock:
            self._close()

    def _get(self, path: str, wait_s: float) -> tuple[int, bytes]:
        headers = {"Authorization": f"Bearer {self._token}"}
        with self._lock:
            for attempt in (0, 1):
                reused = self._conn is not None
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s + wait_s)
                try:
                    self._conn.request("GET", path, headers=headers)
                    resp = self._conn.getresponse()
                    return resp.status, resp.read()
                except TimeoutError as exc:
                    self._close()
                    raise FrameServerError(f"frame server at {self.host}:{self.port} timed out") from exc
                except (http.client.HTTPException, OSError) as exc:
                    self._close()
                    if attempt or not reused:  # a kept-alive connection the server dropped: one retry, fresh
                        raise FrameServerError(f"frame server at {self.host}:{self.port}: {exc}") from exc
        raise FrameServerError("unreachable")  # pragma: no cover

    def frames(
        self, cameras: tuple[str, ...] = ("cam1", "cam2"), fresh: bool = False, wait_s: float = 2.0
    ) -> dict[str, dict[str, Any]]:
        """{camera: {jpeg, format, stamp, age_s}}; FrameServerError for an error, a short reply or a stale frame."""
        path = f"/frames?cams={quote(','.join(cameras))}&fresh={int(bool(fresh))}&timeout={float(wait_s):g}"
        status, body = self._get(path, wait_s)
        if status != 200:
            raise FrameServerError(f"frame server: HTTP {status}: {body[:200].decode(errors='replace').strip()}")
        if len(body) < 4:
            raise FrameServerError("frame server: short reply")
        n = struct.unpack(">I", body[:4])[0]
        meta = json.loads(body[4 : 4 + n])
        at = 4 + n
        out: dict[str, dict[str, Any]] = {}
        for f in meta["frames"]:
            data = body[at : at + int(f["bytes"])]
            at += int(f["bytes"])
            if len(data) != int(f["bytes"]) or not data:
                raise FrameServerError(f"frame server: {f.get('camera')}'s frame is truncated or empty")
            if float(f["age_s"]) > self.max_age_s:
                raise FrameServerError(
                    f"frame server: {f['camera']}'s newest frame is {float(f['age_s']):.2f} s old "
                    f"(> {self.max_age_s:g} s): is its camera node running?"
                )
            out[str(f["camera"])] = {**f, "jpeg": data}
        if set(out) != set(cameras):
            raise FrameServerError(f"frame server: asked for {list(cameras)}, got {sorted(out)}")
        return out

    def image_pair(self, fresh: bool = False) -> tuple[bytes, bytes]:
        got = self.frames(("cam1", "cam2"), fresh=fresh)
        return got["cam1"]["jpeg"], got["cam2"]["jpeg"]

    def image(self, camera: str) -> bytes:
        return self.frames((camera,))[camera]["jpeg"]

    def health(self) -> dict[str, Any]:
        status, body = self._get("/health", 0.0)
        if status != 200:
            raise FrameServerError(f"frame server: HTTP {status}")
        return json.loads(body)
