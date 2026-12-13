"""Laptop side of scripts/jetson_frame_server.py: both cameras' newest JPEGs from the cell in one quick request.

    from forgis.frame_client import FrameServerCams
    cams = FrameServerCams("http://192.168.252.41:5570", token=os.environ["CELL_TOKEN"])
    cam1_jpeg, cam2_jpeg = cams.image_pair()             # the newest frames (each captured at most max_age_s ago)
    cam1_jpeg, cam2_jpeg = cams.image_pair(fresh=True)   # frames captured after this request reached the Jetson

The JPEGs are the camera nodes' own /cameras/<cam>/image messages, the ones our recordings (and so the policy's
training data) hold, as they were published: decode them exactly like cell.image()'s. image(camera) makes this a
drop-in for a Cell handle wherever only image() is used. Read-only, standard library only.
"""

from __future__ import annotations

import http.client
import json
import math
import struct
import threading
from typing import Any
from urllib.parse import quote, urlparse


class FrameServerError(RuntimeError):
    pass


class FrameServerCams:
    def __init__(self, url: str, token: str, timeout_s: float = 3.0, max_age_s: float = 0.5,
                 max_pair_skew_s: float = 0.25) -> None:
        parsed = urlparse(url if "://" in url else f"http://{url}")
        if not parsed.hostname:
            raise ValueError(f"frame server URL without a host: {url!r}")
        if not token:
            raise ValueError("the frame server needs the cell's token")
        self.host = parsed.hostname
        self.port = parsed.port or 5570
        self._token = token
        self.timeout_s = float(timeout_s)
        self.max_age_s = float(max_age_s)  # capture age when the server reports it (else time since receipt)
        self.max_pair_skew_s = float(max_pair_skew_s)  # cam1 vs cam2 capture times (training's worst gap: 0.16 s)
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
                elif self._conn.sock is not None:
                    self._conn.sock.settimeout(self.timeout_s + wait_s)  # this call's wait, not the first call's
                try:
                    self._conn.request("GET", path, headers=headers)
                    resp = self._conn.getresponse()
                    return resp.status, resp.read()
                except TimeoutError as exc:
                    self._close()
                    raise FrameServerError(f"frame server at {self.host}:{self.port} timed out") from exc
                except (http.client.HTTPException, OSError, ValueError) as exc:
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
        try:
            out = self._parse(body)
        except FrameServerError:
            raise
        except (ValueError, KeyError, TypeError, struct.error) as exc:
            raise FrameServerError(f"frame server: malformed reply ({type(exc).__name__})") from exc
        if set(out) != set(cameras):
            raise FrameServerError(f"frame server: asked for {list(cameras)}, got {sorted(out)}")
        if len(out) > 1:
            stamps = [float(f["stamp"]) for f in out.values()]
            if max(stamps) - min(stamps) > self.max_pair_skew_s:
                raise FrameServerError(
                    f"frame server: the cameras' frames were captured {max(stamps) - min(stamps):.2f} s apart "
                    f"(> {self.max_pair_skew_s:g} s)"
                )
        return out

    def _parse(self, body: bytes) -> dict[str, dict[str, Any]]:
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
            capture_age = f.get("capture_age_s")
            age = float(capture_age if capture_age is not None else f["age_s"])
            if not math.isfinite(age) or not math.isfinite(float(f["stamp"])):
                raise FrameServerError(f"frame server: {f.get('camera')}'s frame has no valid age or stamp")
            if age > self.max_age_s:
                what = "captured" if capture_age is not None else "received"
                raise FrameServerError(
                    f"frame server: {f['camera']}'s newest frame was {what} {age:.2f} s ago (> {self.max_age_s:g} s): "
                    "are the cameras in dataset mode (a restart puts them in full mode: start and stop a recording)?"
                )
            out[str(f["camera"])] = {**f, "jpeg": data}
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
