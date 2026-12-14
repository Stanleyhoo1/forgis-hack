"""GR00T N1.7 policy for the cell: a client for Isaac-GR00T's inference server (gr00t/eval/run_gr00t_server.py).

Speaks the server's ZeroMQ + msgpack protocol directly, so the laptop needs only pyzmq, msgpack and msgpack-numpy, not
Isaac-GR00T. Keys follow config/groot/ur12e_config.py and scripts/mcap_to_lerobot.py: cam1 -> video "front" (already
turned upright, as the dataset is with --flip cam1), cam2 -> "wrist", state "single_arm" (6 joints, rad) and "gripper"
(0 open .. 1 closed).

    policy = GrootPolicy(host="<server>", port=5555)
    targets, gripper = policy(obs, task)   # obs: {"position": (6,), "gripper": 0..1, "images": {"cam1": bgr, "cam2": bgr}}

targets is the 16 x 6 chunk (lists) of absolute joint targets (rad), one per dataset frame (1/15 s) from the observation;
gripper is the 0..1 command of the chunk's step due now (from obs["at"], frames at fps), or a width in metres when open_m and closed_m are given (policy_loop.py's form).

Server, on the GPU box:  uv run python gr00t/eval/run_gr00t_server.py --model-path <checkpoint> \
    --embodiment-tag NEW_EMBODIMENT --modality-config-path <forgis-hack>/config/groot/ur12e_config.py --port 5555
Round trip from here:   python -m forgis.groot_client --host <server> --port 5555

Over a WAN (e.g. Brev), send JPEG frames instead of raw (GrootPolicy(..., jpeg_quality=90), ~20x fewer bytes) and start
the server as scripts/groot_server.py, which takes run_gr00t_server.py's flags and decodes them.
"""

from __future__ import annotations

import argparse
import io
import time
from typing import Any

import msgpack
import msgpack_numpy as mnp
import numpy as np
import zmq

VIDEO = {"cam1": "front", "cam2": "wrist"}
LANGUAGE_KEY = "annotation.human.task_description"


def pack(data: Any) -> bytes:
    return msgpack.packb(data, default=mnp.encode)


def unpack(message: bytes) -> Any:
    return msgpack.unpackb(message, object_hook=mnp.decode, raw=False)


def jpeg(rgb: np.ndarray, quality: int) -> bytes:
    """RGB uint8 to JPEG bytes, with OpenCV if installed (the laptop's venv), else Pillow."""
    try:
        import cv2
    except ImportError:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
        return buf.getvalue()
    ok, data = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return data.tobytes()


def unjpeg(data: bytes) -> np.ndarray:
    """JPEG bytes to RGB uint8, with OpenCV if installed, else Pillow."""
    try:
        import cv2
    except ImportError:
        from PIL import Image

        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("not a decodable image")
    return np.ascontiguousarray(bgr[..., ::-1])


def decode_video(observation: dict) -> dict:
    """Server side of jpeg_quality: turn JPEG-bytes video entries back into (1, 1, H, W, 3) uint8 RGB, in place."""
    video = observation.get("video", {})
    for key, value in video.items():
        if isinstance(value, (bytes, bytearray)):
            video[key] = unjpeg(bytes(value))[None, None]
    return observation


def observation(obs: dict, task: str, open_m: float | None = None, closed_m: float | None = None,
                jpeg_quality: int | None = None) -> dict:
    """The cell's observation as GR00T's batched one: video (1, 1, H, W, 3) uint8 RGB, state (1, 1, D) float32.

    The gripper state is obs["gripper"] (0..1), else obs["gripper_width"] (m, policy_loop.py's) scaled by open_m/closed_m.
    obs["target"] (x, y), if given, goes in as state.target (1, 1, 2) float32, for a target-conditioned model.
    With jpeg_quality each video entry is JPEG bytes instead, for scripts/groot_server.py to decode (decode_video).
    """
    missing = [cam for cam in VIDEO if cam not in obs["images"]]
    if missing:
        raise ValueError(f"no image from {missing}")
    rgb = {key: np.ascontiguousarray(obs["images"][cam][..., ::-1], dtype=np.uint8) for cam, key in VIDEO.items()}
    video = {key: jpeg(image, jpeg_quality) if jpeg_quality is not None else image[None, None] for key, image in rgb.items()}
    state = {
        "single_arm": np.asarray(obs["position"], dtype=np.float32).reshape(1, 1, 6),
        "gripper": np.asarray([gripper_state(obs, open_m, closed_m)], dtype=np.float32).reshape(1, 1, 1),
    }
    if obs.get("target") is not None:  # a target-conditioned model (forgis.learned_trial.TargetFeed): TCP (x, y), m
        state["target"] = np.asarray(obs["target"], dtype=np.float32).reshape(1, 1, 2)
    return {"video": video, "state": state, "language": {LANGUAGE_KEY: [[task]]}}


def gripper_state(obs: dict, open_m: float | None, closed_m: float | None) -> float:
    if obs.get("gripper") is not None:
        return float(obs["gripper"])
    width = obs.get("gripper_width")
    if width is None or open_m is None or closed_m is None:
        return 0.0
    return float(np.clip((open_m - width) / (open_m - closed_m), 0.0, 1.0))


class GrootPolicy:
    """policy_fn(obs, task) -> (targets (T, 6) rad, gripper) backed by a GR00T inference server."""

    def __init__(self, host: str = "localhost", port: int = 5555, timeout_ms: int = 5000, api_token: str | None = None,
                 open_m: float | None = None, closed_m: float | None = None, fps: float = 15.0,
                 jpeg_quality: int | None = None):
        self.address, self.timeout_ms, self.api_token = f"tcp://{host}:{port}", timeout_ms, api_token
        self.open_m, self.closed_m, self.fps, self.jpeg_quality = open_m, closed_m, fps, jpeg_quality
        self.context = zmq.Context.instance()
        self.socket = None
        self._connect()

    def _connect(self) -> None:
        if self.socket is not None:
            self.socket.close(linger=0)
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect(self.address)

    def call(self, endpoint: str, data: dict | None = None) -> Any:
        request: dict = {"endpoint": endpoint}
        if data is not None:
            request["data"] = data
        if self.api_token:
            request["api_token"] = self.api_token
        try:
            self.socket.send(pack(request))
            response = unpack(self.socket.recv())
        except zmq.error.Again:
            self._connect()  # a REQ socket that timed out can't send again
            raise TimeoutError(f"GR00T server at {self.address} gave no answer in {self.timeout_ms} ms") from None
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"GR00T server: {response['error']}")
        return response

    def ping(self) -> bool:
        try:
            self.call("ping")
            return True
        except (TimeoutError, RuntimeError):
            return False

    def reset(self) -> None:
        self.call("reset", {"options": None})

    def __call__(self, obs: dict, task: str) -> tuple[list[list[float]], float | None]:
        sent = observation(obs, task, self.open_m, self.closed_m, self.jpeg_quality)
        action, _info = self.call("get_action", {"observation": sent, "options": None})
        targets = np.asarray(action["single_arm"], dtype=np.float64)[0].tolist()  # lists, as policy_loop.py checks them
        grips = np.asarray(action["gripper"]).reshape(-1)
        late = time.monotonic() - obs["at"] if "at" in obs else 0.0  # the chunk starts one frame after obs["at"]
        step = min(len(grips) - 1, max(0, int(np.ceil(late * self.fps)) - 1))
        grip = float(np.clip(grips[step], 0.0, 1.0))
        if self.open_m is not None and self.closed_m is not None:
            grip = self.open_m - grip * (self.open_m - self.closed_m)
        return targets, grip

    def close(self) -> None:
        self.socket.close(linger=0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Time GR00T server round trips with a blank observation.")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--token", default=None, help="the server's --api-token, if it has one")
    parser.add_argument("--size", type=int, nargs=2, default=[640, 480], metavar=("W", "H"))
    parser.add_argument("--task", default="approach and inspect the terminal block")
    parser.add_argument("-n", type=int, default=10)
    parser.add_argument("--jpeg", type=int, default=None, metavar="QUALITY",
                        help="send JPEG frames (server must be scripts/groot_server.py)")
    args = parser.parse_args(argv)
    policy = GrootPolicy(args.host, args.port, timeout_ms=30000, api_token=args.token, jpeg_quality=args.jpeg)
    w, h = args.size
    obs = {"position": np.radians([-90, -90, 90, -90, -90, 0]), "gripper": 0.0,
           "images": {cam: np.zeros((h, w, 3), np.uint8) for cam in VIDEO}}
    times = []
    for _ in range(args.n):
        t0 = time.monotonic()
        targets, grip = policy(obs, args.task)
        times.append(time.monotonic() - t0)
    print(f"targets {len(targets)} x {len(targets[0])}, gripper {grip:.2f}; round trip median {np.median(times) * 1000:.0f} ms, "
          f"max {max(times) * 1000:.0f} ms over {args.n} (first {times[0] * 1000:.0f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
