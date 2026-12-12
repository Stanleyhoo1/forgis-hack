"""A synthetic cell episode folder (episode.json + bag/bag_0.mcap) for end-to-end converter tests."""

import io
import json
from pathlib import Path

import numpy as np
from mcap_ros2.writer import Writer
from PIL import Image

SEP = "=" * 80
HEADER = f"{SEP}\nMSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n{SEP}\nMSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec\n"
POSE = (f"{SEP}\nMSG: geometry_msgs/Pose\ngeometry_msgs/Point position\ngeometry_msgs/Quaternion orientation\n"
        f"{SEP}\nMSG: geometry_msgs/Point\nfloat64 x\nfloat64 y\nfloat64 z\n"
        f"{SEP}\nMSG: geometry_msgs/Quaternion\nfloat64 x\nfloat64 y\nfloat64 z\nfloat64 w\n")
DEFS = {
    "robot": ("test_msgs/RobotState", "std_msgs/Header header\nfloat64[] position\ngeometry_msgs/Pose tcp_pose\nuint8 mode\n" + HEADER + POSE),
    "gripper": ("test_msgs/GripperState", "std_msgs/Header header\nfloat64 width\n" + HEADER),
    "image": ("test_msgs/Image", "std_msgs/Header header\nuint8[] data\n" + HEADER),
    "command": ("test_msgs/GripperCommand", "std_msgs/Header header\nstring command\nfloat64 width\n" + HEADER),
    "servo": ("test_msgs/ServoApplied", "std_msgs/Header header\nfloat64[] position\n" + HEADER),
}


def stamp(t: float) -> dict:
    return {"stamp": {"sec": int(t), "nanosec": int(round((t % 1) * 1e9))}, "frame_id": ""}


def jpeg(value: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (value, 40, 0)).save(buf, "JPEG")
    return buf.getvalue()


def write_episode(folder: Path, task: str, clock: float = 1000.0, seconds: float = 6.0, close_at: float = 4.0,
                  servo_from: float | None = None) -> None:
    """Arm moves 0..2 s, holds 2..3 s, moves on; gripper closes at close_at; optional servo targets after servo_from."""
    (folder / "bag").mkdir(parents=True)
    (folder / "episode.json").write_text(json.dumps({
        "task": task, "outcome": "success", "cameras": [{"name": "cam1", "fps": 15}, {"name": "cam2", "fps": 15}],
        "robot": {"joint_names": [f"j{i}" for i in range(6)]},
        "gripper": {"open_width_m": 0.14, "closed_width_m": 0.0}}))
    q = lambda t: min(t, 2.0) * 0.3 + max(t - 3.0, 0.0) * 0.3  # noqa: E731
    with open(folder / "bag" / "bag_0.mcap", "wb") as f:
        w = Writer(f)
        schema = {k: w.register_msgdef(*v) for k, v in DEFS.items()}
        msgs = []
        for t in np.arange(0, seconds, 1 / 125):
            msgs.append((t, "/robot/state", "robot", {"header": stamp(clock + t), "position": [q(t)] + [-1.0] * 5,
                         "tcp_pose": {"position": {"x": 0.0, "y": 0.0, "z": 0.3},
                                      "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}}, "mode": 0}))
            if servo_from is not None and t >= servo_from:
                msgs.append((t, "/robot/servo_applied", "servo", {"header": stamp(clock + t), "position": [0.5] * 6}))
        for t in np.arange(0, seconds, 1 / 10):
            msgs.append((t, "/gripper/state", "gripper", {"header": stamp(clock + t), "width": 0.14 if t < close_at + 0.5 else 0.02}))
        for i, t in enumerate(np.arange(0, seconds, 1 / 15)):
            for cam in ("cam1", "cam2"):
                msgs.append((t, f"/cameras/{cam}/image", "image", {"header": stamp(clock + t), "data": jpeg(i % 200)}))
        msgs.append((close_at, "/gripper/command", "command", {"header": stamp(clock + close_at), "command": "close", "width": 0.0}))
        for t, topic, kind, msg in sorted(msgs, key=lambda m: m[0]):
            w.write_message(topic, schema[kind], msg, log_time=int((clock + t) * 1e9))
        w.finish()
