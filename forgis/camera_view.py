"""The policy's view of each camera, from config/cameras.json: one crop shared by training data and live inference.

    from forgis.camera_view import load_views, apply_view, ffmpeg_filter
    views = load_views()                       # {"cam1": View(...)}
    policy_img = apply_view(upright_640x480_bgr, views["cam1"])       # live: crop, scale back to 640x480
    vf = ffmpeg_filter(views["cam1"], 640, 480)                       # converter: the same pixels, in ffmpeg

Crops are fractions of the UPRIGHT frame (cam1 after its 180-degree turn). crop_box() turns them into one even-pixel box
per frame size, and both apply_view() and ffmpeg_filter() use that box, so the converter and the live runner crop
exactly the same pixels. Only the standard library at import time: the converter runs where OpenCV may be missing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "cameras.json"


@dataclass(frozen=True)
class View:
    camera: str
    crop: tuple[float, float, float, float]  # x0, y0, x1, y1: fractions of the upright frame
    needs_flip: bool = False  # the crop is defined on the frame turned 180 degrees


def load_views(path: Path | str | None = None) -> dict[str, View]:
    """The views in config/cameras.json (or `path`); {} when the file doesn't exist."""
    path = Path(path) if path else CONFIG
    if not path.is_file():
        return {}
    views = {}
    for camera, spec in json.loads(path.read_text(encoding="utf-8")).items():
        if camera.startswith("_") or not isinstance(spec, dict) or "crop" not in spec:
            continue
        x0, y0, x1, y1 = (float(v) for v in spec["crop"])
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise ValueError(f"{path}: {camera} crop {spec['crop']} must be 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
        views[camera] = View(camera, (x0, y0, x1, y1), bool(spec.get("needs_flip", False)))
    return views


def crop_box(view: View, width: int, height: int) -> tuple[int, int, int, int]:
    """(x, y, w, h) in pixels of a width x height frame: even numbers (h264's 4:2:0 chroma), inside the frame."""
    x0, y0, x1, y1 = view.crop
    x = int(x0 * width) // 2 * 2
    y = int(y0 * height) // 2 * 2
    w = max(2, round((x1 - x0) * width / 2) * 2)
    h = max(2, round((y1 - y0) * height / 2) * 2)
    w = min(w, (width - x) // 2 * 2)
    h = min(h, (height - y) // 2 * 2)
    return x, y, w, h


def apply_view(image, view: View):
    """Crop an upright BGR/RGB array to the view and scale it back to the array's own size (bilinear)."""
    import cv2

    height, width = image.shape[:2]
    x, y, w, h = crop_box(view, width, height)
    return cv2.resize(image[y:y + h, x:x + w], (width, height), interpolation=cv2.INTER_LINEAR)


def ffmpeg_filter(view: View, width: int, height: int) -> str:
    """The same crop and scale-back as apply_view(), as an ffmpeg -vf filter for upright width x height frames."""
    x, y, w, h = crop_box(view, width, height)
    return f"crop={w}:{h}:{x}:{y},scale={width}:{height}:flags=bilinear"


__all__ = ["CONFIG", "View", "apply_view", "crop_box", "ffmpeg_filter", "load_views"]
