"""Synthetic cam2 hover crops of terminal blocks for tests/test_defect.py (no real images in git).

A block lying flat: an asymmetric silhouette (two rail feet on one long side) in blue / black / beige on a grey
bin-floor background. The open face shows metal (two screws, two clamps, a busbar) and compartment edges; the closed
face is a plain wall (mirrored silhouette). Defects: a missing screw (open face), a snapped foot (outline), a
scratch (closed face).
"""

from __future__ import annotations

import cv2
import numpy as np

BGR = {"blue": (190, 80, 25), "black": (32, 32, 34), "beige": (150, 190, 215)}
METAL = (200, 200, 206)
SIZE = (666, 499)  # CompositeInspector's 0.65 centre crop of a 1024x768 frame


def block_polygon(w: int = 110, h: int = 84, snapped_foot: bool = False) -> np.ndarray:
    """Outline around (0, 0): a rectangle with two feet (notches between them) along the bottom edge."""
    x0, x1, y0, y1 = -w / 2, w / 2, -h / 2, h / 2
    pts = [(x0, y0), (x1, y0), (x1, y1 - 14), (x1 - 18, y1 - 14), (x1 - 18, y1), (x1 - 34, y1), (x1 - 34, y1 - 14),
           (x0 + 34, y1 - 14), (x0 + 34, y1), (x0 + 18, y1), (x0 + 18, y1 - 14), (x0, y1 - 14)]
    if snapped_foot:  # the right foot is gone
        pts = [(x0, y0), (x1, y0), (x1, y1 - 14), (x0 + 34, y1 - 14), (x0 + 34, y1), (x0 + 18, y1),
               (x0 + 18, y1 - 14), (x0, y1 - 14)]
    return np.array(pts, np.float32)


def render(color: str = "blue", face: str = "open", defect: str | None = None, seed: int = 0,
           angle: float | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w, h = SIZE
    bg = rng.normal(120, 3, (h, w, 3))
    img = np.clip(bg, 0, 255).astype(np.uint8)
    ang = float(rng.uniform(0, 180) if angle is None else angle)
    cx, cy = w / 2 + rng.uniform(-15, 15), h / 2 + rng.uniform(-15, 15)
    R = cv2.getRotationMatrix2D((0, 0), ang, 1.0)[:, :2]

    def place(pts: np.ndarray) -> np.ndarray:
        p = pts.copy()
        if face == "closed":
            p[:, 0] = -p[:, 0]  # the other face shows the mirrored outline
        return (p @ R.T + (cx, cy)).astype(np.int32)

    poly = block_polygon(snapped_foot=(defect == "foot"))
    cv2.fillPoly(img, [place(poly)], BGR[color])
    if face == "open":
        for x in (-40, 40):  # compartment walls
            cv2.polylines(img, [place(np.array([(x, -40), (x, 26)], np.float32))], False, (0, 0, 0) if color != "black" else (90, 90, 90), 2)
        cv2.fillPoly(img, [place(np.array([(-30, -3), (30, -3), (30, 3), (-30, 3)], np.float32))], METAL)  # busbar
        for x in (-28, 28):  # clamps
            cv2.fillPoly(img, [place(np.array([(x - 8, -28), (x + 8, -28), (x + 8, -12), (x - 8, -12)], np.float32))], METAL)
        for x in (-28, 28):  # screws in their shafts
            if defect == "screw" and x > 0:
                continue
            c = place(np.array([(x, 15)], np.float32))[0]
            cv2.circle(img, tuple(int(v) for v in c), 7, METAL, -1)
            cv2.line(img, tuple(int(v) for v in c - 5), tuple(int(v) for v in c + 5), (60, 60, 60), 2)
    if defect == "scratch":
        cv2.polylines(img, [place(np.array([(-35, -25), (30, 10)], np.float32))], False, (235, 235, 235), 2)
    scale = rng.uniform(0.92, 1.08)  # exposure drift
    img = np.clip(img.astype(np.float32) * scale + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img
