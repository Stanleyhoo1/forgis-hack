"""Read-only cam2 detection & hover-check overlay rendered purely from cached JPEG bytes.

Never calls cell.image() or any RPC; safe to run on demand when ?overlay=detect is requested.
"""

from __future__ import annotations

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - optional when cv2 is absent
    cv2 = None
    np = None

DEFAULT_SURVEY_ROI = (0.16, 0.08, 0.84, 0.60)
DEFAULT_CROP_FRAC = 0.65
DEFAULT_HOVER_RING_FRAC = 0.24

_COLOR_BGR = {
    "blue": (255, 160, 40),
    "black": (80, 220, 255),
    "beige": (120, 230, 230),
}


def render_detect_overlay(jpeg_bytes: bytes) -> bytes:
    """Annotate a cached cam2 JPEG with block detections and hover-centre target ring.

    Returns the original JPEG bytes unchanged if cv2 is unavailable or decoding fails.
    """
    if not jpeg_bytes or cv2 is None or np is None:
        return jpeg_bytes
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return jpeg_bytes

    out = bgr.copy()
    h, w = out.shape[:2]

    # 1. Faint survey ROI outline
    rx0, ry0 = int(DEFAULT_SURVEY_ROI[0] * w), int(DEFAULT_SURVEY_ROI[1] * h)
    rx1, ry1 = int(DEFAULT_SURVEY_ROI[2] * w), int(DEFAULT_SURVEY_ROI[3] * h)
    cv2.rectangle(out, (rx0, ry0), (rx1, ry1), (110, 110, 110), 1)

    # 2. Optional survey block detections (forgis.fallback_pick.detect_blocks)
    n_dets = 0
    try:
        from forgis.fallback_pick import detect_blocks

        dets = detect_blocks(bgr)
        n_dets = len(dets)
        for d in dets:
            col = _COLOR_BGR.get(getattr(d, "color", ""), (200, 200, 200))
            bx, by, bw, bh = getattr(d, "bbox", (0, 0, 0, 0))
            if bw > 0 and bh > 0:
                cv2.rectangle(out, (int(bx), int(by)), (int(bx + bw), int(by + bh)), col, 2)
            u, v = int(round(getattr(d, "u", 0.0))), int(round(getattr(d, "v", 0.0)))
            cv2.circle(out, (u, v), 4, col, -1)
            label = f"{d.color} {int(round(getattr(d, 'area_px', 0.0)))}px"
            cv2.putText(out, label, (max(4, int(bx)), max(16, int(by) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    except Exception:  # noqa: BLE001 - optional module / malformed frame
        pass

    # 3. Hover 0.65 centre crop box, crosshair, target radius ring, and defect.find_block() hit
    crop_frac = DEFAULT_CROP_FRAC
    ring_frac = DEFAULT_HOVER_RING_FRAC
    hover_text = "hover: none"
    try:
        from forgis import defect

        crop_frac = float(getattr(defect, "CROP_FRAC", DEFAULT_CROP_FRAC))
        ring_frac = float(getattr(defect, "EXPECTED_COLOR_MAX_CENTER_DIST_FRAC", DEFAULT_HOVER_RING_FRAC))
    except Exception:  # noqa: BLE001
        defect = None

    cw, ch = max(1, int(w * crop_frac)), max(1, int(h * crop_frac))
    cx0, cy0 = (w - cw) // 2, (h - ch) // 2
    mid_x, mid_y = cx0 + cw // 2, cy0 + ch // 2
    ring_r = max(4, int(round(ring_frac * min(cw, ch))))
    cv2.rectangle(out, (cx0, cy0), (cx0 + cw, cy0 + ch), (180, 180, 0), 1)
    cv2.circle(out, (mid_x, mid_y), ring_r, (200, 200, 0), 1)
    cv2.line(out, (mid_x - 10, mid_y), (mid_x + 10, mid_y), (200, 200, 0), 1)
    cv2.line(out, (mid_x, mid_y - 10), (mid_x, mid_y + 10), (200, 200, 0), 1)

    if defect is not None:
        try:
            crop = bgr[cy0 : cy0 + ch, cx0 : cx0 + cw]
            blk = defect.find_block(crop)
            if blk is not None:
                shifted = blk.contour + np.array([[[cx0, cy0]]], dtype=blk.contour.dtype)
                cv2.drawContours(out, [shifted], -1, (0, 255, 80), 2)
                dx = blk.center[0] - (cw / 2.0)
                dy = blk.center[1] - (ch / 2.0)
                bx_f, by_f = int(round(cx0 + blk.center[0])), int(round(cy0 + blk.center[1]))
                cv2.circle(out, (bx_f, by_f), 4, (0, 255, 80), -1)
                hover_text = f"hover: {blk.color} ({blk.color_conf:.2f}) dx={dx:+.0f} dy={dy:+.0f}"
        except Exception:  # noqa: BLE001
            pass

    hud = f"overlay: {n_dets} dets | {hover_text}"
    cv2.rectangle(out, (4, 4), (min(w - 4, 14 + len(hud) * 8), 26), (0, 0, 0), -1)
    cv2.putText(out, hud, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 160), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else jpeg_bytes
