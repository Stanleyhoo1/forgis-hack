"""Check the twin against a real cam2 image: render cam2 at the image's joints, draw the rendered outlines on the
real image and measure how far apart they are (pixels of the image given).

    cd /home/yubow/forgis-hack
    sim/.venv/bin/python sim/validate_cam2.py IMAGE.jpg --state state.json [--gripper 0.85] [--out sim/validation]
    sim/.venv/bin/python sim/validate_cam2.py IMAGE.jpg --joints-deg -90 -90 90 -90 -90 0 --fit-gripper

Writes <out>/<name>_overlay.jpg (outlines: gripper magenta, source bin yellow, kit green, reject cyan, table white,
arm red), <name>_side_by_side.jpg (real | rendered) and <name>_metrics.json, and prints the metrics:
- gripper: signed offsets along the outline's normal from the rendered 2F-140 silhouette to the real finger edge
  (black finger against a bright background; green lines in the overlay), by link group (outer arms, inner
  links) and image half, and the 2D shift that best explains them; also the silhouette IoU against the real dark
  pixels near it. It depends only on the robot model, cam2.json and the gripper opening (--fit-gripper: the IoU-best
  opening; the real state has no gripper reading).
- kit / reject: the rendered box silhouettes against the green / blue colour masks: IoU, centroid offset, best shift.
- source / table: rendered outlines against the real edges (median distance, best shift, and the signed offset per
  side: same sign on opposite sides = a size or height error, opposite signs = a pose offset): depend on cell.yaml.
Rows torn by GigE packet loss and pixels outside the lens's validated radius (x1.1) are left out of every number.
The scene is cell.yaml's bins (no jitter) with no blocks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import measure_bins as MB  # noqa: E402
from sim.render_local import LABELS, LocalRenderer  # noqa: E402
from sim.twin import model as M  # noqa: E402
from sim.twin import scene as S  # noqa: E402

COLOURS = {"gripper": (255, 0, 255), "source": (0, 255, 255), "kit": (0, 200, 0), "reject": (255, 255, 0),
           "table": (255, 255, 255), "arm": (0, 0, 255)}  # BGR


def static_scene(cfg: dict) -> S.SceneSpec:
    """cell.yaml's table and bins exactly (no jitter, no blocks), plain lighting."""
    t = cfg["table"]
    table = {"top_z": float(t["top_z"]), "size_m": list(t["size_m"]), "pose": list(t["pose"]), "rgb": list(t["rgb"])}
    bins = [{k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in b.items()} for b in cfg["bins"]]
    lights = {"ambient": 0.45, "keys": [{"direction": [0.3, 0.2, 0.93], "intensity": 1.0, "rgb": [1, 1, 1]}]}
    camera = {"exposure_scale": 1.1, "gain_noise_std": 0.0, "white_balance": [1, 1, 1], "torn_rows": False}
    return S.SceneSpec(table=table, bins=bins, blocks=[], lights=lights, camera=camera)


def outline(mask: np.ndarray) -> np.ndarray:
    """(N, 2) int pixel points on a mask's boundary."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return np.vstack([c.reshape(-1, 2) for c in cs]) if cs else np.zeros((0, 2), int)


def shift(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    return cv2.warpAffine(mask, np.float32([[1, 0, dx], [0, 1, dy]]), mask.shape[::-1], flags=cv2.INTER_NEAREST)


def iou(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    a, b = (a > 0) & (valid > 0), (b > 0) & (valid > 0)
    u = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / u) if u else 0.0


def best_shift_iou(rendered: np.ndarray, real: np.ndarray, valid: np.ndarray, r: int, step: int
                   ) -> tuple[float, int, int]:
    """(IoU, dx, dy): the rendered mask moved by (dx, dy) that best overlaps the real one, coarse to fine."""
    best = (iou(rendered, real, valid), 0, 0)
    for rad, st in ((r, step), (step, 1)):
        cx, cy = best[1], best[2]
        for dy in range(cy - rad, cy + rad + 1, st):
            for dx in range(cx - rad, cx + rad + 1, st):
                v = iou(shift(rendered, dx, dy), real, valid)
                if v > best[0]:
                    best = (v, dx, dy)
    return best


def edge_distance(pts: np.ndarray, dist: np.ndarray, valid: np.ndarray) -> float:
    """Median distance (px) from outline points to the nearest real edge, over valid points."""
    if len(pts) == 0:
        return float("nan")
    ok = valid[pts[:, 1], pts[:, 0]] > 0
    return float(np.median(dist[pts[ok, 1], pts[ok, 0]])) if ok.any() else float("nan")


def best_shift_edges(pts: np.ndarray, dist: np.ndarray, valid: np.ndarray, r: int, step: int
                     ) -> tuple[float, int, int]:
    """(median distance, dx, dy) of the outline moved to lie best on the real edges."""
    h, w = dist.shape

    def d(dx: int, dy: int) -> float:
        p = pts + [dx, dy]
        p = p[(p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)]
        return edge_distance(p, dist, valid)

    best = (d(0, 0), 0, 0)
    for rad, st in ((r, step), (step, 1)):
        cx, cy = best[1], best[2]
        for dy in range(cy - rad, cy + rad + 1, st):
            for dx in range(cx - rad, cx + rad + 1, st):
                v = d(dx, dy)
                if v < best[0]:
                    best = (v, dx, dy)
    return best


def gripper_edge_offsets(img: np.ndarray, lab: np.ndarray, links: list[str], valid: np.ndarray, step: int = 3,
                         reach: int = 40) -> dict:
    """Signed distances (px, along the outward normal) from the rendered 2F-140 silhouette to the real one, where
    the real image has a clean dark (black finger) to bright (background) edge within ``reach`` px: positive = the
    real finger reaches further out. Grouped by edge: the outer arms' (outer_finger / outer_knuckle) top edges, the
    inner links' (inner_knuckle / inner_finger / pads) edges facing the centre, and the edges facing the gap between
    each outer arm and its inner link; plus the least-squares 2D shift."""
    from sim.render_local import LINK_LABEL0

    h, w = lab.shape
    # the dark 2F-140 only: our pink fingers and aluminium blocks are not dark (they have no clean dark/bright edge)
    ids = {LINK_LABEL0 + i: l for i, l in enumerate(links)
           if ("knuckle" in l or "finger" in l or "robotiq" in l) and not l.endswith(M.PINK_LINKS)}
    gm = np.isin(lab, list(ids)).astype(np.uint8)
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    k = max(3, int(round(h / 220)) | 1)
    dark = cv2.morphologyEx((v < 90).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    bright = v > 150
    sm = cv2.GaussianBlur(gm.astype(np.float32), (0, 0), 2.0 * h / 768)
    gy, gx = np.gradient(sm)
    pts = outline(gm)
    pts = pts[(pts[:, 0] > 3) & (pts[:, 0] < w - 4) & (pts[:, 1] > 3) & (pts[:, 1] < h - 4)][::step]
    pts = pts[valid[pts[:, 1], pts[:, 0]] > 0]
    n = -np.stack([gx[pts[:, 1], pts[:, 0]], gy[pts[:, 1], pts[:, 0]]], 1)
    nn = np.linalg.norm(n, axis=1)
    pts, n = pts[nn > 1e-4], n[nn > 1e-4] / nn[nn > 1e-4, None]
    T = np.arange(-reach, reach + 1)
    S_ = np.round(pts[:, None, :] + T[None, :, None] * n[:, None, :]).astype(int)
    S_[..., 0] = S_[..., 0].clip(0, w - 1)
    S_[..., 1] = S_[..., 1].clip(0, h - 1)
    pd, pb = dark[S_[..., 1], S_[..., 0]], bright[S_[..., 1], S_[..., 0]]
    blur = max(2, int(round(3 * h / 768)))  # px of blur between the dark and the bright side
    off = np.full(len(pts), np.nan)
    for i in range(len(pts)):
        for j in np.flatnonzero((pd[i, 3:-blur - 5] == 1) & (pd[i, 4:-blur - 4] == 0)) + 3:
            if pb[i, j + blur:j + blur + 4].all() and pd[i, j - 3:j + 1].all():
                c = T[j] + 0.5
                if np.isnan(off[i]) or abs(c) < abs(off[i]):
                    off[i] = c
    ok = np.isfinite(off)
    pin = np.round(pts - 2 * n).astype(int)
    link_at = np.array([ids.get(int(lab[y, x]), "") for x, y in pin.clip(0, [w - 1, h - 1])])
    outer = np.array(["outer" in l for l in link_at])
    left = pts[:, 0] < w / 2
    top = outer & (n[:, 1] < -0.3)  # the outer arms' upper edges (against the floor / table)
    centre = ~outer & (n[:, 0] * (pts[:, 0] - w / 2) < 0)  # the inner links' edges facing the image centre
    gaps = ~top & ~centre  # the edges facing the gaps between each outer arm and its inner link
    groups = {"outer arms, top edges (left)": top & left, "outer arms, top edges (right)": top & ~left,
              "inner links, centre edges": centre, "gaps outer arm / inner link": gaps,
              "all": np.ones(len(pts), bool)}
    out: dict[str, Any] = {"points": int(len(pts)), "matched": int(ok.sum())}
    for name, sel in groups.items():
        m = sel & ok
        if m.sum() >= 5:
            out[name] = {"n": int(m.sum()), "median_px": float(np.median(off[m])),
                         "median_abs_px": float(np.median(np.abs(off[m]))),
                         "p90_abs_px": float(np.percentile(np.abs(off[m]), 90))}
    if ok.sum() >= 5:
        d = np.linalg.lstsq(n[ok], off[ok], rcond=None)[0]
        out["lsq_shift_px"] = d.round(2).tolist()
        out["median_abs_after_shift_px"] = float(np.median(np.abs(off[ok] - n[ok] @ d)))
    out["_vectors"] = [(pts[i], pts[i] + off[i] * n[i]) for i in np.flatnonzero(ok)]
    return out


def side_offsets(mask: np.ndarray, edges: np.ndarray, valid: np.ndarray, exclude: np.ndarray, reach: int = 60,
                 step: int = 2) -> dict:
    """Per side of a rendered outline (by the outward normal: left, right, top, bottom of the image), the median
    signed distance (px) along the normal to the nearest real edge pixel: positive = the real edge lies outside the
    rendered one. A size error shows as same-sign offsets on opposite sides, a pose error as opposite signs."""
    h, w = mask.shape
    sm = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.0 * h / 768)
    gy, gx = np.gradient(sm)
    pts = outline(mask)
    pts = pts[(pts[:, 0] > 3) & (pts[:, 0] < w - 4) & (pts[:, 1] > 3) & (pts[:, 1] < h - 4)][::step]
    pts = pts[(valid[pts[:, 1], pts[:, 0]] > 0) & (exclude[pts[:, 1], pts[:, 0]] == 0)]
    n = -np.stack([gx[pts[:, 1], pts[:, 0]], gy[pts[:, 1], pts[:, 0]]], 1)
    nn = np.linalg.norm(n, axis=1)
    pts, n = pts[nn > 1e-4], n[nn > 1e-4] / nn[nn > 1e-4, None]
    T = np.arange(-reach, reach + 1)
    S_ = np.round(pts[:, None, :] + T[None, :, None] * n[:, None, :]).astype(int)
    S_[..., 0] = S_[..., 0].clip(0, w - 1)
    S_[..., 1] = S_[..., 1].clip(0, h - 1)
    e = edges[S_[..., 1], S_[..., 0]] > 0
    off = np.where(e.any(1), T[np.argmin(np.where(e, np.abs(T)[None, :], 10 ** 6), axis=1)], np.nan)
    side = np.where(np.abs(n[:, 0]) > np.abs(n[:, 1]), np.where(n[:, 0] < 0, "left", "right"),
                    np.where(n[:, 1] < 0, "top", "bottom"))
    out = {}
    for sd in ("left", "right", "top", "bottom"):
        m = (side == sd) & np.isfinite(off)
        if m.sum() >= 10:
            out[sd] = {"n": int(m.sum()), "median_px": float(np.median(off[m]))}
    return out


def centroid(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()]) if len(xs) else None


def validate(img: np.ndarray, q: Any, cfg: dict, gripper: float, renderer: LocalRenderer | None = None,
             fit_gripper: bool = False) -> dict:
    """Metrics and images (see the module docstring) for a real BGR cam2 image at joints q."""
    h, w = img.shape[:2]
    r = renderer or LocalRenderer(cfg)
    robot = r.robot
    scene = static_scene(cfg)
    cam = M.CameraModel.from_config(cfg, "cam2", (w, h))
    s = w / 2048.0

    valid = np.ones((h, w), np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    valid &= (np.hypot(xx - cam.K[0, 2], yy - cam.K[1, 2]) <= cam.valid_radius_px * 1.1).astype(np.uint8)
    valid[MB.torn_rows(img)] = 0
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(grey, (5, 5), 0), 40, 120)
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
    dark = (cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2] < 90).astype(np.uint8)
    # the fingers reach beyond the validated radius: judge the gripper over the whole image (minus torn rows)
    valid_g = np.ones((h, w), np.uint8)
    valid_g[MB.torn_rows(img)] = 0

    out: dict[str, Any] = {"image_size": [w, h], "gripper_value": gripper, "q_rad": [float(v) for v in q]}
    if fit_gripper:  # which opening fits the real fingers best (the state has no gripper reading)
        fits = []
        for g in np.round(np.arange(0.0, 1.0001, 0.05), 3):
            lab = r.render_labels(scene, q, "cam2", (w, h), gripper=float(g))
            gm = (lab == LABELS["gripper"]).astype(np.uint8)
            zone = cv2.dilate(gm, np.ones((int(80 * s) | 1,) * 2, np.uint8))
            fits.append((iou(gm, dark & zone, valid_g), float(g)))
        best = max(fits)
        out["gripper_fit"] = {"best_value": best[1], "best_iou": best[0], "curve": [[g, v] for v, g in fits]}
        gripper = best[1]
        out["gripper_value"] = gripper

    lab = r.render_labels(scene, q, "cam2", (w, h), gripper=gripper)
    rgb = r.render(scene, q, "cam2", (w, h), gripper=gripper, post=False)
    masks = {k: (lab == LABELS[k]).astype(np.uint8)
             for k in ("gripper", "fingertips", "source", "kit", "reject", "table", "arm")}

    # gripper: silhouette vs dark pixels near it
    gm = masks["gripper"]
    zone = cv2.dilate(gm, np.ones((int(80 * s) | 1,) * 2, np.uint8))
    real_g = dark & zone
    gi, gdx, gdy = best_shift_iou(gm, real_g, valid_g, int(24 * s) + 2, max(1, int(4 * s)))
    gpts = outline(gm)
    gpts = gpts[(gpts[:, 1] < h - 2) & (gpts[:, 0] > 1) & (gpts[:, 0] < w - 2)]  # not the image border
    ge = best_shift_edges(gpts, dist, valid_g, int(24 * s) + 2, max(1, int(4 * s)))
    out["gripper"] = {"iou": iou(gm, real_g, valid_g), "best_shift_iou": gi, "best_shift_px": [gdx, gdy],
                      "edge_median_px": edge_distance(gpts, dist, valid_g), "edge_best_median_px": ge[0],
                      "edge_best_shift_px": [ge[1], ge[2]]}

    # gripper: signed edge offsets by link group (the main finger metric)
    lab_links = r.render_labels(scene, q, "cam2", (w, h), gripper=gripper, per_link=True)
    eo = gripper_edge_offsets(img, lab_links, r.robot_links, valid_g, step=max(1, int(round(3 * s))),
                              reach=int(round(40 * s)) + 2)
    vectors = eo.pop("_vectors")
    out["gripper_edges"] = eo

    # coloured boxes: silhouettes vs colour masks
    for name, colour in (("kit", "green"), ("reject", "blue")):
        real = MB.largest_component(MB.colour_mask(img, colour) & valid, valid)
        rm = masks[name]
        c_real, c_ren = centroid(real & valid), centroid(rm & valid)
        bi, bdx, bdy = best_shift_iou(rm, real, valid, int(40 * s) + 2, max(1, int(4 * s)))
        out[name] = {"iou": iou(rm, real, valid), "centroid_offset_px":
                     (None if c_real is None or c_ren is None else (c_real - c_ren).round(1).tolist()),
                     "best_shift_iou": bi, "best_shift_px": [bdx, bdy]}

    # source bin and table: outlines vs edges
    for name in ("source", "table"):
        pts = outline(masks[name])
        pts = pts[(pts[:, 1] < h - 2) & (pts[:, 1] > 1) & (pts[:, 0] > 1) & (pts[:, 0] < w - 2)]
        # leave out outline points next to the gripper or the arm (occlusion boundaries, not the object's edge)
        occl = cv2.dilate(masks["gripper"] | masks["fingertips"] | masks["arm"],
                          np.ones((int(12 * s) | 1,) * 2, np.uint8))
        pts = pts[occl[pts[:, 1], pts[:, 0]] == 0]
        e = best_shift_edges(pts, dist, valid, int(40 * s) + 2, max(1, int(4 * s)))
        out[name] = {"edge_median_px": edge_distance(pts, dist, valid), "edge_best_median_px": e[0],
                     "edge_best_shift_px": [e[1], e[2]],
                     "sides": side_offsets(masks[name], edges, valid, occl, reach=int(60 * s) + 2)}

    # images
    over = img.copy()
    over[valid_g == 0] = (over[valid_g == 0] * 0.5).astype(np.uint8)
    for name, col in COLOURS.items():
        cs, _ = cv2.findContours(masks[name], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(over, cs, -1, col, max(1, int(round(2 * s))))
    for a, b in vectors:  # rendered finger edge -> real edge
        cv2.line(over, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), (0, 255, 0),
                 max(1, int(round(2 * s))))
        cv2.circle(over, tuple(int(round(v)) for v in b), max(1, int(round(3 * s))), (0, 255, 255), -1)
    rad = cam.valid_radius_px
    cv2.circle(over, (int(round(cam.K[0, 2])), int(round(cam.K[1, 2]))), int(rad), (128, 128, 128), max(1, int(s)))
    y = int(40 * s)
    for k in ("gripper", "kit", "reject", "source", "table"):
        m = out[k]
        if "iou" in m:
            txt = f"{k}: IoU {m['iou']:.2f}, centroid offset {m.get('centroid_offset_px')} px"
        else:
            sides = ", ".join(f"{sd[0].upper()} {v['median_px']:+.0f}" for sd, v in m.get("sides", {}).items())
            txt = f"{k} outline: real edge outside(+)/inside(-) by side, px: {sides}"
        if k == "gripper" and "all" in eo:
            def med(key: str) -> float:
                return eo.get(key, {}).get("median_px", float("nan"))
            txt = (f"gripper (g {gripper:.2f}) edge offsets px: arm tops L {med('outer arms, top edges (left)'):+.1f}"
                   f" R {med('outer arms, top edges (right)'):+.1f}, centre {med('inner links, centre edges'):+.1f},"
                   f" gaps {med('gaps outer arm / inner link'):+.1f}; IoU {m['iou']:.2f}")
        cv2.putText(over, txt, (int(20 * s), y), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, COLOURS[k], max(1, int(2 * s)))
        y += int(40 * s)
    side = np.hstack([cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA),
                      cv2.resize(rgb[..., ::-1], (w // 2, h // 2), interpolation=cv2.INTER_AREA)])
    out["_images"] = {"overlay": over, "side_by_side": side, "render": rgb[..., ::-1].copy()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--state", help="json with 'joints' (rad) or 'state': {'position': [...]} or 'position'")
    g.add_argument("--joints-deg", nargs=6, type=float)
    ap.add_argument("--gripper", type=float, default=0.0, help="0 open .. 1 closed (the opening in the image)")
    ap.add_argument("--fit-gripper", action="store_true", help="find the opening that fits the real fingers best")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "validation"))
    ap.add_argument("--name", default="cam2_home")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = M.load_config(a.config)
    if a.state:
        st = json.loads(Path(a.state).read_text())
        q = st.get("joints") or (st.get("state") or {}).get("position") or st.get("position")
    else:
        q = np.radians(a.joints_deg).tolist()
    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"can't read {a.image}")
    res = validate(img, q, cfg, a.gripper, fit_gripper=a.fit_gripper)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ims = res.pop("_images")
    cv2.imwrite(str(out / f"{a.name}_overlay.jpg"), ims["overlay"], [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(str(out / f"{a.name}_side_by_side.jpg"), ims["side_by_side"], [cv2.IMWRITE_JPEG_QUALITY, 88])
    res["image"] = str(a.image)
    (out / f"{a.name}_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("q_rad",)}, indent=1))


if __name__ == "__main__":
    main()
