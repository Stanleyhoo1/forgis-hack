"""Measure where the bins stand on the table from ONE cam2 image taken at a known arm pose; optionally write the
poses into sim/cell.yaml. Run it whenever the table or a bin has moved.

    cd /home/yubow/forgis-hack
    sim/.venv/bin/python sim/measure_bins.py IMAGE.jpg --state state.json [--write] [--overlay out.jpg]
    sim/.venv/bin/python sim/measure_bins.py IMAGE.jpg --joints-deg -90 -90 90 -90 -90 0 [--write]
    # hand-picked rim corners (pixels of the image given), in order around the rim, 3 or 4 per bin:
    sim/.venv/bin/python sim/measure_bins.py IMAGE.jpg --state s.json --corners "kit:505,577;665,565;680,780;525,800"

It prints each pose, the size each box seems to have (a check of cell.yaml's sizes) and saves an overlay image to
check by eye (*_bins.jpg next to the input). --write puts the poses in cell.yaml (comments kept).

How (no learning, geometry only): the arm's FK and cam2.json give the camera pose; each box is a cuboid of its
cell.yaml size standing on the table (table.top_z). The green (kit) and blue (reject) boxes are found by colour and
fitted by matching their projected silhouette (fisheye) to the colour mask (soft IoU); the grey source bin, which is
nearly as white as the table, by its rim: just outside it the image must be table-white, just inside not
(searched over the table and every yaw, then refined). Rows torn by GigE packet loss, the gripper (where the robot
model puts it and the image is dark) and the image outside the lens model's validated radius are ignored. --corners: rim corners unprojected onto the rim's plane, fitted with
the box's rectangle (2D Procrustes). The image can be 2048x1536 or any 4:3 size (the lens model is scaled).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.twin import model as M  # noqa: E402

WORK_WIDTH = 1024  # fitting resolution


# ----------------------------------------------------------------------------------------------- geometry


def box_corners(pose: Any, size: Any, z0: float, taper: float = 0.0) -> np.ndarray:
    """(8, 3) corners of a box with centre [x, y, yaw] standing on z0, top size (sx, sy, sz); bottom 4 then top 4.
    taper: the bottom is this much smaller on every side (stacking boxes' sloped walls)."""
    x, y, yaw = pose
    sx, sy, sz = size
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, s], [-s, c]])
    sign = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / 2
    top = (sign * [sx, sy]) @ rot + [x, y]
    bot = (sign * [sx - 2 * taper, sy - 2 * taper]) @ rot + [x, y]
    return np.vstack([np.c_[bot, np.full(4, z0)], np.c_[top, np.full(4, z0 + sz)]])


def rim_outline(pose: Any, size: Any, z_top: float, step: float = 0.004) -> np.ndarray:
    """(N, 3) points along a box's top outer edge (closed loop)."""
    c = box_corners(pose, (size[0], size[1], 0.0), z_top)[:4]
    pts = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)))
        pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(pts)


FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def box_silhouette(cam: M.CameraModel, base_T_cam: np.ndarray, pose: Any, size: Any, z0: float,
                   taper: float = 0.0, n_edge: int = 16) -> np.ndarray:
    """uint8 mask (cam's size) of a solid box's projection (each face drawn with curved, fisheye edges)."""
    C = box_corners(pose, size, z0, taper)
    mask = np.zeros((cam.height, cam.width), np.uint8)
    t = np.linspace(0, 1, n_edge, endpoint=False)[:, None]
    for f in FACES:  # one face at a time: fillPoly with several overlapping polygons XORs them
        pts = np.vstack([C[f[i]] + (C[f[(i + 1) % 4]] - C[f[i]]) * t for i in range(4)])
        uv = cam.project_world(base_T_cam, pts)
        cv2.fillPoly(mask, [np.round(uv).astype(np.int32)], 1)
    return mask


def norm_yaw(yaw: float, size: Any) -> float:
    """A box's yaw folded by its symmetry: (-pi/2, pi/2], or (-pi/4, pi/4] for a square footprint."""
    period = np.pi / 2 if abs(size[0] - size[1]) < 1e-6 else np.pi
    return float((yaw + period / 2) % period - period / 2)


# ----------------------------------------------------------------------------------------------- image masks


def torn_rows(img: np.ndarray, factor: float = 6.0, pad: int = 3) -> np.ndarray:
    """(H,) bool: rows damaged by GigE packet loss (a full row unlike both neighbours), padded by a few rows."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = np.abs(np.diff(g, axis=0)).mean(1)
    med = max(float(np.median(d)), 0.5)
    bad = np.minimum(np.r_[np.inf, d], np.r_[d, np.inf]) > factor * med
    if pad:
        bad = np.convolve(bad.astype(float), np.ones(2 * pad + 1), "same") > 0
    return bad


def gripper_mask(robot: M.Ur12e, q: Any, cam: M.CameraModel, base_T_cam: np.ndarray,
                 openings: tuple[float, ...] = (0.0, 0.5, 1.0), dilate_px: int = 12) -> np.ndarray:
    """uint8 mask where the 2F-140 can hide the scene (convex hull of each link's mesh, at several openings)."""
    import trimesh

    _, visuals = M.parse_urdf()
    vis = [v for v in visuals if v.kind == "mesh" and "robotiq" in str(v.mesh)]
    verts = {v.mesh: trimesh.load(v.mesh, force="mesh").vertices for v in vis}
    mask = np.zeros((cam.height, cam.width), np.uint8)
    cam_T_base = np.linalg.inv(base_T_cam)
    for g in openings:
        lp = robot.link_poses(q, g)
        for v in vis:
            T = cam_T_base @ lp[v.link] @ v.origin
            P = verts[v.mesh] @ T[:3, :3].T + T[:3, 3]
            P = P[np.arctan2(np.hypot(P[:, 0], P[:, 1]), P[:, 2]) < np.radians(100)]
            if len(P) < 3:
                continue
            uv = cam.project(P).astype(np.float32)
            hull = cv2.convexHull(uv).astype(np.int32)
            cv2.fillConvexPoly(mask, hull, 1)
    if dilate_px:
        mask = cv2.dilate(mask, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
    return mask


def valid_mask(img: np.ndarray, cam: M.CameraModel, robot: M.Ur12e, q: Any, base_T_cam: np.ndarray,
               radius_scale: float = 1.1, torn: bool = True) -> np.ndarray:
    """uint8 1 where the image can be trusted: inside the validated lens radius, not torn, not the gripper."""
    h, w = img.shape[:2]
    valid = np.ones((h, w), np.uint8)
    if cam.valid_radius_px:
        yy, xx = np.mgrid[0:h, 0:w]
        valid &= (np.hypot(xx - cam.K[0, 2], yy - cam.K[1, 2]) <= cam.valid_radius_px * radius_scale).astype(np.uint8)
    if torn:
        valid[torn_rows(img)] = 0
    # the gripper: where the model says it can be AND the image is dark (it is black); the gaps between its
    # fingers stay usable
    zone = gripper_mask(robot, q, cam, base_T_cam)
    dark = (cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2] < 100).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    dark = cv2.dilate(dark, np.ones((13, 13), np.uint8))
    valid &= 1 - (zone & dark)
    return valid


HSV_RANGES = {  # OpenCV HSV (H 0..180): the boxes' plastic, lit and shaded
    "green": ((35, 90, 40), (90, 255, 255)),
    "blue": ((94, 90, 100), (128, 255, 255)),  # bright: not dark-blue clothes
}


def colour_mask(img: np.ndarray, colour: str) -> np.ndarray:
    """uint8 mask of a box colour, cleaned by a small opening."""
    lo, hi = HSV_RANGES[colour]
    m = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), np.array(lo), np.array(hi))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return (m > 0).astype(np.uint8)


def largest_component(mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The largest blob as its filled convex hull (a box's silhouette is nearly convex; this fills its dark inside
    and the blocks in it). Torn rows are bridged first."""
    k_v = max(3, int(round(mask.shape[0] / 25)) | 1)  # ~31 rows at 768: across a torn band
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_v, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return np.zeros_like(mask)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = np.argwhere(lab == k)[:, ::-1].astype(np.int32)
    filled = np.zeros_like(mask)
    cv2.fillConvexPoly(filled, cv2.convexHull(pts), 1)
    return filled


# ----------------------------------------------------------------------------------------------- fits


def _soft(m: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)


def fit_box_mask(target: np.ndarray, valid: np.ndarray, cam: M.CameraModel, base_T_cam: np.ndarray, size: Any,
                 z0: float, init: Any, free_size: bool = False,
                 taper: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a box's [x, y, yaw] (and its x/y size if free_size) so its silhouette matches a mask (soft IoU on valid
    pixels). Returns (pose, size, iou)."""
    tgt = _soft(target) * valid
    size = np.asarray(size, float)

    def unpack(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if free_size:
            return p[:3], np.array([abs(p[3]), abs(p[4]), size[2]])
        return p[:3], size

    def cost(p: np.ndarray) -> float:
        pose, sz = unpack(p)
        sil = _soft(box_silhouette(cam, base_T_cam, pose, sz, z0, taper)) * valid
        inter = np.minimum(sil, tgt).sum()
        union = np.maximum(sil, tgt).sum()
        return 1.0 - inter / max(union, 1e-9)

    p0 = np.r_[init, size[:2]] if free_size else np.asarray(init, float)
    best = None
    for yaw_off in (0.0, np.pi / 2) if not free_size else (0.0,):
        start = p0.copy()
        start[2] += yaw_off
        steps = np.r_[0.01, 0.01, 0.06, 0.01, 0.01][: len(start)]
        simplex = np.vstack([start] + [start + np.eye(len(start))[i] * steps[i] for i in range(len(start))])
        r = minimize(cost, start, method="Nelder-Mead",
                     options={"initial_simplex": simplex, "xatol": 1e-4, "fatol": 1e-5, "maxiter": 600})
        if best is None or r.fun < best.fun:
            best = r
    pose, sz = unpack(best.x)
    return np.array([pose[0], pose[1], norm_yaw(pose[2], sz)]), sz, float(1.0 - best.fun)


def init_from_mask(blob: np.ndarray, cam: M.CameraModel, base_T_cam: np.ndarray, z: float) -> np.ndarray:
    """[x, y, yaw] from a blob: its outline unprojected onto the plane z, then a minimum-area rectangle."""
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.vstack([c.reshape(-1, 2) for c in cnts]).astype(float)
    xyz = cam.ray_plane(base_T_cam, pts, z)
    xy = xyz[np.isfinite(xyz[:, 0]), :2].astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(xy)
    yaw = np.radians(ang) if w >= h else np.radians(ang) + np.pi / 2
    return np.array([cx, cy, yaw])


def nonwhite(img: np.ndarray, sigma: float) -> np.ndarray:
    """How far each pixel is from the white table: saturation + (255 - value), blurred. ~0 on the table."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    d = hsv[..., 1] + (255.0 - hsv[..., 2])
    return cv2.GaussianBlur(d, (0, 0), sigma) if sigma > 0 else d


def _rim_rings(size: Any, z_top: float, yaw: float, delta: float, n_edge: int = 40) -> tuple[np.ndarray, ...]:
    """Rim samples at the origin turned by yaw: the rim, and rings delta outside and inside it (same sample order)."""
    rings = []
    for grow in (0.0, 2 * delta, -2 * delta):
        c = box_corners((0.0, 0.0, yaw), (size[0] + grow, size[1] + grow, 0.0), z_top)[:4]
        t = np.linspace(0, 1, n_edge, endpoint=False)[:, None]
        rings.append(np.vstack([c[i] + (c[(i + 1) % 4] - c[i]) * t for i in range(4)]))
    return tuple(rings)


def rim_contrast(D: np.ndarray, valid: np.ndarray, cam: M.CameraModel, base_T_cam: np.ndarray, size: Any,
                 z_top: float, poses: np.ndarray, delta: float, clip: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """Score many [x, y, yaw] poses (same yaw) of a rim: mean over its samples of (D just inside - D just outside),
    clipped to 0..clip, hidden samples counting 0. Returns (scores (P,), visible fractions (P,))."""
    poses = np.atleast_2d(poses)
    _, out_r, in_r = _rim_rings(size, z_top, poses[0, 2], delta)
    h, w = D.shape
    shift = np.c_[poses[:, :2], np.zeros(len(poses))][:, None, :]

    def sample(ring: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = (ring[None] + shift).reshape(-1, 3)
        uv = cam.project_world(base_T_cam, pts)
        ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        val = np.zeros(len(uv), np.float32)
        vis = np.zeros(len(uv), bool)
        val[ok] = D[vi[ok], ui[ok]]
        vis[ok] = valid[vi[ok], ui[ok]] > 0
        return val.reshape(len(poses), -1), vis.reshape(len(poses), -1)

    d_out, v_out = sample(out_r)
    d_in, v_in = sample(in_r)
    vis = v_out & v_in
    c = np.clip(d_in - d_out, 0.0, clip) * vis
    return c.mean(1) / clip, vis.mean(1)


def fit_rim_contrast(img: np.ndarray, valid: np.ndarray, cam: M.CameraModel, base_T_cam: np.ndarray, size: Any,
                     z_top: float, centre: Any, search_m: float = 0.3, min_visible: float = 0.25,
                     scales: tuple[float, ...] = (0.88, 0.94, 1.0)) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit a light bin's rim on the white table: just outside it the image must be table-white, just inside not.
    Grid search (x, y +-search_m around centre, yaw 0..180, a few size scales) on a blurred image, then x, y, yaw
    and the rim's x/y size together on a sharp one (sizes pulled softly towards the configured ones, so a hidden
    side keeps its configured length). Returns (pose, size seen (sx, sy), score 0..1, visible fraction)."""
    size = np.asarray(size, float)
    coarse, fine = nonwhite(img, 6.0), nonwhite(img, 1.0)
    cx, cy = centre
    xs = np.arange(cx - search_m, cx + search_m + 1e-9, 0.012)
    ys = np.arange(cy - search_m, cy + search_m + 1e-9, 0.012)
    X, Y = np.meshgrid(xs, ys)
    best = (-1.0, None, None)
    for sc_ in scales:
        sz = np.r_[size[:2] * sc_, size[2]]
        for yaw in np.radians(np.arange(0.0, 180.0, 4.0)):
            poses = np.c_[X.ravel(), Y.ravel(), np.full(X.size, yaw)]
            sc, vis = rim_contrast(coarse, valid, cam, base_T_cam, sz, z_top, poses, 0.012)
            sc[vis < min_visible] = -1
            k = int(np.argmax(sc))
            if sc[k] > best[0]:
                best = (float(sc[k]), poses[k], sz)

    def cost(p: np.ndarray, D: np.ndarray, delta: float) -> float:
        sz = np.array([abs(p[3]), abs(p[4]), size[2]])
        sc, vis = rim_contrast(D, valid, cam, base_T_cam, sz, z_top, p[None, :3], delta)
        prior = 0.02 * float(np.sum(((sz[:2] - size[:2]) / 0.03) ** 2))
        return (-float(sc[0]) if vis[0] >= min_visible else 1.0) + prior

    p = np.r_[best[1], best[2][:2]]
    for D, delta, step in ((coarse, 0.012, 0.01), (fine, 0.004, 0.003)):
        simplex = np.vstack([p] + [p + np.eye(5)[i] * st for i, st in enumerate((step, step, step * 3, step, step))])
        r = minimize(cost, p, args=(D, delta), method="Nelder-Mead",
                     options={"initial_simplex": simplex, "xatol": 2e-4, "fatol": 1e-5, "maxiter": 1500})
        p = r.x
    sz = np.array([abs(p[3]), abs(p[4]), size[2]])
    sc, vis = rim_contrast(fine, valid, cam, base_T_cam, sz, z_top, p[None, :3], 0.004)
    return np.array([p[0], p[1], norm_yaw(p[2], sz)]), sz[:2], float(sc[0]), float(vis[0])


def corners_to_pose(cam: M.CameraModel, base_T_cam: np.ndarray, px: Any, size: Any,
                    z_top: float) -> tuple[np.ndarray, float]:
    """[x, y, yaw] from 3-4 rim corners (pixels, in order around the rim): unproject onto z_top, fit the rectangle.
    Returns (pose, rms m)."""
    P = cam.ray_plane(base_T_cam, np.asarray(px, float), z_top)[:, :2]
    if not np.all(np.isfinite(P)):
        raise ValueError("a corner's ray misses the rim plane")
    tmpl = box_corners((0, 0, 0), (size[0], size[1], 0), 0)[:4, :2]
    n = len(P)
    best = (np.inf, None)
    for start in range(4):
        for direction in (1, -1):
            idx = [(start + direction * i) % 4 for i in range(n)]
            A = tmpl[idx]
            ca, cp = A.mean(0), P.mean(0)
            H = (A - ca).T @ (P - cp)
            U, _, Vt = np.linalg.svd(H)
            Rm = Vt.T @ U.T
            if np.linalg.det(Rm) < 0:
                continue
            t = cp - Rm @ ca
            rms = float(np.sqrt(np.mean(np.sum((A @ Rm.T + t - P) ** 2, axis=1))))
            if rms < best[0]:
                yaw = np.arctan2(Rm[1, 0], Rm[0, 0])
                best = (rms, np.array([t[0], t[1], norm_yaw(yaw, size)]))
    return best[1], best[0]


# ----------------------------------------------------------------------------------------------- measure


def measure(img: np.ndarray, q: Any, cfg: dict, corners: dict[str, list] | None = None,
            free_size: bool = True, search_m: float = 0.3) -> dict[str, dict]:
    """Pose of every bin in cfg["bins"] from one cam2 image (BGR, any 4:3 size) at joints q (rad).

    Returns name -> {pose [x, y, yaw], size_fit [sx, sy] or None, method, score, ...}. corners: name -> pixel
    corners (in the given image's pixels) to use instead of the automatic fit for that bin. The source bin is
    searched within search_m of its cell.yaml position; the coloured boxes anywhere in the validated image.
    """
    robot = M.Ur12e(cfg)
    base_T_cam = robot.camera_pose(q, "cam2")
    h0, w0 = img.shape[:2]
    scale = WORK_WIDTH / w0
    work = cv2.resize(img, (WORK_WIDTH, int(round(h0 * scale))), interpolation=cv2.INTER_AREA) if scale != 1 else img
    cam = M.CameraModel.from_config(cfg, "cam2", (work.shape[1], work.shape[0]))
    valid = valid_mask(work, cam, robot, q, base_T_cam)
    z_table = float(cfg["table"]["top_z"])
    out: dict[str, dict] = {}
    corners = corners or {}
    bins = sorted(cfg["bins"], key=lambda b: b["role"] != "source")  # the source bin first: it masks the others
    claimed = np.zeros_like(valid)
    # colour blobs may cross torn rows (bridged later), but must be inside the lens's validated area
    valid_loose = valid_mask(work, cam, robot, q, base_T_cam, torn=False)
    for b in bins:
        name, size = b["name"], np.asarray(b["size_m"], float)
        z_top = z_table + size[2]
        if name in corners:
            px = (np.asarray(corners[name], float) + 0.5) * scale - 0.5  # to the working image's pixels
            pose, rms = corners_to_pose(cam, base_T_cam, px, size, z_top)
            out[name] = {"pose": pose, "size_fit": None, "method": "corners", "score": rms}
        elif b["role"] == "source":
            pose, seen, sc, frac = fit_rim_contrast(work, valid, cam, base_T_cam, size, z_top, b["pose"][:2],
                                                    search_m=search_m)
            out[name] = {"pose": pose, "size_fit": seen, "method": "rim contrast", "score": sc,
                         "visible_fraction": frac}
        else:
            colour = {1: "green", 2: "blue"}.get(int(np.argmax(b["rgb"])))  # by its configured colour
            if colour is None:
                raise ValueError(f"bin {name}: no colour detector for rgb {b['rgb']}: give --corners")
            target = colour_mask(work, colour) & (1 - claimed) & valid_loose
            blob = largest_component(target, valid)
            if blob.sum() < 50:
                out[name] = {"pose": None, "size_fit": None, "method": f"{colour} mask", "score": 0.0,
                             "error": "not found"}
                continue
            init = init_from_mask(blob, cam, base_T_cam, z_top)
            taper = float(b.get("taper_m", 0.0))
            pose, _, iou = fit_box_mask(blob, valid, cam, base_T_cam, size, z_table, init, taper=taper)
            out[name] = {"pose": pose, "size_fit": None, "method": f"{colour} silhouette", "score": iou}
            if free_size:
                _, sz2, _ = fit_box_mask(blob, valid, cam, base_T_cam, size, z_table, pose, free_size=True,
                                         taper=taper)
                out[name]["size_fit"] = sz2[:2]
        if out[name]["pose"] is not None:
            sil = box_silhouette(cam, base_T_cam, out[name]["pose"], size, z_table, float(b.get("taper_m", 0.0)))
            claimed |= cv2.dilate(sil, np.ones((9, 9), np.uint8))
    out["_debug"] = {"work": work, "cam": cam, "base_T_cam": base_T_cam, "valid": valid}
    return out


def draw_overlay(res: dict, cfg: dict, path: str | Path) -> None:
    """Save the working image with each fitted box drawn and the ignored areas dimmed: rim at its configured size in
    yellow, its size as seen in cyan, bottom (with taper) in magenta."""
    d = res["_debug"]
    img = d["work"].copy()
    img[d["valid"] == 0] = (img[d["valid"] == 0] * 0.4).astype(np.uint8)
    z_table = float(cfg["table"]["top_z"])
    for b in cfg["bins"]:
        r = res.get(b["name"])
        if not r or r["pose"] is None:
            continue
        taper = float(b.get("taper_m", 0.0))
        rings = [(z_table + b["size_m"][2], b["size_m"], (0, 255, 255)),
                 (z_table, np.subtract(b["size_m"], [2 * taper, 2 * taper, 0]), (255, 0, 255))]
        if r.get("size_fit") is not None:  # the rim's size as seen, at the configured height
            rings.append((z_table + b["size_m"][2], [*r["size_fit"], 0.0], (255, 255, 0)))
        for z, size, col in rings:
            uv = d["cam"].project_world(d["base_T_cam"], rim_outline(r["pose"], size, z))
            cv2.polylines(img, [np.round(uv).astype(np.int32).reshape(-1, 1, 2)], True, col, 2)
        uv = d["cam"].project_world(d["base_T_cam"], [[r["pose"][0], r["pose"][1], z_table + b["size_m"][2]]])[0]
        cv2.putText(img, b["name"], (int(uv[0]) - 30, int(uv[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(str(path), img)


def write_cell_yaml(path: str | Path, poses: dict[str, Any], note: str) -> None:
    """Replace each named bin's ``pose:`` and ``measured:`` lines in cell.yaml, keeping its comments."""
    lines = Path(path).read_text().splitlines(keepends=True)
    current = None
    in_bins = False
    for i, line in enumerate(lines):
        if re.match(r"^bins:", line):
            in_bins = True
            continue
        if in_bins and re.match(r"^\S", line):
            in_bins = False
        if not in_bins:
            continue
        m = re.match(r"^\s*-\s*name:\s*(\S+)", line)
        if m:
            current = m.group(1)
            continue
        if current in poses:
            indent = re.match(r"^(\s*)", line).group(1)
            if re.match(r"^\s*pose:", line):
                p = poses[current]
                lines[i] = f"{indent}pose: [{p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}]\n"
            elif re.match(r"^\s*measured:", line):
                lines[i] = f'{indent}measured: {json.dumps(note)}\n'
    Path(path).write_text("".join(lines))


def parse_corners(spec: list[str]) -> dict[str, list]:
    """["source:824,344;1287,344;1300,900", ...] -> {"source": [[824, 344], ...]}."""
    out = {}
    for s in spec:
        name, pts = s.split(":", 1)
        out[name] = [[float(v) for v in p.split(",")] for p in pts.split(";") if p.strip()]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--joints-deg", nargs=6, type=float, metavar="J")
    g.add_argument("--joints-rad", nargs=6, type=float, metavar="J")
    g.add_argument("--state", help="a json with the robot state: {'position': [...]} or {'state': {'position': ...}}"
                                   " or a calibration sample's {'joints': [...]}")
    ap.add_argument("--config", default=None, help="cell yaml (default sim/cell.yaml)")
    ap.add_argument("--corners", action="append", default=[], help='NAME:u,v;u,v;u,v[;u,v] rim corners in order')
    ap.add_argument("--write", action="store_true", help="write the poses into the cell yaml")
    ap.add_argument("--overlay", default=None, help="save a check image (default: next to the input, *_bins.jpg)")
    ap.add_argument("--note", default=None, help="the measured: text (default: estimated from one image, <date>)")
    ap.add_argument("--search-m", type=float, default=0.3,
                    help="search the source bin this far around its cell.yaml position (m, default 0.3)")
    a = ap.parse_args()

    cfg = M.load_config(a.config)
    if a.state:
        s = json.loads(Path(a.state).read_text())
        s = s.get("state", s)
        q = np.asarray(s.get("position", s.get("joints")), float)
    elif a.joints_deg:
        q = np.radians(a.joints_deg)
    else:
        q = np.asarray(a.joints_rad, float)
    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"can't read {a.image}")
    res = measure(img, q, cfg, parse_corners(a.corners), search_m=a.search_m)
    for b in cfg["bins"]:
        r = res[b["name"]]
        if r["pose"] is None:
            print(f"{b['name']:8s} NOT FOUND ({r['method']})")
            continue
        p = r["pose"]
        sf = "" if r["size_fit"] is None else f"  size seen {r['size_fit'][0]:.3f} x {r['size_fit'][1]:.3f}"
        print(f"{b['name']:8s} pose [{p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}] (yaw {np.degrees(p[2]):.1f} deg)  "
              f"{r['method']} score {r['score']:.3f}{sf}  (cell.yaml size {b['size_m'][0]} x {b['size_m'][1]})")
        weak = (r["method"] == "rim contrast" and (r["score"] < 0.3 or r.get("visible_fraction", 1) < 0.3)) or \
               (r["method"].endswith("silhouette") and r["score"] < 0.8)
        if weak:
            print(f"  WARNING: weak fit for {b['name']}: check the overlay; else give its rim corners with --corners")
    overlay = a.overlay or str(Path(a.image).with_name(Path(a.image).stem + "_bins.jpg"))
    draw_overlay(res, cfg, overlay)
    print(f"overlay: {overlay}")
    if a.write:
        note = a.note or (f"estimated from one image, {datetime.now():%Y-%m-%d %H:%M} ({Path(a.image).name}, "
                          f"measure_bins.py); re-measure after the table is moved")
        poses = {b["name"]: res[b["name"]]["pose"] for b in cfg["bins"] if res[b["name"]]["pose"] is not None}
        write_cell_yaml(cfg["_path"], poses, note)
        print(f"wrote {len(poses)} poses to {cfg['_path']}")


if __name__ == "__main__":
    main()
