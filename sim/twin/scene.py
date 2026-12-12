"""Random scenes of the kitting cell: the table, the three bins (cell.yaml poses, jittered) and terminal blocks from
the CAD parts, jumbled in the source bin, plus lighting and camera jitter. Everything in the robot's base frame (m).

A block's ``pose`` maps its CAD frame (assets/cad: X width, Y length, Z up, rail feet at Z = 0; scaled to metres;
the housing is open on its +X side) to the base frame, as [x, y, z, qx, qy, qz, qw]. Every part of the block loads
in that same frame, so a renderer draws each part of ``block_parts(cfg, model)`` (minus ``missing_parts``) at it.

Settling: blocks are dropped one by one onto a height map of the bin floor and the blocks already there (each
block's surface sampled densely): no interpenetration, piles possible; a block landing on others gets a small
random tilt. Not a physics settle: Isaac Sim can re-settle with physics.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from sim.twin import model as M

PARTS = ("housing", "busbar", "clamp_0", "clamp_1", "screw_0", "screw_1")


# ----------------------------------------------------------------------------------------------- specs


@dataclass
class BlockSpec:
    """One terminal block in the scene."""

    id: int
    model: str
    colour: str
    defective: bool
    missing_parts: list[str]
    rest: str  # flat_open_up, flat_open_down, on_edge, on_end
    pose: list[float]  # CAD frame -> base: [x, y, z, qx, qy, qz, qw]
    centre: list[float] = field(default_factory=list)  # centre of its world bounding box (m)
    top_z: float = 0.0  # its highest point (m)
    covered: float = 0.0  # share of its footprint with another block on top (0 = free)
    support: str = "floor"  # "floor" or "blocks"

    def matrix(self) -> np.ndarray:
        """4x4 base_T_block."""
        return M.pose_to_matrix(self.pose)


@dataclass
class SceneSpec:
    """A sampled scene: all a renderer or the episode generator needs (JSON round-trips)."""

    table: dict
    bins: list[dict]
    blocks: list[BlockSpec]
    lights: dict
    camera: dict
    seed: int | None = None

    def to_json(self) -> str:
        """JSON text."""
        return json.dumps(asdict(self), indent=1)

    @classmethod
    def from_json(cls, text: str) -> "SceneSpec":
        """From to_json's text."""
        d = json.loads(text)
        d["blocks"] = [BlockSpec(**b) for b in d["blocks"]]
        return cls(**d)

    def bin(self, role_or_name: str) -> dict:
        """A bin by role (source/kit/reject) or name."""
        for b in self.bins:
            if b["role"] == role_or_name or b["name"] == role_or_name:
                return b
        raise KeyError(role_or_name)

    def block(self, block_id: int) -> BlockSpec:
        """A block by id."""
        for b in self.blocks:
            if b.id == block_id:
                return b
        raise KeyError(block_id)

    def free_blocks(self, max_covered: float = 0.05) -> list[BlockSpec]:
        """Blocks with (almost) nothing on top: candidate targets."""
        return [b for b in self.blocks if b.covered <= max_covered]


# ----------------------------------------------------------------------------------------------- geometry


@lru_cache(maxsize=None)
def _load_parts(paths: tuple[tuple[str, str], ...], unit: float) -> dict[str, Any]:
    import trimesh

    out = {}
    for kind, path in paths:
        m = trimesh.load(path, force="mesh")
        m.apply_scale(unit)
        if kind in ("clamps", "screws"):
            pieces = sorted(m.split(only_watertight=False), key=lambda p: p.centroid[1])  # along the block (Y)
            if len(pieces) != 2:
                raise ValueError(f"{path}: expected 2 bodies, found {len(pieces)}")
            for i, p in enumerate(pieces):
                out[f"{kind[:-1]}_{i}"] = p
        else:
            out[kind] = m
    return out


def block_parts(cfg: dict, model: str) -> dict[str, Any]:
    """trimesh parts of a block model in its CAD frame (metres): housing, busbar, clamp_0/1, screw_0/1."""
    b = cfg["blocks"]
    paths = tuple((k, str(M.resolve(cfg, v))) for k, v in b["models"][model].items())
    return _load_parts(paths, float(b.get("mesh_unit_m", 0.001)))


def block_meshes(cfg: dict, block: BlockSpec) -> list[tuple[str, Any, tuple[float, float, float]]]:
    """(part, trimesh in the base frame, rgb) for every part present in a block: for renderers and checks."""
    parts = block_parts(cfg, block.model)
    T = block.matrix()
    plastic = tuple(cfg["blocks"]["colours"][block.colour])
    metal = tuple(cfg["blocks"].get("metal_rgb", (0.72, 0.72, 0.7)))
    out = []
    for name in PARTS:
        if name in block.missing_parts or name not in parts:
            continue
        m = parts[name].copy()
        m.apply_transform(T)
        out.append((name, m, plastic if name == "housing" else metal))
    return out


@lru_cache(maxsize=None)
def _surface_points(paths: tuple[tuple[str, str], ...], unit: float, missing: tuple[str, ...],
                    spacing: float) -> np.ndarray:
    """Dense points on a block's surface (CAD frame, m): vertices plus area-uniform samples ~spacing apart."""
    parts = _load_parts(paths, unit)
    pts = []
    for name, m in parts.items():
        if name in missing:
            continue
        n = int(m.area / spacing ** 2) + 1
        rng = np.random.default_rng(0)
        tri = m.triangles
        idx = rng.choice(len(tri), n, p=m.area_faces / m.area)
        r = rng.random((n, 2))
        flip = r.sum(1) > 1
        r[flip] = 1 - r[flip]
        t = tri[idx]
        pts.append(t[:, 0] + r[:, :1] * (t[:, 1] - t[:, 0]) + r[:, 1:] * (t[:, 2] - t[:, 0]))
        pts.append(m.vertices)
    return np.vstack(pts)


def block_points(cfg: dict, model: str, missing: list[str] | tuple[str, ...] = (), spacing: float = 0.0004
                 ) -> np.ndarray:
    """(N, 3) surface points of a block (CAD frame, m), its missing parts left out."""
    b = cfg["blocks"]
    paths = tuple((k, str(M.resolve(cfg, v))) for k, v in b["models"][model].items())
    return _surface_points(paths, float(b.get("mesh_unit_m", 0.001)), tuple(sorted(missing)), spacing)


def bin_frame(bin_: dict, table_z: float) -> np.ndarray:
    """4x4 base_T_bin: origin at the bin's centre on the table, x along size_m[0], z up."""
    x, y, yaw = bin_["pose"]
    T = M.rot_z(yaw)
    T[:3, 3] = [x, y, table_z]
    return T


def bin_mesh(bin_: dict, table_z: float) -> Any:
    """Watertight trimesh of an open-top bin with sloped walls (outer size at the rim, floor wall_m thick), in base."""
    import trimesh

    sx, sy, sz = bin_["size_m"]
    w = float(bin_.get("wall_m", 0.002))
    t = float(bin_.get("taper_m", 0.0))

    def rect(hx: float, hy: float, z: float) -> np.ndarray:
        return np.array([[-hx, -hy, z], [hx, -hy, z], [hx, hy, z], [-hx, hy, z]])

    # wall thickness measured horizontally; the inner faces slope like the outer ones
    ot = rect(sx / 2, sy / 2, sz)
    ob = rect(sx / 2 - t, sy / 2 - t, 0.0)
    it = rect(sx / 2 - w, sy / 2 - w, sz)
    ib = rect(sx / 2 - t * (1 - w / sz) - w, sy / 2 - t * (1 - w / sz) - w, w)
    V = np.vstack([ot, ob, it, ib])  # 0-3 outer top, 4-7 outer bottom, 8-11 inner top, 12-15 inner floor
    F = []

    def quad(a: int, b: int, c: int, d: int) -> None:
        F.extend([[a, b, c], [a, c, d]])

    for i in range(4):
        j = (i + 1) % 4
        quad(4 + i, 4 + j, j, i)          # outer wall
        quad(8 + i, 8 + j, 12 + j, 12 + i)  # inner wall
        quad(i, j, 8 + j, 8 + i)          # rim top
    quad(4, 7, 6, 5)                       # outer bottom (down)
    quad(12, 13, 14, 15)                   # inner floor (up)
    m = trimesh.Trimesh(V, np.array(F), process=True)
    m.fix_normals()
    m.apply_transform(bin_frame(bin_, table_z))
    return m


def table_mesh(table: dict, thickness: float = 0.03) -> Any:
    """trimesh box of the table top (its top face at top_z)."""
    import trimesh

    sx, sy = table["size_m"]
    x, y, yaw = table["pose"]
    T = M.rot_z(yaw)
    T[:3, 3] = [x, y, table["top_z"] - thickness / 2]
    return trimesh.creation.box((sx, sy, thickness), T)


def rest_rotation(rest: str, rng: np.random.Generator) -> np.ndarray:
    """3x3 turning a block's CAD frame so that it lies as named (before the yaw about vertical)."""
    rx = lambda a: M.axis_angle((1, 0, 0), a)  # noqa: E731
    ry = lambda a: M.axis_angle((0, 1, 0), a)  # noqa: E731
    if rest == "flat_open_up":       # +X (open side) up
        return ry(-np.pi / 2)
    if rest == "flat_open_down":     # +X down
        return ry(np.pi / 2)
    if rest == "on_edge":            # feet down (as on the rail) or top down
        return np.eye(3) if rng.random() < 0.5 else rx(np.pi)
    if rest == "on_end":             # Y vertical
        return rx(np.pi / 2) if rng.random() < 0.5 else rx(-np.pi / 2)
    raise ValueError(f"unknown rest {rest!r}")


# ----------------------------------------------------------------------------------------------- sampling


def _kelvin_rgb(k: float) -> list[float]:
    """Approximate rgb (0..1, max 1) of a black body at k kelvin (Tanner Helland's fit)."""
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.7 * (t - 60) ** -0.1332
    g = 99.47 * np.log(t) - 161.1 if t <= 66 else 288.1 * (t - 60) ** -0.0755
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5 * np.log(t - 10) - 305.0)
    c = np.clip([r, g, b], 0, 255) / 255.0
    return (c / c.max()).round(4).tolist()


def _sample_lights(cfg: dict, rng: np.random.Generator) -> dict:
    L = cfg["lighting"]
    u = lambda r: float(rng.uniform(*r))  # noqa: E731
    n = int(rng.integers(L["key_lights"][0], L["key_lights"][1] + 1))
    keys = [{"azimuth_deg": u(L["key_azimuth_deg"]), "elevation_deg": u(L["key_elevation_deg"]),
             "intensity": u(L["key_intensity"]), "rgb": _kelvin_rgb(u(L["colour_temperature_k"]))} for _ in range(n)]
    for k in keys:  # unit vector from the scene towards the light, base frame
        az, el = np.radians(k["azimuth_deg"]), np.radians(k["elevation_deg"])
        k["direction"] = [float(np.cos(el) * np.cos(az)), float(np.cos(el) * np.sin(az)), float(np.sin(el))]
    return {"ambient": u(L["ambient"]), "keys": keys}


def _sample_camera(cfg: dict, rng: np.random.Generator) -> dict:
    C = cfg["camera_jitter"]
    wb = float(C.get("white_balance_jitter", 0.0))
    return {"exposure_scale": float(rng.uniform(*C["exposure_scale"])),
            "gain_noise_std": float(rng.uniform(*C["gain_noise_std"])),
            "white_balance": (1.0 + rng.uniform(-wb, wb, 3)).round(4).tolist(),
            "torn_rows": bool(rng.random() < float(C.get("torn_rows_prob", 0.0)))}


def _block_set(cfg: dict, rng: np.random.Generator, n: int) -> list[tuple[str, bool]]:
    """n (colour, defective) drawn without replacement from the audited set."""
    B = cfg["blocks"]
    full = []
    for colour, count in B["counts"].items():
        bad = int(B["defective"].get(colour, 0))
        full += [(colour, i < bad) for i in range(int(count))]
    idx = rng.choice(len(full), size=min(n, len(full)), replace=False)
    return [full[i] for i in sorted(idx)]


def sample_scene(cfg: dict, rng: np.random.Generator, n_blocks: int | None = None,
                 seed: int | None = None) -> SceneSpec:
    """A random scene: bins at their cell.yaml poses (jittered by bins_jitter), n_blocks (default: drawn from
    blocks.in_source_range) settled in the source bin, lights and camera jitter."""
    table_z = float(cfg["table"]["top_z"])
    jit = cfg.get("bins_jitter", {})
    bins = []
    for b in cfg["bins"]:
        d = {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in b.items()}
        x, y, yaw = b["pose"]
        jxy, jyaw = float(jit.get("xy_m", 0.0)), np.radians(float(jit.get("yaw_deg", 0.0)))
        d["pose"] = [float(x + rng.uniform(-jxy, jxy)), float(y + rng.uniform(-jxy, jxy)),
                     float(yaw + rng.uniform(-jyaw, jyaw))]
        bins.append(d)
    t = cfg["table"]
    table = {"top_z": table_z, "size_m": list(t["size_m"]), "pose": list(t["pose"]), "rgb": list(t["rgb"])}
    B = cfg["blocks"]
    if n_blocks is None:
        lo, hi = B.get("in_source_range", [B["count"], B["count"]])
        n_blocks = int(rng.integers(lo, hi + 1))
    source = next(b for b in bins if b["role"] == "source")
    blocks = settle_blocks(cfg, rng, source, table_z, _block_set(cfg, rng, n_blocks))
    return SceneSpec(table=table, bins=bins, blocks=blocks, lights=_sample_lights(cfg, rng),
                     camera=_sample_camera(cfg, rng), seed=seed)


def settle_blocks(cfg: dict, rng: np.random.Generator, bin_: dict, table_z: float,
                  colours: list[tuple[str, bool]]) -> list[BlockSpec]:
    """Drop blocks of the given (colour, defective) one by one into a bin, onto a height map (bin frame)."""
    B = cfg["blocks"]
    cell = float(B.get("settle_cell_m", 0.001))
    sx, sy, sz = bin_["size_m"]
    wall, taper = float(bin_.get("wall_m", 0.002)), float(bin_.get("taper_m", 0.0))
    margin = float(B.get("floor_margin_m", 0.004))
    hx, hy = sx / 2 - taper - wall - margin, sy / 2 - taper - wall - margin  # usable floor half sizes
    floor = wall
    nx, ny = int(np.ceil(2 * hx / cell)), int(np.ceil(2 * hy / cell))
    height = np.full((nx, ny), floor)
    owner = np.full((nx, ny), -1)
    rests = list(B["rest_weights"].items())
    rest_p = np.array([w for _, w in rests], float)
    rest_p /= rest_p.sum()
    defect_names = list(B["defect_parts"])
    defect_p = np.array([B["defect_parts"][k] for k in defect_names], float)
    defect_p /= defect_p.sum()
    tilt_max = np.radians(float(B.get("tilt_jitter_deg", 0.0)))
    overlap = float(B.get("overlap_fraction", 0.0))
    T_bin = bin_frame(bin_, table_z)

    placed: list[tuple[BlockSpec, np.ndarray]] = []
    footprints: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for bid, (colour, defective) in enumerate(colours):
        model = str(rng.choice(B["colour_models"][colour]))
        missing = [str(rng.choice(defect_names, p=defect_p))] if defective else []
        pts_cad = block_points(cfg, model, missing)
        cad_centre = (pts_cad.min(0) + pts_cad.max(0)) / 2
        pts0 = pts_cad - cad_centre  # about its bounding-box centre
        for _attempt in range(60):
            rest = rests[int(rng.choice(len(rests), p=rest_p))][0]
            R = M.axis_angle((0, 0, 1), rng.uniform(-np.pi, np.pi)) @ rest_rotation(rest, rng)
            if placed and rng.random() < overlap:  # near another block: piles
                other = placed[int(rng.integers(len(placed)))][1]
                xy = other + rng.uniform(-0.02, 0.02, 2)
            else:
                xy = rng.uniform([-hx, -hy], [hx, hy])
            P = pts0 @ R.T
            lo_xy, hi_xy = -np.array([hx, hy]) - P.min(0)[:2], np.array([hx, hy]) - P.max(0)[:2]
            if np.any(lo_xy > hi_xy):  # doesn't fit lying this way
                continue
            xy = np.clip(xy, lo_xy, hi_xy)
            ix = np.floor((P[:, 0] + xy[0] + hx) / cell).astype(int).clip(0, nx - 1)
            iy = np.floor((P[:, 1] + xy[1] + hy) / cell).astype(int).clip(0, ny - 1)
            on_blocks = bool(np.any(height[ix, iy] > floor + 1e-4))
            if on_blocks and tilt_max > 0:  # landing on others: a small random tilt
                ax = rng.normal(size=2)
                tilt = M.axis_angle((ax[0], ax[1], 0.0), rng.uniform(0, tilt_max))
                R = tilt @ R
                P = pts0 @ R.T
                lo_xy, hi_xy = -np.array([hx, hy]) - P.min(0)[:2], np.array([hx, hy]) - P.max(0)[:2]
                if np.any(lo_xy > hi_xy):
                    continue
                xy = np.clip(xy, lo_xy, hi_xy)
                ix = np.floor((P[:, 0] + xy[0] + hx) / cell).astype(int).clip(0, nx - 1)
                iy = np.floor((P[:, 1] + xy[1] + hy) / cell).astype(int).clip(0, ny - 1)
            # drop: the lowest z where no point of the block is below the height map in its column
            z = float(np.max(height[ix, iy] - P[:, 2]))
            top = z + P[:, 2].max()
            if top > sz - 0.01:  # would stick out of the bin
                continue
            # update the height map with the block's top surface, column by column
            flat = ix * ny + iy
            zt = z + P[:, 2]
            hmax = np.full(nx * ny, -np.inf)
            np.maximum.at(hmax, flat, zt)
            cells = np.flatnonzero(np.isfinite(hmax))
            hv = height.ravel()
            ov = owner.ravel()
            hv[cells] = np.maximum(hv[cells], hmax[cells])
            ov[cells] = bid
            footprints[bid] = (cells, hmax[cells])
            # pose: CAD frame -> bin -> base
            T_local = np.eye(4)
            T_local[:3, :3] = R
            T_local[:3, 3] = [xy[0], xy[1], z]
            T_cad = np.eye(4)
            T_cad[:3, 3] = -cad_centre
            T = T_bin @ T_local @ T_cad
            Pw = (pts0 @ R.T + [xy[0], xy[1], z]) @ T_bin[:3, :3].T + T_bin[:3, 3]
            spec = BlockSpec(id=bid, model=model, colour=colour, defective=defective, missing_parts=missing,
                             rest=rest, pose=M.matrix_to_pose(T).round(7).tolist(),
                             centre=((Pw.min(0) + Pw.max(0)) / 2).round(6).tolist(),
                             top_z=round(float(Pw[:, 2].max()), 6),
                             support="blocks" if z + P[:, 2].min() > floor + 1e-4 else "floor")
            placed.append((spec, xy))
            break
    # covered: share of each block's footprint cells now owned (topped) by another block
    ov = owner.ravel()
    for spec, _ in placed:
        cells, _ = footprints[spec.id]
        spec.covered = round(float(np.mean(ov[cells] != spec.id)), 4)
    return [s for s, _ in placed]
