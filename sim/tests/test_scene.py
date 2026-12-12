"""Random scenes: counts and defects as configured, blocks inside the source bin, no interpenetration > 1 mm."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from scipy import ndimage

from sim.twin import model as M
from sim.twin import scene as S

PITCH = 0.0005  # voxel size for the interpenetration check (m)


@pytest.fixture(scope="module")
def cfg() -> dict:
    return M.load_config()


@pytest.fixture(scope="module")
def scenes(cfg) -> list[S.SceneSpec]:
    return [S.sample_scene(cfg, np.random.default_rng(s), n_blocks=20 if s < 2 else None, seed=s) for s in range(4)]


def test_parts_load(cfg):
    for model in cfg["blocks"]["models"]:
        parts = S.block_parts(cfg, model)
        assert set(parts) == set(S.PARTS)
        h = parts["housing"].bounds
        assert 0.004 < h[1, 0] - h[0, 0] < 0.007 and 0.04 < h[1, 1] - h[0, 1] < 0.061  # metres, X thin, Y long
        assert parts["clamp_0"].centroid[1] < parts["clamp_1"].centroid[1]


def test_counts_and_defects(cfg, scenes):
    B = cfg["blocks"]
    for sc in scenes:
        n = len(sc.blocks)
        lo, hi = B["in_source_range"]
        assert lo <= n <= max(hi, 20)
        colours = Counter(b.colour for b in sc.blocks)
        bad = Counter(b.colour for b in sc.blocks if b.defective)
        for c in colours:
            assert colours[c] <= B["counts"][c] and bad[c] <= B["defective"][c]
        for b in sc.blocks:
            assert bool(b.missing_parts) == b.defective
            assert set(b.missing_parts) <= set(B["defect_parts"])
            assert b.model in B["colour_models"][b.colour]
    full = scenes[0]  # all 20: exactly the audited set
    assert len(full.blocks) == 20
    assert Counter(b.colour for b in full.blocks) == Counter(cfg["blocks"]["counts"])
    assert Counter(b.colour for b in full.blocks if b.defective) == Counter(cfg["blocks"]["defective"])


def test_json_round_trip(scenes):
    sc = scenes[1]
    back = S.SceneSpec.from_json(sc.to_json())
    assert back == sc
    assert np.allclose(back.blocks[3].matrix(), sc.blocks[3].matrix())


def test_bins_from_config(cfg, scenes):
    jit = cfg["bins_jitter"]
    for sc in scenes:
        for b, c in zip(sc.bins, cfg["bins"]):
            assert b["name"] == c["name"] and b["size_m"] == list(c["size_m"])
            assert np.hypot(b["pose"][0] - c["pose"][0], b["pose"][1] - c["pose"][1]) <= np.sqrt(2) * jit["xy_m"]
            assert abs(b["pose"][2] - c["pose"][2]) <= np.radians(jit["yaw_deg"]) + 1e-9
    m = S.bin_mesh(scenes[0].bin("source"), cfg["table"]["top_z"])
    assert m.is_watertight and m.volume > 0


def test_blocks_inside_source_bin(cfg, scenes):
    z_table = cfg["table"]["top_z"]
    for sc in scenes:
        src = sc.bin("source")
        inv = np.linalg.inv(S.bin_frame(src, z_table))
        sx, sy, sz = src["size_m"]
        w, t = src["wall_m"], src["taper_m"]
        for b in sc.blocks:
            for _, mesh, _ in S.block_meshes(cfg, b):
                P = mesh.vertices @ inv[:3, :3].T + inv[:3, 3]
                assert np.all(np.abs(P[:, 0]) <= sx / 2 - t - w + 1e-6), b.id
                assert np.all(np.abs(P[:, 1]) <= sy / 2 - t - w + 1e-6), b.id
                assert P[:, 2].min() >= w - 1e-6 and P[:, 2].max() <= sz, b.id
            assert b.top_z <= z_table + sz


def _occupancy(mesh) -> set[tuple[int, int, int]]:
    """Filled voxels (world grid of PITCH) of a watertight mesh: surface samples, then hole filling."""
    pts = mesh.sample(int(mesh.area / (PITCH / 2) ** 2) + 1000)
    pts = np.vstack([pts, mesh.vertices])
    idx = np.floor(pts / PITCH).astype(int)
    lo = idx.min(0)
    grid = np.zeros(idx.max(0) - lo + 1, bool)
    grid[tuple((idx - lo).T)] = True
    grid = ndimage.binary_fill_holes(grid)
    return grid, lo


def test_no_interpenetration(cfg, scenes):
    """No block reaches more than ~1 mm into another (voxels eroded by 1 mm vs the other's voxels)."""
    erode = int(round(0.001 / PITCH))
    for sc in scenes[:2]:
        occ = []
        for b in sc.blocks:
            import trimesh

            mesh = trimesh.util.concatenate([m for _, m, _ in S.block_meshes(cfg, b)])
            grid, lo = _occupancy(mesh)
            core = ndimage.binary_erosion(grid, iterations=erode)
            occ.append((grid, lo, core))
        for i in range(len(occ)):
            gi, loi, ci = occ[i]
            if not ci.any():
                continue
            ci_idx = np.argwhere(ci) + loi
            for j in range(len(occ)):
                if i == j:
                    continue
                gj, loj, _ = occ[j]
                rel = ci_idx - loj
                ok = np.all((rel >= 0) & (rel < gj.shape), axis=1)
                if not ok.any():
                    continue
                hits = gj[tuple(rel[ok].T)].sum()
                assert hits == 0, f"scene {sc.seed}: block {sc.blocks[i].id} is >1 mm inside block {sc.blocks[j].id}"


def test_piles_and_free_targets(scenes):
    sc = scenes[0]
    assert any(b.support == "blocks" for b in sc.blocks)  # some lie on others
    assert len(sc.free_blocks()) >= 3  # some have nothing on top
    rests = Counter(b.rest for b in sc.blocks)
    assert rests["flat_open_up"] + rests["flat_open_down"] >= len(sc.blocks) // 2


def test_lights_and_camera(cfg, scenes):
    L = cfg["lighting"]
    for sc in scenes:
        assert L["ambient"][0] <= sc.lights["ambient"] <= L["ambient"][1]
        assert L["key_lights"][0] <= len(sc.lights["keys"]) <= L["key_lights"][1]
        for k in sc.lights["keys"]:
            assert np.isclose(np.linalg.norm(k["direction"]), 1.0) and k["direction"][2] > 0
        C = cfg["camera_jitter"]
        assert C["exposure_scale"][0] <= sc.camera["exposure_scale"] <= C["exposure_scale"][1]
        assert len(sc.camera["white_balance"]) == 3
