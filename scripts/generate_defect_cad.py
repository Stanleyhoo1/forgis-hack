"""Generate synthetic defective DIN-rail terminal block STL assemblies from assets/cad/ for Isaac Sim.

Uses pure Python + NumPy on the binary STL meshes in assets/cad/ (where all parts of each terminal block share
one coordinate frame in mm: X = width, Y = length, Z = up, rail feet at Z = 0).

    python scripts/generate_defect_cad.py --out data/cad_defects
    python scripts/generate_defect_cad.py --out data/cad_defects --models rs_878_7496 wtn_4

Generates per model:
  - intact.stl                  (full assembly: housing + busbar + 2 clamps + 2 screws)
  - missing_screw_left.stl      (1 screw removed)
  - missing_screw_right.stl     (other screw removed)
  - missing_screws_both.stl     (both screws removed)
  - missing_clamp_left.stl      (1 clamp + its screw removed)
  - snapped_rail_foot_left.stl  (left DIN-rail mounting foot clipped at Z < 10 mm)
  - cracked_housing.stl         (diagonal crack notch cut across the housing side wall)
  - manifest.json               (metadata, bounds, triangle counts, defect labels, colour presets for Isaac Sim)
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAD_DIR = ROOT / "assets" / "cad"

STL_DTYPE = np.dtype([("normal", "<3f4"), ("verts", "<3f4", (3,)), ("attr", "<u2")])

MODELS: dict[str, dict[str, str]] = {
    "rs_878_7496": {
        "dir": "DIN_rail_terminal_block_RS_878-7496",
        "housing": "DIN_terminal_block_RS_878-7496_housing.stl",
        "busbar": "DIN_terminal_block_RS_878-7496_busbar.stl",
        "clamp": "DIN_terminal_block_RS_878-7496_clamp_x2.stl",
        "screw": "DIN_terminal_block_RS_878-7496_screw_M3_x2.stl",
    },
    "wtn_4": {
        "dir": "DIN_rail_terminal_block_Wieland_WTN_4",
        "housing": "DIN_terminal_block_WTN_4_housing.stl",
        "busbar": "DIN_terminal_block_WTN_4_busbar.stl",
        "clamp": "DIN_terminal_block_WTN_4_clamp_x2.stl",
        "screw": "DIN_terminal_block_WTN_4_screw_x2.stl",
    },
}

# Approximate PBR base colours (linear RGB) for Isaac Sim domain randomization across the 3 Challenge 3 colours.
HOUSING_COLORS: dict[str, dict[str, Any]] = {
    "blue": {"rgb": [0.06, 0.25, 0.68], "roughness": 0.42},
    "black": {"rgb": [0.04, 0.04, 0.05], "roughness": 0.48},
    "beige": {"rgb": [0.76, 0.68, 0.54], "roughness": 0.45},
}


def read_binary_stl(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"{path}: truncated binary STL")
    n = struct.unpack("<I", raw[80:84])[0]
    expected = 84 + n * STL_DTYPE.itemsize
    if len(raw) < expected:
        raise ValueError(f"{path}: expected {expected} bytes for {n} triangles, got {len(raw)}")
    return np.frombuffer(raw, dtype=STL_DTYPE, offset=84, count=n).copy()


def write_binary_stl(path: Path, tris: np.ndarray, header_text: str = "Forgis Challenge 3 synthetic CAD") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    out = np.ascontiguousarray(tris, dtype=STL_DTYPE)
    with path.open("wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(out)))
        f.write(out.tobytes())


def tri_centroids(tris: np.ndarray) -> np.ndarray:
    """Return (N, 3) centroids of triangle array."""
    return np.mean(tris["verts"], axis=1)


def split_pair_by_y(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a symmetric 2-part mesh (clamp_x2 or screw_x2) into (left_y, right_y) along its Y midpoint."""
    cy = tri_centroids(tris)[:, 1]
    mid_y = 0.5 * (float(cy.min()) + float(cy.max()))
    left = tris[cy < mid_y]
    right = tris[cy >= mid_y]
    return left, right


def snap_rail_foot(housing: np.ndarray, side: str = "left") -> np.ndarray:
    """Remove triangles forming one DIN-rail mounting foot (Z < 10.5 mm on one Y end of the housing)."""
    c = tri_centroids(housing)
    y_min, y_max = float(c[:, 1].min()), float(c[:, 1].max())
    y_span = y_max - y_min
    z_cut = float(c[:, 2].min()) + 10.5  # mm from rail base Z = 0
    if side == "left":
        drop = (c[:, 2] < z_cut) & (c[:, 1] < y_min + 0.36 * y_span)
    else:
        drop = (c[:, 2] < z_cut) & (c[:, 1] > y_max - 0.36 * y_span)
    return housing[~drop]


def crack_housing_wall(housing: np.ndarray) -> np.ndarray:
    """Carve a visible diagonal crack/chip wedge into the upper side wall of the housing."""
    c = tri_centroids(housing)
    y_mid = 0.5 * (float(c[:, 1].min()) + float(c[:, 1].max()))
    z_min, z_max = float(c[:, 2].min()), float(c[:, 2].max())
    z_mid = z_min + 0.58 * (z_max - z_min)
    # Narrow diagonal band ~2.2 mm wide across the side wall
    dy = c[:, 1] - (y_mid + 0.35 * (c[:, 2] - z_mid))
    in_crack = (np.abs(dy) < 1.15) & (c[:, 2] > z_min + 0.32 * (z_max - z_min)) & (c[:, 2] < z_max - 2.0)
    return housing[~in_crack]


def concat_meshes(*parts: np.ndarray) -> np.ndarray:
    non_empty = [p for p in parts if len(p) > 0]
    if not non_empty:
        return np.zeros(0, dtype=STL_DTYPE)
    return np.concatenate(non_empty, axis=0)


def generate_for_model(model_key: str, out_dir: Path, cad_dir: Path = CAD_DIR) -> list[dict[str, Any]]:
    spec = MODELS[model_key]
    src = cad_dir / spec["dir"]
    housing = read_binary_stl(src / spec["housing"])
    busbar = read_binary_stl(src / spec["busbar"])
    clamps = read_binary_stl(src / spec["clamp"])
    screws = read_binary_stl(src / spec["screw"])

    clamp_l, clamp_r = split_pair_by_y(clamps)
    screw_l, screw_r = split_pair_by_y(screws)

    variants: list[tuple[str, bool, str, np.ndarray]] = [
        ("intact", True, "", concat_meshes(housing, busbar, clamps, screws)),
        ("missing_screw_left", False, "missing clamp screw (left)", concat_meshes(housing, busbar, clamps, screw_r)),
        ("missing_screw_right", False, "missing clamp screw (right)", concat_meshes(housing, busbar, clamps, screw_l)),
        ("missing_screws_both", False, "missing both clamp screws", concat_meshes(housing, busbar, clamps)),
        ("missing_clamp_left", False, "missing clamp and screw (left)", concat_meshes(housing, busbar, clamp_r, screw_r)),
        ("snapped_rail_foot_left", False, "snapped DIN-rail foot (left)",
         concat_meshes(snap_rail_foot(housing, "left"), busbar, clamps, screws)),
        ("cracked_housing", False, "cracked side wall",
         concat_meshes(crack_housing_wall(housing), busbar, clamps, screws)),
    ]

    model_out = out_dir / model_key
    records: list[dict[str, Any]] = []
    for name, intact, defect_reason, mesh in variants:
        stl_path = model_out / f"{name}.stl"
        write_binary_stl(stl_path, mesh, header_text=f"{model_key} {name} units=mm")
        verts = mesh["verts"].reshape(-1, 3)
        watertight = name not in ("snapped_rail_foot_left", "cracked_housing")
        records.append({
            "model": model_key,
            "variant": name,
            "intact": intact,
            "defect_reason": defect_reason,
            "watertight": watertight,
            "isaac_collider_hint": "convexDecomposition" if not watertight else "convexHull",
            "file": str(stl_path.relative_to(out_dir)),
            "triangles": int(len(mesh)),
            "bounds_mm": {
                "min": [round(float(v), 2) for v in verts.min(axis=0)],
                "max": [round(float(v), 2) for v in verts.max(axis=0)],
            },
        })
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "data" / "cad_defects"), help="output folder for defect STLs + manifest")
    ap.add_argument("--models", nargs="+", choices=sorted(MODELS), default=sorted(MODELS))
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    for key in args.models:
        recs = generate_for_model(key, out_dir)
        all_records.extend(recs)
        print(f"{key}: wrote {len(recs)} STL variants to {out_dir / key}")

    manifest = {
        "units": "mm",
        "coordinate_frame": "X=width, Y=length, Z=up, DIN-rail feet at Z=0",
        "housing_colors": HOUSING_COLORS,
        "variants": all_records,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest: {out_dir / 'manifest.json'} ({len(all_records)} variants total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
