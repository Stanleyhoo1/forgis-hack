"""Episode-level helpers with no Isaac Sim imports: the per-episode hand-off between gen_episodes.py (renders, in
Isaac's Python) and write_dataset.py (the LeRobot writer, in sim/.venv or any env with pandas, pyarrow and ffmpeg),
the camera effects applied to rendered frames, target choice and block re-measurement after a physics settle.

Hand-off layout (one folder per episode, written to a temp name and renamed when complete, so a crash never leaves a
half episode that looks finished; episode.json is written last):

    OUT/episodes/episode_000123/
        cam2/000000.jpg ...      RGB frames as the camera sees them (cam1 upside down, as the real raw frames), JPEG q95
        cam1/000000.jpg ...      (only with --cam1 render)
        scene.json               SceneSpec.to_json() of the scene that was rendered
        episode.json             index, seed, prompt, target_id, fps, t, joints (T, 6) rad, gripper (T,) 0 open..1
                                 closed, cams, sizes, backend, render settings, the trajectory's meta
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sim.twin import scene as S

EPISODES = "episodes"
HANDOFF_JPEG_QUALITY = 95  # the writer re-encodes at the cell's 90 after resizing; 95 keeps the double loss small


# ----------------------------------------------------------------------------------------------- hand-off


def jsonable(obj: Any) -> Any:
    """numpy arrays / scalars (also nested) -> plain JSON types."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def episode_dir(root: str | Path, index: int) -> Path:
    return Path(root) / EPISODES / f"episode_{index:06d}"


def is_done(root: str | Path, index: int) -> bool:
    """Whether episode index is complete in the hand-off folder."""
    return (episode_dir(root, index) / "episode.json").is_file()


def done_indices(root: str | Path) -> list[int]:
    """Indices of the complete episodes, sorted."""
    base = Path(root) / EPISODES
    if not base.is_dir():
        return []
    out = []
    for d in base.iterdir():
        if d.is_dir() and d.name.startswith("episode_") and d.name[8:].isdigit() and (d / "episode.json").is_file():
            out.append(int(d.name[8:]))
    return sorted(out)


def clean_stale(root: str | Path, indices: list[int] | set[int]) -> int:
    """Remove leftover temp folders of these episode indices (a crashed earlier run); returns how many."""
    base = Path(root) / EPISODES
    if not base.is_dir():
        return 0
    want = {f"episode_{i:06d}" for i in indices}
    n = 0
    for d in base.iterdir():
        if ".tmp-" in d.name and d.name.split(".tmp-")[0] in want:
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    return n


def encode_jpeg(rgb: np.ndarray, quality: int = HANDOFF_JPEG_QUALITY) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("undecodable JPEG")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_episode(root: str | Path, index: int, frames: dict[str, list[np.ndarray]], meta: dict,
                 scene: S.SceneSpec, quality: int = HANDOFF_JPEG_QUALITY) -> Path:
    """Write one episode atomically (temp folder, then rename); returns its folder."""
    final = episode_dir(root, index)
    final.parent.mkdir(parents=True, exist_ok=True)
    if (final / "episode.json").is_file():
        raise FileExistsError(final)
    tmp = final.with_name(f"{final.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    n = None
    for cam, seq in frames.items():
        if n is not None and len(seq) != n:
            raise ValueError(f"{cam}: {len(seq)} frames, expected {n}")
        n = len(seq)
        (tmp / cam).mkdir()
        for k, rgb in enumerate(seq):
            (tmp / cam / f"{k:06d}.jpg").write_bytes(encode_jpeg(rgb, quality))
    (tmp / "scene.json").write_text(scene.to_json())
    m = dict(meta)
    m.update({"index": int(index), "cams": sorted(frames), "frames": int(n or 0), "handoff_jpeg_quality": quality,
              "written": time.strftime("%Y-%m-%dT%H:%M:%S")})
    (tmp / "episode.json").write_text(json.dumps(jsonable(m), indent=1, default=str))
    if final.exists():  # an incomplete final folder can only come from a hand-made copy: replace it
        shutil.rmtree(final)
    os.rename(tmp, final)
    return final


def load_episode(path: str | Path) -> tuple[dict[str, list[np.ndarray]], dict]:
    """(frames per camera as RGB uint8, episode.json) of a hand-off episode folder."""
    path = Path(path)
    meta = json.loads((path / "episode.json").read_text())
    frames = {}
    for cam in meta["cams"]:
        files = sorted((path / cam).glob("*.jpg"))
        if len(files) != meta["frames"]:
            raise ValueError(f"{path}/{cam}: {len(files)} frames, episode.json says {meta['frames']}")
        frames[cam] = [decode_jpeg(f.read_bytes()) for f in files]
    return frames, meta


# ----------------------------------------------------------------------------------------------- camera effects


def camera_effects(rgb: np.ndarray, cam: dict, rng: np.random.Generator, torn_frame_prob: float = 0.25
                   ) -> np.ndarray:
    """SceneSpec.camera jitter on a rendered RGB frame: exposure (clipping like the over-exposed real cam2), white
    balance, additive sensor noise (gain_noise_std of full scale) and, in episodes flagged torn_rows, GigE-like torn
    lines in about a quarter of the frames (torn_bands). The local renderer puts exposure and white balance into its
    lights instead; noise and torn lines follow sim/render_local.py's postprocess()."""
    img = rgb.astype(np.float32)
    gain = float(cam.get("exposure_scale", 1.0)) * np.asarray(cam.get("white_balance", (1.0, 1.0, 1.0)), np.float32)
    img *= gain[None, None, :]
    std = float(cam.get("gain_noise_std", 0.0))
    if std > 0:
        img += rng.normal(0.0, std * 255.0, img.shape).astype(np.float32)
    out = np.clip(img + 0.5, 0, 255).astype(np.uint8)
    if cam.get("torn_rows") and rng.random() < torn_frame_prob:
        out = torn_bands(out, rng)
    return out


def torn_bands(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Thin horizontal lines across a band of the image, as cam2's GigE packet loss leaves them: each line a few rows
    of bright or shifted pixels from some column to the right edge. Same as sim/render_local.py's torn_bands(), which
    can't be imported here (that module needs pyrender, which Isaac's venv doesn't have)."""
    out = img.copy()
    h, w = out.shape[:2]
    s = max(1, round(h / 768))
    top = int(rng.integers(0, int(h * 0.7)))
    for i in range(int(rng.integers(3, 9))):
        r = top + int(i * h * rng.uniform(0.012, 0.025))
        if r >= h:
            break
        t = int(rng.integers(1, 3)) * s
        x0 = int(rng.integers(0, w // 3))
        if rng.random() < 0.6:
            out[r:r + t, x0:] = rng.integers(200, 256, (1, 1, 3), dtype=np.uint8)
        else:
            out[r:r + t, x0:] = np.roll(img[r:r + t, x0:], int(rng.integers(-w // 4, w // 4)), axis=1)
    return out


# ----------------------------------------------------------------------------------------------- targets, blocks


def pick_target(scene: S.SceneSpec, rng: np.random.Generator, max_covered: float = 0.05) -> S.BlockSpec:
    """A block with (almost) nothing on top, at random; the least covered one if none is free."""
    if not scene.blocks:
        raise ValueError("the scene has no blocks")
    free = scene.free_blocks(max_covered)
    if free:
        return free[int(rng.integers(len(free)))]
    return min(scene.blocks, key=lambda b: b.covered)


def recompute_blocks(cfg: dict, scene: S.SceneSpec, cell: float = 0.002, spacing: float = 0.001) -> None:
    """Recompute each block's centre, top_z, covered and support from its (new) pose, in place."""
    table_z = float(scene.table["top_z"])
    src = scene.bin("source")
    floor = table_z + float(src.get("wall_m", 0.002))
    pts = {}
    for b in scene.blocks:
        P = S.block_points(cfg, b.model, b.missing_parts, spacing)
        T = b.matrix()
        pts[b.id] = P @ T[:3, :3].T + T[:3, 3]
    if not pts:
        return
    allp = np.vstack(list(pts.values()))
    lo = allp[:, :2].min(0)
    shape = tuple((np.floor((allp[:, :2].max(0) - lo) / cell) + 1).astype(int))
    top = np.full(shape, -np.inf)
    owner = np.full(shape, -1)
    cells = {}
    for bid, P in pts.items():
        ij = np.floor((P[:, :2] - lo) / cell).astype(int)
        flat = np.ravel_multi_index(ij.T, shape)
        hmax = np.full(int(np.prod(shape)), -np.inf)
        np.maximum.at(hmax, flat, P[:, 2])
        c = np.flatnonzero(np.isfinite(hmax))
        cells[bid] = c
        tv, ov = top.ravel(), owner.ravel()
        better = hmax[c] > tv[c]
        tv[c[better]] = hmax[c[better]]
        ov[c[better]] = bid
    for b in scene.blocks:
        P = pts[b.id]
        b.centre = ((P.min(0) + P.max(0)) / 2).round(6).tolist()
        b.top_z = round(float(P[:, 2].max()), 6)
        b.covered = round(float(np.mean(owner.ravel()[cells[b.id]] != b.id)), 4)
        b.support = "blocks" if P[:, 2].min() > floor + 1e-3 else "floor"
