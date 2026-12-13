"""Unit tests for scripts/detector/det_synth.py (visible-outline occlusion clipping & no-mirroring)."""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DETECTOR_DIR = REPO_ROOT / "scripts" / "detector"
if str(DETECTOR_DIR) not in sys.path:
    sys.path.insert(0, str(DETECTOR_DIR))

import det_synth  # noqa: E402


def _make_blue_rect_cutout(w: int = 96, h: int = 64, pad: int = 6) -> np.ndarray:
    rgba = np.zeros((h + 2 * pad, w + 2 * pad, 4), dtype=np.uint8)
    rgba[pad:pad + h, pad:pad + w, :3] = (220, 60, 30)  # BGR blue
    rgba[pad:pad + h, pad:pad + w, 3] = 255
    return rgba


def _make_orange_square_cutout(size: int = 68, pad: int = 6) -> np.ndarray:
    rgba = np.zeros((size + 2 * pad, size + 2 * pad, 4), dtype=np.uint8)
    rgba[pad:pad + size, pad:pad + size, :3] = (30, 130, 235)  # BGR orange
    rgba[pad:pad + size, pad:pad + size, 3] = 255
    return rgba


def _make_asymmetric_l_cutout(
    long_len: int = 104,
    foot_len: int = 60,
    thick: int = 24,
    pad: int = 6,
) -> np.ndarray:
    """Chiral L-shape (vertical long spine + right-pointing shorter bottom foot).

    Distinct arm lengths (104 vs 60) make the long-arm tip uniquely farthest from the centroid,
    so the 2D signed cross product from centroid -> long tip and centroid -> concavity flips sign
    under any reflection while remaining invariant under all 2D rotations and positive scalings.
    """
    rgba = np.zeros((long_len + 2 * pad, foot_len + 2 * pad, 4), dtype=np.uint8)
    mask = np.zeros((long_len + 2 * pad, foot_len + 2 * pad), dtype=np.uint8)
    # Vertical spine on the left
    mask[pad:pad + long_len, pad:pad + thick] = 255
    # Horizontal foot at the bottom extending to the right
    mask[pad + long_len - thick:pad + long_len, pad:pad + foot_len] = 255
    rgba[mask > 0, :3] = (170, 200, 225)  # BGR beige
    # Distinct colour caps at the two tips so rendered RGB pixels are also chiral
    rgba[pad:pad + 18, pad:pad + thick, :3] = (40, 220, 40)  # green cap on long tip
    rgba[pad + long_len - thick:pad + long_len, pad + foot_len - 18:pad + foot_len, :3] = (40, 40, 230)  # red cap on foot
    rgba[..., 3] = mask
    return rgba


def _l_shape_chirality(mask: np.ndarray) -> float:
    """Rotation-, translation-, and positive-scale-invariant handedness for an L-shape mask.

    Returns sin(angle) in [-1, 1] between (centroid -> farthest point) and
    (centroid -> concavity centroid). Strictly positive for the canonical L-shape
    and strictly negative for any horizontal/vertical mirror reflection of it.
    """
    m = (mask > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        raise ValueError("mask too small to measure chirality")
    cx, cy = float(xs.mean()), float(ys.mean())

    cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    hull_mask = np.zeros_like(m)
    cv2.drawContours(hull_mask, [hull], -1, 1, cv2.FILLED)
    defect = (hull_mask > 0) & (m == 0)
    dys, dxs = np.nonzero(defect)
    if len(dxs) < 10:
        raise ValueError("concavity too small to measure chirality")
    dx_c, dy_c = float(dxs.mean()), float(dys.mean())

    pts = cnt.reshape(-1, 2).astype(np.float64)
    dists = (pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2
    tip_x, tip_y = pts[int(np.argmax(dists))]

    ux, uy = tip_x - cx, tip_y - cy
    vx, vy = dx_c - cx, dy_c - cy
    denom = float(np.hypot(ux, uy) * np.hypot(vx, vy))
    if denom < 1e-9:
        return 0.0
    return float((ux * vy - uy * vx) / denom)


def _write_synthetic_bank(
    data_dir: str,
    floor_box: tuple[int, int, int, int] = (200, 140, 824, 628),
) -> dict[int, int]:
    """Create a minimal synthetic det_bank layout with 3 distinct cut-outs; returns {cls: full_area_px}."""
    bank_dir = os.path.join(data_dir, "bank")
    bg_dir = os.path.join(data_dir, "bg")
    os.makedirs(bank_dir, exist_ok=True)
    os.makedirs(bg_dir, exist_ok=True)

    cutouts = [
        (0, "blue_open", _make_blue_rect_cutout()),
        (1, "black_closed", _make_orange_square_cutout()),
        (2, "beige_open", _make_asymmetric_l_cutout()),
    ]
    full_areas: dict[int, int] = {}
    with open(os.path.join(bank_dir, "instances.jsonl"), "w") as f:
        for idx, (cls, name, rgba) in enumerate(cutouts):
            fname = f"inst_{idx:05d}.png"
            cv2.imwrite(os.path.join(bank_dir, fname), rgba)
            full_areas[cls] = int((rgba[..., 3] > 127).sum())
            f.write(json.dumps({
                "file": fname,
                "cls": cls,
                "name": name,
                "u": 512.0,
                "v": 384.0,
                "px_per_mm": 1.0,
                "src": "synthetic.jpg",
            }) + "\n")

    bg = np.full((det_synth.H, det_synth.W, 3), 128, dtype=np.uint8)
    cv2.imwrite(os.path.join(bg_dir, "bg_00.jpg"), bg)

    scale = np.ones((det_synth.H // det_synth.STEP + 1, det_synth.W // det_synth.STEP + 1), dtype=np.float32)
    np.save(os.path.join(data_dir, "scale.npy"), scale)

    x0, y0, x1, y1 = floor_box
    floor = np.zeros((det_synth.H, det_synth.W), dtype=np.uint8)
    floor[y0:y1, x0:x1] = 255
    cv2.imwrite(os.path.join(data_dir, "floor.png"), floor)
    return full_areas


def _parse_yolo_labels(lines: list[str], w: int = det_synth.W, h: int = det_synth.H) -> list[tuple[int, np.ndarray]]:
    parsed = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        toks = line.split()
        cls = int(toks[0])
        coords = [float(v) for v in toks[1:]]
        if len(coords) < 6 or len(coords) % 2 != 0:
            raise AssertionError(f"invalid YOLO-seg polygon line: {line!r}")
        for v in coords:
            if not (0.0 <= v <= 1.0):
                raise AssertionError(f"normalized coord out of [0, 1]: {v}")
        pts = np.array(
            [[round(coords[i] * w), round(coords[i + 1] * h)] for i in range(0, len(coords), 2)],
            dtype=np.int32,
        )
        parsed.append((cls, pts))
    return parsed


def _rasterize_poly(pts: np.ndarray, w: int = det_synth.W, h: int = det_synth.H) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 1)
    return mask


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa, bb = a > 0, b > 0
    inter = int((aa & bb).sum())
    union = int((aa | bb).sum())
    return inter / max(1, union)


class _ScriptedPlacementRng(random.Random):
    """Deterministic RNG that drives exact block (cls, u, v, angle) placements in det_synth.synth_one."""

    def __init__(self, placements: list[dict], floor: np.ndarray, seed: int = 0):
        super().__init__(seed)
        fy, fx = np.nonzero(floor)
        self._n_floor = len(fx)
        self._coord_to_idx: dict[tuple[int, int], int] = {}
        for p in placements:
            hits = np.nonzero((fx == p["u"]) & (fy == p["v"]))[0]
            if len(hits) == 0:
                raise ValueError(f"placement ({p['u']}, {p['v']}) is not inside floor mask")
            self._coord_to_idx[(p["u"], p["v"])] = int(hits[0])
        self._placements = placements
        self._k_chosen = False
        self._cur = -1
        self._in_placement = False

    def choice(self, seq):
        if not self._k_chosen:
            self._k_chosen = True
            return len(self._placements)
        if self._cur + 1 < len(self._placements) and isinstance(seq, list) and seq and isinstance(seq[0], int):
            self._cur += 1
            self._in_placement = True
            return self._placements[self._cur]["cls"]
        return super().choice(seq)

    def random(self):
        if self._in_placement:
            return 0.99  # bypass touching / stacked / wall branches for deterministic coords
        return super().random()

    def randrange(self, *args):
        if self._in_placement and len(args) == 1 and args[0] == self._n_floor:
            p = self._placements[self._cur]
            return self._coord_to_idx[(p["u"], p["v"])]
        return super().randrange(*args)

    def uniform(self, a, b):
        if self._in_placement and (a, b) == (0.97, 1.03):
            return 1.0
        if self._in_placement and (a, b) == (0, 360):
            ang = float(self._placements[self._cur]["ang"])
            self._in_placement = False
            return ang
        return super().uniform(a, b)


class TestDetSynth(unittest.TestCase):
    def test_chirality_detector_flips_sign_on_mirror(self):
        rgba = _make_asymmetric_l_cutout()
        mask = rgba[..., 3] > 127
        chi_orig = _l_shape_chirality(mask)
        chi_fliplr = _l_shape_chirality(cv2.flip(mask.astype(np.uint8), 1))
        chi_flipud = _l_shape_chirality(cv2.flip(mask.astype(np.uint8), 0))
        self.assertGreater(chi_orig, 0.5, f"expected positive chirality on canonical L-shape, got {chi_orig}")
        self.assertLess(chi_fliplr, -0.5, f"expected negative chirality on horizontally mirrored L-shape, got {chi_fliplr}")
        self.assertLess(chi_flipud, -0.5, f"expected negative chirality on vertically mirrored L-shape, got {chi_flipud}")

    def test_place_preserves_handedness_across_angles_and_scales(self):
        rgba = _make_asymmetric_l_cutout()
        for scale in (0.75, 1.0, 1.35):
            for ang in range(0, 360, 30):
                warped = det_synth.place(rgba, ang, scale)
                chi = _l_shape_chirality(warped[..., 3] > 127)
                self.assertGreater(
                    chi,
                    0.5,
                    f"det_synth.place mirrored or corrupted handedness at ang={ang}, scale={scale}: chi={chi:.3f}",
                )

    def test_visible_outline_clipping_exact_overlapping_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            full_areas = _write_synthetic_bank(data_dir)
            bank, bgs, scale, floor = det_synth.load(data_dir)
            by_cls = {}
            for b in bank:
                by_cls.setdefault(b["cls"], []).append(b)

            # Block 0 (96x64 blue rect) at (512, 384) partially occluded on its right half by
            # Block 1 (68x68 orange square) at (546, 384), plus an isolated chiral L-shape (cls=2).
            placements = [
                {"cls": 0, "u": 512, "v": 384, "ang": 0.0},
                {"cls": 1, "u": 546, "v": 384, "ang": 0.0},
                {"cls": 2, "u": 320, "v": 384, "ang": 45.0},
            ]
            rng = _ScriptedPlacementRng(placements, floor, seed=123)
            img, labels = det_synth.synth_one(rng, bank, bgs, scale, floor, by_cls)

            self.assertEqual(img.shape, (det_synth.H, det_synth.W, 3))
            parsed = _parse_yolo_labels(labels)
            self.assertEqual([cls for cls, _ in parsed], [0, 1, 2])

            by_label_cls = {cls: _rasterize_poly(pts) for cls, pts in parsed}

            # Ground-truth visible masks computed directly from place() at the exact placements
            expected_full = {}
            for p in placements:
                pr = det_synth.place(by_cls[p["cls"]][0]["rgba"], p["ang"], 1.0)
                ph, pw = pr.shape[:2]
                x0, y0 = p["u"] - pw // 2, p["v"] - ph // 2
                m = np.zeros((det_synth.H, det_synth.W), dtype=np.uint8)
                m[y0:y0 + ph, x0:x0 + pw] = (pr[..., 3] > 127).astype(np.uint8)
                expected_full[p["cls"]] = m

            expected_vis_0 = (expected_full[0] > 0) & ~(expected_full[1] > 0)
            expected_vis_1 = expected_full[1] > 0

            iou_occluded = _mask_iou(by_label_cls[0], expected_vis_0)
            iou_occluder = _mask_iou(by_label_cls[1], expected_vis_1)
            self.assertGreater(iou_occluded, 0.92, f"occluded block label did not match visible mask (IoU={iou_occluded:.3f})")
            self.assertGreater(iou_occluder, 0.92, f"occluding block label did not match its mask (IoU={iou_occluder:.3f})")

            # Occluded area must genuinely be subtracted from block 0's label
            self.assertLess(int(by_label_cls[0].sum()), int(0.70 * full_areas[0]))
            k3 = np.ones((3, 3), dtype=np.uint8)
            inner_1 = cv2.erode(by_label_cls[1], k3) > 0
            self.assertEqual(
                int(((by_label_cls[0] > 0) & inner_1).sum()),
                0,
                "occluded polygon leaked into the interior of the occluding block",
            )

            # Chiral L-shape label must preserve exact unmirrored handedness
            chi_label = _l_shape_chirality(by_label_cls[2])
            self.assertGreater(chi_label, 0.5, f"synthesized L-shape label had mirrored chirality: {chi_label:.3f}")

            # Verify rendered BGR image pixels also preserve unmirrored handedness (green tip -> red foot)
            l_mask = by_label_cls[2] > 0
            ys_l, xs_l = np.nonzero(l_mask)
            cx_l, cy_l = float(xs_l.mean()), float(ys_l.mean())
            b_ch, g_ch, r_ch = (img[..., c].astype(np.int32) for c in range(3))
            green_px = l_mask & ((g_ch - np.maximum(b_ch, r_ch)) > 40)
            red_px = l_mask & ((r_ch - np.maximum(b_ch, g_ch)) > 40)
            self.assertGreater(int(green_px.sum()), 50, "expected green tip marker in rendered L-shape")
            self.assertGreater(int(red_px.sum()), 50, "expected red foot marker in rendered L-shape")
            gy, gx = np.nonzero(green_px)
            ry, rx = np.nonzero(red_px)
            ug_x, ug_y = float(gx.mean()) - cx_l, float(gy.mean()) - cy_l
            ur_x, ur_y = float(rx.mean()) - cx_l, float(ry.mean()) - cy_l
            rgb_chi = (ug_x * ur_y - ug_y * ur_x) / max(1e-9, float(np.hypot(ug_x, ug_y) * np.hypot(ur_x, ur_y)))
            self.assertGreater(rgb_chi, 0.5, f"rendered BGR image L-shape markers appear mirrored (chi={rgb_chi:.3f})")

    def test_heavily_occluded_block_is_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            _write_synthetic_bank(data_dir)
            bank, bgs, scale, floor = det_synth.load(data_dir)
            by_cls = {}
            for b in bank:
                by_cls.setdefault(b["cls"], []).append(b)

            # Put cls=1 (68x68) directly under cls=0 (96x64) at the same centre: >90% occluded (<25% visible)
            placements = [
                {"cls": 1, "u": 512, "v": 384, "ang": 0.0},
                {"cls": 0, "u": 512, "v": 384, "ang": 0.0},
            ]
            rng = _ScriptedPlacementRng(placements, floor, seed=7)
            _, labels = det_synth.synth_one(rng, bank, bgs, scale, floor, by_cls)
            parsed = _parse_yolo_labels(labels)
            self.assertEqual([cls for cls, _ in parsed], [0], "heavily occluded (<25% visible) block should be omitted")

    def test_run_end_to_end_visible_outlines_and_no_mirroring(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            out_dir = os.path.join(tmp, "out")
            # Compact floor guarantees both overlapping/occluded pairs and isolated L-shapes in a fast run
            full_areas = _write_synthetic_bank(data_dir, floor_box=(300, 190, 724, 578))

            n_images = 12
            n_written = det_synth.run(data_dir, out_dir, n=n_images, seed=7, split="train")
            self.assertEqual(n_written, n_images)

            img_dir = os.path.join(out_dir, "images", "train")
            lbl_dir = os.path.join(out_dir, "labels", "train")
            imgs = sorted(os.listdir(img_dir))
            lbls = sorted(os.listdir(lbl_dir))
            self.assertEqual(len(imgs), n_images)
            self.assertEqual(len(lbls), n_images)

            k3 = np.ones((3, 3), dtype=np.uint8)
            k5 = np.ones((5, 5), dtype=np.uint8)
            occluded_checked = 0
            chiral_checked = 0

            for img_name, lbl_name in zip(imgs, lbls):
                self.assertEqual(Path(img_name).stem, Path(lbl_name).stem)
                img = cv2.imread(os.path.join(img_dir, img_name))
                self.assertIsNotNone(img)
                self.assertEqual(img.shape, (det_synth.H, det_synth.W, 3))

                with open(os.path.join(lbl_dir, lbl_name)) as f:
                    parsed = _parse_yolo_labels(f.readlines())

                masks = []
                for cls, pts in parsed:
                    self.assertIn(cls, (0, 1, 2))
                    masks.append((cls, _rasterize_poly(pts)))

                # 1. Visible outlines only: no two labeled polygons may overlap in their interiors
                for i in range(len(masks)):
                    cls_i, m_i = masks[i]
                    inner_i = cv2.erode(m_i, k3) > 0
                    area_i = int(m_i.sum())
                    touches_other = False
                    dil_i = cv2.dilate(m_i, k5) > 0
                    for j in range(len(masks)):
                        if i == j:
                            continue
                        _, m_j = masks[j]
                        if (dil_i & (m_j > 0)).any():
                            touches_other = True
                        if j > i:
                            inner_j = cv2.erode(m_j, k3) > 0
                            self.assertEqual(
                                int((inner_i & inner_j).sum()),
                                0,
                                f"{lbl_name}: polygons {i} and {j} overlap in their eroded interiors",
                            )
                            raw_overlap = int(((m_i > 0) & (m_j > 0)).sum())
                            min_area = max(1, min(area_i, int(m_j.sum())))
                            self.assertLess(
                                raw_overlap / min_area,
                                0.05,
                                f"{lbl_name}: polygons {i} and {j} overlap by {raw_overlap / min_area:.2%}",
                            )

                    # Track genuinely occluded blocks (adjacent to an occluder and significantly clipped)
                    if touches_other and area_i < 0.85 * full_areas[cls_i]:
                        occluded_checked += 1

                    # 2. No mirroring: every isolated, unoccluded chiral L-shape must preserve handedness
                    if cls_i == 2 and not touches_other and 0.90 * full_areas[2] <= area_i <= 1.12 * full_areas[2]:
                        chi = _l_shape_chirality(m_i)
                        self.assertGreater(
                            chi,
                            0.5,
                            f"{lbl_name}: unoccluded L-shape label had mirrored handedness (chi={chi:.3f})",
                        )
                        chiral_checked += 1

            self.assertGreaterEqual(occluded_checked, 3, "expected at least 3 clipped occluded blocks across the run")
            self.assertGreaterEqual(chiral_checked, 2, "expected at least 2 isolated chiral L-shapes across the run")


if __name__ == "__main__":
    unittest.main()
