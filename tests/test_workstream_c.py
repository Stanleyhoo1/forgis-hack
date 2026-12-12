"""Unit tests for Workstream C (CAD synthetic defect STL generator, anomaly scorer, inspector eval harness).

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_inspector  # noqa: E402
import generate_defect_cad as cad  # noqa: E402
from forgis.anomaly import BlockAnomalyScorer, load_capture_dataset, parse_capture_label  # noqa: E402


def _make_block_img(color_bgr: tuple[int, int, int], defect: str = "", rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    img = np.full((240, 240, 3), (140, 145, 150), dtype=np.uint8)
    # Draw intact terminal block centered in frame
    cv2.rectangle(img, (55, 65), (185, 175), color_bgr, -1)
    cv2.rectangle(img, (55, 65), (185, 175), (210, 215, 220), 2)
    # Two clamp screws
    cv2.circle(img, (90, 120), 14, (195, 200, 205), -1)
    if defect != "missing_screw":
        cv2.circle(img, (150, 120), 14, (195, 200, 205), -1)
    if defect == "crack":
        cv2.line(img, (65, 70), (175, 170), (15, 15, 15), 7)
        cv2.line(img, (75, 70), (175, 160), (245, 245, 245), 3)
    if defect == "snapped_foot":
        cv2.rectangle(img, (55, 145), (110, 178), (140, 145, 150), -1)
    # Mild brightness/noise variation
    noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class TestCadDefectGenerator(unittest.TestCase):
    def test_generates_all_variants_from_real_stls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "cad_out"
            rc = cad.main(["--out", str(out)])
            self.assertEqual(rc, 0)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["variants"]), 14)  # 7 variants x 2 models

            by_model_var = {(v["model"], v["variant"]): v for v in manifest["variants"]}
            for model in ("rs_878_7496", "wtn_4"):
                intact = by_model_var[(model, "intact")]
                self.assertTrue(intact["intact"])
                # Every defective variant must remove triangles vs intact and still be a valid binary STL
                for var in (
                    "missing_screw_left",
                    "missing_screw_right",
                    "missing_screws_both",
                    "missing_clamp_left",
                    "snapped_rail_foot_left",
                    "cracked_housing",
                ):
                    rec = by_model_var[(model, var)]
                    self.assertFalse(rec["intact"])
                    self.assertLess(rec["triangles"], intact["triangles"])
                    self.assertGreater(rec["triangles"], 1000)
                    tris = cad.read_binary_stl(out / rec["file"])
                    self.assertEqual(len(tris), rec["triangles"])


class TestAnomalyAndEvalHarness(unittest.TestCase):
    def test_parse_capture_label(self) -> None:
        self.assertEqual(parse_capture_label("blue_good_03_open"), ("blue", True, "03", "open", ""))
        self.assertEqual(parse_capture_label("black_defect_02_closed_crack"), ("black", False, "02", "closed", "crack"))
        self.assertIsNone(parse_capture_label("random_table_shot"))

    def test_anomaly_separates_good_from_unseen_defects_and_roundtrips(self) -> None:
        rng = np.random.default_rng(42)
        blue = (205, 95, 25)
        goods = [_make_block_img(blue, "", rng) for _ in range(6)]
        cracked = _make_block_img(blue, "crack", rng)
        missing_screw = _make_block_img(blue, "missing_screw", rng)
        snapped = _make_block_img(blue, "snapped_foot", rng)

        scorer = BlockAnomalyScorer()
        scorer.fit_images("blue", goods[:5])
        s_good, _ = scorer.score_image("blue", goods[5])
        s_crack, _ = scorer.score_image("blue", cracked)
        s_screw, _ = scorer.score_image("blue", missing_screw)
        s_foot, _ = scorer.score_image("blue", snapped)

        self.assertLess(s_good, s_crack)
        self.assertLess(s_good, s_screw)
        self.assertLess(s_good, s_foot)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "anomaly.json"
            scorer.save(p)
            loaded = BlockAnomalyScorer.load(p)
            s_crack_loaded, _ = loaded.score_image("blue", cracked)
            self.assertAlmostEqual(s_crack, s_crack_loaded, places=3)

    def test_eval_inspector_harness_on_capture_blocks_format(self) -> None:
        rng = np.random.default_rng(7)
        colors = {"blue": (205, 95, 25), "black": (30, 32, 34), "beige": (150, 195, 220)}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            records = []
            idx = 0
            for cname, bgr in colors.items():
                for i in range(4):
                    img = _make_block_img(bgr, "", rng)
                    fname = f"{idx:03d}_{cname}_good_0{i}_open.jpg"
                    cv2.imwrite(str(root / fname), img)
                    records.append({"file": fname, "label": f"{cname}_good_0{i}_open"})
                    idx += 1
                img_def = _make_block_img(bgr, "crack", rng)
                fname = f"{idx:03d}_{cname}_defect_99_open_crack.jpg"
                cv2.imwrite(str(root / fname), img_def)
                records.append({"file": fname, "label": f"{cname}_defect_99_open_crack"})
                idx += 1
            (root / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            samples = load_capture_dataset(root)
            self.assertEqual(len(samples), 15)
            res = eval_inspector.evaluate_anomaly_loo(samples)
            self.assertEqual(res["hsv_color_accuracy"], 1.0)
            self.assertEqual(res["defects_leaked_to_kit"], 0)
            self.assertEqual(res["defect_recall"], 1.0)
            self.assertGreaterEqual(res["good_keep_rate"], 0.9)


if __name__ == "__main__":
    unittest.main()
