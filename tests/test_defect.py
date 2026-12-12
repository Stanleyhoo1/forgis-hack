"""forgis.defect (WS C inspector) on synthetic hover crops (tests/synth_blocks.py): segmentation, colour, face,
fail-closed without a model, fitting on good blocks only, catching the three defect kinds, the model file reload,
the dataset readers and the CompositeInspector hook."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from forgis import defect  # noqa: E402
from forgis.inspector import CompositeInspector  # noqa: E402
from synth_blocks import render  # noqa: E402


def _kitable(v: dict) -> bool:
    """What the gate would kit: intact and at least its min_confidence 0.85."""
    return bool(v["intact"]) and v["confidence"] >= 0.85


class SegmentationTest(unittest.TestCase):
    def test_finds_the_centre_block_its_colour_and_face(self) -> None:
        for color in ("blue", "black", "beige"):
            for face in ("open", "closed"):
                img = render(color, face, seed=7)
                block = defect.find_block(img)
                self.assertIsNotNone(block, (color, face))
                self.assertEqual(block.color, color)
                self.assertGreater(block.color_conf, 0.8)
                got, _ = defect.InspectorModel().face(color, defect.face_features(img, block))
                self.assertEqual(got, face, (color, face))

    def test_no_block_on_an_empty_floor(self) -> None:
        empty = np.full((499, 666, 3), 120, np.uint8)
        self.assertIsNone(defect.find_block(empty))
        v = defect.inspect(empty, defect.InspectorModel())
        self.assertFalse(v["intact"])
        self.assertEqual(v["confidence"], 0.0)

    def test_fails_closed_without_a_model(self) -> None:
        v = defect.inspect(render("blue", "open", seed=1), defect.InspectorModel())
        self.assertFalse(v["intact"])
        self.assertEqual(v["confidence"], 0.0)
        self.assertEqual((v["color"], v["face"]), ("blue", "open"))
        self.assertIn("fail-closed", v["defect_reason"])

    def test_closed_side_up_without_a_model_is_a_flip_not_a_reject(self) -> None:
        v = defect.inspect(render("blue", "closed", seed=1), defect.InspectorModel())
        self.assertEqual(v["face"], "closed")  # the gate never kits a closed face: it flips it
        self.assertTrue(v["intact"])
        self.assertIn("flip to see the open side", v["explanation"])


class FitTest(unittest.TestCase):
    """Fit on good blue blocks only (both faces, no face labels: 2-means), then score unseen goods and defects."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        recs = []
        for face in ("open", "closed"):
            for i in range(8):
                name = f"blue_{face}_{i}.jpg"
                cv2.imwrite(str(d / name), render("blue", face, seed=100 + 10 * i + (face == "open")))
                recs.append({"file": name, "label": "good", "target_color": "blue"})
        cv2.imwrite(str(d / "wrong_colour.jpg"), render("black", "open", seed=5))  # logged as blue: skipped
        recs.append({"file": "wrong_colour.jpg", "label": "good", "target_color": "blue"})
        (d / "index.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        cls.data, cls.report = defect.fit(defect.iter_samples([d]))
        cls.model = defect.InspectorModel(cls.data)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_models_per_face_and_the_wrong_colour_skipped(self) -> None:
        self.assertEqual(sorted(self.data["keys"]), ["blue_closed", "blue_open"])
        self.assertEqual(self.data["counts"]["blue_open"], 8)
        self.assertTrue(any("skip (saw black, expected blue)" in r for r in self.report))
        for key in ("blue_open", "blue_closed"):
            tau = self.data["keys"][key]["tau"]
            self.assertGreaterEqual(tau["outline"], defect.TAU_FLOOR["outline"])
            self.assertGreaterEqual(tau["appearance"], defect.TAU_FLOOR["appearance"])

    def test_unseen_good_blocks_mostly_pass(self) -> None:
        ok = sum(_kitable(defect.inspect(render("blue", face, seed=5000 + i), self.model))
                 for face in ("open", "closed") for i in range(6))
        self.assertGreaterEqual(ok, 9, "too many false rejects of unseen good blue blocks")

    def test_defects_are_not_kitted(self) -> None:
        for face, kind in (("open", "foot"), ("closed", "foot"), ("closed", "scratch"), ("open", "screw")):
            v = defect.inspect(render("blue", face, kind, seed=99), self.model)
            self.assertFalse(_kitable(v), f"{kind} on the {face} face would be kitted: {v}")
            self.assertEqual(v["face"], face)

    def test_snapped_foot_fails_the_outline(self) -> None:
        v = defect.inspect(render("blue", "closed", "foot", seed=42), self.model)
        self.assertFalse(v["outline_ok"])
        self.assertIn("outline", v["defect_reason"])

    def test_staging_pad_background_does_not_matter(self) -> None:
        img = render("blue", "closed", seed=7777)
        pad = img.copy()
        pad[(np.abs(img.astype(int) - 120).max(axis=2) < 25)] = (40, 120, 230)  # orange tape instead of the floor
        a, b = defect.inspect(img, self.model), defect.inspect(pad, self.model)
        self.assertEqual((a["color"], a["face"]), (b["color"], b["face"]))
        self.assertAlmostEqual(a["anomaly_score"], b["anomaly_score"], delta=0.15)


class OneFaceLabelsTest(unittest.TestCase):
    def test_labels_are_trusted_when_only_one_face_was_shot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            recs = []
            for i in range(5):
                cv2.imwrite(str(d / f"o{i}.jpg"), render("beige", "open", seed=300 + i))
                recs.append({"file": f"o{i}.jpg", "label": f"beige_good_1_open"})
            (d / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            data, report = defect.fit(defect.iter_samples([d]))
            self.assertEqual(data["counts"].get("beige_open"), 5)  # not split into open/closed by 2-means
            self.assertNotIn("beige", data["face"])
            self.assertTrue(any("only open" in r for r in report))


class ReviewFixesTest(unittest.TestCase):
    """Yubo's review: robust tau, no fake face split on unlabelled data, four turns for a square block, wall shadows."""

    def test_robust_max_drops_one_outlier(self) -> None:
        self.assertEqual(defect._robust_max([1.0, 1.1, 1.2, 9.0]), 1.2)
        self.assertEqual(defect._robust_max([1.0, 9.0]), 9.0)  # too few to drop one

    def test_unlabelled_single_face_is_not_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            recs = []
            for i in range(6):
                cv2.imwrite(str(d / f"g{i}.jpg"), render("blue", "open", seed=400 + i))
                recs.append({"file": f"g{i}.jpg", "label": "good", "target_color": "blue"})
            (d / "index.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            data, report = defect.fit(defect.iter_samples([d]))
            self.assertEqual(data["counts"].get("blue_open"), 6)
            self.assertEqual(data["counts"].get("blue_closed", 0), 0)

    def test_square_block_gets_four_turns(self) -> None:
        img = np.full((499, 666, 3), 120, np.uint8)
        cv2.rectangle(img, (290, 210), (370, 290), (150, 190, 215), -1)  # an 80 x 80 beige square
        block = defect.find_block(img)
        self.assertIsNotNone(block)
        self.assertEqual(len(defect.align(img, block)), 4)
        self.assertEqual(len(defect.align(render("blue", "open", seed=2), defect.find_block(render("blue", "open", seed=2)))), 2)

    def test_wall_shadow_along_the_edge_is_not_a_block(self) -> None:
        img = np.full((499, 666, 3), 120, np.uint8)
        cv2.rectangle(img, (0, 150), (60, 470), (30, 30, 30), -1)  # dark band touching the crop's edge
        self.assertIsNone(defect.find_block(img))


class ModelFileTest(unittest.TestCase):
    def test_reload_when_the_file_changes_and_env_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.json"
            self.assertEqual(defect.load_model(p).data, {})
            p.write_text(json.dumps({"version": 3, "keys": {}, "face": {}}), encoding="utf-8")
            os.utime(p, (time.time() + 5, time.time() + 5))
            self.assertEqual(defect.load_model(p).data["version"], 3)
            old = os.environ.get("FORGIS_DEFECT_MODEL")
            os.environ["FORGIS_DEFECT_MODEL"] = str(p)
            try:
                self.assertEqual(defect.model_path(), p)
            finally:
                if old is None:
                    os.environ.pop("FORGIS_DEFECT_MODEL")
                else:
                    os.environ["FORGIS_DEFECT_MODEL"] = old

    def test_capture_blocks_labels_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "blocks"
            d.mkdir()
            cv2.imwrite(str(d / "a.jpg"), render("beige", "closed", seed=3))
            (d / "labels.jsonl").write_text(json.dumps({"file": "a.jpg", "label": "beige_defect_02_closed_scratch"})
                                            + "\n", encoding="utf-8")
            (s,) = defect.iter_samples([td])
            self.assertEqual((s.label, s.color, s.face), ("defect", "beige", "closed"))


class CompositeInspectorHookTest(unittest.TestCase):
    def test_composite_inspector_uses_the_defect_verdict(self) -> None:
        full = np.full((768, 1024, 3), 120, np.uint8)  # a full frame: CompositeInspector crops the centre 65 %
        crop = render("blue", "open", seed=11)
        h, w = crop.shape[:2]
        full[(768 - h) // 2:(768 - h) // 2 + h, (1024 - w) // 2:(1024 - w) // 2 + w] = crop
        ok, jpg = cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.assertTrue(ok)
        verdict = CompositeInspector(defect_fn=lambda bgr: defect.inspect(bgr, defect.InspectorModel())).inspect(
            jpg.tobytes())
        self.assertEqual((verdict.color, verdict.face), ("blue", "open"))
        self.assertFalse(verdict.intact)  # no model: fail-closed
        self.assertEqual(verdict.source, "forgis.defect")


def _as_jpg(im: np.ndarray) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _render_square_beige(face: str = "open", defect_kind: str | None = None, seed: int = 0,
                         angle: float | None = None) -> np.ndarray:
    """Near-square WTN 4 beige block (40.7 x 40.9 mm) whose minAreaRect snaps to a random 90 deg."""
    rng = np.random.default_rng(seed)
    w, h = 666, 499
    img = np.clip(rng.normal(120, 3, (h, w, 3)), 0, 255).astype(np.uint8)
    ang = float(rng.uniform(0, 360) if angle is None else angle)
    cx, cy = w / 2 + rng.uniform(-12, 12), h / 2 + rng.uniform(-12, 12)
    R = cv2.getRotationMatrix2D((0, 0), ang, 1.0)[:, :2]

    def place(pts: np.ndarray) -> np.ndarray:
        p = pts.copy()
        if face == "closed":
            p[:, 0] = -p[:, 0]
        return (p @ R.T + (cx, cy)).astype(np.int32)

    x0, x1, y0, y1 = -47.0, 47.0, -47.0, 47.0
    if defect_kind == "foot":
        poly = np.array([(x0, y0), (x1, y0), (x1, y1 - 14), (x0 + 30, y1 - 14), (x0 + 30, y1),
                         (x0 + 16, y1), (x0 + 16, y1 - 14), (x0, y1 - 14)], np.float32)
    else:
        poly = np.array([(x0, y0), (x1, y0), (x1, y1 - 14), (x1 - 16, y1 - 14), (x1 - 16, y1),
                         (x1 - 30, y1), (x1 - 30, y1 - 14), (x0 + 30, y1 - 14), (x0 + 30, y1),
                         (x0 + 16, y1), (x0 + 16, y1 - 14), (x0, y1 - 14)], np.float32)
    cv2.fillPoly(img, [place(poly)], (150, 190, 215))
    if face == "open":
        metal = (200, 200, 206)
        for x in (-34, 34):
            cv2.polylines(img, [place(np.array([(x, -38), (x, 24)], np.float32))], False, (0, 0, 0), 2)
        cv2.fillPoly(img, [place(np.array([(-26, -3), (26, -3), (26, 3), (-26, 3)], np.float32))], metal)
        for x in (-24, 24):
            cv2.fillPoly(img, [place(np.array([(x - 7, -28), (x + 7, -28), (x + 7, -14), (x - 7, -14)], np.float32))],
                         metal)
        for x in (-24, 24):
            c = place(np.array([(x, 14)], np.float32))[0]
            if defect_kind == "screw" and x > 0:
                continue
            cv2.circle(img, tuple(int(v) for v in c), 7, metal, -1)
            cv2.line(img, tuple(int(v) for v in c - 5), tuple(int(v) for v in c + 5), (60, 60, 60), 2)
    scale = rng.uniform(0.94, 1.06)
    return np.clip(img.astype(np.float32) * scale + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


class MissingScrewAndFollowupTest(unittest.TestCase):
    def test_local_defect_catches_missing_screws_across_all_three_colours(self) -> None:
        for color in ("black", "blue", "beige"):
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                recs = []
                for i in range(8):
                    name = f"{color}_open_{i}.jpg"
                    cv2.imwrite(str(d / name), render(color, "open", None, seed=200 + 10 * i))
                    recs.append({"file": name, "label": f"{color}_good_{i}_open"})
                (d / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
                data, _ = defect.fit(defect.iter_samples([d]))
                self.assertIn("local", data["keys"][f"{color}_open"]["tau"])
                model = defect.InspectorModel(data)
                good_ok = sum(
                    _kitable(defect.inspect(_as_jpg(render(color, "open", None, seed=5200 + i)), model))
                    for i in range(6)
                )
                self.assertGreaterEqual(good_ok, 5, f"{color}: only {good_ok}/6 unseen good passed")
                kitted_screws = [
                    i for i in range(6)
                    if _kitable(defect.inspect(_as_jpg(render(color, "open", "screw", seed=6200 + i)), model))
                ]
                self.assertEqual(kitted_screws, [], f"{color}: missing screws kitted at {kitted_screws}")

    def test_scores_backwards_compatible_without_local_tau(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            recs = []
            for i in range(5):
                name = f"b_{i}.jpg"
                cv2.imwrite(str(d / name), render("black", "open", None, seed=300 + i))
                recs.append({"file": name, "label": f"black_good_{i}_open"})
            (d / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            data, _ = defect.fit(defect.iter_samples([d]))
            data["keys"]["black_open"]["tau"].pop("local", None)
            model = defect.InspectorModel(data)
            v = defect.inspect(_as_jpg(render("black", "open", None, seed=999)), model)
            self.assertEqual((v["color"], v["face"]), ("black", "open"))
            self.assertIn("anomaly_score", v)

    def test_clear_split_rejects_noisy_single_face_even_when_z_exceeds_threshold(self) -> None:
        # All 6 samples are clearly OPEN (above DEFAULT_FACE), with two tight sub-clusters >= 2.5z apart
        ffs = np.array([
            [0.140, 0.140], [0.141, 0.141], [0.142, 0.139],
            [0.155, 0.155], [0.156, 0.154], [0.154, 0.156],
        ], dtype=np.float32)
        mu, sd = ffs.mean(0), np.maximum(ffs.std(0), 1e-3)
        z = (ffs - mu) / sd
        lab, c = defect._two_means(z)
        self.assertGreaterEqual(float(np.linalg.norm(c[1] - c[0])), defect.SPLIT_MIN_Z)
        self.assertFalse(defect._clear_split(z, lab, c, ffs=ffs, color="blue"))

    def test_square_beige_90deg_fit_and_min_rotation_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            recs = []
            for i, ang in enumerate((5, 94, 183, 272, 20, 110, 200, 290)):
                name = f"beige_open_{i}.jpg"
                cv2.imwrite(str(d / name), _render_square_beige("open", None, seed=700 + i, angle=float(ang)))
                recs.append({"file": name, "label": f"beige_good_{i}_open"})
            (d / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            data, _ = defect.fit(defect.iter_samples([d]))
            self.assertLessEqual(data["keys"]["beige_open"]["tau"]["outline"], 0.30)
            model = defect.InspectorModel(data)
            good_ok = sum(
                _kitable(defect.inspect(
                    _as_jpg(_render_square_beige("open", None, seed=800 + i, angle=float(i * 30))), model))
                for i in range(12)
            )
            self.assertGreaterEqual(good_ok, 10, f"only {good_ok}/12 unseen good square beige passed")
            for kind in ("foot", "screw"):
                kitted = [
                    i for i in range(12)
                    if _kitable(defect.inspect(
                        _as_jpg(_render_square_beige("open", kind, seed=900 + i, angle=float(i * 30))), model))
                ]
                self.assertEqual(kitted, [], f"square beige {kind} defects kitted at indices {kitted}")


if __name__ == "__main__":
    unittest.main()
