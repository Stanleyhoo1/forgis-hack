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
from forgis.inspector import CompositeInspector, CosmosReason2Inspector  # noqa: E402
from forgis.kit_state import InspectionVerdict  # noqa: E402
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

    @staticmethod
    def _crowded_blue_and_black_crop() -> np.ndarray:
        """666x499 hover crop with a closer black neighbour (dy=+18 px) and a slightly offset blue target (dy=-95 px)."""
        img = np.full((499, 666, 3), 128, np.uint8)
        # Closer black block near centre (333, 267)
        cv2.rectangle(img, (285, 225), (381, 309), (32, 32, 34), -1)
        # Target blue block slightly above centre (333, 154) — still well within max_center_dist_frac=0.35 (174 px)
        cv2.rectangle(img, (285, 112), (381, 196), (195, 85, 25), -1)
        return img

    def test_expected_color_picks_target_over_closer_neighbour_and_normalizes_aliases(self) -> None:
        crowded = self._crowded_blue_and_black_crop()
        # Default expected_color=None picks the closer black neighbour
        blk_any = defect.find_block(crowded)
        self.assertIsNotNone(blk_any)
        self.assertEqual(blk_any.color, "black")

        # expected_color="blue" picks the blue target instead of the closer black neighbour
        blk_blue = defect.find_block(crowded, expected_color="blue")
        self.assertIsNotNone(blk_blue)
        self.assertEqual(blk_blue.color, "blue")
        self.assertGreater(blk_blue.color_conf, 0.85)
        self.assertLess(blk_blue.center[1], blk_any.center[1])

        v_blue = defect.inspect(crowded, defect.InspectorModel(), expected_color="blue")
        self.assertEqual(v_blue["color"], "blue")

        # Missing expected colour fails closed and normalizes gray/grey -> beige
        self.assertIsNone(defect.find_block(crowded, expected_color="gray"))
        v_miss = defect.inspect(crowded, defect.InspectorModel(), expected_color="grey")
        self.assertIsNone(v_miss["color"])
        self.assertFalse(v_miss["intact"])
        self.assertIn("no beige block found", v_miss["defect_reason"])

        # Crowded beige offset from a closer blue block: grey/gray alias finds beige
        img_bg = np.full((499, 666, 3), 120, np.uint8)
        cv2.rectangle(img_bg, (285, 220), (381, 304), (195, 85, 25), -1)  # closer blue
        cv2.rectangle(img_bg, (285, 105), (381, 189), (150, 190, 215), -1)  # offset beige
        self.assertEqual(defect.find_block(img_bg).color, "blue")
        for alias in ("beige", "grey", "gray", "GREY"):
            blk = defect.find_block(img_bg, expected_color=alias)
            self.assertIsNotNone(blk, alias)
            self.assertEqual(blk.color, "beige", alias)

    def test_strong_blue_excluded_from_black_without_eroding_cool_led_black(self) -> None:
        # Patch 1: dark saturated shadowed blue (HSV H=112, S=150, V=50) -> blue, NOT black
        hsv_dark_blue = np.full((499, 666, 3), (0, 0, 128), np.uint8)
        hsv_dark_blue[200:300, 280:386] = (112, 150, 50)
        bgr_dark_blue = cv2.cvtColor(hsv_dark_blue, cv2.COLOR_HSV2BGR)
        masks_db = defect.colour_masks(bgr_dark_blue)
        self.assertGreater(int(np.count_nonzero(masks_db["blue"][200:300, 280:386])), 9000)
        self.assertEqual(int(np.count_nonzero(masks_db["black"][200:300, 280:386])), 0)
        self.assertIsNone(defect.find_block(bgr_dark_blue, expected_color="black"))

        # Patch 2: cool-LED-tinted real black plastic (HSV H=118, S=70, V=40) -> STILL in black mask!
        hsv_cool_blk = np.full((499, 666, 3), (0, 0, 128), np.uint8)
        hsv_cool_blk[200:300, 280:386] = (118, 70, 40)
        bgr_cool_blk = cv2.cvtColor(hsv_cool_blk, cv2.COLOR_HSV2BGR)
        masks_cb = defect.colour_masks(bgr_cool_blk)
        self.assertGreater(int(np.count_nonzero(masks_cb["black"][200:300, 280:386])), 9000)
        blk = defect.find_block(bgr_cool_blk, expected_color="black")
        self.assertIsNotNone(blk)
        self.assertEqual(blk.color, "black")

    def test_composite_inspector_forwards_expected_color_and_supports_one_arg_defect_fn(self) -> None:
        crowded = self._crowded_blue_and_black_crop()
        full = np.full((768, 1024, 3), 128, np.uint8)
        h, w = crowded.shape[:2]
        full[(768 - h) // 2:(768 - h) // 2 + h, (1024 - w) // 2:(1024 - w) // 2 + w] = crowded
        ok, jpg = cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.assertTrue(ok)
        jpg_bytes = jpg.tobytes()

        # 1. Forwards expected_color to forgis.defect.inspect (picks blue instead of closer black)
        comp = CompositeInspector(
            defect_fn=lambda bgr, expected_color=None: defect.inspect(
                bgr, defect.InspectorModel(), expected_color=expected_color
            )
        )
        v_any = comp.inspect(jpg_bytes)
        v_blue = comp.inspect(jpg_bytes, expected_color="blue")
        self.assertEqual(v_any.color, "black")
        self.assertEqual(v_blue.color, "blue")

        # 2. When expected_color is missing in the crop, base.color stays None and explainer gets expected_color hint
        seen_hints: list[str | None] = []

        class _StubCosmos(CosmosReason2Inspector):
            def inspect(self, image_jpeg: bytes, *, color_hint: str | None = None) -> InspectionVerdict:
                seen_hints.append(color_hint)
                return InspectionVerdict(color_hint, False, 0.5, "stub note", source="cosmos-reason2")

        comp_expl = CompositeInspector(
            defect_fn=lambda bgr, expected_color=None: defect.inspect(
                bgr, defect.InspectorModel(), expected_color=expected_color
            ),
            explainer=_StubCosmos(endpoint_url=""),
            cosmos_has_vote=False,
        )
        v_miss = comp_expl.inspect(jpg_bytes, expected_color="gray")
        self.assertIsNone(v_miss.color)
        self.assertFalse(v_miss.intact)
        self.assertEqual(seen_hints, ["beige"])

        # 3. Backwards-compatible with 1-arg custom defect_fn (does not raise TypeError)
        called: list[int] = []

        def one_arg_fn(bgr: np.ndarray) -> dict[str, object]:
            called.append(bgr.shape[0])
            return {"color": "blue", "intact": True, "confidence": 0.95, "face": "open"}

        v_legacy = CompositeInspector(defect_fn=one_arg_fn).inspect(jpg_bytes, expected_color="blue")
        self.assertTrue(v_legacy.intact)
        self.assertEqual(v_legacy.color, "blue")
        self.assertEqual(len(called), 1)

    def test_expected_color_tight_center_radius_excludes_same_color_neighbour(self) -> None:
        h, w = 499, 666
        cx0, cy0 = w // 2, h // 2
        bgr_by_color = {
            "blue": (195, 85, 25),
            "black": (32, 32, 34),
            "beige": (150, 190, 215),
        }

        def _place(color: str, dx: int, dy: int) -> np.ndarray:
            img = np.full((h, w, 3), 128, np.uint8)
            x, y = cx0 + dx, cy0 + dy
            cv2.rectangle(img, (x - 42, y - 36), (x + 42, y + 36), bgr_by_color[color], -1)
            return img

        # Same-colour neighbour at 0.25-0.34 x min(h, w) (~128-170 px) is strictly excluded when expected_color is set
        for color in ("blue", "black", "beige"):
            for frac in (0.255, 0.30, 0.33):
                dx = int(round(frac * min(h, w)))
                img = _place(color, dx, 0)
                self.assertIsNone(
                    defect.find_block(img, expected_color=color),
                    f"{color} neighbour at {frac:.3f}*min should be excluded under expected_color",
                )
                v = defect.inspect(img, defect.InspectorModel(), expected_color=color)
                self.assertIsNone(v["color"])
                self.assertFalse(v["intact"])
                self.assertIn(f"no {color} block found", v["defect_reason"])
            # Explicit max_center_dist_frac override and expected_color=None (0.35 default) remain intact
            img_30 = _place(color, int(round(0.30 * min(h, w))), 0)
            self.assertIsNotNone(defect.find_block(img_30))
            self.assertIsNotNone(defect.find_block(img_30, max_center_dist_frac=0.35, expected_color=color))

        # Centred block (<= 42 px) and live hover_xyz cam2-tilt offset (dx=-26, dy=-89 px ~ 0.186*min, up to 0.226*min)
        # are found cleanly under expected_color while a same-colour neighbour at 0.30*min is excluded
        for dx, dy in ((12, 38), (-26, -89), (-32, -108)):
            img_ok = _place("blue", dx, dy)
            blk = defect.find_block(img_ok, expected_color="blue")
            self.assertIsNotNone(blk, f"valid block at ({dx}, {dy}) missed under expected_color")
            self.assertEqual(blk.color, "blue")

    def test_expected_color_finds_all_real_blocks_across_resolutions(self) -> None:
        real_dir = ROOT / "tests" / "data" / "blocks_real"
        paths = sorted(real_dir.glob("*.jpg"))
        self.assertGreaterEqual(len(paths), 37)
        for target_w in (640, 1024, 2048):
            crop_w = int(round(target_w * defect.CROP_FRAC))
            for p in paths:
                name = p.name.lower()
                exp = "blue" if "blue" in name else ("black" if "black" in name else "beige")
                img = cv2.imread(str(p))
                self.assertIsNotNone(img, p.name)
                h0, w0 = img.shape[:2]
                crop_h = int(round(crop_w * (h0 / float(w0))))
                resized = img if (w0 == crop_w and h0 == crop_h) else cv2.resize(
                    img, (crop_w, crop_h), interpolation=cv2.INTER_AREA if crop_w < w0 else cv2.INTER_LINEAR
                )
                blk = defect.find_block(resized, expected_color=exp)
                self.assertIsNotNone(blk, f"{p.name} missed at w={target_w}")
                self.assertEqual(blk.color, exp, f"{p.name} wrong color at w={target_w}")


if __name__ == "__main__":
    unittest.main()
