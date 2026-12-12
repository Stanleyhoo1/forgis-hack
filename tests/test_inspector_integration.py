"""Offline end-to-end integration tests for Workstream C <-> Workstream D defect inspection.

Covers:
  1. Real scripts/capture_blocks.py labels.jsonl round-trip -> forgis.anomaly.load_capture_dataset
     -> scripts/eval_inspector.py (--save-anomaly) -> scripts/eval_cosmos_gate.py.
  2. BlockAnomalyScorer.fit/save/load -> AnomalyInspector -> CompositeInspector -> KitStateManager
     (verifying zero double-cropping, strict < tau boundary, and recall-biased fail-closed defaults).
  3. CosmosReason2Inspector 2-image reference comparison (reference_images & --cosmos-ref-dir layouts),
     1-image fallback, URL normalization, <think>/verdict parsing, cosmos_has_vote=False default,
     and strict API key / secret redaction against a local OpenAI-compatible HTTP stub.
  4. scripts/operator_ui.py CLI wiring (--anomaly-model, --cosmos-ref-dir, --cosmos-url, --cosmos-vote).

Run with:
    python -m unittest tests.test_inspector_integration -v
"""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import capture_blocks  # noqa: E402
import eval_cosmos_gate  # noqa: E402
import eval_inspector  # noqa: E402
import operator_ui  # noqa: E402
from forgis.anomaly import (  # noqa: E402
    BlockAnomalyScorer,
    load_capture_dataset,
    load_capture_dataset_with_stats,
    parse_capture_label,
)
from forgis.inspector import (  # noqa: E402
    COSMOS_REF_COMPARE_SYSTEM_PROMPT,
    COSMOS_SYSTEM_PROMPT,
    AnomalyInspector,
    CompositeInspector,
    CosmosReason2Inspector,
    CosmosReasonInspector,
    MockInspector,
    load_cosmos_reference_images,
    normalize_chat_url,
    parse_vlm_json,
    redact_secrets,
)
from forgis.kit_state import KitStateManager, RouteDecision  # noqa: E402

BLOCK_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "blue": (205, 95, 25),
    "black": (30, 32, 34),
    "beige": (150, 195, 220),
}


def _make_block_bgr(
    color_name: str,
    defect: str = "",
    rng: np.random.Generator | None = None,
    size: int = 240,
) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    color_bgr = BLOCK_COLORS_BGR[color_name]
    img = np.full((size, size, 3), (140, 145, 150), dtype=np.uint8)
    s = size / 240.0
    cv2.rectangle(img, (int(55 * s), int(65 * s)), (int(185 * s), int(175 * s)), color_bgr, -1)
    cv2.rectangle(img, (int(55 * s), int(65 * s)), (int(185 * s), int(175 * s)), (210, 215, 220), 2)
    # Two M3 clamp screws with metallic head + dark recess/slot (missing screw leaves dark empty shaft)
    r_screw = max(4, int(14 * s))
    cv2.circle(img, (int(90 * s), int(120 * s)), r_screw, (195, 200, 205), -1)
    cv2.circle(img, (int(90 * s), int(120 * s)), r_screw, (60, 62, 65), 2)
    if defect != "missing_screw":
        cv2.circle(img, (int(150 * s), int(120 * s)), r_screw, (195, 200, 205), -1)
        cv2.circle(img, (int(150 * s), int(120 * s)), r_screw, (60, 62, 65), 2)
    else:
        cv2.circle(img, (int(150 * s), int(120 * s)), r_screw, (35, 35, 38), -1)
    if defect == "crack":
        cv2.line(img, (int(65 * s), int(70 * s)), (int(175 * s), int(170 * s)), (15, 15, 15), max(3, int(7 * s)))
        cv2.line(img, (int(75 * s), int(70 * s)), (int(175 * s), int(160 * s)), (245, 245, 245), max(2, int(3 * s)))
    if defect == "snapped_foot":
        cv2.rectangle(img, (int(55 * s), int(145 * s)), (int(110 * s), int(178 * s)), (140, 145, 150), -1)
    noise = rng.integers(-5, 6, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _encode_jpeg(bgr: np.ndarray, quality: int = 95) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


def _fake_cell_state() -> dict[str, Any]:
    return {
        "position": [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
        "tcp_pose": [-0.2012, 0.5432, 0.2850, 1.0, 0.0, 0.0, 0.0],
    }


def _write_capture_dataset(root: Path, rng_seed: int = 11) -> dict[str, list[Path]]:
    """Populate `root` using the real scripts/capture_blocks.py save_capture() writer."""
    rng = np.random.default_rng(rng_seed)
    paths: dict[str, list[Path]] = {"good": [], "defect": [], "utility": []}
    seq = 0

    for color in ("blue", "black", "beige"):
        for idx in range(1, 5):
            bgr = _make_block_bgr(color, "", rng)
            raw_label = f"{color}_good_0{idx}_open" if idx <= 3 else f"{color}_good_0{idx}_closed"
            label = capture_blocks.sanitize_label(raw_label)
            p, _ = capture_blocks.save_capture(
                root,
                label=label,
                camera="cam2",
                jpeg=_encode_jpeg(bgr),
                state=_fake_cell_state(),
                stamp=f"1400{seq:02d}_000",
            )
            paths["good"].append(p)
            seq += 1

        for d_idx, defect in enumerate(("crack", "missing_screw", "snapped_foot"), start=1):
            bgr = _make_block_bgr(color, defect, rng)
            tag = "unseen_snapped_foot" if defect == "snapped_foot" else defect
            label = capture_blocks.sanitize_label(f"{color}_defect_9{d_idx}_open_{tag}")
            p, _ = capture_blocks.save_capture(
                root,
                label=label,
                camera="cam2",
                jpeg=_encode_jpeg(bgr),
                state=_fake_cell_state(),
                stamp=f"1400{seq:02d}_000",
            )
            paths["defect"].append(p)
            seq += 1

    # Add a realistic non-block utility shot into the same capture folder (e.g. empty_bin)
    empty_bgr = np.full((240, 240, 3), (140, 145, 150), dtype=np.uint8)
    p_util, _ = capture_blocks.save_capture(
        root,
        label=capture_blocks.sanitize_label("empty_bin"),
        camera="cam2",
        jpeg=_encode_jpeg(empty_bgr),
        state=_fake_cell_state(),
        stamp=f"1400{seq:02d}_000",
    )
    paths["utility"].append(p_util)
    return paths


class _LocalOpenAIStub:
    """Real local ThreadingHTTPServer speaking OpenAI /v1/chat/completions for offline tests."""

    def __init__(
        self,
        responder: Callable[[dict[str, Any], dict[str, str], str, int], tuple[int, dict[str, Any] | str]],
    ) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def host_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    @property
    def v1_url(self) -> str:
        return f"{self.host_url}/v1"

    def __enter__(self) -> "_LocalOpenAIStub":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with outer._lock:
                    idx = len(outer.requests)
                    outer.requests.append({"path": self.path, "headers": hdrs, "body": body})
                status, payload = outer.responder(body, hdrs, self.path, idx)
                raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _extract_image_urls(body: dict[str, Any]) -> list[str]:
    user_msg = body["messages"][-1]
    return [part["image_url"]["url"] for part in user_msg["content"] if part.get("type") == "image_url"]


class TestCaptureBlocksSchemaRoundTrip(unittest.TestCase):
    def test_parse_capture_label_handles_all_real_capture_variants(self) -> None:
        cases = {
            "blue_good_03_open": ("blue", True, "03", "open", ""),
            "black_defect_02_closed_crack": ("black", False, "02", "closed", "crack"),
            # Omitted <id>: face must NOT be stolen into block_id!
            "blue_good_open": ("blue", True, "", "open", ""),
            "black_defect_closed_crack": ("black", False, "", "closed", "crack"),
            "blue_defect_crack": ("blue", False, "", "unknown", "crack"),
            "blue_defect_missing_screw": ("blue", False, "", "unknown", "missing_screw"),
            "blue_defect_missing_screw_open": ("blue", False, "", "open", "missing_screw"),
            # Hyphens preserved by capture_blocks.py
            "blue-good-04-open": ("blue", True, "04", "open", ""),
            "black-defect-05-open-missing-screw": ("black", False, "05", "open", "missing_screw"),
            "blue_good_01-a_open": ("blue", True, "01_a", "open", ""),
            # blocks.csv ID styles (blue_01, black_02)
            "blue_01_good_open": ("blue", True, "01", "open", ""),
            "black_02_defect_closed_snapped_foot": ("black", False, "02", "closed", "snapped_foot"),
            "blue_good_blue_01_open": ("blue", True, "blue_01", "open", ""),
            # Light-colour and status aliases
            "grey_good_01_open": ("beige", True, "01", "open", ""),
            "gray_bad_02_open_unseen_cut": ("beige", False, "02", "open", "unseen_cut"),
            "beige_intact_01_open": ("beige", True, "01", "open", ""),
        }
        for label, expected in cases.items():
            with self.subTest(label=label):
                self.assertEqual(parse_capture_label(label), expected)

        for non_block in ("random_table_shot", "empty_bin", "focus_24cm", "blue_unseen_cut_open", ""):
            with self.subTest(non_block=non_block):
                self.assertIsNone(parse_capture_label(non_block))

    def test_capture_blocks_roundtrip_across_anomaly_eval_inspector_and_cosmos_gate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cap_dir = Path(td) / "blocks"
            _write_capture_dataset(cap_dir)

            # 1. Verify raw labels.jsonl written by capture_blocks.py
            raw_lines = (cap_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 22)  # 3*(4 good + 3 defect) + 1 empty_bin
            rec0 = json.loads(raw_lines[0])
            self.assertEqual(rec0["size"], [240, 240])
            self.assertEqual(rec0["camera"], "cam2")
            self.assertIn("joints_deg", rec0)
            self.assertIn("tcp_pose", rec0)

            # 2. forgis.anomaly.load_capture_dataset_with_stats loads 21 block shots & reports 1 skipped utility shot
            samples, stats = load_capture_dataset_with_stats(cap_dir)
            self.assertEqual(len(samples), 21)
            self.assertEqual(stats["loaded"], 21)
            self.assertEqual(stats["skipped_unparseable"], 1)
            self.assertEqual(stats["skipped_missing_file"], 0)
            self.assertEqual(len(load_capture_dataset(cap_dir)), 21)

            # 3. scripts/eval_cosmos_gate.py auto-detects the SAME capture_blocks.py folder cleanly (skips empty_bin)
            gate_samples = eval_cosmos_gate.load_dataset(dataset_dir=cap_dir)
            self.assertEqual(len(gate_samples), 21)
            self.assertEqual(sum(1 for s in gate_samples if s.unseen_defect), 3)
            self.assertEqual({s.face for s in gate_samples}, {"open", "closed"})
            # Explicit --manifest remains strict on invalid records
            with self.assertRaises(ValueError):
                eval_cosmos_gate.load_manifest(cap_dir / "labels.jsonl", dataset_dir=cap_dir)

            # 4. scripts/eval_inspector.py CLI runs end-to-end and saves anomaly model + JSON report
            model_path = Path(td) / "anomaly_model.json"
            report_path = Path(td) / "eval_report.json"
            rc = eval_inspector.main(
                [str(cap_dir), "--save-anomaly", str(model_path), "--output-json", str(report_path)]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(model_path.is_file())
            self.assertTrue(report_path.is_file())

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["n_samples"], 21)
            self.assertEqual(report["hsv_color_accuracy"], 1.0)
            self.assertEqual(report["defect_recall"], 1.0)
            self.assertEqual(report["defects_leaked_to_kit"], 0)
            self.assertEqual(report["load_stats"]["skipped_unparseable"], 1)


class TestAnomalyInspectorAndCompositeIntegration(unittest.TestCase):
    def test_capture_to_eval_to_anomaly_inspector_to_composite_to_kit_state(self) -> None:
        rng = np.random.default_rng(77)
        with tempfile.TemporaryDirectory() as td:
            cap_dir = Path(td) / "blocks"
            _write_capture_dataset(cap_dir, rng_seed=21)
            model_path = Path(td) / "anomaly_model.json"

            # Fit & save with non-default crop_frac=0.72 to prove CompositeInspector does NOT double-crop!
            rc = eval_inspector.main(
                [str(cap_dir), "--crop-frac", "0.72", "--save-anomaly", str(model_path)]
            )
            self.assertEqual(rc, 0)

            loaded_scorer = BlockAnomalyScorer.load(model_path)
            self.assertAlmostEqual(loaded_scorer.crop_frac, 0.72, places=3)

            anom = AnomalyInspector.from_file(model_path)
            # Deliberately give CompositeInspector a different crop_frac (0.50) to verify full-frame handoff
            comp = CompositeInspector(defect_fn=anom, explainer=None, crop_frac=0.50)
            km = KitStateManager("2 blue, 2 black, 1 beige", min_confidence=0.85, require_open_face=True)

            # Good blocks across all 3 colours -> intact=True, confidence>=0.85, RouteDecision.KIT
            for color in ("blue", "black", "beige"):
                good_bgr = _make_block_bgr(color, "", rng)
                good_jpg = _encode_jpeg(good_bgr)

                v_direct = anom.inspect(good_jpg)
                v_comp = comp.inspect(good_jpg)
                self.assertEqual(v_direct.color, color)
                self.assertEqual(v_comp.color, color)
                self.assertTrue(v_direct.intact, f"good {color} rejected: {v_direct}")
                self.assertTrue(v_comp.intact, f"good {color} rejected via CompositeInspector: {v_comp}")
                # Verify zero double-cropping: direct and composite scores match closely!
                self.assertIsNotNone(v_direct.anomaly_score)
                self.assertIsNotNone(v_comp.anomaly_score)
                self.assertAlmostEqual(v_direct.anomaly_score, v_comp.anomaly_score, delta=0.05)
                self.assertLess(v_comp.anomaly_score, v_comp.anomaly_threshold)
                self.assertEqual(km.decide(v_comp).decision, RouteDecision.KIT)

            # Defective blocks (known + unseen) -> intact=False, RouteDecision.REJECT
            for color, defect in (("blue", "crack"), ("black", "missing_screw"), ("beige", "snapped_foot")):
                bad_jpg = _encode_jpeg(_make_block_bgr(color, defect, rng))
                v_bad = comp.inspect(bad_jpg)
                self.assertFalse(v_bad.intact, f"{color} {defect} leaked as intact: {v_bad}")
                self.assertGreaterEqual(v_bad.anomaly_score, v_bad.anomaly_threshold)
                self.assertEqual(km.decide(v_bad, attempt=2).decision, RouteDecision.REJECT)

    def test_anomaly_inspector_fail_closed_defaults_and_strict_tau_boundary(self) -> None:
        rng = np.random.default_rng(5)
        scorer = BlockAnomalyScorer(crop_frac=0.65, z_threshold=2.0)
        scorer.fit_images("blue", [_make_block_bgr("blue", "", rng) for _ in range(4)])
        anom = AnomalyInspector(scorer)
        comp = CompositeInspector(defect_fn=anom)

        # 1. Uncalibrated colour (beige not fitted in scorer.models) -> fail-closed REJECT
        beige_jpg = _encode_jpeg(_make_block_bgr("beige", "", rng))
        v_uncal = comp.inspect(beige_jpg)
        self.assertEqual(v_uncal.color, "beige")
        self.assertFalse(v_uncal.intact)
        self.assertEqual(v_uncal.confidence, 0.0)
        self.assertEqual(v_uncal.source, "anomaly-uncalibrated")
        self.assertFalse(v_uncal.outline_ok)
        self.assertEqual(v_uncal.face, "unknown")

        # 2. Unrecognized colour (solid green background) -> fail-closed REJECT
        green_jpg = _encode_jpeg(np.full((240, 240, 3), (40, 190, 40), dtype=np.uint8))
        v_unk = comp.inspect(green_jpg)
        self.assertIsNone(v_unk.color)
        self.assertFalse(v_unk.intact)
        self.assertEqual(v_unk.confidence, 0.0)

        # 3. Empty & corrupt JPEG bytes -> fail-closed REJECT
        for bad_bytes in (b"", b"not-a-valid-jpeg"):
            v_err = anom.inspect(bad_bytes)
            self.assertFalse(v_err.intact)
            self.assertEqual(v_err.confidence, 0.0)
            self.assertEqual(v_err.source, "anomaly-error")

        # 4. Strict < tau boundary: score == z_threshold MUST be intact=False (matching PLAN.md §5.3 & KitStateManager)
        blue_bgr = _make_block_bgr("blue", "", rng)
        raw_score, _ = scorer.score_image("blue", blue_bgr)
        scorer.z_threshold = raw_score
        _, is_intact_eq = scorer.score_image("blue", blue_bgr)
        self.assertFalse(is_intact_eq)
        v_eq = anom.inspect_bgr(blue_bgr)
        self.assertFalse(v_eq.intact)

    def test_composite_dynamic_forgis_defect_import_remains_compatible(self) -> None:
        import types

        import forgis

        rng = np.random.default_rng(12)
        blue_jpg = _encode_jpeg(_make_block_bgr("blue", "", rng))

        fake_defect_mod = types.ModuleType("forgis.defect")
        fake_defect_mod.inspect = lambda bgr: {  # type: ignore[attr-defined]
            "color": "blue",
            "intact": True,
            "confidence": 0.96,
            "face": "open",
            "anomaly_score": 0.61,
            "tau": 2.4,
            "outline_ok": True,
        }
        with (
            mock.patch.dict(sys.modules, {"forgis.defect": fake_defect_mod}),
            mock.patch.object(forgis, "defect", fake_defect_mod, create=True),
        ):
            comp = CompositeInspector(defect_fn=None)
            verdict = comp.inspect(blue_jpg)
            self.assertEqual(verdict.source, "forgis.defect")
            self.assertEqual(verdict.color, "blue")
            self.assertTrue(verdict.intact)
            self.assertEqual(verdict.face, "open")
            self.assertAlmostEqual(verdict.anomaly_score, 0.61, places=2)
            self.assertAlmostEqual(verdict.anomaly_threshold, 2.4, places=2)

    def test_composite_preserves_exact_065_center_crop_for_forgis_defect(self) -> None:
        import types

        import forgis
        from forgis.inspector import center_crop_jpeg

        full_bgr = _make_block_bgr("blue", "", np.random.default_rng(33), size=768)
        full_bgr = cv2.resize(full_bgr, (1024, 768), interpolation=cv2.INTER_AREA)
        full_jpg = _encode_jpeg(full_bgr)

        expected_crop_bytes = center_crop_jpeg(full_jpg, 0.65, repair_tears=True)
        expected_crop_bgr = cv2.imdecode(np.frombuffer(expected_crop_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(expected_crop_bgr.shape, (499, 665, 3))

        seen_bgrs: list[np.ndarray] = []
        fake_defect_mod = types.ModuleType("forgis.defect")

        def _capture_inspect(bgr: np.ndarray) -> dict[str, Any]:
            seen_bgrs.append(bgr)
            return {"color": "blue", "intact": True, "confidence": 0.96, "face": "open", "outline_ok": True}

        fake_defect_mod.inspect = _capture_inspect  # type: ignore[attr-defined]
        with (
            mock.patch.dict(sys.modules, {"forgis.defect": fake_defect_mod}),
            mock.patch.object(forgis, "defect", fake_defect_mod, create=True),
        ):
            comp = CompositeInspector(defect_fn=None)
            verdict = comp.inspect(full_jpg)
            self.assertTrue(verdict.intact)
            self.assertEqual(len(seen_bgrs), 1)
            self.assertEqual(seen_bgrs[0].shape, (499, 665, 3))
            self.assertTrue(np.array_equal(seen_bgrs[0], expected_crop_bgr))


class TestCosmosReason2RefCompareAndSecurity(unittest.TestCase):
    def test_normalize_chat_url_and_parse_vlm_json(self) -> None:
        for fn in (normalize_chat_url, eval_cosmos_gate.normalize_chat_url):
            self.assertEqual(fn("http://localhost:8000"), "http://localhost:8000/v1/chat/completions")
            self.assertEqual(fn("http://localhost:8000/v1"), "http://localhost:8000/v1/chat/completions")
            self.assertEqual(fn("http://localhost:8000/v1/"), "http://localhost:8000/v1/chat/completions")
            self.assertEqual(
                fn("https://integrate.api.nvidia.com/v1"),
                "https://integrate.api.nvidia.com/v1/chat/completions",
            )
            self.assertEqual(
                fn("http://brev:8000/v1/chat/completions"),
                "http://brev:8000/v1/chat/completions",
            )
            # Query parameters & fragments must be preserved on the rewritten path
            self.assertEqual(
                fn("http://host:8000/v1?api_key=abc"),
                "http://host:8000/v1/chat/completions?api_key=abc",
            )
            self.assertEqual(
                fn("http://host:8000?api_key=abc"),
                "http://host:8000/v1/chat/completions?api_key=abc",
            )
            self.assertEqual(
                fn("http://host:8000/v1/chat/completions?api_key=abc"),
                "http://host:8000/v1/chat/completions?api_key=abc",
            )
        # Unclosed <think> truncation must fail closed (never parse JSON trapped inside <think>)
        with self.assertRaises(ValueError):
            parse_vlm_json('<think>maybe {"intact": true, "confidence": 0.99} still thinking...')
        # Clean <think> + verdict schema parses cleanly
        parsed = parse_vlm_json(
            '<think>checking {"glare": true}</think>\n'
            '{"verdict": "good", "confidence": 0.94, "defect_type": "none", "reason": "Matches ref."}'
        )
        self.assertEqual(parsed["verdict"], "good")

    def test_2_image_ref_compare_and_1_image_fallback_with_mocked_http(self) -> None:
        rng = np.random.default_rng(101)
        blue_ref_jpg = _encode_jpeg(_make_block_bgr("blue", "", rng))
        blue_cand_jpg = _encode_jpeg(_make_block_bgr("blue", "crack", rng))
        black_cand_jpg = _encode_jpeg(_make_block_bgr("black", "", rng))

        def responder(body: dict[str, Any], hdrs: dict[str, str], path: str, idx: int) -> tuple[int, dict[str, Any]]:
            self.assertEqual(path, "/v1/chat/completions")
            urls = _extract_image_urls(body)
            if len(urls) == 2:
                # 2-image ref-compare response using eval_cosmos_gate.py verdict/reason schema
                content = (
                    "<think>Comparing Image 2 candidate against Image 1 intact blue reference.</think>\n"
                    '{"verdict": "defect", "confidence": 0.93, "defect_type": "crack", '
                    '"reason": "Diagonal housing crack visible compared to intact reference."}'
                )
            else:
                # 1-image fallback response using intact/defect_reason schema
                content = '{"color": "black", "intact": true, "confidence": 0.95, "defect_reason": ""}'
            return 200, {"choices": [{"message": {"role": "assistant", "content": content}}]}

        with _LocalOpenAIStub(responder) as srv:
            # Pass /v1 base URL to verify normalize_chat_url avoids /v1/v1/chat/completions!
            cosmos = CosmosReasonInspector(
                endpoint_url=srv.v1_url,
                model="nvidia/Cosmos-Reason2-8B",
                reference_images={"blue": blue_ref_jpg},
            )

            # 1. Blue candidate -> matches reference_images["blue"] -> 2-image ref-compare payload
            v_ref = cosmos.inspect(blue_cand_jpg)
            self.assertEqual(v_ref.source, "cosmos-reason2")
            self.assertEqual(v_ref.color, "blue")
            self.assertFalse(v_ref.intact)
            self.assertAlmostEqual(v_ref.confidence, 0.93, places=2)
            self.assertIn("crack", v_ref.defect_reason.lower())

            req0 = srv.requests[0]["body"]
            self.assertEqual(req0["messages"][0]["content"], COSMOS_REF_COMPARE_SYSTEM_PROMPT)
            urls0 = _extract_image_urls(req0)
            self.assertEqual(len(urls0), 2)
            self.assertNotEqual(urls0[0], urls0[1])  # distinct reference vs candidate JPEGs
            # Verify Image 1 decodes cleanly as a JPEG
            ref_decoded = base64.b64decode(urls0[0].split(",", 1)[1])
            self.assertEqual(ref_decoded[:2], b"\xff\xd8")
            user_texts0 = " ".join(p["text"] for p in req0["messages"][-1]["content"] if p["type"] == "text")
            self.assertIn("INTACT REFERENCE", user_texts0)
            self.assertIn("CANDIDATE", user_texts0)

            # 2. Black candidate -> no black reference provided -> automatic 1-image fallback!
            v_single = cosmos.inspect(black_cand_jpg)
            self.assertEqual(v_single.source, "cosmos-reason2")
            self.assertEqual(v_single.color, "black")
            self.assertTrue(v_single.intact)
            req1 = srv.requests[1]["body"]
            self.assertEqual(req1["messages"][0]["content"], COSMOS_SYSTEM_PROMPT)
            self.assertEqual(len(_extract_image_urls(req1)), 1)

    def test_load_cosmos_reference_images_supports_all_layouts_and_prefers_open_face(self) -> None:
        rng = np.random.default_rng(17)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)

            # Layout 1: capture_blocks.py directory with labels.jsonl (open + closed + defect + empty_bin)
            cap_dir = base / "cap"
            _write_capture_dataset(cap_dir, rng_seed=31)
            refs_cap = load_cosmos_reference_images(cap_dir)
            self.assertEqual(set(refs_cap.keys()), {"blue", "black", "beige"})
            for raw in refs_cap.values():
                self.assertEqual(raw[:2], b"\xff\xd8")

            # Layout 2: good/<colour>/ + bad/<colour>/ (bad/ must be ignored!)
            gb_dir = base / "good_bad"
            for color in ("blue", "black", "beige"):
                (gb_dir / "good" / color).mkdir(parents=True)
                (gb_dir / "bad" / color).mkdir(parents=True)
                (gb_dir / "good" / color / f"{color}_closed.jpg").write_bytes(_encode_jpeg(_make_block_bgr(color, "", rng)))
                open_bytes = _encode_jpeg(_make_block_bgr(color, "", rng))
                (gb_dir / "good" / color / f"{color}_open.jpg").write_bytes(open_bytes)
                (gb_dir / "bad" / color / f"{color}_defect_open.jpg").write_bytes(
                    _encode_jpeg(_make_block_bgr(color, "crack", rng))
                )
            refs_gb = load_cosmos_reference_images(gb_dir)
            self.assertEqual(set(refs_gb.keys()), {"blue", "black", "beige"})

            # Layout 3: flat directory with colour names (skips defect files, maps grey -> beige)
            flat_dir = base / "flat"
            flat_dir.mkdir()
            (flat_dir / "blue_open.jpg").write_bytes(_encode_jpeg(_make_block_bgr("blue", "", rng)))
            (flat_dir / "blue_defect_open.jpg").write_bytes(_encode_jpeg(_make_block_bgr("blue", "crack", rng)))
            (flat_dir / "grey_open.png").write_bytes(cv2.imencode(".png", _make_block_bgr("beige", "", rng))[1].tobytes())
            refs_flat = load_cosmos_reference_images(flat_dir)
            self.assertEqual(set(refs_flat.keys()), {"blue", "beige"})
            # PNG was automatically transcoded to JPEG bytes for data:image/jpeg;base64,...
            self.assertEqual(refs_flat["beige"][:2], b"\xff\xd8")

    def test_secret_redaction_nvidia_api_key_fallback_and_cosmos_vote_gate(self) -> None:
        rng = np.random.default_rng(9)
        secret_tok = "nvapi-unit-test-secret-token-987654"
        blue_ref = _encode_jpeg(_make_block_bgr("blue", "", rng))
        blue_good = _encode_jpeg(_make_block_bgr("blue", "", rng))

        def echoing_reject_responder(
            body: dict[str, Any], hdrs: dict[str, str], path: str, idx: int
        ) -> tuple[int, dict[str, Any]]:
            # Verify Bearer header transmitted AND query-string URL path was rewritten properly
            self.assertEqual(path, "/v1/chat/completions?api_key=urlSecretABC")
            self.assertEqual(hdrs.get("authorization"), f"Bearer {secret_tok}")
            content = json.dumps(
                {
                    "verdict": "defect",
                    "confidence": 0.88,
                    "defect_type": "false_alarm",
                    "reason": f"Echoed Authorization: Bearer {secret_tok} and ?api_key=leakMe123",
                }
            )
            return 200, {"choices": [{"message": {"role": "assistant", "content": content}}]}

        with _LocalOpenAIStub(echoing_reject_responder) as srv:
            env_patch = {"NVIDIA_API_KEY": secret_tok}
            with mock.patch.dict(os.environ, env_patch, clear=False):
                os.environ.pop("COSMOS_REASON_API_KEY", None)
                cosmos = CosmosReason2Inspector(
                    endpoint_url=f"{srv.v1_url}?api_key=urlSecretABC",
                    reference_images={"blue": blue_ref},
                )
                # repr() must never leak API keys or URL query secrets
                r_txt = repr(cosmos)
                self.assertNotIn(secret_tok, r_txt)
                self.assertNotIn("urlSecretABC", r_txt)

                # Fit a quick blue anomaly model so good block is intact=True
                scorer = BlockAnomalyScorer()
                scorer.fit_images("blue", [_make_block_bgr("blue", "", rng) for _ in range(5)])
                anom = AnomalyInspector(scorer)

                # Default cosmos_has_vote=False: Cosmos reject ONLY populates redacted explanation!
                comp_default = CompositeInspector(defect_fn=anom, explainer=cosmos)
                self.assertFalse(comp_default.cosmos_has_vote)
                v_no_vote = comp_default.inspect(blue_good)
                self.assertTrue(v_no_vote.intact)
                self.assertIn("[REDACTED]", v_no_vote.explanation)
                self.assertNotIn(secret_tok, v_no_vote.explanation)
                self.assertNotIn("leakMe123", v_no_vote.explanation)
                self.assertEqual(len(_extract_image_urls(srv.requests[0]["body"])), 2)

                # Explicit cosmos_has_vote=True (only after §5.3 gate): reject vote applies & stays redacted
                comp_vote = CompositeInspector(defect_fn=anom, explainer=cosmos, cosmos_has_vote=True)
                v_vote = comp_vote.inspect(blue_good)
                self.assertFalse(v_vote.intact)
                self.assertNotIn(secret_tok, v_vote.defect_reason)
                self.assertNotIn("leakMe123", v_vote.defect_reason)

        # Standalone redact_secrets check
        scrubbed = redact_secrets(f"https://user:pass@host/v1?token=abc123 Bearer {secret_tok}", (secret_tok,))
        self.assertNotIn("pass", scrubbed)
        self.assertNotIn("abc123", scrubbed)
        self.assertNotIn(secret_tok, scrubbed)


class TestOperatorUICLIWiring(unittest.TestCase):
    def test_operator_ui_wires_anomaly_model_and_cosmos_ref_dir_with_vote_off_by_default(self) -> None:
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as td:
            cap_dir = Path(td) / "blocks"
            _write_capture_dataset(cap_dir, rng_seed=55)
            model_path = Path(td) / "anomaly_model.json"
            self.assertEqual(eval_inspector.main([str(cap_dir), "--save-anomaly", str(model_path)]), 0)

            def ok_responder(body: dict[str, Any], hdrs: dict[str, str], path: str, idx: int) -> tuple[int, dict[str, Any]]:
                return 200, {
                    "choices": [
                        {
                            "message": {
                                "content": '{"verdict":"good","confidence":0.97,"defect_type":"none","reason":"Matches intact ref"}'
                            }
                        }
                    ]
                }

            with _LocalOpenAIStub(ok_responder) as srv:
                ap = operator_ui.build_arg_parser()

                # 1. Default dry-run (no flags) -> MockInspector
                args_default = ap.parse_args(["--dry-run"])
                self.assertFalse(args_default.cosmos_vote)
                self.assertIsInstance(operator_ui.build_inspector(args_default, live=False), MockInspector)

                # 2. --anomaly-model + --cosmos-url + --cosmos-ref-dir -> CompositeInspector(AnomalyInspector + 2-img Cosmos, vote=False)
                args_wired = ap.parse_args(
                    [
                        "--live",
                        "--anomaly-model",
                        str(model_path),
                        "--cosmos-url",
                        srv.v1_url,
                        "--cosmos-ref-dir",
                        str(cap_dir),
                    ]
                )
                insp = operator_ui.build_inspector(args_wired, live=True)
                self.assertIsInstance(insp, CompositeInspector)
                self.assertFalse(insp.cosmos_has_vote)
                self.assertIsInstance(insp._defect_fn, AnomalyInspector)
                self.assertIsInstance(insp.explainer, CosmosReason2Inspector)
                self.assertEqual(set(insp.explainer.reference_images.keys()), {"blue", "black", "beige"})

                # Run an actual live-style inspection end-to-end through the wired inspector
                good_blue_jpg = _encode_jpeg(_make_block_bgr("blue", "", rng))
                verdict = insp.inspect(good_blue_jpg)
                self.assertTrue(verdict.intact)
                self.assertEqual(verdict.color, "blue")
                self.assertIn("Matches intact ref", verdict.explanation)
                self.assertEqual(len(_extract_image_urls(srv.requests[0]["body"])), 2)

                # 3. Explicit --cosmos-vote enables vote promotion
                args_vote = ap.parse_args(
                    [
                        "--live",
                        "--anomaly-model",
                        str(model_path),
                        "--cosmos-url",
                        srv.v1_url,
                        "--cosmos-ref-dir",
                        str(cap_dir),
                        "--cosmos-vote",
                    ]
                )
                insp_vote = operator_ui.build_inspector(args_vote, live=True)
                self.assertTrue(insp_vote.cosmos_has_vote)


if __name__ == "__main__":
    unittest.main()
