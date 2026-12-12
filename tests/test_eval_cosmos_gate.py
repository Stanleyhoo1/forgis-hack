"""Comprehensive tests for scripts/eval_cosmos_gate.py (PLAN.md §5.3 vote-promotion gate)."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_cosmos_gate as gate  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic block image & local OpenAI-compatible HTTP stub helpers
# ---------------------------------------------------------------------------
COLOR_RGB: dict[str, tuple[int, int, int]] = {
    "blue": (20, 90, 210),
    "black": (32, 30, 30),
    "beige": (222, 198, 155),
}


def _save_image(path: Path, rgb: np.ndarray) -> None:
    im = Image.fromarray(rgb, mode="RGB")
    if path.suffix.lower() in (".jpg", ".jpeg"):
        im.save(path, format="JPEG", quality=95)
    else:
        im.save(path)


def _make_block_image(
    color: str,
    *,
    defect: bool = False,
    seed: int = 0,
    add_torn_band: bool = False,
) -> np.ndarray:
    """Create a deterministic synthetic terminal-block RGB image with an encoded marker."""
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (128, 128), (145, 142, 140))
    draw = ImageDraw.Draw(im)
    draw.rectangle([24, 28, 104, 100], fill=COLOR_RGB[color])
    # Two clamp screws
    draw.ellipse([38, 56, 54, 72], fill=(205, 202, 200))
    if not defect:
        draw.ellipse([74, 56, 90, 72], fill=(205, 202, 200))
    else:
        # Visible high-contrast diagonal red crack / defect marker
        draw.line([(30, 32), (98, 96)], fill=(240, 10, 10), width=5)

    img = np.asarray(im, dtype=np.uint8).copy()
    # Mild unique texture per seed so different good images produce distinct JPEG bytes
    patch = rng.integers(0, 40, size=(12, 12, 3), dtype=np.uint8)
    img[4:16, 4:16] = np.clip(img[4:16, 4:16].astype(np.int16) + patch, 0, 255).astype(np.uint8)
    if add_torn_band:
        # Inject a sharp 4-row GigE horizontal packet-loss tear (large vertical diff spike)
        img[56:60, :, :] = 250
        img[57:59, :, :] = 5
    return img


def _build_folder_dataset(
    root: Path,
    *,
    good_per_color: int = 2,
    bad_per_color: int = 1,
    include_unseen: bool = True,
    add_torn_to_first: bool = False,
) -> Path:
    seed = 10
    first_written = False
    for color in ("blue", "black", "beige"):
        gdir = root / "good" / color
        gdir.mkdir(parents=True, exist_ok=True)
        for i in range(good_per_color):
            face = "open" if i % 2 == 0 else "closed"
            img = _make_block_image(
                color,
                defect=False,
                seed=seed,
                add_torn_band=(add_torn_to_first and not first_written),
            )
            first_written = True
            seed += 1
            _save_image(gdir / f"{color}_good_0{i + 1}_{face}.jpg", img)

        bdir = root / "bad" / color
        bdir.mkdir(parents=True, exist_ok=True)
        for i in range(bad_per_color):
            img = _make_block_image(color, defect=True, seed=seed)
            seed += 1
            _save_image(bdir / f"{color}_defect_9{i}_open_crack.jpg", img)

    if include_unseen:
        udir = root / "bad" / "blue" / "unseen_defect"
        udir.mkdir(parents=True, exist_ok=True)
        img = _make_block_image("blue", defect=True, seed=999)
        _save_image(udir / "blue_unseen_cut_open.jpg", img)

    return root


def _decode_data_url_to_rgb(data_url: str) -> np.ndarray:
    prefix = "data:image/jpeg;base64,"
    assert data_url.startswith(prefix)
    raw = base64.b64decode(data_url[len(prefix) :])
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _image_has_red_defect_line(rgb: np.ndarray) -> bool:
    # Our synthetic defect draws a bright red line (R~240, G~10, B~10)
    red_pixels = (rgb[..., 0] > 180) & (rgb[..., 1] < 80) & (rgb[..., 2] < 80)
    return int(np.count_nonzero(red_pixels)) > 15


class StubOpenAIServer:
    """Real local ThreadingHTTPServer speaking OpenAI /v1/chat/completions."""

    def __init__(
        self,
        responder: Callable[[dict[str, Any], dict[str, str], int], tuple[int, dict[str, Any] | str]],
    ) -> None:
        self.responder = responder
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> "StubOpenAIServer":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                body = json.loads(raw_body.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with outer._lock:
                    idx = len(outer.requests)
                    outer.requests.append({"path": self.path, "headers": hdrs, "body": body})
                status, resp_payload = outer.responder(body, hdrs, idx)
                if isinstance(resp_payload, str):
                    out_bytes = resp_payload.encode("utf-8")
                else:
                    out_bytes = json.dumps(resp_payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out_bytes)))
                self.end_headers()
                self.wfile.write(out_bytes)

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
    content = user_msg["content"]
    assert isinstance(content, list)
    return [part["image_url"]["url"] for part in content if part.get("type") == "image_url"]


def _extract_user_text(body: dict[str, Any]) -> str:
    user_msg = body["messages"][-1]
    return "\n".join(part["text"] for part in user_msg["content"] if part.get("type") == "text")


def _perfect_cosmos_responder(
    body: dict[str, Any],
    _headers: dict[str, str],
    _idx: int,
) -> tuple[int, dict[str, Any]]:
    """Responds accurately using the candidate image, emitting realistic <think>...</think> + JSON."""
    urls = _extract_image_urls(body)
    cand_rgb = _decode_data_url_to_rgb(urls[-1])
    is_defect = _image_has_red_defect_line(cand_rgb)
    if is_defect:
        content = (
            "<think>\nComparing candidate against intact reference: "
            "detected visible surface crack across the housing.\n</think>\n"
            '{"verdict": "defect", "confidence": 0.94, "defect_type": "crack", '
            '"reason": "Diagonal crack visible on candidate housing compared to intact reference."}'
        )
    else:
        content = (
            "<think>\nChecking screws, housing, and rail feet against reference; "
            "no structural deviation found (ignore {" + '"note": "lighting"' + "}).\n</think>\n"
            '{"verdict": "good", "confidence": 0.96, "defect_type": "none", '
            '"reason": "Candidate matches intact reference with both screws and housing intact."}'
        )
    return 200, {"choices": [{"message": {"role": "assistant", "content": content}}]}


# ---------------------------------------------------------------------------
# Unit tests: URL normalization, <think> + JSON parser, secret redaction
# ---------------------------------------------------------------------------
def test_cli_help_and_exit_code() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "eval_cosmos_gate.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    out = proc.stdout
    for flag in (
        "--base-url",
        "--mode",
        "--repair-torn-rows",
        "--manifest",
        "--ref-dir",
        "--output-json",
        "--output-md",
        "--strict",
        "--latency-cap-s",
    ):
        assert flag in out


def test_normalize_chat_url() -> None:
    assert gate.normalize_chat_url("http://localhost:8000") == "http://localhost:8000/v1/chat/completions"
    assert gate.normalize_chat_url("http://localhost:8000/v1") == "http://localhost:8000/v1/chat/completions"
    assert gate.normalize_chat_url("http://localhost:8000/v1/") == "http://localhost:8000/v1/chat/completions"
    assert (
        gate.normalize_chat_url("https://integrate.api.nvidia.com/v1")
        == "https://integrate.api.nvidia.com/v1/chat/completions"
    )
    assert (
        gate.normalize_chat_url("http://brev.local:8000/v1/chat/completions")
        == "http://brev.local:8000/v1/chat/completions"
    )


def test_parse_verdict_json_think_blocks_and_fences() -> None:
    # 1. <think> block with inner curly braces + clean JSON
    raw1 = (
        '<think>Inspecting block; note {"scratch": false} looks fine.</think>\n'
        '{"verdict": "good", "confidence": 0.92, "defect_type": "none", "reason": "Intact."}'
    )
    v, intact, conf, dtype, reason = gate.parse_verdict_json(raw1)
    assert (v, intact, conf, dtype, reason) == ("good", True, 0.92, "none", "Intact.")

    # 2. Uppercase <THINK> + fenced ```json block
    raw2 = (
        "<THINK>Missing right M3 screw in shaft.</THINK>\n"
        "```json\n"
        '{"verdict": "defect", "confidence": 0.88, "defect_type": "missing_screw", "reason": "Right screw absent"}\n'
        "```"
    )
    v2, intact2, conf2, dtype2, reason2 = gate.parse_verdict_json(raw2)
    assert (v2, intact2, conf2, dtype2) == ("defect", False, 0.88, "missing_screw")
    assert "Right screw" in reason2

    # 3. Compatibility with forgis.inspector boolean intact schema
    raw3 = '{"intact": true, "confidence": 0.91, "defect_reason": ""}'
    v3, intact3, conf3, dtype3, _ = gate.parse_verdict_json(raw3)
    assert (v3, intact3, conf3, dtype3) == ("good", True, 0.91, "none")

    # 4. Low-confidence "good" fails closed to "defect"
    raw4 = '{"verdict": "good", "confidence": 0.25, "defect_type": "none", "reason": "Glare"}'
    v4, intact4, conf4, dtype4, reason4 = gate.parse_verdict_json(raw4, min_confidence=0.5)
    assert (v4, intact4, conf4, dtype4) == ("defect", False, 0.25, "low_confidence")
    assert "fail-closed" in reason4

    # 5. Truncated <think> with no JSON raises ValueError (fail-closed)
    with pytest.raises(ValueError):
        gate.parse_verdict_json("<think>I am still thinking and hit max tokens...")

    # 6. Unknown verdict raises ValueError
    with pytest.raises(ValueError):
        gate.parse_verdict_json('{"verdict": "maybe", "confidence": 0.9, "defect_type": "none", "reason": "?"}')


# ---------------------------------------------------------------------------
# End-to-end tests with real local http.server OpenAI stub
# ---------------------------------------------------------------------------
def test_ref_compare_2_image_payload_loo_non_self_and_gate_pass(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=2, bad_per_color=1, include_unseen=True)
    out_json = tmp_path / "out" / "gate.json"
    out_md = tmp_path / "out" / "gate.md"

    with StubOpenAIServer(_perfect_cosmos_responder) as srv:
        rc = gate.main(
            [
                str(ds_dir),
                "--base-url",
                srv.base_url,
                "--model",
                "nvidia/Cosmos-Reason2-8B",
                "--mode",
                "ref-compare",
                "--output-json",
                str(out_json),
                "--output-md",
                str(out_md),
                "--strict",
            ]
        )

        assert rc == 0
        # 6 good + 3 bad + 1 unseen bad = 10 requests
        assert len(srv.requests) == 10
        for req in srv.requests:
            assert req["path"] == "/v1/chat/completions"
            assert req["body"]["model"] == "nvidia/Cosmos-Reason2-8B"
            urls = _extract_image_urls(req["body"])
            assert len(urls) == 2, "ref-compare must send 2 images (reference + candidate)"
            # Never identical bytes (LOO guarantees a good block is never paired with itself!)
            assert urls[0] != urls[1]
            # Reference image must never have a synthetic defect
            assert not _image_has_red_defect_line(_decode_data_url_to_rgb(urls[0]))
            user_text = _extract_user_text(req["body"])
            assert "INTACT REFERENCE" in user_text
            assert "CANDIDATE" in user_text

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["cosmos_has_vote"] is True
    assert report["gate_status"] == "PASS"
    assert report["summary"]["total_samples"] == 10
    assert report["summary"]["good_samples"] == 6
    assert report["summary"]["good_false_rejects"] == 0
    assert report["summary"]["bad_samples"] == 4
    assert report["summary"]["bad_caught"] == 4
    assert report["summary"]["bad_leaked"] == 0
    assert report["summary"]["defect_recall"] == 1.0
    assert report["summary"]["unseen_bad_samples"] == 1
    assert report["summary"]["unseen_defect_recall"] == 1.0
    assert report["summary"]["self_paired_references"] == 0
    assert report["latency_s"]["max"] < 3.0
    assert report["latency_s"]["p50"] >= 0.0
    assert report["latency_s"]["p95"] >= report["latency_s"]["p50"]

    for s in report["samples"]:
        assert s["reference_mode"] == "ref-compare"
        assert s["reference_path"] is not None
        assert Path(s["reference_path"]).resolve() != Path(s["path"]).resolve()

    md_text = out_md.read_text(encoding="utf-8")
    assert "PLAN.md §5.3" in md_text
    assert "cosmos_has_vote = true" in md_text
    assert "Confusion Table by Colour" in md_text
    assert "PIPELINE.md" in md_text
    assert "Cosmos Reason (creativity)" in md_text
    assert "yes (vote enabled)" in md_text


def test_single_mode_1_image_payload(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=1, bad_per_color=1, include_unseen=False)
    out_json = tmp_path / "single.json"

    with StubOpenAIServer(_perfect_cosmos_responder) as srv:
        rc = gate.main(
            [
                str(ds_dir),
                "--base-url",
                srv.base_url,
                "--mode",
                "single",
                "--output-json",
                str(out_json),
                "--strict",
            ]
        )
        assert rc == 0
        assert len(srv.requests) == 6
        for req in srv.requests:
            urls = _extract_image_urls(req["body"])
            assert len(urls) == 1

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["config"]["mode"] == "single"
    assert all(s["reference_path"] is None and s["reference_mode"] == "single" for s in report["samples"])


def test_ref_dir_explicit_references_never_self_pair(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=2, bad_per_color=1, include_unseen=False)
    ref_dir = tmp_path / "refs"
    for color in ("blue", "black", "beige"):
        (ref_dir / color).mkdir(parents=True, exist_ok=True)
        _save_image(ref_dir / color / f"golden_{color}_open.jpg", _make_block_image(color, defect=False, seed=777))

    out_json = tmp_path / "ref_dir.json"
    with StubOpenAIServer(_perfect_cosmos_responder) as srv:
        rc = gate.main(
            [
                str(ds_dir),
                "--ref-dir",
                str(ref_dir),
                "--base-url",
                srv.base_url,
                "--output-json",
                str(out_json),
                "--strict",
            ]
        )
        assert rc == 0

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["cosmos_has_vote"] is True
    for s in report["samples"]:
        assert str(ref_dir.resolve()) in s["reference_path"]
        assert f"golden_{s['color']}_open.jpg" in s["reference_path"]


def test_manifest_jsonl_with_unseen_defect_and_capture_labels(tmp_path: Path) -> None:
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    records = []
    seed = 1
    for color, label_color in (("blue", "blue"), ("black", "black"), ("beige", "beige")):
        for i in range(2):
            fname = f"{color}_good_{i}.png"
            _save_image(imgs / fname, _make_block_image(color, defect=False, seed=seed))
            seed += 1
            records.append({"file": f"imgs/{fname}", "label": f"{label_color}_good_0{i + 1}_open"})

    # Known defect + unseen_defect tagged sample (including grey->beige colour alias)
    _save_image(imgs / "black_bad.jpg", _make_block_image("black", defect=True, seed=50))
    records.append({"path": "imgs/black_bad.jpg", "color": "black", "label": "bad", "defect_type": "crack"})

    _save_image(imgs / "beige_unseen.jpg", _make_block_image("beige", defect=True, seed=51))
    records.append(
        {
            "path": "imgs/beige_unseen.jpg",
            "colour": "grey",
            "intact": False,
            "category": "unseen_defect",
            "defect_type": "busbar_cut",
        }
    )

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    out_json = tmp_path / "manifest_out.json"

    with StubOpenAIServer(_perfect_cosmos_responder) as srv:
        rc = gate.main(
            [
                "--manifest",
                str(manifest),
                "--base-url",
                srv.base_url,
                "--output-json",
                str(out_json),
                "--strict",
            ]
        )
        assert rc == 0

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["cosmos_has_vote"] is True
    assert report["summary"]["unseen_bad_samples"] == 1
    assert report["summary"]["unseen_defect_recall"] == 1.0
    assert report["by_color"]["beige"]["unseen_bad_total"] == 1


def test_gate_fail_on_beige_false_reject_and_strict_exit_code(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=2, bad_per_color=1, include_unseen=False)
    out_json = tmp_path / "beige_fail.json"
    out_md = tmp_path / "beige_fail.md"

    beige_good_seen = {"count": 0}

    def responder(body: dict[str, Any], hdrs: dict[str, str], idx: int) -> tuple[int, dict[str, Any]]:
        user_text = _extract_user_text(body)
        urls = _extract_image_urls(body)
        cand_rgb = _decode_data_url_to_rgb(urls[-1])
        is_defect = _image_has_red_defect_line(cand_rgb)
        if not is_defect and "beige" in user_text.lower() and beige_good_seen["count"] == 0:
            beige_good_seen["count"] += 1
            return 200, {
                "choices": [
                    {
                        "message": {
                            "content": '{"verdict":"defect","confidence":0.82,"defect_type":"glare_fp","reason":"False reject on beige."}'
                        }
                    }
                ]
            }
        return _perfect_cosmos_responder(body, hdrs, idx)

    with StubOpenAIServer(responder) as srv:
        # Without --strict: exits 0 even though gate fails
        rc_nonstrict = gate.main(
            [str(ds_dir), "--base-url", srv.base_url, "--output-json", str(out_json), "--output-md", str(out_md)]
        )
        assert rc_nonstrict == 0

        # Reset counter and re-run with --strict: must exit 1
        beige_good_seen["count"] = 0
        rc_strict = gate.main(
            [str(ds_dir), "--base-url", srv.base_url, "--output-json", str(out_json), "--strict"]
        )
        assert rc_strict == 1

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["cosmos_has_vote"] is False
    assert report["gate_status"] == "FAIL"
    crit = {c["name"]: c for c in report["criteria"]}
    assert crit["good_false_rejects"]["status"] == "FAIL"
    assert crit["false_reject_budget_beige"]["status"] == "FAIL"
    assert crit["false_reject_budget_black"]["status"] == "PASS"
    assert crit["false_reject_budget_blue"]["status"] == "PASS"
    assert "indirect (explainer only)" in out_md.read_text(encoding="utf-8")


def test_gate_fail_on_per_color_black_budget(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=3, bad_per_color=1, include_unseen=False)
    out_json = tmp_path / "black_budget.json"

    black_fp = {"count": 0}

    def responder(body: dict[str, Any], hdrs: dict[str, str], idx: int) -> tuple[int, dict[str, Any]]:
        user_text = _extract_user_text(body)
        cand_rgb = _decode_data_url_to_rgb(_extract_image_urls(body)[-1])
        if not _image_has_red_defect_line(cand_rgb) and "black" in user_text.lower() and black_fp["count"] < 2:
            black_fp["count"] += 1
            return 200, {
                "choices": [{"message": {"content": '{"verdict":"defect","confidence":0.8,"defect_type":"fp","reason":"fp"}'}}]
            }
        return _perfect_cosmos_responder(body, hdrs, idx)

    with StubOpenAIServer(responder) as srv:
        # Relax overall good FR to 5 so only the per-colour black budget (<= 1) trips!
        rc = gate.main(
            [
                str(ds_dir),
                "--base-url",
                srv.base_url,
                "--max-good-false-rejects",
                "5",
                "--output-json",
                str(out_json),
                "--strict",
            ]
        )
        assert rc == 1

    report = json.loads(out_json.read_text(encoding="utf-8"))
    crit = {c["name"]: c for c in report["criteria"]}
    assert crit["good_false_rejects"]["status"] == "PASS"
    assert crit["false_reject_budget_black"]["status"] == "FAIL"
    assert report["by_color"]["black"]["good_false_rejects"] == 2
    assert report["cosmos_has_vote"] is False


def test_gate_fail_on_slow_latency(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=2, bad_per_color=1, include_unseen=False)
    out_json = tmp_path / "slow.json"

    def slow_responder(body: dict[str, Any], hdrs: dict[str, str], idx: int) -> tuple[int, dict[str, Any]]:
        if idx == 1:
            time.sleep(0.08)
        return _perfect_cosmos_responder(body, hdrs, idx)

    with StubOpenAIServer(slow_responder) as srv:
        rc = gate.main(
            [
                str(ds_dir),
                "--base-url",
                srv.base_url,
                "--latency-cap-s",
                "0.04",
                "--output-json",
                str(out_json),
                "--strict",
            ]
        )
        assert rc == 1

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["cosmos_has_vote"] is False
    crit = {c["name"]: c for c in report["criteria"]}
    assert crit["latency_cap"]["status"] == "FAIL"
    assert report["latency_s"]["over_cap_count"] >= 1
    assert report["latency_s"]["max"] >= 0.04


def test_gate_fail_on_bad_defect_recall(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=2, bad_per_color=1, include_unseen=True)
    out_json = tmp_path / "recall_fail.json"

    leaked_once = {"done": False}

    def leaky_responder(body: dict[str, Any], hdrs: dict[str, str], idx: int) -> tuple[int, dict[str, Any]]:
        cand_rgb = _decode_data_url_to_rgb(_extract_image_urls(body)[-1])
        if _image_has_red_defect_line(cand_rgb) and not leaked_once["done"]:
            leaked_once["done"] = True
            return 200, {
                "choices": [{"message": {"content": '{"verdict":"good","confidence":0.95,"defect_type":"none","reason":"Missed defect"}'}}]
            }
        return _perfect_cosmos_responder(body, hdrs, idx)

    with StubOpenAIServer(leaky_responder) as srv:
        rc = gate.main(
            [str(ds_dir), "--base-url", srv.base_url, "--output-json", str(out_json), "--strict"]
        )
        assert rc == 1

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["cosmos_has_vote"] is False
    assert report["summary"]["bad_leaked"] == 1
    assert report["summary"]["defect_recall"] < 1.0
    crit = {c["name"]: c for c in report["criteria"]}
    assert crit["defect_recall"]["status"] == "FAIL"


def test_fail_closed_on_http_500_and_malformed_json(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=2, bad_per_color=1, include_unseen=False)
    out_json = tmp_path / "errors.json"

    def flaky_responder(body: dict[str, Any], hdrs: dict[str, str], idx: int) -> tuple[int, dict[str, Any]]:
        if idx == 0:
            return 500, {"error": "internal server error"}
        if idx == 1:
            return 200, {"choices": [{"message": {"content": "<think>truncated without json"}}]}
        return _perfect_cosmos_responder(body, hdrs, idx)

    with StubOpenAIServer(flaky_responder) as srv:
        rc = gate.main(
            [str(ds_dir), "--base-url", srv.base_url, "--output-json", str(out_json), "--strict"]
        )
        assert rc == 1

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["cosmos_has_vote"] is False
    assert report["summary"]["api_errors"] == 1
    assert report["summary"]["parse_errors"] == 1
    # Both failed closed -> pred_verdict == "defect", pred_intact == False, confidence == 0.0
    s0, s1 = report["samples"][0], report["samples"][1]
    assert s0["pred_verdict"] == "defect" and s0["pred_intact"] is False and s0["confidence"] == 0.0
    assert s1["pred_verdict"] == "defect" and s1["pred_intact"] is False and s1["confidence"] == 0.0
    crit = {c["name"]: c for c in report["criteria"]}
    assert crit["endpoint_reliability"]["status"] == "FAIL"


def test_repair_torn_rows_prestep(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(
        tmp_path / "ds",
        good_per_color=2,
        bad_per_color=1,
        include_unseen=False,
        add_torn_to_first=True,
    )
    out_json = tmp_path / "repaired.json"

    with StubOpenAIServer(_perfect_cosmos_responder) as srv:
        rc = gate.main(
            [
                str(ds_dir),
                "--base-url",
                srv.base_url,
                "--repair-torn-rows",
                "--output-json",
                str(out_json),
                "--strict",
            ]
        )
        assert rc == 0

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["config"]["repair_torn_rows"] is True
    assert report["summary"]["torn_rows_detected_total"] > 0
    assert report["summary"]["torn_rows_repaired_total"] > 0


def test_strict_secret_redaction_everywhere(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret_primary = "nvapi-super-secret-cosmos-token-9999"
    secret_backup = "nvapi-backup-nvidia-token-8888"
    monkeypatch.setenv("COSMOS_REASON_API_KEY", secret_primary)
    monkeypatch.setenv("NVIDIA_API_KEY", secret_backup)

    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=2, bad_per_color=1, include_unseen=False)
    out_json = tmp_path / "redacted.json"
    out_md = tmp_path / "redacted.md"

    def echoing_responder(body: dict[str, Any], hdrs: dict[str, str], idx: int) -> tuple[int, dict[str, Any]]:
        if idx == 0:
            # Deliberately echo secrets into reason to prove redaction scrubs even server-echoed tokens
            return 200, {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "verdict": "good",
                                    "confidence": 0.95,
                                    "defect_type": "none",
                                    "reason": f"Checked with Authorization: Bearer {secret_primary} and {secret_backup}",
                                }
                            )
                        }
                    }
                ]
            }
        return _perfect_cosmos_responder(body, hdrs, idx)

    with StubOpenAIServer(echoing_responder) as srv:
        url_with_query_secret = f"{srv.base_url}/chat/completions?api_key=querySecretXYZ123"
        rc = gate.main(
            [
                str(ds_dir),
                "--base-url",
                url_with_query_secret,
                "--output-json",
                str(out_json),
                "--output-md",
                str(out_md),
            ]
        )
        assert rc == 0
        # Verify the real Bearer header WAS transmitted on the wire
        assert srv.requests[0]["headers"].get("authorization") == f"Bearer {secret_primary}"

    captured = capsys.readouterr()
    json_text = out_json.read_text(encoding="utf-8")
    md_text = out_md.read_text(encoding="utf-8")

    for surface in (captured.out, captured.err, json_text, md_text):
        assert secret_primary not in surface
        assert secret_backup not in surface
        assert "querySecretXYZ123" not in surface
        assert "Bearer nvapi-" not in surface

    assert "[REDACTED]" in json_text
    report = json.loads(json_text)
    assert report["config"]["api_key_configured"] is True
    assert "[REDACTED]" in report["config"]["base_url"]


def test_nvidia_api_key_env_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COSMOS_REASON_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-fallback-key-123456")

    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=1, bad_per_color=0, include_unseen=False)
    out_json = tmp_path / "fallback.json"

    with StubOpenAIServer(_perfect_cosmos_responder) as srv:
        rc = gate.main([str(ds_dir), "--base-url", srv.base_url, "--mode", "single", "--output-json", str(out_json)])
        assert rc == 0
        assert srv.requests[0]["headers"].get("authorization") == "Bearer nvapi-fallback-key-123456"

    assert "nvapi-fallback-key-123456" not in out_json.read_text(encoding="utf-8")


def test_capture_blocks_labels_jsonl_directory_autodetect_and_env_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matches scripts/eval_inspector.py data/blocks (labels.jsonl) layout and COSMOS_REASON_URL/MODEL env."""
    cap_dir = tmp_path / "capture_blocks"
    cap_dir.mkdir()
    records = []
    seed = 100
    for color in ("blue", "black", "beige"):
        for idx, face in enumerate(("open", "closed"), start=1):
            fname = f"{seed:03d}_{color}_good_0{idx}_{face}.jpg"
            _save_image(cap_dir / fname, _make_block_image(color, defect=False, seed=seed))
            records.append({"file": fname, "label": f"{color}_good_0{idx}_{face}"})
            seed += 1
        dfname = f"{seed:03d}_{color}_defect_99_open_crack.jpg"
        _save_image(cap_dir / dfname, _make_block_image(color, defect=True, seed=seed))
        records.append({"file": dfname, "label": f"{color}_defect_99_open_crack"})
        seed += 1
    (cap_dir / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    out_json = tmp_path / "capture_out.json"
    with StubOpenAIServer(_perfect_cosmos_responder) as srv:
        monkeypatch.setenv("COSMOS_REASON_URL", srv.base_url)
        monkeypatch.setenv("COSMOS_REASON_MODEL", "nvidia/Cosmos-Reason2-2B")
        rc = gate.main([str(cap_dir), "--output-json", str(out_json), "--strict"])
        assert rc == 0
        assert srv.requests[0]["body"]["model"] == "nvidia/Cosmos-Reason2-2B"

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["cosmos_has_vote"] is True
    assert report["summary"]["total_samples"] == 9
    assert report["summary"]["self_paired_references"] == 0
    assert set(report["by_face"].keys()) == {"open", "closed"}


def test_unseen_defect_leak_fails_unseen_recall_criterion(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=2, bad_per_color=1, include_unseen=True)
    out_json = tmp_path / "unseen_fail.json"

    # Leak specifically the unseen_defect image (seed 999 -> placed in bad/blue/unseen_defect/)
    def leak_unseen_responder(body: dict[str, Any], hdrs: dict[str, str], idx: int) -> tuple[int, dict[str, Any]]:
        # Load dataset order: good (6), bad known (3), bad unseen (last = idx 9)
        if idx == 9:
            return 200, {
                "choices": [{"message": {"content": '{"verdict":"good","confidence":0.9,"defect_type":"none","reason":"missed unseen"}'}}]
            }
        return _perfect_cosmos_responder(body, hdrs, idx)

    with StubOpenAIServer(leak_unseen_responder) as srv:
        rc = gate.main([str(ds_dir), "--base-url", srv.base_url, "--output-json", str(out_json), "--strict"])
        assert rc == 1

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["cosmos_has_vote"] is False
    crit = {c["name"]: c for c in report["criteria"]}
    assert crit["unseen_defect_recall"]["status"] == "FAIL"
    assert report["summary"]["unseen_defect_recall"] == 0.0


def test_ref_dir_overlapping_good_dir_never_self_pairs(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=2, bad_per_color=0, include_unseen=False)
    samples = gate.load_dataset(dataset_dir=ds_dir)
    refs = gate.load_reference_dir(ds_dir / "good")
    for s in samples:
        chosen = gate.select_reference(s, good_pool=samples, ref_pool=refs)
        assert chosen is not None
        assert chosen.color == s.color
        assert chosen.path.resolve() != s.path.resolve()


def test_timeout_fails_closed(tmp_path: Path) -> None:
    ds_dir = _build_folder_dataset(tmp_path / "ds", good_per_color=1, bad_per_color=0, include_unseen=False)
    out_json = tmp_path / "timeout.json"

    def hang_once(body: dict[str, Any], hdrs: dict[str, str], idx: int) -> tuple[int, dict[str, Any]]:
        if idx == 0:
            time.sleep(0.25)
        return _perfect_cosmos_responder(body, hdrs, idx)

    with StubOpenAIServer(hang_once) as srv:
        rc = gate.main(
            [
                str(ds_dir),
                "--base-url",
                srv.base_url,
                "--mode",
                "single",
                "--timeout",
                "0.05",
                "--output-json",
                str(out_json),
                "--strict",
            ]
        )
        assert rc == 1

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["cosmos_has_vote"] is False
    s0 = report["samples"][0]
    assert s0["pred_verdict"] == "defect"
    assert s0["pred_intact"] is False
    assert s0["confidence"] == 0.0
    assert s0["defect_type"] == "timeout"
    assert report["summary"]["api_errors"] >= 1


def test_require_full_coverage_flag_and_inspector_torn_row_hook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Verify --require-full-coverage enforces >= 26 good views (13 blocks x 2 faces) incl. beige
    ds_small = _build_folder_dataset(tmp_path / "small", good_per_color=2, bad_per_color=1, include_unseen=False)
    out_small = tmp_path / "small_cov.json"
    with StubOpenAIServer(_perfect_cosmos_responder) as srv:
        rc = gate.main(
            [
                str(ds_small),
                "--base-url",
                srv.base_url,
                "--require-full-coverage",
                "--output-json",
                str(out_small),
                "--strict",
            ]
        )
        assert rc == 1
    rep_small = json.loads(out_small.read_text(encoding="utf-8"))
    crit = {c["name"]: c for c in rep_small["criteria"]}
    assert crit["plan_5_3_coverage"]["status"] == "FAIL"

    # 2. Verify forgis.inspector.detect_torn_rows & repair_torn_rows hooks are called directly when available
    called = {"detect": 0, "repair": 0}

    def fake_detect(bgr: np.ndarray) -> np.ndarray:
        called["detect"] += 1
        m = np.zeros(bgr.shape[0], dtype=bool)
        m[10:12] = True
        return m

    def fake_repair(bgr: np.ndarray, max_band_rows: int = 32) -> tuple[np.ndarray, int]:
        called["repair"] += 1
        return bgr, 2

    monkeypatch.setattr(gate, "detect_torn_rows", fake_detect)
    monkeypatch.setattr(gate, "repair_torn_rows", fake_repair)
    img_path = tmp_path / "torn_hook.jpg"
    _save_image(img_path, _make_block_image("blue", defect=False, seed=1))
    _, det, rep = gate.prepare_image_jpeg(img_path, repair_tears=True)
    assert called == {"detect": 1, "repair": 1}
    assert (det, rep) == (2, 2)

