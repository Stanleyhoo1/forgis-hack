"""Tests for the Brev helpers scripts/flora_prefetch.py and scripts/groot_smoke.py, without a GPU or downloads.

    python -m unittest tests.test_brev_helpers
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODELS = {
    "tempseg": {"repo": "nvidia/Flora-TempSeg", "revision": "a" * 40, "sha256": "x", "repo_env": "FLORA_TEMPSEG_REPO"},
    "captioner": {"repo": "nvidia/Flora-Captioner", "revision": "b" * 40, "repo_env": "FLORA_CAPTIONER_REPO"},
    "tempseg_base": {"repo": "Qwen/Qwen3.5-9B", "revision": "c" * 40},
}


class TestFloraPrefetch(unittest.TestCase):
    def setUp(self) -> None:
        self.fp = load("flora_prefetch")
        self.tmp = tempfile.TemporaryDirectory()
        self.flora = Path(self.tmp.name) / "Flora"
        (self.flora / "captioner" / "batch_utils").mkdir(parents=True)
        (self.flora / "captioner" / "batch_utils" / "models.json").write_text(json.dumps(MODELS))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_annotation_matches_flora_snapshot_calls(self) -> None:
        cache = Path(self.tmp.name) / "flora_cache"
        with mock.patch.dict(os.environ, {"FLORA_MODEL_CACHE": str(cache)}, clear=False):
            os.environ.pop("FLORA_TEMPSEG_REPO", None)
            os.environ.pop("FLORA_CAPTIONER_REPO", None)
            plan = self.fp.downloads("annotation", self.flora)
        self.assertEqual([d["repo_id"] for d in plan], ["nvidia/Flora-TempSeg", "nvidia/Flora-Captioner", "Qwen/Qwen3.5-9B"])
        self.assertEqual([d["revision"] for d in plan], ["a" * 40, "b" * 40, "c" * 40])
        self.assertEqual(plan[0]["local_dir"], str(cache / "tempseg"))
        self.assertEqual(plan[1]["local_dir"], str(cache / "captioner"))
        self.assertNotIn("local_dir", plan[2])  # the base model goes to the HF cache, as in Flora
        self.assertIn("model-*.safetensors", plan[0]["allow_patterns"])
        self.assertEqual(plan[2]["allow_patterns"], ["*.safetensors", "*.json", "*.jinja"])

    def test_repo_env_override_and_default_cache(self) -> None:
        env = {"FLORA_CAPTIONER_REPO": "me/my-captioner"}
        with mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop("FLORA_MODEL_CACHE", None)
            plan = self.fp.downloads("annotation", self.flora)
        self.assertEqual(plan[1]["repo_id"], "me/my-captioner")
        self.assertEqual(plan[0]["local_dir"], str(Path.home() / ".cache" / "flora" / "models" / "tempseg"))

    def test_rewarder_is_what_pipeline_sh_loads(self) -> None:
        self.assertEqual(self.fp.downloads("rewarder", self.flora), [{"repo_id": "nvidia/Flora-Rewarder", "revision": None}])
        pipeline = (REPO / "scripts" / "pipeline.sh").read_text()
        self.assertIn("--model nvidia/Flora-Rewarder", pipeline)

    def test_main_downloads_with_token_but_never_prints_it(self) -> None:
        calls = []
        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = lambda **kw: calls.append(kw) or "/fake/path"
        out = io.StringIO()
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub}), \
                mock.patch.dict(os.environ, {"HF_TOKEN": "hf_secret_never_printed"}, clear=False), redirect_stdout(out):
            rc = self.fp.main(["annotation", str(self.flora)])
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(c["token"] == "hf_secret_never_printed" for c in calls))
        self.assertNotIn("hf_secret_never_printed", out.getvalue())

    def test_dry_run_downloads_nothing_and_bad_dir_fails(self) -> None:
        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = mock.Mock()
        with mock.patch.dict(sys.modules, {"huggingface_hub": hub}), redirect_stdout(io.StringIO()):
            self.assertEqual(self.fp.main(["rewarder", str(self.flora), "--dry-run"]), 0)
            self.assertEqual(self.fp.main(["annotation", str(Path(self.tmp.name) / "nope")]), 1)
        hub.snapshot_download.assert_not_called()


STUBS = {
    "torch/__init__.py": """
        class _Cuda:
            @staticmethod
            def is_available():
                import os
                return os.environ.get("FAKE_CUDA") == "1"
            @staticmethod
            def get_device_capability(i):
                return (12, 0)
            @staticmethod
            def get_device_name(i):
                return "NVIDIA RTX PRO 6000 Blackwell Server Edition"
        cuda = _Cuda()
        __version__ = "2.9.0+cu128"
        class version:
            cuda = "12.8"
        """,
    "tyro/__init__.py": "def cli(x):\n    return x\n",
    "gr00t/__init__.py": "",
    "gr00t/configs/__init__.py": "",
    "gr00t/configs/data/__init__.py": "",
    "gr00t/configs/data/embodiment_configs.py": """
        MODALITY_CONFIGS = {}
        def register_modality_config(config, embodiment_tag):
            assert embodiment_tag.value not in MODALITY_CONFIGS
            MODALITY_CONFIGS[embodiment_tag.value] = config
        """,
    "gr00t/data/__init__.py": "",
    "gr00t/data/embodiment_tags.py": """
        import enum
        class EmbodimentTag(enum.Enum):
            NEW_EMBODIMENT = "new_embodiment"
        """,
    "gr00t/data/types.py": """
        import enum
        class ActionRepresentation(enum.Enum):
            RELATIVE = "relative"
            ABSOLUTE = "absolute"
        class ActionType(enum.Enum):
            NON_EEF = "non_eef"
        class ActionFormat(enum.Enum):
            DEFAULT = "default"
        class ActionConfig:
            def __init__(self, **kw):
                self.kw = kw
        class ModalityConfig:
            def __init__(self, **kw):
                self.kw = kw
        """,
    "gr00t/eval/__init__.py": "",
    "gr00t/eval/run_gr00t_server.py": """
        class PolicyServer:
            def __init__(self, policy, **kw):
                self.policy = policy
        class ServerConfig:
            pass
        def main(config):
            pass
        """,
}


def have(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


@unittest.skipUnless(have("numpy", "msgpack", "msgpack_numpy", "zmq") and (have("cv2") or have("PIL")),
                     "needs forgis.groot_client's deps (numpy, msgpack, msgpack-numpy, pyzmq, cv2 or Pillow)")
class TestGrootSmoke(unittest.TestCase):
    """scripts/groot_smoke.py against stub torch / tyro / gr00t packages shaped like Isaac-GR00T main's."""

    def run_smoke(self, fake_cuda: bool, drop: str | None = None) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as tmp:
            for rel, body in STUBS.items():
                if drop and rel == drop:
                    body = ""
                path = Path(tmp) / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(textwrap.dedent(body))
            env = dict(os.environ, PYTHONPATH=tmp, FAKE_CUDA="1" if fake_cuda else "0")
            return subprocess.run([sys.executable, str(REPO / "scripts" / "groot_smoke.py")], env=env, text=True,
                                  capture_output=True, check=False)

    def test_ok(self) -> None:
        res = self.run_smoke(fake_cuda=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("GR00T smoke OK", res.stdout)
        self.assertIn("sm_120", res.stdout)

    def test_no_gpu_fails(self) -> None:
        res = self.run_smoke(fake_cuda=False)
        self.assertEqual(res.returncode, 1)
        self.assertIn("cannot see a GPU", res.stderr)

    def test_missing_server_api_fails_with_step(self) -> None:
        res = self.run_smoke(fake_cuda=True, drop="gr00t/eval/run_gr00t_server.py")
        self.assertEqual(res.returncode, 1)
        self.assertIn("GR00T smoke FAILED at scripts/groot_server.py imports", res.stderr)


if __name__ == "__main__":
    unittest.main()
