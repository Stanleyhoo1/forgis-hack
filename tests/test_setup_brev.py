"""Contract and dry-run tests for scripts/setup_brev.sh.

Runnable with either:
    pytest tests/test_setup_brev.py
    python3 -m unittest -v tests/test_setup_brev.py
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "setup_brev.sh"


def run_setup(args: list[str], env_overrides: dict[str, str | None] | None = None) -> subprocess.CompletedProcess[str]:
    """Run scripts/setup_brev.sh with a clean, deterministic environment."""
    env = os.environ.copy()
    for key in (
        "DATA_ROOT",
        "GR00T_DIR",
        "GROOT_DIR",
        "FLORA_DIR",
        "HF_HOME",
        "UV_CACHE_DIR",
        "PIP_CACHE_DIR",
        "REPO_VENV",
        "REASON2_VENV",
        "REASON2_GPU_MEM_UTIL",
        "BREV_ENV_FILE",
        "WITH_REASON2",
        "HF_TOKEN",
        "GROOT_API_TOKEN",
        "MIN_FREE_GB",
    ):
        env.pop(key, None)
    if env_overrides:
        for key, value in env_overrides.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=str(REPO),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


class TestSetupBrev(unittest.TestCase):
    def test_bash_syntax_and_executable(self) -> None:
        self.assertTrue(SCRIPT.is_file(), f"missing {SCRIPT}")
        self.assertTrue(os.access(SCRIPT, os.X_OK), f"{SCRIPT} must be executable (chmod +x)")
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("#!/usr/bin/env bash\n"), "must use #!/usr/bin/env bash")
        self.assertIn("set -euo pipefail", text)

        res = subprocess.run(["bash", "-n", str(SCRIPT)], text=True, capture_output=True, check=False)
        self.assertEqual(res.returncode, 0, f"bash -n failed:\n{res.stderr}")

    def test_no_hardcoded_secrets(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        secret_patterns = [
            r"hf_[A-Za-z0-9]{10,}",
            r"ghp_[A-Za-z0-9]{10,}",
            r"AIza[0-9A-Za-z_-]{20,}",
            r"BEGIN [A-Z ]*PRIVATE KEY",
            r"(?m)^\s*(?:export\s+)?HF_TOKEN=['\"]?[^<$\s'\"]{8,}",
            r"(?m)^\s*(?:export\s+)?GROOT_API_TOKEN=['\"]?[^<$\s'\"]{8,}",
            r"(?m)^\s*(?:export\s+)?DISCORD_BOT_TOKEN=['\"]?[^<$\s'\"]{8,}",
            r"(?m)^\s*(?:export\s+)?CELL_TOKEN=['\"]?[^<$\s'\"]{8,}",
        ]
        for pattern in secret_patterns:
            self.assertIsNone(re.search(pattern, text), f"potential secret matched pattern: {pattern}")

    def test_help_flag(self) -> None:
        for flag in ("--help", "-h"):
            res = run_setup([flag])
            self.assertEqual(res.returncode, 0, res.stderr)
            for token in (
                "--dry-run",
                "--check",
                "--only",
                "--with-reason2",
                "--skip-reason2",
                "base,repo,groot,flora,reason2",
                "DATA_ROOT",
                "GR00T_DIR",
                "FLORA_DIR",
                "HF_HOME",
                "UV_CACHE_DIR",
                "REASON2_GPU_MEM_UTIL",
                "transformers>=4.57.0",
            ):
                self.assertIn(token, res.stdout, f"{flag} output missing {token!r}")

    def test_dry_run_default_no_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp) / "new_volume"
            res = run_setup(["--dry-run"], env_overrides={"DATA_ROOT": str(data_root)})
            self.assertEqual(res.returncode, 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}")
            # Dry-run must never mutate the filesystem.
            self.assertFalse(data_root.exists(), "--dry-run must not create DATA_ROOT")
            self.assertEqual(list(Path(tmp).iterdir()), [], "--dry-run created unexpected files")

            out = res.stdout
            self.assertIn("==> Component: base", out)
            self.assertIn("==> Component: repo", out)
            self.assertIn("==> Component: groot", out)
            self.assertIn("==> Component: flora", out)
            self.assertNotIn("==> Component: reason2", out)
            self.assertIn("[skip] reason2", out)

            # Summary must include actionable pipeline.sh, groot_server.py, and Reason 2 commands.
            self.assertIn('SKIP=6 bash scripts/pipeline.sh "$DATA_ROOT/work"', out)
            self.assertIn("scripts/groot_server.py", out)
            self.assertIn("config/groot/ur12e_config.py", out)
            self.assertIn("nvidia/Cosmos-Reason2-8B", out)
            self.assertIn("vllm", out)
            self.assertIn('--gpu-memory-utilization "0.45"', out)

    def test_env_var_overrides_honored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp) / "disk"
            flora_dir = Path(tmp) / "custom_flora"
            groot_dir = Path(tmp) / "custom_groot"
            hf_home = Path(tmp) / "custom_hf"
            uv_cache = Path(tmp) / "custom_uv"

            res = run_setup(
                ["--dry-run"],
                env_overrides={
                    "DATA_ROOT": str(data_root),
                    "FLORA_DIR": str(flora_dir),
                    "GR00T_DIR": str(groot_dir),
                    "HF_HOME": str(hf_home),
                    "UV_CACHE_DIR": str(uv_cache),
                },
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            out = res.stdout
            self.assertIn(f"DATA_ROOT             = {data_root}", out)
            self.assertIn(f"GR00T_DIR             = {groot_dir}", out)
            self.assertIn(f"FLORA_DIR             = {flora_dir}", out)
            self.assertIn(f"FLORA_REWARDER_VENV   = {flora_dir}/.venv-rewarder", out)
            self.assertIn(f"FLORA_ANNOTATION_VENV = {flora_dir}/.venv-annotation", out)
            self.assertIn(f"HF_HOME               = {hf_home}", out)
            self.assertIn(f"UV_CACHE_DIR          = {uv_cache}", out)
            self.assertIn(f'export GR00T_DIR="{groot_dir}"', out)
            self.assertIn(f'export FLORA_DIR="{flora_dir}"', out)
            self.assertIn(f'export DATA_ROOT="{data_root}"', out)
            self.assertIn(f'export HF_HOME="{hf_home}"', out)
            self.assertIn(f'export UV_CACHE_DIR="{uv_cache}"', out)
            self.assertFalse(data_root.exists())
            self.assertFalse(flora_dir.exists())
            self.assertFalse(groot_dir.exists())

    def test_groot_dir_alias_and_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            alias_groot = Path(tmp) / "alias_groot"
            res = run_setup(
                ["--dry-run", "--only", "groot"],
                env_overrides={"DATA_ROOT": tmp, "GROOT_DIR": str(alias_groot)},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"GR00T_DIR             = {alias_groot}", res.stdout)
            self.assertIn(f'export GR00T_DIR="{alias_groot}"', res.stdout)

            # When both GR00T_DIR and GROOT_DIR are set and differ, canonical GR00T_DIR wins with a warning.
            canon_groot = Path(tmp) / "canon_groot"
            res2 = run_setup(
                ["--dry-run", "--only", "groot"],
                env_overrides={
                    "DATA_ROOT": tmp,
                    "GR00T_DIR": str(canon_groot),
                    "GROOT_DIR": str(alias_groot),
                },
            )
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertIn(f"GR00T_DIR             = {canon_groot}", res2.stdout)
            self.assertIn("Both GR00T_DIR", res2.stderr)

    def test_only_component_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Flora only: must create separate .venv-annotation & .venv-rewarder with exact official Flora steps.
            res_flora = run_setup(["--dry-run", "--only", "flora"], env_overrides={"DATA_ROOT": tmp})
            self.assertEqual(res_flora.returncode, 0, res_flora.stderr)
            out = res_flora.stdout
            self.assertIn("==> Component: flora", out)
            self.assertNotIn("==> Component: base", out)
            self.assertNotIn("==> Component: repo", out)
            self.assertNotIn("==> Component: groot", out)
            self.assertNotIn("==> Component: reason2", out)
            self.assertIn("https://github.com/NVlabs/Flora.git", out)
            self.assertIn(".venv-annotation", out)
            self.assertIn(".venv-rewarder", out)
            self.assertIn("torch==2.11.0", out)
            self.assertIn("torchvision==0.26.0", out)
            self.assertIn("https://download.pytorch.org/whl/cu128", out)
            self.assertIn("captioner/batch_utils/requirements.txt", out)
            self.assertIn("rewarder/batch_utils/requirements.txt", out)

            # GR00T only (using --only= form): must clone --recurse-submodules and uv sync --python 3.12.
            res_groot = run_setup(["--dry-run", "--only=groot"], env_overrides={"DATA_ROOT": tmp})
            self.assertEqual(res_groot.returncode, 0, res_groot.stderr)
            out_g = res_groot.stdout
            self.assertIn("==> Component: groot", out_g)
            self.assertNotIn("==> Component: flora", out_g)
            self.assertNotIn("==> Component: base", out_g)
            self.assertNotIn("==> Component: repo", out_g)
            self.assertIn("git clone --recurse-submodules https://github.com/NVIDIA/Isaac-GR00T.git", out_g)
            self.assertIn("uv sync --python 3.12", out_g)
            self.assertIn("import cv2", out_g)
            self.assertIn("from PIL import Image", out_g)

            # Reason 2 only: isolated vLLM venv with transformers>=4.57.0 and custom GPU memory util.
            res_r2 = run_setup(
                ["--dry-run", "--only", "reason2"],
                env_overrides={"DATA_ROOT": tmp, "REASON2_GPU_MEM_UTIL": "0.35"},
            )
            self.assertEqual(res_r2.returncode, 0, res_r2.stderr)
            out_r2 = res_r2.stdout
            self.assertIn("==> Component: reason2", out_r2)
            self.assertNotIn("==> Component: groot", out_r2)
            self.assertNotIn("==> Component: flora", out_r2)
            self.assertIn(".venv-reason2", out_r2)
            self.assertIn("vllm", out_r2)
            self.assertIn("transformers", out_r2)
            self.assertIn("4.57.0", out_r2)
            self.assertIn("--torch-backend=auto", out_r2)
            self.assertIn('--gpu-memory-utilization "0.35"', out_r2)

            # Multi-component CSV: base,repo
            res_br = run_setup(["--dry-run", "--only", "base,repo"], env_overrides={"DATA_ROOT": tmp})
            self.assertEqual(res_br.returncode, 0, res_br.stderr)
            self.assertIn("==> Component: base", res_br.stdout)
            self.assertIn("==> Component: repo", res_br.stdout)
            self.assertNotIn("==> Component: groot", res_br.stdout)
            self.assertNotIn("==> Component: flora", res_br.stdout)
            for pkg in ("mcap", "mcap-ros2-support", "numpy", "pandas", "pyarrow", "pillow", "pyzmq", "msgpack", "msgpack-numpy"):
                self.assertIn(pkg, res_br.stdout)

    def test_with_and_skip_reason2_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res_with = run_setup(["--dry-run", "--with-reason2"], env_overrides={"DATA_ROOT": tmp})
            self.assertEqual(res_with.returncode, 0, res_with.stderr)
            self.assertIn("==> Component: reason2", res_with.stdout)

            res_skip = run_setup(
                ["--dry-run", "--skip-reason2"],
                env_overrides={"DATA_ROOT": tmp, "WITH_REASON2": "1"},
            )
            self.assertEqual(res_skip.returncode, 0, res_skip.stderr)
            self.assertNotIn("==> Component: reason2", res_skip.stdout)
            self.assertIn("[skip] reason2", res_skip.stdout)

            res_only_skip = run_setup(
                ["--dry-run", "--only", "reason2", "--skip-reason2"],
                env_overrides={"DATA_ROOT": tmp},
            )
            self.assertEqual(res_only_skip.returncode, 0, res_only_skip.stderr)
            self.assertNotIn("==> Component: reason2", res_only_skip.stdout)

    def test_invalid_arguments_fail_cleanly(self) -> None:
        for bad_args in (["--not-a-flag"], ["--only"], ["--only="], ["--dry-run", "--only", "nonexistent"]):
            res = run_setup(bad_args)
            self.assertNotEqual(res.returncode, 0, f"expected failure for args={bad_args}")
            self.assertIn("[ERR]", res.stderr)

    def test_dirty_git_repo_never_clobbered_and_non_git_dir_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            groot_dir = Path(tmp) / "Isaac-GR00T"
            flora_dir = Path(tmp) / "Flora"
            for repo_dir in (groot_dir, flora_dir):
                repo_dir.mkdir()
                subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
                (repo_dir / "local_edit.txt").write_text("uncommitted work\n", encoding="utf-8")

            res = run_setup(
                ["--dry-run", "--only", "groot,flora"],
                env_overrides={
                    "DATA_ROOT": tmp,
                    "GR00T_DIR": str(groot_dir),
                    "FLORA_DIR": str(flora_dir),
                },
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("has uncommitted local edits", res.stderr)
            self.assertNotIn("git clone", res.stdout)
            self.assertNotIn("pull --ff-only", res.stdout)
            self.assertNotIn("submodule update", res.stdout)

            # A clean git repo on a branch should fast-forward pull (and update submodules for GR00T).
            clean_groot = Path(tmp) / "Clean-GR00T"
            clean_groot.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=str(clean_groot), check=True)
            res_clean = run_setup(
                ["--dry-run", "--only", "groot"],
                env_overrides={"DATA_ROOT": tmp, "GR00T_DIR": str(clean_groot)},
            )
            self.assertEqual(res_clean.returncode, 0, res_clean.stderr)
            self.assertIn("pull --ff-only", res_clean.stdout)
            self.assertIn("submodule update --init --recursive", res_clean.stdout)

            # A git worktree (where .git is a regular file, not a directory) must be recognized as a git repo.
            wt_base = Path(tmp) / "wt_origin"
            wt_base.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=str(wt_base), check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(wt_base), check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=str(wt_base), check=True)
            (wt_base / "README.md").write_text("hi\n", encoding="utf-8")
            subprocess.run(["git", "add", "README.md"], cwd=str(wt_base), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(wt_base), check=True)
            wt_flora = Path(tmp) / "wt_flora"
            subprocess.run(["git", "worktree", "add", "-q", "-b", "wt-branch", str(wt_flora)], cwd=str(wt_base), check=True)
            self.assertTrue((wt_flora / ".git").is_file(), "worktree .git must be a file")
            res_wt = run_setup(
                ["--dry-run", "--only", "flora"],
                env_overrides={"DATA_ROOT": tmp, "FLORA_DIR": str(wt_flora)},
            )
            self.assertEqual(res_wt.returncode, 0, res_wt.stderr)
            self.assertNotIn("not a git repository", res_wt.stderr)
            self.assertIn("pull --ff-only", res_wt.stdout)

            # A non-empty non-git directory must fail cleanly rather than being overwritten.
            bad_flora = Path(tmp) / "not_a_repo"
            bad_flora.mkdir()
            (bad_flora / "stray.txt").write_text("keep me\n", encoding="utf-8")
            res_bad = run_setup(
                ["--dry-run", "--only", "flora"],
                env_overrides={"DATA_ROOT": tmp, "FLORA_DIR": str(bad_flora)},
            )
            self.assertNotEqual(res_bad.returncode, 0)
            self.assertIn("not a git repository", res_bad.stderr)
            self.assertTrue((bad_flora / "stray.txt").is_file())

    def test_pr1_pipeline_and_pr3_server_contract_tokens(self) -> None:
        """Verify all critical env vars, venv paths, and CLI expectations from PR #1 & PR #3."""
        text = SCRIPT.read_text(encoding="utf-8")
        required_contract_tokens = [
            "GR00T_DIR",
            "FLORA_DIR",
            ".venv-rewarder",
            ".venv-annotation",
            "GCS_SRC",
            "SKILLS_SRC",
            "BASE_MODEL",
            "nvidia/GR00T-N1.7-3B",
            "SERVER_PORT",
            "5555",
            "GROOT_API_TOKEN",
            "HF_HOME",
            "UV_CACHE_DIR",
            "SKIP=6",
            "scripts/pipeline.sh",
            "scripts/train_groot.sh",
            "scripts/groot_server.py",
            "forgis/groot_client.py",
            "config/groot/ur12e_config.py",
            "NEW_EMBODIMENT",
            "gcloud storage rsync",
            "rewarder/batch_utils/requirements.txt",
            "captioner/batch_utils/requirements.txt",
            "rewarder/batch_utils/terminal_reward.py",
            "captioner/infer.py",
            "nvidia/Cosmos-Reason2-8B",
            "transformers>=4.57.0",
            "--gpu-memory-utilization",
            "--reasoning-parser qwen3",
        ]
        for token in required_contract_tokens:
            self.assertIn(token, text, f"setup_brev.sh missing PR #1/#3/official contract token: {token!r}")

    def test_check_mode_reports_cleanly_and_never_leaks_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_hf = "hf_SUPERSECRET_SHOULD_NEVER_PRINT_12345"
            fake_api = "api_SUPERSECRET_SHOULD_NEVER_PRINT_67890"
            res = run_setup(
                ["--check"],
                env_overrides={
                    "DATA_ROOT": tmp,
                    "REPO_VENV": str(Path(tmp) / "missing_repo_venv"),
                    "HF_TOKEN": fake_hf,
                    "GROOT_API_TOKEN": fake_api,
                },
            )
            combined = res.stdout + "\n" + res.stderr
            self.assertNotEqual(res.returncode, 0, "--check should fail when GR00T/Flora/venv are absent")
            self.assertIn("Summary:", res.stdout)
            self.assertIn("GR00T_DIR missing", combined)
            self.assertIn("Flora rewarder venv missing", combined)
            self.assertIn("Flora annotation venv missing", combined)
            self.assertIn("groot_server.py", combined)
            self.assertIn("Hugging Face auth detected", combined)
            self.assertIn("GROOT_API_TOKEN is set", combined)
            # Secrets must NEVER be echoed in stdout or stderr.
            self.assertNotIn(fake_hf, combined)
            self.assertNotIn(fake_api, combined)

    def test_check_mode_positive_paths_with_mocked_tools_and_venvs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "bin"
            fake_bin.mkdir()

            def make_exe(path: Path, body: str) -> None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
                path.chmod(0o755)

            make_exe(fake_bin / "nvidia-smi", 'if [[ "$*" == *"nounits"* ]]; then echo "98304"; else echo "NVIDIA RTX PRO 6000, 98304 MiB, 570.124"; fi')
            make_exe(fake_bin / "nvcc", 'echo "Cuda compilation tools, release 12.8"')
            make_exe(fake_bin / "uv", 'if [ "$1" = "--version" ]; then echo "uv 0.8.5"; else exit 0; fi')
            make_exe(fake_bin / "ffmpeg", 'echo "ffmpeg version 6.1.1"')
            make_exe(fake_bin / "git-lfs", 'echo "git-lfs/3.5.1"')
            make_exe(fake_bin / "gcloud", 'if [ "$1" = "--version" ]; then echo "Google Cloud SDK 500.0.0"; elif [ "$1" = "auth" ]; then echo "sa@example.iam.gserviceaccount.com"; fi')
            make_exe(fake_bin / "gsutil", 'echo "gsutil version: 5.30"')

            groot_dir = root / "Isaac-GR00T"
            (groot_dir / "gr00t" / "experiment").mkdir(parents=True)
            (groot_dir / "gr00t" / "experiment" / "launch_finetune.py").write_text("# stub\n", encoding="utf-8")

            flora_dir = root / "Flora"
            (flora_dir / "captioner").mkdir(parents=True)
            (flora_dir / "captioner" / "infer.py").write_text("# stub\n", encoding="utf-8")
            (flora_dir / "rewarder" / "batch_utils").mkdir(parents=True)
            (flora_dir / "rewarder" / "batch_utils" / "terminal_reward.py").write_text("# stub\n", encoding="utf-8")
            make_exe(flora_dir / ".venv-rewarder" / "bin" / "python", "exit 0")
            make_exe(flora_dir / ".venv-annotation" / "bin" / "python", "exit 0")

            repo_venv = root / "repo_venv"
            make_exe(repo_venv / "bin" / "python", "exit 0")

            reason2_venv = root / ".venv-reason2"
            make_exe(reason2_venv / "bin" / "vllm", "exit 0")

            res = run_setup(
                ["--check", "--with-reason2"],
                env_overrides={
                    "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                    "DATA_ROOT": str(root),
                    "MIN_FREE_GB": "0",
                    "GR00T_DIR": str(groot_dir),
                    "FLORA_DIR": str(flora_dir),
                    "REPO_VENV": str(repo_venv),
                    "REASON2_VENV": str(reason2_venv),
                    "HF_TOKEN": "hf_mock_token_not_printed",
                    "GROOT_API_TOKEN": "mock_api_token_not_printed",
                },
            )
            out = res.stdout
            self.assertIn("[OK]   GPU detected: NVIDIA RTX PRO 6000", out)
            self.assertIn("[OK]   uv: uv 0.8.5", out)
            self.assertIn("[OK]   ffmpeg: ffmpeg version 6.1.1", out)
            self.assertIn("[OK]   gcloud: Google Cloud SDK 500.0.0", out)
            self.assertIn("[OK]   GR00T_DIR checkout present", out)
            self.assertIn("[OK]   GR00T_DIR uv environment imports gr00t", out)
            self.assertIn("[OK]   GR00T_DIR uv environment imports groot_server.py deps (tyro, zmq, msgpack, msgpack_numpy, cv2/PIL)", out)
            self.assertIn("[OK]   FLORA_DIR checkout present", out)
            self.assertIn("[OK]   Flora rewarder venv ready", out)
            self.assertIn("[OK]   Flora annotation venv ready", out)
            self.assertIn("[OK]   Repo Python deps OK", out)
            self.assertIn("[OK]   Optional Cosmos-Reason2-8B vLLM venv ready", out)
            self.assertIn("[OK]   Hugging Face auth detected", out)
            self.assertIn("[OK]   GROOT_API_TOKEN is set", out)
            self.assertIn("[OK]   Active gcloud account configured", out)
            self.assertNotIn("hf_mock_token_not_printed", out + res.stderr)
            self.assertNotIn("mock_api_token_not_printed", out + res.stderr)

    def test_old_uv_version_warns_in_base_and_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            uv_stub = fake_bin / "uv"
            uv_stub.write_text('#!/usr/bin/env bash\nif [ "$1" = "--version" ]; then echo "uv 0.7.12"; else exit 0; fi\n', encoding="utf-8")
            uv_stub.chmod(0o755)

            env_ov = {
                "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                "DATA_ROOT": str(root),
            }
            res_base = run_setup(["--dry-run", "--only", "base"], env_overrides=env_ov)
            self.assertEqual(res_base.returncode, 0, res_base.stderr)
            self.assertIn("uv 0.7.12 is older than 0.8.4", res_base.stderr)
            self.assertIn("uv self update", res_base.stderr)

            res_check = run_setup(["--check"], env_overrides=env_ov)
            self.assertIn("uv 0.7.12 < 0.8.4", res_check.stderr)
            self.assertIn("uv self update", res_check.stderr)

    def test_check_warns_when_groot_jpeg_decoders_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            # uv stub succeeds for gr00t/msgpack_numpy checks, fails for cv2 and PIL checks.
            uv_stub = fake_bin / "uv"
            uv_stub.write_text(
                '#!/usr/bin/env bash\n'
                'if [ "$1" = "--version" ]; then echo "uv 0.8.5"; exit 0; fi\n'
                'if [[ "$*" == *"import cv2"* ]] || [[ "$*" == *"from PIL import Image"* ]]; then exit 1; fi\n'
                'exit 0\n',
                encoding="utf-8",
            )
            uv_stub.chmod(0o755)
            groot_dir = root / "Isaac-GR00T"
            (groot_dir / "gr00t" / "experiment").mkdir(parents=True)
            (groot_dir / "gr00t" / "experiment" / "launch_finetune.py").write_text("# stub\n", encoding="utf-8")

            res = run_setup(
                ["--check"],
                env_overrides={
                    "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                    "DATA_ROOT": str(root),
                    "GR00T_DIR": str(groot_dir),
                },
            )
            self.assertIn("[OK]   GR00T_DIR uv environment imports gr00t", res.stdout)
            self.assertIn("cv2/PIL", res.stderr)


if __name__ == "__main__":
    unittest.main()
