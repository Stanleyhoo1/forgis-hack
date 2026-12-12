"""Download Flora's weights before pipeline.sh step 3 first needs them (PLAN.md 7.3), to where Flora's own code looks.

Run each part with its own Flora venv (setup_brev.sh --only flora-weights runs both):
    $FLORA_DIR/.venv-rewarder/bin/python scripts/flora_prefetch.py rewarder $FLORA_DIR      # ~56 GB
    $FLORA_DIR/.venv-annotation/bin/python scripts/flora_prefetch.py annotation $FLORA_DIR  # ~130 GB
    ... --dry-run   prints what it would fetch, downloads nothing

rewarder:   nvidia/Flora-Rewarder into the Hugging Face cache ($HF_HOME), as pipeline.sh's
            `python -m rewarder.batch_utils.terminal_reward --model nvidia/Flora-Rewarder` fetches it.
annotation: Flora-TempSeg and Flora-Captioner at the revisions pinned in captioner/batch_utils/models.json into
            $FLORA_MODEL_CACHE/<kind> (Flora's default ~/.cache/flora/models), and TempSeg's base model into $HF_HOME,
            with the same snapshot_download calls as Flora's captioner/batch_utils/models.py. Anything this misses,
            Flora fetches itself on first use.
Files already downloaded are skipped, so it is safe to re-run or resume. Uses HF_TOKEN if set and never prints it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REWARDER_REPO = "nvidia/Flora-Rewarder"  # pipeline.sh step 3 passes --model nvidia/Flora-Rewarder
# Flora's captioner/batch_utils/models.py snapshot(kind) and the TempSeg base download in Model.load()
ANNOTATION_PATTERNS = [
    "adapter_config.json", "adapter_model.safetensors", "config.json", "generation_config.json",
    "model.safetensors.index.json", "model-*.safetensors", "processor_config.json", "tokenizer.json",
    "tokenizer_config.json", "chat_template.jinja", "README.md", "MODEL_PROVENANCE.json", "SOURCE_MANIFEST.sha256",
]
BASE_PATTERNS = ["*.safetensors", "*.json", "*.jinja"]


def model_cache() -> Path:
    """Flora's MODEL_CACHE (captioner/batch_utils/config.py)."""
    return Path(os.environ.get("FLORA_MODEL_CACHE", Path.home() / ".cache" / "flora" / "models"))


def downloads(part: str, flora: Path) -> list[dict]:
    """The snapshot_download keyword arguments for one part ("rewarder" or "annotation")."""
    if part == "rewarder":
        return [{"repo_id": REWARDER_REPO, "revision": None}]
    models_json = flora / "captioner" / "batch_utils" / "models.json"
    if not models_json.is_file():
        raise FileNotFoundError(f"{models_json} not found: is {flora} an NVlabs/Flora checkout?")
    models = json.loads(models_json.read_text())
    out = []
    for kind in ("tempseg", "captioner"):
        spec = models[kind]
        repo = os.environ.get(spec.get("repo_env", ""), spec["repo"])  # as Flora: $FLORA_TEMPSEG_REPO etc. override
        out.append({"repo_id": repo, "revision": spec["revision"], "allow_patterns": ANNOTATION_PATTERNS,
                    "local_dir": str(model_cache() / kind)})
    base = models["tempseg_base"]
    out.append({"repo_id": base["repo"], "revision": base["revision"], "allow_patterns": BASE_PATTERNS})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("rewarder", "annotation"))
    parser.add_argument("flora_dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="print the downloads, fetch nothing")
    args = parser.parse_args(argv)
    try:
        plan = downloads(args.part, args.flora_dir.expanduser())
    except (OSError, KeyError, ValueError) as e:
        print(f"flora_prefetch: {e}", file=sys.stderr)
        return 1
    for kwargs in plan:
        where = kwargs.get("local_dir") or f"HF cache ({os.environ.get('HF_HOME', '~/.cache/huggingface')})"
        print(f"{args.part}: {kwargs['repo_id']}@{(kwargs['revision'] or 'main')[:12]} -> {where}", flush=True)
    if args.dry_run:
        return 0
    from huggingface_hub import snapshot_download

    for kwargs in plan:
        path = snapshot_download(**kwargs, token=os.environ.get("HF_TOKEN") or None)
        print(f"{args.part}: done {kwargs['repo_id']} ({path})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
