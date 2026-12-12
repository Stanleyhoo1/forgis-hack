#!/usr/bin/env bash
# Install NVIDIA Cosmos-Transfer2.5 (2B, distilled edge) on a Brev RTX PRO 6000 for scripts/transfer_hook.py and
# scripts/transfer_bench.sh. Separate from scripts/setup_brev.sh (which does not install Transfer); run that first
# for the repo venv, uv and ffmpeg, then this. Idempotent. Never prints or stores tokens.
#
#   source "$DATA_ROOT/brev_env.sh"        # optional: setup_brev.sh's paths (DATA_ROOT, HF_HOME, UV_CACHE_DIR)
#   export HF_TOKEN=...                     # a Hugging Face read token (or `hf auth login` once); never commit it
#   scripts/setup_transfer.sh [--dry-run] [--check] [--no-download] [--smoke]
#   source "$DATA_ROOT/transfer_env.sh"     # COSMOS_DIR, HF_HOME, ... for the hook and the bench
#
# Steps (upstream: https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/main/docs/setup.md):
#   1 checks: Linux x86-64, glibc >= 2.35, NVIDIA driver (>= 570.124.06 for --extra cu128), >= 65.4 GB GPU memory
#     (docs/inference.md), free disk at DATA_ROOT
#   2 apt: git-lfs ffmpeg libx11-dev curl (only the missing ones); uv (astral installer) if missing
#   3 clone github.com/nvidia-cosmos/cosmos-transfer2.5 at COSMOS_REF into COSMOS_DIR (LFS assets skipped except
#     assets/robot_example), then `uv python install && uv sync --extra=$COSMOS_CUDA` (cu128; cu130 needs a CUDA 13
#     driver)
#   4 import torch + cosmos_transfer2, GPU arch in torch's arch list, `examples/inference.py --help` lists edge/distilled
#   5 Hugging Face: a token is present; the gated repos (licence click-through on the model pages) are accessible:
#     nvidia/Cosmos-Transfer2.5-2B, nvidia/Cosmos-Predict2.5-2B (its tokenizer.pth is the VAE), nvidia/Cosmos-Guardrail1
#   6 download (unless --no-download), through upstream's own checkpoint registry, so the timed run doesn't:
#     distilled edge 4.7 GB, Cosmos-Reason1-7B text encoder ~16.6 GB, Wan2.1 VAE 0.5 GB, guardrails ~7 GB + Qwen3Guard
#     1.5 GB + SigLIP 3.5 GB (about 34 GB in all)
#   7 --smoke: one real 93-frame inference on an ffmpeg test pattern (proves the install end to end, ~2-5 min)
#   8 write $DATA_ROOT/transfer_env.sh (non-secret paths)
#
# Env: DATA_ROOT ($HOME), COSMOS_DIR ($DATA_ROOT/cosmos-transfer2.5), COSMOS_REF (2ff49d0..., the commit the hook's
# flags were checked against), COSMOS_CUDA (cu128), HF_HOME ($DATA_ROOT/cache/huggingface), UV_CACHE_DIR,
# TRANSFER_MODEL (edge/distilled; "edge" also fetches the 35-step base edge model), TRANSFER_GUARDRAILS (1; 0 skips
# the guardrail download), MIN_FREE_GB (80).
set -euo pipefail

DRY_RUN=0 CHECK_ONLY=0 DOWNLOAD=1 SMOKE=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --check) CHECK_ONLY=1 ;;
    --no-download) DOWNLOAD=0 ;;
    --smoke) SMOKE=1 ;;
    -h|--help) sed -n '/^set -euo/q; 2,$p' "$0"; exit 0 ;;
    *) echo "unknown option $arg (see --help)" >&2; exit 2 ;;
  esac
done

REPO=$(cd "$(dirname "$0")/.." && pwd)
DATA_ROOT=${DATA_ROOT:-$HOME}; DATA_ROOT=${DATA_ROOT%/}
COSMOS_DIR=${COSMOS_DIR:-$DATA_ROOT/cosmos-transfer2.5}
COSMOS_URL=${COSMOS_URL:-https://github.com/nvidia-cosmos/cosmos-transfer2.5.git}
COSMOS_REF=${COSMOS_REF:-2ff49d0717af02057ae79bc75c00fbff9da1b4e7}
COSMOS_CUDA=${COSMOS_CUDA:-cu128}
TRANSFER_MODEL=${TRANSFER_MODEL:-edge/distilled}
TRANSFER_GUARDRAILS=${TRANSFER_GUARDRAILS:-1}
MIN_FREE_GB=${MIN_FREE_GB:-80}
export HF_HOME=${HF_HOME:-$DATA_ROOT/cache/huggingface}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$DATA_ROOT/cache/uv}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$DATA_ROOT/cache/pip}
export PATH="$HOME/.local/bin:$PATH"  # uv and uvx (upstream downloads checkpoints with `uvx hf download`)
ENV_FILE=${TRANSFER_ENV_FILE:-$DATA_ROOT/transfer_env.sh}
COSMOS_PY="$COSMOS_DIR/.venv/bin/python"
PROBLEMS=0

info() { printf '[INFO] %s\n' "$*"; }
ok()   { printf '[OK]   %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*" >&2; }
bad()  { printf '[ERR]  %s\n' "$*" >&2; PROBLEMS=$((PROBLEMS + 1)); }
run()  { if [ "$DRY_RUN" = 1 ]; then printf '[dry-run] %s\n' "$*"; else "$@"; fi; }
in_cosmos() { if [ "$DRY_RUN" = 1 ]; then printf '[dry-run] (cd %s && %s)\n' "$COSMOS_DIR" "$*"; else (cd "$COSMOS_DIR" && "$@"); fi; }
sudo_() { if [ "$(id -u)" = 0 ]; then run "$@"; else run sudo "$@"; fi; }
version_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }

# ------------------------------------------------------------------------------------------------ 1 checks
info "DATA_ROOT=$DATA_ROOT COSMOS_DIR=$COSMOS_DIR COSMOS_REF=${COSMOS_REF:0:12} COSMOS_CUDA=$COSMOS_CUDA HF_HOME=$HF_HOME"
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] && ok "Linux x86-64" || bad "upstream supports Linux x86-64 (this is $(uname -s)-$(uname -m))"
# (no `| head` under pipefail: the writer can die of SIGPIPE and fail the line; awk reads everything)
glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}' || true)
[ -n "$glibc" ] || glibc=$(ldd --version 2>/dev/null | awk 'NR == 1 {print $NF}' || true)
version_ge "${glibc:-0}" 2.35 && ok "glibc $glibc" || bad "glibc ${glibc:-unknown} < 2.35 (upstream needs Ubuntu >= 22.04)"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk 'NR == 1 {gsub(/ /, ""); print}')
  cuda=$(nvidia-smi | grep -oE 'CUDA (UMD )?Version: [0-9.]+' | awk 'NR == 1 {print $NF}' || true)
  while IFS=, read -r idx name total used; do
    free=$(( ${total// /} - ${used// /} ))
    if [ "$free" -ge 66970 ]; then ok "GPU $idx:$name, ${free// /} MiB free"
    else warn "GPU $idx:$name has only $free MiB free; Cosmos-Transfer2.5-2B needs 65.4 GB (is something training or serving on it?)"; fi
  done < <(nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits)
  if [ "$COSMOS_CUDA" = cu128 ] && ! version_ge "$driver" 570.124.06; then
    bad "driver $driver < 570.124.06 (CUDA 12.8.1); update the driver or use another instance"
  else ok "NVIDIA driver $driver (CUDA $cuda)"; fi
  if [ "$COSMOS_CUDA" = cu130 ] && [ "${cuda:-0}" != "" ] && [ "${cuda%%.*}" -lt 13 ] 2>/dev/null; then
    bad "COSMOS_CUDA=cu130 but the driver is CUDA $cuda"
  fi
else
  bad "nvidia-smi does not work: no NVIDIA GPU/driver here"
fi
probe=$DATA_ROOT; while [ ! -e "$probe" ] && [ "$probe" != / ]; do probe=$(dirname "$probe"); done
free_gb=$(df -Pk "$probe" 2>/dev/null | awk 'NR==2 {print int($4 / 1048576)}')
[ "${free_gb:-0}" -ge "$MIN_FREE_GB" ] && ok "$free_gb GB free at $DATA_ROOT" \
  || warn "$free_gb GB free at $DATA_ROOT (< $MIN_FREE_GB GB: venv ~15 GB + weights ~30 GB + clips); set DATA_ROOT to the big disk"

# ------------------------------------------------------------------------------------------------ 2-3 install
if [ "$CHECK_ONLY" = 0 ]; then
  missing=()
  for pair in git-lfs:git-lfs ffmpeg:ffmpeg curl:curl; do command -v "${pair%%:*}" >/dev/null 2>&1 || missing+=("${pair#*:}"); done
  dpkg -s libx11-dev >/dev/null 2>&1 || missing+=(libx11-dev)
  if [ "${#missing[@]}" -gt 0 ]; then
    if command -v apt-get >/dev/null 2>&1; then sudo_ apt-get update && sudo_ apt-get install -y "${missing[@]}"
    else warn "install ${missing[*]} (no apt-get here)"; fi
  fi
  command -v uv >/dev/null 2>&1 || run bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
  run mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$PIP_CACHE_DIR"
  if [ -d "$COSMOS_DIR/.git" ]; then
    in_cosmos git fetch --quiet origin
  else
    run env GIT_LFS_SKIP_SMUDGE=1 git clone --quiet "$COSMOS_URL" "$COSMOS_DIR"
  fi
  in_cosmos env GIT_LFS_SKIP_SMUDGE=1 git checkout --quiet "$COSMOS_REF"
  in_cosmos git lfs pull --include "assets/robot_example/**" || warn "git lfs pull of assets/robot_example failed (only upstream's own example needs it)"
  in_cosmos uv python install
  in_cosmos uv sync --extra="$COSMOS_CUDA"
fi

# ------------------------------------------------------------------------------------------------ 4 venv checks
if [ "$DRY_RUN" = 1 ]; then
  info "[dry-run] would check torch/cosmos_transfer2 imports, the GPU arch and 'examples/inference.py --help'"
elif [ -x "$COSMOS_PY" ]; then
  if (cd "$COSMOS_DIR" && "$COSMOS_PY" - <<'PY'
import torch, cosmos_transfer2  # noqa: F401
ok = torch.cuda.is_available()
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), cuda available: {ok}")
if ok:
    major, minor = torch.cuda.get_device_capability(0)
    arch, archs = f"sm_{major}{minor}", torch.cuda.get_arch_list()
    print(f"GPU 0: {torch.cuda.get_device_name(0)} ({arch}); torch built for {' '.join(archs)}")
    if arch not in archs and f"compute_{major}{minor}" not in archs:
        raise SystemExit(f"this torch has no kernels for {arch}: try COSMOS_CUDA=cu130 or upstream's docker/nightly.Dockerfile")
else:
    raise SystemExit("torch sees no GPU")
PY
  ); then ok "cosmos venv imports and sees the GPU"; else bad "cosmos venv check failed (above)"; fi
  if (cd "$COSMOS_DIR" && COSMOS_EXPERIMENTAL_CHECKPOINTS=1 COLUMNS=200 "$COSMOS_PY" examples/inference.py --help 2>&1) | grep -q 'edge/distilled'; then
    ok "examples/inference.py accepts --model=edge/distilled (with COSMOS_EXPERIMENTAL_CHECKPOINTS=1)"
  else bad "examples/inference.py --help does not list edge/distilled"; fi
else
  bad "no $COSMOS_PY (run without --check first)"
fi

# ------------------------------------------------------------------------------------------------ 5 Hugging Face
GATED="nvidia/Cosmos-Transfer2.5-2B nvidia/Cosmos-Predict2.5-2B"
[ "$TRANSFER_GUARDRAILS" != 0 ] && GATED="$GATED nvidia/Cosmos-Guardrail1"
if [ -n "${HF_TOKEN:-}" ] || [ -s "$HF_HOME/token" ] || [ -s "$HOME/.cache/huggingface/token" ]; then
  ok "a Hugging Face token is set (not shown)"
else
  bad "no Hugging Face token: export HF_TOKEN=<read token> or run 'uvx hf auth login' (token from https://huggingface.co/settings/tokens)"
fi
if [ "$DRY_RUN" = 0 ] && [ -x "$COSMOS_PY" ]; then
  # shellcheck disable=SC2086
  if "$COSMOS_PY" - $GATED <<'PY'
import sys
try:
    from huggingface_hub import auth_check
except ImportError:  # older huggingface_hub: fetching any file of a gated repo needs the same access
    from huggingface_hub import hf_hub_download

    def auth_check(repo):
        hf_hub_download(repo, ".gitattributes")
failed = []
for repo in sys.argv[1:]:
    try:
        auth_check(repo)
        print(f"[OK]   access to {repo}")
    except Exception as e:  # GatedRepoError, RepositoryNotFoundError, HTTP errors
        failed.append(repo)
        print(f"[ERR]  no access to {repo} ({type(e).__name__}): log in at https://huggingface.co/{repo} and accept "
              "the NVIDIA Open Model License with the same account as the token", file=sys.stderr)
sys.exit(1 if failed else 0)
PY
  then :; else PROBLEMS=$((PROBLEMS + 1)); fi
fi

# ------------------------------------------------------------------------------------------------ 6 download
if [ "$DOWNLOAD" = 1 ] && [ "$CHECK_ONLY" = 0 ]; then
  case "$TRANSFER_MODEL" in
    edge/distilled) UUIDS="41f07f13-f2e4-4e34-ba4c-86f595acbc20" ;;  # nvidia/Cosmos-Transfer2.5-2B/distilled/edge
    edge) UUIDS="61f5694b-0ad5-4ecd-8ad7-c8545627d125" ;;            # .../general/edge (35 steps)
    *) UUIDS=""; warn "TRANSFER_MODEL=$TRANSFER_MODEL: its weights download on first use" ;;
  esac
  # Wan2.1 VAE (Cosmos-Predict2.5-2B tokenizer.pth) and the Cosmos-Reason1-7B text encoder ("reason1p1_7B")
  UUIDS="$UUIDS 685afcaa-4de2-42fe-b7b9-69f7a2dee4d8 cb3e3ffa-7b08-4c34-822d-61c7aa31a14f"
  if [ "$DRY_RUN" = 1 ]; then
    info "[dry-run] would download checkpoints $UUIDS (and the guardrails: $TRANSFER_GUARDRAILS) into $HF_HOME"
  elif (cd "$COSMOS_DIR" && COSMOS_EXPERIMENTAL_CHECKPOINTS=1 GUARD="$TRANSFER_GUARDRAILS" "$COSMOS_PY" - $UUIDS <<'PY'
import os, sys, time
import cosmos_transfer2.config  # noqa: F401  registers upstream's checkpoints
from cosmos_transfer2._src.imaginaire.utils.checkpoint_db import download_checkpoint
for uuid in sys.argv[1:]:
    t = time.time()
    print(f"[OK]   {uuid} -> {download_checkpoint(uuid)} ({time.time() - t:.0f} s)", flush=True)
if os.environ.get("GUARD") != "0":
    from cosmos_transfer2._src.imaginaire.auxiliary.guardrail.common.core import GUARDRAIL1_CHECKPOINT
    from huggingface_hub import snapshot_download
    print(f"[OK]   guardrails -> {GUARDRAIL1_CHECKPOINT.download()}", flush=True)
    print(f"[OK]   Qwen/Qwen3Guard-Gen-0.6B -> {snapshot_download('Qwen/Qwen3Guard-Gen-0.6B')}", flush=True)
    # the video guardrail's SigLIP encoder (guardrail/video_content_safety_filter/vision_encoder.py), 3.5 GB
    siglip = snapshot_download("google/siglip-so400m-patch14-384", allow_patterns=["*.json", "*.safetensors", "*.model"])
    print(f"[OK]   google/siglip-so400m-patch14-384 -> {siglip}", flush=True)
PY
  ); then ok "weights in $HF_HOME"; else bad "weight download failed (licence not accepted? disk full?)"; fi
fi

# ------------------------------------------------------------------------------------------------ 7 smoke
if [ "$SMOKE" = 1 ] && [ "$DRY_RUN" = 1 ]; then
  info "[dry-run] would run one 93-frame edge/distilled inference on an ffmpeg test pattern in $DATA_ROOT/transfer_smoke"
elif [ "$SMOKE" = 1 ]; then
  SMOKE_DIR="$DATA_ROOT/transfer_smoke"
  run mkdir -p "$SMOKE_DIR"
  run ffmpeg -nostdin -loglevel error -y -f lavfi -i testsrc2=size=1024x768:rate=15 -frames:v 93 -pix_fmt yuv420p "$SMOKE_DIR/clip.mp4"
  [ "$DRY_RUN" = 1 ] || printf '{"name": "smoke", "prompt": "A robot gripper above a workbench with small blue, black and beige plastic blocks, bright factory light.", "video_path": "%s", "num_steps": 4, "edge": {"control_weight": 1.0}}\n' "$SMOKE_DIR/clip.mp4" > "$SMOKE_DIR/spec.jsonl"
  GUARD_FLAG=(); [ "$TRANSFER_GUARDRAILS" = 0 ] && GUARD_FLAG=(--disable-guardrails)
  start=$(date +%s)
  if in_cosmos env COSMOS_EXPERIMENTAL_CHECKPOINTS=1 "$COSMOS_PY" examples/inference.py -i "$SMOKE_DIR/spec.jsonl" \
       -o "$SMOKE_DIR/out" --model=edge/distilled "${GUARD_FLAG[@]}" > "$SMOKE_DIR/log.txt" 2>&1 \
     && { [ "$DRY_RUN" = 1 ] || [ -s "$SMOKE_DIR/out/smoke.mp4" ]; }; then
    ok "smoke: $SMOKE_DIR/out/smoke.mp4 in $(( $(date +%s) - start )) s (log $SMOKE_DIR/log.txt)"
  else
    bad "smoke inference failed: tail $SMOKE_DIR/log.txt"
  fi
fi

# ------------------------------------------------------------------------------------------------ 8 env file
if [ "$DRY_RUN" = 0 ] && [ "$CHECK_ONLY" = 0 ]; then
  cat > "$ENV_FILE" <<EOF
# Generated by scripts/setup_transfer.sh (non-secret paths only; never put tokens here).
export COSMOS_DIR=$(printf '%q' "$COSMOS_DIR")
export HF_HOME=$(printf '%q' "$HF_HOME")
export UV_CACHE_DIR=$(printf '%q' "$UV_CACHE_DIR")
export PATH="\$HOME/.local/bin:\$PATH"
EOF
  ok "wrote $ENV_FILE (source it before scripts/transfer_bench.sh or pipeline.sh)"
fi

if [ "$PROBLEMS" -gt 0 ]; then
  bad "$PROBLEMS problem(s) above"
  exit 1
fi
if [ "$DRY_RUN" = 1 ]; then ok "dry run done (nothing installed)"; exit 0; fi
ok "Cosmos Transfer ready: source $ENV_FILE; then scripts/transfer_bench.sh <dataset or work dir> --n 5"
