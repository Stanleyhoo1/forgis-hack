#!/usr/bin/env bash
# Brev RTX PRO 6000 (96 GB) environment bootstrap for Forgis x NVIDIA Physical AI Hackathon.
#
# Prepares everything required by:
#   - PR #1: scripts/pipeline.sh, scripts/train_groot.sh, scripts/mcap_to_lerobot.py, scripts/flora_steps.py
#   - PR #3: scripts/groot_server.py, forgis/groot_client.py
#   - Official NVlabs/Flora (.venv-annotation and .venv-rewarder kept strictly separate) and, on request,
#     its weights (~186 GB: --only flora-weights)
#   - Official NVIDIA/Isaac-GR00T (uv sync --python 3.12), checked with scripts/groot_smoke.py
#   - Optional nvidia/Cosmos-Reason2-8B vLLM serving venv (strictly isolated)
#
# Usage:
#   bash scripts/setup_brev.sh [OPTIONS]
#   bash scripts/setup_brev.sh --dry-run
#   bash scripts/setup_brev.sh --persist-env          # install, and source the env helper from ~/.bashrc
#   bash scripts/setup_brev.sh --only flora-weights   # the Flora download (hours; run it in tmux or nohup)
#   bash scripts/setup_brev.sh --check                # "Summary: 0 failure(s)" means ready
#
# Safe to re-run: finished steps are skipped and existing Isaac-GR00T / Flora checkouts stay at their commit
# unless --update is given. Never stores or prints secrets: export HF_TOKEN / GROOT_API_TOKEN in your shell
# (e.g. from a chmod-600 file outside the repo) before running pipeline.sh / groot_server.py / vllm serve.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"

# ---------------------------------------------------------------------------
# Logging helpers (POSIX / bash 3.2+ safe)
# ---------------------------------------------------------------------------
log_info()  { printf '[INFO] %s\n' "$*"; }
log_ok()    { printf '[OK]   %s\n' "$*"; }
log_warn()  { printf '[WARN] %s\n' "$*" >&2; }
log_error() { printf '[ERR]  %s\n' "$*" >&2; }
log_step()  { printf '\n==> %s\n' "$*"; }

# ---------------------------------------------------------------------------
# Disk / mount inspection (read-only, macOS + Linux portable)
# ---------------------------------------------------------------------------
free_kb_for_path() {
  local target="$1"
  local probe="$target"
  while [ ! -e "$probe" ] && [ "$probe" != "/" ] && [ "$probe" != "." ]; do
    probe="$(dirname "$probe")"
  done
  df -Pk "$probe" 2>/dev/null | awk 'NR==2 {print $4}'
}

free_gb_for_path() {
  local kb
  kb="$(free_kb_for_path "$1")"
  if [ -z "$kb" ]; then
    printf '0'
    return 0
  fi
  awk -v k="$kb" 'BEGIN { printf "%d", int(k / 1048576) }'
}

strip_trailing_slash() {
  local p="$1"
  if [ "$p" = "/" ]; then
    printf '/'
  else
    printf '%s' "${p%/}"
  fi
}

# Return 0 if semantic version $1 < $2 (major.minor.patch), else 1.
version_lt() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    na = split(a, va, "."); nb = split(b, vb, ".");
    n = (na > nb ? na : nb);
    for (i = 1; i <= n; i++) {
      ia = (i <= na ? va[i] + 0 : 0);
      ib = (i <= nb ? vb[i] + 0 : 0);
      if (ia < ib) exit 0;
      if (ia > ib) exit 1;
    }
    exit 1;
  }'
}

uv_version_number() {
  uv --version 2>/dev/null | sed -n 's/^uv \([0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1
}

_matches_ephemeral_prefix() {
  case "${1%/}/" in
    /ephemeral/*|/opt/dlami/nvme/*|/nvme/*|/scratch/*) return 0 ;;
    *) return 1 ;;
  esac
}

is_ephemeral_path() {
  local raw="${1:-}" resolved="" probe="" mp=""
  [ -n "$raw" ] || return 1
  _matches_ephemeral_prefix "$raw" && return 0

  if command -v readlink >/dev/null 2>&1; then
    resolved="$(readlink -f "$raw" 2>/dev/null || true)"
  elif command -v realpath >/dev/null 2>&1; then
    resolved="$(realpath "$raw" 2>/dev/null || true)"
  fi
  [ -n "$resolved" ] && _matches_ephemeral_prefix "$resolved" && return 0

  probe="${resolved:-$raw}"
  while [ -n "$probe" ] && [ ! -e "$probe" ] && [ "$probe" != "/" ]; do
    probe="$(dirname "$probe")"
  done
  if [ -e "$probe" ]; then
    mp="$(df -Pk "$probe" 2>/dev/null | awk 'NR==2 {$1=$2=$3=$4=$5=""; sub(/^[ \t]+/, ""); print}' || true)"
    [ -n "$mp" ] && _matches_ephemeral_prefix "$mp" && return 0
  fi
  return 1
}

detect_data_root() {
  if [ -n "${DATA_ROOT:-}" ]; then
    strip_trailing_slash "$DATA_ROOT"
    return 0
  fi

  local best_persist_dir best_persist_kb best_ephem_dir best_ephem_kb min_persist_kb
  best_persist_dir="$(strip_trailing_slash "$HOME")"
  best_persist_kb="$(free_kb_for_path "$best_persist_dir")"
  best_persist_kb="${best_persist_kb:-0}"
  best_ephem_dir=""
  best_ephem_kb=0
  min_persist_kb=$(( ${MIN_PERSISTENT_FREE_GB:-200} * 1048576 ))

  local df_lines fs avail mp target_dir
  df_lines="$(df -Pk 2>/dev/null | awk 'NR>1 {
    fs=$1; avail=$4;
    $1=$2=$3=$4=$5="";
    sub(/^[ \t]+/, "");
    print fs "\t" avail "\t" $0
  }' || true)"

  while IFS="$(printf '\t')" read -r fs avail mp; do
    [ -n "${mp:-}" ] || continue
    case "$fs" in
      tmpfs|devtmpfs|squashfs|efivarfs|devfs|udev|overlay|map*|proc|sysfs|cgroup*) continue ;;
    esac
    case "$mp" in
      /|/dev|/dev/*|/proc|/proc/*|/sys|/sys/*|/run|/run/*|/snap|/snap/*|/boot|/boot/*|\
      /etc|/etc/*|/usr|/usr/*|/var|/var/*|/System|/System/*|/Volumes|/Volumes/*|\
      /Library|/Library/*|/private|/private/*) continue ;;
    esac
    case "$avail" in
      ''|*[!0-9]*) continue ;;
    esac
    if [ -d "$mp" ] && [ -w "$mp" ]; then
      if [ "${mp%/}" = "${HOME%/}" ]; then
        target_dir="${HOME%/}"
      else
        target_dir="${mp%/}/forgis-brev"
      fi
      if is_ephemeral_path "$mp"; then
        if [ "$avail" -gt "$best_ephem_kb" ]; then
          best_ephem_kb="$avail"
          best_ephem_dir="$target_dir"
        fi
      elif [ "$avail" -gt "$best_persist_kb" ]; then
        best_persist_kb="$avail"
        best_persist_dir="$target_dir"
      fi
    fi
  done <<EOF
$df_lines
EOF

  # Also check common Brev / cloud large-volume paths explicitly in case they are subdirs of a mount.
  # Keep persistent mounts preferred over ephemeral instance-store paths when persistent disk has enough room.
  local candidate cand_kb
  for candidate in /workspace /mnt/data /mnt /data /ephemeral /opt/dlami/nvme /scratch /nvme; do
    if [ -d "$candidate" ] && [ -w "$candidate" ]; then
      cand_kb="$(free_kb_for_path "$candidate")"
      cand_kb="${cand_kb:-0}"
      if is_ephemeral_path "$candidate"; then
        if [ "$cand_kb" -gt "$best_ephem_kb" ]; then
          best_ephem_kb="$cand_kb"
          best_ephem_dir="${candidate%/}/forgis-brev"
        fi
      elif [ "$cand_kb" -gt "$best_persist_kb" ]; then
        best_persist_kb="$cand_kb"
        best_persist_dir="${candidate%/}/forgis-brev"
      fi
    fi
  done

  if [ "$best_persist_kb" -lt "$min_persist_kb" ] && [ -n "$best_ephem_dir" ] && [ "$best_ephem_kb" -gt "$best_persist_kb" ]; then
    printf '%s' "$best_ephem_dir"
  else
    printf '%s' "$best_persist_dir"
  fi
}

# ---------------------------------------------------------------------------
# Usage / Help
# ---------------------------------------------------------------------------
usage() {
  cat <<'EOF'
Usage: scripts/setup_brev.sh [OPTIONS]

Idempotent Brev RTX PRO 6000 (96 GB) setup script that prepares the machine for
PR #1 (scripts/pipeline.sh, scripts/train_groot.sh) and PR #3 (scripts/groot_server.py).

Options:
  --dry-run             Print every planned step, path, and command without mutating
                        the filesystem or accessing the network.
  --check               Verify GPU, disk space, uv, ffmpeg, git-lfs, gcloud/gsutil,
                        GR00T_DIR (+ scripts/groot_smoke.py), FLORA_DIR/.venv-rewarder,
                        FLORA_DIR/.venv-annotation, Flora weights, repo venv/deps,
                        scripts/groot_server.py, and optional Reason 2.
                        Ends with "Summary: N failure(s)"; exit 0 = ready.
  --only <components>   Comma-separated subset of components to install:
                        base,repo,groot,flora,flora-weights,reason2
                        (may also be passed as --only=base,flora).
  --with-reason2        Include optional isolated vLLM venv for nvidia/Cosmos-Reason2-8B
                        (also makes Reason 2 required under --check).
  --skip-reason2        Skip optional nvidia/Cosmos-Reason2-8B vLLM venv (default
                        unless --with-reason2, WITH_REASON2=1, or --only reason2).
  --update              Fast-forward existing Isaac-GR00T / Flora checkouts to upstream
                        (default: leave them at their commit, so a re-run never changes
                        GR00T's code or Flora's pinned model revisions mid-run).
  --persist-env         Also source the env helper ($BREV_ENV_FILE) from ~/.bashrc, so new
                        shells and tmux windows get GR00T_DIR, FLORA_DIR, HF_HOME, ...
  -h, --help            Show this help message and exit.

Components:
  base      Disk check, cache dirs, apt deps (git-lfs, ffmpeg, build-essential, GL),
            uv, and Google Cloud CLI (gcloud/gsutil for gcloud storage rsync).
  repo      Isolated repo venv ($REPO/.venv, auto-discovered by pipeline.sh) with
            mcap, mcap-ros2-support, numpy, pandas, pyarrow, pillow, pyzmq,
            msgpack, msgpack-numpy, pytest; checks PR #1 and PR #3 presence.
  groot     Idempotent NVIDIA/Isaac-GR00T clone (--recurse-submodules) +
            uv sync --python 3.12 + scripts/groot_smoke.py (GPU visible, our modality
            config and groot_server.py import under this GR00T version).
  flora     Idempotent NVlabs/Flora clone + TWO separate Python 3.12 venvs per
            official Flora README/AGENTS.md:
              - $FLORA_DIR/.venv-annotation (torch==2.11.0 torchvision==0.26.0 cu128
                + captioner/batch_utils/requirements.txt)
              - $FLORA_DIR/.venv-rewarder (rewarder/batch_utils/requirements.txt)
  flora-weights
            Not in the default set. Downloads Flora's weights with scripts/flora_prefetch.py:
            Rewarder ~56 GB into HF_HOME; TempSeg + Captioner ~130 GB into FLORA_MODEL_CACHE
            and HF_HOME. Refuses to start without enough free disk. Resumable.
  reason2   Optional isolated venv ($REASON2_VENV) with vllm>=0.11.0 and
            transformers>=4.57.0 for serving nvidia/Cosmos-Reason2-8B without
            conflicting with GR00T or Flora.

Configurable environment variables (all optional):
  DATA_ROOT                     Base dir on largest writable disk (default: auto-detected)
  MIN_FREE_GB                   Free-space warning threshold in GiB (default: 500)
  FLORA_PARTS                   Which Flora weights flora-weights fetches (default: rewarder,annotation).
                                rewarder alone (~52 GiB) is all pipeline.sh needs with NO_CAPTIONS=1;
                                annotation (TempSeg + Captioner, ~121 GiB) only feeds the Captioner
  FLORA_WEIGHTS_GB              GiB the selected Flora weights take (default: measured sizes,
                                52 + 121); 0 skips the free-disk check
  FLORA_RESERVE_GB              GiB flora-weights leaves free for GR00T, episodes and checkpoints
                                (default: 40)
  GR00T_DIR                     Isaac-GR00T checkout path (canonical in pipeline.sh;
                                default: $DATA_ROOT/Isaac-GR00T; GROOT_DIR also accepted
                                as a fallback alias if GR00T_DIR is unset)
  FLORA_DIR                     NVlabs/Flora checkout path (canonical in pipeline.sh;
                                default: $DATA_ROOT/Flora)
  FLORA_MODEL_CACHE             Flora TempSeg/Captioner weights (default: $DATA_ROOT/cache/flora;
                                Flora's own default is ~/.cache/flora/models)
  GCS_SRC                       Episodes for pipeline.sh step 1 (default written to the env
                                helper: gs://hackathon-nvidia/UR12e_2, our cell's folder)
  HF_HOME                       Hugging Face cache dir (default: $DATA_ROOT/cache/huggingface)
  UV_CACHE_DIR                  uv cache dir (default: $DATA_ROOT/cache/uv)
  PIP_CACHE_DIR                 pip cache dir (default: $DATA_ROOT/cache/pip)
  REPO_VENV                     Repo virtualenv path (default: $REPO/.venv)
  REPO_PYTHON                   Python version for repo venv (default: 3.12)
  REASON2_VENV                  Isolated Reason 2 vLLM venv (default: $DATA_ROOT/.venv-reason2)
  BREV_ENV_FILE                 Non-secret env export helper (default: $DATA_ROOT/brev_env.sh)
  GROOT_REPO_URL                default: https://github.com/NVIDIA/Isaac-GR00T.git
  GROOT_PYTHON                  default: 3.12
  FLORA_REPO_URL                default: https://github.com/NVlabs/Flora.git
  FLORA_PYTHON                  default: 3.12
  FLORA_ANNOTATION_TORCH        default: 2.11.0
  FLORA_ANNOTATION_TORCHVISION  default: 0.26.0
  FLORA_TORCH_INDEX_URL         default: https://download.pytorch.org/whl/cu128
  REASON2_PYTHON                default: 3.12
  REASON2_MODEL                 default: nvidia/Cosmos-Reason2-8B
  REASON2_PORT                  default: 8000
  REASON2_MAX_MODEL_LEN         default: 16384
  REASON2_GPU_MEM_UTIL          vLLM GPU memory fraction when co-hosted (default: 0.45)
  BASE_MODEL                    default: nvidia/GR00T-N1.7-3B
  SERVER_PORT                   default: 5555
  WITH_REASON2                  Set to 1 to include reason2 by default (default: 0)

Examples:
  bash scripts/setup_brev.sh --dry-run
  bash scripts/setup_brev.sh --persist-env
  bash scripts/setup_brev.sh --with-reason2
  bash scripts/setup_brev.sh --only flora,groot
  bash scripts/setup_brev.sh --only flora-weights
  DATA_ROOT=/data/forgis bash scripts/setup_brev.sh --dry-run
  bash scripts/setup_brev.sh --check
EOF
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
DRY_RUN=0
CHECK_ONLY=0
ONLY_SPEC=""
REASON2_FLAG="" # "", "with", "skip"
UPDATE_REPOS=0
PERSIST_ENV=0
COMPONENTS_HELP="base,repo,groot,flora,flora-weights,reason2"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --check)
      CHECK_ONLY=1
      shift
      ;;
    --update)
      UPDATE_REPOS=1
      shift
      ;;
    --persist-env)
      PERSIST_ENV=1
      shift
      ;;
    --with-reason2)
      REASON2_FLAG="with"
      shift
      ;;
    --skip-reason2)
      REASON2_FLAG="skip"
      shift
      ;;
    --only)
      if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
        log_error "--only requires a comma-separated component list ($COMPONENTS_HELP)"
        exit 2
      fi
      if [ -n "$ONLY_SPEC" ]; then
        ONLY_SPEC="${ONLY_SPEC},${2}"
      else
        ONLY_SPEC="$2"
      fi
      shift 2
      ;;
    --only=*)
      val="${1#--only=}"
      if [ -z "$val" ]; then
        log_error "--only= requires a comma-separated component list ($COMPONENTS_HELP)"
        exit 2
      fi
      if [ -n "$ONLY_SPEC" ]; then
        ONLY_SPEC="${ONLY_SPEC},${val}"
      else
        ONLY_SPEC="$val"
      fi
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      log_error "Unknown option: $1 (see --help)"
      exit 2
      ;;
  esac
done

# ---------------------------------------------------------------------------
# Resolve paths & environment contract (matches PR #1 pipeline.sh verbatim)
# ---------------------------------------------------------------------------
DATA_ROOT="$(detect_data_root)"
DATA_ROOT="$(strip_trailing_slash "$DATA_ROOT")"
MIN_FREE_GB="${MIN_FREE_GB:-500}"
CHECK_FREE_GB="${CHECK_FREE_GB:-100}"

# PR #1 scripts/pipeline.sh & scripts/train_groot.sh use GR00T_DIR (zeros).
# Accept GROOT_DIR (letter O) as a convenience alias when GR00T_DIR is unset.
if [ -n "${GR00T_DIR:-}" ] && [ -n "${GROOT_DIR:-}" ] && [ "$(strip_trailing_slash "$GR00T_DIR")" != "$(strip_trailing_slash "$GROOT_DIR")" ]; then
  log_warn "Both GR00T_DIR ($GR00T_DIR) and GROOT_DIR ($GROOT_DIR) are set and differ; using canonical GR00T_DIR (expected by scripts/pipeline.sh)."
elif [ -z "${GR00T_DIR:-}" ] && [ -n "${GROOT_DIR:-}" ]; then
  GR00T_DIR="$GROOT_DIR"
  log_info "Using GROOT_DIR alias as canonical GR00T_DIR=$GR00T_DIR (note: scripts/pipeline.sh reads GR00T_DIR with zeros)."
fi

if [ "$DATA_ROOT" = "/" ]; then
  _data_prefix=""
else
  _data_prefix="$DATA_ROOT"
fi

GR00T_DIR="$(strip_trailing_slash "${GR00T_DIR:-$_data_prefix/Isaac-GR00T}")"
FLORA_DIR="$(strip_trailing_slash "${FLORA_DIR:-$_data_prefix/Flora}")"

FLORA_REWARDER_VENV="$FLORA_DIR/.venv-rewarder"
FLORA_ANNOTATION_VENV="$FLORA_DIR/.venv-annotation"
# Flora's TempSeg/Captioner weights (~130 GB with the base model) go to $FLORA_MODEL_CACHE, default
# ~/.cache/flora/models, i.e. usually the small root disk: keep them on DATA_ROOT.
FLORA_MODEL_CACHE="${FLORA_MODEL_CACHE:-$_data_prefix/cache/flora}"
FLORA_PARTS="${FLORA_PARTS:-rewarder,annotation}"
FLORA_WEIGHTS_GB="${FLORA_WEIGHTS_GB:-}"
FLORA_RESERVE_GB="${FLORA_RESERVE_GB:-40}"
# GiB at the revisions Flora pins (Hugging Face API, 12 Dec): nvidia/Flora-Rewarder 51.8; TempSeg 0.3 +
# Captioner 101.9 (Flora's allow_patterns) + its base Qwen/Qwen3.5-9B 18.0.
FLORA_REWARDER_GIB=52
FLORA_ANNOTATION_GIB=121
GCS_SRC_DEFAULT="gs://hackathon-nvidia/UR12e_2" # organisers' docs/recording.md: gs://hackathon-nvidia/<cell>/

HF_HOME="${HF_HOME:-$_data_prefix/cache/huggingface}"
UV_CACHE_DIR="${UV_CACHE_DIR:-$_data_prefix/cache/uv}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-$_data_prefix/cache/pip}"
REPO_VENV="${REPO_VENV:-$REPO/.venv}"
REPO_PYTHON="${REPO_PYTHON:-3.12}"
REASON2_VENV="${REASON2_VENV:-$_data_prefix/.venv-reason2}"
BREV_ENV_FILE="${BREV_ENV_FILE:-$_data_prefix/brev_env.sh}"

GROOT_REPO_URL="${GROOT_REPO_URL:-https://github.com/NVIDIA/Isaac-GR00T.git}"
GROOT_PYTHON="${GROOT_PYTHON:-3.12}"
FLORA_REPO_URL="${FLORA_REPO_URL:-https://github.com/NVlabs/Flora.git}"
FLORA_PYTHON="${FLORA_PYTHON:-3.12}"
FLORA_ANNOTATION_TORCH="${FLORA_ANNOTATION_TORCH:-2.11.0}"
FLORA_ANNOTATION_TORCHVISION="${FLORA_ANNOTATION_TORCHVISION:-0.26.0}"
FLORA_TORCH_INDEX_URL="${FLORA_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
REASON2_PYTHON="${REASON2_PYTHON:-3.12}"
REASON2_MODEL="${REASON2_MODEL:-nvidia/Cosmos-Reason2-8B}"
REASON2_PORT="${REASON2_PORT:-8000}"
REASON2_MAX_MODEL_LEN="${REASON2_MAX_MODEL_LEN:-16384}"
REASON2_GPU_MEM_UTIL="${REASON2_GPU_MEM_UTIL:-0.45}"
UV_MIN_VERSION="${UV_MIN_VERSION:-0.8.4}"
BASE_MODEL="${BASE_MODEL:-nvidia/GR00T-N1.7-3B}"
SERVER_PORT="${SERVER_PORT:-5555}"
WITH_REASON2="${WITH_REASON2:-0}"

export HF_HOME UV_CACHE_DIR PIP_CACHE_DIR FLORA_MODEL_CACHE

# Ensure user-local bin paths (uv default install locations) and CUDA are discoverable.
for p in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
  case ":$PATH:" in
    *":$p:"*) ;;
    *) PATH="$p:$PATH" ;;
  esac
done
if [ -z "${CUDA_HOME:-}" ] && [ -d /usr/local/cuda ]; then
  CUDA_HOME="/usr/local/cuda"
fi
if [ -n "${CUDA_HOME:-}" ] && [ -d "$CUDA_HOME/bin" ]; then
  export CUDA_HOME
  case ":$PATH:" in
    *":$CUDA_HOME/bin:"*) ;;
    *) PATH="$CUDA_HOME/bin:$PATH" ;;
  esac
fi
export PATH

# ---------------------------------------------------------------------------
# Component selection
# ---------------------------------------------------------------------------
RUN_BASE=0
RUN_REPO=0
RUN_GROOT=0
RUN_FLORA=0
RUN_FLORA_WEIGHTS=0
RUN_REASON2=0

if [ -n "$ONLY_SPEC" ]; then
  OLD_IFS="$IFS"
  IFS=','
  selected_any=0
  for comp in $ONLY_SPEC; do
    case "$comp" in
      base)    RUN_BASE=1; selected_any=1 ;;
      repo)    RUN_REPO=1; selected_any=1 ;;
      groot)   RUN_GROOT=1; selected_any=1 ;;
      flora)   RUN_FLORA=1; selected_any=1 ;;
      flora-weights) RUN_FLORA_WEIGHTS=1; selected_any=1 ;;
      reason2) RUN_REASON2=1; selected_any=1 ;;
      '')
        IFS="$OLD_IFS"
        log_error "Empty component in --only '$ONLY_SPEC' (valid: $COMPONENTS_HELP)"
        exit 2
        ;;
      *)
        IFS="$OLD_IFS"
        log_error "Unknown component '$comp' in --only (valid: $COMPONENTS_HELP)"
        exit 2
        ;;
    esac
  done
  IFS="$OLD_IFS"
  if [ "$selected_any" = "0" ]; then
    log_error "No components selected in --only '$ONLY_SPEC' (valid: $COMPONENTS_HELP)"
    exit 2
  fi
else
  RUN_BASE=1
  RUN_REPO=1
  RUN_GROOT=1
  RUN_FLORA=1
  if [ "$WITH_REASON2" = "1" ]; then
    RUN_REASON2=1
  fi
fi

# Explicit --with-reason2 / --skip-reason2 override defaults (and --skip-reason2 beats --only reason2).
if [ "$REASON2_FLAG" = "with" ]; then
  RUN_REASON2=1
elif [ "$REASON2_FLAG" = "skip" ]; then
  RUN_REASON2=0
fi

# ---------------------------------------------------------------------------
# Command execution wrappers (zero side-effects in --dry-run)
# ---------------------------------------------------------------------------
format_cmd() {
  local out="" arg
  for arg in "$@"; do
    out="${out}${out:+ }$(printf '%q' "$arg")"
  done
  printf '%s' "$out"
}

run_cmd() {
  if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run] %s\n' "$(format_cmd "$@")"
    return 0
  fi
  "$@"
}

run_in_dir() {
  local dir="$1"
  shift
  if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run] (cd %q && %s)\n' "$dir" "$(format_cmd "$@")"
    return 0
  fi
  (cd "$dir" && "$@")
}

run_shell() {
  local cmd="$1"
  if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run] %s\n' "$cmd"
    return 0
  fi
  bash -euo pipefail -c "$cmd"
}

run_sudo() {
  if [ "$(id -u)" -eq 0 ]; then
    run_cmd "$@"
  elif command -v sudo >/dev/null 2>&1; then
    run_cmd sudo "$@"
  else
    log_error "Root privileges or sudo required to run: $*"
    return 1
  fi
}

# apt-get on a fresh cloud box: wait for unattended-upgrades' dpkg lock instead of failing, and keep
# needrestart / debconf from stopping the run with an interactive dialog.
apt_get() {
  run_sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get -o DPkg::Lock::Timeout=600 "$@"
}

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
check_disk_space() {
  local free_gb
  free_gb="$(free_gb_for_path "$DATA_ROOT")"
  log_info "DATA_ROOT=$DATA_ROOT (available: ${free_gb} GiB; recommended >= ${MIN_FREE_GB} GiB for ~186 GB Flora weights + Transfer + GR00T + episodes + checkpoints)"
  if is_ephemeral_path "$DATA_ROOT"; then
    log_warn "DATA_ROOT ($DATA_ROOT) is on an ephemeral/local-NVMe path, which cloud providers usually wipe when the instance stops: never stop this instance, or set DATA_ROOT to a persistent disk."
  fi
  if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    log_warn "Free disk space at $DATA_ROOT is ${free_gb} GiB (< ${MIN_FREE_GB} GiB). Flora weights alone are ~186 GB (--only flora-weights checks before downloading); keep room for episodes and checkpoints."
    return 1
  fi
  log_ok "Disk space OK (${free_gb} GiB free >= ${MIN_FREE_GB} GiB)"
  return 0
}

sync_git_repo() {
  local label="$1"
  local url="$2"
  local dest="$3"
  local recurse="${4:-0}"

  if [ ! -e "$dest" ]; then
    if [ "$recurse" = "1" ]; then
      run_cmd git clone --recurse-submodules "$url" "$dest"
    else
      run_cmd git clone "$url" "$dest"
    fi
    return 0
  fi

  if [ -e "$dest/.git" ]; then
    local dirty head
    dirty="$(git -C "$dest" status --porcelain 2>/dev/null || true)"
    head="$(git -C "$dest" rev-parse --short HEAD 2>/dev/null || printf 'no commit')"
    if [ -n "$dirty" ]; then
      log_warn "$label ($dest) has uncommitted local edits; leaving working tree untouched (never clobbering)."
      return 0
    elif [ "$UPDATE_REPOS" != "1" ]; then
      # A re-run must not move GR00T's code or Flora's pinned model revisions under a running pipeline.
      log_info "$label ($dest) already cloned at $head; left as is (pass --update to fast-forward it)."
    elif ! git -C "$dest" symbolic-ref -q HEAD >/dev/null 2>&1; then
      log_warn "$label ($dest) is on a detached HEAD ($head); --update leaves it untouched."
      return 0
    else
      if [ "$DRY_RUN" = "1" ]; then
        run_cmd git -C "$dest" pull --ff-only
      else
        if ! git -C "$dest" pull --ff-only; then
          log_warn "$label ($dest): fast-forward pull skipped (offline or diverged); keeping existing checkout."
        fi
      fi
    fi
    if [ "$recurse" = "1" ]; then
      run_cmd git -C "$dest" submodule update --init --recursive
    fi
    return 0
  fi

  if [ -d "$dest" ] && [ -z "$(ls -A "$dest" 2>/dev/null || true)" ]; then
    if [ "$recurse" = "1" ]; then
      run_cmd git clone --recurse-submodules "$url" "$dest"
    else
      run_cmd git clone "$url" "$dest"
    fi
    return 0
  fi

  log_error "$label target $dest already exists and is not a git repository. Move it aside or override its env var."
  return 1
}

create_python_venv() {
  local venv_path="$1"
  local py_ver="$2"
  local allow_any_py3="${3:-0}"

  if [ -x "$venv_path/bin/python" ]; then
    log_ok "Virtualenv already exists: $venv_path"
    if [ "$DRY_RUN" != "1" ] && ! "$venv_path/bin/python" -m pip --version >/dev/null 2>&1; then
      if command -v uv >/dev/null 2>&1; then
        run_cmd uv pip install --python "$venv_path/bin/python" pip
      else
        run_cmd "$venv_path/bin/python" -m ensurepip --upgrade
      fi
    fi
    return 0
  fi

  if command -v uv >/dev/null 2>&1 || [ "$DRY_RUN" = "1" ]; then
    run_cmd uv venv --seed --python "$py_ver" "$venv_path"
  elif command -v "python${py_ver}" >/dev/null 2>&1; then
    run_cmd "python${py_ver}" -m venv "$venv_path"
  elif [ "$allow_any_py3" = "1" ] && command -v python3 >/dev/null 2>&1; then
    run_cmd python3 -m venv "$venv_path"
  else
    log_error "Neither uv nor python${py_ver} found; run with --only base first or install uv."
    return 1
  fi
}

check_repo_pr_files() {
  local missing_pr1=0
  local missing_pr3=0
  local f

  for f in scripts/pipeline.sh scripts/train_groot.sh scripts/mcap_to_lerobot.py scripts/flora_steps.py config/groot/ur12e_config.py; do
    if [ ! -f "$REPO/$f" ]; then
      missing_pr1=1
    fi
  done

  for f in scripts/groot_server.py forgis/groot_client.py; do
    if [ ! -f "$REPO/$f" ]; then
      missing_pr3=1
    fi
  done

  if [ "$missing_pr1" = "1" ]; then
    log_warn "PR #1 pipeline files (scripts/pipeline.sh, scripts/train_groot.sh, scripts/mcap_to_lerobot.py, scripts/flora_steps.py, config/groot/ur12e_config.py) are not yet merged on this branch."
    log_info "To bring in PR #1 (recommended merge order in PLAN.md §9.3: PR #1 -> PR #3 -> PR #2):"
    log_info "  git fetch origin pull/1/head:pr-1 && git merge pr-1"
  else
    log_ok "PR #1 pipeline files present in $REPO"
  fi

  if [ "$missing_pr3" = "1" ]; then
    log_warn "PR #3 serving files (scripts/groot_server.py, forgis/groot_client.py) are not yet merged on this branch (required for pipeline.sh step 8 and WAN JPEG serving)."
    log_info "To bring in PR #3:"
    log_info "  git fetch origin pull/3/head:pr-3 && git merge pr-3"
  else
    log_ok "PR #3 serving files present in $REPO (scripts/groot_server.py, forgis/groot_client.py)"
  fi
}

# ---------------------------------------------------------------------------
# Component installers
# ---------------------------------------------------------------------------
setup_base() {
  log_step "Component: base (disk, caches, system packages, uv, gcloud/gsutil)"
  check_disk_space || true
  run_cmd mkdir -p "$DATA_ROOT" "$HF_HOME" "$UV_CACHE_DIR" "$PIP_CACHE_DIR"

  if command -v apt-get >/dev/null 2>&1; then
    apt_get update
    apt_get install -y \
      git git-lfs curl ca-certificates gnupg apt-transport-https tmux \
      ffmpeg libgl1 libglib2.0-0 build-essential python3 python3-venv
    run_cmd git lfs install
  else
    log_info "apt-get not present on this host; skipping Debian/Ubuntu apt install (on Brev Ubuntu installs: git git-lfs curl ca-certificates gnupg apt-transport-https ffmpeg libgl1 libglib2.0-0 build-essential python3 python3-venv google-cloud-cli)."
    if command -v git-lfs >/dev/null 2>&1; then
      run_cmd git lfs install
    else
      log_warn "git-lfs not found on PATH; Isaac-GR00T requires git-lfs for demo_data parquet files."
    fi
  fi

  # Check FFmpeg version (Isaac-GR00T torchcodec supports FFmpeg 4-7).
  if command -v ffmpeg >/dev/null 2>&1; then
    local ff_ver ff_major
    ff_ver="$(ffmpeg -version 2>/dev/null | head -n 1 || true)"
    ff_major="$(printf '%s' "$ff_ver" | sed -n 's/.*version \([0-9][0-9]*\).*/\1/p')"
    if [ -n "$ff_major" ] && [ "$ff_major" -ge 8 ]; then
      log_warn "Detected FFmpeg major version ${ff_major} ($ff_ver); Isaac-GR00T torchcodec supports FFmpeg 4-7."
    fi
  fi

  # Install uv (official Astral installer) if missing; warn if pre-installed uv < 0.8.4.
  if command -v uv >/dev/null 2>&1; then
    local uv_ver
    uv_ver="$(uv_version_number)"
    if [ -n "$uv_ver" ] && version_lt "$uv_ver" "$UV_MIN_VERSION"; then
      log_warn "uv ${uv_ver} is older than ${UV_MIN_VERSION} (required by Isaac-GR00T for [tool.uv.extra-build-dependencies] / flash-attn). Upgrade with: uv self update"
    else
      log_ok "uv already installed: $(uv --version)"
    fi
  else
    run_shell 'curl -LsSf https://astral.sh/uv/install.sh | sh'
    [ "$DRY_RUN" = "1" ] || hash -r
  fi

  # Install Google Cloud CLI (gcloud + gsutil for pipeline.sh step 1: gcloud storage rsync).
  if command -v gcloud >/dev/null 2>&1; then
    log_ok "gcloud already installed: $(gcloud --version 2>/dev/null | head -n 1)"
  elif command -v apt-get >/dev/null 2>&1; then
    local sudo_prefix=""
    if [ "$(id -u)" -ne 0 ]; then
      sudo_prefix="sudo "
    fi
    run_shell "curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | ${sudo_prefix}gpg --yes --dearmor -o /usr/share/keyrings/cloud.google.gpg"
    run_shell "echo \"deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main\" | ${sudo_prefix}tee /etc/apt/sources.list.d/google-cloud-sdk.list >/dev/null"
    apt_get update
    apt_get install -y google-cloud-cli
  else
    log_warn "gcloud not found and apt-get unavailable; install Google Cloud CLI manually for pipeline.sh step 1 (gcloud storage rsync)."
  fi
}

setup_repo() {
  log_step "Component: repo ($REPO_VENV for mcap_to_lerobot.py, flora_steps.py, groot_client.py)"
  create_python_venv "$REPO_VENV" "$REPO_PYTHON" 1

  local repo_pkgs=(
    mcap
    mcap-ros2-support
    numpy
    pandas
    pyarrow
    pillow
    pyzmq
    msgpack
    msgpack-numpy
    pytest
  )

  if command -v uv >/dev/null 2>&1 || [ "$DRY_RUN" = "1" ]; then
    run_cmd uv pip install --python "$REPO_VENV/bin/python" "${repo_pkgs[@]}"
  else
    run_cmd "$REPO_VENV/bin/python" -m pip install --upgrade pip
    run_cmd "$REPO_VENV/bin/python" -m pip install "${repo_pkgs[@]}"
  fi

  check_repo_pr_files
}

setup_groot() {
  log_step "Component: groot ($GR00T_DIR via uv sync --python $GROOT_PYTHON)"
  run_cmd mkdir -p "$(dirname "$GR00T_DIR")"
  sync_git_repo "Isaac-GR00T" "$GROOT_REPO_URL" "$GR00T_DIR" 1

  if [ -n "${CUDA_HOME:-}" ]; then
    log_info "Using CUDA_HOME=$CUDA_HOME for flash-attn / CUDA extensions."
  else
    log_warn "CUDA_HOME not detected at /usr/local/cuda; if flash-attn compiles from source during uv sync, export CUDA_HOME to your CUDA toolkit path."
  fi

  # Official NVIDIA/Isaac-GR00T N1.7 setup command.
  if [ -n "${MAX_JOBS:-}" ]; then
    run_in_dir "$GR00T_DIR" env MAX_JOBS="$MAX_JOBS" uv sync --python "$GROOT_PYTHON"
  else
    run_in_dir "$GR00T_DIR" uv sync --python "$GROOT_PYTHON"
  fi

  # Official verification command from NVIDIA/Isaac-GR00T README.
  run_in_dir "$GR00T_DIR" uv run python -c "import gr00t; print('GR00T installed successfully')"

  # Our smoke check: GPU visible, config/groot/ur12e_config.py and scripts/groot_server.py import under
  # this GR00T version (Isaac-GR00T's own deps include msgpack-numpy, pyzmq, tyro and OpenCV).
  if [ "$DRY_RUN" = "1" ]; then
    run_in_dir "$GR00T_DIR" uv run --no-sync python "$REPO/scripts/groot_smoke.py"
  elif ! (cd "$GR00T_DIR" && uv run --no-sync python "$REPO/scripts/groot_smoke.py"); then
    report_problem "GR00T smoke check failed (output above): pipeline.sh training or groot_server.py would fail the same way."
  fi

  if ! hf_auth_present; then
    log_warn "No Hugging Face token (HF_TOKEN or \$HF_HOME/token). GR00T's backbone nvidia/Cosmos-Reason2-2B is gated: accept its license on huggingface.co with your account, then export HF_TOKEN (see the summary) before training or serving."
  fi
}

# HF auth that huggingface_hub will actually use: $HF_TOKEN, or the token file under the (moved) HF_HOME.
hf_auth_present() {
  [ -n "${HF_TOKEN:-}" ] || [ -f "$HF_HOME/token" ]
}

# Problems that should not stop the other components but must make the run end non-zero.
SETUP_PROBLEMS=0
report_problem() {
  log_error "$*"
  SETUP_PROBLEMS=$((SETUP_PROBLEMS + 1))
}

setup_flora() {
  log_step "Component: flora ($FLORA_DIR with separate .venv-annotation and .venv-rewarder)"
  run_cmd mkdir -p "$(dirname "$FLORA_DIR")"
  sync_git_repo "NVlabs/Flora" "$FLORA_REPO_URL" "$FLORA_DIR" 0

  # Per official NVlabs/Flora README & AGENTS.md:
  # Annotation (TempSeg + Captioner) and Rewarder pin conflicting PyTorch builds and
  # MUST remain in separate virtualenvs: .venv-annotation and .venv-rewarder.

  log_info "Setting up Flora annotation venv (TempSeg + Captioner): $FLORA_ANNOTATION_VENV"
  create_python_venv "$FLORA_ANNOTATION_VENV" "$FLORA_PYTHON"
  if [ "$DRY_RUN" != "1" ] && [ ! -f "$FLORA_DIR/captioner/batch_utils/requirements.txt" ]; then
    log_error "Expected $FLORA_DIR/captioner/batch_utils/requirements.txt not found in FLORA_DIR"
    return 1
  fi
  run_in_dir "$FLORA_DIR" "$FLORA_ANNOTATION_VENV/bin/python" -m pip install \
    "torch==${FLORA_ANNOTATION_TORCH}" "torchvision==${FLORA_ANNOTATION_TORCHVISION}" \
    --index-url "$FLORA_TORCH_INDEX_URL"
  run_in_dir "$FLORA_DIR" "$FLORA_ANNOTATION_VENV/bin/python" -m pip install \
    -r "$FLORA_DIR/captioner/batch_utils/requirements.txt"

  log_info "Setting up Flora rewarder venv (Flora-Rewarder): $FLORA_REWARDER_VENV"
  create_python_venv "$FLORA_REWARDER_VENV" "$FLORA_PYTHON"
  if [ "$DRY_RUN" != "1" ] && [ ! -f "$FLORA_DIR/rewarder/batch_utils/requirements.txt" ]; then
    log_error "Expected $FLORA_DIR/rewarder/batch_utils/requirements.txt not found in FLORA_DIR"
    return 1
  fi
  run_in_dir "$FLORA_DIR" "$FLORA_REWARDER_VENV/bin/python" -m pip install \
    -r "$FLORA_DIR/rewarder/batch_utils/requirements.txt"

  log_info "Flora weights (~186 GB: Rewarder ~56 GB to HF_HOME=$HF_HOME; TempSeg + Captioner ~130 GB to FLORA_MODEL_CACHE=$FLORA_MODEL_CACHE and HF_HOME) are not downloaded yet: run 'bash scripts/setup_brev.sh --only flora-weights' (hours), or Flora fetches them on first use."
}

# Size in KiB of the given paths that exist (0 if none). Follows symlinks (-L) so
# Hugging Face caches whose snapshots/ symlink to shared hub/blobs/<xx>/ count real bytes.
du_kb() {
  local total=0 p kb
  for p in "$@"; do
    [ -e "$p" ] || continue
    kb="$((du -skL "$p" 2>/dev/null || true) | awk 'NR==1 {print $1}')"
    total=$((total + ${kb:-0}))
  done
  printf '%s' "$total"
}

flora_rewarder_kb() {
  du_kb "$HF_HOME/hub/models--nvidia--Flora-Rewarder"
}

flora_annotation_kb() {
  du_kb "$FLORA_MODEL_CACHE" "$HF_HOME"/hub/models--Qwen--*
}

setup_flora_weights() {
  # FLORA_PARTS: rewarder (pipeline.sh step 3's filter; all NO_CAPTIONS=1 runs need) and/or annotation (Captioner).
  local want_rewarder=0 want_annotation=0 part weights_gib=0 have_kb=0 old_ifs="$IFS"
  IFS=','
  for part in $FLORA_PARTS; do
    case "$part" in
      rewarder) want_rewarder=1 ;;
      annotation) want_annotation=1 ;;
      *) IFS="$old_ifs"; log_error "FLORA_PARTS='$FLORA_PARTS': unknown part '$part' (use rewarder, annotation or rewarder,annotation)"; return 1 ;;
    esac
  done
  IFS="$old_ifs"
  if [ "$want_rewarder$want_annotation" = "00" ]; then
    log_error "FLORA_PARTS is empty (use rewarder, annotation or rewarder,annotation)"
    return 1
  fi
  if [ "$want_rewarder" = "1" ]; then weights_gib=$((weights_gib + FLORA_REWARDER_GIB)); fi
  if [ "$want_annotation" = "1" ]; then weights_gib=$((weights_gib + FLORA_ANNOTATION_GIB)); fi
  weights_gib="${FLORA_WEIGHTS_GB:-$weights_gib}"
  log_step "Component: flora-weights ($FLORA_PARTS, ~${weights_gib} GiB: Rewarder -> HF_HOME, TempSeg + Captioner -> FLORA_MODEL_CACHE + HF_HOME)"
  local helper="$REPO/scripts/flora_prefetch.py"
  if [ "$DRY_RUN" != "1" ]; then
    local venv venvs=()
    if [ "$want_rewarder" = "1" ]; then venvs+=("$FLORA_REWARDER_VENV"); fi
    if [ "$want_annotation" = "1" ]; then venvs+=("$FLORA_ANNOTATION_VENV"); fi
    for venv in "${venvs[@]}"; do
      if [ ! -x "$venv/bin/python" ]; then
        log_error "Flora venv $venv is missing: run 'bash scripts/setup_brev.sh --only flora' first. Nothing downloaded."
        return 1
      fi
    done
    if [ "$weights_gib" -gt 0 ]; then
      local have_gb need_gb free_gb free_cache_gb
      if [ "$want_rewarder" = "1" ]; then have_kb=$((have_kb + $(flora_rewarder_kb))); fi
      if [ "$want_annotation" = "1" ]; then have_kb=$((have_kb + $(flora_annotation_kb))); fi
      have_gb=$((have_kb / 1048576))
      need_gb=$((weights_gib - have_gb))
      [ "$need_gb" -ge 0 ] || need_gb=0
      need_gb=$((need_gb + FLORA_RESERVE_GB))
      free_gb="$(free_gb_for_path "$HF_HOME")"
      free_cache_gb="$(free_gb_for_path "$FLORA_MODEL_CACHE")"
      [ "$free_cache_gb" -ge "$free_gb" ] || free_gb="$free_cache_gb"
      if [ "$free_gb" -lt "$need_gb" ]; then
        log_error "Flora weights ($FLORA_PARTS) need ~$((need_gb - FLORA_RESERVE_GB)) GiB more (${have_gb} GiB already there), plus ${FLORA_RESERVE_GB} GiB kept free for GR00T, episodes and checkpoints, but only ${free_gb} GiB is free at HF_HOME=$HF_HOME / FLORA_MODEL_CACHE=$FLORA_MODEL_CACHE."
        log_error "Options: FLORA_PARTS=rewarder (~${FLORA_REWARDER_GIB} GiB; enough for pipeline.sh with NO_CAPTIONS=1), a bigger disk (DATA_ROOT, or HF_HOME and FLORA_MODEL_CACHE), FLORA_RESERVE_GB=<GiB> to keep less free, or FLORA_WEIGHTS_GB=0 to skip this check. Nothing downloaded."
        return 1
      fi
      log_ok "Disk for Flora weights OK (${free_gb} GiB free; ~$((need_gb - FLORA_RESERVE_GB)) GiB to download + ${FLORA_RESERVE_GB} GiB kept free)"
    fi
  fi
  if ! hf_auth_present; then
    log_info "No HF token set: Flora's model repos are public, so this should still work (export HF_TOKEN if a download is refused)."
  fi
  run_cmd mkdir -p "$HF_HOME" "$FLORA_MODEL_CACHE"
  if [ "$want_rewarder" = "1" ]; then
    run_in_dir "$FLORA_DIR" "$FLORA_REWARDER_VENV/bin/python" "$helper" rewarder "$FLORA_DIR"
  fi
  if [ "$want_annotation" = "1" ]; then
    run_in_dir "$FLORA_DIR" "$FLORA_ANNOTATION_VENV/bin/python" "$helper" annotation "$FLORA_DIR"
  fi
  [ "$DRY_RUN" = "1" ] || log_ok "Flora weights downloaded: Rewarder $(( $(flora_rewarder_kb) / 1048576 )) GiB, TempSeg + Captioner $(( $(flora_annotation_kb) / 1048576 )) GiB"
}

setup_reason2() {
  log_step "Component: reason2 (isolated vLLM venv at $REASON2_VENV for $REASON2_MODEL)"
  run_cmd mkdir -p "$(dirname "$REASON2_VENV")"
  create_python_venv "$REASON2_VENV" "$REASON2_PYTHON"

  # Per official nvidia-cosmos/cosmos-reason2 README: vllm>=0.11.0 and transformers>=4.57.0
  # are required for Qwen3-VL / Cosmos-Reason2 support.
  if command -v uv >/dev/null 2>&1 || [ "$DRY_RUN" = "1" ]; then
    run_cmd uv pip install --python "$REASON2_VENV/bin/python" "vllm>=0.11.0" "transformers>=4.57.0" --torch-backend=auto
  else
    run_cmd "$REASON2_VENV/bin/python" -m pip install --upgrade pip
    run_cmd "$REASON2_VENV/bin/python" -m pip install "vllm>=0.11.0" "transformers>=4.57.0"
  fi
}

# ---------------------------------------------------------------------------
# Verification mode (--check)
# ---------------------------------------------------------------------------
run_checks() {
  local fails=0
  local warns=0

  _ok()   { log_ok "$*"; }
  _warn() { log_warn "$*"; warns=$((warns + 1)); }
  _fail() { log_error "$*"; fails=$((fails + 1)); }

  log_step "Brev environment verification (--check)"
  log_info "REPO=$REPO"
  log_info "DATA_ROOT=$DATA_ROOT"
  log_info "GR00T_DIR=$GR00T_DIR"
  log_info "FLORA_DIR=$FLORA_DIR"
  log_info "HF_HOME=$HF_HOME"
  log_info "FLORA_MODEL_CACHE=$FLORA_MODEL_CACHE"
  log_info "UV_CACHE_DIR=$UV_CACHE_DIR"
  log_info "REPO_VENV=$REPO_VENV"
  log_info "REASON2_VENV=$REASON2_VENV"

  # 1. GPU & CUDA
  if command -v nvidia-smi >/dev/null 2>&1; then
    local gpu_info vram_mib
    gpu_info="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)"
    vram_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || true)"
    if [ -n "$gpu_info" ]; then
      _ok "GPU detected: $gpu_info"
      if [ -n "$vram_mib" ] && [ "$vram_mib" -lt 80000 ] 2>/dev/null; then
        _warn "GPU VRAM is ${vram_mib} MiB (< 80 GB); Flora and Cosmos Transfer expect an 80-96 GB GPU."
      fi
      # GR00T (torch 2.9, CUDA 12.8) and Flora's annotation venv (torch 2.11 cu128) need driver >= 570; Flora's
      # Rewarder (vllm 0.33.0 pins torch 2.14, CUDA 13) needs >= 580; Isaac Sim 6.2 (GPU F) needs >= 580.95.
      local driver
      driver="$(printf '%s' "$gpu_info" | awk -F', *' '{print $NF}')"
      if [ "${driver%%.*}" -lt 580 ] 2>/dev/null; then
        _warn "NVIDIA driver $driver < 580: Flora's Rewarder (CUDA 13 torch) and Isaac Sim 6.2 cannot use this GPU; pick a Brev image with driver >= 580.95"
      fi
    else
      _fail "nvidia-smi present but failed to query GPU"
    fi
  else
    _fail "nvidia-smi not found (no NVIDIA GPU driver detected)"
  fi

  if command -v nvcc >/dev/null 2>&1; then
    _ok "CUDA toolkit: $(nvcc --version 2>/dev/null | tail -n 1)"
  else
    _warn "nvcc not on PATH (CUDA_HOME=${CUDA_HOME:-unset}); needed if flash-attn compiles from source"
  fi

  # 2. Disk space: what is left after the installs and downloads (episodes, Flora/Transfer outputs, checkpoints)
  local free_gb
  free_gb="$(free_gb_for_path "$DATA_ROOT")"
  if is_ephemeral_path "$DATA_ROOT"; then
    _warn "DATA_ROOT ($DATA_ROOT) is on an ephemeral/local-NVMe path, which cloud providers usually wipe when the instance stops: never stop this instance, or set DATA_ROOT to a persistent disk."
  fi
  if [ "$free_gb" -ge "$CHECK_FREE_GB" ]; then
    _ok "Disk space on DATA_ROOT ($DATA_ROOT): ${free_gb} GiB free (>= ${CHECK_FREE_GB} GiB)"
  else
    _warn "Disk space on DATA_ROOT ($DATA_ROOT): ${free_gb} GiB free (< ${CHECK_FREE_GB} GiB headroom for episodes, Flora/Transfer outputs and GR00T checkpoints)"
  fi

  # 3. Core CLI tools
  if command -v uv >/dev/null 2>&1; then
    local uv_ver
    uv_ver="$(uv_version_number)"
    if [ -n "$uv_ver" ] && version_lt "$uv_ver" "$UV_MIN_VERSION"; then
      _warn "uv ${uv_ver} < ${UV_MIN_VERSION} (Isaac-GR00T requires uv >= ${UV_MIN_VERSION} for flash-attn build metadata; upgrade with: uv self update)"
    else
      _ok "uv: $(uv --version)"
    fi
  else
    _fail "uv not found on PATH"
  fi

  if command -v ffmpeg >/dev/null 2>&1; then
    local ff_line ff_major
    ff_line="$(ffmpeg -version 2>/dev/null | head -n 1 || true)"
    ff_major="$(printf '%s' "$ff_line" | sed -n 's/.*version \([0-9][0-9]*\).*/\1/p')"
    if [ -n "$ff_major" ] && [ "$ff_major" -ge 8 ]; then
      _warn "ffmpeg found ($ff_line) but major version >= 8 (Isaac-GR00T torchcodec supports FFmpeg 4-7)"
    else
      _ok "ffmpeg: $ff_line"
    fi
  else
    _fail "ffmpeg not found on PATH (required by mcap_to_lerobot.py and Isaac-GR00T torchcodec)"
  fi

  if command -v git-lfs >/dev/null 2>&1; then
    _ok "git-lfs: $(git lfs version 2>/dev/null | head -n 1)"
  else
    _warn "git-lfs not found (required by Isaac-GR00T demo_data)"
  fi

  if command -v gcloud >/dev/null 2>&1; then
    _ok "gcloud: $(gcloud --version 2>/dev/null | head -n 1)"
  else
    _fail "gcloud not found on PATH (required by pipeline.sh step 1: gcloud storage rsync)"
  fi

  if command -v gsutil >/dev/null 2>&1; then
    _ok "gsutil: available"
  else
    _warn "gsutil not found on PATH (bundled with google-cloud-cli)"
  fi

  if command -v rclone >/dev/null 2>&1; then
    log_info "Optional tool rclone: available"
  fi

  # 4. Isaac-GR00T ($GR00T_DIR)
  if [ -d "$GR00T_DIR" ] && [ -f "$GR00T_DIR/gr00t/experiment/launch_finetune.py" ]; then
    _ok "GR00T_DIR checkout present: $GR00T_DIR"
    if command -v uv >/dev/null 2>&1 && (cd "$GR00T_DIR" && uv run --no-sync python -c "import gr00t" >/dev/null 2>&1); then
      _ok "GR00T_DIR uv environment imports gr00t ($(git -C "$GR00T_DIR" rev-parse --short HEAD 2>/dev/null || printf 'commit unknown'))"
      local smoke_out
      if smoke_out="$(cd "$GR00T_DIR" && uv run --no-sync python "$REPO/scripts/groot_smoke.py" 2>&1)"; then
        _ok "GR00T smoke (scripts/groot_smoke.py): GPU visible, ur12e_config.py + groot_server.py import${smoke_out:+: $(printf '%s' "$smoke_out" | head -n 1)}"
      else
        _fail "GR00T smoke (scripts/groot_smoke.py) failed: $(printf '%s' "$smoke_out" | tail -n 3 | tr '\n' ' ')"
      fi
    else
      _fail "GR00T_DIR uv environment cannot import gr00t (run setup_brev.sh --only groot)"
    fi
  else
    _fail "GR00T_DIR missing or incomplete at $GR00T_DIR"
  fi

  # 5. NVlabs/Flora ($FLORA_DIR/.venv-rewarder & $FLORA_DIR/.venv-annotation)
  if [ -d "$FLORA_DIR" ] && [ -f "$FLORA_DIR/captioner/infer.py" ] && [ -f "$FLORA_DIR/rewarder/batch_utils/terminal_reward.py" ]; then
    _ok "FLORA_DIR checkout present with captioner/infer.py and rewarder/batch_utils/terminal_reward.py: $FLORA_DIR"
  elif [ -d "$FLORA_DIR" ]; then
    _fail "FLORA_DIR exists ($FLORA_DIR) but is missing captioner/infer.py or rewarder/batch_utils/terminal_reward.py"
  else
    _fail "FLORA_DIR missing at $FLORA_DIR"
  fi

  # A Flora venv is ready when its torch imports AND can use this GPU: the Rewarder's CUDA 13 torch imports
  # fine under an older driver and only fails at pipeline.sh step 3.
  check_flora_venv() {
    local label="$1" venv="$2" mods="$3" out rc
    if [ ! -x "$venv/bin/python" ]; then
      _fail "Flora $label venv missing: $venv (expected by pipeline.sh step 3)"
      return 0
    fi
    if out="$("$venv/bin/python" -c "import sys, $mods; print(f'torch {torch.__version__} (CUDA {torch.version.cuda})', flush=True); sys.exit(0 if torch.cuda.is_available() else 3)" 2>&1)"; then
      rc=0
    else
      rc=$?
    fi
    if [ "$rc" = "0" ]; then
      _ok "Flora $label venv ready: $venv${out:+ ($(printf '%s\n' "$out" | grep -m 1 '^torch '), GPU visible)}"
    elif [ "$rc" = "3" ]; then
      _fail "Flora $label venv ($venv): $(printf '%s\n' "$out" | grep -m 1 '^torch ') cannot use the GPU$(printf '%s\n' "$out" | grep -i -m 1 'driver' | sed 's/^ */: /')"
    else
      _fail "Flora $label venv exists ($venv) but cannot import $mods: $(printf '%s' "$out" | tail -n 1)"
    fi
  }
  check_flora_venv rewarder "$FLORA_REWARDER_VENV" "torch"
  check_flora_venv annotation "$FLORA_ANNOTATION_VENV" "torch, torchvision"

  # Flora weights (--only flora-weights, or pipeline.sh step 3 on first use). The Rewarder is all pipeline.sh
  # needs with NO_CAPTIONS=1; TempSeg + Captioner only feed the Captioner.
  local rew_gb ann_gb
  rew_gb=$(( $(flora_rewarder_kb) / 1048576 ))
  ann_gb=$(( $(flora_annotation_kb) / 1048576 ))
  if [ -n "$(find "$HF_HOME/hub/models--nvidia--Flora-Rewarder" "$HF_HOME"/hub/models--Qwen--* "$FLORA_MODEL_CACHE" -name '*.incomplete' -print -quit 2>/dev/null || true)" ]; then
    _warn "Flora weights still downloading or interrupted (Rewarder ${rew_gb} GiB, TempSeg+Captioner ${ann_gb} GiB so far; re-run --only flora-weights to resume)"
  elif [ "$rew_gb" -ge 45 ] && [ "$ann_gb" -ge 100 ]; then
    _ok "Flora weights on disk: Rewarder ${rew_gb} GiB (HF_HOME), TempSeg+Captioner ${ann_gb} GiB (FLORA_MODEL_CACHE + HF_HOME)"
  elif [ "$rew_gb" -ge 45 ]; then
    _warn "Flora Rewarder weights on disk (${rew_gb} GiB: enough for pipeline.sh with NO_CAPTIONS=1); TempSeg+Captioner ${ann_gb}/~121 GiB (without NO_CAPTIONS=1, step 3 downloads them itself)"
  else
    _warn "Flora weights not (fully) downloaded: Rewarder ${rew_gb}/~52 GiB, TempSeg+Captioner ${ann_gb}/~121 GiB (bash scripts/setup_brev.sh --only flora-weights; else pipeline.sh step 3 downloads them itself)"
  fi

  # 6. Repo venv & Python deps: the python scripts/pipeline.sh will pick (PY, else $VIRTUAL_ENV, else the first
  #    venv inside the repo), else REPO_VENV.
  local repo_py="" pipeline_py="" cfg
  if [ -n "${PY:-}" ]; then
    pipeline_py="$PY"
  elif [ -n "${VIRTUAL_ENV:-}" ]; then
    pipeline_py="$VIRTUAL_ENV/bin/python"
    _warn "VIRTUAL_ENV is set ($VIRTUAL_ENV): pipeline.sh will use its python, not the repo venv; run 'deactivate' first unless that is intended"
  else
    for cfg in "$REPO"/.venv/pyvenv.cfg "$REPO"/*/pyvenv.cfg "$REPO"/.*/pyvenv.cfg; do
      if [ -f "$cfg" ] && [ -x "$(dirname "$cfg")/bin/python" ]; then
        pipeline_py="$(dirname "$cfg")/bin/python"
        break
      fi
    done
  fi
  repo_py="${pipeline_py:-$REPO_VENV/bin/python}"
  if [ -z "$pipeline_py" ]; then
    _warn "pipeline.sh finds no venv inside $REPO and would fall back to python3: keep REPO_VENV inside the repo, or export PY=$REPO_VENV/bin/python"
  fi

  if [ -x "$repo_py" ]; then
    if "$repo_py" -c "import mcap, mcap_ros2, numpy, pandas, pyarrow, PIL, zmq, msgpack, msgpack_numpy" >/dev/null 2>&1; then
      _ok "Repo Python deps OK ($repo_py)"
    else
      _fail "Repo Python ($repo_py) is missing one or more required packages (mcap, mcap-ros2-support, numpy, pandas, pyarrow, pillow, pyzmq, msgpack, msgpack-numpy)"
    fi
  else
    _fail "Repo virtualenv missing at $repo_py (run setup_brev.sh --only repo)"
  fi

  # 7. PR #1 & PR #3 scripts in repo
  if [ -f "$REPO/scripts/pipeline.sh" ] && [ -f "$REPO/scripts/train_groot.sh" ] && [ -f "$REPO/scripts/mcap_to_lerobot.py" ] && [ -f "$REPO/scripts/flora_steps.py" ] && [ -f "$REPO/config/groot/ur12e_config.py" ]; then
    _ok "PR #1 scripts present (pipeline.sh, train_groot.sh, mcap_to_lerobot.py, flora_steps.py, config/groot/ur12e_config.py)"
  else
    _warn "PR #1 scripts missing in $REPO (merge PR #1 before running scripts/pipeline.sh)"
  fi

  if [ -f "$REPO/scripts/groot_server.py" ] && [ -f "$REPO/forgis/groot_client.py" ]; then
    _ok "PR #3 serving files present (scripts/groot_server.py, forgis/groot_client.py)"
  else
    _fail "PR #3 scripts/groot_server.py or forgis/groot_client.py missing in $REPO (merge PR #3 for pipeline.sh step 8)"
  fi

  # 8. Optional Cosmos-Reason2-8B vLLM venv
  if [ -x "$REASON2_VENV/bin/vllm" ]; then
    _ok "Optional Cosmos-Reason2-8B vLLM venv ready: $REASON2_VENV"
  elif [ "$REASON2_FLAG" = "with" ] || [ "$WITH_REASON2" = "1" ]; then
    _fail "Cosmos-Reason2-8B vLLM venv missing at $REASON2_VENV (requested via --with-reason2)"
  else
    log_info "Optional Cosmos-Reason2-8B vLLM venv not installed ($REASON2_VENV); pass --with-reason2 if this GPU serves Cosmos Reason 2."
  fi

  # 9. Credentials presence check (NEVER prints secret values!)
  if [ -n "${HF_TOKEN:-}" ]; then
    _ok "Hugging Face auth detected (HF_TOKEN set)"
  elif [ -f "$HF_HOME/token" ]; then
    _ok "Hugging Face auth detected (token file in HF_HOME)"
  else
    local hf_msg="No Hugging Face token: export HF_TOKEN (GR00T's backbone nvidia/Cosmos-Reason2-2B and nvidia/Cosmos-Reason2-8B are gated; accept their licenses on huggingface.co first)"
    if [ -f "$HOME/.cache/huggingface/token" ] && [ "$HF_HOME" != "$HOME/.cache/huggingface" ]; then
      hf_msg="$hf_msg; ~/.cache/huggingface/token exists but is ignored because HF_HOME=$HF_HOME"
    fi
    _fail "$hf_msg"
  fi

  if [ -n "${GROOT_API_TOKEN:-}" ]; then
    _ok "GROOT_API_TOKEN is set"
  else
    _warn "GROOT_API_TOKEN is unset (set it before starting scripts/groot_server.py on a WAN-reachable port)"
  fi

  if [ -n "${GOOGLE_APPLICATION_CREDENTIALS:-}" ] && [ -f "$GOOGLE_APPLICATION_CREDENTIALS" ]; then
    _ok "GOOGLE_APPLICATION_CREDENTIALS file exists"
  elif command -v gcloud >/dev/null 2>&1 && [ -n "$(gcloud auth list --filter=status:ACTIVE --format='value(account)' 2>/dev/null || true)" ]; then
    _ok "Active gcloud account configured"
  else
    _fail "No active gcloud auth, so pipeline.sh step 1 cannot read the episodes (gcloud auth activate-service-account --key-file ~/.config/forgis/team_key.json)"
  fi

  if [ -n "$(find "$REPO" -maxdepth 3 -name '*team_key*.json' -print -quit 2>/dev/null || true)" ]; then
    _warn "A team_key.json is inside the repo ($REPO): move it to ~/.config/forgis/ (chmod 600)"
  fi
  if [ -e "$REPO/.env" ]; then
    _warn "$REPO/.env exists on this box: it holds team tokens (cell, Discord); delete it unless you need it here"
  fi

  printf '\nSummary: %d failure(s), %d warning(s).\n' "$fails" "$warns"
  if [ "$fails" -gt 0 ]; then
    return 1
  fi
  return 0
}

# ---------------------------------------------------------------------------
# Non-secret env helper & final summary
# ---------------------------------------------------------------------------
write_env_helper() {
  if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run] write non-secret env helper: %s\n' "$BREV_ENV_FILE"
    return 0
  fi
  mkdir -p "$(dirname "$BREV_ENV_FILE")"
  # pipeline.sh runs Flora (step 3) whenever FLORA_DIR is set, so export it only where Flora is installed
  # (e.g. not on GPU F after --only base,repo,groot); a later run with the flora component adds it.
  local flora_line
  if [ -x "$FLORA_REWARDER_VENV/bin/python" ] && [ -x "$FLORA_ANNOTATION_VENV/bin/python" ]; then
    flora_line="export FLORA_DIR=$(printf '%q' "$FLORA_DIR")"
  else
    flora_line="# FLORA_DIR not exported: no Flora venvs at $(printf '%q' "$FLORA_DIR") yet, so pipeline.sh skips Flora (setup_brev.sh --only flora adds them)"
  fi
  cat > "$BREV_ENV_FILE" <<EOF
# Generated by scripts/setup_brev.sh (non-secret paths only; never put tokens here).
export DATA_ROOT=$(printf '%q' "$DATA_ROOT")
export GR00T_DIR=$(printf '%q' "$GR00T_DIR")
$flora_line
export FLORA_MODEL_CACHE=$(printf '%q' "$FLORA_MODEL_CACHE")
export HF_HOME=$(printf '%q' "$HF_HOME")
export UV_CACHE_DIR=$(printf '%q' "$UV_CACHE_DIR")
export PIP_CACHE_DIR=$(printf '%q' "$PIP_CACHE_DIR")
export REPO_VENV=$(printf '%q' "$REPO_VENV")
export REASON2_VENV=$(printf '%q' "$REASON2_VENV")
export REASON2_GPU_MEM_UTIL=$(printf '%q' "$REASON2_GPU_MEM_UTIL")
export BASE_MODEL=$(printf '%q' "$BASE_MODEL")
export SERVER_PORT=$(printf '%q' "$SERVER_PORT")
export GCS_SRC="\${GCS_SRC:-$(printf '%s' "${GCS_SRC:-$GCS_SRC_DEFAULT}")}"
case ":\$PATH:" in *":\$HOME/.local/bin:"*) ;; *) export PATH="\$HOME/.local/bin:\$PATH" ;; esac
EOF
  if [ -n "${CUDA_HOME:-}" ]; then
    printf 'export CUDA_HOME=%q\n' "$CUDA_HOME" >> "$BREV_ENV_FILE"
  fi
  log_ok "Wrote non-secret env helper: $BREV_ENV_FILE"
}

# --persist-env: source the env helper from ~/.bashrc (once), so new shells and tmux windows get it.
persist_env() {
  local rc="$HOME/.bashrc"
  if grep -qF "$BREV_ENV_FILE" "$rc" 2>/dev/null; then
    log_ok "~/.bashrc already sources $BREV_ENV_FILE"
    return 0
  fi
  if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run] append to %s: [ -f %q ] && . %q\n' "$rc" "$BREV_ENV_FILE" "$BREV_ENV_FILE"
    return 0
  fi
  printf '\n# forgis: non-secret Brev env from scripts/setup_brev.sh\n[ -f %q ] && . %q\n' \
    "$BREV_ENV_FILE" "$BREV_ENV_FILE" >> "$rc"
  log_ok "~/.bashrc now sources $BREV_ENV_FILE (new shells; this one: source \"$BREV_ENV_FILE\")"
}

print_summary() {
  cat <<EOF

========================================================================
Brev Setup Summary (Forgis x NVIDIA Physical AI Hackathon)
========================================================================

1. Load the non-secret environment in every shell that runs pipeline.sh or the server
   (without it pipeline.sh silently skips Flora and Hugging Face downloads land in ~/.cache).
   pipeline.sh reads GR00T_DIR with ZEROS '00'; groot_server.py reads GROOT_API_TOKEN with 'OO'.

   source "$BREV_ENV_FILE"      # or re-run once with --persist-env
   # which sets:
   export DATA_ROOT="$DATA_ROOT"
   export GR00T_DIR="$GR00T_DIR"
   export FLORA_DIR="$FLORA_DIR"
   export FLORA_MODEL_CACHE="$FLORA_MODEL_CACHE"
   export HF_HOME="$HF_HOME"
   export UV_CACHE_DIR="$UV_CACHE_DIR"
   export PIP_CACHE_DIR="$PIP_CACHE_DIR"
   export GCS_SRC="${GCS_SRC:-$GCS_SRC_DEFAULT}"
   # Optional: export SKILLS_SRC="gs://<bucket>/<skill logs>"   (the team key reads only gs://hackathon-nvidia/UR12e_2/)

2. Secrets: never on a command line, in the repo or in the env helper. HF_TOKEN and
   GROOT_API_TOKEN (the same value as the laptop's .env) go in a chmod-600 file:
EOF
  cat <<'EOF'

   mkdir -p ~/.config/forgis && chmod 700 ~/.config/forgis
   read -rsp 'HF_TOKEN: ' T; echo; printf 'export HF_TOKEN=%q\n' "$T" > ~/.config/forgis/secrets.env
   read -rsp 'GROOT_API_TOKEN: ' T; echo; printf 'export GROOT_API_TOKEN=%q\n' "$T" >> ~/.config/forgis/secrets.env; unset T
   chmod 600 ~/.config/forgis/secrets.env && . ~/.config/forgis/secrets.env

   team_key.json: scp it from the laptop to ~/.config/forgis/team_key.json (outside the repo), then:
   gcloud auth activate-service-account --key-file ~/.config/forgis/team_key.json

3. Flora weights (~186 GB, 30 min to a few hours, resumable; Flora would otherwise fetch them on first use).
   With NO_CAPTIONS=1 pipeline.sh needs only the Rewarder's ~56 GB: prefix FLORA_PARTS=rewarder on a small disk.

   nohup bash scripts/setup_brev.sh --only flora-weights > "$DATA_ROOT/flora_weights.log" 2>&1 &

4. Pipeline (from this repo):

   SKIP="3 6" bash scripts/pipeline.sh "$DATA_ROOT/work"   # plumbing only: rsync, convert, GR00T stats
   SKIP=6 NO_CAPTIONS=1 bash scripts/pipeline.sh "$DATA_ROOT/work"   # + Flora Rewarder, no training
   bash scripts/pipeline.sh "$DATA_ROOT/work"   # full run; NO_CAPTIONS=1 skips the Captioner (minutes per
                                                # episode), RESTART_SERVER=1 serves the new checkpoint (GPU A)
EOF
  cat <<EOF

5. GR00T inference server (scripts/groot_server.py; reads GROOT_API_TOKEN from the environment):

   cd "\$GR00T_DIR" && uv run python "$REPO/scripts/groot_server.py" \\
     --model-path "<checkpoint-dir>" \\
     --embodiment-tag NEW_EMBODIMENT \\
     --modality-config-path "$REPO/config/groot/ur12e_config.py" \\
     --port "$SERVER_PORT"

6. Optional: self-hosted $REASON2_MODEL (isolated venv: --with-reason2). Needs >= 32 GB of
   GPU memory (cosmos-reason2 README), so it fits beside GR00T N1.7 on the 96 GB serving GPU
   at the fraction below; never beside Flora or Cosmos Transfer:

   "$REASON2_VENV/bin/vllm" serve "$REASON2_MODEL" \\
     --allowed-local-media-path "\$DATA_ROOT" \\
     --max-model-len "$REASON2_MAX_MODEL_LEN" \\
     --gpu-memory-utilization "$REASON2_GPU_MEM_UTIL" \\
     --media-io-kwargs '{"video": {"num_frames": -1}}' \\
     --reasoning-parser qwen3 \\
     --port "$REASON2_PORT"

7. Verify (exit 0 and "Summary: 0 failure(s)" = ready):

   bash scripts/setup_brev.sh --check
========================================================================
EOF
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if [ "$CHECK_ONLY" = "1" ]; then
  if run_checks; then
    exit 0
  fi
  exit 1
fi

# On any failure: say where it stopped and that re-running is safe (set -e has already stopped the run).
CURRENT_COMPONENT="startup"
on_exit() {
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    log_error "setup_brev.sh stopped (exit $rc) in component '$CURRENT_COMPONENT'; later components did not run."
    log_error "Fix the cause shown above, then re-run the same command: finished steps are skipped or safely redone."
  fi
}
trap on_exit EXIT

log_info "Starting Brev setup (dry_run=$DRY_RUN)"
log_info "Resolved paths:"
log_info "  REPO                  = $REPO"
log_info "  DATA_ROOT             = $DATA_ROOT"
log_info "  GR00T_DIR             = $GR00T_DIR"
log_info "  FLORA_DIR             = $FLORA_DIR"
log_info "  FLORA_REWARDER_VENV   = $FLORA_REWARDER_VENV"
log_info "  FLORA_ANNOTATION_VENV = $FLORA_ANNOTATION_VENV"
log_info "  FLORA_MODEL_CACHE     = $FLORA_MODEL_CACHE"
log_info "  REPO_VENV             = $REPO_VENV"
log_info "  REASON2_VENV          = $REASON2_VENV"
log_info "  HF_HOME               = $HF_HOME"
log_info "  UV_CACHE_DIR          = $UV_CACHE_DIR"
log_info "  PIP_CACHE_DIR         = $PIP_CACHE_DIR"

if [ "$RUN_BASE" = "1" ]; then
  CURRENT_COMPONENT="base"
  setup_base
fi
if [ "$RUN_REPO" = "1" ]; then
  CURRENT_COMPONENT="repo"
  setup_repo
fi
if [ "$RUN_GROOT" = "1" ]; then
  CURRENT_COMPONENT="groot"
  setup_groot
fi
if [ "$RUN_FLORA" = "1" ]; then
  CURRENT_COMPONENT="flora"
  setup_flora
fi
if [ "$RUN_FLORA_WEIGHTS" = "1" ]; then
  CURRENT_COMPONENT="flora-weights"
  setup_flora_weights
fi

if [ "$RUN_REASON2" = "1" ]; then
  CURRENT_COMPONENT="reason2"
  setup_reason2
else
  log_info "[skip] reason2 (optional; pass --with-reason2 or --only reason2 to install isolated vLLM venv at $REASON2_VENV)"
fi

CURRENT_COMPONENT="env helper"
write_env_helper
if [ "$PERSIST_ENV" = "1" ]; then
  persist_env
fi
print_summary

trap - EXIT
if [ "$SETUP_PROBLEMS" -gt 0 ]; then
  log_error "Setup finished with $SETUP_PROBLEMS problem(s) reported above; fix them, re-run, then: bash scripts/setup_brev.sh --check"
  exit 1
fi
