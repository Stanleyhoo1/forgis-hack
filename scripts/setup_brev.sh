#!/usr/bin/env bash
# Brev RTX PRO 6000 (96 GB) environment bootstrap for Forgis x NVIDIA Physical AI Hackathon.
#
# Prepares everything required by:
#   - PR #1: scripts/pipeline.sh, scripts/train_groot.sh, scripts/mcap_to_lerobot.py, scripts/flora_steps.py
#   - PR #3: scripts/groot_server.py, forgis/groot_client.py
#   - Official NVlabs/Flora (.venv-annotation and .venv-rewarder kept strictly separate)
#   - Official NVIDIA/Isaac-GR00T (uv sync --python 3.12)
#   - Optional nvidia/Cosmos-Reason2-8B vLLM serving venv (strictly isolated)
#
# Usage:
#   bash scripts/setup_brev.sh [OPTIONS]
#   bash scripts/setup_brev.sh --dry-run
#   bash scripts/setup_brev.sh --check
#   bash scripts/setup_brev.sh --only base,repo,groot,flora
#   bash scripts/setup_brev.sh --with-reason2
#
# Never stores or prints secrets. Export HF_TOKEN / GROOT_API_TOKEN interactively or via
# your shell session before running pipeline.sh / groot_server.py / vllm serve.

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

detect_data_root() {
  if [ -n "${DATA_ROOT:-}" ]; then
    strip_trailing_slash "$DATA_ROOT"
    return 0
  fi

  local best_dir
  best_dir="$(strip_trailing_slash "$HOME")"
  local best_kb
  best_kb="$(free_kb_for_path "$best_dir")"
  best_kb="${best_kb:-0}"

  local df_lines fs avail mp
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
      if [ "$avail" -gt "$best_kb" ]; then
        best_kb="$avail"
        if [ "${mp%/}" = "${HOME%/}" ]; then
          best_dir="${HOME%/}"
        else
          best_dir="${mp%/}/forgis-brev"
        fi
      fi
    fi
  done <<EOF
$df_lines
EOF

  # Also check common Brev / cloud large-volume paths explicitly in case they are subdirs of a mount.
  local candidate cand_kb
  for candidate in /ephemeral /data /workspace /mnt/data /mnt /scratch /nvme; do
    if [ -d "$candidate" ] && [ -w "$candidate" ]; then
      cand_kb="$(free_kb_for_path "$candidate")"
      cand_kb="${cand_kb:-0}"
      if [ "$cand_kb" -gt "$best_kb" ]; then
        best_kb="$cand_kb"
        best_dir="${candidate%/}/forgis-brev"
      fi
    fi
  done

  printf '%s' "$best_dir"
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
                        GR00T_DIR, FLORA_DIR/.venv-rewarder, FLORA_DIR/.venv-annotation,
                        repo venv/deps, scripts/groot_server.py, and optional Reason 2.
  --only <components>   Comma-separated subset of components to install:
                        base,repo,groot,flora,reason2
                        (may also be passed as --only=base,flora).
  --with-reason2        Include optional isolated vLLM venv for nvidia/Cosmos-Reason2-8B
                        (also makes Reason 2 required under --check).
  --skip-reason2        Skip optional nvidia/Cosmos-Reason2-8B vLLM venv (default
                        unless --with-reason2, WITH_REASON2=1, or --only reason2).
  -h, --help            Show this help message and exit.

Components:
  base      Disk check, cache dirs, apt deps (git-lfs, ffmpeg, build-essential, GL),
            uv, and Google Cloud CLI (gcloud/gsutil for gcloud storage rsync).
  repo      Isolated repo venv ($REPO/.venv, auto-discovered by pipeline.sh) with
            mcap, mcap-ros2-support, numpy, pandas, pyarrow, pillow, pyzmq,
            msgpack, msgpack-numpy, pytest; checks PR #1 and PR #3 presence.
  groot     Idempotent NVIDIA/Isaac-GR00T clone (--recurse-submodules) +
            uv sync --python 3.12 + import & groot_server.py runtime checks.
  flora     Idempotent NVlabs/Flora clone + TWO separate Python 3.12 venvs per
            official Flora README/AGENTS.md:
              - $FLORA_DIR/.venv-annotation (torch==2.11.0 torchvision==0.26.0 cu128
                + captioner/batch_utils/requirements.txt)
              - $FLORA_DIR/.venv-rewarder (rewarder/batch_utils/requirements.txt)
  reason2   Optional isolated venv ($REASON2_VENV) with vllm>=0.11.0 and
            transformers>=4.57.0 for serving nvidia/Cosmos-Reason2-8B without
            conflicting with GR00T or Flora.

Configurable environment variables (all optional):
  DATA_ROOT                     Base dir on largest writable disk (default: auto-detected)
  MIN_FREE_GB                   Free-space warning threshold in GiB (default: 500)
  GR00T_DIR                     Isaac-GR00T checkout path (canonical in pipeline.sh;
                                default: $DATA_ROOT/Isaac-GR00T; GROOT_DIR also accepted
                                as a fallback alias if GR00T_DIR is unset)
  FLORA_DIR                     NVlabs/Flora checkout path (canonical in pipeline.sh;
                                default: $DATA_ROOT/Flora)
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
  bash scripts/setup_brev.sh --with-reason2
  bash scripts/setup_brev.sh --only flora,groot
  DATA_ROOT=/ephemeral/forgis bash scripts/setup_brev.sh --dry-run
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
        log_error "--only requires a comma-separated component list (base,repo,groot,flora,reason2)"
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
        log_error "--only= requires a comma-separated component list (base,repo,groot,flora,reason2)"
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

export HF_HOME UV_CACHE_DIR PIP_CACHE_DIR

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
      reason2) RUN_REASON2=1; selected_any=1 ;;
      '')
        IFS="$OLD_IFS"
        log_error "Empty component in --only '$ONLY_SPEC' (valid: base,repo,groot,flora,reason2)"
        exit 2
        ;;
      *)
        IFS="$OLD_IFS"
        log_error "Unknown component '$comp' in --only (valid: base,repo,groot,flora,reason2)"
        exit 2
        ;;
    esac
  done
  IFS="$OLD_IFS"
  if [ "$selected_any" = "0" ]; then
    log_error "No components selected in --only '$ONLY_SPEC' (valid: base,repo,groot,flora,reason2)"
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

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
check_disk_space() {
  local free_gb
  free_gb="$(free_gb_for_path "$DATA_ROOT")"
  log_info "DATA_ROOT=$DATA_ROOT (available: ${free_gb} GiB; recommended >= ${MIN_FREE_GB} GiB for ~130 GB Flora weights + Transfer + GR00T + episodes)"
  if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    log_warn "Free disk space at $DATA_ROOT is ${free_gb} GiB (< ${MIN_FREE_GB} GiB). Attach or point DATA_ROOT to a larger volume before downloading Flora weights (~130 GB) and training checkpoints."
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
    local dirty
    dirty="$(git -C "$dest" status --porcelain 2>/dev/null || true)"
    if [ -n "$dirty" ]; then
      log_warn "$label ($dest) has uncommitted local edits; leaving working tree untouched (never clobbering)."
      return 0
    elif ! git -C "$dest" symbolic-ref -q HEAD >/dev/null 2>&1; then
      log_warn "$label ($dest) is on a detached HEAD; leaving checkout untouched."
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
    run_sudo apt-get update
    run_sudo apt-get install -y \
      git git-lfs curl ca-certificates gnupg apt-transport-https \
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
    run_sudo apt-get update
    run_sudo apt-get install -y google-cloud-cli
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

  # Verify PR #3 scripts/groot_server.py runtime imports including JPEG decoder (cv2 or PIL),
  # without mutating Isaac-GR00T pyproject.toml.
  if [ "$DRY_RUN" = "1" ]; then
    run_in_dir "$GR00T_DIR" uv run --no-sync python -c "import gr00t.eval.run_gr00t_server, tyro, zmq, msgpack, msgpack_numpy; print('groot_server deps OK')"
    run_shell "(cd $(printf '%q' "$GR00T_DIR") && (uv run --no-sync python -c \"import cv2\" || uv run --no-sync python -c \"from PIL import Image\"))"
  else
    if ! (cd "$GR00T_DIR" && uv run --no-sync python -c "import gr00t.eval.run_gr00t_server, tyro, zmq, msgpack, msgpack_numpy" >/dev/null 2>&1); then
      log_warn "One or more PR #3 scripts/groot_server.py deps (e.g. msgpack_numpy) are not bundled in Isaac-GR00T's uv.lock."
      log_info "Launch scripts/groot_server.py with: uv run --with msgpack-numpy python \"$REPO/scripts/groot_server.py\" ..."
    elif ! (cd "$GR00T_DIR" && (uv run --no-sync python -c "import cv2" >/dev/null 2>&1 || uv run --no-sync python -c "from PIL import Image" >/dev/null 2>&1)); then
      log_warn "Neither cv2 nor PIL (Pillow) is importable in GR00T_DIR (required by forgis/groot_client.py JPEG decoding in scripts/groot_server.py)."
    else
      log_ok "Isaac-GR00T env has all scripts/groot_server.py runtime + JPEG decoder deps"
    fi
  fi

  if [ -z "${HF_TOKEN:-}" ] && [ ! -f "$HF_HOME/token" ] && [ ! -f "$HOME/.cache/huggingface/token" ]; then
    log_warn "HF_TOKEN is not set and no cached Hugging Face token was found. $BASE_MODEL and nvidia/Cosmos-Reason2-2B are gated models: accept their licenses on Hugging Face and run 'export HF_TOKEN=...' or 'uv run huggingface-cli login'."
  fi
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

  log_info "Flora weights (~130 GB) download automatically to HF_HOME=$HF_HOME on first inference."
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

  # 2. Disk space
  local free_gb
  free_gb="$(free_gb_for_path "$DATA_ROOT")"
  if [ "$free_gb" -ge "$MIN_FREE_GB" ]; then
    _ok "Disk space on DATA_ROOT ($DATA_ROOT): ${free_gb} GiB free (>= ${MIN_FREE_GB} GiB)"
  else
    _warn "Disk space on DATA_ROOT ($DATA_ROOT): ${free_gb} GiB free (< ${MIN_FREE_GB} GiB recommended for ~130 GB Flora weights + Transfer + GR00T)"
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
      _ok "GR00T_DIR uv environment imports gr00t"
      if (cd "$GR00T_DIR" && uv run --no-sync python -c "import gr00t.eval.run_gr00t_server, tyro, zmq, msgpack, msgpack_numpy" >/dev/null 2>&1) \
         && (cd "$GR00T_DIR" && (uv run --no-sync python -c "import cv2" >/dev/null 2>&1 || uv run --no-sync python -c "from PIL import Image" >/dev/null 2>&1)); then
        _ok "GR00T_DIR uv environment imports groot_server.py deps (tyro, zmq, msgpack, msgpack_numpy, cv2/PIL)"
      else
        _warn "GR00T_DIR uv environment missing one of scripts/groot_server.py deps (check msgpack_numpy and cv2/PIL; use 'uv run --with msgpack-numpy python ...')"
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

  if [ -x "$FLORA_REWARDER_VENV/bin/python" ]; then
    if "$FLORA_REWARDER_VENV/bin/python" -c "import torch" >/dev/null 2>&1; then
      _ok "Flora rewarder venv ready: $FLORA_REWARDER_VENV"
    else
      _fail "Flora rewarder venv exists ($FLORA_REWARDER_VENV) but cannot import torch"
    fi
  else
    _fail "Flora rewarder venv missing: $FLORA_REWARDER_VENV (expected by pipeline.sh step 3)"
  fi

  if [ -x "$FLORA_ANNOTATION_VENV/bin/python" ]; then
    if "$FLORA_ANNOTATION_VENV/bin/python" -c "import torch, torchvision" >/dev/null 2>&1; then
      _ok "Flora annotation venv ready: $FLORA_ANNOTATION_VENV"
    else
      _fail "Flora annotation venv exists ($FLORA_ANNOTATION_VENV) but cannot import torch/torchvision"
    fi
  else
    _fail "Flora annotation venv missing: $FLORA_ANNOTATION_VENV (expected by pipeline.sh step 3)"
  fi

  # 6. Repo venv & Python deps (matches pipeline.sh PY discovery)
  local repo_py="" cfg
  if [ -n "${PY:-}" ] && [ -x "$PY" ]; then
    repo_py="$PY"
  elif [ -x "$REPO_VENV/bin/python" ]; then
    repo_py="$REPO_VENV/bin/python"
  elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
    repo_py="$VIRTUAL_ENV/bin/python"
  else
    for cfg in "$REPO"/.venv/pyvenv.cfg "$REPO"/*/pyvenv.cfg "$REPO"/.*/pyvenv.cfg; do
      if [ -f "$cfg" ] && [ -x "$(dirname "$cfg")/bin/python" ]; then
        repo_py="$(dirname "$cfg")/bin/python"
        break
      fi
    done
  fi

  if [ -n "$repo_py" ]; then
    if "$repo_py" -c "import mcap, mcap_ros2, numpy, pandas, pyarrow, PIL, zmq, msgpack, msgpack_numpy" >/dev/null 2>&1; then
      _ok "Repo Python deps OK ($repo_py)"
    else
      _fail "Repo Python ($repo_py) is missing one or more required packages (mcap, mcap-ros2-support, numpy, pandas, pyarrow, pillow, pyzmq, msgpack, msgpack-numpy)"
    fi
  else
    _fail "Repo virtualenv missing at $REPO_VENV (run setup_brev.sh --only repo)"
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
  if [ -n "${HF_TOKEN:-}" ] || [ -f "$HF_HOME/token" ] || [ -f "$HOME/.cache/huggingface/token" ]; then
    _ok "Hugging Face auth detected (env or cached token)"
  else
    _warn "No Hugging Face token detected (export HF_TOKEN or run huggingface-cli login for gated GR00T-N1.7 / Cosmos-Reason2 / Flora downloads)"
  fi

  if [ -n "${GROOT_API_TOKEN:-}" ]; then
    _ok "GROOT_API_TOKEN is set"
  else
    _warn "GROOT_API_TOKEN is unset (recommended before starting scripts/groot_server.py on a WAN-reachable port)"
  fi

  if [ -n "${GOOGLE_APPLICATION_CREDENTIALS:-}" ] && [ -f "$GOOGLE_APPLICATION_CREDENTIALS" ]; then
    _ok "GOOGLE_APPLICATION_CREDENTIALS file exists"
  elif command -v gcloud >/dev/null 2>&1 && [ -n "$(gcloud auth list --filter=status:ACTIVE --format='value(account)' 2>/dev/null || true)" ]; then
    _ok "Active gcloud account configured"
  else
    _warn "No active gcloud auth detected (activate service account with: gcloud auth activate-service-account --key-file ~/.config/forgis/team_key.json)"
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
  cat > "$BREV_ENV_FILE" <<EOF
# Generated by scripts/setup_brev.sh (non-secret paths only; never put tokens here).
export DATA_ROOT=$(printf '%q' "$DATA_ROOT")
export GR00T_DIR=$(printf '%q' "$GR00T_DIR")
export FLORA_DIR=$(printf '%q' "$FLORA_DIR")
export HF_HOME=$(printf '%q' "$HF_HOME")
export UV_CACHE_DIR=$(printf '%q' "$UV_CACHE_DIR")
export PIP_CACHE_DIR=$(printf '%q' "$PIP_CACHE_DIR")
export REPO_VENV=$(printf '%q' "$REPO_VENV")
export REASON2_VENV=$(printf '%q' "$REASON2_VENV")
export REASON2_GPU_MEM_UTIL=$(printf '%q' "$REASON2_GPU_MEM_UTIL")
export BASE_MODEL=$(printf '%q' "$BASE_MODEL")
export SERVER_PORT=$(printf '%q' "$SERVER_PORT")
EOF
  if [ -n "${CUDA_HOME:-}" ]; then
    printf 'export CUDA_HOME=%q\n' "$CUDA_HOME" >> "$BREV_ENV_FILE"
  fi
  log_ok "Wrote non-secret env helper: $BREV_ENV_FILE"
}

print_summary() {
  cat <<EOF

========================================================================
Brev Setup Summary (Forgis x NVIDIA Physical AI Hackathon)
========================================================================

1. Export these environment variables before running scripts/pipeline.sh
   (note: pipeline.sh reads GR00T_DIR with ZEROS '00', while groot_server.py
    reads GROOT_API_TOKEN with letter 'OO'):

   # Or simply: source "$BREV_ENV_FILE"
   export DATA_ROOT="$DATA_ROOT"
   export GR00T_DIR="$GR00T_DIR"
   export FLORA_DIR="$FLORA_DIR"
   export HF_HOME="$HF_HOME"
   export UV_CACHE_DIR="$UV_CACHE_DIR"
   export PIP_CACHE_DIR="$PIP_CACHE_DIR"
   export GCS_SRC="gs://hackathon-nvidia/<episodes-prefix>"
   # Optional: export SKILLS_SRC="gs://hackathon-nvidia/<skills-prefix>"
   # Export secrets interactively (never commit them):
   # export HF_TOKEN="<your-huggingface-token>"
   # export GROOT_API_TOKEN="<your-groot-api-token>"

   # Authenticate GCS for pipeline.sh step 1 (keep team_key.json outside the repo):
   gcloud auth activate-service-account --key-file ~/.config/forgis/team_key.json

2. Smoke-test pipeline.sh (GCS rsync + MCAP convert + Flora Rewarder/Captioner +
   GR00T stats, skipping GPU fine-tuning):

   SKIP=6 bash scripts/pipeline.sh "\$DATA_ROOT/work"

   Full training run (with optional server restart on GPU A via RESTART_SERVER=1):

   bash scripts/pipeline.sh "\$DATA_ROOT/work"

3. Launch PR #3 GR00T JPEG-capable inference server (scripts/groot_server.py):

   cd "\$GR00T_DIR"
   GROOT_API_TOKEN="<your-groot-api-token>" uv run python "$REPO/scripts/groot_server.py" \\
     --model-path "<checkpoint-dir>" \\
     --embodiment-tag NEW_EMBODIMENT \\
     --modality-config-path "$REPO/config/groot/ur12e_config.py" \\
     --port "$SERVER_PORT"

4. Optional: launch self-hosted $REASON2_MODEL vLLM server (isolated venv;
   ~18-24 GB VRAM BF16, can co-exist with GR00T N1.7 on the 96 GB serving GPU,
   never co-run with Flora or Cosmos Transfer):

   # Install isolated venv first if skipped:
   # bash scripts/setup_brev.sh --only reason2
   HF_HOME="\$HF_HOME" "$REASON2_VENV/bin/vllm" serve "$REASON2_MODEL" \\
     --allowed-local-media-path "\$DATA_ROOT" \\
     --max-model-len "$REASON2_MAX_MODEL_LEN" \\
     --gpu-memory-utilization "$REASON2_GPU_MEM_UTIL" \\
     --media-io-kwargs '{"video": {"num_frames": -1}}' \\
     --reasoning-parser qwen3 \\
     --port "$REASON2_PORT"

5. Re-verify the environment anytime:

   bash scripts/setup_brev.sh --check
========================================================================
EOF
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if [ "$CHECK_ONLY" = "1" ]; then
  run_checks
  exit $?
fi

log_info "Starting Brev setup (dry_run=$DRY_RUN)"
log_info "Resolved paths:"
log_info "  REPO                  = $REPO"
log_info "  DATA_ROOT             = $DATA_ROOT"
log_info "  GR00T_DIR             = $GR00T_DIR"
log_info "  FLORA_DIR             = $FLORA_DIR"
log_info "  FLORA_REWARDER_VENV   = $FLORA_REWARDER_VENV"
log_info "  FLORA_ANNOTATION_VENV = $FLORA_ANNOTATION_VENV"
log_info "  REPO_VENV             = $REPO_VENV"
log_info "  REASON2_VENV          = $REASON2_VENV"
log_info "  HF_HOME               = $HF_HOME"
log_info "  UV_CACHE_DIR          = $UV_CACHE_DIR"
log_info "  PIP_CACHE_DIR         = $PIP_CACHE_DIR"

if [ "$RUN_BASE" = "1" ]; then
  setup_base
fi
if [ "$RUN_REPO" = "1" ]; then
  setup_repo
fi
if [ "$RUN_GROOT" = "1" ]; then
  setup_groot
fi
if [ "$RUN_FLORA" = "1" ]; then
  setup_flora
fi

if [ "$RUN_REASON2" = "1" ]; then
  setup_reason2
else
  log_info "[skip] reason2 (optional; pass --with-reason2 or --only reason2 to install isolated vLLM venv at $REASON2_VENV)"
fi

write_env_helper
print_summary
