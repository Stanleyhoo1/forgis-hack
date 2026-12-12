#!/usr/bin/env bash
# Set up a fresh Ubuntu GPU box (Brev, RTX PRO 6000) for the Isaac Sim side of the twin. Idempotent: every step
# checks first and skips what is already there. No secrets: never copy the repo's .env to the box.
#
# 0. From the laptop, copy the repo (the twin isn't committed yet; leave out venvs, data and .env):
#      rsync -a --exclude .env --exclude '.venv' --exclude venv --exclude data --exclude '.git' \
#        ~/forgis-hack/ BOX:~/forgis-hack/
# 1. On the box:
#      bash ~/forgis-hack/sim/isaac/setup_gpu_box.sh --dry-run     # print what it would do
#      bash ~/forgis-hack/sim/isaac/setup_gpu_box.sh [--warmup]    # do it (pip route, NOTES.md 1.2)
#      bash ~/forgis-hack/sim/isaac/setup_gpu_box.sh --container   # container route instead (NOTES.md 1.3)
# 2. Then: source ~/isaac-venv/bin/activate && cd ~/forgis-hack && python sim/isaac/smoke_test.py
#
# Options: --dry-run  --venv DIR (default ~/isaac-venv)  --repo DIR (default: this script's repo)
#          --container  --warmup (first launch: 5-15 min of shader compiling)  --no-apt  --sim-venv (also make
#          sim/.venv for write_dataset.py)  --force (go on although a pre-check failed)
set -euo pipefail

DRY_RUN=0
CONTAINER=0
WARMUP=0
APT=1
SIM_VENV=0
FORCE=0
VENV="${HOME}/isaac-venv"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ISAAC_VERSION="6.2.0.0"
ISAAC_IMAGE="nvcr.io/nvidia/isaac-sim:6.2.0.1"
TORCH_PKGS=(torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0)
TORCH_INDEX="https://download.pytorch.org/whl/cu128"
MIN_DRIVER="580.95"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --container) CONTAINER=1 ;;
    --warmup) WARMUP=1 ;;
    --no-apt) APT=0 ;;
    --sim-venv) SIM_VENV=1 ;;
    --force) FORCE=1 ;;
    --venv) VENV="$2"; shift ;;
    --repo) REPO="$2"; shift ;;
    -h|--help) sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

say() { printf '\n== %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
# run CMD...: print it, and run it unless --dry-run
run() {
  printf '+ %s\n' "$*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then "$@"; fi
}
# run_sh 'shell text': same for a command with pipes or redirections
run_sh() {
  printf '+ %s\n' "$1"
  if [[ "${DRY_RUN}" -eq 0 ]]; then bash -c "$1"; fi
}
# version_ge A B: A >= B (awk, not head, so no SIGPIPE under pipefail)
version_ge() { [[ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | awk 'NR==1')" == "$2" ]]; }

FAILED=0
fail_check() { warn "$*"; FAILED=1; }

# ------------------------------------------------------------------------------------------------ pre-checks
say "Pre-checks (NOTES.md 1.1)"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | awk 'NR==1')"
  echo "GPU: ${GPU_LINE}"
  DRIVER="$(echo "${GPU_LINE}" | cut -d, -f2 | tr -d ' ')"
  if ! version_ge "${DRIVER}" "${MIN_DRIVER}"; then
    fail_check "driver ${DRIVER} < ${MIN_DRIVER}: Isaac Sim 6.2 is tested on 595.58.03 (R580 580.95.05 also validated)"
  fi
  case "${GPU_LINE}" in
    *A100*|*H100*|*H200*|*B200*) fail_check "no RT cores on this GPU: Isaac Sim's RTX renderer needs an RTX GPU" ;;
  esac
else
  fail_check "nvidia-smi not found: no NVIDIA driver"
fi
GLIBC="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
[[ -n "${GLIBC}" ]] || GLIBC="$(ldd --version 2>&1 | awk 'NR==1{print $NF}')"
[[ -n "${GLIBC}" ]] || GLIBC=0
echo "glibc ${GLIBC}"
version_ge "${GLIBC}" "2.35" || fail_check "glibc ${GLIBC} < 2.35: the isaacsim wheels need manylinux_2_35"
FREE_GB="$(df -BG --output=avail "${HOME}" | tail -1 | tr -dc '0-9')"
echo "free disk in ${HOME}: ${FREE_GB} GB"
[[ "${FREE_GB}" -ge 60 ]] || warn "under 60 GB free: Isaac Sim needs ~25-35 GB installed plus caches and episodes"
ICD=""
for f in /usr/share/vulkan/icd.d/nvidia*.json /etc/vulkan/icd.d/nvidia*.json; do  # nvidia_icd(.x86_64).json
  [[ -f "$f" ]] && ICD="$f"
done
if [[ -n "${ICD}" ]]; then echo "Vulkan ICD: ${ICD}"; else
  fail_check "no nvidia_icd.json: the RTX renderer needs the NVIDIA Vulkan driver (a compute-only driver lacks it)"
fi
for f in sim/cell.yaml sim/twin/model.py sim/twin/scene.py sim/twin/lerobot_writer.py sim/assets/ur12e_2f140.urdf \
         sim/assets/ur_calibration.yaml sim/isaac/requirements-isaac.txt sim/isaac/requirements-twin.txt \
         config/calibration/cam2.json assets/cad/README.md; do
  [[ -f "${REPO}/${f}" ]] || fail_check "missing ${REPO}/${f}: copy the repo first (see the top of this script)"
done
[[ -f "${REPO}/sim/twin/trajectory.py" ]] || warn "sim/twin/trajectory.py missing: gen_episodes.py needs it"
[[ -e "${REPO}/.env" ]] && warn "${REPO}/.env exists on this box: it holds team tokens, delete it unless you need it"
if [[ "${FAILED}" -ne 0 && "${FORCE}" -eq 0 && "${DRY_RUN}" -eq 0 ]]; then
  echo "pre-checks failed (see warnings); fix them or pass --force" >&2
  exit 1
fi

# ------------------------------------------------------------------------------------------------ system packages
if [[ "${APT}" -eq 1 ]]; then
  say "System packages: ffmpeg (dataset writer), vulkan-tools, libglu1-mesa, libxt6 (Kit on minimal images)"
  MISSING=()
  for p in ffmpeg vulkan-tools libglu1-mesa libxt6; do
    dpkg -s "$p" >/dev/null 2>&1 || MISSING+=("$p")
  done
  if [[ ${#MISSING[@]} -gt 0 ]]; then
    run sudo apt-get update
    run sudo apt-get install -y "${MISSING[@]}"
  else
    echo "all present"
  fi
fi

# ------------------------------------------------------------------------------------------------ container route
if [[ "${CONTAINER}" -eq 1 ]]; then
  say "Container route (NOTES.md 1.3): ${ISAAC_IMAGE}"
  if docker image inspect "${ISAAC_IMAGE}" >/dev/null 2>&1; then echo "image present"; else run docker pull "${ISAAC_IMAGE}"; fi
  run mkdir -p "${HOME}/docker/isaac-sim/cache/main" "${HOME}/docker/isaac-sim/cache/computecache" \
    "${HOME}/docker/isaac-sim/cache/kit" "${HOME}/docker/isaac-sim/config" "${HOME}/docker/isaac-sim/data" \
    "${HOME}/docker/isaac-sim/logs" "${HOME}/docker/isaac-sim/pkg" "${HOME}/.cache/ov/hub" "${HOME}/sim_out"
  run sudo chown -R 1234:1234 "${HOME}/docker/isaac-sim" "${HOME}/.cache/ov/hub" "${HOME}/sim_out"
  cat <<EOF

Start it (the image runs as uid 1234; the repo and ~/sim_out are mounted):
  docker run --name isaac-sim --entrypoint bash -it --rm --gpus all --network=host -u 1234:1234 \\
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \\
    -v ${HOME}/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw \\
    -v ${HOME}/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \\
    -v ${HOME}/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw \\
    -v ${HOME}/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \\
    -v ${HOME}/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \\
    -v ${HOME}/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \\
    -v ${HOME}/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \\
    -v ${HOME}/.cache/ov/hub:/var/cache/hub:rw \\
    -v ${REPO}:/workspace/forgis-hack:rw -v ${HOME}/sim_out:/workspace/sim_out:rw \\
    ${ISAAC_IMAGE}
Inside:
  cd /workspace/forgis-hack
  /isaac-sim/python.sh -m pip freeze > /tmp/isaac-constraints.txt
  /isaac-sim/python.sh -m pip install -r sim/isaac/requirements-twin.txt -c /tmp/isaac-constraints.txt
  /isaac-sim/python.sh sim/isaac/smoke_test.py --out /workspace/sim_out/smoke
(the container has no ffmpeg: write the dataset outside it, with sim/.venv: --sim-venv)
EOF
fi

# ------------------------------------------------------------------------------------------------ pip route
if [[ "${CONTAINER}" -eq 0 ]]; then
  say "uv"
  if command -v uv >/dev/null 2>&1; then uv --version; else
    run_sh 'curl -LsSf https://astral.sh/uv/install.sh | sh'
    export PATH="${HOME}/.local/bin:${PATH}"
  fi

  say "Isaac Sim ${ISAAC_VERSION} venv: ${VENV} (Python 3.12)"
  if [[ -x "${VENV}/bin/python" ]]; then echo "venv present"; else run uv venv "${VENV}" --python 3.12; fi
  PY="${VENV}/bin/python"
  export OMNI_KIT_ACCEPT_EULA=YES
  if grep -q OMNI_KIT_ACCEPT_EULA "${HOME}/.bashrc" 2>/dev/null; then :; else
    run_sh "echo 'export OMNI_KIT_ACCEPT_EULA=YES' >> '${HOME}/.bashrc'"
  fi

  if [[ -x "${PY}" ]] && "${PY}" -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('2.11.0') else 1)" 2>/dev/null; then
    echo "torch 2.11.0 present"
  else
    # isaacsim-core pins torch==2.11.0; PyPI's build is the CUDA 13 one, so take the cu128 build first (NOTES.md 1.2)
    run uv pip install --python "${PY}" "${TORCH_PKGS[@]}" --index-url "${TORCH_INDEX}"
  fi

  if [[ -x "${PY}" ]] && [[ "$(uv pip show --python "${PY}" isaacsim 2>/dev/null | awk '/^Version:/{print $2}')" == "${ISAAC_VERSION}" ]]; then
    echo "isaacsim ${ISAAC_VERSION} present"
  else
    run uv pip install --python "${PY}" -r "${REPO}/sim/isaac/requirements-isaac.txt" --index-strategy unsafe-best-match
  fi

  say "Twin packages in the Isaac venv (pandas, pyarrow, pycollada), Isaac's pins held"
  if [[ -x "${PY}" ]] && "${PY}" -c "import pandas, pyarrow, collada" 2>/dev/null; then echo "present"; else
    CONSTRAINTS="${VENV}/isaac-constraints.txt"
    run_sh "uv pip freeze --python '${PY}' > '${CONSTRAINTS}'"
    run uv pip install --python "${PY}" -r "${REPO}/sim/isaac/requirements-twin.txt" -c "${CONSTRAINTS}"
  fi

  if [[ "${DRY_RUN}" -eq 0 ]]; then
    say "Import check (no Kit start): sim.twin with Isaac's numpy"
    (cd "${REPO}" && "${PY}" -c "
import numpy, trimesh, cv2, scipy, pandas
from sim.twin import model, scene
r = model.Ur12e(); print('numpy', numpy.__version__, 'trimesh', trimesh.__version__, 'cv2', cv2.__version__)
print('FK home tcp', r.fk(r.home)[:3, 3].round(4))
")
  fi

  if [[ "${WARMUP}" -eq 1 ]]; then
    say "First launch: shader cache warm-up (5-15 min, once)"
    run "${PY}" -c "from isaacsim import SimulationApp; a = SimulationApp({'headless': True}); a.close()"
  fi
fi

# ------------------------------------------------------------------------------------------------ sim/.venv (writer)
if [[ "${SIM_VENV}" -eq 1 ]]; then
  say "sim/.venv for write_dataset.py (CPU side, system ffmpeg)"
  if [[ -x "${REPO}/sim/.venv/bin/python" ]]; then echo "present"; else
    run_sh "cd '${REPO}' && uv venv sim/.venv --python 3.12"
  fi
  run_sh "cd '${REPO}' && uv pip install --python sim/.venv/bin/python -r sim/requirements.txt"
fi

say "Next"
cat <<EOF
  source ${VENV}/bin/activate && cd ${REPO}
  python sim/isaac/smoke_test.py --out ~/sim_out/smoke            # proves the install, ~3-5 min once warm
  python sim/isaac/gen_episodes.py --n 20 --out ~/sim_out/stage1 --seed 1 --cam1 render
  python sim/isaac/write_dataset.py --frames ~/sim_out/stage1 --dataset ~/sim_out/lerobot_sim_stage1
  (several processes: same --out/--seed with --shard 0/4 .. 3/4; stop them before training needs the GPU)
EOF
