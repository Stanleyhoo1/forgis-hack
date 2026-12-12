#!/usr/bin/env bash
# Episodes to a fine-tuned GR00T N1.7 checkpoint, in one command. Run on the GPU box (Brev) from this repo's root.
#
#   GR00T_DIR=~/Isaac-GR00T scripts/train_groot.sh ~/episodes data/lerobot/kitting runs/kitting [extra launch_finetune args]
#
# 1. scripts/mcap_to_lerobot.py: MCAP episodes to a GR00T LeRobot v2 dataset (split at the inspection pause, cam1 turned upright)
# 2. Isaac-GR00T gr00t/data/stats.py: meta/stats.json and meta/relative_stats.json
# 3. Isaac-GR00T gr00t/experiment/launch_finetune.py with config/groot/ur12e_config.py
# Needs Isaac-GR00T installed (uv sync) at $GR00T_DIR, and this repo's venv (or any python) with mcap, pandas, pyarrow.
set -euo pipefail
EPISODES=${1:?episodes folder}; DATASET=${2:?dataset folder}; OUT=${3:?output folder}; shift 3
REPO=$(cd "$(dirname "$0")/.." && pwd)
GR00T_DIR=${GR00T_DIR:?set GR00T_DIR to your Isaac-GR00T checkout}
if [ -z "${PY:-}" ]; then
  PY=python3
  [ -n "${VIRTUAL_ENV:-}" ] && PY="$VIRTUAL_ENV/bin/python"
  if [ -z "${VIRTUAL_ENV:-}" ]; then
    for cfg in "$REPO"/.venv/pyvenv.cfg "$REPO"/*/pyvenv.cfg "$REPO"/.*/pyvenv.cfg; do
      [ -x "$(dirname "$cfg")/bin/python" ] && { PY="$(dirname "$cfg")/bin/python"; break; }
    done
  fi
fi
CONFIG="$REPO/config/groot/ur12e_config.py"
DATASET=$(realpath -m "$DATASET"); OUT=$(realpath -m "$OUT")

"$PY" "$REPO/scripts/mcap_to_lerobot.py" "$EPISODES" --out "$DATASET" --flip cam1
cd "$GR00T_DIR"
uv run python gr00t/data/stats.py --dataset-path "$DATASET" --embodiment-tag NEW_EMBODIMENT --modality-config-path "$CONFIG"
NUM_GPUS=${NUM_GPUS:-1}
if [ "$NUM_GPUS" = "1" ]; then
  # one GPU: keep HF Trainer from wrapping the model in DataParallel (as Isaac-GR00T's examples/finetune.sh does)
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  LAUNCH=(uv run python)
else
  LAUNCH=(uv run torchrun --nproc_per_node="$NUM_GPUS" --master_port="${MASTER_PORT:-29500}")
fi
"${LAUNCH[@]}" gr00t/experiment/launch_finetune.py \
  --base-model-path "${BASE_MODEL:-nvidia/GR00T-N1.7-3B}" \
  --dataset-path "$DATASET" \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path "$CONFIG" \
  --num-gpus "$NUM_GPUS" \
  --output-dir "$OUT" \
  --save-total-limit 3 --save-steps "${SAVE_STEPS:-1000}" --max-steps "${MAX_STEPS:-5000}" \
  --global-batch-size "${BATCH:-32}" \
  --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
  "$@"
