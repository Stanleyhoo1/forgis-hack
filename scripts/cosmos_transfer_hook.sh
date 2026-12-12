#!/usr/bin/env bash
# Executable wrapper around scripts/cosmos_transfer_hook.py for PR #1's scripts/pipeline.sh.
#
# Matches pipeline.sh step 4 verbatim:
#   $TRANSFER_CMD "$WORK"
#
# Example (1-clip smoke benchmark before deciding on full augmentation):
#   TRANSFER_DIR=~/cosmos-transfer2.5 scripts/cosmos_transfer_hook.sh <work> --benchmark-one-clip
#
# Example (wired into scripts/pipeline.sh):
#   TRANSFER_DATASET=<work>/transfer_dataset \
#   TRANSFER_DIR=~/cosmos-transfer2.5 \
#   TRANSFER_CAMERAS=wrist \
#   TRANSFER_COPIES=1 \
#   TRANSFER_OVERSAMPLE_PATTERN='beige|grey|cream|white|ivory' \
#   TRANSFER_OVERSAMPLE_FACTOR=3 \
#   TRANSFER_MAX_CHUNKS=50 \
#   TRANSFER_DISABLE_GUARDRAILS=1 \
#   TRANSFER_CMD="scripts/cosmos_transfer_hook.sh" \
#   GCS_SRC=gs://<bucket>/<path> GR00T_DIR=~/Isaac-GR00T FLORA_DIR=~/Flora \
#   scripts/pipeline.sh <work>
#
# Never stores or prints secrets. Explicit CLI flags override env-var defaults.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"

if [ -z "${PY:-}" ]; then
  PY=python3
  if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
    PY="$VIRTUAL_ENV/bin/python"
  else
    for cfg in "$REPO"/.venv/pyvenv.cfg "$REPO"/*/pyvenv.cfg "$REPO"/.*/pyvenv.cfg; do
      if [ -f "$cfg" ] && [ -x "$(dirname "$cfg")/bin/python" ]; then
        PY="$(dirname "$cfg")/bin/python"
        break
      fi
    done
  fi
fi

ARGS=()
[ -n "${TRANSFER_MODEL:-}" ] && ARGS+=(--model "$TRANSFER_MODEL")
[ -n "${TRANSFER_CAMERAS:-}" ] && ARGS+=(--cameras "$TRANSFER_CAMERAS")
[ -n "${TRANSFER_COPIES:-}" ] && ARGS+=(--copies "$TRANSFER_COPIES")
[ -n "${TRANSFER_MAX_EPISODES:-}" ] && ARGS+=(--max-episodes "$TRANSFER_MAX_EPISODES")
[ -n "${TRANSFER_MAX_CHUNKS:-}" ] && ARGS+=(--max-chunks "$TRANSFER_MAX_CHUNKS")
[ -n "${TRANSFER_FILTER_TASK:-}" ] && ARGS+=(--filter-task "$TRANSFER_FILTER_TASK")
[ -n "${TRANSFER_OVERSAMPLE_PATTERN:-}" ] && ARGS+=(--oversample-pattern "$TRANSFER_OVERSAMPLE_PATTERN")
[ -n "${TRANSFER_OVERSAMPLE_FACTOR:-}" ] && ARGS+=(--oversample-factor "$TRANSFER_OVERSAMPLE_FACTOR")
[ -n "${TRANSFER_RESOLUTION:-}" ] && ARGS+=(--resolution "$TRANSFER_RESOLUTION")
[ -n "${TRANSFER_NUM_STEPS:-}" ] && ARGS+=(--num-steps "$TRANSFER_NUM_STEPS")
[ -n "${TRANSFER_GUIDANCE:-}" ] && ARGS+=(--guidance "$TRANSFER_GUIDANCE")
[ -n "${TRANSFER_EDGE_WEIGHT:-}" ] && ARGS+=(--edge-weight "$TRANSFER_EDGE_WEIGHT")
[ -n "${TRANSFER_VIS_WEIGHT:-}" ] && ARGS+=(--vis-weight "$TRANSFER_VIS_WEIGHT")
[ -n "${TRANSFER_EDGE_THRESHOLD:-}" ] && ARGS+=(--edge-threshold "$TRANSFER_EDGE_THRESHOLD")
[ -n "${TRANSFER_BLUR_STRENGTH:-}" ] && ARGS+=(--blur-strength "$TRANSFER_BLUR_STRENGTH")
[ -n "${TRANSFER_CHUNK_FRAMES:-}" ] && ARGS+=(--chunk-frames "$TRANSFER_CHUNK_FRAMES")
[ -n "${TRANSFER_SEED:-}" ] && ARGS+=(--seed "$TRANSFER_SEED")
[ -n "${TRANSFER_PROMPT_TEMPLATE:-}" ] && ARGS+=(--prompt-template "$TRANSFER_PROMPT_TEMPLATE")
[ -n "${TRANSFER_PROMPTS_FILE:-}" ] && ARGS+=(--prompts-file "$TRANSFER_PROMPTS_FILE")
[ -n "${TRANSFER_NUM_GPUS:-}" ] && ARGS+=(--num-gpus "$TRANSFER_NUM_GPUS")
[ -n "${TRANSFER_BATCH_SIZE:-}" ] && ARGS+=(--batch-size "$TRANSFER_BATCH_SIZE")
[ -n "${TRANSFER_BACKEND:-}" ] && ARGS+=(--backend "$TRANSFER_BACKEND")
[ -n "${TRANSFER_ON_MISMATCH:-}" ] && ARGS+=(--on-mismatch "$TRANSFER_ON_MISMATCH")
[ -n "${TRANSFER_MIN_EDGE_IOU:-}" ] && ARGS+=(--min-edge-iou "$TRANSFER_MIN_EDGE_IOU")

case "${TRANSFER_DISABLE_GUARDRAILS:-0}" in
  1|true|TRUE|yes|YES) ARGS+=(--disable-guardrails) ;;
esac
case "${TRANSFER_CHECK_DEFECT_SURVIVAL:-0}" in
  1|true|TRUE|yes|YES) ARGS+=(--check-defect-survival) ;;
esac
case "${TRANSFER_DRY_RUN:-0}" in
  1|true|TRUE|yes|YES) ARGS+=(--dry-run) ;;
esac
case "${TRANSFER_BENCHMARK_ONE_CLIP:-0}" in
  1|true|TRUE|yes|YES) ARGS+=(--benchmark-one-clip) ;;
esac

if [ -n "${TRANSFER_EXTRA_ARGS:-}" ]; then
  # Intentional word splitting for space-separated extra CLI flags
  # shellcheck disable=SC2206
  EXTRA_ARR=($TRANSFER_EXTRA_ARGS)
  ARGS+=(${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"})
fi

exec "$PY" "$REPO/scripts/cosmos_transfer_hook.py" ${ARGS[@]+"${ARGS[@]}"} ${@+"$@"}
