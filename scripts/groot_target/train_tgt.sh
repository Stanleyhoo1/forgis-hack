#!/usr/bin/env bash
# Target-conditioned GR00T N1.7 post-training for the learned stage 1: ovr-wt/scripts/pipeline.sh step 6 (run 3b's
# launch_finetune flags: base nvidia/GR00T-N1.7-3B, batch 32, color jitter brightness 0.3 contrast 0.4 saturation 0.5
# hue 0.08, launch_finetune defaults otherwise, incl. state_dropout_prob 0.2) with the target modality config
# (config/groot/ur12e_target_config.py: state single_arm + gripper + target) and the relabelled datasets
# (relabel_target.py). Then step 7: open-loop eval of the newest checkpoint on $HELDOUT, if given.
#
#   DATASETS=<ds>[:<ds>...] OUT=<run dir> [MAX_STEPS=3000 SAVE_STEPS=1000 BATCH=32 HELDOUT=<ds> EXTRA="..."] train_tgt.sh
#
# Runs in the foreground; launch.sh files wrap it in setsid nohup. Never touches a running server. Refuses an OUT that
# already holds checkpoints.
set -euo pipefail
TGT=/opt/dlami/nvme/tgt
CONFIG=${CONFIG:-$TGT/ovr/config/groot/ur12e_target_config.py}
DATASETS=${DATASETS:?colon-separated dataset paths}
OUT=${OUT:?output dir}
MAX_STEPS=${MAX_STEPS:-3000}
SAVE_STEPS=${SAVE_STEPS:-1000}
BATCH=${BATCH:-32}
source ~/forgis-brev/brev_env.sh
set -a; source ~/.config/forgis/secrets.env; set +a   # HF token for the base model download (never printed)
unset VIRTUAL_ENV
GR00T_DIR=${GR00T_DIR:-$HOME/forgis-brev/Isaac-GR00T}
case "$OUT" in /opt/dlami/nvme/tgt/*) ;; *) echo "refusing: OUT must be under /opt/dlami/nvme/tgt"; exit 1 ;; esac
if compgen -G "$OUT/checkpoint-*" > /dev/null; then echo "refusing: $OUT already has checkpoints"; exit 1; fi
[ -f "$CONFIG" ] || { echo "no $CONFIG"; exit 1; }
echo "$(date -Is) train_tgt: DATASETS=$DATASETS OUT=$OUT MAX_STEPS=$MAX_STEPS SAVE_STEPS=$SAVE_STEPS BATCH=$BATCH EXTRA=${EXTRA:-}"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
cd "$GR00T_DIR"
IFS=: read -ra DS <<< "$DATASETS"
for d in "${DS[@]}" ${HELDOUT:+"$HELDOUT"}; do
  python3 -c "import json,sys; m=json.load(open(sys.argv[1])); assert m['state']['target']=={'start':7,'end':9}, m" \
    "$d/meta/modality.json" || { echo "$d has no state.target (relabel_target.py)"; exit 1; }
  uv run python gr00t/data/stats.py --dataset-path "$d" --embodiment-tag NEW_EMBODIMENT --modality-config-path "$CONFIG"
done
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# shellcheck disable=SC2086
uv run python gr00t/experiment/launch_finetune.py \
  --base-model-path "${BASE_MODEL:-nvidia/GR00T-N1.7-3B}" \
  --dataset-path "$DATASETS" \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path "$CONFIG" \
  --num-gpus 1 \
  --output-dir "$OUT" \
  --save-total-limit 3 --save-steps "$SAVE_STEPS" --max-steps "$MAX_STEPS" \
  --global-batch-size "$BATCH" \
  --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
  ${EXTRA:-}
CKPT=$(find "$OUT" -maxdepth 2 -type d -name 'checkpoint-*' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)
echo "$(date -Is) train_tgt: trained; newest checkpoint ${CKPT:-none}"
if [ -n "${HELDOUT:-}" ] && [ -n "$CKPT" ] && [ -z "${NO_EVAL:-}" ]; then
  N=$(wc -l < "$HELDOUT/meta/episodes.jsonl")
  uv run python gr00t/eval/open_loop_eval.py --model-path "$CKPT" --dataset-path "$HELDOUT" \
    --embodiment-tag new_embodiment --traj-ids $(seq 0 $((N - 1))) --save-plot-path "$OUT/../eval" 2>&1 | tee "$OUT/../eval.log" || true
fi
echo "$(date -Is) train_tgt: done"
