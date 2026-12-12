#!/usr/bin/env bash
# PLAN.md 7.3: recorded episodes to a served GR00T N1.7 checkpoint, one command. Run on the Brev box from this repo.
#
#   GCS_SRC=gs://<bucket>/<path> GR00T_DIR=~/Isaac-GR00T FLORA_DIR=~/Flora scripts/pipeline.sh <work dir> [launch_finetune args]
#
# Steps (each logged to <work>/pipeline_status.json; SKIP="3 4" skips steps by number):
#   1 gcloud storage rsync of $GCS_SRC (episodes) and $SKILLS_SRC (skill logs) into <work>/episodes, <work>/skills;
#     GCS_EXCLUDE: a Python regex of paths under $GCS_SRC not to sync, e.g. the organisers' test episodes on UR12e_2:
#     GCS_EXCLUDE='^(\.store_check/|UR12e_2-2026120|UR12e_2-2026121[01]-)'
#   2 convert: a whole-episode copy for Flora (<work>/whole) and the HOLDOUT newest episodes as <work>/heldout
#   3 Flora: Rewarder on new episodes (score < FLORA_MIN dropped, agreement with our outcomes), Captioner (annotation)
#   4 Cosmos Transfer: runs $TRANSFER_CMD <work> if set (its output dataset in $TRANSFER_DATASET)
#   5 sim episodes: $SIM_DATASET (GR00T LeRobot format, same prompts) added if it exists
#   6 GR00T post-training on the split dataset (<work>/dataset) minus Flora's drops and the held-out episodes
#   7 open-loop evaluation of the newest checkpoint on <work>/heldout
#   8 restart the inference server (scripts/groot_server.py) on the new checkpoint, only with RESTART_SERVER=1 (GPU A)
#   9 pipeline_status.json final
# Flora outputs and the rsync are cached in <work>, so a rerun only processes new episodes.
set -euo pipefail
WORK=$(realpath -m "${1:?work dir}"); shift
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
EPISODES="$WORK/episodes"; SKILLS="$WORK/skills"; FLORA="$WORK/flora"; RUN="$WORK/run"
STATUS="$WORK/pipeline_status.json"
mkdir -p "$EPISODES" "$SKILLS" "$FLORA"
CONVERT=("$PY" "$REPO/scripts/mcap_to_lerobot.py" --flip cam1 --skill-logs "$SKILLS")
note() { "$PY" "$REPO/scripts/flora_steps.py" status "$STATUS" "$@"; }
skip() { [[ " ${SKIP:-} " == *" $1 "* ]]; }
step() { echo "== step $1: $2"; note step="$1" step_name="$2" state=running; }
trap 'note state=failed failed_step="${CURRENT:-?}"' ERR

note started="$(date -Iseconds)" run_dir="$RUN" state=running
CURRENT=1; if ! skip 1; then
  step 1 rsync
  EXCLUDE_ARGS=(); [ -n "${GCS_EXCLUDE:-}" ] && EXCLUDE_ARGS=(--exclude "$GCS_EXCLUDE")
  gcloud storage rsync -r "${EXCLUDE_ARGS[@]}" "${GCS_SRC:?set GCS_SRC to the gs:// path of the episodes}" "$EPISODES"
  # rsync leaves excluded episodes from an earlier sync in place; they're only a local copy of the bucket
  [ -n "${GCS_EXCLUDE:-}" ] && "$PY" - "$EPISODES" "$GCS_EXCLUDE" <<'PYEOF'
import re, sys
from pathlib import Path
root = Path(sys.argv[1])
for path in list(root.rglob("*")):
    if path.is_file() and re.match(sys.argv[2], path.relative_to(root).as_posix()):
        path.unlink()
PYEOF
  [ -n "${SKILLS_SRC:-}" ] && gcloud storage rsync -r "$SKILLS_SRC" "$SKILLS"
fi
note episodes="$(find "$EPISODES" -name episode.json | wc -l)"

CURRENT=2; if ! skip 2; then
  step 2 convert
  "$PY" - "$EPISODES" "${HOLDOUT:-2}" > "$WORK/heldout.txt" <<'PYEOF'
import json, sys
from pathlib import Path
failed = {"fail", "failed", "failure", "discard", "discarded"}  # as mcap_to_lerobot.FAILED
def demo(task):  # as mcap_to_lerobot's not-demo check: no task "kind", no stage2 spread_pick_drop
    try:
        data = json.loads(task) if task else None
    except ValueError:
        return True
    return not (isinstance(data, dict) and (data.get("kind") or data.get("stage2") == "spread_pick_drop"))
def usable(path):
    try:
        info = json.loads(path.read_text())
        return str(info.get("outcome") or "").lower() not in failed and demo(info.get("task"))
    except (OSError, ValueError, AttributeError):
        return False  # the converter skips it too
eps = sorted(p.parent.name for p in Path(sys.argv[1]).rglob("episode.json") if usable(p))
n = int(sys.argv[2])
n = min(n, len(eps) - 1)  # at least one usable episode stays for training
print("".join(name + "\n" for name in (eps[len(eps) - n:] if n > 0 else [])), end="")
PYEOF
  "${CONVERT[@]}" "$EPISODES" --out "$WORK/whole" --no-split --keep-failed
  [ -s "$WORK/heldout.txt" ] && "${CONVERT[@]}" "$EPISODES" --out "$WORK/heldout" --only "$WORK/heldout.txt"
fi

: > "$WORK/exclude.txt"
CURRENT=3; if ! skip 3 && [ -n "${FLORA_DIR:-}" ]; then
  step 3 flora
  "$PY" "$REPO/scripts/flora_steps.py" jobs "$WORK/whole" "$FLORA"
  if [ -s "$FLORA/rewarder_jobs.jsonl" ]; then
    # --overwrite: a crashed run leaves a partial new_rewards.jsonl (never appended), which the Rewarder otherwise
    # refuses to replace, so every rerun would stop here; its episodes are still in rewarder_jobs.jsonl.
    # The venv's bin goes on PATH for the ninja that vLLM's FlashInfer sampler JIT-builds with.
    (cd "$FLORA_DIR" && PATH="$FLORA_DIR/.venv-rewarder/bin:$PATH" "$FLORA_DIR/.venv-rewarder/bin/python" -m rewarder.batch_utils.terminal_reward \
      --model nvidia/Flora-Rewarder --jobs "$FLORA/rewarder_jobs.jsonl" --with-rationale --output "$FLORA/new_rewards.jsonl" \
      --overwrite)
    cat "$FLORA/new_rewards.jsonl" >> "$FLORA/rewards.jsonl" && rm "$FLORA/new_rewards.jsonl"
  fi
  if [ -s "$FLORA/captioner_jobs.jsonl" ] && [ -z "${NO_CAPTIONS:-}" ]; then
    (cd "$FLORA_DIR" && PATH="$FLORA_DIR/.venv-annotation/bin:$PATH" "$FLORA_DIR/.venv-annotation/bin/python" captioner/infer.py \
      --input-jsonl "$FLORA/captioner_jobs.jsonl" --output-dir "$FLORA/captions")
  fi
  note flora="$("$PY" "$REPO/scripts/flora_steps.py" filter "$FLORA" "$EPISODES" --min "${FLORA_MIN:-3}")"
  cp "$FLORA/exclude.txt" "$WORK/exclude.txt"
fi
cat "$WORK/heldout.txt" >> "$WORK/exclude.txt"

# the training set, also what Cosmos Transfer augments
CURRENT=2
"${CONVERT[@]}" "$EPISODES" --out "$WORK/dataset" --exclude "$WORK/exclude.txt"
[ -d "$FLORA/captions" ] && "$PY" "$REPO/scripts/flora_steps.py" captions "$FLORA" "$WORK/dataset"

CURRENT=4; if ! skip 4 && [ -n "${TRANSFER_CMD:-}" ]; then
  step 4 transfer
  $TRANSFER_CMD "$WORK"
fi

CURRENT=6
step 6 train
DATASETS="$WORK/dataset"
CURRENT=5; if ! skip 5 && [ -n "${SIM_DATASET:-}" ] && [ -d "$SIM_DATASET" ]; then DATASETS="$DATASETS:$(realpath "$SIM_DATASET")"; fi
if [ -n "${TRANSFER_DATASET:-}" ] && [ -d "$TRANSFER_DATASET" ]; then DATASETS="$DATASETS:$(realpath "$TRANSFER_DATASET")"; fi
note datasets="$DATASETS"
CURRENT=6
cd "$GR00T_DIR"
IFS=: read -ra STATS_FOR <<< "$DATASETS"
[ -s "$WORK/heldout.txt" ] && STATS_FOR+=("$WORK/heldout")
for d in "${STATS_FOR[@]}"; do
  uv run python gr00t/data/stats.py --dataset-path "$d" --embodiment-tag NEW_EMBODIMENT --modality-config-path "$CONFIG"
done
if ! skip 6; then
  NUM_GPUS=${NUM_GPUS:-1}
  if [ "$NUM_GPUS" = "1" ]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    LAUNCH=(uv run python)
  else
    LAUNCH=(uv run torchrun --nproc_per_node="$NUM_GPUS" --master_port="${MASTER_PORT:-29500}")
  fi
  "${LAUNCH[@]}" gr00t/experiment/launch_finetune.py \
    --base-model-path "${BASE_MODEL:-nvidia/GR00T-N1.7-3B}" \
    --dataset-path "$DATASETS" \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path "$CONFIG" \
    --num-gpus "$NUM_GPUS" \
    --output-dir "$RUN" \
    --save-total-limit 3 --save-steps "${SAVE_STEPS:-1000}" --max-steps "${MAX_STEPS:-5000}" \
    --global-batch-size "${BATCH:-32}" \
    --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
    "$@"
fi
# the newest checkpoint, also under $RUN/<experiment name> when --experiment-name is given
CKPT=$(find "$RUN" -maxdepth 2 -type d -name 'checkpoint-*' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)
note checkpoint="${CKPT:-none}"

CURRENT=7; if ! skip 7 && [ -n "$CKPT" ] && [ -s "$WORK/heldout.txt" ]; then
  step 7 eval
  N=$(wc -l < "$WORK/heldout/meta/episodes.jsonl")
  uv run python gr00t/eval/open_loop_eval.py --model-path "$CKPT" --dataset-path "$WORK/heldout" \
    --embodiment-tag new_embodiment --traj-ids $(seq 0 $((N - 1))) --save-plot-path "$WORK/eval" 2>&1 | tee "$WORK/eval.log"
  note eval_mse="$(grep -oP 'Average MSE across all trajs: \K[0-9.eE+-]+' "$WORK/eval.log" || echo null)" \
       eval_mae="$(grep -oP 'Average MAE across all trajs: \K[0-9.eE+-]+' "$WORK/eval.log" || echo null)"
fi

CURRENT=8; if ! skip 8 && [ "${RESTART_SERVER:-0}" = "1" ] && [ -n "$CKPT" ]; then
  step 8 serve
  [ -f "$REPO/scripts/groot_server.py" ] || { echo "scripts/groot_server.py (PR #3) missing; server left as is"; false; }
  [ -f "$WORK/server.pid" ] && kill "$(cat "$WORK/server.pid")" 2>/dev/null && sleep 5
  [ -n "${GROOT_API_TOKEN:-}" ] || echo "warning: GROOT_API_TOKEN unset, the server accepts anyone who reaches the port"
  nohup uv run python "$REPO/scripts/groot_server.py" --model-path "$CKPT" --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path "$CONFIG" --port "${SERVER_PORT:-5555}" > "$WORK/server.log" 2>&1 &
  echo $! > "$WORK/server.pid"
  sleep "${SERVER_WAIT_S:-20}"
  kill -0 "$(cat "$WORK/server.pid")" 2>/dev/null || { echo "server exited, see $WORK/server.log"; false; }
  note served="$CKPT" server_port="${SERVER_PORT:-5555}"
fi

note state=done finished="$(date -Iseconds)"
