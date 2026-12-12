#!/usr/bin/env bash
# Cosmos Transfer 2.5 timing test for the Sat 22:00 decision (PLAN.md 7.3, 9.1). Run on a GPU that is not training
# or serving, after scripts/setup_transfer.sh.
#
#   export COSMOS_DIR=~/cosmos-transfer2.5
#   scripts/transfer_bench.sh <dataset or pipeline work dir> [--n 5] [--out DIR] [transfer_hook.py bench options]
#
# Times --n windows of 93 frames (default 1; one Cosmos generation per camera, cam2 by default) in one Cosmos run,
# samples GPU memory, and writes <out>/bench.json, <out>/decision.txt ("at this speed, X chunks in Y hours"),
# <out>/preview/*_input_vs_transfer.mp4 (look at them: do the blocks keep their colours?) and <out>/dataset (the
# augmented episodes, same LeRobot layout). Default out: ${DATA_ROOT:-$HOME}/transfer_bench/<date-time>.
# Options: --window-h 3 (hours Transfer can run overnight), --target 50 (chunks the plan wants), --plan-episodes
# 300 (dataset episodes at the 23:15 cutoff: 2 per cycle) to project the night, --dry-run, --force,
# --cameras cam1,cam2, --gpus N, --no-guardrails (read the licence note in --help first).
set -euo pipefail
DATA=${1:?dataset folder (meta/info.json) or pipeline.sh work dir}; shift
REPO=$(cd "$(dirname "$0")/.." && pwd)
if [ -z "${PY:-}" ]; then  # as pipeline.sh
  PY=python3
  [ -n "${VIRTUAL_ENV:-}" ] && PY="$VIRTUAL_ENV/bin/python"
  if [ -z "${VIRTUAL_ENV:-}" ]; then
    for cfg in "$REPO"/.venv/pyvenv.cfg "$REPO"/*/pyvenv.cfg "$REPO"/.*/pyvenv.cfg; do
      [ -x "$(dirname "$cfg")/bin/python" ] && { PY="$(dirname "$cfg")/bin/python"; break; }
    done
  fi
fi
OUT=()
[[ " $* " == *" --out "* ]] || OUT=(--out "${DATA_ROOT:-$HOME}/transfer_bench/$(date +%Y%m%d-%H%M%S)")
exec "$PY" "$REPO/scripts/transfer_hook.py" bench --dataset "$DATA" "${OUT[@]}" "$@"
