#!/usr/bin/env bash
# pipeline.sh step 4 (PLAN.md 7.3): Cosmos Transfer 2.5 on <work>/dataset, written to $TRANSFER_DATASET.
#
#   export COSMOS_DIR=~/cosmos-transfer2.5 TRANSFER_DATASET=<work>/transfer TRANSFER_CMD=$PWD/scripts/transfer_hook.sh
#   scripts/pipeline.sh <work> ...            # step 4 runs: $TRANSFER_CMD <work>
#   scripts/transfer_hook.sh <work> [--dry-run] [transfer_hook.py run options]     # or by hand, e.g. on GPU B
#
#   TRANSFER_MAX_CHUNKS=0 TRANSFER_DATASET=<work>/transfer TRANSFER_CMD=$PWD/scripts/transfer_hook.sh \
#     scripts/pipeline.sh <work>              # training box: rebuild from <work>/transfer_cache, no Cosmos, no GPU
#
# Env (all optional except COSMOS_DIR, which TRANSFER_MAX_CHUNKS=0 does not need): TRANSFER_MAX_CHUNKS (default 50
# Cosmos clips, "all", or 0 = only what is in the cache, <work>/transfer_cache),
# TRANSFER_CAMERAS (cam2), TRANSFER_PRIORITY (beige|grey|gray), TRANSFER_GPUS (1), TRANSFER_TIMEOUT_S,
# TRANSFER_MODEL (edge/distilled), TRANSFER_GUARDRAILS (1), TRANSFER_PROMPTS, TRANSFER_SPEC_EXTRA, TRANSFER_COSMOS_CMD.
# Exits 0 even if Transfer fails (training must go on); the reason is in stderr and pipeline_status.json "transfer".
set -euo pipefail
WORK=$(realpath -m "${1:?work dir (pipeline.sh passes it)}"); shift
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
exec "$PY" "$REPO/scripts/transfer_hook.py" run --work "$WORK" "$@"
