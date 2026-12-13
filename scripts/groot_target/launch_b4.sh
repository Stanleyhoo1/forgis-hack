#!/usr/bin/env bash
# Run B4 (gpu-f): = B3/launch.sh on B4 data (build_b4.py: B3 warp + whole final hover hold kept). B3 notes:
# Run B3 (gpu-f): exactly run B's recipe (B/launch.sh: 3000 steps, batch 32, saves every 1000, color jitter,
# --save-only-model --ds-weights-alpha 0 --state-dropout-prob 0) but on B3/real + B3/heldout, B's real episodes
# TIME-WARPED by build_b3.py (idle dropped except the last 8 frames, moving sped up x4 capped at 0.25 rad/s, hard
# 0.35 rad/s per step; state.target unchanged) so they move like the sim demos, + B3/sim (= B/sim: meta copied,
# data+videos symlinked). Log: /opt/dlami/nvme/tgt/B3/train.log   bash /opt/dlami/nvme/tgt/B3/launch.sh
# (PREFLIGHT=1: checks only; SMOKE=1: 30 steps, batch 8, no eval, into B3/smoke_run, log B3/smoke.log)
set -eu
TGT=/opt/dlami/nvme/tgt
if [ -n "${SMOKE:-}" ]; then OUT=$TGT/B4/smoke_run; LOGF=$TGT/B4/smoke.log; STEPS=30; SAVE=30; BS=8; NOEV=1
else OUT=$TGT/B4/run; LOGF=$TGT/B4/train.log; STEPS=3000; SAVE=1000; BS=32; NOEV=; fi
[ -e "$OUT" ] && { echo "$OUT exists: move it away first"; exit 1; }
pgrep -f "launch_finetune.py" > /dev/null && { echo "a training (launch_finetune.py) already runs on this box"; exit 1; }
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "$free" -ge 50000 ] || { echo "only $free MiB GPU memory free (want >= 50000; an Isaac eval running?)"; exit 1; }
[ "$(df -BG --output=avail /opt/dlami/nvme | tail -1 | tr -dc 0-9)" -ge 100 ] || { echo "< 100 GB free on nvme"; exit 1; }
if [ -n "${PREFLIGHT:-}" ]; then echo "preflight ok: GPU free $free MiB; would train into $OUT"; exit 0; fi
DATASETS=$TGT/B4/real:$TGT/B4/sim OUT=$OUT HELDOUT=$TGT/B4/heldout MAX_STEPS=$STEPS SAVE_STEPS=$SAVE BATCH=$BS NO_EVAL=$NOEV \
  EXTRA="--save-only-model --ds-weights-alpha 0 --state-dropout-prob 0" setsid nohup bash $TGT/train_tgt.sh > $LOGF 2>&1 < /dev/null &
echo $! > $LOGF.pid
echo "started $(basename $OUT) (pid $(cat $LOGF.pid), process group leader); log $LOGF"
