#!/bin/bash
# The CANDIDATE kit bench (claude/bench-final, staged runs only until the 16:00 go/no-go): scripts/pickrim_bench.py of a PINNED commit of claude/pickrim-bench (checked out in
# ~/forgis-bench/bench, detached), with durable paths - nothing in /tmp. The arm library is the one every live run
# Long grip at 25 N (Stanley 12-13: 50 N bent the blocks; 25 N held 6/6, run kit_force25.log; a later --grip-force N
# on the command line wins). The arm library is the one every live run
# today used (PR #34 aa594ff + the 12-13 bin re-measure, ~/forgis-bench/wt_pick); the inspector (forgis/defect.py +
# data/inspector/model_live.json) from a pinned main checkout (6bc0c64, ~/forgis-bench/main_pin; .env is a link to
# the main checkout's, never copied), so a git pull of main can't change it. Extra arguments pass through, e.g.
#   ~/forgis-bench/run_kit.sh --repeat 1 --fast --fast-speed 0.10 2>&1 | tee ~/forgis-bench/logs/kit_fast1.log
set -e
D="$HOME/forgis-bench"
cd "$D/bench_cand"
if [ -n "$(git status --porcelain -- scripts/pickrim_bench.py scripts/seg_masks.py)" ]; then
  echo "refusing: the pinned bench has local edits"; exit 1; fi
echo "bench commit $(git rev-parse --short HEAD): $(git log -1 --format=%s | cut -c1-70)"
mkdir -p "$D/frames" "$D/logs"
export FLIP_WT="$D/wt_pick" FORGIS_REPO="$D/main_pin" \
       FASTSAM_PY="$D/segvenv/bin/python" FASTSAM_SCRIPT="$D/bench_cand/scripts/seg_masks.py" FLIP_OUT="$D/frames"
exec /mnt/c/Users/stanl/Desktop/Projects/forgis-hack/venv/bin/python -u scripts/pickrim_bench.py \
  --mode kit --colour any --rim-wall east --auto --air-margin 0.010 --wall-model height --grip-force 25 "$@"
