# Kit bench demo setup (judged demo, 2026-12-13 17:00)

What ran in the judged demo, and how to rebuild it from git on a fresh machine. The demo ran from Stanley's laptop
(WSL2 Ubuntu, the laptop on the cell's LAN) out of `~/forgis-bench/`, a folder of **detached git worktrees pinned to
commits**, so a `git pull` or a reboot could not change the demo. The GR00T opening ran from Yubo's laptop
(`yubo/groot-target-trial` @ 9ce5cdb/480df6d, see `docs/DEMO_RUNBOOK.md`).

## Demo order
1. GR00T opening (~1.5-2 min, Yubo's laptop): `go_home.py --pose source_above` -> `scripts/groot_target/pick_target.py`
   -> `try_learned_stage1.py ...` (B3 approach + hover) -> `go_home.py`.
2. Kit bench: the launcher page's **Candidate run (bench-final)** button (http://127.0.0.1:8095), i.e.
   `run_kit_candidate.sh --repeat 0 --fast --fast-speed 0.15 --cam1`.
3. STOP: the cell monitor http://127.0.0.1:8090 (STOP button, Space or Esc) or the e-stop. Never touch blocks during a run.

## What each folder is (all under `~/forgis-bench/`)
| folder / file | what | pinned to |
|---|---|---|
| `bench_cand/` | the kit bench: `scripts/pickrim_bench.py`, `forgis/cam1_inspect.py`, cam1 model, seg_masks | `claude/bench-final` @ **ee1769b** |
| `wt_pick/` | the arm library the bench imports (`FLIP_WT`): `forgis/fallback_pick.py`, `ik_move.py`, `fk.py`, ... | #34 branch @ **aa594ff** + `config/floor.json` = blob **e29c980** (the 12-13 touch-off) |
| `main_pin/` | the defect inspector (`FORGIS_REPO`): `forgis/defect.py` + `data/inspector/model_live.json` | `main` @ **6bc0c64** (+ the model file, md5 6c6f81b5, committed here as `data/inspector/model_live.json`) |
| `monitor/` | the cell monitor with the STOP latch | `main` @ **6e98bdb** |
| `bench/` | the older tested fallback bench | `claude/pickrim-bench` @ **c66828e** (`run_kit.sh`) |
| `segvenv/` | Python venv with torch + ultralytics for FastSAM (`FASTSAM_PY`), + `FastSAM-s.pt` in each bench's `scripts/` | not in git (rebuild: `python -m venv segvenv && segvenv/bin/pip install torch ultralytics`; weights: ultralytics `FastSAM-s.pt`) |
| `kit_launcher.py`, `run_kit.sh`, `run_kit_candidate.sh`, `run_monitor.sh` | the launcher page and run scripts | copies in `scripts/demo/` (this commit) |
| `.env` (in each checkout, a symlink to the main checkout's) | cell address + tokens | never in git |

## Rebuild on a fresh machine
```
git worktree add --detach ~/forgis-bench/bench_cand ee1769b
git worktree add --detach ~/forgis-bench/wt_pick aa594ff && git show e29c980 > ~/forgis-bench/wt_pick/config/floor.json
git worktree add --detach ~/forgis-bench/main_pin 6bc0c64 && mkdir -p ~/forgis-bench/main_pin/data/inspector \
  && git show ee1769b:data/inspector/model_live.json > ~/forgis-bench/main_pin/data/inspector/model_live.json  # or this commit's copy
git worktree add --detach ~/forgis-bench/monitor 6e98bdb
cp scripts/demo/*.sh scripts/demo/kit_launcher.py ~/forgis-bench/ && chmod +x ~/forgis-bench/*.sh
for d in bench_cand main_pin monitor; do ln -s <main checkout>/.env ~/forgis-bench/$d/.env; done
```
Then: `~/forgis-bench/run_monitor.sh` (8090) and `python ~/forgis-bench/kit_launcher.py` (8095); the launcher's
Candidate preset needs `~/forgis-bench/CANDIDATE_OK` to exist.

## Measured on the demo build (ee1769b), from the logs
Final validation run (ui_candidate_154754.log, dense random dump): 9 sorted in 30 min (7 kit, 2 reject, 0 wrong boxes
seen), 3 rim flips, 14 nudges, last-resort nudge 3x, photo reuse every clean cycle, 0 halts, --fast check PASS
(152 legs, lowest 32 mm). Expect ~2-5 sorted in a 10-min slot on a dense dump. Known limits: 4 subtle defects
(missing screw, hairline crack, missing middle column, closed-side scratches); blocks within 7 cm of cam1's wall are
unreachable; stacked/merged blocks cost nudges.
