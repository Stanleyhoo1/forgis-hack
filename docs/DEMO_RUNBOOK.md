# Live Demo Runbook — Switchgear Kitting (`UR12e_2`)

**Forgis × NVIDIA Physical AI Hackathon — Challenge 3 (Switchgear Kitting)**  
*Operator reference for starting, checking, running, recovering, and shutting down the live `UR12e_2` cell. See [PITCH_OUTLINE.md](PITCH_OUTLINE.md) for judge presentation slides and [../PIPELINE.md](../PIPELINE.md) for architecture and training details.*

> **Rule #1 — Hardware Safety & Secrets**
> - A dedicated human operator **must** stand at the physical hardware E-STOP whenever any program can move the arm.
> - **Never** run more than one motion-commanding process against `UR12e_2` at a time.
> - **Never** copy, commit, paste into chat, or echo `.env`, `CELL_TOKEN`, `GROOT_API_TOKEN`, `HF_TOKEN`, or `COSMOS_REASON_API_KEY`.
> - Always invoke Python from the project virtualenv (`venv/bin/python` or active `$VIRTUAL_ENV/bin/python`), never system `python3`.

---

## Quick Reference

| Service / Component | Endpoint / Path | Notes |
|---|---|---|
| Cell Gateway (`UR12e_2`) | `CELL_HOST:CELL_PORT` (from `.env`, default port `5560`) | Auth via `CELL_TOKEN` in `.env` |
| Jetson Frame Server | `http://192.168.252.41:5570` (`/health`, `/frames`) | Read-only ROS 2 JPEG server (`~118 ms/frame`); auth = gateway token |
| Cell Monitor Dashboard | `http://127.0.0.1:8090` | Read-only by default (**never** run `--allow-motion` beside the bench); writes STOP latch `~/.forgis/stop_latch` in `~0.5 ms` on `main` (`cefce3b`, PR #59/#60; skipped on `--fake`). Keep camera panels closed during runs |
| Operator Console & Judge View | `http://127.0.0.1:8080/` and `http://127.0.0.1:8080/present` | Secondary (not in the judged demo): `/` = operator controls; `/present` = read-only 1920×1080 projector view |
| GR00T N1.7 Server (`B3` opening) | `gpu-f` via port **`5581`** (Yubo's laptop, `yubo/groot-target-trial @ 9ce5cdb` + PR #75 wall fence) | Opening approach + hover segment IN the demo (`~75 s` arm time); tunnel `-L 5581:127.0.0.1:5581`; auth via `GROOT_API_TOKEN` |
| Bin Geometry Calibration | `FLIP_WT/config/floor.json` — `git -C "$FLIP_WT" hash-object` must be **`e29c980...`** | PR #55 (`2026-12-13 06:52 CET` re-measure after `~1 cm` west bin shift) |
| Inspector Model | Judged bench (`FORGIS_REPO = 6bc0c64`): `$FORGIS_REPO/data/inspector/model_live.json` (verify `inspector model:` startup line); `main` (`forgis/defect.py`): `data/inspector/model.json` (`FORGIS_DEFECT_MODEL`) | `main` (`forgis/defect.py`) has no auto-lookup for `model_live.json` (`operator_ui.py` uses `--anomaly-model` for legacy `BlockAnomalyScorer`); `--inspector-model` + `model_live.json` live in `pickrim_bench.py` |
| Local STOP Latch File | `~/.forgis/stop_latch` (override: `FORGIS_STOP_LATCH`) | **Same host/WSL instance** as Cell Monitor. Written in `~0.5 ms` by `cell_monitor.py` on `main` (`cefce3b`, skipped on `--fake`); read by `pickrim_bench.py`'s built-in `ResilientCell` (`claude/bench-final` / `c66828e`, PR #53 merged) & PR #50 `forgis/resilient_cell.py` (`7174e0c`, not yet on `main`). Current `main` controllers do **not** read it yet |

---

## 1. Start-up Order

Bring components up in this exact sequence so cameras, safety latches, and policy servers are verified before any arm motion.

### Step 1.1 — Jetson Frame Server & Camera Dataset Mode

`cell.image()` serializes snapshots on the gateway (`0.3–6.6 s` over venue Wi-Fi). For fast learned-policy observations (`~118 ms/frame`), run `scripts/jetson_frame_server.py` (copied to `~/forgis/` on the Jetson — strictly read-only, subscribes to `/cameras/cam1|cam2/image` at `640×480`, 15 fps).

1. **On the Jetson** (if not already running after a Jetson or cell restart):
   ```bash
   cd ~/forgis && setsid nohup bash -c \
     'source /opt/ros/jazzy/setup.bash; source ~/cell/ros2_ws/install/setup.bash; export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; exec python3 jetson_frame_server.py --bind 192.168.252.41' \
     > frame_server.log 2>&1 < /dev/null &
   ```
2. **Switch cameras to dataset mode** (required after any Jetson, cell, or camera-node restart — cameras boot in full mode and publish `/cameras/<cam>/image` only once in dataset mode):
   ```bash
   # On the operator laptop (starts and immediately discards a 1 s throwaway recording):
   venv/bin/python -c "import time; from forgis.cell import connect; c = connect(15.0); c.record_start(task='dataset-mode-switch'); time.sleep(1.0); c.record_stop(keep=False); print('cameras in dataset mode')"
   ```
3. **Verify frame server health** (on the operator laptop, without printing `CELL_TOKEN`):
   ```bash
   venv/bin/python -c "import os; from dotenv import load_dotenv; from forgis.frame_client import FrameServerCams; load_dotenv('.env'); c = FrameServerCams('http://192.168.252.41:5570', token=os.environ['CELL_TOKEN']); f = c.frames(); print({k: (len(v['jpeg']), v['age_s']) for k, v in f.items()})"
   ```
   Confirm both `cam1` and `cam2` return non-empty JPEGs with `age_s < 0.5 s`.

### Step 1.2 — Cell Monitor (Same Host / WSL Instance as the Bench)

Run the Cell Monitor from `origin/main` (`cefce3b`) in the **same host / WSL instance** that runs `~/forgis-bench/run_kit.sh` so its **STOP** button writes `~/.forgis/stop_latch` (overridable via `FORGIS_STOP_LATCH`, skipped on `--fake`) in **`~0.5 ms`** (`≤ 50 ms` join cap, PR #59/#60 on `main`) **before** sending `cell.stop()`. On `pickrim_bench.py` (`claude/bench-final` / `c66828e`, **PR #53 already merged**), its built-in `ResilientCell` (`budget_s=180 s`) reads `STOP_LATCH` before every arm/gripper command and via a `0.5 s` watcher; `forgis/resilient_cell.py` in PR #50 (`antigravity/resilient-cell` @ `7174e0c`, `DEFAULT_USE_MONITOR_STOP_LATCH=True`, not yet on `main`) also reads it. **Current `main` controllers (`operator_ui.py`, `orchestrator.py`, `fallback_pick.py`, `cell.py`, `try_learned_stage1.py`) do not read `~/.forgis/stop_latch` yet** — use the hardware E-STOP, Operator UI E-STOP, or `Ctrl-C` to halt `main` runs cleanly.

> **Avoid gateway camera contention:** **Keep the Cell Monitor camera panels closed during runs** (and pass `--frame-server-url http://192.168.252.41:5570` if the Jetson frame server is up) so the monitor never competes with the bench over `cell.image()` (`0.3–6.6 s` gateway lock).

- **Required for the judged demo (read-only telemetry + STOP button only — NEVER run `--allow-motion` beside the bench):**
  ```bash
  # With Jetson frame server (preferred; keep camera panels closed during runs):
  /mnt/c/Users/stanl/Desktop/Projects/forgis-hack/venv/bin/python scripts/cell_monitor.py --frame-server-url http://192.168.252.41:5570
  # Or without frame server (keep the UI camera panels CLOSED during runs!):
  /mnt/c/Users/stanl/Desktop/Projects/forgis-hack/venv/bin/python scripts/cell_monitor.py
  ```
- **Never run `--allow-motion` beside the bench.** Only use `--allow-motion` when **no** bench/script is running and a dedicated operator stands at the physical hardware E-STOP.
- Open `http://127.0.0.1:8090`, verify live joint telemetry and `mode == ready`, and **keep camera panels closed during runs**. *(Note: `--fake` mode never touches `~/.forgis/stop_latch`.)*

### Step 1.3 — GR00T N1.7 Inference Server (Only for Learned Stage 1)

Skip this step if running an all-scripted demo.

- Primary learned Stage-1 checkpoint (**real-only `run 3b`**): served on **`gpu-a:5560`**.
- Fallback checkpoint (**`run 3`**): served on **`gpu-a:5559`**.
- Open an SSH tunnel from the operator laptop (never expose an unauthenticated port):
  ```bash
  ssh -N -L 5560:127.0.0.1:5560 <gpu-a>
  # Optional fallback tunnel:
  # ssh -N -L 5559:127.0.0.1:5559 <gpu-a>
  ```
- Verify reachability and token enforcement (without printing `GROOT_API_TOKEN`):
  ```bash
  venv/bin/python -c "import os; from dotenv import load_dotenv; from forgis.groot_client import GrootPolicy; load_dotenv('.env'); print('ping ok:', GrootPolicy('127.0.0.1', 5560, api_token=os.environ.get('GROOT_API_TOKEN')).ping())"
  ```

### Step 1.4 — Launch the Demo Path (Choose ONE Arm Controller)

> **Never launch both `~/forgis-bench/run_kit.sh` (`pickrim_bench.py`) and `operator_ui.py` at the same time.**

- **Primary (Judged Demo) — Part 1 GR00T `B3` Opening (Yubo's laptop) → Part 2 Kit Bench (Stanley's laptop):**
  - Follow **[Kit bench demo](#kit-bench-demo)** below.
  - **Part 1 (Opening learned approach + hover, `~75 s` arm time):** Yubo's laptop (`yubo/groot-target-trial @ 9ce5cdb` with PR #75 wall fence, `B3` on port `5581`, Jetson frame server `:5570`) flies to a central block (`>= 7 cm` from walls) and returns home (web STOP = Yubo's monitor `127.0.0.1:8090`; Stanley's kit launcher NOT running).
  - **Part 2 (Scripted kitting):** Stanley's kit launcher (**`http://127.0.0.1:8095`** → preset **`'Candidate run (bench-final)'`** = `~/forgis-bench/run_kit_candidate.sh --repeat 0 --fast --fast-speed 0.15 --cam1`, running **`claude/bench-final @ ee1769b`** pinned in `~/forgis-bench/bench_cand` **with `--cam1`** pass-only, `25 N` long grip, `--air-margin 0.010`, `--fast-descent` OFF, **NO `--fast-inbin`**, and **NO `--black-metal-gate`**, `--cam1-wall 0.07`, `--rim-wall east` with west fallback, `--wall-model height`; adds `7d5f385` empty-jaws photo reuse under `--fast`); **`~/forgis-bench/run_kit.sh` @ `c66828e`** (without `--cam1`) is the terminal fallback. Companion pins: **`FLIP_WT = aa594ff`** + current `e29c980` `config/floor.json`, and **`FORGIS_REPO = 6bc0c64`** (`forgis/defect.py` + `model_live.json`). Kits intact blocks (`--colour any`) and rejects defects **until the bin is empty, only blocks it can't reach are left (`cam1` keep-out band, or 3 failed cycles in a row), or the run is stopped** — no NL order, no 5-block quota, no Cosmos/`--detector`. *(Realistic 10-min slot: **`~2–4` blocks sorted live** after the `~2 min` GR00T opening; sustained 30-min validation `ui_candidate_154754.log`: **9 sorted in `30.5 min`**, `3` in first `6.8 min`, `0` halts/aborts/stuck, `--fast check: PASS`.)*

- **Secondary (Not in the Judged Demo) — Operator UI + Presenter View (`scripts/operator_ui.py`):**
  - *All-scripted UI path (rim-ledge flip on PR #34 `@ d8569e6`, not in the demo pin):*
    ```bash
    venv/bin/python scripts/operator_ui.py --live --stage1 scripted --stage2 scripted \
      --instruction "2 blue, 2 black, 1 beige"
    # On PR #34 branch (origin/antigravity/fallback-pick-ready), also accepts: --flip-mode rim --rim-wall east
    ```
  - *Hybrid learned Stage 1 (`run 3b`) + scripted Stage 2 (**NOT for the main demo**):* live `run 3b` flies to remembered spots regardless of scatter (hovering empty floor once cleared), so learned + scripted mostly re-surveys.
    ```bash
    venv/bin/python scripts/operator_ui.py --live --stage1 learned --stage2 scripted \
      --groot-host 127.0.0.1 --groot-port 5560 \
      --frame-server http://192.168.252.41:5570 --stop-and-go \
      --instruction "2 blue, 2 black, 1 beige"
    ```
  - Operator Console: `http://127.0.0.1:8080/`; Judge View: `http://127.0.0.1:8080/present`.

- **Secondary (TRIED, Not in the Judged Demo) — Standalone Supervised Learned Stage-1 Trial (`scripts/try_learned_stage1.py`):**
  ```bash
  # Dry-run rehearsal first (live cameras + GR00T + FK fences, ZERO arm motion):
  venv/bin/python scripts/try_learned_stage1.py --colour blue --groot-port 5560 \
    --frame-server http://192.168.252.41:5570 --dry-run
  # Live supervised Stage-1 trial (prompts "Type 'go'" unless --yes is passed):
  venv/bin/python scripts/try_learned_stage1.py --colour blue --groot-port 5560 \
    --frame-server http://192.168.252.41:5570
  ```

---

## 2. Pre-Run Safety Checklist

Complete **every** item before pressing **Start** or passing `--auto`:

- [ ] **Human at Hardware E-STOP:** Dedicated operator with hand ready on the physical red E-STOP mushroom; UR teach pendant powered on and within immediate reach.
- [ ] **Fixtures Physically Taped & Footprints Verified:**
  - Grey **source bin** taped down on its marked footprint (it shifted `~1 cm` west prior to PR #55).
  - Entire **`cam1` stack** (crate, tray, beige bucket, camera post) taped down and aligned on its marked footprint (do not bump `cam1` without retraining).
  - Green **kit tray** (`kit_above`) and blue **reject bin** (`reject_above`) seated on their marked spots and empty.
- [ ] **Verify Exact Bin Geometry Hash & Readiness Inside `FLIP_WT` (`aa594ff`):**
  Check `FLIP_WT`'s `config/floor.json` directly and run `touch_off.py show` inside `FLIP_WT` using the absolute project venv path:
  ```bash
  git -C "$FLIP_WT" hash-object config/floor.json   # must start with e29c980
  (cd "$FLIP_WT" && /mnt/c/Users/stanl/Desktop/Projects/forgis-hack/venv/bin/python scripts/touch_off.py show | tail -n 5)   # must end with: READY
  ```
  Hash must start with **`e29c980`** (`e29c9806b31fd2bacdb71df0422c904507831fbf` — PR #55 re-measured `source_bin`: `x = [0.1164, 0.3470] m`, `y = [0.4230, 0.7547] m`, `wall_top_z = 0.1008 m`).
- [ ] **Robot-Side Bin Wall Clearance & PR #56 FK Keep-Out:**
  - On `pickrim_bench.py` (`claude/bench-final` / `c66828e`): **PR #58/#61/#63 `--cam1-wall 0.07` (`7 cm` at `x ≥ 0.17 m`) is ON by default** (skipping near-wall low moves, disabling near-wall knock-offs, and using the **east wall first with west wall fallback** for rim flips — raw CLI default is `--rim-wall near`, overridden to `--rim-wall east` by `run_kit.sh`). Avoid placing blocks within `7 cm` of the grey source bin's robot-side (`y_min`) wall so they stay pickable.
  - On `main` / PR #34 checkouts without `--cam1-wall`: **do NOT place blocks within `10 cm` of the grey source bin's robot-side (`y_min`) wall**.
  - **PR #56 FK `cam1` keep-out capsules (`forgis/fk.py`, on `main`):** `forgis/fk.py` is present in `FLIP_WT = aa594ff`, while PR #56's capsules are **absent from `aa594ff`** and **OFF by default on `main`** unless `FORGIS_FENCE_KEEP_OUT=1` is exported — keep `FORGIS_FENCE_KEEP_OUT` OFF for the bench (rely on `--cam1-wall 0.07`).
- [ ] **Arm State & Single-Controller Rule:**
  - Move arm cleanly to survey pose: `venv/bin/python scripts/go_home.py --pose source_above`
  - Confirm `mode == 'ready'`, freedrive OFF, gamepad jogging OFF, gripper jaws **empty** and undamaged (pink fingertips seated).
  - Confirm **only ONE process** is commanding the arm (`pgrep -af "operator_ui|pickrim_bench|jog_home|try_learned_stage1"`).
  - Clear any stale local STOP latch only **after** confirming the cell is clear (restarting `pickrim_bench.py` creates a fresh start timestamp; a latch newer than the run start immediately refuses motion).
- [ ] **Inspector Model & Camera Health:**
  - For the judged bench (`FORGIS_REPO = 6bc0c64`): verify **`$FORGIS_REPO/data/inspector/model_live.json`** exists (`ls -lh "$FORGIS_REPO/data/inspector/model_live.json"`) and confirm the bench's **`inspector model:`** startup line prints that path! *(On `main`, `forgis/defect.py` defaults to `data/inspector/model.json` / `FORGIS_DEFECT_MODEL`, and `operator_ui.py` uses `--anomaly-model` for legacy `BlockAnomalyScorer`.)*
  - Confirm both `cam1` and `cam2` show crisp, untorn, well-exposed live frames (`TargetBrightness=72` lighting/canopy in place).

---

## Kit bench demo

### 0. Opening Segment — Learned GR00T `B3` Approach + Hover (Yubo's Laptop, `~1.5–2 min`)

> **Single-controller rule:** Stanley's kit launcher (`http://127.0.0.1:8095`) and `pickrim_bench.py` MUST **NOT** be running during this segment. **Stanley stands at the physical hardware e-stop**; web STOP for the GR00T segment is **Yubo's Cell Monitor (`http://127.0.0.1:8090` on Yubo's laptop)**.

Run on **Yubo's laptop** (`yubo/groot-target-trial @ 9ce5cdb` with PR #75 source-bin wall fence active, `B3` served on `gpu-f` via port **`5581`**, Jetson frame server `:5570` healthy; verified CLEAN on `13 Dec 15:36` Swiss: central black `(0.230, 0.583)` `113 mm` from wall → 9 chunks → **`14 mm` XY error**, `TCP z = 0.103 m`, 0 fence trips, 0 wall refusals, `~75 s` arm time):

1. Move cleanly over the bin (`5 s`):
   ```bash
   venv/bin/python scripts/go_home.py --pose source_above
   ```
2. Read-only target selection (`3 s` — picks the most central block `>= 7 cm` from walls; **if no block qualifies, SKIP the GR00T segment** and go straight to step 5):
   ```bash
   venv/bin/python scripts/pick_target.py
   ```
3. Run learned approach + hover (`~57 s` wall / `10 s` policy motion; replace `C` and `X,Y` with step 2's output):
   ```bash
   venv/bin/python scripts/try_learned_stage1.py --colour C --groot-port 5581 \
     --frame-server http://192.168.252.41:5570 --target X,Y \
     --target-offset=0.0003,-0.0215 --slow 1.5 --steps 12 --timeout 10
   ```
   *(If anything looks off — fence trip, sink, timeout — press `Ctrl-C` or Yubo's Cell Monitor STOP `127.0.0.1:8090`, then run step 4. **NO hands on parts!**)*
4. Return home (`10 s`) and confirm Yubo's process has exited before Stanley starts:
   ```bash
   venv/bin/python scripts/go_home.py
   ```
5. **Handoff to Stanley's laptop:** launch the scripted kitting bench below via **`http://127.0.0.1:8095`** → **`'Candidate run (bench-final)'`** (web STOP for kitting = **Stanley's Cell Monitor `http://127.0.0.1:8090`**).

### 1. Setup (Stanley's Laptop — Scripted Kitting)

- Grey source bin loaded with all blocks.
- Green kit box and blue reject box empty.
- Arm in `'ready'` mode with jogging off.
- Dedicated operator at the physical e-stop.
- `$FORGIS_REPO/data/inspector/model_live.json` present (`ls -lh "$FORGIS_REPO/data/inspector/model_live.json"`).
- `FLIP_WT` floor hash `e29c980...` and `(cd "$FLIP_WT" && /mnt/c/Users/stanl/Desktop/Projects/forgis-hack/venv/bin/python scripts/touch_off.py show | tail -n 5)` ends with `READY`.
- Cell monitor open (`http://127.0.0.1:8090`, **never** with `--allow-motion` beside the bench), with its **camera panels closed during runs** (and `--frame-server-url` if the Jetson frame server is running).
  - **CHECK 2 (same-WSL `STOP_LATCH`):** the cell monitor **must** run in the **same WSL instance / host** as the bench from a checkout whose `forgis/monitor/controls.py` has `STOP_LATCH` (`origin/main` `cefce3b`) — `git pull` the monitor checkout before the judged demo / rehearsal (otherwise a monitor STOP pressed while the bench is idle won't reach the bench via `~/.forgis/stop_latch`).

### 2. Run command (Stanley's Laptop)

- **Primary (Judged Demo — Kit Launcher UI):** Open **`http://127.0.0.1:8095`** and start preset **`'Candidate run (bench-final)'`** (runs `~/forgis-bench/run_kit_candidate.sh --repeat 0 --fast --fast-speed 0.15 --cam1` from pinned `~/forgis-bench/bench_cand` at **`claude/bench-final @ ee1769b`** **with `--cam1`** in pass-only mode, `25 N` long grip, `--air-margin 0.010`, **NO `--fast-inbin`**, and **NO `--black-metal-gate`**; web STOP = Stanley's Cell Monitor `http://127.0.0.1:8090`).
  - Confirm `--cam1` is actually active on the live process right after start:
    ```bash
    pgrep -af pickrim_bench | grep -q -- --cam1 && echo cam1 on
    ```
- **Terminal fallback (without `--cam1`, pinned `c66828e`):**
  ```bash
  ~/forgis-bench/run_kit.sh --repeat 0 --fast 2>&1 | tee -i ~/forgis-bench/logs/kit_run_$(date +%H%M%S).log
  ```
- **Pin summary:** Demo build is **`claude/bench-final @ ee1769b`** pinned in `~/forgis-bench/bench_cand` (run via `http://127.0.0.1:8095` → `'Candidate run (bench-final)'` = `~/forgis-bench/run_kit_candidate.sh --repeat 0 --fast --fast-speed 0.15 --cam1`, adding `7d5f385` empty-jaws photo reuse under `--fast` + opt-in `--fast-inbin` not passed by the demo button; **with `--cam1`** pass-only: `cam1` pass → kit box, anything else → normal rim flip, `cam1` never rejects; **NO `--fast-inbin`**, **NO `--black-metal-gate`**); **`~/forgis-bench/run_kit.sh` @ `c66828e`** (without `--cam1`) is the terminal fallback. Both run a pinned detached bench worktree (nothing in `/tmp`; refuses if `pickrim_bench.py` has local edits) with **`FLIP_WT = aa594ff`** (current `e29c980` `config/floor.json`), **`FORGIS_REPO = 6bc0c64`** (`defect.py` + untracked `model_live.json`), `25 N` long grip, `--mode kit --colour any --rim-wall east --auto --air-margin 0.010 --wall-model height` (`--fast-descent` stays **off**).
- **16:18 final 30-min validation (`~/forgis-bench/logs/ui_candidate_154754.log`, `15:47:54–16:18:28`, `ee1769b`, dense random dump):** **9 sorted in `30.5 min`** (`7 KIT`: `2 beige, 5 black`; `2 REJECT`: `2 blue`), **`3` sorted in first `6.8 min`**, `3` rim flips, `14` nudges (`3×` last-resort), `1` isolate, `8×` photo reuse (`photo 1–2 s` vs `4–13 s`), `1` beige short-grip slip caught & retried, **`0` halts / `0` aborts / `0` stuck**, **`--fast check: PASS`** (`152` fast `move_l` legs, min `32 mm` over `0.125 m` rim vs `30 mm` rule, `0` below rule, `0` fast grasp descents); stopped cleanly with `4` left (`cam1` keep-out + 2 merged piles). Expect **`~2–4` blocks sorted live** in a 10-min slot after the `~2 min` GR00T opening.
- **Do NOT pass `--detector` with `c66828e`:** M1/M2 obstacle-map and veto fixes landed later in PR #67 (`ac43bec`).
- **Verify BOTH worktree pins and current `config/floor.json` before launch:**
  ```bash
  git -C ~/forgis-bench/bench_cand rev-parse --short HEAD  # must equal ee1769b (fallback c66828e)
  git -C "$FLIP_WT" rev-parse --short HEAD                # must equal aa594ff
  git -C "$FLIP_WT" hash-object config/floor.json         # must start with e29c980
  ```
- **Confirm the pins from the bench's startup lines immediately on launch:**
  - `forgis from …` (matches pinned `FLIP_WT = aa594ff`)
  - `inspector model: …/data/inspector/model_live.json`
  - `--fast: free-space move_l 0.15 m/s … move_j 0.25 rad/s` (no `--fast-descent`)
  - `cam1 keep-out: no low move within 7 cm of the near wall at x >= 0.17`
  - `wall model: height-aware … outer fingers 45 mm`

### 3. What the log shows per cycle

- Survey list
- `INSPECTION` verdict
- `KIT`/`REJECT` done
- `cycle N took ...`
- With `--fast`, the after-run `--fast check` (`PASS`/`FAIL`)
- Summarize final counts and timings (elapsed = sum of cycle times) across one or more timestamped logs with PR #71 (merged on `main` `cefce3b`):
  ```bash
  /mnt/c/Users/stanl/Desktop/Projects/forgis-hack/venv/bin/python scripts/summarize_kit_run.py ~/forgis-bench/logs/kit_run_*.log
  ```

### 4. Stopping, auto-resume warning & restart

- Cell monitor **STOP**, `Ctrl-C`, and hardware **e-stop** all end the run (`#53`).
- **AUTO-RESUME WARNING (Wi-Fi drops):** During **`"!! connection problem (…); polling the cell for up to 180 s …"`**, the bench's built-in `ResilientCell` **can resume the arm or gripper by itself** once the cell answers (if the arm is still and `'ready'`). **Nobody reaches into the cell** — end the run with Cell Monitor **STOP** or the physical hardware **e-stop** first!
- Once halted, the arm stays put where it stopped.
- To restart, first return over the bin with **`/mnt/c/Users/stanl/Desktop/Projects/forgis-hack/venv/bin/python scripts/go_home.py --pose source_above`** (or interactive `jog_home.py` → `h` → `q`), then re-run the timestamped command above (`tee -i ~/forgis-bench/logs/kit_run_$(date +%H%M%S).log` so earlier logs are preserved).
- **Blocks left in `cam1`'s keep-out band:** if the run ends with blocks left in `cam1`'s keep-out band, **do NOT move them by hand during the judged run** (ask the organisers first if a reset between runs is allowed).

### 5. If the run halts with `BLOCK STUCK ON THE ... FINGER`

- The arm stops over the grey bin and nothing moves (the program has exited).
- Operator checks both pink tips and the blue reject box.
- **Tips clear (false alarm, seen once in staged run 3):** relaunch with the timestamped command (`~/forgis-bench/run_kit.sh --repeat 0 --fast 2>&1 | tee -i ~/forgis-bench/logs/kit_run_$(date +%H%M%S).log`) — no `jog_home.py` needed (the arm is already ready over the bin and the first move goes to the check pose); restart takes ~15 s (FastSAM loading), and `summarize_kit_run.py ~/forgis-bench/logs/kit_run_*.log` sums all logs.
- **Block really on a tip:** only after the bench has exited and with a hand on the e-stop, take it off and set it aside OUTSIDE the boxes. Tell the judges before relaunching.
- **State after relaunch:** the log's kit/reject counts restart at `0` and drop heights reset to base (tips `85 mm` over the table for the kit box, `145 mm` for reject — both over the rims); blocks already boxed stay put, and the bench simply continues on what is left in the bin. Total cost of a false halt: ~30 s.

### 6. Known limits to tell judges

Four defect types are too subtle for optical inspection:

- `black 1`: missing screw
- `black 3`: hairline crack
- `beige 1`: missing middle column
- `blue 3`: closed-side scratches

---

## 3. Fault & Recovery Playbook

| Fault / Symptom | Immediate Action | Do NOT Do | Safe Recovery Sequence |
|---|---|---|---|
| **Stuck / hooked block on pink fingertip (`STILL STUCK` / `StuckBlock`)** | Stop script (`Ctrl-C` or Cell Monitor STOP). Verify arm is completely motionless. | **Do NOT** auto-resume or command wide-open blindly while hooked. | 1. Confirm arm halted (`mode == 'ready'`, not moving; on `claude/bench-final` / `c66828e`, PR #53 + PR #58 immediately raise fatal `StuckBlock` with no near-wall knock-off while `--cam1-wall > 0`). 2. Only after the program has exited: take the block off by hand (no pendant jogging during a judged run), set it aside outside the boxes, tell the judges. 3. Visually verify jaws empty (`width` clean). 4. `go_home.py --pose source_above`. 5. Restart script manually with a new timestamped log. |
| **Protective stop or hardware E-STOP** | **`Ctrl-C` the running script FIRST — BEFORE resetting the robot!** | **Do NOT** reset pendant while a script or retry loop is still alive. | 1. Press `Ctrl-C` on the terminal (on `claude/bench-final` / `c66828e`, PR #53 is already merged and latches `RunAborted`, never auto-resuming `--repeat 0`; on `main`, Operator UI latches E-STOP until Reset). 2. Inspect cell and clear physical obstruction. 3. Reset E-STOP / protective stop on teach pendant (`≥ 5.5 s` cool-down). 4. Confirm `mode == 'ready'`. 5. Run `/mnt/c/Users/stanl/Desktop/Projects/forgis-hack/venv/bin/python scripts/go_home.py --pose source_above`. 6. Click Reset Kit (if UI) and restart manually. |
| **Wi-Fi hiccup / `"!! connection problem … polling the cell for up to 180 s"` / Jetson frame server `503`** | **DO NOT reach into the cell!** During `pickrim_bench.py`'s 180 s reconnect poll, the arm or gripper can **resume by itself** if still and `'ready'`. End with Cell Monitor **STOP** or hardware **e-stop** if intervention is needed. | **Do NOT** reach into the cell during a connection drop, or stream learned servo chunks on stale frames. | 1. **Kit bench (`claude/bench-final` / `c66828e`):** wait clear of the cell for automatic recovery OR press Cell Monitor **STOP** / hardware **e-stop** to abort cleanly (`budget_s=180 s`, reads `STOP_LATCH` every 0.5 s). 2. **Frame server (`:5570`, if running):** on `503` / 0 frames, run the 1 s throwaway `record_start`/`record_stop(keep=False)` (Step 1.1); on connection refused, restart `jetson_frame_server.py` on Jetson. 3. *(Separate PR note: standalone `forgis/resilient_cell.py` lives in **PR #50 `antigravity/resilient-cell` @ `7174e0c`**, not yet on `main` — `< 5 s` read drops, `allow_unanswered_move_resume=False`, in-flight STOP watcher.)* |
| **Cell gateway restart** | Stop all laptop clients (`Ctrl-C`); wait for gateway service to come back. | **Do NOT** immediately send a gripper command if a block is held (re-activation cycles full open/close!). | 1. Check `venv/bin/python -c "from forgis.cell import connect; c=connect(10); print(c.state()['mode'], c.gripper_state())"`. 2. Confirm `mode == 'ready'`, sane `position` / `tcp_pose`, and check whether jaws hold a block (if holding, only after the program has exited and with a hand on the e-stop, remove it by hand and set it aside outside the boxes before any gripper call). 3. Re-trigger dataset mode (Step 1.1) and verify `jetson_frame_server.py`. 4. Run `go_home.py --pose source_above`, then restart demo script. |

### Critical Note on STOP Latch (`~/.forgis/stop_latch`)
- Clicking **STOP** in `scripts/cell_monitor.py` (on `main` `cefce3b`, PR #59/#60) writes `time.time()` to `~/.forgis/stop_latch` in **`~0.5 ms`** (latch write latency, `≤ 50 ms` join cap, skipped on `--fake`) *before* sending `cell.stop()`.
- **Who reads `~/.forgis/stop_latch`:**
  - `scripts/pickrim_bench.py` (`claude/bench-final` / `c66828e` / **`claude/pickrim-bench` PR #48, PR #53 already merged**) — its built-in `ResilientCell` (`budget_s=180 s`) reads `STOP_LATCH` before every arm/gripper command and via a `0.5 s` watcher, raising `RunAborted` with zero further commands even if STOP landed between moves.
  - `forgis/resilient_cell.py` on **PR #50 (`antigravity/resilient-cell` @ `7174e0c`, NOT yet on `main`)** — `DEFAULT_USE_MONITOR_STOP_LATCH=True`, raises `StopRequested` (with in-flight STOP follow-up watcher).
  - **Current `main` controllers** (`operator_ui.py`, `orchestrator.py`, `fallback_pick.py`, `cell.py`, `try_learned_stage1.py`) **do NOT read `~/.forgis/stop_latch` yet** — until PR #50 / orchestrator latch checking lands on `main`, use the hardware E-STOP, Operator UI E-STOP, or `Ctrl-C` in the terminal.
- **In-flight command caveat:** a command already in flight past the pre-send latch check is **not** refused pre-send — it is halted by STOP follow-up re-sends or the physical hardware E-STOP.
- Because the latch is a local file, the Cell Monitor and the active bench / `ResilientCell` **must run on the same host / WSL instance** (or share `FORGIS_STOP_LATCH`).

---

## 4. Clean Shutdown Procedure

1. **Stop the active controller cleanly:** press **`Ctrl-C`** in the `operator_ui.py`, `pickrim_bench.py`, or `try_learned_stage1.py` terminal (triggers immediate stop/E-STOP and exits cleanly).
2. **Verify empty jaws:** visually confirm no terminal block is held or hooked on the pink fingertips; remove any loose block from the gripper by hand if needed.
3. **Park the arm safely:**
   ```bash
   venv/bin/python scripts/go_home.py --pose home
   # (or --pose source_above between consecutive demo heats)
   ```
4. **Stop the Cell Monitor:** press `Ctrl-C` in the `scripts/cell_monitor.py` terminal (also stop any SSH GR00T tunnel `ssh -N -L ...`).
5. **Confirm zero lingering arm clients:**
   ```bash
   pgrep -af "operator_ui|pickrim_bench|cell_monitor|jog_home|try_learned_stage1" || echo "clean: no cell processes running"
   ```
