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
| Cell Monitor Dashboard | `http://127.0.0.1:8090` | Read-only by default; writes STOP latch `~/.forgis/stop_latch` on `main` (PR #59/#60; skipped on `--fake`) |
| Operator Console & Judge View | `http://127.0.0.1:8080/` and `http://127.0.0.1:8080/present` | `/` = operator controls; `/present` = read-only 1920×1080 projector view |
| GR00T N1.7 Server (Stage 1) | `gpu-a:5560` (real-only `run 3b`, primary) / `gpu-a:5559` (`run 3`, fallback) | Tunnel over SSH (`-L 5560:127.0.0.1:5560`); auth via `GROOT_API_TOKEN` |
| Bin Geometry Calibration | `config/floor.json` — `git hash-object` must be **`e29c980...`** | PR #55 (`2026-12-13 06:52 CET` re-measure after `~1 cm` west bin shift) |
| Inspector Model | `main`: `data/inspector/model.json` (`FORGIS_DEFECT_MODEL`); `claude/pickrim-bench`: `data/inspector/model_live.json` (fallback `model.json`) | `main` (`forgis/defect.py`) has no `model_live.json` lookup (`operator_ui.py` uses `--anomaly-model` for legacy `BlockAnomalyScorer`); `--inspector-model` + `model_live.json` live in `pickrim_bench.py` (`claude/pickrim-bench`, PR #48) |
| Local STOP Latch File | `~/.forgis/stop_latch` (override: `FORGIS_STOP_LATCH`) | **Same machine** as Cell Monitor. Written by `cell_monitor.py` on `main` (skipped on `--fake`); read by `pickrim_bench.py`'s built-in `ResilientCell` on `claude/pickrim-bench` (PR #48 + PR #53 merged) & PR #50 `forgis/resilient_cell.py` (`5121618`, not yet on `main`). Current `main` controllers do **not** read it yet |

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

### Step 1.2 — Cell Monitor (Same Machine as Bench / Orchestrator)

Run the Cell Monitor on the **same operator laptop** that runs `pickrim_bench.py` or `operator_ui.py` so its **STOP** button writes the local latch file (`~/.forgis/stop_latch`, overridable via `FORGIS_STOP_LATCH`, skipped on `--fake`) **before** sending `cell.stop()` (`≤ 50 ms` latch write, PR #59/#60 on `main`). On `claude/pickrim-bench` (PR #48, **PR #53 already merged**), `pickrim_bench.py`'s built-in `ResilientCell` (`budget_s=180 s`) reads this latch by default and halts between moves; `forgis/resilient_cell.py` in PR #50 (`antigravity/resilient-cell` @ `5121618`, `DEFAULT_USE_MONITOR_STOP_LATCH=True`, not yet on `main`) also reads it. **Current `main` controllers (`operator_ui.py`, `orchestrator.py`, `fallback_pick.py`, `cell.py`, `try_learned_stage1.py`) do not read `~/.forgis/stop_latch` yet** — use the hardware E-STOP, Operator UI E-STOP, or `Ctrl-C` to halt `main` runs cleanly.

- **Recommended (read-only telemetry + STOP button only):**
  ```bash
  venv/bin/python scripts/cell_monitor.py
  ```
- **Only if dashboard motion controls are explicitly needed (hardware E-STOP attended):**
  ```bash
  venv/bin/python scripts/cell_monitor.py --allow-motion
  ```
- Open `http://127.0.0.1:8090` and verify live joint telemetry, `mode == ready`, and camera feeds. *(Note: `--fake` mode never touches `~/.forgis/stop_latch`.)*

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

> **Never launch both `operator_ui.py` and `pickrim_bench.py` at the same time.**

- **Path A — Workstream D Operator UI + Judge Presenter View (`scripts/operator_ui.py`):**
  - *All-scripted demo (with rim-ledge flip on PR #34, awaiting re-check 7):*
    ```bash
    venv/bin/python scripts/operator_ui.py --live --stage1 scripted --stage2 scripted \
      --instruction "2 blue, 2 black, 1 beige"
    # On PR #34 branch (origin/antigravity/fallback-pick-ready), also accepts: --flip-mode rim --rim-wall east
    ```
  - *Hybrid learned Stage 1 (`run 3b`) + scripted Stage 2 (**NOT for the main demo**):* live today, `run 3b` ends in the same middle-east area whatever the scatter (hovering over empty floor once the middle is cleared), so learned + scripted mostly falls back to re-surveying. Use **only** after Yubo's `prepos` target-selection handoff passes a live trial:
    ```bash
    venv/bin/python scripts/operator_ui.py --live --stage1 learned --stage2 scripted \
      --groot-host 127.0.0.1 --groot-port 5560 \
      --frame-server http://192.168.252.41:5570 --stop-and-go \
      --instruction "2 blue, 2 black, 1 beige"
    ```
  - Open Operator Console at **`http://127.0.0.1:8080/`** on the operator laptop and read-only Judge View at **`http://127.0.0.1:8080/present`** on the projector.

- **Path B — Standalone Supervised Learned Stage-1 Demo (`scripts/try_learned_stage1.py`):**
  ```bash
  # Dry-run rehearsal first (live cameras + GR00T + FK fences, ZERO arm motion):
  venv/bin/python scripts/try_learned_stage1.py --colour blue --groot-port 5560 \
    --frame-server http://192.168.252.41:5570 --dry-run
  # Live supervised Stage-1 approach + hover (prompts "Type 'go'" unless --yes is passed):
  venv/bin/python scripts/try_learned_stage1.py --colour blue --groot-port 5560 \
    --frame-server http://192.168.252.41:5570
  ```

- **Path C — Live Bench (`scripts/pickrim_bench.py`, on `claude/pickrim-bench` PR #48 — NOT yet on `main`):**
  *(Already includes PR #53 STOP latch / `RunAborted` / built-in `ResilientCell` `budget_s=180 s` AND PR #58/#61/#63 `cam1` near-wall keep-out `--cam1-wall 0.07` = `7 cm` default ON at `x ≥ 0.17 m`.)*
  ```bash
  FORGIS_REPO=~/forgis-hack venv/bin/python scripts/pickrim_bench.py \
    --mode kit --colour any --rim-wall east --auto --air-margin 0.010 --repeat 10
  # Optional height-aware wall model: add --wall-model height --outer-reach 0.045
  # Continuous until empty: --repeat 0 (stops on 3 consecutive failed cycles or ANY RunAborted/STOP)
  ```

---

## 2. Pre-Run Safety Checklist

Complete **every** item before pressing **Start** or passing `--auto`:

- [ ] **Human at Hardware E-STOP:** Dedicated operator with hand ready on the physical red E-STOP mushroom; UR teach pendant powered on and within immediate reach.
- [ ] **Fixtures Physically Taped & Footprints Verified:**
  - Grey **source bin** taped down on its marked footprint (it shifted `~1 cm` west prior to PR #55).
  - Entire **`cam1` stack** (crate, tray, beige bucket, camera post) taped down and aligned on its marked footprint (do not bump `cam1` without retraining).
  - Green **kit tray** (`kit_above`) and blue **reject bin** (`reject_above`) seated on their marked spots and empty.
- [ ] **Verify Exact Bin Geometry Hash (`config/floor.json`) in the Active Checkout (`FLIP_WT`):**
  Check the exact checkout the bench or orchestrator actually loads (not only the repo root!):
  ```bash
  git hash-object config/floor.json
  # When running scripts/pickrim_bench.py from FLIP_WT, check FLIP_WT directly:
  git -C "${FLIP_WT:-.}" hash-object config/floor.json
  ```
  Both must start with **`e29c980`** (`e29c9806b31fd2bacdb71df0422c904507831fbf` — PR #55 re-measured `source_bin`: `x = [0.1164, 0.3470] m`, `y = [0.4230, 0.7547] m`, `wall_top_z = 0.1008 m`). Also confirm readiness:
  ```bash
  venv/bin/python scripts/touch_off.py show | tail -n 5   # must end with: READY
  ```
- [ ] **Robot-Side Bin Wall Clearance & PR #56 FK Keep-Out:**
  - On `claude/pickrim-bench` (PR #48): **PR #58/#61/#63 `--cam1-wall 0.07` (`7 cm` at `x ≥ 0.17 m`) is already merged and ON by default** (skipping near-wall low moves, disabling near-wall knock-offs, and forcing east rim flips); avoid placing blocks within `7 cm` of the grey source bin's robot-side (`y_min`) wall so they stay pickable.
  - On `main` / PR #34 checkouts without `--cam1-wall`: **do NOT place blocks within `10 cm` of the grey source bin's robot-side (`y_min`) wall** (forearm vs `cam1` stack protection).
  - **PR #56 FK `cam1` keep-out (`forgis/fk.py`, on `main`):** **OFF by default** unless `FORGIS_FENCE_KEEP_OUT=1` is exported — per Yubo, **keep `FORGIS_FENCE_KEEP_OUT` OFF for the bench** (rely on `--cam1-wall 0.07` on `claude/pickrim-bench`).
- [ ] **Arm State & Single-Controller Rule:**
  - Move arm cleanly to survey pose: `venv/bin/python scripts/go_home.py --pose source_above`
  - Confirm `mode == 'ready'`, freedrive OFF, gamepad jogging OFF, gripper jaws **empty** and undamaged (pink fingertips seated).
  - Confirm **only ONE process** is commanding the arm (`pgrep -af "operator_ui|pickrim_bench|jog_home|try_learned_stage1"`).
  - Clear any stale local STOP latch only **after** confirming the cell is clear (restarting `pickrim_bench.py` creates a fresh start timestamp; a latch newer than the run start immediately refuses motion).
- [ ] **Inspector Model & Camera Health:**
  - Verify the active model file exists: on `main`, `forgis/defect.py` defaults to `data/inspector/model.json` (`FORGIS_DEFECT_MODEL` overrides; `operator_ui.py` also accepts `--anomaly-model` for legacy `BlockAnomalyScorer`); on `claude/pickrim-bench`, `pickrim_bench.py` defaults to `data/inspector/model_live.json` (fallback `model.json`, override `--inspector-model`). Check `ls -lh data/inspector/model.json data/inspector/model_live.json`.
  - Confirm both `cam1` (upright + cropped in policy view) and `cam2` (wrist) show crisp, untorn, well-exposed live frames (`TargetBrightness=72` lighting/canopy in place).

---

## Kit bench demo

### 1. Setup

- Grey source bin loaded with all blocks.
- Green kit box and blue reject box empty.
- Arm in `'ready'` mode with jogging off.
- Dedicated operator at the physical e-stop.
- Cell monitor open (`http://127.0.0.1:8090`).
  - **CHECK 2:** the cell monitor **must** run from a checkout whose `forgis/monitor/controls.py` has `STOP_LATCH` (`origin/main`) — `git pull` the monitor machine before `14:00` (otherwise a monitor STOP pressed while the bench is idle won't reach the bench via `~/.forgis/stop_latch`).

### 2. Run command

```bash
~/forgis-bench/run_kit.sh --repeat 0 [--fast] [--detector /mnt/c/Users/stanl/Desktop/Projects/forgis-hack/data/detector/<model>.pt] [--cam1] 2>&1 | tee ~/forgis-bench/logs/kit_run.log
```

`~/forgis-bench/run_kit.sh` runs the pinned detached worktree of `claude/pickrim-bench` (nothing in `/tmp`; refuses if `pickrim_bench.py` has local edits) and adds `--mode kit --colour any --rim-wall east --auto --air-margin 0.010 --wall-model height` itself. *(The optional bracketed flags `[--fast]`, `[--detector /mnt/c/Users/stanl/Desktop/Projects/forgis-hack/data/detector/<model>.pt]`, and `[--cam1]` will be picked after the staged runs.)*

### 3. What the log shows per cycle

- Survey list
- `INSPECTION` verdict
- `KIT`/`REJECT` done
- `cycle N took ...`
- With `--fast`, the after-run `--fast check`

### 4. Stopping & restart

- Cell monitor **STOP**, `Ctrl-C`, and hardware **e-stop** all end the run (`#53`).
- The arm stays put where it stopped.
- To restart, first return home with `jog_home.py h`, then re-run the command above.

### 5. If the run halts with `BLOCK STUCK ON THE ... FINGER`

- The arm stops over the grey bin and nothing moves (the program has exited).
- Operator checks both pink tips and the blue reject box.
- **Tips clear (false alarm, seen once in staged run 3):** relaunch the same `~/forgis-bench/run_kit.sh` command — no `jog_home.py` needed (the arm is already ready over the bin and the first move goes to the check pose); restart takes ~15 s (FastSAM loading).
- **Block really on a tip:** remove it by hand while the arm is idle, place it in the box its verdict named, then relaunch.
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
| **Stuck / hooked block on pink fingertip (`STILL STUCK` / `StuckBlock`)** | Stop script (`Ctrl-C` or Cell Monitor STOP). Verify arm is completely motionless. | **Do NOT** auto-resume or command wide-open blindly while hooked. | 1. Confirm arm halted (`mode == 'ready'`, not moving; on `claude/pickrim-bench` PR #48, PR #53 + PR #58 immediately raise fatal `StuckBlock` with no near-wall knock-off while `--cam1-wall > 0`). 2. Clear block manually (or use teach pendant / safe jog if needed). 3. Visually verify jaws empty (`width` clean). 4. `go_home.py --pose source_above`. 5. Restart script manually. |
| **Protective stop or hardware E-STOP** | **`Ctrl-C` the running script FIRST — BEFORE resetting the robot!** | **Do NOT** reset pendant while a script or retry loop is still alive. | 1. Press `Ctrl-C` on the terminal (on `claude/pickrim-bench` PR #48, PR #53 is already merged and latches `RunAborted`, never auto-resuming `--repeat 0`; on `main`, Operator UI latches E-STOP until Reset). 2. Inspect cell and clear physical obstruction. 3. Reset E-STOP / protective stop on teach pendant (`≥ 5.5 s` cool-down). 4. Confirm `mode == 'ready'`. 5. Run `venv/bin/python scripts/go_home.py --pose source_above`. 6. Click Reset Kit (if UI) and restart manually. |
| **Jetson frame server death / `503` / Wi-Fi hiccup** | Check `FrameServerCams` error or `GET /health` on `:5570`. | **Do NOT** keep streaming learned servo chunks on stale frames. | 1. If `503` / 0 frames: run the 1 s throwaway `record_start`/`record_stop(keep=False)` (Step 1.1) to restore dataset mode. 2. If connection refused: restart `jetson_frame_server.py` on Jetson (Step 1.1). 3. If Jetson server cannot recover: drop `--frame-server` and use `--stop-and-go` (uses `cell.image()`), or switch Stage 1 to `scripted`. Note: `forgis/resilient_cell.py` lives in **PR #50 (`antigravity/resilient-cell` @ `5121618`, NOT yet on `main`)** (rides out `< 5 s` read drops, fails closed on unanswered moves `allow_unanswered_move_resume=False` and outages `≥ 5 s`, never retries servo streams, `DEFAULT_USE_MONITOR_STOP_LATCH=True`); `scripts/pickrim_bench.py` on `claude/pickrim-bench` (PR #48) has its own built-in `ResilientCell` (`--reconnect-s 180` / `budget_s=180 s`, reads `STOP_LATCH` by default). |
| **Cell gateway restart** | Stop all laptop clients (`Ctrl-C`); wait for gateway service to come back. | **Do NOT** immediately send a gripper command if a block is held (re-activation cycles full open/close!). | 1. Check `venv/bin/python -c "from forgis.cell import connect; c=connect(10); print(c.state()['mode'], c.gripper_state())"`. 2. Confirm `mode == 'ready'`, sane `position` / `tcp_pose`, and check whether jaws hold a block (if holding, move over `reject_above` or clear manually before any gripper call). 3. Re-trigger dataset mode (Step 1.1) and verify `jetson_frame_server.py`. 4. Run `go_home.py --pose source_above`, then restart demo script. |

### Critical Note on STOP Latch (`~/.forgis/stop_latch`)
- Clicking **STOP** in `scripts/cell_monitor.py` (on `main`, PR #59/#60) writes `time.time()` to `~/.forgis/stop_latch` (within `≤ 50 ms`, skipped on `--fake`) *before* sending `cell.stop()`.
- **Who reads `~/.forgis/stop_latch`:**
  - `scripts/pickrim_bench.py` on **`claude/pickrim-bench` (PR #48, PR #53 already merged)** — its built-in `ResilientCell` (`budget_s=180 s`) reads `STOP_LATCH` by default and raises `RunAborted` with zero further arm or gripper commands even if STOP landed between moves.
  - `forgis/resilient_cell.py` on **PR #50 (`antigravity/resilient-cell` @ `5121618`, NOT yet on `main`)** — `DEFAULT_USE_MONITOR_STOP_LATCH=True`, raises `StopRequested`.
  - **Current `main` controllers** (`operator_ui.py`, `orchestrator.py`, `fallback_pick.py`, `cell.py`, `try_learned_stage1.py`) **do NOT read `~/.forgis/stop_latch` yet** — until PR #50 / orchestrator latch checking lands on `main`, use the hardware E-STOP, Operator UI E-STOP, or `Ctrl-C` in the terminal.
- **In-flight command caveat:** a command already in flight past the pre-send latch check is **not** refused pre-send — it is halted by STOP follow-up re-sends or the physical hardware E-STOP.
- Because the latch is a local file, the Cell Monitor and the active bench / `ResilientCell` **must run on the same host** (or share `FORGIS_STOP_LATCH`).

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
