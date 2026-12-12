# Physical-AI Pipeline & Safety Architecture — Switchgear Kitting (`UR12e_2`)

**Forgis × NVIDIA Physical AI Hackathon — Challenge 3 (Switchgear Kitting)**  
*Built on NVIDIA Cosmos · NVIDIA GR00T N1.7 · NVIDIA Flora · NVIDIA Isaac Sim*

---

## 1. System Overview: Two-Stage Closed-Loop Architecture

Switchgear kitting on `UR12e_2` requires picking intact blue, black, and beige DIN-rail terminal blocks into an exact 5-block kit while rejecting any defective block (including never-seen defects) and handling scarce colours (only 1 good beige block in the standard 20-block set). End-to-end VLAs at `640×480` cannot reliably resolve 2–3 mm screw or rail-foot defects, count exact kit quotas, or guarantee zero defect leakage.

We therefore split execution into **two stages decoupled by an out-of-VLA inspection gate**, driven by a single thread-safe orchestrator (`forgis/orchestrator.py:KittingOrchestrator`) with independent `learned|scripted` flags per stage:

1. **Stage 1 — Colour-Conditioned Approach & Inspect** (`stage1=learned|scripted`):
   - Canonical prompt (`forgis/kit_state.py:stage1_prompt`): `"approach and inspect the <colour> terminal block"` (fallback: `"approach and inspect the terminal block"`).
   - **Learned path (`LiveCellPolicyRunner` + `forgis/groot_client.py`):** streams `cam1` (upright + cropped) and `cam2` JPEGs over ZeroMQ to `scripts/groot_server.py`, pre-validates every 16-step joint chunk through `forgis/fk.py`, and stops cleanly once the arm reaches a stationary inspection hold above a block.
   - **Automatic safe fallback:** a clean Stage-1 timeout (`9.5 s`) lifts straight up and falls back to scripted Stage 1 (`FallbackPolicyRunner`); safety violations (`fk_violation`, `speed_violation`, `protective_stop`, `gripper_fault`, `invalid_policy_output`) **never** hand off to scripted motion.
2. **Inspection Gate — Always Outside the VLA** (`forgis/inspector.py`, `forgis/anomaly.py`, `forgis/kit_state.py`):
   - Holds stationary at hover (`hold_and_inspect`), repairs GigE packet-loss row tears (`detect_torn_rows` / `repair_torn_rows`), and evaluates colour, visible face (`open`/`closed`), outline integrity, and local anomaly score against threshold `τ` (`CompositeInspector`).
   - **Deterministic recall-biased router (`KitStateManager.decide`, `PLAN.md §5.3`):**
     - `KIT` only when the open face is confirmed, intact & anomaly `< τ`, outline OK, and colour is confident and needed.
     - `SKIP` (no grasp) when colour quota is full or a non-scarce block is closed-side up.
     - `FLIP` on the staging pad (up to 3 tries) for scarce colours (beige, or `≤ 2` estimated remaining good supply) lying closed-side up.
     - `SECOND_LOOK` once for uncertain verdicts on scarce colours; fail-closed `REJECT` on all other defects, low confidence, or errors.
   - **NVIDIA Cosmos Reason 2 (`nvidia/Cosmos-Reason2-8B`):** generates human-readable QC explanations for the UI (`cosmos_has_vote=False` by default); promoted to a reject vote **only** if `scripts/eval_cosmos_gate.py` passes `PLAN.md §5.3` (`0` false rejects on good blocks, `< 3.0 s` per call).
3. **Stage 2 — Pick, Place, Reject, or Flip** (`stage2=learned|scripted`, scripted default):
   - Canonical prompts (`forgis/kit_state.py:stage2_prompt`): `"pick the <colour> terminal block and place it in the kit tray|reject bin"` and `"pick the <colour> terminal block and flip it on the staging pad"`.
   - Remains `scripted` (`forgis/fallback_pick.py`) by default because `forgis/fk.py` enforces a global `≥ 10 mm` closed-fingertip floor margin with no grasp phase yet. Every pick is verified by calibrated gripper width bands (`check_grasp_width`) and post-release reopen (`≥ 80 mm`).
4. **Operator Console & Read-Only Presenter View** (`scripts/operator_ui.py`, `forgis/ui.py`, `forgis/present.py`):
   - Zero-dependency Python `ThreadingHTTPServer` serving the Operator Console (`GET /`) with pinned E-STOP (`Space`/`Esc`), live per-stage `LEARNED`/`SCRIPTED` toggles, light-colour alias parsing (`grey`/`gray`/`cream`/`white`/`ivory` → `beige`), supply warnings, recovery counters, and pipeline status panel (`pipeline_status.json`).
   - Read-only 1920×1080 projector view for judges at `GET /present` (zero robot controls) showing live cameras (`cam2`, `cam1`, and `cam1_policy` cropped view), kit slots, reject cards, inspection gauge, NVIDIA pipeline status, and per-instruction scoreboard.

```mermaid
flowchart LR
    subgraph Runtime["Live Cell Closed Loop (UR12e_2)"]
        UI["Operator UI and Instruction (forgis/ui.py, /present)"] --> KS["KitStateManager (forgis/kit_state.py)"]
        KS --> S1["Stage 1: Approach and Inspect (GR00T N1.7 or Scripted)"]
        S1 --> FK["Pre-Servo FK and Speed Fence (forgis/fk.py, fail-closed)"]
        FK --> ARM["UR12e_2 + 2F-140 (lock-free 1.5s E-STOP)"]
        ARM --> INSP["Hold and Inspect Gate: Tear Repair + Local Anomaly + Cosmos Reason 2"]
        INSP --> GATE{"Deterministic Gate: KIT / REJECT / SKIP / FLIP"}
        GATE -->|KIT / REJECT / FLIP| S2["Stage 2: Guarded Pick and Place (fallback_pick.py)"]
        GATE -->|SKIP / SECOND_LOOK| KS
        S2 --> VER["Grasp Width and Reopen Check"] --> KS
    end

    subgraph Flywheel["Physical-AI Data Flywheel (scripts/pipeline.sh on Brev RTX PRO 6000)"]
        REC["MCAP Episodes + .skills.jsonl (DataEngineRecorder to GCS)"] --> CONV["mcap_to_lerobot.py (15 fps, Tear Mend, cam1 Crop)"]
        CONV --> FLORA["NVIDIA Flora Rewarder: Filter Failures and Cache"]
        FLORA --> TRANS["NVIDIA Cosmos Transfer 2.5 (edge/distilled, Guardrails ON, optional)"]
        SIM["NVIDIA Isaac Sim Twin (UR12e_2 CAD Stage-1, sim/, optional)"] --> TRAIN
        FLORA --> TRAIN["NVIDIA GR00T N1.7 3B Post-Training (ur12e_config.py)"]
        TRANS --> TRAIN
        TRAIN --> EVAL["Open-Loop Held-Out Eval (eval.log to pipeline_status.json)"]
        EVAL --> SERVE["scripts/groot_server.py (Token-Auth ZMQ + JPEG)"]
    end

    ARM -. "Every cycle recorded" .-> REC
    SERVE -. "Action chunks (16x6 at 15 Hz)" .-> S1
```

---

## 2. Hardware & Calibration Reality on `UR12e_2`

Every geometric and visual constant is stored in versioned config/source files and cross-checked by unit tests (`tests/test_fingertips.py`, `tests/test_fk.py`, `tests/test_camera_view.py`):

| Subsystem | Verified Value / Rule | Source of Truth |
|---|---|---|
| **Robot kinematics** | `UR12e_2` (SN `20245200109`), factory calibration hash `calib_17906516324204548468`; FK matches controller `tcp_pose` to **`0.005 mm` max / `0.0003°` max** (25 samples) | `config/ur12e_2_kinematics.yaml`, `forgis/fk.py` |
| **Cell TCP vs pink fingertips** | Cell TCP = **`0.240 m`** from flange (stock 2F-140; preserved for `cam2` calibration & recordings). Closed soft pink fingertips = **`0.272 m`** from flange (**`32 mm` below TCP**, `±3 mm`, `68 mm` pink length below `10 mm` aluminium blocks; tips rise up to `23 mm` fully open) | `forgis/tool.py` (`FINGERTIP_BELOW_TCP_M = 0.032`), synced with `sim/cell.yaml` |
| **Measured planes** | Table top **`-0.019 m`** (`table_z_m = -0.0198 m`, tilt `0.069°`, 68 corners); source bin floor **`-0.0165 m`** (`bin_floor_z_m = -0.01645 m`, tilt `0.225°`, 24 corners) | `config/floor.json` via `scripts/board_plane.py` (ChArUco) |
| **Transit height & poses** | Tips `≥ 0.25 m` above table and `≥ 0.12 m` above source rim (`TCP ≥ 0.262 m` via `transit_tcp_z_from_floor_json`); `home`, `source_above`, `kit_above` (`z = 0.2972 m`), `reject_above` (`z = 0.2972 m`) | `forgis/tool.py`, `forgis/cell.py`, `config/poses.json` |
| **Bins & blocks** | Source = grey (`400×300×120 mm`), Kit = green Small Box 8 (`162×108×63 mm`), Reject = blue Small Box 7 (`108×108×63 mm`). Blocks: RS PRO 878-7496 (`5.1×60.0×46.5 mm`), Wieland WTN 4 (`6.1×40.7×40.9 mm`). Standard set: 7 good blue, 5 good black, **1 good beige**, 7 defective | `PLAN.md §4`, `assets/cad/README.md`, `forgis/kit_state.py` |
| **Gripper width map** | Empirical reading `≈ 14.8 mm + 0.88 × actual_mm` (empty `< 17 mm`, on-edge pinch `18–23 mm`, flat RS PRO `~56 mm`, flat WTN 4 `~51 mm`); calibrated width map + rise curve `Δ(w)` written on-cell to `config/gripper.json` | `forgis/fallback_pick.py`, `forgis/kit_state.py`, `scripts/touch_off.py` (`gripper`) |
| **Wrist camera (`cam2`)** | OpenCV fisheye (`cv2.fisheye.*`, 25 samples, **`0.246 px` RMS** @ `2048×1536`, LOO `0.27 mm` RMS / `1.1 mm` max at `20–39 cm`); valid radius `~900 px` @ `2048×1536` (`~450 px` @ `1024×768`, `~280 px` @ `640×480`) | `config/calibration/cam2.json`, `scripts/calib_solve.py` |
| **GigE exposure & tear repair** | Fixed GigE exposure (**`TargetBrightness=72`**), settled capture (`moving == False` + `≥ 0.4 s`), and automatic torn-row detection/interpolation in both runtime perception and training conversion | `forgis/inspector.py`, `scripts/mcap_to_lerobot.py` |
| **`cam1` train/serve crop parity** | `cam1` is mounted upside down; both `scripts/mcap_to_lerobot.py --flip cam1` (`ffmpeg_filter`) and `LiveCellPolicyRunner` (`apply_view`) apply the exact crop `[0.205, 0.463, 0.742, 1.0]` at `640×480` while recordings keep full frames | `config/cameras.json`, `forgis/camera_view.py` |

---

## 3. Defense-in-Depth Safety Architecture

Because the cell's built-in workspace box only halts servo motion *after* the TCP exits the box, every learned and scripted motion is guarded pre-execution across five layers:

1. **Pre-Servo FK & Speed Fence (`forgis/fk.py`, `forgis/orchestrator.py`):**
   - `LiveCellPolicyRunner` **fails closed** if `forgis/fk.py` is missing or `config/floor.json` lacks a valid table plane.
   - Every GR00T batch is checked before `cell.servo()` for: shape `(1..45, 6)` + finiteness, UR12e_2 joint limits with `1.0°` inward margin, inter-step and live-to-step-0 joint speed `≤ 0.5 rad/s` + first jump `≤ 0.1 rad` (`check_servo_speed_fence`), TCP workspace box (`x ∈ [-0.80, 0.45]`, `y ∈ [0.25, 1.05]`, `z ≤ 0.80 m`), and **multi-part floor clearance** against both table and bin-floor planes: closed pink fingertips (`≥ 10 mm`), open fingertip ring (`0.085 m` radius, `≥ 5 mm`), aluminium finger blocks (`0.114 × 0.020 m` plate, `≥ 5 mm`), gripper body (`≥ 20 mm`), elbow/wrists (`≥ 20 mm`), and `cam2` housing (`≥ 15 mm`).
   - Any violation drops the batch and calls `emergency_stop()`. `servo_stop()` is always executed in `finally`.
2. **Scripted Calibration, Workspace & Fingertip-Floor Guards (`forgis/fallback_pick.py`):**
   - `_require_live_calibration()` refuses live scripted execution unless `config/floor.json` has measured `table_z_m`, `plane_abc`, `bin_floor_z_m`, `source_bin` bounds + `wall_top_z_m` matching `FINGERTIP_FROM_TOOL0_M = 0.272`, and `config/gripper.json` (written on-cell by `scripts/touch_off.py gripper`) is loaded.
   - `_safe_move_l()` checks the derived `WorkspaceBox` and enforces closed-fingertip height (`TCP z + 0.032 · R[2,2] ≥ floor_under_m(x, y)`) before every `move_l`.
3. **Quaternion / Taper / Tilt Bin-Wall Clearance (`check_bin_wall_clearance`, `forgis/tool.py:reach_below_m`, `hover_xyz`):**
   - Computes exact height-dependent reach for every part below `wall_top_z_m + 5 mm` (linearly tapered pink fingers `5–22 mm`, aluminium blocks `44 mm` above `65 mm`, 2F-140 outer fingers `64 mm` above `80 mm`), rotates along/across closing axes using the tool quaternion `quat`, adds lateral tilt offset, and refuses tilt `> 20.0°` (`MAX_WALL_TILT_DEG`) under the rim.
   - Near bin walls, `hover_xyz` automatically lifts so fingertips clear the rim by `≥ 20 mm` (`RIM_TIPS_CLEARANCE_M`).
4. **Guarded Descent with Wrench Baseline (`FallbackPolicyRunner._guarded_descend`):**
   - Approaches to `grasp_z + 15 mm`, reads a pre-descent `tcp_wrench` `fz` baseline, and descends incrementally at `≤ 10 mm/s`; if `|Δfz| > 8 N`, backs off `1 mm` before closing.
5. **Lock-Free Latched E-STOP (`1.5 s` timeout) & `_StopGuardedCell`:**
   - `scripts/operator_ui.py` allocates separate `Cell` connections: `move_cell (60 s)`, `ctrl_cell (15 s)`, `cam_cells (15 s)`, and a dedicated lock-free `estop_cell (timeout_s=1.5)`.
   - `emergency_stop()` sets `_estop_latched` without acquiring `_cell_lock` and immediately sends `servo_stop()`, `stop()`, and `gripper_stop()`, latching until an explicit operator Reset.
   - `_StopGuardedCell` wraps every RPC inside `go_home` / `_move_pose` (alongside `should_stop`) so a stop landing between `capabilities()`, `state()`, lift `move_l()`, and `move_j()` is never dropped.
   - Protective stops pause for explicit operator `Confirm Recovery` (`≥ 5.6 s` wait → `recover()` → vertical lift → `go_home`); gripper faults lift and transit over `reject_above` (or `source_above` in data-engine mode) *before* re-activation opens the fingers.

---

## 4. Data Flywheel & NVIDIA Physical-AI Stack

One script (`scripts/pipeline.sh`) automates data ingestion through checkpoint deployment on Brev **NVIDIA RTX PRO 6000 (96 GB, `sm_120`, driver `≥ 580.95`)** (`docs/BREV_QUICKSTART.md`):

1. **Per-Cycle Recording & Sync (`forgis/orchestrator.py:DataEngineRecorder`, `pipeline.sh` step 1):**
   - Calls `record_start(task=<json>)` per cycle, logs exact skill timestamps (`<episode_id>.skills.jsonl`) in cell clock seconds, and uploads skill logs to GCS asynchronously.
   - Step 1 runs `gcloud storage rsync` for episodes (`GCS_SRC`) and skill logs (`SKILLS_SRC`), excluding pre-hackathon organiser tests via `GCS_EXCLUDE`.
2. **MCAP → GR00T LeRobot v2 + QA (`scripts/mcap_to_lerobot.py`, `scripts/qa_episodes.py`, step 2):**
   - Synchronizes `cam1`, `cam2`, joints, and gripper onto a shared 15 fps timeline by `header.stamp`, drops settling prefix (`--skip-s 1.0`), uses `/robot/servo_applied` and `/gripper/command` when recorded, mends undecodable/torn GigE frames, and writes `640×480` h264 MP4s with `cam1` flipped and cropped via `forgis/camera_view.py`.
   - Handles both **Stage-1-only demos** (kept whole with their Stage-1 prompt) and full-cycle demos split at `.skills.jsonl` stamps (with `inspection_pause` velocity-threshold fallback). Reserves the newest usable episodes (`HOLDOUT=2`) for open-loop evaluation.
3. **NVIDIA Flora Rewarder & Optional Captioner (`scripts/flora_steps.py`, step 3):**
   - Runs `NVlabs/Flora` (`nvidia/Flora-Rewarder`) on cached whole-episode videos (`≤ 120 s`), writes `<work>/flora/rewards.jsonl`, drops failures below `FLORA_MIN` (default `3`), and measures agreement with cell `episode.json` outcomes.
   - Using our **Stage-1 hover rubric**, real rescoring cleanly separated good Stage-1 demos (**`2.3–3.5`**) from failure episode `172846` (**`1.0`**).
   - Optional Flora Captioner annotations are written strictly to `meta/flora_captions.jsonl` and never overwrite canonical GR00T prompts (`NO_CAPTIONS=1` skips captioner overhead during overnight runs).
4. **NVIDIA Cosmos Transfer 2.5 Augmentation (`scripts/transfer_hook.py`, `scripts/transfer_bench.sh`, step 4):**
   - Runs `nvidia/Cosmos-Transfer2.5-2B` (`--model=edge/distilled`, `num_steps=4`, 93-frame chunks, `COSMOS_EXPERIMENTAL_CHECKPOINTS=1`, `65.4 GB` VRAM) over 6 lighting/workbench prompts (`config/transfer/prompts.json`), prioritizing rare `beige|grey|gray` episodes (`docs/TRANSFER_RUN.md`).
   - Clips are cached by episode/window/crop so GPU A can rebuild `<work>/transfer` with `TRANSFER_MAX_CHUNKS=0` (CPU-only, zero Cosmos install) against Run 2's fresh dataset.
   - **Guardrails remain ON (`TRANSFER_GUARDRAILS=1`)** per the NVIDIA Open Model License (2025-10-24, §2.1): prompt blocklist + Qwen3Guard + SigLIP video filter + RetinaFace blur.
5. **NVIDIA Isaac Sim Digital Twin (`sim/`, optional Workstream F, step 5):**
   - Generates randomized Stage-1 approach episodes using `UR12e_2` factory kinematics, pink fingertips (`sim/cell.yaml`), calibrated `cam2.json` fisheye projection (**`0.53 px` RMS** over 467 real ChArUco corners), and CAD terminal blocks (`assets/cad/`), outputting schema-identical LeRobot v2 datasets (`sim/isaac/gen_episodes.py`, `sim/isaac/write_dataset.py`; CPU preview `sim/gen_local.py`). Co-trained via `SIM_DATASET` if its gates pass.
6. **NVIDIA GR00T N1.7 3B Post-Training, Open-Loop Eval & Serving (steps 6–8):**
   - Fine-tunes `nvidia/GR00T-N1.7-3B` with `config/groot/ur12e_config.py` (`front` + `wrist` cameras, 6-DoF relative arm + absolute gripper, 16-step chunks @ 15 fps, `--color-jitter-params`), computes per-dataset stats (`gr00t/data/stats.py`), runs `gr00t/eval/open_loop_eval.py` on `<work>/heldout` (`eval.log`), and serves over token-authenticated ZeroMQ+JPEG (`scripts/groot_server.py`, `jpeg_quality=90`, ~20× bandwidth reduction; checked via `scripts/bench_policy_stack.py`).
7. **NVIDIA Cosmos Reason 2 (`nvidia/Cosmos-Reason2-8B`):**
   - Served via OpenAI-compatible vLLM endpoint; evaluated in 2-image reference-comparison mode by `scripts/eval_cosmos_gate.py` against `PLAN.md §5.3` before granting any reject vote.

---

## 5. Verified Results & Live Metrics

All figures below are strictly measured on `UR12e_2` or Brev GPUs; pending overnight/live benchmarks are explicitly marked `[TBD]` and populated directly from logs via `scripts/collect_metrics.py`.

### 5.1 Verified Engineering Results to Date

| Component | Experiment / Verification | Verified Measurement | Evidence |
|---|---|---|---|
| **Run 1 Pipeline Check (GR00T N1.7 3B)** | End-to-end convert → train → held-out open-loop eval on 4 Stage-1 demos (`checkpoint-2000`) | Held-out episode `173537`: **MAE = `0.014`** | `scripts/pipeline.sh`, `config/groot/ur12e_config.py` |
| **GR00T Serving Latency** | `scripts/groot_server.py` + `forgis/groot_client.py` ZMQ+JPEG transport | Median round-trip time **`~90 ms`** | `scripts/groot_server.py`, `forgis/groot_client.py` |
| **Flora Rewarder (Stage-1 Hover Rubric)** | Rescore of real `UR12e_2` Stage-1 demos vs known failure episode | Good Stage-1 demos: **`2.3–3.5`** vs failure `172846`: **`1.0`** | `scripts/flora_steps.py` |
| **FK & Hand-Eye Calibration** | `forgis/fk.py` vs controller `tcp_pose` (25 samples); `cam2` fisheye & `sim/` reprojection; `board_plane.py` surfaces | FK max **`0.005 mm` / `0.0003°`**; `cam2` **`0.246 px` RMS** (LOO `0.27 mm` RMS); twin reprojection **`0.53 px` RMS** (467 corners); table **`-0.0198 m`** (`0.069°`), bin floor **`-0.0165 m`** (`0.225°`) | `config/floor.json`, `config/calibration/cam2.json`, `sim/README.md` |

### 5.2 Overnight & Live Demo Metrics (`[TBD]` — Populate in 1 Command)

| Component | Target Metric | Result | Source / Flag |
|---|---|---|---|
| **Overnight Run 2 (GR00T N1.7)** | Synced episodes, Flora kept/dropped, checkpoint, held-out MAE / MSE | `[TBD — populate via scripts/collect_metrics.py]` | `--work-dir <work>` (`pipeline_status.json`, `rewards.jsonl`, `eval.log`) |
| **Cosmos Transfer 2.5 Benchmark** | `s_per_chunk`, `startup_s`, clips ok, guardrails status, GO/NO-GO | `[TBD — populate via scripts/collect_metrics.py]` | `--transfer-bench <bench.json>` |
| **Local Defect Inspector** | HSV colour accuracy, LOO defect recall, leaks to kit, false rejects | `[TBD — populate via scripts/collect_metrics.py]` | `--eval-inspector <inspector.json>` |
| **Cosmos Reason 2 Gate (§5.3)** | Good FR (beige/black/blue), defect & unseen recall, p50/p95/max latency, `cosmos_has_vote` | `[TBD — populate via scripts/collect_metrics.py]` | `--eval-cosmos-gate <cosmos_gate.json>` |
| **Isaac Sim Twin (Optional WS F)** | Sim episodes generated; Run 2+sim vs Run 2 live comparison | `[TBD — populate via scripts/collect_metrics.py]` | `sim/isaac/`, `pipeline_status.json` |
| **Live Kit Demo (Orchestrator)** | Successful kits / tries, grasp success rate, median cycle time, recoveries | `[TBD — populate via scripts/collect_metrics.py]` | `--orchestrator-log <run_logs>` |

**Refresh all tables + JSON summary in one command:**

```bash
python scripts/collect_metrics.py \
  --work-dir "$DATA_ROOT/work" \
  --transfer-bench "$DATA_ROOT/transfer_bench/latest/bench.json" \
  --eval-inspector reports/inspector.json \
  --eval-cosmos-gate reports/cosmos_gate.json \
  --orchestrator-log data/runs \
  --label "Final Run" \
  --output-md reports/metrics.md \
  --output-json reports/metrics.json
```

### 5.3 Self-Assessment Matrix (`PLAN.md §7.5`)

> Fill the **"In the served checkpoint?"** column strictly from the checkpoint actually served during the judged demo (`yes` / `indirect` / `explored` / `not used`).

| Tool | What we ran | Numbers | In the served checkpoint? | Evidence |
|---|---|---|---|---|
| **Data Engine / Teleop / Converter** | `DataEngineRecorder` + `scripts/mcap_to_lerobot.py --flip cam1` (Stage-1-only + skill-log/pause split, torn-row mend, `cam1` crop parity) | Run 1: 4 Stage-1 demos; Run 2: `[TBD — populate via scripts/collect_metrics.py]` | `yes` | `scripts/mcap_to_lerobot.py`, `scripts/qa_episodes.py`, `forgis/orchestrator.py` |
| **NVIDIA Flora (Rewarder / Captioner)** | `scripts/flora_steps.py` + `nvidia/Flora-Rewarder` with Stage-1 hover rubric (cached `rewards.jsonl`; captions auxiliary-only) | Good demos `2.3–3.5` vs failure `172846` `1.0`; Run 2 agreement: `[TBD — populate via scripts/collect_metrics.py]` | `[TBD — update from served run]` | `scripts/flora_steps.py`, `scripts/pipeline.sh` |
| **NVIDIA Cosmos Transfer 2.5** | `scripts/transfer_bench.sh` / `scripts/transfer_hook.sh` (`edge/distilled`, 93-frame chunks, 6 lighting prompts, guardrails ON) | `[TBD — populate via scripts/collect_metrics.py]` | `[TBD — yes if GO, else explored]` | `scripts/transfer_hook.py`, `docs/TRANSFER_RUN.md` |
| **NVIDIA Isaac Sim Twin (`sim/`)** | Factory-calibrated UR12e_2 + pink fingers + `cam2` fisheye (`0.53 px` RMS) + CAD blocks Stage-1 generator | Local twin validated (`82` tests, 60/60 feasible trajectories); GPU episodes: `[TBD — populate via scripts/collect_metrics.py]` | `[TBD — yes if Run 2+sim wins, else explored]` | `sim/README.md`, `sim/isaac/` |
| **NVIDIA GR00T N1.7 3B (Stage 1)** | Post-trained on Brev RTX PRO 6000 (`config/groot/ur12e_config.py`), colour-conditioned Stage-1 approach | Run 1 `checkpoint-2000`: held-out `173537` MAE `0.014`, ZMQ+JPEG median RTT `~90 ms`; Run 2: `[TBD — populate via scripts/collect_metrics.py]` | `yes` | `scripts/pipeline.sh`, `scripts/groot_server.py`, `forgis/groot_client.py` |
| **NVIDIA GR00T N1.7 3B (Stage 2)** | Held out of live execution (`forgis/fk.py` global `10 mm` floor fence has no grasp phase yet; `FallbackPolicyRunner` handles Stage 2) | `[TBD — gated on >= 6/10 + grasp-phase fence]` | `no (scripted Stage 2)` | `forgis/fk.py`, `forgis/fallback_pick.py` |
| **Deployment & Safety Runtime** | Two-stage `KittingOrchestrator`, `forgis/fk.py` pre-servo fence, lock-free `1.5 s` E-STOP, Operator UI + `/present` view | Live kit metrics: `[TBD — populate via scripts/collect_metrics.py]` | `yes` | `forgis/orchestrator.py`, `forgis/fk.py`, `scripts/operator_ui.py` |
| **NVIDIA Cosmos Reason 2** | `nvidia/Cosmos-Reason2-8B` UI explainer + 2-image reference-comparison gate (`scripts/eval_cosmos_gate.py`, `PLAN.md §5.3`) | `[TBD — populate via scripts/collect_metrics.py]` | `indirect (explainer; vote only if §5.3 PASS)` | `forgis/inspector.py`, `scripts/eval_cosmos_gate.py` |
| **NVIDIA Isaac Lab** | Not used (scoped out in `PLAN.md §2.1` due to 24 h schedule; Stage 2 uses calibrated guarded manipulation) | — | `not used` | `PLAN.md §2.1`, `PLAN.md §7.5` |

---

## 6. Attribution & License Compliance

- **Built on NVIDIA Cosmos** — Cosmos Transfer 2.5 (`nvidia/Cosmos-Transfer2.5-2B`), Cosmos Predict 2.5 VAE (`nvidia/Cosmos-Predict2.5-2B`), Cosmos Guardrail 1 (`nvidia/Cosmos-Guardrail1`), and Cosmos Reason 2 (`nvidia/Cosmos-Reason2-8B` / `2B`) are used under the NVIDIA Open Model License (2025-10-24). Safety guardrails remain enabled (`TRANSFER_GUARDRAILS=1`) per §2.1.
- Powered by **NVIDIA Isaac GR00T N1.7** (`nvidia/GR00T-N1.7-3B`), **NVIDIA Flora** (`nvidia/Flora-Rewarder`), and **NVIDIA Isaac Sim**.
