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
2. **Inspection Gate — Always Outside the VLA** (`forgis/defect.py`, `forgis/inspector.py`, `forgis/anomaly.py`, `forgis/kit_state.py`):
   - Holds stationary at hover (`hold_and_inspect`), saves every hover close-up to `data/inspect/` (PR #26), repairs GigE packet-loss row tears (`detect_torn_rows` / `repair_torn_rows`), and evaluates colour, visible face (`open`/`closed`), outline integrity, and local anomaly score against threshold `τ` (`CompositeInspector`).
   - **Deterministic recall-biased router (`KitStateManager.decide`, `PLAN.md §5.3` + Sat 20:33 CET empirical policy):**
     - `KIT` directly when the **open face** is confirmed clean (`intact`, anomaly `< τ`, outline OK) and colour is confident and needed — saving `~1.5–2 min/kit` versus unconditionally flipping every block.
     - `FLIP` on the raised staging platform (§3.1) when a needed block lies **closed-side up** with no visible defect, so the open face is always verified before kitting (upgrading `origin/main`'s scarce-only flip rule; fail-closed `REJECT` if retries exhaust without a clean open-face view).
     - `SKIP` (no grasp) when colour quota is already full; `SECOND_LOOK` once on uncertain scarce colours; fail-closed `REJECT` on all visible defects, low confidence, or errors.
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
| **Cell TCP vs pink fingertips** | Cell TCP = **`0.240 m`** from flange (stock 2F-140; preserved for `cam2` calibration & recordings). Closed soft pink fingertips = **`0.272 m`** from flange (**`32 mm` below TCP**, verified within **`0.3 mm`** by touch-off; `±3 mm` soft-tip budget, `68 mm` pink length below `10 mm` aluminium blocks; tips rise up to `23 mm` fully open) | `forgis/tool.py` (`FINGERTIP_BELOW_TCP_M = 0.032`), synced with `sim/cell.yaml` |
| **Measured planes & source bin** | Table top **`-0.019 m`** (`table_z_m = -0.0198 m`, tilt `0.069°`, 68 corners); source bin floor **`-0.0165 m`** (`bin_floor_z_m = -0.01645 m`, tilt `0.225°`, 24 corners). Real `source_bin` touch-off (PR #28): inner floor **`x 127..357 mm`, `y 422..757 mm`** (`230.9 × 334.4 mm`), rim **`z = +100.3 mm`**, **`117 mm` deep**, turned **`-1.6°`** | `config/floor.json` via `scripts/board_plane.py` & `scripts/touch_off.py` (`rim`) |
| **Transit height & poses** | **`scripts/touch_off.py show` = `READY`**. Tips `≥ 0.25 m` above table and `≥ 0.12 m` above source rim (`TCP ≥ 0.262 m` via `transit_tcp_z_from_floor_json`); all poses verified: `home`, `source_above` (`z = 0.398 m`), `kit_above` (`z = 0.2972 m`), `reject_above` (`z = 0.2972 m`), and `staging_above` at TCP **`(0.5389, 0.3398, 0.3135) m`** over orange-taped staging pad centre **`(0.561, 0.343) m`** (PR #30; re-saved at **`~0.40 m`** when the raised flip platform is installed, §3.1) | `forgis/tool.py`, `forgis/cell.py`, `config/poses.json` |
| **Bins & blocks** | Source = grey (`400×300×120 mm` outer; `230.9×334.4 mm` measured inner floor), Kit = green Small Box 8 (`162×108×63 mm`), Reject = blue Small Box 7 (`108×108×63 mm`). Blocks: RS PRO 878-7496 (`5.1×60.0×46.5 mm`), Wieland WTN 4 (`6.1×40.7×40.9 mm`). Standard set: 7 good blue, 5 good black, **1 good beige**, 7 defective | `PLAN.md §4`, `assets/cad/README.md`, `forgis/kit_state.py` |
| **Gripper width map** | Real 6-point ruler calibration committed (PR #28): `14.8–90 mm` command (`15.9–90.6 mm` reading) → **`0–67 mm` actual pink-tip gap**, fingertip rise `Δ(w)` **`0.3–11.9 mm`**; grasp-check bands: empty `< 17 mm`, on-edge pinch `18–23 mm`, flat RS PRO `~56 mm`, flat WTN 4 `~51 mm` | `config/gripper.json`, `forgis/fallback_pick.py`, `forgis/kit_state.py`, `scripts/touch_off.py` (`gripper`) |
| **Wrist camera (`cam2`)** | OpenCV fisheye (`cv2.fisheye.*`, 25 samples, **`0.246 px` RMS** @ `2048×1536`, LOO `0.27 mm` RMS / `1.1 mm` max at `20–39 cm`); valid radius `~900 px` @ `2048×1536` (`~450 px` @ `1024×768`, `~280 px` @ `640×480`) | `config/calibration/cam2.json`, `scripts/calib_solve.py` |
| **GigE exposure & tear repair** | Fixed GigE exposure (**`TargetBrightness=72`**), settled capture (`moving == False` + `≥ 0.4 s`), and automatic torn-row detection/interpolation in both runtime perception and training conversion | `forgis/inspector.py`, `scripts/mcap_to_lerobot.py` |
| **Jetson gateway camera latency** | Single-lock camera serialization in `gateway_node.py`: **`~0.3 s`** per `image()` call alone vs **`3–6.6 s`** under concurrent pollers; sequential fetches outperform parallel contention (shared 1 Hz UI frame cache avoids stacking requests) | `forgis/orchestrator.py`, `forgis/fallback_pick.py` |
| **`cam1` train/serve crop parity** | `cam1` is mounted upside down; both `scripts/mcap_to_lerobot.py --flip cam1` (`ffmpeg_filter`) and `LiveCellPolicyRunner` (`apply_view`) apply the exact crop `[0.205, 0.463, 0.742, 1.0]` at `640×480` while recordings keep full frames | `config/cameras.json`, `forgis/camera_view.py` |

---

## 3. Defense-in-Depth Safety Architecture

Because the cell's built-in workspace box only halts servo motion *after* the TCP exits the box, every learned and scripted motion is guarded pre-execution across five layers:

1. **Pre-Servo FK & Speed Fence (`forgis/fk.py`, `forgis/orchestrator.py`):**
   - `LiveCellPolicyRunner` **fails closed** if `forgis/fk.py` is missing or `config/floor.json` lacks a valid table plane.
   - Every GR00T batch is checked before `cell.servo()` for: shape `(1..45, 6)` + finiteness, UR12e_2 joint limits with `1.0°` inward margin, inter-step and live-to-step-0 joint speed `≤ 0.5 rad/s` + first jump `≤ 0.1 rad` (`check_servo_speed_fence`), TCP workspace box (`x ∈ [-0.80, 0.45]`, `y ∈ [0.25, 1.05]`, `z ≤ 0.80 m`), and **multi-part floor clearance** against both table and bin-floor planes: closed pink fingertips (`≥ 10 mm`), open fingertip ring (`0.085 m` radius, `≥ 5 mm`), aluminium finger blocks (`0.114 × 0.020 m` plate, `≥ 5 mm`), gripper body (`≥ 20 mm`), elbow/wrists (`≥ 20 mm`), and `cam2` housing (`≥ 15 mm`).
   - Any violation drops the batch and calls `emergency_stop()`. `servo_stop()` is always executed in `finally`.
2. **Scripted Calibration, Workspace & Fingertip-Floor Guards (`forgis/fallback_pick.py`):**
   - `_require_live_calibration()` refuses live scripted execution unless `config/floor.json` has measured `table_z_m`, `plane_abc`, `bin_floor_z_m`, `source_bin` bounds + `wall_top_z_m` matching `FINGERTIP_FROM_TOOL0_M = 0.272`, and `config/gripper.json` is loaded (all passing `scripts/touch_off.py show` = **`READY`** on `origin/main`).
   - `_safe_move_l()` checks the derived `WorkspaceBox` and enforces closed-fingertip height (`TCP z + 0.032 · R[2,2] ≥ floor_under_m(x, y)`) before every `move_l`, with `min_floor_clearance_m = 0.005 m` (`5 mm` = `±3 mm` tip uncertainty + `2 mm` margin, PR #28).
3. **Quaternion / Taper / Tilt Bin-Wall Clearance (`check_bin_wall_clearance`, `forgis/tool.py:reach_below_m`, `hover_xyz`):**
   - Computes exact height-dependent reach for every part below `wall_top_z_m + 5 mm` (linearly tapered pink fingers `5–22 mm`, aluminium blocks `44 mm` above `65 mm`, 2F-140 outer fingers `64 mm` above `80 mm`), rotates along/across closing axes using the tool quaternion `quat`, adds lateral tilt offset, and refuses tilt `> 10.0°` (`MAX_WALL_TILT_DEG`, tightened in PR #28) under the rim.
   - Near bin walls, `hover_xyz` automatically lifts so fingertips clear the rim by `≥ 20 mm` (`RIM_TIPS_CLEARANCE_M`).
4. **Guarded Descent with Wrench Baseline (`FallbackPolicyRunner._guarded_descend`):**
   - Approaches to `grasp_z + 15 mm`, reads a pre-descent `tcp_wrench` `fz` baseline, and descends incrementally at `≤ 10 mm/s`; if `|Δfz| > 8 N`, backs off `1 mm` before closing.
5. **Lock-Free Latched E-STOP (`1.5 s` timeout) & `_StopGuardedCell`:**
   - `scripts/operator_ui.py` allocates separate `Cell` connections: `move_cell (60 s)`, `ctrl_cell (15 s)`, `cam_cells (15 s)`, and a dedicated lock-free `estop_cell (timeout_s=1.5)`.
   - `emergency_stop()` sets `_estop_latched` without acquiring `_cell_lock` and immediately sends `servo_stop()`, `stop()`, and `gripper_stop()`, latching until an explicit operator Reset.
   - `_StopGuardedCell` wraps every RPC inside `go_home` / `_move_pose` (alongside `should_stop`) so a stop landing between `capabilities()`, `state()`, lift `move_l()`, and `move_j()` is never dropped.
   - Protective stops pause for explicit operator `Confirm Recovery` (`≥ 5.6 s` wait → `recover()` → vertical lift → `go_home`); gripper faults lift and transit over `reject_above` (or `source_above` in data-engine mode) *before* re-activation opens the fingers.

### 3.1 Raised-Platform Flip & Staging Geometry (21:38 CET)

Exact UR12e_2 FK/IK analysis on `staging_above` revealed why a **flat pad on the table cannot release low past `~85°` tool tilt**: beyond `~85°`, **`wrist_2`** (`r = 60 mm`, `~35 cm` behind the pink fingertips) swings lower than both the 2F-140 gripper body and flange, forcing a **`~24 cm` minimum pink-tip drop height** at `115°` tilt (`fk.py` 20 mm arm-link margin) — far too high for a controlled flip onto a compact staging pad.

To achieve a gentle low-height tilt-release while maintaining full wrist/body/camera clearance, staging flips use a **raised platform** (`pad_overhang_clear=True`) at `(0.561, 0.343) m`:

- **Platform dimensions:** height **`H = 22–24 cm`** above the table; far edge **`≤ 7–8 cm`** past the release point so the overhanging 2F-140 body, `cam2`, and `wrist_2`/`wrist_3` dip safely into clear air beyond the pedestal edge above the table; **`≥ 10 cm`** platform extent toward the robot base to catch the tumbled block.
- **Tilt-release clearance:** at **`115°` tilt**, pink fingertips release at **`+5.1 cm` above the platform top** while every upper link maintains **`+9.9..+18.6 mm` side-wall clearance** (`H = 24 cm` / `H = 22 cm`) and clears the table and blue reject box (`(0.543, 0.578) m`).
- **Poses, transit keep-out & post-flip re-inspection:** `staging_above` is re-saved at **`~0.40 m`** TCP height (refusing the flat-table `0.3135 m` pose fail-closed when a raised platform is configured); all transits enforce a **3D keep-out box** around the platform; and post-flip inspection hovers at **`pad_top_z + ~26 cm` camera distance** (matching Stage-1's `τ` scale) followed by a **platform-top re-survey** to re-locate and re-grasp the tumbled block.

---

## 4. Data Flywheel & NVIDIA Physical-AI Stack

One script (`scripts/pipeline.sh`) automates data ingestion through checkpoint deployment on Brev **NVIDIA RTX PRO 6000 (96 GB, `sm_120`, driver `≥ 580.95`)** (`docs/BREV_QUICKSTART.md`):

1. **Per-Cycle Recording & Sync (`forgis/orchestrator.py:DataEngineRecorder`, `pipeline.sh` step 1):**
   - Calls `record_start(task=<json>)` per cycle, logs exact skill timestamps (`<episode_id>.skills.jsonl`) in cell clock seconds, and uploads skill logs to GCS asynchronously.
   - Step 1 runs `gcloud storage rsync` for episodes (`GCS_SRC`) and skill logs (`SKILLS_SRC`), excluding pre-hackathon organiser tests via `GCS_EXCLUDE`.
2. **MCAP → GR00T LeRobot v2 + QA (`scripts/mcap_to_lerobot.py`, `scripts/qa_episodes.py`, step 2):**
   - Synchronizes `cam1`, `cam2`, joints, and gripper onto a shared 15 fps timeline by `header.stamp`, drops settling prefix (`--skip-s 1.0`), uses `/robot/servo_applied` and `/gripper/command` when recorded, mends undecodable/torn GigE frames, and writes `640×480` h264 MP4s with `cam1` flipped and cropped via `forgis/camera_view.py`.
   - Handles both **Stage-1-only demos** (kept whole with their Stage-1 prompt) and full-cycle demos split at `.skills.jsonl` stamps (with `inspection_pause` velocity-threshold fallback). Reserves the newest usable episodes (`HOLDOUT=2`) for open-loop evaluation.
   - **Demo QA and label fixes:** each upload is checked on `gpu-a` (duration, last-2 s stillness, gripper open, final FK TCP height and tilt, final `cam2` frame). Rejected demos go into `GCS_EXCLUDE`: `170114`/`173333` gripper closed, `171253`/`171520` ended high, `173438` idle at home, `185356` block off-centre, `154304` inconsistent gripper. Mislabelled tasks are fixed without re-recording via `config/episode_tasks.json` (`--tasks`, PR #29); `185356`–`190229` were recorded with the colour left on black. Run 2's 13 training demos: blue 5, beige 4, black 4.
3. **NVIDIA Flora Rewarder & Optional Captioner (`scripts/flora_steps.py`, step 3):**
   - Runs `NVlabs/Flora` (`nvidia/Flora-Rewarder`) on cached whole-episode videos (`≤ 120 s`), writes `<work>/flora/rewards.jsonl`, drops failures below `FLORA_MIN` (default `3`), and measures agreement with cell `episode.json` outcomes.
   - Using our **Stage-1 hover rubric (`REWARDER_RUBRICS`, PR #24)**, Flora grades hover success directly (keeping GR00T's canonical `tasks.jsonl` prompt unchanged): **8 new Stage-1 demos scored `2.7–3.9`**, **older 6 demos scored `2.3–3.5`**, and **failure episode `172846` was rejected at `1.0`**.
   - Optional Flora Captioner annotations are written strictly to `meta/flora_captions.jsonl` and never overwrite canonical GR00T prompts (`NO_CAPTIONS=1` skips captioner overhead during overnight runs).
4. **NVIDIA Cosmos Transfer 2.5 Augmentation (`scripts/transfer_hook.py`, `scripts/transfer_bench.sh`, step 4):**
   - Runs `nvidia/Cosmos-Transfer2.5-2B` (`--model=edge/distilled`, `num_steps=4`, 93-frame chunks, `COSMOS_EXPERIMENTAL_CHECKPOINTS=1`, `65.4 GB` VRAM) over 6 lighting/workbench prompts (`config/transfer/prompts.json`), prioritizing rare `beige|grey|gray` episodes (`docs/TRANSFER_RUN.md`).
   - Clips are cached by episode/window/crop so GPU A can rebuild `<work>/transfer` with `TRANSFER_MAX_CHUNKS=0` (CPU-only, zero Cosmos install) against overnight datasets.
   - **Guardrails remain ON (`TRANSFER_GUARDRAILS=1`)** per the NVIDIA Open Model License (2025-10-24, §2.1): prompt blocklist + Qwen3Guard + SigLIP video filter + RetinaFace blur.
5. **NVIDIA Isaac Sim Digital Twin (`sim/`, Workstream F on `gpu-f`, step 5):**
   - Revived on `gpu-f` running **Isaac Sim 6.2** with `UR12e_2` factory kinematics, pink fingertips (`sim/cell.yaml`), calibrated `cam2.json` fisheye projection (**`0.7 px` median** error in Isaac Sim 6.2; `0.53 px` RMS over 467 real ChArUco corners in local validation), and CAD terminal blocks (`assets/cad/`).
   - Generating **600 velocity-matched Stage-1 episodes** at **`28 mm/s` median** (matching real **`29 mm/s`** gamepad demos) in schema-identical LeRobot v2 format (`sim/isaac/gen_episodes.py`, `sim/isaac/write_dataset.py`; CPU preview `sim/gen_local.py`) for a **`run 2 + sim` A/B test** with **zero real arm time spent**.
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
| **Real Training Run 2 (`gpu-a`, GR00T N1.7 3B)** | `checkpoint-3000` trained on **13 Flora-filtered real Stage-1 demos**, open-loop held-out eval + live on-box ZMQ+JPEG serving (`640×480`, JPEG 90) | Held-out `190229`: **MAE = `0.0139 rad` / MSE = `0.00093`**; serving at **`96 ms` median RTT** (**`6.6 GB` VRAM**) | `scripts/pipeline.sh`, `scripts/groot_server.py`, `config/groot/ur12e_config.py` |
| **Run 1 Pipeline Check (GR00T N1.7 3B)** | Initial end-to-end convert → train → eval smoke run on 4 Stage-1 demos (`checkpoint-2000`) | Held-out `173537`: **MAE = `0.014`**; ZMQ+JPEG median RTT **`~90 ms`** | `scripts/pipeline.sh`, `forgis/groot_client.py` |
| **Flora Rewarder (Stage-1 Hover Rubric, PR #24)** | Grading real `UR12e_2` Stage-1 demos against `REWARDER_RUBRICS` hover rubric | 8 new demos: **`2.7–3.9`**; older 6 demos: **`2.3–3.5`**; rejected failure `172846`: **`1.0`** | `scripts/flora_steps.py` |
| **Touch-Off & Cell Calibration (PR #28 + PR #30)** | `scripts/touch_off.py show` live readiness gate, ChArUco planes, bin rim, 6-point ruler gripper map, all named poses | **`touch_off.py show` = `READY`**; FK max **`0.005 mm` / `0.0003°`**; `cam2` **`0.246 px` RMS** (LOO `0.27 mm` RMS); table **`-0.0198 m`** (`0.069°`), bin floor **`-0.0165 m`** (`0.225°`); `source_bin` **`230.9×334.4 mm`**, rim **`+100.3 mm`**, depth **`117 mm`**, turn **`-1.6°`**; gripper **`0–67 mm`** gap, rise **`0.3–11.9 mm`**; closed tip `272 mm` within **`0.3 mm`** | `config/floor.json`, `config/gripper.json`, `config/poses.json`, `config/calibration/cam2.json` |
| **Empirical 3-Colour Defect Eval (`data/blocks_test`, Sat 20:55 CET)** | Full 3-colour real `cam2` hover evaluation (`forgis/defect.py`, **36 shots** across 3 blue, 3 black, 1 beige, both faces) | **36/36 colour found**; **27/27 good shots pass (0 false rejects)**; **3/6 known defects caught** (`3/7` incl. accepted closed-side scratch): caught all-metal-missing (`blue 1`) & broken outline (`blue 2`, `black 2`); missed `black 1` missing screw down shaft, `black 3` hairline ridge crack, `beige 1` missing middle metal column (uncalibrated `τ`, 1 good beige); specular glints vary **`~3×`** across good blocks (see §5.2) | `forgis/defect.py`, Sat 20:55 CET `data/blocks_test` eval |
| **Isaac Sim Twin (`gpu-f`, Workstream F)** | Isaac Sim 6.2 fisheye alignment & velocity-matched Stage-1 synthetic generation (zero real arm time) | Fisheye matches `cam2.json` to **`0.7 px` median** (`0.53 px` RMS in local twin); generating **600 Stage-1 episodes** at **`28 mm/s` median** (vs **`29 mm/s`** real gamepad demos) for `run 2 + sim` A/B test | `sim/README.md`, `sim/isaac/` |

Run 1 and Run 2 MAE each come from one held-out clip (`173537`, `190229`), so they check the pipeline but can't rank checkpoints. `run 2` vs `run 2 + sim` will be scored per colour on new real demos that neither run trained on.

### 5.2 Known Optical Limitations & Inspector Design Tradeoff (Empirical, Sat 20:33–20:55 CET)

Real-cell evaluation of `forgis/defect.py` on both the initial blue leave-one-block-out test (20:33 CET: 14/14 good pass, missing metal `1.40× τ`, outline `1.41× τ`, closed-side scratch `0.37–0.48× τ`) and the full 3-colour `data/blocks_test` benchmark (20:55 CET, 36 real `cam2` hover shots) exposed the exact physical-optics and sample-size boundaries at the **`~26 cm` `cam2` hover** (`cam2` sits `16 cm` above the TCP):

- **What separates cleanly with 0 false rejects:** **36/36 colour classification**, **27/27 good shots passing** across blue, black, and beige (both faces), and gross structural/metal defects (**all-metal-missing `blue 1`**, **broken outlines `blue 2` & `black 2`**).
- **Documented misses & physical root causes (`3/6` caught; `3/7` incl. closed-side scratch):**
  1. **Specular glint variance (`~3×` across good blocks):** glossy plastic highlights force a conservative `τ` to maintain 0 false rejects across intact blocks.
  2. **Optical resolution / shaft-depth limit at `26 cm`:** a single missing clamp screw recessed down a narrow dark shaft (`black 1`), a hairline crack on the middle ridge (`black 3`), and the single closed-side-only scratch (`blue`, `0.37–0.48× τ`) sit below the anomaly threshold at hover distance.
  3. **Single-sample beige scarcity (`beige 1`):** with only **1 good beige block** in the standard 20-block set, per-colour `τ` for beige cannot be calibrated out-of-sample, causing beige missing middle metal column (`beige 1`) to be missed until additional good beige references are available.

**Engineering decision:** Rather than unconditionally flipping every block (which adds `~1.5–2 min/kit` of manipulation latency and drop risk without resolving hairline scratches at `26 cm`), we:
1. Inspect and **`KIT` clean open-side-up blocks directly** (saving `~1.5–2 min/kit`);
2. **`FLIP` closed-side-up blocks without visible defects** on the raised staging platform (§3.1) so the open face (screws, clamps, busbar) is always verified prior to kitting;
3. Explicitly document these optical-resolution, specular-glint, and single-beige calibration limits in our self-assessment (`PLAN.md §7.5`).

### 5.3 Pending Overnight & Live Demo Metrics (`[TBD]` — Populate in 1 Command)

| Component | Target Metric | Result | Source / Flag |
|---|---|---|---|
| **Overnight Scaled Run / `run 2 + sim` A/B** | Total episodes, Flora kept/dropped, checkpoint, held-out MAE / MSE, live Stage-1 A/B (`run 2` vs `run 2 + sim`) | `[TBD — populate via scripts/collect_metrics.py]` | `--work-dir <work>` (`pipeline_status.json`, `rewards.jsonl`, `eval.log`) |
| **Cosmos Transfer 2.5 Benchmark** | `s_per_chunk`, `startup_s`, clips ok, guardrails status, GO/NO-GO | `[TBD — populate via scripts/collect_metrics.py]` | `--transfer-bench <bench.json>` |
| **Multi-Colour Defect Inspector (Post-Refit / Unseen Piece)** | 20:55 `data/blocks_test` (36 shots): **36/36 colour, 27/27 good pass (0 FR), 3/6 defects caught** (§5.1); refit / unseen sacrificial test piece | `[TBD — populate via scripts/collect_metrics.py]` | `--eval-inspector <inspector.json>` |
| **Cosmos Reason 2 Gate (§5.3)** | Good FR (beige/black/blue), defect & unseen recall, p50/p95/max latency, `cosmos_has_vote` | `[TBD — populate via scripts/collect_metrics.py]` | `--eval-cosmos-gate <cosmos_gate.json>` |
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

### 5.4 Self-Assessment Matrix (`PLAN.md §7.5`)

> Fill the **"In the served checkpoint?"** column strictly from the checkpoint actually served during the judged demo (`yes` / `indirect` / `explored` / `not used`).

| Tool | What we ran | Numbers | In the served checkpoint? | Evidence |
|---|---|---|---|---|
| **Data Engine / Teleop / Converter** | `DataEngineRecorder` + `scripts/mcap_to_lerobot.py --flip cam1` (Stage-1-only + skill-log/pause split, torn-row mend, `cam1` crop parity) | Run 1: 4 Stage-1 demos; Run 2: 13 Flora-filtered real demos (`29 mm/s` median); Overnight: `[TBD — populate via scripts/collect_metrics.py]` | `yes` | `scripts/mcap_to_lerobot.py`, `scripts/qa_episodes.py`, `forgis/orchestrator.py` |
| **NVIDIA Flora (Rewarder / Captioner)** | `scripts/flora_steps.py` + `nvidia/Flora-Rewarder` with PR #24 Stage-1 hover rubric (cached `rewards.jsonl`; captions auxiliary-only) | 8 new demos `2.7–3.9`, older 6 `2.3–3.5`, rejected failure `172846` at `1.0`; Overnight agreement: `[TBD — populate via scripts/collect_metrics.py]` | `yes (filtered Run 2 training set)` | `scripts/flora_steps.py`, `scripts/pipeline.sh` |
| **NVIDIA Cosmos Transfer 2.5** | `scripts/transfer_bench.sh` / `scripts/transfer_hook.sh` (`edge/distilled`, 93-frame chunks, 6 lighting prompts, guardrails ON) | `[TBD — populate via scripts/collect_metrics.py]` | `[TBD — yes if GO, else explored]` | `scripts/transfer_hook.py`, `docs/TRANSFER_RUN.md` |
| **NVIDIA Isaac Sim Twin (`sim/`)** | Isaac Sim 6.2 on `gpu-f`: UR12e_2 + pink fingers + `cam2` fisheye (`0.7 px` median) + CAD blocks Stage-1 generator | Generating **600 velocity-matched episodes** (`28 mm/s` median vs `29 mm/s` real, 0 real arm time); `run 2 + sim` A/B result: `[TBD — populate via scripts/collect_metrics.py]` | `[TBD — yes if run 2 + sim wins A/B, else explored]` | `sim/README.md`, `sim/isaac/` |
| **NVIDIA GR00T N1.7 3B (Stage 1)** | Post-trained on Brev RTX PRO 6000 (`config/groot/ur12e_config.py`), colour-conditioned Stage-1 approach | Run 1 `checkpoint-2000` (`173537` MAE `0.014`); **Run 2 `checkpoint-3000`** (13 demos, `190229` **MAE `0.0139 rad` / MSE `0.00093`**, **`96 ms` median RTT**, `6.6 GB` VRAM); Overnight: `[TBD]` | `yes` | `scripts/pipeline.sh`, `scripts/groot_server.py`, `forgis/groot_client.py` |
| **NVIDIA GR00T N1.7 3B (Stage 2)** | Held out of live execution (`forgis/fk.py` global `10 mm` floor fence has no grasp phase yet; `FallbackPolicyRunner` handles Stage 2) | `[TBD — gated on >= 6/10 + grasp-phase fence]` | `no (scripted Stage 2)` | `forgis/fk.py`, `forgis/fallback_pick.py` |
| **Deployment & Safety Runtime** | Two-stage `KittingOrchestrator`, `forgis/fk.py` pre-servo fence, lock-free `1.5 s` E-STOP, `touch_off.py show = READY`, raised-platform flip (§3.1), Operator UI + `/present` | 20:55 `data/blocks_test` (36 shots): **36/36 colour, 27/27 good pass (0 FR), 3/6 defects caught** (`3/7` w/ closed-side scratch, §5.2); Live kits: `[TBD — populate via scripts/collect_metrics.py]` | `yes` | `forgis/orchestrator.py`, `forgis/fk.py`, `forgis/defect.py`, `scripts/operator_ui.py`, `config/floor.json`, `config/gripper.json` |
| **NVIDIA Cosmos Reason 2** | `nvidia/Cosmos-Reason2-8B` UI explainer + 2-image reference-comparison gate (`scripts/eval_cosmos_gate.py`, `PLAN.md §5.3`) | `[TBD — populate via scripts/collect_metrics.py]` | `indirect (explainer; vote only if §5.3 PASS)` | `forgis/inspector.py`, `scripts/eval_cosmos_gate.py` |
| **NVIDIA Isaac Lab** | Not used (scoped out in `PLAN.md §2.1` due to 24 h schedule; Stage 2 uses calibrated guarded manipulation) | — | `not used` | `PLAN.md §2.1`, `PLAN.md §7.5` |

---

## 6. Attribution & License Compliance

- **Built on NVIDIA Cosmos** — Cosmos Transfer 2.5 (`nvidia/Cosmos-Transfer2.5-2B`), Cosmos Predict 2.5 VAE (`nvidia/Cosmos-Predict2.5-2B`), Cosmos Guardrail 1 (`nvidia/Cosmos-Guardrail1`), and Cosmos Reason 2 (`nvidia/Cosmos-Reason2-8B` / `2B`) are used under the NVIDIA Open Model License (2025-10-24). Safety guardrails remain enabled (`TRANSFER_GUARDRAILS=1`) per §2.1.
- Powered by **NVIDIA Isaac GR00T N1.7** (`nvidia/GR00T-N1.7-3B`), **NVIDIA Flora** (`nvidia/Flora-Rewarder`), and **NVIDIA Isaac Sim**.
