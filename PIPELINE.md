# Physical-AI Pipeline & Safety Architecture — Switchgear Kitting (`UR12e_2`)

**Forgis × NVIDIA Physical AI Hackathon — Challenge 3 (Switchgear Kitting)**  
*Built on NVIDIA Cosmos · NVIDIA GR00T N1.7 · NVIDIA Flora · NVIDIA Isaac Sim*  
*Companion docs on `main`: [docs/DEMO_RUNBOOK.md](docs/DEMO_RUNBOOK.md) (live operator procedures) · [docs/PITCH_OUTLINE.md](docs/PITCH_OUTLINE.md) (judge presentation outline).*

---

## 1. System Overview & Branch Availability

Switchgear kitting on `UR12e_2` requires picking intact blue, black, and beige DIN-rail terminal blocks into an exact 5-block kit while rejecting defective blocks (including never-seen defects) and handling scarce colours (only **1 good beige block** in the standard 20-block set). End-to-end VLAs at `640×480` cannot reliably resolve 2–3 mm screw, clamp, or rail-foot defects, count exact kit quotas, or guarantee fail-closed rejection.

We therefore decouple **perception, inspection, and manipulation** with deterministic accounting and multi-layer hardware safety fences across two tightly aligned runtime paths (plus the Brev/NVIDIA training flywheel):

### 1.1 Branch Status Matrix (What Is on `main` vs Bench / WIP Branches)

To avoid operator confusion about CLI flags or modules on `origin/main`, every component below is tagged by branch status:

| Component / Capability | Branch / PR Status | Notes |
|---|---|---|
| Two-stage `KittingOrchestrator`, `forgis/fk.py` (+ PR #56 keep-out capsules, off by default), `forgis/defect.py` (+ PR #49 `expected_color`), `config/floor.json` (PR #55 `e29c980...`), `scripts/jetson_frame_server.py`, `scripts/operator_ui.py` + `/present`, `scripts/cell_monitor.py` (PR #59/#60), `scripts/pipeline.sh`, `docs/DEMO_RUNBOOK.md` & `docs/PITCH_OUTLINE.md` (PR #57) | **On `main`** (`be274f0`) | Merged and active on `origin/main` |
| Live Kit Bench (`scripts/pickrim_bench.py`, `scripts/seg_masks.py`, `scripts/measure_stop.py`, `forgis/ik_move.py`): PR #53 fatal stops + `~/.forgis/stop_latch`, PR #58/#61/#63 `cam1` near-wall keep-out (`--cam1-wall 0.07` default ON), opt-in `--detector`, opt-in `--fast` / `--fast-descent`, opt-in `--cam1` hook | **On `claude/pickrim-bench` (PR #48)** | Not yet merged into `main`; run from a `claude/pickrim-bench` checkout |
| `forgis/cam1_inspect.py` (`present_and_inspect`, `confirmed=True`, underside open-face inspection at `0.20 m` in front of `cam1`) | **On `yubo/cam1-inspect` (in progress)** | Not yet on `main` or PR #48; needs `~20 min` arm collection for fitted model (`no_model`/`no_view`/`Refused` → rim flip; `MotionError`/`Stopped` → `end_run`) |
| `forgis/resilient_cell.py` (`ResilientCell` wrapper, `DEFAULT_USE_MONITOR_STOP_LATCH=True`) | **On `antigravity/resilient-cell` (PR #50 @ `5121618`)** | Not yet on `main`; `pickrim_bench.py` on `claude/pickrim-bench` has its own built-in `ResilientCell` (`budget_s=180 s`) reading `STOP_LATCH` by default |

### 1.2 Live Kit Bench Cycle (`scripts/pickrim_bench.py` — `claude/pickrim-bench`, PR #48)

Our live physical kitting bench executes a deterministic closed-loop cycle tuned directly on `UR12e_2`:

```text
survey -> plan/nudge -> inspect -> grip -> place / rim-flip / cam1 -> jaws check
```

1. **Survey (`cam2` overhead photo):** Captures the grey source bin from `check_pose` (`source_above`), prioritizing blocks that appear open-side up and isolated so clean boxable blocks clear first.
   - **Default:** FastSAM-s segmentation (`scripts/seg_masks.py`, or `--no-fastsam` colour thresholds).
   - **Opt-in `--detector <path.pt>` (off by default):** Runs our trained **YOLO11-seg** block detector (`scripts/seg_masks.py --model`, 6 classes `{blue,black,beige}_{open,closed}`, trained on copy-paste piles of 846 real block cut-outs) on overhead survey photos (`TCP z > 0.25 m`) to emit outlines + colour + visible side in a single pass. Hand-audited on **8 exam pile photos (`112` blocks)**: **`~100/112` (`89%`) colour+side right**, **`~96%` precision**, `2–3` wrong side, `10` missed (`12–14/14` found per pile vs `3–13` with FastSAM + colour rules); stays **opt-in** pending M1/M2 fixes and fresh-pile re-evaluation. **Close-up inspection frames keep FastSAM-s unchanged.**
2. **Plan / Nudge:** Selects a collision-free long grip (`--grip long` default; short grip slipped `6/6` live on notched sides) respecting wall clearance and the `cam1` near-wall keep-out (§3.2). If no block is directly pickable — or if a touching neighbour obscures a candidate's outline — the bench executes up to `--nudges 3` closed-claw press-and-drag nudges toward the middle (instead of pick-up-and-set-down).
3. **Hover Close-Up Inspection (`forgis/defect.py`):** Approaches to hover and classifies intact vs defective using `data/inspector/model_live.json` (fallback `data/inspector/model.json`, `--inspector-model`, `--kit-margin 1.0`; note `forgis/defect.py` on `main` defaults to `data/inspector/model.json` / `FORGIS_DEFECT_MODEL` without auto-selecting `model_live.json`, and `operator_ui.py` exposes `--anomaly-model` for legacy `BlockAnomalyScorer`). Borderline/disagreeing looks trigger a second/third verification look; clear open-side-up blocks route to `KIT`, defects to `REJECT`, and closed-side-up blocks are deferred while directly boxable candidates remain.
4. **Grip & Routing (`place` / `rim-flip` / `--cam1`):**
   - **Guarded grasp (`--squeeze 20 mm`, `--grip-force 50 N`):** Descends guardedly, clamps, lifts, and verifies held state before leaving the source bin.
   - **Opt-in `--fast` & `--fast-descent TIPS_M` (both off by default; staged live runs OK with `--fast-descent` OFF):**
     - `--fast` accelerates free-space `move_l` to `--fast-speed` (default/cap **`0.15 m/s`**, only when fingertips stay `≥ 3 cm` above bin/box rims at both endpoints, split at the rim threshold) and `move_j` to **`0.25 rad/s`**. All contact moves (guarded descent, nudges, releases, knocks) stay unchanged. **Staged live runs are approved with `--fast-descent` OFF** (Yubo `10:45`).
     - `--fast-descent TIPS_M` *(requires `--fast`)* extends fast grasp descent below the rim down to `TIPS_M` above the floor (`≥ 0.04 m`, then guarded as before). It remains **off by default** pending the measured vertical stopping-distance gate via `scripts/measure_stop.py --dir=-z` (`TIPS_M ≥ stop + 2 cm + 12 mm` stacked-block allowance).
   - **Open-side `KIT` / `REJECT`:** Places directly into the green kit tray or blue reject bin.
   - **Closed-side-up handling — Rim Flip (default) or Opt-in `--cam1` (off by default):**
     - *Default (`--rim-wall east`):* Lifts the block to the **east** source-bin rim ledge and tips it cleanly back into the flat pick zone so a subsequent cycle inspects the exposed open face.
     - *Opt-in `--cam1` (`--cam1-speed 0.10`, cap `0.15 rad/s`):* Calls `forgis/cam1_inspect.py:present_and_inspect` (`yubo/cam1-inspect`, in progress; `confirmed=True`) to hold the block at **`0.20 m`** in front of `cam1` and inspect its downward-facing open side directly, replacing rim flips with immediate `KIT` / `REJECT` boxing. Requires **`~20 min` of arm collection** to fit the `cam1` model; **`no_model`**, **`no_view`**, **`Refused`** (precondition refusal), or an absent module fall back cleanly to a **rim flip**, whereas **`MotionError` / `Stopped` trigger `end_run`** (fatal halt, zero further motion).
5. **Post-Release Jaws Check:** Returns to `check_pose`, opens fully, and compares `cam2` against the empty reference frame to detect blocks hooked on a pink fingertip (`STILL STUCK` → `StuckBlock` fatal halt, §3.2).

### 1.3 Two-Stage Orchestrator & Learned Stage 1 (`main`)

In parallel with the bench, `forgis/orchestrator.py:KittingOrchestrator` (`main`) provides the unified two-stage runtime with independent `learned|scripted` flags per stage, natural-language order parsing (`grey`/`gray`/`cream`/`white`/`ivory` → `beige`), and Operator/Judge web UIs:

1. **Stage 1 — Approach & Inspect (`stage1=learned|scripted`):**
   - Canonical prompt (`forgis/kit_state.py:stage1_prompt`): `"approach and inspect the <colour> terminal block"`.
   - **Learned path (`LiveCellPolicyRunner` + `forgis/groot_client.py`):** Streams `cam1` (upright + cropped) and `cam2` JPEGs (via `scripts/jetson_frame_server.py` at `~118 ms/frame` or `cell.image()` fallback) over ZeroMQ to `scripts/groot_server.py`, pre-validates every 16-step joint chunk through `forgis/fk.py`, and holds at inspection hover. Clean timeouts (`9.5 s`) or settled hovers without the target (`--stage1-hover-misses`, PR #40) fall back safely to scripted Stage 1; safety violations **never** fall back to scripted motion.
2. **Inspection Gate — Always Outside the VLA (`forgis/defect.py`, `forgis/inspector.py`, `forgis/kit_state.py`):**
   - Saves hover close-ups to `data/inspect/` (PR #26), repairs GigE torn rows (`detect_torn_rows` / `repair_torn_rows`), applies optional `expected_color` centre filtering + `strong_blue` black-mask exclusion (PR #49 on `main`), and runs `CompositeInspector` + deterministic `KitStateManager.decide`.
   - **NVIDIA Cosmos Reason 2 (`nvidia/Cosmos-Reason2-8B`):** Human-readable QC explainer (`cosmos_has_vote=False` by default); promoted to a reject vote **only** if `scripts/eval_cosmos_gate.py` passes `PLAN.md §5.3` (`0` false rejects on good blocks, `< 3.0 s`/call).
3. **Stage 2 — Pick, Place, Reject, or Flip (`stage2=scripted` default):**
   - Handled deterministically by `forgis/fallback_pick.py` (calibrated width bands + guarded descent + reopen checks) while `forgis/fk.py` retains a global `≥ 10 mm` closed-fingertip floor margin for learned servo chunks.
4. **Operator Console, Judge Presenter View & Cell Monitor (`main`):**
   - `scripts/operator_ui.py` (`GET /` Operator Console with pinned E-STOP + `GET /present` read-only 1920×1080 Judge View).
   - `scripts/cell_monitor.py` (`http://127.0.0.1:8090`, PR #59/#60 on `main`): independent low-latency telemetry, STOP-latch-first button, FK-checked named-pose controls (`--allow-motion`), frame-server + optional read-only `overlay=detect` view, and run-status monitoring (§3.1).

```mermaid
flowchart LR
    subgraph Bench["Live Kit Bench Cycle (claude/pickrim-bench, PR #48)"]
        SUR["Survey (cam2: FastSAM or opt-in --detector YOLO11-seg)"] --> PLAN["Plan / Press-and-Drag Nudge (--cam1-wall 7 cm ON)"]
        PLAN --> INSPB["Hover Inspect (forgis/defect.py, model_live.json)"]
        INSPB --> GRIP["Guarded Grip (opt-in --fast / --fast-descent OFF)"]
        GRIP --> ROUTE{"Open-Side / Defect / Closed-Side?"}
        ROUTE -->|KIT / REJECT| BOX["Place in Kit Tray or Reject Bin"]
        ROUTE -->|Closed-Side Default| RIM["East Rim-Ledge Flip"]
        ROUTE -->|Opt-In --cam1| CAM1["cam1 Present at 0.20 m (yubo/cam1-inspect WIP; fallback to Rim Flip)"]
        CAM1 --> BOX
        BOX --> JAW["Post-Release Jaws Check (StuckBlock Fatal Halt)"] --> SUR
        RIM --> JAW
    end

    subgraph Flywheel["Physical-AI Data Flywheel (scripts/pipeline.sh on Brev RTX PRO 6000, main)"]
        REC["MCAP Episodes + .skills.jsonl (GCS Sync)"] --> CONV["mcap_to_lerobot.py (15 fps, Tear Mend, cam1 Crop)"]
        CONV --> FLORA["NVIDIA Flora Rewarder (Hover Rubric Filter)"]
        FLORA --> TRANS["NVIDIA Cosmos Transfer 2.5 (edge/distilled, Guardrails ON)"]
        SIM["NVIDIA Isaac Sim 6.2 Twin (sim/, 0.7 px Fisheye)"] --> TRAIN
        FLORA --> TRAIN["NVIDIA GR00T N1.7 3B Post-Training (ur12e_config.py)"]
        TRANS --> TRAIN
        TRAIN --> EVAL["Open-Loop Eval + Live Stage-1 Rollout (gpu-a:5560)"]
        EVAL --> SERVE["scripts/groot_server.py (Token-Auth ZMQ + JPEG)"]
    end

    ORCH["KittingOrchestrator + Operator UI (main: Learned Stage 1 + forgis/fk.py Fence + /present)"]
    SERVE -. "Action chunks (16x6 at 15 Hz)" .-> ORCH
    ORCH -. "Per-cycle MCAP + .skills.jsonl" .-> REC
```

---

## 2. Hardware & Calibration Reality on `UR12e_2`

Every geometric and visual constant is versioned in `config/` and `forgis/` and cross-checked by unit tests (`tests/test_fingertips.py`, `tests/test_fk.py`, `tests/test_camera_view.py`, `tests/test_touch_off.py`):

| Subsystem | Verified Value / Rule | Source of Truth (`main`) |
|---|---|---|
| **Robot kinematics** | `UR12e_2` (SN `20245200109`), factory calibration hash `calib_17906516324204548468`; FK matches controller `tcp_pose` to **`0.005 mm` max / `0.0003°` max** (25 samples) | `config/ur12e_2_kinematics.yaml`, `forgis/fk.py` |
| **Cell TCP vs pink fingertips** | Cell TCP = **`0.240 m`** from flange (stock 2F-140; preserved for `cam2` calibration & recordings). Closed soft pink fingertips = **`0.272 m`** from flange (**`32 mm` below TCP**, verified within **`0.3 mm`** by touch-off; `±3 mm` soft-tip budget, `68 mm` pink length below `10 mm` aluminium blocks; tips rise up to `23 mm` fully open) | `forgis/tool.py` (`FINGERTIP_BELOW_TCP_M = 0.032`), synced with `sim/cell.yaml` |
| **Measured planes & source bin (PR #55)** | Table top **`-0.0198 m`** (tilt `0.069°`, 68 corners); bin floor **`-0.0165 m`** (tilt `0.225°`, 24 corners). Re-measured `source_bin` (`2026-12-13 06:52 CET`, PR #55 after `~1 cm` west shift; `git hash-object config/floor.json` = **`e29c980...`**): inner floor **`x = [0.1164, 0.3470] m`, `y = [0.4230, 0.7547] m`** (`230.6 × 331.7 mm`), rim **`wall_top_z_m = 0.1008 m`**, depth **`117.3 mm`**, turn **`-2.03°`** | `config/floor.json`, `scripts/board_plane.py`, `scripts/touch_off.py` |
| **Transit height & poses** | **`scripts/touch_off.py show` = `READY`**. Tips `≥ 0.25 m` above table and `≥ 0.12 m` above source rim (`TCP ≥ 0.262 m` via `transit_tcp_z_from_floor_json`); verified poses: `home`, `source_above` (`z = 0.398 m`), `kit_above` (`z = 0.2972 m`), `reject_above` (`z = 0.2972 m`), `staging_above` (`(0.5389, 0.3398, 0.3135) m`) | `forgis/tool.py`, `forgis/cell.py`, `config/poses.json` |
| **Bins & blocks** | Source = grey (`400×300×120 mm` outer; `230.6×331.7 mm` measured inner floor), Kit = green Small Box 8 (`162×108×63 mm`), Reject = blue Small Box 7 (`108×108×63 mm`). Blocks: RS PRO 878-7496 (`5.1×60.0×46.5 mm`), Wieland WTN 4 (`6.1×40.7×40.9 mm`). Standard set: 7 good blue, 5 good black, **1 good beige**, 7 defective | `PLAN.md §4`, `assets/cad/README.md`, `forgis/kit_state.py` |
| **Gripper width map** | Real 6-point ruler calibration (PR #28): `14.8–90 mm` command (`15.9–90.6 mm` reading) → **`0–67 mm` actual pink-tip gap**, fingertip rise `Δ(w)` **`0.3–11.9 mm`**; grasp-check bands: empty `< 17 mm`, on-edge pinch `18–23 mm`, flat RS PRO `~56 mm`, flat WTN 4 `~51 mm` | `config/gripper.json`, `forgis/fallback_pick.py`, `scripts/touch_off.py` |
| **Wrist camera (`cam2`)** | OpenCV fisheye (`cv2.fisheye.*`, 25 samples, **`0.246 px` RMS** @ `2048×1536`, LOO `0.27 mm` RMS / `1.1 mm` max at `20–39 cm`); valid radius `~900 px` @ `2048×1536` (`~450 px` @ `1024×768`, `~280 px` @ `640×480`) | `config/calibration/cam2.json`, `scripts/calib_solve.py` |
| **GigE exposure, tear repair & frame transport** | Fixed GigE exposure (**`TargetBrightness=72`**), settled capture (`moving == False` + `≥ 0.4 s`), automatic torn-row interpolation. Fast read-only ROS 2 **Jetson Frame Server** (`scripts/jetson_frame_server.py` + `forgis/frame_client.py` on `:5570`) cuts dual-camera fetch from **`0.3–6.6 s`** gateway `cell.image()` polling down to **`~118 ms/frame`** | `scripts/jetson_frame_server.py`, `forgis/frame_client.py`, `forgis/inspector.py`, `scripts/mcap_to_lerobot.py` |
| **`cam1` train/serve crop parity** | `cam1` is mounted upside down; both `scripts/mcap_to_lerobot.py --flip cam1` (`ffmpeg_filter`) and `LiveCellPolicyRunner` (`apply_view`) apply the exact crop `[0.205, 0.463, 0.742, 1.0]` at `640×480` while recordings keep full frames | `config/cameras.json`, `forgis/camera_view.py` |

---

## 3. Defense-in-Depth Safety Architecture

Because the cell's built-in workspace box only halts servo motion *after* the TCP exits the box, every learned and scripted motion is guarded pre-execution across both `main` and the `claude/pickrim-bench` (PR #48) safety stack:

### 3.1 Core Safety Stack on `main` (`be274f0`)

1. **Pre-Servo FK, Speed Fence & Keep-Out Capsules (`forgis/fk.py`, PR #56 — `main`):**
   - `LiveCellPolicyRunner` **fails closed** if `forgis/fk.py` is missing or `config/floor.json` lacks a valid table plane.
   - Every GR00T batch is checked before `cell.servo()` for: shape `(1..45, 6)` + finiteness, UR12e_2 joint limits with `1.0°` inward margin, inter-step and live-to-step-0 joint speed `≤ 0.5 rad/s` + first jump `≤ 0.1 rad` (`check_servo_speed_fence`), TCP workspace box (`x ∈ [-0.80, 0.45]`, `y ∈ [0.25, 1.05]`, `z ≤ 0.80 m`), and **multi-part floor clearance** against table and bin-floor planes: closed pink fingertips (`≥ 10 mm`), open fingertip ring (`0.085 m` radius, `≥ 5 mm`), aluminium finger blocks (`0.114 × 0.020 m` plate, `≥ 5 mm`), gripper body (`≥ 20 mm`), elbow/wrists (`≥ 20 mm`), and `cam2` housing (`≥ 15 mm`).
   - **PR #56 `cam1` + Stack Keep-Out Capsules (`forgis/fk.py:keep_out_clearance`):** Vectorised capsule/sphere distance checks (`45`-row batch `~30 ms`) guarding `upper_arm` (`r = 0.115 m`), `forearm` (`r = 0.085 m`), `wrist_1/2/3` (`r = 0.085 / 0.085 / 0.070 m`), `cam2`, and open tool against base-registered `KEEP_OUT_BOXES` (`cam1 + bucket` and `stack` with `3 cm` margin). Gated by `FORGIS_FENCE_KEEP_OUT=1` (`KEEP_OUT_ENABLED`; **off by default** for the bench, forwarded in Docker Compose for the UI container).
   - Any violation drops the batch and calls `emergency_stop()`; `servo_stop()` always executes in `finally`.
2. **Scripted Calibration, Workspace, Floor & Wall Guards (`forgis/fallback_pick.py`, `forgis/tool.py` — `main`):**
   - `_require_live_calibration()` refuses live scripted execution unless `config/floor.json` (measured table, bin floor, `source_bin` bounds + `wall_top_z_m` matching `FINGERTIP_FROM_TOOL0_M = 0.272`) and `config/gripper.json` are loaded (`scripts/touch_off.py show` = **`READY`**).
   - `_safe_move_l()` enforces workspace bounds and closed-fingertip floor clearance (`min_floor_clearance_m = 0.005 m` = `±3 mm` tip budget + `2 mm` margin).
   - `check_bin_wall_clearance` checks height-dependent tapered reach rotated by tool quaternion `quat`, refuses tilt `> 10.0°` (`MAX_WALL_TILT_DEG`) under the rim, and lifts hovers to clear the rim by `≥ 20 mm` (`RIM_TIPS_CLEARANCE_M`).
   - `_guarded_descend()` baselines `tcp_wrench` `fz` at `grasp_z + 15 mm` and descends at `≤ 10 mm/s`, backing off `1 mm` if `|Δfz| > 8 N`.
3. **Lock-Free Latched E-STOP & `_StopGuardedCell` (`scripts/operator_ui.py`, `forgis/orchestrator.py` — `main`):**
   - Dedicated lock-free `estop_cell (timeout_s=1.5)` separate from `move_cell`, `ctrl_cell`, and `cam_cells`. `emergency_stop()` sets `_estop_latched` without acquiring `_cell_lock` and sends `servo_stop()`, `stop()`, and `gripper_stop()` immediately.
   - `_StopGuardedCell` wraps every RPC inside `go_home` / `_move_pose` so a stop arriving between RPCs is never dropped.
4. **Cell Monitor Dashboard (`scripts/cell_monitor.py`, `forgis/monitor/`, PR #59/#60 — `main`):**
   - Read-only telemetry dashboard by default (`http://127.0.0.1:8090`, `--allow-motion` required for motion).
   - **STOP-latch-first (`forgis/monitor/controls.py`):** Clicking **STOP** writes `time.time()` to `FORGIS_STOP_LATCH` / `~/.forgis/stop_latch` on a daemon thread (`≤ 50 ms` wait, skipped on `--fake`) *before* calling `control_cell.stop()`, surfacing latch-write errors as a red banner + `LogBook` error. *(Note: current `main` controllers — `operator_ui.py`, `orchestrator.py`, `fallback_pick.py`, `cell.py`, `try_learned_stage1.py` — do not read `~/.forgis/stop_latch` yet; latch checking lives in `pickrim_bench.py`'s built-in `ResilientCell` on `claude/pickrim-bench` PR #48 and in `forgis/resilient_cell.py` on PR #50 @ `5121618`.)*
   - **Motion & Race Guards:** Named-pose moves (`goto_pose`) are allow-listed to `home` and `*_above` poses whose FK TCP `z ≥ max(0.24, transit_z)` (`0.262 m`), guarded by 2-step confirmation (`"Stop the bench / any active script first!"`), active-external-runner blocking, and `_stop_seq` capture at entry to `start_action()` so a concurrent STOP aborts before motion (`409 Conflict`).
   - **Observability:** Optional `--frame-server-url` (`FORGIS_FRAME_SERVER_URL`) with throttled `cell.image()` fallback (`2.0 s`), opt-in per-frame-cached `overlay=detect` view on `cam2` (strictly read-only on cached JPEG bytes), and honest run-status / pause-after-cycle gating (`409` unless a fresh `run_status.json` explicitly reports `pause_supported: true`).

### 3.2 Kit Bench Safety Stack (`scripts/pickrim_bench.py` — `claude/pickrim-bench`, PR #48)

All bench safety guards below are merged on `claude/pickrim-bench` (PR #48; not yet on `main`):

1. **Fatal Stop, Lost-Cell, `StuckBlock` & Lost-Block Handling (PR #53):**
   - `RunAborted(BaseException)` ensures no pick-retry `except RuntimeError` / `except Exception` handler can swallow a Stop (monitor or `Ctrl-C`), hardware E-stop, protective stop, lost cell (after `--reconnect-s 180` budget exhaustion), `StuckBlock` (block still hooked on a pink tip after release), or a block lost before its release — the entire run halts immediately with zero further motion until manually restarted.
   - Checks `~/.forgis/stop_latch` (`FORGIS_STOP_LATCH`) against the bench's start timestamp (`latch_ts >= _t_start`) before every arm or gripper command, catching a Cell Monitor STOP pressed even in the idle gap between two moves (when the monitor and bench share the same host/latch path).
2. **`cam1` Near-Wall Keep-Out (`--cam1-wall 0.07` Default ON, PR #58 / #61 / #63):**
   - FK analysis (PR #56) showed that low grasp moves near the grey bin's robot-side (`y_min`) wall bring the UR12e forearm into `cam1`'s stack (`340/480` poses within `5 cm`, `44/480` at `5–10 cm`, none at `x < 0.19 m`).
   - While `--cam1-wall` is enabled (**`0.07 m` / `7 cm` default ON** at `x ≥ 0.17 m`; `--cam1-wall 0` disables; negative or non-finite values refused before connecting):
     - Every low move (`grasps`, `nudges`, `set-downs`, and exact segment-rectangle crossings `cam1_crosses`) with tips under the rim inside the zone is refused; lowered close-ups route around the zone (overhead inspection hovers are exempt).
     - **No fingertip knock-off** against the near wall — any block still hooked after release immediately raises `StuckBlock` for safe manual removal.
     - **Rim flips route exclusively to the east wall** (`--rim-wall east`, never the near wall), tilt modes are refused, and `--repeat` exits cleanly when only keep-out blocks remain.
3. **Speed-Gate Discipline (`--fast` / `--fast-descent`, `scripts/measure_stop.py`):**
   - Both `--fast` and `--fast-descent TIPS_M` are **off by default**; staged live runs with `--fast` are approved **with `--fast-descent` OFF** (Yubo `10:45`). `scripts/measure_stop.py` measures TCP/base-joint stopping overshoot high in free space (`z ≥ 0.35 m`, `≥ 0.10 m` keep-out gap via `main`'s `fk.py`, `--dir=-z` for vertical stopping distance) before enabling below-rim `--fast-descent`.

### 3.3 Flip Geometry: East Rim-Ledge Flip vs Raised Staging Platform

- **Production bench path (`claude/pickrim-bench`, PR #48):** Uses the **east source-bin rim ledge** (`--rim-wall east`) to tip closed-side-up blocks back into the flat pick zone inside the source bin (avoiding extra staging fixtures and keeping clear of `cam1`'s near-wall keep-out). Once `yubo/cam1-inspect` lands and is fitted, opt-in `--cam1` replaces rim flips by showing the block's open underside directly to `cam1` at `0.20 m`.
- **Raised staging platform analysis (flat-table FK constraint):** Exact UR12e_2 FK/IK on `staging_above` proved a flat table pad cannot release low past `~85°` tilt because `wrist_2` (`r = 60 mm`) dips below the gripper body (`~24 cm` minimum tip drop at `115°`). When using a dedicated staging-pad flip (`forgis/fallback_pick.py` with `pad_overhang_clear=True`), a **`22–24 cm` raised pedestal** (`staging_above` re-saved at `~0.40 m`) allows a `+5.1 cm` release at `115°` tilt with `+9.9..+18.6 mm` link clearance.

---

## 4. Data Flywheel & NVIDIA Physical-AI Stack

One script (`scripts/pipeline.sh` on `main`) automates data ingestion through checkpoint deployment on Brev **NVIDIA RTX PRO 6000 (96 GB, `sm_120`, driver `≥ 580.95`)** (`docs/BREV_QUICKSTART.md`):

1. **Per-Cycle Recording & Sync (`forgis/orchestrator.py:DataEngineRecorder`, `pipeline.sh` step 1):**
   - Calls `record_start(task=<json>)` per cycle, logs exact skill timestamps (`<episode_id>.skills.jsonl`) in cell clock seconds, and syncs episodes (`GCS_SRC`) + skill logs (`SKILLS_SRC`) via `gcloud storage rsync`, excluding pre-hackathon organiser tests via `GCS_EXCLUDE`.
2. **MCAP → GR00T LeRobot v2 + QA (`scripts/mcap_to_lerobot.py`, `scripts/qa_episodes.py`, step 2):**
   - Synchronizes `cam1`, `cam2`, joints, and gripper onto a shared 15 fps timeline by `header.stamp`, drops settling prefix (`--skip-s 1.0`), mends undecodable/torn GigE frames, and writes `640×480` h264 MP4s with `cam1` flipped and cropped via `forgis/camera_view.py`.
   - Handles both Stage-1-only demos and full-cycle demos split at `.skills.jsonl` stamps (with `inspection_pause` fallback) and reserves newest usable episodes (`HOLDOUT=2`) for open-loop evaluation.
   - **Demo QA & label fixes:** Rejected demos go into `GCS_EXCLUDE` (`170114`/`173333` gripper closed, `171253`/`171520` ended high, `173438` idle at home, `185356` off-centre, `154304` inconsistent gripper); mislabelled tasks are corrected without re-recording via `config/episode_tasks.json` (`--tasks`, PR #29).
3. **NVIDIA Flora Rewarder & Optional Captioner (`scripts/flora_steps.py`, step 3):**
   - Runs `NVlabs/Flora` (`nvidia/Flora-Rewarder`) on cached whole-episode videos (`≤ 120 s`), writes `<work>/flora/rewards.jsonl`, and drops failures below `FLORA_MIN` (default `3`).
   - With our **Stage-1 hover rubric (`REWARDER_RUBRICS`, PR #24)**, Flora separates clean Stage-1 demos (**`2.7–3.9`** on 8 new demos; **`2.3–3.5`** on 6 earlier demos) from failed approach `172846` (**rejected at `1.0`**) without overwriting canonical GR00T prompts.
4. **NVIDIA Cosmos Transfer 2.5 Augmentation (`scripts/transfer_hook.py`, `scripts/transfer_bench.sh`, step 4):**
   - Runs `nvidia/Cosmos-Transfer2.5-2B` (`--model=edge/distilled`, `num_steps=4`, 93-frame chunks, `COSMOS_EXPERIMENTAL_CHECKPOINTS=1`, `65.4 GB` VRAM) over 6 lighting/workbench prompts (`config/transfer/prompts.json`), prioritizing scarce `beige|grey|gray` episodes (`docs/TRANSFER_RUN.md`).
   - Cached by episode/window/crop so GPU A can rebuild `<work>/transfer` with `TRANSFER_MAX_CHUNKS=0`. **Guardrails remain ON (`TRANSFER_GUARDRAILS=1`)** per the NVIDIA Open Model License (2025-10-24, §2.1).
5. **NVIDIA Isaac Sim 6.2 Digital Twin (`sim/`, Workstream F on `gpu-f`, step 5):**
   - Runs **Isaac Sim 6.2** with `UR12e_2` factory kinematics, pink fingertips (`sim/cell.yaml`), calibrated `cam2.json` fisheye projection (**`0.7 px` median** error in Isaac Sim 6.2; `0.53 px` RMS over 467 real ChArUco corners locally), and CAD terminal blocks (`assets/cad/`) generating velocity-matched LeRobot v2 Stage-1 episodes (`28 mm/s` median vs `29 mm/s` real gamepad demos) with zero real arm time.
6. **NVIDIA GR00T N1.7 3B Post-Training, Eval & Serving (steps 6–8):**
   - Fine-tunes `nvidia/GR00T-N1.7-3B` with `config/groot/ur12e_config.py` (`front` + `wrist` cameras, 6-DoF relative arm + absolute gripper, 16-step chunks @ 15 fps, `--color-jitter-params`), runs `open_loop_eval.py` on `<work>/heldout`, and serves over token-authenticated ZeroMQ+JPEG (`scripts/groot_server.py`, `jpeg_quality=90`, primary real-only `run 3b` on `gpu-a:5560`, fallback `run 3` on `gpu-a:5559`).
7. **NVIDIA Cosmos Reason 2 (`nvidia/Cosmos-Reason2-8B`):**
   - Served via OpenAI-compatible vLLM endpoint; evaluated in 2-image reference-comparison mode by `scripts/eval_cosmos_gate.py` against `PLAN.md §5.3` before granting any reject vote.

---

## 5. Verified Results & Live Metrics

All figures below are strictly measured on `UR12e_2` or Brev GPUs; pending or re-run benchmarks are explicitly marked `[TBD]` and populated directly from logs via `scripts/collect_metrics.py`.

### 5.1 Verified Engineering & Live Physical Results

| Component | Experiment / Verification | Verified Measurement | Branch / Evidence |
|---|---|---|---|
| **Live Kit Bench (`UR12e_2`)** | Multi-cycle autonomous physical kitting on `UR12e_2` (rim flips, wall nudges, defect rejection, jaws checks) | **`17 cycles` — `kit 6`, `reject 2`, `flips 6`, `nudges 9`** (earlier 2nd live kit run: `7/7` long grips held, `kit 5 / reject 1 / flip 1`, zero crashes; first live beige rim flip succeeded after PR #55) | `claude/pickrim-bench` (PR #48), `scripts/pickrim_bench.py` |
| **Live Hover-Framed Defect Inspector (`model_live.json`)** | Live bench-framed `cam2` evaluation (`forgis/defect.py` + PR #49) across good and defective blocks | **`9/9` good blocks pass (0 false rejects)**; **`12/15` defects caught**; 4 documented optical/sample-size misses (`black 1`, `black 3`, `beige 1`, `blue 3`, §5.2). *(Earlier Sat 20:55 `data/blocks_test` 36-shot baseline: `36/36` colour, `27/27` good pass, `3/6` defects caught)* | `main` (`forgis/defect.py`), `data/inspector/model_live.json` |
| **Live GR00T N1.7 Stage 1 (`run 3b`, real-only on `gpu-a:5560`)** | Supervised live `UR12e_2` rollouts via Jetson frame server (`~118 ms/frame`) + `forgis/fk.py` fence | **Zero safety-fence trips**; smoothly flies over source bin and holds steadily at **TCP `z = 0.134–0.146 m` for `30 s`** (`xy` drift `1–2 cm`, no floor dive). *Honest scope:* learned approach & hover, **not** target selection / prompt grounding (flies to same middle-east area regardless of scatter) | `main` (`scripts/groot_server.py`, `scripts/try_learned_stage1.py`, `forgis/fk.py`) |
| **Real Training Run 1 & Run 2 (`gpu-a`, GR00T N1.7 3B)** | Open-loop held-out eval + ZMQ+JPEG serving (`640×480`, JPEG 90) | Run 1 (`checkpoint-2000`, 4 demos): `173537` **MAE `0.014`**, RTT `~90 ms`. Run 2 (`checkpoint-3000`, 13 Flora-filtered demos): `190229` **MAE `0.0139 rad` / MSE `0.00093`**, **`96 ms` median RTT** (`6.6 GB` VRAM). *(Single-clip pipeline check; cannot rank checkpoints alone)* | `main` (`scripts/pipeline.sh`, `config/groot/ur12e_config.py`) |
| **Flora Rewarder (Stage-1 Hover Rubric, PR #24)** | Grading real `UR12e_2` Stage-1 demos against `REWARDER_RUBRICS` | 8 new demos: **`2.7–3.9`**; older 6 demos: **`2.3–3.5`**; rejected failure `172846`: **`1.0`** | `main` (`scripts/flora_steps.py`) |
| **Isaac Sim 6.2 Digital Twin (`gpu-f`, `v5`/`v6`)** | Calibrated fisheye twin & sim-to-real Stage-1 pipeline validation (zero real arm time) | Fisheye matches `cam2.json` to **`0.7 px` median** (`0.53 px` RMS locally); `28 mm/s` vs `29 mm/s` velocity match; **`v6` fixed descent (`0/30` floor trips alongside `0/30` hits)** — end-to-end sim-to-real pipeline proof, **not** positive accuracy evidence | `main` (`sim/README.md`, `sim/isaac/`) |
| **Cell Calibration & Monitor (`UR12e_2`)** | `touch_off.py show`, PR #55 bin re-measure, PR #59/#60 Cell Monitor latency | **`touch_off.py show` = `READY`**; `config/floor.json` hash **`e29c980...`** (`2026-12-13 06:52 CET`); FK **`0.005 mm` / `0.0003°`**; `cam2` **`0.246 px` RMS**; Jetson frame server **`~118 ms/frame`**; Cell Monitor STOP latency **`0.4–0.5 ms`** (62/62 runnable tests PASS) | `main` (`config/floor.json`, `config/gripper.json`, `forgis/monitor/`) |

### 5.2 Known Optical Limitations & Honest Defect Misses

In live hover-framed evaluation (`data/inspector/model_live.json`), the local inspector achieves **`9/9` good blocks passed (0 false rejects)** and **`12/15` defects caught** (reliably catching missing metal assemblies, broken housings, and snapped rail feet). Across live hover and 3-colour real test evaluations, **four subtle defects** represent verified optical-resolution and sample-size limits at **`~26 cm` `cam2` hover height** (where specular plastic glints vary **`~3×`** across good blocks, forcing a conservative `τ` to protect the single good beige block):

1. **`black 1`** — single missing clamp screw recessed down a narrow dark shaft;
2. **`black 3`** — hairline crack on the black housing middle ridge;
3. **`beige 1`** — missing middle metal column (indistinguishable even `7 cm` closer, compounded by having only **1 good beige reference block** in the 20-block set);
4. **`blue 3`** — closed-side-only scratches (`0.37–0.48× τ` at `26 cm` hover distance).

**Engineering response (`PLAN.md §7.5`):**
1. Inspect and **`KIT` clean open-side-up blocks directly** (saving `~1.5–2 min/kit` versus unconditional flips);
2. Verify every closed-side-up block's open face before boxing — via **east rim-ledge flips** (`claude/pickrim-bench`, PR #48) or opt-in **`--cam1` underside presentation at `0.20 m`** once `yubo/cam1-inspect` lands and is fitted;
3. Keep **Cosmos Reason 2** as a human-readable UI explainer (`cosmos_has_vote=False`) unless it passes `scripts/eval_cosmos_gate.py`'s zero-false-reject gate, and document all 4 optical misses openly.

### 5.3 Pending / Refreshable Metrics (`[TBD]` — Populate in 1 Command)

| Component | Target Metric | Result | Source / Flag |
|---|---|---|---|
| **Scaled GR00T / `prepos` / Sim A/B** | Total episodes, Flora kept/dropped, checkpoint, held-out MAE/MSE, live target-selection success | `[TBD — populate via scripts/collect_metrics.py]` | `--work-dir <work>` (`pipeline_status.json`, `rewards.jsonl`, `eval.log`) |
| **Cosmos Transfer 2.5 Benchmark** | `s_per_chunk`, `startup_s`, clips ok, guardrails status, GO/NO-GO | `[TBD — populate via scripts/collect_metrics.py]` | `--transfer-bench <bench.json>` |
| **Defect Inspector (Post-Refit / `cam1` Model)** | Live hover `model_live.json`: **`9/9` good pass (0 FR), `12/15` defects caught** (§5.1–§5.2); `cam1` underside model metrics | `[TBD — populate via scripts/collect_metrics.py]` | `--eval-inspector <inspector.json>` |
| **Cosmos Reason 2 Gate (§5.3)** | Good FR (beige/black/blue), defect & unseen recall, p50/p95/max latency, `cosmos_has_vote` | `[TBD — populate via scripts/collect_metrics.py]` | `--eval-cosmos-gate <cosmos_gate.json>` |
| **Final Judged Demo Run** | Live bench so far: **`17 cycles, kit 6, reject 2, flips 6, nudges 9`** (§5.1); final judged run totals | `[TBD — populate via scripts/collect_metrics.py]` | `--orchestrator-log <run_logs>` |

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
| **Data Engine / Teleop / Converter** | `DataEngineRecorder` + `scripts/mcap_to_lerobot.py --flip cam1` (Stage-1-only + skill-log/pause split, torn-row mend, `cam1` crop parity) | Run 1: 4 demos; Run 2: 13 Flora-filtered real demos (`29 mm/s` median); live `run 3b` trained on real demos | `yes` | `scripts/mcap_to_lerobot.py`, `scripts/qa_episodes.py`, `forgis/orchestrator.py` |
| **NVIDIA Flora (Rewarder / Captioner)** | `scripts/flora_steps.py` + `nvidia/Flora-Rewarder` with PR #24 Stage-1 hover rubric (cached `rewards.jsonl`; captions auxiliary-only) | 8 new demos `2.7–3.9`, older 6 `2.3–3.5`, rejected failure `172846` at `1.0` | `yes (filtered training set)` | `scripts/flora_steps.py`, `scripts/pipeline.sh` |
| **NVIDIA Cosmos Transfer 2.5** | `scripts/transfer_bench.sh` / `scripts/transfer_hook.sh` (`edge/distilled`, 93-frame chunks, 6 lighting prompts, guardrails ON) | `[TBD — populate via scripts/collect_metrics.py]` | `[TBD — yes if GO, else explored]` | `scripts/transfer_hook.py`, `docs/TRANSFER_RUN.md` |
| **NVIDIA Isaac Sim 6.2 Twin (`sim/`)** | Isaac Sim 6.2 on `gpu-f`: `UR12e_2` + pink fingers + `cam2` fisheye (`0.7 px` median) + CAD blocks Stage-1 generator | `28 mm/s` velocity match; `v6` fixed descent (`0/30` floor trips alongside `0/30` hits — end-to-end pipeline proof, not accuracy) | `explored (pipeline proof)` | `sim/README.md`, `sim/isaac/` |
| **NVIDIA GR00T N1.7 3B (Stage 1)** | Post-trained on Brev RTX PRO 6000 (`config/groot/ur12e_config.py`), served via `scripts/groot_server.py` (`gpu-a:5560`) | Run 2 `checkpoint-3000` (`190229` MAE `0.0139 rad`, `96 ms` RTT); live `run 3b`: zero fence trips, `30 s` hold at `z = 0.134–0.146 m` (`1–2 cm` drift; approach/hover only, no target selection) | `yes (standalone Stage-1 demo)` | `scripts/pipeline.sh`, `scripts/groot_server.py`, `scripts/try_learned_stage1.py` |
| **NVIDIA GR00T N1.7 3B (Stage 2)** | Held out of live execution (`forgis/fk.py` global `10 mm` floor fence has no grasp phase yet; calibrated Stage 2 handles pick/place/flip) | Gated on `≥ 6/10` + grasp-phase fence | `no (scripted Stage 2)` | `forgis/fk.py`, `forgis/fallback_pick.py` |
| **Live Bench, Orchestrator & Safety Runtime** | `main`: `KittingOrchestrator`, `forgis/fk.py` (+ PR #56 keep-out capsules), `forgis/defect.py` (PR #49), `scripts/jetson_frame_server.py`, `scripts/cell_monitor.py` (PR #59/#60), `scripts/operator_ui.py` + `/present`; `claude/pickrim-bench` (PR #48): `scripts/pickrim_bench.py` (PR #53 stops, PR #58/#61/#63 `--cam1-wall 0.07`, opt-in `--detector`/`--fast`/`--cam1`) | Live bench: **`17 cycles, kit 6, reject 2, flips 6, nudges 9`**; live hover defect eval: **`9/9` good pass (0 FR), `12/15` defects caught** (4 named misses, §5.2); Cell Monitor STOP **`0.4–0.5 ms`** | `yes` | `forgis/fk.py`, `forgis/defect.py`, `forgis/monitor/`, `scripts/cell_monitor.py`, `claude/pickrim-bench` (`scripts/pickrim_bench.py`) |
| **NVIDIA Cosmos Reason 2** | `nvidia/Cosmos-Reason2-8B` UI explainer + 2-image reference-comparison gate (`scripts/eval_cosmos_gate.py`, `PLAN.md §5.3`) | `[TBD — populate via scripts/collect_metrics.py]` | `indirect (explainer; vote only if §5.3 PASS)` | `forgis/inspector.py`, `scripts/eval_cosmos_gate.py` |
| **NVIDIA Isaac Lab** | Not used (scoped out in `PLAN.md §2.1` due to 24 h schedule; Stage 2 uses calibrated guarded manipulation) | — | `not used` | `PLAN.md §2.1`, `PLAN.md §7.5` |

---

## 6. Attribution & License Compliance

- **Built on NVIDIA Cosmos** — Cosmos Transfer 2.5 (`nvidia/Cosmos-Transfer2.5-2B`), Cosmos Predict 2.5 VAE (`nvidia/Cosmos-Predict2.5-2B`), Cosmos Guardrail 1 (`nvidia/Cosmos-Guardrail1`), and Cosmos Reason 2 (`nvidia/Cosmos-Reason2-8B` / `2B`) are used under the NVIDIA Open Model License (2025-10-24). Safety guardrails remain enabled (`TRANSFER_GUARDRAILS=1`) per §2.1.
- Powered by **NVIDIA Isaac GR00T N1.7** (`nvidia/GR00T-N1.7-3B`), **NVIDIA Flora** (`nvidia/Flora-Rewarder`), and **NVIDIA Isaac Sim**.
