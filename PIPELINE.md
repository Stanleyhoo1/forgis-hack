# Physical-AI Pipeline & Safety Architecture — Switchgear Kitting (`UR12e_2`)

**Forgis × NVIDIA Physical AI Hackathon — Challenge 3 (Switchgear Kitting)**  
*Judged demo: scripted, calibrated kitting bench; no learned policy drives the arm. NVIDIA tools tried: GR00T N1.7, Isaac Sim, Cosmos Reason (Cosmos3-Nano), Flora.*  
*Companion docs on `main`: [docs/DEMO_RUNBOOK.md](docs/DEMO_RUNBOOK.md) (live operator procedures) · [docs/PITCH_OUTLINE.md](docs/PITCH_OUTLINE.md) (judge presentation outline).*

---

## 1. System Overview & Branch / Pin Status

Switchgear kitting on `UR12e_2` requires picking intact blue, black, and beige DIN-rail terminal blocks (RS PRO 878-7496 & Wieland WTN 4) from a jumbled grey source bin into the green kit tray while rejecting defective blocks into the blue reject bin and protecting scarce colours (**1 good beige block** in the 20-block set). End-to-end VLAs at `640×480` cannot reliably resolve 2–3 mm screw, crack, or rail-foot defects or enforce deterministic fail-closed rejection.

**What actually runs in the judged demo:** The judged demo runs our **scripted, calibrated kitting bench** (`~/forgis-bench/run_kit.sh --repeat 0 --fast`), with **no natural-language order and no 5-block quota** — it inspects and kits intact blocks (`--colour any`) and rejects defects **until the bin is empty, only blocks it can't reach are left (`cam1` keep-out band, or 3 failed cycles in a row), or the run is stopped**. Learned policies (`GR00T N1.7`), `Isaac Sim`, `Cosmos Reason (Cosmos3-Nano)`, and `Flora` were **TRIED** during the hackathon (documented honestly in §4 and §5.4) and do **not** drive the arm in the judged demo.

### 1.1 Judged Demo Pin & Branch Status Matrix

To avoid operator confusion about which flags or safety features are active in the judged demo versus `main` or open PRs, every component is tagged by its exact pin/branch:

| Component / Capability | Exact Pin / Branch Status | What Is Active |
|---|---|---|
| **Judged demo candidate** (`~/forgis-bench/run_kit.sh --repeat 0 --fast`) | **`claude/bench-final`** (`2361504` / final SHA from Stanley's claude, `4a08085` or later; **`c66828e`** is the fallback), **`FLIP_WT = aa594ff`** + current **`e29c980`** `config/floor.json`, **`FORGIS_REPO = 6bc0c64`** (`forgis/defect.py` + untracked `data/inspector/model_live.json`) | `--fast` ON, `--fast-descent` OFF, `--grip-force 25`, **`--cam1` ON in pass-only mode** (`cam1` pass → kit, else rim flip; off on `c66828e` fallback), **without `--black-metal-gate`**, `--cam1-wall 0.07` (7 cm) ON, `--rim-wall east` (west fallback), `--wall-model height`, `--air-margin 0.010`, PR #53 `STOP_LATCH` & `RunAborted`. **No GR00T, Cosmos, or `--detector`**; PR #49 & PR #56 capsules are **absent** from `6bc0c64`/`aa594ff` |
| `origin/main` (`cefce3b`) | **On `main`** (`cefce3b`, incl. PRs #49, #55, #56, #57, #59, #60, #71, #72–#74, #76) | `scripts/cell_monitor.py` (`STOP_LATCH` writer run alongside the demo), `scripts/summarize_kit_run.py` (PR #71, sums multiple `kit_run_*.log` files), presenter demo card (PR #76), `KittingOrchestrator` + `operator_ui.py` + `/present` (not in the judged demo), `forgis/fk.py` (PR #56 keep-out capsules off by default), `forgis/defect.py` (PR #49 on `main` only — not in `6bc0c64` demo pin), `scripts/jetson_frame_server.py`, `scripts/pipeline.sh`, `docs/DEMO_RUNBOOK.md` |
| `claude/pickrim-bench` head (`39678ee`, PR #48) | **Bench development branch** (includes merged **PR #66** `b673713` opt-in `--run-status` & **PR #67** `ac43bec` `--detector` M1/M2 fixes) | Separate from the judged demo candidate `claude/bench-final` and fallback `c66828e`; do **not** pass `--detector` with `c66828e` |
| `claude/bench-cam1` (`980ea0d`) / `yubo/cam1-inspect` | **Underlying `cam1` inspection work** (integrated pass-only into `claude/bench-final`) | `cam1` runs in **pass-only** mode on `claude/bench-final`; on fallback `c66828e`, `cam1` never presents and `MotionError` is caught and followed by a rim flip |
| Open reviewed PRs (not in the demo pin) | **Open PRs:** `#34` (`d8569e6`), `#50` (`7174e0c`), `#54` (`1ef0e08`), `#62` (`6eb47b8`), `#75` (`4f14bda`, learned loop's source-bin wall fence — reviewed, not merged) | Reviewed engineering work outside the frozen judged demo pins |

### 1.2 Live Kit Bench Cycle (`claude/bench-final` Candidate / `c66828e` Fallback — Judged Demo)

The judged demo executes a deterministic closed-loop cycle on `UR12e_2`:

```text
survey -> plan/nudge -> inspect -> grip -> place / cam1 (pass-only) / rim-flip -> jaws check
```

1. **Survey (`cam2` overhead photo via `cell.image()`):** Captures the grey source bin from `check_pose` (`source_above`), segmenting blocks with **FastSAM-s** (`scripts/seg_masks.py`) and prioritizing isolated, open-side-up candidates so clean boxable blocks clear first.
   - *Opt-in `--detector <path.pt>` (off by default; **not** used in the judged demo, and do **not** pass with `c66828e`):* YOLO11-seg overhead survey detector (`TCP z > 0.25 m`, 6 `{blue,black,beige}_{open,closed}` classes trained on copy-paste piles of 846 real cut-outs). Hand-audited on 8 exam pile photos (`112` blocks): `~100/112` (`89%`) colour+side right, `~96%` precision, `2–3` wrong side, `10` missed (`12–14/14` found per pile vs `3–13` for FastSAM + colour rules). M1/M2 safety fixes (unioning FastSAM obstacles into `BIN_POINTS` + close-up veto memory) landed later in PR #67 (`ac43bec`) on `claude/pickrim-bench`. Close-ups keep FastSAM-s unchanged.
2. **Plan / Nudge:** Selects a collision-free long grip (`--grip long` default; short grip slipped `6/6` live on notched long sides) respecting wall clearance (`--wall-model height`, `--outer-reach 0.045`, `--air-margin 0.010`) and the `7 cm` `cam1` near-wall keep-out (§3.1). If no block is directly pickable — or a touching neighbour cuts a candidate's outline — the bench executes up to `--nudges 3` closed-claw press-and-drag nudges toward the middle (wrench contact threshold **`3 N`**).
3. **Hover Close-Up Inspection (`forgis/defect.py` @ `6bc0c64` + `data/inspector/model_live.json`):** Approaches to hover and classifies intact vs defective (`--kit-margin 1.0`, no PR #49 `expected_color` in the `6bc0c64` pin, run **without `--black-metal-gate`**). Borderline/disagreeing looks trigger a second/third verification look; clean open-side-up blocks route to `KIT`, defects/borderline failures route to `REJECT`, and closed-side-up blocks are deferred while directly boxable candidates remain.
4. **Grip, `--fast` Transit & Routing (`place` / `cam1` pass-only / `rim-flip`):**
   - **Guarded grasp:** Descends guardedly (`|ΔFz| > 8 N`), clamps (`--squeeze 20 mm`; judged demo passes **`--grip-force 25`** via `run_kit.sh`, CLI default `50 N`), lifts, and verifies held state via `cam2` before leaving the source bin.
   - **`--fast` (ON in the judged demo) & `--fast-descent TIPS_M` (OFF):**
     - `--fast` runs free-space `move_l` at `--fast-speed` (**`0.15 m/s`**, only when fingertips stay `≥ 3 cm` above bin/box rims at both endpoints, split `2 mm` above the rim threshold) and `move_j` at **`0.25 rad/s`** (keeping IK fallback inside `move_l`/descents at pre-fast speed); all contact moves (guarded descent, nudges, releases, knocks) stay unchanged. **All `--fast` paths are live-tested and active in the judged demo.**
     - `--fast-descent TIPS_M` *(requires `--fast`, **OFF** in the judged demo)* extends fast grasp descent below the rim down to `TIPS_M` above the floor (`≥ 0.04 m`), gated on measured vertical stopping distance via `scripts/measure_stop.py --dir=-z` (`TIPS_M ≥ stop + 2 cm + 12 mm`).
   - **Open-side `KIT` / `REJECT`:** Places directly into the green kit tray or blue reject bin.
   - **Closed-side-up handling — `--cam1` (Pass-Only on `claude/bench-final`) & Rim-Ledge Flip (`--rim-wall east` in `run_kit.sh`; CLI default is `--rim-wall near`):**
     - **`--cam1` (pass-only mode on `claude/bench-final`):** **`cam1` is ON in pass-only mode** — a `cam1` **pass** routes the block straight to the **kit box**, and **anything else falls back to the normal rim flip (`cam1` never rejects)**. Reason: live on 13 Dec, its 3-block blue model called **2 of 3 new good blues `"defect"` (held turned 180°)**, and a 6-block refit failed leave-one-block-out. Black and beige have no `cam1` model (rim flip). On the `c66828e` fallback, `--cam1` never presents (no `forgis/cam1_inspect.py`), and any `MotionError` is caught by `except Exception` and followed by a rim flip.
     - **Rim-ledge flip:** Lifts the block to the **east** source-bin rim ledge (falling back to the **west** wall if the east landing area is occupied; never the near wall while `--cam1-wall > 0`) and tips it into the flat pick zone so a later cycle inspects the exposed open face.
5. **Post-Release Jaws Check:** Returns to `check_pose`, opens fully, and compares `cam2` against the empty reference frame to detect a block stuck on a pink fingertip (`BLOCK STUCK ON THE ... FINGER` → fatal `StuckBlock` halt, §3.1).

### 1.3 Separate Two-Stage Orchestrator (`main`, Not in the Judged Demo)

Independently of the bench, `main` contains `forgis/orchestrator.py:KittingOrchestrator`, `forgis/kit_state.py`, and `scripts/operator_ui.py` (`GET /` + read-only `GET /present`) built for natural-language kit orders (`grey`/`gray`/`cream`/`white`/`ivory` → `beige`, 5-block quotas) and two-stage `learned|scripted` execution. It is **not** run in the judged demo; live learned Stage-1 trials (`run 3b`, `B3`) ran via `scripts/try_learned_stage1.py` (with `scripts/jetson_frame_server.py` at `~118 ms/frame` and `forgis/fk.py` pre-servo fences).

```mermaid
flowchart LR
    subgraph Demo["Judged Demo: Scripted Kit Bench (claude/bench-final w/ --cam1 pass-only; fallback c66828e)"]
        SUR["Survey (cam2 cell.image + FastSAM-s)"] --> PLAN["Plan / Nudge (3 N contact, --cam1-wall 7 cm ON)"]
        PLAN --> INSPB["Hover Inspect (defect.py @ 6bc0c64 + model_live.json)"]
        INSPB --> GRIP["Guarded Grip (8 N Fz, --grip-force 25, --fast ON, --fast-descent OFF)"]
        GRIP --> ROUTE{"Open-Side / Defect / Closed-Side?"}
        ROUTE -->|KIT / REJECT| BOX["Place in Kit Tray or Reject Bin"]
        ROUTE -->|Closed-Side| CAM1["cam1 Pass-Only (--cam1: pass -> KIT, else Rim Flip)"]
        CAM1 -->|Pass| BOX
        CAM1 -->|Else / Fallback| RIM["Rim-Ledge Flip (East, West Fallback)"]
        BOX --> JAW["Post-Release Jaws Check (StuckBlock Halt)"] --> SUR
        RIM --> JAW
    end

    MON["Cell Monitor (:8090, origin/main: writes STOP_LATCH in ~0.5 ms)"] -. "Local ~/.forgis/stop_latch" .-> Demo

    subgraph Tried["Physical-AI Data Flywheel (TRIED / NOT USED — Not in the Demo)"]
        REC["Real MCAP Demos + Hand QA / build_b3.py (TRIED)"] --> CONV["mcap_to_lerobot.py (15 fps, cam1 Crop)"]
        CONV --> FLORA["NVIDIA Flora Rewarder (TRIED: filtered Run 2's 13 demos)"]
        TRANS["NVIDIA Cosmos Transfer 2.5 (NOT USED)"]
        SIM["NVIDIA Isaac Sim 6.2 (TRIED: B/B3/B4 training + 30 sim rollouts)"] --> TRAIN
        CONV --> TRAIN["NVIDIA GR00T N1.7 3B Post-Training (TRIED: 3b, B3, B4)"]
        TRAIN --> SERVE["scripts/groot_server.py (ZMQ + JPEG)"]
        TRY["scripts/try_learned_stage1.py (Standalone Live Rollouts)"]
        SERVE -. "TRIED live (3b, B3), not in the demo" .-> TRY
        CR["NVIDIA Cosmos Reason: Cosmos3-Nano (TRIED: vLLM + unmerged forgis/cosmos_reason.py)"]
    end
```

---

## 2. Hardware & Calibration Reality on `UR12e_2`

Every geometric and visual constant is versioned in `config/` and `forgis/` and cross-checked by unit tests (`tests/test_fingertips.py`, `tests/test_fk.py`, `tests/test_camera_view.py`, `tests/test_touch_off.py`):

| Subsystem | Verified Value / Rule | Source of Truth |
|---|---|---|
| **Robot kinematics** | `UR12e_2` (SN `20245200109`), factory calibration hash `calib_17906516324204548468`; FK matches controller `tcp_pose` to **`0.005 mm` max / `0.0003°` max** (25 samples) | `config/ur12e_2_kinematics.yaml`, `forgis/fk.py` |
| **Cell TCP vs pink fingertips** | Cell TCP = **`0.240 m`** from flange (stock 2F-140; preserved for `cam2` calibration & recordings). Closed soft pink fingertips = **`0.272 m`** from flange (**`32 mm` below TCP**, verified within **`0.3 mm`** by touch-off; `±3 mm` soft-tip budget, `68 mm` pink length below `10 mm` aluminium blocks; tips rise up to `23 mm` fully open) | `forgis/tool.py` (`FINGERTIP_BELOW_TCP_M = 0.032`), synced with `sim/cell.yaml` |
| **Measured planes & source bin (PR #55)** | Table top **`-0.0198 m`** (tilt `0.069°`, 68 corners); bin floor **`-0.0165 m`** (tilt `0.225°`, 24 corners). Re-measured `source_bin` (`2026-12-13 06:52 CET`, PR #55 after `~1 cm` west shift; `git -C "$FLIP_WT" hash-object config/floor.json` = **`e29c980...`**): inner floor **`x = [0.1164, 0.3470] m`, `y = [0.4230, 0.7547] m`** (`230.6 × 331.7 mm`), rim **`wall_top_z_m = 0.1008 m`**, depth **`117.3 mm`**, turn **`-2.03°`** | `config/floor.json` (in `FLIP_WT` & `main`), `scripts/board_plane.py`, `scripts/touch_off.py` |
| **Transit height & poses** | **`scripts/touch_off.py show` (run inside `FLIP_WT`) = `READY`**. Tips `≥ 0.25 m` above table and `≥ 0.12 m` above source rim (`TCP ≥ 0.262 m` via `transit_tcp_z_from_floor_json`); verified poses: `home`, `source_above` (`z = 0.398 m`), `kit_above` (`z = 0.2972 m`), `reject_above` (`z = 0.2972 m`), `staging_above` (`(0.5389, 0.3398, 0.3135) m`) | `forgis/tool.py`, `forgis/cell.py`, `config/poses.json` |
| **Bins & blocks** | Source = grey (`400×300×120 mm` outer; `230.6×331.7 mm` measured inner floor), Kit = green Small Box 8 (`162×108×63 mm`), Reject = blue Small Box 7 (`108×108×63 mm`). Blocks: RS PRO 878-7496 (`5.1×60.0×46.5 mm`), Wieland WTN 4 (`6.1×40.7×40.9 mm`). Standard set: 7 good blue, 5 good black, **1 good beige**, 7 defective | `PLAN.md §4`, `assets/cad/README.md`, `forgis/kit_state.py` |
| **Gripper width map** | Real 6-point ruler calibration (PR #28): `14.8–90 mm` command (`15.9–90.6 mm` reading) → **`0–67 mm` actual pink-tip gap**, fingertip rise `Δ(w)` **`0.3–11.9 mm`**; grasp-check bands: empty `< 17 mm`, on-edge pinch `18–23 mm`, flat RS PRO `~56 mm`, flat WTN 4 `~51 mm` | `config/gripper.json`, `forgis/fallback_pick.py`, `scripts/touch_off.py` |
| **Wrist camera (`cam2`)** | OpenCV fisheye (`cv2.fisheye.*`, 25 samples, **`0.246 px` RMS** @ `2048×1536`, LOO `0.27 mm` RMS / `1.1 mm` max at `20–39 cm`); valid radius `~900 px` @ `2048×1536` (`~450 px` @ `1024×768`, `~280 px` @ `640×480`) | `config/calibration/cam2.json`, `scripts/calib_solve.py` |
| **GigE exposure, tear repair & camera transport** | Fixed GigE exposure (**`TargetBrightness=72`**), settled capture (`moving == False` + `≥ 0.4 s`), automatic torn-row interpolation. The judged bench uses `cell.image()` (`0.3–6.6 s` over Wi-Fi; keep monitor camera panels closed or pass `--frame-server-url` to avoid gateway contention). Read-only ROS 2 **Jetson Frame Server** (`scripts/jetson_frame_server.py`, `:5570`, `~118 ms/frame`) is used for learned Stage-1 trials and optional monitor feeds | `scripts/jetson_frame_server.py`, `forgis/frame_client.py`, `forgis/inspector.py`, `scripts/mcap_to_lerobot.py` |
| **`cam1` train/serve crop parity** | `cam1` is mounted upside down; both `scripts/mcap_to_lerobot.py --flip cam1` (`ffmpeg_filter`) and `LiveCellPolicyRunner` (`apply_view`) apply the exact crop `[0.205, 0.463, 0.742, 1.0]` at `640×480` while recordings keep full frames | `config/cameras.json`, `forgis/camera_view.py` |

---

## 3. Defense-in-Depth Safety Architecture

Every motion is guarded pre-execution across both the **judged demo bench pins (`claude/bench-final` candidate / `c66828e` fallback + `aa594ff` + `cell_monitor` on `main`)** and additional safety layers on `main` / open PRs:

### 3.1 Safety Stack Active in the Judged Demo (`claude/bench-final` / `c66828e` + `FLIP_WT = aa594ff` + `main` Monitor)

1. **Calibration, Workspace, Floor & Wall Guards (`FLIP_WT = aa594ff` + `e29c980` `config/floor.json`):**
   - `_require_live_calibration()` refuses motion unless `config/floor.json` (measured table, bin floor, `source_bin` bounds + `wall_top_z_m` matching `FINGERTIP_FROM_TOOL0_M = 0.272`) and `config/gripper.json` pass (`touch_off.py show` inside `FLIP_WT` = **`READY`**).
   - Every `move_l` enforces workspace bounds and closed-fingertip floor clearance (`min_floor_clearance_m = 0.005 m` = `±3 mm` soft-tip budget + `2 mm` margin).
   - Height-aware sloped bin-wall check (`--wall-model height --outer-reach 0.045 --air-margin 0.010`) checks every gripper part against `config/floor.json` sloped walls, refuses tilt `> 10.0°` under the rim, and lifts hovers to clear the rim by `≥ 20 mm`.
   - **F/T sensing:** `_guarded_descend()` baselines `tcp_wrench` `fz` at `grasp_z + 15 mm` and descends at `≤ 10 mm/s`, backing off `1 mm` on **`|ΔFz| > 8 N`**; press-and-drag nudges sense block contact at **`3 N`**.
   - *(Note: `forgis/fk.py` is present in `FLIP_WT = aa594ff`, while PR #56's `cam1` keep-out capsules are **absent from `aa594ff`**; the demo relies on the bench's `--cam1-wall 0.07` guard below.)*
2. **Fatal Stop, Lost-Cell, `StuckBlock` & Lost-Block Handling (PR #53):**
   - `RunAborted(BaseException)` ensures no pick-retry `except RuntimeError` / `except Exception` handler can swallow a Stop (monitor or `Ctrl-C`), hardware E-stop, protective stop, lost cell (after `--reconnect-s 180` budget exhaustion), `StuckBlock` (`BLOCK STUCK ON THE ... FINGER`), or a block lost before release — the entire run halts immediately with zero further motion until manually restarted.
   - Checks `~/.forgis/stop_latch` (`FORGIS_STOP_LATCH`) against the run start timestamp (`latch_ts >= _t_start`) before every arm/gripper command and via a `0.5 s` background watcher.
   - **Auto-resume caveat during Wi-Fi drops (`ResilientCell`, `budget_s = 180 s`):** While `pickrim_bench.py` prints `"!! connection problem (…); polling the cell for up to 180 s …"`, its built-in `ResilientCell` **auto-resumes** an unanswered move or gripper command once the cell answers if the arm is still and `'ready'`. **Nobody reaches into the cell during a connection drop; end the run via Cell Monitor STOP or the physical hardware e-stop.**
3. **`cam1` Near-Wall Keep-Out (PR #58 / #61 / #63 — `--cam1-wall 0.07` Default ON):**
   - While `--cam1-wall` is enabled (**`0.07 m` / `7 cm` default ON** at `x ≥ 0.17 m`; negative or non-finite values refused before connecting):
     - Every low move (`grasps`, `nudges`, `set-downs`, and exact segment-rectangle crossings `cam1_crosses`) with tips under the rim inside the zone is refused; lowered close-ups route around the zone (overhead hovers exempt).
     - **No fingertip knock-off** against the near wall — any block still hooked after release immediately raises `StuckBlock` for safe manual removal (after the program has exited, with a hand on the e-stop, setting the block aside outside the boxes and telling the judges).
     - **Rim flips use the east wall first, falling back to the west wall** if east is occupied (never the near wall while `--cam1-wall > 0`; note the raw CLI default is `--rim-wall near`, overridden to `--rim-wall east` by `run_kit.sh`). Tilt modes are refused, and `--repeat` exits cleanly when only keep-out blocks remain.
4. **Speed-Gate Discipline (`--fast` ON / `--fast-descent` OFF):**
   - `--fast` accelerates only free-space `move_l` (`≥ 3 cm` above rims at both ends, split `2 mm` above threshold, `0.15 m/s`) and `move_j` (`0.25 rad/s`), keeping IK fallback inside `move_l`/descents and all contact moves at slow speed, with an after-run `--fast check` (`PASS`/`FAIL`). `--fast-descent` stays **OFF** (vertical stopping distance measurable via `scripts/measure_stop.py --dir=-z`).
5. **Cell Monitor Dashboard (`scripts/cell_monitor.py` on `origin/main` `cefce3b`, PR #59/#60):**
   - Runs read-only (`http://127.0.0.1:8090`, **never run `--allow-motion` beside the bench**) in the **same WSL/host** as the bench so its **STOP** button writes `~/.forgis/stop_latch` in **`~0.5 ms`** (latch write latency, `≤ 50 ms` join cap, skipped on `--fake`) *before* sending `cell.stop()`.
   - Run with `--frame-server-url` or keep its camera panels closed during runs so it does not compete with the bench over `cell.image()`.

### 3.2 Additional Safety Layers on `main` & Open PRs (Not in the Judged Demo Pin)

- **Pre-Servo FK, Speed Fence & PR #56 Keep-Out Capsules (`forgis/fk.py` is present in `aa594ff`; only PR #56's capsules are absent from `aa594ff` and live on `main` `cefce3b`):** Checks learned GR00T batches before `cell.servo()` for joint limits (`1.0°` margin), joint speed `≤ 0.5 rad/s` + first jump `≤ 0.1 rad`, workspace box, multi-part floor clearances (`10 mm` closed tips, `5 mm` open tips/finger blocks, `20 mm` body/elbow/wrists, `15 mm` `cam2`), and optional vectorised `cam1` + stack keep-out capsules (`FORGIS_FENCE_KEEP_OUT=1`, off by default, `~30 ms`/45-row batch).
- **Reviewed Open PRs (outside the frozen demo pin):**
  - **PR #50 (`antigravity/resilient-cell` @ `7174e0c`):** standalone `forgis/resilient_cell.py` (`< 5 s` read drops, `allow_unanswered_move_resume=False`, in-flight STOP/latch watcher).
  - **PR #62 (`antigravity/monitor-followups` @ `6eb47b8`):** in-flight STOP re-send + fail-closed `run_status.json` interlock hardening.
  - **PR #66 (`b673713`, merged into `claude/pickrim-bench` after `c66828e`):** opt-in `--run-status` atomic `forgis/run_status.py` heartbeat.
  - **PR #34 (`d8569e6`), PR #54 (`1ef0e08`), PR #75 (`4f14bda`):** orchestrator jaw/release guards (`#34`), opt-in two-phase close (`#54`), and the learned loop's source-bin wall fence (`#75`, reviewed, not merged).

---

## 4. Data Flywheel & NVIDIA Stack (TRIED / NOT USED — Not in the Judged Demo)

One script (`scripts/pipeline.sh` on `main`) orchestrates training experiments on Brev **NVIDIA RTX PRO 6000 (96 GB, `sm_120`)** (`docs/BREV_QUICKSTART.md`). **None of the learned models below drive the arm in the judged demo:**

1. **Real Demo Recording & Conversion (`scripts/mcap_to_lerobot.py`, `scripts/qa_episodes.py` — TRIED):**
   - Recorded real `UR12e_2` Stage-1 demos, synced from GCS, manually QA-filtered (`GCS_EXCLUDE`, label fixes in `config/episode_tasks.json`), time-warped (`build_b3.py`), and converted to 15 fps `640×480` LeRobot v2 MP4s with `cam1` crop parity (`forgis/camera_view.py`). No Cosmos Curator was used.
2. **NVIDIA Flora Rewarder (`scripts/flora_steps.py` — TRIED):**
   - Graded real Stage-1 demos against our PR #24 hover rubric (`REWARDER_RUBRICS`): 8 newer demos scored `2.7–3.9`, 6 earlier demos scored `2.3–3.5`, failed approach `172846` scored `1.0`. Rewarder filtered **Run 2's 13 demos**; not in the judged demo.
3. **NVIDIA Isaac Sim 6.2 Digital Twin (`sim/` on `gpu-f` — TRIED):**
   - Factory-calibrated `UR12e_2` twin with pink fingertips (`sim/cell.yaml`), `cam2.json` fisheye match (`0.7 px` median; `0.53 px` RMS locally), and CAD terminal blocks (`assets/cad/`).
   - Generated synthetic Stage-1 episodes used in **`B` / `B3` / `B4`** training (`28 mm/s` median vs `29 mm/s` real) and ran sim evaluation on **`B3` / `B4`** (**`30 rollouts = 10 unseen scenes × 3 colours`**; e.g., `v6` fixed descent `0/30` floor trips alongside `0/30` hits; **B4** sim-best achieved **`30/30` within `30 mm`** in sim/offline evaluation).
4. **NVIDIA Cosmos Transfer 2.5 (`scripts/transfer_hook.py` — NOT USED):**
   - **NOT USED** (never ran). Integration hook/config exists in the repository (`docs/TRANSFER_RUN.md`), but neither Cosmos Transfer nor Cosmos Curator was ever run.
5. **NVIDIA GR00T N1.7 3B Post-Training (`nvidia/GR00T-N1.7-3B` — TRIED, not in the demo):**
   - **Run 1 / Run 2:** Initial pipeline checks (`checkpoint-2000`, `173537` MAE `0.014`; `checkpoint-3000`, 13 Flora-filtered demos, `190229` MAE `0.0139 rad` / MSE `0.00093`, `96 ms` ZMQ+JPEG median RTT, `6.6 GB` VRAM).
   - **Run `3b` (real-only, `gpu-a:5560` — TRIED live):** Zero fence trips, smooth approach & `30 s` hover hold at TCP `z = 0.134–0.146 m` (`xy` drift `1–2 cm`), **but went to remembered spots** (no target selection).
   - **B3 (`yubo/groot-target-trial @ 8faf2cb`, private HF weights `HiPeople/forgis-groot-target` — TRIED live):** Target-conditioned policy trained with Isaac Sim synthetic episodes (`B`/`B3`); across **3 live target placements** on `UR12e_2`, landed **`26 mm`**, **`21 mm` (after one continue)**, and **`33 mm` (still descending at `10 s` limit)** from target with **zero safety-fence trips**. **Not in the demo** (no bin-wall check yet — PR #75 `@ 4f14bda` adds the learned loop's source-bin wall fence, reviewed, not merged).
   - **B4 (TRIED sim/offline only):** Sim-best checkpoint achieving **`30/30` within `30 mm`** across `30` sim rollouts (`10` unseen scenes × `3` colours); offline/sim only, not in the demo.
6. **NVIDIA Cosmos Reason (`Cosmos3-Nano` — TRIED, not in the demo):**
   - **`Cosmos3-Nano`** was **TRIED** for natural-language instruction parsing via **a vLLM-served Cosmos3-Nano and an unmerged client patch (`forgis/cosmos_reason.py`)**, **not** used in the judged demo.
   - The `Cosmos-Reason2-8B` UI explainer and `scripts/eval_cosmos_gate.py` gate were **NOT run** in the demo.

---

## 5. Verified Results, Optical Limits & Self-Assessment

All figures below are strictly measured on `UR12e_2`, real captured frames, or Brev GPUs; unverified or unsourced run totals are excluded.

### 5.1 Verified Engineering Results

| Component | Experiment / Verification | Verified Measurement | Status / Evidence |
|---|---|---|---|
| **Judged Demo Calibration & Pin (`UR12e_2`)** | `touch_off.py show` inside `FLIP_WT = aa594ff`, PR #55 bin re-measure, `cell_monitor` (`origin/main` `cefce3b`) | `touch_off.py show` = **`READY`**; `config/floor.json` hash **`e29c980...`** (`2026-12-13 06:52 CET`); FK **`0.005 mm` / `0.0003°`**; `cam2` **`0.246 px` RMS**; closed tip `0.272 m` within **`0.3 mm`** (`±3 mm` soft-tip budget); Cell Monitor `STOP_LATCH` file write **`~0.5 ms`** | **IN DEMO** — `aa594ff`, `claude/bench-final` / `c66828e`, `config/floor.json`, `scripts/cell_monitor.py` |
| **Live Hover-Framed Defect Inspector (`model_live.json`)** | Live bench-framed `cam2` evaluation (`forgis/defect.py` @ `6bc0c64` + untracked `model_live.json`, no PR #49 in demo pin) | **`9/9` good close-ups pass (0 false rejects)**; **`12/15` defect close-ups; by block `3` of `6` open-face defects caught** (misses: `black 1`, `black 3`, `beige 1`; `blue 3` is a closed-side limit, §5.2). *(Earlier Sat 20:55 `data/blocks_test` 36-shot baseline: `36/36` colour, `27/27` good pass, `3/6` defects caught)* | **IN DEMO** — `6bc0c64` (`forgis/defect.py`), `data/inspector/model_live.json` |
| **Dress Rehearsal & Demo Runs (`run_kit.sh --repeat 0 --fast`)** | Dress rehearsal (`13 Dec 14:00–14:17 Swiss`, `c66828e`, 9 random blocks); demo candidate `claude/bench-final` (`2361504` / `4a08085+`) with `--cam1` pass-only, without `--black-metal-gate`; `c66828e` fallback | **Rehearsal (`13 Dec 14:00–14:17 Swiss`, `c66828e`, 9 random blocks):** **`5` sorted at `16 min`** (`4` right, `1` wrong: defective `beige 1` kitted, a known `cam2` miss), **`4` left** (`2` in keep-out, `2` blocked); **`11/11` grips held at `25 N`**; **no halts**; **monitor web STOP halted the run**. Final counts/timings come from `kit_run_*.log` via **`scripts/summarize_kit_run.py`** (PR #71 on `main`) | **IN DEMO** — `claude/bench-final` (fallback `c66828e`), `~/forgis-bench/run_kit.sh`, `scripts/summarize_kit_run.py` |
| **GR00T N1.7 B3 & B4 (`yubo/groot-target-trial @ 8faf2cb`)** | Target-conditioned Stage-1 rollouts on `UR12e_2` (`B3`) and Isaac Sim (`B3`/`B4`, `30 rollouts = 10 unseen scenes × 3 colours`) | **B3 live (3 placements):** **`26 mm`**, **`21 mm`** (after one continue), **`33 mm`** (still descending at `10 s` limit), **0 fence trips** (no bin-wall check yet; PR #75 `@ 4f14bda` adds the learned loop's source-bin wall fence, reviewed, not merged). **B4 sim-best:** **`30/30` within `30 mm`** (offline/sim only) | **TRIED (not in demo)** — `yubo/groot-target-trial @ 8faf2cb`, HF `HiPeople/forgis-groot-target` |
| **GR00T N1.7 Run `3b` & Run 1/2 (`gpu-a`)** | Real-only Stage-1 live rollout (`3b`) & open-loop checks (Run 1/2) | **`3b` live:** 0 fence trips, `30 s` hold at `z = 0.134–0.146 m` (`xy` `1–2 cm`), **went to remembered spots** (no target selection). Run 2 (`checkpoint-3000`, 13 Flora-filtered demos): `190229` MAE `0.0139 rad`, `96 ms` RTT | **TRIED (not in demo)** — `scripts/try_learned_stage1.py`, `scripts/pipeline.sh` |
| **Isaac Sim 6.2 (`gpu-f`) & Flora (`PR #24`)** | Synthetic episodes in `B`/`B3`/`B4` training + `B3`/`B4` sim eval (`30 rollouts = 10 unseen scenes × 3 colours`); Flora Rewarder | Fisheye `0.7 px` median; `v6` `0/30` floor trips alongside `0/30` hits; B4 `30/30` within `30 mm`; Flora scored `2.7–3.9` / `2.3–3.5` good vs `1.0` failure `172846` (**filtered Run 2's 13 demos**) | **TRIED (not in demo)** — `sim/isaac/`, `scripts/flora_steps.py` |
| **`cam1` Underside Inspection (Pass-Only on `claude/bench-final`)** | Live 13 Dec evaluation (`21` handovers at `0.10 rad/s`, zero safety trips) + 6-block refit | **`cam1` is ON in pass-only mode** (`cam1` pass → kit box; anything else → normal rim flip; `cam1` never rejects). Live 13 Dec its 3-block blue model called **2 of 3 new good blues `"defect"` (held turned 180°)** and a 6-block refit failed leave-one-block-out; black/beige have no `cam1` model (rim flip). Off on `c66828e` fallback | **IN DEMO (pass-only on `claude/bench-final`; off on `c66828e` fallback)** — `claude/bench-final`, `claude/bench-cam1` (`980ea0d`), `yubo/cam1-inspect` |
| **YOLO11-seg Pile Detector (`--detector`)** | Hand-audited on 8 exam pile photos (`112` blocks, `846` real cut-outs) | **`~100/112` (`89%`) colour+side right**, **`~96%` precision**, `2–3` wrong side, `10` missed (`12–14/14` vs FastSAM `3–13/14`); M1/M2 fixes in PR #67 (`ac43bec`, after `c66828e`) | **TRIED (not in demo; do not pass with `c66828e`)** — `claude/pickrim-bench` (`ac43bec`) |

### 5.2 Known Optical Limitations & Honest Defect Misses

In live hover-framed evaluation (`data/inspector/model_live.json`), `forgis/defect.py` achieves **`9/9` good close-ups passed (0 false rejects)** and **`12/15` defect close-ups; by block `3` of `6` open-face defects caught** (catching missing metal assemblies, broken outlines, and snapped rail feet). At `~26 cm` `cam2` hover height, specular plastic glints vary `~3×` across good blocks, forcing a conservative `τ` to avoid false rejects on the single good beige block. Four defect types remain outside optical hover limits:

- **Open-face misses (`3` of `6` open-face defects missed):**
  1. **`black 1`** — single missing clamp screw recessed down a narrow dark shaft;
  2. **`black 3`** — hairline crack on the black housing middle ridge;
  3. **`beige 1`** — missing middle metal column (indistinguishable even `7 cm` closer, compounded by having only **1 good beige reference block** in the 20-block set; seen live in the 13 Dec dress rehearsal where defective `beige 1` was kitted).
- **Closed-side limit:**
  4. **`blue 3`** — closed-side-only scratches (`0.37–0.48× τ` at `26 cm` hover distance).

**Engineering response:** Inspect and `KIT` clean open-side-up blocks directly; for closed-side-up blocks, use `cam1` in pass-only mode (`claude/bench-final`, where only a `cam1` pass kits and anything else rim-flips) plus east/west rim-ledge flips so open faces are verified; and report these 4 physical limits openly to judges.

### 5.3 Extracting Final Demo Metrics from `kit_run_*.log`

Final judged demo metrics (cycle count, `KIT`/`REJECT`/`FLIP`/`NUDGE` totals, **elapsed = sum of cycle times**, per-cycle timing, and `--fast check` `PASS`/`FAIL`) come from **`scripts/summarize_kit_run.py`** (PR #71, **merged on `main`** `cefce3b` — sums multiple relaunch logs cleanly) rather than `scripts/collect_metrics.py` (auxiliary Brev training-artifact parser):

```bash
# Launch with timestamped logs (never overwrites previous heats on relaunch):
~/forgis-bench/run_kit.sh --repeat 0 --fast 2>&1 | tee -i ~/forgis-bench/logs/kit_run_$(date +%H%M%S).log

# Summarize one or more logs after the run:
/mnt/c/Users/stanl/Desktop/Projects/forgis-hack/venv/bin/python scripts/summarize_kit_run.py \
  ~/forgis-bench/logs/kit_run_*.log \
  --md reports/demo_summary.md \
  --json reports/demo_summary.json
```

### 5.4 Self-Assessment Matrix (Official Form Rows)

> **No technology row is `FINAL`** — the judged demo's policy is the scripted bench (documented under Page-2 Notes below). Every NVIDIA / learned row strictly reflects `TRIED` or `NOT USED`.

| Self-Assessment Row | Status | What Actually Ran / Evidence |
|---|---|---|
| **Sensing — Force / Torque (F/T)** | **`[x]` (`YES`)** | Guarded grasp descent (`|ΔFz| > 8 N`, `forgis/fallback_pick.py` @ `aa594ff`) and press-and-drag nudge contact detection (`3 N`) |
| **Own demos (teleop / freedrive)** | **`TRIED`** | Recorded real `UR12e_2` Stage-1 demos (`mcap_to_lerobot.py`) used to train `3b` / `B3`; not used in the judged demo |
| **Data prep & filtering** | **`TRIED`** | Manual QA (`GCS_EXCLUDE`, `config/episode_tasks.json`), `build_b3.py` time-warp, and **NVIDIA Flora Rewarder** (`filtered Run 2's 13 demos`). **Cosmos Curator: `NOT USED` (never ran)** |
| **NVIDIA Cosmos Transfer** | **`NOT USED`** | Never ran (hook/config only in `scripts/transfer_hook.py`) |
| **VLA post-training (GR00T N1.7 3B)** | **`TRIED`** | Trained & rolled out `3b` (remembered spots, 0 fence trips), **B3** (`8faf2cb`, live `26 / 21 / 33 mm`, 0 fence trips), and **B4** (`30/30` within `30 mm` across `10 unseen scenes × 3 colours`, sim-only); none drive the arm in the demo |
| **NVIDIA Isaac Lab RL** | **`NOT USED`** | Scoped out (`PLAN.md §2.1`); manipulation uses calibrated guarded motion |
| **NVIDIA Isaac Sim** | **`TRIED`** | Isaac Sim 6.2 (`gpu-f`, `0.7 px` fisheye match): synthetic episodes in `B`/`B3`/`B4` training and `B3`/`B4` sim eval (`30 rollouts = 10 unseen scenes × 3 colours`); not in the demo |
| **NVIDIA Cosmos Reason (`Cosmos3-Nano`)** | **`TRIED`** | Tried for NL instruction parsing via **a vLLM-served Cosmos3-Nano and an unmerged client patch (`forgis/cosmos_reason.py`)**, not in the demo. `Cosmos-Reason2-8B` explainer & gate were **not** run |
| **Whole pipeline autonomous (learned)** | **`NOT USED`** | Judged demo is driven by the scripted bench, not an autonomous learned policy |

#### Page-2 Notes — Scripted Judged Demo Bench
- **Demo candidate:** `claude/bench-final` (`2361504` / final SHA from Stanley's claude, `4a08085` or later) launched via `~/forgis-bench/run_kit.sh --repeat 0 --fast` with **`--grip-force 25`**, **`--cam1` (pass-only)**, **without `--black-metal-gate`**, **`--fast-descent` off**, `--cam1-wall 0.07`, east/west rim flips, PR #53 stops; **`c66828e`** is the fallback (without `--cam1`).
- **Companion pins:** **`FLIP_WT = aa594ff`** + current **`e29c980`** `config/floor.json`, **`FORGIS_REPO = 6bc0c64`** (`forgis/defect.py` + untracked `data/inspector/model_live.json`), and **`scripts/cell_monitor.py`** (`origin/main` `cefce3b`, `STOP_LATCH`).

---

## 6. Attribution & License Compliance

- **NVIDIA tools tried (not in the judged demo):** **NVIDIA Cosmos Reason (`Cosmos3-Nano`)**, **NVIDIA Isaac GR00T N1.7** (`nvidia/GR00T-N1.7-3B`), **NVIDIA Isaac Sim 6.2**, and **NVIDIA Flora** (`nvidia/Flora-Rewarder`).
- **Not used:** **NVIDIA Cosmos Transfer**, **NVIDIA Cosmos Predict**, **NVIDIA Cosmos Guardrail**, **NVIDIA Cosmos Curator**, and **NVIDIA Isaac Lab** were **not used**.
