# Pitch-Slide Outline — Autonomous Switchgear Kitting (`UR12e_2`)

**Forgis × NVIDIA Physical AI Hackathon — Challenge 3 (Switchgear Kitting)**  
*Built on NVIDIA Cosmos · NVIDIA GR00T N1.7 · NVIDIA Flora · NVIDIA Isaac Sim*  
*Companion documents: [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) (live operator procedures) · [../PIPELINE.md](../PIPELINE.md) (engineering & flywheel specification).*

---

## Slide 1 — The Challenge & Real-World Stakes
**Title:** Autonomous Switchgear Kitting with Zero-Leak Quality Inspection (`UR12e_2`)

- **Task (Challenge 3):** Take a natural-language kit order (e.g. `"2 blue, 2 black, 1 beige"`, mapping `grey`/`gray`/`cream`/`white`/`ivory` → `beige`), pick intact DIN-rail terminal blocks (RS PRO 878-7496 & Wieland WTN 4) from a jumbled source bin into the kit tray, and reject defective blocks — including handling extreme scarcity (**1 good beige block** in the 20-block set).
- **Why pure end-to-end VLA is insufficient on real switchgear:**
  - At `640×480` policy resolution, 2–3 mm screw, clamp, and rail-foot defects are invisible.
  - A VLA cannot guarantee deterministic 5-block kit counting or recall-biased fail-closed rejection.
- **Our Thesis:** Combine **learned visuomotor approach** (NVIDIA GR00T N1.7 + Flora + Isaac Sim) with **out-of-VLA calibrated inspection**, **deterministic task accounting**, and **fail-closed hardware safety fences**.

---

## Slide 2 — Two-Stage Hybrid Architecture
**Title:** Decoupling Learned Approach from Recall-Biased Inspection & Calibrated Manipulation

```mermaid
flowchart LR
    UI["Natural-Language Order (Operator UI and /present)"] --> KS["KitStateManager (Deterministic Quota and Gate)"]
    FS["Jetson Frame Server (~118 ms/frame, 640x480)"] --> S1["Stage 1: Approach and Hover (GR00T N1.7 run 3b or Scripted)"]
    KS --> S1
    S1 --> FK["Pre-Servo FK Fence (forgis/fk.py + 5 mm Floor)"]
    FK --> INSP["Hover Close-Up Inspection (forgis/defect.py + Cosmos Reason 2)"]
    INSP --> GATE{"KIT / REJECT / RIM-FLIP / SKIP"}
    GATE --> S2["Stage 2: Calibrated Pick and Place (FallbackPolicyRunner + 58 mm Height-Aware Wall Check)"]
    S2 --> VER["3-State cam2 Held/Empty Verifier + Rim-Ledge Flip"] --> KS
```

- **Fast camera transport:** Read-only ROS 2 Jetson frame server (`scripts/jetson_frame_server.py`) cuts dual-camera fetch from **`3–6.6 s`** gateway polling down to **`~118 ms/frame`**.
- **Stage 1 (Learned / Hybrid):** **NVIDIA GR00T N1.7** (`nvidia/GR00T-N1.7-3B`, real-only `run 3b` on `gpu-a:5560`) + **Isaac Sim 6.2** (`v5`/`v6`) synthetic pipeline evidence + **NVIDIA Flora** hover-rubric data filtering.
- **Out-of-VLA Inspection & Accounting:** Local defect inspector (`forgis/defect.py`, `model_live.json`), deterministic `KitStateManager`, and **NVIDIA Cosmos Reason 2** explainer (vote strictly gated by `PLAN.md §5.3`).
- **Stage 2 (Calibrated Deterministic):** `FallbackPolicyRunner` + `pickrim_bench.py` with **height-aware sloped bin-wall check** (measured `58 mm` 2F-140 outer-finger reach), **3-state `cam2` held/empty verifier**, and **rim-ledge flip** for closed-side-up blocks.
- **Dual Operator & Judge UX:** Operator Console (`/`), read-only 1920×1080 Judge Presenter View (`/present`), and Cell Monitor (`:8090`).

*(Visual suggestion: split slide — architecture diagram on left, live `/present` + Cell Monitor screenshot on right.)*

---

## Slide 3 — Live Physical Kitting Results on `UR12e_2`
**Title:** End-to-End Physical Execution: Reliable Grips, Live Beige Rim-Flip, 90.5% Bin Coverage

- **Live kit run reliability (`UR12e_2`):**
  - 2nd live kit run achieved **7/7 long grips held** — **`kit 5 / reject 1 / flip 1`**, **zero crashes**.
- **Live rim-ledge flip breakthrough:**
  - **First live beige rim-ledge flip succeeded** immediately after PR #55 re-measured the grey source bin (`x = 0.1004` rim reference; bin had drifted `~1 cm` west during overnight testing).
  - Closed-side-up blocks are lifted to the bin rim edge and tipped cleanly back into the flat-pick zone to expose the open face (screws/clamps/busbar) for verification.
- **Bin workspace coverage (height-aware wall check + nudges):**
  - Replacing the conservative floor-level wall box (`64 mm`) with a **height-aware sloped bin-wall check** (measured **`0.058 m`** 2F-140 outer-finger reach against `config/floor.json` sloped walls) plus press-and-drag wall nudges raises pickable coverage to **90.5% of bin poses** (vs **44.3%** long grip, **47.9%** short grip, **63.7%** either without nudges).

*(Visual suggestion: 3-panel photo strip — `survey_*.jpg` green/red/orange wall-clearance overlay, live beige rim-ledge flip sequence, completed 5-block green kit tray.)*

---

## Slide 4 — Learned Stage 1 (GR00T N1.7) & Sim-to-Real Pipeline Evidence
**Title:** Learned Approach & Hover on Real Hardware + End-to-End NVIDIA Data Flywheel

- **Live GR00T N1.7 Stage 1 (`run 3b`, real-only on `gpu-a:5560`):**
  - **Zero safety-fence trips** on live `UR12e_2` rollouts; smoothly flies over the source bin and holds steadily at **TCP `z = 0.134–0.146 m` for `30 s`** (`xy` drift within **`1–2 cm`**, **no floor dive**).
  - **Honest scope — approach & hover learned, NOT target selection:** the policy shows **no prompt grounding** offline or live (it flies to the same middle-east area regardless of block scatter). That is why the deterministic detector selects the target, motivating Yubo's **`prepos` target-selection handoff**.
- **NVIDIA Physical-AI Data Flywheel (`scripts/pipeline.sh`):**
  - **NVIDIA Flora Rewarder** (PR #24 Stage-1 hover rubric): automatically separates clean Stage-1 demos (`2.7–3.9` new, `2.3–3.5` earlier) from failed approaches (`172846` rejected at `1.0`).
  - **NVIDIA Isaac Sim 6.2 (`v5`/`v6`, `gpu-f`):** factory-calibrated `UR12e_2` digital twin (`cam2.json` fisheye match `0.7 px` median); **`v6` fixed descent (`0/30` floor trips alongside `0/30` hits)** — presented strictly as **end-to-end sim-to-real pipeline proof** (CAD twin → fisheye → LeRobot v2 → GR00T training → collision-free descent, zero real arm time), **not** as positive accuracy evidence.
  - **NVIDIA Cosmos Transfer 2.5:** integrated as cached step 4 (`edge/distilled`, 6 lighting prompts, **safety guardrails kept ON** per NVIDIA Open Model License §2.1).

*(Visual suggestion: live `run 3b` `z`-trajectory stability plot showing 30 s hold at 0.134–0.146 m + Isaac Sim `v6` vs real `cam2` side-by-side overlay.)*

---

## Slide 5 — Defect Inspection: Live Accuracy & Honest Physical Boundaries
**Title:** Recall-Biased Quality Gate — Zero False Rejects in Live Hover Framing

- **Live hover-framed evaluation (`data/inspector/model_live.json`):**
  - **`9/9` good blocks passed (0 false rejects)** — critical for preserving the single good beige block.
  - **`12/15` defects caught** in live hover framing (missing metal, broken outlines/rail feet) alongside **3 named optical/sample-size misses**:
    1. `black defect 1` — single missing clamp screw recessed down a dark shaft;
    2. `black defect 3` — hairline crack on the black housing ridge;
    3. `beige defect 1` — missing middle metal column (indistinguishable even **`7 cm` closer**, compounded by only 1 good beige reference block).
- **Design response (transparent engineering, `PLAN.md §7.5`):**
  - Inspect & `KIT` clean open-side-up blocks directly (saving `~1.5–2 min/kit`), rim-flip closed-side-up blocks so every kitted block's open face is verified, and keep **Cosmos Reason 2** as a human-readable UI explainer unless it clears `scripts/eval_cosmos_gate.py`'s zero-false-reject gate.

*(Visual suggestion: side-by-side `cam2` close-ups — caught missing metal & snapped foot vs the 3 honest optical-limit misses.)*

---

## Slide 6 — Robotics Safety Engineering & Verification
**Title:** Built Like a Production Cell, Not a One-Shot Hackathon Script

- **Exact Tool & Surface Metrology (`forgis/tool.py`, `config/floor.json`):**
  - Pink fingertips (`0.272 m` from flange = **`32 mm` below TCP**, verified within **`0.3 mm`**) enforced everywhere with **`5 mm` floor clearance** (`min_floor_clearance_m`) and **`0.005 mm` max FK accuracy** (`forgis/fk.py`).
  - Bin re-measurement hash verification (`git hash-object config/floor.json == e29c980...`, `touch_off.py show = READY`) catches accidental table/bin bumps before motion.
- **3D & Vision Collision/Drop Guards:**
  - **Height-aware sloped bin-wall model** (measured `58 mm` 2F-140 outer-finger reach against sloped `config/floor.json` walls) + **`cam1` phone-scan keep-out capsules**.
  - **3-state `cam2` held/empty verifier:** distinguishes *held*, *hooked on pink tip*, and *genuinely empty* — blocking wide-open whenever a block is still held or hooked (`STILL STUCK` halts cleanly).
- **Fail-Closed Transport & Hardware-Grade Stops:**
  - **`ResilientCell` (PR #50):** rides out brief `< 5 s` Wi-Fi read hiccups, fails closed on unanswered moves (`allow_unanswered_move_resume=False`) and outages `≥ 5 s`, never retries servo streams.
  - **Cell Monitor STOP latch (`~/.forgis/stop_latch`, PR #53):** latches `RunAborted` within `≤ 50 ms` *before* `cell.stop()` so a bench between moves can never resume unattended.
- **Verification Rigor:** **440+ automated stub & real-frame regression tests** (including full sweeps across hundreds of real `UR12e_2` empty, held, hooked, and survey frames).

*(Visual suggestion: 4-box safety stack graphic + test count badge `440+ tests passing`.)*

---

## Slide 7 — Live Demo & Closing Takeaway
**Title:** Live `UR12e_2` Demonstration

- **What you will see live:**
  1. Natural-language kit order entered in Operator Console (`/`), mirrored on the read-only Judge View (`/present`) alongside Cell Monitor (`:8090`).
  2. Autonomous picking, live defect rejection, closed-side-up **rim-ledge flip**, and exact 5-block kit completion on `UR12e_2`.
  3. Standalone **GR00T N1.7 `run 3b`** learned approach & hover stability showcase (`scripts/try_learned_stage1.py`, zero fence trips, `~118 ms` Jetson frame server).
- **Takeaway:** Real-world physical AI succeeds when foundation policies (**GR00T N1.7**, **Flora**, **Isaac Sim**, **Cosmos**) are paired with honest optical metrology, fail-closed kinematics fences, and deterministic quality accounting.

---

*Built on NVIDIA Cosmos · Powered by NVIDIA Isaac GR00T N1.7, NVIDIA Flora, NVIDIA Cosmos Reason 2, NVIDIA Cosmos Transfer 2.5, and NVIDIA Isaac Sim.*
