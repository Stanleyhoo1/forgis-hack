# Pitch-Slide Outline — Autonomous Switchgear Kitting (`UR12e_2`)

**Forgis × NVIDIA Physical AI Hackathon — Challenge 3 (Switchgear Kitting)**  
*Judged demo: scripted, calibrated bench. Tried: GR00T N1.7 (3b, B3), Isaac Sim, Cosmos Reason (Cosmos3-Nano), Flora. Not used: Cosmos Transfer, Isaac Lab.*  
*Companion documents: [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) (live operator procedures) · [../PIPELINE.md](../PIPELINE.md) (engineering & flywheel specification).*

---

## Slide 1 — The Challenge & Real-World Stakes
**Title:** Autonomous Switchgear Kitting — Recall-Biased Inspection, Known Misses Listed (`UR12e_2`)

- **Task (Challenge 3, `≤10 min` judged slot):** Pick intact DIN-rail terminal blocks (RS PRO 878-7496 blue/black & Wieland WTN 4 beige) from a jumbled source bin into a kit tray while rejecting defective blocks — including extreme scarcity (**1 good beige block** in the 20-block set) and strict hands-off rules (touching parts during a judged run disqualifies).
- **What our judged demo runs:** `run_kit.sh --repeat 0 --fast` on the demo candidate **`claude/bench-final`** (`2361504` / final SHA `4a08085` or later) **with `--cam1`** (pass-only mode), **`--grip-force 25`**, **`--fast-descent` off**, **without `--black-metal-gate`**, and `--colour any` (**`c66828e`** is the fallback without `--cam1`; `FLIP_WT = aa594ff` + `floor.json` `e29c980`; `defect.py` at `6bc0c64` + `model_live.json`) — **kits intact blocks and rejects defects until the bin is empty, only blocks it can't reach are left (`cam1` keep-out band, or 3 failed cycles in a row), or it is stopped** (**no natural-language order and no 5-block quota in the judged demo**).
- **Why pure end-to-end VLA is insufficient on real switchgear:**
  - At `640×480` policy resolution, 2–3 mm clamp-screw, crack, and rail-foot defects are hard to resolve reliably.
  - Real kitting demands recall-biased close-up inspection, explicit closed-side handling, and hard-fenced workspace/floor/wall safety.
- **Our Thesis:** Run a **scripted, calibrated kitting bench** with **out-of-VLA close-up inspection** and **layered fail-closed safety** for the judged live demo, while documenting honest live/sim trials of **GR00T N1.7 (3b, B3)**, **Isaac Sim**, **Cosmos Reason (`Cosmos3-Nano`)**, and **Flora** (**Cosmos Transfer** and **Isaac Lab** not used).

---

## Slide 2 — Architecture: Judged Bench & NVIDIA Models Tried
**Title:** Scripted Calibrated Bench in the Demo + Separate Learned Trials

```mermaid
flowchart LR
    subgraph DEMO["Judged Demo (claude/bench-final with --cam1, fallback c66828e; FLIP_WT aa594ff)"]
        direction LR
        SURV["Overhead Survey (cell.image)"] --> PLAN["Plan and Wall Nudge (--outer-reach 0.045, 7 cm cam1 keep-out)"]
        PLAN --> INSP["Hover Inspect (defect.py at 6bc0c64 + model_live.json)"]
        INSP --> GRIP["Force-Limited Grip (--grip-force 25)"]
        GRIP --> ROUTE{"Route Decision"}
        ROUTE -->|"intact open"| KIT["Place in Kit Tray"]
        ROUTE -->|"defect / borderline"| REJ["Place in Reject Box"]
        ROUTE -->|"closed-side-up"| CAM1["cam1 Pass-Only Check (never rejects)"]
        CAM1 -->|"pass"| KIT
        CAM1 -->|"anything else"| FLIP["Rim-Ledge Flip (east, west if east is occupied)"]
        KIT --> JAWS["Jaws Empty Check"]
        REJ --> JAWS
        FLIP --> JAWS
        JAWS --> SURV
    end

    MON["Cell Monitor :8090 (STOP latch written in ~0.5 ms, before cell.stop)"] -. "STOP latch + 0.5 s watcher" .-> DEMO

    subgraph TRIED["Tried, Not in the Demo"]
        direction TB
        GR["GR00T N1.7 (3b hover, B3 target-conditioned live, B4 sim)"]
        IS["Isaac Sim (B/B3/B4 training episodes, 30 sim rollouts)"]
        CR["Cosmos Reason (Cosmos3-Nano instruction parsing)"]
        FL["Flora (Stage-1 demo rubric scoring)"]
    end
```

- **Judged demo stack (`run_kit.sh --repeat 0 --fast`):**
  - Pinned detached worktree launcher (`~/forgis-bench/run_kit.sh`, zero `/tmp` dependency, **pinned commits; the launcher refuses edits to `pickrim_bench.py`**).
  - Demo candidate: **`claude/bench-final`** (`2361504` / final SHA `4a08085` or later) **with `--cam1`** (pass-only) and **without `--black-metal-gate`** (`--grip-force 25`, `--fast`, `--fast-descent` off, `--colour any`); **`c66828e`** is the fallback (without `--cam1`). Both run with `FLIP_WT = aa594ff` + `config/floor.json` hash `e29c980...` and `defect.py` at `6bc0c64` + `model_live.json`.
  - The bench fetches camera frames via **`cell.image()`** (`0.3–6.6 s` gateway transport); the Jetson frame server (`~118 ms/frame`, `scripts/jetson_frame_server.py`) is on `main` for learned Stage 1 trials and optional monitor `--frame-server-url`.
- **Cell Monitor (`:8090`, `main` PR #59/#60):** runs beside the bench with **`STOP` latch written in `~0.5 ms`, before `cell.stop()`**.
- **Tried, not in the demo:** **GR00T N1.7 (`3b`, `B3`, `B4` sim)**, **Isaac Sim**, **Cosmos Reason (`Cosmos3-Nano`)**, and **Flora**. **Not used:** **Cosmos Transfer** and **Isaac Lab**.

*(Visual suggestion: split slide — Mermaid bench cycle + "Tried, not in the demo" box on left, Cell Monitor `:8090` screenshot on right.)*

---

## Slide 3 — Live Physical Kitting Bench, Dress Rehearsal & Timing (`UR12e_2`)
**Title:** Reproducible Pinned Bench Execution & Dress Rehearsal (`≤10 min` Judged Slot)

- **Reproducible demo launcher (`~/forgis-bench/run_kit.sh --repeat 0 --fast`):**
  - Runs from **pinned commits; the launcher refuses edits to `pickrim_bench.py`** (detached worktree, zero `/tmp` dependency):
    - Demo candidate: **`claude/bench-final`** (`2361504` / final SHA `4a08085` or later) **with `--cam1`** (pass-only) and **without `--black-metal-gate`** (`--fast`, `--grip-force 25`, `--fast-descent` off, `--colour any`); **`c66828e`** is the fallback (no `--cam1`)
    - Flip/kinematics worktree: `FLIP_WT = aa594ff` + `config/floor.json` hash `e29c980...` (source-bin rim top **`z = 0.1008 m`**)
    - Inspector: `FORGIS_REPO = 6bc0c64` (`defect.py` + untracked `model_live.json`)
- **Dress rehearsal (13 Dec `14:00–14:17` Swiss, `c66828e`, 9 random blocks):**
  - **5 sorted at `16 min`** — **4 right / 1 wrong** (defective `beige 1` kitted, a known `cam2` miss), **4 left** (2 in the `cam1` keep-out band, 2 blocked); **`11/11` grips held at `25 N`**; **no halts**; Cell Monitor web STOP halted the run cleanly.
  - Because the **judged slot is `≤10 min`**, the bench runs `--fast` (`0.15 m/s` free-space `move_l` `≥ 3 cm` above rims, `0.25 rad/s` `move_j`, contact moves unchanged; `--fast-descent` off, `--grip-force 25`) and passes closed-side-up blue blocks via `cam1` pass-only without an extra flip cycle.
- **Wall clearance, nudges & rim flips:**
  - Bench uses **`--outer-reach 0.045`** (`45 mm`) with sloped bin-wall checks and press-and-drag wall nudges; closed-side-up blocks that do not pass `cam1` flip on the **east wall (west wall fallback if east is occupied)**.
- **Timing & run reporting:**
  - The bench **kits intact blocks and rejects defects until the bin is empty, only blocks it can't reach are left (`cam1` keep-out band, or 3 failed cycles in a row), or it is stopped**.
  - Live run elapsed time (**sum of cycle times**) and blocks boxed/rejected are summarized directly from timestamped **`kit_run_*.log`** files via **`scripts/summarize_kit_run.py`** (PR `#71`, **merged on `main`**).

*(Visual suggestion: 3-panel strip — `run_kit.sh` startup pin banner + dress-rehearsal `13 Dec 14:00–14:17` ledger + `summarize_kit_run.py` output table.)*

---

## Slide 4 — Perception: Defect Inspection, `cam1` Pass-Only & Opt-In Pile Detector
**Title:** Recall-Biased Close-Up Inspection & Honest Optical Boundaries

- **`cam2` hover close-up defect inspector (in the demo: `defect.py` at `6bc0c64` + `model_live.json`):**
  - **`9/9` good close-ups pass (0 false rejects)** — protecting the single good beige block.
  - **Defect exam:** **`12/15` defect close-ups; by block 3 of 6 open-face defects caught.**
  - **Documented misses (transparent engineering):**
    1. `black 1` — single missing clamp screw recessed down a dark shaft (open-face miss);
    2. `black 3` — hairline crack on the black housing middle ridge (open-face miss);
    3. `beige 1` — missing middle metal column, indistinguishable even `7 cm` closer and compounded by only 1 good beige reference (open-face miss — the 1 wrong kit in the 13 Dec dress rehearsal);
    4. `blue 3` — scratches on the closed face (**closed-side limit**, not an open-face miss).
- **`cam1` `0.20 m` underside inspection (ON in `claude/bench-final` candidate via `--cam1`; off in `c66828e` fallback):**
  - **`cam1` runs in pass-only mode: a `cam1` pass sends a closed-side-up block straight to the kit box; anything else gets the normal rim flip, so `cam1` never rejects.**
  - **Why pass-only:** Live (`21` handovers at `0.10 rad/s`, zero safety trips), its 3-block blue model called **2 of 3 new good blues `"defect"`** (held turned `180°`), which is why it may only kit.
  - **Black and beige:** black (`cam1` auto-exposure brightness `14..27`) and beige (lacks same-face good shots) have no `cam1` model (`no_model`) and fall back to the normal rim flip (east, west if east is occupied).
- **Opt-in YOLO11-seg overhead pile detector (`--detector`, NOT enabled in the judged demo):**
  - Trained on copy-paste piles of **`846` real block cut-outs** (`6` colour × side classes).
  - **Hand-audited exam (`8` pile photos / `112` blocks):** **`~100/112` (`89%`) colour+side right**, **`~96%` precision**, `2–3` wrong side, `10` missed; detects **`12–14/14`** blocks per pile vs **`3–13/14`** with FastSAM + colour rules. Kept off in the judged demo; close-ups always keep FastSAM.
- **Cosmos Reason (`Cosmos3-Nano`):** **TRIED** separately for natural-language instruction parsing, **not in the demo**. **Cosmos Transfer:** **NOT USED**.

*(Visual suggestion: 3-column visual — `cam2` close-up defect catch vs 3 open-face misses + `blue 3` closed-side limit, `cam1` pass-only route diagram, and YOLO11-seg pile overlay.)*

---

## Slide 5 — Learned Stage 1 (GR00T N1.7) & NVIDIA Trials (`TRIED`, Not in Demo)
**Title:** Honest Visuomotor Learning on Real Hardware & Isaac Sim Pipeline Evidence

- **GR00T N1.7 — `B3` target-conditioned live trial (`TRIED`, `yubo/groot-target-trial @ 8faf2cb`, private HF `HiPeople/forgis-groot-target`):**
  - **3 live placements on `UR12e_2`:** **`26 mm`**, **`21 mm` after one continue**, and **`33 mm` still descending at the `10 s` limit**, with **zero safety-fence trips**.
  - **Not in the demo:** lacks a source-bin wall fence in the learned loop (**PR `#75`** is the learned-loop source-bin wall fence — reviewed, not merged).
- **GR00T N1.7 — `B4` sim-best (`TRIED`, offline/sim only):**
  - **`30/30` rollouts within `30 mm`** (`10 unseen scenes × 3 colours`).
- **GR00T N1.7 — `run 3b` real-only hover trial (`TRIED`, `gpu-a:5560`):**
  - **Zero safety-fence trips** on live `UR12e_2`; smoothly flies over the source bin and holds steadily at **TCP `z = 0.134–0.146 m` for `30 s`** (`xy` drift within **`1–2 cm`**, **no floor dive**).
  - **Honest scope (`3b` only):** `run 3b` learned approach & hover over remembered spots (**no target selection** on `3b`), which directly motivated `B3`'s target-conditioned training.
- **Isaac Sim (`TRIED`, not in the demo):**
  - Calibrated `UR12e_2` digital twin (`0.7 px` median fisheye match to `cam2.json`, `28 mm/s` vs `29 mm/s` velocity match), providing synthetic episodes in **`B` / `B3` / `B4` training** and **`B3` / `B4` sim eval (`30 rollouts = 10 unseen scenes × 3 colours`)** (`B4` `30/30` within `30 mm`; earlier `v6` fixed descent `0/30` floor trips alongside `0/30` hits — strictly sim-to-real pipeline evidence).
- **NVIDIA Flora (`TRIED`, not in the demo):** Stage-1 hover rubric separated clean demos (`2.7–3.9`) from failed approach `172846` (`1.0`); did not gate the judged bench.
- **Not used:** **Cosmos Transfer** and **Isaac Lab**.

*(Visual suggestion: B3 3-placement accuracy graphic (`26 mm` / `21 mm` after one continue / `33 mm` still descending at 10 s limit, 0 fence trips, labelled `TRIED`) alongside `run 3b` 30 s hold plot and Isaac Sim synthetic frame.)*

---

## Slide 6 — Defense-in-Depth Safety Architecture
**Title:** Clear Separation — What Protects the Demo vs What Was Reviewed Outside the Demo Pin

### Protects the Demo (`claude/bench-final` candidate / `c66828e` fallback + `FLIP_WT = aa594ff` + `main` Cell Monitor)
- **Metrology & calibration (`FLIP_WT = aa594ff` + `floor.json` `e29c980...`):**
  - Pink fingertips calibrated to **`0.3 mm` by touch-off; `±3 mm` soft-tip budget**, **`5 mm` floor clearance**, **FK agrees with the controller's `tcp_pose` to `0.005 mm`**, source-bin rim top **`z = 0.1008 m`**, verified before runs via `touch_off.py show` inside `FLIP_WT`.
- **Force/torque (F/T) sensing & contact limits:**
  - Guarded descent halts on **`8 N`** vertical F/T contact (`|ΔFz| > 8 N`); press-and-drag wall nudges detect contact at **`3 N`**.
- **Workspace, floor, wall & `cam1` keep-out guards:**
  - Every `move_l` passes **workspace and floor checks**.
  - In-bin moves also pass **bin-wall checks (`--outer-reach 0.045`)** and **`7 cm` `cam1` near-wall keep-out** (`--cam1-wall 0.07`, default ON, disabling near-wall knock-offs; rim flips use east wall with west fallback if east is occupied).
- **Stops, watcher & Wi-Fi handling (bench + `:8090` monitor):**
  - **`RunAborted(BaseException)`** immediately ends the run on Stop / E-stop / protective stop / lost cell / `StuckBlock` / lost block.
  - **`STOP` latch** (`~/.forgis/stop_latch` / `FORGIS_STOP_LATCH`) is **written in `~0.5 ms`, before `cell.stop()`** by Cell Monitor `:8090`, and checked in the bench before every arm/gripper command and by a **`0.5 s` watcher**.
  - Bench `ResilientCell` rides out connection drops up to **`180 s`** and resumes an unanswered move or gripper command **only if the arm is still and `'ready'`**.
- **Pinned execution & human E-stop:**
  - `~/forgis-bench/run_kit.sh` runs **pinned commits; the launcher refuses edits to `pickrim_bench.py`**, and a dedicated operator stands at the physical hardware **e-stop** throughout every live run (no hand intervention during a judged run).

### Reviewed, Not in the Demo
- **PR #50** (standalone `forgis/resilient_cell.py` with `allow_unanswered_move_resume=False` and active in-flight STOP watcher — open, not in the demo pin).
- **PR #62** (Cell Monitor follow-up interlocks & targeted in-flight follow-up stops — open, not in the demo pin).
- **PR #68** (learned Stage-1 streaming-hold & STOP-latch guards — open, not in the demo pin).
- **PR #34** (orchestrator servo items and 1,354-frame verified jaw guard — open, not in the demo pins).
- **PR #75** (learned-loop source-bin wall fence — reviewed, not merged).
- **PR #66** (`--run-status` atomic heartbeat — not in `c66828e`).
- **PR #56** (`forgis/fk.py` `cam1` keep-out capsules on `main`, **off by default; opt in via `FORGIS_FENCE_KEEP_OUT=1`** — absent from `aa594ff`).

*(Visual suggestion: 2-column shield graphic — left column "Protects the Demo" [Metrology + 8 N/3 N F/T -> Workspace/Floor/Wall/7 cm Keep-Out -> STOP latch written in ~0.5 ms + 0.5 s Watcher -> Hardware E-Stop], right column "Reviewed, Not in the Demo" [PR #50, #62, #68, #34, #75, #66, #56].)*

---

## Slide 7 — Live Demo & Closing Takeaway
**Title:** Live `UR12e_2` Demonstration (`≤10 min` Judged Slot)

- **What you will see live:**
  1. **Cell Monitor (`:8090`) + live bench log** side-by-side while **`run_kit.sh --repeat 0 --fast`** (`claude/bench-final` with `--cam1` pass-only, fallback `c66828e`) drives `UR12e_2` — **kits intact blocks and rejects defects until the bin is empty, only blocks it can't reach are left (`cam1` keep-out band, or 3 failed cycles in a row), or it is stopped** (overhead survey, wall nudges, close-up defect rejection, `cam1` pass-only or east/west rim-ledge flips, and jaw checks; zero hand contact during the run).
  2. **Recorded `B3` clip labelled `TRIED`** showing target-conditioned **GR00T N1.7** live placements on `UR12e_2` (`26 mm` / `21 mm` after one continue / `33 mm` still descending at the `10 s` limit, zero fence trips; not driving the judged demo).
  3. Final run numbers (**sum of cycle times** and blocks boxed/rejected) summarized directly from **`kit_run_*.log`** via **`scripts/summarize_kit_run.py`** (PR `#71`, merged on `main`).
- **Takeaway:** Honest physical-AI engineering means shipping a **pinned, calibrated, fail-closed bench** for reliable live execution while rigorously testing **GR00T N1.7**, **Isaac Sim**, **Cosmos Reason (`Cosmos3-Nano`)**, and **Flora** in the open with real numbers and documented failure modes.

---

## Judge Q&A Cheat Sheet (Top 5 Likely Questions)

1. **Why run a scripted calibrated bench in the judged demo instead of a pure end-to-end VLA?**
   - *Answer:* Two physical constraints drive the split: (1) subtle 2–3 mm switchgear defects require dedicated close-up inspection with recall-biased thresholds (`9/9` good close-ups pass to protect the single good beige block), and (2) tight bin walls (`--outer-reach 0.045`, `7 cm` `cam1` keep-out, rim top `z = 0.1008 m`) require hard deterministic geometry checks. We tested **GR00T N1.7** live on `UR12e_2`: **`run 3b`** learned smooth approach & hover (`30 s` hold, zero fence trips, no target selection), and **`B3`** progressed to target-conditioned placements (`26 mm` / `21 mm` after one continue / `33 mm` still descending at the `10 s` limit, zero fence trips) — still **TRIED, not in the demo** because the learned loop does not yet have a merged source-bin wall fence (**PR `#75`** is reviewed, not merged).
2. **How is safety guaranteed over venue Wi-Fi when packets can drop or lag?**
   - *Answer:* Every layer protecting the demo is local and explicit: (1) the bench's `ResilientCell` rides out drops up to **`180 s`** and resumes an unanswered move or gripper command **only if the arm is still and `'ready'`**; (2) **`RunAborted`** (a `BaseException`) ends the run cleanly on any fault, protective stop, lost cell, `StuckBlock`, or lost block; (3) the **`STOP` latch** (written in **`~0.5 ms`**, before `cell.stop()`, by Cell Monitor `:8090`) is checked before every arm/gripper command and by a **`0.5 s` watcher**; (4) every `move_l` gets **workspace and floor checks**, in-bin moves also get **bin-wall check and `7 cm` `cam1` keep-out**, and F/T sensing guards descent at **`8 N`** and nudges at **`3 N`**; and (5) a dedicated operator stands at the physical hardware **e-stop** throughout all live motion.
3. **Why did 3 open-face defects slip past hover inspection, and how does `cam1` underside inspection work?**
   - *Answer:* On our defect exam, **`9/9` good close-ups pass** (essential to protect the single good beige block) and **`12/15` defect close-ups; by block 3 of 6 open-face defects are caught**. Keeping `0/9` false rejects under specular glints leaves 3 documented open-face misses (`black 1` recessed missing clamp screw, `black 3` hairline middle-ridge crack, `beige 1` missing middle column with only 1 good beige reference — the 1 wrong kit in the 13 Dec dress rehearsal) plus `blue 3` as a closed-side limit. For closed-side-up blocks in the `claude/bench-final` candidate (`--cam1`), **`cam1` runs in pass-only mode: a `cam1` pass sends a closed-side-up block straight to the kit box; anything else gets the normal rim flip, so `cam1` never rejects. Live, its 3-block blue model called 2 of 3 new good blues `'defect'` (held turned `180°`), which is why it may only kit.** Black (`cam1` auto-exposure brightness `14..27`) and beige (lacks same-face good shots) have no `cam1` model and go straight to the normal rim flip (east, west if east is occupied); in the `c66828e` fallback, `cam1` is off and all closed-side-up blocks rim-flip.
4. **Does the judged demo take a natural-language order or stop after a 5-block quota?**
   - *Answer:* No — the judged demo (`≤10 min` slot) runs `run_kit.sh --repeat 0 --fast` (`claude/bench-final` with `--cam1` pass-only, without `--black-metal-gate`; `c66828e` fallback; `--colour any`, `--grip-force 25`, `--fast-descent` off), which has **no natural-language order and no hardcoded 5-block quota**: it **kits intact blocks and rejects defects until the bin is empty, only blocks it can't reach are left (`cam1` keep-out band, or 3 failed cycles in a row), or it is stopped**. In our 13 Dec dress rehearsal (`14:00–14:17` Swiss, `c66828e`, 9 random blocks), it sorted 5 blocks at 16 min (4 right / 1 wrong: defective `beige 1` kitted, 4 left; `11/11` grips held at `25 N`, no halts). Natural-language instruction parsing with **Cosmos Reason (`Cosmos3-Nano`)** was **TRIED** separately, not in the demo. Exact elapsed time (**sum of cycle times**) and blocks boxed/rejected are reported from **`kit_run_*.log`** via **`scripts/summarize_kit_run.py`** (PR `#71`, merged on `main`).
5. **What did Isaac Sim and the NVIDIA models actually prove?**
   - *Answer:* We keep every claim strictly factual: **Isaac Sim** (**TRIED**, not in the demo) matched real `UR12e_2` `cam2.json` fisheye intrinsics to `0.7 px` median and gamepad velocity (`28` vs `29 mm/s`), providing synthetic episodes in **`B` / `B3` / `B4` training** and **`B3` / `B4` sim eval (`30 rollouts = 10 unseen scenes × 3 colours`)** (`B4` sim-best `30/30` within `30 mm`; earlier `v6` fixed descent `0/30` floor trips alongside `0/30` hits). **GR00T N1.7** (**TRIED**) ran live with zero fence trips (`3b` 30 s hover; `B3` `26 mm` / `21 mm` after one continue / `33 mm` still descending at the `10 s` limit). **Flora** (**TRIED**) scored Stage-1 demos (`2.7–3.9` clean vs `1.0` failure `172846`), and **Cosmos Reason (`Cosmos3-Nano`)** (**TRIED**) parsed natural-language instructions. **Cosmos Transfer** and **Isaac Lab** were **NOT USED**.

---

*Judged demo: scripted, calibrated bench. Tried: GR00T N1.7 (3b, B3), Isaac Sim, Cosmos Reason (Cosmos3-Nano), Flora. Not used: Cosmos Transfer, Isaac Lab.*
