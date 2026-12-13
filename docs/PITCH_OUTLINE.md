# Pitch-Slide Outline — Autonomous Switchgear Kitting (`UR12e_2`)

**Forgis × NVIDIA Physical AI Hackathon — Challenge 3 (Switchgear Kitting)**  
*Judged demo: scripted, calibrated bench. Tried: GR00T N1.7 (3b, B3), Isaac Sim, Cosmos Reason (Cosmos3-Nano), Flora. Not used: Cosmos Transfer, Isaac Lab.*  
*Companion documents: [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) (live operator procedures) · [../PIPELINE.md](../PIPELINE.md) (engineering & flywheel specification).*

---

## Slide 1 — The Challenge & Real-World Stakes
**Title:** Autonomous Switchgear Kitting — Recall-Biased Inspection, Known Misses Listed (`UR12e_2`)

- **Task (Challenge 3):** Pick intact DIN-rail terminal blocks (RS PRO 878-7496 blue/black & Wieland WTN 4 beige) from a jumbled source bin into a kit tray while rejecting defective blocks — including extreme scarcity (**1 good beige block** in the 20-block set).
- **What our judged demo runs:** `run_kit.sh --repeat 0 --fast` (`pickrim_bench.py` at `c66828e` with `--grip-force 25`, `--fast-descent` off, `--colour any`; `FLIP_WT = aa594ff` + `floor.json` `e29c980`; `defect.py` at `6bc0c64` + `model_live.json`) — kits every intact block and rejects defects continuously until the bin is empty or the run is stopped (**no natural-language order and no 5-block quota in the judged demo**).
- **Why pure end-to-end VLA is insufficient on real switchgear:**
  - At `640×480` policy resolution, 2–3 mm clamp-screw, crack, and rail-foot defects are hard to resolve reliably.
  - Real kitting demands recall-biased close-up inspection, explicit closed-side handling, and hard-fenced workspace/floor/wall safety.
- **Our Thesis:** Run a **scripted, calibrated kitting bench** with **out-of-VLA close-up inspection** and **layered fail-closed safety** for the judged live demo, while documenting honest live/sim trials of **GR00T N1.7 (3b, B3)**, **Isaac Sim**, **Cosmos Reason (`Cosmos3-Nano`)**, and **Flora** (**Cosmos Transfer** and **Isaac Lab** not used).

---

## Slide 2 — Architecture: Judged Bench & NVIDIA Models Tried
**Title:** Scripted Calibrated Bench in the Demo + Separate Learned Trials

```mermaid
flowchart LR
    subgraph DEMO["Judged Demo (Scripted Bench at c66828e + aa594ff)"]
        direction LR
        SURV["Overhead Survey (cell.image)"] --> PLAN["Plan and Wall Nudge (--outer-reach 0.045, 7 cm cam1 keep-out)"]
        PLAN --> INSP["Hover Inspect (defect.py at 6bc0c64 + model_live.json)"]
        INSP --> GRIP["Force-Limited Grip (--grip-force 25)"]
        GRIP --> ROUTE{"Route Decision"}
        ROUTE -->|"intact open"| KIT["Place in Kit Tray"]
        ROUTE -->|"defect / borderline"| REJ["Place in Reject Box"]
        ROUTE -->|"closed-side-up"| FLIP["Rim-Ledge Flip (east, west if east is occupied)"]
        KIT --> JAWS["Jaws Empty Check"]
        REJ --> JAWS
        FLIP --> JAWS
        JAWS --> SURV
    end

    MON["Cell Monitor :8090 (STOP latch written in ~0.5 ms, before cell.stop)"] -. "STOP latch + 0.5 s watcher" .-> DEMO

    subgraph TRIED["Tried, Not in the Demo"]
        direction TB
        GR["GR00T N1.7 (3b hover, B3 target-conditioned live, B4 sim)"]
        IS["Isaac Sim (B3 synthetic episodes, 30 sim rollouts)"]
        CR["Cosmos Reason (Cosmos3-Nano instruction parsing)"]
        FL["Flora (Stage-1 demo rubric scoring)"]
    end
```

- **Judged demo stack (`run_kit.sh --repeat 0 --fast`):**
  - Pinned detached worktree launcher (`~/forgis-bench/run_kit.sh`, zero `/tmp` dependency, **pinned commits; the launcher refuses edits to `pickrim_bench.py`**).
  - Runs `pickrim_bench.py` (`c66828e`, `--grip-force 25`, `--fast`, `--fast-descent` off, `--colour any`), `FLIP_WT` (`aa594ff` + `config/floor.json` hash `e29c980...`), and `defect.py` (`6bc0c64` + `model_live.json`).
  - The bench fetches camera frames via **`cell.image()`** (`0.3–6.6 s` gateway transport); the Jetson frame server (`~118 ms/frame`, `scripts/jetson_frame_server.py`) is on `main` for learned Stage 1 trials and optional monitor `--frame-server-url`.
- **Cell Monitor (`:8090`, `main` PR #59/#60):** runs beside the bench with **`STOP` latch written in `~0.5 ms`, before `cell.stop()`**.
- **Tried, not in the demo:** **GR00T N1.7 (`3b`, `B3`, `B4` sim)**, **Isaac Sim**, **Cosmos Reason (`Cosmos3-Nano`)**, and **Flora**. **Not used:** **Cosmos Transfer** and **Isaac Lab**.

*(Visual suggestion: split slide — Mermaid bench cycle + "Tried, not in the demo" box on left, Cell Monitor `:8090` screenshot on right.)*

---

## Slide 3 — Live Physical Kitting Bench & Timing (`UR12e_2`)
**Title:** Reproducible Pinned Bench Execution on `UR12e_2`

- **Reproducible demo launcher (`~/forgis-bench/run_kit.sh --repeat 0 --fast`):**
  - Runs from **pinned commits; the launcher refuses edits to `pickrim_bench.py`** (detached worktree, zero `/tmp` dependency):
    - Bench: `c66828e` (`--fast`, `--grip-force 25`, `--fast-descent` off, `--colour any`)
    - Flip/kinematics worktree: `FLIP_WT = aa594ff` + `config/floor.json` hash `e29c980...` (source-bin rim top **`z = 0.1008 m`**)
    - Inspector: `FORGIS_REPO = 6bc0c64` (`defect.py` + untracked `model_live.json`)
  - **Rim-ledge flip milestone:** first live **beige rim-ledge flip succeeded** after PR #55 re-measured the grey source bin (`e29c980...`, rim top `z = 0.1008 m`) following a `~1 cm` west shift; closed-side-up blocks flip on the **east wall (west wall fallback if east is occupied)**.
- **Wall clearance & nudges in the bench:**
  - Bench uses **`--outer-reach 0.045`** (`45 mm`) with sloped bin-wall checks and press-and-drag wall nudges so near-wall blocks can be moved into clear pick poses without clipping the bin rim.
- **Speed & timing transparency:**
  - The judged demo runs **`--fast`** (`0.15 m/s` free-space `move_l` `≥ 3 cm` above rims, `0.25 rad/s` `move_j`, contact moves unchanged; all `--fast` paths live-tested with **`--fast-descent` off** and `--grip-force 25`).
  - Because the demo runs `--colour any` until the bin is empty or stopped (no fixed quota), exact live run timings, cycle counts, and boxed/rejected counts are reported directly from the demo's **`kit_run.log`** via **`summarize_kit_run.py`**.

*(Visual suggestion: 3-panel strip — `run_kit.sh` startup pin banner + live beige rim-ledge flip sequence + `summarize_kit_run.py` output table from `kit_run.log`.)*

---

## Slide 4 — Perception: Defect Inspection, Opt-In Pile Detector & `cam1` Trial
**Title:** Recall-Biased Close-Up Inspection & Honest Optical Boundaries

- **`cam2` hover close-up defect inspector (in the demo: `defect.py` at `6bc0c64` + `model_live.json`):**
  - **`9/9` good blocks pass (0 false rejects)** — protecting the single good beige block.
  - **Defect exam:** **`12/15` defect close-ups; by block 3 of 6 open-face defects caught.**
  - **Documented misses (transparent engineering):**
    1. `black 1` — single missing clamp screw recessed down a dark shaft (open-face miss);
    2. `black 3` — hairline crack on the black housing middle ridge (open-face miss);
    3. `beige 1` — missing middle metal column, indistinguishable even `7 cm` closer and compounded by only 1 good beige reference (open-face miss);
    4. `blue 3` — scratches on the closed face (**closed-side limit**, not an open-face miss).
- **Opt-in YOLO11-seg overhead pile detector (`--detector`, NOT enabled in `c66828e` demo):**
  - Trained on copy-paste piles of **`846` real block cut-outs** (`6` colour × side classes).
  - **Hand-audited exam (`8` pile photos / `112` blocks):** **`~100/112` (`89%`) colour+side right**, **`~96%` precision**, `2–3` wrong side, `10` missed; detects **`12–14/14`** blocks per pile vs **`3–13/14`** with FastSAM + colour rules. Kept off in `c66828e`; close-ups always keep FastSAM.
- **`cam1` `0.20 m` underside inspection (NOT in the tested demo; live hardware evaluation):**
  - A possible `--cam1` route requires `claude/bench-cam1` (at `c66828e`, `pickrim_bench.py` never presents to `cam1`).
  - **21 live handovers at `0.10 rad/s`, zero safety trips:**
    - **Blue:** missing-metal defects caught, good blues pass (in-sample).
    - **Black:** refused fail-closed (`no_model` -> rim flip; `cam1` auto-exposure brightness `14..27` across good presentations).
    - **Beige:** `no_model` -> rim flip (still lacks same-face good shots).
  - **Decision:** kept **off** for the tested demo — **rim-ledge flips (east, west fallback)** handle closed-side-up blocks; `cam1` stands as live hardware proof of fail-closed refusal.
- **Cosmos Reason (`Cosmos3-Nano`):** **TRIED** separately for natural-language instruction parsing, **not in the demo**. **Cosmos Transfer:** **NOT USED**.

*(Visual suggestion: 3-column visual — `cam2` close-up defect catch vs 3 open-face misses + `blue 3` closed-side limit, YOLO11-seg pile overlay, and `cam1` `0.20 m` underside presentation trial.)*

---

## Slide 5 — Learned Stage 1 (GR00T N1.7) & NVIDIA Trials (`TRIED`, Not in Demo)
**Title:** Honest Visuomotor Learning on Real Hardware & Isaac Sim Pipeline Evidence

- **GR00T N1.7 — `B3` target-conditioned live trial (`TRIED`, `yubo/groot-target-trial @ 8faf2cb`, private HF `HiPeople/forgis-groot-target`):**
  - **3 live placements on `UR12e_2`:** **`26 mm`**, **`21 mm`** (after one continue), and **`33 mm`** (still descending at the `10 s` limit), with **zero safety-fence trips**.
  - **Not in the demo:** lacks bin-wall check yet (tracked in PR #75).
- **GR00T N1.7 — `B4` sim-best (`TRIED`, offline/sim only):**
  - **`30/30` rollouts within `30 mm`** in simulation.
- **GR00T N1.7 — `run 3b` real-only hover trial (`TRIED`, `gpu-a:5560`):**
  - **Zero safety-fence trips** on live `UR12e_2`; smoothly flies over the source bin and holds steadily at **TCP `z = 0.134–0.146 m` for `30 s`** (`xy` drift within **`1–2 cm`**, **no floor dive**).
  - **Honest scope (`3b` only):** `run 3b` learned approach & hover over remembered spots (**no target selection** on `3b`), which directly motivated `B3`'s target-conditioned training.
- **Isaac Sim (`TRIED`, not in the demo):**
  - Calibrated `UR12e_2` digital twin (`0.7 px` median fisheye match to `cam2.json`, `28 mm/s` vs `29 mm/s` velocity match), generating **B3 synthetic episodes** and **30 sim rollouts** (`B4` `30/30` within `30 mm`; earlier `v6` fixed descent `0/30` floor trips alongside `0/30` hits — strictly sim-to-real pipeline evidence).
- **NVIDIA Flora (`TRIED`, not in the demo):** Stage-1 hover rubric separated clean demos (`2.7–3.9`) from failed approach `172846` (`1.0`); did not gate the judged bench.
- **Not used:** **Cosmos Transfer** and **Isaac Lab**.

*(Visual suggestion: B3 3-placement accuracy graphic (`26 / 21 / 33 mm`, 0 fence trips, labelled `TRIED`) alongside `run 3b` 30 s hold plot and Isaac Sim B3 synthetic frame.)*

---

## Slide 6 — Defense-in-Depth Safety Architecture
**Title:** Clear Separation — What Protects the Demo vs What Was Reviewed Outside the Demo Pin

### Protects the Demo (`c66828e` + `aa594ff` + `main` Cell Monitor)
- **Metrology & calibration (`FLIP_WT = aa594ff` + `floor.json` `e29c980...`):**
  - Pink fingertips calibrated to **`0.3 mm` by touch-off; `±3 mm` soft-tip budget**, **`5 mm` floor clearance**, **`0.005 mm` max FK accuracy**, source-bin rim top **`z = 0.1008 m`**, verified before runs via `touch_off.py show` inside `FLIP_WT`.
- **Workspace, floor, wall & `cam1` keep-out guards (`c66828e`):**
  - Every `move_l` passes **workspace and floor checks**.
  - In-bin moves also pass **bin-wall checks (`--outer-reach 0.045`)** and **`7 cm` `cam1` near-wall keep-out** (`--cam1-wall 0.07`, default ON, disabling near-wall knock-offs; rim flips use east wall with west fallback if east is occupied).
- **Stops, watcher & Wi-Fi handling (`c66828e` + `:8090` monitor):**
  - **`RunAborted(BaseException)`** immediately ends the run on Stop / E-stop / protective stop / lost cell / `StuckBlock` / lost block.
  - **`STOP` latch** (`~/.forgis/stop_latch` / `FORGIS_STOP_LATCH`) is **written in `~0.5 ms`, before `cell.stop()`** by Cell Monitor `:8090`, and checked in the bench before every arm/gripper command and by a **`0.5 s` watcher**.
  - Bench `ResilientCell` rides out connection drops up to **`180 s`** and resumes an unanswered move or gripper command **only if the arm is still and `'ready'`**.
- **Pinned execution & human E-stop:**
  - `~/forgis-bench/run_kit.sh` runs **pinned commits; the launcher refuses edits to `pickrim_bench.py`**, and a dedicated operator stands at the physical hardware **e-stop** throughout every live run.

### Reviewed, Not in the Demo
- **PR #50** (standalone `forgis/resilient_cell.py` with `allow_unanswered_move_resume=False` and active in-flight STOP watcher — open, not in the demo pin).
- **PR #62** (Cell Monitor follow-up interlocks & targeted in-flight follow-up stops — open, not in the demo pin).
- **PR #68** (learned Stage-1 streaming-hold & STOP-latch guards — open, not in the demo pin).
- **PR #34** (orchestrator servo items and 1,354-frame verified jaw guard — open, not in the demo pins).
- **PR #66** (`--run-status` atomic heartbeat — not in `c66828e`).
- **PR #56** (`forgis/fk.py` `cam1` keep-out capsules on `main`, **off by default; opt in via `FORGIS_FENCE_KEEP_OUT=1`** — absent from `aa594ff`).

*(Visual suggestion: 2-column shield graphic — left column "Protects the Demo" [Metrology -> Workspace/Floor/Wall/7 cm Keep-Out -> STOP latch written in ~0.5 ms + 0.5 s Watcher -> Hardware E-Stop], right column "Reviewed, Not in the Demo" [PR #50, #62, #68, #34, #66, #56].)*

---

## Slide 7 — Live Demo & Closing Takeaway
**Title:** Live `UR12e_2` Demonstration

- **What you will see live:**
  1. **Cell Monitor (`:8090`) + live bench log** side-by-side while **`run_kit.sh --repeat 0 --fast`** drives `UR12e_2` (keeps going with `--colour any` until the bin is empty or it is stopped — overhead survey, wall nudges, close-up defect rejection, rim-ledge flips on east wall with west fallback, and jaw checks).
  2. **Recorded `B3` clip labelled `TRIED`** showing target-conditioned **GR00T N1.7** live placements on `UR12e_2` (`26 mm` / `21 mm` / `33 mm`, zero fence trips; not driving the judged demo).
  3. Final run numbers summarized directly from **`kit_run.log`** via **`summarize_kit_run.py`**.
- **Takeaway:** Honest physical-AI engineering means shipping a **pinned, calibrated, fail-closed bench** for reliable live execution while rigorously testing **GR00T N1.7**, **Isaac Sim**, **Cosmos Reason (`Cosmos3-Nano`)**, and **Flora** in the open with real numbers and documented failure modes.

---

## Judge Q&A Cheat Sheet (Top 5 Likely Questions)

1. **Why run a scripted calibrated bench in the judged demo instead of a pure end-to-end VLA?**
   - *Answer:* Two physical constraints drive the split: (1) subtle 2–3 mm switchgear defects require dedicated close-up inspection with recall-biased thresholds (`0/9` false rejects to protect the single good beige block), and (2) tight bin walls (`--outer-reach 0.045`, `7 cm` `cam1` keep-out, rim top `z = 0.1008 m`) require hard deterministic geometry checks. We tested **GR00T N1.7** live on `UR12e_2`: **`run 3b`** learned smooth approach & hover (`30 s` hold, zero fence trips, no target selection), and **`B3`** progressed to target-conditioned placements (`26 mm` / `21 mm` / `33 mm`, zero fence trips) — still **TRIED, not in the demo** because it does not yet have a bin-wall check (PR #75).
2. **How is safety guaranteed over venue Wi-Fi when packets can drop or lag?**
   - *Answer:* Every layer protecting the demo is local and explicit: (1) the bench's `ResilientCell` rides out drops up to **`180 s`** and resumes an unanswered move or gripper command **only if the arm is still and `'ready'`**; (2) **`RunAborted`** (a `BaseException`) ends the run cleanly on any fault, protective stop, lost cell, `StuckBlock`, or lost block; (3) the **`STOP` latch** (written in **`~0.5 ms`**, before `cell.stop()`, by Cell Monitor `:8090`) is checked before every arm/gripper command and by a **`0.5 s` watcher**; (4) every `move_l` gets **workspace and floor checks**, and in-bin moves also get **bin-wall check and `7 cm` `cam1` keep-out**; and (5) a dedicated operator stands at the physical hardware **e-stop** throughout all live motion.
3. **Why did 3 open-face defects slip past hover inspection, and what happened with `cam1` underside inspection?**
   - *Answer:* On our defect exam, **`9/9` good blocks pass** (essential to protect the single good beige block) and **`12/15` defect close-ups; by block 3 of 6 open-face defects are caught**. Keeping `0/9` false rejects under specular glints leaves 3 documented open-face misses (`black 1` recessed missing clamp screw, `black 3` hairline middle-ridge crack, `beige 1` missing middle column with only 1 good beige reference) plus `blue 3` as a closed-side limit. For closed-side-up blocks, we also tested **`cam1` `0.20 m` underside inspection** live (**21 handovers at `0.10 rad/s`, zero safety trips**): **blue** caught missing-metal defects and passed goods in-sample, while **black** (`cam1` auto-exposure brightness `14..27`) and **beige** (lacks same-face good shots) hit `no_model` and fell back to rim flip. Accordingly, `cam1` is **not in the tested demo** (`c66828e` never presents; a `--cam1` route needs `claude/bench-cam1`), and **rim-ledge flips (east, west fallback)** handle closed-side-up blocks.
4. **Does the judged demo take a natural-language order or stop after a 5-block quota?**
   - *Answer:* No — the judged demo runs `run_kit.sh --repeat 0 --fast` (`--colour any`, `--grip-force 25`, `--fast-descent` off), which has **no natural-language order and no hardcoded 5-block quota**: it continuously kits intact blocks and rejects defects until the bin is empty or the run is stopped. Natural-language instruction parsing with **Cosmos Reason (`Cosmos3-Nano`)** was **TRIED** separately, not in the demo. All `--fast` free-space paths are live-tested, and exact elapsed time and blocks boxed/rejected are reported from the demo's **`kit_run.log`** via **`summarize_kit_run.py`**.
5. **What did Isaac Sim and the NVIDIA models actually prove?**
   - *Answer:* We keep every claim strictly factual: **Isaac Sim** (**TRIED**, not in the demo) matched real `UR12e_2` `cam2.json` fisheye intrinsics to `0.7 px` median and gamepad velocity (`28` vs `29 mm/s`), generating **B3 synthetic episodes** and **30 sim rollouts** (`B4` sim-best `30/30` within `30 mm`; earlier `v6` fixed descent `0/30` floor trips alongside `0/30` hits). **GR00T N1.7** (**TRIED**) ran live with zero fence trips (`3b` 30 s hover; `B3` `26 / 21 / 33 mm` placements). **Flora** (**TRIED**) scored Stage-1 demos (`2.7–3.9` clean vs `1.0` failure `172846`), and **Cosmos Reason (`Cosmos3-Nano`)** (**TRIED**) parsed natural-language instructions. **Cosmos Transfer** and **Isaac Lab** were **NOT USED**.

---

*Judged demo: scripted, calibrated bench. Tried: GR00T N1.7 (3b, B3), Isaac Sim, Cosmos Reason (Cosmos3-Nano), Flora. Not used: Cosmos Transfer, Isaac Lab.*
