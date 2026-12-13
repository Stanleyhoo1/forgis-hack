# Pitch-Slide Outline — Autonomous Switchgear Kitting (`UR12e_2`)

**Forgis × NVIDIA Physical AI Hackathon — Challenge 3 (Switchgear Kitting)**  
*Judged demo: GR00T N1.7-3B (B3) opening approach + hover (own teleop demos + Isaac Sim), then scripted calibrated kitting bench (`claude/bench-final @ ee1769b`, `--cam1` pass-only). Tried (not in demo): Cosmos Reason (Cosmos3-Nano), Flora, YOLO11-seg. Not used: Cosmos Transfer, Cosmos Curator, Isaac Lab, whole autonomous pipeline.*  
*Companion documents: [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) (live operator procedures) · [../PIPELINE.md](../PIPELINE.md) (engineering & flywheel specification).*

---

## Slide 1 — The Challenge & Real-World Stakes
**Title:** Autonomous Switchgear Kitting — Recall-Biased Inspection, Known Misses Listed (`UR12e_2`)

- **Task (Challenge 3, `≤10 min` judged slot):** Pick intact DIN-rail terminal blocks (RS PRO 878-7496 blue/black & Wieland WTN 4 beige) from a jumbled source bin into a kit tray while rejecting defective blocks — including extreme scarcity (**1 good beige block** in the 20-block set) and strict hands-off rules (touching parts during a judged run disqualifies).
- **What our judged demo runs (two-part live demo inside `≤10 min`):**
  1. **Opening segment (~1.5–2 min, `~75 s` arm time — Yubo's laptop, `yubo/groot-target-trial @ 9ce5cdb` with PR `#75` wall fence active):** **GR00T N1.7-3B (`B3`)** served on `gpu-f` (port `5581`) drives **ONLY** the opening target-conditioned approach + hover over a central block (`≥ 7 cm` from walls) and returns home.
  2. **Scripted kitting bench (Stanley's laptop, kit launcher `http://127.0.0.1:8095` preset `'Candidate run (bench-final)'` = `run_kit_candidate.sh --repeat 0 --fast --fast-speed 0.15 --cam1` on `claude/bench-final @ ee1769b` pinned in `~/forgis-bench/bench_cand`):** runs **with `--cam1`** (pass-only mode), **`25 N` long grip (`--grip-force 25`)**, **`--air-margin 0.010`**, **`7d5f385` empty-jaws photo reuse under `--fast`**, **`--fast-descent` off**, **NO `--fast-inbin`**, **NO `--black-metal-gate`**, and `--colour any` (terminal fallback `~/forgis-bench/run_kit.sh` at **`c66828e`** without `--cam1`; `FLIP_WT = aa594ff` + `floor.json` `e29c980`; `defect.py` at `6bc0c64` + `model_live.json`) — **kits intact blocks and rejects defects until the bin is empty, only blocks it can't reach are left (`cam1` keep-out band, or 3 failed cycles in a row), or it is stopped** (**no natural-language order and no 5-block quota in the judged demo**).
- **Why pure end-to-end VLA is insufficient on real switchgear:**
  - At `640×480` policy resolution, 2–3 mm clamp-screw, crack, and rail-foot defects are hard to resolve reliably.
  - Grasp, close-up inspection, closed-side handling, and wall-adjacent kitting require recall-biased metrology and hard-fenced workspace/floor/wall safety.
- **Our Thesis & Form Alignment:**
  - **`FINAL` (in demo):** **VLA post-training** (`GR00T N1.7-3B` `B3` drives **only** the opening approach + hover; grasp and kitting are scripted), **Own demonstrations (teleop)**, and **Isaac Sim** (`B` / `B3` / `B4` training & sim eval), paired with our calibrated scripted kitting bench.
  - **`TRIED` (not in demo):** **Cosmos Reason (`Cosmos3-Nano`)**, **Flora** (filtered Run 2's 13 demos), and **YOLO11-seg**.
  - **`NOT USED`:** **Cosmos Transfer**, **Cosmos Curator**, **Isaac Lab**, and **whole autonomous pipeline**.

---

## Slide 2 — Architecture: Learned Opening + Calibrated Bench
**Title:** GR00T N1.7-3B Opening Approach + Scripted Calibrated Kitting Bench

```mermaid
flowchart LR
    subgraph OPENING["Opening Segment In Demo (Yubo Laptop: 9ce5cdb + PR #75 Wall Fence)"]
        direction LR
        GH1["go_home source_above (5 s)"] --> PT["pick_target Survey (>= 7 cm from walls, 3 s)"]
        PT --> B3["GR00T N1.7-3B B3 Approach + Hover (gpu-f:5581, ~57 s wall / 10 s policy)"]
        B3 --> GH2["go_home (10 s)"]
    end

    subgraph DEMO["Kitting Bench In Demo (Stanley Laptop: 8095 bench-final @ ee1769b, fallback c66828e)"]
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

    GH2 -->|"Handoff (~75 s arm time)"| SURV
    MON["Cell Monitor :8090 (STOP latch written in ~0.5 ms, before cell.stop)"] -. "STOP latch + 0.5 s watcher" .-> OPENING
    MON -. "STOP latch + 0.5 s watcher" .-> DEMO

    subgraph TRIED["Tried, Not in the Demo"]
        direction TB
        CR["Cosmos Reason (Cosmos3-Nano instruction parsing)"]
        FL["Flora (filtered Run 2's 13 demos)"]
        YO["YOLO11-seg (opt-in overhead pile detector)"]
    end
```

- **Opening segment (`yubo/groot-target-trial @ 9ce5cdb`, PR `#75` wall fence active):** `go_home.py --pose source_above` (`5 s`) -> `pick_target.py` (`3 s`) -> `try_learned_stage1.py` (`B3` on `gpu-f:5581` via Jetson frame server `~118 ms/frame`, `~57 s` wall / `10 s` policy motion) -> `go_home.py` (`10 s`) = **`~75 s` arm time (`~1.5–2 min` total)**.
- **Scripted kitting bench (`http://127.0.0.1:8095` preset `'Candidate run (bench-final)'`):**
  - Pinned detached worktree launcher (**pinned commits; the launcher refuses edits to `pickrim_bench.py`**, zero `/tmp` dependency).
  - Runs **`claude/bench-final @ ee1769b`** (pinned in `~/forgis-bench/bench_cand`, launched by `run_kit_candidate.sh --repeat 0 --fast --fast-speed 0.15 --cam1`) **with `--cam1`** (pass-only), `25 N` long grip, `--air-margin 0.010`, `7d5f385` empty-jaws photo reuse under `--fast`, **`--fast-descent` off**, **NO `--fast-inbin`** (opt-in flag not passed by demo button), **NO `--black-metal-gate`**, and `--colour any`; terminal fallback is `~/forgis-bench/run_kit.sh` at **`c66828e`** (without `--cam1`). Both run with `FLIP_WT = aa594ff` + `config/floor.json` hash `e29c980...` and `defect.py` at `6bc0c64` + `model_live.json`.
  - The bench fetches camera frames via **`cell.image()`** (`0.3–6.6 s` gateway transport); the Jetson frame server (`~118 ms/frame`, `scripts/jetson_frame_server.py`) serves the GR00T `B3` opening segment and optional monitor `--frame-server-url`.
- **Cell Monitor (`:8090`, `main` PR #59/#60):** runs on each active operator laptop with **`STOP` latch written in `~0.5 ms`, before `cell.stop()`**.

*(Visual suggestion: split slide — Mermaid two-part demo + "Tried, Not in the Demo" diagram on left, Cell Monitor `:8090` screenshot on right.)*

---

## Slide 3 — Live Physical Kitting Bench, 30-Min Validation & Timing (`UR12e_2`)
**Title:** Reproducible Pinned Bench Execution & 30-Min Sustained Validation (`≤10 min` Judged Slot)

- **Reproducible demo builds (zero `/tmp` dependency; pinned commits; launcher refuses edits to `pickrim_bench.py`):**
  - Opening segment: `yubo/groot-target-trial @ 9ce5cdb` (`B3` on `gpu-f:5581`, PR `#75` wall fence active, `~75 s` arm time / `~1.5–2 min` total)
  - Demo kitting build: Stanley's kit launcher `http://127.0.0.1:8095` preset **`'Candidate run (bench-final)'`** (`run_kit_candidate.sh --repeat 0 --fast --fast-speed 0.15 --cam1`) on **`claude/bench-final @ ee1769b`** (pinned in `~/forgis-bench/bench_cand`): `25 N` long grip, `--air-margin 0.010`, `7d5f385` empty-jaws photo reuse under `--fast`, `--fast-descent` off, **NO `--fast-inbin`** (opt-in, not passed by demo button), **NO `--black-metal-gate`**, `--colour any`; terminal fallback `~/forgis-bench/run_kit.sh` at **`c66828e`** (no `--cam1`)
  - Flip/kinematics worktree: `FLIP_WT = aa594ff` + `config/floor.json` hash `e29c980...` (source-bin rim top **`z = 0.1008 m`**)
  - Inspector: `FORGIS_REPO = 6bc0c64` (`defect.py` + untracked `model_live.json`)
- **Final 30-min validation run on `ee1769b` (13 Dec `15:47:54–16:18:28`, dense random dump, `~/forgis-bench/logs/ui_candidate_154754.log`):**
  - **9 sorted in `30.5 min`** (`7 KIT`: `2 beige, 5 black`; `2 REJECT`: `2 blue`), **3 sorted in first `6.8 min`**, `3` rim flips, `14` nudges (`3×` last-resort), `1` isolate, **`8×` photo reuse** (`photo 1–2 s` vs `4–13 s`), `1` beige short-grip slip caught & retried, **0 halts / 0 aborts / 0 stuck**, **`--fast check: PASS`** (`152` fast `move_l` legs, min `32 mm` over `0.125 m` rim vs `30 mm` rule, `0` below rule, `0` fast grasp descents); stopped cleanly with `4` left (`cam1` keep-out + 2 merged piles).
  - *Earlier dress rehearsal (`13 Dec 14:00–14:17` Swiss, fallback `c66828e`, 9 random blocks):* 5 sorted at `16 min` — 4 right / 1 wrong (defective `beige 1` kitted, a known `cam2` miss), 4 left (2 in `cam1` keep-out, 2 blocked), `11/11` grips held at `25 N`, no halts, monitor web STOP halted run cleanly.
- **Realistic `≤10 min` slot expectation & run reporting:**
  - After the `~2 min` GR00T `B3` opening, expect **`~2–4` blocks sorted live** during the judged slot, backed by `ui_candidate_154754.log` as our **30-min sustained-run proof**.
  - Bench uses **`--outer-reach 0.045`** (`45 mm`) with wall nudges and east/west rim flips; it **kits intact blocks and rejects defects until the bin is empty, only blocks it can't reach are left (`cam1` keep-out band, or 3 failed cycles in a row), or it is stopped**.
  - Live run elapsed time (**sum of cycle times**) and blocks boxed/rejected are summarized directly from timestamped **`kit_run_*.log`** files via **`scripts/summarize_kit_run.py`** (PR `#71`, **merged on `main`**).

*(Visual suggestion: 3-panel strip — `http://127.0.0.1:8095` launcher preset + 30-min `ui_candidate_154754.log` summary (`9 sorted / 30.5 min, 3 in 6.8 min, --fast check PASS`) + `summarize_kit_run.py` output table.)*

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
- **`cam1` `0.20 m` underside inspection (ON in `claude/bench-final @ ee1769b` via `--cam1`; off in `c66828e` fallback):**
  - **`cam1` runs in pass-only mode: a `cam1` pass sends a closed-side-up block straight to the kit box; anything else gets the normal rim flip, so `cam1` never rejects.**
  - **Why pass-only:** Live (`21` handovers at `0.10 rad/s`, zero safety trips), its 3-block blue model called **2 of 3 new good blues `"defect"`** (held turned `180°`), which is why it may only kit.
  - **Black and beige:** black (`cam1` auto-exposure brightness `14..27`) and beige (lacks same-face good shots) have no `cam1` model (`no_model`) and fall back to the normal rim flip (east, west if east is occupied).
- **Opt-in YOLO11-seg overhead pile detector (`--detector`, `TRIED`, NOT enabled in the judged demo):**
  - Trained on copy-paste piles of **`846` real block cut-outs** (`6` colour × side classes).
  - **Hand-audited exam (`8` pile photos / `112` blocks):** **`~100/112` (`89%`) colour+side right**, **`~96%` precision**, `2–3` wrong side, `10` missed; detects **`12–14/14`** blocks per pile vs **`3–13/14`** with FastSAM + colour rules. Kept off in the judged demo; close-ups always keep FastSAM.
- **Cosmos Reason (`Cosmos3-Nano`):** **TRIED** separately for natural-language instruction parsing, **not in the demo**. **Cosmos Transfer & Cosmos Curator:** **NOT USED**.

*(Visual suggestion: 3-column visual — `cam2` close-up defect catch vs 3 open-face misses + `blue 3` closed-side limit, `cam1` pass-only route diagram, and YOLO11-seg pile overlay.)*

---

## Slide 5 — Learned Opening Segment (`GR00T N1.7-3B` `B3`) & NVIDIA Stack
**Title:** Live Target-Conditioned `GR00T N1.7-3B` Opening (`14 mm` Rehearsal) + Isaac Sim Training

- **`FINAL` (in the demo — opening approach + hover ONLY; grasp and kitting are scripted):**
  - **CLEAN live rehearsal (`13 Dec 15:36` Swiss, `yubo/groot-target-trial @ 9ce5cdb`, PR `#75` wall fence active, `B3` on `gpu-f:5581`, private HF `HiPeople/forgis-groot-target`):**
    - Read-only `pick_target.py` survey selected central black `(0.230, 0.583)` `113 mm` from walls -> 9 servo chunks -> **`14 mm` XY error** (`121 -> 67 -> 27 -> ... -> 17 -> 14 mm`), settled at **`TCP z = 0.103 m`**, **zero fence trips**, **zero wall refusals** (`~75 s` arm time, `~1.5–2 min` total).
  - **Earlier 3 live `B3` placements on `UR12e_2`:** **`26 mm`**, **`21 mm` after one continue**, and **`33 mm` still descending at the `10 s` limit**, with **zero safety-fence trips**.
  - **Own demonstrations (teleop) + Isaac Sim (`FINAL` — trained `B3`):** calibrated `UR12e_2` digital twin (`0.7 px` median fisheye match to `cam2.json`, `28 mm/s` vs `29 mm/s` velocity match) generated synthetic episodes in **`B` / `B3` / `B4` training** and **`B3` / `B4` sim eval (`30 rollouts = 10 unseen scenes × 3 colours`)** (`B4` sim-best **`30/30` within `30 mm`**; earlier `v6` fixed descent `0/30` floor trips alongside `0/30` hits).
- **`TRIED` (not in the demo):**
  - **GR00T N1.7 `run 3b` real-only hover trial (`gpu-a:5560`):** zero fence trips, `30 s` hold at **TCP `z = 0.134–0.146 m`** (`xy` within `1–2 cm`, no floor dive), **no target selection** (hovered remembered spots — directly motivated `B3`).
  - **NVIDIA Flora:** Stage-1 hover rubric **filtered Run 2's 13 demos** (`2.7–3.9` clean vs `1.0` failure `172846`); did not gate the judged bench.
  - **Cosmos Reason (`Cosmos3-Nano`):** natural-language instruction parsing trial; **YOLO11-seg:** opt-in overhead detector.
- **`NOT USED`:** **Cosmos Transfer**, **Cosmos Curator**, **Isaac Lab**, and **whole autonomous pipeline**.

*(Visual suggestion: 13 Dec 15:36 CLEAN rehearsal XY convergence plot (`121 -> 67 -> 27 -> ... -> 17 -> 14 mm`, `TCP z = 0.103 m`, 0 fence trips) alongside earlier `26 / 21 / 33 mm` bars and Isaac Sim `B3` training frame.)*

---

## Slide 6 — Defense-in-Depth Safety Architecture
**Title:** Clear Separation — What Protects the Demo vs What Was Reviewed Outside the Demo Pin

### Protects the Demo (`9ce5cdb` Opening + `claude/bench-final @ ee1769b` / `c66828e` Fallback + `FLIP_WT = aa594ff` + `main` Cell Monitor)
- **GR00T `B3` opening guards (`yubo/groot-target-trial @ 9ce5cdb`):**
  - Read-only `pick_target.py` requires `≥ 7 cm` wall clearance (if none qualifies, skip GR00T segment); **PR `#75` source-bin wall fence** + `forgis/fk.py` pre-servo floor/workspace/jump fence are active on every chunk; Yubo's Cell Monitor (`127.0.0.1:8090` on Yubo's laptop) provides local web STOP.
- **Metrology & calibration (`FLIP_WT = aa594ff` + `floor.json` `e29c980...`):**
  - Pink fingertips calibrated to **`0.3 mm` by touch-off; `±3 mm` soft-tip budget**, **`5 mm` floor clearance**, **FK agrees with the controller's `tcp_pose` to `0.005 mm`**, source-bin rim top **`z = 0.1008 m`**, verified before runs via `touch_off.py show` inside `FLIP_WT`.
- **Force/torque (F/T) sensing & contact limits:**
  - Guarded descent halts on **`8 N`** vertical F/T contact (`|ΔFz| > 8 N`); press-and-drag wall nudges detect contact at **`3 N`**.
- **Workspace, floor, wall & `cam1` keep-out guards (bench):**
  - Every `move_l` passes **workspace and floor checks**.
  - In-bin moves also pass **bin-wall checks (`--outer-reach 0.045`)** and **`7 cm` `cam1` near-wall keep-out** (`--cam1-wall 0.07`, default ON, disabling near-wall knock-offs; rim flips use east wall with west fallback if east is occupied).
- **Stops, watcher & Wi-Fi handling (bench + `:8090` monitor):**
  - **`RunAborted(BaseException)`** immediately ends the run on Stop / E-stop / protective stop / lost cell / `StuckBlock` / lost block.
  - **`STOP` latch** (`~/.forgis/stop_latch` / `FORGIS_STOP_LATCH`) is **written in `~0.5 ms`, before `cell.stop()`** by Cell Monitor `:8090`, and checked in the bench before every arm/gripper command and by a **`0.5 s` watcher**.
  - Bench `ResilientCell` rides out connection drops up to **`180 s`** and resumes an unanswered move or gripper command **only if the arm is still and `'ready'`**.
- **Pinned execution & human E-stop:**
  - Kit launcher (`http://127.0.0.1:8095`) and `~/forgis-bench/run_kit.sh` run **pinned commits; the launcher refuses edits to `pickrim_bench.py`**, and a dedicated operator stands at the physical hardware **e-stop** throughout every live run (no hand intervention during a judged run).

### Reviewed, Not in the Demo
- **PR #50** (standalone `forgis/resilient_cell.py` with `allow_unanswered_move_resume=False` and active in-flight STOP watcher — open, not in the demo pin).
- **PR #62** (Cell Monitor follow-up interlocks & targeted in-flight follow-up stops — open, not in the demo pin).
- **PR #68** (learned Stage-1 streaming-hold & STOP-latch guards — open, not in the demo pin).
- **PR #34** (orchestrator servo items and 1,354-frame verified jaw guard — open, not in the demo pins).
- **PR #75** (learned-loop source-bin wall fence — active on `yubo/groot-target-trial @ 9ce5cdb` for the GR00T opening; reviewed, not yet merged to `main`).
- **PR #66** (`--run-status` atomic heartbeat — not in `c66828e`).
- **PR #56** (`forgis/fk.py` `cam1` keep-out capsules on `main`, **off by default; opt in via `FORGIS_FENCE_KEEP_OUT=1`** — absent from `aa594ff`).

*(Visual suggestion: 2-column shield graphic — left column "Protects the Demo" [PR #75 Wall Fence + Metrology + 8 N/3 N F/T -> Workspace/Floor/Wall/7 cm Keep-Out -> STOP latch written in ~0.5 ms + 0.5 s Watcher -> Hardware E-Stop], right column "Reviewed, Not in the Demo" [PR #50, #62, #68, #34, #66, #56].)*

---

## Slide 7 — Live Demo & Closing Takeaway
**Title:** Live `UR12e_2` Demonstration (`≤10 min` Judged Slot)

- **What you will see live:**
  1. **GR00T N1.7-3B (`B3`) Opening Segment (~1.5–2 min, `~75 s` arm time — Yubo's laptop, `9ce5cdb` + PR `#75` wall fence, `B3` on `gpu-f:5581`):** `go_home.py --pose source_above` (`5 s`) -> `pick_target.py` survey (`3 s`, picks most central block `≥ 7 cm` from walls) -> `try_learned_stage1.py` (`B3` flies home -> approach + hover, `~57 s` wall / `10 s` policy motion; rehearsed clean at `14 mm` XY error, `TCP z = 0.103 m`) -> `go_home.py` (`10 s`).
     - *In-demo fallbacks (no hands on parts!):* if no block clears `7 cm` from walls -> **skip the GR00T segment**; if a fence trip, sink, or timeout occurs -> **Ctrl-C / Yubo's monitor STOP (`127.0.0.1:8090` on Yubo's laptop) + `go_home.py`** -> start the kit launcher.
  2. **Scripted Kitting Bench (Stanley's laptop, kit launcher `http://127.0.0.1:8095` preset `'Candidate run (bench-final)'` = `run_kit_candidate.sh --repeat 0 --fast --fast-speed 0.15 --cam1` at `ee1769b` pinned in `~/forgis-bench/bench_cand`; fallback `~/forgis-bench/run_kit.sh` at `c66828e`) + Cell Monitor (`:8090`) + live bench log:** **kits intact blocks and rejects defects until the bin is empty, only blocks it can't reach are left (`cam1` keep-out band, or 3 failed cycles in a row), or it is stopped** (expect **`~2–4` blocks sorted live** after the `~2 min` GR00T opening; backed by our `30.5 min` sustained validation `ui_candidate_154754.log` with `9` sorted, `3` in first `6.8 min`, `0` halts, `--fast check: PASS`; zero hand contact during the run).
  3. **Run summary:** elapsed time (**sum of cycle times**) and blocks boxed/rejected summarized directly from **`kit_run_*.log`** via **`scripts/summarize_kit_run.py`** (PR `#71`, merged on `main`).
- **Takeaway:** Honest physical-AI engineering means pairing a **live `GR00T N1.7-3B` (`B3`) learned approach + hover opening** (trained with own teleop demos + Isaac Sim, fenced by PR `#75`) with a **pinned, calibrated, fail-closed kitting bench** — reporting real numbers, exact scopes, and known failure modes cleanly.

---

## Judge Q&A Cheat Sheet (Top 5 Likely Questions)

1. **Why use `GR00T N1.7-3B` only for the opening approach + hover and keep grasp/kitting scripted?**
   - *Answer:* Two physical constraints drive the split: (1) subtle 2–3 mm switchgear defects require dedicated close-up inspection with recall-biased thresholds (`9/9` good close-ups pass to protect the single good beige block), and (2) tight bin walls (`--outer-reach 0.045`, `7 cm` `cam1` keep-out, rim top `z = 0.1008 m`) require hard deterministic geometry checks. On **`UR12e_2`**, **`GR00T N1.7-3B` (`B3`)** cleanly drives our opening approach + hover segment (`13 Dec 15:36` Swiss rehearsal: **`14 mm` XY error**, `TCP z = 0.103 m`, zero fence trips, zero wall refusals with PR `#75` wall fence active on `yubo/groot-target-trial @ 9ce5cdb`, joining earlier `26 mm` / `21 mm` after one continue / `33 mm` still descending at `10 s` limit trials), while grasp, inspection, and kitting stay in our calibrated force-guarded bench. (Earlier `run 3b` learned hover without target selection, motivating `B3`.)
2. **How is safety guaranteed over venue Wi-Fi when packets can drop or lag?**
   - *Answer:* Every layer protecting the demo is local and explicit: (1) during the GR00T `B3` opening (`9ce5cdb`), `forgis/fk.py` + the PR `#75` source-bin wall fence validate every chunk locally before transmission, with Yubo's Cell Monitor (`127.0.0.1:8090`) on Yubo's laptop; (2) in the kitting bench, `ResilientCell` rides out drops up to **`180 s`** and resumes an unanswered move or gripper command **only if the arm is still and `'ready'`**; (3) **`RunAborted`** (a `BaseException`) ends the run cleanly on any fault, protective stop, lost cell, `StuckBlock`, or lost block; (4) the **`STOP` latch** (written in **`~0.5 ms`**, before `cell.stop()`, by Cell Monitor `:8090`) is checked before every arm/gripper command and by a **`0.5 s` watcher**; (5) every `move_l` gets **workspace and floor checks**, in-bin moves also get **bin-wall check and `7 cm` `cam1` keep-out**, and F/T sensing guards descent at **`8 N`** and nudges at **`3 N`**; and (6) a dedicated operator stands at the physical hardware **e-stop** throughout all live motion.
3. **Why did 3 open-face defects slip past hover inspection, and how does `cam1` underside inspection work?**
   - *Answer:* On our defect exam, **`9/9` good close-ups pass** (essential to protect the single good beige block) and **`12/15` defect close-ups; by block 3 of 6 open-face defects are caught**. Keeping `0/9` false rejects under specular glints leaves 3 documented open-face misses (`black 1` recessed missing clamp screw, `black 3` hairline middle-ridge crack, `beige 1` missing middle column with only 1 good beige reference — the 1 wrong kit in the 13 Dec dress rehearsal) plus `blue 3` as a closed-side limit. For closed-side-up blocks in `claude/bench-final @ ee1769b` (`--cam1`), **`cam1` runs in pass-only mode: a `cam1` pass sends a closed-side-up block straight to the kit box; anything else gets the normal rim flip, so `cam1` never rejects. Live, its 3-block blue model called 2 of 3 new good blues `'defect'` (held turned `180°`), which is why it may only kit.** Black (`cam1` auto-exposure brightness `14..27`) and beige (lacks same-face good shots) have no `cam1` model and go straight to the normal rim flip (east, west if east is occupied); in the `c66828e` fallback, `cam1` is off and all closed-side-up blocks rim-flip.
4. **Does the judged demo take a natural-language order or stop after a 5-block quota?**
   - *Answer:* No — after the `~1.5–2 min` GR00T `B3` opening approach + hover, Stanley's kit launcher (`http://127.0.0.1:8095`, preset `'Candidate run (bench-final)'` = `run_kit_candidate.sh --repeat 0 --fast --fast-speed 0.15 --cam1` on `claude/bench-final @ ee1769b` pinned in `~/forgis-bench/bench_cand`, `25 N` long grip, `--air-margin 0.010`, NO `--fast-inbin`, NO `--black-metal-gate`; fallback `~/forgis-bench/run_kit.sh` at `c66828e`; `--colour any`, `--fast-descent` off) runs inside the `≤10 min` judged slot with **no natural-language order and no hardcoded 5-block quota**: it **kits intact blocks and rejects defects until the bin is empty, only blocks it can't reach are left (`cam1` keep-out band, or 3 failed cycles in a row), or it is stopped**. In our final 30-min validation on `ee1769b` (`ui_candidate_154754.log`, `15:47:54–16:18:28`, dense random dump), it sorted **9 blocks in `30.5 min`** (`7 KIT`: `2 beige, 5 black`; `2 REJECT`: `2 blue`), **3 in the first `6.8 min`**, with `0` halts / `0` aborts / `0` stuck and `--fast check: PASS` (`152` fast `move_l` legs, min `32 mm` over `0.125 m` rim) — so expect **`~2–4` blocks sorted live** after the `~2 min` GR00T opening, with `ui_candidate_154754.log` as our 30-min sustained-run proof. (Earlier `c66828e` dress rehearsal `14:00–14:17` sorted 5 blocks at `16 min`: 4 right / 1 wrong defective `beige 1`, 4 left, `11/11` grips at `25 N`, no halts.) Natural-language instruction parsing with **Cosmos Reason (`Cosmos3-Nano`)** was **TRIED** separately, not in the demo. Exact elapsed time (**sum of cycle times**) and blocks boxed/rejected are reported from **`kit_run_*.log`** via **`scripts/summarize_kit_run.py`** (PR `#71`, merged on `main`).
5. **What did Isaac Sim and the NVIDIA models actually prove?**
   - *Answer:* We keep every claim aligned with our self-assessment form: **`FINAL` (in demo)** = **VLA post-training** (`GR00T N1.7-3B` `B3` drives only the opening approach + hover, rehearsed clean on 13 Dec at **`14 mm` XY error** / `TCP z = 0.103 m` with 0 fence trips, alongside earlier `26 mm` / `21 mm` after one continue / `33 mm` still descending at `10 s` limit trials), **Own demonstrations (teleop)**, and **Isaac Sim** (matched `cam2.json` fisheye intrinsics to `0.7 px` median and gamepad velocity `28` vs `29 mm/s`, providing synthetic episodes in **`B` / `B3` / `B4` training** and **`B3` / `B4` sim eval**: `30 rollouts = 10 unseen scenes × 3 colours`, `B4` `30/30` within `30 mm`). **`TRIED` (not in demo)** = **Flora** (filtered Run 2's 13 demos: `2.7–3.9` clean vs `1.0` failure `172846`), **Cosmos Reason (`Cosmos3-Nano`)** (NL parsing), and **YOLO11-seg**. **`NOT USED`** = **Cosmos Transfer**, **Cosmos Curator**, **Isaac Lab**, and **whole autonomous pipeline**.

---

*Judged demo: GR00T N1.7-3B (B3) opening approach + hover (own teleop demos + Isaac Sim), then scripted calibrated kitting bench (`claude/bench-final @ ee1769b`, `--cam1` pass-only). Tried (not in demo): Cosmos Reason (Cosmos3-Nano), Flora, YOLO11-seg. Not used: Cosmos Transfer, Cosmos Curator, Isaac Lab, whole autonomous pipeline.*
