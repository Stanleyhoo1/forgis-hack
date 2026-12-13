# Pitch-Slide Outline — Autonomous Switchgear Kitting (`UR12e_2`)

**Forgis × NVIDIA Physical AI Hackathon — Challenge 3 (Switchgear Kitting)**  
*Built on NVIDIA Cosmos · NVIDIA GR00T N1.7 · NVIDIA Flora · NVIDIA Isaac Sim*  
*Companion documents on `main`: [DEMO_RUNBOOK.md](DEMO_RUNBOOK.md) (live operator procedures) · [../PIPELINE.md](../PIPELINE.md) (engineering & flywheel specification).*

---

## Slide 1 — The Challenge & Real-World Stakes
**Title:** Autonomous Switchgear Kitting with Zero-Leak Quality Inspection (`UR12e_2`)

- **Task (Challenge 3):** Take a natural-language kit order (e.g. `"2 blue, 2 black, 1 beige"`, mapping `grey`/`gray`/`cream`/`white`/`ivory` → `beige`), pick **5 intact** DIN-rail terminal blocks (RS PRO 878-7496 & Wieland WTN 4) from a jumbled source bin into the kit tray, and reject defective blocks encountered along the way — including extreme scarcity (**1 good beige block** in the 20-block set).
- **Why pure end-to-end VLA is insufficient on real switchgear:**
  - At `640×480` policy resolution, 2–3 mm clamp-screw, crack, and rail-foot defects are invisible.
  - A VLA cannot guarantee deterministic 5-block kit counting or recall-biased fail-closed rejection.
- **Our Thesis:** Pair **NVIDIA physical-AI foundation models** (**GR00T N1.7**, **Flora**, **Isaac Sim**, **Cosmos**) with **out-of-VLA calibrated close-up & pile perception**, **deterministic kit accounting**, and **production-grade fail-closed safety fences**.

---

## Slide 2 — Two-Stage Hybrid Architecture
**Title:** Decoupling Learned Approach from Calibrated Perception, Inspection & Fail-Closed Control

```mermaid
flowchart LR
    UI["Natural-Language Order (Operator UI and /present)"] --> KS["KitStateManager (Deterministic Quota and Gate)"]
    FS["Jetson Frame Server (~118 ms/frame, 640x480)"] --> S1["Stage 1: Approach and Hover (GR00T N1.7 run 3b or Scripted)"]
    KS --> S1
    S1 --> FK["Pre-Servo FK Fence (forgis/fk.py + PR #56 Capsules)"]
    FK --> INSP["Hover Close-Up Inspection (forgis/defect.py + Cosmos Reason 2)"]
    INSP --> GATE{"KIT / REJECT / RIM-FLIP / --cam1"}
    GATE --> S2["Stage 2: Calibrated Pick and Place (FallbackPolicyRunner + pickrim_bench.py)"]
    S2 --> VER["3-State cam2 Jaw Verifier + East Rim-Flip or cam1 Underside"] --> KS
```

- **Fast camera transport (`main`):** Read-only ROS 2 Jetson frame server (`scripts/jetson_frame_server.py`) cuts dual-camera fetch from **`3–6.6 s`** gateway polling down to **`~118 ms/frame`**.
- **Stage 1 (`main`):** **NVIDIA GR00T N1.7** (`nvidia/GR00T-N1.7-3B`, real-only `run 3b` on `gpu-a:5560`) + **NVIDIA Flora** hover-rubric filtering + **NVIDIA Isaac Sim 6.2** (`v5`/`v6`) digital-twin pipeline proof.
- **Out-of-VLA Inspection & Perception (`main` + `claude/pickrim-bench` PR #48):** `forgis/defect.py` (PR #49 `expected_color` on `main`; `model_live.json` on PR #48), opt-in **YOLO11-seg** overhead pile detector (`--detector`), deterministic `KitStateManager`, and **NVIDIA Cosmos Reason 2** UI explainer (vote strictly gated by `PLAN.md §5.3`).
- **Stage 2 & Bench Execution (`claude/pickrim-bench` PR #48 + `yubo/cam1-inspect`):** `FallbackPolicyRunner` + `scripts/pickrim_bench.py` (`survey -> plan/nudge -> inspect -> grip -> place / rim-flip / cam1 -> jaws check`, launched via pinned `~/forgis-bench/run_kit.sh`) with `7 cm` `cam1` near-wall keep-out and east rim-ledge flips (`cam1` underside inspection evaluated live and intentionally kept off for the demo, §Slide 4).
- **Dual Operator & Judge UX (`main`):** Operator Console (`/`), read-only 1920×1080 Judge Presenter View (`/present`), and **`< 1 ms`** STOP-latch-first Cell Monitor (`:8090`, PR #59/#60).

*(Visual suggestion: split slide — architecture diagram on left, live `/present` + Cell Monitor `:8090` screenshot on right.)*

---

## Slide 3 — Live Physical Kitting Results & 10-Minute Demo Timing Budget (`UR12e_2`)
**Title:** Proven Multi-Cycle Execution on `UR12e_2` — With Clear Margin Inside the 10-Minute Window

- **Live kit bench milestone (`claude/pickrim-bench`, PR #48 on `UR12e_2` — launched via pinned `~/forgis-bench/run_kit.sh`):**
  - **`17 cycles` — `kit 6 / reject 2 / flips 6 / nudges 9`** (**`100%` classification on visible defects**; **`9/9` good pass**, **`12/15` defects caught**).
  - Demo runs execute from a **pinned detached git worktree** (`~/forgis-bench/run_kit.sh`, zero `/tmp` dependency, **refuses dirty edits**) for reproducible, tamper-proof bench execution.
  - Earlier 2nd live kit run achieved **`7/7` long grips held** (`kit 5 / reject 1 / flip 1`, zero crashes).
  - **First live beige rim-ledge flip succeeded** immediately after PR #55 (`config/floor.json` hash `e29c980...`) re-measured the grey source bin following a `~1 cm` west shift (`x = 0.1004` rim reference).
- **Bin workspace coverage:**
  - Height-aware sloped bin-wall check (measured `0.058 m` outer-finger reach) + press-and-drag wall nudges raise pickable coverage to **`90.5%` of bin poses** (vs `44.3%` long, `47.9%` short, `63.7%` either without nudges).
- **10-minute demo timing budget math:**
  - Challenge brief asks for **5 good blocks of requested colours + rejects encountered along the way** (**`~7–9` cycles total**).
  - At **`~70 s/cycle`** (default conservative speeds), `7–9` cycles already fit **`8–10 min`**.
  - Opt-in **`--fast`** (`claude/pickrim-bench` PR #48 + PR #69 tests: `0.15 m/s` free-space `move_l` `≥ 3 cm` above rims, `0.25 rad/s` `move_j`, contact moves unchanged; **staged live runs approved by safety review with `--fast-descent` OFF**) targets **`~35–40 s` per open-side block**, giving comfortable margin inside the 10-minute demo window.

*(Visual suggestion: 3-panel strip — `17-cycle` run ledger + live beige rim-ledge flip sequence + `~70 s` vs `--fast` `~35–40 s` 10-min budget bar chart.)*

---

## Slide 4 — Perception Upgrades: Defect Inspection, Opt-In Pile Detector & `cam1` Underside Check
**Title:** High-Recall Inspection, Clutter-Resilient Pile Detection & Honest Optical Boundaries

- **`cam2` hover close-up defect inspector (`forgis/defect.py` + PR #49 on `main`; `model_live.json` on PR #48):**
  - **`9/9` good blocks pass (0 false rejects)** — protecting the single good beige block; **`12/15` defects caught** (`100%` on visible defects; PR #49 `0.24` `expected_color` centre radius verified on **`100%` of live hover frames**).
  - **4 documented optical/sample-size misses (transparent engineering, `PLAN.md §7.5`):**
    1. `black 1` — single missing clamp screw recessed down a dark shaft;
    2. `black 3` — hairline crack on the black housing middle ridge;
    3. `beige 1` — missing middle metal column (indistinguishable even `7 cm` closer, compounded by only 1 good beige reference block);
    4. `blue 3` — closed-side-only scratches (`0.37–0.48× τ` at `26 cm` hover distance).
- **Opt-in YOLO11-seg overhead pile detector (`--detector`, `claude/pickrim-bench` PR #48):**
  - Trained on copy-paste piles of **`846` real block cut-outs** (`6` colour × side classes).
  - **Honest hand-audited exam metrics (`8` exam pile photos / `112` blocks):** **`~100/112` (`89%`) colour+side right**, **`~96%` precision**, `2–3` wrong side, `10` missed; detects **`12–14/14`** blocks per pile vs **`3–13/14`** with FastSAM + colour rules.
  - **Stays opt-in** pending fresh-pile re-evaluation and **PR #67** M1/M2 fixes (unioning FastSAM obstacles so YOLO-missed blocks never vanish from `BIN_POINTS`, plus close-up veto memory & `det_conf` tie-breaking). Close-ups keep FastSAM unchanged.
- **`cam1` `0.20 m` underside inspection (`yubo/cam1-inspect` — live hardware evaluation & fail-closed discipline):**
  - **21 live handovers at `0.10 rad/s`, zero safety trips** (`131` stub tests pass, `0/36` painted defects pass; `~19–27 s` replacing rim flips):
    - **Blue:** fitted on `3` good blues — **passes all `3` goods** and **flags both blue defects** (in-sample).
    - **Black:** **refused fail-closed** (`cam1` auto-exposure brightness `14..27` across good presentations).
    - **Beige:** **not scored** (`27–28 mm` grip width fell under the `30 mm` "block held" gate).
  - **Decision:** **Dropped from the live demo** — **east rim-ledge flips stay active** for closed-side-up blocks; `cam1` stands as concrete hardware proof of **real fail-closed safety** (refusing dark/borderline views cleanly to rim flip rather than guessing).
- **Cosmos Reason 2:** kept as human-readable UI explainer (`cosmos_has_vote=False`) unless it passes `scripts/eval_cosmos_gate.py`'s zero-false-reject gate.

*(Visual suggestion: 3-column visual — `cam2` close-up defect catch vs 4 named misses, YOLO11-seg `14/14` tight-pile overlay vs FastSAM `3/14`, and `cam1` `0.20 m` underside presentation diagram.)*

---

## Slide 5 — Learned Stage 1 (GR00T N1.7) & NVIDIA Data Flywheel
**Title:** Honest Visuomotor Learning on Real Hardware + End-to-End NVIDIA Stack

- **Live GR00T N1.7 Stage 1 (`run 3b`, real-only on `gpu-a:5560`, `main`):**
  - **Zero safety-fence trips** on live `UR12e_2` rollouts; smoothly flies over the source bin and holds steadily at **TCP `z = 0.134–0.146 m` for `30 s`** (`xy` drift within **`1–2 cm`**, **no floor dive**).
  - **Honest scope — approach & hover learned, NOT prompt target grounding:** `run 3b` hovers the same middle-east region regardless of scatter (no prompt target selection offline or live). That directly motivates our hybrid two-stage architecture (**`prepos` / scripted target selection + learned hover / calibrated bench execution + deterministic safety gates**).
- **NVIDIA Physical-AI Data Flywheel (`scripts/pipeline.sh` on Brev RTX PRO 6000, `main`):**
  - **NVIDIA Flora Rewarder** (PR #24 Stage-1 hover rubric): separates clean Stage-1 demos (`2.7–3.9` new, `2.3–3.5` earlier) from failed approach `172846` (rejected at `1.0`).
  - **NVIDIA Isaac Sim 6.2 (`v5`/`v6`, `gpu-f`):** factory-calibrated `UR12e_2` digital twin (`0.7 px` median fisheye match to `cam2.json`, `28 mm/s` vs `29 mm/s` velocity match); **`v6` fixed descent (`0/30` floor trips alongside `0/30` hits)** — presented strictly as **end-to-end sim-to-real pipeline proof** (CAD twin → fisheye → LeRobot v2 → GR00T training → collision-free descent, zero real arm time), **not** positive accuracy evidence.
  - **NVIDIA Cosmos Transfer 2.5:** cached step 4 (`edge/distilled`, 6 lighting prompts, **safety guardrails kept ON** per NVIDIA Open Model License §2.1).

*(Visual suggestion: live `run 3b` `z`-trajectory stability plot showing 30 s hold at 0.134–0.146 m + Isaac Sim `v6` vs real `cam2` side-by-side overlay.)*

---

## Slide 6 — Defense-in-Depth Safety Architecture
**Title:** Built Like a Production Cell — Multi-Layer Fail-Closed Safety Across Hardware, FK & Wi-Fi

- **Metrology & Kinematics Foundation (`main`):**
  - Pink fingertips (`0.272 m` from flange = **`32 mm` below TCP**, `±0.3 mm`), **`5 mm` floor clearance**, **`0.005 mm` max FK accuracy**, and PR #55 `config/floor.json` hash verification (`e29c980...`, `touch_off.py show = READY`).
- **3D & Near-Wall Collision Guards:**
  - **PR #56 (`main`, off by default via `FORGIS_FENCE_KEEP_OUT=1`):** vectorised `forgis/fk.py` upper-arm, forearm, wrist, camera, and tool keep-out capsules around `cam1` + stack (`~30 ms` per 45-row batch).
  - **PR #58 / #61 / #63 (`claude/pickrim-bench` PR #48, default ON):** **`7 cm` `cam1` near-wall keep-out** (`--cam1-wall 0.07` at `x ≥ 0.17 m`) blocking low near-wall moves & corner clips, disabling near-wall knock-offs, and routing rim flips exclusively to the east wall.
- **Hardware-Grade Stops, Interlocks & Wi-Fi Resilience:**
  - **PR #53 (`claude/pickrim-bench` PR #48):** fatal `RunAborted(BaseException)` on Stop/E-stop/protective stop/lost cell/`StuckBlock`/lost block + `~/.forgis/stop_latch` check before every arm/gripper command.
  - **PR #59 / #60 (`main`) & PR #62 (open):** **`< 1 ms` STOP-latch-first Cell Monitor dashboard** (`0.4–0.5 ms` STOP latency, in-flight STOP re-send, FK-gated named poses, fail-closed `run_status.json` interlock, frame-server + read-only cached `overlay=detect`).
  - **PR #50 (open):** Wi-Fi drop **`ResilientCell`** (`< 5 s` read tolerance, fail-closed on unanswered moves `allow_unanswered_move_resume=False` and outages `≥ 5 s`, `DEFAULT_USE_MONITOR_STOP_LATCH=True`, never retries servo streams).
  - **PR #66 (open, `claude/pickrim-bench`):** opt-in (`--run-status`) atomic `< 10 s` **`forgis/run_status.py`** heartbeat unlocking dashboard motion immediately on exit/abort.
  - **PR #34 & PR #68 (open):** streaming servo safety (22-pt hold batch + `stop_latch` checks) + **1,354-frame verified** 3-state `cam2` held/hooked/empty jaw & release guards.

*(Visual suggestion: 5-layer defense-in-depth shield diagram — Metrology → FK/Wall Keep-Outs → 1,354-Frame Jaw Guards → Wi-Fi ResilientCell → `<1 ms` STOP Latch + `run_status.json` Interlock.)*

---

## Slide 7 — Live Demo & Closing Takeaway
**Title:** Live `UR12e_2` Demonstration

- **What you will see live:**
  1. Natural-language kit order entered in Operator Console (`/`), mirrored on the read-only Judge View (`/present`) alongside the `< 1 ms` STOP-latch Cell Monitor (`:8090`).
  2. Autonomous kitting on `UR12e_2` via pinned **`~/forgis-bench/run_kit.sh`** (detached worktree of `claude/pickrim-bench`, zero `/tmp` dependency, refuses dirty edits): overhead survey, wall nudges, live close-up defect rejection, closed-side-up **east rim-ledge flip**, and exact 5-block kit completion inside the 10-minute window.
  3. Standalone **GR00T N1.7 `run 3b`** learned approach & hover stability showcase (`scripts/try_learned_stage1.py`, zero fence trips, `~118 ms` Jetson frame server).
- **Takeaway:** Real-world physical AI succeeds when foundation models (**GR00T N1.7**, **Flora**, **Isaac Sim**, **Cosmos**) are paired with honest optical metrology, clutter-aware perception, deterministic quality accounting, and fail-closed safety engineering.

---

## Judge Q&A Cheat Sheet (Top 5 Likely Questions)

1. **Why a two-stage hybrid architecture instead of a pure end-to-end VLA?**
   - *Answer:* Two physical bottlenecks make pure end-to-end VLAs unsuitable here: (1) at `640×480` policy resolution, 2–3 mm clamp-screw, crack, and rail-foot defects cannot be reliably resolved, and (2) kitting requires deterministic 5-block quota accounting and recall-biased fail-closed rejection (especially with only 1 good beige block). Moreover, our live GR00T N1.7 `run 3b` trials honestly proved the policy learned smooth approach & hover (`30 s` hold, zero fence trips) without prompt target grounding — validating our split where target selection, calibrated close-up inspection, and fail-closed safety live outside the VLA.
2. **How is safety guaranteed over venue Wi-Fi when packets can drop or lag?**
   - *Answer:* Every safety boundary is **fail-closed and local**: (1) `forgis/fk.py` pre-validates every learned servo chunk locally against floor planes, joint speeds, and PR #56 `cam1` keep-out capsules before transmission; (2) PR #50 `ResilientCell` tolerates only brief `< 5 s` read glitches, **never** retries unanswered moves (`allow_unanswered_move_resume=False`) or servo streams, and halts on outages `≥ 5 s`; (3) PR #59/#60/#62 Cell Monitor writes `~/.forgis/stop_latch` locally in `< 1 ms` *before* calling `cell.stop()` (with in-flight re-send), which PR #53 (`claude/pickrim-bench`) and PR #50/PR #68 check locally before every command; and (4) a dedicated operator stands at the physical hardware E-STOP for all live motion.
3. **Why did 4 subtle defects slip past hover inspection, and what happened with `cam1` underside inspection on live hardware?**
   - *Answer:* At `~26 cm` `cam2` hover height, specular plastic glints vary `~3×` across good blocks, forcing a conservative anomaly threshold `τ` to keep **`0/9` false rejects** (essential for the single good beige block). That leaves 4 documented limits: `black 1` (recessed missing clamp screw down a dark shaft), `black 3` (hairline middle-ridge crack), `beige 1` (missing middle column with only 1 good beige reference), and `blue 3` (closed-side-only scratches). For closed-side-up blocks, we never kit blind: we tested **`cam1` `0.20 m` underside inspection** live (**21 handovers at `0.10 rad/s`, zero safety trips**; `131` stub tests, `0/36` painted defects pass) — **blue** passed all 3 goods and flagged both defects (in-sample), **black** refused fail-closed (`cam1` auto-exposure brightness `14..27`), and **beige** wasn't scored (`27–28 mm` grip fell under the `30 mm` held gate). Because black/beige fail-closed safely rather than guessing, we **dropped `cam1` from the live demo** and kept **east rim-ledge flips** active for every closed-side-up block.
4. **Can you reliably complete a full 5-block kit inside the 10-minute demo window?**
   - *Answer:* Yes. The brief requires 5 good blocks of requested colours plus rejecting defects encountered along the way — **`~7–9` cycles total**. Even at default conservative speeds (`~70 s/cycle`, already validated over a **`17-cycle`** live run: `kit 6 / reject 2 / flips 6 / nudges 9`), `7–9` cycles fit **`8–10 min`**. When extra margin is needed, opt-in **`--fast`** (`0.15 m/s` free-space `move_l` `≥ 3 cm` above rims, `0.25 rad/s` `move_j`, contact moves unchanged; staged live runs approved with `--fast-descent` OFF) targets **`~35–40 s` per open-side block**.
5. **What did Isaac Sim 6.2 and the NVIDIA flywheel actually prove for sim-to-real transfer?**
   - *Answer:* We keep the claim strictly factual: Isaac Sim 6.2 on `gpu-f` proved an **end-to-end calibrated digital-twin pipeline** with zero real arm time — matching real `UR12e_2` `cam2.json` fisheye intrinsics to **`0.7 px` median**, velocity-matching real gamepad demos (`28` vs `29 mm/s`), and producing a `v6` policy whose fixed descent had **`0/30` floor trips** (alongside `0/30` target hits, so we present it strictly as pipeline proof, not positive accuracy evidence). Meanwhile **NVIDIA Flora** automatically filtered real Stage-1 demos (`2.7–3.9` good vs `1.0` failure `172846`), **GR00T N1.7** ran live on `UR12e_2` with zero fence trips (`~118 ms` Jetson frame server), and **Cosmos Transfer 2.5** ran with all NVIDIA Open Model License guardrails ON.

---

*Built on NVIDIA Cosmos · Powered by NVIDIA Isaac GR00T N1.7, NVIDIA Flora, NVIDIA Cosmos Reason 2, NVIDIA Cosmos Transfer 2.5, and NVIDIA Isaac Sim.*
