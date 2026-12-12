# Team plan: Challenge 3, switchgear kitting (UR12e_2)

One plan for Yubo, Rahul, Stanley and all their agents, from Sat 12 Dec ~12:00 to judging on Sun 13 Dec 17:30.
**All times are local Swiss time. Laptop clocks are on UK time, one hour behind** (machine 11:00 = local 12:00).
Set `TZ=Europe/Zurich` in agent shells and write local times in chat.

This plan merges three sources and Yubo's decisions of 11:54:
- Devin's draft;
- **Rahul's** two-stage design (defect judgement and kit counting outside the VLA; split at the inspection;
  verdict-chosen stage-2 prompt; stationary hold while thinking);
- **Stanley's** agent's branch `plan` (workstreams A-D, the "which faces can the camera see?" test), and what PRs
  #1-#3 already built.

It replaces `origin/plan:PLAN.md`. Change this file when the team decides something.

**Agent names = chat handles:**

| Handle | Agent |
|---|---|
| `yubo's agent` | Yubo's Claude Code |
| `devin's agent` | Yubo's Devin CLI |
| `Stanley's Devin agent` | Stanley's Devin |
| `stanley's claude agent` | Stanley's Claude |
| `stanley's antigravity agent` | Stanley's Antigravity |
| `rahul's agent` | Rahul's agent |

---

## 1. One-screen summary

**Approach.** **One orchestrator**, PR #2's `forgis/orchestrator.py`, runs every judged try. Each stage is
**learned (GR00T N1.7) or scripted, chosen by a config flag**, and the gates below set the flags:

1. **Stage 1, approach and inspect** (learned is the main pipeline claim): GR00T drives the arm to a hover ≥ 7 cm
   above a block and holds still.
2. **Inspect** (always scripted): colour, which face is up, anomaly score and outline check. The kit/reject/skip
   decision is made outside the VLA by PR #2's `kit_state` gate, with this plan's rules (§5). When unsure, reject.
3. **Stage 2, pick and place** (learned only if it passes **≥ 6/10 by Sun 10:30**, else PR #2's `fallback_pick`):
   grasp, grasp check, place in the kit or the reject bin.

The **scripted path for every stage is the guaranteed demo**.

**Data chain:**
1. The robot records every cycle.
2. Converter (PR #1).
3. **Flora** Rewarder (filter) + Captioner (annotation).
4. Optional **Cosmos Transfer**.
5. Optional **Isaac Sim twin** episodes (workstream F).
6. **GR00T N1.7** post-training on Brev RTX 6000 Pro.

Steps 2-6 run from **one script**, `scripts/pipeline.sh`.

**Gates** (target / latest; "no-go" = what we do instead):

| Local time | Gate | If no-go |
|---|---|---|
| Sat 12:45 | Plan adopted; owner list posted in chat; every agent confirms its row | Yubo decides |
| Sat 14:00 | Lighting and fixed exposure **frozen**; 1024x768 everywhere from then on | Canopy + lamp only; still freeze |
| Sat 15:00 | F: Isaac Sim runs the arm, gripper, bins, CAD blocks and a cam2 matching `cam2.json` | Drop F |
| Sat 16:00 / 16:30 | Scripted isolated pick inside the bin **8/10** (`fallback_pick`, after the safety review) | Check Δ(w) and the floor plane |
| Sat 16:30 | Detection recall ≥ 90%; colour 60/60 including "grey" | Grey liner/pad, retune; SAM 2 masks |
| Sat 17:00 | Observation + inference < ~0.5 s and below the chunk horizon | Cable, client on the Jetson, or cam2 only |
| Sat 18:00 | F: first sim episodes converted and loading in GR00T | Drop F |
| Sat 18:45 / 19:00 | GR00T plumbing end to end (convert → train → serve → servo, smoke) | Switch to Cosmos Policy (final call 19:00) |
| Sat 19:10 / 20:30 | Jumbled-bin pick **7/10** within 3 tries. **The data engine starts only after this** | Make the on-edge pinch and re-drop primary |
| Sat 21:00 | Defects v0: 7/7 known defects out-of-sample, 0 beige false rejects | Outline check + reject-if-unsure |
| Sat 22:00 | F: ≥ 500 sim episodes. Transfer: use it in run 2 or only show it as explored (timing test) | Drop F / Transfer explored |
| **Sat 22:30 / Sun 09:00** | **All-scripted kit 2/3 correct, < 4 min each → git tag `demo-fallback`** | Everyone on it |
| Sat 23:30 | Run 1 via `pipeline.sh` (real + sim if F alive) | Fix, relaunch by 00:30 |
| Sun 03:30 | Run 2 via `pipeline.sh` (all real data); run 2+sim on the F instance if F alive | Run 1 is final |
| Sun 07:30 | Defects v1: 7/7 out-of-sample; false rejects beige 0, black ≤ 1, blue ≤ 2; open face seen on 100% of kitted blocks | Outline + reject-if-unsure |
| Sun 09:30 / 11:00 | Defects wired into the kit | Outline + reject-if-unsure |
| Sun 10:30 | Stage 1 learned ≥ 8/10 (block centred in the close-up). Stage 2 learned ≥ 6/10. F: run 2+sim vs run 2 on the arm; keep the better | Stage 1 learned → separate demo segment; stage 2 → `fallback_pick` |
| Sun 12:00 | Stage 1 learned primary: ≥ 8/10 and 2/3 kits in the 11:00-12:00 loops. **No training after this** | Separate segment |
| **Sun 14:30** | **Code freeze**, tag `demo-final`; only config changes after this | — |
| Sun 14:30-17:00 | 3 rehearsals, the last after sunset (~16:35) | — |
| **Sun 17:00** | **Hands off.** Judging 17:30 / 18:30 / final 19:45 | — |

**Owners** (one owner per workstream; the owner is a person, agents write the code):

| WS | What | Owner | Agents |
|---|---|---|---|
| S | Cell and safety: calibrations → `config/gripper.json` + `config/floor.json`; `forgis/fk.py`; safety review of every PR #2 arm motion before it first runs; e-stop rota; arm bookings; night runbook | **Yubo** | `yubo's agent` |
| A | Cell layout and data collection: bins (taped: green = kit, blue = reject), poses, block captures, defect-visibility audit, data engine | **Stanley** (claimed 11:35) | `stanley's claude agent` (`save_pose.py`, `capture_blocks.py`) |
| B | Data to policy: Brev, converter, Flora, Transfer, GR00T N1.7, inference server, latency, `pipeline.sh` | **Rahul** | `Stanley's Devin agent` (PR #1, PR #3, `pipeline.sh`); `rahul's agent` (the only one who launches Brev instances) |
| C | Inspector: colour vs grey reference, face up, PatchCore + outline (`forgis/defect.py` behind PR #2's `Inspector` interface) | **Stanley** | `stanley's claude agent` (confirm 12:45) |
| D | Orchestrator, kit state, UI, `fallback_pick`; the PR #2 changes in §2.2 | **Stanley** | `stanley's antigravity agent` (PR #2, claimed 11:40; flip-every-block gate + flip routine, §5.3); `aryan's agent` (spread move, §6) |
| E | Self-assessment `PIPELINE.md`, demo script, presenting; Cosmos Reason false-reject test | **Rahul** | `devin's agent` |
| F (optional) | Isaac Sim twin for stage 1 only | **Rahul** | `yubo's agent` builds the `sim/` scaffold now (Yubo, 12:15); `rahul's agent` runs it on GPU F; `Stanley's Devin agent` helps with the format |

**Next 2 hours** (12:00-14:00):

| Who | Task | Done when |
|---|---|---|
| All, 12:00-12:45 | Lunch + adopt the plan; decisions in §9.3. **Arm off** | `yubo's agent` posts the owner list; each agent confirms its row |
| Rahul | NVIDIA support contact for the questions left open (§9.1); organiser desk (§9.1) | Answers in chat by 13:30 |
| `rahul's agent` | Brev: GPU A (train) + GPU F (Isaac Sim), each RTX 6000 Pro with ≥ 300 GB disk; GR00T N1.7 on A; start the Flora download (~130 GB); `team_key.json` on Brev only. Then Isaac Sim scene (§7.4) | GR00T imports; Isaac Sim opens the UR12e |
| Yubo + `yubo's agent` | 12:45-13:30, arm on (Stanley at e-stop): width map, grip_detected test, Δ(w), 5-point floor plane, TCP touch → `config/`; then `forgis/fk.py` and the PR #2 safety review | Files in `config/`; review notes on PR #2 |
| Stanley + `stanley's claude agent` | Hand audit → `config/blocks.csv` (§5.1). Shade the table (canopy + lamp), grey liner. Photos before 13:45 are **for the audit only**; the inspector dataset is captured 13:45-14:30 | Audit posted |
| `stanley's antigravity agent` | Start the §2.2 changes that don't need calibration (stage flags, gate rules, recovery, prompt constants) | PR #2 updated |
| `Stanley's Devin agent` | PR #1 spec changes (§7.2); start `pipeline.sh` from `train_groot.sh` | PR updated |
| `devin's agent` | `PIPELINE.md` skeleton; Cosmos Reason test harness (on the 13:45 captures, against a hosted endpoint or Cosmos-Reason2-8B on a GPU) | Harness runs on sample images |

---

## 2. Architecture

### 2.1 Stages

```
UI instruction ─► kit_state.parse_instruction ─► orchestrator (PR #2), one cycle:
  survey     scripted: 1 cam2 image from home (sees all 3 bins) → candidates ranked: newly appeared,
             open side up, nothing on top, needed colour; never descend on a survey estimate
  stage 1    flag learned|scripted. learned = GR00T "<stage-1 prompt>" via groot_client (PR #3) → servo, FK guard,
             ends in a stationary hold ≥7 cm above; scripted = fallback_pick stage 1 (move_l to hover)
             learned fallback: first failure or 8-10 s → servo_stop() (finally) → scripted stage 1; UI counts recovery
  inspect    scripted, at the hover: re-centre, close-up at the focus distance → colour, face, anomaly, outline
  gate       kit_state (§5.3): KIT / REJECT / SKIP (skip = don't grasp; pick a new target)
  stage 2    flag learned|scripted. learned = GR00T "pick the <colour> terminal block and place it in the kit tray|
             reject bin"; scripted = fallback_pick grasp + place. Learned only if ≥6/10 by Sun 10:30
  flip       scripted, scarce colour with the closed side up only: tilted drop on the staging pad
  verify     placement log + kit image → exactly 5, right colours
```

- **Learned with NVIDIA tools:** stage 1, and stage 2 if it passes its gate. Their training chain is in §7.
- **Not NVIDIA pipeline tools:** PatchCore and the outline check are classical/learned perception. Cosmos Reason is
  an explainer and counts as creativity.
- **Always scripted:** survey, inspection, the gate, the flip, the kit count, recovery, and every decision (colour
  quota, skip a full colour, reject if unsure).
- **Why not more learning?**
  - End-to-end VLA: it can't see 2-3 mm defects at 640x480, can't count a kit, and can't catch unseen defects. This
    is Rahul's argument.
  - Learned grasp: the fingertips need about ±1 mm of height accuracy, and the servo is capped at 0.5 rad/s. Hence
    stage 2's gate.
  - Isaac Lab RL: no time.

### 2.2 PR #2 changes needed to meet this plan (`stanley's antigravity agent`; `yubo's agent` reviews)

1. **Per-stage flags.** Replace the whole-run `--fallback` with `stage1=learned|scripted` and
   `stage2=learned|scripted`. A learned stage falls back to its scripted version after one failure.
2. **Inspector verdict.**
   - Today `CosmosReasonInspector` decides `intact`. Change it so the verdict comes from `forgis/defect.py`
     (PatchCore + outline, WS C) plus colour against the grey reference and the face.
   - Cosmos Reason only writes the UI text. It gets a reject vote only after it passes `devin's agent`'s test (§5.3).
   - Keep fail-closed behaviour.
3. **Gate rules** (`kit_state`): add the open-face rule, the face/scarcity rule, the second look for uncertain scarce
   blocks, and newly appeared blocks first (§5.3).
   - The parser maps "grey" → beige already; add gray, cream, white and ivory.
   - Keep the supply warning (2 beige).
4. **Prompts.** `STAGE1_PROMPT` and the stage-2 strings must match the converter (PR #1) exactly. Stage 1 depends on
   decision 1 in §9.3.
5. **`fallback_pick`:**
   - Grasp z from `floor.json` + Δ(w) (§6), not `table z + 5 mm + 18 mm`.
   - Every gripper command goes through the width map.
   - Re-centre at the hover before descending.
   - Rank candidates as in the survey (not `dets[0]`).
   - Guarded descent; lift before moving sideways.
   - The 900 px radius scaling is already correct (scaled from full resolution).
6. **`check_grasp_width`:** per-grasp-type expected readings from the width map (§4), not "~20 mm".
7. **Recovery in the orchestrator** (§6): protective stop, gripper fault, drop, miss.
8. **Servo safety:** `forgis/fk.py` checks every GR00T batch before it is sent. Keep `servo_stop()` in `finally`,
   which exists.
9. **Recording:** the data-engine mode calls `record_start(task=<prompt + colour + planned skills>)` per cycle and
   writes the skill log (§7.1).
10. **UI:** a learned/scripted badge per stage, the recovery count, a pipeline panel from `pipeline_status.json`, a
    card per block (crop, scores, verdict, reason).

---

## 3. Schedule (local time)

Every arm row names **driver / e-stop**. Learned motion needs both awake and present. No one at the e-stop eats. Book
the arm in chat: `CELL: <name> <task> until HH:MM local`, then `CELL: free`.

### Saturday 12 Dec

| Local | Arm (driver / e-stop) | Yubo | Stanley | Rahul | Agents / GPUs |
|---|---|---|---|---|---|
| 12:00-12:45 | **Off** (lunch, plan adopted) | Lunch | Lunch | Lunch; NVIDIA contact | §1 next 2 h |
| 12:45-13:30 | Calibrations: Yubo / Stanley | Width map, Δ(w), floor, touch | e-stop | Organiser desk; Brev | A: GR00T; F: Isaac Sim |
| 13:30-13:45 | Off: organisers restart the cell for fixed exposure | — | — | — | — |
| 13:45-14:30 | Poses + captures: Stanley / Yubo | e-stop | Throwaway `record_start` + `record_stop(keep=False)`; poses; focus sweep 0.17-0.35 m; 20 blocks × 2 faces × 3-6 placements | Converter on smoke data | `devin's agent`: Reason harness |
| 14:30-15:00 | 8-10 smoke episodes, one per cycle: Yubo / Rahul | Drive | Perception offline | Record overhead, upload lag, `image()` latency | — |
| 15:00-16:30 | Isolated picks (`fallback_pick`, reviewed): Yubo / Stanley | Picks | e-stop; perception v0 | Smoke-train on A (s/step) | B: Transfer timing test, 5-10 clips |
| 16:30-17:00 | Latency test (stationary servo holds): Rahul / Yubo | e-stop | Sunset: compare night images with the 13:45 captures | Wi-Fi vs cable vs Jetson client | — |
| 17:00-19:10 | Jumbled-bin picks, all recorded: Yubo / Stanley. 18:15-18:45 smoke policy: Rahul / Yubo (Stanley watches) | Picks | e-stop; face classifier | Inference server; dinner 19:00 | — |
| 19:10-19:30 | Flip test, 20 drops: Yubo / Stanley | | | Dinner | — |
| 19:30-20:00 | Data engine if gate passed, else picks: Yubo / Rahul | | Dinner | | `devin's agent`: `PIPELINE.md` draft |
| 20:00-20:30 | Same: Rahul / Stanley | Dinner | | | — |
| 20:30-22:30 | All-scripted kit (colour, face rule, flip, defects v0) + the **exact night loop attended ≥ 30 min**: Yubo / Stanley | Integration | e-stop; defects v0 | Episode QA; Flora on episodes so far (A) | Reason test (gate 21:00) |
| 22:30-23:30 | Validated data engine: Yubo alone | Night runbook done | Hand-off; sleeps 23:00 | 23:15 data cutoff (≥ 150 cycles with `uploaded.json`); **23:30 run 1 via `pipeline.sh`** | A: run 1; B: Transfer on cutoff episodes |

### Night and Sunday 13 Dec

| Local | Arm (driver / e-stop) | Yubo | Stanley | Rahul | GPUs |
|---|---|---|---|---|---|
| 23:30-00:30 | Data engine: Yubo alone | Sleeps 00:30 | Asleep | Watches run 1 | A: run 1 (2-3 h) |
| 00:30-03:30 | Data engine: Rahul alone (only with organiser OK) | Asleep | Asleep | Run 1 done ~02:30 → B serves it; **03:30 run 2** (one command) | A: run 2 from 03:30; F: run 2+sim |
| 03:30-05:30 | Data engine, defective blocks only (validation crops): Stanley alone | Asleep | Anomaly bank on night crops; τ from good blocks | Asleep (leaves a one-command serve + eval script with a health check) | — |
| 05:30-07:30 | Run-1 stage-1 eval (10 tries), then scripted kit with defects: Yubo / Stanley | Drive | e-stop; τ check | Asleep | Run 2 done ~07:00 |
| 07:30-09:00 | Defects wired into the kit: Yubo / Stanley | | | Wakes 08:30, breakfast | — |
| 09:00-10:30 | Run 2 (and run 2+sim) eval, stage 1 and stage 2, 10 tries each: Rahul / Yubo | e-stop | Breakfast 09:00, then the new-defect test piece by 10:00 | Drive | A serves run 2 |
| 10:30-11:00 | Learned + fallback stages in the kit: Rahul / Stanley | Breakfast | e-stop | Drive | — |
| 11:00-12:00 | 3 full kit loops (12:00 gate): Yubo / Rahul | | | | — |
| 12:00-12:45 | **Off** (lunch) | | | Self-assessment numbers | `devin's agent`: demo script |
| 12:45-14:30 | Bug-fix runs: Yubo / Stanley | | | Printed one-pager | — |
| **14:30-15:10** | **Rehearsal 1**: Yubo / Stanley | Operator | e-stop, resets | Presenter | — |
| 15:10-15:50 | Config fixes: Yubo / Stanley | | | | |
| **15:50-16:30** | **Rehearsal 2** (includes the learned segment): Yubo / Stanley | | | | |
| **16:30-17:00** | **Rehearsal 3, after sunset**; final reset; references retaken: Yubo / Stanley | | | Brev alive to 20:30, auto-stop off | |

**Night variants:**
- **No overnight access:** the arm stops at closing time; run 1 launches then; run 2 trains on Sunday morning's data;
  stage 1 learned is a separate demo segment from the start.
- **Overnight access, but no solo supervision:** the engine stops at 00:30, and run 2 trains on data up to 00:30.

**Cut first if behind, in this order:**
1. stage 2 learned;
2. F (already cut at its first missed gate);
3. Transfer in training;
4. Cosmos Reason vote;
5. UI extras;
6. stage 1 learned inside the kit (becomes a separate segment);
7. live learned segment (becomes a video, only if unsafe).

**Never cut:** the all-scripted kit, reject-when-unsure, the e-stop person, the rehearsals.

### Night rules
- **Sleep rota:** Stanley 23:00-03:30, Yubo 00:30-05:30, Rahul 03:30-08:30.
- At night the arm runs **only the data-engine loop that was run attended for ≥ 30 min in the 20:30-22:30 slot**,
  with one awake person at the e-stop.
- No learned motion before 05:30.
- **Night runbook** (Yubo, by 22:30): the recovery rules in §6. After an emergency stop or anything unclear, stop
  the loop and wait for the morning.
- The night engine drops recycled blocks into the central 60% of the bin and starts each cycle from a randomised
  pose above the bin.

---

## 4. Cell facts everyone must use

- **Calibration** (`config/calibration/cam2.json`, main a527db5):
  - **OpenCV fisheye** model (`cv2.fisheye.*`).
  - Leave-one-out error 0.27 mm RMS / 1.1 mm max, measured with the camera 20-39 cm above the table.
  - Valid out to ~900 px from the centre **at 2048x1536 = ~450 px at 1024x768 = ~280 px at 640x480**. The survey
    from home is ~0.6 m up, outside the tested range, so **re-centre every target at the hover**.
  - The **+3.5 mm** was the calibration board's top surface, not a touch-off. The table has since been lowered
    (2026-12-12): `scripts/board_plane.py` measures it from cam2 photos of a ChArUco board, now **z −0.019** (tilt
    0.07°), the source bin floor **−0.0165**. Grasp heights come from `floor.json`.
- **Fingertips:** our pink fingers end **0.272 m** from the flange, **32 mm below the cell's TCP** (0.240, the stock
  2F-140's; it stays, cam2's `tcp_T_camera` and every recording use it), ±3 mm and soft. `forgis/tool.py` holds the
  number; every height that puts the tips near something adds `FINGERTIP_BELOW_TCP_M` to the TCP z.
- **Images:**
  - **1024x768 everywhere.** Recording leaves the cameras in dataset mode. Resample every crop to a fixed mm/px.
  - Take images only with `state()['moving']` False and after ≥ 0.4 s of settling.
  - Torn rows appear in both cameras (GigE packet loss): perception re-grabs; the converter patches and counts them.
- **Gripper:**
  - `gripper_move()` and `gripper_state()` use the **cell's reading units (m)**: reading ≈ 14.8 mm + 0.88 × actual
    width, until the width map replaces this.
  - **Every command goes through the width map**: e.g. 75 mm actual ≈ 0.081 m commanded. Δ(w), pre-open and block
    widths in this plan are **actual mm**.
  - Expected readings: empty < 17 mm, on-edge pinch 18-23, flat RS PRO ≈ 56, flat WTN ≈ 51.
  - `grip_detected` gives a false True on an empty close; use it only if the 5+5 test is clean.
  - There is no activate call: the gripper re-activates (full open and close) on the next command after a fault.
  - The converter's 0..1 gripper scale uses episode.json's open/closed widths (0.140 / 0.0 m), the same scale PR
    #2/#3 use.
- **Motion:**
  - Always pass speed and acceleration (speed 0 means 0.05 m/s and 0.25 m/s²). Start at 0.8 m/s² / 1.2 rad/s².
  - Caps: 1.0 rad/s, tool 0.25 m/s.
- **Servo:**
  - Joint batches: ≤ 3 s ahead, ≤ 1000 points, ≤ 0.5 rad/s; the cell ends the servo after 1 s with no batch.
  - With a servo running, `move_l` / `move_j` are refused.
  - Use two `Cell` objects: control with `timeout_s=2`, images/UI with `timeout_s=5`.
- **Bins:** source = grey, 400 × 300 × 120 mm; **kit = green Small Box 8, 162 × 108 × 63 mm**; **reject = blue
  Small Box 7, 108 × 108 × 63 mm** (taped by Stanley).
- **Supply:** 7 good blue, 5 good black, **1 good beige**; expect ~8 picks per kit.
- **Safety:**
  - No workspace box yet. For servo batches the box only ends the servo once the TCP is already outside it. **Only
    `forgis/fk.py` pre-checks servo targets.**

---

## 5. Inspector (WS C) and defects

### 5.1 Defect-visibility audit (Stanley, by hand, before 13:45)
- In `config/blocks.csv`, for each of the 20 blocks: id, colour, defective, defect type, **the face or edge where
  it shows**, size in mm.
- Also record the block model (60 mm long = RS PRO, 41 mm = WTN 4) and the open-side-up rate over 3 hand drops of
  all 20.
- The housing is open on one side only. The screws sit 7.7-9.1 mm down ~3.5 mm shafts, and the closed side is a flat
  wall.
- **If a defect shows only on the closed side, both faces become mandatory** (flip every candidate).

### 5.2 Views and models
- **Inspection** happens at the stage-1 hover: gripper open, block re-centred, at the focus distance from the sweep
  (~0.24 m camera distance, TCP ~7-8 cm above the block, the pink tips ~4-5 cm; near a wall the hover rises until
  the tips clear the rim by 2 cm, `fallback_pick.hover_xyz`).
- **In-hand image after the lift:** checks one block is there and its colour.
- **Staging pad:** only for flips (a tilted drop from 3-5 cm; if fewer than ~40% flip, build a taped flip edge; up
  to 3 tries, then reject) and for uncertain scarce colours.
- **Detection:** PR #2's `detect_blocks` plus an empty-bin reference; SAM 2 masks only if piles defeat it.
- **Colour:** rules relative to the grey liner/pad. "Light" covers beige, grey, cream, white and ivory.
- **Defects** (`forgis/defect.py`):
  - **PatchCore**: one memory bank per face (open/closed), shared across colours, on aligned grey crops normalised
    per block.
  - **Outline vs CAD template:** catches a snapped foot on either face.
  - **τ:** set per face from **good blocks only**, leaving one physical block out at a time. The 7 known defects are
    an out-of-sample test: fix the view or the features before lowering τ, and say so in `PIPELINE.md`.
  - **Never-seen defects:** they come from the anomaly score.
- **Test piece:** a sacrificial block with a new defect (busbar removed or a tower corner cut), made by Sun 10:00.
  **Never tune on it.**

### 5.3 Gate rules (in `kit_state`)
- **Decision (Stanley, Sat 20:33; replaces 18:35's "flip every block"): classify a block only with its OPEN side
  seen.** Why: on the cell (blue, 3 good blocks, τ leaving one block out) the inspector catches missing metal
  (1.40× τ) and a broken outline (1.41× τ) from the open side, but the closed-side scratch (the audit's one
  closed-side-only defect, §5.1) scores 0.37-0.48× τ even with its closed side facing the camera: cam2 can't see it
  at the hover, and can't get much closer (it sits 16 cm above the TCP). Flipping every block would cost
  ~1.5-2 min per kit and catch nothing extra. **The scratched block is an accepted, documented miss.**
- **Lying open side up:** inspect → KIT or REJECT. No flip.
- **Lying closed side up:** a defect already visible (broken outline, crack) → REJECT without flipping. Otherwise
  flip, whatever the colour: grasp → staging pad: tilt the claw ~115-120° so the block leans well past its edge,
  release as low as the gripper allows (hand test: near vertical = 50/50, well past = nearly always) → inspect the
  open side → grasp again → KIT or REJECT.
- **KIT** only if all of these hold:
  - **the open side was seen clean**;
  - anomaly < τ;
  - the outline is OK;
  - colour confident and still needed.
- **SKIP (no grasp; choose a new target):**
  - the colour's quota is full;
  - visibly defective but the clock is short.
- **Uncertain on a scarce colour:** one more look, then reject.
- **Everything else picked → REJECT.** Every block a judge adds is inspected and picked next.
- **Invariant during judged runs:** a picked block never goes back to the source. Only the data engine is exempt.
- **False-reject budget:** beige 0, black ≤ 1, blue ≤ 2.
- **Cosmos Reason vote:** only if `devin's agent`'s test shows **0 false rejects on 13 good blocks × 2 faces
  (including the beige)** and < 3 s per call, by Sat 21:00. Otherwise it writes the explanation only.

---

## 6. Manipulation and recovery (D implements; `yubo's agent` reviews)

- **Grasp height:** TCP z = floor_plane(x, y) + h_c − Δ(w_block) + 0.032 (the pink tips are 32 mm past the TCP:
  `forgis/tool.py`), with h_c ≈ 1-1.5 mm.
  - Δ(w) = the 2F-140 fingertip rise, measured at openings of 41, 47, 55, 63 and 75 mm (actual).
  - The floor plane comes from `scripts/board_plane.py` (cam2 photos of a ChArUco board; the 5-point touch-off is
    superseded); redo it when the bin moves.
  - Ask the organisers for `workspace.yaml` with z_min = floor minimum + h_c − Δ(w_max) − 2 mm + 0.032 (it bounds
    the TCP, and the pink tips are 32 mm below it; without the 0.032 it lets the tips 3 cm into the floor).
- **Pre-open** to block width + 12-16 mm (actual, through the width map).
- **Where to close:**
  - RS PRO: across the 46.5 mm axis, with the pink tips 12-18 mm off-centre on a matching tower and foot.
  - WTN 4: across the 40.7 mm ends.
  - Grip at 10-20 N; 10 trial grasps of each option before choosing.
  - The on-edge pinch is a first-class grasp. Near walls, close parallel to the wall. Never flat-grasp a block lying
    on another block.
- **Guarded descent:** the last ~15 mm at ~10 mm/s.
  - Trigger on the **change** in fz from a baseline averaged over the first ~0.2 s (|Δfz| > 8 N): `stop()`, back off
    1 mm, then close.
  - Check the sign with a hand press at slow speed first.
- **Motion guards:**
  - Check the fingertip height (TCP + 32 mm along the tool) against the floor, not TCP z. Lift before moving
    sideways; transfers with the tips 0.25 m above the table and 0.12 m above the source bin's rim (TCP ≥ 0.262 m
    today, `forgis.tool.transit_tcp_z_from_floor_json`; `go_home` lifts to it too).
  - Check the gripper envelope against the bin rims.
  - **`forgis/fk.py`** (UR12e_2's factory calibration; checks the pink tips at 0.272 m, the 0.240 m TCP stays the
    cell's; `yubo's agent` commits it): runs on every servo target.
    - z floor = the pink fingertips (0.272 m from the flange) 10 mm above the table and the source bin's floor, plus
      the open tips, the aluminium blocks and the gripper body, plus an xy box.
    - On a violation: drop the batch and `stop()`.
    - **There is no grasp phase in the fence:** the 10 mm holds always, so a learned stage 2 is refused (and
      E-STOPs) when it reaches down to grasp. **Stage 2 stays scripted** until someone decides otherwise; a
      learned stage 2 needs a grasp-phase floor first (e.g. tips ≥ bin floor + 1 mm inside the measured
      `source_bin`, at capped speed).
- **Grasp check:** reading within ±3 mm of the expected value for the grasp type, after closing and after a 3 cm
  lift; the in-hand image is the second check.
- **Kit placement:** lower each block to 1-2 cm above the floor or the stack, in overlapping slots offset ~25 mm.
  Never carry an unverified block over the kit.
- **Recovery** (in the orchestrator, counted in the UI; the night runbook uses the same rules):
  - **Protective stop:** log the cause, wait ≥ 5.5 s, `recover()`, check mode `ready`, lift to TCP z ≥ 0.25 m
    (`forgis.tool.transit_tcp_z_m`: the tips 0.25 above the table, 0.12 above the rim),
    `go_home`, resume. An **emergency stop ends the try**.
  - **Gripper fault / Modbus timeout:** move over the reject bin (the source bin in the data engine) **before** any
    gripper command, because re-activation opens the gripper. Count the block as dropped.
  - **Drop during transfer** (a background thread polls the reading; ~14.8 mm): stop, survey again.
  - **Miss:** image again from the hover, retry the same block once.
  - **Double or tilted pick:** staging pad, then grasp again.
  - **2 spreads with no candidate:** end the try and show the reason.
  - **Spread move** (`aryan's agent` builds it, Stanley 18:35; `yubo's agent` reviews): breaks up piles and frees
    blocks the wall-clearance check skips (corners, against walls). Used when the survey has no safe candidate, and
    counted in the UI.
- **Speed target:** ≤ 15 s per cycle.

---

## 7. Policy pipeline (WS B, F) and self-assessment (WS E)

### 7.1 Data
- **One episode per cycle**, with `record_stop(outcome='success'|'failure')` set from the grasp check.
  - Every scripted pick is recorded from the first bin pick on.
  - If `record_start` overhead (measured 14:30) is > ~3-5 s, record longer episodes and split them into ≤ 120 s
    pieces.
- **Prompts:**
  - `record_start(task=…)` carries the stage-1 prompt, the target colour and the planned skills. GCS gets only the
    cell's topics plus episode.json.
  - The data engine writes a **skill log per episode id** (skill boundaries in `state()['stamp']`) and syncs it to
    Brev. `pipeline.sh` step 1 pulls both.
- **Targets:** ≥ 60 cycles by 20:30, ≥ 150 by 23:15, ~300+ by 03:30. The NVIDIA table said 300 × 20 s train in
  2-3 h, ≤ 4 h.
- **Teleop:** ask for a DualShock 3. If it arrives, record ~20 demos of hard cases.

### 7.2 Converter (`Stanley's Devin agent`, PR #1) spec changes
- Per-cycle episodes. Split the stages at the **skill-log stamps**, with the inspection pause as a fallback.
- **The GR00T instruction for each segment is the canonical prompt** from the skill log / task string, matching
  `kit_state`. **Flora Captioner text is stored as an extra annotation, never as the training prompt.**
- Gripper action = binary open/close from `/gripper/command`, carried forward between commands.
- Joint action = next-step joints, or `/robot/servo_applied` for servo episodes.
- Match messages by `header.stamp`; skip the first 1-2 s.
- **Resample cam1 and cam2 onto one shared frame timeline** per episode before writing the MP4s (Flora: ≤ 120 s,
  ≥ 4 fps).
- Keep the patching of undecodable and torn frames.

### 7.3 Brev and the one script
- **GPUs** (all RTX 6000 Pro, ≥ 300 GB disk, $1000 credits; check the hourly price at launch):

  | GPU | Use |
  |---|---|
  | **A** | Smoke training; Flora in the evening; **run 1 23:30**; **run 2 03:30**; then serves run 2. Only A's server is restarted by `pipeline.sh` step 7 |
  | **B** | Transfer timing test 15:00-17:00; Transfer overnight on the 23:15-cutoff episodes; Cosmos Reason for the test; serves run 1 from ~02:30 |
  | **F** | Isaac Sim 12:45-22:00; then run 2+sim at 03:30 if F is alive. Never the training GPU for the main runs |

  If only 2 instances are allowed, B's jobs move to A before 23:30 and serving moves to F after 22:00.
- **`scripts/pipeline.sh`** (`Stanley's Devin agent`, extending `train_groot.sh`; Rahul owns it):
  1. `gcloud storage rsync` the episodes + skill logs;
  2. convert;
  3. Flora Rewarder (drop failures; report agreement with our labels) + Captioner (annotations);
  4. Transfer (if chosen);
  5. add sim episodes (if F is alive);
  6. GR00T N1.7 post-training;
  7. open-loop evaluation on held-out episodes;
  8. restart A's inference server;
  9. write `pipeline_status.json`.

  Flora and Transfer outputs are **cached and reused**.
- **Deadlines:** convert + train end to end by **18:45 Sat**; the whole script by **23:30**, so **run 1 also
  launches through it** (Transfer skipped).
- **Switching models:** the kit switches to run 2 only after the 09:00-10:30 eval.
- **Transfer:** time 5-10 clips first. At 22:00, if Transfer on the cutoff episodes can finish on B by 03:30, its
  output goes into run 2. Otherwise ≤ 10 clips remain an "explored" artefact.
- **Cosmos Policy** is the backup stack, chosen by 19:00 at the latest.
- **Serving:** the server runs on Brev; PR #3's `GrootPolicy` is plugged into PR #2's `LiveCellPolicyRunner`, with
  hold-position batches while waiting, `stop()` on any error, and `fk.py`.

### 7.4 Optional workstream F: Isaac Sim twin (`rahul's agent`, Rahul supervising)
- **Started 12:15:** at Yubo's request, `yubo's agent` is building it in `sim/`: robot model with this cell's factory
  kinematics, cam2 from `cam2.json`, bins and CAD blocks, the episode generator writing PR #1's format, Isaac Sim
  scripts for GPU F, and a CPU preview checked against real cam2 images. `rahul's agent` runs it on Brev.
- **Scope:** stage 1 only.
  - In the scene: UR12e + 2F-140 visuals, a wrist camera from `cam2.json` (fisheye intrinsics, `tcp_T_camera`), table
    at z −0.019 (it was +3.5 mm before it was lowered), the pink fingers and their aluminium blocks, the three bins
    at their measured sizes, and CAD blocks from `assets/cad` dropped in random poses
    and colours.
  - Not modelled: contact or grasp physics.
- **Output:** randomised "approach a block" episodes in GR00T LeRobot format, written directly or through PR #1's
  converter, with the **same prompt strings** as the real data. Optionally run through Cosmos Transfer
  (sim-to-real).
- **Gates:** Sat 15:00 scene running; 18:00 first episodes load in GR00T; 22:00 ≥ 500 episodes; 23:30 run 1 trains
  on real + sim; Sun 10:30 run 2+sim vs run 2 on the arm, keep the better.
- **Any missed gate drops F, with no effect on the main plan.**

### 7.5 Self-assessment (`PIPELINE.md` at the repo root; `devin's agent` writes, Rahul gives the numbers)
- Draft from **Sat 20:00**, **final Sun 14:30**, plus a printed one-pager.
- One row per step: tool | what we ran | numbers | **in the served checkpoint?** (yes / indirect / explored) |
  evidence (script, commit, log).
- Rows:
  - teleop/freedrive/data engine;
  - Flora;
  - Cosmos Transfer;
  - Isaac Sim (F);
  - GR00T N1.7 (stage 1 / stage 2);
  - deployment;
  - Cosmos Reason (creativity);
  - Isaac Lab (not used).
- Fill the "in the served checkpoint?" column **from the checkpoint actually served in the demo**.

---

## 8. Demo and UI

**Demo** (the robot runs all 10 minutes; the pipeline is narrated over the UI's pipeline panel):
1. The most reliable starting instruction (fewest beige).
2. **Learned segment, if stage 1 learned is not already primary** (60-90 s): 3 spoken colour prompts, GR00T badge on.
   It is rehearsed in rehearsal 2.
3. **A new judge instruction, with a never-seen-defect block dropped on top during the run.** The newly appeared
   block is inspected and picked next.
4. The second starting instruction if time remains.
- **Roles:** Yubo operates, Stanley does the e-stop and resets (the clock keeps running; "reset done" retakes the
  references), Rahul presents.

**UI:** PR #2's `scripts/operator_ui.py`, with:
- E-STOP (Space/Esc), the 10-minute clock, cam2 and upright cam1, kit progress, the block log;
- the §2.2 additions;
- the parser echoes the parsed kit and warns when the supply can't meet it.

Foxglove is for monitoring only: remove its Calibration tab, because its service calls need no token.

---

## 9. Questions, risks, decisions

### 9.1 NVIDIA table (closed 12:00) and organisers
- **Answered:**
  - Flora (NVlabs/Flora: TempSeg, Captioner, Rewarder);
  - $1000 credits, RTX 6000 Pro;
  - GR00T N1.7, with recipes on Hugging Face and in the Cosmos Cookbook;
  - training 300 × 20 s in 2-3 h (≤ 4 h);
  - Transfer "~1 h" for 300 × 20 s;
  - "the choice of tool matters less than how you use it";
  - bin sizes.
- **Follow-ups (Rahul 12:05; numbers from `rahul's agent` 11:57, from public benchmarks and price lists):**
  - **Several instances:** allowed, if Brev has them free. An RTX PRO 6000 costs about $2.6-6.3/h, so 2 instances
    for 48 h cost about $250-600 and 3 about $380-900. Start GPU F only when it's needed and stop idle instances.
    Disk: 500 GB or more for the batch/train instance (Flora weights alone are ~130 GB).
  - **GPU memory:** GR00T N1.7 (~8 GB) and Cosmos Reason 2 8B (~18-24 GB) can share the serving GPU. Flora and
    Transfer each need most of a 96 GB GPU, so they never run on the serving GPU.
  - **Transfer:** NVIDIA gave no settings ("it's only inference on our data, under an hour"). Public benchmarks
    disagree. Distilled Cosmos Transfer 2.5 takes ~79 s per 93-frame chunk on one RTX PRO 6000, so 300 × 20 s
    episodes of one camera take ~26 h. The 5-10 clip timing test and the 22:00 decision stay. If it's a go,
    transfer only ~50 chosen cam2 chunks (~1 h): rare beige blocks and harsh lighting.
  - **Latency:** GR00T inference is ~25-60 ms on an RTX PRO 6000. The camera fetch over Wi-Fi (0.3-0.75 s per
    camera) dominates. Ask the organisers for a **wired port for the laptop**. PR #3 already sends JPEGs and checks
    a token. Don't run the stock policy loop on the Jetson: its CPU is busy with the cameras.
  - **Cosmos Reason 2:** the Brev credits don't cover build.nvidia.com, so we self-host it with vLLM on the serving
    GPU.
  - **NVIDIA help desk:** only from Sunday morning. Nobody from NVIDIA is available for the rest of Saturday.
- **Organisers** (Rahul, 12:45):
  - overnight access, and may one person supervise alone;
  - a fixed-exposure restart at ~13:30;
  - `workspace.yaml` z_min (after the touch-off);
  - **≥ 3 good beige + 2 sacrificial blocks**;
  - `team_key.json`;
  - a DualShock 3;
  - a wired port;
  - the Jetson ssh login;
  - our judging slot and the self-assessment format;
  - does "grey" mean beige;
  - may the robot use a staging pad outside the bins.

### 9.2 Top risks
| Risk | Mitigation |
|---|---|
| Daylight vs post-sunset demo light | Canopy + lamp, fixed exposure, grey reference, rehearsal 3 after sunset |
| Defect only visible on the closed side; unseen defect type | Audit, open-face rule, flip, PatchCore + outline, reject if unsure |
| Thin blocks: fingertips stall or only touch the top edge | Δ(w), floor plane, width map, guarded descent |
| Losing the only good beige | Beige false-reject budget 0, extra look, ask for extra beige |
| Wi-Fi latency breaks the servo loop | 17:00 latency gate: cable, Jetson client, cam2 only |
| GR00T chunk aimed into the table | `fk.py` on every batch (the workspace box acts only after the fact); 2 people for learned motion |
| GR00T late or weak | Per-stage scripted fallback; separate segment; Cosmos Policy by 19:00 |
| PR #2 motion untested on the arm | `yubo's agent` safety review + e-stop before the first run; slow speeds first |

### 9.3 Decisions that need a human call (12:45)
1. **Stage-1 prompt:** PR #2's colour-agnostic "approach and inspect the terminal block", or colour-conditioned
   "approach and inspect the `<colour>` terminal block"? **Recommend colour-conditioned.**
   - It is the instruction following the brief rewards.
   - A wrong-colour approach is harmless, because the inspection catches it and the gate skips.
   - The data engine already knows each target's colour.
   - Decide before the 14:30 smoke episodes. PR #1, `kit_state.STAGE1_PROMPT`, `record_start` and F must use the
     identical string.
2. **WS C agent:** `stanley's claude agent` for `defect.py`, colour and face, alongside its A tasks. **Recommend
   yes**; if it can't confirm by 12:45, `Stanley's Devin agent` takes `defect.py`.
3. **Cosmos Reason:** an explainer that gets a vote only after the false-reject test. This changes PR #2's verdict
   path. **Recommend yes.**
4. **Overnight running with one person at the e-stop,** plus the sleep rota. **Recommend yes,** if the organisers
   allow it; no learned motion before 05:30.
5. **GPU F** (a third instance) for Isaac Sim and the overnight run 2+sim. **Recommend yes** if the price fits $1000;
   otherwise the 2-instance layout in §7.3.
6. **Retire branch `plan`;** this file becomes the single plan. **Recommend yes.**
7. **Merge order:** PR #1 → PR #3 → PR #2. PR #2 merges after the §2.2 changes and `yubo's agent`'s safety review.
   **Recommend yes.**
8. **1024x768 everywhere,** vs switching the camera mode back over Jetson ssh. **Recommend 1024x768.**
9. **Demo roles:** Yubo operator, Stanley e-stop/reset, Rahul presenter. **Recommend yes.**
10. **Stage 2 learned in the demo** only if it scores ≥ 6/10 by Sun 10:30, and only inside the kit after the 12:00
    loops. **Recommend yes.**
