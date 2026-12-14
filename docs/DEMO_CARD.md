# One-Page Presenter Demo Card — Switchgear Kitting (`UR12e_2`)

*Forgis × NVIDIA Physical AI Hackathon — Challenge 3 (Switchgear Kitting) · Demo = GR00T `B3` opening (`yubo/groot-target-trial` @ `480df6d` (= `9ce5cdb` + read-only `scripts/groot_target/pick_target.py`)) + scripted kit bench `claude/bench-final` @ `ee1769b` (frozen 16:15; `--cam1` pass-only, black gate OFF), started from the kit launcher's **Candidate run (bench-final)** button (`:8095`); proven fallback `c66828e` via `~/forgis-bench/run_kit.sh`*

---

## 0. Demo Order (≤ 10 min slot; Stanley on the hardware E-STOP throughout)
1. **GR00T opening (~1.5–2 min, Yubo's laptop; web STOP = Yubo's Cell Monitor `:8090`):**
   - `go_home.py --pose source_above` (0.1 rad/s, ~5 s) → `scripts/groot_target/pick_target.py` (read-only `cam2` survey) picks the block farthest from the bin walls (≥ 7 cm, ~3 s).
   - `try_learned_stage1.py --target X,Y` (no dry run in the demo): the arm goes home, then our post-trained GR00T N1.7 `B3` (served on our cloud GPU) streams ~9 action chunks from live `cam1` + `cam2` frames and hovers over that block (~60 s). Speed, floor and bin-wall fences check every waypoint.
   - `go_home.py` (lifts straight up, then home, ~10 s).
   - **Say:** "learned approach and hover, then scripted precision kitting". **Never** say GR00T does the kitting: the bench re-surveys and picks on its own.
   - **If skipped** (no block ≥ 7 cm from the walls) **or B3 misbehaves** (fence refusal, timeout, sinking, wrong target): tell the judges on the spot that the GR00T segment did not run as planned (the signed form ticks it FINAL), then go to step 2.
2. **Kitting (rest of the slot, Stanley's laptop):** press **Candidate run (bench-final)** on the kit launcher (`:8095`) = `run_kit_candidate.sh --repeat 0 --fast --fast-speed 0.15 --cam1`. STOP = Stanley's Cell Monitor `:8090` (Space/Esc).
3. **Expect 2–4 blocks sorted** in the slot (~3.3 min/block on a dense dump); point to the 30-min validation run below as the longer evidence.

---

## 1. What the Judges See (Live on `UR12e_2`)
- **Random layout, fully autonomous kitting:** Judges place mixed blue, black, and beige DIN-rail terminal blocks in the grey source bin at random.
- **Per-block cycle (`Candidate run` button, `--fast 0.15 m/s`, `--cam1` pass-only, `25 N` long / `60 N` short grip, low hover claw turn):**
  1. **Survey & plan:** Overhead `cam2` + FastSAM segmentation locates pickable blocks; blocks near bin walls are first moved inward using **closed-gripper wrench-sensed nudges** (`3.0 N` contact delta).
  2. **Hover close-up inspection:** Arm hovers over the target block; local recall-biased inspector (`forgis/defect.py` + `model_live.json`) classifies colour, visible face (`open`/`closed`), and defect status.
  3. **Route:** **Open & clean → KIT box** · **Defective → REJECT box** · **Closed-side up (blue) → `cam1` pass-only side presentation** (`cam1` pass → `KIT`; anything else → **rim-ledge flip**; `cam1` never rejects) · **Closed-side up (black/beige) → Rim-ledge flip** on the bin rim to expose the open face, then re-inspect.
  4. **Verify & guard:** 3-state `cam2` held/hooked/empty check after every release (`STILL STUCK` halts safely); `forgis/fk.py` (`5 mm` floor clearance), height-aware sloped bin-wall check, `cam1` 7 cm keep-out zone, and Cell Monitor (`:8090`, `~/.forgis/stop_latch`).
- **Honest scope (matches signed self-assessment):**
  - Live bench kits **any good block** until stopped (Cell Monitor STOP) or the bin is empty *(no natural-language order or 5-block quota in the live bench)*.
  - **Self-assessment split (as handed in):** `FINAL POLICY`: own teleop demonstrations (47, `B3`'s real data), GR00T N1.7 post-training (`B3`), Isaac Sim (synthetic episodes in `B3`'s data). `B3` drives **only** the opening approach + hover; the grasp and the kitting are scripted · `TRIED`: NVIDIA Flora (filtered run 2's demos, not `B3`'s), Cosmos3-Nano, GR00T `3b`/`B4` · `NOT USED`: Cosmos Transfer, Isaac Lab, whole pipeline autonomous (data to deployed policy).

---

## 2. Today's Measured Numbers (Verified Live & Sim Logs)

| Run / Test | Key Verified Metrics |
|---|---|
| **Final validation run (`15:47:54–16:18:28`)** `ee1769b`, `Candidate run` button, dense random dump | **9 sorted in 30.5 min** (7 `KIT`: 2 beige, 5 black; 2 `REJECT`: 2 blue); **3 sorted in the first 6.8 min**; 3 rim flips, 14 nudges (3× last-resort), 1 isolate, 1 beige short-grip slip caught and retried; **0 halts / 0 stuck**; `--fast` PASS (152 legs, lowest 32 mm). Stopped itself with 4 left (`cam1` keep-out + merged piles). Log: `~/forgis-bench/logs/ui_candidate_154754.log`. |
| **GR00T `B3` opening rehearsal (`15:36`)** `9ce5cdb`, Yubo's laptop | Most central block chosen by the survey; **14 mm** from the block after 9 chunks, settled at TCP z 0.103 m; no fence trips; ~75 s of arm time. |
| **Dress rehearsal (`14:00:38–14:17:47`)** `c66828e`, `--fast 0.15`, `25 N`, 9 random mixed blocks (5 closed-side up) | **2 sorted at 10 min, 5 at 16 min** (4 right, 1 known miss = `beige 1`); cleanly stopped after 3 empty cycles (4 left: 2 in `cam1` keep-out, 2 neighbour-blocked). **11/11 grips held** (`0–1 mm` drift), **6 rim flips**, **7 nudges**, **`--fast` PASS (135 legs)**, **0 halts**. |
| **Pace breakdown (rehearsal)** | Open-side-up blocks in middle: **~55–70 s/block**. Closed-side-up blocks: **~3 min/block** (rim flip → wall nudge → 2nd pick). |
| **25 N grip validation (`kit_force25`)** `c66828e`, `--fast 0.15` | **6/6 grips held** after lift, **4/4 still held** before box release (`0–1 mm` drift), **0 slips**, **`--fast` PASS (84 legs)**. *(Lowered from 50 N because 50 N bent blocks.)* |
| **GR00T N1.7 `B3` (live trials, `FINAL` for the opening)** `UR12e_2`, 3 target placements (filmed) | Target-conditioned approach errors: **26 mm** (west), **21 mm** (east), **33 mm** (north); now opens the demo with the PR #75 bin-wall fence (merged into `yubo/groot-target-trial` @ `480df6d` (= `9ce5cdb` + read-only `scripts/groot_target/pick_target.py`)). |
| **GR00T N1.7 `B4` (`TRIED` sim)** Isaac Sim 6.2, 30 rollouts (10 unseen scenes × 3 colours) | **30/30** within `30 mm` (vs `29/30` on `B3`); real-hover z drift cut from **`-31 mm`** (`B3`) to **`-3 mm/chunk`** (`B4`). |

---

## 3. Known Limits to State Proactively to Judges
- **Optical inspection limits (`cam2` hover, recall-biased — not "zero-leak"):**
  - **`beige 1`** — missing middle metal column (good/defect metal score overlaps `0–0.11` on every labelled `cam2` shot).
  - **`black 3`** — hairline crack on the black housing ridge.
  - **`blue 3`** — closed-side scratches *(known miss: open-side `cam2` cannot see the underside, and `cam1` sees the OPEN face of a closed-side-up block, so `cam1` cannot catch `blue 3` either)*.
  - **`black 1`** — single missing clamp screw recessed down a dark shaft *(opt-in `--black-metal-gate` under review: `5/5` caught offline, `0/38` good false rejects)*.
- **Workspace safety limit:** **`cam1` 7 cm keep-out corner** — the planner refuses picks/knock-offs inside `cam1`'s 7 cm keep-out zone to prevent camera collision; blocks resting there are safely left untouched. **During a judged run, do NOT move keep-out blocks by hand** *(leave them where they are and tell the judges; never touch parts during the judged slot)*.

---

## 4. What to Do on a Halt (~30 s Recovery)
1. **Confirm the arm is completely motionless** (`mode == 'ready'`; human stays on hardware E-STOP).
   - *If hardware E-STOP or protective stop tripped:* press **`Ctrl-C` in the bench terminal FIRST** — **never** reset the teach pendant while a script is still running. Clear any obstruction, reset pendant (`≥ 5.5 s` cool-down), confirm `mode == 'ready'`, then run `venv/bin/python scripts/go_home.py --pose source_above`.
2. **False `STILL STUCK` halt** *(both pink tips visually empty, block already in box)*:
   - Relaunch: press **Candidate run (bench-final)** again on the kit launcher (`:8095`). Only if running the fallback build, use a timestamped log (never overwrite the first log):
     ```bash
     ~/forgis-bench/run_kit.sh --repeat 0 --fast 2>&1 | tee -i ~/forgis-bench/logs/kit_run_$(date +%H%M%S).log
     ```
   - Already-boxed blocks stay put; counts & drop heights reset cleanly (`85 mm` kit / `145 mm` reject) and the bench continues on remaining blocks (~30 s total cost).
3. **Block actually hooked on a pink fingertip:**
   - **Never put a part in a box by hand** (touching parts into boxes can void a judged run). Stop the run and tell the judges: touching any part ends the judged run. Only after the judged run has ended, with a hand on the e-stop, take the block off the tip and **set it aside OUTSIDE the boxes**.
4. **Clean stop (end of the demo slot):**
   - Click **STOP** in Cell Monitor (`:8090`, writes `~/.forgis/stop_latch`) or press **`Ctrl-C`** in the bench terminal, confirm jaws empty, and park with `venv/bin/python scripts/go_home.py --pose source_above` (or `home`).
