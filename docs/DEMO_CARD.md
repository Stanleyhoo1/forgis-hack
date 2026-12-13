# One-Page Presenter Demo Card — Switchgear Kitting (`UR12e_2`)

*Forgis × NVIDIA Physical AI Hackathon — Challenge 3 (Switchgear Kitting) · Final candidate `claude/bench-final` (`4a08085`+, `--cam1` pass-only, black gate OFF; proven fallback `c66828e` via `~/forgis-bench/run_kit.sh`)*

---

## 1. What the Judges See (Live on `UR12e_2`)
- **Random layout, fully autonomous kitting:** Judges place mixed blue, black, and beige DIN-rail terminal blocks in the grey source bin at random.
- **Per-block cycle (`run_kit.sh`, `--fast 0.15 m/s`, `--cam1` pass-only, `25 N` long / `60 N` short grip, low hover claw turn):**
  1. **Survey & plan:** Overhead `cam2` + FastSAM segmentation locates pickable blocks; blocks near bin walls are first moved inward using **closed-gripper wrench-sensed nudges** (`3.0 N` contact delta).
  2. **Hover close-up inspection:** Arm hovers over the target block; local recall-biased inspector (`forgis/defect.py` + `model_live.json`) classifies colour, visible face (`open`/`closed`), and defect status.
  3. **Route:** **Open & clean → KIT box** · **Defective → REJECT box** · **Closed-side up (blue) → `cam1` pass-only side presentation** (`cam1` pass → `KIT`; anything else → **rim-ledge flip**; `cam1` never rejects) · **Closed-side up (black/beige) → Rim-ledge flip** on the bin rim to expose the open face, then re-inspect.
  4. **Verify & guard:** 3-state `cam2` held/hooked/empty check after every release (`STILL STUCK` halts safely); `forgis/fk.py` (`5 mm` floor clearance), height-aware sloped bin-wall check, `cam1` keep-out capsule, and Cell Monitor (`:8090`, `~/.forgis/stop_latch`).
- **Honest scope (matches signed self-assessment):**
  - Live bench kits **any good block** until stopped (Cell Monitor STOP) or the bin is empty *(no natural-language order or 5-block quota in the live bench)*.
  - **Self-assessment split:** `TRIED`: GR00T N1.7 (`3b`, `B3`, `B4`), Isaac Sim 6.2, NVIDIA Flora, Cosmos3-Nano · `NOT USED`: Cosmos Transfer, Isaac Lab, autonomous end-to-end deployment.

---

## 2. Today's Measured Numbers (Verified Live & Sim Logs)

| Run / Test | Key Verified Metrics |
|---|---|
| **Dress rehearsal (`14:00:38–14:17:47`)** `c66828e`, `--fast 0.15`, `25 N`, 9 random mixed blocks (5 closed-side up) | **2 sorted at 10 min, 5 at 16 min** (4 right, 1 known miss = `beige 1`); cleanly stopped after 3 empty cycles (4 left: 2 in `cam1` keep-out, 2 neighbour-blocked). **11/11 grips held** (`0–1 mm` drift), **6 rim flips**, **7 nudges**, **`--fast` PASS (135 legs)**, **0 halts**. |
| **Pace breakdown (rehearsal)** | Open-side-up blocks in middle: **~55–70 s/block**. Closed-side-up blocks: **~3 min/block** (rim flip → wall nudge → 2nd pick). |
| **25 N grip validation (`kit_force25`)** `c66828e`, `--fast 0.15` | **6/6 grips held** after lift, **4/4 still held** before box release (`0–1 mm` drift), **0 slips**, **`--fast` PASS (84 legs)**. *(Lowered from 50 N because 50 N bent blocks.)* |
| **GR00T N1.7 `B3` (`TRIED` live)** `UR12e_2`, 3 target placements (filmed) | Target-conditioned approach errors: **26 mm** (west), **21 mm** (east), **33 mm** (north); held out of live kitting demo pending bin-wall fence (PR #75). |
| **GR00T N1.7 `B4` (`TRIED` sim)** Isaac Sim 6.2, 30 rollouts (10 unseen scenes × 3 colours) | **30/30** within `30 mm` (vs `29/30` on `B3`); real-hover z drift cut from **`-31 mm`** (`B3`) to **`-3 mm/chunk`** (`B4`). |

---

## 3. Known Limits to State Proactively to Judges
- **Optical inspection limits (`cam2` hover, recall-biased — not "zero-leak"):**
  - **`beige 1`** — missing middle metal column (good/defect metal score overlaps `0–0.11` on every labelled `cam2` shot).
  - **`black 3`** — hairline crack on the black housing ridge.
  - **`blue 3`** — closed-side scratches *(known miss: open-side `cam2` cannot see the underside, and `cam1` sees the OPEN face of a closed-side-up block, so `cam1` cannot catch `blue 3` either)*.
  - **`black 1`** — single missing clamp screw recessed down a dark shaft *(opt-in `--black-metal-gate` under review: `5/5` caught offline, `0/38` good false rejects)*.
- **Workspace safety limit:** **`cam1` 7 cm keep-out corner** — the planner refuses picks/knock-offs inside `cam1`'s keep-out capsule to prevent camera collision; blocks resting there are safely left untouched. **During a judged run, do NOT move keep-out blocks by hand** *(outside a judged run, or only if judges explicitly ask after the run has stopped, slide them ~10 cm toward the middle with the arm idle and relaunch)*.

---

## 4. What to Do on a Halt (~30 s Recovery)
1. **Confirm the arm is completely motionless** (`mode == 'ready'`; human stays on hardware E-STOP).
   - *If hardware E-STOP or protective stop tripped:* press **`Ctrl-C` in the bench terminal FIRST** — **never** reset the teach pendant while a script is still running. Clear any obstruction, reset pendant (`≥ 5.5 s` cool-down), confirm `mode == 'ready'`, then run `venv/bin/python scripts/go_home.py --pose source_above`.
2. **False `STILL STUCK` halt** *(both pink tips visually empty, block already in box)*:
   - Relaunch with a timestamped log (never overwrite the first log):
     ```bash
     ~/forgis-bench/run_kit.sh --repeat 0 --fast 2>&1 | tee -i ~/forgis-bench/logs/kit_run_$(date +%H%M%S).log
     ```
   - Already-boxed blocks stay put; counts & drop heights reset cleanly (`85 mm` kit / `145 mm` reject) and the bench continues on remaining blocks (~30 s total cost).
3. **Block actually hooked on a pink fingertip:**
   - **Never put a part in a box by hand** (touching parts into boxes can void a judged run). Only after the bench has exited and with a hand on the e-stop, take the block off the tip and **set it aside OUTSIDE the boxes**; tell the judges; then relaunch with the timestamped command above.
4. **Clean stop (e.g. after 5 kitted blocks or end of demo slot):**
   - Click **STOP** in Cell Monitor (`:8090`, writes `~/.forgis/stop_latch`) or press **`Ctrl-C`** in the bench terminal, confirm jaws empty, and park with `venv/bin/python scripts/go_home.py --pose source_above` (or `home`).
