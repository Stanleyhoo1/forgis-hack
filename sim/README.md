# sim/: digital twin of the UR12e_2 kitting cell (stage 1 only)

Workstream F in PLAN.md §7.4, and optional. It makes randomised simulated episodes of **one** skill, stage 1 ("approach
and inspect the terminal block"). In each episode the arm starts near home, moves to a still hover 7-15 cm (TCP) above
one block in the grey source bin and holds for 1 s. cam2 looks down at the block, and the gripper stays open. The
episodes use PR #1's GR00T LeRobot format, so they can be co-trained with the real ones.

**What it isn't:** no contact or grasp physics, no stage 2, no people or clutter, and the images aren't photo-real.
The CPU renderer is a geometry preview. Volume and better images come from Isaac Sim on the GPU box. Nothing
outside `sim/` depends on it, and dropping it changes nothing else.

## Folder map

| Path | What |
|---|---|
| `cell.yaml` | **Every cell fact**: robot, gripper, cameras, table, bin poses and sizes, blocks, lighting, episode settings, prompt template. No table or bin pose is hard-coded anywhere else. |
| `twin/model.py` | `Ur12e`: FK and IK from this arm's factory calibration (`assets/ur_calibration.yaml`), link poses, `camera_pose`. `CameraModel`: the cam2 fisheye from `config/calibration/cam2.json`. |
| `twin/scene.py` | `sample_scene` gives a `SceneSpec`: bins (jittered), 6-20 CAD blocks settled in the source bin (some defective), lights and exposure. |
| `twin/trajectory.py` | `approach_episode`: start, then a min-jerk approach, then a descent and a 1 s hold, at 15 fps. Every frame is checked for limits and clearance. |
| `twin/lerobot_writer.py` | `EpisodeWriter`: PR #1's dataset layout. PR #1's code is vendored from origin/pr/1 438ffec, because PR #1 isn't merged. |
| `render_local.py` | `LocalRenderer`: pyrender over EGL (CPU Mesa), with pinhole views warped to cam2's fisheye. It renders cam1 too, from a guessed pose. |
| `gen_local.py` | Local episode generator (CPU). |
| `measure_bins.py` | Measures the bin poses from **one cam2 image** at a known arm pose; `--write` puts them in `cell.yaml`. |
| `validate_cam2.py` | Renders cam2 at a real image's joints and measures the pixel offsets (gripper, bins, table). |
| `validation/` | Overlays and metrics against the real home image, plus contact sheets of generated episodes. |
| `isaac/` | Isaac Sim 6.2 side, GPU box only: `NOTES.md`, `setup_gpu_box.sh`, `smoke_test.py`, `build_scene.py`, `gen_episodes.py`, `write_dataset.py`. |
| `assets/` | Calibration, joint-limit and tool copies, the generated URDF, and `third_party/` meshes (UR10e = UR12e geometry, BSD-3; Robotiq 2F-140, BSD-2; see `third_party/SOURCES.md`). |
| `tests/` | `pytest` suite (82 tests). |

## Run it locally (WSL laptop, CPU)

```bash
cd ~/forgis-hack
uv venv sim/.venv --python 3.12                                  # once
uv pip install --python sim/.venv/bin/python -r sim/requirements.txt
sudo apt install libegl1 libgl1-mesa-dri ffmpeg                   # EGL for pyrender, ffmpeg/ffprobe for the writer
sim/.venv/bin/python -m pytest sim/tests -q                       # 82 tests, ~50 s
sim/.venv/bin/python sim/gen_local.py --n 5 --seed 1 --out /tmp/sim_ds --overwrite --sheet sim/validation/my_sheet.jpg
```

- `gen_local.py` takes about 0.5 s per frame on the laptop (cam2 + cam1), so one episode of about 90 frames takes
  about 45 s.
- It appends to an existing sim dataset at `--out`; `--start` continues the seeds. Per-episode scene and trajectory
  details go to `<out>/sim_meta/`.
- **Prompt:** `episode.prompt` in `cell.yaml` defaults to the colour-conditioned "approach and inspect the
  {colour} terminal block", with colours blue, black and beige, matching PR #2's `stage1_prompt`.
  `colour_conditioned: false` gives PR #1's colour-agnostic `STAGE1_TASK` instead. Whichever the team picks
  (PLAN.md §9.3), the sim strings must be **identical** to the real data's.
- **Co-training:** keep the sim dataset in its own folder. PR #1's `scripts/pipeline.sh` adds it as step 5 when
  `SIM_DATASET=/path` is set, and runs GR00T's `stats.py` on each dataset. By hand, run `stats.py` on the sim
  folder, then use `--dataset-path "$REAL:$SIM"`.

## After moving the table or a bin

1. With the arm still at a known pose (home is best: cam2 sees all three bins), save one cam2 frame and the joint
   state taken at the same moment. For example, `cell.image("cam2")` and `cell.state()`; `--state` accepts
   `{"position": [...]}`, `{"state": {...}}` or a calibration sample's `{"joints": [...]}`. Someone must be at the
   e-stop if the arm moves.
2. Measure, look at the overlay, then write:
   ```bash
   sim/.venv/bin/python sim/measure_bins.py IMG.jpg --state STATE.json --overlay /tmp/bins.jpg   # prints poses
   sim/.venv/bin/python sim/measure_bins.py IMG.jpg --state STATE.json --write                   # into cell.yaml
   sim/.venv/bin/python sim/validate_cam2.py IMG.jpg --state STATE.json --fit-gripper --name after_move
   ```
   - If a fit is weak, the script warns. Give that bin's rim corners by hand:
     `--corners "kit:u,v;u,v;u,v;u,v"`.
   - The source bin is searched within 0.3 m of its old pose; use `--search-m` for a bigger move. If the bins left
     the view at home, use another pose with `--joints-deg`.
3. **By hand:**
   - `measure_bins` only moves the **bins**. `table.pose` and `table.size_m` (only the rendered background) need
     editing in `cell.yaml` yourself.
   - If the table height changed, set `table.top_z` from `scripts/board_plane.py table` (`config/floor.json`
     `table_z_m`).
4. New scenes, trajectories and Isaac stages all read `cell.yaml`, so nothing else changes. The tests don't depend
   on the current bin poses.

## Run it on the GPU box (Isaac Sim)

See `isaac/NOTES.md` §6 for the full order and §1 for the install.

```bash
bash sim/isaac/setup_gpu_box.sh --dry-run && bash sim/isaac/setup_gpu_box.sh --warmup --sim-venv
source ~/isaac-venv/bin/activate
python sim/isaac/smoke_test.py --out ~/sim_out/smoke            # read report.json first
python sim/isaac/gen_episodes.py --n 20 --out ~/sim_out/stage1 --seed 1
python sim/isaac/write_dataset.py --frames ~/sim_out/stage1 --dataset ~/sim_out/lerobot_sim_stage1
```

- Scale up with `--n 500 --shard k/4`.
- None of the Isaac code has been run yet (there is no GPU here). `smoke_test.py` is its first real test: fisheye
  vs `cv2.fisheye`, URDF import vs our FK, light levels, frames/s.
- `gen_local.py` should also run on the box (GPU EGL), but this is untested.

## What is validated (2026-12-12, numbers re-checked independently)

| Check | Result |
|---|---|
| FK vs the controller's TCP, all 25 `data/calibration/cam2_run1` samples | max 0.005 mm, 0.0003 deg |
| IK round trip (300 poses near home) | 300/300 solved; same branch as the seed |
| `CameraModel` vs `cv2.fisheye.projectPoints` at 640x480 (cam2.json scaling) | < 1e-12 px |
| FK + `flange_T_camera` + lens, vs ChArUco corners in the 25 real calibration images | 0.53 px RMS, max 1.8 px over 467 corners (2048x1536); equal to the calibration's own 0.52 px |
| Rendered gripper vs the real home image (`validation/cam2_home_overlay.jpg`) | inner fingers' edges within 3.5 px; outer arms 12-20 px off (2048 wide; about 4-6 px at 640); dark-pixel IoU 0.74-0.78 (fits best at 0.85-0.9 closed). With the pink fingers drawn and labelled apart (2026-12-12, 1024 wide, g 0.9): IoU 0.77, inner links' centre edges −2.5 px, outer arms' tops (left) +7 px; `validation/` not regenerated |
| `measure_bins` on rendered images with the bins moved up to 10 cm / 10 deg | kit and reject boxes within 0.6 mm / 0.4 deg; source bin within 7 mm / 0.9 deg |
| 60 random episodes (independent FK and projection) | 60/60 feasible; peak joint speed 0.18-0.30 rad/s (cap 0.5); accel ≤ 0.96 rad/s²; all within limits; TCP ≥ rim + 3.0 cm until the descent (run before the pink fingers: now the fingertips, 32 mm under the TCP, stay ≥ rim + 3.0 cm, which `tests/test_trajectory.py` checks); hover TCP 7.0-14.9 cm above the block top (camera 23-31 cm); target ≤ 13.7 px from the image centre at 640x480 (lens valid to 281 px); last 15 frames (1 s) still; gripper open; prompt has the block's colour |
| Same with all bins moved (+8/+6 cm, +8 deg; -10/-5 cm, -10 deg) | 20/20 feasible; blocks inside the moved bin; target ≤ 11 px off centre |
| Dataset vs PR #1's converter on its own synthetic fixture | identical `info.json` features, `modality.json` and parquet schema (9 columns, same arrow types); h264 High, yuv420p, 640x480, 15 fps, GOP 15; `episodes.jsonl` and `tasks.jsonl` keys the same. Extra: `info.json` `source`/`sim` and `meta/stats.json`/`relative_stats.json` |
| 5 episodes from `gen_local.py --seed 1` (`validation/verify_episodes.jpg`) | 466 frames; `check_dataset` found 0 problems; frame counts match the video lengths; action = next state; cam1 stored upright, as PR #1's `--flip cam1` does |

The kit and reject boxes line up with the real image (IoU 0.98 and 0.93), but **this is not a check**: their poses
were fitted from that same image. The independent evidence for the camera and arm is the ChArUco and gripper rows
above.

## What is approximate (check before trusting)

- **Bin poses:**
  - Estimated from one image (2026-12-12 10:58), so re-measure after any move.
  - **Source bin size:** its rim looks 0.37 x 0.27 m in the image, against the configured 0.40 x 0.30 x 0.12 m.
    Either it is smaller or lower, or a white lip is lost to over-exposure. **Measure it with a ruler.**
  - The tapers (sloped walls) are guesses.
- **cam1 is uncalibrated:** its pose is a look-at guess and its lens a placeholder. Its renders don't look like the
  real cam1. Calibrate it, or co-train on cam2 only.
- **Blocks:**
  - Which CAD model (RS PRO 878-7496 or Wieland WTN 4) has which colour is unknown: each colour picks either
    (`blocks.colour_models`).
  - The settle is an approximate height-map drop; Isaac can re-settle with PhysX.
  - Thin CAD housings look skeletal from above.
- **Images:**
  - Simple lighting, no shadows, no people or clutter.
  - Torn GigE bands are added at random (`camera_jitter`) and mended by the writer, as PR #1 does with real data.
  - The 2F-140 model's outer links are 12-20 px (2048 wide) off the real ones.
- **Dataset gripper scale:**
  - Stored like the real episodes, on the organisers' 2F-140 widths (open 0.140, closed 0.0 m), so "open" is
    0.011, not 0.0.
  - This assumes the real `episode.json` gives those widths. If it gives none, PR #1 falls back to 0.1384 / 0.0148,
    and open is 0.0.
  - Check one real `episode.json`, then set `gripper.dataset_open_width_m` / `dataset_closed_width_m` in
    `cell.yaml` if needed.
- **Hover height** means the TCP (the cell's 0.240 m TCP, the stock 2F-140's closed fingertip ends) above the
  block's top, as in PLAN.md §5.2, not the camera. Our pink fingertips end 32 mm lower (0.272 m from the flange:
  `cell.yaml` `gripper.pink_fingers`, `forgis/tool.py`); `episode.rim_clearance_m` is for them. The model draws them
  (`<side>_pink_finger`, a tapered prism written to `assets/pink_finger.stl`, and `<side>_finger_block`, the aluminium
  block) in place of the stock pads; the renderer labels them `fingertips`, not `gripper`, so the cam2 check compares
  only the dark 2F-140 links with the real image.
- **Table height:** `table.top_z` is -0.019 since the table was lowered (2026-12-12, `scripts/board_plane.py`); the
  bins' poses in `cell.yaml` are from before that and need re-measuring (`measure_bins.py`). The reference image in
  `tests/fixtures` was taken at +0.0035, so `test_measure_bins.py` pins that.
- **Duration:** episodes are aimed at ≤ 10 s, the real stage 1's give-up time. A straight-line (Cartesian) approach
  can run a little over: 1 of 60 was 10.4 s.
- **Speed:** about 0.5 s per frame on the laptop, so 500 episodes would take about 6 h. Use Isaac for volume.

## Gates (PLAN.md §7.4; any missed gate drops F, with no effect on the main plan)

| When | Gate | Status (Sat 12 Dec, early afternoon) |
|---|---|---|
| Sat 15:00 | Isaac Sim runs the arm, gripper, bins, CAD blocks and a cam2 matching `cam2.json` | Isaac scripts are written but not run; the local twin runs |
| Sat 18:00 | First sim episodes converted and loading in GR00T | Local episodes pass the PR #1 format checks; not yet loaded in GR00T |
| Sat 22:00 | ≥ 500 sim episodes | Needs Isaac, or about 6 h of `gen_local` |
| Sat 23:30 | Run 1 trains on real + sim | Set `SIM_DATASET` for `pipeline.sh` |
| Sun 10:30 | Run 2+sim vs run 2 on the arm; keep the better | |
