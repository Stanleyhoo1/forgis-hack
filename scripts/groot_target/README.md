# Target-conditioned GR00T (B3 / B4): build, train, serve

These are the scripts behind the GR00T models that take the block's position as input (`state.target`). They are
copies of the files that ran on gpu-f (`/opt/dlami/nvme/tgt/`), and their paths still point there. The live trial code
is in this branch too: `forgis/groot_client.py` (sends `state.target`), `forgis/learned_trial.py` and
`scripts/try_learned_stage1.py`.

**Weights:** private Hugging Face repo `HiPeople/forgis-groot-target`, folders `b3/checkpoint` and `b4/checkpoint`
(ask Yubo for access). They're also on gpu-f's temporary NVMe at `/opt/dlami/nvme/tgt/B3|B4/run/checkpoint-3000`,
which is lost if that box is stopped.

## Input and output
- State is single_arm (6 joints) + gripper + target (2 dims): `config/groot/ur12e_target_config.py`.
- `target` is a base-frame (x, y) in metres, as float32 with shape (1, 1, 2). Feed it as `block_xy - offset`. The
  offset is each model's calibrated bias, so the arm ends up over the block, not next to it:
  - B3: offset (0.0003, -0.0215). Never use B's offset with B3.
  - B4: offset (0.0117, -0.0148). Fitted in sim and checked on unseen scenes. After a live run that settles at E,
    use offset + (E - block).
- Cameras: cam1 turned upright and cropped (`config/cameras.json`) plus cam2, both 640x480. The fastest way to get
  them is the Jetson frame server (`--frame-server http://192.168.252.41:5570`).

## Results
- **B3 ran live** on 13 Dec at 3 block placements, in stop-and-go mode with Yubo at the e-stop. It ended 26, 21 and
  33 mm from the block, each time heading toward wherever the block had been placed, with no fence trips. The third
  run was still descending when the 10 s limit stopped it. B3 tends to sink below the hover band (sim: 6/30 dips
  below TCP z 0.08).
- **B4 has run in sim only.** It is B3's data, except that each real demo keeps its whole final hover hold. Results:
  30/30 within 30 mm on unseen scenes, 1/30 dips. On a real hover frame its z drift per chunk is -3 mm, against B3's
  -31 mm.
- Settings that keep it under the 0.5 rad/s servo fence: 12 steps per chunk. Use `--slow 1.5` (0.1 s per step) for
  B3 and `--slow 1.8` (0.12 s) for B4. With B4 at 0.1 s, 1 call in 6240 tripped.

## Live trial (someone at the e-stop)
```
ssh -N -L 5581:localhost:5561 gpu-f &   # B3; for B4 use 5562
python scripts/try_learned_stage1.py --colour blue --groot-port 5581 \
  --frame-server http://192.168.252.41:5570 --target X,Y --target-offset=0.0003,-0.0215 \
  --slow 1.5 --steps 12 --timeout 10 --dry-run   # then drop --dry-run; --from-here continues a run
```
Survey the block from `source_above`. From home, main's detector reads the whole bin as a black block.

## Limits
- **Bin-wall fence:** PR #75 (`forgis/bin_walls.py`) is merged into this branch and on by default in
  `LiveCellPolicyRunner`: every sent waypoint is checked against the source-bin walls at the live opening, and a
  refusal lifts straight up. Still pick targets >= 7 cm from the walls (`pick_target.py` does): a settled hover only
  clears the rim by 0.5-1 cm.
- Mid-approach, the model descends 64-83 mm per 16-step chunk (the demos do about 24 mm).

## Rebuild
1. `relabel_target.py`: add `state.target` (the episode's final TCP xy) to a LeRobot dataset.
2. `build_b3.py --K 4 --vcap 0.25 --hard 0.35 --idle 0.003 --keep-end 8`, or `build_b4.py`, then
   `check_b3.py` / `check_b4.py` to verify the result.
3. `launch_b3.sh` / `launch_b4.sh` wrap `train_tgt.sh`: base `nvidia/GR00T-N1.7-3B`, 3000 steps, batch 32,
   `--save-only-model --ds-weights-alpha 0 --state-dropout-prob 0`.
4. `serve_tgt.sh <checkpoint> <port>` starts a server.
5. `probe_target.py` measures the slope: how far the predicted end moves per metre of target change.
