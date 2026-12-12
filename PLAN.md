# Challenge 3 plan: switchgear kitting

Draft, 2026-12-12 10:30. It combines the challenge brief, the cell docs (https://cell-api.readthedocs.io), what Yubo
found during bring-up, and Rahul's two-stage design (team chat, 10:06). Change this file when the team decides
something; chat scrolls away.

## The task

The robot takes terminal blocks from a jumbled source bin and puts exactly 5 into a kit bin, in the colours an
instruction asks for, for example "2 blue, 2 black, 1 beige". Every defective block it picks must go into a reject bin.
The run is fully autonomous, and the demo lasts 10 minutes. The judges score demonstration, run quality, pipeline
(only NVIDIA tools that feed the final policy count), UI and creativity. Without a learned policy the pipeline score is
low.

- There are 20 blocks: 10 blue, 8 black and 2 beige. 7 are defective: 3 blue, 3 black and 1 beige. That leaves
  **7 good blue, 5 good black and 1 good beige**, so we need extra beige blocks for any instruction with 2 beige.
- **Bias towards reject.** A good block in the reject bin is noted but doesn't fail the try. A defect in the kit does.
- Defects named in the brief: a missing clamp screw, a cracked side, a snapped rail foot. The judges can add **unseen**
  defects, which is a stretch goal, so the defect check can't be a closed list.

## The cell: UR12e_2

- **Arm:** UR12e, 6 joints, capped at 1.0 rad/s. Home pose is `[-90, -90, 90, -90, -90, 0]` degrees, via `forgis.cell.go_home`.
  No workspace box is set yet, so nothing keeps the tool off the table.
- **Gripper:** Robotiq 2F-140. It opens to 138.4 mm, and an empty close reads 14.8 mm, not 0. A 5-6 mm block reads
  about 20 mm, and `grip_detected` is unreliable for blocks this thin, so grasp checks need our own width threshold or
  vision.
- **Cameras:** `cam2` is the **wrist** camera, calibrated in `config/calibration/cam2.json`. `cam1` is a fixed
  wide-angle view, upside down, across the room. Both are heavily overexposed for now, and the API can't change
  exposure. Live `image()` is 2048x1536 until the first recording, then 1024x768. Episodes are 640x480 JPEG at 15 fps.
- **Network:** an image takes 0.3-0.75 s over Wi-Fi. Use the wired network for anything closed-loop.
- **Teleop:** no DualShock or SpaceMouse is plugged in yet, so `jog_start()` is refused. Until one arrives, demos are
  freedrive (`example_scripts/record_freedrive.py`). Their actions come from the next joint state.
- **Data:** kept episodes go to `gs://hackathon-nvidia/UR12e_2/<episode>/` as MCAP files, not LeRobot. We need the
  team key to download them, and a converter to LeRobot for GR00T.
- **Running a policy:** inference runs on our side, on a laptop or a Brev GPU, and the Jetson is gateway only. The servo
  takes joint batches up to 3 s ahead at up to 0.5 rad/s. Keep chunks to 0.5-1 s, wait for each `servo()` reply, and
  call `stop()` on any error. Nothing stops the arm if the laptop drops.
- **Bins:** source is a grey bin, 400 x 300 x 120 mm. The blue Small Box 7 is 108 x 108 x 63 mm, and the green Small
  Box 8 is 162 x 108 x 63 mm. We still need to decide which is the kit bin and which the reject bin.

## Approach: two stages, with a state manager in charge

The approach is Rahul's design, with the pieces named below. A single end-to-end policy can't see 2-3 mm defects at
policy resolution, can't count a kit, and can't catch defect types it has never seen. So the learned policy does the
manipulation, and the decisions sit outside it.

```
instruction "2 blue, 2 black, 1 beige"
        │
  Kit state manager (Python): colours still needed, blocks in the kit, retries
        │
  Stage 1  GR00T: "approach and inspect the terminal block"
        │   wrist cam2 10-15 cm above a block, then hold still
        ▼
  Inspector: colour (HSV), and a defect verdict from Cosmos Reason 2 on a full-resolution cam2 crop
        │   gate: intact AND confident AND colour still needed → kit, else reject (or skip if the colour is full)
        ▼
  Stage 2  GR00T: "pick the <colour> terminal block and place it in the <kit tray | reject bin>"
        │
  Check the grasp (gripper width) and the kit count → next block, or recover
```

- Episodes are **split at the inspection pause**, so stage 2's bin choice only depends on information that exists by
  then.
- **Open question: which faces can the wrist camera see?** Blocks lying flat show one side and their outline, so a
  snapped foot is likely visible, but a crack on the face against the table, or a missing screw on the closed side,
  may not be. Test this at the table with the defective blocks before relying on it. If it fails, add a second look:
  put the block down in a clear area and inspect again, or ask whether a flip is allowed.
- **Fallback:** a scripted top-down pick using the calibrated cam2 and `move_l`, time-boxed. It keeps the demo alive
  if GR00T isn't reliable in time, and the pipeline story stays with GR00T.

## NVIDIA pipeline

| Step | Tool | What we do |
|---|---|---|
| 1 Demos | Cell teleop or freedrive | Demos of stage 1 and stage 2, split at the inspection pause, with `record_stop(outcome=...)` |
| 2 Prepare | Cosmos Curator, Flora | Pull from GCS, trim, drop failures, annotate subtasks. We still need to find out what Flora is |
| 3 Augment | Cosmos Transfer | Vary lighting, surfaces and backgrounds. It helps with the overexposure too |
| 4 Simulate | Isaac Sim | Twin with the CAD blocks (`assets/cad/`) and the bins. Synthetic defect renders: remove a screw or clamp from the assembly, cut a foot or side |
| 5 Train | GR00T (or Cosmos Policy) on Brev | MCAP to LeRobot converter, then post-train on cam1, cam2, joint state and the next joints and gripper |
| 6 RL | Isaac Lab | Only if we're ahead |
| 7 Deploy | Brev or laptop, then the cell | Inference server, action chunks turned into servo batches. **One script from new data to a deployed policy**, which the brief asks for |

## Workstreams (claim one in chat)

- **Cell bring-up (Yubo, largely done):** arm, gripper, cameras, home pose, cam2 calibration.
- **A: Data collection (owner ?).** Get a teleop controller, fix the exposure or shade the table, fix the bins in
  place and record their poses. Practise demos, then record them (targets below). Confirm a downloaded episode reads
  with `example_scripts/read_episode.py`.
- **B: Data to policy (owner ?).** Brev setup, MCAP to LeRobot converter, GR00T fine-tune, inference server, servo
  policy loop (starting from `example_scripts/policy_loop.py`), and the retrain script.
- **C: Inspector and sim (Rahul is designing this).** Colour check, the Cosmos Reason verdict and gate, the
  "which faces are visible" test, the Isaac Sim twin and synthetic defects.
- **D: State manager, UI and fallback (owner ?).** Instruction parser, state machine, recovery, operator UI (start,
  big stop calling `cell.stop()`, instruction input, live cameras, kit progress, a log of each block's verdict), and
  the scripted fallback pick.

## Order of work

1. **Now:** answers from the NVIDIA table and the organisers (Rahul is asking before 12:00), a teleop device,
   exposure fixed, bins fixed in place, one episode recorded, downloaded and read end to end.
2. **Data and baselines:** about 50 demos per stage to start, with shuffled positions and every colour. Train a first
   GR00T run early, even on 30 demos, to shake out the converter and servo loop. Get the inspector working on the
   real defective blocks. Get the fallback pick working.
3. **Integrate:** state manager, GR00T and inspector run a full kit on the cell. Add demos where the policy fails.
   Build the UI.
4. **Pipeline extras:** Cosmos Transfer, Curator and Flora, Isaac Sim defects. Retrain. Add each only if it doesn't put
   the working path at risk.
5. **Rehearse:** full 10-minute runs with a shuffled bin, a new instruction and a new defect. Fix the top failure and
   repeat.

## Open questions (most are with Rahul for the NVIDIA table, 10:09)

- Flora: what it is, and does it count? Does Cosmos Reason count as a pipeline tool?
- Brev: which GPU, how many credits, which GR00T version and recipe, how long a fine-tune takes.
- A teleop controller, fixed camera exposure, a workspace box, extra beige blocks, the physical block model, bin
  placement, the GCS key and the organisers' MCAP-to-LeRobot converter.
- When is our demo slot?
