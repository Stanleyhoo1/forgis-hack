# Block detector (YOLO11-seg, 6 classes: blue/black/beige x open/closed)

Trained 2026-12-13 for the kit bench's overhead survey photo (`pickrim_bench.py --detector PATH`).
Status: raw scripts copied from a scratch folder; **paths are still hard-coded to that scratch folder** (to be made
portable). Weights are not in git (laptop: `data/detector/best_smoke.pt`; Modal volume `forgis-det`, runs/<tag>/).

Pipeline
1. `det_bank.py`  (local, needs the bench + FastSAM): from the bench's overhead photos (`empty_ref_*.jpg`, check pose)
   cut out isolated, confidently labelled blocks (FastSAM outline + colour + one-block size; side up from metal:
   bluish metal for beige, contrast-relative grey for blue/black - eye-checked, 23 dim-busbar opens and the pale-beige
   case corrected), plus clean backgrounds (blocks inpainted out), cam2's px-per-mm map and the floor region.
   -> data/{bank,bg,real}, scale.npy, floor.png. Real photos where every block was confident = validation.
2. `det_synth.py`: copy-paste piles - cut-outs pasted at their true size for the spot (fisheye scale map), random
   rotation, 35 % touching / 10 % on another / 1/3 of images one dense pile / 30 % against a wall, soft shadows,
   per-block shading, photometric jitter, JPEG. No mirroring (a mirrored open side is a closed side). YOLO-seg labels =
   visible outlines.
3. `det_modal.py`: Modal app - uploads the bank as ONE tar (the volume reads ~3 small files/s), synthesizes shards on
   CPU containers (one tar each), trains on an A100 from local disk, scores synthetic val + the real photos,
   downloads best.pt.  `modal run det_modal.py --model yolo11m-seg.pt --epochs 40 --n-train 8000 --tag full3`
4. `det_eval.py` / `audit_render.py`: real-photo checks (counts, numbered renders for a per-block audit).
   `bin_view.py`: the overhead "bin view" (every block's colour + side + pickability from one photo).

Results (smoke model, yolo11s-seg, 8 epochs, 1500 images): real held-out mask mAP50 0.99; Stanley's 8 cam2 photos of a
14-block pile: ~89 % of blocks found with colour AND side right, ~96 % precision; misses: blocks against the far wall
(fixed in the synthesizer for full3), under the fingertips (masked), nearly buried.
