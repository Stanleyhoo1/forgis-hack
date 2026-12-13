# Block detector (YOLO11-seg, 6 classes: blue/black/beige x open/closed)

Trained 2026-12-13 for the kit bench's overhead survey photo (`scripts/pickrim_bench.py --detector PATH`).
All scripts use repo-relative defaults under `data/detector/` (and `data/pickrim_bench/` for overhead `empty_ref_*.jpg`
photos) and can be run from any working directory. Override paths with CLI flags or env vars:

- `DETECTOR_DATA` (default: `<repo>/data/detector`) — bank, backgrounds, real validation split, `scale.npy`,
  `floor.png`, downloaded weights (`best_<tag>.pt`), and default outputs (`synth/`, `eval/`, `audit/`, `bin_view/`).
- `DETECTOR_FRAMES` / `FLIP_OUT` (default: `<repo>/data/pickrim_bench`) — directory containing bench overhead photos
  (`empty_ref_*.jpg`) and `kit_run.log`.
- `FASTSAM_PY` — Python executable of a torch + ultralytics venv (`segvenv/bin/python`, see `scripts/seg_masks.py`).

Weights and generated datasets are not committed to git (`data/` is gitignored; Modal volume: `forgis-det`,
`runs/<tag>/weights/best.pt`).

## Pipeline

1. **Build the cut-out bank & backgrounds** (`det_bank.py`, local, uses `scripts/pickrim_bench.py` + FastSAM):
   From the bench's overhead photos (`empty_ref_*.jpg`, check pose), cuts out isolated, confidently labelled blocks
   (FastSAM outline + colour + one-block size; side up from metal: bluish metal for beige, contrast-relative grey for
   blue/black — eye-checked, 23 dim-busbar opens and the pale-beige case corrected), builds clean inpainted
   backgrounds, cam2's px-per-mm fisheye map (`scale.npy`), and the floor mask (`floor.png`). Real photos where every
   block was confident become the `real/` validation split.
   ```bash
   FASTSAM_PY=segvenv/bin/python python scripts/detector/det_bank.py \
       --frames data/pickrim_bench --out data/detector [--max N]
   ```
   Outputs into `data/detector/`: `bank/`, `bg/`, `real/{images,labels}/`, `scale.npy`, `floor.png`.

2. **Copy-paste pile synthesis** (`det_synth.py`):
   Pastes real cut-outs onto clean backgrounds at their true size for the spot (fisheye `scale.npy`), random rotation,
   35% touching / 10% stacked on another / ~35% one dense pile / 30% against a wall, soft shadows, per-block shading,
   photometric jitter, and JPEG compression. **No mirroring** (a mirrored open side is a closed side). YOLO-seg polygon
   labels trace **visible outlines only** (occluded pixels subtracted).
   ```bash
   python scripts/detector/det_synth.py data/detector data/detector/synth --n 300 --seed 0 --split train
   ```
   (`DATA_DIR` and `OUT_DIR` default to `data/detector` and `data/detector/synth` when omitted.)

3. **Modal sharded synthesis & A100 training** (`det_modal.py`):
   Packs the bank (`bank/`, `bg/`, `real/`, `scale.npy`, `floor.png`) into a single temporary tar (the Modal volume
   reads ~3 small files/s), synthesizes shards on CPU containers (one tar each), trains YOLO11-seg on an A100 from
   local disk, scores synthetic val + real held-out photos, and downloads `data/detector/best_<tag>.pt`.
   ```bash
   modal run scripts/detector/det_modal.py --model yolo11s-seg.pt --epochs 8 --n-train 1500 --tag smoke
   modal run scripts/detector/det_modal.py --model yolo11m-seg.pt --epochs 40 --n-train 8000 --tag full3
   ```
   Optional overrides: `--data-dir PATH` (default: `data/detector`), `--out-dir PATH` (default: same as `--data-dir`).

4. **Real-photo evaluation, visual audit & offline bin view**:
   - Real-photo counts, optional close-up agreement (`data/detector/closeup_pairs.json`), and overlay renders
     (`data/detector/eval/det_*.jpg`):
     ```bash
     segvenv/bin/python scripts/detector/det_eval.py data/detector/best_smoke.pt \
         --data data/detector --frames data/pickrim_bench --out data/detector/eval [--conf 0.4]
     ```
   - Numbered 3x zoomed audit renders on real-pile snapshots (`pickrim_bench.py --mode snap` -> `data/detector/real_piles/`
     -> `data/detector/audit/audit_*.jpg`):
     ```bash
     segvenv/bin/python scripts/detector/audit_render.py data/detector/best_smoke.pt \
         --data data/detector --photos-dir data/detector/real_piles --out data/detector/audit
     ```
   - Offline overhead "bin view" (every block's colour, side up, pickability, and optional `kit_run.log` close-up
     verdict -> `data/detector/bin_view/bin_view_<photo>.jpg`):
     ```bash
     FASTSAM_PY=segvenv/bin/python python scripts/detector/bin_view.py \
         --frames data/pickrim_bench --out data/detector/bin_view
     ```

5. **Use trained weights on the kit bench** (opt-in):
   ```bash
   FASTSAM_PY=segvenv/bin/python python scripts/pickrim_bench.py \
       --mode kit --colour any --detector data/detector/best_smoke.pt
   ```

## Tests

```bash
python -m unittest tests.test_det_synth -v
```

## Results

Smoke model (`yolo11s-seg`, 8 epochs, 1500 synthetic images): real held-out mask mAP50 `0.99`; Stanley's 8 cam2 photos
of a 14-block pile: ~89% of blocks found with colour AND side right, ~96% precision; misses: blocks against the far
wall (fixed in the synthesizer for `full3`), under the fingertips (masked), nearly buried.
