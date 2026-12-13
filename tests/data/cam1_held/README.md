# Real cam1 frames of a held block (`tests/test_cam1_inspect.py`)

From `data/cam1_present/` (git-ignored): `scripts/cam1_present_test.py` live runs on UR12e_2, 2026-12-13, the block
handed over at source_above and held with its tip-end face toward cam1, the tips on the block's two ends (busbar
along the jaw axis), 39-44 mm apart by the gripper reading.
Raw 1024x768 frames as `cell.image('cam1')` gives them (upside down: rotate 180 for upright), re-encoded at JPEG
quality 95 with everything outside the upright window x 360-660, y 20-400 set to grey (the pad search and the crop
live inside it; full-frame coordinates kept). `meta.json` keeps the joints at the capture and the gripper reading.

| folder | block, distance | note |
|---|---|---|
| `20261213-084537_held-near` | black, 0.20 m (held-near) | no torch; all 3 shots consistent |
| `20261213-084200_held` | black, 0.25 m | phone torch beside cam1; shot 0 shifted ~14 mm and motion-blurred (stale / settling frame) |
| `20261213-083313_held` | blue, 0.25 m | the block sits ~10 mm off the pads' axis |
| `20261213-083703_held` | black, 0.25 m | no torch: nearly invisible against the gripper |
| `20261213-082957_empty-near` | NO block, 0.25 m (empty-near) | the gripper closed on nothing (tips touching, reading 14.8 mm): an empty gripper must never pass |

All four held runs show the open face with the busbar / clamps along the jaw axis. No labels (good / defect unknown): these
test rectification only. `.gitignore`'s `data/` also matches `tests/data/`: add them with `git add -f`.

Privacy: before these frames went into git (13 Dec), people in the background were blurred. Inside the upright window, a
Gaussian blur (sigma 12 px) covers everything except the column that holds the pads and the block: window columns
100-200 (60-215 for `20261213-083313_held`, whose block sits off the pads' axis). The tests pass on the blurred frames.
