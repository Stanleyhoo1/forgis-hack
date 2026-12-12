# Terminal block CAD (Challenge 3: Switchgear kitting)

From the organisers' Drive folder: https://drive.google.com/drive/folders/14sKvCF5cWIt_QvcXljpL1c5OZVaXzMNN

Two DIN-rail feed-through terminal blocks (TS35 rail):

- **RS PRO 878-7496** (2.5 mm²): housing (open on one side), busbar, 2 box clamps, 2 M3 screws.
- **Wieland WTN 4**, item 5D.S04.0055.0 (4 mm²): housing (open on one side), busbar, 2 box clamps, 2 screws.

Within each block, all parts share one frame, in mm: X = width, Y = length, Z = up, rail feet at Z = 0. So the
parts load in place, and leaving out a clamp or screw gives a "defective" block. The metal parts are approximate.

Sizes measured from the STL meshes (mm, X × Y × Z):

| Part | RS PRO 878-7496 | Wieland WTN 4 |
|---|---|---|
| Housing | 5.1 × 60.0 × 46.5 | 6.1 × 40.7 × 40.9 |
| Busbar | 1.9 × 29.0 × 1.3 | 3.7 × 23.5 × 1.1 |
| Clamps (2) | 3.9 × 30.6 × 8.4 | 4.4 × 20.6 × 8.3 |
| Screws (2) | 3.6 × 28.1 × 9.6 | 3.4 × 19.0 × 5.9 |

## Files

- `*.stl` (binary) and `*_preview.png` are in git.
- `*.step` (STEP AP214, from Open CASCADE; includes a full `*_assembly.step` per block) are **not** in git, as they
  are ~13 MB. Fetch them into this folder, from the repo root, with:

```bash
uvx gdown --folder "https://drive.google.com/drive/folders/14sKvCF5cWIt_QvcXljpL1c5OZVaXzMNN" -O /tmp/forgis_cad
for d in DIN_rail_terminal_block_RS_878-7496 DIN_rail_terminal_block_Wieland_WTN_4; do
  cp /tmp/forgis_cad/$d/*.step assets/cad/$d/
done
```

(The Google Drive connector in Claude doesn't list the STEP/STL files; gdown does.)
