# Real cam2 hover shots for the inspector (`forgis/defect.py`)

37 shots taken on the cell on 2026-12-12 (Stanley, `scripts/capture_blocks.py`), arm parked with cam2 ~27-30 cm over
the grey source bin (TCP 0.127 m, readout 11 cm), gripper open, one block at a time under the camera. Stored as the
**CompositeInspector centre crop (0.65)**, i.e. exactly what `defect.inspect()` receives at run time.

Labels: `<colour>_<good|defect>_<block id>_<face>` (`beige` = the grey WTN 4). Good blocks: blue 1-3, black 1-3,
beige 1 (the only good beige), both faces. The known defects (Stanley's audit):

| label | defect | status (main a96378f) |
|---|---|---|
| `blue_defect_1_open` | all metal parts missing | caught (~1.6x tau) |
| `blue_defect_2_open` | broken outline | caught (~1.6x tau) |
| `blue_defect_3_closed` | scratches on the closed side only | missed, accepted (not visible at this distance) |
| `black_defect_1_open` | one clamp screw missing (down its shaft) | missed (~0.67x tau) |
| `black_defect_2_open` | broken outline | caught (~1.8x tau) |
| `black_defect_3_open` | hairline crack on the middle ridge | missed (~0.71x tau) |
| `beige_defect_1_open` | middle metal column missing | missed (~0.5-0.7x tau; only one good beige to fit on) |

Use: `python -m forgis.defect fit tests/data/blocks_real --out /tmp/m.json` then
`FORGIS_DEFECT_MODEL=/tmp/m.json python -m forgis.defect eval tests/data/blocks_real`. `tests/test_defect_real.py`
keeps every good shot passing and the three caught defects caught.
