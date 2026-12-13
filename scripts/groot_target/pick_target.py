"""Read-only: survey the source bin with cam2 from where the arm stands (source_above), keep blocks at least
MIN_WALL_M from every wall of config/floor.json's source bin, pick the most central one, and print the GR00T B3
command for it. No motion: the cell is wrapped in ReadOnlyCell.
Run from the repo root (yubo/groot-target-trial):  env -u PYTHONPATH <venv>/bin/python scripts/groot_target/pick_target.py
"""
import json, sys, threading
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from dotenv import load_dotenv
load_dotenv(Path.cwd() / ".env")
from forgis.cell import connect
from forgis.learned_trial import ReadOnlyCell
from forgis.fallback_pick import FallbackPolicyRunner, detect_blocks

MIN_WALL_M = 0.07
B3_OFFSET = "0.0003,-0.0215"
sb = json.loads((Path.cwd() / "config" / "floor.json").read_text())["source_bin"]
cell = connect(timeout_s=10.0)
ro = ReadOnlyCell(cell)
fb = FallbackPolicyRunner(cell=ro, estop_cell=ro, cam_cells={})
err = fb._require_live_calibration()
if err:
    sys.exit(f"calibration: {err}")
bgr, _raw, st = fb.capture_settled_cam2(threading.Event())
if bgr is None:
    sys.exit("no decodable cam2 image")
h, w = bgr.shape[:2]
tcp = st["tcp_pose"]
print(f"tcp at ({tcp[0]:.3f}, {tcp[1]:.3f}, {tcp[2]:.3f}); bin x [{sb['x_min']:.3f}, {sb['x_max']:.3f}] y [{sb['y_min']:.3f}, {sb['y_max']:.3f}]")
ok = []
for c in detect_blocks(bgr, calib=fb.calib, empty_bin_bgr=fb.empty_bin_bgr):
    p = fb.calib.pixel_to_plane_base(c.u, c.v, w, h, tcp, floor=fb.floor, z_offset_m=fb.h_c_m)
    if p is None:
        print(f"  {c.color:6s} no xy"); continue
    x, y = float(p[0]), float(p[1])
    d = min(x - sb["x_min"], sb["x_max"] - x, y - sb["y_min"], sb["y_max"] - y)
    good = d >= MIN_WALL_M and fb.workspace.contains(p)
    print(f"  {c.color:6s} xy ({x:.4f}, {y:.4f})  nearest wall {d * 1000:5.0f} mm  {'OK' if good else 'too close / outside'}")
    if good:
        ok.append((d, c.color, x, y))
if not ok:
    sys.exit(f"NO block is >= {MIN_WALL_M * 100:.0f} cm from every wall: skip the GR00T segment (or move one block toward the middle BEFORE the judged run starts)")
d, colour, x, y = max(ok)
print(f"\nTARGET: {colour} at ({x:.4f}, {y:.4f}), {d * 1000:.0f} mm from the nearest wall")
print("COMMAND (dry run first, then the same without --dry-run):")
print(f"  python scripts/try_learned_stage1.py --colour {colour} --groot-port 5581 "
      f"--frame-server http://192.168.252.41:5570 --target {x:.4f},{y:.4f} --target-offset={B3_OFFSET} --slow 1.5 --steps 12 --timeout 10 --dry-run")
