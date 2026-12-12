"""Move the arm to a named joint pose from config/poses.json (default: home), checked against the cell's limits.

    python scripts/go_home.py                 # home, at 0.1 rad/s
    python scripts/go_home.py --dry-run       # only check and print the plan
    python scripts/go_home.py --pose home --speed 0.2

Needs CELL_HOST, CELL_PORT, CELL_TOKEN in .env and cell-api + python-dotenv in your venv (see CLAUDE.md).
Someone at the cell's emergency stop whenever this moves the arm. Ctrl-C during the move stops the arm.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from cell_api import Cell, CellError
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
POSES = ROOT / "config" / "poses.json"
MAX_SPEED = 0.3  # rad/s: the cell's default joint speed; the cell itself refuses above 1.0
MAX_JUMP_DEG = 45.0  # refuse a move this large unless --far: the joint move takes no notice of obstacles


def load_pose(name: str) -> list[float]:
    poses = json.loads(POSES.read_text(encoding="utf-8"))
    if name not in poses or name.startswith("_"):
        sys.exit(f"no pose {name!r} in {POSES}; have: {', '.join(k for k in poses if not k.startswith('_'))}")
    return [float(v) for v in poses[name]["joints_deg"]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pose", default="home")
    ap.add_argument("--speed", type=float, default=0.1, help=f"rad/s, at most {MAX_SPEED}")
    ap.add_argument("--dry-run", action="store_true", help="check and print the plan, don't move")
    ap.add_argument("--far", action="store_true", help=f"allow a joint to travel more than {MAX_JUMP_DEG:g} deg")
    args = ap.parse_args(argv)
    if not 0 < args.speed <= MAX_SPEED:
        sys.exit(f"refused: 0 < --speed <= {MAX_SPEED}")

    load_dotenv(ROOT / ".env")
    cell = Cell(os.environ["CELL_HOST"], os.environ["CELL_TOKEN"], port=int(os.environ.get("CELL_PORT", 5560)),
                timeout_s=60.0)
    target_deg = load_pose(args.pose)
    caps, state = cell.capabilities(), cell.state()
    names = caps["joint_names"]
    if len(target_deg) != len(names):
        sys.exit(f"pose {args.pose!r} has {len(target_deg)} joints, the cell has {len(names)}")

    now_deg = [math.degrees(v) for v in state["position"]]
    lo = [math.degrees(v) for v in caps["joint_min"]]
    hi = [math.degrees(v) for v in caps["joint_max"]]
    bad = []
    for n, c, t, a, b in zip(names, now_deg, target_deg, lo, hi):
        ok = a <= t <= b
        print(f"{n:20s} {c:7.1f} -> {t:7.1f} deg   limits [{a:7.1f}, {b:7.1f}]  {'ok' if ok else 'OUT OF LIMITS'}")
        if not ok:
            bad.append(n)
    if bad:
        print(f"refused: {', '.join(bad)} outside the cell's limits")
        return 2
    jump = max(abs(t - c) for t, c in zip(target_deg, now_deg))
    print(f"largest joint travel {jump:.1f} deg at {args.speed} rad/s; mode {state['mode']}")
    if jump > MAX_JUMP_DEG and not args.far:
        print(f"refused: a joint travels more than {MAX_JUMP_DEG:g} deg; check the path is clear, then add --far")
        return 2
    if state["mode"] != "ready":
        print(f"refused: the arm is {state['mode']!r}, not 'ready'")
        return 2
    if args.dry_run:
        print("dry run: not moving")
        return 0

    try:
        print("move_j:", cell.move_j([math.radians(t) for t in target_deg], speed=args.speed))
    except KeyboardInterrupt:
        print("Ctrl-C:", cell.stop())
        return 1
    except CellError as e:
        print("move_j:", e)
        return 1
    final = [round(math.degrees(v), 2) for v in cell.state()["position"]]
    print(f"now at {final} deg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
