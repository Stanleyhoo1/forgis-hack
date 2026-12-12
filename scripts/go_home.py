"""Move the arm to a named joint pose from config/poses.json (default: home), checked first. See forgis/cell.py.

    python scripts/go_home.py                 # home at 0.1 rad/s, lifting the tool clear of the table first if low
    python scripts/go_home.py --dry-run       # only check and print the plan
    python scripts/go_home.py --pose home --speed 0.2 --no-lift

Needs CELL_HOST, CELL_PORT, CELL_TOKEN in .env and cell-api + python-dotenv in your venv (see CLAUDE.md).
Someone at the cell's emergency stop whenever this moves the arm. Ctrl-C during a move stops the arm.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forgis.cell import CellError, MoveRefused, go_home  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pose", default="home")
    ap.add_argument("--speed", type=float, default=0.1, help="rad/s, at most 0.3")
    ap.add_argument("--dry-run", action="store_true", help="check and print the plan, don't move")
    ap.add_argument("--no-lift", action="store_true", help="don't lift the tool straight up first when it's low")
    ap.add_argument("--max-jump-deg", type=float, default=200.0, help="refuse if any joint travels more than this")
    args = ap.parse_args(argv)
    try:
        go_home(pose=args.pose, speed=args.speed, lift=not args.no_lift, max_jump_deg=args.max_jump_deg,
                dry_run=args.dry_run)
    except MoveRefused as e:
        print(f"refused: {e}")
        return 2
    except CellError as e:
        print(f"the cell: {e}")
        return 1
    except KeyboardInterrupt:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
