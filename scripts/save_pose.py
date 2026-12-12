"""Save the arm's current joint pose under a name in config/poses.json. Moves nothing.

    python scripts/save_pose.py kit_above                        # save where the arm is now
    python scripts/save_pose.py kit_above --freedrive            # freedrive on, guide the arm by hand, Enter saves
    python scripts/save_pose.py inspect --note "10 cm over the source bin centre" --force   # overwrite
    python scripts/save_pose.py kit_above --dry-run              # print what would be saved

Then move there with: python scripts/go_home.py --pose kit_above (checked against the cell's limits).
Refuses to overwrite an existing pose (home included) without --force. Needs CELL_HOST, CELL_PORT, CELL_TOKEN in .env.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forgis.cell import POSES, CellError, connect  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", help="pose name, e.g. source_above, kit_above, reject_above, inspect")
    ap.add_argument("--freedrive", action="store_true", help="freedrive on, guide the arm, Enter saves (off after)")
    ap.add_argument("--note", default="", help="what the pose is for, stored with it")
    ap.add_argument("--force", action="store_true", help="overwrite a pose that already exists")
    ap.add_argument("--dry-run", action="store_true", help="print what would be saved, write nothing")
    args = ap.parse_args(argv)

    if not re.fullmatch(r"[a-z][a-z0-9_]*", args.name):
        print("refused: a pose name is lower case letters, digits and _, starting with a letter")
        return 2
    poses = json.loads(POSES.read_text(encoding="utf-8"))
    if args.name in poses and not args.force:
        print(f"refused: {args.name!r} already exists ({poses[args.name]['joints_deg']} deg); --force overwrites it")
        return 2

    cell = connect(timeout_s=15.0)
    try:
        if args.freedrive:
            print(f"freedrive: {cell.freedrive(True)}")
            try:
                input("guide the arm to the pose, let go, then press Enter to save (Ctrl-C cancels) ")
                state = cell.state()
            finally:
                print(f"freedrive off: {cell.freedrive(False)}")
        else:
            state = cell.state()
    except KeyboardInterrupt:
        print("\ncancelled, nothing saved")
        return 1
    except CellError as e:
        print(f"the cell: {e}")
        return 1

    joints = [round(math.degrees(v), 2) for v in state["position"]]
    tcp = [round(v, 4) for v in state["tcp_pose"]]
    entry = {"joints_deg": joints, "tcp_pose": tcp,
             "note": f"{date.today().isoformat()}: saved by save_pose.py" + (f"; {args.note}" if args.note else "")}
    print(f"{args.name}: joints {joints} deg, tool at {tcp[:3]} m (mode {state['mode']!r})")
    if args.dry_run:
        print("dry run: not written")
        return 0
    poses[args.name] = entry
    POSES.write_text(json.dumps(poses, indent=2) + "\n", encoding="utf-8")
    print(f"saved to {POSES.relative_to(POSES.parents[1])}; move there with: python scripts/go_home.py --pose {args.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
