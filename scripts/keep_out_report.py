"""What forgis.fk's keep-out check (cam1 + its stack, KEEP_OUT_BOXES) would refuse, before it is turned on.

  venv/bin/python scripts/keep_out_report.py [--episodes 'data/**/episode_*.parquet']

Counts poses with any arm part inside a box over: the named poses (config/poses.json), move_j paths between every
pair of them (joint-linear, 2 deg steps), tool-down poses over the source bin (a 1 cm grid, 4 tool yaws, at
grasp, nudge, mid and transit heights; IK from source_above, the branch the bench's move_l keeps) and, with
--episodes, the measured joints of LeRobot v2 episodes (observation.state[:6]). No cell, no motion.
Needs pyyaml and scipy in the venv (sim.twin.model's IK).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forgis import fk  # noqa: E402
from forgis import tool  # noqa: E402


def worst(q) -> tuple[float, str, str]:
    return min(fk.keep_out_clearance(fk.link_frames(q)))


def tally(name: str, qs) -> None:
    res = [worst(q) for q in qs]
    bad = [r for r in res if r[0] < 0]
    tight = min(res) if res else None
    who = Counter(f"{p} / {b}" for _, p, b in bad).most_common(3)
    print(f"{name}: {len(bad)}/{len(res)} refused; closest {tight[0] * 1000:+.0f} mm ({tight[1]} / {tight[2]})"
          + (f"; refused by {who}" if who else ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", default=None, help="glob of LeRobot v2 episode parquet files")
    a = ap.parse_args(argv)

    poses = {k: np.radians(v["joints_deg"]) for k, v in json.loads((ROOT / "config/poses.json").read_text()).items()
             if isinstance(v, dict) and "joints_deg" in v}
    for k, q in poses.items():
        g = worst(q)
        print(f"pose {k}: closest {g[0] * 1000:+.0f} mm ({g[1]} / {g[2]})")
    tally("named poses", poses.values())

    path = []
    names = list(poses)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            n = max(2, int(math.ceil(np.max(np.abs(poses[y] - poses[x])) / math.radians(2))) + 1)
            path += [poses[x] + t * (poses[y] - poses[x]) for t in np.linspace(0, 1, n)]
    tally("move_j paths between named poses", path)

    sys.path.insert(0, str(ROOT / "sim"))
    from twin.model import Ur12e  # noqa: E402
    arm = Ur12e()
    floor = json.loads((ROOT / "config/floor.json").read_text())
    sb = floor["source_bin"]
    bin_z = float(floor.get("bin_floor_z_m", -0.0165))
    seed = poses["source_above"]
    heights = {"grasp (tips 5 mm)": tool.tcp_z_for_tips(bin_z + 0.005),
               "nudge (tips 16 mm)": tool.tcp_z_for_tips(bin_z + 0.016),
               "mid (TCP 0.15)": 0.15, "transit (TCP 0.262)": 0.262}
    unreachable = 0
    for hname, z in heights.items():
        qs = []
        for x in np.arange(sb["x_min"], sb["x_max"] + 1e-9, 0.01):
            for y in np.arange(sb["y_min"], sb["y_max"] + 1e-9, 0.01):
                for yaw in np.radians([0, 45, 90, 135]):
                    T = np.eye(4)
                    c, s = math.cos(yaw), math.sin(yaw)
                    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0])
                    T[:3, 3] = [x, y, z]
                    q = arm.ik(T, seed)
                    if q is None:
                        unreachable += 1
                    else:
                        qs.append(q)
        tally(f"bin grid, {hname}", qs)
    if unreachable:
        print(f"({unreachable} grid poses had no IK solution and were skipped)")

    if a.episodes:
        import pandas as pd
        files = sorted(glob.glob(a.episodes, recursive=True))
        allq = []
        for f in files:
            st = np.stack(pd.read_parquet(f, columns=["observation.state"])["observation.state"].to_numpy())[:, :6]
            tally(f"episode {Path(f).parent.name}/{Path(f).stem}", st)
            allq += list(st)
        if allq:
            tally(f"all {len(files)} episodes", allq)
    return 0


if __name__ == "__main__":
    sys.exit(main())
