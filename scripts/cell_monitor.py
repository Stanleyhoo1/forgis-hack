#!/usr/bin/env python
"""Cell monitor: a read-only-by-default web dashboard for the UR12e_2 cell.

  venv/bin/python scripts/cell_monitor.py --fake [--allow-motion]
  venv/bin/python scripts/cell_monitor.py            # real cell, read-only
  venv/bin/python scripts/cell_monitor.py --check-fk # FK vs reported TCP, exits

Never prints the cell token. Motion endpoints exist only with --allow-motion;
on --lan an access key is printed in the URL. Someone at the emergency stop
whenever --allow-motion is used.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_fk(cell, n: int = 20):
    """Read-only: sample state() n times, report FK-vs-reported TCP error."""
    import numpy as np
    from forgis.monitor.kinematics import fk_tcp, pose_error
    errs = []
    for _ in range(n):
        st = cell.state()
        fk = fk_tcp(st["position"])
        errs.append(pose_error(fk, st["tcp_pose"]))
        time.sleep(0.15)
    errs = np.array(errs)
    print(f"FK vs reported tcp_pose over {n} samples:")
    print(f"  position  max {errs[:, 0].max():.3f} mm   mean {errs[:, 0].mean():.3f} mm")
    print(f"  rotation  max {errs[:, 1].max():.4f} deg  mean {errs[:, 1].mean():.4f} deg")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fake", action="store_true", help="use the built-in FakeCell")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--lan", action="store_true", help="bind 0.0.0.0 + access key")
    ap.add_argument("--allow-motion", action="store_true",
                    help="enable motion endpoints (someone at the emergency stop)")
    ap.add_argument("--cam-fps", type=float, default=1.0)
    ap.add_argument("--state-hz", type=float, default=10.0)
    ap.add_argument("--gripper-hz", type=float, default=2.0)
    ap.add_argument("--check-fk", action="store_true",
                    help="read-only FK check against live state(), then exit")
    args = ap.parse_args()

    if args.fake:
        from forgis.monitor.fake_cell import FakeCell
        state_cell = image_cell = control_cell = FakeCell()
    else:
        from forgis.cell import connect
        state_cell = connect(timeout_s=2.0)
        image_cell = connect(timeout_s=5.0)
        control_cell = connect(timeout_s=30.0)

    if args.check_fk:
        check_fk(state_cell)
        return

    from forgis.monitor.hub import CellHub
    from forgis.monitor.server import MonitorServer

    hub = CellHub(state_cell, image_cell, control_cell,
                  state_hz=args.state_hz, gripper_hz=args.gripper_hz,
                  cam_fps=args.cam_fps, allow_motion=args.allow_motion)
    hub.start()
    server = MonitorServer(hub, host="0.0.0.0" if args.lan else args.host,
                           port=args.port, lan=args.lan)
    print(f"cell monitor: {server.url()}"
          + ("  [MOTION ENABLED - someone at the emergency stop]"
             if args.allow_motion else "  [read-only]"), flush=True)

    def _sigterm(*_):
        raise KeyboardInterrupt   # kill/SIGTERM takes the same way out as Ctrl-C
    signal.signal(signal.SIGTERM, _sigterm)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # an action runs in a daemon thread: exiting would leave the arm finishing
        # its move with nobody to stop it from here, so stop it first
        if hub._busy:
            print(f"exiting with an action running: STOP -> {hub.stop()}", flush=True)
        hub.close()


if __name__ == "__main__":
    main()
