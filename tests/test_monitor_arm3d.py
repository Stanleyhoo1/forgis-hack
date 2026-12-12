"""The cell monitor's 3D arm (forgis/monitor/static/app.js) against forgis/fk.py.
APP_JS env var overrides the app.js checked (used here to check a copy).

1. the frames the hub sends == forgis/fk.py's (true today; guards against the two kinematics drifting apart);
2. the page draws the UR12e's real link bodies: offsets = ur_description's ur12e visual_parameters, fingertips end at
   fk.py's TCP, ghost drawn in the ghost material; at home the upper arm is 0.176 m to the side and the forearm
   points straight forward.
"""
import math
import os
import re
import unittest
from pathlib import Path

import numpy as np

from forgis import fk
from forgis.monitor import kinematics

APP_JS = Path(os.environ.get("APP_JS") or Path(__file__).resolve().parents[1] / "forgis" / "monitor" / "static" / "app.js")
NAMES = ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3", "tool0", "tcp")


def _poses(n=20, seed=3):
    rng = np.random.default_rng(seed)
    lim = np.array(fk.JOINT_LIMITS_RAD)
    return [np.radians([-90, -90, 90, -90, -90, 0])] + [rng.uniform(lim[:, 0], lim[:, 1]) for _ in range(n)]


def _const(src, name):
    m = re.search(rf"\b{name}\s*=\s*(-?[0-9.]+)", src)
    if not m:
        raise AssertionError(f"app.js has no {name}")
    return float(m.group(1))


class Arm3DTest(unittest.TestCase):
    def test_monitor_frames_match_fk(self):
        for q in _poses():
            sent = kinematics.link_frames(q)                 # what hub.py flattens into derived.frames_actual
            ref = fk.link_frames(q)
            self.assertEqual(len(sent), 9)
            for i, name in enumerate(NAMES, start=1):
                np.testing.assert_allclose(sent[i], ref[name], atol=1e-9, err_msg=name)

    def test_page_draws_real_ur12e_links(self):
        src = APP_JS.read_text(encoding="utf-8")
        ua_z, fa_z, w1_z = (_const(src, n) for n in ("UPPER_ARM_Z", "FOREARM_Z", "WRIST1_Z"))
        # ur_description config/ur12e/visual_parameters.yaml (sim/assets/make_urdf.py uses the same)
        self.assertEqual((ua_z, fa_z, w1_z), (0.1762, 0.0393, -0.135))
        self.assertAlmostEqual(_const(src, "TCP_Z"), fk.TCP_FROM_TOOL0_M)
        self.assertIn("armBodies(frames)", src)
        self.assertIn("rebuild(ghostGroup, tf, true)", src)
        f = fk.link_frames(np.radians([-90, -90, 90, -90, -90, 0]))
        upper_arm = f["upper_arm"][:3, 3] + ua_z * f["upper_arm"][:3, 2]
        forearm = ((f["wrist_1"][:3, 3] + w1_z * f["wrist_1"][:3, 2])
                   - (f["forearm"][:3, 3] + fa_z * f["forearm"][:3, 2]))
        self.assertAlmostEqual(upper_arm[0], -0.176, delta=0.002)        # the real upper arm: 0.176 m to -x
        self.assertLess(abs(math.degrees(math.atan2(forearm[0], forearm[1]))), 0.5)   # straight forward (+y)


if __name__ == "__main__":
    unittest.main()
