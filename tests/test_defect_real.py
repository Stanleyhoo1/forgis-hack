"""forgis.defect on real cam2 hover shots (tests/data/blocks_real): fitted on the good shots only, every good shot
must pass and the defects caught today must stay caught. A change that improves the misses should update the README."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forgis import defect  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "blocks_real"
MUST_CATCH = ("blue_defect_1_open", "blue_defect_2_open", "black_defect_2_open")


class RealShotsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = defect.iter_samples([DATA])
        data, _ = defect.fit(cls.samples)
        cls.model = defect.InspectorModel(data)
        cls.verdicts = {}
        for s in cls.samples:
            cls.verdicts.setdefault(s.path.stem.split("_", 2)[2], []).append(defect.inspect(defect.read_crop(s.path), cls.model))

    def test_every_good_shot_passes(self) -> None:
        bad = [(k, v["defect_reason"]) for k, vs in self.verdicts.items() if "_good_" in k for v in vs
               if not (v["intact"] and v["confidence"] >= 0.85)]
        self.assertEqual(bad, [], "good blocks would be rejected")

    def test_known_catches_stay_caught(self) -> None:
        for label in MUST_CATCH:
            for v in self.verdicts[label]:
                self.assertFalse(v["intact"], f"{label} would be kitted: {v}")


if __name__ == "__main__":
    unittest.main()
