"""touching_neighbours: a segment next to the block counts as a neighbouring block only when block-sized (staged
run 6, 12-13: black 2's shadow / broken-off bit made it 'touching' with no block within 8 cm, so its REJECT was never
applied). Synthetic masks, no camera."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pickrim_bench as pb  # noqa: E402

H, W = 480, 640


def _rect(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


OWN = _rect(200, 200, 320, 290)  # a block: 120 x 90 px


def test_a_touching_block_is_a_neighbour():
    other = _rect(322, 190, 440, 285)  # a second block 2 px away
    assert pb.touching_neighbours(OWN, [OWN, other]) == (1, 0)


def test_a_small_dark_piece_next_to_it_is_not():
    shadow = _rect(320, 230, 345, 270)  # 25 x 40 px sliver along its edge: < 40 % of the block
    assert pb.touching_neighbours(OWN, [OWN, shadow]) == (0, 1)


def test_its_own_sub_segments_are_ignored():
    part = _rect(210, 210, 260, 280)  # a FastSAM piece inside the block (the metal, one half)
    assert pb.touching_neighbours(OWN, [OWN, part]) == (0, 0)


def test_a_block_far_away_is_not_touching():
    far = _rect(450, 300, 570, 390)
    assert pb.touching_neighbours(OWN, [OWN, far]) == (0, 0)


def test_a_neighbour_half_out_of_the_photo_still_counts():
    edge = _rect(322, 220, 640, 280)  # a long blob running off the photo: big enough
    assert pb.touching_neighbours(OWN, [OWN, edge]) == (1, 0)


def test_a_wall_or_shadow_segment_is_not_a_neighbour():
    """antigravity's replay (12-13): black 2's 'neighbour' was a dark wall/shadow segment 4.75-9.33x the block's area."""
    wall = _rect(0, 290, 640, 400)  # 640 x 110 px along its edge: ~6.5x the block (120 x 90)
    assert pb.touching_neighbours(OWN, [OWN, wall]) == (0, 1)


def test_two_merged_touching_blocks_still_count():
    pair = _rect(322, 200, 560, 290)  # 238 x 90 px: ~2x the block
    assert pb.touching_neighbours(OWN, [OWN, pair]) == (1, 0)


def test_a_merged_three_block_pile_still_counts():
    """Yubo's review: a 3-block pile is ~3x; at 4.0 it stays a neighbour (black 2's walls were 4.75-9.33x)."""
    pile = _rect(322, 200, 640, 300)  # 318 x 100 px: ~2.9x the block
    assert pb.touching_neighbours(OWN, [OWN, pile]) == (1, 0)


def test_a_beige_next_to_a_merged_pair_still_counts():
    """A merged RS PRO pair next to a (smaller) beige is ~3.3-4.1x the beige: still a neighbour for beige."""
    pair = _rect(322, 190, 640, 300)  # ~3.2x OWN
    big4 = _rect(322, 150, 640, 330)  # ~5.3x OWN: over 4.0, under 4.0 x 1.68
    assert pb.touching_neighbours(OWN, [OWN, pair], "beige") == (1, 0)
    assert pb.touching_neighbours(OWN, [OWN, big4], "beige") == (1, 0)
    assert pb.touching_neighbours(OWN, [OWN, big4], "blue") == (0, 1)
