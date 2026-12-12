"""forgis/tool.py: the fingertip numbers stay consistent with each other."""

import math

from forgis import tool


def test_fingertip_numbers():
    assert tool.TCP_FROM_TOOL0_M == 0.240
    assert tool.FINGERTIP_FROM_TOOL0_M == 0.272
    assert math.isclose(tool.FINGERTIP_BELOW_TCP_M, 0.032)
    assert math.isclose(tool.FINGER_BLOCK_BOTTOM_FROM_TOOL0_M, tool.FINGERTIP_FROM_TOOL0_M - tool.PINK_FINGER_LENGTH_M)


def test_tcp_tips_conversions():
    assert math.isclose(tool.tcp_z_for_tips(-0.019), -0.019 + 0.032)
    assert math.isclose(tool.tips_z_for_tcp(tool.tcp_z_for_tips(0.1)), 0.1)
    tips = tool.tips_from_tcp((0.5, -0.2, 0.3), (0.0, 0.0, -1.0))  # tool pointing straight down
    assert all(math.isclose(a, b) for a, b in zip(tips, (0.5, -0.2, 0.3 - 0.032)))


def test_transit_height():
    assert tool.transit_tcp_z_m() == 0.25
    assert math.isclose(tool.transit_tcp_z_m(table_z_m=-0.019), -0.019 + 0.25 + 0.032)
    assert math.isclose(tool.transit_tcp_z_m(table_z_m=-0.019, wall_top_z_m=0.2), 0.2 + 0.12 + 0.032)


def test_reach_below():
    assert tool.reach_below_m(0.0) == (0.0, 0.0, "")
    along, across, name = tool.reach_below_m(0.5)
    assert along >= tool.OUTER_FINGERS_FROM_AXIS_M and across > 0 and name
