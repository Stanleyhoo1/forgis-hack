"""forgis/bin_walls.py: the learned loop's source-bin wall fence, on live trial poses (2026-12-13, Yubo's GR00T B3
trials: joints from data/stage1_trials/trials.jsonl, gripper wide open, 0.1384) and in LiveCellPolicyRunner. Stub
cell only: nothing reaches the robot."""

from __future__ import annotations

import threading

import numpy as np
import pytest
from scipy.optimize import least_squares

from forgis import bin_walls as bw
from forgis import fk
from forgis.orchestrator import LiveCellPolicyRunner

OPEN = 0.1384
CLOSED = 0.0148
TRIAL = {  # end poses, joints (deg)
    "trial1_hover": [-124.69, -98.01, 127.77, -118.53, -89.89, -37.61],    # tips ~11 mm over the x_min wall's top
    "trial2_first_run_end": [-135.47, -97.34, 115.6, -107.43, -89.46, -51.02],
    "trial2_hover": [-139.9, -95.8, 126.42, -120.59, -89.16, -109.58],
    "trial3_end": [-124.15, -81.32, 101.38, -109.59, -89.43, -68.18],      # TCP (0.273, 0.716, 0.232), descending
}


def q_of(name):
    return np.radians(TRIAL[name])


def lowered(q, tcp_z):
    """Joints with the same tool orientation and TCP x/y, TCP at tcp_z (numerical IK from q)."""
    T0 = fk.fk(q)
    goal = T0[:3, 3].copy()
    goal[2] = tcp_z

    def err(x):
        T = fk.fk(x)
        return np.r_[T[:3, 3] - goal, 0.1 * (T[:3, :3] - T0[:3, :3]).ravel()]

    sol = least_squares(err, q, xtol=1e-12, ftol=1e-12)
    assert np.max(np.abs(err(sol.x))) < 1e-5
    return sol.x


def chunk(q0, q1, n=16):
    return [(q0 + (q1 - q0) * (k + 1) / n).tolist() for k in range(n)]


@pytest.mark.parametrize("name", list(TRIAL))
def test_trial_end_poses_pass(name):
    q = q_of(name)
    ok, why = bw.check_batch([q], current=q, width_m=OPEN)
    assert ok, why


def test_trial3_descending_to_tcp_013_is_refused():
    q = q_of("trial3_end")
    ok, why = bw.check_batch(chunk(q, lowered(q, 0.13)), current=q, width_m=OPEN)
    assert not ok
    assert why.startswith("wall:") and "y_max" in why and "pink fingertips" in why


def test_trial2_hover_and_lower_pass():
    q = q_of("trial2_hover")
    ok, why = bw.check_batch(chunk(q, lowered(q, 0.13)), current=q, width_m=OPEN)
    assert ok, why


def test_trial1_hover_lowered_meets_the_wall_top():
    q = q_of("trial1_hover")
    ok, why = bw.check_batch(chunk(q, lowered(q, 0.135)), current=q, width_m=OPEN)
    assert not ok and "x_min" in why


def test_live_opening_decides():
    q = q_of("trial2_first_run_end")
    batch = chunk(q, lowered(q, 0.13))
    assert not bw.check_batch(batch, current=q, width_m=OPEN)[0]
    assert not bw.check_batch(batch, current=q, width_m=None)[0]  # unknown: fully open
    assert bw.check_batch(batch, current=q, width_m=CLOSED)[0]


def test_path_from_the_measured_pose_is_checked():
    q = q_of("trial3_end")
    low = lowered(q, 0.13)
    assert not bw.check_batch([q.tolist()], current=low, width_m=OPEN)[0]  # starts in the wall: refused


def test_outer_fingers_count_when_tilted():
    walls = bw.load_walls()
    T = fk.link_frames(q_of("trial2_hover"))["tool0"].copy()
    names = {n for n, _ in bw.tool_corners(T, bw.tip_gap_m(OPEN))}
    assert {"pink fingertips", "2F-140 outer fingers", "aluminium blocks", "2F-140 body"} <= names
    # tool x along base y, the bin's centre line, deep in the bin with the gripper open: the outer fingers (64 mm
    # out + half the gap) reach the y walls before the tips' 5 mm
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=float).T
    x = 0.5 * (walls["lines"]["x_min"][0] + walls["lines"]["x_max"][0] + 0.6 * sum(
        walls["lines"][k][1] for k in ("x_min", "x_max")))
    T[:3, 3] = [x, 0.59, walls["top_z"] - 0.08 + 0.272]   # tips 80 mm below the rim, outer fingers at the rim
    ok, why = bw.check_frames([T], bw.tip_gap_m(OPEN), walls)
    assert ok, why  # the bin is 0.33 m long along y: open fingers fit


def test_draft_puts_the_walls_further_out_higher_up():
    walls = bw.load_walls()
    a, sl = walls["lines"]["x_max"]
    fa, fb, fc = walls["floor_abc"]
    y = 0.6
    x = a + sl * y                              # on the x_max wall's line (its inner face at the floor)
    for h in (0.0, 0.05, 0.10):
        p = np.array([x, y, fa * x + fb * y + fc + h])
        assert bw._wall_clearances(p, walls)["x_max"] == pytest.approx(h * walls["tan_draft"], abs=1e-9)
        assert bw._wall_clearances(p, dict(walls, tan_draft=0.0))["x_max"] == pytest.approx(0.0, abs=1e-9)
    assert walls["tan_draft"] == pytest.approx(np.tan(np.radians(5.0)))


def test_missing_walls_refuse(tmp_path):
    ok, why = bw.check_batch([q_of("trial3_end")], floor={"plane_abc": [0, 0, -0.0165]}, width_m=OPEN)
    assert not ok and "touch_off.py rim" in why
    bad = tmp_path / "floor.json"
    bad.write_text("{not json")
    assert not bw.check_batch([q_of("trial3_end")], floor=bad, width_m=OPEN)[0]


@pytest.mark.parametrize("w,gap", [(OPEN, 0.140), (CLOSED, 0.0), (None, 0.140), (0.0588, 0.05), (float("nan"), 0.140)])
def test_tip_gap(w, gap):
    assert bw.tip_gap_m(w) == pytest.approx(gap, abs=1e-3)


class _Cell:
    def __init__(self, q, width=OPEN):
        self.q, self.width, self.batches, self.events = list(q), width, [], []

    def capabilities(self):
        return {"joint_min": [-6.28] * 6, "joint_max": [6.28] * 6}

    def state(self):
        return {"position": list(self.q), "tcp_pose": [0.3, 0.6, 0.3, 1, 0, 0, 0], "mode": "ready", "stamp": 1.0,
                "moving": False}

    def gripper_state(self):
        return {"width": self.width}

    def image(self, _cam):
        import cv2
        return cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()

    def servo_start(self):
        self.events.append("servo_start")
        return "ok"

    def servo(self, t, p):
        self.batches.append(p)
        self.q = list(p[-1])
        return "ok"

    def servo_stop(self):
        self.events.append("servo_stop")
        return "ok"

    def stop(self):
        self.events.append("stop")
        return "ok"

    def gripper_stop(self):
        self.events.append("gripper_stop")
        return "ok"


def _runner(cell, goal, stop_and_go):
    def policy(obs, _task):
        return np.array(chunk(np.asarray(obs["position"]), goal, 16)), None

    return LiveCellPolicyRunner(cell=cell, policy_fn=policy, fk_checker=lambda *a, **k: (True, ""), camera_views={},
                                every_s=0.0, still_hold_s=1e9, stage1_timeout_s=0.5, stop_and_go=stop_and_go,
                                stop_and_go_settle_s=0.0, max_servo_speed_rad_s=50.0, max_servo_jump_rad=5.0)


@pytest.mark.parametrize("stop_and_go", [False, True])
def test_runner_ends_stage1_on_a_wall_chunk_without_estop(stop_and_go):
    q = q_of("trial3_end")
    cell = _Cell(q)
    res = _runner(cell, lowered(q, 0.13), stop_and_go).run_stage1("pick the blue block", threading.Event())
    assert res.error_kind == "wall_violation", res.reason
    assert "wall" in res.reason and "y_max" in res.reason
    assert cell.batches == []                   # the refused chunk was never sent
    assert "servo_stop" in cell.events and "stop" not in cell.events  # ended the servo; no E-STOP


def test_runner_sends_a_clear_chunk():
    q = q_of("trial2_hover")
    cell = _Cell(q)
    res = _runner(cell, lowered(q, 0.13), True).run_stage1("pick the blue block", threading.Event())
    assert res.error_kind != "wall_violation", res.reason
    assert cell.batches


def test_runner_uses_the_widest_of_now_and_the_asked_opening():
    q = q_of("trial2_first_run_end")
    goal = lowered(q, 0.13)
    cell = _Cell(q, width=CLOSED)

    def policy(obs, _task):
        return np.array(chunk(np.asarray(obs["position"]), goal, 16)), 0.0   # asks for wide open

    r = _runner(cell, goal, True)
    r.policy_fn = policy
    res = r.run_stage1("pick the blue block", threading.Event())
    assert res.error_kind == "wall_violation", res.reason


def _tilted_frame(theta_deg, tips_xyz):
    """base_T_tool0 with tool x along base x tilted theta about base y: the parts above the tips lean toward +x."""
    th = np.radians(theta_deg)
    Z = np.array([-np.sin(th), 0.0, -np.cos(th)])
    X = np.array([np.cos(th), 0.0, -np.sin(th)])
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = X, np.cross(Z, X), Z
    T[:3, 3] = np.asarray(tips_xyz) - 0.272 * Z
    return T


def test_a_tilted_finger_edge_crossing_the_rim_height_is_checked_where_it_crosses():
    walls = bw.load_walls()
    gate = walls["top_z"] + bw.WALL_TOP_MARGIN_M
    y, z = 0.59, gate - 0.01
    a, sl = walls["lines"]["x_max"]
    fa, fb, fc = walls["floor_abc"]
    face = a + sl * y + (z - (fa * 0.3 + fb * y + fc)) * walls["tan_draft"]
    T = _tilted_frame(20.0, [face - 0.012 - 0.005 * np.cos(np.radians(20)), y, z])
    tip = [p for n, p in bw.tool_corners(T, 0.0) if n == "pink fingertips"]
    assert min(bw._wall_clearances(p, walls)["x_max"] for p in tip) > bw.WALL_CLEARANCE_M   # the tips alone clear
    ok, why = bw.check_frames([T], 0.0, walls)
    assert not ok and "pink" in why and "x_max" in why, why


def test_fingers_opening_past_the_band_are_still_checked():
    walls = bw.load_walls()
    y, z = 0.59, walls["top_z"] - 0.03
    a, sl = walls["lines"]["x_max"]
    T = _tilted_frame(0.0, [a + sl * y - 0.005, y, z])  # axis 12 mm inside x_max (draft), open tips 63 mm past it
    ok, why = bw.check_frames([T], bw.tip_gap_m(OPEN), walls)
    assert not ok and "x_max" in why, why
    T = _tilted_frame(0.0, [a + sl * y + 0.30, y, z])   # the whole tool well past the bin
    assert bw.check_frames([T], bw.tip_gap_m(OPEN), walls)[0]


def test_a_width_range_checks_every_opening_between():
    q = q_of("trial2_first_run_end")
    batch = chunk(q, lowered(q, 0.13))
    assert not bw.check_batch(batch, current=q, width_m=(CLOSED, OPEN))[0]
    assert bw.check_batch(batch, current=q, width_m=(CLOSED, CLOSED))[0]


def test_runner_counts_an_opening_still_under_way():
    q = q_of("trial2_first_run_end")
    goal = lowered(q, 0.13)
    cell = _Cell(q, width=CLOSED)        # the reading lags: still closed
    cell.gripper_move = lambda w, f: cell.events.append(("gripper_move", w))
    calls = []

    def policy(obs, _task):
        calls.append(1)
        here = np.asarray(obs["position"])
        if len(calls) == 1:
            return np.tile(here, (16, 1)), 0.0                       # stay put, open the gripper
        return np.array(chunk(here, goal, 16)), 1.0                  # descend by the wall, asking closed

    r = _runner(cell, goal, True)
    r.policy_fn, r.stage1_timeout_s, r.step_s = policy, 5.0, 0.01
    res = r.run_stage1("pick the blue block", threading.Event())
    assert len(calls) == 2, res.reason
    assert res.error_kind == "wall_violation", res.reason


def test_a_tool_leaning_over_the_wall_from_outside_is_checked():
    walls = bw.load_walls()
    y, z = 0.59, walls["top_z"] - 0.12
    a, sl = walls["lines"]["x_max"]
    # tips 130 mm past the x_max face, low beside the bin; tilted 40 deg the body leans back into the wall
    T = _tilted_frame(-40.0, [a + sl * y + 0.13, y, z])
    ok, why = bw.check_frames([T], 0.0, walls)
    assert not ok and "x_max" in why, why


def test_a_tool_beside_the_bin_leaning_over_it_above_the_rim_passes():
    walls = bw.load_walls()
    gate = walls["top_z"] + bw.WALL_TOP_MARGIN_M
    y, z = 0.59, walls["top_z"] - 0.03
    a, sl = walls["lines"]["x_max"]
    T = _tilted_frame(-40.0, [a + sl * y + 0.165, y, z])   # fingers low beside the bin, body leaning back over the wall
    edges = bw.tool_edges(T, 0.0)
    low = [p for p in (q for _, pts in edges for q in pts) if p[2] <= gate]
    assert low and all(min(bw._wall_clearances(p, walls).values()) < -bw.WALL_BAND_M for p in low)
    assert any(min(bw._wall_clearances(p, walls).values()) > -bw.WALL_BAND_M
               for p in (q for _, pts in edges for q in pts) if p[2] > gate)
    ok, why = bw.check_frames([T], 0.0, walls)
    assert ok, why
