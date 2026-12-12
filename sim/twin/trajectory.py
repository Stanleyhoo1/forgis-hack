"""Stage-1 episodes ("approach and inspect the terminal block"): from a random start near home (the survey pose) to a
still hover above one block in the source bin, cam2 looking down at it with the block near the image centre, the
gripper open. No contact. Everything from sim/cell.yaml's ``episode`` section.

    traj = approach_episode(robot, scene, target_id, rng, cfg)
    traj["t"] (T,) s, traj["joints"] (T, 6) rad, traj["gripper"] (T,) 0 open .. 1 closed, traj["prompt"], traj["meta"]

The motion, sampled at episode.fps (15):
1. still at the start for episode.start.still_s (0.2-0.6 s); the start is home plus joint_jitter_deg, kept inside the
   limits, high above the bins and looking down;
2. to the pre-hover: the hover's xy and tool orientation, the pink fingertips at least episode.rim_clearance_m above
   the source bin's rim (a joint-space move, like move_j, or a straight TCP line, like move_l: picked at random; the
   TCP stays above the rim + clearance + the 32 mm from the TCP down to the fingertips all along);
3. straight down (TCP line) to the hover, if the hover is lower than the pre-hover;
4. still at the hover for episode.hover_hold_s.
With episode.pauses, the approach stops and goes along its own path, and pauses before the descent (the real gamepad
demos move at ~30 mm/s and stop ~7 times).
Each move is minimum-jerk (zero velocity and acceleration at both ends) and timed so its fastest joint peaks at a
speed drawn from episode.typical_joint_speed_rad_s (0.2-0.3 rad/s), never above max_joint_speed_rad_s (0.5), with
the TCP at most episode.max_tcp_speed_m_s (default 0.25 m/s), accelerations about max_joint_accel_rad_s2 (1.0) and
max_tcp_accel_m_s2 (0.5) at most, and at least 0.5 s long. If the moves would take longer than episode.max_duration_s
(10 s, the real stage 1's give-up time) they run faster, up to the servo cap.

The hover: tool z straight down, the tool turned (yaw) either across the block's long axis (ready to grasp) or along
the source bin, plus hover_yaw_jitter_deg, taken modulo 180 deg nearest the start so the camera stays on the same
side. episode.hover_height_m (0.07-0.15) is the TCP (the cell's 0.240; our pink fingertips are 32 mm lower) above the
block's top, as PLAN.md 5.2's "TCP ~7-8 cm above the block" (cam2 is 0.164 m behind the TCP, so the camera is then
~0.23-0.31 m above the block, its calibrated range). The TCP's xy is solved so that cam2's ray through the image centre hits the block's top centre
plus hover_xy_jitter_m. Every frame is checked: inside the joint limits, IK continuous, and the gripper's mesh points
clear of the bins' walls, the blocks and the table (gripper_clear()).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sim.twin import model as M
from sim.twin import scene as S


class Infeasible(ValueError):
    """No valid episode for this target (unreachable, colliding or outside the limits) after the retries."""


# ----------------------------------------------------------------------------------------------- settings


def settings(cfg: dict) -> dict:
    """cell.yaml's episode section with defaults."""
    E = cfg.get("episode") or {}
    st = E.get("start") or {}
    return {
        "fps": float(E.get("fps", 15)),
        "hover_height_m": tuple(E.get("hover_height_m", (0.07, 0.15))),
        "hover_hold_s": E.get("hover_hold_s", 1.0),
        "hover_xy_jitter_m": float(E.get("hover_xy_jitter_m", 0.01)),
        "hover_yaw_jitter_deg": float(E.get("hover_yaw_jitter_deg", 20.0)),
        "yaw_modes": dict(E.get("hover_yaw_modes", {"block": 0.5, "bin": 0.5})),
        "max_joint_speed": float(E.get("max_joint_speed_rad_s", 0.5)),
        "typical_joint_speed": tuple(E.get("typical_joint_speed_rad_s", (0.2, 0.3))),
        "max_tcp_speed": float(E.get("max_tcp_speed_m_s", 0.25)),
        "max_joint_accel": float(E.get("max_joint_accel_rad_s2", 1.0)),
        "max_tcp_accel": float(E.get("max_tcp_accel_m_s2", 0.5)),
        "rim_clearance_m": float(E.get("rim_clearance_m", 0.03)),
        "pre_hover_extra_m": tuple(E.get("pre_hover_extra_m", (0.0, 0.04))),
        "approach_interp": dict(E.get("approach_interp", {"joint": 0.5, "cartesian": 0.5})),
        "max_yaw_change_deg": float(E.get("max_yaw_change_deg", 60.0)),
        "max_duration_s": float(E.get("max_duration_s", 10.0)),
        "pauses": dict(E.get("pauses") or {}),
        "joint_jitter_deg": np.asarray(st.get("joint_jitter_deg", (12, 8, 10, 10, 8, 20)), float),
        "still_s": tuple(st.get("still_s", (0.2, 0.6))),
        "start_min_tcp_z_m": float(st.get("min_tcp_z_m", 0.30)),
        "start_max_tilt_deg": float(st.get("max_tilt_deg", 30.0)),
        "gripper": float(E.get("gripper", 0.0)),
        "clearance_m": float(E.get("gripper_clearance_m", 0.01)),
        "prompt": E.get("prompt") or {},
    }


def stage1_prompt(cfg: dict, colour: str | None) -> str:
    """The stage-1 prompt: episode.prompt.template with the block's colour, or the colour-agnostic string (PR #2's
    STAGE1_PROMPT) when colour_conditioned is false."""
    P = (cfg.get("episode") or {}).get("prompt") or {}
    if P.get("colour_conditioned", True) and colour:
        return str(P.get("template", "approach and inspect the {colour} terminal block")).format(colour=colour)
    return str(P.get("agnostic", "approach and inspect the terminal block"))


def _uniform(r: Any, rng: np.random.Generator) -> float:
    """A number, or uniform in a [lo, hi] range."""
    if isinstance(r, (list, tuple)):
        return float(rng.uniform(r[0], r[1]))
    return float(r)


def _pick(weights: dict, rng: np.random.Generator) -> str:
    keys = list(weights)
    p = np.array([float(weights[k]) for k in keys])
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


# ----------------------------------------------------------------------------------------------- geometry


def tool_down(yaw: float) -> np.ndarray:
    """3x3 tool orientation with z straight down and tool x at angle yaw from base x (home is yaw 0)."""
    return M.axis_angle((0, 0, 1), yaw) @ M.axis_angle((1, 0, 0), np.pi)


def tool_yaw(T: np.ndarray) -> float:
    """The angle of tool x projected on the base xy plane."""
    return float(np.arctan2(T[1, 0], T[0, 0]))


def wrap_half_turn(a: float) -> float:
    """An angle folded into (-pi/2, pi/2] (the gripper is symmetric under a half turn)."""
    return float((a + np.pi / 2) % np.pi - np.pi / 2)


def block_long_axis(cfg: dict, block: S.BlockSpec) -> float:
    """Angle (rad, base xy) of the block's longest horizontal extent (principal axis of its footprint)."""
    P = S.block_points(cfg, block.model, block.missing_parts, spacing=0.002)
    T = block.matrix()
    xy = (P @ T[:3, :3].T + T[:3, 3])[:, :2]
    xy = xy - xy.mean(0)
    w, v = np.linalg.eigh(xy.T @ xy)
    a = v[:, int(np.argmax(w))]
    return float(np.arctan2(a[1], a[0]))


_GRIPPER_PTS: dict[tuple, np.ndarray] = {}


def gripper_points(robot: M.Ur12e, g: float = 0.0, spacing: float = 0.004) -> np.ndarray:
    """(N, 3) points on the 2F-140 (every link's visual surface, area-uniform ~spacing apart, plus its vertices'
    extremes) and the cam2 housing, in tool0's frame, at gripper value g."""
    key = (id(robot), round(float(g), 4), spacing)
    if key in _GRIPPER_PTS:
        return _GRIPPER_PTS[key]
    import trimesh

    _, visuals = M.parse_urdf()
    lp = robot.link_poses(robot.home, g)
    inv = np.linalg.inv(lp["tool0"])
    rng = np.random.default_rng(0)
    pts = []
    for v in visuals:
        if not (v.link in lp and ("robotiq" in str(v.mesh) or "finger" in v.link or v.link.endswith("_optical")
                                  or v.link == "gripper")):
            continue
        if v.kind == "mesh":
            m = trimesh.load(v.mesh, force="mesh")
            m.apply_scale(v.scale)
        elif v.kind == "box":
            m = trimesh.creation.box(v.size)
        elif v.kind == "cylinder":
            m = trimesh.creation.cylinder(v.size[0], v.size[1], sections=16)
        else:
            continue
        n = max(int(m.area / spacing ** 2), 50)
        P = np.vstack([trimesh.sample.sample_surface(m, n, seed=int(rng.integers(1 << 30)))[0],
                       m.bounds, m.vertices[np.argsort(m.vertices[:, 2])[:20]]])
        T = inv @ lp[v.link] @ v.origin
        pts.append(P @ T[:3, :3].T + T[:3, 3])
    P = np.vstack(pts)
    _GRIPPER_PTS[key] = P
    return P


class Obstacles:
    """The scene's bins, blocks and table as quick point tests for the gripper (base frame)."""

    def __init__(self, cfg: dict, scene: S.SceneSpec, cell: float = 0.004) -> None:
        self.table_z = float(scene.table["top_z"])
        self.bins = []
        for b in scene.bins:
            T = S.bin_frame(b, self.table_z)
            self.bins.append((b, np.linalg.inv(T)))
        # height map of the blocks (max z per cell) over the source bin's area
        src = scene.bin("source")
        Tb = S.bin_frame(src, self.table_z)
        half = np.hypot(*src["size_m"][:2]) / 2 + 0.02
        self.origin = Tb[:2, 3] - half
        self.cell = cell
        n = int(np.ceil(2 * half / cell))
        self.height = np.full((n, n), -np.inf)
        for blk in scene.blocks:
            P = S.block_points(cfg, blk.model, blk.missing_parts, spacing=0.002)
            T = blk.matrix()
            W = P @ T[:3, :3].T + T[:3, 3]
            ij = np.floor((W[:, :2] - self.origin) / cell).astype(int)
            ok = (ij >= 0).all(1) & (ij < n).all(1)
            np.maximum.at(self.height, (ij[ok, 0], ij[ok, 1]), W[ok, 2])
        # grow each block cell by one cell (points between samples, and the gripper's own sampling)
        from scipy.ndimage import maximum_filter

        self.height = maximum_filter(self.height, size=3, mode="constant", cval=-np.inf)

    def violations(self, P: np.ndarray, margin: float) -> dict[str, int]:
        """How many base-frame points P (N, 3) are too close to each obstacle (empty dict: all clear)."""
        out: dict[str, int] = {}
        n_table = int(np.count_nonzero(P[:, 2] < self.table_z + margin))
        for b, inv in self.bins:
            L = P @ inv[:3, :3].T + inv[:3, 3]
            sx, sy, sz = b["size_m"]
            wall, taper = float(b.get("wall_m", 0.002)), float(b.get("taper_m", 0.0))
            near = (np.abs(L[:, 0]) < sx / 2 + margin) & (np.abs(L[:, 1]) < sy / 2 + margin) & (L[:, 2] < sz + margin)
            if not near.any():
                continue
            if b["role"] != "source":  # stage 1 never reaches into the kit or reject box
                k = int(np.count_nonzero(near))
            else:
                z = np.clip(L[near, 2], 0.0, sz)
                shrink = taper * (1.0 - z / sz) + wall + margin  # inner wall, sloped, plus the margin
                inside = (np.abs(L[near, 0]) < sx / 2 - shrink) & (np.abs(L[near, 1]) < sy / 2 - shrink) & \
                         (L[near, 2] > wall + margin)
                k = int(np.count_nonzero(~inside))
                # points inside the source bin are above the table: don't count them for the table
                n_table -= int(np.count_nonzero(inside & (P[near, 2] < self.table_z + margin)))
            if k:
                out[b["name"]] = k
        if n_table > 0:
            out["table"] = n_table
        ij = np.floor((P[:, :2] - self.origin) / self.cell).astype(int)
        n = self.height.shape[0]
        ok = (ij >= 0).all(1) & (ij < n).all(1)
        hb = np.full(len(P), -np.inf)
        hb[ok] = self.height[ij[ok, 0], ij[ok, 1]]
        k = int(np.count_nonzero(P[:, 2] < hb + margin))
        if k:
            out["blocks"] = k
        return out


def gripper_clear(robot: M.Ur12e, q: Any, obstacles: Obstacles, g: float = 0.0, margin: float = 0.01
                  ) -> dict[str, int]:
    """Violations (obstacle -> points) of the gripper at joints q; empty if clear."""
    T = robot.fk_flange(q)
    P = gripper_points(robot, g) @ T[:3, :3].T + T[:3, 3]
    return obstacles.violations(P, margin)


# ----------------------------------------------------------------------------------------------- motion


def min_jerk(s: np.ndarray) -> np.ndarray:
    """Minimum-jerk profile 0..1 over s in 0..1 (10 s^3 - 15 s^4 + 6 s^5)."""
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


MJ_PEAK = 1.875  # peak of d(min_jerk)/ds
MJ_ACC = 5.7735  # peak of d2(min_jerk)/ds2 (10 / sqrt(3))
_MJ_S = np.linspace(0.0, 1.0, 4001)
_MJ_U = None


def inverse_min_jerk(u: Any) -> np.ndarray:
    """s in 0..1 with min_jerk(s) = u (it is monotonic)."""
    global _MJ_U
    if _MJ_U is None:
        _MJ_U = min_jerk(_MJ_S)
    return np.interp(np.clip(np.asarray(u, float), 0.0, 1.0), _MJ_U, _MJ_S)


def with_pauses(move: tuple[float, Any], rng: np.random.Generator, pauses: dict) -> tuple[float, Any]:
    """A min-jerk move (T, q(t) = path(min_jerk(t / T))) as stop-and-go: several min-jerk legs along the SAME path
    with still pauses between them, as the real gamepad demos do (they stop ~7 times, 0.7 s median). Every frame is
    a point of the path the move was checked on, and each leg keeps the move's average and peak speed (longer legs
    than pauses["min_leg_s"] only). pauses: {count: [lo, hi], duration_s: [lo, hi], min_leg_s}; {} leaves it."""
    T, f = move[0], move[1]
    if not pauses:
        return move
    lo, hi = pauses.get("count", (0, 0))
    min_leg = float(pauses.get("min_leg_s", 0.6))
    k = min(int(rng.integers(int(lo), int(hi) + 1)), int(T // min_leg) - 1)
    if k <= 0:
        return move
    u = np.concatenate([[0.0], np.sort(rng.uniform(0.0, 1.0, k)), [1.0]])   # path fractions where it stops
    legs = np.maximum(np.diff(u) * T, min_leg)
    waits = np.array([_uniform(pauses.get("duration_s", (0.4, 3.0)), rng) for _ in range(k)])
    starts = np.concatenate([[0.0], np.cumsum(legs[:-1] + waits)])            # each leg's start time
    total = float(starts[-1] + legs[-1])

    def q_of_t(t: Any) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, float))
        i = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, k)
        frac = np.clip((t - starts[i]) / legs[i], 0.0, 1.0)                    # 1 during the pause after leg i
        path_u = u[i] + min_jerk(frac) * (u[i + 1] - u[i])
        return f(inverse_min_jerk(path_u) * T)

    return total, q_of_t


def joint_move(q0: np.ndarray, q1: np.ndarray, v_peak: float, robot: M.Ur12e | None = None,
               v_tcp: float | None = None, a_max: float = 1.0) -> tuple[float, Any]:
    """(duration, q(t)) of a min-jerk joint-space move whose fastest joint peaks at v_peak and a_max (and, given the
    robot, whose TCP stays under v_tcp: from the path's largest dp/ds)."""
    dq = q1 - q0
    big = float(np.max(np.abs(dq)))
    T = max(MJ_PEAK * big / v_peak, np.sqrt(MJ_ACC * big / a_max), 0.5)
    if robot is not None and v_tcp:
        p = np.array([robot.fk(q0 + s * dq)[:3, 3] for s in np.linspace(0, 1, 41)])
        dpds = float(np.max(np.linalg.norm(np.diff(p, axis=0), axis=1))) * 40
        T = max(T, MJ_PEAK * dpds / v_tcp)
    return T, lambda t: q0 + np.outer(min_jerk(np.asarray(t) / T), dq)


def _slerp(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    rv = M.rotvec(R0.T @ R1)
    return R0 @ M.axis_angle(rv, s * np.linalg.norm(rv)) if np.linalg.norm(rv) > 1e-12 else R0.copy()


def cartesian_path(robot: M.Ur12e, T0: np.ndarray, T1: np.ndarray, q0: np.ndarray, n: int = 60
                   ) -> np.ndarray | None:
    """(n + 1, 6) joints along the straight TCP line T0 -> T1 (slerped orientation) at uniform path steps, IK
    seeded by the previous step; None if a step fails or jumps (a branch flip)."""
    out = [np.asarray(q0, float)]
    for i in range(1, n + 1):
        s = i / n
        T = np.eye(4)
        T[:3, :3] = _slerp(T0[:3, :3], T1[:3, :3], s)
        T[:3, 3] = (1 - s) * T0[:3, 3] + s * T1[:3, 3]
        q = robot.ik(T, out[-1])
        if q is None or np.max(np.abs(q - out[-1])) > 0.25:
            return None
        out.append(q)
    return np.array(out)


def cartesian_move(robot: M.Ur12e, T0: np.ndarray, T1: np.ndarray, q0: np.ndarray, v_peak: float,
                   v_tcp: float, a_max: float = 1.0, a_tcp: float = 0.5) -> tuple[float, Any] | None:
    """(duration, q(t)) of a min-jerk straight TCP move: timed so no joint passes v_peak or about a_max (from the
    path's largest dq/ds) and the TCP stays under v_tcp and a_tcp; q(t) solves IK at each time, seeded from the
    dense path."""
    path = cartesian_path(robot, T0, T1, q0)
    if path is None:
        return None
    n = len(path) - 1
    dqds = np.max(np.abs(np.diff(path, axis=0))) * n
    L = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
    T = max(MJ_PEAK * dqds / v_peak, MJ_PEAK * L / v_tcp, np.sqrt(MJ_ACC * dqds / a_max),
            np.sqrt(MJ_ACC * L / a_tcp), 0.5)

    def q_of_t(t: Any) -> np.ndarray:
        out = []
        for ti in np.atleast_1d(t):
            s = float(min_jerk(np.array(ti / T)))
            k = min(int(round(s * n)), n)
            Ts = np.eye(4)
            Ts[:3, :3] = _slerp(T0[:3, :3], T1[:3, :3], s)
            Ts[:3, 3] = (1 - s) * T0[:3, 3] + s * T1[:3, 3]
            q = robot.ik(Ts, path[k])
            out.append(path[k] if q is None else q)
        return np.array(out)

    return T, q_of_t


# ----------------------------------------------------------------------------------------------- episode


def tips_below_tcp(robot: M.Ur12e) -> float:
    """How far our pink fingertips' ends are past the TCP along the tool's z (0.032 m; 0 without pink_fingers)."""
    return float(robot.fingertip_offset - robot.tcp_offset[2])


def sample_start(robot: M.Ur12e, rng: np.random.Generator, st: dict, obstacles: Obstacles, rim_z: float
                 ) -> np.ndarray:
    """A start near home: joint jitter, inside the limits, TCP high above the rim, tool looking down."""
    for _ in range(200):
        q = robot.home + np.radians(rng.uniform(-st["joint_jitter_deg"], st["joint_jitter_deg"]))
        if not robot.within_limits(q, margin=0.02):
            continue
        T = robot.fk(q)
        if T[2, 3] < max(st["start_min_tcp_z_m"], rim_z + st["rim_clearance_m"] + tips_below_tcp(robot) + 0.05):
            continue
        if -T[2, 2] < np.cos(np.radians(st["start_max_tilt_deg"])):
            continue
        if gripper_clear(robot, q, obstacles, st["gripper"], st["clearance_m"]):
            continue
        return q
    raise Infeasible("no start pose near home passes the checks")


def hover_target(robot: M.Ur12e, cfg: dict, scene: S.SceneSpec, block: S.BlockSpec, rng: np.random.Generator,
                 st: dict, yaw_ref: float) -> dict:
    """The hover TCP pose (4x4) and how it was chosen: tool down, yaw by mode, xy so cam2's centre ray hits the
    block's top centre (+ jitter)."""
    mode = _pick(st["yaw_modes"], rng)
    cap = np.radians(st["max_yaw_change_deg"])
    yaw_bin = float(scene.bin("source")["pose"][2]) + np.pi / 2  # tool x across the bin's long side
    yaw = yaw_bin
    if mode == "block":
        yaw = block_long_axis(cfg, block) + np.pi / 2  # fingers close across the block
        if abs(wrap_half_turn(yaw - yaw_ref)) > cap:  # too far a wrist turn for stage 1: along the bin instead
            mode, yaw = "bin", yaw_bin
    yaw = yaw_ref + wrap_half_turn(yaw - yaw_ref)
    yaw += np.radians(rng.uniform(-st["hover_yaw_jitter_deg"], st["hover_yaw_jitter_deg"]))
    yaw = yaw_ref + float(np.clip(yaw - yaw_ref, -cap, cap))
    h = _uniform(st["hover_height_m"], rng)
    top = float(block.top_z)
    target = np.array([block.centre[0], block.centre[1], top])
    target[:2] += rng.uniform(-st["hover_xy_jitter_m"], st["hover_xy_jitter_m"], 2)
    R = tool_down(yaw)
    tcp_T_cam = np.linalg.inv(robot.tool0_T_tcp) @ robot.tool0_T_camera["cam2"]
    cam = M.CameraModel.from_config(cfg, "cam2")
    ray_c = cam.unproject([[(cam.width - 1) / 2, (cam.height - 1) / 2]])[0]  # the image centre's ray
    a = R @ tcp_T_cam[:3, 3]
    d = R @ tcp_T_cam[:3, :3] @ ray_c
    p_z = top + h
    t = (top - (p_z + a[2])) / d[2]
    p_xy = target[:2] - a[:2] - t * d[:2]
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [p_xy[0], p_xy[1], p_z]
    return {"T": T, "yaw_mode": mode, "yaw": float(yaw), "hover_height_m": h, "target": target,
            "camera_above_top_m": float(p_z + a[2] - top)}


def approach_episode(robot: M.Ur12e, scene: S.SceneSpec, target_id: int, rng: np.random.Generator,
                     cfg: dict | None = None, attempts: int = 12) -> dict:
    """One stage-1 episode to block ``target_id`` (see the module docstring); raises Infeasible after ``attempts``
    random tries (start, yaw, height, interpolation) all fail the checks."""
    cfg = cfg if cfg is not None else robot.cfg
    st = settings(cfg)
    fps = st["fps"]
    block = scene.block(target_id)
    obstacles = Obstacles(cfg, scene)
    src = scene.bin("source")
    rim_z = float(scene.table["top_z"]) + float(src["size_m"][2])
    safe_z = rim_z + st["rim_clearance_m"] + tips_below_tcp(robot)   # a TCP height: the pink fingertips clear the rim
    g = st["gripper"]
    reasons: list[str] = []
    for attempt in range(attempts):
        q0 = sample_start(robot, rng, st, obstacles, rim_z)
        hov = hover_target(robot, cfg, scene, block, rng, st, tool_yaw(robot.fk(q0)))
        T_h = hov["T"]
        q_h = robot.ik(T_h, q0)
        if q_h is None or not robot.within_limits(q_h):
            reasons.append("hover unreachable")
            continue
        T_p = T_h.copy()
        T_p[2, 3] = max(T_h[2, 3] + _uniform(st["pre_hover_extra_m"], rng), safe_z)
        q_p = robot.ik(T_p, q0) if T_p[2, 3] - T_h[2, 3] > 0.005 else q_h
        if q_p is None:
            reasons.append("pre-hover unreachable")
            continue
        v_peak = min(_uniform(st["typical_joint_speed"], rng), st["max_joint_speed"])
        still = _uniform(st["still_s"], rng)
        hold = _uniform(st["hover_hold_s"], rng)
        # the real stage 1 gives up after 8-10 s: if the moves would take longer, run them faster (servo cap)
        budget = st["max_duration_s"] - still - hold
        est = joint_move(q0, q_p, v_peak)[0] + (joint_move(q_p, q_h, v_peak)[0] if q_p is not q_h else 0.0)
        if est > budget:
            v_peak = min(v_peak * est / budget, st["max_joint_speed"])
        interp = _pick(st["approach_interp"], rng)
        segs: list[tuple[str, float, Any]] = []
        move_a = None
        for kind in (interp, "cartesian" if interp == "joint" else "joint"):
            if kind == "joint":
                move_a = joint_move(q0, q_p, v_peak, robot, st["max_tcp_speed"], st["max_joint_accel"])
            else:
                move_a = cartesian_move(robot, robot.fk(q0), T_p, q0, v_peak, st["max_tcp_speed"],
                                        st["max_joint_accel"], st["max_tcp_accel"])
            if move_a is None:
                continue
            # the TCP stays above the rim + clearance and the gripper clear, all along the move
            ts = np.linspace(0, move_a[0], max(int(move_a[0] * fps * 2), 10))
            Q = move_a[1](ts)
            z_ok = all(robot.fk(qq)[2, 3] >= safe_z - 1e-6 for qq in Q)
            clear = all(not gripper_clear(robot, qq, obstacles, g, st["clearance_m"]) for qq in Q[::2])
            if z_ok and clear:
                interp = kind
                break
            move_a = None
        if move_a is None:
            reasons.append("no clear path to the pre-hover")
            continue
        q_p_end = move_a[1]([move_a[0]])[0]
        segs.append((f"approach ({interp})", *with_pauses(move_a, rng, st["pauses"])))
        if q_p is not q_h:
            move_b = cartesian_move(robot, robot.fk(q_p_end), T_h, q_p_end, v_peak, st["max_tcp_speed"],
                                    st["max_joint_accel"], st["max_tcp_accel"])
            if move_b is None:
                reasons.append("descent IK failed")
                continue
            ts = np.linspace(0, move_b[0], max(int(move_b[0] * fps * 2), 10))
            if any(gripper_clear(robot, qq, obstacles, g, st["clearance_m"]) for qq in move_b[1](ts)):
                reasons.append("descent collides")
                continue
            if st["pauses"]:   # a stop before the last move down, as the real demos do
                wait = _uniform(st["pauses"].get("duration_s", (0.4, 3.0)), rng)
                segs.append(("pause", wait, lambda t, q=q_p_end: np.tile(q, (len(np.atleast_1d(t)), 1))))
            segs.append(("descent (cartesian)", *move_b))
        traj = _sample(segs, q0, still, hold, fps)
        joints = traj["joints"]
        speed = np.abs(np.diff(joints, axis=0)) * fps
        if not all(robot.within_limits(qq) for qq in joints):
            reasons.append("outside the joint limits")
            continue
        if speed.max() > st["max_joint_speed"] + 1e-6:
            reasons.append(f"too fast ({speed.max():.3f} rad/s)")
            continue
        q_end = joints[-1]
        T_end = robot.fk(q_end)
        cam = M.CameraModel.from_config(cfg, "cam2")
        size = tuple((cfg.get("episode") or {}).get("image_size", {}).get("cam2", (640, 480)))
        cam_s = cam.scaled(*size)
        base_T_cam = robot.camera_pose(q_end, "cam2")
        block_top = [block.centre[0], block.centre[1], block.top_z]
        px = cam_s.project_world(base_T_cam, [block_top])[0]  # the block's top centre (the aim has xy jitter)
        aim = cam_s.project_world(base_T_cam, [hov["target"]])[0]
        centre = np.array([(cam_s.width - 1) / 2, (cam_s.height - 1) / 2])
        tcp = np.array([robot.fk(qq)[:3, 3] for qq in joints])
        tcp_speed = np.linalg.norm(np.diff(tcp, axis=0), axis=1) * fps
        meta = {
            "attempt": attempt, "target_id": int(target_id), "colour": block.colour, "model": block.model,
            "rest": block.rest, "missing_parts": list(block.missing_parts),
            "defective": bool(block.defective), "block_top_z": float(block.top_z),
            "start_q": joints[0].tolist(), "hover_q": q_end.tolist(), "hover_tcp_pose": M.matrix_to_pose(T_end).tolist(),
            "hover_height_m": hov["hover_height_m"], "camera_above_top_m": hov["camera_above_top_m"],
            "yaw_mode": hov["yaw_mode"], "yaw_deg": float(np.degrees(hov["yaw"])), "interp": interp,
            "v_peak_rad_s": v_peak, "max_joint_speed_rad_s": float(speed.max()),
            "max_tcp_speed_m_s": float(tcp_speed.max()), "still_s": still, "hold_s": hold,
            "segments": traj["segments"], "duration_s": float(traj["t"][-1]),
            "target_px": px.round(2).tolist(), "target_px_from_centre": float(np.linalg.norm(px - centre)),
            "aim_px_from_centre": float(np.linalg.norm(aim - centre)),
            "image_size": list(size), "valid_radius_px": float(cam_s.valid_radius_px or 0.0),
            "min_tcp_z_before_descent_m": float(tcp[: traj["descent_start"] + 1, 2].min()),
            "rim_z": rim_z,
        }
        return {"t": traj["t"], "joints": joints, "gripper": np.full(len(joints), g), "prompt":
                stage1_prompt(cfg, block.colour), "target_id": int(target_id), "meta": meta}
    raise Infeasible(f"block {target_id}: no feasible episode in {attempts} tries ({', '.join(sorted(set(reasons)))})")


def _sample(segs: list[tuple[str, float, Any]], q0: np.ndarray, still: float, hold: float, fps: float) -> dict:
    """Frames at 1/fps: still at q0, the moves one after another, then held at the end."""
    bounds = [0.0, still]
    for _, T, _ in segs:
        bounds.append(bounds[-1] + T)
    total = bounds[-1] + hold
    n = int(np.floor(total * fps + 1e-9)) + 1
    t = np.arange(n) / fps
    joints = np.empty((n, 6))
    q_end = q0
    joints[t < still] = q0
    for k, (_, T, f) in enumerate(segs):
        t0, t1 = bounds[k + 1], bounds[k + 2]
        sel = (t >= t0) & (t < t1)
        if sel.any():
            joints[sel] = f(t[sel] - t0)
        q_end = f(np.array([T]))[0]
    joints[t >= bounds[-1]] = q_end
    seg_info = [{"kind": "still", "t0": 0.0, "t1": still}]
    seg_info += [{"kind": name, "t0": bounds[k + 1], "t1": bounds[k + 2]} for k, (name, _, _) in enumerate(segs)]
    seg_info.append({"kind": "hold", "t0": bounds[-1], "t1": total})
    descent = next((s["t0"] for s in seg_info if s["kind"].startswith("descent")), bounds[-1])
    return {"t": t, "joints": joints, "segments": seg_info,
            "descent_start": int(np.searchsorted(t, descent, side="right")) - 1}
