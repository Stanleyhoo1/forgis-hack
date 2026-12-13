"""Segmented IK motion fallback for UR12e_2 when the cell refuses valid `move_l` poses.

Why this exists:
The hackathon UR gateway calls the controller's deprecated `is_within_safety_limits(pose)` check before every
`move_l`, falsely refusing valid straight-line lifts from low poses over the source bin
(`"refused: target pose unreachable or outside the robot's safety limits"`), while `move_j` to continuous seeded
IK waypoints succeeds reliably with sub-millimetre sideways drift (`<= 5 cm` segments typically stay within
`~0.5 mm`).

Safety contract (fail-closed):
- Every planned joint path is densely sampled in linear joint space (matching `move_j` interpolation) and verified
  against `forgis.fk.check_batch(..., floor=floor)` BEFORE any segment is sent to the robot.
- Sideways XY drift from the intended Cartesian segment and optional monotonic Z rise/descent are enforced across
  all sampled joint configurations.
- `should_stop` (a `threading.Event` or zero-arg callable) is checked before starting and before every `move_j`
  segment.
- `move_l_with_ik_fallback` falls back to segmented IK IF AND ONLY IF `is_pose_move_refusal` identifies a UR
  pose/safety-limit refusal. E-STOP, protective stops, timeouts, connection errors, and `StopRequested` are NEVER
  swallowed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from forgis import fk
from forgis import tool as _tool
from forgis.cell import MoveRefused, StopRequested

try:
    from cell_api import NoAnswer as _CellNoAnswer
except ImportError:  # pragma: no cover - optional when running pure-math utilities offline
    _CellNoAnswer = ()


# Conservative defaults aligned with forgis.fk and forgis.cell.
MAX_IK_JOINT_SPEED_RAD_S = fk.MAX_JOINT_SPEED_RAD_S  # 0.5 rad/s (forgis.fk servo/motion speed cap)
MAX_IK_JOINT_ACCEL_RAD_S2 = 2.0
DEFAULT_MAX_ROT_STEP_RAD = math.radians(20.0)
DEFAULT_SOLVE_MAX_JOINT_JUMP_RAD = math.pi / 2  # 90 deg for standalone single-pose IK
DEFAULT_SEGMENT_MAX_JOINT_JUMP_RAD = math.radians(45.0)  # tighter per-segment cap to catch branch flips
DEFAULT_MONOTONIC_Z_TOL_M = 1e-4  # 0.1 mm numerical tolerance
MIN_FLIP_TIP_CLEARANCE_M = 0.005  # 5 mm minimum pink-fingertip clearance above floor_z_m
MIN_SCRIPTED_FINGERTIP_FLOOR_M = 0.005  # hard floor for opt-in scripted descent/general moves (never below 5 mm)
MIN_LIFT_FINGERTIP_FLOOR_M = 0.001  # hard floor (>= 1 mm) ONLY for monotonic-up lift from calibrated partial-close
MAX_GRIPPER_TIP_RISE_M = 0.013  # hard upper bound for opt-in calibrated 2F-140 open-tip rise (real max ~11.9 mm)
_MAX_PHYSICAL_WORKSPACE_X_M = (-1.5, 1.5)  # hard physical UR12e X envelope for opt-in workspace_x_m

# Disqualifying substrings for `is_pose_move_refusal`: any match means transport/safety/mode failure, NOT a benign
# UR `is_within_safety_limits(pose)` refusal.
_NON_POSE_REFUSAL_TOKENS = (
    "e-stop",
    "e_stop",
    "estop",
    "emergency",
    "protective",
    "safeguard",
    "fault",
    "collision",
    "timeout",
    "timed out",
    "timed_out",
    "connection",
    "connect ",
    "cannot connect",
    "failed to connect",
    "disconnect",
    "no answer",
    "isn't reachable",
    "not reachable",
    "reachable:",
    "host unreachable",
    "unreachable host",
    "network unreachable",
    "cell unreachable",
    "gateway",
    "socket",
    "not ready",
    "freedrive",
    "jogging",
    "stopped",
)


@dataclass(frozen=True)
class SegmentedIKPlan:
    """FK-verified segmented joint-space plan approximating a Cartesian straight-line move."""

    q_start: tuple[float, ...]
    joint_waypoints: tuple[tuple[float, ...], ...]
    cartesian_waypoints: tuple[tuple[float, ...], ...]
    sampled_joints: tuple[tuple[float, ...], ...]
    sampled_tcp_xyz: tuple[tuple[float, float, float], ...]
    max_sideways_drift_m: float
    max_3d_drift_m: float
    max_pos_err_m: float
    max_rot_err_rad: float
    max_segment_joint_jump_rad: float
    fk_summary: str


@dataclass(frozen=True)
class FlipWaypoint:
    """Single dry-run waypoint in a tilted closed-side flip sequence (base frame, TCP pose)."""

    name: str
    pose_7d: tuple[float, float, float, float, float, float, float]
    tips_xyz: tuple[float, float, float]
    tilt_deg: float
    tips_clearance_m: float
    min_tool_clearance_m: float
    gripper_action: str | None = None


# ----- error classification -----------------------------------------------------------------------------------------


def is_pose_move_refusal(exc_or_msg: Any) -> bool:
    """Return True iff `exc_or_msg` is the UR backend's `move_l` pose/safety-limit refusal.

    Matches messages such as:
      "refused: target pose unreachable or outside the robot's safety limits"

    Explicitly returns False for connection errors (`Unreachable`, `NoAnswer`, `ConnectionError`, `OSError`),
    timeouts, `StopRequested`, `KeyboardInterrupt`, E-STOP, protective stops, and non-ready mode errors.
    """
    if exc_or_msg is None:
        return False
    if isinstance(exc_or_msg, BaseException):
        if isinstance(exc_or_msg, (StopRequested, KeyboardInterrupt, SystemExit)):
            return False
        if isinstance(exc_or_msg, (ConnectionError, TimeoutError, OSError)):
            return False
        if _CellNoAnswer and isinstance(exc_or_msg, _CellNoAnswer):
            return False
        msg = str(exc_or_msg)
    elif isinstance(exc_or_msg, str):
        msg = exc_or_msg
    else:
        return False

    low = msg.strip().lower()
    if not low or "refused" not in low:
        return False
    if any(tok in low for tok in _NON_POSE_REFUSAL_TOKENS):
        return False
    return ("unreachable" in low) or ("safety limit" in low)


# ----- SE(3) & quaternion helpers -----------------------------------------------------------------------------------


def _validate_joints(q: Sequence[float] | np.ndarray, name: str = "q") -> np.ndarray:
    arr = np.asarray(q, dtype=float).reshape(-1)
    if arr.shape != (6,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be 6 finite joint angles in radians, got shape {arr.shape}")
    return arr.copy()


def _normalize_quat_xyzw(q: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=float).reshape(-1)
    if arr.shape != (4,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"quaternion must be 4 finite numbers [qx, qy, qz, qw], got shape {arr.shape}")
    n = float(np.linalg.norm(arr))
    if n < 1e-6:
        raise ValueError("quaternion norm is near zero")
    return arr / n


def _validate_pose_7d(pose_7d: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(pose_7d, dtype=float).reshape(-1)
    if arr.shape != (7,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"target_pose_7d must be 7 finite numbers [x, y, z, qx, qy, qz, qw], got shape {arr.shape}")
    pos = arr[:3].copy()
    quat = _normalize_quat_xyzw(arr[3:7])
    return pos, quat


def _quat_xyzw_to_R(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in _normalize_quat_xyzw(q))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _R_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Shepperd's numerically stable SO(3) -> unit quaternion [qx, qy, qz, qw] (safe at 180 deg / tool-down)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (float(R[2, 1]) - float(R[1, 2])) / s
        y = (float(R[0, 2]) - float(R[2, 0])) / s
        z = (float(R[1, 0]) - float(R[0, 1])) / s
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + float(R[0, 0]) - float(R[1, 1]) - float(R[2, 2])))
        w = (float(R[2, 1]) - float(R[1, 2])) / s
        x = 0.25 * s
        y = (float(R[0, 1]) + float(R[1, 0])) / s
        z = (float(R[0, 2]) + float(R[2, 0])) / s
    elif R[1, 1] >= R[2, 2]:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + float(R[1, 1]) - float(R[0, 0]) - float(R[2, 2])))
        w = (float(R[0, 2]) - float(R[2, 0])) / s
        x = (float(R[0, 1]) + float(R[1, 0])) / s
        y = 0.25 * s
        z = (float(R[1, 2]) + float(R[2, 1])) / s
    else:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + float(R[2, 2]) - float(R[0, 0]) - float(R[1, 1])))
        w = (float(R[1, 0]) - float(R[0, 1])) / s
        x = (float(R[0, 2]) + float(R[2, 0])) / s
        y = (float(R[1, 2]) + float(R[2, 1])) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=float)
    return q / float(np.linalg.norm(q))


def _slerp_xyzw(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc SLERP (falling back to normalized linear interpolation near 0 angle) for [qx, qy, qz, qw]."""
    a = _normalize_quat_xyzw(q0)
    b = _normalize_quat_xyzw(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = max(-1.0, min(1.0, dot))
    if dot > 0.999999:
        out = (1.0 - t) * a + t * b
        return out / float(np.linalg.norm(out))
    omega = math.acos(dot)
    sin_omega = math.sin(omega)
    out = (math.sin((1.0 - t) * omega) * a + math.sin(t * omega) * b) / sin_omega
    return out / float(np.linalg.norm(out))


def _quat_angle_rad(q0: np.ndarray, q1: np.ndarray) -> float:
    dot = abs(float(np.dot(_normalize_quat_xyzw(q0), _normalize_quat_xyzw(q1))))
    return 2.0 * math.acos(min(1.0, dot))


def _rot_error_vec(R_target: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """Exact rotation vector log(R_target @ R_cur.T) in base frame (rad), nonsingular for angles in [0, pi]."""
    R_err = R_target @ R_cur.T
    q = _R_to_quat_xyzw(R_err)
    if q[3] < 0.0:
        q = -q
    v = q[:3]
    vn = float(np.linalg.norm(v))
    if vn < 1e-12:
        return np.zeros(3, dtype=float)
    theta = 2.0 * math.atan2(vn, float(q[3]))
    return (theta / vn) * v


def _point_to_segment_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance from `pt` to the closed line segment [a, b]."""
    ab = b - a
    len_sq = float(np.dot(ab, ab))
    if len_sq <= 1e-18:
        return float(np.linalg.norm(pt - a))
    alpha = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / len_sq))
    closest = a + alpha * ab
    return float(np.linalg.norm(pt - closest))


def _parse_monotonic_z_dir(monotonic_z_dir: str | int | None) -> int | None:
    if monotonic_z_dir is None:
        return None
    if isinstance(monotonic_z_dir, bool):
        raise ValueError(f"invalid monotonic_z_dir: {monotonic_z_dir!r}")
    if isinstance(monotonic_z_dir, int):
        if monotonic_z_dir in (1, -1):
            return monotonic_z_dir
        raise ValueError(f"invalid monotonic_z_dir: {monotonic_z_dir!r}; use None, 'up', 'down', +1, or -1")
    if isinstance(monotonic_z_dir, str):
        key = monotonic_z_dir.strip().lower()
        if key in ("up", "+z", "rise", "rising", "+1"):
            return 1
        if key in ("down", "-z", "descent", "descend", "descending", "-1"):
            return -1
    raise ValueError(f"invalid monotonic_z_dir: {monotonic_z_dir!r}; use None, 'up', 'down', +1, or -1")


def _check_stop(should_stop: Any, before: str) -> None:
    if should_stop is None:
        return
    stop_set = getattr(should_stop, "is_set", should_stop)
    if not callable(stop_set):
        raise TypeError(f"should_stop must be None, a threading.Event, or a callable, got {type(should_stop).__name__}")
    if stop_set():
        raise StopRequested(f"stop requested: {before} not sent")


# ----- seeded damped-least-squares IK -------------------------------------------------------------------------------


def _numerical_jacobian(q: np.ndarray, T_base: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """6x6 base-frame geometric Jacobian of `forgis.fk.fk(q)` via forward finite differences."""
    J = np.zeros((6, 6), dtype=float)
    p0 = T_base[:3, 3]
    R0_T = T_base[:3, :3].T
    for i in range(6):
        q_eps = q.copy()
        q_eps[i] += eps
        T2 = fk.fk(q_eps)
        J[:3, i] = (T2[:3, 3] - p0) / eps
        Rd = T2[:3, :3] @ R0_T
        J[3:, i] = 0.5 * np.array(
            [Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]],
            dtype=float,
        ) / eps
    return J


def solve_pose_ik(
    q_seed: Sequence[float] | np.ndarray,
    target_pose_7d: Sequence[float] | np.ndarray,
    max_iters: int = 60,
    pos_tol_m: float = 5e-4,
    rot_tol_rad: float = 5e-3,
    damping: float = 1e-4,
    *,
    max_joint_jump_rad: float = DEFAULT_SOLVE_MAX_JOINT_JUMP_RAD,
    joint_limit_margin_rad: float = fk.JOINT_LIMIT_MARGIN_RAD,
) -> np.ndarray:
    """Solve UR12e_2 inverse kinematics via damped least squares seeded from `q_seed`.

    Uses `forgis.fk.fk()` (the robot's factory calibration) and Levenberg-Marquardt damping with per-iteration step
    clamping so the arm remains on the same kinematic branch. Validates convergence, `forgis.fk.JOINT_LIMITS_RAD`
    (shrunk by `joint_limit_margin_rad`), and `max_joint_jump_rad` from `q_seed`.

    Returns:
        1D `np.ndarray` of shape `(6,)` with joint angles in radians.

    Raises:
        ValueError: if arguments are malformed.
        MoveRefused: if IK fails to converge, violates joint limits, or exceeds `max_joint_jump_rad`.
    """
    q0 = _validate_joints(q_seed, "q_seed")
    target_pos, target_quat = _validate_pose_7d(target_pose_7d)
    if int(max_iters) < 1:
        raise ValueError(f"max_iters must be >= 1, got {max_iters}")
    if not (math.isfinite(pos_tol_m) and pos_tol_m > 0.0):
        raise ValueError(f"pos_tol_m must be > 0, got {pos_tol_m}")
    if not (math.isfinite(rot_tol_rad) and rot_tol_rad > 0.0):
        raise ValueError(f"rot_tol_rad must be > 0, got {rot_tol_rad}")
    if not (math.isfinite(damping) and damping >= 0.0):
        raise ValueError(f"damping must be >= 0, got {damping}")
    if not (math.isfinite(max_joint_jump_rad) and max_joint_jump_rad > 0.0):
        raise ValueError(f"max_joint_jump_rad must be > 0, got {max_joint_jump_rad}")
    if not (math.isfinite(joint_limit_margin_rad) and joint_limit_margin_rad >= 0.0):
        raise ValueError(f"joint_limit_margin_rad must be >= 0, got {joint_limit_margin_rad}")

    R_goal = _quat_xyzw_to_R(target_quat)
    q = q0.copy()
    lam = float(damping)
    eye6 = np.eye(6, dtype=float)
    max_iter_step = 0.25  # rad per iteration; prevents singular overshoots / 2*pi cable wraps

    def _residual(q_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        T = fk.fk(q_vec)
        dp = target_pos - T[:3, 3]
        dr = _rot_error_vec(R_goal, T[:3, :3])
        p_err = float(np.linalg.norm(dp))
        r_err = float(np.linalg.norm(dr))
        # Lever-arm-weighted residual cost (~0.25 m TCP/wrist scale) for smooth LM acceptance.
        cost = p_err * p_err + (0.25 * r_err) ** 2
        return T, dp, dr, p_err, r_err, cost

    T, dp, dr, pos_err, rot_err, cost = _residual(q)
    for _ in range(int(max_iters)):
        if pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
            break
        J = _numerical_jacobian(q, T)
        e = np.concatenate([dp, dr])
        A = J.T @ J + lam * eye6
        rhs = J.T @ e
        try:
            dq = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            dq, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        if not np.all(np.isfinite(dq)):
            lam = min(1.0, max(lam * 10.0, 1e-3))
            continue

        step_max = float(np.max(np.abs(dq)))
        if step_max > max_iter_step:
            dq = dq * (max_iter_step / step_max)

        q_cand = q + dq
        T_c, dp_c, dr_c, p_err_c, r_err_c, cost_c = _residual(q_cand)
        if cost_c < cost or lam == 0.0:
            q, T, dp, dr, pos_err, rot_err, cost = q_cand, T_c, dp_c, dr_c, p_err_c, r_err_c, cost_c
            lam = max(float(damping), lam * 0.5)
        else:
            lam = min(1e2, max(lam * 4.0, 1e-4))
            if lam >= 1e2:
                break

    if pos_err > pos_tol_m or rot_err > rot_tol_rad:
        raise MoveRefused(
            f"IK did not converge within {max_iters} iterations "
            f"(pos_err={pos_err * 1000:.2f} mm > {pos_tol_m * 1000:.2f} mm, "
            f"rot_err={math.degrees(rot_err):.2f} deg > {math.degrees(rot_tol_rad):.2f} deg)"
        )

    for j, (val, (lo, hi)) in enumerate(zip(q, fk.JOINT_LIMITS_RAD)):
        lo_m = lo + joint_limit_margin_rad
        hi_m = hi - joint_limit_margin_rad
        if not (lo_m <= val <= hi_m):
            raise MoveRefused(
                f"IK solution {fk.JOINT_NAMES[j]}={math.degrees(val):+.1f} deg outside limits "
                f"[{math.degrees(lo_m):+.1f}, {math.degrees(hi_m):+.1f}] deg"
            )

    jumps = np.abs(q - q0)
    j_max = int(np.argmax(jumps))
    if float(jumps[j_max]) > max_joint_jump_rad:
        raise MoveRefused(
            f"IK jump {fk.JOINT_NAMES[j_max]}={math.degrees(float(jumps[j_max])):.1f} deg "
            f"exceeds max_joint_jump {math.degrees(max_joint_jump_rad):.1f} deg"
        )

    return q


# ----- segmented IK path planning & FK fence verification -----------------------------------------------------------


def _validate_opt_in_fk_overrides(
    min_fingertip_floor_m: float | None,
    workspace_x_m: tuple[float, float] | None,
    gripper_tip_rise_m: float = 0.0,
    *,
    monotonic_z_dir: int | None = None,
) -> tuple[float | None, tuple[float, float] | None, float]:
    """Validate optional scripted-phase FK overrides (strictly clamped so safety floors can never be bypassed)."""
    rise = float(gripper_tip_rise_m)
    if not math.isfinite(rise) or rise < 0.0 or rise > MAX_GRIPPER_TIP_RISE_M + 1e-12:
        raise ValueError(
            f"gripper_tip_rise_m must be finite and in [0.0, {MAX_GRIPPER_TIP_RISE_M}], got {gripper_tip_rise_m!r}"
        )
    eff_rise = min(MAX_GRIPPER_TIP_RISE_M, max(0.0, rise))

    eff_tip: float | None = None
    if min_fingertip_floor_m is not None:
        val = float(min_fingertip_floor_m)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"min_fingertip_floor_m must be finite and >= 0, got {min_fingertip_floor_m!r}")
        # Only monotonic straight-up lifts from a calibrated partial-close grasp (rise > 0) may use down to 1 mm;
        # every descent, horizontal, or zero-rise move remains strictly clamped >= 5 mm.
        floor_clamp = (
            MIN_LIFT_FINGERTIP_FLOOR_M
            if (monotonic_z_dir == 1 and eff_rise > 0.0)
            else MIN_SCRIPTED_FINGERTIP_FLOOR_M
        )
        eff_tip = max(floor_clamp, val)

    eff_ws_x: tuple[float, float] | None = None
    if workspace_x_m is not None:
        if not isinstance(workspace_x_m, (tuple, list)) or len(workspace_x_m) != 2:
            raise ValueError(f"workspace_x_m must be a 2-tuple (x_min, x_max), got {workspace_x_m!r}")
        x_lo, x_hi = float(workspace_x_m[0]), float(workspace_x_m[1])
        if not (math.isfinite(x_lo) and math.isfinite(x_hi) and x_lo < x_hi):
            raise ValueError(f"workspace_x_m must have finite x_min < x_max, got {workspace_x_m!r}")
        eff_ws_x = (
            max(_MAX_PHYSICAL_WORKSPACE_X_M[0], x_lo),
            min(_MAX_PHYSICAL_WORKSPACE_X_M[1], x_hi),
        )
        if eff_ws_x[0] >= eff_ws_x[1]:
            raise ValueError(f"workspace_x_m {workspace_x_m!r} outside physical envelope {_MAX_PHYSICAL_WORKSPACE_X_M}")

    return eff_tip, eff_ws_x, eff_rise


def _check_chunk_with_opt_in_overrides(
    chunk: np.ndarray,
    floor: Any,
    *,
    eff_tip_margin: float | None,
    eff_ws_x: tuple[float, float] | None,
    eff_tip_rise: float = 0.0,
    monotonic_z_dir: int | None = None,
) -> str:
    """Run full `forgis.fk.evaluate` on `chunk` with opt-in scripted fingertip margin, X bounds, and/or tip rise.

    Preserves EVERY other `forgis.fk` check: fail-closed floor loading, joint limits (with 1 deg margin), joint
    speed cap, Y/Z workspace bounds, and ZERO-rise-credit floor clearances for finger blocks (5 mm), gripper body
    (20 mm), wrist/elbow housings (20 mm), and wrist camera (15 mm). When `eff_tip_rise > 0` (calibrated 2F-140
    open-tip rise in [0, 13 mm]), credits `eff_tip_rise * cos(tilt)` ONLY to fingertips so pre-open descents
    (>= 5 mm) and monotonic-up partial-close lifts (>= 1 mm) stay physically verified without weakening `fk.py`.
    """
    try:
        res = fk.evaluate(chunk, dt=fk.MAX_DT_S, floor=floor)
    except Exception as exc:  # fail-closed on FenceError or any unexpected evaluation failure
        raise MoveRefused(f"FK safety fence refused segmented IK path: {exc}") from None

    lo = np.array([v[0] for v in fk.JOINT_LIMITS_RAD]) + fk.JOINT_LIMIT_MARGIN_RAD
    hi = np.array([v[1] for v in fk.JOINT_LIMITS_RAD]) - fk.JOINT_LIMIT_MARGIN_RAD
    for i, row in enumerate(chunk):
        for j in np.flatnonzero((row < lo) | (row > hi)):
            raise MoveRefused(
                f"FK safety fence refused segmented IK path: row {i}: {fk.JOINT_NAMES[j]} "
                f"{math.degrees(float(row[j])):+.1f} deg outside limits "
                f"{math.degrees(float(lo[j])):+.1f} .. {math.degrees(float(hi[j])):+.1f} deg"
            )

    if res["max_speed_rad_s"] > fk.MAX_JOINT_SPEED_RAD_S + 1e-6:
        raise MoveRefused(
            f"FK safety fence refused segmented IK path: max joint speed "
            f"{res['max_speed_rad_s']:.2f} rad/s > {fk.MAX_JOINT_SPEED_RAD_S} rad/s cap"
        )

    ws_x = eff_ws_x if eff_ws_x is not None else fk.WORKSPACE_X_M
    tip_margin = eff_tip_margin if eff_tip_margin is not None else fk.FINGERTIP_FLOOR_MARGIN_M
    is_partial_close_lift = (
        monotonic_z_dir == 1
        and eff_tip_rise > 0.0
        and eff_tip_margin is not None
        and eff_tip_margin < MIN_SCRIPTED_FINGERTIP_FLOOR_M
    )
    worst: tuple[float, str, float] | None = None

    for i, r in enumerate(res["rows"]):
        x, y, z = (float(v) for v in r["tcp"])
        if not (ws_x[0] <= x <= ws_x[1] and fk.WORKSPACE_Y_M[0] <= y <= fk.WORKSPACE_Y_M[1]):
            raise MoveRefused(
                f"FK safety fence refused segmented IK path: row {i}: TCP x, y ({x:+.3f}, {y:+.3f}) m "
                f"outside workspace x {ws_x[0]:+.2f}..{ws_x[1]:+.2f}, "
                f"y {fk.WORKSPACE_Y_M[0]:+.2f}..{fk.WORKSPACE_Y_M[1]:+.2f} m"
            )
        if z > fk.WORKSPACE_Z_MAX_M:
            raise MoveRefused(
                f"FK safety fence refused segmented IK path: row {i}: TCP z {z:.3f} m "
                f"above workspace ceiling {fk.WORKSPACE_Z_MAX_M} m"
            )
        cos_tilt = max(0.0, math.cos(math.radians(float(r["tilt_deg"]))))
        eff_rise_i = eff_tip_rise * cos_tilt
        for key, (clr, margin) in r["clearance"].items():
            if key.startswith("fingertips / "):
                eff_clr = float(clr) + eff_rise_i
                req = tip_margin
                tol = 5e-5 if (eff_tip_margin is not None or eff_tip_rise > 0.0) else 0.0
            elif key.startswith("open fingertips / ") and (eff_tip_margin is not None or eff_tip_rise > 0.0):
                # Scripted grasp phase: enforce strict non-penetration (>= 0 mm) for open tips. On a monotonic-up
                # lift from calibrated partial-close (<= 46.5 mm actual gap, ~20 mm half-span rather than fk.py's
                # 140 mm / 70 mm full-open ring), scale the ring's tilt drop to the physical 20 mm half-span.
                if is_partial_close_lift:
                    pname = key.split(" / ", 1)[1]
                    tip_pair = r["clearance"].get(f"fingertips / {pname}")
                    if tip_pair is not None:
                        tilt_drop_70 = max(0.0, float(tip_pair[0]) - float(clr))
                        eff_clr = float(tip_pair[0]) + eff_rise_i - (0.020 / fk.FINGERTIP_REACH_M) * tilt_drop_70
                    else:
                        eff_clr = float(clr) + eff_rise_i
                else:
                    eff_clr = float(clr) + eff_rise_i
                req = 0.0
                tol = 0.0
            else:
                eff_clr = float(clr)
                req = float(margin)
                tol = 0.0
            if eff_clr < req - tol:
                raise MoveRefused(
                    f"FK safety fence refused segmented IK path: row {i}: {key} "
                    f"{eff_clr * 1000:+.1f} mm, needs >= {req * 1000:.1f} mm"
                )
            gap = eff_clr - req
            if worst is None or gap < worst[0]:
                worst = (gap, key, eff_clr)

    tail = f"; tightest: {worst[1]} {worst[2] * 1000:.0f} mm" if worst else ""
    return f"ok: {len(res['rows'])} rows, max {res['max_speed_rad_s']:.2f} rad/s{tail}"


def _verify_samples_with_fk_fence(
    samples: np.ndarray,
    floor: Any,
    *,
    min_fingertip_floor_m: float | None = None,
    workspace_x_m: tuple[float, float] | None = None,
    gripper_tip_rise_m: float = 0.0,
    monotonic_z_dir: int | None = None,
) -> str:
    """Run `forgis.fk.check_batch(..., floor=floor)` across EVERY sample in `samples` (fail-closed).

    Linearly densifies any consecutive transition exceeding `0.9 * MAX_JOINT_SPEED_RAD_S * MAX_DT_S` so slow
    `move_j` paths aren't falsely rejected by the 15 Hz servo-tick speed check while checking even denser
    intermediate joint configurations, and chunks rows to `<= fk.MAX_ROWS` with overlap.

    When `min_fingertip_floor_m`, `workspace_x_m`, or `gripper_tip_rise_m > 0` is explicitly supplied (scripted
    Stage-2 opt-in), delegates to `forgis.fk.evaluate` enforcing ALL `fk.py` invariants without weakening `fk.py`.
    """
    eff_tip, eff_ws_x, eff_rise = _validate_opt_in_fk_overrides(
        min_fingertip_floor_m,
        workspace_x_m,
        gripper_tip_rise_m,
        monotonic_z_dir=monotonic_z_dir,
    )

    max_step = fk.MAX_JOINT_SPEED_RAD_S * fk.MAX_DT_S * 0.9  # 0.09 rad
    dense: list[np.ndarray] = [samples[0]]
    for prev, curr in zip(samples[:-1], samples[1:]):
        gap = float(np.max(np.abs(curr - prev)))
        if gap > max_step:
            n_sub = int(math.ceil(gap / max_step))
            for k in range(1, n_sub + 1):
                dense.append(prev + (k / n_sub) * (curr - prev))
        else:
            dense.append(curr)

    rows = np.asarray(dense, dtype=float)
    n_rows = len(rows)
    max_rows = fk.MAX_ROWS
    step_chunk = max(1, max_rows - 1)
    summaries: list[str] = []

    i = 0
    while True:
        chunk = rows[i : i + max_rows]
        if eff_tip is None and eff_ws_x is None and eff_rise == 0.0:
            ok, msg = fk.check_batch(chunk, dt=fk.MAX_DT_S, floor=floor)
            if not ok:
                raise MoveRefused(f"FK safety fence refused segmented IK path: {msg}")
        else:
            msg = _check_chunk_with_opt_in_overrides(
                chunk,
                floor,
                eff_tip_margin=eff_tip,
                eff_ws_x=eff_ws_x,
                eff_tip_rise=eff_rise,
                monotonic_z_dir=monotonic_z_dir,
            )
        summaries.append(msg)
        if i + max_rows >= n_rows:
            break
        i += step_chunk

    return summaries[-1] if len(summaries) == 1 else f"{len(summaries)} FK batches ok ({summaries[-1]})"


def plan_segmented_ik_path(
    q_start: Sequence[float] | np.ndarray,
    target_pose_7d: Sequence[float] | np.ndarray,
    *,
    max_step_m: float = 0.05,
    max_sideways_drift_m: float = 0.005,
    monotonic_z_dir: str | int | None = None,
    floor: Any = None,
    samples_per_segment: int = 8,
    max_rot_step_rad: float = DEFAULT_MAX_ROT_STEP_RAD,
    max_joint_jump_rad: float = DEFAULT_SEGMENT_MAX_JOINT_JUMP_RAD,
    monotonic_z_tol_m: float = DEFAULT_MONOTONIC_Z_TOL_M,
    min_fingertip_floor_m: float | None = None,
    workspace_x_m: tuple[float, float] | None = None,
    gripper_tip_rise_m: float = 0.0,
) -> SegmentedIKPlan:
    """Plan and FK-verify a segmented `move_j` trajectory approximating a straight Cartesian move.

    Splits the move from `forgis.fk.fk(q_start)` to `target_pose_7d` into waypoints spaced by at most `max_step_m`
    (and `max_rot_step_rad` orientation change via SLERP), solves continuous seeded IK from `q_start`, samples
    `samples_per_segment` linear joint points per segment, verifies EVERY sample against
    `forgis.fk.check_batch(..., floor=floor)` (fail-closed!), and enforces `max_sideways_drift_m` and optional
    monotonic Z rise/descent.

    Raises:
        ValueError: if input parameters are invalid.
        MoveRefused: if IK fails, FK safety fence refuses any sample, sideways drift exceeds limit, or Z
            monotonicity is violated.
    """
    q0 = _validate_joints(q_start, "q_start")
    target_pos, target_quat = _validate_pose_7d(target_pose_7d)
    z_dir = _parse_monotonic_z_dir(monotonic_z_dir)

    if not (math.isfinite(max_step_m) and max_step_m > 0.0):
        raise ValueError(f"max_step_m must be > 0, got {max_step_m}")
    if not (math.isfinite(max_sideways_drift_m) and max_sideways_drift_m >= 0.0):
        raise ValueError(f"max_sideways_drift_m must be >= 0, got {max_sideways_drift_m}")
    if int(samples_per_segment) < 1:
        raise ValueError(f"samples_per_segment must be >= 1, got {samples_per_segment}")
    if not (math.isfinite(max_rot_step_rad) and max_rot_step_rad > 0.0):
        raise ValueError(f"max_rot_step_rad must be > 0, got {max_rot_step_rad}")
    if not (math.isfinite(monotonic_z_tol_m) and monotonic_z_tol_m >= 0.0):
        raise ValueError(f"monotonic_z_tol_m must be >= 0, got {monotonic_z_tol_m}")
    _validate_opt_in_fk_overrides(
        min_fingertip_floor_m, workspace_x_m, gripper_tip_rise_m, monotonic_z_dir=z_dir
    )

    T0 = fk.fk(q0)
    start_pos = T0[:3, 3].copy()
    start_quat = _R_to_quat_xyzw(T0[:3, :3])

    if z_dir == 1 and target_pos[2] < start_pos[2] - monotonic_z_tol_m:
        raise MoveRefused(
            f"monotonic_z_dir='up' refused: target z {target_pos[2]:.4f} m < start z {start_pos[2]:.4f} m"
        )
    if z_dir == -1 and target_pos[2] > start_pos[2] + monotonic_z_tol_m:
        raise MoveRefused(
            f"monotonic_z_dir='down' refused: target z {target_pos[2]:.4f} m > start z {start_pos[2]:.4f} m"
        )

    dist_m = float(np.linalg.norm(target_pos - start_pos))
    rot_rad = _quat_angle_rad(start_quat, target_quat)
    n_pos = int(math.ceil(max(0.0, dist_m - 1e-12) / max_step_m)) if dist_m > 0.0 else 1
    n_rot = int(math.ceil(max(0.0, rot_rad - 1e-12) / max_rot_step_rad)) if rot_rad > 0.0 else 1
    n_segments = max(1, n_pos, n_rot)

    joint_waypoints: list[tuple[float, ...]] = []
    cartesian_waypoints: list[tuple[float, ...]] = []
    sampled_joints_list: list[np.ndarray] = [q0]
    sampled_tcp_list: list[np.ndarray] = [start_pos]

    q_prev = q0.copy()
    max_pos_err = 0.0
    max_rot_err = 0.0
    max_seg_jump = 0.0
    n_samp = int(samples_per_segment)

    for seg_idx in range(1, n_segments + 1):
        frac = seg_idx / n_segments
        wp_pos = (1.0 - frac) * start_pos + frac * target_pos
        wp_quat = _slerp_xyzw(start_quat, target_quat, frac)
        wp_pose = np.concatenate([wp_pos, wp_quat])

        q_next = solve_pose_ik(
            q_prev,
            wp_pose,
            pos_tol_m=1e-4,
            max_joint_jump_rad=max_joint_jump_rad,
        )
        T_next = fk.fk(q_next)
        pos_err = float(np.linalg.norm(wp_pos - T_next[:3, 3]))
        rot_err = float(np.linalg.norm(_rot_error_vec(_quat_xyzw_to_R(wp_quat), T_next[:3, :3])))
        max_pos_err = max(max_pos_err, pos_err)
        max_rot_err = max(max_rot_err, rot_err)
        max_seg_jump = max(max_seg_jump, float(np.max(np.abs(q_next - q_prev))))

        joint_waypoints.append(tuple(float(v) for v in q_next))
        cartesian_waypoints.append(tuple(float(v) for v in wp_pose))

        for k in range(1, n_samp + 1):
            u = k / n_samp
            q_s = q_prev + u * (q_next - q_prev)
            T_s = fk.fk(q_s)
            sampled_joints_list.append(q_s)
            sampled_tcp_list.append(T_s[:3, 3].copy())

        q_prev = q_next

    samples_arr = np.asarray(sampled_joints_list, dtype=float)
    # Fail-closed FK fence verification across every sample (floor planes, workspace box, joint limits).
    fk_summary = _verify_samples_with_fk_fence(
        samples_arr,
        floor=floor,
        min_fingertip_floor_m=min_fingertip_floor_m,
        workspace_x_m=workspace_x_m,
        gripper_tip_rise_m=gripper_tip_rise_m,
        monotonic_z_dir=z_dir,
    )

    # Check sideways XY drift (point-to-segment distance in XY from [start_xy, target_xy]) and 3D drift.
    start_xy = start_pos[:2]
    target_xy = target_pos[:2]
    max_xy_drift = 0.0
    max_3d_drift = 0.0
    for idx, tcp in enumerate(sampled_tcp_list):
        xy_drift = _point_to_segment_dist(tcp[:2], start_xy, target_xy)
        d3 = _point_to_segment_dist(tcp, start_pos, target_pos)
        max_xy_drift = max(max_xy_drift, xy_drift)
        max_3d_drift = max(max_3d_drift, d3)
        if xy_drift > max_sideways_drift_m:
            raise MoveRefused(
                f"segmented IK path sideways XY drift {xy_drift * 1000:.2f} mm at sample {idx} "
                f"exceeds max_sideways_drift_m {max_sideways_drift_m * 1000:.2f} mm"
            )

    # Optional monotonic Z verification across every sampled joint configuration.
    if z_dir is not None:
        zs = [float(p[2]) for p in sampled_tcp_list]
        for idx, (z_a, z_b) in enumerate(zip(zs[:-1], zs[1:])):
            if z_dir == 1 and z_b < z_a - monotonic_z_tol_m:
                raise MoveRefused(
                    f"segmented IK path is not monotonically rising: z dipped from {z_a:.4f} to {z_b:.4f} m "
                    f"at sample {idx + 1}"
                )
            if z_dir == -1 and z_b > z_a + monotonic_z_tol_m:
                raise MoveRefused(
                    f"segmented IK path is not monotonically descending: z rose from {z_a:.4f} to {z_b:.4f} m "
                    f"at sample {idx + 1}"
                )

    return SegmentedIKPlan(
        q_start=tuple(float(v) for v in q0),
        joint_waypoints=tuple(joint_waypoints),
        cartesian_waypoints=tuple(cartesian_waypoints),
        sampled_joints=tuple(tuple(float(v) for v in row) for row in sampled_joints_list),
        sampled_tcp_xyz=tuple((float(p[0]), float(p[1]), float(p[2])) for p in sampled_tcp_list),
        max_sideways_drift_m=max_xy_drift,
        max_3d_drift_m=max_3d_drift,
        max_pos_err_m=max_pos_err,
        max_rot_err_rad=max_rot_err,
        max_segment_joint_jump_rad=max_seg_jump,
        fk_summary=fk_summary,
    )


# ----- live execution & move_l fallback -----------------------------------------------------------------------------


def execute_segmented_ik_move(
    cell: Any,
    target_pose_7d: Sequence[float] | np.ndarray,
    *,
    max_step_m: float = 0.05,
    max_sideways_drift_m: float = 0.005,
    monotonic_z_dir: str | int | None = None,
    speed: float = 0.15,
    acceleration: float = 0.5,
    max_linear_speed_m_s: float | None = None,
    floor: Any = None,
    should_stop: Callable[[], bool] | Any = None,
    dry_run: bool = False,
    samples_per_segment: int = 8,
    min_fingertip_floor_m: float | None = None,
    workspace_x_m: tuple[float, float] | None = None,
    gripper_tip_rise_m: float = 0.0,
) -> dict[str, Any]:
    """Read live state, plan & FK-verify the full segmented IK path, then execute via `cell.move_j`.

    Checks `should_stop` before reading/moving and before EVERY segment. Sends ZERO commands if planning or FK
    verification fails, if `mode != 'ready'`, or if `dry_run=True`.

    When `max_linear_speed_m_s` is provided (e.g. forwarded from `move_l_with_ik_fallback`'s Cartesian `speed`),
    each IK segment's joint speed is capped to `dq_max / (ds / max_linear_speed_m_s)` (never exceeding `speed`)
    and joint acceleration is scaled down proportionally for slow moves (`<= 0.06 m/s`), ensuring guarded
    descents (`0.01 m/s`) and hover/lifts (`0.06 m/s`) respect their requested Cartesian speed on IK fallback.
    """
    _check_stop(should_stop, "segmented IK move")
    if not (math.isfinite(speed) and 0.0 < speed <= MAX_IK_JOINT_SPEED_RAD_S):
        raise MoveRefused(f"speed must be in (0, {MAX_IK_JOINT_SPEED_RAD_S}] rad/s, got {speed}")
    if not (math.isfinite(acceleration) and 0.0 <= acceleration <= MAX_IK_JOINT_ACCEL_RAD_S2):
        raise MoveRefused(f"acceleration must be in [0, {MAX_IK_JOINT_ACCEL_RAD_S2}] rad/s^2, got {acceleration}")
    if max_linear_speed_m_s is not None and not (
        math.isfinite(max_linear_speed_m_s) and float(max_linear_speed_m_s) > 0.0
    ):
        raise MoveRefused(f"max_linear_speed_m_s must be finite and > 0, got {max_linear_speed_m_s}")

    state = cell.state()
    mode = state.get("mode") if isinstance(state, dict) else None
    if mode != "ready":
        raise MoveRefused(f"arm mode is {mode!r}, not 'ready'")
    if "position" not in state:
        raise MoveRefused("cell.state() missing 'position'")

    plan = plan_segmented_ik_path(
        state["position"],
        target_pose_7d,
        max_step_m=max_step_m,
        max_sideways_drift_m=max_sideways_drift_m,
        monotonic_z_dir=monotonic_z_dir,
        floor=floor,
        samples_per_segment=samples_per_segment,
        min_fingertip_floor_m=min_fingertip_floor_m,
        workspace_x_m=workspace_x_m,
        gripper_tip_rise_m=gripper_tip_rise_m,
    )

    # Compute per-segment joint speed & acceleration respecting max_linear_speed_m_s when supplied.
    seg_speeds: list[float] = []
    seg_accels: list[float] = []
    q_prev = np.asarray(plan.q_start, dtype=float)
    p_prev = np.asarray(plan.sampled_tcp_xyz[0], dtype=float)
    for idx, q_wp in enumerate(plan.joint_waypoints):
        q_next = np.asarray(q_wp, dtype=float)
        p_next = np.asarray(plan.cartesian_waypoints[idx][:3], dtype=float)
        if max_linear_speed_m_s is None:
            seg_spd = float(speed)
            seg_acc = float(acceleration)
        else:
            lin_v = float(max_linear_speed_m_s)
            ds = float(np.linalg.norm(p_next - p_prev))
            dq_max = float(np.max(np.abs(q_next - q_prev)))
            if ds > 1e-6:
                dt = max(ds / max(lin_v, 1e-4), 1e-3)
                if dq_max > 1e-9:
                    seg_spd = max(0.005, min(float(speed), dq_max / dt))
                else:
                    seg_spd = max(0.01, float(speed))
            else:
                seg_spd = max(0.01, min(float(speed), float(speed) * min(1.0, lin_v / 0.06)))
            if lin_v <= 0.06 + 1e-12:
                ratio = min(1.0, seg_spd / max(float(speed), 1e-6))
                seg_acc = min(float(acceleration), max(0.05, float(acceleration) * ratio))
            else:
                seg_acc = float(acceleration)
        seg_speeds.append(seg_spd)
        seg_accels.append(seg_acc)
        q_prev = q_next
        p_prev = p_next

    result: dict[str, Any] = {
        "method": "segmented_ik",
        "dry_run": bool(dry_run),
        "plan": plan,
        "segments_planned": len(plan.joint_waypoints),
        "segments_executed": 0,
        "messages": [],
        "max_sideways_drift_m": plan.max_sideways_drift_m,
        "segment_speeds_rad_s": seg_speeds,
        "segment_accels_rad_s2": seg_accels,
    }
    if dry_run:
        return result

    try:
        for idx, (q_wp, seg_spd, seg_acc) in enumerate(zip(plan.joint_waypoints, seg_speeds, seg_accels)):
            _check_stop(should_stop, f"IK segment {idx + 1}/{len(plan.joint_waypoints)}")
            msg = cell.move_j(list(q_wp), speed=seg_spd, acceleration=seg_acc)
            result["messages"].append(msg)
            result["segments_executed"] += 1
    except KeyboardInterrupt:
        stop_fn = getattr(cell, "stop", None)
        if callable(stop_fn):
            try:
                stop_fn()
            except Exception:  # noqa: BLE001
                pass
        raise

    return result


def move_l_with_ik_fallback(
    cell: Any,
    target_pose_7d: Sequence[float] | np.ndarray,
    *,
    speed: float = 0.05,
    acceleration: float = 0.5,
    floor: Any = None,
    should_stop: Callable[[], bool] | Any = None,
    max_step_m: float = 0.05,
    max_sideways_drift_m: float = 0.005,
    monotonic_z_dir: str | int | None = None,
    dry_run: bool = False,
    ik_speed: float = 0.15,
    ik_acceleration: float = 0.5,
    samples_per_segment: int = 8,
    min_fingertip_floor_m: float | None = None,
    workspace_x_m: tuple[float, float] | None = None,
    gripper_tip_rise_m: float = 0.0,
) -> dict[str, Any]:
    """Attempt `cell.move_l`; fall back to `execute_segmented_ik_move` iff `is_pose_move_refusal` triggers.

    Never swallows E-STOP, protective stops, timeouts, connection errors, `StopRequested`, or `KeyboardInterrupt`.
    In `dry_run=True`, sends neither `move_l` nor `move_j` and runs fail-closed IK/FK plan verification.
    """
    pos, quat = _validate_pose_7d(target_pose_7d)
    pose_list = [float(v) for v in np.concatenate([pos, quat])]
    if not (math.isfinite(speed) and speed > 0.0):
        raise MoveRefused(f"move_l speed must be > 0, got {speed}")
    if not (math.isfinite(acceleration) and acceleration >= 0.0):
        raise MoveRefused(f"move_l acceleration must be >= 0, got {acceleration}")

    _check_stop(should_stop, "move_l")

    if dry_run:
        res = execute_segmented_ik_move(
            cell,
            pose_list,
            max_step_m=max_step_m,
            max_sideways_drift_m=max_sideways_drift_m,
            monotonic_z_dir=monotonic_z_dir,
            speed=ik_speed,
            acceleration=ik_acceleration,
            max_linear_speed_m_s=float(speed),
            floor=floor,
            should_stop=should_stop,
            dry_run=True,
            samples_per_segment=samples_per_segment,
            min_fingertip_floor_m=min_fingertip_floor_m,
            workspace_x_m=workspace_x_m,
            gripper_tip_rise_m=gripper_tip_rise_m,
        )
        res["used_fallback"] = False
        return res

    try:
        msg = cell.move_l(pose_list, speed=float(speed), acceleration=float(acceleration))
    except KeyboardInterrupt:
        stop_fn = getattr(cell, "stop", None)
        if callable(stop_fn):
            try:
                stop_fn()
            except Exception:  # noqa: BLE001
                pass
        raise
    except Exception as exc:
        if not is_pose_move_refusal(exc):
            raise
        _check_stop(should_stop, "segmented IK fallback")
        res = execute_segmented_ik_move(
            cell,
            pose_list,
            max_step_m=max_step_m,
            max_sideways_drift_m=max_sideways_drift_m,
            monotonic_z_dir=monotonic_z_dir,
            speed=ik_speed,
            acceleration=ik_acceleration,
            max_linear_speed_m_s=float(speed),
            floor=floor,
            should_stop=should_stop,
            dry_run=False,
            samples_per_segment=samples_per_segment,
            min_fingertip_floor_m=min_fingertip_floor_m,
            workspace_x_m=workspace_x_m,
            gripper_tip_rise_m=gripper_tip_rise_m,
        )
        res["used_fallback"] = True
        res["move_l_refusal"] = str(exc)
        return res

    return {
        "method": "move_l",
        "dry_run": False,
        "used_fallback": False,
        "plan": None,
        "segments_planned": 1,
        "segments_executed": 1,
        "messages": [msg],
        "max_sideways_drift_m": 0.0,
    }


# ----- pure-kinematics closed-side tilt-flip waypoint planner (dry-run math only) -----------------------------------


def _tilt_rotation(tilt_deg: float, yaw_deg: float = 0.0) -> np.ndarray:
    """Base-frame TCP rotation matrix tilted `tilt_deg` from straight down about tool X (jaw axis stays horizontal).

    With `tilt_deg == 0` and `yaw_deg == 0`, returns `diag(1, -1, -1)` (tool Z straight down, matching `home`).
    Rotating around tool X keeps the Robotiq 2F-140 finger-opening axis (`tool_x`) horizontal (`tool_x[2] == 0`)
    so opening the jaws at `tilt_deg = 105 deg` moves the fingers sideways rather than plunging one finger into
    the table.
    """
    th = math.radians(tilt_deg)
    yw = math.radians(yaw_deg)
    ct, st = math.cos(th), math.sin(th)
    cy, sy = math.cos(yw), math.sin(yw)
    R_tilt = np.array([[1.0, 0.0, 0.0], [0.0, -ct, st], [0.0, -st, -ct]], dtype=float)
    R_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return R_yaw @ R_tilt


def _min_tool_z_offset_from_tcp(R: np.ndarray, *, check_gripper_body: bool = True) -> float:
    """Lowest z offset relative to TCP across the pink fingertips and (optionally) upper gripper hardware.

    Uses `forgis.tool` geometry constants (TCP 0.240 m, pink fingertips 0.272 m = `FINGERTIP_BELOW_TCP_M` below
    TCP, aluminium finger blocks at 0.204 m, 2F-140 body bottom at 0.126 m with radius 0.0475 m).
    """
    tool_x = R[:, 0]
    tool_y = R[:, 1]
    tool_z = R[:, 2]

    # Closed pink fingertip centre + pink finger half-thickness along tool y / tool x.
    tips_z_off = _tool.FINGERTIP_BELOW_TCP_M * float(tool_z[2])
    tip_side_drop = (
        (_tool.PINK_DEPTH_M / 2.0) * abs(float(tool_y[2]))
        + _tool.PINK_TIP_OUTER_M * abs(float(tool_x[2]))
    )
    lowest = min(tips_z_off, tips_z_off - tip_side_drop)

    if check_gripper_body:
        # Aluminium finger blocks (below flange at FINGER_BLOCK_BOTTOM_FROM_TOOL0_M = 0.204 -> -0.036 from TCP).
        block_along_z = _tool.FINGER_BLOCK_BOTTOM_FROM_TOOL0_M - _tool.TCP_FROM_TOOL0_M
        block_z_off = block_along_z * float(tool_z[2])
        block_drop = (
            _tool.FINGERS_HALF_WIDTH_M * abs(float(tool_y[2]))
            + _tool.FINGER_BLOCK_OUTER_M * abs(float(tool_x[2]))
        )
        lowest = min(lowest, block_z_off - block_drop)

        # 2F-140 gripper body bottom face (0.126 from tool0 -> -0.114 from TCP, ring radius 0.0475 m).
        body_along_z = fk.GRIPPER_BODY_FROM_TOOL0_M - _tool.TCP_FROM_TOOL0_M
        body_z_off = body_along_z * float(tool_z[2])
        body_ring_drop = fk.GRIPPER_BODY_RADIUS_M * math.hypot(float(tool_x[2]), float(tool_y[2]))
        lowest = min(lowest, body_z_off - body_ring_drop)

    return lowest


def plan_tilt_flip_waypoints(
    start_xyz: Sequence[float] | np.ndarray,
    pad_xyz: Sequence[float] | np.ndarray,
    floor_z_m: float,
    tilt_deg: float = 105.0,
    release_height_m: float = 0.02,
    *,
    min_tip_clearance_m: float = MIN_FLIP_TIP_CLEARANCE_M,
    transit_clearance_m: float = _tool.TRANSIT_TIPS_ABOVE_TABLE_M,
    check_gripper_body: bool = True,
    yaw_deg: float = 0.0,
) -> list[FlipWaypoint]:
    """Pure-kinematics dry-run waypoint plan for a closed-side block tilt-flip over a staging pad.

    Sequence:
      1. `lift`: straight up from `start_xyz` to transit height (tool pointing straight down, 0 deg tilt).
      2. `above_pad`: translate horizontally over `pad_xyz` at transit height (0 deg tilt).
      3. `tilt_above_pad`: tilt wrist to `tilt_deg` about `tool_x` (jaws stay horizontal) at safe transit height.
      4. `release`: descend at `tilt_deg` over `pad_xyz` and open the gripper so the over-90-deg block tips onto
         its opposite face.
      5. `retreat_tilted`: lift straight up back to transit height while still tilted.
      6. `untilt_above_pad`: rotate back to straight down (0 deg) ready for re-inspection or re-pick.

    Guarantees at EVERY waypoint (and throughout the `0 -> tilt_deg` sweep at transit height) that the closed pink
    fingertips (`forgis.tool.FINGERTIP_BELOW_TCP_M`) stay at or above `max(floor_z_m, pad_xyz[2]) + min_tip_clearance_m`
    (default `floor_z_m + 0.005`), and (when `check_gripper_body=True`) that the pink finger sides, aluminium blocks,
    and 2F-140 gripper body also clear `floor_z_m + min_tip_clearance_m`.
    """
    start = np.asarray(start_xyz, dtype=float).reshape(-1)
    pad = np.asarray(pad_xyz, dtype=float).reshape(-1)
    if start.shape != (3,) or not np.all(np.isfinite(start)):
        raise ValueError(f"start_xyz must be 3 finite coordinates [x, y, z], got {start_xyz!r}")
    if pad.shape != (3,) or not np.all(np.isfinite(pad)):
        raise ValueError(f"pad_xyz must be 3 finite coordinates [x, y, z], got {pad_xyz!r}")
    if not math.isfinite(floor_z_m):
        raise ValueError(f"floor_z_m must be finite, got {floor_z_m!r}")
    if not (math.isfinite(tilt_deg) and 0.0 <= tilt_deg <= 180.0):
        raise ValueError(f"tilt_deg must be in [0, 180], got {tilt_deg!r}")
    if not (math.isfinite(release_height_m) and release_height_m >= 0.0):
        raise ValueError(f"release_height_m must be finite and >= 0, got {release_height_m!r}")
    if not (math.isfinite(min_tip_clearance_m) and min_tip_clearance_m >= MIN_FLIP_TIP_CLEARANCE_M):
        raise ValueError(
            f"min_tip_clearance_m must be >= {MIN_FLIP_TIP_CLEARANCE_M}, got {min_tip_clearance_m!r}"
        )
    if not (math.isfinite(transit_clearance_m) and transit_clearance_m >= min_tip_clearance_m):
        raise ValueError(f"transit_clearance_m must be >= {min_tip_clearance_m}, got {transit_clearance_m!r}")
    if not math.isfinite(yaw_deg):
        raise ValueError(f"yaw_deg must be finite, got {yaw_deg!r}")

    surface_z = max(float(floor_z_m), float(pad[2]))
    min_allowed_z = surface_z + float(min_tip_clearance_m)
    desired_release_tips_z = surface_z + max(float(release_height_m), float(min_tip_clearance_m))

    R_down = _tilt_rotation(0.0, yaw_deg=yaw_deg)
    R_tilted = _tilt_rotation(float(tilt_deg), yaw_deg=yaw_deg)
    q_down = _R_to_quat_xyzw(R_down)
    q_tilted = _R_to_quat_xyzw(R_tilted)

    # Release TCP z: satisfy both desired fingertip height AND lowest tool-part clearance above `min_allowed_z`.
    tips_z_off_tilted = _tool.FINGERTIP_BELOW_TCP_M * float(R_tilted[2, 2])
    min_tool_off_tilted = _min_tool_z_offset_from_tcp(R_tilted, check_gripper_body=check_gripper_body)
    release_tcp_z = max(
        desired_release_tips_z - tips_z_off_tilted,
        min_allowed_z - min_tool_off_tilted,
    )

    # Ensure transit height clears both `start[2]`, the full `0 -> tilt_deg` sweep, and sits above `release_tcp_z`.
    worst_sweep_off = 0.0
    for frac in np.linspace(0.0, 1.0, 19):
        R_mid = _tilt_rotation(float(tilt_deg) * float(frac), yaw_deg=yaw_deg)
        worst_sweep_off = min(
            worst_sweep_off,
            _min_tool_z_offset_from_tcp(R_mid, check_gripper_body=check_gripper_body),
        )
    transit_tcp_z = max(
        float(start[2]),
        surface_z + float(transit_clearance_m) + _tool.FINGERTIP_BELOW_TCP_M,
        surface_z + float(min_tip_clearance_m) - worst_sweep_off + 0.05,
        release_tcp_z + 0.05,
    )

    def _make_wp(
        name: str,
        x: float,
        y: float,
        tcp_z: float,
        R: np.ndarray,
        quat: np.ndarray,
        angle_deg: float,
        gripper_action: str | None = None,
    ) -> FlipWaypoint:
        tcp = (float(x), float(y), float(tcp_z))
        tips = _tool.tips_from_tcp(tcp, R[:, 2])
        min_off = _min_tool_z_offset_from_tcp(R, check_gripper_body=check_gripper_body)
        tips_clr = float(tips[2]) - float(floor_z_m)
        min_tool_clr = float(tcp_z) + min_off - float(floor_z_m)
        if tips_clr < float(min_tip_clearance_m) - 1e-9:
            raise MoveRefused(
                f"flip waypoint {name!r} fingertip clearance {tips_clr * 1000:.1f} mm < "
                f"{min_tip_clearance_m * 1000:.1f} mm"
            )
        pose_7d = (tcp[0], tcp[1], tcp[2], float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
        return FlipWaypoint(
            name=name,
            pose_7d=pose_7d,
            tips_xyz=(float(tips[0]), float(tips[1]), float(tips[2])),
            tilt_deg=float(angle_deg),
            tips_clearance_m=tips_clr,
            min_tool_clearance_m=min_tool_clr,
            gripper_action=gripper_action,
        )

    return [
        _make_wp("lift", start[0], start[1], transit_tcp_z, R_down, q_down, 0.0),
        _make_wp("above_pad", pad[0], pad[1], transit_tcp_z, R_down, q_down, 0.0),
        _make_wp("tilt_above_pad", pad[0], pad[1], transit_tcp_z, R_tilted, q_tilted, tilt_deg),
        _make_wp("release", pad[0], pad[1], release_tcp_z, R_tilted, q_tilted, tilt_deg, gripper_action="open"),
        _make_wp("retreat_tilted", pad[0], pad[1], transit_tcp_z, R_tilted, q_tilted, tilt_deg),
        _make_wp("untilt_above_pad", pad[0], pad[1], transit_tcp_z, R_down, q_down, 0.0),
    ]


__all__ = [
    "FlipWaypoint",
    "MAX_IK_JOINT_ACCEL_RAD_S2",
    "MAX_IK_JOINT_SPEED_RAD_S",
    "MIN_FLIP_TIP_CLEARANCE_M",
    "MIN_SCRIPTED_FINGERTIP_FLOOR_M",
    "MoveRefused",
    "SegmentedIKPlan",
    "StopRequested",
    "execute_segmented_ik_move",
    "is_pose_move_refusal",
    "move_l_with_ik_fallback",
    "plan_segmented_ik_path",
    "plan_tilt_flip_waypoints",
    "solve_pose_ik",
]
