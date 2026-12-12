"""UR12e_2 forward kinematics, the ROS ur_description way.

Calibration constants copied from the cell's own factory calibration
(cells/UR12e_2/ur_calibration.yaml: SN 20245200109, hash calib_17906516324204548468,
extracted 2026-12-08). Verified against data/calibration/cam2_run1 (26 samples):
max FK-vs-reported TCP error ~0.005 mm / 0.0003 deg.

Convention (matches ur_description/ur_calibration): from the UR base frame,
T = Prod_i [ Trans(x,y,z) . RPY(roll,pitch,yaw) . Rz(q_i) ] over the 6 joints,
URDF rpy convention R = Rz(yaw)Ry(pitch)Rx(roll); then wrist_3 -> flange
rpy(0,-pi/2,-pi/2) -> tool0 rpy(pi/2,0,pi/2) (net identity w.r.t. wrist_3);
TCP = tool0 . Trans(0,0,0.240).
"""

from __future__ import annotations

import math

import numpy as np

# (x, y, z, roll, pitch, yaw) per joint, from the robot's own calibration file.
KINEMATICS = {
    "shoulder": (0.0, 0.0, 0.18059228767380017,
                 -0.0, 0.0, -1.9453182155404484e-08),
    "upper_arm": (-9.5488387302377118e-05, 0.0, 0.0,
                  1.5711705240188318, 0.0, 3.5352990466426405e-06),
    "forearm": (-0.61224456975624431, 0.0, 0.0,
                3.1406820428166, 3.141333850788921, -3.1415892003872528),
    "wrist_1": (-0.57126521915671946, -0.0010536190917195371, 0.1736843194989216,
                0.0060662135229206746, -0.00095279758606369098, -2.5390570462085101e-06),
    "wrist_2": (-1.2746518896753502e-05, -0.11977434981938848, 0.0001083564153660242,
                1.5698916557533196, 0.0, -1.6359710950583641e-06),
    "wrist_3": (7.4349651364307627e-05, 0.11556179474013538, 4.9351951916872891e-05,
                1.5712233879099264, 3.1415926535897931, 3.141592587839158),
}
JOINT_ORDER = ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3")

TCP_OFFSET_M = 0.240
TABLE_Z_M = 0.0035


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _trans_rot(xyz, rpy) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = _rpy(*rpy)
    m[:3, 3] = xyz
    return m


def _rz(q: float) -> np.ndarray:
    m = np.eye(4)
    c, s = math.cos(q), math.sin(q)
    m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return m


_FLANGE = _trans_rot((0, 0, 0), (0, -math.pi / 2, -math.pi / 2))
_TOOL0 = _trans_rot((0, 0, 0), (math.pi / 2, 0, math.pi / 2))
_TCP = _trans_rot((0, 0, TCP_OFFSET_M), (0, 0, 0))


def link_frames(q) -> list[np.ndarray]:
    """4x4 frames: [base, the 6 joint links, tool0, tcp] (9 total), UR base frame."""
    q = [float(v) for v in q]
    frames = [np.eye(4)]
    m = np.eye(4)
    for name, qi in zip(JOINT_ORDER, q):
        x, y, z, r, p, ya = KINEMATICS[name]
        m = m @ _trans_rot((x, y, z), (r, p, ya)) @ _rz(qi)
        frames.append(m.copy())
    tool0 = m @ _FLANGE @ _TOOL0
    frames.append(tool0)
    frames.append(tool0 @ _TCP)
    return frames


def _rot_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w = s / 4
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(0.0, 1.0 + R[i, i] - R[j, j] - R[k, k])) * 2
        qq = [0.0, 0.0, 0.0]
        qq[i] = s / 4
        qq[j] = (R[j, i] + R[i, j]) / s
        qq[k] = (R[k, i] + R[i, k]) / s
        w = (R[k, j] - R[j, k]) / s
        x, y, z = qq
    return (x, y, z, w)


def fk_tcp(q) -> list[float]:
    """[x, y, z, qx, qy, qz, qw] of the TCP in the UR base frame."""
    m = link_frames(q)[-1]
    return list(m[:3, 3]) + list(_rot_to_quat(m[:3, :3]))


def quat_to_rpy_deg(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float, float]:
    """Quaternion -> (roll, pitch, yaw) degrees, R = Rz(yaw)Ry(pitch)Rx(roll)."""
    # rotation matrix from quaternion
    x, y, z, w = qx, qy, qz, qw
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def pose_error(a, b) -> tuple[float, float]:
    """(mm, deg) between two [x,y,z,qx,qy,qz,qw] poses."""
    pa, pb = np.asarray(a, float), np.asarray(b, float)
    mm = float(np.linalg.norm(pa[:3] - pb[:3]) * 1000.0)
    d = abs(float(np.dot(pa[3:], pb[3:])))
    deg = 2.0 * math.degrees(math.acos(min(1.0, d)))
    return mm, deg
