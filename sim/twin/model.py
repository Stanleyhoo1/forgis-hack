"""Robot and camera model of the UR12e_2 cell: FK/IK from the arm's own factory calibration, the 2F-140, cam2.

Frames (all metres, radians):
- ``base``: the controller's base frame (what ``tcp_pose`` and the pendant report). ur_description's ``base_link``
  is this frame turned 180 deg about z; its ``base_link_inertia`` (where the joint chain starts) equals ``base``.
- ``tool0``: the flange as the controller reports it with a zero TCP (z out of the flange). ur_description's
  ``flange`` frame is the same point with other axes. ``fk_flange`` returns ``tool0``.
- ``tcp``: ``tool0`` shifted by ``robot.tcp_offset_m`` (0.240 m along z: the cell's TCP, the STOCK 2F-140's closed
  fingertip ends; cam2's calibration and every recording use it).
- ``fingertips``: ``tool0`` shifted by ``gripper.pink_fingers.fingertip_from_tool0_m`` (0.272 m): our pink fingertips'
  ends, closed, 32 mm past the TCP. They replace the stock pads: links ``<side>_finger_block`` (aluminium) and
  ``<side>_pink_finger`` hang off each pad frame (which is kept, without geometry).
- ``cam2_optical``: OpenCV optical frame (x right, y down, z forward) at ``flange_T_camera`` from cam2.json
  (its "flange" is ``tool0``).

FK follows ur_description's ur_macro.xacro exactly: each joint = Translate(x, y, z) * RPY(roll, pitch, yaw) from
the calibration yaml, then a turn about z by q. It matches the controller's tcp_pose to ~0.005 mm (tests).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SIM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SIM_ROOT.parent
DEFAULT_CONFIG = SIM_ROOT / "cell.yaml"

ARM_JOINTS = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)
ARM_SEGMENTS = ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3")
ARM_LINKS = (
    "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
)
GRIPPER_JOINT = "finger_joint"


# ----------------------------------------------------------------------------------------------- config


def load_config(path: str | Path | None = None) -> dict:
    """sim/cell.yaml (or ``path``) as a dict, with ``_path`` and ``_root`` (the repo root, for relative paths)."""
    p = Path(path) if path is not None else DEFAULT_CONFIG
    with open(p) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(p.resolve())
    cfg["_root"] = str(REPO_ROOT)
    return cfg


def resolve(cfg: dict | None, rel: str | Path) -> Path:
    """A path from cell.yaml: absolute as is, else relative to the repo root."""
    p = Path(rel)
    if p.is_absolute():
        return p
    root = Path(cfg["_root"]) if cfg and "_root" in cfg else REPO_ROOT
    return root / p


# ----------------------------------------------------------------------------------------------- transforms


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def transform(xyz: Any = (0.0, 0.0, 0.0), rpy: Any = (0.0, 0.0, 0.0)) -> np.ndarray:
    """4x4 from a translation and URDF rpy."""
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*rpy)
    T[:3, 3] = xyz
    return T


def axis_angle(axis: Any, angle: float) -> np.ndarray:
    """3x3 rotation about a unit axis (Rodrigues)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def rot_z(angle: float) -> np.ndarray:
    """4x4 turn about z."""
    c, s = np.cos(angle), np.sin(angle)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def rotvec(Rm: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a 3x3 rotation."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(Rm).as_rotvec()


def look_at(eye: Any, target: Any, upside_down: bool = False) -> np.ndarray:
    """base_T_camera (OpenCV optical frame) of a camera at eye looking at target, image x level with the floor;
    upside_down turns it 180 deg about its view axis (a camera mounted upside down)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-9:  # looking straight down or up
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    if upside_down:
        x, y = -x, -y
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = eye
    return T


def pose_to_matrix(pose: Any) -> np.ndarray:
    """[x, y, z, qx, qy, qz, qw] (the controller's tcp_pose) to 4x4."""
    from scipy.spatial.transform import Rotation

    p = np.asarray(pose, float)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(p[3:7]).as_matrix()
    T[:3, 3] = p[:3]
    return T


def matrix_to_pose(T: np.ndarray) -> np.ndarray:
    """4x4 to [x, y, z, qx, qy, qz, qw]."""
    from scipy.spatial.transform import Rotation

    return np.concatenate([T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()])


def pose_error(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """(position error m, rotation error rad) between two 4x4 poses."""
    dp = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2
    return dp, float(np.arccos(np.clip(c, -1.0, 1.0)))


# ----------------------------------------------------------------------------------------------- joints


@dataclass
class Joint:
    """A URDF joint. ``origin`` is parent_T_joint; a revolute joint then turns about ``axis`` by its value."""

    name: str
    type: str  # "revolute", "continuous" or "fixed"
    parent: str
    child: str
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    lower: float = -np.inf
    upper: float = np.inf
    velocity: float = 3.1416
    effort: float = 1000.0
    mimic: tuple[str, float, float] | None = None  # (joint, multiplier, offset)
    origin: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.origin = transform(self.xyz, self.rpy)

    def motion(self, value: float) -> np.ndarray:
        """joint_T_child for a joint value."""
        if self.type == "fixed":
            return np.eye(4)
        T = np.eye(4)
        T[:3, :3] = axis_angle(self.axis, value)
        return T


def robotiq_2f140_joints(prefix: str = "") -> list[Joint]:
    """The 2F-140's linkage, as robotiq_arg2f_140_model_macro.xacro (ros-industrial-attic/robotiq, BSD).

    One driven joint, ``finger_joint`` (0 = open, 0.7 = closed), the others mimic it. Root: robotiq_arg2f_base_link,
    its z the gripper axis, its fingers closing along its y.
    """
    b = f"{prefix}robotiq_arg2f_base_link"
    a = np.pi / 2 + 0.725
    js = [
        Joint(f"{prefix}finger_joint", "revolute", b, f"{prefix}left_outer_knuckle", (0, -0.030601, 0.054905),
              (a, 0, 0), (-1, 0, 0), 0.0, 0.7, 2.0),
        Joint(f"{prefix}right_outer_knuckle_joint", "revolute", b, f"{prefix}right_outer_knuckle",
              (0, 0.030601, 0.054905), (a, 0, np.pi), (1, 0, 0), -0.725, 0.725, 2.0,
              mimic=(f"{prefix}finger_joint", -1.0, 0.0)),
    ]
    for side, reflect in (("left", 1.0), ("right", -1.0)):
        p = f"{prefix}{side}"
        js += [
            Joint(f"{p}_outer_finger_joint", "fixed", f"{p}_outer_knuckle", f"{p}_outer_finger",
                  (0, 0.01821998610742, 0.0260018192872234)),
            Joint(f"{p}_inner_knuckle_joint", "revolute", b, f"{p}_inner_knuckle", (0, reflect * -0.0127, 0.06142),
                  (a, 0, (reflect - 1) * np.pi / 2), (1, 0, 0), -0.8757, 0.8757, 2.0,
                  mimic=(f"{prefix}finger_joint", -1.0, 0.0)),
            Joint(f"{p}_inner_finger_joint", "revolute", f"{p}_outer_finger", f"{p}_inner_finger",
                  (0, 0.0817554015893473, -0.0282203446692936), (-0.725, 0, 0), (1, 0, 0), -0.8757, 0.8757, 2.0,
                  mimic=(f"{prefix}finger_joint", 1.0, 0.0)),
            Joint(f"{p}_inner_finger_pad_joint", "fixed", f"{p}_inner_finger", f"{p}_inner_finger_pad",
                  (0, 0.0457554015893473, -0.0272203446692936)),
        ]
    return js


# The finger pads (the xacro's "big pads" box, x y z in the pad link's frame; y runs along the finger to its end,
# z is the thickness, facing the other finger): the opening is between their inner faces, the fingertip ends are
# the pads' far ends.
PAD_SIZE = (0.027, 0.065, 0.0075)
PAD_HALF_THICKNESS = PAD_SIZE[2] / 2
FINGER_TIP_LOCAL = np.array([0.0, PAD_SIZE[1] / 2, 0.0])  # in the pad's frame
PINK_LINKS = ("pink_finger", "finger_block")  # our fingers' links under each pad: "<side>_pink_finger", ...


# ----------------------------------------------------------------------------------------------- robot


class Ur12e:
    """The UR12e_2 arm with its factory calibration, the 2F-140 and cam2 (see module docstring for frames)."""

    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = cfg if cfg is not None else load_config()
        rc = self.cfg["robot"]
        with open(resolve(self.cfg, rc["calibration"])) as f:
            self.kinematics = yaml.safe_load(f)["kinematics"]
        lim = rc["joint_limits"]
        self.lower = np.array([lim[j][0] if lim[j] is not None else -np.inf for j in ARM_JOINTS], float)
        self.upper = np.array([lim[j][1] if lim[j] is not None else np.inf for j in ARM_JOINTS], float)
        self.max_velocity = float(rc.get("max_joint_speed_rad_s", 3.1416))
        self.tcp_offset = np.asarray(rc["tcp_offset_m"], float)
        self.home = np.radians(np.asarray(rc["home_deg"], float))
        self.tool0_T_tcp = np.eye(4)
        self.tool0_T_tcp[:3, 3] = self.tcp_offset

        # arm chain: base (= base_link_inertia) -> shoulder ... wrist_3, then ur_description's flange and tool0
        self.arm_joints: list[Joint] = []
        parent = "base_link_inertia"
        for name, seg, link, lo, hi in zip(ARM_JOINTS, ARM_SEGMENTS, ARM_LINKS, self.lower, self.upper):
            k = self.kinematics[seg]
            jt = "continuous" if not np.isfinite(lo) else "revolute"
            self.arm_joints.append(Joint(name, jt, parent, link, (k["x"], k["y"], k["z"]),
                                         (k["roll"], k["pitch"], k["yaw"]), (0, 0, 1), lo, hi, self.max_velocity,
                                         330.0))
            parent = link
        self._arm_origins = [j.origin for j in self.arm_joints]
        self.wrist3_T_flange = transform(rpy=(0, -np.pi / 2, -np.pi / 2))  # ur_description's "flange"
        self.flange_T_tool0 = transform(rpy=(np.pi / 2, 0, np.pi / 2))
        self.wrist3_T_tool0 = self.wrist3_T_flange @ self.flange_T_tool0

        # gripper on tool0 (tool.xacro: coupling rq_mount along z, rq_yaw about z; fingers close along tool0 x)
        g = self.cfg["gripper"]
        self.gripper_cfg = g
        self.tool0_T_gripper = transform((0, 0, g["coupling_m"]), (0, 0, np.radians(g.get("yaw_deg", 0.0))))
        # Robotiq's base link closes along its y: turn it -90 deg so that its y is the gripper frame's x
        self.gripper_T_robotiq = transform(rpy=(0, 0, -np.pi / 2))
        self.gripper_joints = robotiq_2f140_joints()
        self._finger_table: tuple[np.ndarray, np.ndarray] | None = None
        # our pink fingers (cell.yaml gripper.pink_fingers): fixed links under each pad frame, the geometry in it
        self.pink: dict[str, Any] | None = None
        self.fingertip_offset = float(self.tcp_offset[2])
        if g.get("pink_fingers"):
            self.pink = self._pink_geometry(g["pink_fingers"])
            self.fingertip_offset = float(g["pink_fingers"]["fingertip_from_tool0_m"])
            for side in ("left", "right"):
                self.gripper_joints += [
                    Joint(f"{side}_finger_block_joint", "fixed", f"{side}_inner_finger_pad", f"{side}_finger_block",
                          tuple(float(v) for v in self.pink["block_centre"])),
                    Joint(f"{side}_pink_finger_joint", "fixed", f"{side}_inner_finger_pad", f"{side}_pink_finger"),
                ]
        self.tool0_T_fingertips = np.eye(4)
        self.tool0_T_fingertips[2, 3] = self.fingertip_offset

        # cameras on the tool
        self.tool0_T_camera: dict[str, np.ndarray] = {}
        cams = self.cfg.get("cameras", {})
        if "cam2" in cams and cams["cam2"].get("calibration"):
            with open(resolve(self.cfg, cams["cam2"]["calibration"])) as f:
                c2 = json.load(f)
            self.tool0_T_camera["cam2"] = np.asarray(c2["hand_eye"]["flange_T_camera"], float)
        self._base_T_cam_fixed: dict[str, np.ndarray] = {}
        for name, cc in cams.items():
            if cc.get("mount") != "fixed":
                continue
            if cc.get("base_T_camera") is not None:
                self._base_T_cam_fixed[name] = np.asarray(cc["base_T_camera"], float)
            elif cc.get("look_from") is not None:
                self._base_T_cam_fixed[name] = look_at(cc["look_from"], cc["look_at"], bool(cc.get("upside_down")))

    # ------------------------------------------------------------------ FK

    def _arm_frames(self, q: Any) -> list[np.ndarray]:
        """base_T_<link> for the six arm links (each the frame its joint turns)."""
        q = np.asarray(q, float)
        T = np.eye(4)
        out = []
        for i in range(6):
            T = T @ self._arm_origins[i] @ rot_z(q[i])
            out.append(T)
        return out

    def fk_flange(self, q: Any) -> np.ndarray:
        """base_T_tool0: the flange with a zero TCP, as the controller reports it."""
        return self._arm_frames(q)[-1] @ self.wrist3_T_tool0

    def fk(self, q: Any) -> np.ndarray:
        """base_T_tcp."""
        return self.fk_flange(q) @ self.tool0_T_tcp

    def tcp_pose(self, q: Any) -> np.ndarray:
        """The TCP as the controller reports it: [x, y, z, qx, qy, qz, qw]."""
        return matrix_to_pose(self.fk(q))

    def within_limits(self, q: Any, margin: float = 0.0) -> bool:
        """All six joints inside the cell's position limits (wrist 3 is unlimited)."""
        q = np.asarray(q, float)
        return bool(np.all(q >= self.lower + margin) and np.all(q <= self.upper - margin))

    # gripper opening: 0 = open .. 1 = closed, from the open and closed widths (PR #1's convention)

    def width_from_gripper(self, g: float) -> float:
        """Finger opening (m) for a gripper value 0 (open) .. 1 (closed)."""
        o, c = self.gripper_cfg["open_width_m"], self.gripper_cfg["closed_width_m"]
        return float(o - np.clip(g, 0.0, 1.0) * (o - c))

    def gripper_from_width(self, w: float) -> float:
        """Gripper value 0 (open) .. 1 (closed) for a finger opening (m), as PR #1's converter."""
        o, c = self.gripper_cfg["open_width_m"], self.gripper_cfg["closed_width_m"]
        return float(np.clip((o - w) / (o - c), 0.0, 1.0))

    def _gripper_link_frames(self, theta: float) -> dict[str, np.ndarray]:
        """robotiq_arg2f_base_link_T_<link> for a finger_joint angle."""
        frames = {"robotiq_arg2f_base_link": np.eye(4)}
        values = {GRIPPER_JOINT: theta}
        for j in self.gripper_joints:
            if j.mimic is not None:
                v = j.mimic[1] * values[j.mimic[0]] + j.mimic[2]
            else:
                v = values.get(j.name, 0.0)
            values[j.name] = v
            frames[j.child] = frames[j.parent] @ j.origin @ j.motion(v)
        return frames

    def _pink_geometry(self, pf: dict) -> dict[str, Any]:
        """Our fingers in a pad's own frame (the same for both: they are mirror images), from cell.yaml's sizes for
        the closed gripper (tool0 frame, right finger at +x): the pink finger's 8 corners (inner face on the tool
        axis, outer face tapering from top_outer_m to tip_outer_m, its end at fingertip_from_tool0_m) and the block's
        centre and box size (pad axes)."""
        theta = self.finger_angle(1.0)
        rq = self.tool0_T_gripper @ self.gripper_T_robotiq
        pad_T_tool0 = np.linalg.inv(rq @ self._gripper_link_frames(theta)["right_inner_finger_pad"])
        tip, length = float(pf["fingertip_from_tool0_m"]), float(pf["length_m"])
        top, hw = tip - length, float(pf["width_m"]) / 2
        corners = [(x, y, z) for z, x_out in ((top, float(pf["top_outer_m"])), (tip, float(pf["tip_outer_m"])))
                   for x in (0.0, x_out) for y in (-hw, hw)]
        local = (pad_T_tool0 @ np.c_[np.array(corners), np.ones(8)].T).T[:, :3]
        b = pf["block"]
        lo = np.array([float(b["inner_m"]), -float(b["width_m"]) / 2, top - float(b["thickness_m"])])
        hi = np.array([float(b["outer_m"]), float(b["width_m"]) / 2, top])
        centre = (pad_T_tool0 @ np.r_[(lo + hi) / 2, 1.0])[:3]
        size = np.abs(pad_T_tool0[:3, :3] @ (hi - lo))
        tip_centre = (pad_T_tool0 @ np.array([float(pf["tip_outer_m"]) / 2, 0.0, tip, 1.0]))[:3]
        return {"pink_vertices": local, "block_centre": centre, "block_size": size, "tip_local": tip_centre,
                "pink_rgb": tuple(pf.get("rgb", (0.96, 0.42, 0.66))),
                "block_rgb": tuple(b.get("rgb", (0.72, 0.74, 0.77)))}

    def _pad_width(self, theta: float) -> float:
        """Distance between the two pads' inner faces (m) at a finger_joint angle."""
        f = self._gripper_link_frames(theta)
        a = f["left_inner_finger_pad"][:3, 3]
        b = f["right_inner_finger_pad"][:3, 3]
        return float(abs(a[1] - b[1]) - 2 * PAD_HALF_THICKNESS)

    def finger_angle(self, g: float) -> float:
        """finger_joint (rad) giving the opening of gripper value g, from the linkage (pads' inner faces)."""
        if self._finger_table is None:
            th = np.linspace(0.0, 0.7, 141)  # the joint's range
            w = np.array([self._pad_width(t) for t in th])
            self._finger_table = (w[::-1], th[::-1])  # increasing width for np.interp
        w_target = self.width_from_gripper(g)
        return float(np.interp(w_target, *self._finger_table))

    def gripper_joint_values(self, g: float) -> dict[str, float]:
        """Every gripper joint's value (the driven finger_joint and its mimics) for gripper value g."""
        theta = self.finger_angle(g)
        out = {GRIPPER_JOINT: theta}
        for j in self.gripper_joints:
            if j.mimic is not None:
                out[j.name] = j.mimic[1] * out[j.mimic[0]] + j.mimic[2]
        return out

    def joint_values(self, q: Any, gripper: float = 0.0) -> dict[str, float]:
        """URDF joint name -> value for arm joints q and a gripper value (for ur12e_2f140.urdf / Isaac Sim)."""
        out = dict(zip(ARM_JOINTS, (float(v) for v in np.asarray(q, float))))
        out.update(self.gripper_joint_values(gripper))
        return out

    def camera_pose(self, q: Any, cam: str = "cam2") -> np.ndarray:
        """base_T_camera, OpenCV optical frame (x right, y down, z forward)."""
        if cam in self.tool0_T_camera:
            return self.fk_flange(q) @ self.tool0_T_camera[cam]
        if cam in self._base_T_cam_fixed:
            return self._base_T_cam_fixed[cam].copy()
        raise KeyError(f"no pose for camera {cam!r}")

    def link_poses(self, q: Any, gripper: float = 0.0) -> dict[str, np.ndarray]:
        """base_T_<link> for every link of the URDF (arm, flange, tool0, tcp, gripper links, cameras)."""
        frames = self._arm_frames(q)
        out = {"base_link": rot_z(np.pi), "base_link_inertia": np.eye(4), "base": np.eye(4)}
        out.update(dict(zip(ARM_LINKS, frames)))
        w3 = frames[-1]
        out["flange"] = w3 @ self.wrist3_T_flange
        out["tool0"] = w3 @ self.wrist3_T_tool0
        out["tcp"] = out["tool0"] @ self.tool0_T_tcp
        out["fingertips"] = out["tool0"] @ self.tool0_T_fingertips
        out["gripper"] = out["tool0"] @ self.tool0_T_gripper
        rq = out["gripper"] @ self.gripper_T_robotiq
        for name, T in self._gripper_link_frames(self.finger_angle(gripper)).items():
            out[name] = rq @ T
        for cam, T in self.tool0_T_camera.items():
            out[f"{cam}_optical"] = out["tool0"] @ T
        return out

    def fingertip_points(self, q: Any, gripper: float = 0.0) -> np.ndarray:
        """(2, 3) base-frame points at the two fingers' far ends (centre of the end face): the pink fingertips, or
        the stock pads' without pink_fingers in cell.yaml."""
        lp = self.link_poses(q, gripper)
        p = np.append(self.pink["tip_local"] if self.pink is not None else FINGER_TIP_LOCAL, 1.0)
        return np.stack([(lp[f"{s}_inner_finger_pad"] @ p)[:3] for s in ("left", "right")])

    def fingertip_reach(self, gripper: float = 1.0) -> float:
        """How far the fingers reach along tool0 z (m, from the flange face) at a gripper value: closed, the pink
        fingertips' 0.272 (fingertip_offset); the stock pads' (pad_reach) without pink_fingers in cell.yaml."""
        if self.pink is None:
            return self.pad_reach(gripper)
        lp = self.link_poses(self.home, gripper)
        tool0_inv = np.linalg.inv(lp["tool0"])
        v = np.c_[self.pink["pink_vertices"], np.ones(8)].T
        return float(max((tool0_inv @ lp[f"{s}_pink_finger"] @ v)[2].max() for s in ("left", "right")))

    def pad_reach(self, gripper: float = 1.0) -> float:
        """How far the STOCK pads would reach along tool0 z (m, from the flange face): the TCP's z if closed (what
        gripper.coupling_m is fitted to)."""
        lp = self.link_poses(self.home, gripper)
        tool0_inv = np.linalg.inv(lp["tool0"])
        h = np.array(PAD_SIZE) / 2
        corners = np.array([[sx * h[0], sy * h[1], sz * h[2], 1.0] for sx in (-1, 1) for sy in (-1, 1)
                            for sz in (-1, 1)])
        z = [(tool0_inv @ lp[f"{s}_inner_finger_pad"] @ corners.T)[2].max() for s in ("left", "right")]
        return float(max(z))

    # ------------------------------------------------------------------ Jacobian and IK

    def jacobian(self, q: Any) -> np.ndarray:
        """6x6 geometric Jacobian of the TCP in the base frame (rows: v, w)."""
        q = np.asarray(q, float)
        T = np.eye(4)
        axes, origins = [], []
        for i in range(6):
            T = T @ self._arm_origins[i]
            axes.append(T[:3, 2].copy())
            origins.append(T[:3, 3].copy())
            T = T @ rot_z(q[i])
        p = (T @ self.wrist3_T_tool0 @ self.tool0_T_tcp)[:3, 3]
        J = np.zeros((6, 6))
        for i in range(6):
            J[:3, i] = np.cross(axes[i], p - origins[i])
            J[3:, i] = axes[i]
        return J

    def _refine(self, T_target: np.ndarray, q0: np.ndarray, iters: int = 30,
                tol: float = 1e-9) -> np.ndarray | None:
        """Newton (damped least squares) on the TCP pose from q0; None if it doesn't converge."""
        q = np.array(q0, float)
        for _ in range(iters):
            T = self.fk(q)
            e = np.concatenate([T_target[:3, 3] - T[:3, 3], rotvec(T_target[:3, :3] @ T[:3, :3].T)])
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < tol:
                return q
            J = self.jacobian(q)
            lam = 1e-6
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            n = np.max(np.abs(dq))
            if n > 0.5:
                dq *= 0.5 / n
            q = q + dq
        T = self.fk(q)
        dp, dr = pose_error(T, T_target)
        return q if dp < 1e-7 and dr < 1e-6 else None

    def _dh(self) -> tuple[float, float, float, float, float, float]:
        """Nominal DH lengths from the calibration (d1, a2, a3, d4, d5, d6), for the analytic seeds."""
        k = self.kinematics
        return (k["shoulder"]["z"], k["forearm"]["x"], k["wrist_1"]["x"], k["wrist_1"]["z"], -k["wrist_2"]["y"],
                k["wrist_3"]["y"])

    def analytic_ik_nominal(self, T_tool0: np.ndarray) -> list[np.ndarray]:
        """Up to 8 closed-form solutions for ideal UR kinematics (no calibration offsets) reaching base_T_tool0.

        Standard UR DH (Hawkins 2013); its base and tool frames are the controller's (base, tool0). Used as seeds.
        """
        d1, a2, a3, d4, d5, d6 = self._dh()
        alpha = (np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0)
        a = (0.0, a2, a3, 0.0, 0.0, 0.0)
        d = (d1, 0.0, 0.0, d4, d5, d6)

        def dh(i: int, th: float) -> np.ndarray:
            ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(alpha[i]), np.sin(alpha[i])
            return np.array([[ct, -st * ca, st * sa, a[i] * ct], [st, ct * ca, -ct * sa, a[i] * st],
                             [0, sa, ca, d[i]], [0, 0, 0, 1]])

        T = T_tool0
        sols: list[np.ndarray] = []
        p05 = T @ np.array([0, 0, -d6, 1])
        r = np.hypot(p05[0], p05[1])
        if r < abs(d4):
            return sols
        psi = np.arctan2(p05[1], p05[0])
        phi = np.arccos(np.clip(d4 / r, -1, 1))
        for s1 in (1, -1):
            t1 = psi + s1 * phi + np.pi / 2
            c5 = (T[0, 3] * np.sin(t1) - T[1, 3] * np.cos(t1) - d4) / d6
            if abs(c5) > 1.01:  # nominal vs calibrated: allow a little
                continue
            for s5 in (1, -1):
                t5 = s5 * np.arccos(np.clip(c5, -1, 1))
                st5 = np.sin(t5)
                if abs(st5) < 1e-9:
                    t6 = 0.0
                else:
                    t6 = np.arctan2((-T[0, 1] * np.sin(t1) + T[1, 1] * np.cos(t1)) / st5,
                                    (T[0, 0] * np.sin(t1) - T[1, 0] * np.cos(t1)) / st5)
                T01 = dh(0, t1)
                T45 = dh(4, t5)
                T56 = dh(5, t6)
                T14 = np.linalg.inv(T01) @ T @ np.linalg.inv(T45 @ T56)
                p13 = (T14 @ np.array([0, -d4, 0, 1]))[:3]
                n13 = np.linalg.norm(p13)
                c3 = (n13 ** 2 - a2 ** 2 - a3 ** 2) / (2 * a2 * a3)
                if abs(c3) > 1.01:
                    continue
                for s3 in (1, -1):
                    t3 = s3 * np.arccos(np.clip(c3, -1, 1))
                    t2 = -np.arctan2(p13[1], -p13[0]) + np.arcsin(np.clip(a3 * np.sin(t3) / n13, -1, 1))
                    T13 = dh(1, t2) @ dh(2, t3)
                    T34 = np.linalg.inv(T13) @ T14
                    t4 = np.arctan2(T34[1, 0], T34[0, 0])
                    q = np.array([t1, t2, t3, t4, t5, t6])
                    sols.append((q + np.pi) % (2 * np.pi) - np.pi)
        return sols

    def _wrap_to_limits(self, q: np.ndarray, q_seed: np.ndarray) -> np.ndarray | None:
        """q with each joint moved by whole turns to the value inside the limits nearest the seed; None if none."""
        out = np.empty(6)
        for i in range(6):
            base = q[i] + 2 * np.pi * np.round((q_seed[i] - q[i]) / (2 * np.pi))
            cands = [base + k * 2 * np.pi for k in (-1, 0, 1)]
            cands = [c for c in cands if self.lower[i] - 1e-9 <= c <= self.upper[i] + 1e-9]
            if not cands:
                return None
            out[i] = min(cands, key=lambda c: abs(c - q_seed[i]))
        return out

    def ik_all(self, T_target: np.ndarray, q_seed: Any | None = None) -> list[np.ndarray]:
        """Every distinct solution (inside the limits, wrapped near the seed) reaching base_T_tcp = T_target."""
        q_seed = self.home if q_seed is None else np.asarray(q_seed, float)
        T_tool0 = T_target @ np.linalg.inv(self.tool0_T_tcp)
        seeds = [q_seed] + self.analytic_ik_nominal(T_tool0)
        sols: list[np.ndarray] = []
        for s in seeds:
            q = self._refine(T_target, s)
            if q is None:
                continue
            q = self._wrap_to_limits(q, q_seed)
            if q is None:
                continue
            if all(np.max(np.abs(q - o)) > 1e-6 for o in sols):
                sols.append(q)
        return sols

    def ik(self, T_target: np.ndarray, q_seed: Any | None = None) -> np.ndarray | None:
        """Joints reaching base_T_tcp = T_target inside the limits, the solution nearest q_seed; None if unreachable.

        Seeds: q_seed and the 8 closed-form solutions of the nominal arm, each refined by Newton on the calibrated
        FK (converges to ~1e-9 m).
        """
        q_seed = self.home if q_seed is None else np.asarray(q_seed, float)
        # fast path: from the seed itself, accepted if it doesn't flip a branch (every joint within 1 rad)
        q = self._refine(T_target, q_seed)
        if q is not None:
            q = self._wrap_to_limits(q, q_seed)
            if q is not None and np.max(np.abs(q - q_seed)) < 1.0:
                return q
        sols = self.ik_all(T_target, q_seed)
        if not sols:
            return None
        return min(sols, key=lambda s: float(np.sum((s - q_seed) ** 2)))


# ----------------------------------------------------------------------------------------------- URDF

DEFAULT_URDF = SIM_ROOT / "assets" / "ur12e_2f140.urdf"


@dataclass
class Visual:
    """One <visual> of a URDF link: a mesh file, a box (size xyz) or a cylinder (radius, length)."""

    link: str
    origin: np.ndarray  # link_T_visual
    kind: str  # "mesh", "box" or "cylinder"
    mesh: Path | None = None
    size: tuple[float, ...] | None = None
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    rgba: tuple[float, float, float, float] | None = None  # None: the mesh's own colours


def parse_urdf(path: str | Path = DEFAULT_URDF) -> tuple[list[Joint], list[Visual]]:
    """Joints (in file order) and visuals of a URDF; mesh paths resolved against the URDF's folder."""
    import xml.etree.ElementTree as ET

    path = Path(path)
    root = ET.parse(path).getroot()

    def origin(el) -> tuple[tuple[float, ...], tuple[float, ...]]:
        o = el.find("origin") if el is not None else None
        if o is None:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        xyz = tuple(float(v) for v in o.get("xyz", "0 0 0").split())
        rpy = tuple(float(v) for v in o.get("rpy", "0 0 0").split())
        return xyz, rpy

    joints = []
    for j in root.findall("joint"):
        xyz, rpy = origin(j)
        ax = j.find("axis")
        lim = j.find("limit")
        mim = j.find("mimic")
        joints.append(Joint(
            j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"), xyz, rpy,
            tuple(float(v) for v in ax.get("xyz").split()) if ax is not None else (1.0, 0.0, 0.0),
            float(lim.get("lower", "-inf")) if lim is not None else -np.inf,
            float(lim.get("upper", "inf")) if lim is not None else np.inf,
            mimic=(mim.get("joint"), float(mim.get("multiplier", "1")), float(mim.get("offset", "0")))
            if mim is not None else None))
    visuals = []
    for link in root.findall("link"):
        for v in link.findall("visual"):
            xyz, rpy = origin(v)
            g = v.find("geometry")
            col = v.find("material/color")
            rgba = tuple(float(c) for c in col.get("rgba").split()) if col is not None else None
            vis = Visual(link.get("name"), transform(xyz, rpy), "", rgba=rgba)
            if g.find("mesh") is not None:
                m = g.find("mesh")
                vis.kind, vis.mesh = "mesh", (path.parent / m.get("filename")).resolve()
                if m.get("scale"):
                    vis.scale = tuple(float(c) for c in m.get("scale").split())
            elif g.find("box") is not None:
                vis.kind, vis.size = "box", tuple(float(c) for c in g.find("box").get("size").split())
            elif g.find("cylinder") is not None:
                c = g.find("cylinder")
                vis.kind, vis.size = "cylinder", (float(c.get("radius")), float(c.get("length")))
            else:
                continue
            visuals.append(vis)
    return joints, visuals


def urdf_link_poses(joints: list[Joint], values: dict[str, float], root: str = "base_link") -> dict[str, np.ndarray]:
    """root_T_<link> for every link of a parsed URDF; mimic joints follow their leader, missing values are 0."""
    vals = dict(values)
    frames = {root: np.eye(4)}
    pending = list(joints)
    while pending:
        rest = []
        for j in pending:
            if j.parent not in frames or (j.mimic is not None and j.mimic[0] not in vals):
                rest.append(j)
                continue
            v = j.mimic[1] * vals[j.mimic[0]] + j.mimic[2] if j.mimic is not None else vals.get(j.name, 0.0)
            vals[j.name] = v
            frames[j.child] = frames[j.parent] @ j.origin @ j.motion(v)
        if len(rest) == len(pending):
            raise ValueError(f"unreachable joints: {[j.name for j in rest]}")
        pending = rest
    return frames


# ----------------------------------------------------------------------------------------------- camera


class CameraModel:
    """OpenCV fisheye camera (cv2.fisheye: D = k1..k4), in pixels of its own (width, height)."""

    def __init__(self, K: Any, D: Any, size: tuple[int, int], valid_radius_px: float | None = None,
                 name: str = "cam") -> None:
        self.K = np.asarray(K, float)
        self.D = np.asarray(D, float).reshape(4)
        self.width, self.height = int(size[0]), int(size[1])
        self.valid_radius_px = valid_radius_px
        self.name = name

    @classmethod
    def from_json(cls, path: str | Path, name: str = "cam2") -> "CameraModel":
        """From a calibration json (cam2.json): K, D at its image_size; validity ~900 px at 2048x1536."""
        with open(path) as f:
            c = json.load(f)
        if c.get("model", "fisheye") != "fisheye":
            raise ValueError(f"{path}: model {c.get('model')!r}, expected fisheye")
        w, h = c["image_size"]
        return cls(c["K"], c["D"], (w, h), valid_radius_px=900.0 * w / 2048, name=name)

    @classmethod
    def from_config(cls, cfg: dict, cam: str = "cam2", size: tuple[int, int] | None = None) -> "CameraModel":
        """cam2 from its calibration file, or cam1's rough (UNCALIBRATED) intrinsics from cell.yaml; scaled to size."""
        cc = cfg["cameras"][cam]
        if cc.get("calibration"):
            m = cls.from_json(resolve(cfg, cc["calibration"]), name=cam)
        else:
            w, h = cc["image_size"]
            m = cls(cc["K"], cc.get("D", [0, 0, 0, 0]), (w, h), name=cam)
        return m.scaled(*size) if size is not None else m

    def scaled(self, w: int, h: int) -> "CameraModel":
        """The same lens at another image size (binning/resize): fx/s, fy/s, c' = (c + 0.5)/s - 0.5, D unchanged."""
        sx, sy = self.width / w, self.height / h
        if abs(sx - sy) > 1e-6 * sx:
            raise ValueError(f"{self.width}x{self.height} -> {w}x{h} changes the aspect ratio")
        K = self.K.copy()
        K[0, 0] /= sx
        K[1, 1] /= sy
        K[0, 1] /= sx
        K[0, 2] = (K[0, 2] + 0.5) / sx - 0.5
        K[1, 2] = (K[1, 2] + 0.5) / sy - 0.5
        vr = None if self.valid_radius_px is None else self.valid_radius_px / sx
        return CameraModel(K, self.D, (w, h), vr, self.name)

    @property
    def size(self) -> tuple[int, int]:
        """(width, height)."""
        return self.width, self.height

    def _distort_theta(self, th: np.ndarray) -> np.ndarray:
        k1, k2, k3, k4 = self.D
        t2 = th * th
        return th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def max_theta(self) -> float:
        """Largest off-axis angle (rad) where the lens model is still monotonic (projection is one-to-one)."""
        th = np.linspace(0, np.pi, 3601)
        d = np.diff(self._distort_theta(th))
        bad = np.flatnonzero(d <= 0)
        return float(th[bad[0]] if bad.size else np.pi)

    def project(self, points_cam: Any, return_valid: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """(N, 3) points in the optical frame -> (N, 2) pixels (cv2.fisheye.projectPoints's model).

        Works for points off to the side or behind (theta from atan2); ``valid`` marks points in front of the lens
        model's monotonic range and inside the image.
        """
        P = np.atleast_2d(np.asarray(points_cam, float))
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        r = np.hypot(x, y)
        th = np.arctan2(r, z)
        thd = self._distort_theta(th)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(r > 1e-12, thd / r, 1.0 / np.where(np.abs(z) > 1e-12, z, 1.0))
        xd, yd = x * s, y * s
        fx, fy, cx, cy, sk = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2], self.K[0, 1]
        uv = np.stack([fx * xd + sk * yd + cx, fy * yd + cy], axis=1)
        if not return_valid:
            return uv
        valid = (th < self.max_theta()) & (uv[:, 0] >= -0.5) & (uv[:, 0] <= self.width - 0.5) & \
                (uv[:, 1] >= -0.5) & (uv[:, 1] <= self.height - 0.5)
        return uv, valid

    def unproject(self, px: Any) -> np.ndarray:
        """(N, 2) pixels -> (N, 3) unit rays in the optical frame (inverse fisheye by Newton on theta)."""
        uv = np.atleast_2d(np.asarray(px, float))
        fx, fy, cx, cy, sk = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2], self.K[0, 1]
        yd = (uv[:, 1] - cy) / fy
        xd = (uv[:, 0] - cx - sk * yd) / fx
        thd = np.hypot(xd, yd)
        th = thd.copy()
        k1, k2, k3, k4 = self.D
        for _ in range(20):
            t2 = th * th
            f = th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - thd
            df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            th = th - f / df
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(thd > 1e-12, np.sin(th) / thd, 1.0)
        rays = np.stack([xd * s, yd * s, np.cos(th)], axis=1)
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)

    def rays(self) -> np.ndarray:
        """(height, width, 3) unit ray per pixel centre."""
        u, v = np.meshgrid(np.arange(self.width, dtype=float), np.arange(self.height, dtype=float))
        return self.unproject(np.stack([u.ravel(), v.ravel()], 1)).reshape(self.height, self.width, 3)

    def project_world(self, base_T_cam: np.ndarray, points_base: Any,
                      return_valid: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Base-frame points to pixels through a camera at base_T_cam."""
        P = np.atleast_2d(np.asarray(points_base, float))
        cam_T_base = np.linalg.inv(base_T_cam)
        Pc = P @ cam_T_base[:3, :3].T + cam_T_base[:3, 3]
        return self.project(Pc, return_valid)

    def ray_plane(self, base_T_cam: np.ndarray, px: Any, z: float) -> np.ndarray:
        """(N, 3) base-frame points where the pixels' rays meet the horizontal plane at height z (NaN if never)."""
        d = self.unproject(px) @ base_T_cam[:3, :3].T
        o = base_T_cam[:3, 3]
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (z - o[2]) / d[:, 2]
        t = np.where(t > 0, t, np.nan)
        return o + t[:, None] * d
