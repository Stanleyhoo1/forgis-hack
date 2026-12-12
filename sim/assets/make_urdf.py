"""Write sim/assets/ur12e_2f140.urdf: the UR12e_2 arm (its factory calibration), the 2F-140 with our pink fingers and
cam2, for rendering and Isaac Sim. Joint frames come from sim.twin.model (the same numbers as its FK), meshes from
third_party/; the pink fingers' mesh (sim/assets/pink_finger.stl, a tapered block) is written here too, from cell.yaml
gripper.pink_fingers. The stock pads are not drawn (their link frames stay); the 2F-140's own links keep Robotiq's
collision meshes.

    cd /home/yubow/forgis-hack && sim/.venv/bin/python sim/assets/make_urdf.py [--config sim/cell.yaml] [--out PATH]

Root link: base_link (ur_description's, REP-103); the controller's base frame is the link "base" (= base_link_inertia).
Mesh paths are relative to the URDF's folder. Mimic joints drive the gripper from finger_joint (0 open .. 0.7 closed;
model.Ur12e.finger_angle maps the 0..1 gripper value to it).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from sim.twin import model as M  # noqa: E402

UR_MESH = "third_party/ur_description/meshes/ur10e"
RQ_MESH = "third_party/robotiq_2f_140/meshes"

# ur_description config/ur12e/visual_parameters.yaml (it uses the UR10e's meshes): link -> (mesh, xyz, rpy)
UR_VISUALS = {
    "base_link_inertia": ("base", (0, 0, 0), (0, 0, np.pi)),
    "shoulder_link": ("shoulder", (0, 0, 0), (0, 0, np.pi)),
    "upper_arm_link": ("upperarm", (0, 0, 0.1762), (np.pi / 2, 0, -np.pi / 2)),
    "forearm_link": ("forearm", (0, 0, 0.0393), (np.pi / 2, 0, -np.pi / 2)),
    "wrist_1_link": ("wrist1", (0, 0, -0.135), (np.pi / 2, 0, 0)),
    "wrist_2_link": ("wrist2", (0, 0, -0.12), (0, 0, 0)),
    "wrist_3_link": ("wrist3", (0, -0.0005, -0.1168), (np.pi / 2, 0, 0)),
}
# ur_description config/ur12e/physical_parameters.yaml: mass (kg), centre of mass in the link frame
UR_INERTIA = {
    "base_link_inertia": (4.0, (0, 0, 0)),
    "shoulder_link": (7.369, (0.021, -0.027, 0.0)),
    "upper_arm_link": (13.051, (-0.2327, 0.0, 0.158)),
    "forearm_link": (3.989, (-0.33155, 0.0, 0.068)),
    "wrist_1_link": (2.1, (0.0, -0.018, 0.007)),
    "wrist_2_link": (1.98, (0.0, 0.018, -0.007)),
    "wrist_3_link": (0.615, (0.0, 0.0, -0.026)),
}
# Robotiq links: mesh, colour (robotiq_arg2f_140_model_macro.xacro), mass
RQ_LINKS = {
    "robotiq_arg2f_base_link": ("robotiq_arg2f_base_link", (0.1, 0.1, 0.1, 1), 0.22652),
    "left_outer_knuckle": ("robotiq_arg2f_140_outer_knuckle", (0.792, 0.820, 0.933, 1), 0.00853),
    "right_outer_knuckle": ("robotiq_arg2f_140_outer_knuckle", (0.792, 0.820, 0.933, 1), 0.00853),
    "left_outer_finger": ("robotiq_arg2f_140_outer_finger", (0.1, 0.1, 0.1, 1), 0.0226),
    "right_outer_finger": ("robotiq_arg2f_140_outer_finger", (0.1, 0.1, 0.1, 1), 0.0226),
    "left_inner_knuckle": ("robotiq_arg2f_140_inner_knuckle", (0.1, 0.1, 0.1, 1), 0.0271),
    "right_inner_knuckle": ("robotiq_arg2f_140_inner_knuckle", (0.1, 0.1, 0.1, 1), 0.0271),
    "left_inner_finger": ("robotiq_arg2f_140_inner_finger", (0.1, 0.1, 0.1, 1), 0.0104),
    "right_inner_finger": ("robotiq_arg2f_140_inner_finger", (0.1, 0.1, 0.1, 1), 0.0104),
}


def _f(v: float) -> str:
    return f"{float(v):.17g}"


def _vec(v) -> str:
    return " ".join(_f(x) for x in v)


def _origin(xyz=(0, 0, 0), rpy=(0, 0, 0)) -> str:
    return f'<origin xyz="{_vec(xyz)}" rpy="{_vec(rpy)}"/>'


def _rpy_from_matrix(R: np.ndarray) -> tuple[float, float, float]:
    """URDF rpy (Rz(yaw) Ry(pitch) Rx(roll)) of a rotation matrix."""
    pitch = float(np.arcsin(-np.clip(R[2, 0], -1, 1)))
    if abs(np.cos(pitch)) > 1e-9:
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    else:  # gimbal lock
        roll = float(np.arctan2(-R[1, 2], R[1, 1]))
        yaw = 0.0
    return roll, pitch, yaw


def _material(rgba) -> str:
    return f'<material name=""><color rgba="{_vec(rgba)}"/></material>'


def _inertial(mass: float, com=(0, 0, 0), r: float = 0.05) -> str:
    i = 0.4 * mass * r * r  # a solid sphere of radius r: enough for kinematic use
    return (f'<inertial>{_origin(com)}<mass value="{_f(mass)}"/>'
            f'<inertia ixx="{_f(i)}" ixy="0" ixz="0" iyy="{_f(i)}" iyz="0" izz="{_f(i)}"/></inertial>')


def _link(name: str, body: str = "") -> str:
    return f'  <link name="{name}">{body}</link>\n' if body else f'  <link name="{name}"/>\n'


def _joint(j: M.Joint) -> str:
    s = f'  <joint name="{j.name}" type="{j.type}">\n'
    s += f'    <parent link="{j.parent}"/>\n    <child link="{j.child}"/>\n'
    s += f'    {_origin(j.xyz, j.rpy)}\n'
    if j.type != "fixed":
        s += f'    <axis xyz="{_vec(j.axis)}"/>\n'
        if j.type == "revolute":
            s += (f'    <limit lower="{_f(j.lower)}" upper="{_f(j.upper)}" velocity="{_f(j.velocity)}" '
                  f'effort="{_f(j.effort)}"/>\n')
        else:
            s += f'    <limit velocity="{_f(j.velocity)}" effort="{_f(j.effort)}"/>\n'
        if j.mimic is not None:
            s += f'    <mimic joint="{j.mimic[0]}" multiplier="{_f(j.mimic[1])}" offset="{_f(j.mimic[2])}"/>\n'
    return s + "  </joint>\n"


def fixed(name: str, parent: str, child: str, T: np.ndarray) -> M.Joint:
    """A fixed joint from a 4x4 parent_T_child."""
    return M.Joint(name, "fixed", parent, child, tuple(T[:3, 3]), _rpy_from_matrix(T[:3, :3]))


def build_joints(robot: M.Ur12e) -> list[M.Joint]:
    """Every joint of the URDF, in tree order (the same transforms model.Ur12e.link_poses uses)."""
    js = [M.Joint("base_link-base_link_inertia", "fixed", "base_link", "base_link_inertia", rpy=(0, 0, np.pi)),
          M.Joint("base_link-base_fixed_joint", "fixed", "base_link", "base", rpy=(0, 0, np.pi))]
    js += robot.arm_joints
    js.append(fixed("wrist_3-flange", "wrist_3_link", "flange", robot.wrist3_T_flange))
    js.append(fixed("flange-tool0", "flange", "tool0", robot.flange_T_tool0))
    js.append(fixed("tool0-tcp", "tool0", "tcp", robot.tool0_T_tcp))
    js.append(fixed("tool0-fingertips", "tool0", "fingertips", robot.tool0_T_fingertips))   # the pink tips' ends
    js.append(fixed("tool0-gripper", "tool0", "gripper", robot.tool0_T_gripper))
    js.append(fixed("gripper-robotiq", "gripper", "robotiq_arg2f_base_link", robot.gripper_T_robotiq))
    js += robot.gripper_joints
    for cam, T in robot.tool0_T_camera.items():
        js.append(fixed(f"tool0-{cam}_optical", "tool0", f"{cam}_optical", T))
    return js


PINK_MESH = "pink_finger.stl"


def pink_finger_stl(vertices: np.ndarray) -> str:
    """ASCII STL of the pink finger's 8 corners (model.Ur12e._pink_geometry order: z top/tip, x inner/outer, y -/+):
    6 quads, 12 triangles, outward normals. Deterministic, so the file only changes with cell.yaml."""
    v = np.asarray(vertices, float)
    quads = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
    c = v.mean(axis=0)
    out = ["solid pink_finger\n"]
    for q in quads:
        for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
            a, b, d = (v[i] for i in tri)
            n = np.cross(b - a, d - a)
            if n @ (a - c) < 0:
                b, d, n = d, b, -n
            n = n / (np.linalg.norm(n) or 1.0)
            out.append(f"  facet normal {_vec(np.round(n, 12) + 0.0)}\n    outer loop\n")
            out += [f"      vertex {_vec(np.round(p, 12) + 0.0)}\n" for p in (a, b, d)]
            out.append("    endloop\n  endfacet\n")
    out.append("endsolid pink_finger\n")
    return "".join(out)


def build_urdf(cfg: dict) -> str:
    """The URDF text for a cell config."""
    robot = M.Ur12e(cfg)
    joints = build_joints(robot)
    g = cfg["gripper"]
    links: dict[str, str] = {}
    for link, (mesh, xyz, rpy) in UR_VISUALS.items():
        mass, com = UR_INERTIA[link]
        links[link] = (f'<visual>{_origin(xyz, rpy)}<geometry><mesh filename="{UR_MESH}/visual/{mesh}.dae"/>'
                       f'</geometry></visual><collision>{_origin(xyz, rpy)}<geometry>'
                       f'<mesh filename="{UR_MESH}/collision/{mesh}.stl"/></geometry></collision>'
                       + _inertial(mass, com, 0.08))
    c = g["coupling_m"]
    links["gripper"] = (f'<visual>{_origin((0, 0, -c / 2))}<geometry><cylinder radius="0.0375" length="{_f(c)}"/>'
                        f'</geometry>{_material((0.12, 0.12, 0.12, 1))}</visual>' + _inertial(0.1, (0, 0, -c / 2), 0.03))
    for link, (mesh, rgba, mass) in RQ_LINKS.items():
        links[link] = (f'<visual>{_origin()}<geometry><mesh filename="{RQ_MESH}/visual/{mesh}.stl"/></geometry>'
                       f'{_material(rgba)}</visual><collision>{_origin()}<geometry>'
                       f'<mesh filename="{RQ_MESH}/collision/{mesh}.stl"/></geometry></collision>'
                       + _inertial(mass, (0, 0, 0), 0.03))
    pad = _vec(M.PAD_SIZE)
    for side in ("left", "right"):
        if robot.pink is None:  # the stock pads
            links[f"{side}_inner_finger_pad"] = (
                f'<visual>{_origin()}<geometry><box size="{pad}"/></geometry>{_material((0.9, 0.9, 0.9, 1))}'
                f'</visual><collision>{_origin()}<geometry><box size="{pad}"/></geometry></collision>'
                + _inertial(0.005, r=0.02))
            continue
        pk = robot.pink
        box = _vec(pk["block_size"])
        links[f"{side}_finger_block"] = (
            f'<visual>{_origin()}<geometry><box size="{box}"/></geometry>{_material((*pk["block_rgb"], 1))}'
            f'</visual><collision>{_origin()}<geometry><box size="{box}"/></geometry></collision>'
            + _inertial(0.01, r=0.02))
        links[f"{side}_pink_finger"] = (
            f'<visual>{_origin()}<geometry><mesh filename="{PINK_MESH}"/></geometry>{_material((*pk["pink_rgb"], 1))}'
            f'</visual><collision>{_origin()}<geometry><mesh filename="{PINK_MESH}"/></geometry></collision>'
            + _inertial(0.01, tuple(pk["pink_vertices"].mean(axis=0)), 0.02))
    for cam in robot.tool0_T_camera:
        # the camera body (a Lucid PHX032S-C is ~29 mm square) and lens, behind the optical centre
        links[f"{cam}_optical"] = (
            f'<visual>{_origin((0, 0, -0.035))}<geometry><box size="0.029 0.029 0.045"/></geometry>'
            f'{_material((0.15, 0.15, 0.17, 1))}</visual>'
            f'<visual>{_origin((0, 0, -0.007))}<geometry><cylinder radius="0.013" length="0.014"/></geometry>'
            f'{_material((0.05, 0.05, 0.05, 1))}</visual>' + _inertial(0.09, (0, 0, -0.03), 0.02))

    names = ["base_link"] + [j.child for j in joints]
    out = ['<?xml version="1.0"?>\n',
           '<!-- GENERATED by sim/assets/make_urdf.py from sim/cell.yaml and sim/assets/ur_calibration.yaml '
           '(UR12e_2 factory calibration). Do not edit: rerun the script. -->\n',
           f'<robot name={quoteattr("ur12e_2f140")}>\n']
    for n in names:
        out.append(_link(n, links.get(n, "")))
    for j in joints:
        out.append(_joint(j))
    out.append("</robot>\n")
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="cell yaml (default sim/cell.yaml)")
    ap.add_argument("--out", default=str(HERE / "ur12e_2f140.urdf"))
    a = ap.parse_args()
    cfg = M.load_config(a.config)
    Path(a.out).write_text(build_urdf(cfg))
    robot = M.Ur12e(cfg)
    print(f"wrote {a.out}")
    if robot.pink is not None:
        stl = Path(a.out).parent / PINK_MESH
        stl.write_text(pink_finger_stl(robot.pink["pink_vertices"]))
        print(f"wrote {stl}")
    pad = robot.pad_reach(1.0)
    print(f"closed stock pad ends at {pad * 1000:.1f} mm from the flange; TCP {robot.tcp_offset[2] * 1000:.1f} mm "
          f"({'OK' if abs(pad - robot.tcp_offset[2]) < 0.001 else 'MISMATCH: adjust gripper.coupling_m'})")
    reach = robot.fingertip_reach(1.0)
    print(f"closed pink fingertips at {reach * 1000:.1f} mm from the flange "
          f"({'OK' if abs(reach - robot.fingertip_offset) < 0.001 else 'MISMATCH'})")


if __name__ == "__main__":
    main()
