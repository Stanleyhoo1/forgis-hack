# Third-party assets (data only: meshes; no code from these repos is used or run)

| Folder | Source | Commit | Licence | What |
|---|---|---|---|---|
| `ur_description/` | https://github.com/UniversalRobots/Universal_Robots_ROS2_Description | `d2d53bb3dd80ff343852c01464474fd2aee18453` (2026-12-08) | BSD-3-Clause (`ur_description/LICENSE`; the package's mesh-specific UR terms cover only ur8long/ur15/ur18/ur20/ur30/ur*g meshes, not these) | `meshes/ur10e/visual/*.dae`, `meshes/ur10e/collision/*.stl` |
| `robotiq_2f_140/` | https://github.com/ros-industrial-attic/robotiq, package `robotiq_2f_140_gripper_visualization` | `45196f6558fe8ba9d89bc8a105396c68c3e7e892` (2021-05-28) | BSD-2-Clause (`robotiq_2f_140/LICENSE`, ROS-Industrial 2013) | `meshes/visual/*.stl`, `meshes/collision/*.stl` |

Notes:
- The UR12e has no meshes of its own in ur_description: its `config/ur12e/visual_parameters.yaml` uses the UR10e's
  (same geometry), with the mesh offsets copied into `sim/assets/make_urdf.py`.
- The 2F-140's linkage (joint origins, mimic multipliers, the "big pad" box) is transcribed from
  `urdf/robotiq_arg2f_140_model_macro.xacro` into `sim/twin/model.py` (`robotiq_2f140_joints`).
- `robotiq_arg2f_coupling.stl` is in mm and is not used: the real coupling is drawn as a cylinder
  (`gripper.coupling_m` in `sim/cell.yaml`).
