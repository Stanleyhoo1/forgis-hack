"""Isaac Sim 6.2 runtime pieces shared by build_scene.py, gen_episodes.py and smoke_test.py (GPU box only).

Everything Isaac-specific lives here and stays thin; geometry, scenes, trajectories and the dataset format come from
sim/twin, stage authoring from sim/isaac/stage.py (plain pxr). API names are those of Isaac Sim 6.2.0 (NOTES.md 2),
checked against the v6.2.0 source: SimulationApp, isaacsim.core.experimental.utils.{stage,app},
isaacsim.core.simulation_manager.SimulationManager, isaacsim.core.experimental.prims.{RigidPrim,Articulation},
isaacsim.asset.importer.urdf(.impl).{URDFImporter,URDFImporterConfig}, omni.replicator.core (render_product,
AnnotatorRegistry, orchestrator.step). Nothing here has run yet: smoke_test.py is the first run.

Call start_app() before importing anything else from Isaac Sim, omni, pxr or sim.isaac.stage.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from sim.twin import model as M
from sim.twin import scene as S

RENDERERS = ("RaytracedLighting", "RealTimePathTracing", "PathTracing")


def start_app(renderer: str = "RaytracedLighting", headless: bool = True, gpu: int = 0) -> Any:
    """Start Isaac Sim (Kit) headless on one GPU; returns the SimulationApp. Accepts the EULA via the environment."""
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp

    return SimulationApp({"headless": headless, "renderer": renderer, "multi_gpu": False, "active_gpu": gpu,
                          "create_new_stage": True})


def close_app(app: Any, code: int = 0) -> None:
    """Shut Kit down with an exit code (6.2's fast shutdown ends the process here)."""
    try:
        app.close(exit_code=code)
    except TypeError:  # older signature
        app.close()
    raise SystemExit(code)


def new_stage() -> Any:
    """A fresh stage in the USD context (metres, z up, /World), template lights switched off."""
    import isaacsim.core.experimental.utils.stage as stage_utils

    from sim.isaac import stage as st

    stage_utils.create_new_stage()
    stage = stage_utils.get_current_stage(backend="usd")
    st.init_stage(stage)
    st.deactivate_foreign_lights(stage)
    return stage


def update(steps: int = 1) -> None:
    """Run the Kit app loop (USD -> renderer sync, extension updates)."""
    import isaacsim.core.experimental.utils.app as app_utils

    app_utils.update_app(steps=steps)


def save_stage(stage: Any, path: str | Path) -> Path:
    """Export the stage (root layer, flattened sublayers kept as is) to a .usd/.usda file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage.Export(str(path))
    return path


# ----------------------------------------------------------------------------------------------- rendering


class Renderer:
    """One Replicator render product + rgb annotator per camera, stepped explicitly (deterministic SDG pattern of
    the 6.2 example simulation_get_data.py): rep.orchestrator.step(rt_subframes, delta_time=0)."""

    def __init__(self, cameras: dict[str, str], setups: dict[str, Any], rt_subframes: int = 4,
                 first_rt_subframes: int = 16, dlss_mode: int = 2) -> None:
        import carb.settings
        import omni.replicator.core as rep

        self.rep = rep
        self.settings = carb.settings.get_settings()
        rep.orchestrator.set_capture_on_play(False)
        self.settings.set("rtx/post/dlss/execMode", dlss_mode)  # 2 = Quality (NOTES.md 2.7)
        self.setups = setups
        self.rt_subframes, self.first_rt_subframes = int(rt_subframes), int(first_rt_subframes)
        self.products, self.annotators = {}, {}
        for name, path in cameras.items():
            rp = rep.create.render_product(path, setups[name].render_size, name=f"rp_{name}")  # (width, height)
            annot = rep.AnnotatorRegistry.get_annotator("rgb")
            annot.attach(rp)
            self.products[name], self.annotators[name] = rp, annot
        self._fresh = True

    def reset_history(self) -> None:
        """Drop the renderer's temporal history (new episode: the scene jumped)."""
        self.settings.set("/rtx-transient/post/dlss/forceParamReset", True)
        self._fresh = True

    def render(self) -> dict[str, np.ndarray]:
        """Render all cameras once; RGB uint8 frames at each camera's output size (pad cropped)."""
        n = self.first_rt_subframes if self._fresh else self.rt_subframes
        self.rep.orchestrator.step(rt_subframes=n, delta_time=0.0, pause_timeline=False)
        self._fresh = False
        out = {}
        for name, annot in self.annotators.items():
            data = annot.get_data()
            if isinstance(data, dict):
                data = data.get("data")
            if hasattr(data, "numpy"):  # a warp array (device data) rather than numpy
                data = data.numpy()
            arr = np.asarray(data)
            w, h = self.setups[name].render_size
            if arr.ndim != 3 or arr.shape[0] != h or arr.shape[1] != w:
                raise RuntimeError(f"{name}: rgb annotator gave {arr.shape}, expected ({h}, {w}, 4)")
            out[name] = np.ascontiguousarray(self.setups[name].crop(arr[..., :3])).astype(np.uint8)
        return out

    def warm_up(self, tries: int = 30) -> None:
        """Render until frames come back (the first ones are empty while shaders compile)."""
        last = "no frame"
        for i in range(tries):
            try:
                frames = self.render()
                if all(f.size and f.max() > 0 for f in frames.values()):
                    return
                last = "black: " + ", ".join(f"{k} {f.shape} max {f.max() if f.size else '-'}" for k, f in frames.items())
            except RuntimeError as e:   # e.g. the annotator has no data yet: keep it for the message
                last = f"{type(e).__name__}: {e}"
            if i in (0, tries // 2):
                print(f"warm_up try {i}: {last}", flush=True)
            update(5)
        raise RuntimeError(f"no non-black frame after warm-up ({last}): check the lights and nvidia_icd.json "
                           "(NOTES.md 1.1)")

    def close(self) -> None:
        for name, annot in self.annotators.items():
            try:
                annot.detach()
                self.products[name].destroy()
            except Exception:
                pass
        try:
            self.rep.orchestrator.wait_until_complete()
        except Exception:
            pass


class IsaacBackend:
    """gen_episodes.py's simulator: kinematic robot (route A), per-episode cell and lights, RTX fisheye cameras."""

    name = "isaac"

    def __init__(self, cfg: dict, robot: M.Ur12e, sizes: dict[str, tuple[int, int]], light_scale: float = 1.0,
                 rt_subframes: int = 4, first_rt_subframes: int = 16, pad: int | None = None) -> None:
        from sim.isaac import stage as st

        self.st, self.cfg, self.robot, self.light_scale = st, cfg, robot, light_scale
        self.stage = new_stage()
        setups = {cam: st.fisheye_setup(cfg, cam, size, pad) for cam, size in sizes.items()}
        self.handles = st.build_stage(self.stage, cfg, robot, None, setups)
        self.cams = list(setups)
        update(2)
        self.renderer = Renderer(self.handles.cameras, setups, rt_subframes, first_rt_subframes)
        self._warm = False

    def set_scene(self, scene: S.SceneSpec) -> None:
        self.st.set_scene(self.stage, self.handles, self.cfg, scene, self.light_scale)
        self.st.deactivate_foreign_lights(self.stage)
        update(1)
        if not self._warm:
            self.renderer.warm_up()
            self._warm = True
        self.renderer.reset_history()

    def settle(self, scene: S.SceneSpec) -> S.SceneSpec:
        if self.handles.cell is None:
            self.set_scene(scene)
        settled = settle_with_physics(self.stage, self.handles.cell, self.cfg, scene)
        return settled if settled is not None else scene

    def render(self, q: Any, gripper: float = 0.0) -> dict[str, np.ndarray]:
        self.st.set_robot_pose(self.handles.robot, self.robot, q, gripper)
        return self.renderer.render()

    def close(self) -> None:
        self.renderer.close()


# ----------------------------------------------------------------------------------------------- physics settle


def settle_with_physics(stage: Any, cell: Any, cfg: dict, scene: S.SceneSpec, steps: int = 480,
                        dt: float = 1.0 / 240.0, max_move_m: float = 0.05) -> S.SceneSpec | None:
    """Drop the scene's blocks with PhysX (convex-hull parts, static triangle-mesh bin and table), read the poses
    and return the scene with them (centre / top_z / covered recomputed); None if a block left the bin or jumped
    more than max_move_m (then keep the CPU settle). The physics prims are removed by the next set_scene()."""
    from pxr import PhysxSchema, UsdPhysics

    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager

    from sim.isaac import episode_io

    phys = UsdPhysics.Scene.Define(stage, "/PhysicsScene")
    phys.CreateGravityDirectionAttr().Set((0.0, 0.0, -1.0))
    phys.CreateGravityMagnitudeAttr().Set(9.81)
    # dt on the prim itself: SimulationManager.setup_simulation(dt) only reaches scenes it already tracks
    PhysxSchema.PhysxSceneAPI.Apply(phys.GetPrim()).CreateTimeStepsPerSecondAttr().Set(round(1.0 / dt))
    for path in [cell.table, *cell.bins.values()]:
        prim = stage.GetPrimAtPath(path)
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")  # static triangle mesh
    ids = sorted(cell.blocks)
    for bid in ids:
        prim = stage.GetPrimAtPath(cell.blocks[bid])
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.012)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateMaxDepenetrationVelocityAttr(0.5)
        for part in cell.block_parts[bid]:
            pp = stage.GetPrimAtPath(part)
            UsdPhysics.CollisionAPI.Apply(pp)
            UsdPhysics.MeshCollisionAPI.Apply(pp).CreateApproximationAttr("convexHull")
            pc = PhysxSchema.PhysxCollisionAPI.Apply(pp)
            pc.CreateContactOffsetAttr(0.001)
            pc.CreateRestOffsetAttr(0.0)
    SimulationManager.setup_simulation(dt=dt)
    # 6.2's initialize_physics() returns at once unless _warmup_needed: invalidate first so every settle reloads
    # the (re-authored) cell from USD and gets fresh tensor views, and again after (the next set_scene deletes these
    # bodies under the views)
    SimulationManager.invalidate_physics()
    SimulationManager.initialize_physics()
    try:
        bodies = RigidPrim([cell.blocks[b] for b in ids])
        if not bodies.is_physics_tensor_entity_valid():  # else get_world_poses quietly reads the unsettled USD poses
            print("physics settle: no valid PhysX rigid-body view, keeping the CPU settle", flush=True)
            return None
        SimulationManager.step(steps=steps)
        pos, quat = (np.asarray(a.numpy() if hasattr(a, "numpy") else a, float) for a in bodies.get_world_poses())
    finally:
        SimulationManager.invalidate_physics()
    out = S.SceneSpec.from_json(scene.to_json())
    src = out.bin("source")
    for k, bid in enumerate(ids):
        blk = out.block(bid)
        w, x, y, z = quat[k]
        T = np.eye(4)
        T[:3, :3] = M.pose_to_matrix([0, 0, 0, x, y, z, w])[:3, :3]
        T[:3, 3] = pos[k]
        if np.linalg.norm(T[:3, 3] - blk.matrix()[:3, 3]) > max_move_m:
            return None
        blk.pose = M.matrix_to_pose(T).round(7).tolist()
    episode_io.recompute_blocks(cfg, out)
    for blk in out.blocks:
        local = np.linalg.inv(S.bin_frame(src, out.table["top_z"])) @ np.r_[blk.centre, 1.0]
        if abs(local[0]) > src["size_m"][0] / 2 or abs(local[1]) > src["size_m"][1] / 2 or local[2] < -0.005:
            return None
    return out


# ----------------------------------------------------------------------------------------------- URDF import


def import_urdf(urdf: str | Path, out_dir: str | Path) -> str:
    """Isaac Sim 6.2's URDF importer (fixed base, fixed joints kept, meshes not merged); returns the USD path."""
    import isaacsim.core.experimental.utils.app as app_utils

    for ext in ("isaacsim.asset.importer.urdf", "omni.scene.optimizer.core", "isaacsim.robot.schema"):
        app_utils.enable_extension(ext)
    try:
        from isaacsim.asset.importer.urdf.impl import URDFImporter, URDFImporterConfig
    except ImportError:
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = URDFImporterConfig(urdf_path=str(urdf), usd_path=str(out_dir), fix_base=True, merge_fixed_joints=False,
                             merge_mesh=False, collision_from_visuals=False)
    usd = URDFImporter(cfg).import_urdf()
    if not usd:
        raise RuntimeError(f"URDF import of {urdf} returned nothing")
    return str(usd)


def physics_link_poses(usd_path: str, values: dict[str, float], link_names: set[str]) -> dict[str, np.ndarray]:
    """Open an imported articulation, teleport every DOF to values (gravity off), step once and read the link
    poses from PhysX (tensor API); returns link name -> 4x4 world pose."""
    from pxr import UsdPhysics

    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager

    from sim.isaac import stage as st

    ok, stage = stage_utils.open_stage(usd_path)
    if not ok:
        raise RuntimeError(f"can't open {usd_path}")
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            UsdPhysics.Scene(prim).CreateGravityMagnitudeAttr().Set(0.0)
    if not any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):
        UsdPhysics.Scene.Define(stage, "/PhysicsScene").CreateGravityMagnitudeAttr().Set(0.0)
    root = str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else "/"
    SimulationManager.invalidate_physics()  # initialize_physics() is a no-op unless _warmup_needed (6.2)
    SimulationManager.initialize_physics()
    robot = Articulation(root)
    names = list(robot.dof_names)
    robot.set_dof_positions(np.array([[values.get(n, 0.0) for n in names]], np.float32))
    SimulationManager.step(steps=1)
    found = st.find_prims_by_name(stage, root, link_names)
    bodies = {n: p for n, p in found.items() if stage.GetPrimAtPath(p).HasAPI(UsdPhysics.RigidBodyAPI)}
    if not bodies:
        raise RuntimeError("no rigid-body links found by name in the imported articulation")
    view = RigidPrim(list(bodies.values()))
    pos, quat = (np.asarray(a.numpy() if hasattr(a, "numpy") else a, float) for a in view.get_world_poses())
    out = {}
    for k, name in enumerate(bodies):
        w, x, y, z = quat[k]
        T = M.pose_to_matrix([*pos[k], x, y, z, w])
        out[name] = T
    return out


# ----------------------------------------------------------------------------------------------- box info


def gpu_info() -> dict[str, Any]:
    """nvidia-smi's GPU name, driver and memory use (MiB), if available."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {}
    try:
        line = subprocess.run([exe, "--query-gpu=name,driver_version,memory.used,memory.total",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20,
                              check=True).stdout.splitlines()[0]
        name, driver, used, total = (s.strip() for s in line.split(","))
        return {"gpu": name, "driver": driver, "mem_used_mib": int(used), "mem_total_mib": int(total)}
    except Exception:
        return {}


class Timer:
    """Wall-clock seconds since creation (or the last reset)."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def __call__(self) -> float:
        return time.perf_counter() - self.t0

    def reset(self) -> None:
        self.t0 = time.perf_counter()
