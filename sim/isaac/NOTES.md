# Isaac Sim notes for the stage-1 twin (GPU box only)

Research done 2026-12-12 against the official docs, PyPI/NGC and the `v6.2.0` tag of github.com/isaac-sim/IsaacSim.
Everything here is verified (read in the docs or source, or checked over HTTP) unless it is marked **estimate**
or **unverified**.
None of this has been run yet: there's no GPU on the WSL laptop. `smoke_test.py` on GPU F is the first real run.

## 0. TL;DR

- **Version:** Isaac Sim **6.2.0** (GA 13-14 Oct 2026, Kit 110.4.0, Replicator 1.13.38). The pip wheel is
  `6.2.0.0` and the container `6.2.0.1`. 6.3 has a public `release/6.3` branch but is not GA (as of 9 Dec it wasn't
  synced). 7.0.0a1 is an alpha. **Pin 6.2.0.0.**
- **Install (pip, recommended):** Python **3.12** only, glibc ≥ 2.35.
  `pip install isaacsim[all,extscache]==6.2.0.0 --extra-index-url https://pypi.nvidia.com` after torch 2.11.0 cu128.
  Set `OMNI_KIT_ACCEPT_EULA=YES`.
- **6.x API changes vs. 4.x/5.x tutorials (most online examples are stale):**
  - `World`, `SingleArticulation` and `isaacsim.sensors.camera.Camera(...).set_opencv_fisheye_properties` are
    deprecated or stubbed.
  - Use `isaacsim.core.experimental.*`, `SimulationManager` and `RenderingManager`.
  - Cameras: `isaacsim.sensors.experimental.rtx.RtxCamera` + `CameraSensor`, with the
    `OmniLensDistortionOpenCvFisheyeAPI` schema.
  - URDF: `URDFImporter(URDFImporterConfig(...)).import_urdf()`.
- **Known bug that affects cam2:** the OpenCV-fisheye output is clipped to a disc of radius `imageSize.width/2`, so
  the image corners come out flat ([issue #838](https://github.com/isaac-sim/IsaacSim/issues/838), open, fix
  promised for 6.3). **Workaround:** render wider and crop (§2.5).
- **No UR12e in the asset library.** `ur10e.usd` and the Robotiq 2F-140 USDs exist (§3). Drive the robot from our
  calibrated FK, not from the asset's nominal kinematics.
- **The WSL laptop can't run it.** WSL2 isn't supported. Windows 11 native with the RTX 5050 Laptop (8 GB) is below
  the minimum spec: a last-resort fallback (§4).

## 1. Install on the Brev GPU box (Ubuntu, RTX PRO 6000 Blackwell 96 GB)

### 1.1 Pre-checks (verified requirements)

```bash
nvidia-smi                    # driver: Isaac Sim 6.2 tested on 595.58.03 (Linux); Omniverse validates R580 580.95.05,
                              # R595 595.58.03, R620 620.70.06. Older than 580.95: upgrade (cloud: provider's driver)
ldd --version | head -1       # glibc >= 2.35 (Ubuntu 22.04 = 2.35 OK but deprecated by Isaac; 24.04 = 2.39 preferred)
df -h ~                       # docs: 50 GB minimum, 500 GB "good"
sudo apt-get install -y vulkan-tools ffmpeg && vulkaninfo --summary | grep -i nvidia   # RTX needs the Vulkan ICD:
ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json 2>/dev/null # compute-only drivers lack it
```

- RTX cores are required; A100/H100 are not supported.
- The RTX PRO 6000 Blackwell is NVIDIA's "ideal" tier. Minimum is 16 GB VRAM, 32 GB RAM (64 GB "good").
- The default online asset root needs outbound HTTPS to `omniverse-content-production.s3-us-west-2.amazonaws.com`.
  A scene built only from our own files doesn't need it.

### 1.2 pip route (recommended: same venv runs our `sim/` code)

```bash
cd ~/forgis-hack
uv venv ~/isaac-venv --python 3.12        # uv downloads a 3.12 if the OS has none (22.04 ships 3.10)
source ~/isaac-venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES            # also put it in ~/.bashrc; without it the first import prompts
uv pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r sim/isaac/requirements-isaac.txt --index-strategy unsafe-best-match
# (plain pip works too: pip install 'isaacsim[all,extscache]==6.2.0.0' --extra-index-url https://pypi.nvidia.com)
python -c "from isaacsim import SimulationApp; a = SimulationApp({'headless': True}); a.close()"   # first launch
```

**Verified details:**
- Every `isaacsim*` wheel is `cp312`, `manylinux_2_35_x86_64` (also `aarch64`, `win_amd64`), `Requires-Python ==3.12.*`.
- Extras: `all`, `extscache`, `compatibility-check`, `rl`, `ros`, `ros2`.
- `isaacsim[all,extscache]` pins its own exact versions of these third-party packages:
  - `numpy==2.3.1`
  - `opencv-python-headless-noffmpeg==4.14.0.94rc3` (no ffmpeg inside OpenCV)
  - `trimesh==4.11.1`
  - `scipy==1.17.0`
  - `pyyaml==6.0.3`
  - `Pillow` 12, `matplotlib`, `newton[sim]==1.6.1`, `mujoco==3.12.0`
- Don't install anything that re-pins these into this venv.
- **Torch is a hard pin:** `isaacsim-core` requires `torch==2.11.0`, `torchvision==0.26.0`, `torchaudio==2.11.0`.
  - PyPI's torch 2.11.0 is the CUDA 13 build (`nvidia-*-cu13`), which needs an R580+ driver. So install all three
    from the cu128 index first, as above. A local version like `2.11.0+cu128` satisfies `==2.11.0`.
  - The docs also give cu130. Both support Blackwell.
- **Resolver check on 2026-12-12** (uv 0.11.7, metadata only, linux x86_64 / py3.12): `requirements-isaac.txt`
  resolves to 168 packages, including `warp-lang==1.20.1` and `newton==1.6.1`.
  - **uv needs the two explicit pre-release pins** that are in the file (`tinyobjloader==2.0.0rc13`,
    `opencv-python-headless-noffmpeg==4.14.0.94rc3`). Isaac pins them transitively; pip accepts that, uv doesn't.
  - Don't use `--prerelease=allow`: it picks dev builds such as `warp-lang 1.21.0.dev`.
  - `idna-ssl==1.1.0` (pinned by `isaacsim-kernel`) is sdist-only, so pip/uv builds it during the install.

**Disk and time:**
- Measured from the index: the 6.2.0.0 Linux wheels total **8.1 GB** (`extscache-kit` 5.5 GB, `extscache-kit-sdk`
  1.6 GB, `extscache-physics` 0.26 GB, the rest < 0.8 GB). The torch 2.11 cu128 wheel is 0.82 GB, plus about 3 GB
  of CUDA libraries.
- **Estimate:** about 12 GB to download and 25-35 GB installed. Allow 10-20 min on a cloud link.

### 1.3 Container route (fallback)

The NGC tags are verified: `6.2.0.1` (15 Oct, latest) and `6.2.0` (13 Oct). The amd64 image is 9.92 GB compressed,
**about 20 GB+ unpacked (estimate)**. It needs the NVIDIA Container Toolkit (`sudo nvidia-ctk runtime configure
--runtime=docker`).

```bash
docker pull nvcr.io/nvidia/isaac-sim:6.2.0.1
mkdir -p ~/docker/isaac-sim/{cache/main,cache/computecache,cache/kit,config,data,logs,pkg} ~/.cache/ov/hub
sudo chown -R 1234:1234 ~/docker/isaac-sim ~/.cache/ov/hub      # the image runs as uid 1234
docker run --name isaac-sim --entrypoint bash -it --rm --gpus all --network=host -u 1234:1234 \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -v ~/docker/isaac-sim/cache/main:/isaac-sim/.cache:rw \
  -v ~/docker/isaac-sim/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
  -v ~/docker/isaac-sim/cache/kit:/isaac-sim/kit/cache:rw \
  -v ~/docker/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw \
  -v ~/docker/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw \
  -v ~/docker/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw \
  -v ~/docker/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw \
  -v ~/.cache/ov/hub:/var/cache/hub:rw \
  -v ~/forgis-hack:/workspace/forgis-hack:rw \
  nvcr.io/nvidia/isaac-sim:6.2.0.1
# inside: cd /workspace/forgis-hack && /isaac-sim/python.sh sim/isaac/smoke_test.py
```

- The container is headless-only for Python apps and Linux-only. Windows hosts, including WSL, are not supported.
- The output folders must be writable by uid 1234.
- The cache mounts keep the shader cache across runs.

### 1.4 First run / warm-up

- **First launch is slow:** extension load plus RTX shader compilation.
  - The docs say only "a few minutes" and "it takes a while for the shaders to be cached".
  - Forum logs show about 3 min (177 s) for the ray-tracing shaders.
  - NVIDIA's workstation guide says `warmup.sh` "can take 15 minutes or longer".
  - **Budget 5-15 min once.**
- Later cold starts take about 30-60 s (Isaac's own headless-deployment notes). So keep one long-lived process per
  worker and loop over episodes inside it. Don't start one process per episode.
- The caches live in `~/.cache/ov`, `~/.nv/ComputeCache` and `~/.local/share/ov` (pip), or in the mounts above
  (container). Keep them on the persistent disk.
- If shaders recompile on every launch, delete the cache folders named in the log.
- Logs: `~/.nvidia-omniverse/logs/Kit/Isaac-Sim/`.

## 2. Python API for 6.2 (what `build_scene.py` / `gen_episodes.py` / `smoke_test.py` should use)

### 2.1 App + stage

```python
import os; os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": 0,
                     "renderer": "RealTimePathTracing"})   # 6.2 default; "RaytracedLighting" is the faster option
# every isaacsim / omni / pxr import goes AFTER SimulationApp(...)
import numpy as np, carb, omni.replicator.core as rep
import isaacsim.core.experimental.utils.stage as stage_utils
import isaacsim.core.experimental.utils.app as app_utils          # play/pause/stop/update_app/enable_extension
from isaacsim.core.experimental.prims import XformPrim, GeomPrim, RigidPrim, Articulation
from isaacsim.core.experimental.objects import DomeLight, RectLight, SphereLight, DistantLight
from isaacsim.core.experimental.materials import OmniPbrMaterial, PreviewSurfaceMaterial
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
from pxr import Gf, UsdGeom, Sdf

stage_utils.create_new_stage()
stage_utils.set_stage_units(meters_per_unit=1.0)        # metres, Z up: same as our base frame
stage_utils.set_stage_up_axis("Z")
stage = stage_utils.get_current_stage()
...
app.close()
```

- These are the verified `DEFAULT_LAUNCHER_CONFIG` keys: `headless` (default True), `renderer` (`RealTimePathTracing`
  | `PathTracing` | `RaytracedLighting` | `MinimalRendering`), `active_gpu`, `multi_gpu`, `width`/`height`,
  `anti_aliasing`, `samples_per_pixel_per_frame`, `denoiser`, `limit_cpu_threads`, `create_new_stage`.
- Other useful stage helpers: `stage_utils.add_reference_to_stage(usd_path, path, variants=[(set, choice)])`,
  `stage_utils.open_stage(path)`, `save_stage(path)`, `define_prim(path, type_name)`.
- Quaternions in the `isaacsim.core.experimental` API are **wxyz**.

### 2.2 Robot: three routes

**A (recommended): kinematic playback without physics.**
- Build `/World/Robot/<link>` Xforms that hold each link's visual meshes. Use the same link frames as
  `sim.twin.model.Ur12e.link_poses`.
- The gripper is an envelope or mesh under `tool0`.
- Each frame, teleport all links in one batched call:

```python
links = XformPrim([f"/World/Robot/{n}" for n in LINK_NAMES])          # once
T = model.link_poses(q)                                               # dict name -> 4x4, base frame
pos = np.stack([T[n][:3, 3] for n in LINK_NAMES]); quat_wxyz = ...    # from the rotation blocks
links.set_world_poses(pos, quat_wxyz)                                 # "teleports" (usd/usdrt backends)
```

- No articulation, drives, gravity or mimic joints are involved. The poses are exactly our calibrated FK, which the
  LeRobot joints and the CPU preview also use.
- The camera is a child prim of `tool0` with a fixed local pose (§2.5), so it follows automatically.
- Keep the robot free of `RigidBodyAPI`/`ArticulationRootAPI`. Otherwise PhysX overwrites the poses whenever the
  timeline plays.

**B: URDF import plus an articulation.**
- The 6.0+ API is verified. The old `URDFParseAndImportFile` command fails.

```python
app_utils.enable_extension("isaacsim.asset.importer.urdf")       # the 6.2 example also enables
app_utils.enable_extension("omni.scene.optimizer.core")          # these two before importing
app_utils.enable_extension("isaacsim.robot.schema")
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig   # (example uses ...urdf.impl)
cfg = URDFImporterConfig(urdf_path="/abs/ur12e_2f140.urdf", usd_path="/abs/out_dir",
                         fix_base=True,               # True = fixed joint world->root (tri-state: None = as authored)
                         merge_fixed_joints=False, merge_mesh=False, collision_from_visuals=False,
                         ros_package_paths=[{"name": "ur_description", "path": "/abs/ur_description"}])
usd_path = URDFImporter(cfg).import_urdf()
stage_utils.add_reference_to_stage(usd_path, "/World/Robot")
```

- The importer doesn't run xacro. Expand to plain URDF first (absolute mesh paths, or `package://` plus
  `ros_package_paths`).
- Other config fields: `collision_type`, `joint_drive_type`, `joint_target_type`, `override_joint_stiffness`,
  `override_joint_damping`, `run_asset_transformer` (default True), `run_multi_physics_conversion` (default True).
- **Mimic joints:** 6.x imports author `NewtonMimicAPI` (`newton:mimicJoint`, `newton:mimicCoef0/1`), not
  `PhysxMimicJointAPI`. The docs don't say whether PhysX honours them.
  - For playback, set **every** DOF, gripper knuckles included, so mimic doesn't matter.
  - Or give the 2F-140 a fixed open/closed pose: stage 1 only needs "open".

```python
robot = Articulation(ROOT)     # ROOT = the prim with ArticulationRootAPI (fix_base=True may move it below /World/Robot)
SimulationManager.initialize_physics()
app_utils.play()
robot.set_dof_positions(q_all)      # teleport the joint state (tensor backend; needs the physics view: asserts if not)
robot.set_dof_position_targets(q_all)   # same values, so the drives don't pull back
SimulationManager.step()            # propagate to the link transforms, then render (§2.7); gravity off on the robot
```

- `set_dof_positions` teleports the joints. `set_dof_position_targets` drives them through PD gains, so they lag and
  overshoot. For replay, use the teleport.
- This route matters only if we later want contacts.

**C: Isaac's `ur10e.usd` asset with the Robotiq variant**, as in §3. It is a quick visual sanity check: nominal
kinematics, roughly 1 mm off this cell's factory calibration. Drive it like B, or strip its physics and drive it like A.

### 2.3 Table, bins and blocks from STL with a colour

Author meshes with plain `pxr`. That avoids the asset converter's unit guessing, since the CAD STLs are in mm.
The same code also runs with `usd-core` on a CPU machine, so `build_scene.py` can write a `.usda` locally and the
GPU box just opens it.

```python
import trimesh                                       # pinned by isaacsim-core
tm = trimesh.load(stl_path, force="mesh"); tm.apply_scale(0.001)          # mm -> m
m = UsdGeom.Mesh.Define(stage, f"/World/Blocks/b{i:02d}/housing")
m.CreatePointsAttr(tm.vertices.astype(np.float32)); m.CreateFaceVertexCountsAttr(np.full(len(tm.faces), 3))
m.CreateFaceVertexIndicesAttr(tm.faces.ravel()); m.CreateSubdivisionSchemeAttr("none")
mat = OmniPbrMaterial("/World/Looks/blue")           # or PreviewSurfaceMaterial (inputs diffuseColor/roughness)
mat.set_input_values("diffuse_color_constant", [0.10, 0.25, 0.75])   # OmniPBR input names
mat.set_input_values("reflection_roughness_constant", 0.5)
XformPrim(f"/World/Blocks/b{i:02d}").apply_visual_materials(mat)
```

- The bins are boxes: 5 thin cubes, or a mesh with an open top. The table is a cube. Poses come from
  `sim/cell.yaml` through `SceneSpec`. Never hard-code them.
- The asset converter (`omni.kit.asset_converter`, STL/OBJ/FBX to USD) also exists, but its scale handling is one
  more thing to verify.

### 2.4 Settling the blocks with physics, then freezing (optional: `scene.py` already does an approximate CPU settle)

Pattern from `physics_based_randomized_volume_filling.py` / `simulation_get_data.py` at v6.2.0:

```python
GeomPrim(block_paths, apply_collision_apis=True).set_collision_approximations("convexHull")  # bins: "none" (static)
rep.functional.physics.apply_rigid_body(block_prim, with_collider=False, rigidBodyEnabled=True,
                                        maxDepenetrationVelocity=0.5)    # or RigidPrim(block_paths)
SimulationManager.setup_simulation(dt=1/240)        # small dt: the parts are 5-6 mm thick
SimulationManager.initialize_physics(); app_utils.play()
for _ in range(600): SimulationManager.step()        # or stop early once RigidPrim.get_velocities() ~ 0
pos, quat = (a.numpy() for a in RigidPrim(block_paths).get_world_poses())   # warp arrays; quat is wxyz
rep.functional.modify.attribute(blocks, "physics:velocity", zeros); ... "physics:angularVelocity", zeros
rep.functional.modify.attribute(blocks, "physics:rigidBodyEnabled", False)   # freeze (example: before pausing)
app_utils.pause()                                    # `stop()` would RESET bodies to their authored poses
```

Then write `pos`/`quat` back into the `SceneSpec` JSON, so the episode records the poses it rendered.

**Gotchas:**
- Set small contact offsets on the blocks (`physxCollision:contactOffset` ≈ 0.001, `restOffset` 0). Larger defaults
  leave parts floating or stacked visibly apart.
- A convex hull fills the housing's open side. That's fine for a rough settle.
- Our open-top bin can't be one convex hull. Use 5 box colliders, or a triangle mesh (`"none"`) on the static bin.

### 2.5 cam2: OpenCV fisheye camera on the flange

The schema and attribute names are verified from the v6.2.0 example `camera_opencv_fisheye.py` and the
omni_lens_distortion schema.

```python
s = 2048 / W                                         # cam2.json K, D are at 2048x1536 (see its _about)
fx, fy = K[0][0] / s, K[1][1] / s
cx, cy = (K[0][2] + .5) / s - .5, (K[1][2] + .5) / s - .5
cam = RtxCamera(
    "/World/Robot/tool0/cam2",                       # child of the flange link -> follows the arm
    schemas=["OmniLensDistortionOpenCvFisheyeAPI"],
    attributes={"omni:lensdistortion:opencvFisheye:fx": fx, "omni:lensdistortion:opencvFisheye:fy": fy,
                "omni:lensdistortion:opencvFisheye:cx": cx + PAD, "omni:lensdistortion:opencvFisheye:cy": cy,
                "omni:lensdistortion:opencvFisheye:k1": D[0], "omni:lensdistortion:opencvFisheye:k2": D[1],
                "omni:lensdistortion:opencvFisheye:k3": D[2], "omni:lensdistortion:opencvFisheye:k4": D[3],
                "omni:lensdistortion:opencvFisheye:imageSize": Gf.Vec2i(W + 2 * PAD, H)},   # == render size
    translations=[t_flange_usdcam], orientations=[q_flange_usdcam_wxyz],   # LOCAL pose under tool0
    tick_rate=0.0)                                   # 0 = render every frame
cam.prims[0].GetAttribute("omni:lensdistortion:model").Set("opencvFisheye")
cam.camera.set_clipping_ranges(0.01, 50.0)           # near plane! the fingers are ~0.2 m away
```

- **Frames:** a USD camera looks down **-Z with +Y up**. OpenCV's optical frame is +Z forward, +Y down. So
  `flange_T_usdcam = flange_T_camera @ diag(1, -1, -1, 1)`, using `flange_T_camera` from `cam2.json`.
  - NVIDIA staff blame most "fisheye doesn't match cv2" reports on this 180° flip about X.
- **`imageSize` must equal the render-product resolution exactly.** Don't also set `focalLength`/apertures; they're
  in "tenths of a stage unit" and only confuse matters.
- **Clip bug (issue #838, reproduced by NVIDIA on 6.1, not fixed in 6.2):**
  - Outside a disc of radius `imageSize.width/2` px, the fisheye output is a constant colour.
  - The workaround is to render wider, shift `cx` by the pad and crop `[:, PAD:PAD+W]`.
  - Computed from `cam2.json`:
    - **640x480:** fx 266.09, fy 265.79, cx 317.06, cy 240.46. Farthest corner 402 px from (cx, cy), about 86.5°
      off-axis. Use PAD = 96, i.e. render **832x480** with cx = 413.06 and crop to 640.
    - **1024x768:** PAD = 144, i.e. render 1312x768 with cx = 651.60.
  - Cost: about 30 % more pixels.
  - The corners are outside `cam2.json`'s validated ~62° anyway, so if speed matters more, accept slightly dark
    corners.
- **Validate before mass generation (`smoke_test.py`):**
  - Put 5-10 small bright spheres at known base-frame points: bin corners, a block top.
  - Render at a known `q`.
  - Compare their pixel centroids with `CameraModel.project` (cv2.fisheye) of the same points.
  - Expect ≤ 1-2 px at 640x480. A ~180° or mirrored error means the frame flip is wrong.
  - Also diff against `LocalRenderer` for the same scene and q.
- **cam1** (uncalibrated) is the same recipe with the placeholder K/D from `cell.yaml`. Render it the same way up
  as the real raw cam1 frames: upside down, `image_rotated_180: true`. The writer then applies PR #1's flip, so sim
  and real end up identical.

### 2.6 Reading frames

There are two equivalent routes. Use the second for deterministic SDG.

```python
# (a) Isaac sensor wrapper (resolution is (HEIGHT, WIDTH)!)
sensor = CameraSensor(cam, resolution=(H, W + 2 * PAD), annotators=["rgb"])
data, info = sensor.get_data("rgb"); rgb = data.numpy()[..., :3]      # None during warm-up

# (b) Replicator render product + annotator (resolution is (WIDTH, HEIGHT)!), stepped explicitly
rep.orchestrator.set_capture_on_play(False)
rp = rep.create.render_product(cam.paths[0], (W + 2 * PAD, H))
rgb_annot = rep.AnnotatorRegistry.get_annotator("rgb"); rgb_annot.attach(rp)
```

### 2.7 Per-frame loop: deterministic, with clean images

```python
carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)          # DLSS Quality (Performance has edge artifacts
for ep in episodes:                                                     #   below ~600 px)
    build_or_update_scene(ep.scene); randomise_lights(ep)               # per EPISODE, not per frame
    carb.settings.get_settings().set("/rtx-transient/post/dlss/forceParamReset", True)   # drop temporal history
    for k, q in enumerate(ep.joints):                                   # 15 fps, ~150 frames
        links.set_world_poses(*fk_poses(q))
        rep.orchestrator.step(rt_subframes=16 if k == 0 else 4, delta_time=0.0, pause_timeline=False)
        frames_cam2.append(rgb_annot.get_data()[:, PAD:PAD + W, :3].copy())   # RGBA uint8 -> RGB, crop pad
rep.orchestrator.wait_until_complete()
```

- `rt_subframes` re-renders the same frame N times. That removes ghosting after pose jumps and lets materials load.
  Isaac's guidance is 4-8 for RTX real-time with DLSS, 16-32 for path tracing or heavy streaming.
- Our motion is smooth (≤ 0.5 rad/s at 15 fps), so 2-4 per frame should do. Use more only on an episode's first
  frame.
- `delta_time=0.0` keeps the timeline from advancing. `wait_for_render=True` (the default) keeps data and pose in
  step. `wait_for_render=False` is faster but may return the previous frame: don't use it.
- **Determinism:**
  - Seed `rep.set_global_seed(seed)`, and use `np.random.default_rng((seed, episode))` for all our sampling.
  - Fix `rt_subframes` and reset DLSS per episode.
  - Poses and scenes are then reproducible. Pixels can still differ slightly across GPU/driver (RTX noise and
    DLSS).
- **Lights:** randomise per episode within `cell.yaml` `lighting` ranges.
  - Either use the wrappers: `DomeLight(path).set_intensities(v)`, `.set_colors(rgb)`,
    `.set_color_temperatures(K)` (+ `set_enabled_color_temperatures(True)`), `XformPrim(path).set_world_poses`.
  - Or use Replicator: `rep.functional.modify.attribute(light, "inputs:intensity", v)` and
    `"inputs:colorTemperature"`.
  - `isaacsim.replicator.experimental.domain_randomization` is the 6.x DR extension, but plain calls are simpler.
- **Exposure, gain, saturation, noise, JPEG and torn GigE rows:** apply them **in numpy after rendering**, sharing
  the code with `LocalRenderer`. It's cheaper, deterministic, and identical in both renderers.
- **Materials:** randomise colour and roughness per block with `set_input_values` (§2.3), once per episode.

## 3. Asset library: UR10e / UR12e / Robotiq 2F-140

- The 6.2 asset root (default; resolve it with `isaacsim.storage.native.get_assets_root_path()`):
  `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2`
  - Override it with `ISAACSIM_ASSET_ROOT`, or with `--/persistent/isaac/asset_root/default=...`.
  - Offline "complete" asset packs are on the Download page.
- **Verified by HTTP HEAD (200, uploaded 7 Oct 2026):**
  - `Isaac/Robots/UniversalRobots/ur10e/ur10e.usd`
  - `Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd`
  - `Isaac/Robots/Robotiq/2F-140/2f140_instanceable.usd`
  - The 6.2 manipulator page also lists `Robotiq_2F_140_base.usd`, `Robotiq_2F_140_config.usd`,
    `Collected_2f140_instanceable/2f140_instanceable.usd`, and ur3/3e/5/5e/10/16e/20/30.
- **No UR12e** in any catalog from 5.1 to 6.2: `.../ur12e/ur12e.usd` returns 404.
- `ur10e.usd` is the visual stand-in.
  - The cell's factory kinematics in `ur_calibration.yaml` match the UR10e nominal lengths within about 1 mm
    (e.g. forearm 0.61224 vs 0.6127 m).
  - Its visuals are fine, but the camera pose must come from our calibrated FK.
- **Gripper on the UR10e:** the docs list `Robotiq_2f_140` / `Robotiq_2f_85` as ur10e "accessories", and the
  `ur10e.usd` file contains a `Gripper` variant set.
  - Load it with `stage_utils.add_reference_to_stage(url, "/World/UR10e", variants=[("Gripper", "Robotiq_2F_140")])`.
  - The exact variant name is **unverified**. List them on the box with
    `prim.GetVariantSets().GetVariantSet("Gripper").GetVariantNames()`.
- `Isaac/Robots_Multiphysics/...` mirrors the tree with "multiphysics-ready" variants. We don't need them.
- The forums report that the hosted 2F-140 has physics/assembly quirks. That's irrelevant for kinematic playback.

## 4. Running on the team laptop instead

- **WSL2 is not supported.**
  - NVIDIA staff on the forum: "Isaac Sim containers are currently not supported under WSL2... the advanced
    graphics and rendering features required by Isaac Sim do not function correctly in a WSL2 environment"
    (no Vulkan/RTX there).
  - The container docs exclude "Windows hosts, including WSL". Isaac's own install skill says Docker is
    unsupported on Windows and WSL.
  - So this laptop's WSL environment (where `sim/.venv` lives) can't run it.
- **Windows 11 native:**
  - It is a supported OS. The pip wheels exist for `win_amd64` (Python 3.12). Tested driver 595.97; for R580 use
    ≥ 582.41 after the January 2026 Windows update KB5074109.
  - Setup:
    - Enable Windows long paths.
    - Use a Windows Python 3.12 venv (e.g. `py -3.12 -m venv C:\isaac\env`).
    - Install with the same pip commands. `set OMNI_KIT_ACCEPT_EULA=YES`.
    - Run `isaacsim isaacsim.exp.compatibility_check --no-window` first.
    - Copy the repo to a Windows path: don't run from `\\wsl$`.
- **RTX 5050 Laptop GPU (8 GB, Blackwell, compute 12.0):**
  - It is **below the minimum** (RTX 4080 / 16 GB).
  - Blackwell needs Isaac Sim ≥ 5.0: 4.5 froze on exactly this GPU, and NVIDIA said to upgrade.
  - Forum reports (not official): 8 GB cards launch and run small scenes, but the RTX renderer alone can take most
    of the 8 GB.
  - Expect a minimal stage (one arm, three bins, 20 blocks, two 640x480 cameras) to probably fit with
    `RaytracedLighting`, other GPU apps closed and `multi_gpu: False`. Throughput: a few frames/s.
  - On an Optimus laptop, force `python.exe` onto the NVIDIA GPU (Windows Graphics settings).
- **Verdict:** emergency fallback only, for a handful of preview episodes. Mass generation belongs on GPU F.

## 5. Throughput, memory, parallel runs, gotchas

**Official numbers** (Isaac Sim benchmarks page; 2 cameras at 1280x720, BasicWriter to disk, images/s):

| GPU | RGBD only | All annotators |
|---|---|---|
| RTX PRO 6000 Blackwell (workstation), Ubuntu | **40.2** | 14.5 |
| RTX PRO 6000 Blackwell Server Edition, ×1 GPU | 36.1 | 12.4 |
| (`benchmark_camera.py` sample) | 45 FPS, 2 cams 720p | |

**Our load (estimate, measure it in `smoke_test.py` by timing 100 frames):**
- Per frame: two cameras (cam2 832x480 padded, cam1 640x480), RGB only, `rt_subframes` 2-4, no physics.
- That's about **10-25 frames/s per process**, 0.4 MP per camera against 0.9 MP in the benchmark. Subframes cost
  roughly linearly.
- A 10 s episode is 150 frames, so about 6-15 s per episode per process.
- 500 episodes take about 1-2 h with one process, or about 25-45 min with 3-4 processes.

**Memory (estimate):**
- About 4-8 GB VRAM and 6-10 GB host RAM per Isaac process for this small stage. The benchmark sample tracked
  about 1.1 GB of GPU memory, and the forum says the RTX renderer can take up to about 7 GB.
- Watch `nvidia-smi`. Keep VRAM under about 90 %.

**Parallelism:**
- Run N independent processes on the one GPU. Give each process:
  - `SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": 0})`
  - its own seed range and its own output shard `out/shard_k/`.
- Merge the shards in the writer, re-indexing the episodes.
- Start with 4. Add processes while total frames/s still rises and the GPU isn't saturated.
- Check vCPUs: `limit_cpu_threads` defaults to 16 per process.
- (Batching several robots and cameras in one stage with `TiledCameraSensor` is faster per frame but more work. Not
  worth it for 500 episodes.)
- GPU F is also the 03:30 training GPU (PLAN.md §7.3), so stop all Isaac processes before then.

**Writer split:**
- The Isaac venv's OpenCV has no ffmpeg, and Isaac pins numpy 2.3.1.
- So `gen_episodes.py` (Isaac python) only renders. Per episode, it saves `joints`, `gripper`, `prompt`, `scene`
  and the frames as JPEG (`cv2.imencode`). PR #1 also pipes JPEGs into `ffmpeg -c:v libx264 -pix_fmt yuv420p
  -crf 20 -g 15`.
- `sim/.venv` then runs `EpisodeWriter` with the system `ffmpeg` CLI (`apt install ffmpeg`), pandas and pyarrow.
- This keeps both environments clean.
- 150 frames × 2 cameras × about 60 KB is about 18 MB per episode, about 9 GB per 500 episodes: fine on the
  ≥ 300 GB disk.
- `sim/twin/*` must import only numpy, pyyaml, scipy, opencv and trimesh, so it also runs inside the Isaac venv.

**Gotchas checklist:**
- Import nothing from `isaacsim.*`, `omni.*` or `pxr` before `SimulationApp(...)` exists.
- Most tutorials online are written for 4.x/5.x:
  - The `omni.isaac.*` names were removed in 4.5.
  - `World`, `isaacsim.core.api`, `isaacsim.core.prims` and `isaacsim.sensors.camera` are deprecated in 6.0.
  - Copy patterns from the v6.2.0 standalone examples instead.
- Resolution order differs: `CameraSensor(resolution=(H, W))` versus `rep.create.render_product(cam, (W, H))`.
- `app_utils.stop()` resets physics bodies to their authored poses. Pause or freeze instead (§2.4).
- Black frames: no light, or RTX not ready. Add a `DomeLight` and render a few warm-up frames
  (`app_utils.update_app(steps=10)`) before the first capture. `get_data` returns `None` while warming up.
- Camera gizmos can block RTX sensor rendering (6.2 known issue). Headless runs normally don't draw them. If they
  do, add `--/persistent/app/viewport/Viewport/Viewport0/scene/cameras/visible=false`.
- Below 300 px, `CameraSensor` disables post-AA/DLSS. That doesn't affect 480 px.
- Thin parts and default contact offsets: see §2.4.
- If the first launch dies with a missing `libGLU`/`libXt`/Vulkan error on a minimal image, install `libglu1-mesa
  libxt6 vulkan-tools` and re-check `nvidia_icd.json` (§1.1).

## 6. Running the scripts (what was built from these notes)

Code, all under `sim/isaac/`. Geometry, scenes, trajectories and the dataset format come from `sim/twin/`; nothing
about the cell is hard-coded here. Moving the table or a bin means re-measuring it (`sim/measure_bins.py --write`
updates `sim/cell.yaml`); the next scene picks the new poses up.

- `stage.py`: plain `pxr` + numpy, no Isaac imports, so it also runs with `usd-core` (in `sim/.venv`, for tests and
  `build_scene.py --offline`). Never install `usd-core` in Isaac's venv: it would shadow Kit's own `pxr`.
  - World = the controller's `base` frame (the URDF's `base_link` is that frame turned 180 deg about z).
  - The robot is kinematic (route A, §2.2): one Xform per `Ur12e.link_poses` key, posed every frame from our
    calibrated FK.
  - cam2 is a USD camera under `tool0` with `flange_T_camera @ diag(1, -1, -1, 1)`; a USD camera looks down -z,
    OpenCV down +z.
  - Fisheye through `OmniLensDistortionOpenCvFisheyeAPI`, scaled to the output size. Each side gets a pad, rendered
    and then cropped, for issue #838: 96 px at 640x480 (render 832x480, cx + 96), 144 px at 1024x768.
  - The cameras get square-pixel apertures at the render size (`verticalAperture = horizontalAperture * h / w`), as
    `CameraSensor` authors them through `Camera.enforce_square_pixels`; the fisheye mapping itself is in pixels.
  - Table, bins and blocks are `sim/twin/scene.py` meshes with UsdPreviewSurface colours. Lights are a dome plus
    the SceneSpec's key lights. `/World/Room/Floor` is `cell.yaml` `room` (cam2 sees the floor around the table),
    as in `render_local.py`.
- `runtime.py`: the Isaac-only part.
  - SimulationApp start and close.
  - `Renderer`: Replicator render products, rgb annotators, `orchestrator.step`, crop.
  - `IsaacBackend`.
  - `settle_with_physics`: blocks as convex-hull rigid bodies on static table/bin meshes, 2 s at 240 Hz. The result
    is rejected if a block jumps more than 5 cm or leaves its bin.
    - 240 Hz is authored on `/PhysicsScene` (`physxScene:timeStepsPerSecond`), not only via `setup_simulation`.
    - Each settle calls `SimulationManager.invalidate_physics()` before `initialize_physics()` and again after:
      in 6.2, `initialize_physics()` returns at once unless `_warmup_needed`, so a second settle would otherwise
      reuse tensor views made for the previous episode's (deleted) blocks.
    - No valid PhysX rigid-body view: the settle is skipped (CPU settle kept), because `RigidPrim.get_world_poses`
      would otherwise fall back to the unsettled USD poses without an error.
  - `gen_episodes.py` and `build_scene.py` print the traceback before `close_app()`: with Kit's fast shutdown
    (`fast_shutdown: True` by default) `SimulationApp.close()` ends the process before Python would print it.
  - `import_urdf`: `fix_base`, no merging, on a URDF copy rooted at `world_base` = the controller frame.
  - `physics_link_poses`.
- `episode_io.py`: the hand-off format.
  - Each episode goes to `OUT/episodes/episode_NNNNNN/` with `cam2/*.jpg` (q95), `cam1/*.jpg`, `scene.json`, and
    `episode.json` written last.
  - It is written to a temp folder and renamed into place, so a half-written episode never counts.
  - Also here: camera effects (exposure, white balance, noise, torn rows) and the block re-measure after a physics
    settle.
- `gen_episodes.py`: the generation loop.
  - Episode i uses the rng `(seed, i, attempt)`, so the same `--seed` always gives the same episodes.
  - Finished episodes are skipped, which makes runs resume-safe.
  - `--shard k/N` runs N processes on one output folder.
  - Logs frames/s; writes `OUT/logs/gen_*.json`.
- `write_dataset.py`: hand-off folder to the LeRobot dataset (`sim/twin/lerobot_writer.py`). It skips episodes
  already in the dataset, so it can run again while generation goes on.
- `build_scene.py`: one stage to a `.usd` for inspection (`--render` adds PNGs, `--robot urdf` uses the imported
  articulation instead, `--offline` needs no Isaac).
- `smoke_test.py`: the first run on the box.
  - `report.json` plus PNGs; exit code 1 on any hard failure.
  - Checks: URDF import with FK from its joints vs `model.py` (< 1 mm); stage frames; render not black; fisheye
    markers vs `CameraModel` (median ≤ 2 px); throughput.
  - Comparisons: overlays with the model's bin outlines, the local renderer's frame, and optionally a real frame.
- `setup_gpu_box.sh` (`--dry-run` prints the steps): installs all of the above.

Order on the box:
```bash
bash sim/isaac/setup_gpu_box.sh --dry-run && bash sim/isaac/setup_gpu_box.sh --warmup --sim-venv
source ~/isaac-venv/bin/activate
python sim/isaac/smoke_test.py --out ~/sim_out/smoke [--real cam2_home.jpg --gripper 0.85]   # read report.json
python sim/isaac/build_scene.py --seed 3 --out ~/sim_out/scene_3.usd --render                # optional look
python sim/isaac/gen_episodes.py --n 20 --out ~/sim_out/stage1 --seed 1 --light-scale <smoke's suggestion>
python sim/isaac/write_dataset.py --frames ~/sim_out/stage1 --dataset ~/sim_out/lerobot_sim_stage1
```
Then scale up: `--n 500 --shard k/4`, four processes on one output folder and the same seed.

Still unverified (needs the GPU box; `smoke_test.py` checks the first four):
- whether `OmniLensDistortionOpenCvFisheyeAPI` matches `cv2.fisheye` to under 2 px, including any half-pixel
  convention and the pad-then-crop;
- the URDF importer's output: its prim names, and whether link prims carry `RigidBodyAPI`;
- the light levels: `DOME_GAIN`, `KEY_GAIN` and the marker emission are guesses, and `--light-scale` corrects them;
- frames/s with two cameras at 832x480, and DLSS history artefacts between frames;
- how the PhysX settle behaves with the real blocks (thin parts).

## Sources

- Releases: https://github.com/isaac-sim/IsaacSim/releases ; PyPI https://pypi.org/project/isaacsim/ ;
  index https://pypi.nvidia.com/isaacsim/ (wheel tags, metadata pins, sizes) ; NGC tags
  https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim/tags
- Install: https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html ;
  https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_container.html ;
  requirements https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html ;
  drivers https://docs.omniverse.nvidia.com/dev-guide/latest/common/technical-requirements.html ;
  warm-up https://docs-prod.omniverse.nvidia.com/developer_workstations/latest/aws/isaac_work.html ;
  https://forums.developer.nvidia.com/t/long-loading-time/342446
- 6.2 release notes: https://docs.isaacsim.omniverse.nvidia.com/latest/overview/release_notes.html
- Migration (6.0): https://docs.isaacsim.omniverse.nvidia.com/6.2.0/migration_guides/isaac_sim_6_0/core_api_to_core_experimental.html ;
  https://docs.isaacsim.omniverse.nvidia.com/6.2.0/migration_guides/isaac_sim_6_0/sensors_camera_to_experimental_rtx.html ;
  https://docs.isaacsim.omniverse.nvidia.com/6.2.0/migration_guides/isaac_sim_6_0/urdf_mjcf_importer_exporter_pipeline.html
- API: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/extensions/isaacsim.core.experimental.prims/config/python_api.html ;
  https://docs.isaacsim.omniverse.nvidia.com/6.2.0/python_scripting/robots_simulation.html ;
  https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_camera.html ;
  lens schema https://docs.omniverse.nvidia.com/kit/docs/omni.usd.schema.omni_lens_distortion/1.0.0/USD_SCHEMAS.html
- Source at v6.2.0 (https://github.com/isaac-sim/IsaacSim/tree/v6.2.0):
  - `source/standalone_examples/api/isaacsim.sensors.experimental.rtx/camera_opencv_fisheye.py`
  - `source/standalone_examples/api/isaacsim.asset.importer.urdf/urdf_import.py`
  - `source/standalone_examples/api/isaacsim.replicator.examples/{simulation_get_data,physics_based_randomized_volume_filling,randomizing_light_sources}.py`
  - `source/standalone_examples/benchmarks/benchmark_sdg.py`
  - `source/extensions/isaacsim.simulation_app/isaacsim/simulation_app/simulation_app.py`
  - `source/extensions/isaacsim.sensors.experimental.rtx/python/impl/{rtx_camera,camera_sensor}.py`
  - `source/extensions/isaacsim.core.experimental.{prims,utils}/python/impl/*.py`
  - `source/libraries/isaacsim/asset/importer/urdf/python/impl/config.py`
  - `skills/{isaac-camera,data-collection-sim,isaac-sim-headless-deployment,isaac-sim-installation}/`
- Fisheye: https://github.com/isaac-sim/IsaacSim/issues/838 ;
  https://forums.developer.nvidia.com/t/is-the-fisheyeopencv-camera-model-in-isaac-sim-5-1-0-truly-equivalent-to-opencvs-cv2-fisheye-projectpoints-method/371905
- Assets: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_robots_manipulator.html ;
  https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/accessing_assets.html
- Performance: https://docs.isaacsim.omniverse.nvidia.com/6.2.0/reference_material/benchmarks.html
- Laptop / WSL: https://forums.developer.nvidia.com/t/is-it-possible-to-run-isaac-sim-in-wsl2/349609 ;
  https://forums.developer.nvidia.com/t/isaac-sim-4-5-freezing-not-responding-on-rtx-5050-laptop-gpu-iray-photoreal-unsupported/345928 ;
  https://forums.developer.nvidia.com/t/is-8gb-vram-enough-for-basic-isaac-sim-5-1-usage/373600
