"""USD authoring of the twin's stage: plain pxr + numpy, no isaacsim imports.

The same code runs inside Isaac Sim (its own pxr) and on a CPU with usd-core (sim/.venv: tests, offline .usda for
inspection). Inside Isaac Sim, import this module only after ``SimulationApp(...)`` exists (pxr must come after it).

World frame = the robot controller's base frame (metres, z up; table top at cell.yaml table.top_z), so every pose
from sim.twin (``Ur12e.link_poses``, ``SceneSpec``) goes in unchanged. Layout:

    /World/Robot/<link>          one Xform per URDF link, posed from Ur12e.link_poses every frame (route A of
                                 NOTES.md 2.2: no physics on the robot); its visuals are children
    /World/Robot/tool0/cam2      cam2: USD camera (looks down -Z, +Y up) = flange_T_camera @ diag(1, -1, -1, 1)
    /World/Cam1                  cam1 (UNCALIBRATED rough pose and lens from cell.yaml; renders upside down, as raw)
    /World/Cell/{Table,Bins,Blocks}   from a SceneSpec (rebuilt per episode); /World/Lights from SceneSpec.lights
    /World/Room/Floor            cell.yaml room.floor_z / floor_rgb (render_local.py's backdrop)
    /World/Looks                 UsdPreviewSurface materials (colours: cell.yaml rgb, taken as sRGB, linearised)

Fisheye: the cameras carry ``OmniLensDistortionOpenCvFisheyeAPI`` with cam2.json's K, D scaled to the render size
(NOTES.md 2.5), rendered ``pad`` px wider on each side and cropped (Isaac Sim issue #838 clips the corners).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from sim.twin import model as M
from sim.twin import scene as S

WORLD = "/World"
ROBOT = "/World/Robot"
CELL = "/World/Cell"
LIGHTS = "/World/Lights"
LOOKS = "/World/Looks"
MARKERS = "/World/Markers"
CAM1 = "/World/Cam1"
CAM_PATHS = {"cam2": f"{ROBOT}/tool0/cam2", "cam1": CAM1}

OPENCV_TO_USD_CAMERA = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenCV optical (z fwd, y down) -> USD camera (-z fwd, y up)
FISHEYE_API = "OmniLensDistortionOpenCvFisheyeAPI"
FISHEYE = "omni:lensdistortion:opencvFisheye:"
LENS_MODEL_ATTR = "omni:lensdistortion:model"
HORIZONTAL_APERTURE = 20.955  # USD's default (tenths of a stage unit); only its ratio to the vertical one matters
ROOM = "/World/Room"

# RTX light intensity per unit of SceneSpec.lights (ambient, key intensity). GUESSES: smoke_test.py prints the frame
# brightness against the local renderer / a real image; scale them all with --light-scale.
DOME_GAIN = 2500.0
KEY_GAIN = 1500.0
KEY_ANGLE_DEG = 5.0  # apparent size of a key light (soft shadows, like the cell's ceiling lights)

UR_GREY = (0.82, 0.82, 0.82)


# ----------------------------------------------------------------------------------------------- small helpers


def gf_matrix(T: np.ndarray) -> Gf.Matrix4d:
    """4x4 (column vectors, ours) -> Gf.Matrix4d (row vectors, USD's)."""
    return Gf.Matrix4d(*np.asarray(T, float).T.ravel().tolist())


def np_matrix(m: Gf.Matrix4d) -> np.ndarray:
    """Gf.Matrix4d -> 4x4 with column vectors."""
    return np.array(m, dtype=float).T


def world_matrix(stage: Usd.Stage, path: str) -> np.ndarray:
    """The prim's local-to-world transform (4x4)."""
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise KeyError(path)
    return np_matrix(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))


def set_local_matrix(prim: Usd.Prim, T: np.ndarray) -> Usd.Attribute:
    """Author the prim's local transform as one matrix op; returns that op's attribute (for fast per-frame sets)."""
    xf = UsdGeom.Xformable(prim)
    ops = xf.GetOrderedXformOps()
    if len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform:
        op = ops[0]
    else:
        xf.ClearXformOpOrder()
        op = xf.AddTransformOp()
    op.Set(gf_matrix(T))
    return op.GetAttr()


def srgb_to_linear(rgb: Any) -> tuple[float, float, float]:
    """Display (sRGB) colour 0..1 -> linear, which UsdPreviewSurface's diffuseColor expects."""
    c = np.clip(np.asarray(rgb, float)[:3], 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(float(v) for v in lin)


def init_stage(stage: Usd.Stage) -> None:
    """Metres, z up, /World as the default prim."""
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, WORLD).GetPrim()
    stage.SetDefaultPrim(world)


def deactivate_foreign_lights(stage: Usd.Stage) -> list[str]:
    """Deactivate lights a stage template may have added outside /World/Lights; returns their paths."""
    off = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdLux.LightAPI) and not str(prim.GetPath()).startswith(LIGHTS):
            prim.SetActive(False)
            off.append(str(prim.GetPath()))
    return off


# ----------------------------------------------------------------------------------------------- materials


def material(stage: Usd.Stage, name: str, rgb: Any, roughness: float = 0.5, metallic: float = 0.0,
             emissive: Any | None = None, emissive_scale: float = 1.0) -> UsdShade.Material:
    """A UsdPreviewSurface material at /World/Looks/<name> (created or updated); rgb is sRGB 0..1."""
    path = f"{LOOKS}/{name}"
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*srgb_to_linear(rgb)))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if emissive is not None:
        e = np.asarray(srgb_to_linear(emissive)) * float(emissive_scale)
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*e.tolist()))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def bind(prim: Usd.Prim, mat: UsdShade.Material) -> None:
    """Bind a material to a prim (and its children, unless they have their own)."""
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


# ----------------------------------------------------------------------------------------------- meshes


@dataclass
class MeshData:
    """Triangle mesh ready for UsdGeom.Mesh: points, indices, faceVarying normals, optional own colour."""

    points: Vt.Vec3fArray
    counts: Vt.IntArray
    indices: Vt.IntArray
    normals: Vt.Vec3fArray
    extent: Vt.Vec3fArray
    rgb: tuple[float, float, float] | None = None


def crease_normals(vertices: np.ndarray, faces: np.ndarray, angle_deg: float = 30.0,
                   chunk: int = 8192) -> np.ndarray:
    """Per-corner (faceVarying) normals (3F, 3): smooth across edges flatter than angle_deg, sharp at the others."""
    V = np.asarray(vertices, float)
    F = np.asarray(faces, np.int64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])  # area-weighted face normals
    area = np.linalg.norm(fn, axis=1)
    unit = fn / np.maximum(area, 1e-30)[:, None]
    cv = F.ravel()
    cf = np.repeat(np.arange(len(F)), 3)
    order = np.argsort(cv, kind="stable")
    sf = cf[order]
    counts = np.bincount(cv, minlength=len(V))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    deg = int(counts.max()) if len(counts) else 0
    k = np.arange(deg)
    inc = np.where(k[None, :] < counts[:, None], sf[np.minimum(starts[:, None] + k[None, :], len(sf) - 1)], -1)
    cos_min = np.cos(np.radians(angle_deg))
    out = np.empty((len(cv), 3))
    for a in range(0, len(cv), chunk):
        nb = inc[cv[a:a + chunk]]  # (c, deg) faces around each corner's vertex
        ok = nb >= 0
        nbu = unit[np.maximum(nb, 0)]
        w = ok & (np.einsum("cdk,ck->cd", nbu, unit[cf[a:a + chunk]]) >= cos_min)
        acc = np.einsum("cd,cdk->ck", w * area[np.maximum(nb, 0)], nbu)
        out[a:a + chunk] = acc
    n = np.linalg.norm(out, axis=1, keepdims=True)
    bad = n[:, 0] < 1e-30
    out[bad] = unit[cf[bad]]
    n[bad] = 1.0
    return (out / n).astype(np.float32)


def mesh_data(vertices: np.ndarray, faces: np.ndarray, rgb: Any | None = None) -> MeshData:
    """MeshData from a triangle soup (vertices (N, 3) m, faces (F, 3))."""
    V = np.ascontiguousarray(vertices, np.float32)
    F = np.ascontiguousarray(faces, np.int32)
    lo, hi = V.min(0), V.max(0)
    return MeshData(points=Vt.Vec3fArray.FromNumpy(V), counts=Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)),
                    indices=Vt.IntArray.FromNumpy(F.ravel()),
                    normals=Vt.Vec3fArray.FromNumpy(crease_normals(V, F)),
                    extent=Vt.Vec3fArray([Gf.Vec3f(*lo.tolist()), Gf.Vec3f(*hi.tolist())]),
                    rgb=None if rgb is None else tuple(float(c) for c in rgb[:3]))


_MESH_CACHE: dict[tuple, list[MeshData]] = {}


def _trimesh_colour(geom: Any) -> tuple[float, float, float] | None:
    """A trimesh geometry's own main colour (0..1), if it has one."""
    try:
        vis = geom.visual
        mat = getattr(vis, "material", None)
        c = getattr(mat, "main_color", None) if mat is not None else None
        if c is None and hasattr(vis, "main_color"):
            c = vis.main_color
        if c is None:
            return None
        c = np.asarray(c, float).ravel()[:3]
        return tuple((c / 255.0 if c.max() > 1.0 else c).tolist())
    except Exception:
        return None


def load_mesh_file(path: str | Path, scale: Any = (1.0, 1.0, 1.0)) -> list[MeshData]:
    """A mesh file as MeshData parts (a .dae keeps its sub-meshes and their colours); cached.

    A .dae needs pycollada; without it the sibling collision/<name>.stl is used (ur_description's layout).
    """
    import trimesh

    path = Path(path)
    key = (str(path), tuple(float(s) for s in scale))
    if key in _MESH_CACHE:
        return _MESH_CACHE[key]
    sc = np.asarray(scale, float)
    parts: list[MeshData] = []
    try:
        loaded = trimesh.load(str(path), force="mesh") if path.suffix.lower() == ".stl" else trimesh.load(str(path))
        if isinstance(loaded, trimesh.Scene):
            for node in loaded.graph.nodes_geometry:
                T, gname = loaded.graph[node]
                g = loaded.geometry[gname]
                if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
                    continue
                v = (np.c_[g.vertices, np.ones(len(g.vertices))] @ np.asarray(T, float).T)[:, :3]
                parts.append(mesh_data(v * sc, g.faces, _trimesh_colour(g)))
        else:
            parts.append(mesh_data(loaded.vertices * sc, loaded.faces, None))
    except Exception:
        alt = path.parent.parent / "collision" / (path.stem + ".stl")
        if path.suffix.lower() == ".stl" or not alt.is_file():
            raise
        alt_mesh = trimesh.load(str(alt), force="mesh")
        parts = [mesh_data(alt_mesh.vertices * sc, alt_mesh.faces, None)]
    _MESH_CACHE[key] = parts
    return parts


def author_mesh(stage: Usd.Stage, path: str, data: MeshData, local_T: np.ndarray | None = None) -> Usd.Prim:
    """A UsdGeom.Mesh at path (triangles, faceVarying normals, no subdivision)."""
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(data.points)
    m.CreateFaceVertexCountsAttr(data.counts)
    m.CreateFaceVertexIndicesAttr(data.indices)
    m.CreateNormalsAttr(data.normals)
    m.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateExtentAttr(data.extent)
    m.CreateDoubleSidedAttr(True)
    if local_T is not None:
        set_local_matrix(m.GetPrim(), local_T)
    return m.GetPrim()


def _trimesh_to_data(tm: Any, rgb: Any | None = None) -> MeshData:
    return mesh_data(np.asarray(tm.vertices), np.asarray(tm.faces), rgb)


# ----------------------------------------------------------------------------------------------- robot


@dataclass
class RobotPrims:
    """The kinematic robot: one Xform per link (flat under root) and its transform-op attribute."""

    root: str
    links: list[str]
    ops: list[Usd.Attribute] = field(repr=False)

    def path(self, link: str) -> str:
        return f"{self.root}/{link}"


def _colour_key(rgb: Any) -> str:
    return "".join(f"{int(round(255 * float(c))):02x}" for c in rgb[:3])


def author_robot(stage: Usd.Stage, robot: M.Ur12e, urdf: str | Path = M.DEFAULT_URDF,
                 root: str = ROBOT) -> RobotPrims:
    """Every link of the URDF as /World/Robot/<link> with its visuals, posed at home with the gripper open."""
    _, visuals = M.parse_urdf(urdf)
    poses = robot.link_poses(robot.home, 0.0)
    UsdGeom.Xform.Define(stage, root)
    links = sorted(poses)
    ops = []
    for link in links:
        prim = UsdGeom.Xform.Define(stage, f"{root}/{link}").GetPrim()
        ops.append(set_local_matrix(prim, poses[link]))
    for k, vis in enumerate(visuals):
        if vis.link not in poses:
            continue
        base = f"{root}/{vis.link}/visual_{k}"
        own = None if vis.rgba is None else tuple(vis.rgba[:3])
        if vis.kind == "mesh":
            UsdGeom.Xform.Define(stage, base)
            set_local_matrix(stage.GetPrimAtPath(base), vis.origin)
            for j, part in enumerate(load_mesh_file(vis.mesh, vis.scale)):
                rgb = own or part.rgb or UR_GREY
                prim = author_mesh(stage, f"{base}/part_{j}", part)
                bind(prim, material(stage, f"robot_{_colour_key(rgb)}", rgb, roughness=0.45))
        elif vis.kind == "box":
            cube = UsdGeom.Cube.Define(stage, base)
            cube.CreateSizeAttr(1.0)
            set_local_matrix(cube.GetPrim(), vis.origin @ np.diag([*vis.size, 1.0]))
            rgb = own or UR_GREY
            bind(cube.GetPrim(), material(stage, f"robot_{_colour_key(rgb)}", rgb, roughness=0.45))
        elif vis.kind == "cylinder":
            cyl = UsdGeom.Cylinder.Define(stage, base)
            cyl.CreateRadiusAttr(float(vis.size[0]))
            cyl.CreateHeightAttr(float(vis.size[1]))
            cyl.CreateAxisAttr(UsdGeom.Tokens.z)
            set_local_matrix(cyl.GetPrim(), vis.origin)
            rgb = own or UR_GREY
            bind(cyl.GetPrim(), material(stage, f"robot_{_colour_key(rgb)}", rgb, roughness=0.45))
    return RobotPrims(root=root, links=links, ops=ops)


def set_robot_pose(prims: RobotPrims, robot: M.Ur12e, q: Any, gripper: float = 0.0) -> dict[str, np.ndarray]:
    """Teleport every link to Ur12e.link_poses(q, gripper) (one change block); returns those poses."""
    poses = robot.link_poses(q, gripper)
    mats = [gf_matrix(poses[link]) for link in prims.links]
    with Sdf.ChangeBlock():
        for attr, m in zip(prims.ops, mats, strict=True):
            attr.Set(m)
    return poses


# ----------------------------------------------------------------------------------------------- cameras


@dataclass(frozen=True)
class FisheyeSetup:
    """A fisheye camera at an output size: OpenCV fisheye K, D in output pixels, plus the render pad (issue #838)."""

    name: str
    width: int
    height: int
    pad: int
    fx: float
    fy: float
    cx: float
    cy: float
    D: tuple[float, float, float, float]

    @property
    def render_size(self) -> tuple[int, int]:
        """(width, height) of the render product: pad px more on each side."""
        return self.width + 2 * self.pad, self.height

    def attributes(self) -> dict[str, Any]:
        """The lens attributes as authored on the camera prim (cx shifted by the pad; imageSize = render size)."""
        w, h = self.render_size
        a = {f"{FISHEYE}fx": self.fx, f"{FISHEYE}fy": self.fy, f"{FISHEYE}cx": self.cx + self.pad,
             f"{FISHEYE}cy": self.cy, f"{FISHEYE}imageSize": (w, h)}
        a.update({f"{FISHEYE}k{i + 1}": float(k) for i, k in enumerate(self.D)})
        return a

    def crop(self, image: np.ndarray) -> np.ndarray:
        """A rendered frame (render_size) cut back to the output size."""
        return image[:, self.pad:self.pad + self.width]

    def camera_model(self) -> M.CameraModel:
        """The same lens as sim.twin's CameraModel (output pixels)."""
        K = [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]]
        return M.CameraModel(K, self.D, (self.width, self.height), name=self.name)


def needed_pad(K: Any, size: tuple[int, int], multiple: int = 16, margin: float = 0.01) -> int:
    """Pad (px per side) so a disc of radius render_width/2 covers the image: around the principal point or the
    image centre (issue #838 doesn't say which), with a margin (the issue measured clip radii down to 1285 px for
    width/2 = 1296, i.e. 0.85 % short), rounded up to a multiple."""
    K = np.asarray(K, float)
    w, h = size
    corners = np.array([[-0.5, -0.5], [w - 0.5, -0.5], [-0.5, h - 0.5], [w - 0.5, h - 0.5]])
    r_pp = float(np.max(np.hypot(corners[:, 0] - K[0, 2], corners[:, 1] - K[1, 2])))
    r_c = float(np.hypot(w, h) / 2)
    need = (1.0 + margin) * max(r_pp, r_c) - w / 2
    return int(np.ceil(max(need, 0.0) / multiple) * multiple)


def fisheye_setup(cfg: dict, cam: str, size: tuple[int, int], pad: int | None = None) -> FisheyeSetup:
    """cam2 (cam2.json) or cam1 (cell.yaml, UNCALIBRATED) at an output size; pad None = needed_pad()."""
    cm = M.CameraModel.from_config(cfg, cam, size=tuple(size))
    K = cm.K
    p = needed_pad(K, cm.size) if pad is None else int(pad)
    return FisheyeSetup(name=cam, width=cm.width, height=cm.height, pad=p, fx=float(K[0, 0]), fy=float(K[1, 1]),
                        cx=float(K[0, 2]), cy=float(K[1, 2]), D=tuple(float(d) for d in cm.D))


def apply_fisheye(prim: Usd.Prim, setup: FisheyeSetup) -> None:
    """Apply OmniLensDistortionOpenCvFisheyeAPI and set its attributes (schema-typed in Isaac Sim; with usd-core,
    where the schema isn't registered, the same names are authored as float / int2 / token)."""
    try:
        ok = bool(prim.ApplyAPI(FISHEYE_API))
    except Exception:  # usd-core: unknown schema
        ok = False
    if not ok and FISHEYE_API not in prim.GetAppliedSchemas():
        prim.AddAppliedSchema(FISHEYE_API)
    values: dict[str, Any] = dict(setup.attributes())
    values[LENS_MODEL_ATTR] = "opencvFisheye"
    for name, value in values.items():
        attr = prim.GetAttribute(name)
        if name.endswith("imageSize"):
            value = Gf.Vec2i(int(value[0]), int(value[1]))
            vtype = Sdf.ValueTypeNames.Int2
        elif name == LENS_MODEL_ATTR:
            vtype = Sdf.ValueTypeNames.Token
        else:
            value = float(value)
            vtype = Sdf.ValueTypeNames.Float
        if not attr.IsValid():
            attr = prim.CreateAttribute(name, vtype)
        attr.Set(value)


def author_camera(stage: Usd.Stage, path: str, local_T_optical: np.ndarray, setup: FisheyeSetup,
                  clip: tuple[float, float] = (0.01, 20.0)) -> Usd.Prim:
    """A fisheye USD camera whose OpenCV optical frame is local_T_optical in its parent's frame."""
    cam = UsdGeom.Camera.Define(stage, path)
    set_local_matrix(cam.GetPrim(), np.asarray(local_T_optical, float) @ OPENCV_TO_USD_CAMERA)
    cam.CreateProjectionAttr(UsdGeom.Tokens.perspective)
    cam.CreateClippingRangeAttr(Gf.Vec2f(*clip))  # near plane: the fingers are ~0.2 m from cam2
    # square pixels at the render size, as Isaac's CameraSensor authors them (Camera.enforce_square_pixels); the
    # fisheye mapping itself is the lens attributes, in pixels
    w, h = setup.render_size
    cam.CreateHorizontalApertureAttr(HORIZONTAL_APERTURE)
    cam.CreateVerticalApertureAttr(HORIZONTAL_APERTURE * h / w)
    apply_fisheye(cam.GetPrim(), setup)
    return cam.GetPrim()


def author_cameras(stage: Usd.Stage, robot: M.Ur12e, setups: dict[str, FisheyeSetup]) -> dict[str, str]:
    """cam2 under tool0 (flange_T_camera), cam1 fixed (its rough look-at pose); returns name -> prim path."""
    out = {}
    for name, setup in setups.items():
        if name in robot.tool0_T_camera:  # on the flange: follows tool0
            path = CAM_PATHS.get(name, f"{ROBOT}/tool0/{name}")
            author_camera(stage, path, robot.tool0_T_camera[name], setup)
        else:  # fixed in the cell
            path = CAM_PATHS.get(name, f"{WORLD}/{name}")
            author_camera(stage, path, robot.camera_pose(robot.home, name), setup)
        out[name] = path
    return out


# ----------------------------------------------------------------------------------------------- cell


@dataclass
class CellPrims:
    """Paths of the per-scene prims."""

    table: str
    bins: dict[str, str]
    blocks: dict[int, str]
    block_parts: dict[int, list[str]]


_PART_CACHE: dict[tuple[str, str], MeshData] = {}


def author_cell(stage: Usd.Stage, cfg: dict, scene: S.SceneSpec) -> CellPrims:
    """Table, bins and blocks of a scene under /World/Cell (replacing what was there)."""
    stage.RemovePrim(CELL)
    UsdGeom.Xform.Define(stage, CELL)
    table_z = float(scene.table["top_z"])
    t_path = f"{CELL}/Table"
    author_mesh(stage, t_path, _trimesh_to_data(S.table_mesh(scene.table)))
    bind(stage.GetPrimAtPath(t_path), material(stage, "table", scene.table.get("rgb", (0.9, 0.9, 0.9)), 0.7))
    bins = {}
    UsdGeom.Xform.Define(stage, f"{CELL}/Bins")
    for b in scene.bins:
        p = f"{CELL}/Bins/{b['name']}"
        author_mesh(stage, p, _trimesh_to_data(S.bin_mesh(b, table_z)))
        bind(stage.GetPrimAtPath(p), material(stage, f"bin_{b['name']}", b.get("rgb", (0.5, 0.5, 0.5)), 0.6))
        bins[b["name"]] = p
    B = cfg["blocks"]
    metal = material(stage, "block_metal", B.get("metal_rgb", (0.72, 0.72, 0.70)), roughness=0.3, metallic=0.9)
    blocks, parts_of = {}, {}
    UsdGeom.Xform.Define(stage, f"{CELL}/Blocks")
    for blk in scene.blocks:
        bp = f"{CELL}/Blocks/b{blk.id:02d}"
        xf = UsdGeom.Xform.Define(stage, bp)
        set_local_matrix(xf.GetPrim(), blk.matrix())
        plastic = material(stage, f"block_{blk.colour}", B["colours"][blk.colour], roughness=0.55)
        meshes = S.block_parts(cfg, blk.model)
        parts_of[blk.id] = []
        for name in S.PARTS:
            if name in blk.missing_parts or name not in meshes:
                continue
            key = (blk.model, name)
            if key not in _PART_CACHE:
                _PART_CACHE[key] = _trimesh_to_data(meshes[name])
            prim = author_mesh(stage, f"{bp}/{name}", _PART_CACHE[key])
            bind(prim, plastic if name == "housing" else metal)
            parts_of[blk.id].append(f"{bp}/{name}")
        blocks[blk.id] = bp
    return CellPrims(table=t_path, bins=bins, blocks=blocks, block_parts=parts_of)


def author_room(stage: Usd.Stage, cfg: dict) -> str:
    """The floor around the table (cell.yaml room: cam2 sees it at home), as sim/render_local.py draws it."""
    import trimesh

    room = cfg.get("room") or {}
    floor_z = float(room.get("floor_z", float(cfg["table"]["top_z"]) - 0.74))
    box = trimesh.creation.box((8.0, 8.0, 0.02))
    box.apply_translation([0.0, 0.0, floor_z - 0.01])
    UsdGeom.Xform.Define(stage, ROOM)
    path = f"{ROOM}/Floor"
    author_mesh(stage, path, _trimesh_to_data(box))
    bind(stage.GetPrimAtPath(path), material(stage, "floor", room.get("floor_rgb", (0.80, 0.74, 0.62)), 0.9))
    return path


def author_lights(stage: Usd.Stage, lights: dict, scale: float = 1.0) -> list[str]:
    """SceneSpec.lights as a dome (ambient) and distant key lights (from their directions) under /World/Lights."""
    stage.RemovePrim(LIGHTS)
    UsdGeom.Xform.Define(stage, LIGHTS)
    dome = UsdLux.DomeLight.Define(stage, f"{LIGHTS}/ambient")
    dome.CreateIntensityAttr(float(lights.get("ambient", 0.4)) * DOME_GAIN * scale)
    dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    paths = [f"{LIGHTS}/ambient"]
    for i, key in enumerate(lights.get("keys", [])):
        d = np.asarray(key["direction"], float)
        d /= np.linalg.norm(d)
        x = np.cross([0.0, 0.0, 1.0], d) if abs(d[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
        x /= np.linalg.norm(x)
        T = np.eye(4)
        T[:3, :3] = np.stack([x, np.cross(d, x), d], axis=1)  # the light shines along its -z: from d towards 0
        light = UsdLux.DistantLight.Define(stage, f"{LIGHTS}/key_{i}")
        set_local_matrix(light.GetPrim(), T)
        light.CreateIntensityAttr(float(key["intensity"]) * KEY_GAIN * scale)
        light.CreateColorAttr(Gf.Vec3f(*[float(c) for c in key.get("rgb", (1.0, 1.0, 1.0))]))
        light.CreateAngleAttr(KEY_ANGLE_DEG)
        paths.append(f"{LIGHTS}/key_{i}")
    return paths


def author_markers(stage: Usd.Stage, points: np.ndarray, radius: float = 0.004,
                   rgb: tuple[float, float, float] = (1.0, 0.0, 1.0), emission: float = 20.0) -> list[str]:
    """Small glowing spheres at base-frame points (camera checks: smoke_test.py finds them by hue); replaces
    earlier markers. emission scales the emissive colour (RTX units unknown; hue matters, not brightness)."""
    stage.RemovePrim(MARKERS)
    UsdGeom.Xform.Define(stage, MARKERS)
    mat = material(stage, "marker", rgb, roughness=1.0, emissive=rgb, emissive_scale=emission)
    paths = []
    for i, p in enumerate(np.atleast_2d(points)):
        s = UsdGeom.Sphere.Define(stage, f"{MARKERS}/m{i:02d}")
        s.CreateRadiusAttr(float(radius))
        T = np.eye(4)
        T[:3, 3] = p
        set_local_matrix(s.GetPrim(), T)
        bind(s.GetPrim(), mat)
        paths.append(str(s.GetPath()))
    return paths


def set_visible(stage: Usd.Stage, path: str, visible: bool) -> None:
    """Show or hide a prim and its children."""
    img = UsdGeom.Imageable(stage.GetPrimAtPath(path))
    img.MakeVisible() if visible else img.MakeInvisible()


# ----------------------------------------------------------------------------------------------- whole stage


@dataclass
class Handles:
    """What the per-frame / per-episode code needs from a built stage."""

    robot: RobotPrims
    cameras: dict[str, str]
    setups: dict[str, FisheyeSetup]
    cell: CellPrims | None = None
    lights: list[str] = field(default_factory=list)


def build_stage(stage: Usd.Stage, cfg: dict, robot: M.Ur12e, scene: S.SceneSpec | None,
                setups: dict[str, FisheyeSetup], light_scale: float = 1.0) -> Handles:
    """Robot, cameras, and (if given) a scene's cell and lights on an empty stage."""
    init_stage(stage)
    author_room(stage, cfg)
    prims = author_robot(stage, robot)
    cams = author_cameras(stage, robot, setups)
    h = Handles(robot=prims, cameras=cams, setups=dict(setups))
    if scene is not None:
        set_scene(stage, h, cfg, scene, light_scale)
    return h


def set_scene(stage: Usd.Stage, h: Handles, cfg: dict, scene: S.SceneSpec, light_scale: float = 1.0) -> None:
    """Replace the cell and the lights with a scene's."""
    h.cell = author_cell(stage, cfg, scene)
    h.lights = author_lights(stage, scene.lights, light_scale)


def check_robot(stage: Usd.Stage, h: Handles, robot: M.Ur12e, q: Any, gripper: float = 0.0) -> dict[str, float]:
    """Largest position (m) / rotation (rad) error between the stage's link and camera frames and the model's."""
    poses = robot.link_poses(q, gripper)
    dp = dr = 0.0
    for link in h.robot.links:
        p, r = M.pose_error(world_matrix(stage, h.robot.path(link)), poses[link])
        dp, dr = max(dp, p), max(dr, r)
    cam = {}
    for name, path in h.cameras.items():
        want = robot.camera_pose(q, name) @ OPENCV_TO_USD_CAMERA
        cam[name] = M.pose_error(world_matrix(stage, path), want)
    return {"link_pos_m": dp, "link_rot_rad": dr, **{f"{n}_pos_m": e[0] for n, e in cam.items()},
            **{f"{n}_rot_rad": e[1] for n, e in cam.items()}}


# ----------------------------------------------------------------------------------------------- URDF import helpers


def controller_frame_urdf(src: str | Path, dst: str | Path, root: str = "world_base") -> Path:
    """Copy of the URDF with a new root link at the controller's base frame (base_link sits at rot_z(pi) under it,
    as in ur_description) and absolute mesh paths, so an importer with fix_base puts the controller's base frame at
    the world origin."""
    src, dst = Path(src), Path(dst)
    tree = ET.parse(src)
    rob = tree.getroot()
    old_root = "base_link"
    for mesh in rob.iter("mesh"):
        fn = mesh.get("filename", "")
        if fn and "://" not in fn and not Path(fn).is_absolute():
            mesh.set("filename", str((src.parent / fn).resolve()))
    link = ET.Element("link", {"name": root})
    joint = ET.Element("joint", {"name": f"{root}_to_{old_root}", "type": "fixed"})
    ET.SubElement(joint, "parent", {"link": root})
    ET.SubElement(joint, "child", {"link": old_root})
    ET.SubElement(joint, "origin", {"xyz": "0 0 0", "rpy": f"0 0 {np.pi!r}"})
    rob.insert(0, link)
    rob.insert(1, joint)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst, encoding="unicode", xml_declaration=True)
    return dst


def _quat_matrix(q: Any) -> np.ndarray:
    """Gf.Quatf/d -> 3x3."""
    w, (x, y, z) = float(q.GetReal()), (float(v) for v in q.GetImaginary())
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def usd_joint_fk(stage: Usd.Stage, root: str, values: dict[str, float], by_path: bool = False
                 ) -> dict[str, np.ndarray]:
    """World poses of the bodies of an imported articulation, from its UsdPhysics joints at the given joint values
    (rad, by URDF joint name or the prim name the importer made of it, e.g. '-' -> '_'; missing = 0). Bodies
    without a parent body take their authored pose.

    world_T_body1 = world_T_body0 @ (localPos0, localRot0) @ Rot(axis, q) @ inv((localPos1, localRot1)).
    Returns body prim name (or path, by_path) -> 4x4 (names as the importer wrote them).
    """
    from pxr import UsdPhysics

    top = stage.GetPrimAtPath(root)
    if not top.IsValid():
        raise KeyError(root)
    values = {**{Tf.MakeValidIdentifier(k): v for k, v in values.items()}, **values}
    edges = []
    for prim in Usd.PrimRange(top):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        j = UsdPhysics.Joint(prim)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not b1 or not b0:
            continue  # the world joint: keep the authored root pose
        T0, T1 = np.eye(4), np.eye(4)
        for T, pos, rot in ((T0, j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()),
                            (T1, j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())):
            if pos is not None:
                T[:3, 3] = [float(v) for v in pos]
            if rot is not None:
                T[:3, :3] = _quat_matrix(rot)
        axis = None
        if prim.IsA(UsdPhysics.RevoluteJoint):
            axis = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()]
        edges.append((prim.GetName(), str(b0[0]), str(b1[0]), T0, T1, axis))
    children = {e[2] for e in edges}
    world: dict[str, np.ndarray] = {}
    for _name, p0, _p1, *_ in edges:
        if p0 not in children and p0 not in world:
            world[p0] = world_matrix(stage, p0)
    pending = list(edges)
    while pending:
        rest = []
        for name, p0, p1, T0, T1, axis in pending:
            if p0 not in world:
                rest.append((name, p0, p1, T0, T1, axis))
                continue
            Mq = np.eye(4)
            if axis is not None:
                Mq[:3, :3] = M.axis_angle(axis, float(values.get(name, 0.0)))
            world[p1] = world[p0] @ T0 @ Mq @ np.linalg.inv(T1)
        if len(rest) == len(pending):
            raise ValueError(f"joints not connected to a root: {[e[0] for e in rest]}")
        pending = rest
    if by_path:
        return world
    return {stage.GetPrimAtPath(p).GetName(): T for p, T in world.items()}


def find_prims_by_name(stage: Usd.Stage, root: str, names: set[str], rigid_bodies_first: bool = True
                       ) -> dict[str, str]:
    """name -> path of a prim under root with each name; rigid bodies (articulation links) win over other prims
    of the same name (an importer may also name geometry scopes after their links)."""
    from pxr import UsdPhysics

    out: dict[str, str] = {}
    body: dict[str, bool] = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        n = prim.GetName()
        if n not in names:
            continue
        is_body = rigid_bodies_first and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        if n not in out or (is_body and not body[n]):
            out[n], body[n] = str(prim.GetPath()), is_body
    return out
