"""CPU preview renderer of the twin: the arm, the 2F-140, the table, the bins and the blocks, seen by cam2 (fisheye, as
calibrated in cam2.json) or cam1 (cell.yaml's rough UNCALIBRATED guess). Good enough to check the geometry against
real images and to preview episodes; Isaac Sim (sim/isaac/) makes the training-grade images.

    from sim.render_local import LocalRenderer
    r = LocalRenderer(cfg)
    rgb = r.render(scene, q, cam="cam2", size=(640, 480), gripper=0.0)   # HxWx3 uint8, RGB
    lab = r.render_labels(scene, q, "cam2", (640, 480))                 # HxW uint8, see LABELS

Backend: pyrender over OpenGL through EGL (PYOPENGL_PLATFORM=egl). On this WSL2 laptop that is Mesa's llvmpipe (a
CPU rasteriser); on a GPU box the same code uses the GPU's EGL. Fisheye: OpenGL only does pinhole cameras, and cam2
sees up to ~85 deg off its axis, so each image is made from up to 5 pinhole views (a cube map around the optical axis:
front, left, right, up, down, each 90 deg wide and cropped to the part the lens sees), then warped with cv2.remap
through the lens model: every output pixel's ray comes from CameraModel.unproject (OpenCV's cv2.fisheye model, D =
k1..k4; tests check it against cv2.fisheye.projectPoints), so the image is cam2.json's fisheye at the requested size.

Shading: physically based (pyrender's metallic-roughness), ambient plus the scene's key lights, no shadows. The lights
are normalised so a white horizontal surface gets ``camera.exposure_scale`` (0.7-1.6): the white table saturates in
about half the scenes, as the real over-exposed cam2 does. White balance scales the light colours; gain noise and
GigE-like torn rows are added afterwards (``post=True``). Colours in cell.yaml are sRGB and converted to linear.

cam1: from cameras.cam1 (look_from / look_at, K, D), rendered upside down as the real camera delivers it (the
LeRobot writer turns it upright). If cam1 is disabled, ``render(.., cam="cam1")`` returns a mid-grey frame (128).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")  # headless OpenGL; must be set before OpenGL is imported

import cv2  # noqa: E402
import numpy as np  # noqa: E402

if not hasattr(np, "infty"):  # pyrender 0.1.45 still uses np.infty (removed in numpy 2)
    np.infty = np.inf  # type: ignore[attr-defined]

import pyrender  # noqa: E402
import trimesh  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.twin import model as M  # noqa: E402
from sim.twin import scene as S  # noqa: E402

# label ids of render_labels(); a block is BLOCK_LABEL0 + its id
LABELS = {"background": 0, "floor": 1, "table": 2, "arm": 3, "gripper": 4, "camera": 5, "source": 6, "kit": 7,
          "reject": 8, "fingertips": 9}   # fingertips: our pink fingers and their aluminium blocks (not the dark 2F-140)
BLOCK_LABEL0 = 16
LINK_LABEL0 = 100  # render_labels(per_link=True): robot link i of LocalRenderer.robot_links
GREY = 128  # a disabled camera's frame

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenCV optical frame -> OpenGL camera frame (y up, looking along -z)


def _rx(a: float) -> np.ndarray:
    return M.axis_angle((1, 0, 0), a)


def _ry(a: float) -> np.ndarray:
    return M.axis_angle((0, 1, 0), a)


# cube faces around the optical axis: rotation camera <- face (each face is an OpenCV pinhole looking along its z)
FACES = (("front", np.eye(3)), ("right", _ry(np.pi / 2)), ("left", _ry(-np.pi / 2)), ("down", _rx(-np.pi / 2)),
         ("up", _rx(np.pi / 2)))
MAX_THETA = np.radians(120.0)  # rays further off-axis than this are left black (no lens here sees that far)


def srgb_to_linear(c: Any) -> np.ndarray:
    """sRGB 0..1 -> linear (pyrender's base colours are linear; it outputs ~gamma 2.2)."""
    c = np.clip(np.asarray(c, float), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _material(rgb: Any, roughness: float = 0.7, metallic: float = 0.0, alpha: float = 1.0
              ) -> pyrender.MetallicRoughnessMaterial:
    lin = srgb_to_linear(rgb[:3])
    return pyrender.MetallicRoughnessMaterial(baseColorFactor=[*lin, alpha], metallicFactor=metallic,
                                              roughnessFactor=roughness, doubleSided=True)


# ----------------------------------------------------------------------------------------------- fisheye rig


class CubeRig:
    """How to make one fisheye image (a CameraModel at its size) from up to 5 cropped pinhole views."""

    def __init__(self, cam: M.CameraModel, supersample: float = 1.25) -> None:
        self.cam = cam
        h, w = cam.height, cam.width
        rays = cam.rays()  # (h, w, 3), optical frame, unit
        theta = np.arccos(np.clip(rays[..., 2], -1.0, 1.0))
        ok = theta < min(cam.max_theta(), MAX_THETA)
        f_face = supersample * max(cam.K[0, 0], cam.K[1, 1])
        n_face = 2 * int(np.ceil(f_face)) + 4
        c_face = (n_face - 1) / 2.0
        local = np.stack([rays @ R for _, R in FACES])  # (5, h, w, 3): each ray in each face's frame
        choice = np.argmax(local[..., 2], axis=0)
        self.faces: list[dict] = []
        map_x = np.full((h, w), -10.0, np.float32)  # outside the atlas: black
        map_y = np.full((h, w), -10.0, np.float32)
        x_off = 0
        for k, (name, R) in enumerate(FACES):
            sel = ok & (choice == k)
            if not sel.any():
                continue
            d = local[k][sel]
            u = f_face * d[:, 0] / d[:, 2] + c_face
            v = f_face * d[:, 1] / d[:, 2] + c_face
            u0 = max(int(np.floor(u.min())) - 2, 0)
            u1 = min(int(np.ceil(u.max())) + 2, n_face - 1)
            v0 = max(int(np.floor(v.min())) - 2, 0)
            v1 = min(int(np.ceil(v.max())) + 2, n_face - 1)
            fw, fh = u1 - u0 + 1, v1 - v0 + 1
            self.faces.append({"name": name, "R": R, "f": f_face, "cx": c_face - u0, "cy": c_face - v0,
                               "w": fw, "h": fh, "x_off": x_off})
            map_x[sel] = (u - u0 + x_off).astype(np.float32)
            map_y[sel] = (v - v0).astype(np.float32)
            x_off += fw + 4  # a gap so bilinear sampling never mixes two faces
        self.atlas_size = (x_off, max(f["h"] for f in self.faces))
        self.map_x, self.map_y = map_x, map_y
        self.valid = ok

    def remap(self, atlas: np.ndarray, nearest: bool = False) -> np.ndarray:
        """The fisheye image from the atlas of face views."""
        return cv2.remap(atlas, self.map_x, self.map_y, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ----------------------------------------------------------------------------------------------- meshes


def _dae_or_stl(path: Path) -> list[trimesh.Trimesh]:
    """A visual mesh file as trimeshes in the file's frame, each with its own colour in visual.face_colors."""
    loaded = trimesh.load(path)
    if isinstance(loaded, trimesh.Scene):
        out = []
        for node in loaded.graph.nodes_geometry:
            T, gname = loaded.graph[node]
            g = loaded.geometry[gname].copy()
            g.apply_transform(T)
            out.append(g)
        return out
    return [loaded]


def _mesh_colour(m: trimesh.Trimesh) -> tuple[float, ...] | None:
    """A mesh's own single colour (sRGB 0..1), if it has one."""
    mat = getattr(m.visual, "material", None)
    if mat is not None and getattr(mat, "baseColorFactor", None) is not None:
        return tuple(np.asarray(mat.baseColorFactor[:3], float) / 255.0)
    if mat is not None and getattr(mat, "diffuse", None) is not None:
        return tuple(np.asarray(mat.diffuse[:3], float) / 255.0)
    return None


def _pr_mesh(meshes: list[tuple[trimesh.Trimesh, Any]], smooth: bool, roughness: float = 0.7,
             metallic: float = 0.0) -> pyrender.Mesh:
    """One pyrender Mesh with a primitive per (trimesh, rgb)."""
    prims = []
    for m, rgb in meshes:
        pm = pyrender.Mesh.from_trimesh(m, material=_material(rgb, roughness, metallic), smooth=smooth)
        prims += pm.primitives
    return pyrender.Mesh(prims)


# ----------------------------------------------------------------------------------------------- renderer


class LocalRenderer:
    """Offscreen renderer of the cell (see the module docstring). One per process; not thread safe."""

    def __init__(self, cfg: dict | None = None, supersample: float = 1.25, znear: float = 0.004,
                 zfar: float = 12.0) -> None:
        self.cfg = cfg if cfg is not None else M.load_config()
        self.robot = M.Ur12e(self.cfg)
        self.supersample, self.znear, self.zfar = supersample, znear, zfar
        room = self.cfg.get("room") or {}
        self.room = {"floor_z": float(room.get("floor_z", float(self.cfg["table"]["top_z"]) - 0.74)),
                     "floor_rgb": room.get("floor_rgb", [0.80, 0.74, 0.62]),
                     "background_rgb": room.get("background_rgb", [0.85, 0.85, 0.83])}
        self.pr = pyrender.Scene(ambient_light=np.zeros(3), bg_color=[*srgb_to_linear(self.room["background_rgb"]),
                                                                       1.0])
        self.renderer = pyrender.OffscreenRenderer(64, 64)
        self.cam_node = self.pr.add(pyrender.IntrinsicsCamera(100, 100, 32, 32, znear, zfar), pose=np.eye(4))
        self._rigs: dict[tuple, CubeRig] = {}
        self._labels: dict[pyrender.Node, int] = {}
        self._light_nodes: list[pyrender.Node] = []
        self._static_nodes: list[pyrender.Node] = []
        self._scene: S.SceneSpec | None = None
        self._lights_key: Any = None
        self._robot_nodes: list[tuple[str, np.ndarray, pyrender.Node, str]] = []
        self._add_robot()
        floor = trimesh.creation.box((8.0, 8.0, 0.02))
        floor.apply_translation([0.0, 0.0, self.room["floor_z"] - 0.01])
        node = self.pr.add(_pr_mesh([(floor, self.room["floor_rgb"])], smooth=False, roughness=0.9))
        self._labels[node] = LABELS["floor"]

    # ------------------------------------------------------------------ building

    def _add_robot(self) -> None:
        """A node per URDF visual (arm links, gripper links, the cam2 housing), posed per render."""
        _, visuals = M.parse_urdf()
        cache: dict[Path, list[trimesh.Trimesh]] = {}
        for v in visuals:
            gripper = "robotiq" in str(v.mesh) or v.link.endswith("finger_pad") or v.link == "gripper"
            label = LABELS["camera"] if v.link.endswith("_optical") else LABELS["gripper" if gripper else "arm"]
            if v.link.endswith(M.PINK_LINKS):
                gripper, label = True, LABELS["fingertips"]
            if v.kind == "mesh":
                if v.mesh not in cache:
                    cache[v.mesh] = _dae_or_stl(v.mesh)
                parts = []
                for m in cache[v.mesh]:
                    m = m.copy()
                    if v.scale != (1.0, 1.0, 1.0):
                        m.apply_scale(v.scale)
                    own = _mesh_colour(m) if v.rgba is None else None
                    parts.append((m, v.rgba if v.rgba is not None else (own or (0.7, 0.7, 0.7))))
                smooth = v.mesh.suffix.lower() == ".dae"
                mesh = _pr_mesh(parts, smooth=smooth, roughness=0.5 if not gripper else 0.6)
            elif v.kind == "box":
                mesh = _pr_mesh([(trimesh.creation.box(v.size), v.rgba or (0.5, 0.5, 0.5))], smooth=False)
            elif v.kind == "cylinder":
                mesh = _pr_mesh([(trimesh.creation.cylinder(v.size[0], v.size[1], sections=32),
                                  v.rgba or (0.2, 0.2, 0.2))], smooth=False)
            else:
                continue
            node = self.pr.add(mesh)
            self._robot_nodes.append((v.link, v.origin, node, v.link))
            self._labels[node] = label
        self.robot_links = list(dict.fromkeys(link for link, _, _, _ in self._robot_nodes))

    def _set_scene(self, scene: S.SceneSpec) -> None:
        """Rebuild the table, bins and blocks when the scene changes."""
        if scene is self._scene:
            return
        for n in self._static_nodes:
            self.pr.remove_node(n)
            self._labels.pop(n, None)
        self._static_nodes = []
        t = scene.table
        n = self.pr.add(_pr_mesh([(S.table_mesh(t), t.get("rgb", (0.93, 0.93, 0.92)))], smooth=False,
                                 roughness=0.6))
        self._static_nodes.append(n)
        self._labels[n] = LABELS["table"]
        for b in scene.bins:
            n = self.pr.add(_pr_mesh([(S.bin_mesh(b, float(t["top_z"])), b["rgb"])], smooth=False, roughness=0.55))
            self._static_nodes.append(n)
            self._labels[n] = LABELS.get(b["role"], LABELS["source"])
        for blk in scene.blocks:
            parts = S.block_meshes(self.cfg, blk)
            plastic = [m for name, m, _ in parts if name == "housing"]
            metal = [m for name, m, _ in parts if name != "housing"]
            prims = []
            if plastic:
                prims.append((trimesh.util.concatenate(plastic), parts[0][2]))
            if metal:
                prims.append((trimesh.util.concatenate(metal), next(c for nm, _, c in parts if nm != "housing")))
            n = self.pr.add(_pr_mesh(prims, smooth=False, roughness=0.45))
            self._static_nodes.append(n)
            self._labels[n] = BLOCK_LABEL0 + int(blk.id)
        self._scene = scene
        self._lights_key = None

    def _set_lights(self, scene: S.SceneSpec) -> None:
        """Ambient + directional key lights, normalised so a white horizontal surface gets exposure_scale."""
        cam = scene.camera or {}
        key = (id(scene), cam.get("exposure_scale"), tuple(cam.get("white_balance", (1, 1, 1))))
        if key == self._lights_key:
            return
        for n in self._light_nodes:
            self.pr.remove_node(n)
        self._light_nodes = []
        L = scene.lights or {"ambient": 0.5, "keys": []}
        keys = L.get("keys", [])
        horiz = float(L.get("ambient", 0.5)) + sum(k["intensity"] * max(k["direction"][2], 0.0) for k in keys)
        gain = float(cam.get("exposure_scale", 1.0)) / max(horiz, 1e-6)
        wb = np.asarray(cam.get("white_balance", (1.0, 1.0, 1.0)), float)
        self.pr.ambient_light = float(L.get("ambient", 0.5)) * gain * wb
        for k in keys:
            d = np.asarray(k["direction"], float)
            d /= np.linalg.norm(d)
            # pyrender's directional light shines along its node's -z: z = towards the light
            z = d
            x = np.cross([0.0, 0.0, 1.0], z) if abs(z[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
            x /= np.linalg.norm(x)
            T = np.eye(4)
            T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
            colour = np.asarray(k.get("rgb", (1, 1, 1)), float) * wb
            # pyrender's diffuse term is base / pi * intensity: pi * I gives I on a white surface facing the light
            light = pyrender.DirectionalLight(color=np.clip(colour, 0, None), intensity=np.pi * k["intensity"] * gain)
            self._light_nodes.append(self.pr.add(light, pose=T))
        self._lights_key = key

    def _pose_robot(self, q: Any, gripper: float, hide_camera: bool) -> None:
        lp = self.robot.link_poses(q, gripper)
        for link, origin, node, _ in self._robot_nodes:
            self.pr.set_pose(node, lp[link] @ origin)
            if node.mesh is not None:
                node.mesh.is_visible = not (hide_camera and self._labels[node] == LABELS["camera"])

    def rig(self, cam: str, size: tuple[int, int]) -> CubeRig:
        """The cube rig of a camera at an image size (cached)."""
        key = (cam, int(size[0]), int(size[1]))
        if key not in self._rigs:
            model = M.CameraModel.from_config(self.cfg, cam)
            self._rigs[key] = CubeRig(model.scaled(int(size[0]), int(size[1])), self.supersample)
        return self._rigs[key]

    def camera_enabled(self, cam: str) -> bool:
        cc = (self.cfg.get("cameras") or {}).get(cam) or {}
        return bool(cc.get("enabled", True))

    # ------------------------------------------------------------------ rendering

    def _render_atlas(self, base_T_cam: np.ndarray, rig: CubeRig, seg: bool) -> np.ndarray:
        w, h = rig.atlas_size
        atlas = np.zeros((h, w, 3), np.uint8)
        camera = self.cam_node.camera
        flags = pyrender.RenderFlags.SKIP_CULL_FACES
        seg_map = None
        if seg:
            flags |= pyrender.RenderFlags.SEG
            seg_map = {n: (lab, lab, lab) for n, lab in self._labels.items()}
        for f in rig.faces:
            Rf = np.eye(4)
            Rf[:3, :3] = f["R"]
            self.pr.set_pose(self.cam_node, base_T_cam @ Rf @ CV_TO_GL)
            camera.fx = camera.fy = f["f"]
            camera.cx, camera.cy = f["cx"] + 0.5, f["cy"] + 0.5  # pyrender's pixel centres are at +0.5
            self.renderer.viewport_width, self.renderer.viewport_height = f["w"], f["h"]
            if seg:
                img, _ = self.renderer.render(self.pr, flags=flags, seg_node_map=seg_map)
            else:
                img, _ = self.renderer.render(self.pr, flags=flags)
            atlas[:f["h"], f["x_off"]:f["x_off"] + f["w"]] = img[..., :3]
        return atlas

    def render(self, scene: S.SceneSpec, q: Any, cam: str = "cam2", size: tuple[int, int] = (640, 480),
               gripper: float | None = None, rng: np.random.Generator | None = None, post: bool = True
               ) -> np.ndarray:
        """(h, w, 3) uint8 RGB image of camera ``cam`` with the arm at joints q (rad) and the gripper at ``gripper``
        (0 open .. 1 closed; default episode.gripper). post: add the scene's gain noise and torn rows (rng: their
        randomness; None = a fixed seed). A disabled camera gives a mid-grey frame."""
        w, h = int(size[0]), int(size[1])
        if not self.camera_enabled(cam):
            return np.full((h, w, 3), GREY, np.uint8)
        g = float((self.cfg.get("episode") or {}).get("gripper", 0.0)) if gripper is None else float(gripper)
        self._set_scene(scene)
        self._set_lights(scene)
        self._pose_robot(q, g, hide_camera=(cam in self.robot.tool0_T_camera))
        rig = self.rig(cam, (w, h))
        img = rig.remap(self._render_atlas(self.robot.camera_pose(q, cam), rig, seg=False))
        if post:
            img = self.postprocess(img, scene, rng)
        return img

    def render_labels(self, scene: S.SceneSpec, q: Any, cam: str = "cam2", size: tuple[int, int] = (640, 480),
                      gripper: float | None = None, per_link: bool = False) -> np.ndarray:
        """(h, w) uint8 label image: LABELS ids, blocks BLOCK_LABEL0 + id, 0 where nothing (or outside the lens).
        per_link: each robot link gets its own id instead, LINK_LABEL0 + its index in ``self.robot_links``."""
        w, h = int(size[0]), int(size[1])
        g = float((self.cfg.get("episode") or {}).get("gripper", 0.0)) if gripper is None else float(gripper)
        self._set_scene(scene)
        self._pose_robot(q, g, hide_camera=(cam in self.robot.tool0_T_camera))
        rig = self.rig(cam, (w, h))
        saved = dict(self._labels)
        if per_link:
            for link, _, node, _ in self._robot_nodes:
                self._labels[node] = LINK_LABEL0 + self.robot_links.index(link)
        try:
            atlas = self._render_atlas(self.robot.camera_pose(q, cam), rig, seg=True)
        finally:
            self._labels = saved
        return rig.remap(atlas, nearest=True)[..., 0]

    @staticmethod
    def postprocess(img: np.ndarray, scene: S.SceneSpec, rng: np.random.Generator | None = None) -> np.ndarray:
        """Gain noise (camera.gain_noise_std of full scale) and, if camera.torn_rows, GigE-like torn bands in about
        a quarter of the frames."""
        rng = rng if rng is not None else np.random.default_rng(0)
        cam = scene.camera or {}
        out = img.astype(np.float32)
        std = float(cam.get("gain_noise_std", 0.0))
        if std > 0:
            out += rng.normal(0.0, std * 255.0, out.shape).astype(np.float32)
        out = np.clip(out, 0, 255).astype(np.uint8)
        if cam.get("torn_rows") and rng.random() < 0.25:
            out = torn_bands(out, rng)
        return out

    def close(self) -> None:
        """Free the OpenGL context."""
        if self.renderer is not None:
            self.renderer.delete()
            self.renderer = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def torn_bands(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Thin horizontal lines across a band of the image, as cam2's GigE packet loss leaves them: each line a few rows
    of bright or shifted pixels from some column to the right edge."""
    out = img.copy()
    h, w = out.shape[:2]
    s = max(1, round(h / 768))
    top = int(rng.integers(0, int(h * 0.7)))
    for i in range(int(rng.integers(3, 9))):
        r = top + int(i * h * rng.uniform(0.012, 0.025))
        if r >= h:
            break
        t = int(rng.integers(1, 3)) * s
        x0 = int(rng.integers(0, w // 3))
        if rng.random() < 0.6:
            out[r:r + t, x0:] = rng.integers(200, 256, (1, 1, 3), dtype=np.uint8)
        else:
            out[r:r + t, x0:] = np.roll(img[r:r + t, x0:], int(rng.integers(-w // 4, w // 4)), axis=1)
    return out
