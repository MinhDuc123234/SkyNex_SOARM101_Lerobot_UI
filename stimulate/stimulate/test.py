"""
SO-101 + black tray + 4 halogen lamps  (MuJoCo + Gymnasium)

What changed vs. the previous version (why the lamps were not in the tray):

1. The STL files were NOT centred.  The original black_tray.stl spans
   x,y = 18..238 mm (centre 128,128), so its *picture* was drawn 0.128 m away
   from its collision boxes, while the lamps (centred meshes) were placed at the
   intended spot -> only 1 lamp looked "inside" the tray.
   Now every STL is re-centred at load time (xy-centre = 0, bottom z = 0) and
   converted to metres, so it works with the ORIGINAL or the already-centred files.

2. The tray position was added twice: tray_pos (0.18, 0.24) + the <frame pos="0.22 0 0">
   stored inside halogen_tray_objects.xml.  The tray was therefore at x = 0.40 instead of 0.18.
   Now there is exactly one place that sets it: TRAY_CENTER_XY.

3. No more fragile XML flattening of halogen_tray_objects.xml / halogen_lamp_col*.stl.
   The tray dimensions are read from the tray mesh itself, and the lamp collision shapes
   (a stack of convex frustums that follow the lamp outline, narrow neck included) are
   generated from the lamp mesh.  Only these 2 STL files are needed:
        black_tray.stl
        halogen_lamp_50x50mm.stl   (or halogen_lamp.stl)

4. A self-check (python test.py --check) simulates the scene headless and tells you
   whether the 4 lamps really rest inside the tray.
"""
from __future__ import annotations

import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

# --------------------------------------------------------------------------------------
# Scene settings (metres, world frame; the SO-101 base is at the origin)
# --------------------------------------------------------------------------------------
TRAY_CENTER_XY = (0.18, 0.24)  # centre of the tray footprint.  Change ONLY here.
LAMP_PITCH = 0.060  # distance between lamp centres (2 x 2 grid). Lamp is 50 mm wide -> 0.050 = touching
# --- TRAY SIZE (manual control).  The tray is now auto-sized around the 4 lamps ---
TRAY_CLEARANCE = 0.008  # gap between the outermost lamp edge and the inner tray wall (m)
TRAY_WALL = 0.006  # wall thickness (m)
TRAY_FLOOR = 0.010  # floor thickness (m)
TRAY_HEIGHT = 0.025  # total tray height (m)
LAMP_MASS = 0.03  # kg
LAMP_COM_Z = 0.020146  # centre of mass height above the lamp rim (m)
LAMP_DIAG_INERTIA = (8.547e-06, 8.547e-06, 8.951e-06)  # kg m^2 for 30 g
FRICTION = "1 0.005 0.0001"
GEN_DIRNAME = "_generated_meshes"

TRAY_STL_NAMES = ["black_tray.stl"]
LAMP_STL_NAMES = ["halogen_lamp_50x50mm.stl", "halogen_lamp.stl"]


# --------------------------------------------------------------------------------------
# Gymnasium environment
# --------------------------------------------------------------------------------------
class SO101HalogenLeftEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    JOINT_NAMES = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]

    def __init__(self, xml_path: Path, render_mode: str | None = None, frame_skip: int = 4):
        super().__init__()
        self.render_mode = render_mode
        self.frame_skip = frame_skip

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.joint_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.JOINT_NAMES],
            dtype=int,
        )
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_ids = self.model.jnt_dofadr[self.joint_ids]

        low = self.model.jnt_range[self.joint_ids, 0].astype(np.float32)
        high = self.model.jnt_range[self.joint_ids, 1].astype(np.float32)
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)

        obs_dim = len(self.JOINT_NAMES) * 2
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._viewer = None
        self._renderer = None

    def _get_obs(self) -> np.ndarray:
        q = self.data.qpos[self.qpos_ids]
        qd = self.data.qvel[self.qvel_ids]
        return np.concatenate([q, qd]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qvel[self.qvel_ids] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        target = np.clip(action, self.action_space.low, self.action_space.high)
        n_act = min(len(self.JOINT_NAMES), self.model.nu)
        self.data.ctrl[:n_act] = target[:n_act]

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        return obs, 0.0, False, False, {}

    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer

                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
                self._viewer.cam.lookat[:] = [TRAY_CENTER_XY[0] * 0.6, TRAY_CENTER_XY[1] * 0.6, 0.05]
                self._viewer.cam.distance = 0.75
                self._viewer.cam.azimuth = 135.0
                self._viewer.cam.elevation = -30.0
            self._viewer.sync()
            return None
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        return None

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# --------------------------------------------------------------------------------------
# File discovery
# --------------------------------------------------------------------------------------
def locate_so101_dir(base_dir: Path, preferred: Path | None = None) -> Path:
    candidates: list[Path] = []
    if preferred is not None:
        candidates.extend([preferred, base_dir / preferred, base_dir / "assets" / preferred])
    candidates.extend([base_dir / "so101", base_dir / "assets" / "so101", base_dir])

    seen: set[Path] = set()
    for cand in candidates:
        resolved = cand.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / "so101_new_calib.urdf").exists():
            return resolved

    for hit in base_dir.rglob("so101_new_calib.urdf"):
        return hit.parent.resolve()

    raise FileNotFoundError(f"Could not find so101_new_calib.urdf under {base_dir}")


def _find_mesh_path(urdf_dir: Path, mesh_dir: Path, filename: str) -> Path | None:
    rel = Path(filename)
    for cand in [urdf_dir / rel, mesh_dir / rel, mesh_dir / rel.name, urdf_dir / "assets" / rel.name]:
        if cand.exists():
            return cand.resolve()
    for hit in urdf_dir.rglob(rel.name):
        if hit.is_file():
            return hit.resolve()
    return None


def find_stl(search_roots: list[Path], names: list[str]) -> Path:
    """First file called one of `names` under the given folders (generated meshes are ignored)."""
    for name in names:
        for root in search_roots:
            if not root.exists():
                continue
            for hit in sorted(root.rglob(name)):
                if GEN_DIRNAME in hit.parts:
                    continue
                if hit.is_file():
                    return hit.resolve()
    raise FileNotFoundError(f"Could not find any of {names} under {[str(r) for r in search_roots]}")


# --------------------------------------------------------------------------------------
# Tiny STL reader / writer (numpy only; binary and ASCII STL)
# --------------------------------------------------------------------------------------
_STL_DTYPE = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])  # 50 bytes


def read_stl(path: Path) -> np.ndarray:
    """Return triangles as float64 array (N, 3, 3)."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], "little")
        if 84 + _STL_DTYPE.itemsize * n == len(data):
            rec = np.frombuffer(data, dtype=_STL_DTYPE, count=n, offset=84)
            return rec["v"].astype(np.float64).copy()
    verts = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        parts = line.split()
        if parts and parts[0] == "vertex":
            verts.append([float(p) for p in parts[1:4]])
    if not verts or len(verts) % 3:
        raise ValueError(f"Cannot parse STL: {path}")
    return np.array(verts, dtype=np.float64).reshape(-1, 3, 3)


def write_stl(path: Path, tris: np.ndarray) -> None:
    tris = np.asarray(tris, dtype=np.float32).reshape(-1, 3, 3)
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = normal / np.where(length == 0, 1.0, length)
    rec = np.zeros(len(tris), dtype=_STL_DTYPE)
    rec["n"] = normal
    rec["v"] = tris
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\0" * 80)
        f.write(np.uint32(len(tris)).tobytes())
        f.write(rec.tobytes())


def load_centered_mesh_m(src: Path, dst: Path) -> np.ndarray:
    """
    Read an STL, convert to metres (mm files are detected automatically), move the
    xy bounding-box centre to the origin and the lowest point to z = 0.
    Writes the result to `dst` and returns the triangles (metres).
    Idempotent: an already centred file comes out unchanged.
    """
    tris = read_stl(src)
    pts = tris.reshape(-1, 3)
    extent = (pts.max(axis=0) - pts.min(axis=0)).max()
    if extent > 5.0:  # nothing real is > 5 m -> the file is in millimetres
        tris = tris * 1e-3
        pts = tris.reshape(-1, 3)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    shift = np.array([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])
    tris = tris + shift
    write_stl(dst, tris)
    return tris


# --------------------------------------------------------------------------------------
# Geometry derived from the meshes
# --------------------------------------------------------------------------------------
def fit_tray_mesh(tray_m: np.ndarray, inner_hx: float, inner_hy: float) -> np.ndarray:
    """Re-shape the simple 'box with pocket' tray mesh to a new size by remapping its
    distinct x / y / z levels (inner wall face, outer wall face, floor top, rim)."""
    t = tray_m.copy()
    for ax, inner in ((0, inner_hx), (1, inner_hy)):
        a = np.abs(t[:, :, ax])
        lv = np.unique(np.round(a, 5))  # [inner level, outer level]
        if len(lv) != 2:
            raise ValueError("Tray mesh is not a simple pocket box; cannot resize it")
        new = np.where(np.isclose(a, lv[0], atol=1e-5), inner, inner + TRAY_WALL)
        t[:, :, ax] = np.sign(t[:, :, ax]) * new
    zl = np.unique(np.round(t[:, :, 2], 5))  # [0, floor top, rim]
    if len(zl) != 3:
        raise ValueError("Tray mesh is not a simple pocket box; cannot resize it")
    z = t[:, :, 2]
    t[:, :, 2] = np.where(np.isclose(z, zl[1], atol=1e-5), TRAY_FLOOR,
                          np.where(np.isclose(z, zl[2], atol=1e-5), TRAY_HEIGHT, z))
    return t


def derive_tray_dims(tray_m: np.ndarray) -> dict:
    """Outer size / wall thickness / floor thickness read from the (centred) tray mesh."""
    v = tray_m.reshape(-1, 3)
    xs = np.unique(np.round(v[:, 0], 5))
    ys = np.unique(np.round(v[:, 1], 5))
    zs = np.unique(np.round(v[:, 2], 5))
    dims = {
        "half_x": float(xs[-1]),
        "half_y": float(ys[-1]),
        "height": float(zs[-1]),
        "wall_x": 0.010,
        "wall_y": 0.010,
        "floor": 0.010,
    }
    # a box with a rectangular pocket has 4 distinct x, 4 distinct y and 3 distinct z levels
    if len(xs) == 4 and len(ys) == 4 and len(zs) == 3:
        dims["wall_x"] = float(xs[1] - xs[0])
        dims["wall_y"] = float(ys[1] - ys[0])
        dims["floor"] = float(zs[1])
    else:
        print("[WARN] Tray mesh is not a simple pocket box; using default wall/floor = 10 mm")
    return dims


def _rdp(points: np.ndarray, tol: float) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification, returns indices to keep."""
    keep = np.zeros(len(points), dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = points[i], points[j]
        ab = b - a
        seg = points[i + 1 : j] - a
        norm = np.hypot(*ab)
        if norm > 0:
            dist = np.abs(seg[:, 0] * ab[1] - seg[:, 1] * ab[0]) / norm
        else:
            dist = np.hypot(seg[:, 0], seg[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > tol:
            idx = i + 1 + k
            keep[idx] = True
            stack += [(i, idx), (idx, j)]
    return np.flatnonzero(keep)


def lamp_outer_profile(lamp_m: np.ndarray, n_samples: int = 60, tol: float = 0.0005):
    """Outer radius r(z) of the lamp (a body of revolution), simplified to few points."""
    height = lamp_m[:, :, 2].max()
    zs = np.linspace(0.0, height, n_samples)
    a = lamp_m[:, [0, 1, 2], :].reshape(-1, 3)
    b = lamp_m[:, [1, 2, 0], :].reshape(-1, 3)
    radii = []
    for z in zs:
        lo, hi = np.minimum(a[:, 2], b[:, 2]), np.maximum(a[:, 2], b[:, 2])
        hit = (lo <= z) & (hi >= z)
        flat = hit & (np.abs(a[:, 2] - b[:, 2]) < 1e-12)
        slope = hit & ~flat
        pts = []
        if slope.any():
            t = (z - a[slope, 2]) / (b[slope, 2] - a[slope, 2])
            pts.append(a[slope, :2] + t[:, None] * (b[slope, :2] - a[slope, :2]))
        if flat.any():
            pts.append(a[flat, :2])
            pts.append(b[flat, :2])
        radii.append(np.hypot(*np.vstack(pts).T).max() if pts else 0.0)
    prof = np.column_stack([np.maximum(radii, 1e-4), zs])  # (r, z)
    keep = _rdp(prof, tol)
    return prof[keep]


def frustum_tris(r0: float, z0: float, r1: float, z1: float, n: int = 28) -> np.ndarray:
    """Closed convex truncated cone (outward facing triangles)."""
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    b = np.column_stack([r0 * np.cos(th), r0 * np.sin(th), np.full(n, z0)])
    t = np.column_stack([r1 * np.cos(th), r1 * np.sin(th), np.full(n, z1)])
    cb, ct = np.array([0, 0, z0]), np.array([0, 0, z1])
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris.append([b[i], b[j], t[j]])
        tris.append([b[i], t[j], t[i]])
        tris.append([ct, t[i], t[j]])
        tris.append([cb, b[j], b[i]])
    return np.array(tris)


# --------------------------------------------------------------------------------------
# MJCF snippets for tray + lamps
# --------------------------------------------------------------------------------------
def _f(x: float) -> str:
    return f"{x:.6f}"


def _tray_xml(cx: float, cy: float, d: dict) -> str:
    hx, hy, fl, h = d["half_x"], d["half_y"], d["floor"], d["height"]
    wx, wy = d["wall_x"], d["wall_y"]
    hz = (h - fl) / 2.0
    zc = fl + hz
    col = f'group="3" friction="{FRICTION}" rgba="0.2 0.2 0.2 0.3"'
    return f"""
    <body name="black_tray" pos="{_f(cx)} {_f(cy)} 0">
      <geom name="tray_visual" type="mesh" mesh="black_tray" material="tray_black"
            contype="0" conaffinity="0" group="2"/>
      <geom name="tray_floor"   type="box" size="{_f(hx)} {_f(hy)} {_f(fl / 2)}" pos="0 0 {_f(fl / 2)}" {col}/>
      <geom name="tray_wall_xn" type="box" size="{_f(wx / 2)} {_f(hy)} {_f(hz)}" pos="{_f(-(hx - wx / 2))} 0 {_f(zc)}" {col}/>
      <geom name="tray_wall_xp" type="box" size="{_f(wx / 2)} {_f(hy)} {_f(hz)}" pos="{_f(hx - wx / 2)} 0 {_f(zc)}" {col}/>
      <geom name="tray_wall_yn" type="box" size="{_f(hx - wx)} {_f(wy / 2)} {_f(hz)}" pos="0 {_f(-(hy - wy / 2))} {_f(zc)}" {col}/>
      <geom name="tray_wall_yp" type="box" size="{_f(hx - wx)} {_f(wy / 2)} {_f(hz)}" pos="0 {_f(hy - wy / 2)} {_f(zc)}" {col}/>
    </body>"""


def _lamp_xml(idx: int, pos: tuple[float, float, float], n_col: int) -> str:
    col = f'group="3" mass="0" friction="{FRICTION}" rgba="0.8 0.8 0.8 0.3"'
    cols = "\n".join(
        f'      <geom name="halogen_{idx}_col{k}" type="mesh" mesh="lamp_col{k}" {col}/>'
        for k in range(n_col)
    )
    di = " ".join(f"{x:.4e}" for x in LAMP_DIAG_INERTIA)
    return f"""
    <body name="halogen_{idx}" pos="{_f(pos[0])} {_f(pos[1])} {_f(pos[2])}">
      <joint name="halogen_{idx}_joint" type="free" damping="0"/>
      <inertial pos="0 0 {LAMP_COM_Z}" mass="{LAMP_MASS}" diaginertia="{di}"/>
      <geom name="halogen_{idx}_visual" type="mesh" mesh="halogen_lamp" material="halogen_grey"
            contype="0" conaffinity="0" group="2" mass="0"/>
{cols}
    </body>"""


def build_tray_and_lamps(so101_dir: Path, tray_center_xy: tuple[float, float]):
    """Generate centred meshes + MJCF strings (assets, bodies) for the tray and 4 lamps."""
    roots = [so101_dir, Path(__file__).resolve().parent]
    tray_src = find_stl(roots, TRAY_STL_NAMES)
    lamp_src = find_stl(roots, LAMP_STL_NAMES)

    gen = so101_dir / GEN_DIRNAME
    tray_dst, lamp_dst = gen / "black_tray.stl", gen / "halogen_lamp.stl"
    tray_m = load_centered_mesh_m(tray_src, tray_dst)
    lamp_m = load_centered_mesh_m(lamp_src, lamp_dst)
    profile = lamp_outer_profile(lamp_m)  # rows: (r, z)

    # shrink the tray so it fits closely around the 2 x 2 lamps
    inner_half = LAMP_PITCH / 2.0 + float(profile[:, 0].max()) + TRAY_CLEARANCE
    tray_m = fit_tray_mesh(tray_m, inner_half, inner_half)
    write_stl(tray_dst, tray_m)
    tray = derive_tray_dims(tray_m)
    n_col = len(profile) - 1
    col_files = []
    for k in range(n_col):
        (r0, z0), (r1, z1) = profile[k], profile[k + 1]
        path = gen / f"lamp_col{k}.stl"
        write_stl(path, frustum_tris(r0, z0, r1, z1))
        col_files.append(path)

    cx, cy = tray_center_xy
    z0 = tray["floor"] + 0.0002  # lamp rim sits on the tray floor (0.2 mm gap)
    offsets = [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)]
    lamp_pos = [(cx + ox * LAMP_PITCH, cy + oy * LAMP_PITCH, z0) for ox, oy in offsets]

    assets = [
        '<material name="tray_black" rgba="0.05 0.05 0.06 1" specular="0.15" shininess="0.2"/>',
        '<material name="halogen_grey" rgba="0.80 0.81 0.80 1" specular="0.5" shininess="0.4"/>',
        f'<mesh name="black_tray" file="{tray_dst.as_posix()}"/>',
        f'<mesh name="halogen_lamp" file="{lamp_dst.as_posix()}"/>',
    ] + [f'<mesh name="lamp_col{k}" file="{p.as_posix()}"/>' for k, p in enumerate(col_files)]

    bodies = _tray_xml(cx, cy, tray) + "".join(
        _lamp_xml(i + 1, p, n_col) for i, p in enumerate(lamp_pos)
    )
    info = {
        "tray_center": (cx, cy),
        "tray": tray,
        "lamp_height": float(lamp_m[:, :, 2].max()),
        "lamp_radius": float(profile[:, 0].max()),
        "lamp_positions": lamp_pos,
        "tray_src": tray_src,
        "lamp_src": lamp_src,
        "n_col": n_col,
    }
    return "\n    ".join(assets), bodies, info


# --------------------------------------------------------------------------------------
# Arm (URDF) + scene assembly
# --------------------------------------------------------------------------------------
def _strip_default_attrs(elem: ET.Element) -> None:
    for node in elem.iter():
        if "class" in node.attrib:
            del node.attrib["class"]


def build_combined_scene_xml(
    so101_dir: Path, tray_center_xy: tuple[float, float] = TRAY_CENTER_XY
) -> tuple[Path, dict]:
    urdf_path = so101_dir / "so101_new_calib.urdf"
    arm_mesh_dir = so101_dir / "assets" if (so101_dir / "assets").exists() else so101_dir

    urdf_spec = mujoco.MjSpec.from_file(str(urdf_path.resolve()))
    for mesh in urdf_spec.meshes:
        found = _find_mesh_path(so101_dir, arm_mesh_dir, mesh.file)
        if found is not None:
            mesh.file = str(found)

    joint_gains = {
        "shoulder_pan": (18.0, 2.5),
        "shoulder_lift": (18.0, 2.5),
        "elbow_flex": (16.0, 2.2),
        "wrist_flex": (12.0, 1.8),
        "wrist_roll": (10.0, 1.5),
        "gripper": (10.0, 1.5),
    }
    for jname, (kp, kv) in joint_gains.items():
        act = urdf_spec.add_actuator(name=f"act_{jname}", target=jname)
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = kp
        act.biasprm[0] = 0.0
        act.biasprm[1] = -kp
        act.biasprm[2] = -kv

    urdf_mjcf_path = so101_dir / "_so101_arm_only.xml"
    _ = urdf_spec.compile()
    urdf_mjcf_path.write_text(urdf_spec.to_xml(), encoding="utf-8")

    arm_root = ET.fromstring(urdf_mjcf_path.read_text(encoding="utf-8"))
    arm_asset = arm_root.find("asset")
    arm_worldbody = arm_root.find("worldbody")
    arm_actuator = arm_root.find("actuator")
    for elem in (arm_asset, arm_worldbody, arm_actuator):
        if elem is not None:
            _strip_default_attrs(elem)

    def _join(parent):
        return "\n".join(ET.tostring(c, encoding="unicode") for c in list(parent)) if parent is not None else ""

    arm_assets_str = _join(arm_asset)
    arm_bodies_str = _join(arm_worldbody)
    arm_actuators_str = _join(arm_actuator)

    tray_assets, tray_bodies, info = build_tray_and_lamps(so101_dir, tray_center_xy)
    cx, cy = tray_center_xy

    merged_xml = so101_dir / "_merged_so101_halogen_left.xml"
    final_xml = f"""<mujoco model="so101_halogen_left_scene">
  <compiler angle="radian" meshdir="{arm_mesh_dir.as_posix()}" autolimits="true"/>
  <option timestep="0.002" cone="elliptic" impratio="10"/>

  <statistic center="{cx * 0.6:.3f} {cy * 0.6:.3f} 0.07" extent="0.6"/>

  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <global azimuth="135" elevation="-30"/>
  </visual>

  <default>
    <joint damping="0.35"/>
  </default>

  <asset>
    {arm_assets_str}
    {tray_assets}
  </asset>

  <worldbody>
    <light pos="0.2 0.2 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" rgba="0.22 0.25 0.30 1"/>

    {arm_bodies_str}

    {tray_bodies}
  </worldbody>

  <actuator>
    {arm_actuators_str}
  </actuator>
</mujoco>
"""
    merged_xml.write_text(final_xml, encoding="utf-8")
    return merged_xml, info


# --------------------------------------------------------------------------------------
# Self-check: are the 4 lamps really resting inside the tray?
# --------------------------------------------------------------------------------------
def check_lamps_in_tray(xml_path: Path, info: dict, seconds: float = 2.0) -> bool:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    n_act = model.nu
    for _ in range(int(seconds / model.opt.timestep)):
        data.ctrl[:n_act] = 0.0
        mujoco.mj_step(model, data)

    cx, cy = info["tray_center"]
    t = info["tray"]
    in_x = t["half_x"] - t["wall_x"]
    in_y = t["half_y"] - t["wall_y"]
    r = info["lamp_radius"]
    floor_top = t["floor"]

    ok_all = True
    print(
        f"[CHECK] tray centre=({cx:.3f}, {cy:.3f})  inner area = {2 * in_x * 1000:.0f} x {2 * in_y * 1000:.0f} mm, "
        f"floor top z = {floor_top * 1000:.1f} mm"
    )
    for i in range(1, 5):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"halogen_{i}")
        p = data.xpos[bid]
        upright = data.xmat[bid][8]  # z component of the body's z axis
        inside_xy = abs(p[0] - cx) <= in_x - r and abs(p[1] - cy) <= in_y - r
        on_floor = floor_top - 0.002 <= p[2] <= floor_top + 0.004
        ok = bool(inside_xy and on_floor and upright > 0.98)
        ok_all &= ok
        print(
            f"[CHECK] halogen_{i}: pos=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.4f})  "
            f"inside={inside_xy}  on_floor={on_floor}  upright={upright:.3f}  -> {'OK' if ok else 'FAIL'}"
        )
    print("[CHECK] RESULT:", "all 4 lamps are inside the tray" if ok_all else "PROBLEM")
    return ok_all


# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="headless self-check, no viewer")
    parser.add_argument("--tray-x", type=float, default=TRAY_CENTER_XY[0])
    parser.add_argument("--tray-y", type=float, default=TRAY_CENTER_XY[1])
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    so101_dir = locate_so101_dir(script_dir, preferred=Path("so101"))
    print(f"[INFO] Using SO-101 directory: {so101_dir}")

    xml_path, info = build_combined_scene_xml(so101_dir, (args.tray_x, args.tray_y))
    print(f"[INFO] Built combined scene: {xml_path}")
    print(f"[INFO] Tray mesh : {info['tray_src']}")
    print(f"[INFO] Lamp mesh : {info['lamp_src']}  (collision = {info['n_col']} frustums)")

    ok = check_lamps_in_tray(xml_path, info)
    if args.check:
        raise SystemExit(0 if ok else 1)

    env = SO101HalogenLeftEnv(xml_path=xml_path, render_mode="human", frame_skip=4)
    obs, _ = env.reset()

    hold_action = obs[: len(env.JOINT_NAMES)].copy()

    try:
        for _ in range(5000):
            obs, reward, terminated, truncated, _ = env.step(hold_action)
            env.render()
            time.sleep(0.01)
            if terminated or truncated:
                obs, _ = env.reset()
                hold_action = obs[: len(env.JOINT_NAMES)].copy()
    finally:
        env.close()