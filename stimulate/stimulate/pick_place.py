"""
SO-101 pick & place:  4 halogen lamps  -->  from the black tray (LEFT)  -->  into the brown 4-pocket tray (RIGHT).

Needs (same folder):  test.py  (the scene file)   so101/  (URDF + assets)
                      black_tray.stl   halogen_lamp.stl   halogen_4_pocket_tray.stl
Optional:             pip install fast-simplification   (lets the brown tray be drawn with its real mesh;
                      without it the tray is drawn from simple boxes)
                      lamp_glass.py   (same folder)     (glass-like halogen lamps, see --lamp-look)

    python pick_place.py            # open the viewer and watch
    python pick_place.py --check    # headless, prints a pass/fail report
    python pick_place.py --n 1      # only move 1 lamp
    python pick_place.py --lamp-look amber     # glass | amber | frost | solid   (default: glass)
    python pick_place.py --layout-only --tray-x 0.2 --tray-y 0.22 --zone-x 0.2 --zone-y -0.22
                                    # only check that both trays are inside the arm's working range
    python pick_place.py --measure-range   # re-measure the working range from the URDF (~1 min) -> workspace_range.json

How it works
------------
* The lamp positions are KNOWN (computed from TRAY_CENTER_XY / LAMP_PITCH in test.py),
  so there is no vision.
* The brown tray (halogen_4_pocket_tray.stl, 144.5 x 144.5 x 8 mm) has 4 round pockets: diameter 51 mm,
  4 mm deep, pitch 65 mm.  Pocket centres / radius / depth are READ FROM THE MESH, so the lamps (50 mm) sit in
  them with ~0.5 mm radial clearance.  The mesh is decimated for drawing (MuJoCo accepts max 200k STL faces,
  this file has 397k); the collision shape is built from boxes (floor + walls + 32-sided pocket rings).
* The lamps are drawn as glass (translucent dome + metal collar + translucent tube) by lamp_glass.py.  This is purely
  visual: the original lamp mesh stays in the model (invisible) so mass / inertia / collision / picking are unchanged.
* FK  : MuJoCo forward kinematics gives the world pose of the "pinch" site (the point
        between the two fingertips, on the wrist-roll axis).
* IK  : damped-least-squares on the 5 arm joints.  Target = pinch position (3) + gripper
        orientation (3).  The gripper points down, tilted TILT radians forward (needed to
        reach the far lamps), and the jaws close along the horizontal direction perpendicular to the arm plane.
* The lamp is grasped by its NECK (16.5 mm wide, 14 mm long); the closed gripper gap is 16 mm.
* Motion: joint-space PD position control + gravity feed-forward (otherwise the arm sags).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import mujoco
import numpy as np

try:  # glass-like lamps (optional: without the file everything works, the lamps just keep their old look)
    import lamp_glass
except ImportError:
    lamp_glass = None

# =======================================================================================
#  >>> MANUAL SETTINGS  (metres, world frame, robot base at the origin, +x forward, +y LEFT)
#      black tray + lamps : LEFT  (+y), set by TRAY_CENTER_XY in test.py  = (0.18, +0.24)
#      brown tray         : RIGHT (-y), set here
# =======================================================================================
PLACE_CENTER_XY = (0.18, -0.24)  # centre of the BROWN tray on the RIGHT of the robot  <<< change here (or --zone-x/--zone-y)
LAMP_LOOK = "glass" if lamp_glass is not None else "solid"  # glass | amber | frost | solid   (or --lamp-look); read by build_model()
# ---- WORKING RANGE of the arm (measured from the URDF by --measure-range, see measure_workspace) ----
# The reach is rotationally symmetric around the SHOULDER-PAN AXIS (x = 0.039 m, NOT the world origin), so it is a
# ring sector: r_min <= distance from the pan axis <= r_max, and |angle from +x| <= pan_deg  (pan joint = +-110 deg).
# A pick / place point is "inside" when the grasp pose AND the approach / lift-off points can be solved by IK.
WORKSPACE_FILE = Path(__file__).resolve().with_name("workspace_range.json")
WORKSPACE = {
    "r_min": 0.165,  # m  - closer than this the gripper cannot point (nearly) straight down            (red ring)
    "r_max": 0.360,  # m  - SAFE outer limit, reachable with the usual tilt (0.65 rad), 10 mm margin     (green ring)
    "r_abs_max": 0.390,  # m  - absolute limit, only with 0.8 rad tilt and no margin                          (yellow ring)
    "pan_deg": 100.0,  # deg - half opening angle of the sector (pan limit is 110 deg, 10 deg margin)
    "tilt": 0.65,
}
if WORKSPACE_FILE.exists():
    try:
        WORKSPACE.update(json.loads(WORKSPACE_FILE.read_text()))
    except Exception as exc:  # corrupt file -> keep the built-in numbers
        print(f"[WARN] could not read {WORKSPACE_FILE.name}: {exc}")
SHOW_WORKSPACE = True  # draw the range on the floor (viewer: press key 1 to hide / show it)
BASE_KEEPOUT = 0.09  # m: no tray closer than this to the pan axis (robot base)
TRAY_MIN_GAP = 0.02  # m: minimum free gap between the two trays

PLACE_TRAY_STL_NAMES = ["halogen_4_pocket_tray.stl"]
PLACE_TRAY_FACES = 20000  # triangles used to DRAW the brown tray (collision does not use the mesh)
POCKET_RELIEF = 0.001  # collision pockets are this much (m) wider than the drawn pocket -> lead-in so the lamp does not
#                        snag on the 0.5 mm clearance.  Set 0.0 for the exact pocket (very tight!).
TILT_CANDIDATES = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8)  # gripper forward tilt (rad); first one that is reachable is used

NECK_Z = 0.042  # height of the pinch point above the lamp base (lamp neck is 33..48 mm)
GRASP_SHIFT = 0.0045  # neck is offset this far from the fixed jaw before closing (avoids a collision)
APPROACH_DIST = 0.045  # distance of the pre-grasp / retreat point along the approach line
SAFE_LIFT = 0.025  # extra height used while carrying (on top of the retreat point)
PLACE_CLEAR = 0.001  # lamp base is lowered to this height above the pocket floor ...
SEAT_PUSH = 0.0  # ... plus this much further: the lamp is pressed onto the floor so it stands firmly before release

PAD_FRICTION = 2.0  # rubber-like fingertip pad friction
PAD_THICK = 0.003  # pad thickness (m)
PAD_FIXED_FACE_X = 0.001  # fixed pad face, measured from the fixed jaw face (m) -> sticks out 1 mm
PAD_MOVING_FACE_X = 0.015  # moving pad face when the gripper is closed (m)  ->  closed gap = 14 mm
RELEASE_GAP_G = 0.14  # gripper angle used to free the neck before lifting off
G_OPEN = 0.55  # gripper joint angle, open (rad)   ->  gap ~ 58 mm
G_CLOSE = -0.04  # gripper command when closing (slightly below 0 = gentle squeeze)
PINCH_IN_GRIPPER = (0.0, 0.0, -0.1001)  # pinch point in gripper_link frame (on the roll axis, 5 mm above the tips)

_PAN_XY = np.zeros(2)  # world xy of the shoulder-pan axis (read from the model, ~0.039, 0)

# filled by build_model(): geometry of the brown tray read from its mesh
PLACE: dict = {"pockets": [(0.0, 0.0)] * 4, "floor_z": 0.0, "radius": 0.0, "half": 0.0, "height": 0.0}

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
JOINT_SPEED = 1.1  # rad/s, max joint speed for joint-space moves
CARRY_SPEED = 0.18  # rad/s while a lamp is in the gripper
CART_SPEED = 0.05  # m/s, speed of straight-line (approach / lift) moves


# =======================================================================================
#  load the scene helpers from test.py (by path, so the stdlib "test" package can't interfere)
# =======================================================================================
def load_scene_module():
    path = Path(__file__).resolve().with_name("test.py")
    spec = importlib.util.spec_from_file_location("halogen_scene", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def add_fingertip_pads(spec):
    """Two box pads whose faces are parallel (gap = 14 mm when closed) and grippy."""
    m0 = spec.compile()
    d0 = mujoco.MjData(m0)
    d0.qpos[:] = 0  # gripper joint = 0 -> closed reference pose
    mujoco.mj_forward(m0, d0)
    gl, mj = m0.body("gripper_link").id, m0.body("moving_jaw_so101_v1_link").id
    gl_pos, gl_R = d0.xpos[gl], d0.xmat[gl].reshape(3, 3)
    mj_pos, mj_R = d0.xpos[mj], d0.xmat[mj].reshape(3, 3)

    def local(body_pos, body_R, c_site):  # pad centre given in the "tcp" frame (axes = gripper_link axes)
        c_gl = np.array([-0.0079, -0.000218, -0.0981274]) + c_site
        c_w = gl_pos + gl_R @ c_gl
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (body_R.T @ gl_R).flatten())
        return body_R.T @ (c_w - body_pos), quat

    half = [PAD_THICK / 2, 0.007, 0.014]
    fixed_face, moving_face = PAD_FIXED_FACE_X, PAD_MOVING_FACE_X
    for name, body, bpos, bR, cx in [
        ("pad_fixed", "gripper_link", gl_pos, gl_R, fixed_face - PAD_THICK / 2),
        ("pad_moving", "moving_jaw_so101_v1_link", mj_pos, mj_R, moving_face + PAD_THICK / 2),
    ]:
        pos, quat = local(bpos, bR, np.array([cx, 0.0, 0.008]))
        spec.body(body).add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=half, pos=pos.tolist(), quat=quat.tolist(),
            friction=[PAD_FRICTION, 0.005, 0.0001], rgba=[0.1, 0.1, 0.1, 1], contype=1, conaffinity=1,
        )


# =======================================================================================
#  Brown 4-pocket tray: read the mesh, decimate it for drawing, build box collision
# =======================================================================================
def _decimate(tris: np.ndarray, target_faces: int) -> np.ndarray | None:
    """Weld + simplify a triangle soup (N,3,3).  Returns None if fast_simplification is not installed."""
    if len(tris) <= target_faces:
        return tris
    try:
        import fast_simplification as fs
    except ImportError:
        return None
    key = np.round(tris.reshape(-1, 3) / 1e-7).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3).astype(np.int32)
    verts = (uniq * 1e-7).astype(np.float32)
    v2, f2 = fs.simplify(verts, faces, target_reduction=1.0 - target_faces / len(faces), agg=5)
    return v2[f2].astype(np.float64)


def prepare_place_tray(scene, so101_dir: Path) -> dict:
    """Load the brown tray STL -> metres, centred (xy bbox centre = 0, bottom = 0) and measure the pockets."""
    src = scene.find_stl([so101_dir, Path(__file__).resolve().parent], PLACE_TRAY_STL_NAMES)
    tris = scene.read_stl(src)
    pts = tris.reshape(-1, 3)
    if (pts.max(0) - pts.min(0)).max() > 5.0:  # millimetres -> metres
        tris = tris * 1e-3
        pts = tris.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    tris = tris + np.array([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])
    v = tris.reshape(-1, 3)

    # flat faces tell us the levels: bottom (0), pocket floor, top rim
    z = tris[:, :, 2]
    flat = np.ptp(z, axis=1) < 1e-7
    levels = np.unique(np.round(z[flat].ravel(), 5))
    top = float(levels.max())
    mid = levels[(levels > 1e-4) & (levels < top - 1e-4)]
    if len(mid) != 1:
        raise ValueError(f"Cannot find a single pocket-floor level in {src.name} (flat levels: {levels})")
    floor_z = float(mid[0])
    base = tris[flat & np.isclose(z[:, 0], 0.0, atol=1e-6)]
    half = float(np.abs(base[:, :, :2]).max())  # outline of the flat bottom

    # pocket walls = vertices between the floor and the rim, away from the outer edge
    wall = v[(v[:, 2] > floor_z + 3e-4) & (v[:, 2] < top - 3e-4)
             & (np.abs(v[:, 0]) < half - 0.003) & (np.abs(v[:, 1]) < half - 0.003)]
    pockets, radii = [], []
    for sx in (-1, 1):
        for sy in (-1, 1):
            q = wall[(wall[:, 0] * sx > 0) & (wall[:, 1] * sy > 0)][:, :2]
            if len(q) < 8:
                raise ValueError(f"Cannot find the pocket in quadrant ({sx},{sy}) of {src.name}")
            a, b = q.min(0), q.max(0)
            pockets.append(tuple(((a + b) / 2).tolist()))
            radii.append(float(((b - a) / 2).mean()))

    gen = so101_dir / scene.GEN_DIRNAME
    dst = gen / "place_tray_visual.stl"
    vis = _decimate(tris, PLACE_TRAY_FACES)
    if vis is None and len(tris) <= 200000:
        vis = tris
    if vis is not None:
        scene.write_stl(dst, vis)
    else:
        print("[WARN] fast-simplification not installed -> brown tray drawn with boxes "
              "(pip install fast-simplification for the real mesh)")
    return {"src": src, "visual": dst if vis is not None else None, "pockets": pockets,
            "radius": float(np.mean(radii)), "floor_z": floor_z, "height": top, "half": half}


def add_place_tray(spec, scene, so101_dir: Path, center_xy) -> dict:
    """Replace the old green zone: brown tray body (drawn mesh + box collision) at `center_xy`."""
    info = prepare_place_tray(scene, so101_dir)
    PLACE.update(info)
    cx, cy = center_xy
    H, fl, top = info["half"], info["floor_z"], info["height"]
    pockets = info["pockets"]
    r_in = info["radius"] + POCKET_RELIEF
    hz = (top - fl) / 2.0
    zc = fl + hz
    use_mesh = info["visual"] is not None

    spec.add_material(name="place_tray_brown", rgba=[0.45, 0.27, 0.13, 1.0])
    body = spec.worldbody.add_body(name="place_tray", pos=[cx, cy, 0.0])
    if use_mesh:
        spec.add_mesh(name="place_tray", file=str(info["visual"]))
        body.add_geom(name="place_tray_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="place_tray",
                      material="place_tray_brown", contype=0, conaffinity=0, group=2)
    fric = [float(x) for x in scene.FRICTION.split()]
    col = dict(friction=fric, contype=1, conaffinity=1)
    if use_mesh:
        col.update(group=3, rgba=[0.45, 0.27, 0.13, 0.3])
    else:
        col.update(group=2, material="place_tray_brown")
    n_box = [0]

    def box(x0, x1, y0, y1, z0, z1):
        if x1 - x0 < 1e-4 or y1 - y0 < 1e-4 or z1 - z0 < 1e-4:
            return
        body.add_geom(name=f"place_col{n_box[0]}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2],
                      pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2], **col)
        n_box[0] += 1

    xs = sorted({round(p[0], 6) for p in pockets})
    ys = sorted({round(p[1], 6) for p in pockets})
    cxn = np.mean([p[0] for p in pockets if p[0] < 0]); cxp = np.mean([p[0] for p in pockets if p[0] > 0])
    cyn = np.mean([p[1] for p in pockets if p[1] < 0]); cyp = np.mean([p[1] for p in pockets if p[1] > 0])

    box(-H, H, -H, H, 0.0, fl)  # solid floor under everything
    # full-height strips between / around the pockets
    box(cxn + r_in, cxp - r_in, -H, H, fl, top)
    box(-H, H, cyn + r_in, cyp - r_in, fl, top)
    box(-H, cxn - r_in, -H, H, fl, top)
    box(cxp + r_in, H, -H, H, fl, top)
    box(-H, H, -H, cyn - r_in, fl, top)
    box(-H, H, cyp + r_in, H, fl, top)
    # corners of each pocket square: ring of thin boxes around a 32-sided polygon (inradius = r_in)
    N = 32
    pitch = min(cxp - cxn, cyp - cyn)
    r_out = min(r_in * np.sqrt(2.0) + 4e-4, pitch - r_in - 1e-4)
    w = r_out * np.tan(np.pi / N)
    for (px, py) in pockets:
        for k in range(N):
            th = 2.0 * np.pi * k / N
            rad = (r_in + r_out) / 2.0
            body.add_geom(
                name=f"place_col{n_box[0]}", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[(r_out - r_in) / 2.0, w, hz],
                pos=[px + rad * np.cos(th), py + rad * np.sin(th), zc],
                quat=[np.cos(th / 2.0), 0.0, 0.0, np.sin(th / 2.0)], **col)
            n_box[0] += 1
    PLACE["n_col"] = n_box[0]
    return info


def style_lamps(spec, scene, so101_dir: Path) -> None:
    """Glass-like lamps (translucent dome + metal collar + translucent tube).  Visual only - see lamp_glass.py.
    Never allowed to break the simulation: on any problem the lamps simply keep their old look."""
    if lamp_glass is None or LAMP_LOOK == "solid":
        return
    try:
        lamp_glass.apply(spec, scene, so101_dir, LAMP_LOOK)
    except Exception as exc:
        print(f"[WARN] lamp look '{LAMP_LOOK}' could not be applied ({type(exc).__name__}: {exc}) -> lamps keep the original look")


def build_model(scene, so101_dir: Path, tray_xy):
    """test.py scene (arm + black tray + 4 lamps) + pinch site + brown 4-pocket tray on the right."""
    xml_path, info = scene.build_combined_scene_xml(so101_dir, tray_xy)
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.body("gripper_link").add_site(
        name="pinch", pos=list(PINCH_IN_GRIPPER), size=[0.003] * 3, rgba=[1, 0.1, 0.1, 1]
    )

    # glass-like halogen lamps (visual only)
    style_lamps(spec, scene, so101_dir)

    # The fixed base of the URDF is merged into the world body, so MuJoCo does NOT filter the
    # base <-> shoulder_link contact -> they push on each other (26 mm penetration) and the pan joint jams.
    spec.add_exclude(name="base_vs_shoulder", bodyname1="world", bodyname2="shoulder_link")

    # actuator damping on light wrist links is unstable with the default explicit integrator
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Flat, parallel, grippy fingertip pads (like the rubber pads people glue on real SO-101 jaws).
    # The printed jaws are a wedge, which squeezes the round lamp neck out of the gripper.
    add_fingertip_pads(spec)

    # ---- brown 4-pocket tray (replaces the old green place zone) ----
    add_place_tray(spec, scene, so101_dir, PLACE_CENTER_XY)

    # ---- working range of the arm, drawn on the floor around the shoulder-pan axis ----
    m0 = spec.compile()
    d0 = mujoco.MjData(m0)
    mujoco.mj_kinematics(m0, d0)
    pan_xy = d0.xanchor[m0.joint("shoulder_pan").id][:2].copy()
    info["pan_xy"] = pan_xy
    if SHOW_WORKSPACE:
        add_workspace_overlay(spec, scene, so101_dir, pan_xy)
    return spec.compile(), info


def slot_positions():
    """4 pocket centres of the brown tray (world xy)."""
    cx, cy = PLACE_CENTER_XY
    return [(cx + ox, cy + oy) for ox, oy in PLACE["pockets"]]


# =======================================================================================
#  WORKING-RANGE overlay (drawn on the floor) + layout check
# =======================================================================================
def sector_solid(r0, r1, a0, a1, z0, z1, n=None) -> np.ndarray:
    """Closed thin solid (triangles, metres): annular sector r0..r1, angles a0..a1 (rad), heights z0..z1.
    Centred on the origin (the body that holds it is placed on the pan axis)."""
    n = n or max(2, int(np.degrees(a1 - a0) / 2.0))
    th = np.linspace(a0, a1, n + 1)
    c, s_ = np.cos(th), np.sin(th)
    O0 = np.column_stack([r1 * c, r1 * s_, np.full(n + 1, z0)])
    O1 = np.column_stack([r1 * c, r1 * s_, np.full(n + 1, z1)])
    I0 = np.column_stack([r0 * c, r0 * s_, np.full(n + 1, z0)])
    I1 = np.column_stack([r0 * c, r0 * s_, np.full(n + 1, z1)])
    t = []
    for i in range(n):
        j = i + 1
        t += [[O1[i], O1[j], I1[j]], [O1[i], I1[j], I1[i]]]  # top
        t += [[O0[i], I0[j], O0[j]], [O0[i], I0[i], I0[j]]]  # bottom
        t += [[O0[i], O0[j], O1[j]], [O0[i], O1[j], O1[i]]]  # outer wall
        t += [[I0[i], I1[j], I0[j]], [I0[i], I1[i], I1[j]]]  # inner wall
    for k, flip in ((0, False), (n, True)):  # the two radial end caps
        q = [I0[k], O0[k], O1[k], I1[k]]
        a, b, c2, d = q if not flip else q[::-1]
        t += [[a, b, c2], [a, c2, d]]
    t = np.array(t)
    vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0
    return t if vol > 0 else t[:, ::-1]  # make sure the faces point outwards


def add_workspace_overlay(spec, scene, so101_dir: Path, pan_xy) -> None:
    """Flat, non-colliding drawing of the arm's working range on the floor (centred on the shoulder-pan axis)."""
    w = WORKSPACE
    r0, r1, rx = w["r_min"], w["r_max"], w["r_abs_max"]
    a = np.radians(w["pan_deg"])
    gen = so101_dir / scene.GEN_DIRNAME
    body = spec.worldbody.add_body(name="workspace_overlay", pos=[float(pan_xy[0]), float(pan_xy[1]), 0.0])
    parts = [  # name, r0, r1, a0, a1, z1, rgba
        ("fill", r0, r1, -a, a, 0.0005, [0.20, 0.80, 0.30, 0.20]),
        ("inner", r0 - 0.003, r0, -a, a, 0.0009, [0.95, 0.20, 0.20, 0.95]),  # red: too close
        ("outer", r1, r1 + 0.003, -a, a, 0.0009, [0.10, 0.90, 0.20, 0.95]),  # green: safe limit
        ("abs", rx, rx + 0.002, -a, a, 0.0007, [0.95, 0.80, 0.10, 0.85]),  # yellow: absolute limit
        ("edge_l", r0, rx, a - 0.012, a, 0.0007, [0.90, 0.90, 0.90, 0.80]),  # pan limits
        ("edge_r", r0, rx, -a, -a + 0.012, 0.0007, [0.90, 0.90, 0.90, 0.80]),
    ]
    for name, ra, rb, a0, a1, z1, rgba in parts:
        path = gen / f"workspace_{name}.stl"
        scene.write_stl(path, sector_solid(ra, rb, a0, a1, 0.0001, z1))
        spec.add_mesh(name=f"ws_{name}", file=str(path))
        body.add_geom(name=f"ws_{name}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"ws_{name}", rgba=rgba,
                      contype=0, conaffinity=0, group=1)
    body.add_geom(name="ws_pan_axis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.008, 0.0006, 0],
                  pos=[0, 0, 0.0007], rgba=[0.2, 0.4, 1.0, 1.0], contype=0, conaffinity=0, group=1)


def polar_from_pan(xy, pan_xy):
    """(distance from the pan axis, angle from +x in degrees) of a world point."""
    dx, dy = xy[0] - pan_xy[0], xy[1] - pan_xy[1]
    return float(np.hypot(dx, dy)), float(np.degrees(np.arctan2(dy, dx)))


def point_in_workspace(xy, pan_xy) -> bool:
    r, ang = polar_from_pan(xy, pan_xy)
    return WORKSPACE["r_min"] <= r <= WORKSPACE["r_max"] and abs(ang) <= WORKSPACE["pan_deg"]


def _rect_gap(c1, h1, c2, h2) -> float:
    """Free distance between two axis-aligned rectangles (centre, half sizes). Negative = overlapping."""
    gx = abs(c1[0] - c2[0]) - (h1[0] + h2[0])
    gy = abs(c1[1] - c2[1]) - (h1[1] + h2[1])
    return float(max(gx, gy)) if (gx < 0 or gy < 0) else float(np.hypot(gx, gy))


def check_layout(pan_xy, lamp_xy, slot_xy, black_c, black_half, brown_c, brown_half, log=print) -> bool:
    """Is the whole task inside the arm's working range?  Checks the 4 lamp centres, the 4 pocket centres,
    the distance of the trays to the robot base and the gap between the two trays."""
    ok_all = True
    log(f"[RANGE] pan axis = ({pan_xy[0]:.3f}, {pan_xy[1]:.3f})   safe ring {WORKSPACE['r_min'] * 1000:.0f}..{WORKSPACE['r_max'] * 1000:.0f} mm "
        f"(absolute max {WORKSPACE['r_abs_max'] * 1000:.0f} mm),  sector +-{WORKSPACE['pan_deg']:.0f} deg")
    for label, pts in (("lamp", lamp_xy), ("pocket", slot_xy)):
        for k, xy in enumerate(pts, 1):
            r, ang = polar_from_pan(xy, pan_xy)
            ok = point_in_workspace(xy, pan_xy)
            ok_all &= ok
            log(f"[RANGE] {label} {k}: ({xy[0]:.3f}, {xy[1]:.3f})  r={r * 1000:.0f} mm  angle={ang:+.0f} deg  -> {'OK' if ok else 'OUT OF RANGE'}")
    for name, c, h in (("black tray", black_c, black_half), ("brown tray", brown_c, brown_half)):
        nx = np.clip(pan_xy[0], c[0] - h[0], c[0] + h[0])
        ny = np.clip(pan_xy[1], c[1] - h[1], c[1] + h[1])
        d = float(np.hypot(nx - pan_xy[0], ny - pan_xy[1]))
        ok = d >= BASE_KEEPOUT
        ok_all &= ok
        log(f"[RANGE] {name}: nearest edge is {d * 1000:.0f} mm from the pan axis (min {BASE_KEEPOUT * 1000:.0f})  -> {'OK' if ok else 'TOO CLOSE TO THE BASE'}")
    gap = _rect_gap(black_c, black_half, brown_c, brown_half)
    ok = gap >= TRAY_MIN_GAP
    ok_all &= ok
    log(f"[RANGE] gap between the two trays = {gap * 1000:.0f} mm (min {TRAY_MIN_GAP * 1000:.0f})  -> {'OK' if ok else 'TRAYS TOO CLOSE / OVERLAPPING'}")
    log("[RANGE] RESULT:", "layout is inside the working range" if ok_all else "PROBLEM: move a tray (see above)")
    return ok_all


# =======================================================================================
#  Kinematics:  FK + IK
# =======================================================================================
class Kinematics:
    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.d = mujoco.MjData(model)  # scratch data used only for planning
        self.site = model.site("pinch").id
        global _PAN_XY
        mujoco.mj_kinematics(model, self.d)
        _PAN_XY = self.d.xanchor[model.joint("shoulder_pan").id][:2].copy()
        self.qadr = np.array([model.joint(n).qposadr[0] for n in JOINTS])
        self.lo = model.jnt_range[[model.joint(n).id for n in JOINTS], 0]
        self.hi = model.jnt_range[[model.joint(n).id for n in JOINTS], 1]

    # ---- forward kinematics: joint angles -> pinch position + orientation (world) ----
    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    @staticmethod
    def _rotvec(R):
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.flatten())
        v = np.zeros(3)
        mujoco.mju_quat2Vel(v, quat, 1.0)
        return v

    # ---- inverse kinematics: pinch pose -> joint angles (damped least squares) ----
    def ik(self, p, R, q0, iters=250, w_rot=0.3, damping=1e-4):
        q = np.array(q0, float)
        for _ in range(iters):
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            pc = self.d.site_xpos[self.site]
            Rc = self.d.site_xmat[self.site].reshape(3, 3)
            err = np.r_[p - pc, w_rot * self._rotvec(R @ Rc.T)]
            if np.linalg.norm(err[:3]) < 2e-4 and np.linalg.norm(err[3:]) < 1.5e-3:
                return q, True
            jp = np.zeros((3, self.m.nv))
            jr = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, self.qadr], w_rot * jr[:, self.qadr]])
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err), self.lo, self.hi)
        return q, False

    def ik_multistart(self, p, R, seed=None, tries=40, rng=np.random.default_rng(0)):
        starts = [] if seed is None else [seed]
        th = -np.arctan2(p[1] - _PAN_XY[1], p[0] - _PAN_XY[0])
        starts.append(np.array([th, 0.0, 0.5, 0.5, 0.0]))
        for _ in range(tries):
            starts.append(np.array([th, *rng.uniform([-1.6, -1.5, -1.4], [1.6, 1.5, 1.4]), 0.0]))
        for s in starts:
            q, ok = self.ik(p, R, s)
            if ok:
                return q
        return None


def gripper_frame(p, tilt):
    """Orientation of the pinch frame for a grasp at world point p.
    approach a (wrist->fingertips) points down and tilted `tilt` rad outward (inside the arm plane);
    the jaws close along the HORIZONTAL direction perpendicular to the arm plane (x axis of the frame),
    so the jaw faces stay vertical and wrap the vertical lamp neck flat."""
    th = np.arctan2(p[1] - _PAN_XY[1], p[0] - _PAN_XY[0])  # direction seen from the pan axis
    ur = np.array([np.cos(th), np.sin(th), 0.0])
    ut = np.array([-np.sin(th), np.cos(th), 0.0])
    a = np.sin(tilt) * ur + np.array([0.0, 0.0, -np.cos(tilt)])
    z = -a
    x = ut
    y = np.cross(z, x)
    return np.column_stack([x, y, z]), a, x


def measure_workspace(kin: "Kinematics", z=0.05, r_step=0.005, margin=0.010, log=print) -> dict:
    """Scan outward from the pan axis (the reach is rotationally symmetric) and find, for every gripper tilt, the
    radii at which the grasp pose AND its approach / lift-off points are solvable.  The tilt with the widest ring is
    the 'safe' one; `r_abs_max` is the best any tilt can do.  Takes about a minute."""
    pan = _PAN_XY
    rs = np.arange(0.05, 0.50, r_step)
    best, r_abs = None, 0.0
    for tilt in TILT_CANDIDATES:
        ok = []
        for r in rs:
            p = np.array([pan[0] + r, pan[1], z])
            _, a, _ = gripper_frame(p, tilt)
            good = True
            for pt in (p, p - a * APPROACH_DIST, p - a * (APPROACH_DIST + SAFE_LIFT)):
                Rp, _, _ = gripper_frame(pt, tilt)
                if kin.ik_multistart(pt, Rp, tries=10) is None:
                    good = False
                    break
            ok.append(good)
        ok = np.array(ok)
        if not ok.any():
            log(f"[RANGE] tilt {np.degrees(tilt):4.0f} deg: not reachable anywhere")
            continue
        lo, hi = float(rs[ok].min()), float(rs[ok].max())
        log(f"[RANGE] tilt {np.degrees(tilt):4.0f} deg: reachable {lo * 1000:.0f} .. {hi * 1000:.0f} mm")
        r_abs = max(r_abs, hi)
        if best is None or hi - lo > best[2] - best[1]:
            best = (tilt, lo, hi)
    if best is None:
        raise RuntimeError("Nothing is reachable - check the URDF / pinch site.")
    tilt, lo, hi = best
    pan_lim = float(min(abs(kin.lo[0]), abs(kin.hi[0])))
    return {
        "r_min": round(lo + margin, 3),
        "r_max": round(hi - margin, 3),
        "r_abs_max": round(r_abs, 3),
        "pan_deg": round(float(np.degrees(pan_lim)) - 10.0, 1),
        "tilt": tilt,
    }


# =======================================================================================
#  Motion executor (PD position control + gravity feed-forward)
# =======================================================================================
class Robot:
    def __init__(self, model, data, kin: Kinematics, viewer=None, realtime=True):
        self.m, self.d, self.kin, self.viewer, self.realtime = model, data, kin, viewer, realtime
        self.dt = model.opt.timestep
        self.dofadr = np.array([model.joint(n).dofadr[0] for n in JOINTS])
        self.kp = model.actuator_gainprm[:5, 0].copy()
        self.q_ref = data.qpos[kin.qadr].copy()
        self.g_ref = float(data.qpos[model.joint("gripper").qposadr[0]])
        self._n = 0
        self._t_wall = time.time()
        self.min_pinch_z = 9.9

    def step(self):
        self.d.ctrl[:5] = self.q_ref + self.d.qfrc_bias[self.dofadr] / self.kp  # gravity compensation
        self.d.ctrl[5] = self.g_ref
        mujoco.mj_step(self.m, self.d)
        self._n += 1
        if self._n % 8 == 0:
            if self.viewer is not None:
                self.viewer.sync()
            if self.realtime:
                lag = self._t_wall + self._n * self.dt - time.time()
                if lag > 0:
                    time.sleep(lag)

    def q_now(self):
        return self.d.qpos[self.kin.qadr].copy()

    def move_joints(self, q_goal, g_goal=None, duration=None, speed=JOINT_SPEED):
        q0, g0 = self.q_ref.copy(), self.g_ref
        g_goal = g0 if g_goal is None else g_goal
        if duration is None:
            duration = max(0.4, float(np.abs(q_goal - q0).max()) / speed, abs(g_goal - g0) / 1.5)
        n = max(1, int(duration / self.dt))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * s * (10 - 15 * s + 6 * s * s)  # smooth start/stop
            self.q_ref = q0 + (q_goal - q0) * s
            self.g_ref = g0 + (g_goal - g0) * s
            self.step()

    def move_line(self, p_start, p_end, tilt, g=None, seed=None):
        """Straight line of the pinch point (Cartesian), solved with IK at every waypoint."""
        dist = np.linalg.norm(np.asarray(p_end) - np.asarray(p_start))
        n = max(2, int(dist / 0.01))
        q_prev = self.q_ref.copy() if seed is None else seed
        qs = []
        for i in range(1, n + 1):
            p = np.asarray(p_start) + (np.asarray(p_end) - np.asarray(p_start)) * i / n
            R, _, _ = gripper_frame(p, tilt)
            q, ok = self.kin.ik(p, R, q_prev)
            if not ok:
                raise RuntimeError(f"IK failed on a straight line at {np.round(p, 3)} (tilt={tilt})")
            qs.append(q)
            q_prev = q
        t_seg = max(0.3, dist / CART_SPEED) / n
        g0 = self.g_ref
        g_goal = g0 if g is None else g
        for i, q in enumerate(qs, 1):
            steps = max(1, int(t_seg / self.dt))
            qa = self.q_ref.copy()
            for k in range(1, steps + 1):
                s = k / steps
                self.q_ref = qa + (q - qa) * s
                self.g_ref = g0 + (g_goal - g0) * (i - 1 + s) / n
                self.step()
            self.min_pinch_z = min(self.min_pinch_z, self.pinch()[0][2])

    def goto_pose(self, p, tilt, g=None, duration=None, speed=JOINT_SPEED):
        """Joint-space move to a Cartesian pinch pose."""
        R, _, _ = gripper_frame(p, tilt)
        q = self.kin.ik_multistart(p, R, seed=self.q_ref)
        if q is None:
            raise RuntimeError(f"IK: pose {np.round(p, 3)} unreachable (tilt={tilt})")
        self.move_joints(q, g, duration, speed)

    def gripper(self, g_goal, duration):
        n = max(1, int(duration / self.dt))
        g0 = self.g_ref
        for i in range(1, n + 1):
            self.g_ref = g0 + (g_goal - g0) * i / n
            self.step()

    def hold(self, seconds):
        for _ in range(int(seconds / self.dt)):
            self.step()

    def pinch(self):
        """FK of the REAL (simulated) arm: pinch position + orientation in the world."""
        return self.d.site_xpos[self.kin.site].copy(), self.d.site_xmat[self.kin.site].reshape(3, 3).copy()


# =======================================================================================
#  Task planning
# =======================================================================================
def choose_tilt(kin: Kinematics, lamp_xyz, slot_xyz):
    """Smallest forward tilt for which every pick / place pose AND its approach point is reachable."""
    for tilt in TILT_CANDIDATES:
        ok = True
        for base, z_off in [(p, NECK_Z) for p in lamp_xyz] + [(p, NECK_Z + PLACE_CLEAR) for p in slot_xyz]:
            target = np.array([base[0], base[1], base[2] + z_off])
            R, a, x = gripper_frame(target, tilt)
            for pt in (target, target - a * APPROACH_DIST, target - a * (APPROACH_DIST + SAFE_LIFT)):
                Rp, _, _ = gripper_frame(pt, tilt)
                if kin.ik_multistart(pt, Rp) is None:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return tilt
    raise RuntimeError("No tilt in TILT_CANDIDATES reaches every lamp / pocket. Move the brown tray closer to the robot "
                       "(--zone-x / --zone-y).")


def lamp_body_pos(model, data, idx):
    return data.xpos[model.body(f"halogen_{idx}").id].copy()


def pick_and_place(rob: Robot, model, data, lamp_idx, slot_xy, tilt, log=print, after_lift=None, lamp_pos=None, wander=None, approach=None, lift=None, lower=None):
    """after_lift: optional callback run once the lamp should hang in the gripper; it may raise to abort the place.
    lamp_pos: optional callback -> base centre of the lamp (e.g. measured by a camera) instead of the simulator's own.
    wander: optional callback (point, tilt, gripper, radius): search around a point and end exactly on it.
    approach: optional callback (pre, grasp, tilt, a): replaces the way from the transit pose down to the lamp neck.
    lift: optional callback (grasp, pre, tilt, a): replaces the way up with the lamp.
    lower: optional callback (top, place, pre, tilt) -> point reached above the hole, instead of `pre`."""
    lamp_pos = lamp_pos or (lambda: lamp_body_pos(model, data, lamp_idx))
    lamp = lamp_pos()  # KNOWN position (base centre of the lamp)
    neck = lamp + np.array([0, 0, NECK_Z])
    _, a, x_axis = gripper_frame(neck, tilt)

    # ---------------- PICK ----------------
    grasp = neck - GRASP_SHIFT * x_axis  # neck sits GRASP_SHIFT in front of the fixed jaw
    pre = grasp - a * APPROACH_DIST
    log(f"  pick  lamp {lamp_idx} at ({lamp[0]:.3f}, {lamp[1]:.3f})   tilt={np.degrees(tilt):.0f} deg")
    if approach is not None:
        approach(pre, grasp, tilt, a)
    else:
        rob.goto_pose(pre - a * SAFE_LIFT, tilt, g=G_OPEN)  # transit (high)
        rob.move_line(pre - a * SAFE_LIFT, pre, tilt, g=G_OPEN)
        rob.move_line(pre, grasp, tilt, g=G_OPEN)  # straight down onto the neck
        rob.hold(0.3)
    rob.gripper(G_CLOSE, 0.9)  # squeeze
    rob.hold(0.4)

    # FK: where did the lamp end up relative to the pinch point?  (compensates the grasp error)
    pinch_p, _ = rob.pinch()
    offset = lamp_pos() - pinch_p
    log(f"        grasp offset lamp-pinch = {np.round(offset * 1000, 1)} mm")

    if lift is not None:
        lift(grasp, pre, tilt, a)
    else:
        rob.move_line(grasp, pre, tilt, g=G_CLOSE)  # lift
        rob.move_line(pre, pre - a * SAFE_LIFT, tilt, g=G_CLOSE)
    if after_lift is not None:
        after_lift()

    # ---------------- PLACE (into a pocket of the brown tray) ----------------
    floor_z = PLACE["floor_z"]  # pocket floor height (4 mm)
    seat_z = floor_z + PLACE_CLEAR  # lamp base height when seated
    target_lamp = np.array([slot_xy[0], slot_xy[1], seat_z])
    place_pinch = target_lamp - offset
    _, a2, x2 = gripper_frame(place_pinch, tilt)
    pre2 = place_pinch - a2 * APPROACH_DIST
    top2 = pre2 - a2 * SAFE_LIFT
    log(f"  place lamp {lamp_idx} at ({slot_xy[0]:.3f}, {slot_xy[1]:.3f})")
    rob.goto_pose(top2, tilt, g=G_CLOSE, speed=CARRY_SPEED)  # slow joint-space carry (the lamp must not swing out)
    if wander is not None:
        wander(top2, tilt, G_CLOSE, 0.010)
    if lower is not None:
        pre2 = lower(top2, place_pinch, pre2, tilt)
    else:
        rob.move_line(top2, pre2, tilt, g=G_CLOSE)

    def lamp_in_hand():  # FK of the arm + known lamp pose -> where the lamp hangs in the gripper
        return lamp_pos() - rob.pinch()[0]

    # the lamp swings a little in the jaws: hover it 14 mm above the pocket floor (= 10 mm above the pocket rim),
    # nudge it (FK feedback) until it is exactly above the pocket, then lower it STRAIGHT DOWN.
    # (Moving sideways while it touches the tray tips it.)
    hover_lamp = np.array([slot_xy[0], slot_xy[1], floor_z + 0.014])
    rob.hold(0.5)
    rob.move_line(pre2, hover_lamp - lamp_in_hand(), tilt, g=G_CLOSE)
    for _ in range(5):
        rob.hold(0.6)
        err = hover_lamp - lamp_pos()
        if np.linalg.norm(err) < 0.001:
            break
        log(f"        hover correction {np.round(err * 1000, 1)} mm")
        p_now = rob.pinch()[0]
        rob.move_line(p_now, p_now + err, tilt, g=G_CLOSE)
    p_now = rob.pinch()[0]
    drop = lamp_pos()[2] - seat_z + SEAT_PUSH
    rob.move_line(p_now, p_now - np.array([0.0, 0.0, drop]), tilt, g=G_CLOSE)  # straight down into the pocket
    rob.hold(0.6)

    # ---- release: (1) relax the squeeze, (2) open just enough to free the neck, (3) lift the gripper
    #      straight off the lamp, (4) open fully, (5) retreat.  Opening wide while still around the lamp makes the
    #      moving jaw hook it and fling it.
    rob.gripper(RELEASE_GAP_G, 1.5)
    rob.hold(0.6)
    p_free = rob.pinch()[0]
    rob.move_line(p_free, p_free - a2 * 0.030, tilt, g=RELEASE_GAP_G)  # pull the jaws up and off the neck
    rob.hold(0.2)
    rob.gripper(G_OPEN, 0.8)
    p_open = rob.pinch()[0]
    rob.move_line(p_open, p_open - a2 * (APPROACH_DIST + SAFE_LIFT - 0.030), tilt, g=G_OPEN)  # retreat


def report(model, data, picked, slots, log=print):
    ok_all = True
    floor_z = PLACE["floor_z"]
    for lamp_idx, (sx, sy) in zip(picked, slots):
        p = lamp_body_pos(model, data, lamp_idx)
        upright = data.xmat[model.body(f"halogen_{lamp_idx}").id][8]
        err = np.hypot(p[0] - sx, p[1] - sy) * 1000
        seated = p[2] < floor_z + 0.0035  # resting on the pocket floor, not on the rim (rim = floor + 4 mm)
        ok = seated and upright > 0.97 and err < 2.5 + POCKET_RELIEF * 1000
        ok_all &= ok
        log(f"[RESULT] lamp {lamp_idx}: pos=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.4f})  pocket error={err:.1f} mm  "
            f"upright={upright:.3f}  seated={seated}  -> {'OK' if ok else 'FAIL'}")
    return ok_all


# =======================================================================================
def main():
    global PLACE_CENTER_XY, SHOW_WORKSPACE, LAMP_LOOK
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="headless run + report (no viewer, full speed)")
    ap.add_argument("--n", type=int, default=4, help="how many lamps to move (1-4)")
    ap.add_argument("--zone-x", type=float, default=PLACE_CENTER_XY[0], help="brown tray centre x (m)")
    ap.add_argument("--zone-y", type=float, default=PLACE_CENTER_XY[1], help="brown tray centre y (m), negative = right")
    ap.add_argument("--tray-x", type=float, default=None, help="black tray centre x (m); default = TRAY_CENTER_XY of test.py")
    ap.add_argument("--tray-y", type=float, default=None, help="black tray centre y (m), positive = left")
    ap.add_argument("--lamp-look", default=LAMP_LOOK, choices=list(lamp_glass.LOOKS) if lamp_glass else ["solid"],
                    help="halogen lamp appearance (needs lamp_glass.py): glass | amber | frost | solid")
    ap.add_argument("--no-range", action="store_true", help="do not draw the working range on the floor")
    ap.add_argument("--layout-only", action="store_true", help="only check that both trays are inside the working range")
    ap.add_argument("--measure-range", action="store_true", help="re-measure the working range from the URDF -> workspace_range.json")
    args = ap.parse_args()

    PLACE_CENTER_XY = (args.zone_x, args.zone_y)
    SHOW_WORKSPACE = not args.no_range
    LAMP_LOOK = args.lamp_look

    scene = load_scene_module()
    here = Path(__file__).resolve().parent
    so101_dir = scene.locate_so101_dir(here, preferred=Path("so101"))
    black_xy = (scene.TRAY_CENTER_XY[0] if args.tray_x is None else args.tray_x,
                scene.TRAY_CENTER_XY[1] if args.tray_y is None else args.tray_y)
    model, info = build_model(scene, so101_dir, black_xy)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    kin = Kinematics(model)

    if args.measure_range:
        res = measure_workspace(kin)
        WORKSPACE_FILE.write_text(json.dumps(res, indent=2))
        print(f"[RANGE] saved {WORKSPACE_FILE}:\n{json.dumps(res, indent=2)}")
        raise SystemExit(0)

    # ---- is everything inside the working range?  (lamps = 4 centres in the black tray) ----
    pan_xy = info["pan_xy"]
    layout_ok = check_layout(
        pan_xy,
        [(p[0], p[1]) for p in info["lamp_positions"]],
        slot_positions(),
        black_xy, (info["tray"]["half_x"], info["tray"]["half_y"]),
        PLACE_CENTER_XY, (PLACE["half"], PLACE["half"]),
    )
    if args.layout_only:
        raise SystemExit(0 if layout_ok else 1)
    if not layout_ok:
        print("[WARN] part of the layout is outside the working range - the run will probably fail (IK unreachable).")

    # ---- fit report: lamp vs pocket, distance between the trays ----
    lamp_r = info["lamp_radius"]
    pocket_r = PLACE["radius"]
    print(f"[INFO] brown tray: {2 * PLACE['half'] * 1000:.1f} x {2 * PLACE['half'] * 1000:.1f} x {PLACE['height'] * 1000:.1f} mm, "
          f"pockets dia {2 * pocket_r * 1000:.1f} mm x {PLACE['floor_z'] * 1000:.1f} mm deep  "
          f"(centres {np.round(np.array(PLACE['pockets']) * 1000, 1).tolist()} mm)")
    print(f"[INFO] lamp dia {2 * lamp_r * 1000:.1f} mm  -> radial clearance {(pocket_r - lamp_r) * 1000:.2f} mm "
          f"(collision pocket +{POCKET_RELIEF * 1000:.1f} mm)")
    if lamp_r > pocket_r:
        print("[WARN] the lamp is WIDER than the pocket - it will not fit!")
    gap = black_xy[1] - info["tray"]["half_y"] - (PLACE_CENTER_XY[1] + PLACE["half"])
    print(f"[INFO] black tray (left) y_min = {(black_xy[1] - info['tray']['half_y']):.3f} m, "
          f"brown tray (right) y_max = {(PLACE_CENTER_XY[1] + PLACE['half']):.3f} m  -> gap between trays = {gap * 1000:.0f} mm "
          f"(the robot stands in between)")

    # let the lamps settle in the tray
    for _ in range(int(1.0 / model.opt.timestep)):
        data.ctrl[:5] = data.qpos[kin.qadr]
        mujoco.mj_step(model, data)

    # ---- known lamp positions + order ----
    lamps = {i: lamp_body_pos(model, data, i) for i in range(1, 5)}
    order = sorted(lamps, key=lambda i: np.hypot(*lamps[i][:2]))[: args.n]  # nearest to the robot first
    slots = sorted(slot_positions(), key=lambda s: -np.hypot(*s))[: len(order)]  # farthest pocket first
    print(f"[INFO] black tray centre = {black_xy},  brown tray centre = {PLACE_CENTER_XY}")
    for i in order:
        print(f"[INFO] lamp {i} known position = ({lamps[i][0]:.3f}, {lamps[i][1]:.3f}, {lamps[i][2]:.4f})")

    tilt = choose_tilt(kin, [lamps[i] for i in order], [(s[0], s[1], PLACE["floor_z"]) for s in slots])
    print(f"[INFO] gripper tilt = {np.degrees(tilt):.0f} deg")

    viewer = None
    if not args.check:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, data)
        viewer.cam.lookat[:] = [0.15, 0.0, 0.05]
        viewer.cam.distance = 1.0
        viewer.cam.azimuth = 150
        viewer.cam.elevation = -35

    rob = Robot(model, data, kin, viewer, realtime=not args.check)
    home_q = rob.q_ref.copy()
    try:
        for lamp_idx, slot in zip(order, slots):
            pick_and_place(rob, model, data, lamp_idx, slot, tilt)
        rob.move_joints(home_q, G_OPEN)  # back to the start pose
        rob.hold(1.0)
        ok = report(model, data, order, slots)
        untouched = [i for i in range(1, 5) if i not in order]
        for i in untouched:
            moved = np.linalg.norm(lamp_body_pos(model, data, i)[:2] - lamps[i][:2]) * 1000
            print(f"[RESULT] lamp {i} (not picked) moved {moved:.1f} mm")
        print(f"[INFO] lowest pinch height during straight moves: {rob.min_pinch_z * 1000:.0f} mm")
        print("[RESULT]", "SUCCESS: all lamps are in the brown tray pockets" if ok else "PROBLEM: see above")
        if viewer is not None:
            while viewer.is_running():
                rob.step()
        raise SystemExit(0 if ok else 1)
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
