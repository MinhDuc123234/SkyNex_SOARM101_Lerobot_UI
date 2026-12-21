"""
lamp_glass.py - make the halogen lamps look like real glass (translucent, glossy) instead of one opaque blob.

Drop it next to pick_place.py.  It works on the MjSpec BEFORE it is compiled:

  * the lamp's visual mesh (halogen_lamp.stl) is cut by height into 3 meshes
        dome   (bottom 45 %)     -> clear glass
        collar (45 % .. 59 %)    -> brushed metal ring
        tube   (top 41 %)        -> clear glass  (or amber, see LOOKS)
  * the ORIGINAL visual geom is kept but made fully transparent (alpha 0).  It is never drawn, but it still gives the
    lamp exactly the same mass / inertia as before, and mouse picking keeps working.
  * the 3 new geoms have density 0 and no contacts -> physics, grasping and the lamp_col* collision shapes are untouched.

Tested with MuJoCo 4.2.0 (MjSpec round trip + EGL render).  Needs only numpy + mujoco.
"""
from __future__ import annotations

import struct
from pathlib import Path

import mujoco
import numpy as np

# fraction of the lamp height where it is cut (the real lamp: 22.5 mm and 29.5 mm of 50.1 mm)
CUTS = (0.449, 0.589)

# name: (rgba, specular, shininess, metallic)
MATERIALS = {
    "glass": ((0.85, 0.93, 1.00, 0.28), 1.0, 1.0, 0.0),   # clear halogen glass   <- raise alpha (4th number) for more opaque
    "amber": ((1.00, 0.80, 0.45, 0.35), 1.0, 1.0, 0.0),   # warm tinted glass
    "frost": ((0.92, 0.95, 0.98, 0.55), 0.6, 0.5, 0.0),   # frosted / milky glass
    "metal": ((0.72, 0.72, 0.75, 1.00), 1.0, 0.9, 0.9),   # brushed metal
}
# look name -> material of (dome, collar, tube);  "solid" = do nothing (original look)
LOOKS = {
    "glass": ("glass", "metal", "glass"),
    "amber": ("glass", "metal", "amber"),
    "frost": ("frost", "metal", "frost"),
    "solid": None,
}
LAMP_BODY_FMT = "halogen_{}"   # body names used by pick_place.py (halogen_1 .. halogen_4)
N_LAMPS = 4


def _read_stl(path):  # binary or ascii STL -> (N,3,3)
    b = Path(path).read_bytes()
    if b[:5] == b"solid" and b"facet" in b[:400]:
        import re
        v = np.array(re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", b), float)
        return v.reshape(-1, 3, 3)
    n = struct.unpack("<I", b[80:84])[0]
    a = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return a["v"].astype(float)


def _write_stl(path, tris):
    t = np.asarray(tris, np.float32)
    d = np.zeros(len(t), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    d["n"] = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
    d["v"] = t
    Path(path).write_bytes(b"\0" * 80 + struct.pack("<I", len(t)) + d.tobytes())


def _resolve(spec, mesh, scene, so101_dir: Path, gen: Path):
    """path of the STL behind an MjSpec mesh (it may be absolute, or relative to meshdir / the so101 folder)."""
    name = Path(mesh.file).name
    cands = [Path(mesh.file), Path(spec.meshdir) / mesh.file if spec.meshdir else None,
             gen / name, so101_dir / name, so101_dir / "assets" / name, Path(__file__).resolve().parent / name]
    for c in cands:
        if c is not None and c.is_file():
            return c
    try:
        return Path(scene.find_stl([so101_dir, gen, Path(__file__).resolve().parent], [name]))
    except Exception:
        return None


def apply(spec, scene, so101_dir: Path, look: str = "glass", log=print) -> int:
    """Re-skin the lamps of `spec` (call before spec.compile()).  Returns the number of lamps changed."""
    if look not in LOOKS:
        raise ValueError(f"unknown lamp look '{look}' (use: {', '.join(LOOKS)})")
    if LOOKS[look] is None:
        return 0
    so101_dir = Path(so101_dir)
    gen = so101_dir / getattr(scene, "GEN_DIRNAME", "generated")
    gen.mkdir(parents=True, exist_ok=True)

    used = sorted(set(LOOKS[look]))
    for k in used:
        rgba, sp, sh, me = MATERIALS[k]
        mat = spec.add_material(name=f"lampglass_{k}", rgba=list(rgba), specular=sp, shininess=sh)
        try:
            mat.metallic = me
        except Exception:  # older MuJoCo without PBR metallic: specular/shininess already give a metal look
            pass

    split_cache: dict[str, list[str]] = {}  # source mesh name -> names of the 3 new meshes
    changed = 0
    for i in range(1, N_LAMPS + 1):
        try:
            body = spec.body(LAMP_BODY_FMT.format(i))
        except Exception:
            body = None
        if body is None:
            log(f"[LAMP] body '{LAMP_BODY_FMT.format(i)}' not found -> skipped")
            continue
        geoms = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.group != 3 and g.meshname]
        vis = [g for g in geoms if g.contype == 0 and g.conaffinity == 0 and "col" not in g.name.lower()
               and "col" not in g.meshname.lower()]
        if not vis:
            log(f"[LAMP] halogen_{i}: no visual mesh geom found -> left unchanged")
            continue
        for g in vis:
            src = g.meshname
            if src not in split_cache:
                mesh = spec.mesh(src)
                path = _resolve(spec, mesh, scene, so101_dir, gen)
                if path is None:
                    log(f"[LAMP] cannot find the STL of mesh '{src}' -> left unchanged")
                    break
                tris = _read_stl(path)
                z = tris[:, :, 2]
                z0, z1 = float(z.min()), float(z.max())
                zc = z.mean(axis=1)
                c0, c1 = z0 + CUTS[0] * (z1 - z0), z0 + CUTS[1] * (z1 - z0)
                parts = [tris[zc < c0], tris[(zc >= c0) & (zc < c1)], tris[zc >= c1]]
                if min(len(p) for p in parts) < 4:
                    log(f"[LAMP] mesh '{src}' does not split into 3 parts -> left unchanged")
                    break
                names = []
                for k, p in enumerate(parts):
                    out = gen / f"lampglass_{Path(path).stem}_{k}.stl"
                    _write_stl(out, p)
                    m2 = spec.add_mesh(name=f"lampglass_{src}_{k}", file=str(out))
                    for attr in ("scale", "refpos", "refquat"):  # same unit scale / reference frame as the original
                        try:
                            setattr(m2, attr, getattr(mesh, attr))
                        except Exception:
                            pass
                    names.append(m2.name)
                split_cache[src] = names
            for k, (mname, mat) in enumerate(zip(split_cache[src], LOOKS[look])):
                body.add_geom(name=f"{g.name or 'lamp_vis'}_glass{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
                              material=f"lampglass_{mat}", pos=list(g.pos), quat=list(g.quat), group=g.group,
                              contype=0, conaffinity=0, density=0.0)
            g.rgba = [1.0, 1.0, 1.0, 0.0]  # original: invisible, but keeps the lamp's mass / inertia / picking
        changed += 1
    log(f"[LAMP] look '{look}' applied to {changed} lamp(s)")
    return changed
