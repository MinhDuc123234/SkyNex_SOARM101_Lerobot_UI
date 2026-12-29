"""Placement guide for the collection simulator (3D window only, never in the recorded cameras).

While a lamp is held by the gripper, a thin line drops from the lamp base straight down to the surface below and
a disc marks where the lamp would land.  The nearest pocket of the brown tray gets a ring.  Colours:
green = the lamp would drop into the pocket, yellow = close, orange = not over a pocket yet.
"""
import mujoco
import numpy as np

GOOD_MM = 2.0  # base centre within this distance of the pocket centre -> green
NEAR_MM = 6.0  # -> yellow
RING_RANGE_M = 0.05  # show the target ring when the lamp is within this distance of a pocket
TILT_WARN_DEG = 6.0  # lamp axis tilted more than this from vertical -> never green

GREEN = (0.20, 0.90, 0.35, 0.85)
YELLOW = (1.00, 0.82, 0.15, 0.85)
ORANGE = (1.00, 0.25, 0.05, 0.85)
LINE = (1.00, 1.00, 1.00, 0.55)
_EYE = np.eye(3).ravel()


class PlaceGuide:
    def __init__(self, model, pockets, pocket_radius, tray_top):
        self.model = model
        self.lamp_bodies = {i: model.body(f'halogen_{i}').id for i in range(1, 5)}
        self.tray = model.body('place_tray').id
        self.pockets = np.array([(x, y) for x, y in pockets], dtype=float)  # in the tray body frame
        self.radius = float(pocket_radius)
        self.top = float(tray_top)
        self.text = ''
        self._geomid = np.zeros(1, dtype=np.int32)

    @classmethod
    def from_sim(cls, model, pp):
        place = pp.PLACE
        return cls(model, place['pockets'], place['radius'], place['height'])

    def _pockets_world(self, data):
        pos = data.xpos[self.tray]
        rot = data.xmat[self.tray].reshape(3, 3)
        local = np.c_[self.pockets, np.zeros(len(self.pockets))]
        return pos + local @ rot.T

    def measure(self, data, lamp):
        """Where the held lamp would land and how far that is from the nearest pocket."""
        body = self.lamp_bodies[lamp]
        base = data.xpos[body].copy()
        axis = data.xmat[body].reshape(3, 3)[:, 2]
        tilt = float(np.degrees(np.arccos(np.clip(abs(axis[2]), -1.0, 1.0))))
        dist = mujoco.mj_ray(self.model, data, base + [0, 0, 0.002], np.array([0.0, 0.0, -1.0]),
                             None, 1, body, self._geomid)
        ground = base.copy()
        ground[2] = base[2] + 0.002 - dist if dist >= 0 else 0.0
        pockets = self._pockets_world(data)
        offsets = pockets[:, :2] - base[:2]
        k = int(np.argmin(np.linalg.norm(offsets, axis=1)))
        return {'base': base, 'ground': ground, 'tilt': tilt, 'pocket': pockets[k],
                'pocket_index': k, 'offset_mm': float(np.linalg.norm(offsets[k]) * 1000.0),
                'height_mm': float((base[2] - ground[2]) * 1000.0)}

    def draw(self, scn, data, lamp):
        if lamp is None or lamp not in self.lamp_bodies:
            self.text = ''
            return
        m = self.measure(data, lamp)
        off, tilt = m['offset_mm'], m['tilt']
        if off <= GOOD_MM and tilt <= TILT_WARN_DEG:
            colour, verdict = GREEN, 'in hole'
        elif off <= NEAR_MM:
            colour, verdict = YELLOW, 'near'
        else:
            colour, verdict = ORANGE, 'not over hole'
        base, ground = m['base'], m['ground']
        if m['height_mm'] > 1.0:
            _connector(scn, base, ground + [0, 0, 0.0008], 0.0007, LINE)
        _disc(scn, ground + [0, 0, 0.0008], self.radius * 0.9, colour)
        if off <= RING_RANGE_M * 1000.0:
            centre = np.r_[m['pocket'][:2], self.top + 0.0006]
            _ring(scn, centre, self.radius + 0.0015, 0.0012, colour)
        self.text = (f"place lamp: hole offset {off:4.1f} mm · tilt {tilt:3.1f}° · height {m['height_mm']:3.0f} mm  ->  {verdict}")


def _add(scn, kind, size, pos, mat, rgba):
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, kind, np.asarray(size, float), np.asarray(pos, float), np.asarray(mat, float),
                        np.asarray(rgba, np.float32))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    g.emission = 0.35
    scn.ngeom += 1
    return g


def _connector(scn, a, b, width, rgba):
    g = _add(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, [width, 0, 0], a, _EYE, rgba)
    if g is not None:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))


def _disc(scn, centre, radius, rgba):
    _add(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [radius, 0.0004, 0], centre, _EYE, rgba)


def _ring(scn, centre, radius, width, rgba, segments=28):
    for k in range(segments):
        a0, a1 = 2 * np.pi * k / segments, 2 * np.pi * (k + 1) / segments
        p0 = centre + [radius * np.cos(a0), radius * np.sin(a0), 0]
        p1 = centre + [radius * np.cos(a1), radius * np.sin(a1), 0]
        _connector(scn, p0, p1, width / 2, rgba)
