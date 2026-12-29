"""Scene layouts for the collection simulator: where the trays and the lamps start.

A layout is saved from the 3D window into SKYNEX_DATA_DIR/scene_layouts/<name>.json and reused by the next
collection: the trays are built at the saved place and every episode reset puts the lamps back to the saved poses.
Pinned / saved lamp poses are absolute; without one a reset puts the lamps into the black tray wherever it is.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

LIMIT_M = 0.8  # positions further than this from the robot base are rejected


def layout_dir():
    folder = os.environ.get('SKYNEX_DATA_DIR')
    return Path(folder) / 'scene_layouts' if folder else None


def slug(name):
    """Same file name as collect_sim_launcher.layout_slug (đ -> d, accents dropped)."""
    import unicodedata
    text = str(name or '').strip().replace('đ', 'd').replace('Đ', 'D')
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()
    text = re.sub(r'[^A-Za-z0-9_.-]+', '_', text).strip('._-')
    return text[:60] or 'layout'


def capture(app):
    w = app.w
    lamps = {}
    for i, a in sorted(w.lamp_qadr.items()):
        pose = np.array(w.data.qpos[a:a + 7], dtype=float)
        pose[3:7] /= max(np.linalg.norm(pose[3:7]), 1e-9)
        lamps[str(i)] = [round(float(v), 5) for v in pose]
    return {'black_xy': [round(float(v), 4) for v in w.black_xy],
            'brown_xy': [round(float(v), 4) for v in w.brown_xy], 'lamps': lamps}


def problems(data):
    """Lamps that cannot be a reset pose (fell off the table, outside the reachable area of the file format)."""
    bad = []
    for key, pose in data['lamps'].items():
        if max(abs(pose[0]), abs(pose[1])) > LIMIT_M or not -0.02 < pose[2] < 0.5:
            bad.append(int(key))
    return bad


def save(app, name, path=None):
    """Write the current scene to `path` (default: SKYNEX_DATA_DIR/scene_layouts/<slug>.json)."""
    data = capture(app)
    bad = problems(data)
    if bad:
        raise ValueError('lamp ' + ', '.join(map(str, bad)) + ' fell off the table or is too far away')
    if path is None:
        folder = layout_dir()
        if folder is None:
            raise RuntimeError('SKYNEX_DATA_DIR is not set')
        path = folder / (slug(name) + '.json')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.update(name=str(name), saved_at=time.strftime('%Y-%m-%d %H:%M:%S'),
                black_half=[round(float(v), 4) for v in app.w.black_half])
    pp = sys.modules.get('pick_place')
    if pp is not None and getattr(pp, 'PLACE', {}).get('half'):
        data['brown_half'] = round(float(pp.PLACE['half']), 4)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)
    return path, data


def load(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    for key in ('black_xy', 'brown_xy'):
        xy = [float(v) for v in data[key]]
        if len(xy) != 2 or max(abs(v) for v in xy) > LIMIT_M:
            raise ValueError(f'{key} out of range')
        data[key] = xy
    lamps = {}
    for key, pose in (data.get('lamps') or {}).items():
        pose = [float(v) for v in pose]
        if len(pose) != 7 or max(abs(pose[0]), abs(pose[1])) > LIMIT_M or not -0.05 < pose[2] < 0.5:
            raise ValueError(f'lamp {key} out of range')
        lamps[int(key)] = np.array(pose)
    data['lamps'] = lamps
    return data


def remember_defaults(app):
    """After setup_world(): the fresh world has the lamps in a 2 x 2 grid in the black tray. Keep those homes (relative
    to the tray) for 'lamps back to the black tray'."""
    app.default_lamp_home = {i: h.copy() for i, h in app.lamp_home.items()}
    app.default_lamp_home_black = np.array(app.lamp_home_black, dtype=float)


def reset_targets(app):
    """Where the next reset puts every lamp (absolute poses).
    - a pinned pose / opened layout (app.scene_layout): exactly there, even if a tray was moved since;
    - otherwise: into the black tray, wherever the tray is now."""
    w = app.w
    black = np.array(w.black_xy, dtype=float)
    layout = getattr(app, 'scene_layout', None)
    out = {}
    for i in w.lamp_qadr:
        if layout is not None and i in layout['lamps']:
            out[i] = np.array(layout['lamps'][i], dtype=float)
        else:
            h = np.array(app.default_lamp_home[i], dtype=float)
            h[:2] += black - app.default_lamp_home_black
            out[i] = h
    return out


def set_reset_homes(app):
    """Call right before the simulator's reset_lamps() (which puts lamp_home relative to lamp_home_black)."""
    app.lamp_home = reset_targets(app)
    app.lamp_home_black = np.array(app.w.black_xy, dtype=float)


def lamps_in_air(app, max_z=0.06):
    """Lamps that are lifted or still moving (their pose cannot be a reset pose)."""
    w = app.w
    out = []
    for i, a in w.lamp_qadr.items():
        da = w.lamp_dadr[i]
        if w.data.qpos[a + 2] > max_z or np.abs(w.data.qvel[da:da + 3]).max() > 0.05:
            out.append(i)
    return out


def pin_current(app, name):
    """The scene as it is now becomes the pose every following reset returns to."""
    data = capture(app)
    bad = problems(data)
    if bad:
        raise ValueError('lamp ' + ', '.join(map(str, bad)) + ' fell off the table or is too far away')
    return {'name': name, 'black_xy': data['black_xy'], 'brown_xy': data['brown_xy'],
            'lamps': {int(k): np.array(v) for k, v in data['lamps'].items()}}
