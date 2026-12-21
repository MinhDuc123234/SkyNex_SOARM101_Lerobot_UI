"""Make a copied SkyNex folder work on this machine (run by Mo_SkyNex_Windows.cmd before the server starts).

Only standard library: it runs with the bundled runtime\\python312 before the venvs are usable.
  1. Python environments: a venv's pyvenv.cfg (and uv's python.exe trampoline) name the Python it was made
     from by absolute path. When that Python is missing (other machine / other user), point the venv at
     runtime\\python312 and use CPython's standard venv launcher.
  2. Saved paths: studio_data_windows stores absolute paths (models in library.json, ...). If the folder or the
     user's home moved, rewrite the old prefix to the new one.
  3. Leader / follower calibration and datasets brought along in portable_extras\\ are copied into LeRobot's
     folder (HF_LEROBOT_HOME) when they are not there yet; existing files are never overwritten.
"""
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / 'runtime' / 'python312'
DATA = Path(os.environ.get('SKYNEX_DATA_DIR') or ROOT / 'studio_data_windows')
MARKER = DATA / 'skynex_root.json'
EXTRAS = ROOT / 'portable_extras'
VENVS = (ROOT / '.venv-windows', ROOT / 'stimulate' / 'stimulate' / 'venv')


def say(text):
    print('[SkyNex] ' + text, flush=True)


def lerobot_home():
    return Path(os.environ.get('HF_LEROBOT_HOME', Path.home() / '.cache' / 'huggingface' / 'lerobot')).expanduser()


def fix_venv(venv, runtime=RUNTIME):
    """Point pyvenv.cfg at the bundled Python when the recorded one does not exist. Returns True if changed."""
    cfg = venv / 'pyvenv.cfg'
    if not cfg.is_file() or not (runtime / 'python.exe').is_file():
        return False
    lines = cfg.read_text(encoding='utf-8').splitlines()
    home = next((l.split('=', 1)[1].strip() for l in lines if l.split('=', 1)[0].strip() == 'home'), '')
    if home and (Path(home) / 'python.exe').is_file():
        return False
    out = [l for l in lines if l.split('=', 1)[0].strip() != 'home']
    out.insert(0, f'home = {runtime}')
    cfg.write_text('\n'.join(out) + '\n', encoding='utf-8')
    # uv makes Scripts\python.exe a trampoline with the old Python's path built in; CPython's own venv
    # launcher reads pyvenv.cfg instead, so it follows the new home.
    for name in ('python.exe', 'pythonw.exe'):
        launcher = runtime / 'Lib' / 'venv' / 'scripts' / 'nt' / name
        if launcher.is_file() and (venv / 'Scripts').is_dir():
            shutil.copy2(launcher, venv / 'Scripts' / name)
    return True


def swap_prefix(value, pairs):
    """Replace a moved folder prefix in a path string (Windows paths: case-insensitive, either slash)."""
    for old, new in pairs:
        if not old or old == new:
            continue
        v, o = value.replace('/', '\\'), old.replace('/', '\\').rstrip('\\')
        if v.lower() == o.lower():
            return new
        if v.lower().startswith(o.lower() + '\\'):
            return new.rstrip('\\') + v[len(o):]
    return value


def rewrite(obj, pairs):
    if isinstance(obj, str):
        return swap_prefix(obj, pairs)
    if isinstance(obj, list):
        return [rewrite(x, pairs) for x in obj]
    if isinstance(obj, dict):
        return {k: rewrite(v, pairs) for k, v in obj.items()}
    return obj


def relocate_data(data=DATA, marker=MARKER, root=ROOT, home=None):
    """Rewrite saved absolute paths when the folder or the home directory moved. Returns the files changed."""
    home = str(home or Path.home())
    here = {'root': str(root), 'home': home}
    try:
        before = json.loads(marker.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        before = None
    changed = []
    if before:
        pairs = [(before.get('root', ''), here['root']), (before.get('home', ''), here['home'])]
        pairs.sort(key=lambda p: -len(p[0]))  # the longer prefix first (a root inside home)
        files = list(data.glob('*.json')) + list((data / 'scene_layouts').glob('*.json'))
        for path in files:
            if path == marker:
                continue
            try:
                old = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            new = rewrite(old, pairs)
            if new != old:
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding='utf-8')
                os.replace(tmp, path)
                changed.append(path.name)
    if before != here:
        data.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(here, ensure_ascii=False, indent=2), encoding='utf-8')
    return changed


def copy_missing(src, dst):
    """Copy files from src into dst that dst does not have. Returns how many files were copied."""
    n = 0
    if not src.is_dir():
        return 0
    for f in src.rglob('*'):
        if f.is_file():
            target = dst / f.relative_to(src)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
                n += 1
    return n


def restore_extras(extras=EXTRAS, home=None):
    home = home or lerobot_home()
    cal = copy_missing(extras / 'lerobot_calibration', home / 'calibration')
    if cal:
        say(f'Đã chép {cal} file calibration vào {home / "calibration"}')
    sets = extras / 'lerobot_datasets'
    if sets.is_dir():
        for ds in sorted(p for p in sets.glob('*/*') if (p / 'meta' / 'info.json').is_file()):
            target = home / ds.relative_to(sets)
            if not target.exists():
                say(f'Đang chép dataset {ds.relative_to(sets).as_posix()} (lần đầu, có thể lâu)…')
                shutil.copytree(ds, target)


def main():
    for venv in VENVS:
        if fix_venv(venv):
            say(f'Đã trỏ {venv.name} sang Python đi kèm ({RUNTIME})')
    if not (ROOT / '.venv-windows' / 'pyvenv.cfg').is_file():
        say('Thiếu thư mục .venv-windows: hãy chép đủ cả thư mục SkyNex.')
        return 1
    changed = relocate_data()
    if changed:
        say('Đã cập nhật đường dẫn trong: ' + ', '.join(changed))
    try:
        restore_extras()
    except OSError as e:
        say(f'Không chép được calibration/dataset đi kèm: {e}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
