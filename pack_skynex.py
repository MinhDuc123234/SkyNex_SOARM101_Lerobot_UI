"""Pack SkyNex (code, 3D simulator, Python environments, settings) to carry it to another Windows machine.

    python pack_skynex.py                      # asks what to include, then writes a .zip
    python pack_skynex.py --dest E:\\ --models --datasets --folder --yes
    python pack_skynex.py --dry-run            # only list what would be packed and its size

Always included: SkyNex code and UI, stimulate\\ (MuJoCo scene + its venv), .venv-windows, runtime\\python312
(a copy of the Python 3.12 both venvs were made from), studio_data_windows settings, calibration, scene layouts,
and LeRobot's calibration folder (leader/follower used by the simulator).
Optional: the models of the library (--models) and the local LeRobot datasets (--datasets).
Never included: studio_data\\ (old WSL edition), stimulate.zip, __pycache__, logs, *.bak.
On the other machine: unzip, then double-click Mo_SkyNex_Windows.cmd (portable_setup.py fixes the paths).
"""
import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'studio_data_windows'
UV_PY312 = Path(os.environ.get('APPDATA', '')) / 'uv' / 'python' / 'cpython-3.12-windows-x86_64-none'
TOP_SKIP = {'studio_data', 'studio_data_windows', 'stimulate.zip', 'runtime', 'portable_extras', '.git', 'cap_nhat_sao_luu',
            '__pycache__', '.pytest_cache'}
NAME_SKIP = {'__pycache__', '.pytest_cache'}
SUFFIX_SKIP = {'.bak', '.pyc.tmp', '.log'}
DATA_SKIP = {'collect_status.json', 'simulator_launch.log', 'skynex_root.json'}
STORE = {'.mp4', '.safetensors', '.parquet', '.png', '.jpg', '.jpeg', '.zip', '.gz', '.bin', '.pt', '.pth', '.whl'}


def lerobot_home():
    return Path(os.environ.get('HF_LEROBOT_HOME', Path.home() / '.cache' / 'huggingface' / 'lerobot')).expanduser()


def walk(src, arc, skip_names=NAME_SKIP):
    """(file, archive path) for every file under src, skipping caches and backups."""
    if src.is_file():
        yield src, arc
        return
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if d not in skip_names]
        for name in filenames:
            f = Path(dirpath) / name
            if f.suffix.lower() in SUFFIX_SKIP:
                continue
            yield f, arc / f.relative_to(src)


def library_models():
    """Model folders the library points at (only those inside studio_data_windows)."""
    try:
        entries = json.loads((DATA / 'library.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    out = set()
    for e in entries if isinstance(entries, list) else []:
        try:
            rel = Path(str(e.get('path', ''))).resolve().relative_to(DATA.resolve()).parts
        except ValueError:
            continue  # a model outside SkyNex (e.g. Hugging Face cache): import it again on the new machine
        if len(rel) >= 2 and rel[0] == 'models' and (DATA / 'models' / rel[1]).is_dir():
            out.add(DATA / 'models' / rel[1])
    return sorted(out)


def local_datasets():
    home = lerobot_home()
    return sorted(p.parent.parent for p in home.glob('*/*/meta/info.json')
                  if p.parent.parent.parent.name not in ('calibration', 'outputs', 'inference_logs'))


def plan(models, datasets):
    """List of (file, archive path inside SkyNex/)."""
    items = []
    for entry in sorted(ROOT.iterdir()):
        if entry.name in TOP_SKIP or entry.suffix.lower() in SUFFIX_SKIP:
            continue
        items += walk(entry, Path(entry.name))
    runtime = ROOT / 'runtime' / 'python312'
    runtime_src = runtime if (runtime / 'python.exe').is_file() else UV_PY312.resolve()
    if not (runtime_src / 'python.exe').is_file():
        raise SystemExit(f'Không tìm thấy Python 3.12 để đóng gói kèm (đã tìm {runtime} và {UV_PY312}).')
    items += walk(runtime_src, Path('runtime/python312'))
    for f in sorted(DATA.iterdir()) if DATA.is_dir() else []:
        if f.name in DATA_SKIP or f.name == 'models':
            continue
        items += walk(f, Path('studio_data_windows') / f.name)
    if models:
        for m in library_models():
            items += walk(m, Path('studio_data_windows') / m.relative_to(DATA))
    cal = lerobot_home() / 'calibration'
    if cal.is_dir():
        items += walk(cal, Path('portable_extras/lerobot_calibration'))
    if datasets:
        for ds in local_datasets():
            items += walk(ds, Path('portable_extras/lerobot_datasets') / ds.relative_to(lerobot_home()))
    return items


def marker():
    return json.dumps({'root': str(ROOT), 'home': str(Path.home())}, ensure_ascii=False, indent=2)


def size_text(n):
    return f'{n / 1024 ** 3:.2f} GB' if n >= 1024 ** 3 else f'{n / 1024 ** 2:.0f} MB'


def ask(question, default):
    hint = 'C/k' if default else 'c/K'
    answer = input(f'{question} [{hint}]: ').strip().lower()
    return default if not answer else answer in ('c', 'co', 'có', 'y', 'yes')


def main():
    ap = argparse.ArgumentParser(description='Đóng gói SkyNex để chép sang máy khác.')
    ap.add_argument('--dest', help='thư mục đặt bản đóng gói (mặc định: thư mục cha của SkyNex)')
    ap.add_argument('--models', action='store_true', help='kèm các model trong thư viện')
    ap.add_argument('--datasets', action='store_true', help='kèm dataset LeRobot trong máy')
    ap.add_argument('--folder', action='store_true', help='chép thành thư mục thay vì file .zip')
    ap.add_argument('--yes', action='store_true', help='không hỏi')
    ap.add_argument('--dry-run', action='store_true', help='chỉ liệt kê, không ghi gì')
    a = ap.parse_args()
    interactive = not (a.yes or a.dry_run) and sys.stdin.isatty()
    if interactive:
        sizes = sum(f.stat().st_size for m in library_models() for f, _ in walk(m, Path()))
        a.models = ask(f'Kèm {len(library_models())} model trong thư viện ({size_text(sizes)})?', True)
        sets = local_datasets()
        sizes = sum(f.stat().st_size for d in sets for f, _ in walk(d, Path()))
        a.datasets = ask(f'Kèm {len(sets)} dataset LeRobot trong máy ({size_text(sizes)})?', False)
        a.folder = not ask('Nén thành 1 file .zip? (Không = chép ra thư mục)', True)

    items = plan(a.models, a.datasets)
    total = sum(f.stat().st_size for f, _ in items)
    dest = Path(a.dest).expanduser() if a.dest else ROOT.parent
    stamp = time.strftime('%Y%m%d')
    target = dest / (f'SkyNex_mang_di_{stamp}' if a.folder else f'SkyNex_mang_di_{stamp}.zip')
    groups = {}
    for f, arc in items:
        key = '/'.join(arc.parts[:2]) if arc.parts[0] in ('studio_data_windows', 'portable_extras', 'stimulate',
                                                           'runtime') else arc.parts[0]
        groups[key] = groups.get(key, 0) + f.stat().st_size
    print(f'Sẽ đóng gói {len(items)} file, {size_text(total)} chưa nén:')
    for key, n in sorted(groups.items(), key=lambda kv: -kv[1])[:20]:
        print(f'  {size_text(n):>9}  {key}')
    print(f'Đích: {target}')
    if a.dry_run:
        return 0
    if target.exists():
        raise SystemExit(f'Đã có {target}. Xoá hoặc đổi tên nó trước.')
    free = shutil.disk_usage(dest).free
    if free < total * 1.05:
        raise SystemExit(f'Ổ đích chỉ còn {size_text(free)}, cần khoảng {size_text(total)}.')
    if interactive and not ask('Bắt đầu?', True):
        return 1

    t0, done, last = time.time(), 0, 0.0
    def progress(n):
        nonlocal done, last
        done += n
        if time.time() - last > 2:
            last = time.time()
            print(f'  {done * 100 // max(total, 1):3d}%  {size_text(done)} / {size_text(total)}', flush=True)

    if a.folder:
        base = target / 'SkyNex'
        for f, arc in items:
            out = base / arc
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out)
            progress(f.stat().st_size)
        (base / 'studio_data_windows').mkdir(parents=True, exist_ok=True)
        (base / 'studio_data_windows' / 'skynex_root.json').write_text(marker(), encoding='utf-8')
    else:
        part = target.with_suffix('.zip.part')
        with zipfile.ZipFile(part, 'w', allowZip64=True) as z:
            for f, arc in items:
                store = f.suffix.lower() in STORE
                z.write(f, ('SkyNex' / arc).as_posix(), compress_type=zipfile.ZIP_STORED if store else zipfile.ZIP_DEFLATED,
                        compresslevel=None if store else 1)
                progress(f.stat().st_size)
            z.writestr('SkyNex/studio_data_windows/skynex_root.json', marker())
        os.replace(part, target)
    print(f'Xong sau {int(time.time() - t0)} giây: {target}')
    print('Trên máy mới: giải nén, mở thư mục SkyNex, bấm đúp Mo_SkyNex_Windows.cmd (xem HUONG_DAN_CHUYEN_MAY.md).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
