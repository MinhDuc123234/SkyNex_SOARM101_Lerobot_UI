"""Launch the bundled MuJoCo collection window without a connected leader."""
import os
import hashlib
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path

_lock = threading.Lock()
_process = None
_process_mode = None
_gpus = None
_gpu_expiry = 0.0
LANGUAGE = 'vi'  # language of the simulator window: 'vi' or 'en' (see studio_server.remember_language)

# NVIDIA Optimus reads SHIM_MCCOMPAT when a process starts: ...1 = discrete GPU, ...0 = integrated graphics.
GPU_MODES = {'auto': '0x800000001', 'dgpu': '0x800000001', 'igpu': '0x800000000'}


# Scene layouts (saved from the 3D window by sim_scene_layout.py). Default = the scene of stimulate/test.py and
# pick_place.py: black tray (pick) at (0.18, 0.24), brown tray (place) at (0.18, -0.24), 4 lamps on a 6 cm grid.
DEFAULT_LAYOUT = {'name': 'Mặc định', 'file': '', 'black_xy': [0.18, 0.24], 'brown_xy': [0.18, -0.24],
                  'black_half': [0.069, 0.069], 'brown_half': 0.0722,
                  'lamps': {str(i + 1): [0.18 + dx, 0.24 + dy, 0.0] for i, (dx, dy) in
                            enumerate([(-0.03, -0.03), (0.03, -0.03), (-0.03, 0.03), (0.03, 0.03)])}}
LAYOUT_LIMIT_M = 0.8


def layout_slug(name):
    import unicodedata
    text = str(name or '').strip().replace('đ', 'd').replace('Đ', 'D')
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', text).strip('._-')[:60]


def _layout_dir(data_dir):
    return Path(data_dir) / 'scene_layouts'


def read_layout(data_dir, file):
    slug = layout_slug(file)
    path = _layout_dir(data_dir) / (slug + '.json')
    if not slug or not path.is_file():
        raise ValueError('Không tìm thấy bố trí cảnh đã chọn. Bấm "Làm mới" rồi chọn lại.')
    import json
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        for key in ('black_xy', 'brown_xy'):
            xy = [float(v) for v in data[key]]
            if len(xy) != 2 or max(abs(v) for v in xy) > LAYOUT_LIMIT_M:
                raise ValueError(key)
            data[key] = xy
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(f'File bố trí {path.name} bị hỏng.')
    data['file'] = slug
    return path, data


def list_layouts(data_dir):
    import json
    out = []
    folder = _layout_dir(data_dir)
    for path in sorted(folder.glob('*.json')) if folder.is_dir() else []:
        try:
            _, data = read_layout(data_dir, path.stem)
        except ValueError:
            continue
        out.append(data)
    out.sort(key=lambda d: str(d.get('saved_at', '')), reverse=True)
    return {'default': DEFAULT_LAYOUT, 'layouts': out}


def delete_layout(data_dir, file):
    path, _ = read_layout(data_dir, file)
    path.unlink()
    return {'ok': True}


def display_adapters():
    """Names of the graphics adapters from the Windows display API: immediate, also while the PC is busy."""
    import ctypes
    from ctypes import wintypes

    class Device(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('name', wintypes.WCHAR * 32), ('text', wintypes.WCHAR * 128),
                    ('flags', wintypes.DWORD), ('id', wintypes.WCHAR * 128), ('key', wintypes.WCHAR * 128)]
    names, device = [], Device()
    device.cb = ctypes.sizeof(device)
    for index in range(64):
        if not ctypes.windll.user32.EnumDisplayDevicesW(None, index, ctypes.byref(device), 0):
            break
        if device.id.upper().startswith('PCI') and device.text and device.text not in names:
            names.append(device.text)
    return names


def detect_gpus():
    """Graphics adapters Windows reports, split into discrete (NVIDIA / Radeon RX) and integrated (in the CPU)."""
    global _gpus, _gpu_expiry
    if _gpus is not None and time.monotonic() < _gpu_expiry:
        return _gpus

    def query(cmd):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                                    timeout=4, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode == 0:
                return [line.strip() for line in result.stdout.splitlines() if line.strip()]
        except (OSError, subprocess.SubprocessError):
            pass
        return []

    names = []
    if os.name == 'nt':
        names = display_adapters()
        if not names:  # slow on a busy PC, so only when the display API knows nothing
            names = query(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'])
            names += [name for name in query(['powershell.exe', '-NoProfile', '-Command',
                                              '(Get-CimInstance Win32_VideoController).Name']) if name not in names]
    discrete = [n for n in names if 'NVIDIA' in n.upper() or re.search(r'RADEON.*\b(RX|PRO)\b', n.upper())]
    integrated = [n for n in names if n not in discrete and 'BASIC' not in n.upper()]
    _gpu_expiry = time.monotonic() + 30 if discrete or integrated else 0.0
    _gpus = {'discrete': discrete, 'integrated': integrated,
             'optimus': any('NVIDIA' in n.upper() for n in discrete) and bool(integrated)}
    return _gpus


SIM_CAMERAS = ('top', 'side', 'opposite', 'wrist', 'front')
_policy = {}  # port / token of the simulator started for model runs


def policy_sim(root, data_dir, settings):
    """Simulator for a 'model chạy mô phỏng' run: started on demand, reused by the next runs while it stays open."""
    with _lock:
        running = _process is not None and _process.poll() is None
        if running and _policy.get('pid') == _process.pid:
            return {**_policy, 'started': False}
        if running:
            raise ValueError('Simulator đang mở để thu dữ liệu hoặc sắp xếp cảnh. Bấm "Về VISTA" trên thanh nổi '
                             'của simulator để đóng nó, rồi chạy lại model.')
    import secrets
    import socket
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    token = secrets.token_hex(16)
    result = launch(root, data_dir, {**settings, 'mode': 'policy', 'policy_port': port, 'policy_token': token})
    with _lock:
        _policy.clear()
        _policy.update(port=port, token=token, pid=result['pid'])
    return {**_policy, 'started': True}


def sim_python(root):
    """Python 3.12 for the simulator: the copy bundled in runtime/python312 (portable package) or uv's install."""
    bundled = Path(root) / "runtime" / "python312" / "python.exe"
    uv = Path(os.environ.get("APPDATA", "")) / "uv" / "python" / "cpython-3.12-windows-x86_64-none" / "python.exe"
    return bundled if bundled.exists() or not uv.exists() else uv


def launch(root, data_dir, settings):
    global _process, _process_mode
    with _lock:
        if _process is not None and _process.poll() is None:
            if settings.get('mode') == 'scripted' and _process_mode != 'scripted':
                raise ValueError('Simulator đang mở ở chế độ khác. Hãy đóng simulator trước khi chạy bộ điều khiển.')
            return {"ok": True, "already_running": True, "pid": _process.pid}
        sim_dir = Path(root) / "stimulate" / "stimulate"
        script = sim_dir / "collect_ui.py"
        packages = sim_dir / "venv" / "Lib" / "site-packages"
        python = sim_python(root)
        for path in (script, packages, python):
            if not path.exists():
                raise ValueError(f"Không tìm thấy thành phần simulator: {path}")
        gpu = str(settings.get('gpu') or 'auto')
        if gpu not in GPU_MODES:
            raise ValueError('Chọn card đồ họa: auto, dgpu hoặc igpu.')
        layout_env, layout_args, layout_name = {}, [], ''
        if settings.get('layout'):
            layout_path, layout = read_layout(data_dir, settings['layout'])
            layout_env['SKYNEX_SCENE_LAYOUT'] = str(layout_path)
            layout_name = str(layout.get('name') or layout['file'])
            (bx, by), (rx, ry) = layout['black_xy'], layout['brown_xy']
            layout_args = ['--tray-x', f'{bx:.4f}', '--tray-y', f'{by:.4f}', '--zone-x', f'{rx:.4f}', '--zone-y', f'{ry:.4f}']

        def spawn(args, extra_env):
            env = os.environ.copy()
            env["PYTHONPATH"] = str(packages)
            env["PYTHONUTF8"] = "1"
            env["SKYNEX_PARENT_PID"] = str(os.getpid())
            env.setdefault("SKYNEX_PORT", "8765")  # same default as studio_server
            # Laptops with NVIDIA Optimus: choose which GPU renders MuJoCo (Intel UHD: ~175 ms per frame for 3 cams, RTX: ~7 ms)
            env["SHIM_MCCOMPAT"] = GPU_MODES[gpu]
            env.update(extra_env)
            env['SKYNEX_LANGUAGE'] = LANGUAGE
            if settings.get('mode') in ('scripted','policy'):
                from sim_web_bridge import prepare
                env['SKYNEX_SIM_WEB_TOKEN'] = prepare()
            Path(data_dir).mkdir(parents=True, exist_ok=True)
            logfile = Path(data_dir) / "simulator_launch.log"
            with logfile.open("w", encoding="utf-8") as log:
                return logfile, subprocess.Popen(
                    [str(python), "-B", str(Path(root) / 'collect_toolbar_entry.py'),
                     *([] if '--cams' in args else ["--cams", "top,side,opposite"]), *args],
                    cwd=str(sim_dir), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )

        def started(logfile, process):
            global _process, _process_mode
            _process = process
            _process_mode = settings.get('mode') or 'collect'
            time.sleep(1)
            if process.poll() is not None:
                detail = logfile.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"Simulator không khởi động được: {detail or 'kiểm tra simulator_launch.log'}")
            return {"ok": True, "already_running": False, "pid": process.pid}

        if settings.get('mode') == 'policy':
            (Path(data_dir) / 'collect_status.json').unlink(missing_ok=True)
            env = {**layout_env, 'SKYNEX_SCENE_MODE': 'policy', 'SKYNEX_POLICY_PORT': str(int(settings['policy_port'])),
                   'SKYNEX_POLICY_TOKEN': str(settings['policy_token'])}
            # all cameras, so any model camera can be mapped to any of them (only the mapped ones are sent)
            args = layout_args + ['--cams', ','.join(SIM_CAMERAS)]
            return started(*spawn(args, env))

        if settings.get('mode') == 'scripted':
            env = {**layout_env, 'SKYNEX_SCENE_MODE': 'scripted', 'SKYNEX_RUN_SECONDS': str(int(settings.get('duration') or 0))}
            return started(*spawn(layout_args, env))

        if settings.get('mode') == 'setup':
            scene_name = str(settings.get('scene_name') or '').strip()
            slug = layout_slug(scene_name)
            if not slug or len(scene_name) > 60:
                raise ValueError('Đặt tên cho bố trí cảnh (chữ, số; tối đa 60 ký tự).')
            (Path(data_dir) / 'collect_status.json').unlink(missing_ok=True)
            _layout_dir(data_dir).mkdir(parents=True, exist_ok=True)
            env = {**layout_env, 'SKYNEX_SCENE_MODE': 'setup', 'SKYNEX_SCENE_NAME': scene_name,
                   'SKYNEX_SCENE_FILE': str(_layout_dir(data_dir) / (slug + '.json'))}
            return started(*spawn(layout_args, env))

        existing = None
        if settings.get('existing') == '__none__':
            raise ValueError('Chọn một dataset có sẵn trong danh sách, hoặc chọn "Tạo dataset mới".')
        if settings.get('existing'):
            from collect_hub import local_datasets
            wanted = Path(str(settings['existing'])).expanduser()
            for item in local_datasets(data_dir)['datasets']:
                if Path(item['root']).resolve() == wanted.resolve():
                    existing = item
                    break
            if existing is None:
                raise ValueError('Không tìm thấy dataset đã chọn trên máy. Bấm "Làm mới" rồi chọn lại.')
            if existing['sim_problem']:
                raise ValueError('Simulator không ghi tiếp vào dataset này được: ' + existing['sim_problem'] + '.')
            settings = {**settings, 'name': existing['repo'], 'path': existing['root'], 'fps': int(existing['fps'])}
        name = str(settings.get('name', '')).strip() or ('dataset_' + uuid.uuid4().hex[:8])
        valid_repo = re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?', name)
        if valid_repo:
            repo = name if '/' in name else 'local/' + name
        else:
            digest = hashlib.sha256(name.encode('utf-8')).hexdigest()[:12]
            repo = 'local/dataset_' + digest
        task = str(settings.get('task', '')).strip()
        if not task or len(task) > 1000:
            raise ValueError('Nhập mô tả task, tối đa 1000 ký tự.')
        def number(key, low, high):
            value = settings.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f'Thông số {key} phải là số nguyên trong khoảng {low}–{high}.')
            return str(value)
        args = ['--repo-id', repo, '--task', task, '--episodes', number('episodes', 1, 9999),
                '--fps', number('fps', 1, 60), '--episode-time', number('duration', 1, 3600),
                '--reset-time', number('reset', 0, 600)]
        save_root = str(settings.get('path', '')).strip()
        if not save_root and not valid_repo:
            folder = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name).rstrip(' .')
            folder = folder[:100].rstrip(' .')
            reserved = re.fullmatch(r'(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?', folder)
            if not folder or reserved:
                folder = 'dataset'
            if folder != name:
                folder += '_' + digest
            hf_home = Path(os.environ.get('HF_LEROBOT_HOME', Path.home() / '.cache' / 'huggingface' / 'lerobot')).expanduser()
            save_root = str(hf_home / 'local' / folder)
        if save_root:
            args += ['--root', save_root]
        lerobot_home = Path(os.environ.get('HF_LEROBOT_HOME', Path.home() / '.cache' / 'huggingface' / 'lerobot')).expanduser()
        dataset_root = Path(save_root).expanduser() if save_root else lerobot_home / repo
        if existing is None and (dataset_root / 'meta' / 'info.json').is_file():
            raise ValueError(f'Đã có dataset "{name}" tại {dataset_root}. Chọn "Dùng dataset có sẵn" để ghi tiếp, '
                             'hoặc đặt tên khác để tạo mới.')
        logfile, process = spawn(args + layout_args, layout_env)
        from collect_hub import write_last_launch
        (Path(data_dir) / 'collect_status.json').unlink(missing_ok=True)
        write_last_launch(data_dir, {'name': name, 'repo': repo, 'root': str(dataset_root), 'task': task,
                                     'episodes': int(settings['episodes']), 'fps': int(settings['fps']), 'gpu': gpu,
                                     'layout': layout_name, 'launched_at': time.strftime('%Y-%m-%d %H:%M:%S')})
        return started(logfile, process)
