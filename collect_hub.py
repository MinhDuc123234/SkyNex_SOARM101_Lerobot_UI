"""Collect Data: session status, Hugging Face account and dataset upload for the SkyNex server."""
import json
import os
import re
import threading
import time
import unicodedata
from pathlib import Path

REPO_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}')
ACTIVE_STATES = ('recording', 'paused', 'reset', 'saving')
_lock = threading.Lock()
_account = {'checked': 0.0, 'token_hint': None, 'user': None, 'error': None}


SIM_CAMERAS = ('top', 'side', 'opposite')  # what collect_sim_launcher records (--cams), 640x480
SIM_IMAGE_SHAPE = [480, 640, 3]
SKIP_DIRS = {'outputs', 'calibration', '.cache', 'hub', 'models', 'checkpoints', 'wandb'}


def lerobot_homes(data_dir=None):
    """Folders where LeRobot datasets usually live on this machine."""
    homes = [os.environ.get('HF_LEROBOT_HOME'), Path.home() / '.cache' / 'huggingface' / 'lerobot']
    if data_dir is not None:
        last = _read_json(Path(data_dir) / 'collect_last.json') or {}
        if last.get('root'):
            homes.append(Path(last['root']).parent)
    out = []
    for home in homes:
        if not home:
            continue
        try:
            path = Path(home).expanduser().resolve()
        except OSError:
            continue
        if path.is_dir() and not any(path == h or h in path.parents for h in out):
            out.append(path)
    return out


def sim_compatibility(info):
    """None if the simulator can append to a dataset with this info.json, else the reason in Vietnamese."""
    feats = info.get('features') or {}
    cams = {k.split('.', 2)[2]: v for k, v in feats.items() if k.startswith('observation.images.')}
    if set(cams) != set(SIM_CAMERAS):
        return 'Camera khác simulator (' + (', '.join(sorted(cams)) or 'không có camera') + ')'
    if any(list(v.get('shape') or []) != SIM_IMAGE_SHAPE for v in cams.values()):
        return 'Kích thước ảnh khác 640x480'
    for key in ('observation.state', 'action'):
        if list((feats.get(key) or {}).get('shape') or []) != [6]:
            return f'{key} không phải 6 khớp SO-101'
    if not str(info.get('codebase_version', '')).startswith('v3'):
        return f"Định dạng {info.get('codebase_version')} cũ (cần v3.x)"
    return None


def local_datasets(data_dir=None):
    """LeRobot datasets found on this machine (home/<name> and home/<namespace>/<name>)."""
    found, seen = [], set()
    for home in lerobot_homes(data_dir):
        candidates = []
        try:
            for first in home.iterdir():
                if not first.is_dir() or first.name in SKIP_DIRS or first.name.startswith('.'):
                    continue
                if (first / 'meta' / 'info.json').is_file():
                    candidates.append(first)
                    continue
                for second in first.iterdir():
                    if second.is_dir() and (second / 'meta' / 'info.json').is_file():
                        candidates.append(second)
        except OSError:
            continue
        for root in candidates:
            key = str(root.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            info = _read_json(root / 'meta' / 'info.json')
            if not isinstance(info, dict):
                continue
            rel = root.relative_to(home).as_posix()
            repo = rel if '/' in rel else 'local/' + rel
            feats = info.get('features') or {}
            try:
                modified = max(p.stat().st_mtime for p in (root / 'meta').iterdir())
            except (OSError, ValueError):
                modified = 0
            found.append({'repo': repo, 'name': root.name, 'root': str(root), 'home': str(home),
                          'episodes': int(info.get('total_episodes') or 0), 'frames': int(info.get('total_frames') or 0),
                          'fps': info.get('fps'), 'robot_type': info.get('robot_type'),
                          'version': info.get('codebase_version'),
                          'cameras': sorted(k.split('.', 2)[2] for k in feats if k.startswith('observation.images.')),
                          'task': _first_task(root), 'modified': modified,
                          'sim_problem': sim_compatibility(info)})
    found.sort(key=lambda d: (d['sim_problem'] is not None, -d['modified']))
    return {'homes': [str(h) for h in lerobot_homes(data_dir)], 'datasets': found}


def _first_task(root):
    """First task text of a v3 dataset (meta/tasks.parquet), '' when unreadable."""
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(Path(root) / 'meta' / 'tasks.parquet')
        cols = table.column_names
        if 'task' in cols:
            values = table.column('task').to_pylist()
        else:
            values = table.column(cols[-1]).to_pylist() if cols else []
            index = table.schema.pandas_metadata or {}
            values = [v for v in values if isinstance(v, str)] or [str(x) for x in (index.get('index_columns') or [])]
        return str(values[0]) if values else ''
    except Exception:
        return ''


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def write_last_launch(data_dir, info):
    path = Path(data_dir) / 'collect_last.json'
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')


def _last_launch(data_dir):
    """Dataset of the latest simulator: what the launcher recorded, or what the simulator reports
    itself (collect_status.json is cleared on every launch, so it always belongs to the latest one)."""
    last = _read_json(Path(data_dir) / 'collect_last.json') or {}
    live = (_read_json(Path(data_dir) / 'collect_status.json') or {}).get('dataset')
    if isinstance(live, dict) and live.get('root'):
        if not last.get('root') or Path(last['root']).resolve() != Path(live['root']).resolve():
            last = {**live, 'launched_at': 'simulator'}
    return last


def _sim_running():
    try:
        import collect_sim_launcher as launcher
    except ImportError:
        return False
    process = launcher._process
    return process is not None and process.poll() is None


def hf_repo_name(name):
    """Turn the dataset name typed in SkyNex into a valid Hugging Face repo name."""
    name = str(name or '').strip().split('/')[-1].replace('đ', 'd').replace('Đ', 'D')
    name = unicodedata.normalize('NFKD', name).encode('ascii', 'ignore').decode()
    name = re.sub(r'[^A-Za-z0-9_.-]+', '_', name)
    name = re.sub(r'[-.]{2,}', '_', name).strip('-._')[:96].strip('-._')
    return name or 'dataset'


def account(refresh=False):
    """Logged-in Hugging Face user, cached because whoami needs the network."""
    from huggingface_hub import HfApi, get_token
    token = get_token()
    if not token:
        with _lock:
            _account.update(checked=time.time(), token_hint=None, user=None, error=None)
        return {'logged_in': False}
    hint = token[-6:]
    with _lock:
        fresh = _account['token_hint'] == hint and time.time() - _account['checked'] < 600
        if fresh and not refresh:
            return {'logged_in': _account['user'] is not None, 'user': _account['user'], 'error': _account['error']}
    try:
        user, error = HfApi().whoami(token=token).get('name'), None
    except Exception as exc:
        user, error = None, f'Không kiểm tra được token đã lưu: {exc}'
    with _lock:
        _account.update(checked=time.time(), token_hint=hint, user=user, error=error)
    return {'logged_in': user is not None, 'user': user, 'error': error}


def login(token):
    from huggingface_hub import HfApi, login as hf_login
    token = str(token or '').strip()
    if not re.fullmatch(r'hf_[A-Za-z0-9]{20,}', token):
        raise ValueError('Token Hugging Face có dạng hf_… (tạo tại huggingface.co/settings/tokens).')
    try:
        info = HfApi().whoami(token=token)
    except Exception as exc:
        raise ValueError(f'Token không hợp lệ hoặc không kết nối được Hugging Face: {exc}')
    hf_login(token=token, add_to_git_credential=False, skip_if_logged_in=False)
    with _lock:
        _account.update(checked=time.time(), token_hint=token[-6:], user=info.get('name'), error=None)
    return {'logged_in': True, 'user': info.get('name')}


def logout():
    from huggingface_hub import logout as hf_logout
    try:
        hf_logout()
    except Exception as exc:
        raise ValueError(f'Không đăng xuất được: {exc}')
    with _lock:
        _account.update(checked=time.time(), token_hint=None, user=None, error=None)
    return {'logged_in': False}


def status(data_dir):
    last = _last_launch(data_dir)
    live = _read_json(Path(data_dir) / 'collect_status.json') or {}
    running = _sim_running()
    if not running and live.get('state') in ACTIVE_STATES:
        live['state'] = 'closed'
    dataset = None
    root = last.get('root')
    if root:
        info = _read_json(Path(root) / 'meta' / 'info.json')
        if info:
            dataset = {'episodes': info.get('total_episodes', 0), 'frames': info.get('total_frames', 0),
                       'fps': info.get('fps'), 'version': info.get('codebase_version')}
    acc = account()
    name = last.get('name', '')
    if not name:
        suggested = ''
    elif '/' in name and REPO_RE.fullmatch(name) and not name.startswith('local/'):
        suggested = name
    else:
        suggested = f"{acc['user']}/{hf_repo_name(name)}" if acc.get('user') else hf_repo_name(name)
    upload = upload_view()
    return {'launch': last or None, 'sim_running': running, 'sim': live or None, 'dataset': dataset,
            'account': acc, 'suggested_repo': suggested, 'upload': upload}


def start_upload(data_dir, repo, private=True):
    """Upload the dataset of the latest simulator session (resumable, see dataset_manager)."""
    import dataset_manager
    last = _last_launch(data_dir)
    if not last.get('root'):
        raise ValueError('Chưa có dataset đã lưu để upload. Hãy thu và kết thúc phiên trong simulator trước.')
    try:
        dataset_manager.start_upload(data_dir, last['root'], repo, private, update=False)
    except ValueError as exc:
        if 'Không tìm thấy dataset' in str(exc):
            raise ValueError('Chưa có dataset đã lưu để upload. Hãy thu và kết thúc phiên trong simulator trước.')
        raise
    return {'ok': True}


def upload_view():
    """Upload job in the shape the Collect Data dialog expects."""
    import dataset_manager
    job = dataset_manager.job_status()
    if job['kind'] != 'upload':
        return {'state': 'idle', 'message': '', 'url': '', 'repo': ''}
    state = {'running': 'uploading', 'done': 'done', 'error': 'error', 'stopped': 'error'}.get(job['state'], 'idle')
    message = job['message']
    progress = job.get('progress') or {}
    if state == 'uploading' and progress.get('total'):
        message += f" ({progress['committed']}/{progress['total']} file)"
    if state == 'done':
        message = 'Đã upload xong.'
    return {'state': state, 'message': message, 'url': job['url'], 'repo': job['repo']}
