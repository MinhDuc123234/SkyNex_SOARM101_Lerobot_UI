"""SkyNex dataset manager: browse, preview, merge, clean and upload the LeRobot datasets on this computer.

Only datasets found by collect_hub.local_datasets() can be read or changed, and only files inside them are served.
Merge / delete / upload run as one background job at a time (dataset_jobs.py in its own process).
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import collect_hub

ROOT = Path(__file__).resolve().parent
UPLOAD_IGNORE_DIRS = ('.cache', 'images')
NAME_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}')
MAX_POINTS = 600

_lock = threading.Lock()
_job = {'id': 0, 'kind': None, 'state': 'idle', 'message': '', 'log': [], 'repo': '', 'root': '', 'url': '',
        'started': 0.0, 'finished': 0.0, 'output_root': ''}
_proc = None
_scan = {'t': 0.0, 'key': None, 'items': []}


# ------------------------------------------------------------------ lookup
def datasets(data_dir, refresh=False):
    with _lock:
        fresh = time.time() - _scan['t'] < 3 and _scan['key'] == str(data_dir)
        if fresh and not refresh:
            return list(_scan['items'])
    items = collect_hub.local_datasets(data_dir)['datasets']
    for item in items:
        item['size_mb'] = round(_folder_size(Path(item['root'])) / 1e6, 1)
        item['upload'] = upload_progress(Path(item['root']), quick=True)
    with _lock:
        _scan.update(t=time.time(), key=str(data_dir), items=items)
    return list(items)


def resolve(data_dir, root):
    try:
        want = Path(str(root or '')).expanduser().resolve()
    except OSError:
        want = None
    for refresh in (False, True):
        for item in datasets(data_dir, refresh):
            if want is not None and Path(item['root']).resolve() == want:
                return item
    raise ValueError('Không tìm thấy dataset này trên máy. Bấm "Làm mới" rồi chọn lại.')


def _folder_size(root):
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in UPLOAD_IGNORE_DIRS]
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


def _info(root):
    info = collect_hub._read_json(Path(root) / 'meta' / 'info.json')
    if not isinstance(info, dict):
        raise ValueError('Không đọc được meta/info.json của dataset.')
    return info


def _episode_rows(root):
    import pyarrow.parquet as pq
    rows = []
    for path in sorted((Path(root) / 'meta' / 'episodes').glob('*/*.parquet')):
        names = [c for c in pq.read_schema(path).names if not c.startswith('stats/')]
        rows += pq.read_table(path, columns=names).to_pylist()
    return sorted(rows, key=lambda r: int(r['episode_index']))


# ------------------------------------------------------------------ preview
def episodes(data_dir, root):
    item = resolve(data_dir, root)
    info = _info(item['root'])
    fps = float(info.get('fps') or 30)
    video_keys = [k for k, v in (info.get('features') or {}).items() if v.get('dtype') == 'video']
    out = []
    for row in _episode_rows(item['root']):
        videos = {}
        for key in video_keys:
            chunk, file = row.get(f'videos/{key}/chunk_index'), row.get(f'videos/{key}/file_index')
            if chunk is None or file is None:
                continue
            rel = info['video_path'].format(video_key=key, chunk_index=int(chunk), file_index=int(file))
            videos[key.split('.', 2)[-1]] = {'path': rel, 'from': float(row.get(f'videos/{key}/from_timestamp') or 0.0),
                                             'to': float(row.get(f'videos/{key}/to_timestamp') or 0.0)}
        length = int(row.get('length') or 0)
        out.append({'index': int(row['episode_index']), 'length': length, 'seconds': round(length / fps, 2),
                    'tasks': list(row.get('tasks') or []), 'videos': videos})
    return {'dataset': item, 'fps': fps, 'episodes': out,
            'joint_names': ((info.get('features') or {}).get('observation.state') or {}).get('names') or []}


def episode_data(data_dir, root, index):
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    item = resolve(data_dir, root)
    info = _info(item['root'])
    index = int(index)
    row = next((r for r in _episode_rows(item['root']) if int(r['episode_index']) == index), None)
    if row is None:
        raise ValueError(f'Không có episode {index}.')
    path = Path(item['root']) / info['data_path'].format(chunk_index=int(row['data/chunk_index']),
                                                        file_index=int(row['data/file_index']))
    table = pq.read_table(path, columns=['episode_index', 'frame_index', 'observation.state', 'action'])
    table = table.filter(pc.equal(table.column('episode_index'), index))
    order = np.argsort(np.asarray(table.column('frame_index').to_pylist()))
    state = np.asarray(table.column('observation.state').to_pylist(), dtype=float)[order]
    action = np.asarray(table.column('action').to_pylist(), dtype=float)[order]
    step = max(1, int(np.ceil(len(state) / MAX_POINTS)))
    fps = float(info.get('fps') or 30)
    frames = np.arange(len(state))[::step]
    names = ((info.get('features') or {}).get('observation.state') or {}).get('names') or []
    return {'index': index, 'fps': fps, 'names': [str(n).replace('.pos', '') for n in names],
            't': np.round(frames / fps, 3).tolist(), 'state': np.round(state[::step], 2).tolist(),
            'action': np.round(action[::step], 2).tolist(), 'frames': int(len(state))}


def video_path(data_dir, root, rel):
    item = resolve(data_dir, root)
    base = Path(item['root']).resolve()
    path = (base / str(rel or '')).resolve()
    if base not in path.parents or path.suffix.lower() != '.mp4' or not path.is_file():
        raise ValueError('Không tìm thấy video.')
    return path


# ------------------------------------------------------------------ upload progress (resumable upload cache)
def _upload_files(root):
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in UPLOAD_IGNORE_DIRS]
        for name in filenames:
            if name.endswith(('.tmp', '.lock')):
                continue
            files.append(Path(dirpath, name).relative_to(root).as_posix())
    return files


def upload_progress(root, quick=False):
    """Files of the dataset already committed to the Hub by an earlier (maybe interrupted) upload."""
    root = Path(root)
    cache = root / '.cache' / 'huggingface' / 'upload'
    if not cache.is_dir():
        return {'started': False, 'committed': 0, 'total': 0}
    if quick:
        return {'started': True, 'committed': None, 'total': None}
    from huggingface_hub._local_folder import get_local_upload_paths
    files = _upload_files(root)
    committed = 0
    for rel in files:
        try:
            meta = get_local_upload_paths(root, rel).metadata_path
            lines = meta.read_text().splitlines()
            if len(lines) >= 8 and lines[7].strip() == '1' and float(lines[0]) >= (root / rel).stat().st_mtime:
                committed += 1
        except (OSError, ValueError):
            pass
    return {'started': True, 'committed': committed, 'total': len(files)}


def remote(data_dir, root, repo):
    item = resolve(data_dir, root)
    acc = collect_hub.account()
    out = {'logged_in': bool(acc.get('logged_in')), 'user': acc.get('user'), 'repo': repo, 'exists': False,
           'episodes': None, 'private': None, 'local_episodes': item['episodes'],
           'upload': upload_progress(Path(item['root']))}
    if not out['logged_in'] or not collect_hub.REPO_RE.fullmatch(str(repo or '')):
        return out
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    try:
        meta = api.dataset_info(repo)
    except Exception:
        return out
    out.update(exists=True, private=bool(getattr(meta, 'private', False)))
    try:
        path = hf_hub_download(repo, 'meta/info.json', repo_type='dataset', force_download=True)
        out['episodes'] = int(json.loads(Path(path).read_text(encoding='utf-8')).get('total_episodes') or 0)
    except Exception:
        pass
    return out


# ------------------------------------------------------------------ jobs
def job_status():
    with _lock:
        job = {k: (list(v) if isinstance(v, list) else v) for k, v in _job.items()}
    job['log'] = job['log'][-12:]
    if job['kind'] == 'upload' and job['root'] and job['state'] in ('running', 'stopped', 'error', 'done'):
        job['progress'] = upload_progress(Path(job['root']))
    return job


def _busy_with(data_dir, roots):
    """Refuse to touch a dataset the simulator is still recording into."""
    last = collect_hub._last_launch(data_dir)
    live = collect_hub._read_json(Path(data_dir) / 'collect_status.json') or {}
    if not (collect_hub._sim_running() and live.get('state') in collect_hub.ACTIVE_STATES and last.get('root')):
        return
    active = Path(last['root']).resolve()
    if any(Path(r).resolve() == active for r in roots):
        raise ValueError('Simulator đang ghi vào dataset này. Bấm "Kết thúc" trên thanh nổi trước.')


def _start(kind, args, *, repo='', root='', output_root='', message=''):
    global _proc
    with _lock:
        if _job['state'] == 'running':
            raise ValueError('Đang có một tác vụ dataset chạy. Chờ xong hoặc bấm Dừng.')
        env = os.environ.copy()
        env['PYTHONUTF8'] = '1'
        env['PYTHONIOENCODING'] = 'utf-8'
        _proc = subprocess.Popen([sys.executable, '-u', str(ROOT / 'dataset_jobs.py'), kind, *map(str, args)],
                                 cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        _job.update(id=_job['id'] + 1, kind=kind, state='running', message=message or 'Đang bắt đầu…', log=[],
                    repo=repo, root=str(root), url='', started=time.time(), finished=0.0, output_root=str(output_root))
        proc, job_id = _proc, _job['id']
    threading.Thread(target=_watch, args=(proc, job_id), daemon=True).start()
    return job_status()


def _watch(proc, job_id):
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        with _lock:
            if _job['id'] != job_id:
                return
            if line.startswith('MSG '):
                _job['message'] = line[4:]
            _job['log'] = (_job['log'] + [line[-300:]])[-200:]
    code = proc.wait()
    with _lock:
        if _job['id'] != job_id:
            return
        _job['finished'] = time.time()
        if _job['state'] == 'stopped':
            return
        if code == 0:
            _job['state'] = 'done'
            if _job['kind'] == 'upload':
                _job['url'] = f"https://huggingface.co/datasets/{_job['repo']}"
        else:
            _job['state'] = 'error'
            tail = [l for l in _job['log'] if l.strip() and not l.startswith('MSG ')][-3:]
            _job['message'] = 'Lỗi: ' + (' | '.join(tail) or f'tiến trình thoát với mã {code}')
        _scan['t'] = 0.0  # rescan: new / changed datasets


def stop_job():
    with _lock:
        proc = _proc
        if _job['state'] != 'running' or proc is None:
            raise ValueError('Không có tác vụ nào đang chạy.')
        _job['state'] = 'stopped'
        kind, out = _job['kind'], _job['output_root']
        _job['message'] = ('Đã dừng upload · bấm "Tiếp tục upload" để làm tiếp từ chỗ dừng'
                           if kind == 'upload' else 'Đã dừng · bản sao dang dở đã được xoá')
    proc.kill()
    proc.wait(timeout=10)
    if kind in ('merge', 'delete') and out:
        import shutil
        shutil.rmtree(out, ignore_errors=True)
    return job_status()


def _new_output(name):
    name = str(name or '').strip()
    if not NAME_RE.fullmatch(name) or '..' in name:
        raise ValueError('Tên dataset mới chỉ dùng chữ, số, _ . - (tối đa 96 ký tự).')
    home = collect_hub.lerobot_homes()[0]
    root = home / 'local' / name
    if root.exists():
        raise ValueError(f'Đã có thư mục {root}. Đặt tên khác.')
    return 'local/' + name, root


def _schema(info):
    feats = info.get('features') or {}
    return {k: (v.get('dtype'), tuple(v.get('shape') or ())) for k, v in feats.items()}


def merge(data_dir, roots, name):
    roots = [str(r) for r in (roots or [])]
    if len(roots) < 2:
        raise ValueError('Chọn ít nhất 2 dataset để gộp.')
    items = [resolve(data_dir, r) for r in roots]
    if len({Path(i['root']).resolve() for i in items}) != len(items):
        raise ValueError('Có dataset bị chọn trùng.')
    infos = [_info(i['root']) for i in items]
    first = infos[0]
    for item, info in zip(items[1:], infos[1:]):
        if info.get('fps') != first.get('fps'):
            raise ValueError(f"{item['repo']} có {info.get('fps')} fps, khác {items[0]['repo']} ({first.get('fps')} fps).")
        if _schema(info) != _schema(first):
            raise ValueError(f"{item['repo']} có camera / dữ liệu khác {items[0]['repo']}, không gộp được.")
    if any(int(i['episodes']) == 0 for i in items):
        raise ValueError('Có dataset chưa có episode nào.')
    _busy_with(data_dir, [i['root'] for i in items])
    repo, out = _new_output(name)
    args = [repo, out]
    for item in items:
        args += [item['repo'], item['root']]
    total = sum(int(i['episodes']) for i in items)
    return _start('merge', args, repo=repo, root=out, output_root=out,
                  message=f'Đang gộp {len(items)} dataset ({total} episode)…')


def delete_episodes(data_dir, root, indices, name):
    item = resolve(data_dir, root)
    indices = sorted({int(i) for i in (indices or [])})
    if not indices:
        raise ValueError('Đánh dấu ít nhất một episode cần xoá.')
    if indices[0] < 0 or indices[-1] >= int(item['episodes']):
        raise ValueError('Số episode không hợp lệ.')
    if len(indices) >= int(item['episodes']):
        raise ValueError('Không thể xoá hết mọi episode.')
    _busy_with(data_dir, [item['root']])
    repo, out = _new_output(name)
    return _start('delete', [item['repo'], item['root'], repo, out, ','.join(map(str, indices))],
                  repo=repo, root=out, output_root=out,
                  message=f'Đang tạo {repo} không có {len(indices)} episode…')


def start_upload(data_dir, root, repo, private=True, update=False):
    repo = str(repo or '').strip()
    if not collect_hub.REPO_RE.fullmatch(repo) or '..' in repo or '--' in repo or repo.startswith('local/'):
        raise ValueError('Tên repo phải có dạng username/ten_dataset (chữ, số, _ . -).')
    item = resolve(data_dir, root)
    if not int(item['episodes']):
        raise ValueError('Dataset chưa có episode nào để upload.')
    _busy_with(data_dir, [item['root']])
    if not collect_hub.account(refresh=True).get('logged_in'):
        raise ValueError('Chưa đăng nhập Hugging Face.')
    from huggingface_hub import HfApi
    try:
        exists = HfApi().repo_exists(repo, repo_type='dataset')
    except Exception as exc:
        raise ValueError(f'Không kiểm tra được repo trên Hugging Face: {exc}')
    resuming = upload_progress(Path(item['root']))['started']
    if exists and not update and not resuming:
        raise ValueError(f'Repo {repo} đã có trên Hugging Face. Tick "Cập nhật repo đã có" để ghi đè / bổ sung, '
                         'hoặc đổi tên.')
    version = str(_info(item['root']).get('codebase_version') or '')
    verb = 'Tiếp tục upload' if resuming else 'Upload'
    return _start('upload', [repo, item['root'], '1' if private else '0', version], repo=repo, root=item['root'],
                  message=f'{verb} {item["repo"]} → {repo}…')
