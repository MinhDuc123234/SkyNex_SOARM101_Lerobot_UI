"""Bring this VISTA folder to the newest version on GitHub.

Cap_nhat_VISTA.cmd runs it on request; Mo_VISTA_Windows.cmd runs it with --auto at every start. The automatic run never
asks, never touches program files edited on this machine and never keeps VISTA from opening.

Only standard library. A folder made with "git clone" is updated with git; a folder unpacked from GitHub's ZIP is
updated by downloading the new ZIP. Models, datasets, calibration and settings are not part of the repository, so they
are never touched. A program file changed on this machine is kept: git stash, or a copy in cap_nhat_sao_luu\\ for ZIP.
"""
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
REPO = 'MinhDuc123234/SkyNex_SOARM101_Lerobot_UI'
BRANCH = 'main'
STATE = Path('studio_data_windows') / 'skynex_version.json'      # ZIP folders: which version the files came from
MARKER = Path('.venv-windows') / 'skynex_installed.txt'          # written when Cai_dat_VISTA.cmd has finished
DEPENDENCIES = ('Cai_dat_VISTA.cmd', 'requirements-portable.txt', 'stimulate/requirements-sim.txt')
PRIVATE = {'studio_data', 'studio_data_windows', 'portable_extras', 'runtime', '.venv-windows', '.git',
           'cap_nhat_sao_luu'}


NETWORK_S = 30            # seconds to wait for GitHub; less in the automatic run
AUTO_NETWORK_S = 8
AUTO_EDITED = ('Có bản mới trên GitHub, nhưng file chương trình trên máy này đã được sửa nên không tự cập nhật.\n'
               'Muốn lấy bản mới, hãy bấm đúp Cap_nhat_VISTA.cmd.')


class UpdateError(Exception):
    pass


def say(text=''):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')  # a console that cannot show Vietnamese must not stop the update
    print(text, flush=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ask(question):
    try:
        return input(question + ' [c/K]: ').strip().lower() in ('c', 'co', 'có', 'y', 'yes')
    except EOFError:
        return False


# ---- folder made with git clone
def git(root, *args, check=True, timeout=None):
    run = subprocess.run(['git', *args], cwd=root, capture_output=True, text=True, encoding='utf-8', errors='replace',
                         stdin=subprocess.DEVNULL, timeout=timeout, env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})
    if check and run.returncode:
        raise UpdateError(f'git {args[0]}: ' + (run.stderr or run.stdout).strip()[-600:])
    return run


def auto_confirm(question):
    raise UpdateError(AUTO_EDITED)


def update_git(root, confirm=ask, timeout=None):
    """Returns True when files changed."""
    if not shutil.which('git'):
        raise UpdateError('Thư mục này tạo bằng git clone nhưng máy không có Git. Cài Git tại https://git-scm.com rồi chạy lại.')
    branch = git(root, 'rev-parse', '--abbrev-ref', 'HEAD').stdout.strip()
    if branch != BRANCH:
        raise UpdateError(f'Đang ở nhánh "{branch}", chỉ tự cập nhật nhánh "{BRANCH}".')
    git(root, 'fetch', '--quiet', 'origin', BRANCH, timeout=timeout)
    here, there = (git(root, 'rev-parse', name).stdout.strip() for name in ('HEAD', 'FETCH_HEAD'))
    if here == there:
        return False
    if git(root, 'merge-base', '--is-ancestor', there, here, check=False).returncode == 0:
        say('Máy này đang mới hơn GitHub (có commit chưa đẩy lên).')
        return False
    if git(root, 'merge-base', '--is-ancestor', here, there, check=False).returncode:
        raise UpdateError('Máy này có commit riêng khác với GitHub; hãy tự gộp bằng git.')
    say('Nội dung mới:')
    say(git(root, 'log', '--no-merges', '--format=  - %s', '-n', '15', f'{here}..{there}').stdout.rstrip())
    changed = git(root, 'status', '--porcelain', '--untracked-files=no').stdout.rstrip()
    if changed:
        say('Các file chương trình đã bị sửa trên máy này:\n' + changed)
        if not confirm('Cất các thay đổi đó vào git stash rồi cập nhật?'):
            raise UpdateError('Đã dừng, chưa thay đổi gì.')
        git(root, 'stash', 'push', '-m', 'VISTA: trước khi cập nhật ' + time.strftime('%Y-%m-%d %H:%M'))
        say('Đã cất. Muốn lấy lại: git stash pop')
    try:
        git(root, 'merge', '--ff-only', '--quiet', there)
    except UpdateError:
        if changed:
            git(root, 'stash', 'pop', check=False)
        raise
    return True


# ---- folder unpacked from GitHub's ZIP
def download(url, accept=None):
    request = urllib.request.Request(url, headers={'User-Agent': 'VISTA-updater', **({'Accept': accept} if accept else {})})
    return urllib.request.urlopen(request, timeout=NETWORK_S)


def newest_version():
    with download(f'https://api.github.com/repos/{REPO}/commits/{BRANCH}', 'application/vnd.github.sha') as reply:
        return reply.read().decode().strip()


def fetch_zip(version, target):
    with download(f'https://github.com/{REPO}/archive/{version}.zip') as reply, open(target, 'wb') as out:
        size, shown = 0, 0
        while block := reply.read(1 << 20):
            out.write(block)
            size += len(block)
            if size - shown >= 10 << 20:
                shown = size
                say(f'  đã tải {size >> 20} MB')


def zip_files(archive):
    """{path inside VISTA: archive name}; anything outside the program's own files is refused."""
    files = {}
    for info in archive.infolist():
        parts = PurePosixPath(info.filename).parts[1:]           # the first folder is <repo>-<version>
        if info.is_dir() or not parts:
            continue
        if '..' in parts or any(':' in p or '\\' in p for p in parts) or parts[0].lower() in PRIVATE:
            raise UpdateError(f'File tải về có đường dẫn không hợp lệ: {info.filename}')
        files['/'.join(parts)] = info.filename
    if 'studio_server.py' not in files:
        raise UpdateError('File tải về không phải VISTA.')
    return files


def apply_zip(root, zip_path, version):
    """Copy the files that differ. Returns (number of changed files, backup folder or None)."""
    root = Path(root)
    try:
        known = json.loads((root / STATE).read_text(encoding='utf-8')).get('files', {})
    except (OSError, ValueError, AttributeError):
        known = {}
    backup, count, saved = root / 'cap_nhat_sao_luu' / time.strftime('%Y%m%d_%H%M%S'), 0, False

    def keep(name, old, new=b''):
        nonlocal saved
        same_text = old.replace(b'\r\n', b'\n') == new.replace(b'\r\n', b'\n')
        if digest(old) != known.get(name) and not same_text:     # not the file of the previous version: edited here
            copy = backup / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(old)
            saved = True

    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip():
            raise UpdateError('File tải về bị hỏng, hãy chạy lại.')
        files, hashes = zip_files(archive), {}
        for name, member in files.items():
            new, path = archive.read(member), root / name
            hashes[name] = digest(new)
            old = path.read_bytes() if path.is_file() else None
            if old == new:
                continue
            if old is not None:
                keep(name, old, new)
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + '.moi')
            part.write_bytes(new)
            os.replace(part, path)
            count += 1
    for name in set(known) - set(files):                         # removed from the new version
        parts = PurePosixPath(name).parts
        path = root / name
        if '..' in parts or parts[0].lower() in PRIVATE or not path.is_file():
            continue
        keep(name, path.read_bytes())
        path.unlink()
        count += 1
    (root / STATE).parent.mkdir(parents=True, exist_ok=True)
    (root / STATE).write_text(json.dumps({'version': version, 'files': hashes}, indent=1), encoding='utf-8')
    return count, backup if saved else None


def edited_files(root, known):
    """Program files that are no longer as the last update wrote them."""
    return [name for name, mark in known.items()
            if not (root / name).is_file() or digest((root / name).read_bytes()) != mark]


def update_zip(root, auto=False):
    try:
        state = json.loads((root / STATE).read_text(encoding='utf-8'))
        known, current = dict(state.get('files', {})), state.get('version')
    except (OSError, ValueError, AttributeError):
        known, current = {}, None
    if auto and not known:      # a fresh ZIP does not say which version it is
        say('Bấm đúp Cap_nhat_VISTA.cmd một lần để bật tự cập nhật cho bản tải ZIP này.')
        return False
    version = newest_version()
    if current == version:
        return False
    if auto and edited_files(root, known):
        raise UpdateError(AUTO_EDITED)
    say('Đang tải bản mới từ GitHub...')
    with tempfile.TemporaryDirectory() as folder:
        package = Path(folder) / 'skynex.zip'
        fetch_zip(version, package)
        count, backup = apply_zip(root, package, version)
    if backup:
        say(f'File cũ khác với bản GitHub đã được sao lưu vào {backup}')
    return count > 0


# ---- Python libraries
def dependency_mark(root):
    data = b''.join((Path(root) / name).read_bytes().replace(b'\r\n', b'\n') for name in DEPENDENCIES)
    return digest(data)


def libraries_current(root):
    try:
        return (Path(root) / MARKER).read_text(encoding='utf-8').strip() == dependency_mark(root)
    except OSError:
        return False


def install_libraries(root):
    say('Thư viện Python cần cài thêm hoặc cập nhật, đang chạy Cai_dat_VISTA.cmd...')
    packages = Path(root) / '.venv-windows' / 'Lib' / 'site-packages'
    mode = ['cpu'] if any(packages.glob('torch-*+cpu.dist-info')) else ['cuda'] if any(packages.glob('torch-*.dist-info')) else []
    return subprocess.run(['cmd', '/c', r'.\Cai_dat_VISTA.cmd', *mode], cwd=root,
                          env={**os.environ, 'SKYNEX_NO_PAUSE': '1'}).returncode == 0


def auto_update(root):
    """At the start of VISTA: update if that is simple, otherwise say why not. VISTA opens in every case."""
    global NETWORK_S
    NETWORK_S = AUTO_NETWORK_S
    with socket.socket() as sock:
        sock.settimeout(1)
        if sock.connect_ex(('127.0.0.1', 8766)) == 0:
            return              # already open: its files are in use
    say('Đang kiểm tra bản mới trên GitHub...')
    try:
        if (root / '.git').exists():
            changed = update_git(root, confirm=auto_confirm, timeout=AUTO_NETWORK_S)
        else:
            changed = update_zip(root, auto=True)
        if changed:
            say('Đã cập nhật lên bản mới nhất. Nếu giao diện vẫn như cũ, bấm Ctrl+F5 trong trình duyệt.')
    except UpdateError as exc:
        say(str(exc))
        return
    except subprocess.TimeoutExpired:
        say('GitHub không trả lời, bỏ qua cập nhật lần này.')
        return
    except Exception as exc:
        say(f'Bỏ qua cập nhật lần này: {exc}')
        return
    if not libraries_current(root):
        if not changed:
            say('Thư viện chưa khớp với bản này. Nếu VISTA báo lỗi, hãy bấm đúp Cap_nhat_VISTA.cmd.')
        elif not install_libraries(root):
            say('Chưa cài xong thư viện. Hãy kiểm tra mạng rồi bấm đúp Cap_nhat_VISTA.cmd.')


def main():
    if '--mark-installed' in sys.argv:
        (ROOT / MARKER).write_text(dependency_mark(ROOT), encoding='utf-8')
        return 0
    if '--auto' in sys.argv:
        auto_update(ROOT)
        return 0
    with socket.socket() as sock:
        sock.settimeout(1)
        if sock.connect_ex(('127.0.0.1', 8766)) == 0:
            say('VISTA đang mở. Hãy đóng simulator và cửa sổ VISTA rồi chạy lại file này.')
            return 1
    say('Đang kiểm tra bản mới trên GitHub...')
    try:
        changed = update_git(ROOT) if (ROOT / '.git').exists() else update_zip(ROOT)
    except UpdateError as exc:
        say(f'Không cập nhật được: {exc}')
        return 1
    except (urllib.error.URLError, OSError, zipfile.BadZipFile) as exc:
        say(f'Không cập nhật được, hãy kiểm tra mạng rồi chạy lại: {exc}')
        return 1
    say('Đã cập nhật lên bản mới nhất.' if changed else 'Không có bản mới hơn để tải.')
    if not libraries_current(ROOT) and not install_libraries(ROOT):
        say('Chưa cài xong thư viện. Hãy kiểm tra mạng rồi chạy lại file này.')
        return 1
    say('Xong. Bấm đúp Mo_VISTA_Windows.cmd để mở VISTA.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
