"""Cap_nhat_VISTA.cmd: updating a cloned folder (git) and a folder from GitHub's ZIP."""
import json
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import update_vista as up


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)


class ZipTests(Base):
    def package(self, files, prefix='VISTA-abc/'):
        path = self.tmp / 'new.zip'
        with zipfile.ZipFile(path, 'w') as archive:
            for name, text in {'studio_server.py': 'server', **files}.items():
                archive.writestr(prefix + name, text)
        return path

    def test_updates_removes_and_keeps_local_edits_and_user_data(self):
        root = self.tmp / 'VISTA'
        (root / 'studio_data_windows').mkdir(parents=True)
        (root / 'studio_data_windows' / 'library.json').write_text('mine')
        self.assertEqual(up.apply_zip(root, self.package({'a.py': '1', 'old.py': 'x', 'b/c.js': '1'}), 'v1'), (4, None))
        (root / 'a.py').write_text('edited here')
        count, backup = up.apply_zip(root, self.package({'a.py': '2', 'b/c.js': '2'}), 'v2')
        self.assertEqual(count, 3)
        self.assertEqual((root / 'a.py').read_text(), '2')
        self.assertEqual((root / 'b/c.js').read_text(), '2')
        self.assertFalse((root / 'old.py').exists())
        self.assertEqual([p.name for p in backup.rglob('*') if p.is_file()], ['a.py'])
        self.assertEqual((backup / 'a.py').read_text(), 'edited here')
        self.assertEqual((root / 'studio_data_windows' / 'library.json').read_text(), 'mine')
        self.assertEqual(json.loads((root / up.STATE).read_text())['version'], 'v2')

    def test_automatic_run_of_a_zip_folder(self):
        root = self.tmp / 'VISTA'
        root.mkdir()
        new = self.package({'a.py': '2'})
        with patch.object(up, 'newest_version', return_value='v2'), patch.object(up, 'say'), \
                patch.object(up, 'fetch_zip', side_effect=lambda version, target: shutil.copy(new, target)):
            self.assertFalse(up.update_zip(root, auto=True))  # unknown version
            first = self.tmp / 'first.zip'
            shutil.copy(new, first)
            up.apply_zip(root, first, 'v1')
            (root / 'a.py').write_text('edited here')
            with self.assertRaises(up.UpdateError):
                up.update_zip(root, auto=True)
            (root / 'a.py').write_text('2')
            up.update_zip(root, auto=True)
            self.assertEqual(json.loads((root / up.STATE).read_text())['version'], 'v2')

    def test_refuses_paths_outside_the_program(self):
        for name in ('../evil.py', 'studio_data_windows/library.json', 'C:/evil.py'):
            with self.assertRaises(up.UpdateError):
                up.apply_zip(self.tmp / 'VISTA', self.package({name: 'x'}), 'v')
        self.assertFalse((self.tmp / 'evil.py').exists())


@unittest.skipUnless(shutil.which('git'), 'git unavailable')
class GitTests(Base):
    def run_git(self, folder, *args):
        subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com', '-c', 'commit.gpgsign=false', *args],
                       cwd=folder, check=True, capture_output=True)

    def commit(self, text):
        (self.source / 'a.py').write_text(text)
        self.run_git(self.source, 'add', '-A')
        self.run_git(self.source, 'commit', '-m', text)

    def setUp(self):
        super().setUp()
        self.source, self.clone = self.tmp / 'source', self.tmp / 'clone'
        self.source.mkdir()
        self.run_git(self.source, 'init', '-b', 'main')
        self.commit('one')
        self.run_git(self.tmp, 'clone', str(self.source), str(self.clone))
        self.run_git(self.clone, 'config', 'user.name', 't')
        self.run_git(self.clone, 'config', 'user.email', 't@example.com')

    def test_fast_forward_and_already_current(self):
        self.assertFalse(up.update_git(self.clone))
        self.commit('two')
        self.assertTrue(up.update_git(self.clone))
        self.assertEqual((self.clone / 'a.py').read_text(), 'two')

    def test_local_edits_need_confirmation_and_are_stashed(self):
        self.commit('two')
        (self.clone / 'a.py').write_text('edited here')
        with self.assertRaises(up.UpdateError):
            up.update_git(self.clone, confirm=lambda question: False)
        self.assertEqual((self.clone / 'a.py').read_text(), 'edited here')
        self.assertTrue(up.update_git(self.clone, confirm=lambda question: True))
        self.assertEqual((self.clone / 'a.py').read_text(), 'two')
        self.assertIn('edited here', up.git(self.clone, 'stash', 'show', '-p').stdout)

    def test_automatic_run_updates_but_leaves_edited_files_alone(self):
        with patch.object(up, 'libraries_current', return_value=True), patch.object(up, 'say') as say, \
                patch.object(up.socket, 'socket') as sock:
            sock.return_value.__enter__.return_value.connect_ex.return_value = 1
            self.commit('two')
            up.auto_update(self.clone)
            self.assertEqual((self.clone / 'a.py').read_text(), 'two')
            self.commit('three')
            (self.clone / 'a.py').write_text('edited here')
            up.auto_update(self.clone)
            self.assertEqual((self.clone / 'a.py').read_text(), 'edited here')
            say.assert_called_with(up.AUTO_EDITED)
            self.run_git(self.clone, 'remote', 'set-url', 'origin', str(self.tmp / 'gone'))
            up.auto_update(self.clone)  # no connection: no exception

    def test_unpushed_commits_are_never_lost(self):
        (self.clone / 'b.py').write_text('mine')
        self.run_git(self.clone, 'add', '-A')
        self.run_git(self.clone, 'commit', '-m', 'mine')
        self.assertFalse(up.update_git(self.clone))
        self.commit('two')
        with self.assertRaises(up.UpdateError):
            up.update_git(self.clone)
        self.assertTrue((self.clone / 'b.py').exists())


if __name__ == '__main__':
    unittest.main()
