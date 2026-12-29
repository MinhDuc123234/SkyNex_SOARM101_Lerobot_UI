"""The built-in .pt selects the scripted simulation without creating a dataset."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import collect_sim_launcher as launcher
import scripted_controller


class ScriptedControllerTests(unittest.TestCase):
    def test_checkpoint_is_marked_as_scripted(self):
        descriptor = scripted_controller.validate_artifact()
        self.assertEqual(descriptor['target'], 'mujoco')
        self.assertFalse(descriptor['trained_weights'])

    def test_launch_uses_scripted_mode_without_collection_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            simdir = root / 'stimulate' / 'stimulate'
            (simdir / 'venv' / 'Lib' / 'site-packages').mkdir(parents=True)
            (simdir / 'collect_ui.py').write_text('')
            python = root / 'python.exe'
            python.touch()
            process = SimpleNamespace(pid=123, poll=lambda: None)
            with patch.object(launcher, '_process', None), patch.object(launcher, '_process_mode', None), \
                 patch.object(launcher, 'sim_python', return_value=python), patch.object(launcher.time, 'sleep'), \
                 patch.object(launcher.subprocess, 'Popen', return_value=process) as spawn:
                result = launcher.launch(root, root / 'data', {'mode':'scripted'})
            self.assertFalse(result['already_running'])
            self.assertEqual(spawn.call_args.kwargs['env']['SKYNEX_SCENE_MODE'], 'scripted')
            self.assertNotIn('--repo-id', spawn.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
