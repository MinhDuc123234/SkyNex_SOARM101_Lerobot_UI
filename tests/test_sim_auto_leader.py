"""Compatibility between the synthetic leader and the simulator UI."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'stimulate' / 'stimulate'))
import collect_ui
from sim_auto_leader import AutoLeader


class AutoLeaderTests(unittest.TestCase):
    def test_scripted_controls_pause_and_return_to_rest(self):
        np = collect_ui.np
        current = np.zeros(6, dtype=np.float32)
        target = np.ones(6, dtype=np.float32)
        session = SimpleNamespace(IDLE='idle', DONE='done', REC='recording', PAUSED='paused', RESET='reset',
                                  state='idle')
        mapper = SimpleNamespace(state=lambda data: current.copy(), to_leader=lambda q: q, qadr=list(range(6)))
        app = SimpleNamespace(jmap=mapper, w=SimpleNamespace(data=SimpleNamespace(qpos=current)),
                              fps=30, session=session, rest_q=target, log=Mock(), drag=None)
        leader = AutoLeader(app, collect_ui, interactive=True)
        leader.pause_motion()
        self.assertEqual(leader.control_state, 'paused')
        leader.return_to_rest()
        with patch('sim_auto_leader.time.perf_counter', side_effect=[0.0, 10.0]):
            leader.update()
            current[:] = target
            leader.update()
        self.assertEqual(leader.control_state, 'stopped')
        np.testing.assert_allclose(leader.get()[0], target)
        leader.resume_motion()
        self.assertEqual(leader.control_state, 'running')

    def _interactive(self):
        np = collect_ui.np
        session = SimpleNamespace(IDLE='idle', DONE='done', REC='recording', PAUSED='paused', RESET='reset',
                                  state='idle', recording=False)
        app = SimpleNamespace(last_imgs={}, jmap=SimpleNamespace(state=lambda data: np.zeros(6, dtype=np.float32)),
                              w=SimpleNamespace(data=object()), fps=30, session=session, rest_q=np.zeros(6),
                              reset_lamps=Mock(), log=Mock(), drag=None)
        leader = AutoLeader(app, collect_ui, interactive=True)
        leader.run_seconds = leader.run_left = 10.0
        leader._needs_clearing = lambda: False
        return leader

    def test_run_is_complete_when_every_lamp_is_placed(self):
        leader = self._interactive()
        with patch('sim_auto_leader.threading.Thread') as thread:
            thread.return_value.is_alive.return_value = False
            leader.update()
            leader._result = (leader._generation, True)
            leader.update()
            leader.update()
            self.assertEqual(thread.call_count, 1)
        self.assertEqual(leader.control_state, 'stopped')
        self.assertTrue(leader.message)
        leader.app.reset_lamps.assert_not_called()

    def test_lamp_goes_to_the_same_place_in_the_other_tray(self):
        np, leader = collect_ui.np, self._interactive()
        leader._holes = SimpleNamespace(pockets=np.array([(-.03, -.03), (-.03, .03), (.03, -.03), (.03, .03)]))
        world = SimpleNamespace(black_xy=(0.2, 0.25), black_half=(0.048, 0.048))
        place = lambda x, y: leader._same_place(world, SimpleNamespace(position=np.array([x, y, 0.0])))
        self.assertEqual([place(.17, .22), place(.17, .28), place(.235, .215), place(.23, .28)], [0, 1, 2, 3])
        self.assertIsNone(place(.3, .0))

    def test_model_load_starts_after_the_scene_is_shown(self):
        leader = self._interactive()
        leader.app._web_scene_sent = False
        with patch('sim_auto_leader.threading.Thread') as thread:
            thread.return_value.is_alive.return_value = True
            leader.update()
            info = leader.run_info()
            self.assertEqual((info['state'], info['load_started_at']), ('opening', None))
            leader.app._web_scene_sent = True
            leader.update()
        info = leader.run_info()
        self.assertEqual(info['state'], 'loading')
        self.assertIsNotNone(info['load_started_at'])

    def test_run_time_excludes_loading_and_pauses_and_ends_the_run(self):
        leader = self._interactive()
        with patch('sim_auto_leader.threading.Thread') as thread, patch('sim_auto_leader.time.monotonic') as clock:
            thread.return_value.is_alive.return_value = True
            def at(t):
                clock.return_value = float(t)
                leader.update()
            at(0), at(30)
            self.assertEqual((leader.run_left, leader.run_info()['state']), (10.0, 'loading'))
            leader.started_at = 1.0
            at(36)
            leader.pause_motion()
            at(100)
            leader.resume_motion()
            at(103)
            self.assertEqual((leader.run_left, leader.control_state), (1.0, 'running'))
            at(104)
        self.assertEqual((leader.run_left, leader.control_state), (0.0, 'returning'))
        # the chart clock stands still while loading and during the pause
        self.assertEqual(leader.run_info()['telemetry']['time'], 10.0)

    def test_demo_loops_and_recording_continues_automatically(self):
        action = collect_ui.np.zeros(6, dtype=collect_ui.np.float32)
        session = SimpleNamespace(IDLE='idle', DONE='done', REC='recording', PAUSED='paused', RESET='reset',
                                  state='idle', recording=False, continue_at=None,
                                  cfg=SimpleNamespace(auto_reset=True, reset_time=5), reset_applied=False,
                                  next=Mock(), pause=Mock())
        app = SimpleNamespace(jmap=SimpleNamespace(state=lambda data: action), w=SimpleNamespace(data=object()),
                              fps=30, session=session, reset_lamps=Mock(), log=Mock(), drag=None)
        leader = AutoLeader(app, collect_ui)
        with patch('sim_auto_leader.threading.Thread') as thread:
            thread.return_value.is_alive.return_value = False
            leader.update()
            self.assertEqual(thread.call_count, 1)
            leader._result = (leader._generation, True)
            leader.update()
            app.reset_lamps.assert_called_once()
            self.assertEqual(thread.call_count, 2)
            session.state, session.recording = session.REC, True
            leader.update()
            leader._result = (leader._generation, True)
            leader.update()
            session.next.assert_called_once()
            session.state, session.recording = session.RESET, False
            leader.update()
            self.assertTrue(session.reset_applied)
            self.assertIsNotNone(session.continue_at)

    def test_failed_recording_pauses_instead_of_saving(self):
        action = collect_ui.np.zeros(6, dtype=collect_ui.np.float32)
        session = SimpleNamespace(IDLE='idle', DONE='done', REC='recording', PAUSED='paused', RESET='reset',
                                  state='recording', recording=True, next=Mock(), pause=Mock())
        app = SimpleNamespace(jmap=SimpleNamespace(state=lambda data: action), w=SimpleNamespace(data=object()),
                              fps=30, session=session, log=Mock(), drag=None)
        leader = AutoLeader(app, collect_ui)
        with patch('sim_auto_leader.threading.Thread') as thread:
            thread.return_value.is_alive.return_value = False
            leader.update()
            leader._result = (leader._generation, False)
            leader.update()
        session.pause.assert_called_once()
        session.next.assert_not_called()

    def test_status_panel_accepts_synthetic_leader(self):
        action = collect_ui.np.zeros(6, dtype=collect_ui.np.float32)
        app = SimpleNamespace(jmap=SimpleNamespace(state=lambda data: action, to_sim=lambda a: a,
                                                   qadr=list(range(6))),
                              w=SimpleNamespace(data=object()), fps=30)
        leader = AutoLeader(app, collect_ui)
        panel = SimpleNamespace(session=SimpleNamespace(state=collect_ui.Session.IDLE),
                                reader=leader, fps=30, fps_meas=30,
                                ms={'phys': 0, 'cam': 0, 'disp': 0}, hud_extra='',
                                canvas=Mock(), _banner=1, _banner_bg=2, _hud=3, _hud_bg=4,
                                tiles={}, update_buttons=Mock(), tick_n=1,
                                BANNER=collect_ui.App.BANNER)
        collect_ui.App.update_panels(panel)
        self.assertEqual(leader.rate, 30)
        self.assertIsNone(leader.err)
        self.assertIsNotNone(leader.get()[0])
        panel.tick_n = 6
        panel.session.cfg = None
        panel.leader = leader
        panel.leader_fresh = lambda: True
        panel.lbl_leader = Mock()
        panel.pbar = Mock()
        panel.tree = Mock()
        panel.jmap = app.jmap
        panel.w = SimpleNamespace(data=SimpleNamespace(qpos=action))
        collect_ui.App.update_panels(panel)
        self.assertIn('Virtual leader', panel.lbl_leader.config.call_args.kwargs['text'])


if __name__ == '__main__':
    unittest.main()
