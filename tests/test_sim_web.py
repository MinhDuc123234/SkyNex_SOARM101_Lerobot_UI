import importlib.util
import json
import os
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import sim_web_bridge as bridge
import studio_server


class SimWebBridgeTests(unittest.TestCase):
    def setUp(self):
        self.token = bridge.prepare()
        self.frame = {'images': {'scene': '/9hmYWtl'},
                      'controls': {'pause': True, 'reset': False},
                      'mode': 'scripted', 'status': 'Running'}

    def test_session_token_and_viewer_state(self):
        commands, viewing = bridge.receive({'token': self.token, 'frame': self.frame})
        self.assertEqual(commands, [])
        self.assertFalse(viewing)
        self.assertTrue(bridge.snapshot()['active'])
        self.assertTrue(bridge.receive({'token': self.token, 'frame': self.frame})[1])
        old = self.token
        bridge.prepare()
        with self.assertRaises(PermissionError):
            bridge.receive({'token': old, 'frame': self.frame})

    def test_run_telemetry_is_checked_and_restarts_with_a_new_run(self):
        def send(time, target=None):
            sample = {'time': time, 'measured': [0.0] * 6, 'target': target or [1.0] * 6}
            bridge.receive({'token': self.token, 'frame': {**self.frame, 'details': {
                'run': {'state': 'running', 'telemetry': sample, 'command_fps': 30.0, 'camera_fps': 'x'}}}})
            return [s['telemetry']['time'] for s in bridge.snapshot(compact=True).get('telemetry_history', [])]
        self.assertEqual(send(0.0), [0.0])
        self.assertEqual(send(0.2), [0.0, 0.2])
        self.assertEqual(send(0.2), [0.0, 0.2])
        self.assertEqual(send(0.4, [1.0] * 5), [0.0, 0.2])
        self.assertEqual(send(0.4, [float('nan')] * 6), [0.0, 0.2])
        entry = bridge.snapshot(compact=True)['telemetry_history'][0]
        self.assertEqual((entry['command_fps'], entry['camera_fps']), (30.0, None))
        self.assertNotIn('telemetry_history', bridge.snapshot(compact=True, watch=False))
        self.assertEqual(send(0.1), [0.1])

    def test_commands_and_pointer_validation(self):
        bridge.receive({'token': self.token, 'frame': self.frame})
        bridge.command('pause')
        with self.assertRaises(ValueError):
            bridge.command('reset')
        with self.assertRaises(ValueError):
            bridge.pointer({'phase': 'down', 'x': 2, 'y': 0, 'button': 1})
        bridge.pointer({'phase': 'down', 'x': .2, 'y': .3, 'button': 1})
        bridge.pointer({'phase': 'up', 'x': .4, 'y': .5, 'button': 1})
        commands, _ = bridge.receive({'token': self.token, 'frame': self.frame})
        self.assertEqual(commands[0], 'pause')
        self.assertEqual([x['phase'] for x in commands[1:]], ['down', 'up'])

    def test_page_and_host_validation(self):
        self.assertEqual(studio_server.page().count('data-sim-web hidden'), 1)
        self.assertIn('data-sim-nav', studio_server.page())
        self.assertNotIn('data-path="check-device"', studio_server.page())
        server = ThreadingHTTPServer(('127.0.0.1', 0), studio_server.Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = 'http://127.0.0.1:%d/api/sim-web' % server.server_port
            with urllib.request.urlopen(url, timeout=3) as response:
                self.assertIn('active', json.load(response))
            req = urllib.request.Request(url, headers={'Host': 'evil.example'})
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(req, timeout=3)
            self.assertEqual(error.exception.code, 403)
        finally:
            server.shutdown()
            server.server_close()


@unittest.skipUnless(importlib.util.find_spec('cv2') and importlib.util.find_spec('numpy'), 'camera dependencies unavailable')
class SimWebClientTests(unittest.TestCase):
    def test_frame_controls_and_minimize(self):
        import numpy as np
        import sim_web_client
        server = ThreadingHTTPServer(('127.0.0.1', 0), studio_server.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        token = bridge.prepare()
        class Button:
            def __init__(self): self.calls = 0
            def cget(self, name): return 'normal'
            def winfo_exists(self): return True
            def invoke(self): self.calls += 1
        class Canvas:
            def __init__(self): self.events = []
            def winfo_width(self): return 800
            def winfo_height(self): return 400
            def event_generate(self, name, **kw): self.events.append((name, kw))
        class App:
            def __init__(self):
                self.last_imgs = {n: np.zeros((40, 60, 3), dtype=np.uint8) for n in ('top','side','opposite')}
                self._web_gripper = np.zeros((40, 40, 3), dtype=np.uint8)
                self._web_controls = {'pause': Button()}
                self._web_status = type('Status', (), {'get': lambda self: 'Running'})()
                self.calls = []
                self.canvas = Canvas()
                self.minimized = 0
                self.alive = True
            def camera_preview(self, name, image): return image
            def after(self, delay, fn): self.calls.append(fn)
            def winfo_exists(self): return self.alive
            def iconify(self): self.minimized += 1
            def on_press(self, event): self.canvas.events.append(('press', event.x, event.y))
            def on_move(self, event): self.canvas.events.append(('move', event.x, event.y))
            def on_release(self, event): self.canvas.events.append(('release', event.x, event.y))
            def on_press_pan(self, event): self.canvas.events.append(('pan', event.x, event.y))
            def on_move_pan(self, event): self.canvas.events.append(('pan move', event.x, event.y))
        app = App()
        try:
            with patch.dict(os.environ, {'SKYNEX_PORT': str(server.server_port), 'SKYNEX_SIM_WEB_TOKEN': token}):
                sim_web_client.start(app, 'scripted')
                scene = np.zeros((60, 80, 3), dtype=np.uint8)
                app._publish_ui_frame(scene)
                deadline = time.monotonic() + 8
                while not bridge.snapshot()['active'] and time.monotonic() < deadline: time.sleep(.05)
                self.assertTrue(bridge.snapshot()['active'])
                self.assertEqual(set(bridge.snapshot()['images']), {'scene','top','side','opposite','gripper'})
                bridge.command('pause')
                bridge.pointer({'phase':'down','x':.25,'y':.5,'button':1})
                time.sleep(.22)
                app._publish_ui_frame(scene)
                deadline = time.monotonic() + 5
                while len(app.calls) and time.monotonic() < deadline:
                    app.calls.pop(0)()
                    if app.minimized and app._web_controls['pause'].calls and app.canvas.events: break
                    time.sleep(.05)
                self.assertEqual(app.minimized, 1)
                self.assertEqual(app._web_controls['pause'].calls, 1)
                self.assertEqual(app.canvas.events, [('press', 200, 200)])
                app.alive = False
                if app.calls: app.calls.pop(0)()
        finally:
            app.alive = False
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    unittest.main()
