import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from inference_worker import FOLDED_POSE, sim_start_pose
from sim_policy_bridge import PolicyLink, SimClient


class PolicyBridgeTests(unittest.TestCase):
    def setUp(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        self.link = PolicyLink(port, 'token', log=lambda *a: None)
        self.link.start()
        self.client = SimClient(port, 'token')

    def tearDown(self):
        self.client.close()
        self.link.server.close()

    def test_large_observations_are_received_quickly(self):
        noise = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
        self.client.call(op='hello', cams=['top', 'side', 'opposite'])
        began = time.perf_counter()
        for seq in range(5):
            self.link.publish([0] * 6, {name: noise for name in ('top', 'side', 'opposite')})
            reply = self.client.call(op='obs', after=seq)
            self.assertEqual(reply['seq'], seq + 1)
            self.assertEqual(len(reply['images']), 3)
        self.assertLess(time.perf_counter() - began, 2.5)  # one read per byte took seconds for each of them

    def test_only_the_control_connection_prepares_the_arm(self):
        self.client.call(op='hello', cams=['top'], mapping='', start_pose=list(FOLDED_POSE))
        self.client.call(op='hello', cams=['top'])
        self.assertEqual(self.link.setup_request, {'mapping': '', 'start_pose': list(FOLDED_POSE)})

    def test_start_pose_must_be_inside_the_training_range(self):
        from safetensors.numpy import save_file
        for high, expected in ((200.0, list(FOLDED_POSE)), (50.0, None)):
            with tempfile.TemporaryDirectory() as folder:
                save_file({'observation.state.min': np.full(6, -200, np.float32),
                           'observation.state.max': np.full(6, high, np.float32)},
                          str(Path(folder) / 'policy_preprocessor_step_3_normalizer_processor.safetensors'))
                self.assertEqual(sim_start_pose(folder), expected)


if __name__ == '__main__':
    unittest.main()
