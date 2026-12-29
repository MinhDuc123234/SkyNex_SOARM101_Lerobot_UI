"""Lamp and hole coordinates measured in the top camera image."""
import unittest
from types import SimpleNamespace

import numpy as np

from sim_top_vision import HOLE_BIAS_PX, LAMP_VIEW_Z, HoleMap, TopCamera, locate, overlap

POCKETS = [(-0.0325, -0.0325), (-0.0325, 0.0325), (0.0325, -0.0325), (0.0325, 0.0325)]
RADIUS, FLOOR = 0.0255, 0.004


def camera(lookat=(0.18, 0.0, 0.0)):
    return TopCamera(SimpleNamespace(lookat=lookat, distance=0.884, azimuth=180.0, elevation=-89.0), 45.0, 640, 480)


def hole_mask(cam, xy):
    u, v = cam.to_image(*xy, FLOOR)
    ys, xs = np.ogrid[:480, :640]
    return (xs + 0.5 + HOLE_BIAS_PX[0] - u) ** 2 + (ys + 0.5 + HOLE_BIAS_PX[1] - v) ** 2 <= 17.5 ** 2


def lamp_box(cam, xy, z=0.004):
    u, v = cam.to_image(*xy, z + LAMP_VIEW_Z)
    return (u - 16, v - 20, u + 16, v + 20)


def holes_at(tray):
    return [np.add(tray, p) for p in POCKETS]


class TopVisionTests(unittest.TestCase):
    def setUp(self):
        self.cam, self.tray = camera(), (0.18, -0.24)
        self.map = HoleMap(POCKETS, RADIUS, FLOOR)

    def look(self, lamps, hidden=(), tray=None):
        spots = holes_at(tray or self.tray)
        masks = [hole_mask(self.cam, s) for k, s in enumerate(spots) if k not in hidden]
        return locate(self.cam, [lamp_box(self.cam, xy) for xy in lamps], masks, self.map, lambda xy: 0.004)

    def test_image_and_world_agree(self):
        u, v = self.cam.to_image(0.21, -0.15, 0.03)
        np.testing.assert_allclose(self.cam.to_world(u, v, 0.03), (0.21, -0.15), atol=1e-9)
        self.assertGreater(self.cam.to_image(0.18, 0.2, 0)[0], 320)   # world +y is right in the image
        self.assertGreater(self.cam.to_image(0.25, 0.0, 0)[1], 240)   # world +x is down

    def test_lamp_and_hole_positions(self):
        lamps = self.look([(0.15, 0.21)])
        np.testing.assert_allclose(lamps[0].position, (0.15, 0.21, 0.004), atol=1e-6)
        self.assertIsNone(lamps[0].hole)
        np.testing.assert_allclose(self.map.tray, self.tray, atol=0.0005)

    def test_lamp_over_a_hole_the_model_no_longer_sees_is_placed(self):
        self.look([(0.15, 0.21)])
        lamps = self.look([holes_at(self.tray)[1]], hidden=[1])
        self.assertEqual(lamps[0].hole, 1)
        self.assertGreater(lamps[0].score, 0.5)

    def test_lamp_beside_the_hole_is_not_placed(self):
        self.look([(0.15, 0.21)])
        lamps = self.look([np.add(holes_at(self.tray)[1], (0.0, 0.03))])
        self.assertIsNone(lamps[0].hole)

    def test_two_lamps_never_share_a_hole(self):
        spot = holes_at(self.tray)[0]
        self.look([])
        lamps = self.look([spot, np.add(spot, (0.004, 0))], hidden=[0])
        self.assertEqual(sorted(str(lamp.hole) for lamp in lamps), ['0', 'None'])

    def test_first_look_with_filled_holes(self):
        spots = holes_at(self.tray)
        lamps = self.look([spots[0], spots[2], (0.15, 0.21)], hidden=[0, 2])
        self.assertEqual([lamp.hole for lamp in lamps], [0, 2, None])

    def test_moved_tray_is_followed(self):
        self.look([(0.15, 0.21)])
        moved = (0.18, -0.255)
        lamps = self.look([holes_at(moved)[0]], hidden=[0], tray=moved)
        np.testing.assert_allclose(self.map.tray, moved, atol=0.001)
        self.assertEqual(lamps[0].hole, 0)

    def test_no_hole_visible(self):
        lamps = locate(self.cam, [lamp_box(self.cam, (0.15, 0.21))], [], self.map, lambda xy: 0.0)
        self.assertIsNone(self.map.tray)
        self.assertIsNone(lamps[0].hole)

    def test_overlap_of_a_box_outside_the_image(self):
        self.assertEqual(overlap((-50, -50, -10, -10), np.ones((480, 640), bool)), 0.0)


if __name__ == '__main__':
    unittest.main()
