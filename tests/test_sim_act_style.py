"""GLF-ACT's ACT-like tremble must stay out of the precise phases."""
import unittest

try:
    import numpy as np
    import sim_act_style as style
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, 'numpy unavailable')
class ActStyleTests(unittest.TestCase):
    def run_style(self, strength, seconds=60, dt=0.002):
        act = style.ActStyle(seed=3)
        steps = [act.step(dt, strength) for _ in range(int(seconds / dt))]
        return np.degrees([s[0] for s in steps]), [s[1] for s in steps if s[1]]

    def test_free_motion_hesitates_and_jumps_at_every_chunk(self):
        offset, stalls = self.run_style(style.FREE)
        chunks = [s for s in stalls if s >= style.STALL_S[0]]
        self.assertTrue(60 / style.CHUNK_S[1] - 1 <= len(chunks) <= 60 / style.CHUNK_S[0] + 1)
        self.assertGreater(len(stalls), len(chunks))
        self.assertLessEqual(max(stalls), style.STALL_S[1])
        self.assertGreater(np.abs(offset).max(), 2.0)
        self.assertLess(np.abs(offset).max(), 10.0)

    def test_almost_still_next_to_lamps_and_holes(self):
        offset, stalls = self.run_style(style.FINE)
        self.assertLessEqual(max(stalls), style.HITCH_S[1])  # short stops only, no new chunk
        self.assertLess(np.abs(offset).max(), 0.15)

    def test_way_back_to_rest_is_smooth(self):
        act = style.ActStyle(seed=3)
        for _ in range(2000):
            act.step(0.002, style.FREE)
        steps = [act.step(0.002, 0.0) for _ in range(1000)]
        self.assertFalse(any(stall for _, stall in steps))
        sizes = [np.abs(offset).max() for offset, _ in steps]
        self.assertTrue(all(b <= a for a, b in zip(sizes, sizes[1:])))
        self.assertLess(np.degrees(sizes[-1]), 0.01)

    def test_search_misses_get_smaller_and_stay_in_radius(self):
        act = style.ActStyle(seed=3)
        for _ in range(200):
            offsets = act.search_offsets(0.016)
            sizes = [np.linalg.norm(o) for o in offsets]
            self.assertIn(len(sizes), (2, 3))
            self.assertLessEqual(max(sizes), 0.016)
            self.assertLess(sizes[-1], 0.0121)
            self.assertLess(np.dot(offsets[0], offsets[1]), 0)  # the other side
            self.assertTrue(all(o[2] == 0 for o in offsets))

    def test_first_look_is_straight_and_later_ones_vary_up_to_the_lamps(self):
        act = style.ActStyle(seed=3)
        for limit in (40.0, -40.0):
            act.heading = None
            headings = [act.next_heading(limit) for _ in range(60)]
            self.assertEqual(headings[0], 0.0)
            self.assertTrue(all(0 <= h / limit <= 1 for h in headings))  # never past the lamps
            self.assertGreater(np.ptp(headings), 25)
            self.assertGreater(np.median(np.abs(np.diff(headings))), 8)
        swings = [pose[0] for pose in act.look_around()]
        self.assertTrue(all(a * b < 0 for a, b in zip(swings, swings[1:])))
        self.assertLess(abs(swings[-1]), abs(swings[0]))


if __name__ == '__main__':
    unittest.main()
