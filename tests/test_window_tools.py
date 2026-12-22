import unittest

import numpy as np

from tests.test_window import CAM, drive as scene, pairs
from tools.window_record import todo
from tools.window_score import drive
from visual_slam.stereo_motion import refine
from visual_slam.window import link_information


class WindowToolTests(unittest.TestCase):
    def edges(self, frames, noise):
        T, seen, pixel = scene(np.random.default_rng(4), frames=frames, points=2500, noise=noise)
        out = {}
        for i, j, obs in pairs(seen, pixel):
            M, ok = refine(obs[:, :4], obs[:, 4:], np.linalg.inv(T[i]) @ T[j], *CAM)
            self.assertTrue(ok)
            out[i, j] = M, link_information(obs, M, *CAM), obs
        return T, out

    def test_every_arm_follows_an_exact_path(self):
        T, edges = self.edges(9, 0)
        for arm in 'ALW':
            now, final, note = drive(edges, 9, arm)
            np.testing.assert_allclose(now, T, atol=1e-5)
            np.testing.assert_allclose(final, T, atol=1e-5)
            self.assertEqual(note['lost'], 0)
            self.assertEqual(note.get('kept'), 0)

    def test_immediate_poses_use_no_later_photo(self):
        _, edges = self.edges(9, .12)
        for arm in 'LW':
            whole = drive(edges, 9, arm)[0]
            short = drive({k: e for k, e in edges.items() if k[1] < 6}, 6, arm)[0]
            np.testing.assert_array_equal(whole[:6], short)

    def test_missing_matches(self):
        _, edges = self.edges(6, .12)
        for arm in 'LW':
            some = dict(edges)
            some[1, 3] = None
            self.assertEqual(drive(some, 6, arm)[2]['lost'], 0)
            some[2, 3] = None
            self.assertEqual(drive(some, 6, arm)[2]['lost'], 3)

    def test_parts_record_every_match_once(self):
        whole = [e for v in todo(0, 60, (10, 15), lambda g, i: False).values() for e in v]
        parts = [e for a, b in ((0, 25), (25, 60)) for v in todo(a, b, (10, 15), lambda g, i: False).values() for e in v]
        self.assertEqual(sorted(whole), sorted(parts))
        self.assertEqual(len(whole), 11+10)
        self.assertEqual(todo(0, 15, (10, 15), lambda g, i: g == 10)[15], [(0, 15)])


if __name__ == '__main__':
    unittest.main()
