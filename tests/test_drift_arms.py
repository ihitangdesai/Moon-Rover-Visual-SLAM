import unittest

import numpy as np

from tests.test_window import CAM, drive as scene, pairs
from tools.drift_arms import drive
from tools.window_score import drive as known
from visual_slam.stereo_motion import refine
from visual_slam.window import join_tracks, link_information, solve_window


class DriftArmTests(unittest.TestCase):
    def setUp(self):
        self.T, seen, pixel = scene(np.random.default_rng(4), frames=7, points=2500, noise=.12)
        self.edges = {}
        for i, j, o in pairs(seen, pixel):
            M, ok = refine(o[:, :4], o[:, 4:], np.linalg.inv(self.T[i]) @ self.T[j], *CAM)
            self.assertTrue(ok)
            self.edges[i, j] = M, link_information(o, M, *CAM), o

    def test_equal_errors_change_nothing(self):
        same = {k: (*e, np.ones(len(e[2]))) for k, e in self.edges.items()}
        np.testing.assert_array_equal(drive(same, 7)[0], known(self.edges, 7, 'W')[0])
        o = self.edges[0, 1][2]
        start = self.edges[0, 1][0]
        np.testing.assert_allclose(refine(o[:, :4], o[:, 4:], start, *CAM, sigma=np.ones(len(o)))[0], refine(o[:, :4], o[:, 4:], start, *CAM)[0], atol=1e-14)

    def test_a_match_with_a_large_expected_error_counts_less(self):
        (M, _, o), bad = self.edges[0, 1], slice(0, None, 4)
        o, error = o.copy(), np.ones(len(o))
        o[bad, 5], o[bad, 7], error[bad] = o[bad, 5]+.8, o[bad, 7]+.8, 50.
        good = o[error == 1]
        clean = refine(good[:, :4], good[:, 4:], M, *CAM)[0]  # what remains if the bad quarter is left out
        off = lambda T: np.abs(T-clean).max()
        self.assertLess(off(refine(o[:, :4], o[:, 4:], M, *CAM, sigma=error)[0]), .1*off(refine(o[:, :4], o[:, 4:], M, *CAM)[0]))
        point, frame, pixels = join_tracks([(0, 1, o)])
        at = dict(zip(map(tuple, np.r_[o[:, :2], o[:, 4:6]].tolist()), np.r_[error, error]))
        sigma = [at[tuple(p)] for p in pixels[:, :2].tolist()]
        new, _, ok = solve_window([np.eye(4), M], point, frame, pixels, *CAM, sigma=sigma)
        self.assertTrue(ok)
        self.assertLess(off(new[1]), .1*off(solve_window([np.eye(4), M], point, frame, pixels, *CAM)[0][1]))


if __name__ == '__main__':
    unittest.main()
