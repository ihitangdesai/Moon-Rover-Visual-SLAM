import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.tilt_score import pnp, score
from visual_slam.stereo_motion import _project


def increment(tilt=0.):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([tilt, 0, 0], degrees=True).as_matrix()
    T[2, 3] = .2
    return T


class TiltScoreTests(unittest.TestCase):
    def test_steady_tilt_is_measured_for_both_step_sizes(self):
        truth = np.array([np.linalg.matrix_power(increment(), k) for k in range(301)])
        pairs = [(i, i+20, np.eye(3)) for i in range(0, 280, 5)]
        for step in (1, 5):
            T = [np.linalg.matrix_power(increment(.002), step)]*(300//step)
            s = score(T, truth[::step], pairs, step)
            self.assertAlmostEqual(s['tilt'], .04, places=6)
            self.assertAlmostEqual(s['end_deg'], .6, places=6)
        exact = score([increment()]*300, truth, pairs, 1)
        self.assertLess(max(exact['ate'], exact['ate_late'], exact['end'], abs(exact['tilt'])), 1e-9)

    def test_a_loss_is_never_bridged(self):
        truth = np.array([np.eye(4)]*4)
        self.assertEqual(score([np.eye(4), None, np.eye(4)], truth, [], 1), dict(lost=1))

    def test_pnp_uses_the_estimator_convention(self):
        rng = np.random.default_rng(5)
        z = rng.uniform(2, 15, 300)
        X = np.c_[rng.uniform(-.6, .6, 300)*z, rng.uniform(-.3, .6, 300)*z, z]
        T = increment(.3)
        Y = (X-T[:3, 3]) @ T[:3, :3]
        obs = np.c_[_project(X, 610.17784, (512, 512), .31)[0], _project(Y, 610.17784, (512, 512), .31)[0]]
        found, ids = pnp(obs)
        np.testing.assert_allclose(found, T, atol=1e-5)
        self.assertGreater(len(ids), 290)


if __name__ == '__main__':
    unittest.main()
