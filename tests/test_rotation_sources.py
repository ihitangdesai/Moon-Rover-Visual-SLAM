import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.lunar_score import published_mount
from tools.rotation_sources import gyro, lift, predict, solve, vectors


class RotationSourceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.uv = rng.uniform(50, 970, (400, 2))
        self.points = lift(self.uv, rng.uniform(2, 30, 400))
        self.T = np.eye(4)  # target camera pose in the source camera
        self.T[:3, :3] = Rotation.from_rotvec([.4, -.2, .1], degrees=True).as_matrix()
        self.T[:3, 3] = .02, -.01, .25

    def test_projection_uses_the_vo_increment_convention(self):
        np.testing.assert_allclose(predict(self.points, np.eye(4)), self.uv, atol=1e-9)
        world = np.c_[self.points, np.ones(400)]
        p = (np.linalg.inv(self.T) @ world.T).T
        np.testing.assert_allclose(predict(self.points, self.T), p[:, :2]/p[:, 2:3]*610.17784+512, atol=1e-9)

    def test_solver_recovers_motion_despite_bad_tracks(self):
        target = predict(self.points, self.T)
        target[:80] += 25
        np.testing.assert_allclose(solve(self.points, target), self.T, atol=1e-5)

    def test_gyro_in_camera_axes(self):
        M = published_mount()[:3, :3]
        t = np.linspace(0, 2, 241)
        # Body y points right, so a positive body y rate is a positive camera x rotation.
        R = gyro(t, np.tile(np.radians([0, 3., 0]), (241, 1)), np.array([0, .5, 1.5]), M)
        np.testing.assert_allclose(vectors(R), [[1.5, 0, 0], [3., 0, 0]], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
