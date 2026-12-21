import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from tools.lunar_score import angle, fit_rotation, published_mount


class LunarScoreTests(unittest.TestCase):
    def test_published_mount_looks_forward_and_down(self):
        M = published_mount()
        look = M[:3, :3] @ [0, 0, 1]
        np.testing.assert_allclose(look, [np.cos(np.radians(20)), 0, np.sin(np.radians(20))], atol=1e-12)
        np.testing.assert_allclose(M[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(M[:3, :3]), 1)

    def test_mount_rotation_is_recovered_from_increments(self):
        M = published_mount()
        rng = np.random.default_rng(0)
        B = np.tile(np.eye(4), (50, 1, 1))
        B[:, :3, :3] = Rotation.from_rotvec(rng.normal(0, .02, (50, 3))).as_matrix()
        B[:, :3, 3] = rng.normal(0, .2, (50, 3))
        D = np.linalg.inv(M) @ B @ M
        self.assertLess(angle(fit_rotation(D, B, np.ones(50, bool)).T @ M[:3, :3]), 1e-6)


if __name__ == '__main__':
    unittest.main()
