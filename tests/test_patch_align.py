import unittest

import cv2 as cv
import numpy as np

from visual_slam.patch_align import align, prepare


class PatchAlignTests(unittest.TestCase):
    def test_finds_the_same_ground_point_under_slant_and_zoom(self):
        """A smooth texture seen through a known homography. The starting matches carry a steady .3 px error."""
        rng = np.random.default_rng(1)
        k = rng.normal(0, .25, (60, 2))
        phase, size = rng.uniform(0, 6.28, 60), rng.uniform(2, 8, 60)
        shade = lambda xy: 120+(size*np.cos(xy @ k.T+phase)).sum(-1)
        H = np.array([[1.08, .03, -9], [.01, 1.12, -14], [2e-5, 1.5e-4, 1]])
        yy, xx = np.mgrid[:400, :400].astype(float)
        grid = np.stack([xx, yy], -1)

        def warp(M, p):
            q = np.concatenate([p, np.ones((*p.shape[:-1], 1))], -1) @ M.T
            return q[..., :2]/q[..., 2:]
        first, second = shade(grid), shade(warp(np.linalg.inv(H), grid))
        a = rng.uniform(60, 330, (300, 2))
        truth = warp(H, a)
        found, ok = align(prepare(first), prepare(second), a, truth+rng.normal(0, .1, a.shape)+[0, -.3])
        self.assertGreater(ok.mean(), .8)
        error = (found-truth)[ok]
        self.assertLess(np.abs(error.mean(0)).max(), .01)
        self.assertLess(np.median(np.linalg.norm(error, axis=1)), .05)

    def test_unrelated_patches_are_refused(self):
        rng = np.random.default_rng(2)
        one, two = (prepare(cv.GaussianBlur(rng.uniform(0, 255, (300, 300)), (0, 0), 2)) for _ in range(2))
        a = rng.uniform(50, 250, (100, 2))
        self.assertLess(align(one, two, a, a.copy())[1].mean(), .1)


if __name__ == '__main__':
    unittest.main()
