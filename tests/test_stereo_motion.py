import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from visual_slam.stereo_motion import _project, information, refine, triangulate

F, C, B = 610.17784, (512., 512.), .31


def scene(rng, n=1500, noise=0.):
    z = np.exp(rng.uniform(np.log(1.5), np.log(40), n))
    X = np.c_[rng.uniform(-.7, .7, n)*z, rng.uniform(-.2, .7, n)*z, z]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([.2, -.3, .1], degrees=True).as_matrix()
    T[:3, 3] = .01, .02, .24
    Y = (X-T[:3, 3]) @ T[:3, :3]
    a, b = (_project(p, F, C, B)[0]+rng.normal(0, noise, (n, 4)) if noise else _project(p, F, C, B)[0] for p in (X, Y))
    return a, b, T


def off(T):
    D = np.eye(4)
    D[:3, :3] = Rotation.from_rotvec([.1, .1, -.1], degrees=True).as_matrix()
    D[:3, 3] = .01
    return T @ D


class StereoMotionTests(unittest.TestCase):
    def test_exact_data(self):
        a, b, T = scene(np.random.default_rng(1))
        found, ok = refine(a, b, off(T), F, C, B)
        self.assertTrue(ok)
        np.testing.assert_allclose(found, T, atol=1e-7)

    def test_wrong_matches_are_ignored(self):
        a, b, T = scene(np.random.default_rng(2), noise=.2)
        b[:150] += np.random.default_rng(3).uniform(5, 40, (150, 4))
        b[:150, 2] = b[:150, 0]-5
        found, ok = refine(a, b, off(T), F, C, B)
        self.assertTrue(ok)
        self.assertLess(np.degrees(Rotation.from_matrix(found[:3, :3].T @ T[:3, :3]).magnitude()), .02)
        self.assertLess(np.linalg.norm(found[:3, 3]-T[:3, 3]), .003)

    def test_information_is_what_a_small_move_costs(self):
        """The second camera moves a little, and every point follows as well as it can."""
        rng = np.random.default_rng(5)
        a, b, T = scene(rng, 400)
        inside, X = ((b[:, :2] > 0) & (b[:, :2] < 1024)).all(1), triangulate(a, F, C, B)
        A = information(X, T, F, C, B, (1024, 1024))
        for move in rng.normal(0, 1, (4, 6))*([1e-5]*3+[1e-4]*3):
            D = np.eye(4)
            D[:3, :3], D[:3, 3] = Rotation.from_rotvec(move[:3]).as_matrix(), move[3:]
            W, Y = np.linalg.inv(T @ D), X.copy()
            for last in (False, False, True):
                (p, Jp), (q, Jq) = _project(Y, F, C, B), _project(Y @ W[:3, :3].T+W[:3, 3], F, C, B)
                r, J = np.concatenate([a-p, b-q], 1), np.concatenate([Jp, Jq @ W[:3, :3]], 1)
                if not last:
                    Y += np.linalg.solve(np.einsum('nki,nkj->nij', J, J), np.einsum('nki,nk->ni', J, r)[..., None])[..., 0]
            self.assertAlmostEqual((r[inside]**2).sum(1).mean()/(move @ A @ move), 1, delta=.02)
        away = T @ np.diag([-1., 1, -1, 1])
        self.assertFalse(information(X, away, F, C, B, (1024, 1024)).any())  # looks the other way and sees nothing

    def test_better_than_trusting_the_points(self):
        import cv2 as cv
        K = np.array([[F, 0, C[0]], [0, F, C[1]], [0, 0, 1]])
        ours, pnp = [], []
        for k in range(12):
            a, b, T = scene(np.random.default_rng(10+k), noise=.3)
            keep = (a[:, 0]-a[:, 2] > 1) & (b[:, 0]-b[:, 2] > 1)
            a, b = a[keep], b[keep]
            _, r, t = cv.solvePnP(triangulate(a, F, C, B), b[:, :2].copy(), K, None)
            W = np.eye(4)
            W[:3, :3], W[:3, 3] = cv.Rodrigues(r)[0], t[:, 0]
            start = np.linalg.inv(W)
            found, ok = refine(a, b, start, F, C, B)
            self.assertTrue(ok)
            for out, M in ((pnp, start), (ours, found)):
                out.append(np.linalg.norm(M[:3, 3]-T[:3, 3]))
        self.assertLess(np.mean(ours), np.mean(pnp))

    def test_one_bad_point_does_not_stop_the_refinement(self):
        a, b, T = scene(np.random.default_rng(6))
        W = np.linalg.inv(T)
        bad = np.array([[0, 0, .28]])
        near = _project(bad, F, C, B)[0]
        self.assertLess((bad @ W[:3, :3].T+W[:3, 3])[0, 2], .05)
        found, ok = refine(np.r_[a, near], np.r_[b, near], T, F, C, B)
        self.assertTrue(ok)
        np.testing.assert_allclose(found, T, atol=1e-7)

    def test_too_few_points_keeps_the_start(self):
        a, b, T = scene(np.random.default_rng(4), n=5)
        found, ok = refine(a, b, T, F, C, B)
        self.assertFalse(ok)
        self.assertIs(found, T)


if __name__ == '__main__':
    unittest.main()
