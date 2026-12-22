import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from visual_slam.stereo_motion import _project, refine
from visual_slam.window import join_tracks, link_information, solve_links, solve_window

CAM = 610.17784, (512., 512.), .31


def drive(rng, frames=5, points=900, noise=.12):
    """A ground plane seen from a rover moving 1.2 m per keyframe. Returns true poses and noisy pixels per keyframe."""
    step = np.eye(4)
    step[:3, :3] = Rotation.from_rotvec([.1, .8, .05], degrees=True).as_matrix()
    step[:3, 3] = .02, 0, 1.2
    T = [np.eye(4)]
    for _ in range(frames-1):
        T.append(T[-1] @ step)
    z = np.exp(rng.uniform(np.log(2.5), np.log(40), points))
    X = np.c_[rng.uniform(-.7, .7, points)*z, 1.3+rng.normal(0, .15, points)-.02*z, z]
    seen, pixel = [], []
    for P in T:
        Y = (X-P[:3, 3]) @ P[:3, :3]
        q = np.where(Y[:, 2:] > .5, _project(np.maximum(Y, [-1e9, -1e9, .5]), *CAM)[0], -1)
        seen.append((q > 0).all(1) & (q < 1024).all(1))
        pixel.append(q+rng.normal(0, noise, q.shape) if noise else q)
    return np.array(T), np.array(seen), np.array(pixel)


def pairs(seen, pixel, reach=3):
    out = []
    for j in range(len(seen)):
        for i in range(max(0, j-reach), j):
            m = seen[i] & seen[j]
            out.append((i, j, np.c_[pixel[i][m], pixel[j][m]]))
    return out


def rough(T, rng):
    out = T.copy()
    for k in range(1, len(T)):
        D = np.eye(4)
        D[:3, :3] = Rotation.from_rotvec(rng.normal(0, .1, 3), degrees=True).as_matrix()
        D[:3, 3] = rng.normal(0, .02, 3)
        out[k] = T[k] @ D
    return out


class WindowTests(unittest.TestCase):
    def test_exact_data_gives_the_exact_path(self):
        rng = np.random.default_rng(1)
        T, seen, pixel = drive(rng, noise=0)
        found, _, ok = solve_window(rough(T, rng), *join_tracks(pairs(seen, pixel)), *CAM)
        self.assertTrue(ok)
        np.testing.assert_allclose(found, T, atol=1e-6)

    def test_two_keyframes_equal_the_pipeline_refinement(self):
        rng = np.random.default_rng(2)
        T, seen, pixel = drive(rng, frames=2)
        (_, _, obs), = pairs(seen, pixel)
        start = rough(T, rng)
        a, ok = refine(obs[:, :4], obs[:, 4:], start[1], *CAM)
        found, _, good = solve_window(start, *join_tracks([(0, 1, obs)]), *CAM)
        self.assertTrue(ok and good)
        np.testing.assert_allclose(found[1], a, atol=1e-6)

    def test_both_methods_beat_the_last_keyframe_alone(self):
        error = dict(last=[], links=[], window=[])
        for seed in range(8):
            rng = np.random.default_rng(10+seed)
            T, seen, pixel = drive(rng)
            chain, links, matches = [np.eye(4)], [], pairs(seen, pixel)
            for i, j, obs in matches:
                M, ok = refine(obs[:, :4], obs[:, 4:], np.linalg.inv(T[i]) @ T[j], *CAM)
                self.assertTrue(ok)
                links.append((i, j, M, link_information(obs, M, *CAM)))
                if j == i+1:
                    chain.append(chain[-1] @ M)
            linked, ok = solve_links(chain, links)
            window, _, good = solve_window(chain, *join_tracks(matches), *CAM)
            self.assertTrue(ok and good)
            for name, P in (('last', chain), ('links', linked), ('window', window)):
                error[name].append(np.linalg.norm(np.array(P)[-1, :3, 3]-T[-1, :3, 3]))
        mean = {k: np.sqrt(np.mean(np.square(v))) for k, v in error.items()}
        self.assertLess(mean['links'], mean['last'], mean)
        self.assertLess(mean['window'], mean['last'], mean)

    def test_wrong_matches_do_little_harm(self):
        rng = np.random.default_rng(3)
        T, seen, pixel = drive(rng)
        matches = []
        for i, j, obs in pairs(seen, pixel):
            obs = obs.copy()
            obs[:20, 4:] += np.tile(rng.uniform(5, 30, (20, 2)), 2)
            matches.append((i, j, obs))
        found, _, ok = solve_window(rough(T, rng), *join_tracks(matches), *CAM)
        self.assertTrue(ok)
        self.assertLess(np.linalg.norm(found[-1, :3, 3]-T[-1, :3, 3]), .05)

    def test_joining(self):
        a, b, c, d = ([float(10*k+q) for q in range(4)] for k in range(4))
        point, frame, pixels = join_tracks([(0, 1, np.array([a+b])), (1, 2, np.array([b+c])), (0, 2, np.array([d+a]))])
        self.assertEqual(np.bincount(point).tolist(), [3, 2])
        # The same keyframe seeing one point at two places is refused.
        point, frame, pixels = join_tracks([(0, 1, np.array([a+b])), (1, 2, np.array([b+c])), (0, 2, np.array([d+c]))])
        self.assertEqual(len(point), 0)


if __name__ == '__main__':
    unittest.main()
