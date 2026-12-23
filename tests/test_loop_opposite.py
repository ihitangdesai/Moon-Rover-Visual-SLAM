import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from tools.loop_features import load, save
from tools.loop_opposite import SEEDS, choose, correct, judge, shared, summary
from tools.lunar_score import published_mount


def rover(x, y, turn):
    """Left camera pose of a rover on level ground. World z points down."""
    G = np.eye(4)
    G[:3, :3] = Rotation.from_euler('z', turn, degrees=True).as_matrix()
    G[:2, 3] = x, y
    return G @ published_mount()


def ground(P, forward, right=0.):
    """A ground point, 1.49 m below the camera, in the camera frame of P."""
    h = P[:2, 2]/np.linalg.norm(P[:2, 2])
    X = np.r_[P[:2, 3]+forward*h+right*np.array([-h[1], h[0]]), P[2, 3]+1.49]
    return ((X-P[:3, 3]) @ P[:3, :3])[None]


class LoopOppositeTests(unittest.TestCase):
    def test_same_spot_facing_the_other_way_shares_nothing(self):
        a = rover(0, 0, 0)
        b = a.copy()
        b[:3, :3] = Rotation.from_euler('z', 180, degrees=True).as_matrix() @ a[:3, :3]
        for forward in (1.5, 3, 6, 12):
            self.assertFalse(shared(ground(a, forward), a, b)[0])
        b[0, 3] += 6
        self.assertTrue(shared(ground(a, 3), a, b)[0])
        self.assertFalse(shared(ground(a, 7), a, b)[0])  # behind the second rover

    def test_very_different_sizes_do_not_count(self):
        a, b = rover(0, 0, 0), rover(-12, 0, 0)
        self.assertFalse(shared(ground(a, 3), a, b)[0])  # 3 m against 15 m
        self.assertTrue(shared(ground(a, 9), a, b)[0])   # 9 m against 21 m

    def test_chosen_pairs_have_the_arrangement(self):
        P = np.array([rover(4*k, 0, 0) for k in range(12)]+[rover(100-4*k, 50+.7*k, 180) for k in range(12)])
        flat = np.c_[np.zeros((24, 2)), np.full(24, -1.5+1.49)]
        cells = [(6, 2, 165, 181), (6, 0, 0, 15)]
        pairs = choose(P, flat, 4.12, cells, np.random.default_rng(0))
        self.assertEqual({q['cell'][2] for q in pairs}, {0, 165})
        for q in pairs:
            self.assertGreaterEqual(np.linalg.norm(P[q['a'], :2, 3]-P[q['b'], :2, 3]), 30)
            d = P[q['b'], :2, 3]+q['shift'][:2]-P[q['a'], :2, 3]
            h = P[q['a'], :2, 2]/np.linalg.norm(P[q['a'], :2, 2])
            self.assertLessEqual(abs(d @ h-q['cell'][0]), 1)
            self.assertLessEqual(abs(abs(d @ [-h[1], h[0]])-q['cell'][1]), 1)
            np.testing.assert_allclose(np.array(q['shift'][:2])/4.12, q['tiles'], atol=1e-9)
            self.assertAlmostEqual(q['shift'][2], 0)

    def test_a_keyframe_without_known_ground_is_never_picked(self):
        P = np.array([rover(4*k, 0, 0) for k in range(12)]+[rover(100-4*k, 50+.7*k, 180) for k in range(12)])
        flat = np.zeros((24, 3))
        flat[3] = np.nan
        pairs = choose(P, flat, 4.12, [(6, 0, 165, 181)], np.random.default_rng(0))
        self.assertTrue(pairs)
        self.assertNotIn(3, {q[k] for q in pairs for k in 'ab'})

    def test_slopes_that_differ_are_left_out(self):
        P = np.array([rover(4*k, 0, 0) for k in range(12)]+[rover(100-4*k, 50, 180) for k in range(12)])
        tilted = np.zeros((24, 3))
        tilted[12:, 0] = np.tan(np.radians(4))
        self.assertEqual(choose(P, tilted, 4.12, [(6, 0, 165, 181)], np.random.default_rng(0)), [])

    def test_judging(self):
        a, b = rover(0, 0, 0), rover(6, 0, 180)
        T = np.linalg.inv(a) @ b
        good = dict(zip(('side', 'height', 'turn'), judge(T, a, b)), refined=True)
        self.assertTrue(correct(good))
        b[0, 3] += 4.12
        wrong = dict(zip(('side', 'height', 'turn'), judge(T, a, b)), refined=True)
        self.assertAlmostEqual(wrong['side'], 4.12)
        self.assertFalse(correct(wrong))

    def test_missing_results_are_refused(self):
        pairs = [dict(cell=[4, 0, 150, 165])]*2
        with self.assertRaises(SystemExit):
            summary(pairs, [dict(pair=0, results=[])])

    def test_saved_keyframe_is_exact(self):
        rng = np.random.default_rng(1)
        desc = rng.integers(0, 256, (6, 128)).astype(np.float32)
        keys = [cv.KeyPoint(*rng.uniform(0, 1000, 2).astype(np.float32).tolist(), 3.5, 20., .1, 513) for _ in range(6)]
        stereo = {s: ([(0, 1), (2, 3)], (list(rng.random((2, 3))), [(0, 1), (2, 3)])) for s in SEEDS}
        with tempfile.TemporaryDirectory() as d:
            save(Path(d)/'a.npz', [(keys, desc)]*2, stereo)
            features, back = load(Path(d)/'a.npz')
        self.assertEqual([(k.pt, k.size, k.angle, k.response, k.octave) for k in features[0][0]],
                         [(k.pt, k.size, k.angle, k.response, k.octave) for k in keys])
        np.testing.assert_array_equal(features[1][1], desc)
        self.assertEqual(back[42][0], stereo[42][0])
        np.testing.assert_array_equal(back[42][1][0], stereo[42][1][0])


if __name__ == '__main__':
    unittest.main()
