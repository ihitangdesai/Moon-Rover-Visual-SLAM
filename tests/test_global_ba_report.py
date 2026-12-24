import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.global_ba_report import false_steps, filled, judge_steps, turned


def path(count=60, seed=0):
    rng, P = np.random.default_rng(seed), [np.eye(4)]
    for _ in range(count-1):
        D = np.eye(4)
        D[:3, :3] = Rotation.from_rotvec(rng.normal(0, .01, 3)).as_matrix()
        D[:3, 3] = rng.normal([0, 0, 1], .01)
        P.append(P[-1] @ D)
    return np.array(P)


class StepTests(unittest.TestCase):
    def test_one_false_step_is_found_and_later_ones_are_not_blamed(self):
        T, P = path(), path()
        M = np.eye(4)
        M[2, 3] = .3
        P[21:] = P[20] @ M @ np.linalg.inv(P[20]) @ P[21:]
        self.assertEqual(false_steps(P, T), {20: .3})
        self.assertEqual(false_steps(T, T), {})

    def test_steps_in_a_filled_gap_of_the_reference_do_not_count(self):
        T = path()
        D = np.eye(4)
        D[2, 3] = 1.
        for k in range(31, 40):
            T[k] = T[k-1] @ D
        self.assertEqual(np.flatnonzero(filled(T)).tolist(), list(range(30, 39)))
        P = path()
        P[35:, 2, 3] += .5
        self.assertEqual(false_steps(P, T), {})

    def test_the_turn_between_two_photos(self):
        T, P = path(), path()
        M = np.eye(4)
        M[:3, :3] = Rotation.from_euler('y', 2, degrees=True).as_matrix()
        P[30:] = P[29] @ M @ np.linalg.inv(P[29]) @ P[30:]
        self.assertAlmostEqual(turned(P, T, 20, 40), 2, places=6)
        self.assertAlmostEqual(turned(P, T, 31, 40), 0, places=6)

    def test_marks(self):
        good = lambda *a: all(judge_steps(*a).values())
        self.assertTrue(good('KITTI_05', {5: .3}, {}, (1.2, .6)))
        self.assertFalse(good('KITTI_05', {5: .3}, {5: .2}, (1.2, .1)))
        self.assertFalse(good('KITTI_05', {5: .3}, {}, (1.2, .7)))
        self.assertTrue(good('KITTI_05', {}, {}, (.2, .3)))  # too small to count
        self.assertFalse(good('KITTI_06', {5: .3}, {5: .2}, None))
        self.assertTrue(good('KITTI_06', {5: .3, 9: .4}, {5: .2}, None))
        self.assertTrue(good('KITTI_06', {}, {}, None))
        self.assertFalse(good('KITTI_00', {}, {7: .2}, None))


if __name__ == '__main__':
    unittest.main()
