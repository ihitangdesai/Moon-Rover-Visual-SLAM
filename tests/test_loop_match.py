import unittest

import numpy as np

from tests.test_loop_opposite import rover
from tools.loop_guided import accepted, offset, predictions
from visual_slam.loop_match import guided_matches


class GuidedMatchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.a, self.b = rover(0, 0, 0), rover(9, 0, 180)
        n = 300
        world = np.c_[rng.uniform(1, 8, n), rng.uniform(-2, 2, n), np.zeros(n)]
        look = rng.integers(0, 256, (n, 128)).astype(np.float32)
        # The second photo sees every point and its copy one tile further, and the copy looks slightly more alike.
        both = np.r_[world, world+[4.12, 0, 0]]
        desc = np.r_[look+2, look+1]
        local = lambda X, P: (X-P[:3, 3]) @ P[:3, :3]
        self.source = np.arange(n)+7, look, local(world, self.a)
        self.target = np.arange(2*n)[::-1], desc, local(both, self.b)
        self.n = n

    def answers(self, offset, radius=1.8):
        b = self.b.copy()
        b[:2, 3] += offset
        return {(m.queryIdx-7, 2*self.n-1-m.trainIdx) for m in guided_matches(self.source, self.target, self.a, b, radius)}

    def test_the_copy_one_tile_away_cannot_win(self):
        for offset in ((0, 0), (1.4, 0), (-1.4, 0), (0, 1.4)):
            self.assertEqual(self.answers(offset), {(i, i) for i in range(self.n)}, offset)

    def test_a_rover_wrong_by_a_whole_tile_is_fooled(self):
        found = self.answers((-4.12, 0))
        self.assertTrue(found)
        self.assertTrue(all(j == i+self.n for i, j in found))

    def test_without_a_limit_the_copy_wins(self):
        self.assertEqual(self.answers((0, 0), 1e3), {(i, i+self.n) for i in range(self.n)})

    def test_ambiguous_points_are_left_out(self):
        rows, desc, X = self.target
        desc = desc.copy()
        desc[:self.n] = desc[self.n:]+np.eye(128, dtype=np.float32)[0]  # two candidates almost equally alike
        self.target = rows, desc, X
        self.assertEqual(self.answers((0, 0), 1e3), set())

    def test_nothing_to_compare(self):
        empty = np.zeros(0, int), np.zeros((0, 128), np.float32), np.zeros((0, 3))
        self.assertEqual(guided_matches(empty, self.target, self.a, self.b, 1.8), [])
        self.assertEqual(guided_matches(self.source, self.target, self.a, self.b+np.pad([[1e3]], ((0, 3), (3, 0))), 1.8), [])

    def test_the_rule_measures_from_the_prediction(self):
        a = self.a
        b = self.b.copy()
        b[0, 3] += 4.12
        r = dict(refined=True, points=50, T=(np.linalg.inv(a) @ b).tolist())
        r['off'] = offset(r, self.b, a)
        np.testing.assert_allclose(r['off'], [4.12, 0], atol=1e-9)
        self.assertFalse(accepted(r, np.zeros(2)))
        self.assertTrue(accepted(r, np.array([3., 0])))  # a rover 3 m off believes the wrong tile
        self.assertFalse(accepted(dict(r, points=29), np.array([3., 0])))

    def test_predictions_have_the_planned_size(self):
        for level, shift in predictions(50).items():
            np.testing.assert_allclose(np.hypot(*shift.T), level)


if __name__ == '__main__':
    unittest.main()
