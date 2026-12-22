import unittest

import numpy as np

from tools.detector_score import poses_at


class PosesAtTests(unittest.TestCase):
    def test_repeated_rows_do_not_shift_the_rest(self):
        times = np.array([0, 100, 100, 200, 300])*10**6
        poses = np.zeros((5, 4, 4))
        poses[:, 0, 3] = [0, 1, 1, 2, 3]
        found = poses_at(np.array([0, 100, 200, 300])*10**6+100, times, poses)
        np.testing.assert_array_equal(found[:, 0, 3], [0, 1, 2, 3])

    def test_disagreeing_or_missing_rows_are_refused(self):
        poses = np.zeros((3, 4, 4))
        poses[:, 0, 3] = [0, 1, 2]
        with self.assertRaises(ValueError):
            poses_at([0, 10**8], [0, 10**8, 10**8], poses)
        with self.assertRaises(ValueError):
            poses_at([0, 5*10**7], [0, 10**8, 2*10**8], poses)


if __name__ == '__main__':
    unittest.main()
