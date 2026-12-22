"""An interrupted local map run continues exactly."""
import unittest

import numpy as np

from tests import test_keyframe_vo as base
from tests.test_stream_vo import scene


class WindowRestoreTests(unittest.TestCase):
    setUp, stream = base.KeyframeVOTests.setUp, base.KeyframeVOTests.stream

    def test_a_restored_window_continues_exactly(self):
        whole, first, second = (self.stream(every=2, window=3, reach=2) for _ in range(3))
        want = [whole.push(i, i, *scene(3*i)).pose for i in range(9)]
        for i in range(7):
            first.push(i, i, *scene(3*i))
        state = first.state()
        second.restore(state, [(i, i, *scene(3*i)) for i in state['ids']])
        for i in range(7, 9):
            np.testing.assert_array_equal(second.push(i, i, *scene(3*i)).pose, want[i])


if __name__ == '__main__':
    unittest.main()
