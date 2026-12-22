"""The local map inside the pipeline."""
import unittest

import numpy as np

from tests import test_keyframe_vo as base
from tests.test_stream_vo import scene


class WindowVOTests(unittest.TestCase):
    setUp, stream = base.KeyframeVOTests.setUp, base.KeyframeVOTests.stream

    def test_window_is_off_by_default_and_changes_only_keyframes(self):
        plain, window = self.stream(every=2), self.stream(every=2, window=4)
        self.assertEqual(plain.window, 0)
        total = np.eye(4)
        for i in range(9):
            a, b = (vo.push(i, i, *scene(3*i)) for vo in (plain, window))
            self.assertEqual((a.state, a.source_id), (b.state, b.source_id))
            if i < 2:
                np.testing.assert_array_equal(a.pose, b.pose)
            if i:
                total = total @ b.increment
                np.testing.assert_allclose(total, b.pose, atol=1e-12)
                self.assertAlmostEqual(b.pose[0, 3], .05*i, delta=.02)
            self.assertEqual('window' in b.stages, i > 0 and i % 2 == 0)
        self.assertEqual(([f['id'] for f in window.frames], plain.frames), ([2, 4, 6, 8], []))
        self.assertIn((2, 8), [m[:2] for m in window.matches])
        self.assertEqual(window.core.adaptive_params.params, plain.core.adaptive_params.params)

    def test_a_loss_empties_the_window(self):
        vo = self.stream(every=2, window=4)
        for i in range(5):
            vo.push(i, i, *scene(3*i))
        self.assertEqual(vo.push(5, 5, base.BLANK, base.BLANK).state, 'LOST')
        self.assertEqual((vo.frames, vo.matches), ([], []))
        self.assertEqual(vo.push(6, 6, *scene()).state, 'LOST')
        with self.assertRaises(ValueError):
            vo.state()
        for i in range(7, 13):
            e = vo.push(i, i, *scene(3*(i-6)))
            self.assertEqual((e.state, e.segment_id), ('TRACKING', 1))
            self.assertAlmostEqual(e.pose[0, 3], .05*(i-6), delta=.02)
        self.assertGreaterEqual(min(f['id'] for f in vo.frames), 6)


if __name__ == '__main__':
    unittest.main()
