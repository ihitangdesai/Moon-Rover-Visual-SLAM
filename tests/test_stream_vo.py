"""Accelerated steps against the originals, and the streaming contract."""
import contextlib
import io
import tempfile
import unittest

import cv2 as cv
import numpy as np

from visual_slam.slam_core import ImprovedVisualSLAM
from visual_slam.streaming import FastStereoVO, StreamingStereoVO

F, B = 300., 500.
LEFT = dict(C=np.zeros(3), A=np.array([0, 0, 1.]), H=np.array([F, 0, 160]), V=np.array([0, F, 120]))
RIGHT = dict(LEFT, C=np.array([B, 0, 0]))


def scene(shift=0., seed=0):
    """Fronto-parallel textured plane at 5 m: disparity 30 px, camera moves right by shift px."""
    rng = np.random.default_rng(seed)
    texture = cv.GaussianBlur(rng.integers(0, 255, (240, 500), np.uint8), (0, 0), 2)
    texture = cv.normalize(texture, None, 0, 255, cv.NORM_MINMAX)
    crop = lambda x: cv.warpAffine(texture, np.float32([[1, 0, -x], [0, 1, 0]]), (320, 240))
    return crop(40+shift), crop(70+shift)


class StreamVOTests(unittest.TestCase):
    def setUp(self):
        sink = contextlib.redirect_stdout(io.StringIO())
        sink.__enter__()
        self.addCleanup(sink.__exit__, None, None, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        kw = dict(output_dir=self.tmp.name, pnp_recovery=True)
        self.old = ImprovedVisualSLAM(LEFT, RIGHT, **kw)
        self.new = FastStereoVO(LEFT, RIGHT, workers=3, **kw)
        self.addCleanup(self.new.close)

    def test_features_and_matches_are_identical(self):
        images = scene()
        old = [self.old.extract_features(x) for x in images]
        new = self.new.extract_pair(images)
        for (ka, da), (kb, db) in zip(old, new):
            self.assertGreater(len(ka), 100)
            self.assertEqual([(k.pt, k.size, k.angle, k.octave) for k in ka],
                             [(k.pt, k.size, k.angle, k.octave) for k in kb])
            np.testing.assert_array_equal(da, db)
        found = []
        for vo in (self.old, self.new):
            cv.setRNGSeed(3)
            found.append([(m.queryIdx, m.trainIdx, m.distance)
                          for m in vo.asift.match_features(old[0][1], old[1][1])])
        self.assertGreater(len(found[0]), 50)
        self.assertEqual(*found)

    def test_triangulation_matches_scalar_code_including_rejections(self):
        rng = np.random.default_rng(1)
        left = rng.uniform([0, 0], [320, 240], (3000, 2))
        # Includes negative, zero and tiny disparity and gross vertical mismatch.
        right = left-np.c_[rng.uniform(-3, 60, 3000), rng.normal(0, 15, 3000)]
        right[:5] = left[:5]
        points, valid = self.new._triangulate(left, right)
        expected = [self.old.triangulator.triangulate_point_robust(a, b) for a, b in zip(left, right)]
        np.testing.assert_array_equal(valid, [p is not None for p in expected])
        self.assertTrue(0 < valid.sum() < 3000)
        np.testing.assert_allclose(points[valid], [p for p in expected if p is not None], rtol=1e-9)

    def test_consensus_search_matches_sequential_search(self):
        rng = np.random.default_rng(2)
        for n, bad in ((6, 1), (40, 15), (200, 90)):
            src = rng.uniform(-10, 10, (n, 3))
            R = cv.Rodrigues(np.array([.1, -.2, .05]))[0]
            dst = src @ R.T+[1, 2, .5]+rng.normal(0, .05, (n, 3))
            dst[:bad] += rng.uniform(3, 8, (bad, 3))
            args = (src, dst, .3, 200)
            a = ImprovedVisualSLAM._search_consensus(self.old, *args, np.random.default_rng(4))
            b = self.new._search_consensus(*args, np.random.default_rng(4))
            np.testing.assert_array_equal(a[0], b[0])
            self.assertEqual(a[1], b[1])
        line = np.outer(np.arange(8.), [1, 1, 1])
        self.assertEqual(self.new._search_consensus(line, line, .3, 50, np.random.default_rng(0)), (None, 0))

    def stream(self):
        vo = StreamingStereoVO(LEFT, RIGHT, workers=3, output_dir=self.tmp.name)
        self.addCleanup(vo.close)
        return vo

    def test_stream_recovers_metric_motion_with_bounded_state(self):
        vo = self.stream()
        self.assertEqual(vo.push(0, 0, *scene()).state, 'INITIAL')
        for i in range(1, 4):
            # 6 px at 5 m and f=300 is 0.1 m to the right.
            e = vo.push(i, i*100, *scene(6*i))
            self.assertEqual(e.state, 'TRACKING', e.reason)
            self.assertAlmostEqual(np.linalg.norm(e.increment[:3, 3]), .1, delta=.02)
            self.assertAlmostEqual(e.pose[0, 3], .1*i, delta=.03)
            self.assertEqual([len(vo.core.trajectory), len(vo.core.pose_records),
                              len(vo.core.frame_results)], [1, 1, 0])

    def test_loss_has_no_pose_and_restarts_in_new_segment(self):
        vo = self.stream()
        blank = np.full((240, 320), 90, np.uint8)
        vo.push(0, 0, *scene())
        self.assertEqual(vo.push(1, 1, *scene(6)).segment_id, 0)
        for i in (2, 3):
            lost = vo.push(i, i, blank, blank)
            self.assertEqual((lost.state, lost.pose, lost.increment), ('LOST', None, None))
            self.assertTrue(lost.reason)
        self.assertEqual(vo.push(4, 4, *scene(12)).state, 'LOST')  # no features in its predecessor
        again = vo.push(5, 5, *scene(18))
        self.assertEqual((again.state, again.segment_id), ('TRACKING', 1))
        np.testing.assert_allclose(again.pose, again.increment)

    def test_rejects_noncausal_or_invalid_input_without_changing_state(self):
        vo = self.stream()
        vo.push(5, 100, *scene())
        for args in ((6, 100, *scene(6)), (6, 50, *scene(6)), (5, 200, *scene(6)),
                     (6, 200, scene()[0], scene()[1][:-1]), (6, 200, *[x.astype(float) for x in scene()])):
            with self.assertRaises(ValueError):
                vo.push(*args)
        self.assertEqual(vo.push(6, 200, *scene(6)).state, 'TRACKING')


if __name__ == '__main__':
    unittest.main()
