import contextlib
import io
import tempfile
import unittest

import cv2 as cv
import numpy as np

from tests.test_stream_vo import LEFT, RIGHT, scene
from visual_slam.keyframe_vo import KeyframeStereoVO, PreciseStereoVO

BLANK = np.full((240, 320), 90, np.uint8)


class KeyframeVOTests(unittest.TestCase):
    def setUp(self):
        sink = contextlib.redirect_stdout(io.StringIO())
        sink.__enter__()
        self.addCleanup(sink.__exit__, None, None, None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.kw = dict(workers=3, output_dir=tmp.name)

    def stream(self, **kw):
        vo = KeyframeStereoVO(LEFT, RIGHT, **self.kw, **kw)
        self.addCleanup(vo.close)
        return vo

    def test_every_frame_is_measured_from_its_keyframe(self):
        vo = self.stream(every=2)
        self.assertEqual(vo.push(0, 0, *scene()).state, 'INITIAL')
        sources, total = [], np.eye(4)
        for i in range(1, 6):
            e = vo.push(i, i*100, *scene(3*i))  # 3 px at 5 m and f=300 is .05 m to the right
            self.assertEqual(e.state, 'TRACKING', e.reason)
            sources.append(e.source_id)
            total = total @ e.increment
            np.testing.assert_allclose(total, e.pose, atol=1e-12)
            self.assertAlmostEqual(e.pose[0, 3], .05*i, delta=.02)
            self.assertEqual([len(vo.core.trajectory), len(vo.core.pose_records), len(vo.core.frame_results)], [1, 1, 0])
        self.assertEqual(sources, [0, 0, 2, 2, 4])

    def test_previous_frame_takes_over_when_the_keyframe_fails(self):
        vo = self.stream()
        vo.push(0, 0, *scene())
        one = vo.push(1, 1, *scene(4))
        # An unusable keyframe, as after a large turn.
        vo.key['features'] = [([], np.array([]))]*2
        vo.key['matches'], vo.key['points'] = [], ([], [])
        e = vo.push(2, 2, *scene(8))
        self.assertEqual((e.state, e.source_id, e.segment_id), ('TRACKING', 1, 0))
        np.testing.assert_allclose(e.pose, one.pose @ e.increment, atol=1e-12)
        # Keyframes return to the fixed schedule, so a resumed run equals a continuous one.
        self.assertEqual([vo.push(i, i, *scene(8+i)).source_id for i in (3, 4, 5, 6)], [1, 1, 1, 5])

    def test_loss_has_no_pose_and_restarts_in_new_segment(self):
        vo = self.stream()
        vo.push(0, 0, *scene())
        vo.push(1, 1, *scene(4))
        for i in (2, 3):
            lost = vo.push(i, i, BLANK, BLANK)
            self.assertEqual((lost.state, lost.pose, lost.increment), ('LOST', None, None))
            self.assertTrue(lost.reason)
        self.assertEqual(vo.push(4, 4, *scene(8)).state, 'LOST')
        again = vo.push(5, 5, *scene(12))
        self.assertEqual((again.state, again.segment_id, again.source_id), ('TRACKING', 1, 4))
        np.testing.assert_allclose(again.pose, again.increment, atol=1e-12)

    def test_rows_off_the_epipolar_line_are_not_used(self):
        core = PreciseStereoVO(LEFT, RIGHT, **self.kw)
        self.addCleanup(core.close)
        rng = np.random.default_rng(3)
        z = rng.uniform(3, 9, 200)
        X = np.c_[rng.uniform(-.4, .4, 200)*z, rng.uniform(-.3, .3, 200)*z, z]
        pixel = lambda P, b=0.: np.c_[300*(P[:, 0]-b)/P[:, 2]+160, 300*P[:, 1]/P[:, 2]+120]
        Y = X-[.1, 0, 0]
        ra, rb = pixel(X, .5), pixel(Y, .5)
        ra[:30, 1] += 4
        core.right_pixels = [dict(enumerate(map(tuple, r))) for r in (ra, rb)]
        info = [dict(kp_t_pt=tuple(a), kp_t1_pt=tuple(b), left_idx_t=i, left_idx_t1=i)
                for i, (a, b) in enumerate(zip(pixel(X), pixel(Y)))]
        t, R, s = core.estimate_pose_change_pnp(list(X*1000), info, None)
        self.assertEqual((s['status'], s['refined']), ('success', True))
        self.assertGreaterEqual(min(s['inlier_indices']), 30)
        np.testing.assert_allclose(t, [.1, 0, 0], atol=1e-6)

    def test_features_sit_where_the_dots_are(self):
        core = PreciseStereoVO(LEFT, RIGHT, **self.kw)
        self.addCleanup(core.close)
        rng, (yy, xx) = np.random.default_rng(0), np.mgrid[:400, :400].astype(float)
        dots = np.array([(x, y) for x in range(60, 360, 70) for y in range(60, 360, 70)])+rng.uniform(-.5, .5, (25, 2))
        image = sum(90*np.exp(-((xx-x)**2+(yy-y)**2)/32) for x, y in dots)+110
        image = np.clip(image, 0, 255).round().astype(np.uint8)
        for tilt, turn in ((None, None), (2**.5, 0.), (2., 0.), (2., 90.)):
            keys, _ = core._view((image, tilt, turn))
            d = np.array([k.pt for k in keys])[:, None]-dots[None]
            near = d[np.arange(len(d)), np.linalg.norm(d, axis=2).argmin(1)]
            near = near[np.linalg.norm(near, axis=1) < 3]
            self.assertGreater(len(near), 10)
            self.assertLess(np.abs(np.median(near, axis=0)).max(), .05, (tilt, turn))

    def test_needs_a_rectified_pair(self):
        with self.assertRaises(ValueError):
            PreciseStereoVO(LEFT, dict(RIGHT, C=np.array([500., 20, 0])), **self.kw)

    def test_rejects_noncausal_input_without_changing_state(self):
        vo = self.stream()
        vo.push(5, 100, *scene())
        for args in ((6, 100, *scene(4)), (5, 200, *scene(4)), (6, 200, scene()[0], scene()[1][:-1])):
            with self.assertRaises(ValueError):
                vo.push(*args)
        self.assertEqual(vo.push(6, 200, *scene(4)).state, 'TRACKING')


if __name__ == '__main__':
    unittest.main()
