"""Relief patches inside the pipeline: the same path as step by step, resuming, a fallback, a loss and loops."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tests import test_keyframe_vo as base
from tests.test_loop_closer import DRIFT, RULES, SHIFTS
from tests.test_loop_opposite import rover
from tests.test_relief import CAMERA, KEYS, drive
from tests.test_stream_vo import scene
from tools.window_run import load, save
from visual_slam.keyframe_vo import KeyframeStereoVO
from visual_slam.relief import ReliefWindow, prepare

F, (CX, CY), B = CAMERA
LEFT = dict(C=np.zeros(3), A=np.array([0, 0, 1.]), H=np.array([F, 0, CX]), V=np.array([0, F, CY]))
RIGHT = dict(LEFT, C=np.array([1000*B, 0, 0]))


class ReliefVOTests(unittest.TestCase):
    setUp = base.KeyframeVOTests.setUp

    def moon(self, **kw):
        vo = KeyframeStereoVO(LEFT, RIGHT, window=5, **self.kw, **kw)
        self.addCleanup(vo.close)
        return vo

    def stored(self, state):
        with tempfile.TemporaryDirectory() as tmp:
            save(Path(tmp)/'state.npz', state)
            return load(Path(tmp)/'state.npz')

    def test_pipeline_equals_the_steps_done_one_by_one(self):
        true, photos, *_ = drive()
        vo, single = self.moon(every=1, relief=True), self.moon(every=1)
        w, last, total, state, again = ReliefWindow(single.core.camera, single.seed), None, np.eye(4), None, self.moon(every=1, relief=True)
        for k, pair in enumerate(photos):
            now, T = single._measure(k, k, *pair, single.core.extract_pair(pair)), None
            if last:
                T, *_ = single._motion(last, now, single.core.temporal(last['features'][0], now['features'][0], single.seed))
            want, last = w.add(prepare(*pair), T, single.core.used), now
            e = vo.push(k, k, *pair)
            self.assertEqual(e.state, 'TRACKING' if k else 'INITIAL')
            np.testing.assert_allclose(vo.frames[-1]['camera'], want, atol=1e-9)
            np.testing.assert_allclose([f['camera'] for f in vo.frames], w.poses[-5:], atol=1e-9)  # loops use all of them
            total = total if e.increment is None else total @ e.increment
            np.testing.assert_allclose(total, e.pose, atol=1e-12)
            if k == 8:  # late enough for keyframes that only hold far landmarks
                state = self.stored(vo.state())
                self.assertTrue(any(name.startswith('0_found_6') for name in state['relief']))
                again.restore(state, [(i, i, *photos[i]) for i in state['ids']])
            elif k > 8:
                np.testing.assert_array_equal(again.push(k, k, *pair).pose, e.pose)
        self.assertEqual([f['id'] for f in vo.frames], list(range(KEYS-5, KEYS)))
        self.assertLess(np.linalg.norm(vo.relief.poses[-1][:3, 3]-true[-1][:3, 3]), .01)

    def test_photos_between_keyframes_and_resuming(self):
        true, photos, *_ = drive()
        whole, plain = self.moon(every=2, relief=True), self.moon(every=2)
        total, want, state = np.eye(4), [], None
        for k, pair in enumerate(photos):
            e = whole.push(k, k, *pair)
            total = total if e.increment is None else total @ e.increment
            np.testing.assert_allclose(total, e.pose, atol=1e-12)
            self.assertEqual('window' in e.stages, k > 0 and k % 2 == 0)
            want.append(e.pose)
            if k < 2:
                np.testing.assert_array_equal(plain.push(k, k, *pair).pose, e.pose)
            if k == 6:
                state = whole.state()
        self.assertLess(np.linalg.norm(want[-1][:3, 3]-true[-1][:3, 3]), .02)
        state = self.stored(state)
        only = self.moon(every=1, relief=True)  # photos in between change nothing
        for k in range(0, KEYS, 2):
            np.testing.assert_array_equal(only.push(k, k, *photos[k]).pose, want[k])
        again, old = self.moon(every=2, relief=True), [(k, k, *photos[k]) for k in state['ids']]
        again.restore(state, old)
        for k in range(7, KEYS):
            np.testing.assert_array_equal(again.push(k, k, *photos[k]).pose, want[k])
        with self.assertRaises(ValueError):
            self.moon(every=2).restore(state, old)
        with self.assertRaises(ValueError):
            KeyframeStereoVO(LEFT, RIGHT, relief=True, **self.kw)  # needs the local map

    def test_a_fallback_keeps_the_chain_and_a_loss_starts_again(self):
        true, photos, *_ = drive()
        vo = self.moon(every=2, relief=True)
        motion = vo._motion
        vo._motion = lambda a, b, t: (None, None, 'made to fail') if (a['id'], b['id']) == (2, 4) else motion(a, b, t)
        for k in range(7):
            e = vo.push(k, k, *photos[k])
            self.assertEqual((e.state, e.source_id), ('TRACKING' if k else 'INITIAL', {0: None, 4: 3}.get(k, (k-1)//2*2)))
        self.assertEqual((len(vo.relief.poses), [f['id'] for f in vo.frames]), (4, [0, 2, 4, 6]))
        self.assertLess(np.linalg.norm(e.pose[:3, 3]-true[6][:3, 3]), .02)
        dark = np.zeros_like(photos[0][0])
        self.assertEqual([vo.push(k, k, dark, dark).state for k in (7, 8)], ['LOST']*2)
        self.assertEqual(vo.push(9, 9, *photos[7]).state, 'LOST')
        for k in (10, 11, 12):
            e = vo.push(k, k, *photos[k-2])
            self.assertEqual((e.state, e.segment_id), ('TRACKING', 1))
        self.assertLess(np.linalg.norm(e.pose[:3, 3]-(np.linalg.inv(true[7]) @ true[10])[:3, 3]), .02)
        self.assertEqual([f['id'] for f in vo.frames], [9, 10, 12])

    @unittest.skipUnless(importlib.util.find_spec('gtsam'), 'GTSAM is not installed')
    def test_loops_close_on_top_and_colour_photos_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            stream = lambda **kw: base.KeyframeVOTests.stream(self, every=1, window=4, relief=True, **kw)
            plain, vo = stream(), stream(loops=dict(drift=DRIFT, start=rover(0, 0, 0), folder=tmp, rules=RULES))
            for i, x in enumerate(SHIFTS[::2]):
                a, b = plain.push(i, i, *scene(x)), vo.push(i, i, *(np.repeat(p[..., None], 3, 2) for p in scene(x)))
                np.testing.assert_allclose(a.pose, b.pose, atol=1e-9)
            self.assertGreaterEqual(len(vo.loops.closed), 3)
            self.assertAlmostEqual((np.linalg.inv(rover(0, 0, 0)) @ b.corrected)[0, 3], SHIFTS[::2][-1]/60, delta=.03)


if __name__ == '__main__':
    unittest.main()
