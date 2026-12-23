"""Loop closure inside the pipeline: out and back over a textured plane."""
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from tests import test_keyframe_vo as base
from tests.test_loop_opposite import rover
from tests.test_stream_vo import scene
from tools.window_run import complete
from visual_slam.drift import DriftModel
from visual_slam.loop_layer import Rules

DRIFT = DriftModel(steady=(1e-3,)*3, walk=(1e-5,)*3, length=.02, position=1e-2)
RULES = Rules(driven=.3, points=20)
SHIFTS = [6*i for i in (0, 1, 2, 3, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5)]  # px, .1 m per photo


@unittest.skipUnless(importlib.util.find_spec('gtsam'), 'GTSAM is not installed')
class LoopCloserTests(unittest.TestCase):
    setUp, stream = base.KeyframeVOTests.setUp, base.KeyframeVOTests.stream

    def looped(self, folder=None):
        if folder is None:
            tmp = tempfile.TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            folder = tmp.name
        return self.stream(every=2, window=3, reach=2, loops=dict(drift=DRIFT, start=rover(0, 0, 0), folder=folder, rules=RULES))

    def test_the_plain_path_stays_and_the_corrected_one_closes(self):
        plain, vo = self.stream(every=2, window=3, reach=2), self.looped()
        for i, x in enumerate(SHIFTS):
            a, b = (v.push(i, i, *scene(x)) for v in (plain, vo))
            self.assertIsNone(a.corrected)
            self.assertEqual(a.state, b.state)
            np.testing.assert_array_equal(a.pose, b.pose)
        self.assertGreaterEqual(len(vo.loops.closed), 3)
        self.assertEqual(vo.loops.ids, list(range(0, len(SHIFTS), 2)))
        self.assertEqual(vo.core.adaptive_params.params, plain.core.adaptive_params.params)
        self.assertFalse(vo.core.side_match)
        off = np.linalg.inv(rover(0, 0, 0)) @ b.corrected
        self.assertAlmostEqual(off[0, 3], SHIFTS[-1]/60, delta=.03)
        for new, old in vo.loops.closed:
            self.assertGreaterEqual(new-old, 4)  # .3 m driven, at .1 m per photo and every second one kept
        with self.assertRaises(ValueError):
            self.stream(loops=dict(drift=DRIFT, start=np.eye(4), folder='/nowhere'))  # needs the local map

    def test_resuming_behind_a_loop_gives_the_same_path(self):
        whole, state = self.looped(), None
        for i, x in enumerate(SHIFTS):
            whole.push(i, i, *scene(x))
            if state is None and i % 2 == 0 and whole.loops.closed:
                state, cut, folder = whole.state(), i+1, Path(whole.loops.folder)/'copy'
                folder.mkdir()
                for file in Path(whole.loops.folder).glob('*.npz'):
                    shutil.copy(file, folder)
        self.assertLess(cut, len(SHIFTS)-1)
        second = self.looped(folder)
        second.restore(state, [(i, i, *scene(SHIFTS[i])) for i in state['ids']])
        for i in range(cut, len(SHIFTS)):
            e = second.push(i, i, *scene(SHIFTS[i]))
        self.assertGreater(len(whole.loops.closed), len(state['loops']['pairs'])-1)
        self.assertEqual(second.loops.closed, whole.loops.closed)
        np.testing.assert_allclose(second.loops.path, whole.loops.path, atol=1e-9)
        self.assertIsNotNone(e.corrected)
        with self.assertRaises(ValueError):
            self.stream(every=2, window=3, reach=2).restore(state, [(i, i, *scene(SHIFTS[i])) for i in state['ids']])

    def test_colour_photos_close_the_same_loops(self):
        grey, colour = self.looped(), self.looped()
        for i, x in enumerate(SHIFTS):
            pair = scene(x)
            grey.push(i, i, *pair)
            colour.push(i, i, *(np.repeat(p[..., None], 3, 2) for p in pair))
        self.assertEqual(colour.loops.layer.size, grey.loops.layer.size)
        self.assertTrue(grey.loops.closed)
        self.assertEqual(colour.loops.closed, grey.loops.closed)

    def test_missing_gtsam_is_reported_at_the_start(self):
        with mock.patch('visual_slam.loop_closer.importlib.util.find_spec', return_value=None), self.assertRaises(ImportError):
            self.looped()

    def test_a_run_without_its_loop_file_is_not_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertFalse(complete(out, [b'']*10, 10, True))
            self.assertTrue(complete(out, [b'']*10, 10, False))
            (out/'loops.npz').touch()
            self.assertTrue(complete(out, [b'']*10, 10, True))
            self.assertFalse(complete(out, [b'']*9, 10, True))

    def test_after_a_fallback_the_corrected_path_takes_every_refinement(self):
        vo = self.looped()
        motion, gone = vo._motion, []

        def fails_once(source, now, temporal):
            if gone and (source['id'], now['id']) == gone[0]:
                return None, None, 'made to fail'
            return motion(source, now, temporal)
        vo._motion = fails_once
        i = 0
        while not vo.loops.closed:
            vo.push(i, i, *scene(SHIFTS[i]))
            i += 1
        layer, x = vo.loops.layer, SHIFTS[i-1]
        layer._search = lambda: None  # no new loop may hide the difference
        self.assertEqual((i-1) % 2, 0)
        gone.append((i-1, i+1))
        vo.push(i, i, *scene(x-5))
        self.assertEqual(vo.push(i+1, i+1, *scene(x-10)).source_id, i)
        k, given, fixed = len(layer.path)-1, layer.input[-1].copy(), layer.path[-1].copy()
        for j in (2, 3):
            vo.push(i+j, i+j, *scene(x-5*j-5))
        self.assertGreater(np.abs(layer.input[k]-given).max(), 1e-6)  # refined afterwards
        np.testing.assert_allclose(np.linalg.inv(fixed) @ layer.path[k], np.linalg.inv(given) @ layer.input[k], atol=1e-9)

    def test_a_loss_stops_loops_and_keeps_the_path(self):
        vo = self.looped()
        for i in range(4):
            vo.push(i, i, *scene(3*i))
        kept = vo.loops.path
        self.assertEqual(vo.push(4, 4, base.BLANK, base.BLANK).state, 'LOST')
        for i in range(5, 10):
            e = vo.push(i, i, *scene(3*i))
        self.assertEqual((e.state, e.corrected), ('TRACKING', None))
        np.testing.assert_array_equal(vo.loops.path, kept)
        self.assertEqual(len(list(Path(vo.loops.folder).glob('*.npz'))), len(vo.loops.ids))


if __name__ == '__main__':
    unittest.main()
