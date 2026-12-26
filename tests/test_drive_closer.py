"""The whole drive inside the pipeline: the same result as step by step, photos between keyframes, resuming, a loss, and loops."""
import importlib.util
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from tests import test_keyframe_vo as base
from tests.test_loop_closer import DRIFT, SHIFTS
from tests.test_loop_opposite import rover
from tests.test_relief import KEYS, drive
from tests import test_relief_vo
from tests.test_stream_vo import scene
from tools.find_returns import ground
from visual_slam.drive_record import DriveRecord
from visual_slam.loop_rule import OneRule
from visual_slam.relief import ReliefWindow, prepare
from visual_slam.whole_drive import WholeDrive

START = rover(0, 0, 0)


@unittest.skipUnless(importlib.util.find_spec('gtsam'), 'GTSAM is not installed')
class DriveCloserTests(unittest.TestCase):
    setUp, moon, stored = base.KeyframeVOTests.setUp, test_relief_vo.ReliefVOTests.moon, test_relief_vo.ReliefVOTests.stored

    def folder(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def whole(self, folder=None, **kw):
        return self.moon(relief=True, whole=dict(start=START, folder=folder or self.folder()), **kw)

    def test_the_same_as_step_by_step(self):
        """And what push gives out stays exactly as without."""
        _, photos, *_ = drive()
        vo, plain = self.whole(every=1), self.moon(every=1, relief=True)
        window, record = ReliefWindow(plain.core.camera, plain.seed), DriveRecord(plain.core.camera)
        for k, pair in enumerate(photos):
            a, b = vo.push(k, k, *pair), plain.push(k, k, *pair)
            np.testing.assert_array_equal(a.pose, b.pose)
            T = np.linalg.inv(plain.frames[-2]['camera']) @ plain.frames[-1]['camera'] if k else None
            if k:  # ASIFT's own motion, before the window refined it
                T, *_ = plain._motion(last, plain.frames[-1], plain.core.temporal(last['features'][0], plain.frames[-1]['features'][0], plain.seed))
            window.add(prepare(*pair), T, plain.core.used if k else None)
            record.add(window, pair)
            last = plain.frames[-1]
        record.finish(window)
        with WholeDrive(record.arrays(), record.path, plain.core.camera) as single:
            want, *_ = single.checked()
        got = vo.finish()
        self.assertEqual(list(got), list(range(KEYS)))
        np.testing.assert_allclose(np.array(list(got.values())), START @ want.path, atol=1e-9)
        self.assertGreater(np.abs(want.path-record.path).max(), 1e-6)  # it did move

    def test_the_loops_get_the_same_points_as_in_the_tools(self):
        """To the last bit, also after a break. Rounded in another order they changed every loop's weight in the 8th digit, and the path with it."""
        _, photos, *_ = drive()
        folder = self.folder()
        vo, again = self.whole(folder, every=1), self.whole(folder, every=1)
        for k, pair in enumerate(photos):
            vo.push(k, k, *pair)
        state = self.stored(vo.state())
        again.restore(state, [(k, k, *photos[k]) for k in state['ids']])
        want = ground(self.folder(), SimpleNamespace(name='made up', count=KEYS, features=vo.whole.loops.file), vo.seed)
        for name, x in (('driven', vo), ('continued', again)):
            x.whole.close()
            got = x.whole.loops.layer.points
            self.assertEqual((len(got), len(want)), (KEYS, KEYS))
            for a, b in zip(got, want):
                self.assertGreater(len(b), 20)
                np.testing.assert_array_equal(a, b, name)

    def test_photos_between_keyframes_and_resuming(self):
        true, photos, *_ = drive()
        folder = self.folder()
        whole, state = self.whole(folder, every=2), None
        for k, pair in enumerate(photos):
            whole.push(k, k, *pair)
            if k == 8:
                state, copy = self.stored(whole.state()), Path(self.folder())/'copy'
                shutil.copytree(folder, copy)
        want = whole.finish()
        self.assertEqual(list(want), list(range(KEYS)))
        flat = np.linalg.inv(START) @ np.array(list(want.values()))
        self.assertLess(np.linalg.norm(flat[:, :3, 3]-np.array(true)[:, :3, 3], axis=1).max(), .02)
        again, old = self.whole(copy, every=2), [(k, k, *photos[k]) for k in state['ids']]
        again.restore(state, old)
        for k in range(9, KEYS):
            again.push(k, k, *photos[k])
        got = again.finish()
        self.assertEqual(list(got), list(want))
        np.testing.assert_allclose(np.array(list(got.values())), np.array(list(want.values())), atol=1e-9)
        with self.assertRaises(ValueError):
            self.moon(every=2, relief=True).restore(state, old)
        with self.assertRaises(ValueError):
            self.moon(every=2, whole=dict(start=START, folder=folder))  # needs relief patches
        with self.assertRaises(ValueError):
            self.whole(every=2, loops=dict(drift=DRIFT, start=START, folder=folder))

    def test_a_loss_ends_the_drive(self):
        true, photos, *_ = drive()
        vo = self.whole(every=1)
        for k in range(9):
            vo.push(k, k, *photos[k])
        dark = np.zeros_like(photos[0][0])
        self.assertEqual(vo.push(9, 9, dark, dark).state, 'LOST')
        for k in range(10, KEYS):
            vo.push(k, k, *photos[k])
        got = vo.finish()
        self.assertEqual(list(got), list(range(9)))
        flat = np.linalg.inv(START) @ np.array(list(got.values()))
        self.assertLess(np.linalg.norm(flat[:, :3, 3]-np.array(true)[:9, :3, 3], axis=1).max(), .02)

    def test_loops_are_found_late_and_pull_the_path_together(self):
        rules = OneRule(later=3, points=20, way=.5, test=(.1, .2))
        vo = base.KeyframeVOTests.stream(self, every=1, window=4, relief=True, whole=dict(start=START, folder=self.folder(), drift=DRIFT, rules=rules))
        shifts = SHIFTS[::2]
        for i, x in enumerate(shifts):
            e = vo.push(i, i, *scene(x))
        self.assertIsNotNone(e.corrected)
        got = vo.finish()
        self.assertGreaterEqual(len(vo.whole.closed), 3)
        flat = np.linalg.inv(START) @ np.array(list(got.values()))
        np.testing.assert_allclose(flat[:, 0, 3], np.array(shifts)/60-shifts[0]/60, atol=.03)


if __name__ == '__main__':
    unittest.main()
