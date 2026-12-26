import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tools import live_view
from tools.live_view import LiveView, Sessions, true_path


def step(x):
    T = np.eye(4)
    T[2, 3] = x
    return T


class LiveViewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def record(self, increments, broken=False):
        """Drive the recorder with a fake pipeline. An increment of None is a loss."""
        import cv2 as cv
        keys = [cv.KeyPoint(100., 50., 1.), cv.KeyPoint(60., 40., 1.)]
        now = dict(features=((keys, None), (keys, None)), points=([np.array([0., 0., 5000.])], [(0, 0)]))
        view = LiveView(SimpleNamespace(previous=None if broken else now), {}, 'Test_1', 0, len(increments),
                        (200, 100), 100., .3, root=self.root, show=False)
        images = [np.full((100, 200), 90, np.uint8)]*2
        for i, T in enumerate([np.eye(4), *increments]):
            state = 'INITIAL' if i == 0 else 'LOST' if T is None else 'TRACKING'
            view.frame(SimpleNamespace(frame_id=i, timestamp_ns=i, state=state, reason=None, method=None,
                                       increment=None if i == 0 else T, inliers=9, residual_px=.5, latency_s=.1,
                                       stages={}), images)
        view.close()
        return view

    def test_the_page_asks_for_a_time_before_it_shows_it(self):
        """A photo that is only followed has no time for ASIFT, and the page would stop there."""
        page = (Path(live_view.__file__).parents[1]/'live/live.js').read_text()
        shown = [(name, line) for line in page.splitlines() for name in re.findall(r'\bs\.(\w+)\.toFixed', line)]
        self.assertIn('features', [name for name, _ in shown])
        for name, line in shown:
            self.assertIn(f's.{name} == null ? []', line)

    def test_photos_for_the_last_look_are_whole_or_an_error(self):
        import cv2 as cv
        from tools.live_run import Files
        photo = np.random.default_rng(1).integers(0, 255, (20, 30, 3), np.uint8)
        files = [self.root/f'{side}.png' for side in ('left', 'right')]
        for f in files:
            cv.imwrite(str(f), photo)
        for x, f in zip(Files([files], 5)(5), files):
            np.testing.assert_array_equal(x, cv.imread(str(f), cv.IMREAD_GRAYSCALE))
        files[1].write_bytes(files[1].read_bytes()[:40])
        with self.assertRaises(ValueError):
            Files([files], 5)(5)

    def test_a_continued_run_starts_without_an_error(self):
        import cv2 as cv
        keys = [cv.KeyPoint(100., 50., 1.)]
        now = dict(features=((keys, None), (keys, None)), points=([np.array([0., 0., 5000.])], [(0, 0)]))
        view = LiveView(SimpleNamespace(previous=now), {}, 'Test_1', 5, 6, (200, 100), 100., .3, root=self.root, show=False)
        images, T = [np.full((100, 200), 90, np.uint8)]*2, np.eye(4)
        T[2, 3] = .23
        view.start(5, 5, images)
        view.frame(SimpleNamespace(frame_id=6, timestamp_ns=6, state='TRACKING', reason=None, method=None, increment=T, inliers=9,
                                   residual_px=.5, latency_s=.1, stages={}), images)
        view.close()
        self.assertTrue(view.ok)
        truth = np.tile(np.eye(4), (7, 1, 1))
        truth[:, 2, 3] = .23*np.arange(7)
        with mock.patch.object(live_view, 'true_path', return_value=(None, truth)):
            sessions = Sessions(self.root)
            rows = sessions.get(sessions.names()[0]).read().rows
        self.assertEqual([r['state'] for r in rows], ['INITIAL', 'TRACKING'])
        self.assertAlmostEqual(rows[1]['err'], 0, places=9)

    def read(self, truth):
        with mock.patch.object(live_view, 'true_path', return_value=truth):
            sessions = Sessions(self.root)
            name = sessions.names()[0]
            return sessions, name, sessions.status(name, 0)

    def test_error_against_truth_and_growth(self):
        self.record([step(1), step(1)])
        sessions, name, all_rows = self.read((None, np.array([step(5), step(6.1), step(7.2)])))
        np.testing.assert_allclose([r['err'] for r in all_rows['rows']], [0, .1, .2], atol=1e-9)
        np.testing.assert_allclose([r['moveErr'] for r in all_rows['rows'][1:]], .1, atol=1e-9)
        self.assertEqual(all_rows['state'], 'finished')
        self.assertEqual(len(sessions.status(name, 2)['rows']), 1)
        self.assertIsNone(sessions.status('../secret', 0))
        cloud = (self.root/name/'map/0000.bin').read_bytes()
        self.assertEqual(len(cloud), 13)
        np.testing.assert_allclose(np.frombuffer(cloud[:12], '<f4'), [0, 0, 5])

    def test_a_closed_loop_moves_the_whole_path(self):
        import cv2 as cv
        keys = [cv.KeyPoint(100., 50., 1.)]
        now = dict(features=((keys, None), (keys, None)), points=([np.array([0., 0., 5000.])], [(0, 0)]))
        at = lambda z: np.block([[np.eye(3), np.array([[0], [0], [z]])], [np.zeros((1, 3)), 1]])
        start = np.array([[0, 0, 1., 3], [1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 0, 1]])
        loops = SimpleNamespace(closed=[], ids=[], path=np.zeros((0, 4, 4)))
        view = LiveView(SimpleNamespace(previous=now, loops=loops), {}, 'Test_1', 0, 4, (200, 100), 100., .3, root=self.root, show=False)
        images = [np.full((100, 200), 90, np.uint8)]*2
        for i in range(5):  # keyframes 0, 2 and 4, and 1.1 m estimated where 1 m was driven
            if i == 4:
                loops.ids, loops.path, loops.closed = [0, 2, 4], np.array([start @ at(z) for z in (0, 2, 4)]), [(4, 0)]
            view.frame(SimpleNamespace(frame_id=i, timestamp_ns=i, state='TRACKING' if i else 'INITIAL', reason=None, method=None,
                                       increment=at(1.1) if i else None, inliers=9, residual_px=.5, latency_s=.1, stages={}), images)
        view.close()
        self.assertTrue(view.ok)
        _, _, status = self.read((None, np.array([at(z) for z in range(5)])))
        self.assertEqual((status['fixes'], status['loops']), (1, [(4, 0)]))
        np.testing.assert_allclose([r['err'] for r in status['rows']], [0, .1, 0, .1, 0], atol=1e-9)

    def test_the_best_path_replaces_the_driven_one_at_the_end(self):
        """The photos between keyframes were only followed, so there is nothing of ASIFT to show."""
        at = lambda z: np.block([[np.eye(3), np.array([[0], [0], [z]])], [np.zeros((1, 3)), 1]])
        start = np.array([[0, 0, 1., 3], [1, 0, 0, 1], [0, 1, 0, 2], [0, 0, 0, 1]])
        whole = SimpleNamespace(closed=[], ids=[], path=[])
        view = LiveView(SimpleNamespace(previous=dict(features=None), loops=None, whole=whole), {}, 'Test_1', 0, 4, (200, 100), 100., .3, root=self.root, show=False)
        images = [np.full((100, 200), 90, np.uint8)]*2
        for i in range(5):
            view.frame(SimpleNamespace(frame_id=i, timestamp_ns=i, state='TRACKING' if i else 'INITIAL', reason=None, method='Ground patches',
                                       increment=at(1.1) if i else None, inliers=9, residual_px=None, latency_s=.1, stages={}), images)
        whole.closed = [(4, 0)]
        view.finish({i: start @ at(i) for i in range(5)})
        view.close()
        self.assertTrue(view.ok)
        _, _, status = self.read((None, np.array([at(z) for z in range(5)])))
        self.assertEqual((status['fixes'], status['loops'], status['state']), (1, [(4, 0)], 'finished'))
        np.testing.assert_allclose([r['err'] for r in status['rows']], 0, atol=1e-9)

    def test_no_error_is_claimed_after_a_loss(self):
        self.record([step(1), None, step(1)])
        _, _, s = self.read((None, np.array([step(0), step(1), step(2), step(3)])))
        self.assertEqual(s['lost'], 2)
        self.assertEqual([r['err'] is None for r in s['rows']], [False, False, True, True])
        self.assertAlmostEqual(s['rows'][3]['moveErr'], 0)

    def test_without_truth(self):
        self.record([step(1)])
        s = self.read(None)[2]
        self.assertIsNone(s['rows'][1]['err'])
        self.assertAlmostEqual(s['rows'][1]['d'], 1)

    def test_display_fault_never_reaches_the_pipeline(self):
        with mock.patch('sys.stderr'):
            self.assertFalse(self.record([step(1)], broken=True).ok)

    def test_half_written_line_waits(self):
        view = self.record([step(1)])
        log = view.folder/'log.jsonl'
        data = log.read_bytes()
        log.write_bytes(data[:-40])
        sessions, name, s = self.read(None)
        before = len(s['rows'])
        log.write_bytes(data)
        s = sessions.status(name, 0)
        self.assertEqual((before, len(s["rows"]), s["state"]), (1, 2, 'finished'))

    def test_held_out_sequence_is_refused(self):
        with self.assertRaises(ValueError):
            true_path('KITTI_10')


if __name__ == '__main__':
    unittest.main()
