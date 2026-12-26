import tempfile
import unittest
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests.test_relief import CAMERA, KEYS, SIZE, drive, whole
from tools import record_drives
from visual_slam import drive_record
from visual_slam.drive_record import DriveRecord, apart
from visual_slam.relief import LATER, NEXT, ReliefWindow, prepare

WRONG = 6  # keyframe that ASIFT places wrongly in the false drive


def false_motions():
    """The step to keyframe WRONG far too long and turned, as if ASIFT had followed something that moves."""
    motions = list(drive()[2])
    motions[WRONG] = motions[WRONG].copy()
    motions[WRONG][:3, 3] *= 1.8
    motions[WRONG][:3, :3] = motions[WRONG][:3, :3] @ [[np.cos(.03), 0, np.sin(.03)], [0, 1, 0], [-np.sin(.03), 0, np.cos(.03)]]
    return motions


@lru_cache(4)
def follow(false=False, count=KEYS):
    _, photos, motions, used = drive()
    motions = false_motions() if false else motions
    w, d = ReliefWindow(CAMERA), DriveRecord(CAMERA)
    for k in range(count):
        w.add(prepare(*photos[k]), motions[k], used[k])
        d.add(w, photos[k])
    d.finish(w)
    return w, d


def steps(P):
    P = np.array(P)
    return np.linalg.inv(P[:-1]) @ P[1:]


class DriveRecordTests(unittest.TestCase):
    def test_the_window_and_its_path_stay_as_they_are(self):
        w, d = follow()
        np.testing.assert_array_equal(np.array(w.poses), np.array(whole()[0].poses))
        np.testing.assert_allclose(np.array(d.path), np.array(w.poses), atol=1e-12)
        self.assertEqual((d.mended, len(d.own), len(d.shares)), ({}, KEYS-1, KEYS-1))

    def test_it_keeps_what_the_window_found(self):
        w, d = follow()
        compared = 0
        for h, k in w.keyframes.items():
            if k.near is None:
                continue  # the window has forgotten the near ones
            used = k.near | k.far
            np.testing.assert_array_equal(d.own[h], k.seen[0][0][used].astype(np.float32))
            for gap in NEXT:
                if gap in k.seen:
                    (pixels, found), (numbers, kept) = k.seen[gap], d.views[h, gap]
                    np.testing.assert_array_equal(numbers, np.flatnonzero(found[used]))
                    np.testing.assert_array_equal(kept, pixels[used][found[used]].astype(np.float32))
                    compared += len(kept)
        for gap in LATER:
            for h in range(KEYS-gap):
                k = w.keyframes[h]
                numbers, kept = d.views[h, gap]
                np.testing.assert_array_equal(kept, k.seen[gap][0][k.seen[gap][1]].astype(np.float32))
                np.testing.assert_array_equal(d.own[h][numbers], k.seen[0][0][k.seen[gap][1]].astype(np.float32))
                compared += len(kept)
        self.assertGreater(compared, 1000)

    def test_a_false_step_is_mended(self):
        true, (w, d) = steps(drive()[0]), follow(True)
        self.assertGreater(apart(steps(w.poses)[WRONG-1], true[WRONG-1])[0], .3)  # the window alone cannot repair it
        self.assertEqual(list(d.mended), [WRONG-1])
        for a, step in enumerate(steps(d.path)):
            off, turn = apart(step, true[a])
            self.assertLess(off, .01, a)
            self.assertLess(turn, .1, a)

    def test_patches_seen_across_a_mended_step_are_as_in_a_right_drive(self):
        """As many, and at the same pixels, although the window looked for them in the wrong places."""
        right, false = follow()[1], follow(True)[1]
        across, apart_px = [(h, g) for h, g in right.views if h < WRONG <= h+g], []
        self.assertGreater(len(across), 8)
        for h, g in across:
            a, b = ({tuple(d.own[h][n][:2]): p for n, p in zip(*d.views[h, g])} for d in (right, false))
            self.assertGreaterEqual(len(b), .8*len(a), (h, g))
            apart_px += [np.abs(a[at]-b[at]).max() for at in a.keys() & b.keys()]
        self.assertGreater(len(apart_px), 500)
        self.assertLess(np.median(apart_px), .005)
        self.assertLess(np.percentile(apart_px, 95), .02)

    def test_far_patches_are_looked_for_at_more_distances(self):
        with mock.patch.object(drive_record, 'FARTHER', (5,)):
            d = follow.__wrapped__(count=8)[1]
        self.assertEqual([h for h, g in d.views if g == 5], [0, 1, 2])
        self.assertGreater(sum(len(d.views[h, 5][0]) for h in range(3)), 20)
        self.assertNotIn((0, 5), follow()[1].views)

    def test_arrays_hold_every_view(self):
        d = follow()[1]
        z = d.arrays()
        self.assertEqual((z['p0'][-1], z['v0'][-1]), (len(z['own']), len(z['gap'])))
        for h, g in ((0, 1), (3, 2), (KEYS-2, 1)):
            part = slice(z['v0'][h], z['v0'][h+1])
            rows = z['gap'][part] == g
            np.testing.assert_array_equal(z['idx'][part][rows], d.views[h, g][0])
            np.testing.assert_array_equal(z['pix'][part][rows], d.views[h, g][1])
        self.assertEqual(sum(len(x[0]) for x in d.views.values()), len(z['gap']))

    def test_short_drives_and_black_photos(self):
        for count in (2, 4):
            w, d = follow(count=count)
            self.assertEqual((len(d.path), len(d.own)), (count, count-1))
        with self.assertRaises(ValueError):
            follow(count=1)[1].arrays()
        black, T = np.zeros(SIZE, np.uint8), np.eye(4)
        T[2, 3] = 1
        w, d = ReliefWindow(CAMERA), DriveRecord(CAMERA)
        for _ in range(8):
            w.add(prepare(black, black), T, np.zeros((0, 8)))
            d.add(w, (black, black))
        d.finish(w)
        self.assertEqual((d.path[-1][2, 3], len(d.arrays()['gap']), d.mended), (7, 0, {}))


class RecordDrivesTests(unittest.TestCase):
    def test_closed_routes_are_refused(self):
        for name in ('KITTI_07', 'KITTI_10', 'Moon_6', 'Moon_7', 'Moon_8', 'Moon_9'):
            with self.assertRaises(SystemExit):
                record_drives.Route(name)

    def test_an_interrupted_drive_goes_on_to_the_same_result(self):
        _, photos, motions, used = drive()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for k in range(1, 8):
                np.savez(folder/f'{k}.npz', T42=motions[k], used42=used[k])
            r = SimpleNamespace(count=8, camera=CAMERA, photo=lambda k: photos[k], motion=lambda k: folder/f'{k}.npz')

            def broken(k):
                if k == 6:
                    raise KeyboardInterrupt
                return photos[k]
            with mock.patch.object(record_drives, 'KEEP', 3):
                record_drives.drive(r, folder/'a/whole.npz', 42)
                r.photo = broken
                with self.assertRaises(KeyboardInterrupt):
                    record_drives.drive(r, folder/'a/parts.npz', 42)
                self.assertTrue((folder/'a/parts.pkl').exists())
                r.photo = lambda k: photos[k]
                record_drives.drive(r, folder/'a/parts.npz', 42)
            with np.load(folder/'a/whole.npz') as a, np.load(folder/'a/parts.npz') as b:
                self.assertEqual(sorted(a.files), sorted(b.files))
                for n in a.files:
                    if n != 'seconds':
                        np.testing.assert_array_equal(a[n], b[n], n)
                np.testing.assert_allclose(a['final'], np.array(follow(count=8)[0].poses), atol=0)
            self.assertFalse((folder/'a/parts.pkl').exists())


if __name__ == '__main__':
    unittest.main()
