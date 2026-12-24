import unittest
from functools import lru_cache
from unittest import mock

import cv2 as cv
import numpy as np

from tests.test_relief import CAMERA, KEYS, SIZE, drive
from tools.record_drives import bending, planted
from visual_slam.drive_record import DriveRecord
from visual_slam.relief import ReliefWindow, prepare
from visual_slam.second_look import Straight, checked, measure
from visual_slam.whole_drive import Bend, WholeDrive

SHAPE = SIZE[::-1]
STILL = np.zeros(34)


def numbers(kind):
    """The planted error in the numbers of the camera check."""
    u, v = np.meshgrid(np.linspace(20, SHAPE[0]-20, 15), np.linspace(20, SHAPE[1]-20, 15))
    good = np.c_[u.ravel(), v.ravel()]
    seen = np.c_[planted(kind, False, good, CAMERA), planted(kind, True, good, CAMERA)]
    return np.linalg.lstsq(Bend().basis(seen, CAMERA).reshape(-1, 34), (seen-np.c_[good, good]).ravel(), rcond=None)[0]


class Source:
    """The small drive of test_relief.py, through a camera with a planted error if kind is given."""

    def __init__(self, kind=None):
        self.kind = kind

    def photo(self, k):
        pair = drive()[1][k]
        if self.kind:
            pair = [cv.remap(x, bending(self.kind, right, SHAPE, CAMERA), None, cv.INTER_LANCZOS4) for right, x in zip((False, True), pair)]
        return pair

    def points(self, k):
        used = drive()[3]
        return np.concatenate([used[n][:, columns] for n, columns in ((k, slice(4, 6)), (k+1, slice(2))) if 0 < n < KEYS])


@lru_cache(4)
def record(kind=None):
    source, window = Source(kind), ReliefWindow(CAMERA)
    kept = DriveRecord(CAMERA)
    for k in range(KEYS):
        pair = source.photo(k)
        window.add(prepare(*pair), drive()[2][k], drive()[3][k])
        kept.add(window, pair)
    kept.finish(window)
    return np.array(kept.path), kept.arrays()


class SecondLookTests(unittest.TestCase):
    def test_straight_photos_are_those_of_a_right_camera(self):
        rng = np.random.default_rng(0)
        for kind in ('turned', 'lens'):
            straight = Straight(CAMERA, numbers(kind), SHAPE)
            for good, bent, side in zip(drive()[1][0], Source(kind).photo(0), (0, 1)):
                off = lambda x: np.abs(x.astype(float)-good)[15:-15, 15:-15].mean()
                again = straight.photos([bent, bent])[side]
                self.assertLess(off(again), .5*off(bent) if off(bent) > 1 else 1.)
            at = np.c_[rng.uniform(20, SHAPE[0]-20, 500), rng.uniform(20, SHAPE[1]-20, 500)]
            for side, right in enumerate((False, True)):
                np.testing.assert_allclose(straight.points(planted(kind, right, at, CAMERA), side), at, atol=.02)
            both = np.c_[at, at]
            back = straight.back(both)
            np.testing.assert_allclose(np.c_[straight.points(back[:, :2].astype(float)), straight.points(back[:, 2:].astype(float), 1)], both, atol=.01)

    def test_a_right_camera_changes_nothing(self):
        straight, pair = Straight(CAMERA, STILL, SHAPE), drive()[1][0]
        for a, b in zip(straight.photos(pair), pair):
            np.testing.assert_array_equal(a, b)
        path, data = record()
        again = measure(Source(), path, CAMERA, STILL)
        self.assertEqual(sorted(again), sorted(data))
        self.assertLess(abs(len(again['pix'])/len(data['pix'])-1), .02)
        a, b = ({tuple(x) for x in d['own'][:d['p0'][1], :2].astype(int).tolist()} for d in (data, again))
        self.assertGreater(len(a & b), .9*len(a))
        paths = [WholeDrive(d, path, CAMERA).solve().path for d in (data, again)]
        self.assertLess(np.abs(paths[0]-paths[1]).max(), .003)

    def test_places_in_the_strips_without_a_picture_are_refused(self):
        straight = Straight(CAMERA, 3*numbers('lens'), SHAPE)
        corner, middle = np.full((1, 4), 3.), np.array([[200., 150, 190, 150]])
        self.assertEqual((straight.inside(corner).tolist(), straight.inside(middle).tolist()), ([False], [True]))
        self.assertFalse(straight.inside(np.full((1, 4), np.nan))[0])

    def test_processes_share_the_work(self):
        path, _ = record()
        one = measure(Source(), path, CAMERA, STILL)
        with mock.patch('visual_slam.second_look.SHARE', 3):
            two = measure(Source(), path, CAMERA, STILL, workers=2)
        for name in one:
            np.testing.assert_array_equal(one[name], two[name])

    def test_a_drive_with_a_right_camera_is_not_looked_at_again(self):
        path, data = record()
        with mock.patch('visual_slam.second_look.measure', side_effect=AssertionError('looked again')):
            best, plain, looks = checked(data, path, CAMERA, Source())
        self.assertIs(best, plain)
        self.assertEqual(len(looks), 1)

    def test_a_second_look_repairs_what_a_wrong_camera_spoiled(self):
        truth = drive()[0]
        for kind in ('turned', 'lens'):
            path, data = record(kind)
            with mock.patch('visual_slam.second_look.LOOKS', 2):
                best, plain, looks = checked(data, path, CAMERA, Source(kind))
            self.assertIs(best, looks[-1])
            self.assertEqual(len(looks), 2)
            field, end = Bend().basis(data['own'].astype(float), CAMERA), (np.linalg.inv(truth[0]) @ truth[-1])[:3, 3]
            wrong = [field @ (x.bent-numbers(kind)) for x in looks]  # px, left and right
            wrong = [np.sqrt(((x[:, 0]-x[:, 2])**2).mean()) for x in wrong]
            off = [np.linalg.norm(x.path[-1][:3, 3]-end) for x in (plain, *looks)]
            self.assertLess(wrong[-1], .5*wrong[0])
            self.assertLess(off[-1], .6*off[1])
            self.assertLess(off[1], off[0])


if __name__ == '__main__':
    unittest.main()
