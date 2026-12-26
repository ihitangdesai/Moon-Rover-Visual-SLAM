import unittest
from functools import lru_cache
from unittest import mock

import cv2 as cv
import numpy as np

from tests.test_relief import CAMERA, KEYS, SIZE, drive
from tools.record_drives import bending, planted
from visual_slam.drive_record import DriveRecord
from visual_slam.relief import ReliefWindow, prepare
from visual_slam import second_look
from visual_slam.second_look import Straight, again, checked, measure, targets
from visual_slam.whole_drive import Bend, Result, WholeDrive, scaled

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

    def test_a_very_wide_lens_does_not_run_away(self):
        """In its corners the error grows faster than the photo. The middle must stay right, and nothing may be endless there."""
        bent = np.zeros(56)
        bent[-2] = 5e4  # r^6 in both photos, in the corners more than the size of the photo
        straight = Straight(CAMERA, bent, SHAPE)
        self.assertGreater(np.abs(straight._shift(np.zeros((1, 2)), 0)).max(), max(SHAPE))
        for at in straight.maps:
            self.assertTrue(np.isfinite(at).all())
        middle = np.array([[220., 160, 200, 160]])
        back = straight.back(middle).astype(float)
        np.testing.assert_allclose(np.c_[straight.points(back[:, :2]), straight.points(back[:, 2:], 1)], middle, atol=.01)
        self.assertEqual((straight.inside(np.full((1, 4), 3.)).tolist(), straight.inside(middle).tolist()), ([False], [True]))

    def test_processes_share_the_work(self):
        path, _ = record()
        one = measure(Source(), path, CAMERA, STILL)
        with mock.patch('visual_slam.second_look.SHARE', 3):
            two = measure(Source(), path, CAMERA, STILL, workers=2)
        for name in one:
            np.testing.assert_array_equal(one[name], two[name])

    def test_all_photos_reach_as_far_as_the_key_photos_do(self):
        keys = [0, 4, 6, 14, 20]  # more of them where the rover turns
        self.assertEqual(targets(0, keys, (1, 2, 3)), {1: 0, 4: 1, 6: 2, 14: 3})
        self.assertEqual(targets(10, keys, (1, 2, 3)), {11: 0, 17: 1})  # half way between two of them, and so are its targets
        self.assertEqual(targets(19, keys, (1, 2)), {20: 0})  # the last one is nearer than one key photo
        for n in range(5):  # with every photo a key photo, as before
            self.assertEqual(targets(n, range(6), (1, 2, 3)), {n+gap: gap for gap in (1, 2, 3) if n+gap < 6})

    def test_every_photo_takes_part_beside_the_key_photos(self):
        """Here every second photo is a key photo."""
        path, keys = record()[0], list(range(0, KEYS, 2))
        got = measure(Source(), path, CAMERA, STILL, keys=keys)
        host = np.repeat(np.arange(KEYS-1), np.diff(got['v0']))
        self.assertTrue((np.diff(got['p0']) > 50).all())  # each photo has patches of its own
        for h in range(KEYS-1):
            found, asked = {h+g for g in got['gap'][host == h].tolist()}, targets(h, keys, second_look.REACH)
            self.assertLessEqual(found, set(asked))  # far on only far patches are left, and not every photo shows some
            self.assertLessEqual({t for t, gap in asked.items() if gap <= 2}, found)
        with mock.patch('visual_slam.second_look.SHARE', 3):
            two = measure(Source(), path, CAMERA, STILL, workers=2, keys=keys)
        for name in got:
            np.testing.assert_array_equal(got[name], two[name])
        truth = drive()[0]
        with WholeDrive(got, path, CAMERA) as whole:
            end = np.linalg.inv(truth[0]) @ truth[-1]
            self.assertLess(np.linalg.norm(whole.solve().path[-1][:3, 3]-end[:3, 3]), .02)

    def test_the_loops_correct_the_scale_of_angles_from_look_to_look(self):
        """With all photos only. Each look measures with the camera that the last one found."""
        said, seen, asked = [.004, -.001, 0.], [], []

        class Whole:
            def __init__(self, data, driven, camera, weights, *_):
                self.camera, self.noise = camera, weights.noise

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def scale(self, loops, start, bend, bent):
                asked.append(loops)
                return said.pop(0)

            def solve(self, loops, start, bend, bent):
                seen.append((self.camera[0]/CAMERA[0]-1, self.noise))
                P = start.copy()
                P[-1, 0, 3] += 1 if said else 0  # it moves until the loops are content
                return Result(P, np.zeros(0), np.zeros(0), 0., 0., 0., [], loops, [])
        far = np.repeat(np.eye(4)[None], 9, 0)
        far[:, 2, 3] = np.arange(9)*10
        with mock.patch.object(second_look, 'WholeDrive', Whole), mock.patch.object(second_look, 'measure', return_value=dict(pix=[])) as measured:
            looks = list(again(far, None, CAMERA, None, ['loop'], keys=[0, 4, 8]))
            both = 1.004*.999-1
            np.testing.assert_allclose([x.angles for x, _ in looks], [.004, both, both], atol=1e-12)
            np.testing.assert_allclose([x for x, _ in seen], [.004, both, both], atol=1e-12)
            np.testing.assert_allclose([x.args[2][0]/CAMERA[0]-1 for x in measured.call_args_list], [0, .004, both], atol=1e-12)
            self.assertEqual(([stays for _, stays in looks], seen[0][1], asked), ([False, False, True], second_look.NOISE, [['loop']]*3))
            for more in (dict(loops=['loop']), dict(keys=[0, 4, 8])):  # only key photos, or no loops: nobody is asked
                said[:], asked[:] = [.004], []
                next(again(far, None, CAMERA, None, **more))
                self.assertEqual(asked, [])
            self.assertEqual(next(again(far, None, CAMERA, None, keys=[0, 4, 8], angles=.002))[0].angles, .002)
            self.assertEqual(measured.call_args.args[2], scaled(CAMERA, .002))

    def test_with_all_photos_the_camera_gets_the_fine_shapes(self):
        """They start with what the first look has found."""
        found, asked = numbers('lens'), []

        class Whole:
            __init__, __enter__, __exit__ = lambda self, *_: None, lambda self: self, lambda self, *_: None

            def solve(self, loops, start, bend, bent):
                asked.append((bend, bent))
                return Result(start, bent, None, 0., 0., 0., [], loops, [])
        far, seen = np.repeat(np.eye(4)[None], 9, 0), np.random.default_rng(0).uniform(100, 400, (50, 4))
        far[:, 2, 3] = np.arange(9)*10
        with mock.patch.object(second_look, 'WholeDrive', Whole), mock.patch.object(second_look, 'measure', return_value=dict(pix=[])) as measured:
            for start in (found, Bend(fine=True).taken_over(found)):  # the second one: an interrupted run goes on
                list(again(far, start, CAMERA, None, keys=[0, 4, 8]))
                bend, bent = asked[-1]
                self.assertEqual((bend.size, len(bent), len(measured.call_args.args[3])), (56, 56, 56))
                np.testing.assert_allclose(bend.basis(seen, CAMERA) @ bent, Bend().basis(seen, CAMERA) @ found, atol=1e-9)
            list(again(far, found, CAMERA, None))  # only key photos
        self.assertEqual((asked[-1][0].size, asked[-1][1] is found), (34, True))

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
