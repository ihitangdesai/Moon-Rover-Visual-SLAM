from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2 as cv
import numpy as np

from tests import test_keyframe_vo as base, test_relief_vo
from tests.test_loop_opposite import rover
from tests.test_relief import CAMERA, DOWN, drive, photograph
from tools.record_drives import bending
from visual_slam.drive_record import apart, unit
from visual_slam.key_photos import ENOUGH, Follower, at_photos, from_last, taking_part
from visual_slam.keyframe_vo import LIMIT
from visual_slam.loop_rule import OneRule
from visual_slam.relief import ALIKE, likeness, prepare
from visual_slam.second_look import again
from visual_slam.whole_drive import Weights


def ahead(metres, turn=0.):
    """Pose after driving so far, and turning by so many degrees."""
    P, a = np.eye(4), np.radians(turn)
    P[:3, :3] = DOWN.T @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ DOWN
    P[:3, 3] = DOWN.T @ [0, 0, metres]
    return P


class TakingPartTests(unittest.TestCase):
    def test_all_photos_take_part_or_so_many_per_key_photo(self):
        np.testing.assert_array_equal(taking_part([0, 3, 11, 12], 15), np.arange(15))
        self.assertEqual(taking_part([0, 3, 43, 44], 100).tolist(), [0, 1, 2, *range(3, 43, 5), 43, *range(44, 100, 7)])

    def test_the_others_keep_their_motion(self):
        keys, motions = np.array([0, 3, 43, 44]), np.stack([ahead(.1*k, k) for k in range(100)])
        motions = np.linalg.inv(motions[keys[np.searchsorted(keys, np.arange(100), 'right')-1]]) @ motions
        whole, some = at_photos(np.stack([ahead(2*k, 5*k) for k in range(4)]), keys, motions), taking_part(keys, 100)
        since = from_last(motions, some)
        np.testing.assert_allclose(at_photos(whole[some], some, since), whole, atol=1e-12)
        np.testing.assert_array_equal(at_photos(whole[some], some, since)[some], whole[some])


class FollowerTests(unittest.TestCase):
    def test_it_follows_the_ground_and_finds_less_and_less_of_it(self):
        pair = [photograph(np.eye(4), right) for right in (False, True)]
        follower, shares = Follower(CAMERA, prepare(*pair), pair[0]), []
        motion, share = follower.look(*pair)
        self.assertGreater(share, .95)  # standing still, no new key photo is ever needed
        self.assertLess(max(apart(np.eye(4), motion)), 1e-3)
        for metres, turn in ((.2, 1), (.4, 3), (.7, 5), (1.1, 6)):
            true = ahead(metres, turn)
            motion, share = follower.look(*(photograph(true, right) for right in (False, True)))
            off = apart(true, motion)
            self.assertLess(off[0], .006)
            self.assertLess(off[1], .06)
            shares.append(share)
        self.assertEqual(shares, sorted(shares, reverse=True))
        self.assertGreater(shares[0], .6)
        self.assertLess(shares[-1], .5)

    def test_a_sharp_turn_with_a_bent_lens_does_not_lose_the_ground(self):
        """Real lenses differ from their calibration file. On KITTI 06 the refinement then stopped too early in every sharp turn, and the ground seemed lost."""
        size = photograph(np.eye(4), False).shape[::-1]
        bent = [bending('lens', right, size, CAMERA) for right in (False, True)]  # 2 px at the edge
        seen = lambda P: [cv.remap(photograph(P, right), bent[right], None, cv.INTER_LANCZOS4, borderMode=cv.BORDER_REPLICATE) for right in (False, True)]
        pair = seen(np.eye(4))
        follower = Follower(CAMERA, prepare(*pair), pair[0])
        for k in (1, 2):
            true = ahead(.3*k, 10*k)
            motion, share = follower.look(*seen(true))
            off = apart(true, motion)
            self.assertGreater(share, .5)  # .12 at the second photo with 20 steps
            self.assertLess(off[0], .02)
            self.assertLess(off[1], .15)

    def test_without_light_every_photo_is_left_to_asift(self):
        pair = drive()[1][0]
        dark = np.zeros_like(pair[0])
        self.assertEqual(Follower(CAMERA, prepare(dark, dark), dark).look(*pair)[1], 0)
        follower = Follower(CAMERA, prepare(*pair), pair[0])
        self.assertLess(follower.look(dark, dark)[1], .05)


@lru_cache(1)
def slow_drive(count=17):
    """True poses and photo pairs, .3 m apart, with a stop in the middle."""
    way = np.r_[np.arange(8), 7, 7, np.arange(8, count-2)]*.3
    poses = [ahead(s, 6*np.sin(s)) for s in way]
    with ThreadPoolExecutor(4) as pool:
        photos = list(pool.map(lambda job: photograph(*job), [(P, right) for P in poses for right in (False, True)]))
    return poses, list(zip(photos[::2], photos[1::2]))


class PipelineTests(unittest.TestCase):
    setUp, moon, stored = base.KeyframeVOTests.setUp, test_relief_vo.ReliefVOTests.moon, test_relief_vo.ReliefVOTests.stored

    def test_the_rule_picks_keyframes_and_the_photos_between_are_followed(self):
        true, photos = slow_drive()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        make = lambda **kw: self.moon(every=1, relief=True, choose=True, whole=dict(start=rover(0, 0, 0), folder=folder.name), **kw)
        vo, total, given, state, look, followed = make(), np.eye(4), [], None, Follower.look, []
        for k, pair in enumerate(photos):
            with mock.patch.object(Follower, 'look', lambda *a: followed.append(look(*a)) or followed[-1]):
                e = vo.push(k, k, *pair)
            total = total if e.increment is None else total @ e.increment
            np.testing.assert_allclose(total, e.pose, atol=1e-12)
            given.append(e)
            if state is None and k > 8 and vo.frames[-1] is vo.previous:
                state, at = self.stored(vo.state()), k
        keys = [e.frame_id for e in given if e.method != 'Ground patches']
        self.assertTrue(4 <= len(keys) <= 8, keys)
        self.assertFalse({8, 9} & set(keys))  # standing still
        self.assertLess(max(np.linalg.norm(e.pose[:3, 3]-P[:3, 3]) for e, P in zip(given, true)), .02)
        for motion, (_, _, kept) in zip([M for M, share in followed if share >= ENOUGH], vo.whole.between, strict=True):
            np.testing.assert_array_equal(kept, motion)  # to the last bit, see DriveCloser.frame
        only = self.moon(every=1, relief=True)  # the same as if there were no other photos
        for k in keys:
            np.testing.assert_allclose(only.push(k, k, *photos[k]).pose, given[k].pose, atol=1e-9)
        got = vo.finish()
        self.assertEqual(list(got), list(range(len(photos))))
        again = make()
        again.restore(state, [(i, i, *photos[i]) for i in state['ids']])
        for k in range(at+1, len(photos)):
            np.testing.assert_allclose(again.push(k, k, *photos[k]).pose, given[k].pose, atol=1e-9)
        for a, b in zip(got.values(), again.finish().values()):
            np.testing.assert_allclose(a, b, atol=1e-9)
        blind, asift = self.moon(every=1, relief=True, choose=True), []  # ASIFT finds no motion at the third keyframe, the patches do
        real = blind._motion
        blind._motion = lambda *a: asift.append(a) or ((None, None, 'too few points') if len(asift) == 2 else real(*a))
        seen = [blind.push(k, k, *photos[k]) for k in range(keys[3]+1)]
        self.assertEqual([e.frame_id for e in seen if e.method == 'Ground patches at a keyframe, refined'], [keys[2]])
        self.assertEqual((len(asift), {e.state for e in seen}), (3, {'INITIAL', 'TRACKING'}))
        self.assertLess(max(np.linalg.norm(e.pose[:3, 3]-P[:3, 3]) for e, P in zip(seen, true)), .02)
        with self.assertRaises(ValueError):
            self.moon(every=2, relief=True, choose=True)
        self.assertEqual(vo.core.adaptive_params.params[LIMIT], 30000)  # a car drives further between two such keyframes than the usual limit allows


    def test_with_the_photos_at_hand_all_of_them_are_looked_at_again(self):
        """The same as step by step, whatever the frames are called, and also after an interruption."""
        true, photos = slow_drive()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        names, asked, points, state = [5+3*k for k in range(len(photos))], set(), {}, None
        make = lambda: self.moon(every=1, relief=True, choose=True, whole=dict(start=rover(0, 0, 0), folder=folder.name))
        photo = lambda name: asked.add(name) or photos[names.index(name)]
        vo, plain = make(), self.moon(every=1, relief=True)
        for k, (name, pair) in enumerate(zip(names, photos)):
            if vo.push(name, name, *pair).method == 'Ground patches':
                continue
            plain.push(k, k, *pair)  # only the keyframes, for ASIFT's points
            points[k] = [plain.core.used[:, 4:6]] if points else []
            if len(points) > 1:
                points[list(points)[-2]].append(plain.core.used[:, :2])
            if len(points) == 4:
                state, at = self.stored(vo.state()), k
        once, keys, close = vo.finish(), list(points), vo.whole
        got = vo.finish(photo)
        self.assertEqual((list(got), asked), (names, set(names)))
        source = SimpleNamespace(photo=lambda k: photos[k], points=lambda k: np.concatenate([np.zeros((0, 2)), *points.get(k, [])]))
        *_, (want, stays) = again(np.linalg.inv(rover(0, 0, 0)) @ np.array(list(once.values())), None, vo.core.camera, source, keys=keys, weights=close.weights.sized(unit(close.record.ground)))
        np.testing.assert_allclose(np.array(list(got.values())), rover(0, 0, 0) @ want.path, atol=1e-9)
        off = [max(np.linalg.norm((np.linalg.inv(rover(0, 0, 0)) @ P-Q)[:3, 3]) for P, Q in zip(x.values(), true)) for x in (once, got)]
        self.assertLess(off[1], max(off[0], .005))
        other = make()
        other.restore(state, [(i, i, *photos[names.index(i)]) for i in state['ids']])
        for name, pair in list(zip(names, photos))[at+1:]:
            other.push(name, name, *pair)
        np.testing.assert_allclose(np.array(list(other.finish(photo).values())), np.array(list(got.values())), atol=1e-9)


    def test_a_camera_that_stands_still_has_a_path_too(self):
        pair = [photograph(np.eye(4), right) for right in (False, True)]
        with tempfile.TemporaryDirectory() as folder:
            vo = self.moon(every=1, relief=True, choose=True, whole=dict(start=rover(0, 0, 0), folder=folder))
            for k in range(4):
                vo.push(k, k, *pair)
            got = vo.finish(lambda k: pair)
        self.assertEqual(list(got), [0, 1, 2, 3])
        for P in got.values():
            np.testing.assert_allclose(P, rover(0, 0, 0), atol=1e-4)


class SizeTests(unittest.TestCase):
    """What the program learns from the drive itself instead of a setting per dataset."""

    def test_a_noisy_camera_lowers_the_least_likeness(self):
        self.assertEqual(likeness(np.full(9, .98)), ALIKE)
        self.assertAlmostEqual(likeness(np.full(9, .94)), .91)
        self.assertEqual(likeness(np.zeros(0)), ALIKE)

    def test_lengths_shrink_with_a_small_robot(self):
        self.assertEqual([unit(x) for x in ([8.2], [1.8], [])], [1, 1, 1])  # a car, a Moon rover, nothing seen yet
        self.assertAlmostEqual(unit([.6, .5, .7]), .4)
        self.assertAlmostEqual(unit([30.]), 2)
        self.assertEqual(Weights().sized(1), Weights())
        self.assertEqual(Weights().sized(.4).chain, (.05*.4, .3))
        small = OneRule().sized(.5)
        self.assertEqual((small.test, small.spread, small.turned, small.later), ((2., 4., 6.), 5., OneRule().turned, OneRule().later))


if __name__ == '__main__':
    unittest.main()
