import importlib.util
import unittest

import numpy as np

from tests.test_loop_layer import FOCAL, MODEL, SIZE, ground_points
from tests.test_loop_opposite import rover
from visual_slam.loop_rule import DOUBT, OneRule, OneRuleLayer
from visual_slam.stereo_motion import information
from visual_slam.whole_drive import moved as moved_by


def there_and_again(length=70, step=1., aside=.3):
    """Out along a line, a wide turn, and the first stretch again in the same direction. Poses of the camera on a level rover."""
    out = [rover(k*step, 0, 0) for k in range(length)]
    out += [rover(length*step+10*np.sin(a), 10-10*np.cos(a), np.degrees(a)) for a in np.linspace(0, np.pi, 20)[1:]]
    out += [rover((length-k)*step, 20, 180) for k in range(1, length+10)]
    out += [rover(-10*step-10*np.sin(a), 20-(10+aside/2)*(1-np.cos(a)), 180+np.degrees(a)) for a in np.linspace(0, np.pi, 20)[1:]]
    return np.array(out+[rover((k-9)*step, -aside, 0) for k in range(40)])


def lay(given, measure, rules=OneRule(), search=lambda k: True):
    layer, rng = OneRuleLayer(MODEL, measure, FOCAL, SIZE, rules), np.random.default_rng(1)
    for k in range(len(given)):
        layer.add(given[k:k+1], ground_points(given[k], rng), search=search(k))
    return layer


def moved(true, old, new, by):
    at = true[new].copy()
    at[:2, 3] += by
    return np.linalg.inv(true[old]) @ at


def drifted(true, by):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(true[:, :3, 3], axis=0), axis=1))]
    given = true.copy()
    given[:, :2, 3] += np.outer(s/s[-1], by)
    return given


@unittest.skipUnless(importlib.util.find_spec('gtsam'), 'GTSAM is not installed')
class OneRuleTests(unittest.TestCase):
    def test_repeating_ground_is_noticed_and_a_wrong_tile_is_refused(self):
        true, tile = there_and_again(), 4.12

        def matcher(old, new, *_):
            """Takes the tile that looks most alike: the one nearest to where the old photo was taken."""
            d = true[new][:2, 3]-true[old][:2, 3]
            return moved(true, old, new, -tile*np.round(d/tile)), 200, True
        for size, found in ((.5, True), (2.2, False)):  # drift at the return, m. From about 3 m on nobody can tell: GLOBAL_BA_PLAN.md, what can go wrong
            layer = lay(drifted(true, (size, 0)), matcher)
            self.assertAlmostEqual(layer.repeat, tile, delta=.1)
            wrong = [n for n, o, M in layer.loops if np.linalg.norm((true[o] @ M)[:3, 3]-true[n][:3, 3]) > .1]
            self.assertEqual(wrong, [])
            self.assertEqual(bool(layer.loops), found, size)

    def test_ordinary_ground_has_no_repeat_distance_and_allows_more_drift(self):
        true = there_and_again()
        right = lambda old, new, *_: (moved(true, old, new, (0, 0)), 200, True)
        for size, found in ((2.5, True), (6., False)):  # 2% of 200 m are 4 m
            given = drifted(true, (0, size))
            layer = lay(given, right)
            self.assertEqual(layer.repeat, np.inf)
            self.assertEqual(bool(layer.loops), found, size)
            if found:
                self.assertLess(np.linalg.norm(layer.path[-1][:3, 3]-true[-1][:3, 3]), .12*size)  # the loops pull softly, and only the near pairs count
            else:
                np.testing.assert_array_equal(np.array(layer.path), given)

    def test_mistakes_that_do_not_agree_say_nothing(self):
        true, rng = there_and_again(), np.random.default_rng(4)
        layer = lay(true, lambda old, new, *_: (moved(true, old, new, rng.uniform(-9, 9, 2)), 200, True), search=lambda k: False)
        self.assertTrue(layer.mistakes)
        self.assertEqual(layer.repeat, np.inf)

    def test_a_car_ahead_that_is_taken_for_the_ground(self):
        """Such a match says that the rover stood still, so the mistake is the distance between the photos. A few photos of it say nothing."""
        true = there_and_again()
        for photos, known in ((6, False), (10, True)):  # more of them do look like repeating ground of 4 m. Loops are then refused, never falsely accepted
            layer = OneRuleLayer(MODEL, None, FOCAL, SIZE)
            layer.measure = lambda old, new, *_: (np.eye(4) if 30 <= new < 30+photos else moved(true, old, new, (0, 0)), 200, True)
            rng = np.random.default_rng(2)
            for k in range(60):
                layer.add(true[k:k+1], ground_points(true[k], rng), search=False)
            self.assertEqual(np.isfinite(layer.repeat), known)

    def test_answers_that_are_only_inexact_are_no_mistakes(self):
        true = there_and_again()

        def matcher(old, new, *_):
            far = np.linalg.norm(true[new][:2, 3]-true[old][:2, 3])
            return moved(true, old, new, (.2*far, 0)), 200, True
        self.assertEqual(lay(true, matcher, search=lambda k: False).mistakes, [])

    def test_weak_answers_do_not_count(self):
        true = there_and_again()
        for answer in (None, (np.eye(4), 29, True), (np.eye(4), 200, False)):
            layer = lay(true, lambda *_: answer)
            self.assertEqual((layer.mistakes, layer.loops), ([], []))

    def test_the_photo_for_the_test(self):
        layer = OneRuleLayer(MODEL, None, FOCAL, SIZE)
        layer.input = [rover(x, 0, 0) for x in (0, 1, 2, 3.5, 5, 8, 8, 9)]
        self.assertEqual([layer._back(x) for x in (.4, 1., 3.9, 4.1, 5.8, 9., 9.1)], [6, 6, 4, 4, 3, 0, None])

    def test_tries_lie_apart_along_the_old_path(self):
        true, asked = there_and_again(), []

        def matcher(old, new, *_):
            if new-old > 100:
                asked.append((new, old))
            return None
        lay(true, matcher)
        at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(true[:, :3, 3], axis=0), axis=1))]
        self.assertTrue(asked)
        for new in {n for n, _ in asked}:
            s = np.sort([at[o] for n, o in asked if n == new])
            self.assertLessEqual(len(s), 5)
            limit = .02*(at[new]-s.max())
            self.assertTrue((np.diff(s) >= min(10, limit)-1e-6).all())
            self.assertGreaterEqual(at[new]-s.max(), 100)

    def test_the_nearest_old_photo_is_tried_first(self):
        """Although the limit allows places up to 4 m away, and the photos taken there show as much."""
        true, asked = there_and_again(), {}

        def matcher(old, new, *_):
            if new-old > 100:
                asked.setdefault(new, old)
            return None
        lay(true, matcher)
        apart = [np.linalg.norm(true[new][:3, 3]-true[old][:3, 3]) for new, old in asked.items() if new >= len(true)-30]  # beside the old path
        self.assertEqual(len(apart), 30)
        self.assertLess(max(apart), 1.5)

    def test_a_far_pair_counts_only_without_a_near_one(self):
        layer = OneRuleLayer(MODEL, None, FOCAL, SIZE)

        def loop(new, far):
            M = np.eye(4)
            M[2, 3] = far
            return new, 0, M
        layer.loops = [loop(100, 12.), loop(108, 5.9), loop(110, 3.), loop(111, 1.9), loop(112, .1), loop(123, 6.1), loop(130, 14.), loop(131, 12.), loop(135, 25.)]
        self.assertEqual([x[0] for x in layer.counted()], [111, 112, 123, 131])  # 3 m is over twice .1 m, 1.9 m is always near enough
        layer.loops = [loop(k, 12.) for k in range(100, 130)]  # the other lane
        self.assertEqual(layer.counted(), layer.loops)
        layer.loops, layer.rules = [loop(100, 1.9), loop(101, .1)], layer.rules.sized(.5)
        self.assertEqual([x[0] for x in layer.counted()], [101])

    def test_inexact_far_pairs_do_not_pull_the_path_off(self):
        """The last photos see the old place from further and further away, as at the end of KITTI 00. Off by .4 px of depth, all to one side, as real ones are."""
        true = there_and_again()
        true = np.concatenate([true, [rover(31+k, -.3, 0) for k in range(12)]])

        def matcher(old, new, *_):
            old = min(old, 30)  # nothing was seen further along the old path
            far = np.linalg.norm(true[new][:2, 3]-true[old][:2, 3])
            return moved(true, old, new, (-.4*far**2/(FOCAL*.31), 0)), 200, True
        ends = {}
        for name, further in (('new', 2.), ('all count', np.inf)):
            layer, rng = OneRuleLayer(MODEL, matcher, FOCAL, SIZE, OneRule(further=further)), np.random.default_rng(1)
            for k in range(len(true)):
                layer.add(true[k:k+1], ground_points(true[k], rng))
            for new in range(len(true)-10, len(true)):  # all of them accepted
                layer.loops = [x for x in layer.loops if x[0] != new]+[(new, 30, matcher(30, new)[0])]
            ends[name] = np.linalg.norm(layer._solve()[-1][:3, 3]-true[-1][:3, 3])
        self.assertLess(ends['new'], .5*ends['all count'])

    def test_a_loop_is_as_firm_as_its_points_and_the_tests_of_the_matcher_say(self):
        """The matcher errs by chance, as if each matched point were off by 1.5 px. The layer has to find that out."""
        true, rng, camera = there_and_again(), np.random.default_rng(4), (FOCAL, (SIZE[0]/2, SIZE[1]/2), .31)
        holds = lambda old, new: (100 if new % 2 else 900)*information(layer.points[old], np.linalg.inv(true[old]) @ true[new], *camera, SIZE)/1.5**2

        def matcher(old, new, *_):
            if not holds(old, new).any():
                return None  # no ground in common
            by = np.linalg.solve(np.linalg.cholesky(holds(old, new)).T, rng.normal(size=6))
            return moved_by((np.linalg.inv(true[old]) @ true[new])[None], by)[0], 100 if new % 2 else 900, True
        layer = OneRuleLayer(MODEL, matcher, FOCAL, SIZE)
        for k in range(len(true)):
            layer.add(true[k:k+1], ground_points(true[k], rng))
        loops, held = layer.counted(), layer.firmness(camera)
        self.assertGreater(len(loops), 9)
        self.assertEqual(len(loops), len(held))
        for (new, old, _), A in zip(loops, held):
            self.assertAlmostEqual(np.trace(A)/np.trace(holds(old, new)), 1, delta=.35)
        layer.right = layer.right[:9]  # too few tests to tell
        for (new, old, _), A in zip(loops, layer.firmness(camera)):
            self.assertAlmostEqual(np.trace(A)/np.trace(holds(old, new)), 1.5**2/DOUBT**2, delta=.01)
        layer.points = [p[:0] for p in layer.points]
        self.assertEqual(set(layer.firmness(camera)), {None})

    def test_an_error_in_direction_does_not_hide_agreement(self):
        """Path turned by 1.5 degrees before the return. The old places asked for lie far apart, so each asks for another step."""
        layer, a = OneRuleLayer(MODEL, None, FOCAL, SIZE), np.radians(1.5)
        turn = np.eye(4)
        turn[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        true = [rover(x, 0, 0) for x in (0, 30, 60, 0, 30, 60)]
        layer.input = true[:3]+[turn @ P for P in true[3:]]
        asks = layer._corrections([(3+k, k, np.linalg.inv(true[k]) @ true[3+k]) for k in range(3)])
        for step, turned in asks[1:]:
            np.testing.assert_allclose(step, asks[0][0], atol=1e-9)
            np.testing.assert_allclose(turned, asks[0][1], atol=1e-9)
        self.assertEqual(len(layer._agreeing(asks)), 3)


if __name__ == '__main__':
    unittest.main()
