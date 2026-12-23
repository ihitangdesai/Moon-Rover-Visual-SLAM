import importlib.util
import unittest

import numpy as np

from tests.test_loop_opposite import rover
from tools.drift_fit import errors
from visual_slam.drift import DriftModel
from visual_slam.loop_layer import LoopLayer, degrees

MODEL = DriftModel(steady=(3.7e-5, 4e-5, 2e-5), walk=(2e-8, 3e-8, 3e-8), length=5e-4, position=1e-5)
FOCAL, SIZE = 610.17784, (1024, 1024)


def ground_points(P, rng, n=300):
    h = P[:2, 2]/np.linalg.norm(P[:2, 2])
    f, r = rng.uniform(1.2, 10, n), rng.uniform(-1, 1, n)
    X = np.c_[P[:2, 3]+f[:, None]*h+(r*f*.5)[:, None]*np.array([-h[1], h[0]]), np.full(n, P[2, 3]+1.49)]
    return (X-P[:3, 3]) @ P[:3, :3]


def square(side=30, step=1.25):
    """A drive round a square, back over its first 12 m. Poses of the camera on a level rover."""
    out, k = [], int(side/step)
    for leg in range(4):
        a = np.radians(90*leg)
        corner = [np.array(c, float)*side for c in ((0, 0), (1, 0), (1, 1), (0, 1))][leg]
        out += [rover(*(corner+i*step*np.array([np.cos(a), np.sin(a)])), 90*leg) for i in range(k)]
    return np.array(out+[rover(i*step+.6, .1, 0) for i in range(10)])


class DriftTests(unittest.TestCase):
    def test_worst_covers_a_steady_turn(self):
        true = square()
        for sign in (1, -1):
            b, bent = sign*MODEL.steady[0], [true[0]]
            for a, c in zip(true[:-1], true[1:]):
                T = np.linalg.inv(a) @ c
                turn = b*np.linalg.norm(T[:3, 3])
                up = bent[-1][:3, :3].T @ [0, 0, 1.]
                w = turn*up
                R = np.eye(3)+np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
                u, _, v = np.linalg.svd(R)
                E = np.eye(4)
                E[:3, :3] = u @ v
                bent.append(bent[-1] @ T @ E)
            off = np.linalg.norm(bent[-1][:2, 3]-true[-1][:2, 3])
            steady = DriftModel(MODEL.steady, (0, 0, 0), 0, 0, safety=1).worst(true)[0]
            self.assertAlmostEqual(off, steady, delta=.03*off)

    def test_grows_with_the_drive_and_ends_at_zero(self):
        d = MODEL.worst(square())
        self.assertEqual(d[-1], 0)
        self.assertGreater(d[0], d[60])
        self.assertGreater(MODEL.worst([rover(k, 0, 0) for k in range(200)])[0], 1.5*MODEL.worst([rover(k, 0, 0) for k in range(120)])[0])

    def test_fit_recovers_a_steady_turn(self):
        true, b = np.array([rover(1.25*k, 0, 0) for k in range(100)]), np.radians(.2)/100
        bent = np.array([rover(1.25*k, 0, 0) for k in range(100)])
        for k in range(1, 100):
            bent[k] = bent[k-1] @ np.linalg.inv(true[k-1]) @ true[k]
            c, s = np.cos(1.25*b), np.sin(1.25*b)
            bent[k, :3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ bent[k, :3, :3]
        steady, walk, length, position = errors('none', bent[None], true)
        np.testing.assert_allclose(steady, [b, 0, 0], atol=1e-9)
        np.testing.assert_allclose(walk, 0, atol=1e-15)
        self.assertLess(length, 1e-6)


@unittest.skipUnless(importlib.util.find_spec('gtsam'), 'GTSAM is not installed')
class LoopLayerTests(unittest.TestCase):
    def drive(self, offset, tile=(0, 0), noise=0., random=False, window=5):
        """Path with `offset` m of drift built up along the way. The matcher answers with the truth moved by `tile`."""
        rng = np.random.default_rng(5)
        true = square()
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(true[:, :3, 3], axis=0), axis=1))]
        given = true.copy()
        given[:, :2, 3] += np.outer(s/s[-1], offset)
        asked = []

        def measure(old, new, here, there, radius):
            asked.append((old, new))
            at = true[new].copy()
            at[:2, 3] += np.array(tile)+rng.normal(0, noise, 2)+(rng.uniform(-1.4, 1.4, 2) if random else 0)
            return np.linalg.inv(true[old]) @ at, 200, True
        layer = LoopLayer(MODEL, measure, FOCAL, SIZE)
        for k in range(len(true)):
            layer.add(given[max(0, k-window+1):k+1], ground_points(true[k], rng))
        return true, given, layer, asked

    def test_a_true_loop_corrects_the_path(self):
        true, given, layer, asked = self.drive((.12, -.12), noise=.01)
        self.assertLess(np.hypot(.12, .12), max(n['worst'] for n in layer.log))
        self.assertGreaterEqual(len(layer.loops), 3)
        end = np.linalg.norm(layer.path[-1][:3, 3]-true[-1][:3, 3])
        self.assertLess(end, .05)
        error = lambda P: np.sqrt(np.mean(np.sum((np.array(P)[:, :3, 3]-true[:, :3, 3])**2, 1)))
        self.assertLess(error(layer.path), .7*error(given))
        self.assertTrue(all(new-old >= 20 for old, new in asked))
        np.testing.assert_allclose(layer.path[0], true[0], atol=1e-12)

    def test_a_large_correction_is_carried_out(self):
        rng, true = np.random.default_rng(7), np.array([rover(1.25*k, 0, 0) for k in range(105)]+[rover(1.25*k+.6, 0, 0) for k in range(103, -1, -1)])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(true[:, :3, 3], axis=0), axis=1))]
        given = true.copy()
        given[:, 0, 3] += .9*s/s[-1]  # along the drive, where the motions are stiffest
        loose = DriftModel(MODEL.steady, (2e-8, 3e-7, 5e-7), 5e-4, 3.3e-6)
        layer = LoopLayer(loose, lambda old, new, *_: (np.linalg.inv(true[old]) @ true[new], 200, True), FOCAL, SIZE)
        for k in range(len(true)):
            layer.add(given[k:k+1], ground_points(true[k], rng), search=k > 185)
        self.assertGreater(len(layer.loops), 10)
        self.assertLess(np.linalg.norm(layer.path[-1][:3, 3]-true[-1][:3, 3]), .25)

    def test_a_single_wrong_match_is_refused_after_good_loops(self):
        rng, true = np.random.default_rng(8), square()
        wrong = len(true)-2

        def measure(old, new, *_):
            at = true[new].copy()
            at[0, 3] += .7*(new == wrong)
            return np.linalg.inv(true[old]) @ at, 40, True
        layer = LoopLayer(DriftModel(tuple(8*x for x in MODEL.steady), MODEL.walk, MODEL.length, MODEL.position), measure, FOCAL, SIZE)
        for k in range(len(true)):
            layer.add(true[k:k+1], ground_points(true[k], rng))
        self.assertTrue(any(n['new'] == wrong and n['passed'] for n in layer.log))  # near enough for the distance rule
        self.assertGreater(len(layer.loops), 3)
        self.assertNotIn(wrong, [x[0] for x in layer.loops])
        self.assertIn(len(true)-1, [x[0] for x in layer.loops])
        self.assertLess(np.linalg.norm(np.array(layer.path)[:, :3, 3]-true[:, :3, 3], axis=1).max(), .01)

    def test_a_wrong_tile_is_rejected_and_the_path_is_untouched(self):
        for tile in ((4.12, 0), (0, -4.12), (4.12, 4.12)):
            _, given, layer, asked = self.drive((.3, -.3), tile=tile)
            self.assertTrue(asked)
            self.assertEqual(layer.loops, [])
            np.testing.assert_array_equal(np.array(layer.path), given)

    def test_drift_beyond_the_estimate_is_rejected(self):
        _, given, layer, asked = self.drive((.8, 0))
        self.assertTrue(asked)
        self.assertLess(max(n['worst'] for n in layer.log), .7)
        np.testing.assert_array_equal(np.array(layer.path), given)

    def test_answers_that_disagree_are_not_accepted(self):
        _, given, layer, asked = self.drive((0, 0), random=True)
        self.assertTrue(asked)
        self.assertLess(len(layer.loops), 3)

    def test_no_loop_when_the_rover_is_too_unsure(self):
        true, given, layer, asked = self.drive((0, 0))
        self.assertTrue(layer.loops)
        unsure = DriftModel(tuple(500*x for x in MODEL.steady), MODEL.walk, MODEL.length, MODEL.position)
        layer = LoopLayer(unsure, lambda *a: self.fail('nothing may be measured'), FOCAL, SIZE)
        for k in range(len(true)):
            layer.add(true[k:k+1], ground_points(true[k], np.random.default_rng(k)))
        np.testing.assert_array_equal(np.array(layer.path), true)

    def test_the_limit_leaves_no_room_for_a_wrong_tile(self):
        layer = LoopLayer(MODEL, None, FOCAL, SIZE)
        D = np.array([.4, 1.5, 2.5, 2.8, 4., 4.2])
        np.testing.assert_allclose(layer.limits(D), [.4, 1.5, 1.5, 1.32, .12, -.08])
        for tile in (0, 4.12):  # a rover about 2.8 m unsure, where the old rule tried nothing
            true, model = square(), DriftModel(MODEL.steady, MODEL.walk, MODEL.length, MODEL.position)
            k = 2.8/model.worst(true)[0]
            model = DriftModel(tuple(k*x for x in model.steady), tuple(k*k*x for x in model.walk), k*model.length, k*k*model.position)
            given, rng = true.copy(), np.random.default_rng(3)
            given[:, 0, 3] += np.linspace(0, .5, len(true))

            def measure(old, new, *_):
                at = true[new].copy()
                at[0, 3] += tile
                return np.linalg.inv(true[old]) @ at, 200, True
            layer = LoopLayer(model, measure, FOCAL, SIZE)
            for i in range(len(true)):
                layer.add(given[i:i+1], ground_points(true[i], rng), search=i > len(true)-6)
            self.assertGreater(min(n['worst'] for n in layer.log), 2.5)
            self.assertEqual(bool(layer.loops), tile == 0)

    def test_opposite_directions_on_one_spot_are_not_tried(self):
        rng = np.random.default_rng(6)
        out = [rover(1.2*k, 0, 0) for k in range(30)]
        true = out+[rover(1.2*29+.1, 0, 180)]+[rover(1.2*k+.1, 0, 180) for k in range(28, 0, -1)]
        layer = LoopLayer(MODEL, lambda *a: None, FOCAL, SIZE)
        for k, P in enumerate(true):
            layer.add([P], ground_points(P, rng))
        gap = [true[n['new']][0, 3]-true[n['old']][0, 3] for n in layer.log]
        self.assertTrue(gap)
        self.assertGreater(min(gap), 2)  # facing it from the other side, some metres away

    def test_a_window_that_still_holds_the_start_after_a_loop(self):
        P, points = [rover(1.25*k, 0, 0) for k in range(5)], np.array([[0, 0, 5.]])
        layer = LoopLayer(MODEL, None, FOCAL, SIZE)
        for k in range(4):
            layer.add(P[k:k+1], points, search=False)
        layer.loops = [(3, 0, np.eye(4))]
        layer.add(P, points, search=False)
        np.testing.assert_allclose(layer.path, P, atol=1e-12)

    def test_the_path_follows_when_the_oldest_window_pose_moves(self):
        P, points, turn = [rover(1.25*k, 0, 0) for k in range(5)], np.array([[0, 0, 5.]]), rover(2, 3, 40)
        layer = LoopLayer(MODEL, None, FOCAL, SIZE)
        for k in range(4):
            layer.add(P[k:k+1], points, search=False)
        layer.loops, layer.path = [(3, 0, np.eye(4))], [turn @ p for p in P[:4]]
        change = np.eye(4)
        change[:3, 3] = .1, .02, -.03
        window = [P[3] @ change, P[4] @ change]
        layer.add(window, points, search=False)
        np.testing.assert_allclose(layer.path, [turn @ p for p in P[:3]+window], atol=1e-12)

    def test_degrees(self):
        for a in (.001, 2., 90., 179.):
            self.assertAlmostEqual(degrees(rover(0, 0, a)[:3, :3] @ rover(0, 0, 0)[:3, :3].T), a, places=6)


if __name__ == '__main__':
    unittest.main()
