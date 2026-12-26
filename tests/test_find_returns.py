import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tests.test_loop_layer import ground_points
from tests.test_loop_rule import drifted, moved, there_and_again
from tools.find_returns import Matches, make_layer, search, wanted
from tools.solve_drives import loops_of

MOON = SimpleNamespace(road=False, name='Moon_2', camera=(610.17784, (511.5, 511.5), .31))


class MatchesTests(unittest.TestCase):
    def test_each_pair_is_measured_once_even_after_an_interruption(self):
        asked = []

        def make():
            def matcher(old, new, *_):
                asked.append((new, old))
                return None if old == 3 else (np.eye(4)/3, 50, True)
            return matcher
        with tempfile.TemporaryDirectory() as folder:
            first = Matches(folder, make)
            for old in (1, 3, 1):
                first(old, 9)
            self.assertEqual(asked, [(9, 1), (9, 3)])
            file = next(Path(folder).glob('*.jsonl'))
            file.write_text(file.read_text()+'[9, 5, [[1, 0')  # cut off in the middle of a line
            again = Matches(folder, make)
            self.assertEqual(again(1, 9)[1:], (50, True))
            np.testing.assert_array_equal(again(1, 9)[0], np.eye(4)/3)
            self.assertIsNone(again(3, 9))
            self.assertIsNone(again.matcher)
            again(5, 9)
            self.assertEqual((asked[-1], again.new), ((9, 5), 1))
            self.assertEqual(len(Matches(folder, make).have), 3)
            self.assertEqual(json.loads(file.read_text().split('\n')[0])[:2], [9, 1])


@unittest.skipUnless(importlib.util.find_spec('gtsam'), 'GTSAM is not installed')
class SearchTests(unittest.TestCase):
    def setUp(self):
        rng, self.true = np.random.default_rng(3), there_and_again()
        self.points = [ground_points(P, rng) for P in self.true]
        self.asked = []

    def measure(self, old, new, *_):
        self.asked.append((new, old))
        return moved(self.true, old, new, (0, 0)), 200, True

    def test_both_rules_find_the_return_and_correct_the_same_path(self):
        given = drifted(self.true, (.2, 0))
        for rule in ('one', 'today'):
            layer = search(make_layer(rule, MOON, self.measure, (1024, 1024)), given, self.points)
            self.assertGreater(len(layer.loops), 3)
            self.assertLess(np.linalg.norm(layer.path[-1][:3, 3]-self.true[-1][:3, 3]), .05)
            np.testing.assert_array_equal(np.array(layer.input), given)
        none = search(make_layer('one', MOON, self.measure, (1024, 1024)), given, self.points, allowed=np.zeros(len(given), bool))
        self.assertEqual((none.loops, none.log), ([], []))
        with self.assertRaises(SystemExit):
            make_layer('other', MOON, None, (1, 1))

    def test_a_small_robot_gets_shorter_lengths(self):
        """The same drive at half the size, by a robot that sees the ground at .75 m, gives the same loops at half the size."""
        given = drifted(self.true, (.2, 0))
        small = given.copy(), self.true.copy()
        for P in small:
            P[:, :3, 3] /= 2
        half = lambda old, new, *_: (moved(small[1], old, new, (0, 0)), 200, True)
        layer = search(make_layer('one', MOON, self.measure, (1024, 1024)), given, self.points, ground=np.full(len(given), 1.8))
        other = search(make_layer('one', MOON, half, (1024, 1024)), small[0], [p/2 for p in self.points], ground=np.full(len(given), .75))
        self.assertGreater(len(layer.loops), 3)
        self.assertEqual([x[:2] for x in layer.loops], [x[:2] for x in other.loops])
        self.assertEqual((layer.rules.spread, other.rules.spread, other.rules.test), (10, 5, (2, 4, 6)))

    def test_the_solver_gets_only_the_loops_that_count(self):
        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder)/'one_Moon_2_7.npz', pairs=[(90, 1), (91, 2), (92, 3)], motions=np.stack([np.eye(4)]*3), count=[50, 50, 29], counts=[False, True, True])
            self.assertEqual([x[:2] for x in loops_of(folder, 'Moon_2', 7)], [(91, 2)])  # the last one has too few points
            self.assertIsNone(loops_of(folder, 'Moon_2', 7)[0][3])
            np.savez(Path(folder)/'one_Moon_2_8.npz', pairs=[(90, 1), (91, 2)], motions=np.stack([np.eye(4)]*2), count=[50, 50], counts=[True, True], firm=[np.zeros((6, 6)), 2*np.eye(6)])
            self.assertEqual([None if x[3] is None else x[3][0, 0] for x in loops_of(folder, 'Moon_2', 8)], [None, 2])

    def test_what_is_measured_ahead_is_what_the_search_asks_for_before_its_first_loop(self):
        layer = search(make_layer('one', MOON, self.measure, (1024, 1024)), self.true, self.points)
        first = layer.loops[0][0]
        before = {p for p in self.asked if p[0] < first}
        ahead = set(wanted(dict(one=make_layer('one', MOON, None, (1024, 1024))), self.true, self.points, range(first)))
        self.assertTrue(before)
        self.assertEqual(before-ahead, set())


if __name__ == '__main__':
    unittest.main()
