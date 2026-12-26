import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tools import look_again
from visual_slam import key_photos, second_look
from visual_slam.whole_drive import Result

COUNT = 5


def path(off=0.):
    P = np.repeat(np.eye(4)[None], COUNT, 0)
    P[:, 2, 3] = 10*np.arange(COUNT)  # 40 m, so it stays below 4 mm
    P[-1, 0, 3] = off
    return P


def result(off, number, size=34):
    return Result(path(off), np.full(size, number), np.ones(size), 5., 4., 6., [(6., 5., .1)], [], [])


class AgainTests(unittest.TestCase):
    """Without real photos: what a look finds is given."""

    def looks(self, moves, **more):
        found, asked = [result(x, k) for k, x in enumerate(np.cumsum(moves), 2)], []

        class Whole:
            def __init__(self, data, driven, *_):
                self.driven = driven

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def solve(self, loops, start, bend, bent):
                np.testing.assert_array_equal(start, self.driven)
                asked.append((start[-1, 0, 3], bent[0], loops))
                return found[len(asked)-1]
        with mock.patch.object(second_look, 'WholeDrive', Whole), mock.patch.object(second_look, 'measure', return_value=dict(pix=np.zeros(3))):
            return list(second_look.again(path(), np.full(34, 1.), None, None, **more)), asked

    def test_it_ends_when_the_path_stays(self):
        got, asked = self.looks([.1, .02, .003, .1], loops='loops')
        self.assertEqual([stays for _, stays in got], [False, False, True])
        self.assertEqual([(round(x, 6), n, loops) for x, n, loops in asked], [(0., 1., 'loops'), (.1, 2., 'loops'), (.12, 3., 'loops')])

    def test_it_ends_after_the_last_look(self):
        self.assertEqual(len(self.looks([1.]*9)[0]), second_look.LOOKS-1)
        self.assertEqual(len(self.looks([1.]*9, done=second_look.LOOKS-1)[0]), 1)
        self.assertEqual(self.looks([1.]*9, done=second_look.LOOKS)[0], [])


class LookAgainTests(unittest.TestCase):
    SIZE = 34  # of the camera's numbers after a further look

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for folder in ('first/whole', 'drives'):
            (self.root/folder).mkdir(parents=True)
        np.savez(self.root/'drives/Moon_5_lens_7.npz', path=path())
        for name in ('Route', 'Source'):
            patch = mock.patch.object(look_again, name, lambda *a: SimpleNamespace(camera='camera', keys=None, asked=a))
            patch.start()
            self.addCleanup(patch.stop)

    def first(self, used):
        row = dict(seconds=3., used=used, fall=.3, loops=0, numbers=np.ones(34), leash=np.ones(34), path=path(9.), bent=path(1.), bent_cost=1., path_cost=2.)
        np.savez(self.root/'first/whole/Moon_5_lens_7_open.npz', **row)
        return row

    def run_with(self, found, loops='none', stop=False):
        def again(P, numbers, camera, source, loops, *_, **more):
            done = _[-1]
            self.began, self.more, self.every, self.loops = (float(P[-1, 0, 3]), None if numbers is None else round(float(numbers[0]), 9), done), more, source.asked[2], loops
            self.assertEqual(len(P), len(found[0][0].path))
            yield from found
            if stop:
                raise KeyboardInterrupt
        with mock.patch.object(look_again, 'again', again):
            look_again.main(self.root/'out', self.root/'first', self.root/'drives', loops, 'Moon_5_lens', 7)
        with np.load(self.root/f"out/whole/Moon_5_lens_7{'_open' if loops == 'none' else ''}.npz") as z:
            return {k: z[k] for k in z.files}

    def test_a_right_camera_is_taken_over_as_it_is(self):
        row = self.first(False)
        with mock.patch.object(look_again, 'again', side_effect=AssertionError):
            look_again.main(self.root/'out', self.root/'first', self.root/'drives', 'none', 'Moon_5_lens', 7)
        with np.load(self.root/'out/whole/Moon_5_lens_7_open.npz') as z:
            self.assertEqual(sorted(z.files), sorted(row))
            for k in row:
                np.testing.assert_array_equal(z[k], row[k])

    def test_it_goes_on_after_an_interruption(self):
        self.first(True)
        with self.assertRaises(KeyboardInterrupt):
            self.run_with([(result(2., 2.), False)], stop=True)
        self.assertEqual(self.began, (1., 1., 1))
        self.assertFalse((self.root/'out/whole/Moon_5_lens_7_open.npz').exists())
        row = self.run_with([(result(2.5, 3.), True)])
        self.assertEqual(self.began, (2., 2., 2))
        self.assertEqual((row['look_paths'][:, -1, 0, 3].tolist(), row['look_numbers'][:, 0].tolist(), len(row['look_seconds'])), ([1., 2., 2.5], [1., 2., 3.], 3))
        self.assertEqual((row['bent'][-1, 0, 3], row['numbers'][0], row['path'][-1, 0, 3], float(row['path_cost']), float(row['bent_cost'])), (2.5, 3., 9., 2., 5.))
        self.assertTrue(row['used'])
        self.assertAlmostEqual(float(row['seconds']), row['look_seconds'].sum())
        self.assertEqual([f.name for f in (self.root/'out/whole').iterdir()], ['Moon_5_lens_7_open.npz'])

    def test_a_finished_path_is_not_looked_at_again(self):
        self.first(True)
        with self.assertRaises(KeyboardInterrupt):
            self.run_with([(result(2., 2., self.SIZE), True)], stop=True)
        with mock.patch.object(look_again, 'again', side_effect=AssertionError):
            look_again.main(self.root/'out', self.root/'first', self.root/'drives', 'none', 'Moon_5_lens', 7)
        with np.load(self.root/'out/whole/Moon_5_lens_7_open.npz') as z:
            self.assertEqual(len(z['look_paths']), 2)


class AllPhotosTests(LookAgainTests):
    """With the rule's key photos: every drive is looked at again, and all its photos take part."""

    KEYS, SIZE = [0, 2, 3], 56

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(look_again, 'Route', lambda *a: SimpleNamespace(camera='camera', keys=self.KEYS, picked=self.root/'picked.npz'))
        patch.start()
        self.addCleanup(patch.stop)
        self.pick()

    def pick(self):
        before = np.searchsorted(self.KEYS, np.arange(COUNT), 'right')-1
        motions = np.linalg.inv(path()[self.KEYS][before]) @ path()
        np.savez(self.root/'picked.npz', keys=self.KEYS, motions=motions)
        np.savez(self.root/'drives/Moon_5_lens_7.npz', path=path()[self.KEYS])

    def first(self, used):
        row = super().first(used)
        for k, off in (('path', 9.), ('bent', 1.)):
            row[k] = path()[self.KEYS]
            row[k][-1, 0, 3] = off
        if used:
            row['numbers'] = np.eye(34)[0]  # one shape of the first look, which the fine ones have as well
        np.savez(self.root/'first/whole/Moon_5_lens_7_open.npz', **row)
        return row

    def test_a_right_camera_is_taken_over_as_it_is(self):
        """Not here: its other photos have not told what they see. Its camera stays right."""
        row = self.first(False)
        out = self.run_with([(result(2., 0.)._replace(bent=np.zeros(0)), False), (result(2.5, 0.)._replace(bent=np.zeros(0)), True)])
        self.assertEqual((self.began[1:], self.every.tolist(), self.more['keys'].tolist(), self.more['angles']), ((None, 1), list(range(COUNT)), self.KEYS, 0.))
        self.assertEqual((out['all'].shape, out['all'][-1, 0, 3], out['look_paths'].shape), ((COUNT, 4, 4), 2.5, (3, COUNT, 4, 4)))
        for k in ('path', 'bent', 'numbers', 'used'):
            np.testing.assert_array_equal(out[k], row[k])
        self.assertTrue((out['look_numbers'] == 1).all())

    def test_it_goes_on_after_an_interruption(self):
        self.first(True)
        with self.assertRaises(KeyboardInterrupt):
            self.run_with([(result(2., 2., 56)._replace(angles=.003), False)], stop=True)
        self.assertEqual(self.more['angles'], 0.)
        out = self.run_with([(result(2.5, 3., 56)._replace(angles=.004), True)])
        self.assertEqual((self.began, self.more['angles']), ((2., 2., 2), .003))
        self.assertEqual((out['look_angles'].tolist(), out['look_numbers'].shape, len(out['leash'])), ([0., .003, .004], (3, 56), 56))
        np.testing.assert_allclose(out['look_numbers'], [np.eye(56)[0], np.full(56, 2.), np.full(56, 3.)], atol=1e-12)
        np.testing.assert_array_equal(out['numbers'], out['look_numbers'][-1])
        self.assertEqual((out['bent'][-1, 0, 3], float(out['all_cost'])), (1., 5.))  # the first look stays as it was

    def test_of_a_slow_rover_only_some_photos_take_part(self):
        """The others keep their motion to the last one that did. Loops know the numbers of those that take part."""
        self.KEYS = [0, 4]
        self.pick()
        self.first(True)
        new = result(0., 2., 56)._replace(path=path()[[0, 2, 4]])
        new.path[:, 2, 3] = 0, 21, 42
        with mock.patch.object(key_photos, 'CROWD', 2), mock.patch.object(look_again, 'loops_of', lambda *a: [(1, 0, 'motion', 'firm')]):
            (self.root/'first/whole/Moon_5_lens_7_open.npz').rename(self.root/'first/whole/Moon_5_lens_7.npz')
            out = self.run_with([(new, True)], 'loops')
        self.assertEqual((self.every.tolist(), self.more['keys'].tolist(), self.loops), ([0, 2, 4], [0, 2], [(2, 0, 'motion', 'firm')]))
        self.assertEqual((out['all'][:, 2, 3].tolist(), out['look_paths'][0][:, 2, 3].tolist()), ([0, 10, 21, 31, 42], [0, 10, 20, 30, 40]))
        np.testing.assert_array_equal(out['all'], out['look_paths'][-1])


if __name__ == '__main__':
    unittest.main()
