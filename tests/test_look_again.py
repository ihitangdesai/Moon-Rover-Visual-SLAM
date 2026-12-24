import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tools import look_again
from visual_slam import second_look
from visual_slam.whole_drive import Result

COUNT = 5


def path(off=0.):
    P = np.repeat(np.eye(4)[None], COUNT, 0)
    P[:, 2, 3] = 10*np.arange(COUNT)  # 40 m, so it stays below 4 mm
    P[-1, 0, 3] = off
    return P


def result(off, number):
    return Result(path(off), np.full(34, number), np.ones(34), 5., 4., 6., [(6., 5., .1)], [], [])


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

    def run_with(self, found, stop=False):
        def again(P, numbers, camera, source, loops, seed, dense, weights, workers, folder, say, done):
            self.began = float(P[-1, 0, 3]), float(numbers[0]), done
            yield from found
            if stop:
                raise KeyboardInterrupt
        with mock.patch.object(look_again, 'again', again):
            look_again.main(self.root/'out', self.root/'first', self.root/'drives', 'none', 'Moon_5_lens', 7)
        with np.load(self.root/'out/whole/Moon_5_lens_7_open.npz') as z:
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
            self.run_with([(result(2., 2.), True)], stop=True)
        with mock.patch.object(look_again, 'again', side_effect=AssertionError):
            look_again.main(self.root/'out', self.root/'first', self.root/'drives', 'none', 'Moon_5_lens', 7)
        with np.load(self.root/'out/whole/Moon_5_lens_7_open.npz') as z:
            self.assertEqual(len(z['look_paths']), 2)


if __name__ == '__main__':
    unittest.main()
