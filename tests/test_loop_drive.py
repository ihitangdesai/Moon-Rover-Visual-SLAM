import unittest
from tempfile import TemporaryDirectory

import numpy as np

from tests.test_loop_opposite import rover
from tools.loop_drive import SEEDS, bend, feature_file, ground, judge, layout, until_wrong


class LoopDriveTests(unittest.TestCase):
    def test_no_photo_is_seen_twice_and_loops_wait_for_the_end(self):
        s = np.arange(300)*1.1
        for first in (True, False):
            d = layout(s, first)
            self.assertEqual(len(set(d['photos'])), len(d['photos']))
            out, back = d['photos'][:d['out']], d['photos'][d['out']:]
            self.assertEqual(out, sorted(out))
            self.assertEqual(back, sorted(back, reverse=True))
            self.assertTrue(130 <= s[out[-1]//5]-s[out[0]//5] < 132)
            self.assertFalse(any(d['allowed'][:d['out']]))
            may = [p for p, a in zip(d['photos'], d['allowed']) if a]
            self.assertLessEqual(s[max(may)//5]-s[out[0]//5], 30)
            self.assertTrue(d['allowed'][-1])

    def test_every_keyframe_has_its_own_points(self):
        d = dict(route='Moon_3', photos=[0, 5, 7, 2])
        with TemporaryDirectory() as out:
            for photo in d['photos'][:3]:
                file = feature_file(out, 'Moon_3', photo)
                file.parent.mkdir(parents=True, exist_ok=True)
                np.savez(file, p42=np.full((2, 3), 1000.*photo))
            with self.assertRaises(FileNotFoundError):  # a missing photo stops the run at the start
                ground(out, d, 42)
            np.savez(feature_file(out, 'Moon_3', 2), p42=np.full((2, 3), 2000.))
            self.assertEqual([p[0, 0] for p in ground(out, d, 42)], d['photos'])

    def test_bend_and_limit(self):
        P = np.array([rover(1.25*k, 0, 0) for k in range(105)])
        np.testing.assert_allclose(bend(P, 0), P, atol=1e-9)
        Q = bend(P, np.radians(.2)/100)
        self.assertAlmostEqual(np.linalg.norm(Q[-1, :2, 3]-P[-1, :2, 3]), .5*np.radians(.2)/100*130**2, delta=.01)
        self.assertGreater(until_wrong((P, P)), .32)  # 1.5 times the largest steady turn is covered

    def test_marks(self):
        drives = [dict(route='Moon_2'), dict(route='Moon_3')]
        score = lambda e: dict(end=e, ate=e)
        good = dict(false=False, drift=.1, D=.5)

        def rows(false=0., gain=.2):
            return {(k, s): [dict(size=z, way=0, loops=[dict(good, false=z >= false > 0)], **{'with': score(gain*z+.1), 'without': score(z+.1)})
                             for z in (0., .5, 1., 2., 3.)] for k in range(2) for s in SEEDS}
        self.assertTrue(all(judge(rows(), drives)['marks'].values()))
        self.assertFalse(judge(rows(false=2.), drives)['marks']['no_false_loop_to_2_m'])
        self.assertTrue(judge(rows(false=3.), drives)['marks']['no_false_loop_to_2_m'])
        self.assertFalse(judge(rows(gain=.6), drives)['marks']['half_the_end_error'])
        some = rows()
        for v in some.values():
            v[2]['with'] = v[2]['without']  # no gain at 1 m
        self.assertFalse(judge(some, drives)['marks']['half_the_end_error'])
        self.assertTrue(judge(some, drives, (.5,))['marks']['half_the_end_error'])
        some[0, 42][0]['loops'][0]['drift'] = .6
        self.assertFalse(judge(some, drives)['marks']['drift_below_D'])


if __name__ == '__main__':
    unittest.main()
