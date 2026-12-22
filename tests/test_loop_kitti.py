import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.loop_kitti import LEVEL, Saved, allowed, final, score


class LoopKittiTests(unittest.TestCase):
    def test_held_out_routes_are_refused(self):
        with TemporaryDirectory() as out:
            for seq in ('10', '00', '07'):
                with self.assertRaises(SystemExit):
                    allowed(out, seq)
            allowed(out, '05')
            (Path(out)/'frozen.json').write_text('{}')
            allowed(out, '00')
            with self.assertRaises(SystemExit):
                allowed(out, '10')

    def test_first_camera_is_level(self):
        self.assertAlmostEqual(np.linalg.det(LEVEL[:3, :3]), 1)
        np.testing.assert_array_equal(LEVEL[:3, :3] @ [0, 0, 1], [1, 0, 0])  # looks along x
        np.testing.assert_array_equal(LEVEL[:3, :3] @ [0, 1, 0], [0, 0, 1])  # image down is world down

    def test_final_path_keeps_the_last_refinement(self):
        pose = lambda x: np.block([[np.eye(3), np.array([[x], [0], [0]])], [np.zeros((1, 3)), 1]])
        steps = [np.array([pose(0)]), np.array([pose(0), pose(1)]), np.array([pose(1.5), pose(2)])]
        self.assertEqual(final(steps)[:, 0, 3].tolist(), [0, 1.5, 2])

    def test_score_counts_a_false_loop(self):
        true = np.tile(np.eye(4), (4, 1, 1))
        true[:, 0, 3] = 0, 5, 5, 0
        before = true.copy()
        before[3, 0, 3] = 3
        wrong = np.eye(4)
        wrong[0, 3] = 2.1
        r = score(before, true, [(3, 0), (3, 0)], [np.eye(4), wrong], true)
        self.assertEqual((r['loops'], r['false'], r['with']['ate'], r['without']['end']), (2, 1, 0, 3))

    def test_saved_matches_are_never_mixed_up(self):
        core = type('Core', (), {})()
        with TemporaryDirectory() as folder:
            for i in (3, 4):
                np.savez(Path(folder)/f'{i:06}.npz', lk=np.ones((1, 5), np.float32), lo=np.zeros(1, int), ld=np.full((1, 128), i, np.uint8),
                         rk=np.ones((1, 5), np.float32), ro=np.zeros(1, int), rd=np.zeros((1, 128), np.uint8), m42=[[0, 0]], p42=[[0., 0, i]])
            source = Saved(core, Path(folder), 42)
            source.next(3)
            source.next(4)
            a, b = core.extract_pair(None), core.extract_pair(None)
            self.assertEqual((a[0][1][0, 0], b[0][1][0, 0]), (3, 4))
            self.assertEqual(core.stereo(b, 42)[1][0][0][2], 4)
            with self.assertRaises(ValueError):
                core.stereo(a, 42)


if __name__ == '__main__':
    unittest.main()
