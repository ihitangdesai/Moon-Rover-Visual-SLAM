import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2 as cv
import numpy as np

from tests.test_window import CAM, drive as scene, pairs
from tools import window_run
from tools.window_record import todo
from tools.window_score import drive
from visual_slam.stereo_motion import refine
from visual_slam.window import link_information


class WindowToolTests(unittest.TestCase):
    def edges(self, frames, noise):
        T, seen, pixel = scene(np.random.default_rng(4), frames=frames, points=2500, noise=noise)
        out = {}
        for i, j, obs in pairs(seen, pixel):
            M, ok = refine(obs[:, :4], obs[:, 4:], np.linalg.inv(T[i]) @ T[j], *CAM)
            self.assertTrue(ok)
            out[i, j] = M, link_information(obs, M, *CAM), obs
        return T, out

    def test_every_arm_follows_an_exact_path(self):
        T, edges = self.edges(9, 0)
        for arm in 'ALW':
            now, final, note = drive(edges, 9, arm)
            np.testing.assert_allclose(now, T, atol=1e-5)
            np.testing.assert_allclose(final, T, atol=1e-5)
            self.assertEqual(note['lost'], 0)
            self.assertEqual(note.get('kept'), 0)

    def test_immediate_poses_use_no_later_photo(self):
        _, edges = self.edges(9, .12)
        for arm in 'LW':
            whole = drive(edges, 9, arm)[0]
            short = drive({k: e for k, e in edges.items() if k[1] < 6}, 6, arm)[0]
            np.testing.assert_array_equal(whole[:6], short)

    def test_a_match_one_ground_tile_away_is_dropped(self):
        T, edges = self.edges(8, .12)
        good = drive(edges, 8, 'LC')[0]
        np.testing.assert_array_equal(good, drive(edges, 8, 'L')[0])  # nothing dropped when all agree
        for key in ((1, 3), (2, 5)):
            M, A, obs = edges[key]
            M = M.copy()
            M[0, 3] += 4.12
            edges[key] = M, A, obs
        self.assertGreater(np.linalg.norm(drive(edges, 8, 'L')[0][-1, :3, 3]-T[-1, :3, 3]), .3)
        self.assertLess(np.linalg.norm(drive(edges, 8, 'LC')[0][-1, :3, 3]-T[-1, :3, 3]), .1)

    def test_missing_matches(self):
        _, edges = self.edges(6, .12)
        for arm in 'LW':
            some = dict(edges)
            some[1, 3] = None
            self.assertEqual(drive(some, 6, arm)[2]['lost'], 0)
            some[2, 3] = None
            self.assertEqual(drive(some, 6, arm)[2]['lost'], 3)

    def test_a_drive_with_a_single_keyframe_is_saved_too(self):
        """Then nothing is solved at the end."""
        ground = np.random.default_rng(3).uniform(0, 255, (300, 700)).astype(np.float32)
        ground = cv.normalize(cv.GaussianBlur(ground, (0, 0), 1.2), None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(window_run, 'LUSNAR', Path(tmp)), mock.patch('builtins.print'):
            for n in range(2):  # every fifth photo is a keyframe
                for side, off in (('image0', 0), ('image1', 38)):
                    folder = Path(tmp)/'Moon_2'/side/'color'
                    folder.mkdir(parents=True, exist_ok=True)
                    cv.imwrite(str(folder/f'{1000+n}.png'), ground[:, 20*n+off:20*n+off+500])
            window_run.main(Path(tmp)/'out', 'Moon_2', 1, '', 2, 42, '', 'relief', 'whole')
            with np.load(Path(tmp)/'out/whole.npz') as z:
                self.assertEqual((z['ids'].tolist()[0], len(z['closed']), len(z['bent'])), (0, 0, 0))

    def test_parts_record_every_match_once(self):
        whole = [e for v in todo(0, 60, (10, 15), lambda g, i: False).values() for e in v]
        parts = [e for a, b in ((0, 25), (25, 60)) for v in todo(a, b, (10, 15), lambda g, i: False).values() for e in v]
        self.assertEqual(sorted(whole), sorted(parts))
        self.assertEqual(len(whole), 11+10)
        self.assertEqual(todo(0, 15, (10, 15), lambda g, i: g == 10)[15], [(0, 15)])


if __name__ == '__main__':
    unittest.main()
