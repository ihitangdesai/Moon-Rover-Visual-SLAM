import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2 as cv
import numpy as np

from tools import record_drives
from tools.record_drives import Route, bending, planted

CAMERA = 610.17784, (511.5, 511.5), .31


class RouteTests(unittest.TestCase):
    def test_only_used_routes_open(self):
        for name in ('KITTI_07', 'KITTI_10', 'Moon_6', 'Moon_7', 'Moon_8', 'Moon_9', 'Back_6'):
            with self.assertRaises(SystemExit):
                Route(name)

    def test_the_final_test_opens_once_and_only_for_the_same_code(self):
        def refused(name, why):
            with self.assertRaisesRegex(SystemExit, why):
                Route(name)
        opened, code = [], {'visual_slam/a.py': '1', 'tools/moon_lab.py': '2', 'tools/other.py': '3'}
        self.assertGreater(len(record_drives.whole_code()), 40)
        self.assertLess(set(record_drives.MAY_CHANGE), set(record_drives.whole_code()))
        with tempfile.TemporaryDirectory() as root, mock.patch.multiple(record_drives, LAST=Path(root)), mock.patch('builtins.print'), \
                mock.patch.object(Route, 'open', lambda r, name: opened.append(name)), mock.patch.object(Route, 'open_all', lambda r, name: opened.append(name)):
            for name in ('KITTI_07', 'KITTI_07_rule', 'Lab_2', 'Lab_2_rule'):
                refused(name, 'closed until the final test')
            with mock.patch.object(record_drives, 'whole_code', lambda: dict(code)):
                record_drives.open_final()
                for name in ('KITTI_07', 'KITTI_07_rule', 'Lab_2', 'Lab_2_rule'):
                    Route(name)
                for name in ('KITTI_10', 'KITTI_10_rule', 'Moon_8'):
                    with self.assertRaises(SystemExit):
                        Route(name)
                with self.assertRaises(FileExistsError):
                    record_drives.open_final()
                with self.assertRaisesRegex(SystemExit, 'nothing'):
                    record_drives.reopen_final('no reason to')
                code['tools/moon_lab.py'] = '4'  # the reader stopped with an error and was repaired
                refused('KITTI_07_rule', 'changed after KITTI_07 was opened: tools/moon_lab.py')
                with self.assertRaises(SystemExit):
                    record_drives.reopen_final(' ')
                record_drives.reopen_final('a topic had another name')
                Route('Lab_2')
                for name in ('visual_slam/a.py', 'tools/other.py', 'tools/new.py'):  # what finds the path stays as it is
                    code[name], before = '5', dict(code)
                    refused('KITTI_07', name)
                    with self.assertRaisesRegex(SystemExit, name):
                        record_drives.reopen_final('better now')
                    code.pop(name) if name == 'tools/new.py' else code.update({name: {'visual_slam/a.py': '1', 'tools/other.py': '3'}[name]})
                Route('KITTI_07')
                told = json.loads((Path(root)/'opened.json').read_text())
        self.assertEqual((told['opens'], [(r['why'], r['before']) for r in told['repairs']]), (['KITTI_07', 'Lab_2'], [('a topic had another name', {'tools/moon_lab.py': '2'})]))
        self.assertEqual(opened, ['KITTI_07', 'KITTI_07_rule', 'Lab_2', 'Lab_2_rule', 'Lab_2', 'KITTI_07'])

    def test_a_first_look_at_the_final_test_tells_only_how_much_is_there(self):
        photo, said = np.random.default_rng(0).integers(0, 255, (20, 30), np.uint8), []
        route = SimpleNamespace(times=[0, 1, 2, 3], camera=CAMERA, any_photo=lambda n: [photo, photo])
        true = np.tile(np.eye(4), (4, 1, 1)), np.array([True, False, False, True])
        with mock.patch.object(record_drives, 'Route', lambda name: route), mock.patch('builtins.print', lambda text, **kw: said.append(text)), \
                mock.patch('tools.global_ba_report.true_everywhere', lambda r: true):
            record_drives.check_final()
            self.assertEqual(len(said), 2)
            self.assertIn('4 photo pairs of 30 x 20', said[1])
            self.assertIn('2 known true poses, at most 2 photos without one', said[1])
            true[0][3, 0, 3] = np.nan
            with self.assertRaisesRegex(SystemExit, 'KITTI_07: 4 true poses for 4 photos, 2 of them known'):
                record_drives.check_final()
            route.any_photo = lambda n: [photo, np.zeros_like(photo)][:1]
            with self.assertRaisesRegex(SystemExit, 'photo pair 0'):
                record_drives.check_final()

    def test_what_belongs_to_the_final_test_stays_apart(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.multiple(record_drives, LAST=Path(root)/'last', PICKED=Path(root)/'picked', refuse_closed=lambda name: None), \
                mock.patch.object(Route, 'open', lambda r, name: setattr(r, 'name', name)), mock.patch.object(Route, 'open_all', lambda r, name: setattr(r, 'name', name)):
            last = Path(root)/'last'
            r = Route('KITTI_07')
            self.assertEqual((r.features(3), r.motion(3)), (last/'features/KITTI_07/000003.npz', last/'motions/KITTI_07/000003.npz'))
            r = Route('KITTI_07_rule')
            r.route, r.road, r.keys = 'KITTI_07', True, [0, 4, 9]
            self.assertEqual((r.features(2), r.motion(2)), (last/'features/KITTI_07/000009.npz', last/'picked/motions/KITTI_07/000004_000009.npz'))  # features of every photo of a road are there
            r = Route('Lab_2_rule')
            r.route, r.road, r.keys = 'Lab_2', False, [0, 5, 10]
            self.assertEqual((r.features(2), r.motion(2)), (last/'picked/features/Lab_2/000010.npz', last/'picked/motions/Lab_2/000005_000010.npz'))
            self.assertEqual(r.picked, last/'picked/Lab_2_rule.npz')

    def test_a_drive_out_and_back_takes_the_way_out_from_the_whole_route(self):
        """Two photos in between were driven before. Way back: photo numbers go down, times still go up."""
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            for side in ('image0', 'image1'):
                (root/'lusnar/Moon_2'/side/'color').mkdir(parents=True)
                for k in range(40):
                    (root/'lusnar/Moon_2'/side/'color'/f'{1000+k}.png').touch()
            plan = dict(route='Moon_2', photos=[10, 15, 20, 25, 22, 17, 12], out=4, allowed=[False]*5+[True]*2)
            (root/'loop_closure_v1/stage1b').mkdir(parents=True)
            (root/'loop_closure_v1/stage1b/drives.json').write_text(json.dumps([plan]))
            with mock.patch.multiple(record_drives, RESULTS=root, LUSNAR=root/'lusnar', OWN=root/'own', EARLIER=root/'earlier'), \
                    mock.patch('tools.relief_run.LUSNAR', root/'lusnar'):
                r = Route('Back_0')
                self.assertEqual([f[1].name for f in r.files], [f'{1000+k}.png' for k in plan['photos']])
                self.assertEqual((r.count, r.name, r.road, r.times), (7, 'Back_0', False, list(range(7))))
                self.assertEqual(r.motion(1), root/'earlier/Moon_2/000003.npz')  # photo 15 is key photo 3 of the whole route
                self.assertEqual(r.motion(3), root/'earlier/Moon_2/000005.npz')
                self.assertEqual(r.motion(4), root/'own/Back_0/000004.npz')
                self.assertEqual(r.features(3), record_drives.NEW/'Back_0/000003.npz')


class PickedPhotoTests(unittest.TestCase):
    """A drive whose key photos the rule picks among all photos."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        rng = np.random.default_rng(3)
        ground = cv.GaussianBlur(rng.uniform(0, 255, (400, 1600)).astype(np.float32), (0, 0), 1.2)
        ground = cv.normalize(ground, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
        for n in range(24):  # a flat wall almost 5 m away. The camera moves 40 px to the right per photo, and stands still for a while
            x = 40*min(n, max(12, n-6))
            for side, off in (('image0', 0), ('image1', 38)):  # px between the two cameras of a pair
                (root/'lusnar/Moon_2'/side/'color').mkdir(parents=True, exist_ok=True)
                cv.imwrite(str(root/'lusnar/Moon_2'/side/'color'/f'{1000+n}.png'), ground[:, 100+x+off:100+x+off+640])
        for patch in (mock.patch.multiple(record_drives, RESULTS=root, LUSNAR=root/'lusnar', EARLIER=root/'earlier', PICKED=root/'picked', KEEP=7),
                      mock.patch('tools.relief_run.LUSNAR', root/'lusnar')):
            patch.start()
            self.addCleanup(patch.stop)
        self.camera = 610.17784, (319.5, 199.5), .31

    def picked(self):
        r = Route('Moon_2_rule')
        r.camera = self.camera
        return r

    def test_the_rule_picks_among_all_photos_and_goes_on_after_a_stop(self):
        whole = Route.photo
        with mock.patch.object(record_drives, 'Route', lambda name: self.picked()), mock.patch('builtins.print'):
            with mock.patch.object(Route, 'photo', lambda r, k: 1/0 if k == 17 else whole(r, k)), self.assertRaises(ZeroDivisionError):
                record_drives.choose('Moon_2_rule')
            record_drives.choose('Moon_2_rule')
        with np.load(self.root/'picked/Moon_2_rule.npz') as z:
            keys, motions, shares = z['keys'].tolist(), z['motions'], z['shares']
        self.assertEqual((keys[0], len(motions), len(shares)), (0, 24, 24))
        self.assertEqual(len(keys), 2)  # the second when half of the first one is out of sight
        self.assertFalse(set(range(13, 19)) & set(keys))  # standing still
        key = [max(k for k in keys if k <= n) for n in range(24)]
        x = [40*min(n, max(12, n-6)) for n in range(24)]
        for n in range(24):
            self.assertAlmostEqual(motions[n][0, 3], (x[n]-x[key[n]])*.31/38, delta=.001)
        r = Route('Moon_2_rule')
        self.assertAlmostEqual(r.followed(1)[0, 3], (x[keys[1]]-x[0])*.31/38, delta=.001)  # where ASIFT finds no motion
        self.assertEqual((r.count, r.times), (len(keys), [1000+n for n in keys]))
        right = cv.imread(str(self.root/f'lusnar/Moon_2/image0/color/{1000+keys[1]}.png'), 0)
        np.testing.assert_array_equal(r.photo(1)[0], right)
        r.motion(1).parent.mkdir(parents=True)
        np.savez(r.motion(1), used7=np.arange(12.).reshape(2, 6))
        record_drives._opened.cache_clear()
        self.addCleanup(record_drives._opened.cache_clear)
        picked, every = (record_drives.Source('Moon_2_rule', 7, x) for x in (None, np.arange(24)))  # what the further looks see, of key photos and of all photos
        np.testing.assert_array_equal(every.photo(keys[1])[0], right)
        np.testing.assert_array_equal(picked.photo(1)[0], right)
        for n in range(24):
            np.testing.assert_array_equal(every.points(n), picked.points(keys.index(n)) if n in keys else np.zeros((0, 2)))
        self.assertEqual([len(picked.points(k)) for k in (0, 1)], [2, 2])
        some = record_drives.Source('Moon_2_rule', 7, np.array([0, keys[1], 23]))  # only these photos count
        np.testing.assert_array_equal(some.photo(1)[0], right)
        np.testing.assert_array_equal(some.points(1), picked.points(1))

    def test_the_patches_start_from_the_last_step_as_in_the_pipeline(self):
        (self.root/'picked').mkdir()
        np.savez(self.root/'picked/Moon_2_rule.npz', keys=[0, 4, 8], enough=record_drives.ENOUGH)
        r, steps, Follower = self.picked(), [], record_drives.Follower
        with mock.patch.object(record_drives, 'Follower', lambda camera, view, photo, step=None: steps.append(step) or Follower(camera, view, photo, step)):
            motion = r.followed(2)
        self.assertIsNone(steps[0])
        self.assertAlmostEqual(steps[1][0, 3], 40*.31/38, delta=.001)
        self.assertAlmostEqual(motion[0, 3], 160*.31/38, delta=.001)

    def test_a_drive_that_is_lost_at_its_first_step_is_kept_as_lost(self):
        photos, nothing, file = Route('Moon_2'), self.root/'nothing.npz', self.root/'drives/Moon_2_7.npz'
        np.savez(nothing, used42=0)
        with mock.patch('builtins.print'):
            record_drives.drive(SimpleNamespace(count=3, camera=self.camera, keys=None, photo=photos.photo, motion=lambda k: nothing), file, 7)
        with np.load(file) as z:
            self.assertEqual((int(z['lost']), len(z['path']), 'own' in z.files), (1, 1, False))
        from tools import solve_drives
        with self.assertRaisesRegex(SystemExit, 'lost its path'):  # it is not solved as if it were whole
            solve_drives.main(self.root/'out', self.root/'drives', 'none', 'Moon_2', 7)

    def test_what_is_known_from_earlier_studies_is_used_again(self):
        """Only on the road. On the Moon the points of earlier studies were computed with the middle of the photo half a pixel off."""
        self.assertEqual(Route('Moon_2').features(3), record_drives.NEW/'Moon_2/000003.npz')
        (self.root/'picked').mkdir()
        np.savez(self.root/'picked/Moon_2_rule.npz', keys=[0, 3, 5, 10, 14, 19], enough=record_drives.ENOUGH)
        r = Route('Moon_2_rule')
        self.assertEqual([r.features(k) for k in range(6)], [self.root/f'picked/features/Moon_2/{n:06}.npz' for n in (0, 3, 5, 10, 14, 19)])
        with mock.patch.object(Route, 'open', lambda r, name: vars(r).update(name=name, road=True, times=list(range(20)))):
            np.savez(self.root/'picked/KITTI_06_rule.npz', keys=[0, 4, 15], enough=record_drives.ENOUGH)
            self.assertEqual(Route('KITTI_06_rule').features(2), Route('KITTI_06').features(15))
        self.assertEqual(r.motion(5), self.root/'picked/motions/Moon_2/000014_000019.npz')
        np.savez(self.root/'picked/Moon_2_rule.npz', keys=[0, 3], enough=.9)
        with self.assertRaises(SystemExit):
            Route('Moon_2_rule')


class BentPhotoTests(unittest.TestCase):
    def test_sizes(self):
        q = np.array([[511.5, 511.5], [1023., 511.5], [511.5, 0.]])
        np.testing.assert_allclose(planted('lens', False, q, CAMERA)-q, [[0, 0], [2, 0], [0, -2]], atol=1e-9)
        turned = planted('turned', True, q, CAMERA)-q
        self.assertAlmostEqual(turned[0, 0], 610.17784*np.tan(np.radians(.1)), places=6)
        self.assertAlmostEqual(turned[0, 1], 0)
        np.testing.assert_array_equal(planted('turned', False, q, CAMERA), q)

    def test_a_dot_moves_to_where_the_wrong_camera_sees_it(self):
        photo, dots = np.zeros((1024, 1024), np.uint8), [(200, 300), (800, 700), (500, 950)]
        for x, y in dots:
            cv.circle(photo, (x, y), 6, 255, -1, cv.LINE_AA)
        for kind in ('turned', 'lens'):
            bent = cv.remap(photo, bending(kind, True, (1024, 1024), CAMERA), None, cv.INTER_LANCZOS4)
            for x, y in dots:
                part = bent[y-15:y+16, x-15:x+16].astype(float)
                at = np.array([(part.sum(0)*np.arange(-15, 16)).sum(), (part.sum(1)*np.arange(-15, 16)).sum()])/part.sum()+(x, y)
                np.testing.assert_allclose(at, planted(kind, True, np.array([[x, y]], float), CAMERA)[0], atol=.02)


if __name__ == '__main__':
    unittest.main()
