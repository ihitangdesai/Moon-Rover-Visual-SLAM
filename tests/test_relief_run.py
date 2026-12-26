import json
import pickle
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import tools.relief_run as run
from tests.test_relief import CAMERA, drive
from tools.live_view import true_path


class Stop(Exception):
    pass


class ReliefRunTests(unittest.TestCase):
    def test_unseen_routes_stay_closed(self):
        with TemporaryDirectory() as out:
            for name in ('Moon_6', 'Moon_7', 'Moon_8', 'Moon_9', 'KITTI_00', 'KITTI_07', 'KITTI_10'):
                with self.assertRaises(SystemExit):
                    run.allowed(out, name)
            run.allowed(out, 'Moon_5')
            frozen = Path(out)/'frozen.json'
            frozen.write_text(json.dumps(dict(code=run.code(), opens=['Moon_6', 'Moon_7', 'Moon_8', 'KITTI_10'])))
            run.allowed(out, 'Moon_6')
            for name in ('Moon_8', 'KITTI_10', 'KITTI_07'):
                with self.assertRaises(SystemExit):
                    run.allowed(out, name)
            frozen.write_text(json.dumps(dict(code='another', opens=['Moon_6'])))
            with self.assertRaises(SystemExit):
                run.allowed(out, 'Moon_6')

    def test_photos_are_read_whole_or_not_at_all(self):
        with TemporaryDirectory() as folder, patch.object(run.time, 'sleep') as wait:
            file, photo = Path(folder)/'photo.png', np.random.default_rng(0).integers(0, 255, (40, 60), np.uint8)
            run.cv.imwrite(str(file), photo)
            whole, short = file.read_bytes(), OSError(12, 'Cannot allocate memory')
            with patch.object(Path, 'read_bytes', side_effect=[short, short, whole]):
                np.testing.assert_array_equal(run.read(file), photo)
            self.assertEqual(wait.call_count, 2)
            with patch.object(Path, 'read_bytes', side_effect=short), self.assertRaises(OSError):
                run.read(file, 3)
            for part in (b'', whole[:len(whole)//2]):
                file.write_bytes(part)
                with self.assertRaises(ValueError):
                    run.read(str(file))
            wait.reset_mock()
            with self.assertRaises(FileNotFoundError):
                run.read(Path(folder)/'none.png')
            wait.assert_not_called()

    def test_the_live_page_does_not_know_a_drive_of_the_final_test(self):
        """Under its own name the page would look up the true path and show the error during the run."""
        photo, names = np.zeros((20, 30), np.uint8), []
        route = lambda **more: SimpleNamespace(photo=lambda k: (photo, photo), road=True, count=9, camera=CAMERA, name='KITTI_07_rule', route='KITTI_07', **more)
        with patch.object(run, 'LiveView', lambda vo, seen, name, *a, **kw: names.append(name)):
            for r in (route(keys=[0, 1], last=True), route(keys=None, last=True), route(keys=[0, 1], last=False), route(keys=None)):
                run.Shown(r, 0)
        self.assertEqual(names, ['Final_test', 'Final_test', 'KITTI_07', 'KITTI_07_rule'])
        self.assertIsNone(true_path('Final_test'))

    def test_freeze_needs_a_passed_report_of_the_same_code(self):
        with TemporaryDirectory() as out:
            file = Path(out)/'report_used.json'
            for found in (dict(marks=dict(a=True, b=False), code=run.code()), dict(marks=dict(a=True), code='another')):
                file.write_text(json.dumps(found))
                with self.assertRaises(SystemExit):
                    run.freeze(out)
            self.assertFalse((Path(out)/'frozen.json').exists())

    def test_marks(self):
        old, new = [.4, .42, .38, .41, .39], [.05, .06, .05, .07, .06]
        rows = {n: (old, new) for n in run.MOON+run.OTHER}
        rows |= {n: ([7., 7.5, 7.2, 7.1, 7.4], [7.1, 7.6, 7.3, 7.2, 7.5]) for n in run.ROAD}
        failed = lambda part, **change: [k for k, ok in run.judge({**rows, **change}, part).items() if not ok]
        self.assertEqual(failed('used'), [])
        self.assertEqual(failed('used', Moon_5=(old, [.3]*5)), ['moon_5_half'])
        self.assertEqual(failed('used', Moon_1=(old, [.6]*5)), ['moon_none_worse'])
        self.assertEqual(failed('used', **{n: (old, [.25]*5) for n in run.MOON}), ['moon_half'])
        self.assertEqual(failed('used', KITTI_05=(rows['KITTI_05'][0], [9.]*5)), ['road_not_worse'])
        self.assertEqual(failed('used', Moon_2=(old, new[:4]+[None])), ['no_lost_step'])
        final = {n: (old, new) for n in run.FINAL}
        self.assertEqual([k for k, ok in run.judge(final, 'final').items() if not ok], [])
        final['Moon_6'] = old[:3]+[None]*2, new  # the present method may lose its way too
        self.assertEqual([k for k, ok in run.judge(final, 'final').items() if not ok], [])
        final['Moon_7'] = old, [None]*5
        self.assertEqual([k for k, ok in run.judge(final, 'final').items() if not ok], ['no_lost_step', 'moon_half', 'moon_none_worse'])

    def test_the_pipeline_is_compared_with_the_stored_path(self):
        turn, step = np.eye(4), np.eye(4)
        turn[:2, :2], step[2, 3] = [[.999, -.0447102], [.0447102, .999]], .2
        turn[:3, :3] = np.linalg.qr(turn[:3, :3])[0]*np.sign(np.diag(np.linalg.qr(turn[:3, :3])[1]))
        T = [step @ turn]*20
        given = [np.eye(4)]
        for k in range(0, 20, run.STEP):
            given.append(given[-1] @ np.linalg.multi_dot(T[k:k+run.STEP]))
        with TemporaryDirectory() as tmp:
            out, made = Path(tmp), Path(tmp)/'made'
            (out/'new').mkdir()
            made.mkdir()
            np.savez(out/'new/Moon_5_42.npz', given=np.array(given))

            def write(T, **note):
                (made/'settings.json').write_text(json.dumps(dict(name='Moon_5', seed=42, **note)))
                (made/'poses.jsonl').write_text(''.join(json.dumps(dict(id=k+1, state='TRACKING', kept=0, T=t.tolist()))+'\n' for k, t in enumerate(T)))
            write(T, relief=True)
            run.check(out, made)
            write(T[:13], relief=True)  # a part of the drive
            run.check(out, made)
            other = [t.copy() for t in T]
            other[7][0, 3] += 1e-5
            for wrong in (dict(T=other, relief=True), dict(T=T)):
                write(**wrong)
                with self.assertRaises(SystemExit):
                    run.check(out, made)

    def test_a_stopped_drive_continues_to_the_same_path(self):
        _, photos, motions, used = drive()
        with TemporaryDirectory() as out:
            out, seen = Path(out), []
            for k in range(1, 8):
                np.savez(out/f'{k}.npz', T42=motions[k], used42=used[k], refined42=True, code=run.code())

            def photo(k):
                seen.append(k)
                if k == stop:
                    raise Stop
                return photos[k]
            r = SimpleNamespace(count=8, camera=CAMERA, photo=photo, motion=lambda k: out/f'{k}.npz')
            stop = None
            run.drive(r, out/'one.npz', 42)
            with patch.object(run, 'KEEP', 3):
                stop = 5
                with self.assertRaises(Stop):
                    run.drive(r, out/'two.npz', 42)
                self.assertEqual(len(pickle.loads((out/'two.pkl').read_bytes())[2]), 4)
                with patch.object(run, 'code', lambda: 'another'), self.assertRaises(SystemExit):
                    run.drive(r, out/'two.npz', 42)
                stop, seen[:] = None, []
                run.drive(r, out/'two.npz', 42)
            self.assertEqual(seen, [4, 5, 6, 7])
            with np.load(out/'one.npz') as a, np.load(out/'two.npz') as b:
                np.testing.assert_array_equal(a['given'], b['given'])
                np.testing.assert_array_equal(a['final'], b['final'])
                self.assertEqual((len(a['given']), int(a['lost']), str(b['code'])), (8, 0, run.code()))
            self.assertFalse((out/'two.pkl').exists())
            np.savez(out/'6.npz', lost42='No valid PnP motion', code=run.code())
            run.drive(r, out/'three.npz', 42)
            with np.load(out/'three.npz') as c:
                self.assertEqual((len(c['given']), int(c['lost'])), (6, 6))
            np.savez(out/'1.npz', lost42='No valid PnP motion', code=run.code())  # lost at once: the notes stay a table
            run.drive(r, out/'four.npz', 42)
            with np.load(out/'four.npz') as c:
                self.assertEqual((c['notes'].shape, int(c['lost'])), ((0, 5), 1))
            for old in (dict(code='another'), {}):  # motions of other code are refused, not replaced
                np.savez(out/'1.npz', T42=motions[1], used42=used[1], **old)
                before = (out/'1.npz').read_bytes()
                with self.assertRaises(SystemExit):
                    run.drive(r, out/'five.npz', 42)
                with patch.object(run, 'Route', lambda *a: r), self.assertRaises(SystemExit):
                    run.motions(out, 'Moon_2', 1, 1)
                self.assertEqual((out/'1.npz').read_bytes(), before)
                self.assertFalse((out/'five.npz').exists())

    def test_the_fingerprint_covers_cameras_and_settings(self):
        read, now = Path.read_bytes, run.code()
        for name in ('lunar_run.py', 'loop_features.py', 'drift_arms.py', 'relief_run.py', 'relief.py'):
            with patch.object(Path, 'read_bytes', lambda p: read(p)+(b'#' if p.name == name else b'')):
                self.assertNotEqual(run.code(), now, name)

    def test_no_true_path_is_opened_before_all_paths_are_there(self):
        P, opened = np.tile(np.eye(4), (30, 1, 1)), []
        P[:, 2, 3] = np.arange(30)

        class Fake:
            count = 30

            def __init__(self, out, name):
                self.name = name

            def present(self, seed):
                return P

            def truth(self):
                opened.append(self.name)
                return P
        with TemporaryDirectory() as out, patch.object(run, 'Route', Fake):
            out = Path(out)
            (out/'new').mkdir()

            def write(name, s, lost=0):
                n = 1 if lost else 30
                np.savez(out/f'new/{name}_{s}.npz', given=P[:n], notes=np.ones((n-1, 5), int), seconds=np.ones(n), lost=lost, code=run.code())
            for s in run.SEEDS:
                write('Moon_6', s)
            with self.assertRaises(FileNotFoundError):
                run.report(out, 'final')
            self.assertEqual(opened, [])
            for s in run.SEEDS:
                write('Moon_7', s, lost=int(s == 42))  # lost at the first motion: a failed mark, not a crash
            run.report(out, 'final')
            self.assertEqual(opened, ['Moon_6', 'Moon_7'])
            self.assertFalse(json.loads((out/'report_final.json').read_text())['marks']['no_lost_step'])


if __name__ == '__main__':
    unittest.main()
