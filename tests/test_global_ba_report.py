import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from tools import global_ba_report
from tools.global_ba_report import (
    at_photos, clearly, errors, false_loops, false_steps, filled, found_again, judge_camera, judge_final, judge_first, judge_keys, judge_returns, judge_steps, judge_whole, loop_errors,
    places, report_final, report_first, report_keys, report_loops, turned, worse)


def path(count=60, seed=0):
    rng, P = np.random.default_rng(seed), [np.eye(4)]
    for _ in range(count-1):
        D = np.eye(4)
        D[:3, :3] = Rotation.from_rotvec(rng.normal(0, .01, 3)).as_matrix()
        D[:3, 3] = rng.normal([0, 0, 1], .01)
        P.append(P[-1] @ D)
    return np.array(P)


class StepTests(unittest.TestCase):
    def test_one_false_step_is_found_and_later_ones_are_not_blamed(self):
        T, P = path(), path()
        M = np.eye(4)
        M[2, 3] = .3
        P[21:] = P[20] @ M @ np.linalg.inv(P[20]) @ P[21:]
        self.assertEqual(false_steps(P, T), {20: .3})
        self.assertEqual(false_steps(T, T), {})

    def test_steps_in_a_filled_gap_of_the_reference_do_not_count(self):
        T = path()
        D = np.eye(4)
        D[2, 3] = 1.
        for k in range(31, 40):
            T[k] = T[k-1] @ D
        self.assertEqual(np.flatnonzero(filled(T)).tolist(), list(range(30, 39)))
        P = path()
        P[35:, 2, 3] += .5
        self.assertEqual(false_steps(P, T), {})

    def test_the_turn_between_two_photos(self):
        T, P = path(), path()
        M = np.eye(4)
        M[:3, :3] = Rotation.from_euler('y', 2, degrees=True).as_matrix()
        P[30:] = P[29] @ M @ np.linalg.inv(P[29]) @ P[30:]
        self.assertAlmostEqual(turned(P, T, 20, 40), 2, places=6)
        self.assertAlmostEqual(turned(P, T, 31, 40), 0, places=6)

    def test_marks(self):
        good = lambda *a: all(judge_steps(*a).values())
        self.assertTrue(good('KITTI_05', {5: .3}, {}, (1.2, .6)))
        self.assertFalse(good('KITTI_05', {5: .3}, {5: .2}, (1.2, .1)))
        self.assertFalse(good('KITTI_05', {5: .3}, {}, (1.2, .7)))
        self.assertTrue(good('KITTI_05', {}, {}, (.2, .3)))  # too small to count
        self.assertFalse(good('KITTI_06', {5: .3}, {5: .2}, None))
        self.assertTrue(good('KITTI_06', {5: .3, 9: .4}, {5: .2}, None))
        self.assertTrue(good('KITTI_06', {}, {}, None))
        self.assertFalse(good('KITTI_00', {}, {7: .2}, None))


class ReturnTests(unittest.TestCase):
    def test_errors(self):
        T, E = path(), np.eye(4)
        E[:3, :3], E[:3, 3] = Rotation.from_euler('y', 30, degrees=True).as_matrix(), (5, 1, -2)
        moved = errors(E @ T, T, 0)  # the same path elsewhere
        self.assertTrue(all(v < 1e-9 for v in moved.values()))
        P = T.copy()
        P[:, 0, 3] += np.linspace(0, 1, 60)
        found = errors(P, T, 0)
        self.assertAlmostEqual(found['end'], 1, places=9)
        self.assertAlmostEqual(found['laid'], np.sqrt(np.mean(np.linspace(0, 1, 60)**2)), places=9)
        self.assertLess(found['fit'], .1*found['laid'])  # nearly a turn of the whole path, which the fit takes out
        self.assertAlmostEqual(found['short'], 30/59, delta=.02)
        self.assertAlmostEqual(errors(P, T, 59)['end'], 0)

    def test_a_truth_that_knows_places_but_not_directions(self):
        """As the marker in the laboratory: turned on the camera by 4 degrees, and a step of noise in its direction at the first photo."""
        T = path(400, 5)
        T[:, :3, 3] *= .1
        turned, true = np.eye(4), T.copy()
        turned[:3, :3] = Rotation.from_euler('x', 4, degrees=True).as_matrix()
        true = true @ turned
        P = T.copy()
        P[:, :3, 3] *= 1.01  # the path itself is off by 1%
        way = np.linalg.norm(np.diff(T[::15, :3, 3], axis=0), axis=1).sum()
        self.assertGreater(way, 10)
        one, some, right = errors(P, true, 0), errors(P, true, 0, 5.), errors(P, T, 0)
        self.assertGreater(one['laid'], 3*right['laid'])
        self.assertLess(some['laid'], 1.2*right['laid'])
        self.assertLess(some['end'], 1.5*right['end'])
        self.assertAlmostEqual(some['fit'], one['fit'], 9)
        whole = errors(P, true, 0, 1000.)  # longer than the drive: the best fit of all places
        self.assertAlmostEqual(whole['laid'], whole['fit'], 9)
        later = errors(P, true, 200, 2.)
        self.assertLess(later['laid'], 1.5*errors(P, T, 200)['laid'])

    def test_loops_against_the_truth(self):
        T, pairs, right = path(), np.array([[50, 3], [52, 5]]), []
        for new, old in pairs:
            right.append(np.linalg.inv(T[old]) @ T[new])
        right[1][:3, 3] += (0, .6, 0)
        off = loop_errors(pairs, right, T)
        np.testing.assert_allclose(off[:, 0], [0, .6], atol=1e-9)
        self.assertEqual((false_loops(off, 'Moon_5').tolist(), false_loops(off, 'KITTI_05').tolist()), ([False, True], [False, False]))
        self.assertEqual(loop_errors(np.zeros((0, 2), int), np.zeros((0, 4, 4)), T).shape, (0, 2))

    def test_places(self):
        way = np.arange(200.)
        found = places([(100, 5), (103, 7), (120, 9), (160, 40)])
        self.assertEqual([[n for n, _ in p] for p in found], [[100, 103, 120], [160]])
        self.assertTrue(found_again(found[0], [(128, 15)], way))
        self.assertFalse(found_again(found[0], [(131, 9)], way))  # too late
        self.assertFalse(found_again(found[0], [(110, 30)], way))  # another old place
        self.assertFalse(found_again(found[1], [], way))

    def test_worse(self):
        self.assertFalse(worse([1., 1.1, .9], [1.15, 1.2, 1.1]))
        self.assertTrue(worse([1., 1.1, .9], [1.3, 1.31, 1.29]))

    def rows(self, **change):
        one = dict(fit=1., laid=2., end=1., false=0, late=True, loops=4)
        row = dict(one=dict(one, **change), today=one, missed=[])
        return {name: [row, row] for name in ('KITTI_00', 'KITTI_05')}

    def test_marks(self):
        self.assertTrue(all(judge_returns(self.rows()).values()))
        for change in (dict(false=1), dict(end=1.1), dict(late=False), dict(fit=1.1), dict(laid=2.1)):
            self.assertFalse(all(judge_returns(self.rows(**change)).values()), change)
        rows = self.rows()
        rows['KITTI_05'][0] = dict(rows['KITTI_05'][0], missed=[(1, 2)])
        self.assertFalse(all(judge_returns(rows).values()))
        moon = lambda found: {'Moon_5': [dict(one=dict(fit=1, laid=1, end=1, false=0, late=False, loops=n), today=dict(fit=1, laid=1), missed=[]) for n in found]}
        self.assertTrue(all(judge_returns(moon((4, 3, 0, 3, 4))).values()))
        self.assertFalse(all(judge_returns(moon((4, 0, 0, 3, 4))).values()))


class WholeTests(unittest.TestCase):
    NAMES = 'KITTI_00', 'KITTI_05', 'KITTI_06', 'Moon_5', 'Moon_2_open', 'Moon_3_open', 'Moon_4_open', 'Moon_5_open'

    def rows(self, only=None, change=(.1, 1.), best=None, **after):
        error = dict(fit=1., laid=1., short=1.)
        good = dict(before=error, after=dict(error, fit=.9, laid=.9), best=dict(error, fit=.7, laid=.7), change=(.1, 1.))
        other = dict(good, after=dict(good['after'], **after), best=dict(good['best'], **(best or {})), change=change)
        return {n: [other if only in (None, n) else good]*2 for n in self.NAMES}

    def test_marks(self):
        self.assertTrue(all(judge_whole(self.rows()).values()))
        for case in (dict(best=dict(fit=.8)), dict(best=dict(laid=.8)), dict(fit=.96), dict(laid=.96), dict(short=1.06), dict(change=(.31, 1.)), dict(change=(.1, 3.1)),
                     dict(only='Moon_2_open', fit=1.1), dict(only='Moon_5', laid=.95)):
            self.assertFalse(all(judge_whole(self.rows(**case)).values()), case)
        self.assertTrue(all(judge_whole(self.rows(only='KITTI_00', best=dict(fit=.8))).values()))  # one road less, the mean still 25%

    def test_roads_are_judged_by_their_mean(self):
        rows = self.rows()
        rows['KITTI_06'] = [dict(before=dict(fit=1., laid=1., short=1.), after=dict(fit=.99, laid=.99, short=1.), best=dict(fit=.99, laid=.99, short=1.), change=(0, 0))]*2
        self.assertFalse(judge_whole(rows)['roads with the camera check at least 25% lower after the fit'])


class CameraTests(unittest.TestCase):
    def rows(self, **change):
        row = lambda after, best, used: [dict(after=dict(fit=after, laid=after), best=dict(fit=best, laid=best), used=used)]*2
        rows = {'KITTI_00': row(1., 1.1, True), 'KITTI_05': row(1., .6, True), 'KITTI_06': row(1., .4, True), 'Moon_2_open': row(.03, .03, False),
                'Moon_5_open': row(.05, .05, False), 'Moon_5': row(.05, .05, False), 'Back_0': row(.02, .02, False)}
        rows.update({f'{n}_{k}_open': row(3., .05, True) for n in ('Moon_2', 'Moon_5') for k in ('turned', 'lens')})
        return {**rows, **{k: row(*v) for k, v in change.items()}}

    def test_marks(self):
        self.assertTrue(all(judge_camera(self.rows()).values()))
        for name, row in dict(KITTI_00=(1., 1.2, True), KITTI_05=(1., 1.1, True), Back_0=(.02, .02, True), Moon_2_open=(.03, .03, True), Moon_5_lens_open=(3., .08, True)).items():
            self.assertFalse(all(judge_camera(self.rows(**{name: row})).values()), name)
        self.assertNotIn('Moon_2_lens_open left alone', judge_camera(self.rows()))

    def test_fresh_drives_have_marks_of_their_own(self):
        clean = {f'Moon_{k}_open': (.04, .04, False) for k in (3, 4)}
        bent = {f'Moon_{k}_{kind}_open': (3., .05, True) for k in (3, 4) for kind in ('turned', 'lens')}
        before, now = judge_camera(self.rows(**clean)), judge_camera(self.rows(**clean, **bent))
        self.assertEqual({k: now[k] for k in before}, before)
        self.assertEqual((len(now)-len(before), all(now.values())), (4, True))
        worse = judge_camera(self.rows(**clean, **{**bent, 'Moon_4_lens_open': (3., .08, True)}))
        self.assertEqual([k for k, good in worse.items() if not good], ['lens, fresh drives: at most 1.5 times the clean error after the fit', 'lens, fresh drives: at most 1.5 times the clean error from the first photo'])


class KeyTests(unittest.TestCase):
    """Stage 5: key photos of the rule against today's."""

    def test_every_photo_gets_its_pose_from_the_key_photo_before_it(self):
        T, keys = path(23), np.array([0, 4, 5, 13])
        before = [max(k for k in keys if k <= n) for n in range(23)]
        motions = np.linalg.inv(T[before]) @ T
        np.testing.assert_allclose(at_photos(T[keys], keys, motions, 1), T, atol=1e-12)
        np.testing.assert_allclose(at_photos(T[keys], keys, motions, 5), T[::5], atol=1e-12)

    def test_marks(self):
        row = lambda today, rule, false=0: dict(today=dict(fit=today, laid=2*today), rule=dict(fit=rule, laid=2*rule), false=false)
        same = [row(1+.01*k, 1.01+.01*k) for k in range(5)]
        self.assertTrue(all(judge_keys({'KITTI_06': same}).values()))
        self.assertFalse(judge_keys({'KITTI_06': [row(1+.01*k, 1.1+.01*k) for k in range(5)]})['KITTI_06 not worse'])
        self.assertFalse(judge_keys({'KITTI_06': same[:4]+[row(1, 1, 1)]})['no false loop'])

    def test_when_the_first_seed_ends_the_stage(self):
        today = [1., 1.02, .98, 1.01, .99]
        self.assertEqual([clearly(today, x) for x in (.5, 1.1, 1.19, 1.21)], [False, False, False, True])
        self.assertEqual([clearly([1., 1.4, .6, 1.2, .8], x) for x in (1.3, 1.6, 1.7)], [False, False, True])  # seeds that differ much
        row = lambda fit, laid, false=0: dict(today=[dict(fit=x, laid=3*x) for x in today], rule=dict(fit=fit, laid=laid), false=false)
        self.assertEqual(judge_first(dict(a=row(1.1, 3.3), b_open=row(.5, 1.))), [])
        self.assertEqual(judge_first(dict(a=row(1.1, 3.3, 2), b_open=row(.5, 4.))), ['a: 2 false loops', 'b_open: 33% worse from the start'])

    def test_reports_from_files(self):
        T, keys = path(60, 3), np.array([0, 7, 20, 41])
        motions = np.linalg.inv(T[[max(k for k in keys if k <= n) for n in range(60)]]) @ T
        long = lambda X, by: np.array([np.block([[x[:3, :3], by*x[:3, 3:]], [np.zeros((1, 3)), np.ones((1, 1))]]) for x in X])

        class Route:
            road = True

            def __init__(self, name):
                self.rule, self.picked = name.endswith('_rule'), folder/'picked.npz'

            def truth(self):
                return T[keys] if self.rule else T

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(global_ba_report, 'Route', Route):
            folder = Path(folder)
            np.savez(folder/'picked.npz', keys=keys, motions=motions)
            for d in ('today/whole', 'rule/whole', 'rule/loops'):
                (folder/d).mkdir(parents=True)
            save = lambda file, P, used: np.savez(file, path=long(P, 1.5) if used else P, bent=P if used else long(P, 1.5), used=used, loops=3, seconds=5.)
            for k, seed in enumerate((42, 7)):
                for end in ('', '_open'):
                    save(folder/f'today/whole/KITTI_06_{seed}{end}.npz', long(T, 1.01+.001*k), bool(end))
                    save(folder/f'rule/whole/KITTI_06_rule_{seed}{end}.npz', long(T[keys], 1.005), not end)
                np.savez(folder/f'rule/loops/one_KITTI_06_rule_{seed}.npz', pairs=[(3, 0)], motions=np.linalg.inv(T[:1]) @ T[keys][3:])
            said, given = StringIO(), dict(names=('KITTI_06', 'KITTI_06_open'), seeds=(42, 7))
            with redirect_stdout(said), mock.patch.object(global_ba_report, 'KEYS', ('KITTI_06', 'KITTI_06_open')):
                report_keys(folder/'rule', folder/'today', **given)
                judged = json.loads((folder/'rule/report_keys.json').read_text())
                self.assertEqual((judged['passed'], len(judged['marks'])), (True, 3))
                self.assertEqual({k: judged['drives']['KITTI_06'][1][k] for k in ('seed', 'false', 'keys', 'loops', 'used')}, dict(seed=7, false=0, keys=[60, 4], loops=[3, 3], used=[False, True]))
                self.assertLess(judged['drives']['KITTI_06'][1]['rule']['fit'], judged['drives']['KITTI_06'][1]['today']['fit'])
                self.assertTrue(report_first(folder/'rule', folder/'today', '7', **given) and report_loops(folder/'rule', '42', '7'))
                self.assertNotIn('drives', json.loads((folder/'rule/report_first.json').read_text()))  # no errors before the end
                save(folder/'rule/whole/KITTI_06_rule_7_open.npz', long(T[keys], 1.05), False)
                self.assertFalse(report_first(folder/'rule', folder/'today', 7, **given))
                with np.load(folder/'rule/whole/KITTI_06_rule_7_open.npz') as z:
                    np.savez(folder/'rule/whole/KITTI_06_rule_7_open.npz', **z, all=T)  # with all photos at the end, their own poses count
                self.assertTrue(report_first(folder/'rule', folder/'today', 7, **given))
                np.savez(folder/'rule/loops/one_KITTI_06_rule_7.npz', pairs=[(3, 0)], motions=np.linalg.inv(T[:1]) @ long(T[keys][3:], 1.2))
                self.assertFalse(report_loops(folder/'rule', 42, 7))
            self.assertIn('worse from the start', said.getvalue())
            self.assertIn('false loops: KITTI_06 7', said.getvalue())


class FinalTests(unittest.TestCase):
    """Stage 6: the closed drives against today's loop closure."""

    def test_marks_on_a_road(self):
        def marks(**change):
            v = [dict(whole=True, driven=dict(fit=3., laid=6.), today=dict(fit=1., laid=2.), new=dict(fit=.5, laid=1.5), loops=3, false=0) for _ in range(5)]
            for k, row in change.items():
                v[int(k[1:])].update(row)
            return [k for k, good in judge_final(dict(KITTI_07=v)).items() if not good]
        self.assertEqual(marks(), [])
        self.assertEqual(marks(s0=dict(loops=0)), [])
        self.assertEqual(marks(s0=dict(loops=0), s1=dict(loops=0)), ['KITTI_07: a true loop in at least four seeds'])
        self.assertEqual(marks(s0=dict(loops=0), s1=dict(loops=1, false=1)), ['KITTI_07: no false loop', 'KITTI_07: a true loop in at least four seeds'])
        self.assertEqual(marks(s2=dict(new=dict(fit=3.6, laid=1.5))), ["KITTI_07: lower error than today's loop closure after the fit"])
        self.assertEqual(marks(s2=dict(new=dict(fit=.5, laid=4.1))), ["KITTI_07: lower error than today's loop closure from the start"])
        self.assertEqual(len(marks(s4=dict(whole=False))), 3)  # a lost drive meets no mark, but four seeds have a true loop
        gone = dict(driven=None, today=None)
        self.assertEqual(marks(s4=gone), [])  # today's program got lost there, so the other four are compared
        self.assertEqual(marks(s3=dict(today=dict(fit=.1, laid=2.)), **{f's{k}': gone for k in (0, 1, 2, 4)}), ["KITTI_07: lower error than today's loop closure after the fit"])
        self.assertEqual(marks(**{f's{k}': gone for k in range(5)}), [])

    def test_marks_in_the_laboratory(self):
        row = lambda fit, laid, driven=1.: dict(whole=True, driven=dict(fit=driven, laid=driven), today=dict(fit=1., laid=1.), new=dict(fit=fit, laid=laid), loops=0, false=0)
        failed = lambda *v: [k for k, good in judge_final(dict(Lab_2=list(v))).items() if not good]
        good, better = row(.9, .9), ['Lab_2: lower error than without global BA, after the fit and from the start, in at least four seeds']
        self.assertEqual(failed(good, good, good, good, row(1.1, 1.1)), [])
        self.assertEqual(failed(good, good, good, row(.9, 1.1), row(1.1, .9)), better)  # the same four seeds in both
        self.assertEqual(failed(good, good, good, *[row(.9, .9, driven=.8)]*2), better)  # today's loops made the driven path worse
        self.assertEqual(failed(good, good, good, good, dict(whole=False)), ['Lab_2: to the end in every seed'])

    def test_report_from_files_is_given_once(self):
        T, keys = path(60, 3), np.array([0, 7, 20, 41])
        motions = np.linalg.inv(T[[max(k for k in keys if k <= n) for n in range(60)]]) @ T
        long = lambda X, by: np.array([np.block([[x[:3, :3], by*x[:3, 3:]], [np.zeros((1, 3)), np.ones((1, 1))]]) for x in X])
        known = np.arange(60) >= 5  # in the laboratory the cameras on the walls see the rover only from photo 5 on

        class Route:
            def __init__(self, name):
                self.route, self.road, self.picked = name.removesuffix('_rule'), name.startswith('KITTI'), folder/'picked.npz'
                self.lab = mock.Mock(times='times of the photos')

            def truth_all(self):
                return T

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(global_ba_report, 'Route', Route), \
                mock.patch('tools.moon_lab.truth', lambda bag: ('times', 'rows')), mock.patch('tools.moon_lab.camera_poses', lambda *a: (T, known)):
            folder = Path(folder)
            for d in ('drives', 'loops', 'whole'):
                (folder/d).mkdir()
            np.savez(folder/'picked.npz', keys=keys, motions=motions)
            loop = lambda a, b, by=1.: (long(np.linalg.inv(T[keys[a]]) @ T[keys[b:b+1]], by))
            for seed in (42, 7):
                for name, P in (('KITTI_07', T), ('KITTI_07_rule', T[keys]), ('Lab_2_rule', T[keys])):
                    np.savez(folder/f'drives/{name}_{seed}.npz', path=long(P, 1.1), lost=0)
                for name, P in (('KITTI_07', T), ('Lab_2_rule', T[keys])):
                    np.savez(folder/f'loops/today_{name}_{seed}.npz', after=long(P, 1.05), pairs=[(3, 0)])
                np.savez(folder/f'loops/one_KITTI_07_rule_{seed}.npz', pairs=[(3, 0)], motions=loop(0, 3))
                np.savez(folder/f'loops/one_Lab_2_rule_{seed}.npz', pairs=[(3, 0), (3, 1)], motions=np.concatenate([loop(0, 3), loop(1, 3, 1.1)]))  # nobody knows about the first, the second is false
                for name in ('KITTI_07', 'Lab_2'):
                    np.savez(folder/f'whole/{name}_rule_{seed}.npz', all=long(T, 1.01), used=True, look_paths=np.zeros((3, 1)), look_angles=[0, .01, -.004], seconds=5.)
            said = StringIO()
            with redirect_stdout(said):
                report_final(folder, seeds=(42, 7))
                judged = json.loads((folder/'report_final.json').read_text())
                self.assertEqual((judged['passed'], len(judged['marks'])), (True, 6))
                road, lab = (judged['drives'][n][1] for n in ('KITTI_07', 'Lab_2'))
                self.assertEqual([road[k] for k in ('seed', 'loops', 'false', 'unknown', 'today_loops', 'looks', 'angles', 'known')], [7, 1, 0, 0, 1, 3, -.004, 60])
                self.assertEqual([lab[k] for k in ('seed', 'loops', 'false', 'unknown', 'known', 'longest_gap')], [7, 2, 1, 1, 55, 5])
                self.assertAlmostEqual(road['new']['too_long'], 1, places=6)
                self.assertAlmostEqual(road['new']['starts'], errors(long(T, 1.01), T, 0)['laid'], places=9)  # photo 0 is the only 50th one with way left
                self.assertGreater(lab['new']['measured_fit'], lab['new']['fit'])  # this true path has the marker where the file says
                self.assertAlmostEqual(road['today']['laid']/road['new']['laid'], 5, places=6)
                self.assertGreater(lab['driven']['laid'], 5*lab['new']['laid'])  # only the key photos of the driven path are off by a tenth of the way
                with self.assertRaisesRegex(SystemExit, 'only once'):
                    report_final(folder, seeds=(42, 7))
                (folder/'report_final.json').unlink()  # and now with two lost drives, today's on the road and ours in the laboratory
                for name in ('KITTI_07', 'Lab_2_rule'):
                    np.savez(folder/f'drives/{name}_7.npz', path=T[keys][:2], lost=2)
                    (folder/f'loops/today_{name}_7.npz').unlink()
                (folder/'loops/one_Lab_2_rule_7.npz').unlink()
                report_final(folder, seeds=(42, 7))
                judged = json.loads((folder/'report_final.json').read_text())
                self.assertEqual([k for k, good in judged['marks'].items() if not good], [
                    'Lab_2: to the end in every seed', 'Lab_2: lower error than without global BA, after the fit and from the start, in at least four seeds'])
                self.assertIsNone(judged['drives']['KITTI_07'][1]['today'])
                (folder/'report_final.json').unlink()
                (folder/'loops/one_KITTI_07_rule_7.npz').unlink()
                with self.assertRaisesRegex(SystemExit, 'one_KITTI_07_rule_7'):
                    report_final(folder, seeds=(42, 7))
            self.assertIn('LOST, Lab_2_rule at key photo 2', said.getvalue())
            self.assertRegex(said.getvalue(), 'seed     7: lost . lost . .*, KITTI_07 at key photo 2')


if __name__ == '__main__':
    unittest.main()
