import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from visual_slam import whole_drive
from visual_slam.whole_drive import Angles, Bend, Weights, WholeDrive, ahead, difference, earned, firm, furthest, host_link, largest_changes, moved, scaled

CAMERA = 600., (320., 240.), .3
GAPS = 1, 2, 3, 6, 10


def drive(count=30, turn=0., seed=0):
    """Forward over uneven ground, .5 m per keyframe, with small random turns and a steady one (degrees per keyframe)."""
    rng, P = np.random.default_rng(seed), [np.eye(4)]
    for _ in range(count-1):
        D = np.eye(4)
        D[:3, :3] = Rotation.from_rotvec(rng.normal(0, .003, 3)+[0, np.radians(turn), 0]).as_matrix()
        D[:3, 3] = rng.normal([0, 0, .5], .01)
        P.append(P[-1] @ D)
    return np.array(P)


def project(X, P, camera=CAMERA):
    f, (cx, cy), b = camera
    Y = (X-P[:3, 3]) @ P[:3, :3]
    z = Y[:, 2]
    return np.c_[f*Y[:, 0]/z+cx, f*Y[:, 1]/z+cy, f*(Y[:, 0]-b)/z+cx, f*Y[:, 1]/z+cy], z


def patches(P, noise=0., bent=None, wrong=0., each=60, seed=1, blind=()):
    """What a recorder would keep of this drive. wrong: share of patches found at a wrong place. blind: steps across which nothing is found."""
    rng, own, gap, idx, pix, p0, v0 = np.random.default_rng(seed), [], [], [], [], [0], [0]
    bend = None if bent is None else Bend.of(bent)
    shift = lambda q: q if bent is None else q+bend.basis(q, CAMERA) @ bent
    for j in range(len(P)):
        at = np.c_[rng.uniform(20, 620, each), rng.uniform(150, 470, each)]
        depth = rng.uniform(3, 9, each)
        X = np.c_[(at[:, 0]-320)/600, (at[:, 1]-240)/600, np.ones(each)]*depth[:, None] @ P[j, :3, :3].T+P[j, :3, 3]
        own.append(shift(project(X, P[j])[0])+rng.normal(0, noise, (each, 4)))
        bad = rng.random(each) < wrong
        rows = 0
        for g in GAPS:
            if j+g < len(P) and not any(j <= s < j+g for s in blind):
                q, z = project(X, P[j+g])
                ok = (z > .8) & (q[:, 2] > 5) & (q[:, 0] < 635) & (q[:, 1] < 475) & (q[:, 1] > 5)
                q = shift(q)+rng.normal(0, noise, q.shape)+bad[:, None]*rng.normal(0, 8, q.shape)
                gap.append(np.full(ok.sum(), g))
                idx.append(np.flatnonzero(ok))
                pix.append(q[ok])
                rows += ok.sum()
        p0.append(p0[-1]+each)
        v0.append(v0[-1]+rows)
    return dict(own=np.concatenate(own), gap=np.concatenate(gap), idx=np.concatenate(idx), pix=np.concatenate(pix), p0=np.array(p0), v0=np.array(v0))


def shaken(P, turn=.05, step=.01, seed=2):
    """Path with an error in every step: degrees, metres."""
    rng, out = np.random.default_rng(seed), [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        E = np.eye(4)
        E[:3, :3], E[:3, 3] = Rotation.from_rotvec(np.radians(rng.normal(0, turn, 3))).as_matrix(), rng.normal(0, step, 3)
        out.append(out[-1] @ np.linalg.inv(a) @ b @ E)
    return np.array(out)


def off(P, true):
    return np.linalg.norm(P[:, :3, 3]-true[:, :3, 3], axis=1)


LOOSE = Weights(chain=(10., 60.), enough=1e-6, rounds=30)  # so weak that only the patches decide
NOISE = .1, 2.5, .05, .5  # Weights.noise


class LinkTests(unittest.TestCase):
    def test_a_link_predicts_what_a_small_move_costs(self):
        """Its slope is exact. The photos are bent and noisy, and so are the poses."""
        true, rng, bend = drive(12), np.random.default_rng(5), Bend()
        bent = rng.normal(0, .3, bend.size)
        data, P = patches(true, noise=.1, bent=bent, wrong=.1), shaken(true, .01, .002)
        cost = lambda P, b: host_link(data, 0, P, 0, CAMERA, .2, bend, b).cost
        link = host_link(data, 0, P, 0, CAMERA, .2, bend, bent)
        m, h = len(link.others), 1e-5
        for k in range(6*m):
            d = np.zeros((len(P), 6))
            d[link.others[k//6], k % 6] = h
            slope = (cost(moved(P, d.ravel()), bent)-cost(moved(P, -d.ravel()), bent))/(2*h)
            self.assertAlmostEqual(slope, -2*link.v[k], delta=1e-3*np.abs(link.v[k//6*6:][:6]).max()+1e-3)
        for k in range(bend.size):
            d = np.eye(bend.size)[k]*1e-4
            slope = (cost(P, bent+d)-cost(P, bent-d))/2e-4
            self.assertAlmostEqual(slope, -2*link.v[6*m+k], delta=1e-3*np.abs(link.v[6*m:]).max())

    def test_with_all_photos_a_link_predicts_it_as_well(self):
        """With a noise of each patch, and one that all patches of two photos share. The scale of angles is one more number."""
        true, bend = drive(12), Angles(Bend())
        data, P, bent = patches(true, noise=.1, wrong=.1), shaken(true, .01, .002), np.zeros(bend.size)
        for noise in ((*NOISE[:2], 1e-6, .5), NOISE):
            cost = lambda P, b: host_link(data, 0, P, 0, CAMERA, .2, bend, b, noise).cost
            link = host_link(data, 0, P, 0, CAMERA, .2, bend, bent, noise)
            np.testing.assert_allclose(link.A, link.A.T)
            self.assertGreater(np.linalg.eigvalsh(link.A).min(), -1e-6*np.abs(link.A).max())
            m, h = len(link.others), 1e-5
            for k in range(6*m):
                d = np.zeros((len(P), 6))
                d[link.others[k//6], k % 6] = h
                slope = (cost(moved(P, d.ravel()), bent)-cost(moved(P, -d.ravel()), bent))/(2*h)
                self.assertAlmostEqual(slope, -2*link.v[k], delta=5e-3*np.abs(link.v[k//6*6:][:6]).max()+1e-3)
            d = np.eye(bend.size)[-1]*1e-6
            self.assertAlmostEqual((cost(P, bent+d)-cost(P, bent-d))/2e-6, -2*link.v[-1], delta=5e-3*abs(link.v[-1]))

    def test_what_all_patches_of_two_photos_share_is_no_knowledge(self):
        """Many patches make a link firm, but not firmer than the photos themselves are."""
        true, sure = drive(12), []
        for each in (60, 600):
            data = patches(true, noise=.05, each=each)
            for shared in (1e-6, .05):
                A = host_link(data, 0, true, 0, CAMERA, .2, noise=(.05, 2.5, shared, 1.)).A[:6, :6]
                sure.append(600*np.sqrt(.2**2*np.linalg.inv(A)[1, 1]))  # px, the turn to the side
        few, few_shared, many, many_shared = sure
        self.assertLess(many, .4*few)
        self.assertGreater(few_shared, few)
        self.assertGreater(many_shared, .05)
        self.assertLess(many_shared, .06)

    def test_what_they_share_never_runs_away(self):
        """Ten patches close together in one far photo, six of them wrong. Full steps used to go back and forth there for ever."""
        true, together = drive(12), whole_drive._together
        for seed in (24, 37, 174, 232):
            data, rng, left = patches(true, noise=.05, seed=seed, each=300), np.random.default_rng(seed), []
            rows = np.arange(len(data['gap']))
            far = rows[:data['v0'][1]][data['gap'][:data['v0'][1]] == 6]
            at = data['pix'][far][:, :2]
            far = far[np.argsort(np.linalg.norm(at-at[rng.integers(len(at))], axis=1))]
            data['pix'][rng.permutation(far[:10])[:6]] += rng.normal(0, .8, (6, 4))
            keep = ~np.isin(rows, far[10:])
            data.update({name: data[name][keep] for name in ('gap', 'idx', 'pix')}, v0=np.r_[0, np.cumsum(keep)][data['v0']])

            def watch(A, v, cost, hold, extra):
                pull = v[:len(hold)]-hold*extra
                left.append(pull @ np.linalg.solve(A[:len(hold), :len(hold)]+np.diag(hold), pull))  # what another step could still gain
                return together(A, v, cost, hold, extra)

            with mock.patch.object(whole_drive, '_together', watch):
                host_link(data, 0, shaken(true, .01, .002), 0, CAMERA, .2, noise=(.065, 2.5, .04, .05))
            self.assertLess(left[0], .01)

    def test_the_say_of_the_patches_can_be_cut(self):
        true = drive(12)
        data, P = patches(true, noise=.1), shaken(true, .01, .002)
        whole, half = (host_link(data, 0, P, 0, CAMERA, .2, noise=NOISE[:3]+(say,)) for say in (1., .5))
        for name in ('A', 'v', 'cost'):
            np.testing.assert_allclose(getattr(half, name), .5*getattr(whole, name), rtol=1e-6)

    def test_too_few_patches_give_no_link(self):
        true = drive(5)
        self.assertIsNone(host_link(patches(true, each=15), 0, true, 0, CAMERA, .2))

    def test_the_first_shape_is_a_bent_lens_and_the_ninth_a_turned_camera(self):
        bend, q = Bend(), np.random.default_rng(5).uniform(0, 480, (50, 4))
        B, places = bend.basis(q, CAMERA), [(q[:, k:k+2]-CAMERA[1])/CAMERA[0] for k in (0, 2)]
        for s, p in enumerate(places):
            shift = (p**2).sum(1)[:, None]*p
            np.testing.assert_allclose(B[:, 2*s:2*s+2, 0]*np.sqrt(8), shift, atol=1e-12)
        x, y = places[1].T
        np.testing.assert_allclose(B[:, :, 8]*np.sqrt(3), np.c_[0*x, 0*x, 1+x*x, x*y], atol=1e-12)
        self.assertEqual(np.linalg.matrix_rank(bend.mix), bend.size)

    def test_a_number_earns_its_freedom(self):
        S = np.diag([1e4, 1e4, 1e-3])  # two numbers that the photos see well, one that they hardly see
        held = earned(S, S @ [2., .002, .1], np.full(3, .04), .04)
        leash = .2/np.sqrt(held)
        self.assertAlmostEqual(leash[0], 2, places=2)
        self.assertLess(leash[1], .02)
        self.assertLess(leash[2], .02)

    def test_the_bend_cannot_look_like_a_moved_centre(self):
        """A path with the centre moved in both photos changes all four pixels alike, with x and y. No number may do that."""
        rng = np.random.default_rng(0)
        q = np.c_[rng.uniform(0, 640, (200, 1)), rng.uniform(0, 480, (200, 1)), rng.uniform(0, 640, (200, 1)), rng.uniform(0, 480, (200, 1))]
        x, y = np.c_[q[:, 0], q[:, 2]]/600-320/600, np.c_[q[:, 1], q[:, 3]]/600-240/600
        for pattern in (dict(x=x*x, y=x*y), dict(x=x*y, y=y*y)):
            want = np.stack([pattern['x'][:, 0], pattern['y'][:, 0], pattern['x'][:, 1], pattern['y'][:, 1]], 1).ravel()
            for fine, size, share in ((False, 34, .1), (True, 56, .03)):  # hundreds of thousands of patches feel such a share
                B = Bend(fine).basis(q, CAMERA).reshape(-1, size)
                left = want-B @ np.linalg.lstsq(B, want, rcond=None)[0]
                self.assertGreater(np.linalg.norm(left), share*np.linalg.norm(want))

    def test_the_fine_shapes_can_do_all_that_the_others_can(self):
        coarse, fine, rng = Bend(), Bend(fine=True), np.random.default_rng(6)
        q, numbers = rng.uniform(0, 640, (100, 4)), rng.normal(0, 1, 34)
        more = fine.taken_over(numbers)
        np.testing.assert_allclose(fine.basis(q, CAMERA) @ more, coarse.basis(q, CAMERA) @ numbers, atol=1e-12)
        self.assertIs(fine.taken_over(more), more)  # so an interrupted run goes on exactly as it would have
        self.assertEqual([Bend.of(x).size for x in (numbers, more)], [34, 56])
        self.assertEqual(np.linalg.matrix_rank(fine.mix), 56)
        for k, sign in ((-2, 1), (-1, -1)):  # the last two are the third power of r^2, in both photos alike and in opposite directions
            for side, s in ((0, 1), (1, sign)):
                p = (q[:, 2*side:2*side+2]-CAMERA[1])/CAMERA[0]
                np.testing.assert_allclose(fine.basis(q, CAMERA)[:, 2*side:2*side+2, k]*np.sqrt(80), s*(p**2).sum(1)[:, None]**3*p, atol=1e-12)


class AheadTests(unittest.TestCase):
    def test_the_end_of_a_slow_series_is_predicted(self):
        P, rng = drive(20), np.random.default_rng(3)
        slow, fast, camera = rng.normal(0, 1e-3, 120), rng.normal(0, 1e-3, 120), np.array([.4, -.2])
        at, past = lambda n: (moved(P, .8**n*slow+.5**n*fast), .8**n*camera), []
        for n in range(3):
            (A, a), (B, b) = at(n), at(n+1)
            past.append((B, b, np.r_[difference(A, B), b-a]))
        X, more = ahead(past)
        self.assertLess(furthest(X, P), .01*furthest(B, P))
        np.testing.assert_allclose(more, 0, atol=.01*np.abs(b).max())

    def test_moves_and_differences_are_opposites(self):
        P, d = drive(10), np.random.default_rng(4).normal(0, .02, 60)
        np.testing.assert_allclose(difference(P, moved(P, d)), d, atol=1e-12)


class DriveTests(unittest.TestCase):
    def test_looking_ahead_changes_the_speed_and_not_the_answer(self):
        P = drive(40, turn=1.)
        data, start, answers = patches(P, noise=.3, wrong=.3), shaken(P), []
        for plain in (True, False):
            with mock.patch('visual_slam.whole_drive.ahead', (lambda past: past[-1][:2]) if plain else ahead):
                with WholeDrive(data, start, CAMERA, weights=Weights(enough=1e-5, rounds=40)) as whole:
                    answers.append(whole.solve())
        slow, quick = answers
        self.assertLess(len(quick.notes), len(slow.notes))
        self.assertLess(furthest(slow.path, quick.path), 1e-4)
        self.assertAlmostEqual(slow.cost, quick.cost, places=3)

    def test_the_true_path_is_found_again(self):
        true = drive()
        start = shaken(true)
        with WholeDrive(patches(true), start, CAMERA, LOOSE) as whole:
            got = whole.solve()
        self.assertGreater(off(start, true).max(), .1)
        self.assertLess(off(got.path, true).max(), 1e-4)
        np.testing.assert_array_equal(got.path[0], start[0])
        self.assertLess(got.cost, 1e-3*got.before)

    def test_patches_at_wrong_places_hardly_matter(self):
        true = drive()
        with WholeDrive(patches(true, noise=.05, wrong=.2), shaken(true, .02, .005), CAMERA, LOOSE) as whole:
            self.assertLess(off(whole.solve().path, true).max(), .02)

    def test_several_processes_give_the_same_path(self):
        true = drive()
        data, start = patches(true, noise=.1), shaken(true)
        with WholeDrive(data, start, CAMERA) as one, WholeDrive(data, start, CAMERA, workers=2) as two:
            np.testing.assert_allclose(one.solve().path, two.solve().path, atol=1e-10)

    def test_the_helpers_leave_when_the_main_process_is_gone(self):
        """However it ended. They held .4 GB each on a long road, and the patches lay in memory too."""
        code = """import os, time
from tests.test_whole_drive import CAMERA, WholeDrive, drive, patches
true = drive(10)
whole = WholeDrive(patches(true), true, CAMERA, workers=2, folder=%r)
print('HELPERS', *{job.result() for job in [whole.pool.submit(os.getpid) for _ in range(20)]}, flush=True)
time.sleep(60)"""
        with tempfile.TemporaryDirectory() as folder:
            main = subprocess.Popen([sys.executable, '-c', code % folder], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=Path(__file__).parents[1])
            helpers = next(line for line in main.stdout if line.startswith('HELPERS')).split()[1:]
            self.assertTrue(helpers)
            self.assertEqual(len(os.listdir(folder)), 1)
            main.kill()
            main.wait()
            main.stdout.close()
            left = lambda: os.listdir(folder)+[p for p in helpers if Path(f'/proc/{p}').exists()]
            self.assertTrue(any(not left() or time.sleep(.1) for _ in range(100)), left())

    def test_a_loop_takes_out_the_drift_and_a_wrong_one_is_dropped(self):
        """With and without patches. Without them only the driven steps and the loops decide."""
        true = drive(80, turn=360/80)
        right = [(new, old, np.linalg.inv(true[old]) @ true[new]) for new, old in ((77, 0), (78, 1), (79, 2))]
        wrong = np.linalg.inv(true[20]) @ true[60]
        wrong[0, 3] += 1.
        for each, shake in ((15, (.3, .02)), (30, (.02, .003))):  # 15 patches are too few for a link
            start = shaken(true, *shake)
            with WholeDrive(patches(true, noise=.1, each=each), start, CAMERA) as whole:
                alone, looped, both = whole.solve(), whole.solve(right), whole.solve(right+[(60, 20, wrong)])
            if each == 15:
                np.testing.assert_allclose(alone.path, start, atol=1e-9)
                self.assertGreater(off(alone.path, true)[-1], .2)
            self.assertLess(off(looped.path, true)[-1], max(.4*off(alone.path, true)[-1], .02))
            self.assertLess(off(looped.path, true).max(), max(.6*off(alone.path, true).max(), .02))
            self.assertEqual(looped.dropped, [])
            if each == 30:  # only patches hold the path firmly enough to tell. Wrong places have to be stopped in the search
                self.assertEqual(([x[:2] for x in both.dropped], len(both.loops)), ([(60, 20)], 3))
                np.testing.assert_allclose(both.path, looped.path, atol=.01)

    def test_a_loop_counts_as_much_as_it_says(self):
        """A bent lens turns the path a little all the time, and the patches are sure of it. An exact loop has to win over them, an inexact one must not."""
        true, bent = drive(80, turn=360/80), np.zeros(Bend().size)
        bent[0] = 1.
        loop = 79, 2, np.linalg.inv(true[2]) @ true[79]
        shifted = loop[2].copy()
        shifted[0, 3] += .1
        sure = lambda metres, turn: np.diag(np.r_[np.full(3, np.radians(turn)**-2), np.full(3, metres**-2.)])
        with WholeDrive(patches(true, noise=.05, bent=bent), true, CAMERA) as whole:
            alone, usual, exact, vague = (whole.solve(x).path for x in ((), [loop], [(*loop, sure(.001, .01))], [(*loop[:2], shifted, sure(1., 10.))]))
            np.testing.assert_array_equal(whole.solve([(*loop, None)]).path, usual)
        miss = lambda P: np.linalg.norm((np.linalg.inv(loop[2]) @ np.linalg.inv(P[2]) @ P[79])[:3, 3])
        self.assertLess(miss(exact), .1*miss(alone))
        self.assertLess(miss(exact), .3*miss(usual))
        self.assertLess(np.linalg.norm(vague[79, :3, 3]-alone[79, :3, 3]), .005)

    def test_a_loop_to_a_wrong_place_is_dropped_however_exact_it_says_it_is(self):
        true, sure = drive(80, turn=360/80), np.diag(np.r_[np.full(3, np.radians(.01)**-2), np.full(3, .001**-2.)])
        right = [(new, old, np.linalg.inv(true[old]) @ true[new], sure) for new, old in ((77, 0), (79, 2))]
        wrong = [(new, old, np.linalg.inv(true[old]) @ true[new], sure) for new, old in ((58, 18), (60, 20), (62, 22))]
        for x in wrong:
            x[2][0, 3] += 1.
        with WholeDrive(patches(true, noise=.1), shaken(true, .02, .003), CAMERA) as whole:
            looped, both, alone = whole.solve(right), whole.solve(right+wrong[1:2]), whole.solve(wrong)
            self.assertEqual(([x[:2] for x in both.dropped], len(both.loops)), ([(60, 20)], 2))
            np.testing.assert_allclose(both.path, looped.path, atol=.002)
            self.assertEqual((len(alone.dropped), alone.loops), (3, []))  # three that agree, and none to the right place
            np.testing.assert_allclose(alone.path, whole.solve().path, atol=.002)

    def test_wrong_loops_that_agree_do_not_hide_each_other(self):
        """Together they bend the path so far that two of them are hardly missed. Once the other two are gone, these are."""
        true, said = drive(80, turn=360/80), []
        wrong = [(new, 0, np.linalg.inv(true[0]) @ true[new]) for new in (40, 55, 70, 79)]
        for x in wrong:
            x[2][0, 3] += 1.
        with WholeDrive(patches(true, noise=.2, each=30), shaken(true, .02, .003), CAMERA, say=said.append) as whole:
            got, free = whole.solve(wrong), whole.solve()
        self.assertEqual((len(got.dropped), got.loops), (4, []))
        self.assertEqual(sum('dropped' in x for x in said), 2)
        np.testing.assert_allclose(got.path, free.path, atol=.005)

    def test_right_loops_that_go_with_the_wrong_ones_come_back(self):
        """Two wrong ones beside three right ones pull so hard that all five are missed. Without them the path fits the right ones."""
        true, sure, said = drive(80, turn=360/80), np.diag(np.r_[np.full(3, np.radians(.01)**-2), np.full(3, .001**-2.)]), []
        right, wrong = ([(new, old, np.linalg.inv(true[old]) @ true[new], sure) for new, old in x] for x in (((58, 18), (60, 20), (62, 22)), ((59, 19), (61, 21))))
        for x in wrong:
            x[2][:3, 3] += 5*x[2][:3, 2]
        with WholeDrive(patches(true, noise=.1), shaken(true, .02, .003), CAMERA, say=said.append) as whole:
            only, both = whole.solve(right), whole.solve(right+wrong)
        self.assertEqual([x for x in said if 'loops' in x], ['5 of 5 loops missed by more than 0.3 m, dropped', '3 of 5 dropped loops fit this path, back again'])
        self.assertEqual(([x[:2] for x in both.loops], [x[:2] for x in both.dropped]), ([x[:2] for x in right], [x[:2] for x in wrong]))
        np.testing.assert_allclose(both.path, only.path, atol=.002)

    def test_where_no_patch_connects_two_photos_the_path_holds_together(self):
        true = drive(40)
        data, driven = patches(true, noise=.1, blind=(20,)), shaken(true, .02, .003)
        end = np.linalg.inv(true[0]) @ true[39]
        end[0, 3] += .2
        with WholeDrive(data, driven, CAMERA) as whole:
            got = whole.solve([(39, 0, end)])
        metres, degrees = largest_changes(got.path, driven)
        self.assertLess(metres, .2)
        self.assertLess(degrees, 1.)

    def test_a_bent_camera_is_noticed_and_its_path_repaired(self):
        true, bend = drive(60, turn=3.), Bend()
        anything = np.random.default_rng(3).normal(0, 1., bend.size)
        lens, turned = np.eye(bend.size)[0]*6, np.eye(bend.size)[8]*1.5
        for bent, count in ((None, 0), (lens, 1), (turned, 1), (anything, None)):
            with WholeDrive(patches(true, noise=.05, bent=bent), true, CAMERA) as whole:
                best, plain, more = whole.checked()
            if not count:
                free = more.leash > .05
            if bent is None:
                self.assertIs(best, plain)
                self.assertLess(1-more.photos/plain.photos, .002)
                self.assertLess(off(more.path, true).max(), 1.5*off(plain.path, true).max()+.001)
                self.assertLess(free.sum(), 4)
                continue
            self.assertIs(best, more)
            self.assertLess(off(more.path, true).max(), .15*off(plain.path, true).max())
            if count:  # one error put in: that number is found, the others stay out of it
                np.testing.assert_allclose(more.bent, bent, atol=.1*bent.max())  # so short a drive tells it to 7%
                self.assertGreater(more.leash[bent > 0], 1.)
                self.assertLess(np.median(more.leash), .05)

    def test_what_the_coarse_shapes_cannot_describe_looks_like_another_path(self):
        """An error of degree 4, as KITTI's lenses have. The coarse shapes make the path worse than the camera's file does. The fine ones find it."""
        true, fine, bent = drive(60, turn=3.), Bend(fine=True), np.zeros(56)
        fourth = 16+np.argmax(fine.mix[fine.terms.index((2, 4, 0)), 16:54])
        q = np.random.default_rng(1).uniform((20, 150, 20, 150), (620, 470, 620, 470), (500, 4))
        bent[fourth] = 2/np.sqrt((fine.basis(q, CAMERA)[:, :, fourth]**2).sum(1).mean())  # px, on average over the photo
        data, wrong = patches(true, noise=.05, bent=bent), []
        for start in (None, np.zeros(34), np.zeros(56)):
            with WholeDrive(data, true, CAMERA) as whole:
                wrong.append(off(whole.solve(bend=None if start is None else Bend.of(start), bent=start).path, true).max())
        self.assertGreater(wrong[1], 2*wrong[0])
        self.assertLess(wrong[2], .15*wrong[0])

    def test_loops_tell_the_scale_of_all_angles(self):
        """The file's focal length is wrong. The patches hardly mind, and one loop after a full circle is enough. False loops change nothing."""
        true = drive(80, turn=360/80)
        rng, weights = np.random.default_rng(4), Weights(noise=(.05, 2.5, .02, .05))
        right = [(new, old, np.linalg.inv(true[old]) @ true[new]) for new, old in ((77, 0), (78, 1), (79, 2))]
        wrong = []
        for new, old in ((60, 5), (50, 10), (70, 20), (45, 3), (66, 30)):  # as if two far places were one
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = Rotation.from_rotvec([0, rng.uniform(-.3, .3), 0]).as_matrix(), rng.uniform(-.5, .5, 3)
            wrong.append((new, old, M))
        data = patches(true, noise=.05)
        for part in (0., .004, -.004):
            camera = scaled(CAMERA, part)
            self.assertAlmostEqual(camera[0]*camera[2], CAMERA[0]*CAMERA[2])  # a disparity still means the same distance
            with WholeDrive(data, true, camera, weights) as whole:
                self.assertEqual(whole.scale(wrong), 0.)
                for loops in (right, right[1:2], right+wrong[:2]):
                    found = whole.scale(loops)
                    self.assertLess(abs((1+part)*(1+found)-1), .0003 if part else 1e-9)
                off_before = off(whole.solve().path, true).max()
                whole.camera = scaled(camera, found)
                if part:
                    self.assertLess(off(whole.solve().path, true).max(), .3*off_before)
        with WholeDrive(data, true, scaled(CAMERA, .02), weights) as whole:  # no file is that wrong
            self.assertEqual(whole.scale(right), 0.)

    def test_the_scale_of_angles_is_found_beside_a_bent_lens(self):
        true, bend, bent = drive(80, turn=360/80), Bend(), np.zeros(34)
        bent[0] = 4.
        loops = [(new, old, np.linalg.inv(true[old]) @ true[new]) for new, old in ((77, 0), (79, 2))]
        with WholeDrive(patches(true, noise=.02, bent=bent), true, scaled(CAMERA, .004), Weights(noise=(.02, 2.5, .01, .05))) as whole:
            found = whole.scale(loops, true, bend, np.zeros(34))
            self.assertLess(abs(1.004*(1+found)-1), .001)
            whole.camera = scaled(whole.camera, found)
            got = whole.solve(loops, true, bend, np.zeros(34))
        self.assertLess(off(got.path, true).max(), .05)
        self.assertEqual(got.dropped, [])

    def test_with_all_photos_it_stops_where_nothing_is_gained(self):
        """Even if a round would still like to move."""
        true, said = drive(40), []
        with WholeDrive(patches(true, noise=.1), true, CAMERA, Weights(enough=0., noise=NOISE), say=said.append) as whole:
            got = whole.solve()
        self.assertLess(len(got.notes), whole.weights.rounds)
        self.assertLess(off(got.path, true).max(), .05)

    def test_a_known_motion_pulls_with_its_own_strength(self):
        link = firm(3, 9, np.eye(4), (.1, 2.), .2, 0)
        np.testing.assert_allclose(np.diag(link.A)/.04, np.r_[np.full(3, np.radians(2)**-2), np.full(3, 100.)])


if __name__ == '__main__':
    unittest.main()
