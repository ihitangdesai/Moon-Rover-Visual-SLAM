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

from visual_slam.whole_drive import Bend, Weights, WholeDrive, ahead, difference, earned, firm, furthest, host_link, largest_changes, moved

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
    bend = Bend()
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
        bend, rng = Bend(), np.random.default_rng(0)
        self.assertEqual(bend.size, 34)
        q = np.c_[rng.uniform(0, 640, (200, 1)), rng.uniform(0, 480, (200, 1)), rng.uniform(0, 640, (200, 1)), rng.uniform(0, 480, (200, 1))]
        x, y = np.c_[q[:, 0], q[:, 2]]/600-320/600, np.c_[q[:, 1], q[:, 3]]/600-240/600
        for pattern in (dict(x=x*x, y=x*y), dict(x=x*y, y=y*y)):
            want = np.stack([pattern['x'][:, 0], pattern['y'][:, 0], pattern['x'][:, 1], pattern['y'][:, 1]], 1).ravel()
            B = bend.basis(q, CAMERA).reshape(-1, 34)
            left = want-B @ np.linalg.lstsq(B, want, rcond=None)[0]
            self.assertGreater(np.linalg.norm(left), .1*np.linalg.norm(want))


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

    def test_a_known_motion_pulls_with_its_own_strength(self):
        link = firm(3, 9, np.eye(4), (.1, 2.), .2, 0)
        np.testing.assert_allclose(np.diag(link.A)/.04, np.r_[np.full(3, np.radians(2)**-2), np.full(3, 100.)])


if __name__ == '__main__':
    unittest.main()
