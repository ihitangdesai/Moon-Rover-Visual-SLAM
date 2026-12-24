import unittest
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from tests.test_window import CAM as LARGE, drive as scene, pairs, rough
from visual_slam.relief import FINE, LATER, LEAST, Patches, ReliefWindow, corners, enlarge, ground_shape, light, prepare
from visual_slam.window import join_tracks, solve_held, solve_window

CAMERA, SIZE = (300., (199.5, 149.5), .31), (300, 400)  # focal length, centre, baseline; rows, columns
CELL, HIGH = .01, .06  # m per cell of the ground map, m of the highest bump
DOWN = Rotation.from_euler('x', -20, degrees=True).as_matrix()  # camera to level ground, y down
KEYS, STEP = 11, .8  # keyframes and metres between them


@lru_cache(1)
def ground():
    """Height and brightness of bumpy ground, which repeats in both directions."""
    rng = np.random.default_rng(5)

    def noise(sigma):
        n, pad = rng.normal(size=(2400, 1200)).astype(np.float32), 4*sigma
        x = cv.GaussianBlur(cv.copyMakeBorder(n, pad, pad, pad, pad, cv.BORDER_WRAP), (0, 0), sigma)[pad:-pad, pad:-pad]
        return x/x.std()
    height = np.clip(.014*noise(9)+.012*noise(20), -HIGH, HIGH)
    return height, np.clip(90+22*noise(2)+20*noise(6)+16*noise(20), 5, 250)


def look(table, x, z):
    p = [np.mod(q/CELL, n).astype(np.float32) for q, n in ((x, table.shape[1]), (z, table.shape[0]))]
    return cv.remap(table, *p, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP).reshape(np.shape(x))


def hit(pose, right, u, v, steps=28):
    """First point of the ground on the ray of each pixel, in the camera's frame, and which rays meet the ground."""
    f, (cx, cy), b = CAMERA
    R, o = DOWN @ pose[:3, :3], DOWN @ (pose[:3, 3]+pose[:3, :3] @ [b*right, 0, 0])
    d = np.stack([(u-cx)/f, (v-cy)/f, np.ones(u.shape)], -1) @ R.T
    meets = d[..., 1] > .06
    down = np.where(meets, d[..., 1], 1)
    s, last, gap = (1.5-HIGH-o[1])/down, None, None
    step, found = 2*HIGH/down/(steps-1), np.zeros(u.shape)
    done = ~meets
    for _ in range(steps):  # how far the ray is above the ground, step by step until it is below
        now = 1.5-look(ground()[0], o[0]+s*d[..., 0], o[2]+s*d[..., 2])-(o[1]+s*d[..., 1])
        crossed = ~done & (now <= 0)
        if last is not None:
            found[crossed] = (last+(s-last)*gap/np.maximum(gap-now, 1e-9))[crossed]
        done |= crossed
        last, gap, s = s, now, s+step
    world = o+found[..., None]*d
    return world, (world-DOWN @ pose[:3, 3]) @ (DOWN @ pose[:3, :3]), meets & (found > 0)


def photograph(pose, right, fine=2):
    """Photo as a camera stores it: true light averaged over each pixel, then the brightness curve."""
    part = (np.arange(fine)-(fine-1)/2)/fine
    v, u = np.meshgrid(*((np.arange(n)[:, None]+part).ravel() for n in SIZE), indexing='ij')
    world, _, meets = hit(pose, right, u, v)
    shine = np.where(meets, look(ground()[1], world[..., 0], world[..., 2]), 0)
    shine = shine.reshape(SIZE[0], fine, SIZE[1], fine).mean((1, 3))
    return (255*(shine/255)**(1/2.2)).round().astype(np.uint8)


def project(X):
    f, (cx, cy), b = CAMERA
    return np.c_[f*X[:, 0]/X[:, 2]+cx, f*X[:, 1]/X[:, 2]+cy, f*(X[:, 0]-b)/X[:, 2]+cx, f*X[:, 1]/X[:, 2]+cy]


@lru_cache(1)
def drive():
    """True poses, photo pairs, and what ASIFT would give: motions with a steady tilt and noise, and pixels .3 px off."""
    rng, poses = np.random.default_rng(6), [np.eye(4)]
    for _ in range(KEYS-1):
        D = np.eye(4)
        D[:3, :3] = Rotation.from_rotvec([0, rng.normal(0, .8), 0], degrees=True).as_matrix()
        poses.append(poses[-1] @ D)
        poses[-1][:3, 3] += poses[-1][:3, :3] @ DOWN.T @ [0, 0, STEP]
    with ThreadPoolExecutor(4) as pool:
        photos = list(pool.map(lambda job: photograph(*job), [(P, right) for P in poses for right in (False, True)]))
    motions, used = [None], [None]
    for a, b in zip(poses, poses[1:]):
        D = np.eye(4)
        D[:3, :3] = Rotation.from_rotvec(rng.normal([.05, 0, 0], .03), degrees=True).as_matrix()
        D[:3, 3] = rng.normal(0, .004, 3)
        motions.append(np.linalg.inv(a) @ b @ D)
        u, v = rng.uniform(20, 380, 300), rng.uniform(100, 280, 300)
        X, meets = hit(a, False, u, v)[1:]
        Y = (X @ a[:3, :3].T+a[:3, 3]-b[:3, 3]) @ b[:3, :3]
        q = np.c_[project(X), project(np.maximum(Y, [-99, -99, .5]))]
        inside = meets & (q[:, 4:6] > 0).all(1) & (q[:, 4:6] < [399, 299]).all(1)
        used.append((q+rng.normal(0, .3, q.shape))[inside])
    return np.array(poses), [photos[k:k+2] for k in range(0, len(photos), 2)], motions, used


def follow(count=KEYS, seed=42):
    poses, photos, motions, used = drive()
    w = ReliefWindow(CAMERA, seed)
    given = [w.add(prepare(*photos[k]), motions[k], used[k]) for k in range(count)]
    return w, np.array(given)


whole = lru_cache(1)(follow)


class ReliefTests(unittest.TestCase):
    def setUp(self):
        self.poses, self.photos, self.motions, _ = drive()

    def patches(self, k):
        """Lights, true disparity, measured disparity and corners of a keyframe, and the true point of every pixel."""
        lights = [light(x) for x in self.photos[k]]
        shape, found = ground_shape(self.photos[k], lights)
        _, X, meets = hit(self.poses[k], False, *np.meshgrid(*(np.arange(float(n)) for n in SIZE[::-1])))
        true = np.where(meets, CAMERA[0]*CAMERA[2]/np.maximum(X[..., 2], .1), 0).astype(np.float32)
        at = corners(lights[0], found & meets)
        return lights, true, shape, at[(at > 12).all(1) & (at < [387, 287]).all(1)], X

    def test_with_the_right_shape_patches_are_found_at_the_right_place(self):
        """Two keyframes later. The same patches taken as flat, with the right depth in the middle, are far off."""
        lights, true, _, at, X = self.patches(3)
        W = np.linalg.inv(self.poses[5]) @ self.poses[3]
        goal = project(X[at[:, 1], at[:, 0]] @ W[:3, :3].T+W[:3, 3])
        large, error = [enlarge(light(x)) for x in self.photos[5]], {}
        slope = np.linalg.lstsq(np.c_[at, np.ones(len(at))], true[at[:, 1], at[:, 0]], rcond=None)[0][:2]  # one plane for all the ground
        for name in ('shape', 'flat'):
            p = Patches(CAMERA, lights[0], true, at)
            if name == 'flat':
                p.near = (p.middle+FINE @ slope/(CAMERA[0]*CAMERA[2])).astype(np.float32)
            q, ok = p.find_pair(large, W, np.ones(len(at), bool), .9)
            self.assertGreater(ok.sum(), 30)
            error[name] = np.median(np.abs(q-goal)[ok], 0)
        self.assertLess(error['shape'].max(), .04, error)
        self.assertLess(error['shape'].max(), .3*error['flat'].max(), error)

    def test_stereo_gives_the_shape_of_the_ground(self):
        _, true, shape, _, _ = self.patches(3)
        seen = (true > 4) & (np.arange(400) > true+20)  # the right camera sees it too
        self.assertLess(np.median(np.abs(shape-true)[seen]), .25)

    def test_a_drive_loses_its_tilt(self):
        (w, given), last, chain = whole(), self.poses[-1], np.eye(4)
        for T in self.motions[1:]:
            chain = chain @ T
        off = lambda P: np.linalg.norm(P[:3, 3]-last[:3, 3])
        tilt = lambda P: np.degrees(np.linalg.norm(Rotation.from_matrix(P[:3, :3].T @ last[:3, :3]).as_rotvec()))
        self.assertLess(off(given[-1]), .15*off(chain), (off(given[-1]), off(chain)))
        self.assertLess(tilt(given[-1]), .15*tilt(chain), (tilt(given[-1]), tilt(chain)))
        moved, solved, near, far, fewest = np.array(w.notes).T
        self.assertTrue(moved.all() and solved.all() and (near > 100).all() and (fewest >= LEAST).all(), fewest)
        self.assertTrue((far[:LATER[0]-1] == 0).all() and (far[LATER[0]:] > 10).all(), far)

    def test_nothing_looks_ahead_and_old_poses_stay(self):
        short, a = follow(8)
        long, b = whole()
        np.testing.assert_array_equal(a, b[:8])
        np.testing.assert_array_equal(np.array(short.poses[:5]), np.array(long.poses[:5]))  # the ninth keyframe may move those after the fifth
        self.assertFalse(np.array_equal(short.poses[5], long.poses[5]))

    def test_unrelated_ground_is_not_found(self):
        lights, _, shape, at, _ = self.patches(0)
        p = Patches(CAMERA, lights[0], shape, at)
        noise = cv.GaussianBlur(np.random.default_rng(1).normal(size=SIZE).astype(np.float32), (0, 0), 2)
        other = [enlarge(100+200*noise)]*2
        self.assertEqual(p.find_pair(other, np.eye(4), np.ones(len(at), bool), .9)[1].sum(), 0)

    def test_a_photo_with_little_light_keeps_the_first_motion(self):
        """Deep shadow: only a small square is lit. A few patches would turn the pose by up to a degree."""
        _, photos, motions, used = drive()
        lit = np.zeros(SIZE, np.uint8)
        lit[180:250, 120:260] = 1
        w = ReliefWindow(CAMERA)
        for k in range(8):
            w.add(prepare(*(x*lit if k == 5 else x for x in photos[k])), motions[k], used[k])
            if k in (5, 6):  # to the dark photo and away from it
                self.assertEqual(w.notes[-1][:2], (False, False))
                self.assertLess(w.notes[-1][4], LEAST)
                np.testing.assert_allclose(np.linalg.inv(w.poses[-2]) @ w.poses[-1], motions[k], atol=1e-12)
        self.assertTrue(w.notes[3][1] and w.notes[6][0])  # before it the window moves, after it the motion is refined again

    def test_dense_adds_patches_on_far_ground_only(self):
        _, photos, motions, used = drive()
        plain, dense = (ReliefWindow(CAMERA, dense=x) for x in (False, True))
        for w in (plain, dense):
            for k in range(2):
                w.add(prepare(*photos[k]), motions[k], used[k])
        few, many = plain.keyframes[0], dense.keyframes[0]
        spots = lambda k: set(map(tuple, k.patches.at.astype(int).tolist()))
        self.assertEqual(spots(few)-spots(many), set())
        self.assertGreater(many.far.sum(), 1.5*few.far.sum())
        self.assertAlmostEqual((many.good & ~many.far).sum(), (few.good & ~few.far).sum(), delta=5)  # a few lie right at the border

    def test_a_failed_start_is_kept_and_counted(self):
        """Black photos: nothing is found, so ASIFT's motion stays."""
        black, T = np.zeros(SIZE, np.uint8), np.eye(4)
        T[2, 3] = 1
        w = ReliefWindow(CAMERA)
        for k in range(3):
            pose = w.add(prepare(black, black), T, np.zeros((0, 8)))
        self.assertEqual(pose[2, 3], 2)
        self.assertEqual([tuple(n) for n in w.notes], [(False, False, 0, 0, 0)]*2)
        with self.assertRaises(ValueError):
            ReliefWindow(CAMERA, window=3)


class HeldPoseTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.T, seen, pixel = scene(rng, frames=6, points=2500)
        self.tracks = join_tracks(pairs(seen, pixel))
        self.start = rough(self.T, rng)

    def test_one_held_pose_equals_the_known_solver(self):
        a, _, ok = solve_window(self.start, *self.tracks, *LARGE)
        b, good = solve_held(self.start, 1, *self.tracks, *LARGE)
        self.assertTrue(ok and good)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_held_poses_stay_and_help(self):
        start = self.start.copy()
        start[:3] = self.T[:3]
        P, ok = solve_held(start, 3, *self.tracks, *LARGE)
        self.assertTrue(ok)
        np.testing.assert_array_equal(P[:3], self.T[:3])
        free = solve_held(self.start, 1, *self.tracks, *LARGE)[0]
        off = lambda Q: np.linalg.norm(Q[-1, :3, 3]-self.T[-1, :3, 3])
        self.assertLess(off(P), off(free))

    def test_a_point_behind_the_camera_costs_only_itself(self):
        point, frame, pixels = self.tracks
        n = point.max()+1
        near = np.array([[512., 700, 512-LARGE[0]*LARGE[2]/z, 700] for z in (3., .4)])  # at .4 m in the last keyframe
        P, ok = solve_held(self.start, 1, np.r_[point, n, n], np.r_[frame, 0, 5], np.r_[pixels, near], *LARGE)
        self.assertTrue(ok)
        np.testing.assert_allclose(P, solve_held(self.start, 1, *self.tracks, *LARGE)[0], atol=1e-9)

    def test_a_pose_without_points_is_a_failure(self):
        point, frame, pixels = self.tracks
        keep = frame != 4
        P, ok = solve_held(self.start, 1, point[keep], frame[keep], pixels[keep], *LARGE)
        self.assertFalse(ok)
        np.testing.assert_array_equal(P, self.start)
        self.assertFalse(solve_held(self.start, 1, point[:0], frame[:0], pixels[:0], *LARGE)[1])


if __name__ == '__main__':
    unittest.main()
