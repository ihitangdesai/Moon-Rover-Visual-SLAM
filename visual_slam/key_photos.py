"""One rule for key photos on every drive: a new one when too little of the last one is still found. See GLOBAL_BA_PLAN.md, stage 5.

The ground of the newest key photo is followed into every later photo, first by optical flow, then with its patches. That
gives the motion to a small fraction of a pixel in about a tenth of a second. As long as enough patches are found, a photo
needs nothing more. Otherwise it becomes the next key photo, and ASIFT matches it with the last one. In a car nearly every
photo becomes one, on a slow rover one in thirty, and a rover that stands still needs none.

Poses and motions in metres, camera is (f in px, (cx, cy) in px, distance between the cameras in m).
"""
import cv2 as cv
import numpy as np

from visual_slam.relief import EDGE, LEAST, SCALE, Patches, corners, enlarge, grey, light, likeness, project
from visual_slam.stereo_motion import refine

ENOUGH = .35  # share of the patches that must be found in a photo that does not become a key photo
MOST = 400  # patches followed
FLOW = dict(winSize=(21, 21), maxLevel=3, criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 30, .01), flags=cv.OPTFLOW_USE_INITIAL_FLOW)
BACK, OFF = .7, 2.  # px: the flow must lead back to its start, and fit the motion
SURE = .3  # share of the patches at which a start is not doubted any more
SEARCHES = 3  # per start
STEPS = 100  # of the refinement, at most. In sharp turns of a real camera it takes up to 60. With its usual 20 the ground seemed lost there
CROWD = 8  # photos per key photo that take part in a further look, at most. A slow rover or a fast camera takes many more, but they all show the same


def at_photos(path, keys, motions, every=1):
    """Poses of every so many photos of a drive, from the poses of its key photos. motions: from each photo to the key photo before it."""
    before = np.searchsorted(keys, np.arange(len(motions)), 'right')-1
    return (path[before] @ motions)[::every]


def taking_part(keys, count):
    """Numbers of the photos that take part in a further look: all, but at most CROWD from one key photo to the next, evenly spread. count: photos of the drive."""
    ends = [*keys, count]
    return np.concatenate([a+np.arange(min(b-a, CROWD))*(b-a)//min(b-a, CROWD) for a, b in zip(ends, ends[1:])])


def from_last(motions, some):
    """motions as in at_photos, but to the last one of these photos instead of the last key photo. The key photos are among them."""
    before = some[np.searchsorted(some, np.arange(len(motions)), 'right')-1]
    out = np.linalg.inv(motions[before]) @ motions
    out[some] = np.eye(4)
    return out


class Follower:
    """Follows the ground of one key photo. Create a new one for each."""

    def __init__(self, camera, view, photo, step=None):
        """view: from relief.prepare(). photo: the left photo. step: the last known motion from one photo to the one before."""
        self.camera, self.photo = camera, grey(photo)
        self.motion, self.step = np.eye(4), np.eye(4) if step is None else step
        at = corners(view.light, view.found)
        height, width = view.light.shape
        at = at[((at > EDGE) & (at < (width-EDGE-1, height-EDGE-1))).all(1)]
        self.at, self.near = at.astype(np.float32), view.disparity[at[:, 1], at[:, 0]]/(camera[0]*camera[2])
        some = np.sort(np.random.default_rng(0).permutation(len(at))[:MOST])
        self.patches = Patches(camera, view.light, view.disparity, at[some])
        right, found, alike = self.patches.find(view.large[1], np.eye(4), True, np.ones(len(some), bool))
        with np.errstate(invalid='ignore'):
            found &= np.abs(right[:, 1]-at[some, 1]) < 1
        self.least = likeness(alike[found])
        self.good, self.own = found & (alike > self.least), np.c_[at[some], right]

    def look(self, left, right):
        """Motion from this photo pair to the key photo, and the share of the key photo's patches that are found in it."""
        if self.good.sum() < LEAST:  # deep shadow, for example. Then every photo is left to ASIFT
            return self.motion, 0.
        left, right = grey(left), grey(right)
        guess, large = self.motion @ self.step, [enlarge(light(x)) for x in (left, right)]
        best = 0, guess
        for start in (self._flow(left, guess), guess):
            if start is not None:
                best = max(best, self._climb(large, start), key=lambda x: x[0])
            if best[0] >= SURE*self.good.sum():
                break
        found, motion = best
        self.step, self.motion = np.linalg.inv(self.motion) @ motion, motion
        return motion, found/self.good.sum()

    def _flow(self, photo, guess):
        """Motion from optical flow of single corners, or None."""
        f, (cx, cy), _ = self.camera
        with np.errstate(all='ignore'):
            there = np.stack(project(self.camera, *self.at.T, self.near, np.linalg.inv(guess), False), 1)
        ok = np.isfinite(there).all(1) & (self.near > 1e-4)
        if ok.sum() < 12:
            return None
        at, there = self.at[ok], there[ok].astype(np.float32)
        there, seen, _ = cv.calcOpticalFlowPyrLK(self.photo, photo, at[:, None], there[:, None].copy(), **FLOW)
        back, again, _ = cv.calcOpticalFlowPyrLK(photo, self.photo, there, at[:, None].copy(), **FLOW)
        good = (seen[:, 0] == 1) & (again[:, 0] == 1) & (np.abs(back-at[:, None]).max((1, 2)) < BACK)
        if good.sum() < 12:
            return None
        points = np.c_[(at-(cx, cy))/f, np.ones(len(at))]/self.near[ok][:, None]
        W = np.linalg.inv(guess)
        cv.setRNGSeed(42)
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
        fine, turn, step, fit = cv.solvePnPRansac(points[good].astype(float), there[good, 0].astype(float), K, None, cv.Rodrigues(W[:3, :3])[0],
                                                  W[:3, 3:].copy(), True, 300, OFF, .999)
        if not fine or fit is None or len(fit) < 12:
            return None
        W[:3, :3], W[:3, 3] = cv.Rodrigues(turn)[0], step[:, 0]
        return np.linalg.inv(W)

    def _climb(self, large, motion):
        """Searches the patches from this motion, computes the motion from what was found, and searches again while that finds more."""
        best = 0, motion
        for _ in range(SEARCHES):
            pixels, found = self.patches.find_pair(large, np.linalg.inv(motion), self.good, self.least)
            if found.sum() <= best[0]:
                break
            motion, ok = refine(self.own[found], pixels[found], motion, *self.camera, scale=SCALE, steps=STEPS)
            if not ok:
                break
            best = int(found.sum()), motion
        return best
