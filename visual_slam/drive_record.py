"""What ReliefWindow measured on a whole drive, kept for one solution of all its poses at once. See GLOBAL_BA_PLAN.md.

ReliefWindow finds patches of ground again in later keyframes and then forgets them. DriveRecord keeps their pixels.
It also checks every step of the path as soon as the window leaves it alone, because the whole drive can tear at a false
step. There are two alarms: far fewer patches than usual were found again, or the motion jumps against the step before.
Then the patches are searched again, from the path's own motion and from the motion before. Each time the motion is
computed from what was found, and the search is repeated while it finds more. A start that finds clearly more patches
wins: the step is mended here, and patches seen across it are searched again.

The window is only read, so its own path never changes. No keyframe is used before it arrives.
"""
from copy import copy

import numpy as np

from visual_slam.relief import LATER, LEAST, MOST, NEXT, SCALE, enlarge, grey, light
from visual_slam.stereo_motion import refine

FARTHER = (45, 65)  # keyframes after which far patches are looked for again, beyond those of the window
FEW, BEFORE = .25, 10  # first alarm: less than this part of the usual share is found. It needs so many steps to know what is usual
JUMP, JUMP_M, TURN = .1, .05, 1.  # second alarm: change against the step before, as a part of its length and in metres, or in degrees
SAMPLE, MORE, SEARCHES = 200, 1.25, 8  # patches tried first, how many times more a better start finds, searches per start at most
CLOSE_M, CLOSE = .05, .3  # metres and degrees within which the path's own step stays as it is
NEAR, WIDE = 1.5, 15.  # m, distance of the ground for which all lengths here and in whole_drive.py are meant


def apart(A, B):
    """Metres and degrees between two motions."""
    return np.linalg.norm(A[:3, 3]-B[:3, 3]), np.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3])-1)/2, -1, 1)))


def unit(distances):
    """What a metre in the settings means on this drive. They hold for a rover and for a car. A small robot that sees the ground nearer than
    NEAR gets lengths shorter in proportion. distances: of the ground in the key photos so far, m."""
    middle = float(np.median(distances)) if len(distances) else NEAR
    return min(1., middle/NEAR)*max(1., middle/WIDE)


class DriveRecord:
    """Call add() after every ReliefWindow.add(), and finish() at the end of the drive."""

    def __init__(self, camera):
        self.camera = camera
        self.path = [np.eye(4)]  # the window's path with false steps mended. The newest keyframes are still missing
        self.own = []  # pixels of every keyframe's patches in its own pair, n x 4
        self.views = {}  # (keyframe, keyframes later): numbers of the patches found there, and their pixels
        self.shares = []  # part of the patches found again after every step
        self.alarms, self.mended = [], {}  # steps looked at twice. Those with a better start: patches found before and now
        self.held, self.photos = {}, {}  # patches that may be looked for again, their numbers, which are far, and the likeness they need; newest photos
        self.ground = []  # m, distance of the ground in every keyframe: a quarter of what stereo sees is nearer

    def add(self, window, pair):
        """pair: the photos of the newest keyframe."""
        j = len(window.poses)-1
        self.photos[j] = [grey(x) for x in pair]
        seen = window.view.disparity[window.view.found]
        if len(seen):
            self.ground.append(self.camera[0]*self.camera[2]/max(float(np.percentile(seen, 75)), .1))
        if j >= window.window-1:
            self._settle(window, j-window.window+1)
        for gap in LATER:
            if j-gap in window.keyframes:
                self._keep(j-gap, gap, *window.keyframes[j-gap].seen[gap])
        for gap in FARTHER:
            if j >= gap:
                newest = self.path[-1] @ np.linalg.inv(window.poses[len(self.path)-1]) @ window.poses[j]
                self._keep(j-gap, gap, *self._look(j-gap, newest, window.view.large, gap))

    def finish(self, window):
        """At the end of the drive: the newest steps, which will not change any more."""
        for a in range(len(self.path)-1, len(window.poses)-1):
            self._settle(window, a)

    def arrays(self):
        """Everything as plain arrays.

        own: pixels of all patches in their own pair. gap, idx, pix: one row per view, keyframes later, number of the patch
        in its keyframe, pixels. p0 and v0: where the patches and the views of every keyframe begin. ground: distance of the ground, for unit().
        """
        if not self.own:
            raise ValueError('A drive needs at least two keyframes')
        rows = [[(np.full(len(self.views[h, g][0]), g, np.int32), *self.views[h, g]) for g in NEXT+LATER+FARTHER if (h, g) in self.views]
                for h in range(len(self.own))]
        gap, idx, pix = (np.concatenate(x) for x in zip(*(r for one in rows for r in one)))
        return dict(own=np.concatenate(self.own), gap=gap, idx=idx, pix=pix, p0=np.cumsum([0]+[len(x) for x in self.own]),
                    v0=np.cumsum([0]+[sum(len(r[0]) for r in one) for one in rows]), ground=np.array(self.ground))

    def _large(self, b):
        return [enlarge(light(x)) for x in self.photos[b]]

    def _look(self, h, pose, images, gap):
        """The patches held of keyframe h, in the photos taken at this pose, gap keyframes later."""
        patches, numbers, _, (near, later) = self.held[h]
        return patches.find_pair(images, np.linalg.inv(pose) @ self.path[h], np.ones(len(numbers), bool), near if gap in NEXT else later)

    def _keep(self, h, gap, pixels, found):
        self.views[h, gap] = self.held[h][1][found].astype(np.int32), pixels[found].astype(np.float32)

    def _settle(self, window, a):
        """The step from keyframe a to b. The window will not move them any more."""
        k, b, large = window.keyframes[a], a+1, None
        step, (pixels, found), used = np.linalg.inv(window.poses[a]) @ window.poses[b], k.seen[1], k.near | k.far
        if self._alarm(step, found.sum()/max(k.good.sum(), 1)):
            self.alarms.append(a)
            large = self._large(b)
            better = self._better(k, large, step, [window.seed, a])
            if better:
                self.mended[a] = int(found.sum()), int(better[2].sum())
                step, pixels, found = better
                order = np.random.default_rng([window.seed, a]).permutation(np.flatnonzero(found))  # as the window chooses
                used = k.far | np.isin(np.arange(len(found)), order[:MOST])
        self.shares.append(found.sum()/max(k.good.sum(), 1))
        self.path.append(self.path[-1] @ step)
        patches = copy(k.patches)
        patches.keep(used)  # gives the copy arrays of its own
        self.own.append(k.seen[0][0][used].astype(np.float32))
        self.held[a] = patches, np.arange(used.sum()), k.far[used], (k.least, k.least_later)
        self._keep(a, 1, pixels[used], found[used])
        for gap in NEXT[1:]:
            if gap in k.seen:
                self._keep(a, gap, *(x[used] for x in k.seen[gap]))
        for gap in NEXT[1:]+LATER+FARTHER:  # older patches in b, seen across a mended step
            if b >= gap and any(s >= b-gap for s in self.mended):
                large = large or self._large(b)
                pixels, found = self._look(b-gap, self.path[b], large, gap)
                if found.sum() > len(self.views[b-gap, gap][0]):
                    self._keep(b-gap, gap, pixels, found)
        old = b-max(NEXT)
        if old >= 0:  # only far patches are looked for later
            patches, numbers, far, least = self.held[old]
            patches.keep(far)
            self.held[old] = patches, numbers[far], far[far], least
        self.held.pop(b-max(FARTHER), None)
        self.photos = {n: x for n, x in self.photos.items() if n > b}

    def _alarm(self, step, share):
        few = len(self.shares) >= BEFORE and share < FEW*np.median(self.shares)
        if few or len(self.path) < 2:
            return few
        before = np.linalg.inv(self.path[-2]) @ self.path[-1]
        off, turn = apart(before, step)
        return turn > TURN or off > max(JUMP*np.linalg.norm(before[:3, 3]), JUMP_M*unit(self.ground))

    def _better(self, k, large, step, seed):
        """Motion, pixels and found patches from a start that finds clearly more of them, or None."""
        had, starts = k.seen[1][1], [step]
        if len(self.path) > 1:
            starts.append(np.linalg.inv(self.path[-2]) @ self.path[-1])
        some = np.isin(np.arange(len(had)), np.random.default_rng(seed).permutation(np.flatnonzero(k.good))[:SAMPLE])
        best = max((self._climb(k, large, M, some) for M in starts), key=lambda x: x[0])
        if best[0] <= MORE*(had & some).sum():
            return None
        n, M, pixels, found = self._climb(k, large, best[1], k.good)
        if n < LEAST or n <= MORE*had.sum():
            return None
        off, turn = apart(step, M)
        return (step if off < CLOSE_M*unit(self.ground) and turn < CLOSE else M), pixels, found

    def _climb(self, k, large, M, which):
        """Searches from motion M, computes the motion from what was found, and searches again while that finds more."""
        best = 0, M, None, None
        for _ in range(SEARCHES):
            pixels, found = k.patches.find_pair(large, np.linalg.inv(M), which, k.least)
            if found.sum() <= best[0]:
                break
            T, ok = refine(k.seen[0][0][found], pixels[found], M, *self.camera, scale=SCALE)
            best = int(found.sum()), T if ok else M, pixels, found
            if not ok:
                break
            M = T
        return best
