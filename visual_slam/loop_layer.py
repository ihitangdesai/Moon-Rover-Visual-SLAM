"""Loop closure on top of the keyframe path. See LOOP_CLOSURE_PLAN.md. loop_closer.py runs it inside the pipeline.

Give every keyframe to add(). Until loops are accepted, the path is exactly the one that went in.
Poses are camera to world in metres, world z vertical: the first pose is the camera on a level rover.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rules:
    cap: float = 1.5  # m, largest distance between a match and the predicted position
    tile: float = 4.12  # m after which the simulated ground repeats. A match wrong by one tile would need more drift than estimated
    driven: float = 25.  # m between the two visits
    share: float = .2  # of the old keyframe's points that the new one should see
    tries: int = 5
    points: int = 30
    agree: int = 3  # different new keyframes, within the last `recent`
    recent: int = 10
    apart: float = .5  # m
    turned: float = 3.  # degrees
    similar: float = 3.  # same point at most this many times nearer or further


def degrees(R):
    twice_sine = np.linalg.norm([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])
    return float(np.degrees(np.arctan2(twice_sine, np.trace(R)-1)))


def seen(X, here, there, focal, size, similar=3.):
    """Which points X (m, camera frame of pose here) a camera at there also sees, at a similar size. size: width, height."""
    Y = (X @ here[:3, :3].T+here[:3, 3]-there[:3, 3]) @ there[:3, :3]
    z = np.where(Y[:, 2] > .3, Y[:, 2], np.nan)
    with np.errstate(invalid='ignore'):
        inside = (np.abs(focal*Y[:, 0]/z) < size[0]/2) & (np.abs(focal*Y[:, 1]/z) < size[1]/2)
    ratio = np.linalg.norm(Y, axis=1)/np.linalg.norm(X, axis=1)
    return inside & (ratio < similar) & (ratio > 1/similar)


class LoopLayer:
    """measure(old, new, here, there, radius) returns (motion new camera to old camera, points, converged) or None.

    old and new count keyframes from 0. here and there are their predicted poses, radius how far off sideways they may be.
    """

    def __init__(self, drift, measure, focal, size, rules=Rules(), log=None):
        self.drift, self.measure, self.focal, self.size, self.rules = drift, measure, focal, size, rules
        self.input, self.path, self.points = [], [], []
        self.waiting, self.loops = [], []  # (new, old, motion new camera to old camera)
        self.log = log if log is not None else []

    def add(self, window, points, search=True):
        """window: input poses of the newest keyframes, the last one new. points: its 3D points, m, camera frame. Returns its pose."""
        first = len(self.input)+1-len(window)
        if first < 0 or not len(window):
            raise ValueError('The window must end with one new keyframe')
        window = [np.array(P, float) for P in window]
        if self.loops and first < len(self.input) and not np.array_equal(self.input[first], window[0]):
            # Normally the oldest pose of the window is held. After a fallback an ordinary frame is held instead, so this one can move.
            self.path[first] = self.path[first] @ np.linalg.inv(self.input[first]) @ window[0]
        self.input[first:] = window
        self.points.append(self._few(points))
        if not self.loops:
            self.path = list(self.input)
        else:
            self.path[first+1:] = []
            while len(self.path) < len(self.input):
                k = len(self.path)
                self.path.append(self.path[-1] @ np.linalg.inv(self.input[k-1]) @ self.input[k])
        self._check()
        if search:
            self._search()
        return self.path[-1]

    def _check(self):
        """Runs for every keyframe, before the search."""

    @staticmethod
    def _few(points):
        return np.asarray(points, float)[::max(1, len(points)//400)].copy()  # a slice would keep all points in memory

    def resume(self, given, path, points, loops, waiting, log):
        """Continue an earlier layer from its input, path, points per keyframe, loops, waiting and log."""
        self.input, self.path = ([np.array(P, float) for P in x] for x in (given, path))
        self.points, self.loops, self.waiting = [self._few(p) for p in points], list(loops), list(waiting)
        self.log[:] = log

    def limits(self, worst):
        """How far a match may lie from the predicted position, for each old keyframe. Not above 0: not to be tried."""
        return np.minimum(np.minimum(worst, self.rules.cap), self.rules.tile-worst)

    def shortlist(self, limits):
        """Old keyframes that saw ground the new one sees, best first."""
        P, r, new = self.path, self.rules, len(self.path)-1
        p = np.array([T[:3, 3] for T in P])
        left = np.r_[np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)[::-1])[::-1], 0]
        ahead = P[new][:2, 2]/np.linalg.norm(P[new][:2, 2])
        found = []
        for old in np.flatnonzero((left >= r.driven) & (limits > 0) & (np.linalg.norm(p[:, :2]-p[new, :2], axis=1) < 45)):
            shares, move = [], limits[old]
            for step in ((0, 0), move*ahead, -move*ahead, move*np.array([-ahead[1], ahead[0]]), move*np.array([ahead[1], -ahead[0]])):
                there = P[new].copy()
                there[:2, 3] += step
                shares.append(float(seen(self.points[old], P[old], there, self.focal, self.size, r.similar).mean()))
            if max(shares) >= r.share:
                found.append((self._rank(shares), int(old)))
        return self._pick([old for _, old in sorted(found)], limits)

    @staticmethod
    def _rank(shares):
        """Smallest first. shares: of the old keyframe's ground that the new one sees from the predicted place, and from four places at the limit."""
        return -max(shares),

    def _pick(self, found, limits):
        """Which of them to try. found: best first."""
        return found[:self.rules.tries]

    def _search(self):
        r, new = self.rules, len(self.path)-1
        worst = self.drift.worst(self.path)
        limits = self.limits(worst)
        for old in self.shortlist(limits):
            limit = limits[old]
            got = self.measure(old, new, self.path[old], self.path[new], limit)
            note = dict(new=new, old=old, worst=float(worst[old]), limit=float(limit), off=None, passed=False)
            self.log.append(note)
            if got is None or got[1] < r.points or not got[2]:
                continue
            there = self.path[old] @ got[0]
            step = there[:3, 3]-self.path[new][:3, 3]
            note.update(off=float(np.linalg.norm(step[:2])), points=int(got[1]))
            if note['off'] > limit:
                continue
            note['passed'] = True
            self._take((new, old, got[0]))
            return

    def _corrections(self, matches):
        """What each match asks for: step in position and turn of its new keyframe, on the path without loops."""
        there = [self.input[old] @ M for _, old, M in matches]
        return [(T[:3, 3]-self.input[m[0]][:3, 3], T[:3, :3] @ self.input[m[0]][:3, :3].T) for T, m in zip(there, matches)]

    def _agreeing(self, asks):
        """Which corrections agree with the last one and with each other."""
        r, group = self.rules, [len(asks)-1]
        fits = lambda a, b: np.linalg.norm(a[0]-b[0]) <= r.apart and degrees(a[1] @ b[1].T) <= r.turned
        for k in range(len(asks)-2, -1, -1):
            if all(fits(asks[k], asks[g]) for g in group):
                group.append(k)
        return group

    def _take(self, one):
        """Accept a match only together with two other recent ones that ask for the same correction."""
        r = self.rules
        self.waiting = [w for w in self.waiting if one[0]-w[0] < r.recent]+[one]
        group = self._agreeing(self._corrections(self.waiting))
        if len(group) < r.agree:
            return
        known = {x[:2] for x in self.loops}
        self.loops = sorted(self.loops+[self.waiting[g] for g in group if self.waiting[g][:2] not in known], key=lambda x: x[0])
        self.path = self._solve()

    def counted(self):
        """The loops that shape the path."""
        return self.loops

    def _solve(self):
        """The path that best fits all motions and loops. The first pose is held."""
        import gtsam
        n = len(self.input)
        graph, start = gtsam.NonlinearFactorGraph(), gtsam.Values()
        graph.add(gtsam.NonlinearEqualityPose3(0, gtsam.Pose3(self.path[0])))
        for k in range(n):
            start.insert(k, gtsam.Pose3(self.path[k]))
        for k in range(1, n):
            T = np.linalg.inv(self.input[k-1]) @ self.input[k]
            cov = self.drift.edge_covariance(self.input[k], np.linalg.norm(T[:3, 3]))
            graph.add(gtsam.BetweenFactorPose3(k-1, k, gtsam.Pose3(T), gtsam.noiseModel.Gaussian.Covariance(cov)))
        # No outlier loss: with a large correction it ignored all loops, though they were right (plan, amendment 2).
        noise = gtsam.noiseModel.Diagonal.Sigmas(np.r_[np.full(3, np.radians(.3)), np.full(3, .05)])
        for new, old, M, *_ in self.counted():
            graph.add(gtsam.BetweenFactorPose3(old, new, gtsam.Pose3(M), noise))
        start = gtsam.LevenbergMarquardtOptimizer(graph, start).optimize()
        return [start.atPose3(k).matrix() for k in range(n)]
