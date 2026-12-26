"""One rule for loops on every dataset: the rover tests its own matcher. See GLOBAL_BA_PLAN.md, stage 2.

Each new keyframe is also matched with one a few metres back, where the path itself knows the answer. If three of these
answers are wrong in the same way, the ground repeats, and the smallest such mistake is the repeat distance. A loop must
then lie within a quarter of it from where the path expects it. Otherwise only the way driven limits a loop.
"""
from dataclasses import dataclass, replace

import numpy as np

from visual_slam.drive_record import FARTHER
from visual_slam.loop_layer import LoopLayer, Rules
from visual_slam.stereo_motion import information
from visual_slam.whole_drive import difference

MIDDLE = 5.348  # median of chi squared with six freedoms, as many as a motion has
KNOWN, DOUBT = 10, 3.  # tests of the matcher that tell how far off a matched point is. With fewer it is taken to be 3 px


@dataclass(frozen=True)
class OneRule(Rules):
    cap: float = np.inf  # the two fixed limits of today's rule are off
    tile: float = np.inf
    driven: float = 0.
    later: int = max(FARTHER)  # keyframes between the two visits. Until then the patches themselves hold the path together
    way: float = .02  # a match may lie this share of the way driven since the old keyframe from the predicted position
    part: float = .25  # and this share of the repeat distance
    spread: float = 10.  # m along the old path between two tries, or the limit above if that is smaller
    test: tuple = (4., 8., 12.)  # m back to the keyframe that the matcher is tested with, one after the other
    wrong: float = .5  # m off, and
    wrong_share: float = .25  # of the distance between the two keyframes: an answer further off is a mistake
    near: float = 2.  # m between the photos of a loop, always near enough. Further apart they may be only
    further: float = 2.  # times as far as the nearest pair within `recent` keyframes

    def sized(self, unit):
        """The same rules for a drive on which a metre means this much. See drive_record.unit."""
        return self if unit == 1 else replace(self, spread=self.spread*unit, test=tuple(x*unit for x in self.test), wrong=self.wrong*unit, apart=self.apart*unit,
                                                     near=self.near*unit)


class OneRuleLayer(LoopLayer):
    """As LoopLayer. The drift model only spreads a correction along the path. It has no say in what is accepted."""

    def __init__(self, drift, measure, focal, size, rules=OneRule(), log=None):
        super().__init__(drift, measure, focal, size, rules, log)
        self.repeat = np.inf  # m after which the ground looks the same again, as far as known
        self.mistakes = []  # recent wrong answers in the test: (new, old, motion new camera to old camera)
        self.right = []  # all right answers in the test, with their number of points

    def driven(self):
        """Metres driven up to each keyframe."""
        return np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(self.path)[:, :3, 3], axis=0), axis=1))]

    def limits(self, worst):
        s = self.driven()
        far = np.minimum(self.rules.way*(s[-1]-s), self.rules.part*self.repeat)
        far[max(len(s)-self.rules.later, 0):] = 0
        return far

    @staticmethod
    def _few(points):
        """With 32 bits, as tools/find_returns.py keeps them. The loops' weights hang on the 8th digit, so while driving, after a break and in the
        tools the points must be the same."""
        return LoopLayer._few(np.asarray(points, np.float32))

    @staticmethod
    def _rank(shares):
        """The predicted place counts first. Seen from a place at the limit, an old photo that far away is as good as the nearest one, but loops between
        photos far apart are inexact."""
        return -shares[0], -max(shares)

    def counted(self):
        """The further apart its two photos, the less exact a loop. On roads, photos under 2 m apart gave .01 m, 12 to 16 m apart .11 to .16 m, mostly to one side.
        So where a much nearer pair is known, a far one would only pull the path off. Where all pairs are far apart, as on the other lane, they all count."""
        r = self.rules
        new, far = np.array([x[0] for x in self.loops]), np.array([np.linalg.norm(x[2][:3, 3]) for x in self.loops])
        return [x for x, n, d in zip(self.loops, new, far) if d <= max(r.near, r.further*far[np.abs(new-n) <= r.recent].min())]

    def firmness(self, camera):
        """How firmly each counted loop holds, for WholeDrive: as its own points allow, in 1/rad^2 and 1/m^2. None if they say nothing.

        The matched points are not kept, so the ground of the old keyframe that the new one sees stands for them. How many
        pixels such a point is off, the tests of the matcher tell, because there the path itself knows the answer.
        """
        f, centre, wide = camera
        holds = lambda new, old, M, points: points*information(self.points[old], M, f, centre, wide, self.size)
        off = []
        for new, old, M, points in self.right:
            move = difference((np.linalg.inv(self.input[old]) @ self.input[new])[None], M[None])
            off.append(move @ holds(new, old, M, points) @ move/MIDDLE)
        square = np.median(off) if len(off) >= KNOWN else DOUBT**2
        points = {(n['new'], n['old']): n['points'] for n in self.log if n['passed']}
        found = [holds(*x[:3], points[x[:2]])/square for x in self.counted()]
        return [A if A.any() else None for A in found]

    def _pick(self, found, limits):
        """Places apart from each other. The five best are mostly neighbours, all wrong if the first one is."""
        s, out = self.driven(), []
        for old in found:
            if len(out) < self.rules.tries and all(abs(s[old]-s[k]) >= min(self.rules.spread, limits[old])-1e-9 for k in out):
                out.append(old)
        return out

    def _corrections(self, matches):
        """At one common point, the newest keyframe. An error in direction asks for another step at every place."""
        at, out = self.input[matches[-1][0]][:3, 3], []
        for new, old, M in matches:
            C = self.input[old] @ M @ np.linalg.inv(self.input[new])
            out.append((C[:3, :3] @ at+C[:3, 3]-at, C[:3, :3]))
        return out

    def _back(self, want):
        """The keyframe nearest to this many metres back along the way, or None before the rover has driven that far."""
        far = 0.
        for old in range(len(self.input)-2, -1, -1):
            step = np.linalg.norm(self.input[old+1][:3, 3]-self.input[old][:3, 3])
            far += step
            if far >= want:
                return old+1 if want-(far-step) < far-want and old+2 < len(self.input) else old
        return None

    def _check(self):
        """The test of the matcher."""
        r, new = self.rules, len(self.input)-1
        old = self._back(r.test[new % len(r.test)])
        got = None if old is None else self.measure(old, new, self.input[old], self.input[new], 0.)
        if got is None or got[1] < r.points or not got[2]:
            return
        one = new, old, got[0]
        apart = np.linalg.norm(self.input[new][:3, 3]-self.input[old][:3, 3])
        if np.linalg.norm(self._corrections([one])[0][0]) <= max(r.wrong, r.wrong_share*apart):
            self.right.append((*one, got[1]))
            return
        self.mistakes = [m for m in self.mistakes if new-m[0] < r.recent]+[one]
        asks = self._corrections(self.mistakes)
        group = self._agreeing(asks)
        if len(group) >= r.agree:
            self.repeat = min(self.repeat, float(np.linalg.norm(np.mean([asks[k][0] for k in group], 0))))
