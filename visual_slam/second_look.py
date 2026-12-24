"""Looks at a finished drive again, if its camera turned out to be wrong. See GLOBAL_BA_PLAN.md, stage 4.

With a wrong camera the window looks for its patches in slightly wrong places. It loses some of them and measures the others
a little off, always the same way, so the camera check of whole_drive.py finds most of the camera's error but not all. Here the
photos are straightened by what the check found, and every patch is looked for again, starting from the solved path.

The places are given back in the pixels of the photos as they are. So the next solution finds the camera's whole error once more,
counted from its file and only from better measurements, and a mistake of the first look does not stay. This is repeated until
the path stays. Every keyframe is measured by itself, so processes can share the work. ASIFT is not needed again.
"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import cv2 as cv
import numpy as np
from scipy.interpolate import RectBivariateSpline

from visual_slam.drive_record import FARTHER
from visual_slam.relief import LATER, MOST, NEXT, enlarge, grey, keyframe, light, prepare
from visual_slam.whole_drive import Bend, Weights, WholeDrive, furthest, leave_with

GAPS = NEXT+LATER+FARTHER  # keyframes after which patches are looked for, as in a drive and its record
LOOKS = 5  # at most, the first one included
STAYS = 1e-4  # part of the way driven. A path of which no pose moves further from one look to the next is finished
SHARE = 40  # keyframes that one process takes at least. It also needs the photos of the 65 after them
STRIP = 7  # px. Straightening leaves strips without a picture. Patches nearer than this to the edge of the real photo are refused


class Straight:
    """Photos and pixels without the camera's errors. numbers: what the camera check found, see Bend. size: width and height of a photo."""

    def __init__(self, camera, numbers, size):
        self.camera, self.numbers, self.size, self.bend = camera, np.asarray(numbers, float), np.array(size), Bend()
        u, v = (np.unique(np.r_[np.arange(0, s, 8), s-1]) for s in size)  # the shift is smooth, so a coarse grid is enough
        goal = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2).astype(float)
        self.maps, self.moves = [], []  # for each photo: where the pixels of the straight one lie in the real one, and how far away that is
        grid = np.stack(np.meshgrid(np.arange(size[0]), np.arange(size[1])), -1)
        for side in (0, 1):
            at = goal
            for _ in range(12):
                at = goal+self._shift(at, side)
            fine = [RectBivariateSpline(v, u, x.reshape(len(v), len(u)))(np.arange(size[1]), np.arange(size[0])) for x in at.T]
            fine = np.stack(fine, -1)
            self.maps.append(fine.astype(np.float32))
            self.moves.append((fine-grid).astype(np.float32))

    def _shift(self, pixels, side):
        return (self.bend.basis(np.c_[pixels, pixels], self.camera) @ self.numbers)[:, 2*side:2*side+2]

    def photos(self, pair):
        return [cv.remap(x, at, None, cv.INTER_LANCZOS4, borderMode=cv.BORDER_REPLICATE) for x, at in zip(pair, self.maps)]

    def points(self, pixels, side=0):
        """From the real photo to the straight one."""
        return pixels-self._shift(pixels, side)

    def back(self, pixels):
        """From the straight photos to the real ones, left and right pixels (n x 4). OpenCV rounds places to 1/32 px, which does not
        matter for the shift, but would for the place itself."""
        out = np.array(pixels, np.float32)
        for k in range(0, len(out), 30000):  # OpenCV takes no longer rows
            for side in (0, 1):
                x, y = np.array(pixels[k:k+30000, 2*side:2*side+2], np.float32).T
                out[k:k+30000, 2*side:2*side+2] += cv.remap(self.moves[side], x[None], y[None], cv.INTER_LINEAR)[0]
        return out

    def inside(self, pixels):
        """Whether both real photos show these places (n x 4)."""
        out = np.ones(len(pixels), bool)
        for side in (0, 1):
            p = np.nan_to_num(pixels[:, 2*side:2*side+2], nan=-9.)
            x, y = np.clip(p.round().astype(int), 0, self.size-1).T
            at = self.maps[side][y, x]
            out &= (p > -1).all(1) & (at > STRIP).all(1) & (at < self.size-1-STRIP).all(1)
        return out


def _measure(job):
    """What the keyframes a to b-1 see, themselves and in all later ones: {keyframe: patches in the own pair}, {(keyframe, keyframes later):
    (numbers of the patches found there, pixels)} in the real photos, and {keyframe: distance of the ground}."""
    source, a, b, P, camera, numbers, seed, dense = job
    straight, held, own, views, ground = None, {}, {}, {}, {}
    for t in range(a, min(len(P), b+max(GAPS))):
        host, gaps = t < b, [g for g in GAPS if a <= t-g < b]
        if not host and not gaps:
            continue
        pair = [grey(x) for x in source.photo(t)]
        straight = straight or Straight(camera, numbers, pair[0].shape[::-1])
        pair = straight.photos(pair)
        view = prepare(*pair) if host else None
        large = view.large if host else [enlarge(light(x)) for x in pair]
        for gap in gaps:
            h = t-gap
            k, names = held[h]
            W = np.linalg.inv(P[t]) @ P[h]
            pixels, found = k.patches.find_pair(large, W, k.good, k.least if gap in NEXT else k.least_later)
            found &= straight.inside(pixels)
            if gap == 1:  # the patches that count are chosen as the window chooses them
                order = np.random.default_rng([seed, h]).permutation(np.flatnonzero(found))
                used = k.far | np.isin(np.arange(len(found)), order[:MOST])
                own[h] = straight.back(k.seen[0][0][used])
                pixels, found, names = pixels[used], found[used], np.arange(used.sum())
                held[h] = _only(k, used), names
            views[h, gap] = names[found].astype(np.int32), straight.back(pixels[found])
            if gap == max(NEXT):  # only far ones are looked for later
                (k, names), far = held[h], held[h][0].far
                held[h] = _only(k, far), names[far]
            if gap == max(GAPS):
                del held[h]
        if host:
            k = keyframe(camera, view, straight.points(np.asarray(source.points(t), float)), dense)
            k.good &= straight.inside(k.seen[0][0])
            k.far &= k.good
            held[t], seen = (k, None), view.disparity[view.found]
            if len(seen):
                ground[t] = camera[0]*camera[2]/max(float(np.percentile(seen, 75)), .1)
    return own, views, ground


def _only(k, which):
    k.patches.keep(which)
    k.good, k.far = np.ones(int(which.sum()), bool), k.far[which]
    return k


def _begin(main):
    cv.setNumThreads(1)  # the processes share the cores already
    leave_with(main)


def measure(source, P, camera, numbers, seed=42, dense=False, workers=1):
    """What DriveRecord.arrays() gives, measured again. P: path that is nearly right. numbers: the camera's errors, see Bend.

    source.photo(k): the real photos of keyframe k. source.points(k): the left pixels where ASIFT's motions from it and to it had points,
    n x 2. With several workers it is sent to other processes, so it must be picklable. seed, dense: as in ReliefWindow.
    """
    last = len(P)-1  # the newest keyframe has no patches of its own yet
    share = max(SHARE, -(-last//(3*workers)))
    jobs = [(source, a, min(a+share, last), P, camera, numbers, seed, dense) for a in range(0, last, share)]
    if workers > 1:
        context = get_context('forkserver')
        theirs, ours = context.Pipe(duplex=False)
        with ours, ProcessPoolExecutor(workers, context, initializer=_begin, initargs=(theirs,)) as pool:
            parts = list(pool.map(_measure, jobs))
    else:
        parts = [_measure(x) for x in jobs]
    own, views, ground = ({k: v for part in parts for k, v in part[i].items()} for i in range(3))
    rows = [[(np.full(len(views[h, g][0]), g, np.int32), *views[h, g]) for g in GAPS if (h, g) in views] for h in range(last)]
    gap, idx, pix = (np.concatenate(x) for x in zip(*(r for one in rows for r in one)))
    return dict(own=np.concatenate([own[h] for h in range(last)]), gap=gap, idx=idx, pix=pix, p0=np.cumsum([0]+[len(own[h]) for h in range(last)]),
                v0=np.cumsum([0]+[sum(len(r[0]) for r in one) for one in rows]), ground=np.array([ground[h] for h in sorted(ground)]))


def again(path, bent, camera, source, loops=(), seed=42, dense=False, weights=Weights(), workers=1, folder=None, say=None, done=1):
    """The looks after a first one that found the camera wrong. Yields (Result, whether the path stays) after each, until it stays.

    path, bent: what the last look found. done: looks so far. loops, weights, workers, folder, say: as in WholeDrive. source, seed, dense: as
    in measure.
    """
    say, stays = say or (lambda text: None), False
    while not stays and done < LOOKS:
        data = measure(source, path, camera, bent, seed, dense, workers)
        with WholeDrive(data, path, camera, weights, workers, folder, say) as whole:
            new = whole.solve(loops, start=path, bend=Bend(), bent=bent)
        move, way = furthest(path, new.path), np.linalg.norm(np.diff(path[:, :3, 3], axis=0), axis=1).sum()
        path, bent, done, stays = new.path, new.bent, done+1, bool(move < STAYS*way)
        say(f'look {done}: {len(data["pix"])} views, the path moves by at most {move:.3f} m')
        yield new, stays


def checked(data, driven, camera, source, loops=(), seed=42, dense=False, weights=Weights(), workers=1, folder=None, say=None):
    """As WholeDrive.checked, and if the camera turns out to be wrong, the drive is looked at again until its path stays. source, seed, dense: as
    in measure. Returns the result to use, the one with the camera as its file says, and those with its errors found, one for each look."""
    with WholeDrive(data, driven, camera, weights, workers, folder, say) as whole:
        best, plain, more = whole.checked(loops)
    if best is plain:
        return plain, plain, [more]
    looks = [more]+[x for x, _ in again(more.path, more.bent, camera, source, loops, seed, dense, weights, workers, folder, say)]
    return looks[-1], plain, looks
