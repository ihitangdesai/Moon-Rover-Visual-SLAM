"""Looks at a finished drive again. See GLOBAL_BA_PLAN.md, stages 4 and 5.

There are two reasons. With a wrong camera the window looks for its patches in slightly wrong places. It loses some of them and
measures the others a little off, always the same way, so the camera check of whole_drive.py finds most of the camera's error but
not all. Here the photos are straightened by what the check found, and every patch is looked for again, starting from the solved path.
And with the key photos of key_photos.py most photos have not told what they see. Now all of them take part, up to a few per key photo:
each has patches of its own and gets its own pose. Errors that depend on which photos happened to be key photos shrink.

The places are given back in the pixels of the photos as they are. So the next solution finds the camera's whole error once more,
counted from its file and only from better measurements, and a mistake of the first look does not stay. This is repeated until
the path stays. Every photo is measured by itself, so processes can share the work. ASIFT is not needed again.

With all photos the camera's errors get finer shapes, 56 numbers instead of the first look's 34. What those cannot describe of a real lens passed for a
different length of the way, and two drives with one camera file found two different lenses. The loops are also asked whether the scale of all angles is
right in the camera's file, because the patches cannot tell. See WholeDrive.scale.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context

import cv2 as cv
import numpy as np
from scipy.interpolate import RectBivariateSpline

from visual_slam.drive_record import FARTHER
from visual_slam.relief import LATER, MOST, NEXT, enlarge, grey, keyframe, light, prepare
from visual_slam.whole_drive import Bend, Weights, WholeDrive, furthest, leave_with, scaled

GAPS = NEXT+LATER+FARTHER  # keyframes after which patches are looked for, as in a drive and its record
REACH = GAPS+(90, 130)  # the same with all photos and the key photos of key_photos.py, which lie closer together on a slow rover
NOISE = .065, 2.5, .04, .05  # Weights.noise with all photos. The first three were read off the photos themselves and are the same on the Moon and on roads
LOOKS = 5  # at most, the first one included
STAYS = 1e-4  # part of the way driven. A path of which no pose moves further from one look to the next is finished
SHARE = 40  # photos that one process takes at least. It also needs those after them in which their patches are looked for
STRIP = 7  # px. Straightening leaves strips without a picture. Patches nearer than this to the edge of the real photo are refused


class Straight:
    """Photos and pixels without the camera's errors. numbers: what the camera check found, see Bend. size: width and height of a photo."""

    def __init__(self, camera, numbers, size):
        self.camera, self.numbers, self.size, self.bend = camera, np.asarray(numbers, float), np.array(size), Bend.of(numbers)
        u, v = (np.unique(np.r_[np.arange(0, s, 8), s-1]) for s in size)  # the shift is smooth, so a coarse grid is enough
        goal = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2).astype(float)
        self.maps, self.moves = [], []  # for each photo: where the pixels of the straight one lie in the real one, and how far away that is
        grid = np.stack(np.meshgrid(np.arange(size[0]), np.arange(size[1])), -1)
        for side in (0, 1):
            at = goal
            for _ in range(12):  # in the corners of a very wide lens this may not settle, and must not run away
                at = np.clip(goal+self._shift(at, side), -self.size, 2*self.size)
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


def targets(n, keys, gaps):
    """Where the patches of photo n are looked for: {later photo: how many key photos ahead}. As far ahead as these gaps between key photos,
    whether the photos there are key photos or not, and in the next photo (0, unless it is one of them). keys: numbers of the key photos."""
    count, out = np.arange(len(keys)), {}
    at = np.interp(n, keys, count)
    for gap in gaps:
        if at+gap <= count[-1]:
            out[int(np.interp(at+gap, count, keys)+.5)] = gap
    return out if n+1 in out else {n+1: 0, **out}


def _measure(job):
    """What the photos a to b-1 see, themselves and in later ones: {photo: patches in the own pair}, {(photo, photos later):
    (numbers of the patches found there, pixels)} in the real photos, and {photo: distance of the ground}."""
    source, a, b, P, camera, numbers, seed, dense, keys, gaps = job
    straight, held, own, views, ground = None, {}, {}, {}, {}
    ahead = {h: {t: gap for t, gap in targets(h, keys, gaps).items() if t < len(P)} for h in range(a, b)}
    hosts = {}
    for h, later in ahead.items():
        for t, gap in later.items():
            hosts.setdefault(t, []).append((h, gap))
    for t in sorted({*ahead, *hosts}):
        pair = [grey(x) for x in source.photo(t)]
        straight = straight or Straight(camera, numbers, pair[0].shape[::-1])
        pair = straight.photos(pair)
        view = prepare(*pair) if t in ahead else None
        large = view.large if view else [enlarge(light(x)) for x in pair]
        for h, gap in hosts.get(t, ()):
            k, names, first = held[h]
            W = np.linalg.inv(P[t]) @ P[h]
            pixels, found = k.patches.find_pair(large, W, k.good, k.least if gap <= max(NEXT) else k.least_later)
            found &= straight.inside(pixels)
            if gap == 0 and 1 in ahead[h].values():  # which patches count is decided one key photo ahead
                held[h] = k, None, (t, pixels, found)
                continue
            if names is None:  # chosen as the window chooses them
                order = np.random.default_rng([seed, h]).permutation(np.flatnonzero(found))
                used = k.far | np.isin(np.arange(len(found)), order[:MOST])
                own[h] = straight.back(k.seen[0][0][used])
                k, names, (pixels, found) = _only(k, used), np.arange(used.sum()), (pixels[used], found[used])
                if first:
                    there = first[2][used]
                    views[h, first[0]-h] = names[there].astype(np.int32), straight.back(first[1][used][there])
            views[h, t-h] = names[found].astype(np.int32), straight.back(pixels[found])
            if gap == max(NEXT):  # only far ones are looked for later
                far = k.far
                k, names = _only(k, far), names[far]
            held[h] = k, names, None
            if t == max(ahead[h]):
                del held[h]
        if view:
            k = keyframe(camera, view, straight.points(np.asarray(source.points(t), float)), dense)
            k.good &= straight.inside(k.seen[0][0])
            k.far &= k.good
            held[t], seen = (k, None, None), view.disparity[view.found]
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


def measure(source, P, camera, numbers, seed=42, dense=False, workers=1, keys=None):
    """What DriveRecord.arrays() gives, measured again. P: path that is nearly right. numbers: the camera's errors, see Bend.

    source.photo(k): the real photos of keyframe k. source.points(k): the left pixels where ASIFT's motions from it and to it had points,
    n x 2. With several workers it is sent to other processes, so it must be picklable. seed, dense: as in ReliefWindow.
    keys: numbers of the key photos, if P has the poses of all photos. Then k counts the photos, too.
    """
    last = len(P)-1  # the newest photo has no patches of its own yet
    rounds = min(max(last//(SHARE*workers), 1), 3)  # as many shares for every process, so that none waits long for the last ones
    share, (keys, gaps) = max(SHARE, -(-last//(rounds*workers))), (np.arange(len(P)), GAPS) if keys is None else (np.asarray(keys), REACH)
    jobs = [(source, a, min(a+share, last), P, camera, numbers, seed, dense, keys, gaps) for a in range(0, last, share)]
    if workers > 1:
        context = get_context('forkserver')
        theirs, ours = context.Pipe(duplex=False)
        with ours, ProcessPoolExecutor(workers, context, initializer=_begin, initargs=(theirs,)) as pool:
            parts = list(pool.map(_measure, jobs))
    else:
        parts = [_measure(x) for x in jobs]
    own, views, ground = ({k: v for part in parts for k, v in part[i].items()} for i in range(3))
    rows = [[] for _ in range(last)]
    for h, later in sorted(views):
        rows[h].append((np.full(len(views[h, later][0]), later, np.int32), *views[h, later]))
    gap, idx, pix = (np.concatenate(x) for x in zip(*(r for one in rows for r in one)))
    return dict(own=np.concatenate([own[h] for h in range(last)]), gap=gap, idx=idx, pix=pix, p0=np.cumsum([0]+[len(own[h]) for h in range(last)]),
                v0=np.cumsum([0]+[sum(len(r[0]) for r in one) for one in rows]), ground=np.array([ground[h] for h in sorted(ground)]))


def again(path, bent, camera, source, loops=(), seed=42, dense=False, weights=Weights(), workers=1, folder=None, say=None, done=1, keys=None, angles=0.):
    """The looks after the first one. Yields (Result, whether the path stays) after each, until it stays.

    path, bent: what the last look found. bent is None if the photos see no error of the camera. done: looks so far. loops, weights, workers, folder,
    say: as in WholeDrive. source, seed, dense, keys: as in measure. With keys, path and loops count all photos. angles: part by which the
    scale of all angles was off so far.
    """
    say, stays, bend = say or (lambda text: None), False, None if bent is None else Bend.of(bent)
    if keys is not None:
        weights = replace(weights, noise=NOISE)
        if bend:
            bend = Bend(fine=True)
            bent = bend.taken_over(bent)
    while not stays and done < LOOKS:
        right = scaled(camera, angles) if angles else camera
        data = measure(source, path, right, bent if bend else np.zeros(Bend().size), seed, dense, workers, keys)
        with WholeDrive(data, path, right, weights, workers, folder, say) as whole:
            more = whole.scale(loops, path, bend, bent) if keys is not None and loops else 0.
            if more:
                angles = (1+angles)*(1+more)-1
                whole.camera = scaled(camera, angles)
                say(f'the loops say that all angles are off by {100*angles:+.3f}%')
            new = whole.solve(loops, start=path, bend=bend, bent=bent)._replace(angles=angles)
        move, way = furthest(path, new.path), np.linalg.norm(np.diff(path[:, :3, 3], axis=0), axis=1).sum()
        path, bent, done, stays = new.path, new.bent if bend else None, done+1, bool(move < STAYS*way)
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
