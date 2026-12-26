"""Motion from patches of ground with their real shape, and from far landmarks. See DRIFT_PLAN.md. keyframe_vo.py uses it with relief=True.

Matching treats the ground inside a small patch as flat. Rocks and bumps then shift every match a little, always the same
way while the rover comes closer, and the path tilts. Here the keyframe's own photo pair gives the shape of the ground,
and a patch is moved with that shape before it is compared with a later photo. Patches far away are found again up to 30
keyframes later, which holds the direction.

ReliefWindow gets one keyframe at a time and never sees a later one. Poses map a keyframe's camera to the world, in
metres. Pixels count from the middle of the first pixel, so the camera's image centre must be right to a small fraction.
"""
from dataclasses import dataclass, field

import cv2 as cv
import numpy as np

from visual_slam.stereo_motion import refine
from visual_slam.window import solve_held

NEXT, LATER = (1, 2, 3), (6, 10, 15, 22, 30)  # keyframes after which patches are looked for, and far patches again
FAR = 12.  # px disparity below which a patch is far, about 16 m on the Moon rover
ALIKE, ALIKE_LATER = .95, .9  # least likeness of two patches, 1 = the same
DIFFER = 1.5  # with a noisy camera: a patch may differ this many times as much as its patches usually do between left and right
MOST = 600  # near patches of a keyframe in the window
LEAST = 100  # patches every pose needs. With fewer, for example in deep shadow, ASIFT's motion is better and stays
SCALE = .3  # px, errors far above it count little
CLOSE = 10  # px, side of the squares that get one far patch each, with dense=True. Otherwise 20
EDGE = 12  # px between a patch's middle and the edge of the photo
HALF, SUB = 5, 2  # patches of 11 x 11 pixels with 2 x 2 samples in each
UP = 4  # cv.remap rounds positions to 1/32 px, so patches are looked up in enlarged photos
STORED = 'at', 'near', 'middle', 'light', 'contrast'  # what Patches keeps of each patch

_whole, _parts = np.arange(-HALF, HALF+1), (np.arange(SUB)-(SUB-1)/2)/SUB
GRID = np.stack(np.meshgrid(_whole, _whole), -1).reshape(-1, 2)
FINE = (GRID[:, None]+np.stack(np.meshgrid(_parts, _parts), -1).reshape(-1, 2)).reshape(-1, 2)
LIGHT = 255*(np.arange(256, dtype=np.float32)/255)**2.2


def light(photo):
    """True light, slightly blurred. Photos store brightness on a curve, and blurring on that curve shifts edges."""
    return cv.GaussianBlur(LIGHT[photo], (0, 0), .5)


def grey(photo):
    return cv.cvtColor(photo, cv.COLOR_BGR2GRAY) if photo.ndim == 3 else photo


def likeness(own):
    """Least likeness of a patch in a later photo. own: that of the patches found in their own pair, taken at the same moment."""
    return min(ALIKE, 1-DIFFER*(1-float(np.median(own)))) if len(own) else ALIKE


def enlarge(image):
    return cv.resize(image, None, fx=UP, fy=UP, interpolation=cv.INTER_CUBIC)


def ground_shape(photos, lights):
    """Disparity of every left pixel, and where stereo itself found it. Holes are filled from their surroundings."""
    block = 5
    d = cv.StereoSGBM_create(0, 160, block, 8*block**2, 32*block**2, 1, 0, 5, 50, 2, cv.STEREO_SGBM_MODE_SGBM_3WAY).compute(*photos)
    d = d.astype(np.float32)/16
    found = d > .3
    w = found.astype(np.float32)
    around = cv.GaussianBlur(d*w, (0, 0), 4)/np.maximum(cv.GaussianBlur(w, (0, 0), 4), 1e-6)
    d = cv.medianBlur(np.where(found, d, around).astype(np.float32), 5)
    left, right = (x-cv.GaussianBlur(x, (0, 0), 6) for x in lights)
    v, u = np.mgrid[:d.shape[0], :d.shape[1]].astype(np.float32)
    look = lambda x: cv.remap(right, x, v, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    for _ in range(4):  # least squares for a small shift of the surroundings of every pixel
        slope = look(u-d+.5)-look(u-d-.5)
        top, bottom = (cv.GaussianBlur(x, (0, 0), 1.5) for x in (slope*(left-look(u-d)), slope*slope))
        d = d-np.clip(top/(bottom+4), -.5, .5)
    return d, found


def corners(image, found, cell=20, border=14):
    """The most textured pixel of every square, where stereo found the ground."""
    strength = cv.cornerMinEigenVal(image, 7)
    strength[~found] = 0
    strength[:border] = strength[-border:] = 0
    strength[:, :border] = strength[:, -border:] = 0
    rows, columns = (s//cell for s in image.shape)
    squares = strength[:rows*cell, :columns*cell].reshape(rows, cell, columns, cell).swapaxes(1, 2).reshape(rows*columns, -1)
    at, best, k = squares.argmax(1), squares.max(1), np.arange(rows*columns)
    xy = np.c_[k % columns*cell+at % cell, k//columns*cell+at//cell]
    return xy[best > .05*np.median(best[best > 0])] if best.any() else xy[:0]


def project(camera, u, v, near, W, right):
    """Where pixels with inverse depth `near` appear to a camera moved by W, in its left or its right photo."""
    f, (cx, cy), b = camera
    x, y = (u-cx)/f, (v-cy)/f
    X, Y, Z = (W[i, 0]*x+W[i, 1]*y+W[i, 2]+near*W[i, 3] for i in range(3))
    with np.errstate(all='ignore'):  # what lies in the camera's plane is refused later
        return f*(X-b*near*right)/Z+cx, f*Y/Z+cy


class Patches:
    """Patches around whole pixels of a left photo, each with the shape of its ground."""

    def __init__(self, camera, image, disparity, at):
        """image: from light(). at: n x 2 whole pixels, at least EDGE from the edge."""
        self.camera, self.at, fb = camera, at, camera[0]*camera[2]
        self.near = np.zeros((0, len(FINE)), np.float32)  # inverse depth of every sample
        if len(at):  # OpenCV refuses an empty list
            self.near = cv.remap(disparity, *self._samples(at), cv.INTER_LINEAR)/np.float32(fb)
        self.middle = disparity[at[:, 1], at[:, 0]][:, None]/fb
        t = image[at[:, 1:]+GRID[:, 1], at[:, :1]+GRID[:, 0]]
        self.light = t-t.mean(1, keepdims=True)
        self.contrast = np.linalg.norm(self.light, axis=1)

    @staticmethod
    def _samples(at):
        return (at[:, :1]+FINE[:, 0]).astype(np.float32), (at[:, 1:]+FINE[:, 1]).astype(np.float32)

    def keep(self, which):
        for name in STORED:
            setattr(self, name, getattr(self, name)[which])

    def find(self, image, W, right, which, block=96):
        """Pixel of every patch in another photo, whether it was found, and the likeness.

        image: from enlarge(). W: this left camera to the other left camera. right: the photo is the right one of its pair.
        which: patches to look for.
        """
        n = len(self.at)
        place, found, alike, ids = np.full((n, 2), np.nan), np.zeros(n, bool), np.zeros(n), np.flatnonzero(which)
        parts = [ids[k:k+block] for k in range(0, len(ids), block)]  # small parts stay in the cache of a core
        for i in parts:  # threads make it slower, 1.7 instead of .6 s per keyframe with six
            place[i], found[i], alike[i] = self._find(i, image, W, right)
        return place, found, alike

    def find_pair(self, images, W, which, least):
        """Left and right pixels in the pair of another keyframe, n x 4, and which patches both photos show on one row."""
        (a, one, s), (b, two, t) = (self.find(image, W, right, which) for image, right in zip(images, (False, True)))
        with np.errstate(invalid='ignore'):
            return np.c_[a, b], one & two & (np.abs(a[:, 1]-b[:, 1]) < 1) & (np.minimum(s, t) > least)

    def _find(self, ids, image, W, right, steps=10, h=.5):
        """Least squares for the shift of each patch from its predicted place. Brightness and contrast may differ."""
        at, n, up, off = self.at[ids], len(ids), np.float32(UP), np.float32((UP-1)/2)
        start = np.c_[project(self.camera, at[:, :1], at[:, 1:], self.middle[ids], W, right)]
        X, Y = project(self.camera, *self._samples(at), self.near[ids], W.astype(np.float32), right)
        height, width = (s//UP for s in image.shape)
        ahead = (at-self.camera[1]) @ W[2, :2]/self.camera[0]+W[2, 2]+self.middle[ids, 0]*(W[2, 3]-self.camera[2]) > 0  # not nearer than the cameras are apart
        active = ahead & (np.minimum(X, Y).min(1) > 3) & (X.max(1) < width-4) & (Y.max(1) < height-4) & (self.contrast[ids] > 1)
        shift, alike, done = np.zeros((n, 2)), np.zeros(n), np.zeros(n, bool)
        for _ in range(steps):
            i = np.flatnonzero(active)
            if not len(i):
                break
            s = shift[i].astype(np.float32)
            x, y = up*(X[i]+s[:, :1])+off, up*(Y[i]+s[:, 1:])+off

            def look(dx, dy):
                p = cv.remap(image, x+np.float32(UP*dx), y+np.float32(UP*dy), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
                p = p.reshape(len(i), len(GRID), -1).mean(2)
                return p-p.mean(1, keepdims=True)
            here, own, contrast = look(0, 0).astype(float), self.light[ids[i]].astype(float), self.contrast[ids[i]].astype(float)
            size = np.maximum(np.linalg.norm(here, axis=1), 1e-9)
            both = (here*own).sum(1)
            alike[i], gain = both/(size*contrast), both/size**2
            J = np.stack([look(h, 0)-look(-h, 0), look(0, h)-look(0, -h)], 2)*gain[:, None, None]/(2*h)
            A = np.einsum('nki,nkj->nij', J, J)
            clear = np.linalg.eigvalsh(A)[:, 0] > 2e-3*contrast**2
            move = np.zeros((len(i), 2))
            side = np.einsum('nki,nk->ni', J[clear], (own-gain[:, None]*here)[clear])
            move[clear] = np.linalg.solve(A[clear], side[..., None])[..., 0]
            shift[i] += move
            still = np.abs(move).max(1) < 5e-3
            done[i[clear & still]] = True
            active[i[~clear | still | (np.abs(shift[i]).max(1) > 2.5)]] = False
        return start+shift, done & (alike > .8), alike


@dataclass
class View:
    """A photo pair, ready for matching. Needs no motion, so it can be prepared while ASIFT still works."""
    light: np.ndarray  # left
    large: list  # left and right, enlarged
    disparity: np.ndarray
    found: np.ndarray


def prepare(left, right):
    left, right = grey(left), grey(right)
    lights = [light(x) for x in (left, right)]
    return View(lights[0], [enlarge(x) for x in lights], *ground_shape((left, right), lights))


@dataclass
class Keyframe:
    patches: Patches
    good: np.ndarray  # found in the own right photo
    far: np.ndarray
    seen: dict  # keyframes later: (left and right pixels n x 4, found)
    near: np.ndarray = field(default=None)  # the patches the window uses
    least: float = ALIKE  # likeness that its patches need in the next photos

    @property
    def least_later(self):
        return self.least-(ALIKE-ALIKE_LATER)

    def forget_near(self):
        which = self.far
        self.patches.keep(which)
        self.seen = {gap: (q[which], found[which]) for gap, (q, found) in self.seen.items()}
        self.good, self.far, self.near = self.good[which], self.far[which], None


def keyframe(camera, view, points, dense=False):
    """A keyframe with its patches: around these left pixels (n x 2) and around the best corners. dense: see ReliefWindow."""
    far = [corners(view.light, view.found & (view.disparity < FAR), cell=CLOSE)] if dense else []
    at = np.unique(np.concatenate([points.round().astype(int), corners(view.light, view.found), *far]), axis=0)
    height, width = view.light.shape
    at = at[((at > EDGE) & (at < (width-EDGE-1, height-EDGE-1))).all(1)]
    patches, side = Patches(camera, view.light, view.disparity, at), 2*HALF+1
    measured = cv.blur(view.found.astype(np.float32), (side, side))[at[:, 1], at[:, 0]] >= .8
    right, found, alike = patches.find(view.large[1], np.eye(4), True, measured)
    with np.errstate(invalid='ignore'):
        found &= np.abs(right[:, 1]-at[:, 1]) < 1
        least = likeness(alike[found])
        good = found & (alike > least)
        return Keyframe(patches, good, good & (at[:, 0]-right[:, 0] < FAR), {0: (np.c_[at, right], good)}, least=least)


class ReliefWindow:
    """Give every keyframe to add(). The last `window` poses of the path are refined together, older ones stay."""

    def __init__(self, camera, seed=42, window=5, dense=False):
        """camera: focal length, image centre (x, y), distance between the two cameras in metres. dense: far ground gets a patch in every
        square of CLOSE px. The far patches tell the direction, because they stay in view longest."""
        if window <= max(NEXT):
            raise ValueError(f'The window must hold more than {max(NEXT)} keyframes')
        self.camera, self.seed, self.window, self.dense = camera, seed, window, dense
        self.poses, self.keyframes, self.notes = [], {}, []
        self.view, self.asift = None, np.zeros((0, 2))  # of the newest keyframe: its photos, and the left pixels ASIFT used

    def add(self, view, motion=None, pixels=None):
        """The next keyframe. Returns its pose.

        view: from prepare(). motion: ASIFT's, from this camera to the last one. pixels: the n x 8 pixels it used, last
        keyframe first.
        """
        j = len(self.poses)
        if j == 0:
            self.poses.append(np.eye(4))
        else:
            self.keyframes[j-1] = self._keyframe(pixels[:, :2])
            self.asift = pixels[:, 4:6]
            T, moved = self._motion(j, view.large, motion)
            self.poses.append(self.poses[-1] @ T)
            self._look_back(j, view.large)
            self.notes.append((moved, *self._refine(j)))
        self.view = view
        return self.poses[-1].copy()

    def state(self):
        """Everything but the newest photos, as plain arrays. restore() continues exactly."""
        data = dict(poses=np.array(self.poses), notes=np.array(self.notes, int).reshape(-1, 5), asift=self.asift, held=np.array(list(self.keyframes), int))
        for j, k in self.keyframes.items():
            for name in STORED:
                data[f'{j}_{name}'] = getattr(k.patches, name)
            data[f'{j}_good'], data[f'{j}_far'], data[f'{j}_least'] = k.good, k.far, k.least
            if k.near is not None:
                data[f'{j}_used'] = k.near
            for gap, (pixels, found) in k.seen.items():
                data[f'{j}_pixels_{gap}'], data[f'{j}_found_{gap}'] = pixels, found
        return data

    def restore(self, data, view):
        """data: from state(). view: from prepare(), of the newest keyframe."""
        if self.poses:
            raise ValueError('Restore needs a new instance')
        self.poses, self.notes, self.asift, self.view = list(data['poses']), [tuple(n) for n in data['notes'].tolist()], data['asift'], view
        for j in data['held'].tolist():
            patches = Patches(self.camera, view.light, view.disparity, np.zeros((0, 2), int))
            for name in STORED:
                setattr(patches, name, data[f'{j}_{name}'])
            seen = {gap: (data[f'{j}_pixels_{gap}'], data[f'{j}_found_{gap}']) for gap in (0,)+NEXT+LATER if f'{j}_found_{gap}' in data}
            self.keyframes[j] = Keyframe(patches, data[f'{j}_good'], data[f'{j}_far'], seen, data.get(f'{j}_used'), float(data.get(f'{j}_least', ALIKE)))

    def _keyframe(self, ahead):
        """The last keyframe with its patches. Its ASIFT points are complete now: from the motions to it and from it."""
        return keyframe(self.camera, self.view, np.concatenate([self.asift, ahead]), self.dense)

    def _motion(self, j, large, motion):
        """The last keyframe's patches, found from ASIFT's motion, refine it."""
        last = self.keyframes[j-1]
        last.seen[1] = pixels, found = last.patches.find_pair(large, np.linalg.inv(motion), last.good, last.least)
        T, ok = refine(last.seen[0][0][found], pixels[found], motion, *self.camera, scale=SCALE) if found.sum() >= LEAST else (motion, False)
        order = np.random.default_rng([self.seed, j-1]).permutation(np.flatnonzero(found))
        last.near = np.isin(np.arange(len(found)), order[:MOST])
        return (T if ok else motion), ok

    def _look_back(self, j, large):
        """Older patches in the newest photos, starting from the path so far."""
        for gap in NEXT[1:]+LATER:
            old = self.keyframes.get(j-gap)
            if old:
                which = old.near | old.far if gap in NEXT else old.far
                W = np.linalg.inv(self.poses[j]) @ self.poses[j-gap]
                old.seen[gap] = old.patches.find_pair(large, W, which, old.least if gap in NEXT else old.least_later)

    def _refine(self, j):
        """The last poses and all patches they see, solved together.

        Returns whether they were moved, the near and far patches used, and how many the weakest pose has.
        """
        low, rows, count = max(0, j-self.window+1), [], [0, 0]
        self.keyframes.pop(j-max(LATER)-1, None)
        for a, k in self.keyframes.items():
            if a >= low:
                which = k.near
            else:
                if k.near is not None:
                    k.forget_near()
                which = np.zeros(len(k.far), bool)
                for gap in LATER:  # far patches seen again by a pose that may move
                    if gap in k.seen and a+gap > low:
                        which |= k.seen[gap][1]
            number = sum(count)+np.cumsum(which)-1
            count[a < low] += int(which.sum())
            for gap, (pixels, found) in k.seen.items():
                s = which & found
                rows.append((number[s], np.full(s.sum(), a+gap), pixels[s]))
        point, frame, pixels = (np.concatenate(x) for x in zip(*rows))
        first = min(low, frame.min()) if len(frame) else low
        fewest = int(np.bincount(frame-first, minlength=len(self.poses)-first)[low+1-first:].min())
        new, ok = solve_held(self.poses[first:], low+1-first, point, frame-first, pixels, *self.camera, scale=SCALE) if fewest >= LEAST else (None, False)
        if ok:
            self.poses[low+1:] = list(new[low+1-first:])
        return ok, *count, fewest
