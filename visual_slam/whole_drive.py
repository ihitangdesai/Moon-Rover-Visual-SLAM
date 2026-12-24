"""The whole drive weighed at once: all poses, all patches, loops, and what the camera's calibration misses. See GLOBAL_BA_PLAN.md.

The patches come from DriveRecord. Each keyframe with its patches becomes one condensed link to the keyframes that saw
them: the patches are solved and removed, and what stays is how they want these poses to lie, and how firmly. A link
knows relative poses only, so it stays good when a loop bends the whole path, and only the poses are solved again.

Poses are camera to world in metres, camera is (f in px, (cx, cy) in px, baseline in m). Not used by the pipeline yet.
"""
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import os
import shutil
import tempfile
import threading

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation

from visual_slam.drive_record import apart

STORED = 'own', 'gap', 'idx', 'pix', 'p0', 'v0'  # what is needed from DriveRecord.arrays()
LEAST = 20  # patches that a keyframe needs for a link
STEPS = 6  # of the solution of each patch
TOGETHER = 8  # keyframes per job of a process
LOOK_BACK = 3  # rounds that tell where the solution is heading
LEASH = 1.  # px, freedom of each of the camera's numbers before the photos have told how much it needs

# host: keyframe number. others: numbers of the keyframes that saw its patches. rest: their poses in the host's camera when
# the link was made. A: how firmly, v: the pull, for moves of the others (turn, step, in their own axes) and the camera's
# numbers. cost: of the patches. bent: the camera's numbers when the link was made.
Link = namedtuple('Link', 'host others rest A v cost bent')
# cost: all errors at the end, before: at the start. photos: those of the patches alone. leash: px, the freedom that each of the camera's numbers earned.
Result = namedtuple('Result', 'path bent leash cost photos before notes loops dropped')


@dataclass(frozen=True)
class Weights:
    patch: float = .2  # px, errors of a patch far above it count little. One judgement per patch, over all photos that saw it
    chain: tuple = .05, .3  # m, degrees: how far a step may leave the driven one. Holds the path together where few patches do
    loop: tuple = .05, .3  # m, degrees: how exact a loop is that does not say it itself
    clear: float = .01  # the camera's numbers are used only if the photo error falls by this part
    enough: float = .02  # m, finished when no pose moves further
    rounds: int = 12
    miss: float = .3  # m, loops missed by more are dropped, until all fit. See WholeDrive.solve

    def sized(self, unit):
        """The same weights for a drive on which a metre means this much. See drive_record.unit."""
        return self if unit == 1 else replace(self, chain=(self.chain[0]*unit, self.chain[1]), loop=(self.loop[0]*unit, self.loop[1]), enough=self.enough*unit, miss=self.miss*unit)


# ---------- What the camera's calibration misses ----------

def _powers(low, high):
    return [(a, n-a) for n in range(low, high+1) for a in range(n, -1, -1)]


# Shapes of the errors that real cameras have. {(0 for x or 1 for y, power of x, power of y): factor}, places count from the photo's centre
LENS = (
    {(0, 3, 0): 1, (0, 1, 2): 1, (1, 2, 1): 1, (1, 0, 3): 1},  # bent, r^2 (x, y)
    {(0, 5, 0): 1, (0, 3, 2): 2, (0, 1, 4): 1, (1, 4, 1): 1, (1, 2, 3): 2, (1, 0, 5): 1},  # bent mostly at the edge, r^4 (x, y)
    {(0, 2, 0): 3, (0, 0, 2): 1, (1, 1, 1): 2}, {(0, 1, 1): 2, (1, 2, 0): 1, (1, 0, 2): 3})  # off-centre, two ways
RIGHT = (
    {(0, 0, 0): 1, (0, 2, 0): 1, (1, 1, 1): 1}, {(1, 0, 0): 1, (0, 1, 1): 1, (1, 0, 2): 1}, {(0, 0, 1): -1, (1, 1, 0): 1},  # turned, three ways
    {(0, 0, 0): 1}, {(1, 0, 0): 1},  # shifted
    {(0, 1, 0): 1, (1, 0, 1): 1}, {(0, 1, 0): 1, (1, 0, 1): -1}, {(0, 0, 1): 1, (1, 1, 0): 1})  # longer, stretched, slanted
CENTRE = {(0, 2, 0): 1, (1, 1, 1): 1}, {(0, 1, 1): 1, (1, 0, 2): 1}  # what a moved centre in both photos looks like


class Bend:
    """A smooth shift of the pixels, the same in every photo pair. 34 numbers in px, each for one shape.

    First the shapes of LENS, in both photos alike and in opposite directions, then those of RIGHT, for the right camera only.
    Then 18 for all other smooth shifts up to degree 3. The left camera keeps its centre, focal length and direction from the
    file, because a change of those looks like another path. So do the two patterns of CENTRE.
    """

    def __init__(self):
        low = [(c, a, b) for c in (0, 1) for a, b in _powers(2, 3)]+[(c, a, b) for c in (2, 3) for a, b in _powers(0, 3)]
        self.terms = low+[(c, a, b) for c in range(4) for a, b in _powers(5, 5) if b % 2 == c % 2]
        shapes = [self._column(s, sign) for s in LENS for sign in (1, -1)]+[self._column(s, 1, left=0) for s in RIGHT]
        known = [self._column(s, 1) for s in CENTRE]+[s for s in shapes if not s[len(low):].any()]
        base, rest = np.linalg.qr(np.stack(known, 1))[0], []
        for _ in range(len(low)-len(known)):  # what the shapes leave over, always in the same order
            free = np.eye(len(self.terms))[:, :len(low)]
            free -= base @ (base.T @ free)
            free = free[:, np.linalg.norm(free, axis=0).round(9).argmax()]
            rest.append(free/np.linalg.norm(free))
            base = np.c_[base, rest[-1]]
        self.mix = np.stack(shapes+rest, 1)
        self.size = self.mix.shape[1]

    def _column(self, shape, right, left=1):
        out = np.zeros(len(self.terms))
        for (c, a, b), s in shape.items():
            if left:
                out[self.terms.index((c, a, b))] = s
            out[self.terms.index((c+2, a, b))] = s*right
        return out/np.linalg.norm(out)

    def basis(self, pixels, camera):
        """n x 4 x size: how each number moves the four pixel values."""
        f, (cx, cy), _ = camera
        out = np.zeros((len(pixels), 4, len(self.terms)))
        places = [((pixels[:, 2*s]-cx)/f, (pixels[:, 2*s+1]-cy)/f) for s in (0, 1)]
        for k, (c, a, b) in enumerate(self.terms):
            x, y = places[c//2]
            out[:, c, k] = x**a*y**b
        return out @ self.mix


# ---------- One keyframe and its patches ----------

def _skew(v):
    S = np.zeros((*v.shape, 3))
    S[..., 0, 1], S[..., 0, 2], S[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    return S-S.swapaxes(-1, -2)


def _look(x, i, R, t, seen, camera):
    """Each view of each patch. x: direction in the host's photo and inverse depth. Place, first number of the right photo's place, errors in px."""
    f, (cx, cy), b = camera
    D = R[:, :, 0]*x[i, :1]+R[:, :, 1]*x[i, 1:2]+R[:, :, 2]+x[i, 2:]*t
    D[:, 2] = np.maximum(D[:, 2], .02)
    right, row = D[:, 0]-b*x[i, 2], f*D[:, 1]/D[:, 2]+cy
    return D, right, seen-np.stack([f*D[:, 0]/D[:, 2]+cx, row, f*right/D[:, 2]+cx, row], 1)


def _slopes(D, right, R, t, camera):
    """How the four pixel values move with the place, and with the patch's three numbers."""
    f, _, b = camera
    z, o = 1/D[:, 2], np.zeros(len(D))
    row = np.stack([o, f*z, -f*D[:, 1]*z*z], 1)
    J = np.stack([np.stack([f*z, o, -f*D[:, 0]*z*z], 1), row, np.stack([f*z, o, -f*right*z*z], 1), row], 1)
    depth = (J @ t[:, :, None])[:, :, 0]
    depth[:, 2] -= f*b*z
    return J, np.concatenate([J @ R[:, :, :2], depth[:, :, None]], 2)


def condense(own, view, idx, pix, W, camera, scale, bend=None, bent=np.zeros(0)):
    """own: n x 4 pixels of the patches in the host pair. view, idx, pix: camera number, patch number and pixels of every later view.

    W: host camera to each other camera. Returns (A, v, cost) of a Link.
    """
    f, (cx, cy), b = camera
    n, m, K, c2 = len(own), len(W), len(bent), scale**2
    order = np.argsort(np.r_[np.arange(n), idx], kind='stable')  # all views of a patch together, the host's first
    i, k, seen = np.r_[np.arange(n), idx][order], np.r_[np.full(n, m), view][order], np.r_[own, pix][order]
    starts = np.flatnonzero(np.r_[True, np.diff(i) > 0])
    total = lambda rows: np.add.reduceat(rows, starts, axis=0)
    R, t = np.r_[W[:, :3, :3], np.eye(3)[None]][k], np.r_[W[:, :3, 3], np.zeros((1, 3))][k]
    if K:
        F = bend.basis(seen, camera)
        seen = seen-F @ bent
    first = seen[starts]
    x = np.c_[(first[:, 0]-cx)/f, (first[:, 1]-cy)/f, np.maximum(first[:, 0]-first[:, 2], .05)/(f*b)]
    tr = lambda J: J.swapaxes(1, 2)

    def look(x):
        D, right, r = _look(x, i, R, t, seen, camera)
        return D, right, r, total((r*r).sum(1))

    def normal(J, r):
        return total(tr(J) @ J), total((tr(J) @ r[:, :, None])[:, :, 0])
    now, damping = look(x), np.full(n, 1e-4)
    for _ in range(STEPS):  # one judgement per patch does not move its own best place, so no weights are needed here
        H, g = normal(_slopes(*now[:2], R, t, camera)[1], now[2])
        H += (damping[:, None]*np.einsum('nii->ni', H)+1e-12)[:, :, None]*np.eye(3)
        step = np.linalg.solve(H, g[:, :, None])[:, :, 0]
        new = x+step
        new[:, 2] = np.maximum(new[:, 2], 1e-7)
        better = look(new)[3] <= now[3]
        x, damping = np.where(better[:, None], new, x), np.where(better, damping/10, damping*10)
        now = look(x)
        if np.abs(step[better]).max(initial=0) < 1e-9:
            break
    D, right, r, S = now
    J, Jx = _slopes(D, right, R, t, camera)
    H, g = normal(Jx, r)
    w, moves = 1/(1+S/c2), k < m
    # Slopes for a small turn and step of the other camera, in its own axes
    B = np.concatenate([J[moves] @ _skew(D[moves]), -J[moves]*x[i[moves], 2][:, None, None]], 2)
    C, pull, A = np.zeros((n, 6*m+K, 3)), np.zeros((n, 6*m+K)), np.zeros((6*m+K, 6*m+K))
    blocks, sides, at = np.zeros((n, m, 6, 3)), np.zeros((n, m, 6)), (i[moves], k[moves])
    blocks[at], sides[at] = tr(B) @ Jx[moves], (tr(B) @ r[moves][:, :, None])[:, :, 0]
    C[:, :6*m], pull[:, :6*m] = blocks.reshape(n, 6*m, 3), sides.reshape(n, 6*m)
    weigh = w[i][:, None, None]
    BB = (tr(B) @ B)*weigh[moves]
    for a in range(m):
        A[6*a:6*a+6, 6*a:6*a+6] = BB[k[moves] == a].sum(0)
    if K:
        C[:, 6*m:], pull[:, 6*m:] = total(tr(F) @ Jx), total((tr(F) @ r[:, :, None])[:, :, 0])
        A[6*m:, 6*m:] = np.tensordot(F*weigh, F, ((0, 1), (0, 1)))
        BF = tr(B) @ (F*weigh)[moves]
        for a in range(m):
            A[6*a:6*a+6, 6*m:] = BF[k[moves] == a].sum(0)
        A[6*m:, :6*m] = A[:6*m, 6*m:].T
    inverse = np.linalg.inv(H+(1e-9*np.einsum('nii->n', H)+1e-12)[:, None, None]*np.eye(3))
    CK = C @ inverse
    flat = lambda X: X.swapaxes(0, 1).reshape(6*m+K, 3*n)
    A -= flat(CK*w[:, None, None]) @ flat(C).T
    return A, w @ (pull-(CK @ g[:, :, None])[:, :, 0]), float(c2*np.log1p(S/c2).sum())


def host_link(data, j, poses, first, camera, scale, bend=None, bent=np.zeros(0)):
    """Link of keyframe j, or None if too few of its patches were seen again. poses: from keyframe `first` on."""
    (p, q), (a, b) = data['p0'][j:j+2], data['v0'][j:j+2]
    gap, idx, pix = (np.asarray(data[n][a:b]) for n in ('gap', 'idx', 'pix'))
    there = gap+j-first < len(poses)
    names, idx = np.unique(idx[there], return_inverse=True)
    if len(names) < LEAST:
        return None
    gaps, view = np.unique(gap[there], return_inverse=True)
    own, others = np.asarray(data['own'][p:q][names], float), poses[j-first+gaps]
    rest = np.linalg.inv(poses[j-first]) @ others
    A, v, cost = condense(own, view, idx, pix[there].astype(float), np.linalg.inv(rest), camera, scale, bend, bent)
    return Link(j, j+gaps, rest, A, v, cost, bent)


@lru_cache(2)
def _opened(folder):
    return {n: np.load(Path(folder)/f'{n}.npy', mmap_mode='r') for n in STORED}


def _host_links(job):
    source, hosts, *rest = job
    data = source if isinstance(source, dict) else _opened(source)
    return [x for x in (host_link(data, j, *rest) for j in hosts) if x]


def earned(S, t, held, c2, rounds=300):
    """How firmly each of the camera's numbers is held to zero, learnt from the photos themselves (empirical Bayes, MacKay's rule).

    The photos alone ask for numbers x with S x = t. One they hardly ask for ends near zero, one they clearly ask for is free.
    held: c2/leash^2, where to start from.
    """
    for _ in range(rounds):
        V = np.linalg.inv(S+np.diag(held))
        x, sure = V @ t, np.clip(1-held*np.diag(V), 1e-9, 1)
        new = np.clip(c2*sure/np.maximum(x*x, 1e-12), 1e-4*c2, 1e4*c2)  # leash between .01 and 100 px
        far, held = np.abs(np.log(new/held)).max(), new
        if far < 1e-3:
            break
    return held


def firm(old, new, motion, sizes, scale, K, firmness=None):
    """Link with a known motion from camera new to camera old, off by about sizes (m, degrees), or as firm as given (6 x 6, 1/rad^2 and 1/m^2)."""
    A = np.zeros((6+K, 6+K))
    A[:6, :6] = scale**2*(np.diag(np.r_[np.full(3, np.radians(sizes[1])**-2), np.full(3, sizes[0]**-2.)]) if firmness is None else firmness)
    return Link(int(old), np.array([int(new)]), np.asarray(motion, float)[None], A, np.zeros(6+K), 0., np.zeros(K))


# ---------- All keyframes ----------

class Links:
    """All links of a drive, those with equally many poses side by side, so that they are added up in one go."""

    def __init__(self, links, count):
        self.count, self.groups, by = count, [], {}
        for x in links:
            by.setdefault(len(x.others), []).append(x)
        for _, same in sorted(by.items()):
            for k in range(0, len(same), TOGETHER*64):  # in parts, for less memory
                group = Link(*(np.array(x) for x in zip(*same[k:k+TOGETHER*64])))
                self.groups.append((group, np.c_[group.host, group.others]))
        keys = np.concatenate([(at[:, :, None]*count+at[:, None, :]).ravel() for _, at in self.groups])
        names, where = np.unique(keys, return_inverse=True)  # every pair of poses that some link connects
        self.order, self.first = np.argsort(where, kind='stable'), np.r_[0, np.cumsum(np.bincount(where))[:-1]]
        self.column, self.row = names % count, np.r_[0, np.cumsum(np.bincount(names//count, minlength=count))]

    def pulls(self, P, bent):
        """For each group: its links, its poses, their motions now, and how far these are from the links' own (n x 6m, turn and step)."""
        inverse = np.linalg.inv(P)
        for x, at in self.groups:
            T = inverse[x.host][:, None] @ P[x.others]
            back = x.rest[..., :3, :3].swapaxes(-1, -2)
            Q = back @ T[..., :3, :3]
            w = Rotation.from_matrix(Q.reshape(-1, 3, 3)).as_rotvec().reshape(*x.others.shape, 3)
            step = (back @ (T[..., :3, 3]-x.rest[..., :3, 3])[..., None])[..., 0]
            e = np.c_[np.concatenate([w, step], 2).reshape(len(at), -1), bent-x.bent]
            yield x, at, T, back, Q, w, e, (x.A @ e[:, :, None])[:, :, 0]

    def change(self, P, bent):
        """What the links cost at these poses, more than where they were made."""
        return float(sum((e*Ae).sum()-2*(x.v*e).sum() for x, *_, e, Ae in self.pulls(P, bent)))

    def equations(self, P, bent):
        """Normal equations for small moves of all poses and the camera's numbers: poses, border, camera, and both right sides."""
        K, blocks = len(bent), []
        g, border, corner, side = np.zeros((self.count, 6)), np.zeros((self.count, 6, K)), np.zeros((K, K)), np.zeros(K)
        for x, at, T, back, Q, w, e, Ae in self.pulls(P, bent):
            n, m = x.others.shape
            S = _skew(w)
            Jr = np.eye(3)+S/2+S @ S/12  # inverse right Jacobian of a small turn
            M, a = np.zeros((n, m, 6, m+1, 6)), np.arange(m)  # moves of the host, then of the others
            M[:, :, :3, 0, :3] = -Jr @ T[..., :3, :3].swapaxes(-1, -2)
            M[:, :, 3:, 0, 3:], M[:, :, 3:, 0, :3] = -back, back @ _skew(T[..., :3, 3])
            M[:, a, :3, a+1, :3], M[:, a, 3:, a+1, 3:] = Jr.swapaxes(0, 1), Q.swapaxes(0, 1)
            M = M.reshape(n, 6*m, 6*m+6)
            Mt, u = M.swapaxes(1, 2), x.v-Ae
            np.add.at(g, at, (Mt @ u[:, :6*m, None]).reshape(n, m+1, 6))
            blocks.append((Mt @ (x.A[:, :6*m, :6*m] @ M)).reshape(n, m+1, 6, m+1, 6).swapaxes(2, 3).reshape(-1, 6, 6))
            if K:
                side += u[:, 6*m:].sum(0)
                corner += x.A[:, 6*m:, 6*m:].sum(0)
                np.add.at(border, at, (Mt @ x.A[:, :6*m, 6*m:]).reshape(n, m+1, 6, K))
        blocks = np.add.reduceat(np.concatenate(blocks)[self.order], self.first, axis=0)
        H = sparse.bsr_matrix((blocks, self.column, self.row), shape=(6*self.count, 6*self.count)).tocsc()
        return H, border.reshape(6*self.count, K), corner, g.ravel(), side

    def relax(self, P, bent, held=np.zeros(0), steps=3, damping=0., learn=0.):
        """Poses that fit the links as they are. The first pose is held. held: how firmly each of the camera's numbers is held to
        zero. learn: c2 of earned, to learn that as well. Returns poses, numbers, held."""
        for _ in range(steps):
            H, B, D, g, h = self.equations(P, bent)
            H, B, g = H[6:, 6:], B[6:], g[6:]
            solver = splu((H+sparse.diags(damping*H.diagonal()+1e-9)).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.,
                          options=dict(SymmetricMode=True))
            y, change = solver.solve(g), np.zeros(len(bent))
            if len(bent):
                X = solver.solve(B)
                S, s = D-B.T @ X, h-B.T @ y  # what the photos ask for, with the path free to follow
                if learn:
                    held = earned((S+S.T)/2, s+S @ bent, held, learn)
                change = np.linalg.solve(S+np.diag(held+damping*np.diag(D)), s-held*bent)
                y -= X @ change
            P, bent = moved(P, np.r_[np.zeros(6), y]), bent+change
            if np.abs(y).max() < 3e-5 and np.abs(change).max(initial=0) < 1e-3:
                break
        return P, bent, held


def difference(P, Q):
    """The small moves (turn, step, in each pose's own axes) that lead from P to Q. The opposite of moved."""
    M = np.linalg.inv(P) @ Q
    return np.c_[Rotation.from_matrix(M[:, :3, :3]).as_rotvec(), M[:, :3, 3]].ravel()


def moved(P, d):
    d, Q = d.reshape(-1, 6), P.copy()
    Q[:, :3, 3] += (P[:, :3, :3] @ d[:, 3:, None])[:, :, 0]
    Q[:, :3, :3] = P[:, :3, :3] @ Rotation.from_rotvec(d[:, :3]).as_matrix()
    return Q


def furthest(P, Q):
    """m, the largest move of a pose."""
    return float(np.linalg.norm(Q[:, :3, 3]-P[:, :3, 3], axis=1).max())


def ahead(past):
    """Where the rounds are heading (Anderson acceleration). Each one alone covers only a part of the way that is left.

    past: for the last rounds, where each one led (poses, camera's numbers) and how far that was, (n+1) x 6 values and the numbers.
    """
    Q, bent, last = past[-1]
    count = 6*len(Q)
    size = np.r_[np.tile([10.]*3+[1.]*3, len(Q)), np.full(len(bent), .1)]  # 1 m counts like .1 rad and 10 px
    shorter = np.stack([last-far for *_, far in past[:-1]], 1)*size[:, None]
    share = np.linalg.lstsq(shorter, last*size, rcond=1e-6)[0]
    on = sum(s*np.r_[difference(P, Q), bent-b] for s, (P, b, _) in zip(share, past))
    return moved(Q, -on[:count]), bent-on[count:]


def leave_with(main, folder=None):
    """In every process of the pool. main: a pipe that only the main process can close. If that one is stopped or crashes, its helpers would
    otherwise stay, with all their memory."""
    def watch():
        try:
            main.recv()
        except EOFError:
            if folder:
                shutil.rmtree(folder, ignore_errors=True)
            os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


class WholeDrive:
    """data: arrays() of DriveRecord. driven: its path. folder: for the patches while several processes work. Use it in a with statement."""

    def __init__(self, data, driven, camera, weights=Weights(), workers=1, folder=None, say=None):
        self.driven, self.camera, self.weights, self.say = np.array(driven, float), camera, weights, say or (lambda text: None)
        self.pool = self.folder = None
        self.source = data
        if workers > 1:
            self.folder = tempfile.TemporaryDirectory(dir=folder, prefix='whole_drive_')
            for name in STORED:
                np.save(Path(self.folder.name)/f'{name}.npy', data[name])
            context = get_context('forkserver')
            theirs, self.alive = context.Pipe(duplex=False)
            self.source, self.pool = self.folder.name, ProcessPoolExecutor(workers, context, initializer=leave_with, initargs=(theirs, self.folder.name))
        self.later = int(np.max(data['gap'], initial=1))  # keyframes after which a patch may still be seen

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.pool:
            self.pool.shutdown()
            self.folder.cleanup()

    def measure(self, P, bent, bend, known):
        """Links of all keyframes at these poses, with the known ones, the total cost, and that of the patches alone."""
        jobs = [(self.source, range(a, min(a+TOGETHER, len(P)-1)), P[a:a+TOGETHER+self.later], a, self.camera, self.weights.patch, bend, bent)
                for a in range(0, len(P)-1, TOGETHER)]
        found = [x for part in (self.pool.map if self.pool else map)(_host_links, jobs) for x in part]
        photos = float(sum(x.cost for x in found))
        return Links(found+known, len(P)), photos+Links(known, len(P)).change(P, bent), photos

    def checked(self, loops=()):
        """Solved with the camera as its file says, and with its errors found as well. Returns the one to use, and both.

        The camera's errors are used only if the photos then fit clearly better."""
        plain = self.solve(loops)
        more = self.solve(loops, start=plain.path, bend=Bend())
        return more if more.photos < (1-self.weights.clear)*plain.photos else plain, plain, more

    def solve(self, loops=(), start=None, bend=None, bent=None):
        """loops: (new keyframe, old keyframe, motion new camera to old camera), and how firmly each holds, if known (see firm).
        bend: a Bend, to find the camera's errors as well. bent: its numbers to start from, if a look before has found some.

        Every patch is measured again at the new poses until no pose moves by more than weights.enough. At first all loops hold alike, and
        loosely. So a wrong one is missed and dropped, until all fit: wrong ones that agree hide each other. Only then each one holds as
        firmly as it says. Before, a wrong one would pull the path along and nobody would notice. Dropped ones that fit this path come back:
        a wrong one beside them, or loops that all pull alike, had bent it away from them.
        """
        loops, P, bent = list(loops), np.array(self.driven if start is None else start, float), np.zeros(bend.size if bend else 0) if bent is None else np.array(bent, float)
        held = np.full(len(bent), (self.weights.patch/LEASH)**2)
        firmly = any(A is not None for x in loops for A in x[3:])
        dropped, before, notes = [], None, []
        while True:
            P, bent, held, cost, photos, first, more = self._solve([x[:3] for x in loops], P, bend, bent, held)
            before, notes = first if before is None else before, notes+more
            fit, bad = self._sorted(loops, P)
            if not bad:
                break
            self.say(f'{len(bad)} of {len(loops)} loops missed by more than {self.weights.miss} m, dropped')
            loops, dropped = fit, dropped+bad
        if firmly:
            P, bent, held, cost, photos, _, more = self._solve(loops, P, bend, bent, held)
            notes += more
            back, still = self._sorted(dropped, P)
            if back:
                self.say(f'{len(back)} of {len(dropped)} dropped loops fit this path, back again')
                loops, dropped = loops+back, still
                P, bent, held, cost, photos, _, more = self._solve(loops, P, bend, bent, held)
                notes += more
        return Result(P, bent, self.weights.patch/np.sqrt(held), cost, photos, before, notes, loops, dropped)

    def _sorted(self, loops, P):
        """The loops that this path fits, and those that it misses."""
        fit, bad = [], []
        for x in loops:
            new, old, M = x[:3]
            far = np.linalg.norm((np.linalg.inv(M) @ np.linalg.inv(P[old]) @ P[new])[:3, 3])
            (fit if far <= self.weights.miss else bad).append(x)
        return fit, bad

    def _solve(self, loops, P, bend, bent, held):
        w, K, learn = self.weights, len(bent), self.weights.patch**2
        steps = np.linalg.inv(self.driven[:-1]) @ self.driven[1:]
        known = [firm(j, j+1, M, w.chain, w.patch, K) for j, M in enumerate(steps)]+[firm(old, new, M, w.loop, w.patch, K, *more) for new, old, M, *more in loops]
        links, cost, photos = self.measure(P, bent, bend, known)
        before, notes, past = cost, [], []
        if loops:  # poses first: the loops pull the path together
            P, bent, held = links.relax(P, bent, held, steps=8, learn=learn)
            links, cost, photos = self.measure(P, bent, bend, known)
        for _ in range(w.rounds):
            Q, new, held = links.relax(P, bent, held, learn=learn)
            move, past = furthest(P, Q), past[-LOOK_BACK:]+[(Q, new, np.r_[difference(P, Q), new-bent])]
            for damping in (None, 0., 1e-2, 1., 1e2, 1e4):  # where the rounds are heading, else the plain round, else shorter steps
                if damping is None:
                    if len(past) < 2:
                        continue
                    X, more = ahead(past)
                else:
                    X, more = links.relax(P, bent, held, steps=1, damping=damping)[:2] if damping else (Q, new)
                    past = past[-1:]
                trial, after, seen = self.measure(X, more, bend, known)
                if after+held @ more**2 <= (cost+held @ bent**2)*(1+1e-9):
                    break
            else:
                break
            notes.append((cost, after, move))
            self.say(f'cost {cost:.2f} -> {after:.2f}, furthest move of a plain round {move:.4f} m')
            P, bent, links, cost, photos = X, more, trial, after, seen
            if move < w.enough:
                break
        return P, bent, held, cost, photos, before, notes


def largest_changes(P, driven):
    """Largest difference of a step from the driven one: metres, degrees."""
    step = lambda X: np.linalg.inv(X[:-1]) @ X[1:]
    off = np.array([apart(a, b) for a, b in zip(step(np.asarray(driven)), step(np.asarray(P)))])
    return off.max(0)
