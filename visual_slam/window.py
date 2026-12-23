"""Motion from several keyframes together. See LOCAL_MAP_PLAN.md. Not used by the pipeline yet.

solve_window: poses and points of a few stereo keyframes refined on all their pixels (arm W).
solve_links:  poses that best agree with measured motions between keyframes (arm L).
Poses map a keyframe's camera to the world, in metres. The first pose is held.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from visual_slam.stereo_motion import _project


def join_tracks(matches):
    """Points from pairwise matches. matches: list of (i, j, obs), obs n x 8 pixels as in refine, i and j keyframe numbers.

    Returns point numbers, keyframe numbers and n x 4 pixels. The same left pixel in a keyframe is the same point.
    """
    names, parent, where, pixels = {}, [], [], []

    def node(k, uv):
        n = names.setdefault((k, uv[0], uv[1]), len(parent))
        if n == len(parent):
            parent.append(n)
            where.append(k)
            pixels.append(uv)
        return n

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    for i, j, obs in matches:
        for a in obs.tolist():
            p, q = root(node(i, a[:4])), root(node(j, a[4:]))
            parent[max(p, q)] = min(p, q)
    group = np.array([root(n) for n in range(len(parent))], int)
    where, pixels = np.array(where, int), np.array(pixels, float).reshape(-1, 4)
    # Two different pixels in one keyframe cannot be one point.
    pairs, count = np.unique(np.c_[group, where], axis=0, return_counts=True)
    keep = ~np.isin(group, pairs[count > 1, 0])
    return np.unique(group[keep], return_inverse=True)[1], where[keep], pixels[keep]


def solve_window(poses, point, frame, pixels, f, c, b, scale=1., steps=20, sigma=None):
    """Returns (poses, information of the free poses, converged). sigma: expected error per row of pixels, 1 for all if None."""
    poses = np.array(poses, float)
    fail = poses, None, False
    d = pixels[:, 0]-pixels[:, 2]
    keep = d > .1
    m = len(poses)

    def tidy(keep):
        seen = np.bincount(point[keep], minlength=point.max()+1 if len(point) else 0)
        return keep & (seen[point] >= 2)
    keep = tidy(keep)
    if not keep.any():
        return fail
    W = np.linalg.inv(poses)
    R, t = W[:, :3, :3].copy(), W[:, :3, 3].copy()

    def start(keep):
        """Each point from the keyframe that sees it nearest, where stereo depth is best."""
        ids, first = np.unique(point[keep][order := np.argsort(-d[keep], kind='stable')], return_index=True)
        at = np.flatnonzero(keep)[order][first]
        z = f*b/d[at]
        local = np.c_[(pixels[at, 0]-c[0])*z/f, (pixels[at, 1]+pixels[at, 3]-2*c[1])/2*z/f, z]
        X = np.zeros((point.max()+1, 3))
        X[ids] = np.einsum('nij,nj->ni', poses[frame[at], :3, :3], local)+poses[frame[at], :3, 3]
        return X
    X = start(keep)
    depth = np.einsum('nj,nj->n', R[frame][:, 2], X[point])+t[frame, 2]
    bad = np.unique(point[keep & (depth <= .1)])  # behind or almost inside a camera
    keep = tidy(keep & ~np.isin(point, bad))
    if keep.sum() < 12 or len(np.unique(frame[keep])) < m:
        return fail
    ids, p = np.unique(point[keep], return_inverse=True)
    k, uv, X = frame[keep], pixels[keep], X[ids]
    n = len(ids)
    weight = None if sigma is None else 1/np.asarray(sigma, float)[keep]

    def evaluate(R, t, X):
        RX = np.einsum('nij,nj->ni', R[k], X[p])
        Y = RX+t[k]
        if (Y[:, 2] <= .05).any():
            return None
        q, J = _project(Y, f, c, b)
        r = uv-q
        if weight is not None:
            r, J = r*weight[:, None], J*weight[:, None, None]
        s = np.bincount(p, (r**2).sum(1), n)
        return r, J, RX, s, scale**2*np.log1p(s/scale**2).sum()
    now, damping = evaluate(R, t, X), 1e-6
    if now is None:
        return fail
    free = slice(6, 6*m)
    for _ in range(steps):
        r, J, RX, s, cost = now
        w = 1/(1+s/scale**2)
        skew = np.zeros((len(k), 3, 3))
        skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = RX[:, 2], -RX[:, 1], RX[:, 0]
        skew -= skew.transpose(0, 2, 1)
        Jp, Jx = np.concatenate([J @ skew, J], 2), J @ R[k]
        Hxx, gx = np.zeros((n, 3, 3)), np.zeros((n, 3))
        np.add.at(Hxx, p, np.einsum('nki,nkj->nij', Jx, Jx))
        np.add.at(gx, p, np.einsum('nki,nk->ni', Jx, r))
        E = np.zeros((n, m, 6, 3))
        E[p, k] = np.einsum('nki,nkj->nij', Jp, Jx)
        E = E.reshape(n, 6*m, 3)
        H, g = np.zeros((m, 6, m, 6)), np.zeros((m, 6))
        blocks = np.einsum('n,nki,nkj->nij', w[p], Jp, Jp)
        for i in range(m):
            H[i, :, i] = blocks[k == i].sum(0)
        np.add.at(g, k, np.einsum('n,nki,nk->ni', w[p], Jp, r))
        Hxx += damping*np.einsum('nii->ni', Hxx)[:, :, None]*np.eye(3)
        inv = np.linalg.inv(Hxx)
        K = E @ inv
        A = (H.reshape(6*m, 6*m)-np.einsum('n,nia,nja->ij', w, K, E))[free, free]
        v = (g.ravel()-np.einsum('n,nia,na->i', w, K, gx))[free]
        try:
            step = np.linalg.solve(A+damping*np.diag(np.diag(A)), v)
        except np.linalg.LinAlgError:
            return fail
        dp = np.r_[np.zeros(6), step]
        dX = np.einsum('nij,nj->ni', inv, gx-np.einsum('nia,i->na', E, dp))
        dp = dp.reshape(m, 6)
        new = Rotation.from_rotvec(dp[:, :3]).as_matrix() @ R, t+dp[:, 3:], X+dX
        trial = evaluate(*new)
        if trial is None or trial[4] > cost*(1+1e-12):
            damping *= 10
            if damping > 1e3:
                break
            continue
        (R, t, X), now, damping = new, trial, max(damping/10, 1e-9)
        if np.abs(dp[:, :3]).max() < 1e-7 and np.abs(dp[:, 3:]).max() < 1e-6:
            out = np.tile(np.eye(4), (m, 1, 1))
            out[:, :3, :3], out[:, :3, 3] = R.transpose(0, 2, 1), -np.einsum('nji,nj->ni', R, t)
            out[0] = poses[0]
            return out, A, True
    return fail


def link_information(obs, T, f, c, b):
    """6x6 information of the motion T (target camera to source camera) measured by obs, or None."""
    n = np.arange(len(obs))
    poses = np.stack([np.eye(4), T])
    _, A, ok = solve_window(poses, np.r_[n, n], np.repeat([0, 1], len(n)), np.r_[obs[:, :4], obs[:, 4:]], f, c, b)
    return A if ok else None


def solve_links(poses, links):
    """links: list of (i, j, T, information), T from keyframe j's camera to keyframe i's. Returns (poses, converged)."""
    poses = np.array(poses, float)
    W0 = np.linalg.inv(poses)
    root = [np.linalg.cholesky(A).T for *_, A in links]
    M = [np.linalg.inv(T) for _, _, T, _ in links]

    def move(x):
        W = W0.copy()
        x = x.reshape(-1, 6)
        W[1:, :3, :3] = Rotation.from_rotvec(x[:, :3]).as_matrix() @ W0[1:, :3, :3]
        W[1:, :3, 3] = W0[1:, :3, 3]+x[:, 3:]
        return W

    def residual(x):
        W = move(x)
        out = []
        for (i, j, *_), L, m in zip(links, root, M):
            D = W[j] @ np.linalg.inv(W[i])
            out.append(L @ np.r_[Rotation.from_matrix(D[:3, :3] @ m[:3, :3].T).as_rotvec(), D[:3, 3]-m[:3, 3]])
        return np.concatenate(out)
    found = least_squares(residual, np.zeros(6*(len(poses)-1)), method='lm', x_scale='jac', max_nfev=2000)
    if not found.success or not np.isfinite(found.x).all():
        return poses, False
    out = np.linalg.inv(move(found.x))
    out[0] = poses[0]
    return out, True
