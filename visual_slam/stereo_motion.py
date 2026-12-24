"""Motion between two rectified stereo frames from all four images at once.

PnP treats triangulated points as exact. Here each point may move, so depth that the images do not
fix well has little influence. Points are eliminated, leaving a 6x6 system per step.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def _project(p, f, c, b):
    """Pixels (uL, vL, uR, vR) and their derivative by the camera-frame point."""
    x, y, z = p.T
    zero = np.zeros_like(z)
    uv = np.stack([f*x/z+c[0], f*y/z+c[1], f*(x-b)/z+c[0], f*y/z+c[1]], 1)
    J = np.stack([np.stack([f/z, zero, -f*x/z**2], 1), np.stack([zero, f/z, -f*y/z**2], 1),
                  np.stack([f/z, zero, -f*(x-b)/z**2], 1), np.stack([zero, f/z, -f*y/z**2], 1)], 1)
    return uv, J


def triangulate(obs, f, c, b):
    """Depth from disparity, bearing from the left pixel."""
    z = f*b/(obs[:, 0]-obs[:, 2])
    return np.c_[(obs[:, 0]-c[0])*z/f, (obs[:, 1]+obs[:, 3]-2*c[1])/2*z/f, z]


def information(X, T, f, c, b, size):
    """How firmly one matched point holds the motion, on average over these, if each of its pixels is off by 1 px.

    X: points in the source camera, m. T: target camera to source camera. size: width and height of a photo. Points that the
    target camera does not see are left out, below six of them nothing holds. 6 x 6, for small moves (turn, step) of the target
    camera in its own axes, with the points free to follow.
    """
    W = np.linalg.inv(T)
    Y = X @ W[:3, :3].T+W[:3, 3]
    good = (X[:, 2] > .1) & (Y[:, 2] > .1)
    X, Y = X[good], Y[good]
    (_, Ja), (at, Jd) = _project(X, f, c, b), _project(Y, f, c, b)
    good = ((at[:, :2] > 0) & (at[:, :2] < size)).all(1)
    if good.sum() < 6:
        return np.zeros((6, 6))
    Ja, Jd, Y = Ja[good], Jd[good], Y[good]
    skew = np.zeros((len(Y), 3, 3))
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -Y[:, 2], Y[:, 1], -Y[:, 0]
    skew -= skew.transpose(0, 2, 1)
    Jp, Jx = np.concatenate([Jd @ skew, -Jd], 2), Jd @ W[:3, :3]
    Hxx, Hpx = (np.einsum('nki,nkj->nij', a, b) for a, b in ((np.concatenate([Ja, Jx], 1),)*2, (Jp, Jx)))
    return (np.einsum('nki,nkj->nij', Jp, Jp)-Hpx @ np.linalg.inv(Hxx) @ Hpx.transpose(0, 2, 1)).mean(0)


def refine(source, target, T, f, c, b, scale=1., steps=20, sigma=None):
    """Refine increment T (target camera to source camera, metres).

    source and target are n x 4 pixels (uL, vL, uR, vR). Returns (T, converged).
    sigma: expected error of each match, 1 for all if None.
    """
    good = (source[:, 0]-source[:, 2] > .1) & (target[:, 0]-target[:, 2] > .1)
    source, target = source[good], target[good]
    weight = None if sigma is None else 1/np.asarray(sigma, float)[good]
    W = np.linalg.inv(T)
    R, t = W[:3, :3], W[:3, 3]
    X = triangulate(source, f, c, b)
    # One point behind or almost inside a camera must not cost the whole frame its refinement.
    good = (X[:, 2] > .1) & ((X @ R.T+t)[:, 2] > .1)
    source, target, X = source[good], target[good], X[good]
    weight = None if weight is None else weight[good]
    if len(source) < 6:
        return T, False

    def evaluate(R, t, X):
        Y = X @ R.T+t
        if (X[:, 2] <= .05).any() or (Y[:, 2] <= .05).any():
            return None
        (a, Ja), (d, Jd) = _project(X, f, c, b), _project(Y, f, c, b)
        r = np.concatenate([source-a, target-d], 1)
        if weight is not None:
            r, Ja, Jd = r*weight[:, None], Ja*weight[:, None, None], Jd*weight[:, None, None]
        return r, Ja, Jd, X @ R.T, scale**2*np.log1p((r**2).sum(1)/scale**2).sum()

    # Points first: a good start keeps the joint problem close to linear.
    now, damping = evaluate(R, t, X), 1e-6
    if now is None:
        return T, False
    for _ in range(steps):
        r, Ja, Jd, RX, cost = now
        w = 1/(1+(r**2).sum(1)/scale**2)
        # Left perturbation of the target pose: Y = exp(w) R X + t + dt
        skew = np.zeros((len(X), 3, 3))
        skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = RX[:, 2], -RX[:, 1], RX[:, 0]
        skew -= skew.transpose(0, 2, 1)
        Jp = np.concatenate([np.zeros((len(X), 4, 6)), np.concatenate([Jd @ skew, Jd], 2)], 1)
        Jx = np.concatenate([Ja, Jd @ R], 1)
        Hpx, Hxx = np.einsum('nki,nkj->nij', Jp, Jx), np.einsum('nki,nkj->nij', Jx, Jx)
        gp, gx = np.einsum('nki,nk->ni', Jp, r), np.einsum('nki,nk->ni', Jx, r)
        Hxx += damping*np.einsum('nii->ni', Hxx)[:, :, None]*np.eye(3)
        inv = np.linalg.inv(Hxx)
        K = Hpx @ inv
        A = np.einsum('n,nij->ij', w, np.einsum('nki,nkj->nij', Jp, Jp)-K @ Hpx.transpose(0, 2, 1))
        g = np.einsum('n,ni->i', w, gp-np.einsum('nij,nj->ni', K, gx))
        try:
            d = np.linalg.solve(A+damping*np.diag(np.diag(A)), g)
        except np.linalg.LinAlgError:
            return T, False
        dx = np.einsum('nij,nj->ni', inv, gx-np.einsum('nij,i->nj', Hpx, d))
        dR = Rotation.from_rotvec(d[:3]).as_matrix()
        new = dR @ R, t+d[3:], X+dx
        trial = evaluate(*new)
        if trial is None or trial[4] > cost*(1+1e-12):
            damping *= 10
            if damping > 1e3:
                break
            continue
        (R, t, X), now, damping = new, trial, max(damping/10, 1e-9)
        if np.abs(d[:3]).max() < 1e-8 and np.abs(d[3:]).max() < 1e-7:
            W = np.eye(4)
            W[:3, :3], W[:3, 3] = R, t
            return np.linalg.inv(W), True
    return T, False
