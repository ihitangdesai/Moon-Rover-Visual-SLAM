"""Subpixel alignment of matched ground patches across four images.

A feature's centre can move on the ground as it is seen closer and at another slant. Here the left source pixel is the
anchor, and the same ground point is located in the other images by comparing patches, warped by the local affine map
that neighbouring matches imply.
"""
import cv2 as cv
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.spatial import cKDTree


def prepare(image, blur=1.):
    """Smoothed spline coefficients. cv.remap is not used because it rounds positions to 1/32 px."""
    return spline_filter(cv.GaussianBlur(image.astype(np.float32), (0, 0), blur).astype(float), order=3).astype(np.float32)


def sample(image, xy):
    return map_coordinates(image, [xy[..., 1], xy[..., 0]], order=3, prefilter=False, mode='nearest')


def local_affine(a, b, neighbours=16):
    """2x2 maps from a to b around each match, from its neighbours. Two reweighted passes resist wrong ones."""
    ids = cKDTree(a).query(a, k=min(neighbours, len(a)))[1]
    P, Q = a[ids]-a[:, None], b[ids]-b[:, None]
    w = np.ones(P.shape[:2])
    for _ in range(3):
        X = np.concatenate([P, np.ones((*P.shape[:2], 1))], 2)
        H = np.einsum('nk,nki,nkj->nij', w, X, X)+1e-6*np.eye(3)
        M = np.linalg.solve(H, np.einsum('nk,nki,nkj->nij', w, X, Q))
        r = np.linalg.norm(Q-np.einsum('nki,nij->nkj', X, M), axis=2)
        w = 1/(1+(r/np.maximum(np.median(r, axis=1, keepdims=True), .05)/2)**2)
    return M[:, :2].transpose(0, 2, 1)


def align(source, target, a, b, half=8, steps=15, least=.85, limit=1.5):
    """Move b so that the patch around it matches the one around a. Returns (new b, usable)."""
    g = np.arange(-half, half+1.)
    grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    A = local_affine(a, b)
    offsets = np.einsum('nij,kj->nki', A, grid)
    flat = lambda p: p-p.mean(1, keepdims=True)
    t = flat(sample(source, a[:, None]+grid))
    power = np.linalg.norm(t, axis=1)
    p, active = b.copy(), np.ones(len(b), bool)
    score, e = np.zeros(len(b)), .5
    for _ in range(steps):
        i = np.flatnonzero(active)
        if not len(i):
            break
        xy = p[i, None]+offsets[i]
        v = flat(sample(target, xy))
        size = np.linalg.norm(v, axis=1)
        score[i] = (v*t[i]).sum(1)/np.maximum(size*power[i], 1e-9)
        gain = (v*t[i]).sum(1)/np.maximum(size**2, 1e-9)
        d = np.stack([flat(sample(target, xy+s)-sample(target, xy-s))/(2*e) for s in ([e, 0], [0, e])], 2)*gain[:, None, None]
        H = np.einsum('nki,nkj->nij', d, d)
        ok = np.linalg.eigvalsh(H)[:, 0] > 1e-3*np.maximum(power[i]**2, 1e-9)
        move = np.zeros((len(i), 2))
        move[ok] = np.linalg.solve(H[ok], np.einsum('nki,nk->ni', d[ok], t[i][ok]-gain[ok, None]*v[ok])[..., None])[..., 0]
        p[i] += move
        stop = (np.abs(move).max(1) < 2e-3) | ~ok | (np.linalg.norm(p[i]-b[i], axis=1) > 2*limit)
        score[i[~ok]] = 0
        active[i[stop]] = False
    h, w = target.shape
    inside = lambda q: (q > 1.5*half+2).all(1) & (q[:, 0] < w-1.5*half-3) & (q[:, 1] < h-1.5*half-3)
    return p, ~active & (score > least) & (np.linalg.norm(p-b, axis=1) < limit) & inside(a) & inside(p)


def align_four(images, obs):
    """images and obs in the order source left, source right, target left, target right. Keeps rows usable in all."""
    ready = [prepare(im) for im in images]
    new, good = obs.copy(), np.ones(len(obs), bool)
    for k in (1, 2, 3):
        new[:, 2*k:2*k+2], ok = align(ready[0], ready[k], obs[:, :2], obs[:, 2*k:2*k+2])
        good &= ok
    return new, good
