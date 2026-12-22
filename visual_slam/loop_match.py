"""Matches between two keyframes near where the rover expects them. See LOOP_CLOSURE_PLAN.md, version G. Not used by the pipeline yet."""
import cv2 as cv
import numpy as np


def guided_matches(source, target, here, there, radius, ratio=.8, block=256):
    """source, target: (row of each keypoint, descriptors, points in metres in the camera frame).

    here, there: predicted camera poses in a world whose z axis is vertical. A pair is compared only if its two points lie
    within radius of each other on the ground. Returns cv.DMatch by keypoint row. Exact search, no random part.
    """
    (rows, d, X), (cols, e, Y) = source, target
    if not len(rows) or not len(cols):
        return []
    a, b = ((P @ T[:3, :3].T+T[:3, 3]-here[:3, 3])[:, :2].astype(np.float32) for P, T in ((X, here), (Y, there)))
    d, e = d.astype(np.float32), e.astype(np.float32)
    near = np.flatnonzero(((a >= b.min(0)-radius) & (a <= b.max(0)+radius)).all(1))
    # Neighbours on the ground go through together, so each block meets only the part of the target around it.
    near = near[np.lexsort((a[near, 1], *np.floor(a[near].T[:1]/radius)))]
    size, found = (e*e).sum(1), []
    for k in range(0, len(near), block):
        q = near[k:k+block]
        part = np.flatnonzero(((b >= a[q].min(0)-radius) & (b <= a[q].max(0)+radius)).all(1))
        if len(part) < 2:
            continue
        p, r = a[q]-a[q[0]], b[part]-a[q[0]]
        apart = (p*p).sum(1)[:, None]+(r*r).sum(1)-2*p @ r.T > radius**2
        D = (d[q]*d[q]).sum(1)[:, None]+size[part]-2*d[q] @ e[part].T
        D += apart*np.float32(1e9)  # far above any descriptor distance, at most 128 x 255^2
        at = np.arange(len(q))
        best = D.argmin(1)
        first = D[at, best]
        D[at, best] = np.inf
        # A point without a second candidate cannot be checked for ambiguity, so it is left out.
        second = D.min(1)
        good = (second < 1e8) & (first < ratio**2*second)
        found += [cv.DMatch(int(rows[q[i]]), int(cols[part[best[i]]]), float(np.sqrt(max(first[i], 0)))) for i in np.flatnonzero(good)]
    return sorted(found, key=lambda m: m.queryIdx)
