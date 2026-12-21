"""Exploratory follow-up to ROTATION_DRIFT_PLAN.md, designed after seeing its result.

  python -m tools.rotation_followup SOURCES_RUN

Direct matches across the rough stretch, where the tilt builds up, and whether a calibration error
shared by both image methods could explain it.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

import tools.rotation_sources as rs
from tools.lunar_score import ROOT, angle
from tools.stereo_row_field import flow, sift

NAMES = sorted(p.name for p in (ROOT/'image0/color').glob('*.png'))
CHANGES = [(0, 0, 0)]+[tuple(s*d for d in c) for c in ((5, 0, 0), (0, 2, 0), (0, 0, 2)) for s in (-1, 1)]


def tracks(i, j, match):
    a, b = (cv.imread(str(ROOT/'image0/color'/NAMES[k]), cv.IMREAD_GRAYSCALE) for k in (i, j))
    p, q = match(a, b)
    z = rs.sample_depth(rs.read_airsim_pfm(ROOT/'image0/depth'/f'{NAMES[i][:-4]}.pfm'), p)
    keep = np.isfinite(z)
    return p[keep].astype(float), q[keep].astype(float), z[keep]


def direct(pair):
    cv.setNumThreads(1)
    cv.setRNGSeed(42)
    p, q, z = tracks(*pair, sift)
    points = rs.lift(p, z)
    T = rs.solve(points, q)
    return pair, len(p), T, points, q


def distant(pair):
    """Camera rotation over a long gap, from ground 15 m to 600 m away. No chaining."""
    cv.setNumThreads(1)
    cv.setRNGSeed(42)
    rs.FAR = 600.
    p, q, z = tracks(*pair, sift)
    rs.FAR = 100.
    p, q, z = p[z > 15], q[z > 15], z[z > 15]
    if len(p) < 30:
        return pair, 0, None
    points = rs.lift(p, z)
    T = rs.solve(points, q)
    good = 0 if T is None else int((np.linalg.norm(rs.predict(points, T)-q, axis=1) < 1.5).sum())
    return pair, good, T if good >= 25 else None


def calibration(i):
    """Refit one edge with focal length and image centre changed by a few pixels."""
    cv.setNumThreads(1)
    p, q, z = tracks(i, i+1, flow)
    base, out = rs.K, []
    try:
        for f, x, y in CHANGES:
            rs.K = base+np.array([[f, 0, x], [0, f, y], [0, 0, 0.]])
            cv.setRNGSeed(42)
            points = rs.lift(p, z)
            T = rs.solve(points, q)
            out.append((*rs.vectors([T])[0], np.median(np.linalg.norm(rs.predict(points, T)-q, axis=1))))
    finally:
        rs.K = base
    return out


def main(run):
    with np.load(Path(run)/'edges.npz') as z:
        T = {k: z[k] for k in ('vo', 'check', 'ref')}
    C = {k: rs.chain(v) for k, v in T.items()}
    between = lambda k, i, j: np.linalg.inv(C[k][i]) @ C[k][j]
    # An odd step: the left-right error alternates, so an even one would sample only one sign.
    ids = np.setdiff1d(np.arange(0, 1093, 7), np.arange(110, 136))
    with ProcessPoolExecutor(14) as pool:
        pairs = [(112, 120), (112, 126), (112, 134), (400, 422), (800, 822)]
        wide, varied = pool.map(direct, pairs), pool.map(calibration, ids, chunksize=4)
        print('direct match | matches | difference in rotation from: vo, reference (deg) | median px: vo, reference')
        for (i, j), n, D, points, q in wide:
            gap = [angle(D[:3, :3].T @ between(k, i, j)[:3, :3]) for k in ('vo', 'ref')]
            px = [np.median(np.linalg.norm(rs.predict(points, between(k, i, j))-q, axis=1)) for k in ('vo', 'ref')]
            print(f'{i}-{j} | {n} | {gap[0]:.3f} {gap[1]:.3f} | {px[0]:.2f} {px[1]:.2f}')
        varied = np.array(list(varied))
        far = list(pool.map(distant, [(i, i+g) for g in (20, 40, 80) for i in range(0, 1093-g, 10)], chunksize=4))
    print('distant ground | gap | usable pairs | rotation rmse (deg) from: vo, check, reference | mean tilt difference: vo, check, reference')
    for g in (20, 40, 80):
        for name, part in (('all', range(0, 1093)), ('without 80-140', [*range(0, 80), *range(140, 1093)])):
            use = [(i, j, D) for (i, j), _, D in far if D is not None and j-i == g and i in part and j in part]
            if len(use) < 10:
                print(name, g, len(use), 'too few')
                continue
            e = {k: np.array([Rotation.from_matrix(D[:3, :3].T @ between(k, i, j)[:3, :3]).as_rotvec(degrees=True)
                              for i, j, D in use]) for k in ('vo', 'check', 'ref')}
            print(name, '|', g, '|', len(use), '|', *(f'{np.sqrt((v**2).sum(1).mean()):.3f}' for v in e.values()), '| median',
                  *(f'{np.median(np.linalg.norm(v, axis=1)):.3f}' for v in e.values()), '| tilt',
                  *(f'{v[:, 0].mean():+.3f}±{v[:, 0].std()/np.sqrt(len(v)*10/g):.3f}' for v in e.values()))
    print('tilt against the reference (camera x, deg), by frame: vo, check')
    for i in (0, 112, 134, 300, 500, 700, 900, 1093):
        d = [Rotation.from_matrix(C['ref'][i][:3, :3].T @ C[k][i][:3, :3]).as_rotvec(degrees=True)[0] for k in ('vo', 'check')]
        print(i, np.round(d, 3))
    ref = rs.vectors(T['ref'])[ids]
    print('calibration change (focal, cx, cy px) | mean rotation minus reference, deg per 1000 edges (x y z) | fit px')
    for k, c in enumerate(CHANGES):
        print(c, (1000*(varied[:, k, :3]-ref).mean(0)).round(2), f'{varied[:, k, 3].mean():.4f}')
    d = (varied[:, 0, :3]-ref)
    print('standard error, deg per 1000 edges:', (1000*d.std(0)/np.sqrt(len(d))).round(2), 'edges', len(d))


if __name__ == '__main__':
    main(*sys.argv[1:])
