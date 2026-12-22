"""Part 1 of LEFTOVER_TILT_PLAN.md on saved matches. python -m tools.leftover_tilt RECORDING Moon_1 OUT_FOLDER"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from tools.live_view import LUSNAR
from tools.recordings import photo_poses
from tools.rotation_sources import chain
from tools.tilt_score import CAMERA, GAP, ROW, long_gap, pnp
from visual_slam.stereo_motion import _project, refine, triangulate

F, C, B = CAMERA
DEPTHS, ROWS = [0, 2, 3, 5, 8, 15, 30, 1e9], np.linspace(0, 1024, 9)


def shifted(o, dv=(0, 0, 0, 0), du=(0, 0, 0, 0)):
    o = o.copy()
    o[:, [1, 3, 5, 7]] += dv
    o[:, [0, 2, 4, 6]] += du
    return o


def solve(o, T, f=F, c=C, b=B, scale=1.):
    M, ok = refine(o[:, :4], o[:, 4:], T, f, c, b, scale=scale)
    return M if ok else T


def step(job):
    folder, i = job
    cv.setNumThreads(1)
    with np.load(folder/f'step5/{i:04}.npz') as z:
        o = z['obs42'].astype(float)
    o = o[(np.abs(o[:, 1]-o[:, 3]) <= ROW) & (np.abs(o[:, 5]-o[:, 7]) <= ROW)]
    T0, ids = pnp(o)
    if T0 is None:
        raise ValueError(f'No motion for frame {i}: the path cannot be chained')
    o = o[ids]
    T = solve(o, T0)
    X = triangulate(o[:, :4], F, C, B)
    z = X[:, 2]
    good = (z > .5) & (z < 500)
    o, X, z = o[good], X[good], z[good]
    out = dict(base=T, pnp=T0)
    out.update({'f+2': solve(o, T, f=F+2), 'cy+1': solve(o, T, c=(C[0], C[1]+1)), 'cx+1': solve(o, T, c=(C[0]+1, C[1])),
                'baseline+0.5%': solve(o, T, b=B*1.005),
                'right rows +.05': solve(shifted(o, (0, .05, 0, .05)), T), 'disparity +.05': solve(shifted(o, du=(.05, 0, .05, 0)), T),
                'target rows +.05': solve(shifted(o, (0, 0, .05, .05)), T),
                'loss .3': solve(o, T, scale=.3), 'loss 5': solve(o, T, scale=5.)})
    for name, use in (('near <4 m', z < 4), ('far >4 m', z >= 4), ('upper rows', o[:, 1] < np.median(o[:, 1])),
                      ('lower rows', o[:, 1] >= np.median(o[:, 1]))):
        out[name] = solve(o[use], T) if use.sum() >= 30 else T
    # Residuals of the points that fit, at their best positions.
    W = np.linalg.inv(T)
    Y = X @ W[:3, :3].T+W[:3, 3]
    r = o[:, 4:]-_project(Y, F, C, B)[0]
    fit = np.abs(r).max(1) < 2
    total = lambda key, edges: np.array([np.r_[r[m].sum(0), (o[m, 1]-o[m, 3]).sum(), m.sum()] for m in
                                         (fit & (key >= lo) & (key < hi) for lo, hi in zip(edges[:-1], edges[1:]))])
    # Same layout, known motion T, noise from the measured spread. The error is the solver's own.
    sigma = 1.4826*np.median(np.abs(o[:, 1]-o[:, 3]))/np.sqrt(2)
    rng, own = np.random.default_rng(i), []
    ok = Y[:, 2] > .3
    clean = np.concatenate([_project(X[ok], F, C, B)[0], _project(Y[ok], F, C, B)[0]], 1)
    for _ in range(4):
        n = clean+rng.normal(0, sigma, clean.shape)
        M0, k = pnp(n)
        if M0 is not None:
            own.append(Rotation.from_matrix(T[:3, :3].T @ solve(n[k], M0)[:3, :3]).as_rotvec(degrees=True)[0])
    return i, out, total(z, DEPTHS), total(o[:, 1], ROWS), float(np.mean(own)), sigma


def main(folder, name, out):
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in (LUSNAR/name/'image0/color').glob('*.png'))
    last = len(names)-1
    with ProcessPoolExecutor(14) as pool:
        rows = list(pool.map(step, [(folder, i) for i in range(5, last+1, 5)], chunksize=2))
        cache = out/f'{name}_gaps.npz'
        if not cache.exists():
            pairs = [p for p in pool.map(long_gap, [(name, names, i, i+GAP) for i in range(0, last+1-GAP, 5)], chunksize=4) if p]
            np.savez(cache, ij=[p[:2] for p in pairs], R=[p[2] for p in pairs])
    with np.load(cache) as z:
        ij, R = z['ij'], z['R']
    truth = photo_poses(name)[::5]
    ref = np.linalg.inv(truth[0]) @ truth
    gap = lambda P: np.array([Rotation.from_matrix(r.T @ P[i//5][:3, :3].T @ P[j//5][:3, :3]).as_rotvec(degrees=True)[0]
                              for (i, j), r in zip(ij, R)])
    result = dict(solver_own_tilt_per_20=4*float(np.mean([r[4] for r in rows])),
                  solver_se=4*float(np.std([r[4] for r in rows])/np.sqrt(len(rows))), sigma_px=float(np.median([r[5] for r in rows])),
                  reference_tilt=float(gap(ref).mean()), variants={})
    base = None
    print(name, 'pairs', len(ij), {k: v for k, v in result.items() if k != 'variants'})
    for k in rows[0][1]:
        P = chain(np.array([r[1][k] for r in rows]))
        E = np.linalg.inv(ref[-1]) @ P[-1]
        down = (truth[0][:3, :3] @ (P[:, :3, 3]-ref[:, :3, 3]).T)[2]
        t = gap(P)
        base = t if base is None else base
        result['variants'][k] = v = dict(tilt=float(t.mean()), change=float((t-base).mean()), height_end=-float(down[-1]),
                                         end=float(np.linalg.norm(P[-1, :3, 3]-ref[-1, :3, 3])),
                                         end_deg=float(np.degrees(np.linalg.norm(Rotation.from_matrix(E[:3, :3]).as_rotvec()))))
        print(f'{k:17}', ' '.join(f'{a} {b:+.4f}' for a, b in v.items()))
    for title, k, edges in (('depth m', 2, DEPTHS), ('row', 3, ROWS)):
        s = sum(r[k] for r in rows)
        result[title] = (s[:, :5]/np.maximum(s[:, 5:], 1)).tolist()
        print(f'{title}: mean target residual uL vL uR vR, then source vL-vR, count')
        for lo, a in zip(edges, s):
            print(f'  {lo:6.0f}', (a[:5]/max(a[5], 1)).round(4), int(a[5]))
    (out/f'{name}.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
