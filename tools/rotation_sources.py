"""Compare four sources of Moon_1 motion edge by edge. See ROTATION_DRIFT_PLAN.md. Offline diagnosis only.

  python -m tools.rotation_sources BASELINE_RUN OUT

Increments map points from the target camera into the source camera, like the VO increments.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from tools.analyze_frontend_capture import read_airsim_pfm
from tools.lunar_score import ROOT, load, published_mount, reference, rms
from tools.stereo_row_field import flow

K = np.array([[610.17784, 0, 512.], [0, 610.17784, 512.], [0, 0, 1.]])
FAR = 100.  # metres


def lift(uv, z):
    return np.c_[(uv-K[:2, 2])/K[0, 0], np.ones(len(uv))]*z[:, None]


def predict(points, T):
    """Pixels in the target image of source-camera points, for increment T."""
    p = (points-T[:3, 3]) @ T[:3, :3]
    return p[:, :2]/p[:, 2:]*K[0, 0]+K[:2, 2]


def sample_depth(depth, uv):
    """Depth at the nearest pixel, or nan for sky, far ground and depth edges."""
    x, y = np.clip(uv.round().astype(int), 1, 1022).T
    patch = np.stack([depth[y+dy, x+dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    z = depth[y, x].astype(float)
    z[(z > FAR) | (np.ptp(patch, axis=0) > .05*z)] = np.nan
    return z


def solve(points, uv):
    """Increment from tracked points: robust PnP, then a least squares polish on its inliers."""
    ok, r, t, inliers = cv.solvePnPRansac(points, uv, K, None, iterationsCount=300, reprojectionError=1., confidence=.9999)
    if not ok:
        return None
    keep = inliers[:, 0]
    r, t = cv.solvePnPRefineLM(points[keep], uv[keep], K, None, r, t)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv.Rodrigues(r)[0], t[:, 0]
    return np.linalg.inv(T)


def edge(job):
    i, names, motions = job
    cv.setNumThreads(1)
    cv.setRNGSeed(42)
    a, b = (cv.imread(str(ROOT/'image0/color'/n), cv.IMREAD_GRAYSCALE) for n in names)
    p, q = flow(a, b)
    z = sample_depth(read_airsim_pfm(ROOT/'image0/depth'/f'{names[0][:-4]}.pfm'), p)
    keep = np.isfinite(z)
    p, q, points = p[keep], q[keep], lift(p[keep], z[keep])
    if len(p) < 100:
        return dict(n=len(p), T=None)
    T = solve(points.astype(np.float64), q.astype(np.float64))
    error = {k: float(np.median(np.linalg.norm(predict(points, M)-q, axis=1)))
             for k, M in dict(motions, check=T).items() if M is not None}
    shift = {k: np.median(predict(points, M)-q, axis=0).tolist() for k, M in motions.items()}
    return dict(n=len(p), T=None if T is None else T.tolist(), error=error, shift=shift)


def gyro(t, w, times, mount):
    """Camera rotation increments between image times, from body rates held between samples."""
    R = np.r_[[np.eye(3)], Rotation.from_rotvec((w[1:]+w[:-1])/2*np.diff(t)[:, None]).as_matrix()]
    for i in range(1, len(R)):
        R[i] = R[i-1] @ R[i]
    at = Slerp(t, Rotation.from_matrix(R))(times).as_matrix() @ mount
    return at[:-1].transpose(0, 2, 1) @ at[1:]


def vectors(R):
    return np.degrees(Rotation.from_matrix(np.asarray(R)[:, :3, :3]).as_rotvec())


def chain(T):
    out = [np.eye(4)]
    for t in T:
        out.append(out[-1] @ t)
    return np.array(out)


def lag(x):
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def main(run, out):
    run, out = Path(run), Path(out)
    out.mkdir(parents=True)
    rows, M = load(run), published_mount()
    G = reference(rows)
    names = sorted(p.name for p in (ROOT/'image0/color').glob('*.png'))
    stamp = np.array([int(n[:-4]) for n in names])
    vo, C = np.array([r['T'] for r in rows]), G @ M
    ref = np.linalg.inv(C[:-1]) @ C[1:]
    with ProcessPoolExecutor(14) as pool:
        found = list(pool.map(edge, [(i, names[i:i+2], dict(vo=vo[i], ref=ref[i])) for i in range(1093)], chunksize=8))
    lost = [i for i, f in enumerate(found) if f['T'] is None]
    check = np.array([np.eye(4)*np.nan if f['T'] is None else f['T'] for f in found])

    # Rendered depth against the stored stereo points
    ratio = []
    for i in np.linspace(0, 1093, 20).astype(int):
        with np.load(run/'frames'/f'{i:04}.npz') as z:
            d = sample_depth(read_airsim_pfm(ROOT/'image0/depth'/f'{names[i][:-4]}.pfm'), z['stereo'][:, :2])
            ratio.append(float(np.nanmedian(z['xyz_m'][:, 2]/d)))

    lines = (ROOT/'imu.txt').read_text().splitlines()[1:]
    ti = np.array([int(x.split(',')[0]) for x in lines])
    w = np.array([x.split(',')[1:4] for x in lines], float)
    start = stamp[0]
    moving = np.flatnonzero(np.linalg.norm(ref[:, :3, 3], axis=1) > .005)[0]
    still = (ti >= stamp[0]) & (ti <= stamp[moving])
    bias = w[still].mean(0)
    gy = gyro((ti-start)/1e9, w-bias, (stamp-start)/1e9, M[:3, :3])
    np.savez_compressed(out/'edges.npz', vo=vo, ref=ref, check=check, gyro=gy, n=[f['n'] for f in found],
                        **{f'{k}_px': [f.get('error', {}).get(k, np.nan) for f in found] for k in ('vo', 'ref', 'check')},
                        **{f'{k}_shift': [f.get('shift', {}).get(k, [np.nan]*2) for f in found] for k in ('vo', 'ref')})
    r = {k: vectors(v) for k, v in dict(vo=vo, ref=ref, check=np.where(np.isnan(check), np.eye(4), check), gyro=gy).items()}
    px = {k: np.array([f.get('error', {}).get(k, np.nan) for f in found]) for k in ('vo', 'ref', 'check')}
    pairs = [(a, b) for j, a in enumerate(r) for b in list(r)[j+1:]]
    stretch = np.arange(116, 130)
    rest = np.setdiff1d(np.arange(1093), stretch)
    result = dict(
        validity=dict(dropped=lost, tracks_min_median=[int(min(f['n'] for f in found)), float(np.median([f['n'] for f in found]))],
                      depth_ratio=[min(ratio), max(ratio)], gyro_still_samples=int(still.sum()), gyro_bias_deg_s=np.degrees(bias).tolist()),
        q1_median_px={name: {k: float(np.nanmedian(v[ids])) for k, v in px.items()} for name, ids in (('stretch', stretch), ('rest', rest))},
        q1_rotation_rmse_deg={name: {f'{a}-{b}': rms(np.linalg.norm(r[a][ids]-r[b][ids], axis=1)) for a, b in pairs}
                              for name, ids in (('stretch', stretch), ('rest', rest))},
        q2_yaw_lag1={f'{a}-{b}': dict(lag1=lag((r[a]-r[b])[rest, 1]), sd=float((r[a]-r[b])[rest, 1].std())) for a, b in pairs})
    full = {k: (np.where(np.isnan(check), vo, check) if k == 'check' else v) for k, v in dict(vo=vo, ref=ref, check=check).items()}
    ends = {k: chain(v) for k, v in full.items()}
    spin = {k: chain([np.block([[R[:3, :3], np.zeros((3, 1))], [np.eye(4)[3:]]]) for R in v]) for k, v in dict(full, gyro=gy).items()}
    q3 = {}
    for k in spin:
        d = Rotation.from_matrix(ends['ref'][-1][:3, :3].T @ spin[k][-1][:3, :3]).as_rotvec(degrees=True)
        T = vo.copy()
        T[:, :3, :3] = np.array([a[:3, :3] for a in np.linalg.inv(spin[k][:-1]) @ spin[k][1:]])
        q3[k] = dict(rotation_vs_reference_deg=d.tolist(),
                     end_with_vo_steps_m=float(np.linalg.norm(chain(T)[-1][:3, 3]-ends['ref'][-1][:3, 3])))
        if k in ends:
            q3[k]['own_end_m'] = (ends[k][-1][:3, 3]-ends['ref'][-1][:3, 3]).tolist()
    result['q3'] = q3

    body, times = Rotation.from_matrix(C[:, :3, :3]), (stamp-start)/1e9
    result['timing_rmse_deg'] = {}
    inside = slice(2, -2)
    for ms in range(-100, 101, 20):
        at = Slerp(times, body)(np.clip(times+ms/1000, times[0], times[-1])).as_matrix()
        moved = at[:-1].transpose(0, 2, 1) @ at[1:]
        result['timing_rmse_deg'][ms] = rms(np.linalg.norm((vectors(moved)-r['check'])[inside], axis=1))
    (out/'summary.json').write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    print('edge  pitch deg: vo check gyro ref | px: vo ref check')
    for i in range(112, 134):
        print(i, *(f'{r[k][i, 0]:7.3f}' for k in ('vo', 'check', 'gyro', 'ref')), '|', *(f'{px[k][i]:.2f}' for k in ('vo', 'ref', 'check')))


if __name__ == '__main__':
    main(*sys.argv[1:])
