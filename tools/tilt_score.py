"""Score the arms of TILT_FIX_PLAN.md from recorded matches.

  python -m tools.tilt_score RECORDING Moon_1 A,B,C,BC,D [OUT.json]

Motion for every arm comes from the recorded matches alone. The true path is opened afterwards, for scoring.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

import tools.rotation_sources as rs
from tools.analyze_frontend_capture import read_airsim_pfm
from tools.live_view import LUSNAR, true_path
from tools.lunar_run import LEFT, RIGHT
from tools.lunar_score import angle, rms
from tools.rotation_sources import chain, lift, predict, sample_depth, solve
from tools.stereo_row_field import sift
from tools.stream_replay import quiet
from tools.tilt_record import SEEDS, STEP
from visual_slam.slam_core import ImprovedVisualSLAM
from visual_slam.stereo_motion import refine

CAMERA = 610.17784, (512., 512.), .31
ROW, GAP, FROM = 1.5, 20, 140
_vo = None


def vo():
    global _vo
    if _vo is None:
        _vo = quiet(ImprovedVisualSLAM, LEFT, RIGHT, output_dir='/tmp/claude-1000/tilt_vo', triangulation_backend='manual')
    return _vo


def pnp(obs):
    """The estimator's own triangulation and PnP on recorded matches."""
    keys = [[SimpleNamespace(pt=tuple(map(float, p))) for p in obs[:, k:k+2]] for k in (0, 2)]
    pairs = [(i, i) for i in range(len(obs))]
    points, kept = quiet(vo().triangulate_stereo_points, *keys, pairs)
    ids = np.array([i for i, _ in kept], int)
    info = [dict(kp_t1_pt=tuple(map(float, obs[i, 4:6]))) for i in ids]
    t, R, s = quiet(vo().estimate_pose_change_pnp, points, info, None)
    if s.get('status') != 'success':
        return None, ids[:0]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T, ids[s['inlier_indices']]


def motions(job):
    """Increments for one target frame, per seed. Falls back to the recorded motion where the plan says so."""
    folder, i, recorded, arms = job
    cv.setNumThreads(1)
    out = {}
    with np.load(folder/f'{i:04}.npz') as z:
        for seed in SEEDS:
            T, obs, use = recorded[seed], z[f'obs{seed}'].astype(float), z[f'inlier{seed}']
            T = None if T is None else np.array(T)
            row = {}
            for arm in arms:
                M, kept, start = T, use, time.perf_counter()
                fell = False
                if 'B' in arm:
                    good = np.flatnonzero((np.abs(obs[:, 1]-obs[:, 3]) <= ROW) & (np.abs(obs[:, 5]-obs[:, 7]) <= ROW))
                    M, ids = pnp(obs[good])
                    kept = good[ids]
                if 'C' in arm and M is not None:
                    M, ok = refine(obs[kept, :4], obs[kept, 4:], M, *CAMERA)
                    fell = not ok
                row[arm] = M, fell, time.perf_counter()-start
            out[seed] = row
    return out


def long_gap(job):
    """Rotation measured directly between two distant frames, by the step 2a rule."""
    name, names, i, j = job
    cv.setNumThreads(1)
    cv.setRNGSeed(42)
    root = LUSNAR/name/'image0'
    a, b = (cv.imread(str(root/'color'/names[k]), cv.IMREAD_GRAYSCALE) for k in (i, j))
    p, q = (x.astype(float) for x in sift(a, b))
    rs.FAR = 600.
    z = sample_depth(read_airsim_pfm(root/'depth'/f'{names[i][:-4]}.pfm'), p)
    keep = z > 15
    if keep.sum() < 30:
        return None
    points = lift(p[keep], z[keep])
    T = solve(points, q[keep])
    if T is None or (np.linalg.norm(predict(points, T)-q[keep], axis=1) < 1.5).sum() < 25:
        return None
    return i, j, T[:3, :3]


def score(T, truth, pairs, step):
    """T: increments at every step-th frame. truth: camera poses at those frames. Pairs start every 5 frames and overlap."""
    ref = np.linalg.inv(truth[0]) @ truth
    lost = [k for k, t in enumerate(T) if t is None]
    if lost:
        return dict(lost=len(lost))
    C = chain(np.array(T))
    late = -(-FROM//step)
    D, E = np.linalg.inv(C[late]) @ C[late:], np.linalg.inv(ref[late]) @ ref[late:]
    gap = np.array([Rotation.from_matrix(R.T @ C[i//step][:3, :3].T @ C[j//step][:3, :3]).as_rotvec(degrees=True)
                    for i, j, R in pairs])
    return dict(lost=0, tilt=float(gap[:, 0].mean()), tilt_se=float(gap[:, 0].std()/np.sqrt(max(len(gap)*5/GAP, 1))),
                gap_deg=float(np.median(np.linalg.norm(gap, axis=1))),
                ate_late=rms(np.linalg.norm(D[:, :3, 3]-E[:, :3, 3], axis=1)),
                ate=rms(np.linalg.norm(C[:, :3, 3]-ref[:, :3, 3], axis=1)),
                end=float(np.linalg.norm(C[-1][:3, 3]-ref[-1][:3, 3])), end_deg=float(angle(C[-1][:3, :3].T @ ref[-1][:3, :3])))


def main(folder, name, arms, out=''):
    folder, arms = Path(folder), arms.split(',')
    names = sorted(p.name for p in (LUSNAR/name/'image0/color').glob('*.png'))
    last = len(names)-1
    rows = [json.loads(x) for f in sorted(folder.glob('edges_*.jsonl')) for x in f.read_text().splitlines()]
    kept = {(r['step'], r['target'], r['seed']): r['T'] for r in rows}
    if len(kept) != len(rows) or len(rows) != len(SEEDS)*(last+last//STEP):
        raise SystemExit(f'Incomplete recording: {len(rows)} rows')
    result = {}
    with ProcessPoolExecutor(14) as pool:
        found = {}
        for step, use in ((1, [a for a in arms if 'D' not in a]), (STEP, [a for a in arms if 'D' in a])):
            if use:
                targets = range(step, last+1, step)
                jobs = [(folder/f'step{step}', i, {s: kept[step, i, s] for s in SEEDS}, use) for i in targets]
                found[step] = list(pool.map(motions, jobs, chunksize=8))
        pairs = [p for p in pool.map(long_gap, [(name, names, i, i+GAP) for i in range(0, last+1-GAP, 5)], chunksize=4) if p]
    stamps, truth = true_path(name)
    if len(truth) != len(names) or max(abs(int(t)-int(n[:-4])) for t, n in zip(stamps, names)) > 1000:
        raise SystemExit('Reference times do not match the images')
    print(f'{name}: {len(pairs)} long-gap pairs, {last} steps')
    for arm in arms:
        step = STEP if 'D' in arm else 1
        per = [score([f[s][arm][0] for f in found[step]], truth[::step], pairs, step) for s in SEEDS]
        entry = dict(seeds=per, fallbacks=sum(f[s][arm][1] for f in found[step] for s in SEEDS),
                     extra_ms=float(np.median([f[s][arm][2] for f in found[step] for s in SEEDS])*1000))
        if not any(p['lost'] for p in per):
            for k in per[0]:
                v = [p[k] for p in per]
                entry[k] = [float(np.mean(v)), float(np.std(v, ddof=1))]
            print(f'{arm:3}', ' '.join(f'{k} {entry[k][0]:.4f}±{entry[k][1]:.4f}' for k in ('tilt', 'tilt_se', 'gap_deg', 'ate_late', 'ate', 'end', 'end_deg')),
                  f"fallbacks {entry['fallbacks']} extra {entry['extra_ms']:.1f} ms")
        else:
            print(arm, 'lost steps per seed', [p['lost'] for p in per])
        result[arm] = entry
    if 'A' in result and 'ate_late' in result['A']:
        a = result['A']
        for arm, r in result.items():
            if arm != 'A' and 'ate_late' in r:
                drop = a['ate_late'][0]-r['ate_late'][0]
                r['gates'] = dict(tilt=abs(r['tilt'][0]) <= abs(a['tilt'][0])/2, ate=drop >= .15*a['ate_late'][0],
                                  spread=drop > 2*max(a['ate_late'][1], r['ate_late'][1]), lost=True,
                                  confirm=a['ate'][0]-r['ate'][0] > 2*max(a['ate'][1], r['ate'][1]))
                print(arm, r['gates'])
    if out:
        Path(out).write_text(json.dumps(dict(name=name, pairs=len(pairs), arms=result), indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
