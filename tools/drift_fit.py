"""Set the drift estimate from the used routes, and check it with one route held out. See LOOP_CLOSURE_PLAN.md.

  python -m tools.drift_fit PATHS.npz [OUT.json]

PATHS.npz holds keyframe paths of version W (NAME_est: seeds x n x 4 x 4) and the true camera poses (NAME_true).
Offline only: the numbers it prints are copied into the code.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation

from visual_slam.drift import DriftModel

ROUTES, BLOCK, FROM = ('Moon_1', 'Moon_2', 'Moon_3', 'Moon_4'), 25., 25.
WRONG = {'Moon_1': slice(22, 27)}  # motions between photos 110 and 135, where the reference is wrong


def errors(name, est, true):
    """Steady part per seed and block variances per metre of turn, tilt, roll. The same for length and position."""
    Dt = np.linalg.inv(true[:-1]) @ true[1:]
    s, R = np.linalg.norm(Dt[:, :3, 3], axis=1), true[:-1, :3, :3]
    ahead = np.c_[true[:-1, :2, 2], np.zeros(len(s))]
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    axes = np.stack([np.tile([0, 0, 1.], (len(s), 1)), np.c_[-ahead[:, 1], ahead[:, 0], 0*s], ahead], 1)
    ok = np.ones(len(s))
    ok[WRONG.get(name, slice(0, 0))] = 0
    block = (np.cumsum(s)//BLOCK).astype(int)
    steady, walk, length, position = [], [], [], []
    for P in est:
        De = np.linalg.inv(P[:-1]) @ P[1:]
        w = Rotation.from_matrix(De[:, :3, :3] @ Dt[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
        w = np.einsum('nij,nj->ni', axes @ R, w)*ok[:, None]
        b = w.sum(0)/s[ok > 0].sum()
        d = np.einsum('nij,nj->ni', axes @ R, De[:, :3, 3]-Dt[:, :3, 3])*ok[:, None]
        c = d.sum(0)/s[ok > 0].sum()
        sums = lambda x: np.stack([np.bincount(block, x[:, k])[:-1] for k in range(3)], 1)
        steady.append(np.abs(b))
        walk.append((sums(w-b*(s*ok)[:, None])**2).mean(0)/BLOCK)
        length.append(abs(c[2]))
        position.append((sums(d-c*(s*ok)[:, None])**2).mean()/BLOCK)
    return np.max(steady, 0), np.mean(walk, 0), max(length), float(np.mean(position))


def fit(parts):
    steady, walk, length, position = zip(*parts)
    return DriftModel(tuple(map(float, np.max(steady, 0))), tuple(map(float, np.max(walk, 0))), float(max(length)), max(position))


def held_out(job):
    """True sideways drift over D for one path, every third keyframe, stretches of at least FROM metres."""
    model, P, true = job
    P, out = true[0] @ np.linalg.inv(P[0]) @ P, []
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(true[:, :3, 3], axis=0), axis=1))]
    for j in range(3, len(P), 3):
        k = np.arange(0, j, 3)
        k = k[s[j]-s[k] >= FROM]
        if len(k):
            D = model.worst(P[:j+1])[k]
            now = true[k] @ np.linalg.inv(P[k]) @ P[j]
            out.append(np.c_[np.linalg.norm(now[:, :2, 3]-true[j, :2, 3], axis=1), D, s[j]-s[k]])
    return np.concatenate(out)


def main(paths, out=''):
    z = np.load(paths)
    parts = {n: errors(n, z[n+'_est'], z[n+'_true']) for n in ROUTES}
    result = dict(routes={n: dict(steady_deg_per_100m=np.degrees(p[0]*100).round(4).tolist(), length=p[2]) for n, p in parts.items()}, held_out={})
    with ProcessPoolExecutor(8) as pool:
        for n in ROUTES:
            model = fit([p for m, p in parts.items() if m != n])
            rows = np.concatenate(list(pool.map(held_out, [(model, P, z[n+'_true']) for P in z[n+'_est']])))
            ratio = rows[:, 0]/rows[:, 1]
            result['held_out'][n] = dict(stretches=len(rows), over=int((ratio > 1).sum()), worst=float(ratio.max()), typical=float(np.median(ratio)),
                                         largest_drift=float(rows[:, 0].max()), whole_route_D=float(rows[rows[:, 2].argmax(), 1]))
            print(n, json.dumps(result['held_out'][n]))
    model = fit(parts.values())
    result['model'] = dict(steady=model.steady, walk=model.walk, length=model.length, position=model.position, safety=model.safety)
    result['passed'] = not any(h['over'] for h in result['held_out'].values())
    print(json.dumps(result['routes']))
    print(model, 'PASSED' if result['passed'] else 'FAILED')
    if out:
        with open(out, 'w') as f:
            json.dump(result, f, indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:])
