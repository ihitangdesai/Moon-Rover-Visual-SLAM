"""Offline scoring of the Moon_1 baseline. The only lunar tool here that opens gt.txt."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path('/mnt/e/LuSNAR/Moon_1')
OPTICAL = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])  # optical axes in an unpitched body frame


def load(out):
    """Merge shards. The one-edge overlaps must agree exactly."""
    rows = {}
    for f in sorted(out.glob('edges_*.jsonl')):
        for r in map(json.loads, f.read_text().splitlines()):
            if r['source'] in rows and rows[r['source']] != r:
                raise ValueError(f'Shard overlap differs at {r["source"]}')
            rows[r['source']] = r
    if sorted(rows) != list(range(1093)):
        raise ValueError('Missing edges')
    return [rows[i] for i in range(1093)]


def reference(rows):
    a = np.loadtxt(ROOT/'gt.txt', delimiter=',', skiprows=1, usecols=range(1, 8))
    t = np.array([int(line.split(',')[0]) for line in (ROOT/'gt.txt').read_text().splitlines()[1:]])
    if len(t) != 1094 or max(abs(int(x)-r['time_ns']) for x, r in zip(t[1:], rows)) > 1000:
        raise ValueError('Timestamps do not match')
    G = np.tile(np.eye(4), (1094, 1, 1))
    G[:, :3, :3] = Rotation.from_quat(a[:, [4, 5, 6, 3]]).as_matrix()
    G[:, :3, 3] = a[:, :3]
    return G


def published_mount():
    M = np.eye(4)
    M[:3, :3] = Rotation.from_euler('y', -20, degrees=True).as_matrix() @ OPTICAL
    M[:3, 3] = 1, -.155, -1.5
    return M


def angle(R):
    return np.degrees(Rotation.from_matrix(R).magnitude())


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def spread(x):
    return dict(n=len(x), mean=float(np.mean(x)), rmse=rms(x), p90=float(np.percentile(x, 90)), max=float(np.max(x)))


def fit_rotation(D, B, keep):
    """Rotation M with body rotvec = M * camera rotvec."""
    c, b = (Rotation.from_matrix(X[keep, :3, :3]).as_rotvec() for X in (D, B))
    return Rotation.align_vectors(b, c)[0].as_matrix()


def main(out):
    out = Path(out)
    rows = load(out)
    G = reference(rows)
    ok = np.array([r['state'] == 'TRACKING' for r in rows])
    D = np.array([r['T'] if r['T'] else np.full((4, 4), np.nan) for r in rows], float)
    B = np.linalg.inv(G[:-1]) @ G[1:]
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1))]
    turn = angle(B[:, :3, :3])
    vo_turn, vo_step = np.full(1093, np.nan), np.linalg.norm(D[:, :3, 3], axis=1)
    vo_turn[ok] = angle(D[ok, :3, :3])
    step = np.diff(dist)
    result = dict(edges=1093, tracked=int(ok.sum()), recovered=sum(r['recovered'] for r in rows),
                  lost=np.flatnonzero(~ok).tolist(), distance_m=float(dist[-1]))
    result['edge_angle_error_deg'] = spread(np.abs(vo_turn-turn)[ok])
    straight = ok & (turn < .05) & (step > .05)
    result['path_ratio_straight'] = dict(n=int(straight.sum()), reference_m=float(step[straight].sum()),
                                         ratio=float(vo_step[straight].sum()/step[straight].sum()))
    # chained poses inside connected runs only
    windows = {}
    for length in (10, 25, 50, 100):
        found = []
        for i in range(0, 1093, 5):
            j = int(np.searchsorted(dist, dist[i]+length))
            if j > 1093 or not ok[i:j].all():
                continue
            C = np.eye(4)
            for k in range(i, j):
                C = C @ D[k]
            found.append(abs(angle(C[:3, :3])-angle(G[i, :3, :3].T @ G[j, :3, :3]))/length)
        windows[length] = spread(found) if found else None
    result['window_angle_error_deg_per_m'] = windows

    M = published_mount()
    E = np.linalg.inv(M) @ B @ M  # reference increments in the left optical frame
    err = np.linalg.inv(D[ok]) @ E[ok]
    result['conditional_published_mount'] = cond = dict(
        rpe_mm=spread(1000*np.linalg.norm(err[:, :3, 3], axis=1)), rpe_deg=spread(angle(err[:, :3, :3])))
    segments, i = [], 0
    path = []
    while i < 1093:
        if not ok[i]:
            i += 1
            continue
        j = i
        P, Q = np.eye(4), np.eye(4)
        pos, ref, rot = [np.zeros(3)], [np.zeros(3)], [0.]
        while j < 1093 and ok[j]:
            P, Q = P @ D[j], Q @ E[j]
            pos.append(P[:3, 3]); ref.append(Q[:3, 3]); rot.append(float(angle(P[:3, :3].T @ Q[:3, :3])))
            j += 1
        pos, ref = np.array(pos), np.array(ref)
        gap = np.linalg.norm(pos-ref, axis=1)
        segments.append(dict(first=i, last=j, reference_m=float(dist[j]-dist[i]), ate_m=rms(gap),
                             end_m=float(gap[-1]), end_deg=rot[-1]))
        path += [dict(frame=i+k, segment=len(segments)-1, vo=pos[k].tolist(), reference=ref[k].tolist(),
                      error_m=float(gap[k]), error_deg=rot[k]) for k in range(len(pos))]
        i = j
    cond['segments'] = segments

    half = np.arange(1093) < 546
    big = ok & (turn > .1)
    R = fit_rotation(D, B, big & half)
    test = big & ~half

    def axis_error(X):
        c, b = (Rotation.from_matrix(Y[test, :3, :3]).as_rotvec(degrees=True) for Y in (D, B))
        return rms(np.linalg.norm(b-c @ X.T, axis=1))
    forward = R @ [0, 0, 1]
    result['mount_check'] = dict(
        n_fit=int((big & half).sum()), n_test=int(test.sum()),
        fitted_minus_published_deg=float(angle(R.T @ M[:3, :3])),
        optical_axis_down_pitch_deg=float(np.degrees(np.arctan2(forward[2], forward[0]))),
        optical_axis_yaw_deg=float(np.degrees(np.arctan2(forward[1], forward[0]))),
        test_axis_rmse_deg=dict(fitted=axis_error(R), published=axis_error(M[:3, :3])))

    worst = [i for i in np.argsort(-np.nan_to_num(np.abs(vo_turn-turn), nan=1e9))[:20]]
    result['worst'] = [dict(source=int(i), state=rows[i]['state'], angle_error=float(abs(vo_turn[i]-turn[i])),
                            reference_turn=float(turn[i]), step_m=float(step[i]), step_error_m=float(vo_step[i]-step[i]),
                            **{k: rows[i][k] for k in ('stereo', 'temporal', 'used', 'inliers', 'residual_px')})
                       for i in worst]
    result['support'] = {k: dict(zip(('min', 'median', 'max'), np.percentile([r[k] for r in rows], [0, 50, 100]).tolist()))
                         for k in ('stereo', 'temporal', 'used', 'inliers')}
    result = json.loads(json.dumps(result))
    (out/'summary.json').write_text(json.dumps(result, indent=1).replace('NaN', 'null'))
    (out/'path.json').write_text(json.dumps(path))
    show = dict(result)
    show['worst'] = [' '.join(f'{k}={v:.3g}' if isinstance(v, float) else f'{k}={v}' for k, v in w.items()) for w in result['worst']]
    print(json.dumps(show, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
