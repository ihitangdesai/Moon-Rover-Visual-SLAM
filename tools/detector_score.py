"""Part 2 of LEFTOVER_TILT_PLAN.md: default detector Q against corrected detector P, five seeds, 5-frame steps.

  python -m tools.detector_score Moon_1 Q_RECORDING P_RECORDING OUT.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tools.live_view import LUSNAR, true_path
from tools.lunar_score import angle, rms
from tools.rotation_sources import chain
from tools.tilt_score import SEEDS, motions


def poses_at(photos, times, poses):
    """True poses matched to photos by time. Rows can be repeated in the file, so counting rows is not safe."""
    photos, times = np.asarray(photos), np.asarray(times)
    at = np.abs(times[None]-photos[:, None]).argmin(1)
    if np.abs(times[at]-photos).max() > 1000:
        raise ValueError('A photo has no true pose')
    for i in np.flatnonzero(np.bincount(np.unique(times, return_inverse=True)[1]) > 1):
        same = poses[times == np.unique(times)[i]]
        if np.abs(same-same[0]).max() > 1e-3:
            raise ValueError('Repeated true poses disagree')
    return poses[at]


def main(name, q, p, out):
    photos = sorted(int(f.stem) for f in (LUSNAR/name/'image0/color').glob('*.png'))
    truth = poses_at(photos, *true_path(name))[::5]
    ref = np.linalg.inv(truth[0]) @ truth
    result = {}
    with ProcessPoolExecutor(15) as pool:
        for arm, folder in (('Q', q), ('P', p)):
            jobs = [(Path(folder)/'step5', 5*i, dict.fromkeys(SEEDS), ['BC']) for i in range(1, len(truth))]
            found = list(pool.map(motions, jobs, chunksize=2))
            rows = []
            for s in SEEDS:
                T = [f[s]['BC'][0] for f in found]
                lost = sum(t is None for t in T)
                if lost:
                    rows.append(dict(lost=lost))
                    continue
                C = chain(np.array(T))
                e = np.linalg.norm(C[:, :3, 3]-ref[:, :3, 3], axis=1)
                rows.append(dict(lost=0, ate=rms(e), end=float(e[-1]), end_deg=float(angle(C[-1][:3, :3].T @ ref[-1][:3, :3])),
                                 height=-float(truth[0][2, :3] @ (C[-1]-ref[-1])[:3, 3])))
            result[arm] = dict(seeds=rows, unrefined=sum(f[s]['BC'][1] for f in found for s in SEEDS))
            if not any(r['lost'] for r in rows):
                result[arm]['mean'] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                result[arm]['sd'] = {k: float(np.std([r[k] for r in rows], ddof=1)) for k in rows[0]}
                print(name, arm, ' '.join(f"{k} {v:.4f}±{result[arm]['sd'][k]:.4f}" for k, v in result[arm]['mean'].items()), 'unrefined', result[arm]['unrefined'])
            else:
                print(name, arm, 'lost', [r['lost'] for r in rows])
    if all('mean' in r for r in result.values()):
        gap = result['Q']['mean']['ate']-result['P']['mean']['ate']
        margin = 2*max(r['sd']['ate'] for r in result.values())
        result['no_harm'], result['improves'] = gap >= -margin, gap > margin
        print(f'{name} P lower by {gap:+.4f} m, margin {margin:.4f}: no harm {gap >= -margin}, improvement {gap > margin}')
    Path(out).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
