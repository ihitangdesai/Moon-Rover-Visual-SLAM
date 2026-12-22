"""Pass marks of KEYFRAME_VO_PLAN.md. python -m tools.keyframe_check RUN RECORDING Moon_1 [OUT.json]"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tools.lunar_score import angle, rms
from tools.recordings import photo_poses, require
from tools.rotation_sources import chain
from tools.tilt_score import SEEDS, motions


def error(C, truth):
    ref = np.linalg.inv(truth[0]) @ truth
    e = np.linalg.norm(C[:, :3, 3]-ref[:, :3, 3], axis=1)
    return dict(ate=rms(e), end=float(e[-1]), end_deg=float(angle(C[-1][:3, :3].T @ ref[-1][:3, :3]))), e


def main(run, recording, name, out=''):
    rows = sorted((json.loads(x) for f in Path(run).glob('poses_*.jsonl') for x in f.read_text().splitlines()),
                  key=lambda r: r['id'])
    note = Path(run)/'settings.json'  # runs from before this file used the default detector
    require(recording, name, json.loads(note.read_text())['detector'] if note.exists() else 'default')
    truth = photo_poses(name)
    last = len(truth)-1
    if [r['id'] for r in rows] != list(range(1, last+1)):
        raise SystemExit(f'Incomplete run: {len(rows)} of {last} frames')
    lost = sum(r['state'] != 'TRACKING' for r in rows)
    fallback = sum(r['source'] != (r['id']-1)//5*5 for r in rows)
    result = dict(lost=lost, fallback=fallback, unrefined=sum(r['method'] != 'PnP+RANSAC, refined' for r in rows),
                  latency_median=float(np.median([r['latency'] for r in rows])))
    if not lost:
        C = chain(np.array([r['T'] for r in rows]))
        jobs = [(Path(recording)/'step5', i, dict.fromkeys(SEEDS), ['DBC']) for i in range(5, last+1, 5)]
        with ProcessPoolExecutor(14) as pool:
            offline = np.array([m[42]['DBC'][0] for m in pool.map(motions, jobs, chunksize=4)])
        keys = C[::5]
        D = np.linalg.inv(offline) @ np.linalg.inv(keys[:-1]) @ keys[1:]
        # Small angles from the skew part, exact where acos loses precision.
        turn = np.linalg.norm(np.stack([D[:, 2, 1]-D[:, 1, 2], D[:, 0, 2]-D[:, 2, 0], D[:, 1, 0]-D[:, 0, 1]], 1), axis=1)/2
        result.update(max_m=float(np.linalg.norm(D[:, :3, 3], axis=1).max()), max_rad=float(turn.max()))
        result['pipeline'], e = error(C, truth)
        result['offline'], _ = error(chain(offline), truth[::5])
        between = np.arange(len(e)) % 5 != 0
        result['ate_keyframes'], result['ate_between'] = rms(e[~between]), rms(e[between])
        result['gates'] = [bool(result['max_m'] <= 1e-6 and result['max_rad'] <= 1e-6), fallback == 0,
                           bool(result['pipeline']['ate'] <= 1.05*result['offline']['ate'])]
    print(name, json.dumps(result, indent=1))
    if out:
        Path(out).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
