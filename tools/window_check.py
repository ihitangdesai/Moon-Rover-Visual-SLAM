"""Does the pipeline with the local map equal the scored result? python -m tools.window_check RUN FIVE MORE Moon_1 [OUT.json]

RUN from tools.window_run. FIVE and MORE are the 5-frame and window recordings. A partial run is compared but not scored.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tools.keyframe_check import error
from tools.recordings import photo_poses, photo_times, require
from tools.rotation_sources import chain
from tools.tilt_record import STEP
from tools.window_score import WINDOW, drive, match, require_more


def main(run, five, more, name, out=''):
    note = json.loads((Path(run)/'settings.json').read_text())
    if (note['name'], note['window']) != (name, WINDOW):
        raise SystemExit(f"{run} is {note['name']} with a window of {note['window']}")
    if note.get('relief'):
        raise SystemExit(f'{run} was made with relief patches. Use tools.relief_run check')
    require_more(more, name)
    require(five, name, 'precise')
    rows = [json.loads(x) for x in (Path(run)/'poses.jsonl').read_text().splitlines()]
    if [r['id'] for r in rows] != list(range(1, len(rows)+1)):
        raise SystemExit('Rows are missing')
    left = len(photo_times(name))-1-len(rows)
    if left:
        print(f'NOT SCORED: the last {left} photos are missing. Run tools.window_run with LAST = end.')
    lost, count = sum(r['state'] != 'TRACKING' for r in rows), len(rows)//STEP+1
    result = dict(frames=len(rows), missing=left, lost=lost, kept=rows[-1]['kept'], fallback=sum(r['source'] != (r['id']-1)//5*5 for r in rows),
                  seconds_per_frame=float(np.mean([r['latency'] for r in rows])),
                  window_seconds=float(np.median([r['stages']['window'] for r in rows if 'window' in r['stages']])))
    if not lost:
        jobs = [((j-g, j), (Path(five if g == 1 else more)/f'step{STEP*g}'/f'{STEP*j:04}.npz', STEP*g))
                for g in (1, 2, 3) for j in range(g, count)]
        with ProcessPoolExecutor(14) as pool:
            found = pool.map(match, [j for _, j in jobs], chunksize=4)
            edges = {k: m[note['seed']] for (k, _), m in zip(jobs, found)}
        offline = drive(edges, count, 'W')
        result['offline_lost'] = offline[2]['lost']
        result['equal'] = False
    if not lost and not result['offline_lost']:
        # Both as steps between keyframes in camera axes.
        P, C = offline[0], chain(np.array([r['T'] for r in rows]))
        want, got = np.linalg.inv(P[:-1]) @ P[1:], C[::STEP][:count]
        D = np.linalg.inv(want) @ np.linalg.inv(got[:-1]) @ got[1:]
        turn = np.linalg.norm(np.stack([D[:, 2, 1]-D[:, 1, 2], D[:, 0, 2]-D[:, 2, 0], D[:, 1, 0]-D[:, 0, 1]], 1), axis=1)/2
        result.update(max_m=float(np.linalg.norm(D[:, :3, 3], axis=1).max()), max_rad=float(turn.max()), offline_kept=offline[2]['kept'])
        result['equal'] = bool(result['max_m'] <= 1e-6 and result['max_rad'] <= 1e-6)
        if not left:
            truth = photo_poses(name)
            result['pipeline'], _ = error(C, truth)
            result['offline'], _ = error(chain(want), truth[::STEP])
    print(name, json.dumps(result, indent=1))
    if out:
        Path(out).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
