"""Offline M1 scoring. The only streaming tool that opens reference poses."""
import json
import sys
from pathlib import Path

import numpy as np

from tools.kitti_evaluate import error, poses
from tools.stream_replay import ARCHIVE, ROOT


def metrics(steps, gt):
    T, pos, rot, rel = np.eye(4), [0.], [0.], []
    for i, D in enumerate(steps):
        D = np.asarray(D)
        T = T @ D
        rel.append(error(D, np.linalg.inv(gt[i]) @ gt[i+1]))
        m, deg = error(T, np.linalg.inv(gt[0]) @ gt[i+1])
        pos.append(m)
        rot.append(deg)
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    return dict(ate_m=rms(pos), end_m=pos[-1], end_deg=rot[-1],
                rpe_mm=1000*rms([r[0] for r in rel]), rpe_deg=rms([r[1] for r in rel]))


def latency(rows):
    x = 1000*np.array([r['latency'] for r in rows])
    return dict(n=len(x), **dict(zip(('p50', 'p90', 'p95', 'max'), np.percentile(x, [50, 90, 95, 100]).tolist())),
                sd=float(x.std()), hz=float(1000/x.mean()),
                stages={k: float(1000*np.median([r['stages'].get(k, 0.) for r in rows]))
                        for k in rows[0]['stages']},
                read=float(1000*np.median([r['io']['read'] for r in rows])),
                decode=float(1000*np.median([r['io']['decode'] for r in rows])))


def queue(service, arrival):
    """One worker. FIFO lag and backlog, and frames skipped if only the newest is taken."""
    free, lag, backlog, finish = 0., [], 0, []
    for a, s in zip(arrival, service):
        backlog = max(backlog, sum(f > a for f in finish))
        free = max(free, a)+s
        finish.append(free)
        lag.append(free-a)
    done, t, i = 0, arrival[0], 0
    while i < len(arrival):
        t = max(t, arrival[i])+service[i]
        done += 1
        newest = int(np.searchsorted(arrival, t, side='right'))-1
        i = max(newest, i+1)
    return dict(final_lag_s=lag[-1], max_waiting=int(backlog), processed_latest_only=done, offered=len(arrival))


def main(root):
    root = Path(root)
    load = lambda k: json.loads((root/k/'result.json').read_text())
    archive = [json.loads(np.load(ARCHIVE/f'edge{i:02}.npz')['record'].tobytes())['A'] for i in range(40)]
    gt = poses(ROOT/'data_odometry_poses/dataset/poses/04.txt', 271)
    base, streams = load('baseline'), [load(f'stream{i}') for i in (1, 2, 3)]
    replays = {s: load(f'replay{s}') for s in (1, 7, 42, 123, 2024)}
    T = lambda rows: [r['T'] for r in rows]
    old = [r['transformation_matrix'] for r in archive]
    score = dict(archive=metrics(old, gt), streaming=metrics(T(streams[0]['rows']), gt),
                 ensemble={s: metrics(T(r['rows']), gt) for s, r in replays.items()})
    limit = {k: max(max(m[k] for m in score['ensemble'].values()), 1.05*v) for k, v in score['archive'].items()}
    r42 = replays[42]['rows']
    diff = [float(np.abs(np.subtract(r['T'], o)).max()) for r, o in zip(r42, old)]
    bt, st = latency(base['rows']), latency([r for s in streams for r in s['rows']])
    gates = {
        '1 baseline is archive, bit exact': T(base['rows']) == old[:10],
        '2a keypoints exact': all(r['keypoints_equal'] for r in r42),
        '2b decisions': all((r['method'], r['recovered']) == (a['chosen_method'], a['recovery']['accepted'])
                            for r, a in zip(r42, archive)),
        '2c inliers, first 10 and all recoveries': [r['inliers'] for r in r42[:10]] ==
            [r['inliers'] for r in base['rows']] and all(r['inliers'] == a['recovery']['validated_support']
                                                         for r, a in zip(r42, archive) if r['recovered']),
        '2d transform within 1e-9': max(diff) <= 1e-9,
        '3 streaming accuracy': all(r['success'] for r in streams[0]['rows']) and
            all(score['streaming'][k] <= limit[k] for k in limit),
        '4 p95 at least 5x lower': bt['p95'] >= 5*st['p95'],
        '5 bounded state, no files': all(r['retained'] == [1, 1, 0] for s in streams for r in s['rows'])
            and not any(s['written'] for s in streams),
        '7 repeats identical': all(T(s['rows']) == T(streams[0]['rows']) for s in streams)}
    arrival = np.array(streams[0]['times'][1:])/1e9
    fifo = queue([r['latency'] for r in streams[0]['rows']], arrival)
    result = dict(gates=gates, accuracy=score, limits=limit, replay_max_diff=max(diff),
                  replay_worst_source=int(np.argmax(diff)), baseline=bt, streaming=st,
                  deadline_100ms_met=int(sum(r['latency'] <= .1 for s in streams for r in s['rows'])),
                  queue=fifo, baseline_queue=queue([r['latency'] for r in base['rows']], arrival[:10]),
                  memory={k: dict(first=v['rows'][0]['rss'], last=v['rows'][-1]['rss'], peak=v['peak_mib'])
                          for k, v in dict(baseline=base, stream1=streams[0]).items()})
    (root/'summary.json').write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
