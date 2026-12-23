"""Checks of loop closure inside the pipeline. See LOOP_CLOSURE_PLAN.md, stage 4.

  python -m tools.loop_check offline RUN FEATURES     RUN of tools.window_run with loops, against the offline layer and matcher
  python -m tools.loop_check same RUN OTHER           corrected paths of two runs, as after an interruption
  python -m tools.loop_check plain RUN OLD            every motion of a run with loops against an earlier run without
  python -m tools.loop_check score RUN Moon_5         opens the true path

FEATURES holds one file per keyframe, numbered from 0, from tools.loop_moon.
"""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

LIMIT = 1e-6


def rows(run):
    return [json.loads(x) for x in (Path(run)/'poses.jsonl').read_text().splitlines()]


def apart(a, b):
    return float(np.abs(np.asarray(a)-np.asarray(b)).max()) if np.shape(a) == np.shape(b) else float('inf')


def finish(result, *good):
    print(json.dumps(dict(result, passed=bool(all(good))), indent=1))
    if not all(good):
        raise SystemExit(1)


def offline(run, features):
    from tools.loop_drive import Matcher
    from tools.loop_moon import FOCAL, SIZE
    from tools.lunar_score import published_mount
    from visual_slam.drift import LUNAR
    from visual_slam.loop_layer import LoopLayer
    cv.setNumThreads(1)
    note = json.loads((Path(run)/'settings.json').read_text())
    if note.get('relief'):
        raise SystemExit('The offline matcher has the image centre at 512, a run with relief patches at 511.5')
    seed = note['seed']
    windows = [[np.eye(4).tolist()]]+[r['window'] for r in rows(run) if 'window' in r]
    where = lambda i: Path(features)/f'{i:06}.npz'
    matcher = Matcher(where, seed, most=120)
    layer = LoopLayer(LUNAR, matcher, FOCAL, SIZE)
    for i, w in enumerate(windows):
        with np.load(where(i)) as z:
            layer.add(published_mount() @ np.array(w), z[f'p{seed}']/1000)
    matcher.vo.close()
    with np.load(Path(run)/'loops.npz') as z:
        order = {int(k): i for i, k in enumerate(z['ids'])}
        loops, path, given = [(order[a], order[b]) for a, b in z['closed'].tolist()], z['path'], z['given']
    far, base = apart(path, layer.path), apart(given, layer.input)
    finish(dict(keyframes=len(path), loops=loops, offline_loops=[x[:2] for x in layer.loops], corrected_apart=far, plain_apart=base),
           loops == [x[:2] for x in layer.loops], far <= LIMIT, base <= LIMIT)


def same(run, other):
    with np.load(Path(run)/'loops.npz') as a, np.load(Path(other)/'loops.npz') as b:
        far, loops = apart(a['path'], b['path']), a['closed'].tolist() == b['closed'].tolist()
        n = len(a['closed'])
    finish(dict(corrected_apart=far, same_loops=loops, loops=n), far <= LIMIT, loops, n > 0)


def plain(run, old):
    a, b = rows(run), rows(old)
    if [r['id'] for r in a] != [r['id'] for r in b]:
        raise SystemExit('The runs cover different photos')
    states = [r['state'] for r in a] == [r['state'] for r in b]
    far = max(apart(x['T'], y['T']) for x, y in zip(a, b) if x['T'] is not None or y['T'] is not None)
    with np.load(Path(run)/'loops.npz') as z:
        loops = z['closed'].tolist()
    finish(dict(photos=len(a), motions_apart=far, same_states=states, loops=loops), far <= LIMIT, states)


def score(run, name):
    from tools.lunar_score import angle, published_mount, rms
    from tools.recordings import photo_poses
    P = photo_poses(name)
    with np.load(Path(run)/'loops.npz') as z:
        ids, path, given, closed = z['ids'], z['path'], z['given'], z['closed'].tolist()
    true = published_mount() @ np.linalg.inv(P[0]) @ P[ids]
    out = {}
    for kind, Q in (('without', given), ('with', path)):
        e = np.linalg.norm(Q[:, :3, 3]-true[:, :3, 3], axis=1)
        out[kind] = dict(ate=rms(e), end=float(e[-1]))
    out['loops'], order = [], {int(k): i for i, k in enumerate(ids)}
    for a, b in closed:
        i, j = order[a], order[b]
        D = np.linalg.inv(np.linalg.inv(true[j]) @ true[i]) @ np.linalg.inv(path[j]) @ path[i]
        out['loops'].append(dict(new=a, old=b, corrected_path_off_m=float(np.linalg.norm(D[:3, 3])), deg=float(angle(D[:3, :3]))))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    dict(offline=offline, same=same, plain=plain, score=score)[sys.argv[1]](*sys.argv[2:])
