"""Stage 3b of LOOP_CLOSURE_PLAN.md: loops on a whole Moon route, on its keyframes (every fifth photo).

  python -m tools.loop_moon features OUT Moon_2 FIRST LAST [WORKERS]   keyframe numbers, not photo numbers
  python -m tools.loop_moon path OUT Moon_2 SEED [live]                the pipeline on saved features, without loops
  python -m tools.loop_moon run OUT Moon_2 SEED                        loops on the finished path. Never opens a true path
  python -m tools.loop_moon report OUT Moon_2                          opens the true path

All steps resume. Moon_5 is refused until OUT/frozen.json exists, Moon_6 and Moon_7 until that file names them (tools/relief_run.py),
Moon_8 and 9 always.
"""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.live_view import LUSNAR, LiveView
from tools.loop_features import SEEDS, estimator, save
from tools.loop_kitti import Saved
from tools.lunar_score import published_mount
from tools.recordings import check_settings
from tools.stream_replay import quiet

STEP, FOCAL, SIZE = 5, 610.17784, (1024, 1024)
FALSE_M, FALSE_DEG = .5, 5.


def opened(out, name):
    """Whether OUT/frozen.json opens this route. The file of stage 3b names none and means Moon_5."""
    file = Path(out)/'frozen.json'
    return name in ('Moon_5', 'Moon_6', 'Moon_7') and file.exists() and name in json.loads(file.read_text()).get('opens', ['Moon_5'])


class Route:
    def __init__(self, out, name):
        if name not in ('Moon_2', 'Moon_3', 'Moon_4') and not opened(out, name):
            raise SystemExit(f'{name} may not be opened')
        self.name, self.root = name, LUSNAR/name
        self.files = sorted(p.name for p in (self.root/'image0/color').glob('*.png'))[::STEP]
        self.times = [int(f[:-4]) for f in self.files]

    def photo(self, i):
        return [cv.imread(str(self.root/k/'color'/self.files[i]), cv.IMREAD_GRAYSCALE) for k in ('image0', 'image1')]


def features(out, name, first, last, workers=4):
    r, folder = Route(out, name), Path(out)/'features'/name
    folder.mkdir(parents=True, exist_ok=True)
    check_settings(folder, dict(name=name, detector='precise', seeds=list(SEEDS), step=STEP), '*.npz')
    cv.setNumThreads(1)
    core = estimator(int(workers)).core
    for i in range(int(first), min(int(last), len(r.files)-1)+1):
        file = folder/f'{i:06}.npz'
        if not file.exists():
            found = quiet(core.extract_pair, r.photo(i))
            save(file, found, {s: quiet(core.stereo, found, s) for s in SEEDS})
    core.close()
    print('done', name, first, last)


def path(out, name, seed, live=''):
    """A Moon route has a few hundred keyframes, so an interrupted path simply starts again."""
    from tools.viewdata import watch
    r, seed, file = Route(out, name), int(seed), Path(out)/'paths'/f'{name}_{seed}.jsonl'
    if file.exists():
        print('already complete', name, seed)
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(1)
    vo = estimator(2, seed=seed, every=1)  # only keyframes are given, so each one is a keyframe
    source = Saved(vo.core, Path(out)/'features'/name, seed)
    seen, last, rows = watch(vo.core) if live else {}, len(r.files)-1, []
    view = LiveView(vo, seen, name, 0, last, SIZE, FOCAL, .31, 20) if live else None
    blank = [np.broadcast_to(np.uint8(0), SIZE)]*2
    for i in range(last+1):
        seen.clear()
        source.next(i)
        pair = r.photo(i) if live else blank
        e = quiet(vo.push, i, r.times[i], *pair)
        if view:
            e.frame_id = STEP*i
            view.frame(e, pair)
        rows.append(json.dumps(dict(id=i, state=e.state, reason=e.reason, inliers=e.inliers, kept=vo.window_kept,
                                    window=[f['camera'].tolist() for f in vo.frames] or [np.eye(4).tolist()])))
        if e.state == 'LOST':
            break
    if view:
        view.close()
    vo.close()
    file.with_suffix('.tmp').write_text('\n'.join(rows)+'\n')
    file.with_suffix('.tmp').replace(file)
    print('done', name, seed, e.state, i)


def windows(out, name, seed):
    rows = [json.loads(x) for x in (Path(out)/'paths'/f'{name}_{seed}.jsonl').read_text().splitlines()]
    return None if rows[-1]['state'] == 'LOST' else [published_mount() @ np.array(x['window']) for x in rows]


def run(out, name, seed):
    from tools.loop_drive import Matcher
    from visual_slam.drift import LUNAR
    from visual_slam.loop_layer import LoopLayer
    Route(out, name)
    out, seed = Path(out), int(seed)
    file, steps = out/'loops'/f'{name}_{seed}.npz', windows(out, name, seed)
    if steps is None:
        raise SystemExit(f'{name} seed {seed} lost its path, so there is nothing to close')
    cv.setNumThreads(1)
    where = lambda i: out/'features'/name/f'{i:06}.npz'
    matcher = Matcher(where, seed, most=120)
    layer = LoopLayer(LUNAR, matcher, FOCAL, SIZE)
    for i, w in enumerate(steps):
        with np.load(where(i)) as z:
            layer.add(w, z[f'p{seed}']/1000)
    matcher.vo.close()
    file.parent.mkdir(exist_ok=True)
    np.savez(file.with_suffix('.tmp.npz'), before=layer.input, after=layer.path, pairs=np.array([x[:2] for x in layer.loops], int).reshape(-1, 2),
             motions=np.array([x[2] for x in layer.loops]).reshape(-1, 4, 4), log=json.dumps(layer.log), worst=LUNAR.worst(layer.input))
    file.with_suffix('.tmp.npz').replace(file)
    print('done', name, seed, 'tried', len(layer.log), 'loops', len(layer.loops))


def score(before, after, pairs, motions, log, true):
    from tools.lunar_score import angle, rms
    row, at = {}, {(n['new'], n['old']): n for n in log}
    for kind, P in (('without', before), ('with', after)):
        e = P[:, :3, 3]-true[:, :3, 3]
        row[kind] = dict(ate=rms(np.linalg.norm(e, axis=1)), end=float(np.linalg.norm(e[-1])), sideways=float(np.linalg.norm(e[-1, :2])), height=float(e[-1, 2]))
    row['loops'] = []
    for (new, old), M in zip(pairs.tolist(), motions):
        D = np.linalg.inv(np.linalg.inv(true[old]) @ true[new]) @ M
        off, turned = float(np.linalg.norm(D[:3, 3])), float(angle(D[:3, :3]))
        drift = float(np.linalg.norm((true[old] @ np.linalg.inv(before[old]) @ before[new])[:2, 3]-true[new][:2, 3]))
        row['loops'].append(dict(new=new, old=old, error=off, turn=turned, false=off > FALSE_M or turned > FALSE_DEG, drift=drift,
                                 D=at[new, old]['worst'], points=at[new, old]['points']))
    row['tried'], row['passed'] = len(log), sum(n['passed'] for n in log)
    return row


def judge(rows):
    """Pass marks of stage 3b. rows: one score per seed, None for a lost path."""
    good = [r for r in rows if r]
    if len(good) < 2:
        return dict(marks=dict(enough_seeds=False))
    pick = lambda kind, m: np.array([r[kind][m] for r in good])
    sd = {m: 2*max(pick(k, m).std(ddof=1) for k in ('with', 'without')) for m in ('end', 'ate')}
    mean = {k: {m: float(pick(k, m).mean()) for m in good[0][k]} for k in ('without', 'with')}
    drop = mean['without']['end']-mean['with']['end']
    loops = [q for r in good for q in r['loops']]
    return dict(mean=mean, twice_sd={m: float(x) for m, x in sd.items()}, end_gain=drop/mean['without']['end'], marks=dict(
        no_seed_lost=len(good) == len(rows), no_false_loop=not any(q['false'] for q in loops),
        true_loop_in_4_of_5=sum(any(not q['false'] for q in r['loops']) for r in good) >= 4,
        end_30_percent_lower=bool(drop >= .3*mean['without']['end'] and drop > sd['end']),
        ate_no_worse=bool(mean['with']['ate'] <= mean['without']['ate']+sd['ate']), drift_below_D=all(q['drift'] < q['D'] for q in loops)))


def report(out, name):
    from tools.recordings import photo_poses
    Route(out, name)
    P = photo_poses(name)[::STEP]
    true, rows = published_mount() @ np.linalg.inv(P[0]) @ P, {}
    for seed in SEEDS:
        file = Path(out)/'loops'/f'{name}_{seed}.npz'
        if windows(out, name, seed) is None:
            rows[seed] = None
            continue
        with np.load(file) as z:
            rows[seed] = score(z['before'], z['after'], z['pairs'], z['motions'], json.loads(str(z['log'])), true)
    result = dict(judge(list(rows.values())), seeds=rows)
    (Path(out)/f'summary_{name}.json').write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    dict(features=features, path=path, run=run, report=report)[sys.argv[1]](*sys.argv[2:])
