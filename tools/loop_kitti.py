"""Stages 2 and 3a of LOOP_CLOSURE_PLAN.md: loops on real roads, KITTI 05 and 06, later 00 once.

  python -m tools.loop_kitti features OUT 05 FIRST LAST [WORKERS]   features and stereo matches of every photo, five seeds
  python -m tools.loop_kitti path OUT 05 SEED [live]                the pipeline on saved features, without loops
  python -m tools.loop_kitti fit OUT                                drift estimates. Opens the true paths of 04 to 06
  python -m tools.loop_kitti run OUT 05 SEED                        loops on the finished path. Never opens a true path
  python -m tools.loop_kitti report OUT 05,06                       opens the true paths

All steps resume. KITTI 10 is refused. KITTI 00 is refused until OUT/frozen.json exists.
"""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.kitti_dataset import KittiDataset
from tools.live_view import KITTI, LiveView, true_path
from tools.loop_features import SEEDS, estimator, save, unpack
from tools.recordings import check_settings
from tools.stream_replay import quiet

DEVELOP, FINAL = ('04', '05', '06'), '00'
LEVEL = np.array([[0, 0, 1., 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])  # first camera in the world, z down
FALSE_M, FALSE_DEG = 2., 5.


def allowed(out, seq):
    if seq not in DEVELOP and not (seq == FINAL and (Path(out)/'frozen.json').exists()):
        raise SystemExit(f'KITTI {seq} may not be opened')


def data(out, seq):
    allowed(out, seq)
    return KittiDataset(KITTI, seq)


def photo(d, i):
    f = d.frame(i)
    return [cv.imread(str(p), cv.IMREAD_GRAYSCALE) for p in (f.left, f.right)]


def features(out, seq, first, last, workers=4):
    d, folder = data(out, seq), Path(out)/'features'/seq
    folder.mkdir(parents=True, exist_ok=True)
    check_settings(folder, dict(name='KITTI_'+seq, detector='precise', seeds=list(SEEDS)), '*.npz')
    cv.setNumThreads(1)
    core = estimator(int(workers), (d.left_camera, d.right_camera)).core
    for i in range(int(first), min(int(last), len(d.times)-1)+1):
        file = folder/f'{i:06}.npz'
        if not file.exists():
            found = quiet(core.extract_pair, photo(d, i))
            save(file, found, {s: quiet(core.stereo, found, s) for s in SEEDS})
    core.close()
    print('done', seq, first, last)


class Saved:
    """Feeds saved features to a pipeline. Call next(i) before photo i is pushed or restored."""

    def __init__(self, core, folder, seed):
        self.folder, self.seed, self.queue, self.now = folder, seed, [], None
        core.extract_pair, core.stereo = self.extract_pair, self.stereo

    def next(self, i):
        self.queue.append(i)

    def extract_pair(self, images):
        with np.load(self.folder/f'{self.queue.pop(0):06}.npz') as z:
            found = [(unpack(z[s+'k'], z[s+'o']), z[s+'d'].astype(np.float32)) for s in 'lr']
            matches = [tuple(m) for m in z[f'm{self.seed}'].tolist()]
            self.now = found, (matches, (list(z[f'p{self.seed}']), matches))
        return found

    def stereo(self, found, seed=None):
        if self.now[0] is not found or seed != self.seed:
            raise ValueError('Stereo matches of another photo or seed were asked for')
        return self.now[1]


def path(out, seq, seed, live=''):
    from tools.viewdata import watch
    from tools.window_run import load, save as keep
    d, seed, folder = data(out, seq), int(seed), Path(out)/'paths'/f'{seq}_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(1)
    file, stored, last = folder/'windows.jsonl', folder/'state.npz', len(d.times)-1
    rows = file.read_bytes().split(b'\n')[:-1] if file.exists() else []
    if rows and (len(rows) == last+1 or json.loads(rows[-1])['state'] == 'LOST'):
        print('already complete', seq, seed)
        return
    state = load(stored) if stored.exists() else None
    begin = state['ids'][-1]+1 if state else 0
    new = file.with_suffix('.tmp')
    new.write_bytes(b''.join(r+b'\n' for r in rows[:begin]))
    new.replace(file)
    vo = estimator(2, (d.left_camera, d.right_camera), seed=seed, every=1)
    source = Saved(vo.core, Path(out)/'features'/seq, seed)
    size = photo(d, 0)[0].shape
    images = (lambda i: photo(d, i)) if live else (lambda i: [np.broadcast_to(np.uint8(0), size)]*2)
    if state:
        for i in state['ids']:
            source.next(i)
        quiet(vo.restore, state, [(i, d.times[i], *images(i)) for i in state['ids']])
    seen, view = watch(vo.core) if live else {}, None
    if live:
        view = LiveView(vo, seen, 'KITTI_'+seq, max(begin-1, 0), last, size[::-1], float(d.P[0][0, 0]), d.right_camera['C'][0]/1000)
        if state:
            view.start(begin-1, vo.previous['time'], vo.previous['images'])
    with file.open('a') as log:
        for i in range(begin, last+1):
            seen.clear()
            source.next(i)
            pair = images(i)
            e = quiet(vo.push, i, d.times[i], *pair)
            if view:
                view.frame(e, pair)
            poses = [f['camera'].tolist() for f in vo.frames] or [np.eye(4).tolist()]
            log.write(json.dumps(dict(id=i, state=e.state, reason=e.reason, inliers=e.inliers, kept=vo.window_kept, window=poses))+'\n')
            log.flush()
            if e.state == 'LOST':
                break
            if i % 25 == 0 and i:
                keep(stored, vo.state())
    if view:
        view.close()
    vo.close()
    print('done', seq, seed, e.state, i)


def windows(out, seq, seed):
    """Poses of the window after each photo, first camera level, or None if the path was lost."""
    rows = [json.loads(r) for r in (Path(out)/'paths'/f'{seq}_{seed}'/'windows.jsonl').read_text().splitlines()]
    if rows[-1]['state'] == 'LOST':
        return None
    if len(rows) != len(data(out, seq).times):
        raise SystemExit(f'Path of {seq} seed {seed} is not complete')
    return [LEVEL @ np.array(r['window']) for r in rows]


def final(steps):
    """Path after the last refinement of every keyframe."""
    P = []
    for w in steps:
        P[len(P)+1-len(w):] = list(w)
    return np.array(P)


def truth(out, seq):
    allowed(out, seq)
    G = true_path('KITTI_'+seq)[1]
    return LEVEL @ np.linalg.inv(G[0]) @ G


def fit(out):
    """One drift estimate per tested route, from the other routes, and how true drift compares with it."""
    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import asdict
    from tools.drift_fit import errors, fit as join, held_out
    out, est, true = Path(out), {}, {}
    for seq in DEVELOP:
        est[seq] = np.array([final(w) for w in (windows(out, seq, s) for s in SEEDS) if w is not None])
        true[seq] = truth(out, seq)
    parts, result = {q: errors(q, est[q], true[q]) for q in DEVELOP}, {}
    with ProcessPoolExecutor(5) as pool:
        for seq in ('05', '06', FINAL):
            model = join([p for q, p in parts.items() if q != seq])
            result[seq] = dict(model=asdict(model))
            if seq != FINAL:
                rows = np.concatenate(list(pool.map(held_out, [(model, P, true[seq]) for P in est[seq]])))
                ratio = rows[:, 0]/rows[:, 1]
                result[seq].update(stretches=len(rows), over=int((ratio > 1).sum()), worst=float(ratio.max()), largest_D=float(rows[:, 1].max()),
                                   largest_drift=float(rows[:, 0].max()))
    result['steady_deg_per_100m'] = {q: np.degrees(p[0]*100).round(3).tolist() for q, p in parts.items()}
    (out/'drift.json').write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def run(out, seq, seed):
    from tools.loop_drive import Matcher
    from visual_slam.drift import DriftModel
    from visual_slam.loop_layer import LoopLayer, Rules
    out, seed = Path(out), int(seed)
    file = out/'loops'/f'{seq}_{seed}.npz'
    if file.exists():
        print('already complete', seq, seed)
        return
    d, steps = data(out, seq), windows(out, seq, seed)
    if steps is None:
        raise SystemExit(f'{seq} seed {seed} lost its path, so there is nothing to close')
    cv.setNumThreads(1)
    where = lambda i: out/'features'/seq/f'{i:06}.npz'
    size = photo(d, 0)[0].shape
    drift = DriftModel(**json.loads((out/'drift.json').read_text())[seq]['model'])
    matcher = Matcher(where, seed, shape=size, most=120, cameras=(d.left_camera, d.right_camera))
    layer = LoopLayer(drift, matcher, float(d.P[0][0, 0]), size[::-1], Rules(cap=np.inf, most=np.inf, driven=100.))
    for i, w in enumerate(steps):
        with np.load(where(i)) as z:
            layer.add(w, z[f'p{seed}']/1000)
        if i % 100 == 0:
            print(seq, seed, i, 'tried', len(layer.log), 'loops', len(layer.loops), flush=True)
    matcher.vo.close()
    file.parent.mkdir(exist_ok=True)
    np.savez(file.with_suffix('.tmp.npz'), before=layer.input, after=layer.path, pairs=np.array([x[:2] for x in layer.loops], int).reshape(-1, 2),
             motions=np.array([x[2] for x in layer.loops]).reshape(-1, 4, 4), log=json.dumps(layer.log))
    file.with_suffix('.tmp.npz').replace(file)
    print('done', seq, seed, 'tried', len(layer.log), 'loops', len(layer.loops))


def score(before, after, pairs, motions, true):
    """Errors with and without loops, and the true error of every loop."""
    from tools.lunar_score import angle, rms
    row = {}
    for name, P in (('without', before), ('with', after)):
        e = P[:, :3, 3]-true[:, :3, 3]
        row[name] = dict(ate=rms(np.linalg.norm(e, axis=1)), end=float(np.linalg.norm(e[-1])), level=rms(np.linalg.norm(e[:, :2], axis=1)), height=rms(e[:, 2]))
    D = [np.linalg.inv(np.linalg.inv(true[old]) @ true[new]) @ M for (new, old), M in zip(pairs, motions)]
    off, turned = [float(np.linalg.norm(x[:3, 3])) for x in D], [float(angle(x[:3, :3])) for x in D]
    row.update(loops=len(D), false=sum(a > FALSE_M or b > FALSE_DEG for a, b in zip(off, turned)), median_m=float(np.median(off)) if D else None,
               worst_m=max(off, default=None), worst_deg=max(turned, default=None))
    return row


def report(out, seqs):
    out, result = Path(out), {}
    for seq in seqs.split(','):
        true, rows = truth(out, seq), {}
        for seed in SEEDS:
            if windows(out, seq, seed) is None:
                rows[seed] = None
                continue
            with np.load(out/'loops'/f'{seq}_{seed}.npz') as z:
                rows[seed] = score(z['before'], z['after'], z['pairs'], z['motions'], true)
        good = [r for r in rows.values() if r]
        mean = {w: {m: float(np.mean([r[w][m] for r in good])) for m in good[0][w]} for w in ('without', 'with')} if good else None
        gain = 1-mean['with']['ate']/mean['without']['ate'] if good else None
        result[seq] = dict(seeds=rows, mean=mean, gain=gain, marks=dict(
            no_seed_lost=len(good) == len(SEEDS), no_false_loop=bool(good) and not any(r['false'] for r in good), ate_30_percent_lower=bool(good) and gain >= .3))
    name = 'summary_'+seqs.replace(',', '_')+'.json'
    (out/name).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    dict(features=features, path=path, fit=fit, run=run, report=report)[sys.argv[1]](*sys.argv[2:])
