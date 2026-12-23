"""Stage 1 of LOOP_CLOSURE_PLAN.md: drive out over real photos and back over other photos of the same route, then close the loop.

  python -m tools.loop_drive plan OUT [M]                six drives of M metres one way (130). Opens the true paths of Moon_2 to 4
  python -m tools.loop_drive record OUT PART PARTS       motions on the way back, from saved features. Resumes
  python -m tools.loop_drive paths OUT DRIVE SEED        path without loops, once per drive and seed
  python -m tools.loop_drive run OUT DRIVE SEED S|G [SIZES]   loops for every size and direction of added drift. Resumes
  python -m tools.loop_drive checks OUT PATHS.npz        known wrong matches, and added steady turn against the drift estimate
  python -m tools.loop_drive report OUT [S|G|SG] [SIZES]      SIZES: added drift at which the end error must halve (.5,1)
"""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.lunar_score import published_mount
from tools.recordings import photo_poses
from tools.tilt_record import SEEDS, STEP

ROOT = Path('/mnt/e/LuSNAR_results')
KNOWN = {'Moon_2': (ROOT/'leftover_tilt_v1/precise5_Moon_2', ROOT/'local_map_v1/Moon_2'),
         'Moon_3': (ROOT/'leftover_tilt_v1/moon3_precise', ROOT/'local_map_v1/Moon_3'),
         'Moon_4': (ROOT/'local_map_v1_moon4/five', ROOT/'local_map_v1_moon4/more')}
FAR, ZONE = 130., 30.  # m: one way, and where loops are allowed
SIZES, WAYS = [*np.arange(0, 6.01, .5).tolist(), 4.12], 8
FOCAL, SIZE = 610.17784, (1024, 1024)
FALSE_M, FALSE_DEG = .5, 5.


def layout(s, first, far=FAR):
    """Photo numbers of a drive over keyframes with distances s, and where loops are allowed."""
    if first:
        low, high = 0, int(np.searchsorted(s, far))
    else:
        low, high = int(np.searchsorted(s, s[-1]-far, 'right'))-1, len(s)-1
    out = list(range(low, high+1))
    back = list(range(high-1, low-1, -1))
    photos = [STEP*k for k in out]+[STEP*k+2 for k in back]
    allowed = [False]*len(out)+[bool(s[k]-s[low] <= ZONE) for k in back]
    return dict(photos=photos, out=len(out), allowed=allowed)


def plan(out, far=FAR):
    out, far = Path(out), float(far)
    out.mkdir(parents=True, exist_ok=True)
    drives = []
    for name in KNOWN:
        P = photo_poses(name)[::STEP]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]
        drives += [dict(layout(s, first, far), route=name, part='first' if first else 'last') for first in (True, False)]
    file = out/'drives.json'
    if file.exists():
        raise SystemExit(f'{file} exists')
    file.write_text(json.dumps(drives))
    for d in drives:
        print(d['route'], d['part'], 'photos', d['photos'][0], 'to', d['photos'][d['out']-1], 'and back,', len(d['photos']), 'keyframes,', sum(d['allowed']), 'may close')


def feature_file(out, route, photo):
    if route == 'Moon_2' and photo % STEP == 0:
        old = Path(out).parent/'stage0/features'/f'{photo:04}.npz'
    else:
        old = Path(out).parent/'stage1/features'/route/f'{photo:04}.npz'
    return old if old.exists() else Path(out)/'features'/route/f'{photo:04}.npz'


def edge_file(out, k, d, i, gap):
    """Where the match from keyframe i-gap to keyframe i of drive k is stored."""
    if i < d['out']:
        return KNOWN[d['route']][gap > 1]/f'step{STEP*gap}'/f"{d['photos'][i]:04}.npz"
    return Path(out)/f'drive{k}'/f'step{STEP*gap}'/f'{i:04}.npz'


def record(out, part, parts):
    from tools.loop_features import load
    from tools.tilt_record import Recorder
    from visual_slam.keyframe_vo import LIMIT
    cv.setNumThreads(1)
    jobs = [(k, d, i) for k, d in enumerate(json.loads((Path(out)/'drives.json').read_text())) for i in range(d['out'], len(d['photos']))]
    size = -(-len(jobs)//int(parts))
    rec, blank, frames = Recorder(2), np.zeros(SIZE, np.uint8), {}
    for k, d, i in jobs[int(part)*size:(int(part)+1)*size]:
        files = {g: edge_file(out, k, d, i, g) for g in (1, 2, 3)}
        if all(f.exists() for f in files.values()):
            continue
        frames = {q: f for q, f in frames.items() if q[0] == k and q[1] >= i-3}
        for j in range(i-3, i+1):
            if (k, j) not in frames:
                features, stereo = load(feature_file(out, d['route'], d['photos'][j]))
                frames[k, j] = dict(id=j, time=j, images=(blank, blank), features=features, stereo=stereo)
        for g, file in files.items():
            rec.vo.adaptive_params.params[LIMIT] = 1000.*STEP*g
            arrays = {}
            for seed in SEEDS:
                _, arrays[f'obs{seed}'], arrays[f'inlier{seed}'] = rec.edge(frames[k, i-g], frames[k, i], seed)
            file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(file.with_suffix('.tmp.npz'), **arrays)
            file.with_suffix('.tmp.npz').replace(file)
    rec.vo.close()
    print('done', part, parts)


def windows(out, k, d, seed):
    """Path of version W over the drive: the poses of the window after each keyframe, on a level start. Saved once."""
    from tools.window_score import drive, match
    file = Path(out)/'paths'/f'{k}_{seed}.npz'
    if file.exists():
        with np.load(file) as z:
            return [w[:n] for w, n in zip(z['windows'], z['lengths'])]
    edges, kept = {}, []
    for i in range(1, len(d['photos'])):
        for g in (1, 2, 3):
            if i >= g:
                edges[i-g, i] = match((edge_file(out, k, d, i, g), STEP*g), (seed,))[seed]
    start = published_mount()
    _, _, note = drive(edges, len(d['photos']), 'W', lambda w: kept.append(start @ w))
    if note['lost']:
        raise SystemExit(f'Drive {k} seed {seed} lost keyframe {note["lost"]}')
    kept = [start[None]]+kept
    full = np.zeros((len(kept), max(map(len, kept)), 4, 4))
    for w, row in zip(kept, full):
        row[:len(w)] = w
    file.parent.mkdir(exist_ok=True)
    np.savez(file.with_suffix('.tmp.npz'), windows=full, lengths=[len(w) for w in kept], not_converged=note['kept'])
    file.with_suffix('.tmp.npz').replace(file)
    return kept


def paths(out, k, seed):
    windows(out, int(k), json.loads((Path(out)/'drives.json').read_text())[int(k)], int(seed))
    print('done', k, seed)


class Matcher:
    """Matches two keyframes, plain (S) or guided (G), from saved features. file(i) is the feature file of keyframe i."""

    def __init__(self, file, seed, guided=False, shape=SIZE, most=10**9, **kwargs):
        from tools.loop_features import estimator
        from visual_slam.keyframe_vo import LIMIT
        self.file, self.seed, self.guided, self.shape, self.most, self.frames, self.saved = file, seed, guided, shape, most, {}, {}
        self.vo = estimator(2, seed=seed, **kwargs)
        self.vo.core.adaptive_params.params[LIMIT] = 30000.

    def frame(self, i):
        """Only what matching needs: the left features (guided: those with a 3D point) and right pixels of matched ones."""
        if i not in self.frames:
            from tools.loop_features import unpack
            while len(self.frames) >= self.most:  # the oldest go first
                del self.frames[next(iter(self.frames))]
            with np.load(self.file(i)) as z:
                m, p = z[f'm{self.seed}'], z[f'p{self.seed}']
                rows = np.unique(m[:, 0]) if self.guided else np.arange(len(z['lk']))
                at = np.full(len(z['lk']), -1)
                at[rows] = np.arange(len(rows))
                left = unpack(z['lk'][rows], z['lo'][rows]), z['ld'][rows]
                right = unpack(z['rk'][m[:, 1]], z['ro'][m[:, 1]]), np.broadcast_to(np.uint8(0), (len(m), 128))
            pairs = list(zip(at[m[:, 0]].tolist(), range(len(m))))
            blank = np.broadcast_to(np.uint8(0), self.shape)
            self.frames[i] = dict(images=(blank, blank), features=[left, right], matches=pairs, points=(list(p), pairs), X=p/1000,
                                  rows=at[m[:, 0]], small=left[1][at[m[:, 0]]])
        return self.frames[i]

    def __call__(self, old, new, here, there, radius):
        from tools.stream_replay import quiet
        from visual_slam.loop_match import guided_matches
        if not self.guided and (old, new) in self.saved:
            return self.saved[old, new]
        a, b = dict(self.frame(old), id=0, time=0), dict(self.frame(new), id=1, time=1)
        core = self.vo.core
        search = core.temporal_matcher.search
        if self.guided:
            core.temporal_matcher.search = lambda *_: guided_matches(
                (a['rows'], a['small'], a['X']), (b['rows'], b['small'], b['X']), here, there, radius+.3)
        try:
            T, support, _ = quiet(self.vo._motion, a, b, quiet(core.temporal, a['features'][0], b['features'][0], self.seed))
        finally:
            core.temporal_matcher.search = search
        got = None if T is None else (T, len(core.used), bool(support['refined']))
        if not self.guided:
            self.saved[old, new] = got
        return got


def truth(d):
    P = photo_poses(d['route'])[d['photos']]
    return published_mount() @ np.linalg.inv(P[0]) @ P


def one(d, steps, points, true, matcher, size, way, count=True):
    """One drive with added drift. Returns scores with and without loops, and every accepted loop with its true error."""
    from tools.lunar_score import angle, rms
    from visual_slam.drift import LUNAR
    from visual_slam.loop_layer import LoopLayer
    last = [w[-1] for w in steps]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(last)[:, :3, 3], axis=0), axis=1))]
    turn = 2*np.pi*way/WAYS
    add = np.outer(s/s[-1], size*np.array([np.cos(turn), np.sin(turn)]))
    layer = LoopLayer(LUNAR, matcher, FOCAL, SIZE)
    for i, w in enumerate(steps):
        w = w.copy()
        w[:, :2, 3] += add[i+1-len(w):i+1]
        layer.add(w, points[i], search=d['allowed'][i])
    row = dict(size=size, way=way, tried=len(layer.log), passed=sum(n['passed'] for n in layer.log), loops=[])
    for name, P in (('with', layer.path), ('without', layer.input)):
        e = np.array(P)[:, :3, 3]-true[:, :3, 3]
        row[name] = dict(end=float(np.linalg.norm(e[-1])), sideways=float(np.linalg.norm(e[-1, :2])), height=float(e[-1, 2]),
                         ate=rms(np.linalg.norm(e, axis=1)))
    notes = {(n['new'], n['old']): n for n in layer.log}
    for new, old, M, *_ in layer.loops:
        D = np.linalg.inv(np.linalg.inv(true[old]) @ true[new]) @ M
        drift = true[old] @ np.linalg.inv(layer.input[old]) @ layer.input[new]
        off, turned = float(np.linalg.norm(D[:3, 3])), float(angle(D[:3, :3]))
        row['loops'].append(dict(new=new, old=old, error=off, turn=turned, false=bool(off > FALSE_M or turned > FALSE_DEG), D=notes[new, old]['worst'],
                                 drift=float(np.linalg.norm(drift[:2, 3]-true[new][:2, 3])), points=notes[new, old]['points']))
    return row


def ground(out, d, seed):
    """3D points (m) of every keyframe. No stand-ins: one that was meant to be out of view was picked as an old place."""
    points = []
    for photo in d['photos']:
        with np.load(feature_file(out, d['route'], photo)) as z:
            points.append(z[f'p{seed}']/1000)
    return points


def run(out, k, seed, arm, sizes=''):
    out, k, seed = Path(out), int(k), int(seed)
    cv.setNumThreads(1)
    d = json.loads((out/'drives.json').read_text())[k]
    steps, true, matcher = windows(out, k, d, seed), truth(d), Matcher(lambda i: feature_file(out, d['route'], d['photos'][i]), seed, arm == 'G')
    points = ground(out, d, seed)
    file = out/'runs'/f'{arm}_{k}_{seed}.jsonl'
    file.parent.mkdir(exist_ok=True)
    rows = file.read_bytes().split(b'\n')[:-1] if file.exists() else []
    file.write_bytes(b''.join(r+b'\n' for r in rows))
    done = {(r['size'], r['way']) for r in map(json.loads, rows)}
    with file.open('a') as log:
        for size in [float(x) for x in sizes.split(',')] if sizes else SIZES:
            for way in range(WAYS if size else 1):
                if (size, way) not in done:
                    log.write(json.dumps(one(d, steps, points, true, matcher, size, way))+'\n')
                    log.flush()
    matcher.vo.close()
    print('done', k, seed, arm)


def bend(P, b):
    """The path with a constant extra turn of b rad per metre about the vertical."""
    out = [P[0]]
    for a, c in zip(P[:-1], P[1:]):
        t = b*np.linalg.norm(c[:3, 3]-a[:3, 3])
        T = out[-1] @ np.linalg.inv(a) @ c
        T[:3, :3] = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]) @ T[:3, :3]
        out.append(T)
    return np.array(out)


def until_wrong(job):
    """Smallest added steady turn (degrees per 100 m, either way) at which true drift at the end exceeds the estimate."""
    from visual_slam.drift import LUNAR
    P, true = job
    for deg in np.arange(0, 3.001, .05):
        for sign in (1, -1):
            Q = bend(P, sign*np.radians(deg)/100)
            if np.linalg.norm(Q[-1, :2, 3]-true[-1, :2, 3]) > LUNAR.worst(Q)[0]:
                return float(deg)
    return float('nan')


def checks(out, paths):
    from concurrent.futures import ProcessPoolExecutor
    from tools.window_score import match
    from visual_slam.drift import LUNAR
    out, z = Path(out), np.load(paths)
    drives = json.loads((out/'drives.json').read_text())
    result = dict(known_wrong={}, steady_turn={})
    with ProcessPoolExecutor(12) as pool:
        for name in KNOWN:
            P = published_mount() @ z[name+'_est'][0]  # seed 42
            jobs = [((j-g, j), (KNOWN[name][1]/f'step{STEP*g}'/f'{STEP*j:04}.npz', STEP*g)) for g in (2, 3) for j in range(g, len(P))]
            offs = []
            for ((i, j), _), found in zip(jobs, pool.map(match, [q for _, q in jobs], chunksize=8)):
                if found[42] is not None:
                    step = np.linalg.norm((P[i] @ found[42][0])[:3, 3]-P[j][:3, 3]), np.linalg.norm((P[i] @ found[42][0])[:2, 3]-P[j][:2, 3])
                    if step[0] > 1:
                        offs.append((step[1], min(LUNAR.worst(P[i:j+1])[0], 1.5)))
            result['known_wrong'][name] = dict(offered=len(offs), accepted=int(sum(o <= limit for o, limit in offs)),
                                               accepted_at_full_limit=int(sum(o <= 1.5 for o, _ in offs)), nearest=float(min(o for o, _ in offs)))
        jobs = [(k, s) for k in range(len(drives)) for s in SEEDS]
        steps = pool.map(windows, [out]*len(jobs), [k for k, _ in jobs], [drives[k] for k, _ in jobs], [s for _, s in jobs])
        limits = list(pool.map(until_wrong, [(np.array([w[-1] for w in w_]), truth(drives[k])) for (k, _), w_ in zip(jobs, steps)]))
    for k, d in enumerate(drives):
        result['steady_turn'][f"{d['route']} {d['part']}"] = [x for (q, _), x in zip(jobs, limits) if q == k]
    print(json.dumps(result, indent=1))
    (out/'checks.json').write_text(json.dumps(result, indent=1))


def judge(rows, drives, halve=(.5, 1.)):
    """Pass marks of stage 1 for one version. rows: {(drive, seed): [row per size and way]}."""
    routes = sorted({d['route'] for d in drives})
    pick = lambda route, size: {q: [r for r in v if r['size'] == size] for q, v in rows.items() if drives[q[0]]['route'] == route}
    out = dict(found={}, false={}, gain={}, unmoved={})
    for size in sorted({r['size'] for v in rows.values() for r in v}):
        some = [r for v in rows.values() for r in v if r['size'] == size]
        out['found'][size] = float(np.mean([any(not q['false'] for q in r['loops']) for r in some]))
        out['false'][size] = dict(loops=sum(q['false'] for r in some for q in r['loops']), runs=sum(any(q['false'] for q in r['loops']) for r in some), of=len(some))
    for route in routes:
        for size in (.5, 1.):
            v = [r for x in pick(route, size).values() for r in x]
            out['gain'][f'{route} {size}'] = {m: 1-np.mean([r['with'][m] for r in v])/np.mean([r['without'][m] for r in v]) for m in ('end', 'ate')}
        base, entry = pick(route, 0.), {}
        for m in ('end', 'ate'):
            by_seed = {a: np.array([np.mean([r[a][m] for (k, s), x in base.items() if s == seed for r in x]) for seed in SEEDS]) for a in ('with', 'without')}
            margin = 2*max(np.std(x, ddof=1) for x in by_seed.values())
            entry[m] = dict({a: float(x.mean()) for a, x in by_seed.items()}, margin=float(margin), ok=bool(by_seed['with'].mean() <= by_seed['without'].mean()+margin))
        out['unmoved'][route] = entry
    out['true_loops'] = sum(not q['false'] for v in rows.values() for r in v if r['size'] <= 2 for q in r['loops'])
    out['drift_above_D'] = sum(q['drift'] > q['D'] for v in rows.values() for r in v if r['size'] == 0 for q in r['loops'])
    out['marks'] = dict(
        loop_in_every_run=out['found'][0.] == 1, no_worse_without_added_drift=all(e['ok'] for r in out['unmoved'].values() for e in r.values()),
        half_the_end_error=all(out['gain'][f'{route} {size}']['end'] >= .5 for route in routes for size in halve),
        no_false_loop_to_2_m=not any(f['loops'] for size, f in out['false'].items() if size <= 2),
        drift_below_D=out['drift_above_D'] == 0)
    return out


def report(out, arms='SG', halve='.5,1'):
    out = Path(out)
    drives, result = json.loads((out/'drives.json').read_text()), {}
    for arm in arms:
        rows = {}
        for k in range(len(drives)):
            for seed in SEEDS:
                rows[k, seed] = [json.loads(x) for x in (out/'runs'/f'{arm}_{k}_{seed}.jsonl').read_text().splitlines()]
                if len(rows[k, seed]) != 1+(len(SIZES)-1)*WAYS:
                    raise SystemExit(f'{arm} drive {k} seed {seed} is not complete')
        result[arm] = judge(rows, drives, [float(x) for x in halve.split(',')])
        print(arm, json.dumps(result[arm], indent=1))
    (out/'summary.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    dict(plan=plan, record=record, paths=paths, run=run, checks=checks, report=report)[sys.argv[1]](*sys.argv[2:])
