"""Stage 0 of LOOP_CLOSURE_PLAN.md: can the matcher recognise ground seen from the opposite side?

  python -m tools.loop_opposite prepare OUT            tile size and list of pairs. Opens the true path of Moon_2
  python -m tools.loop_opposite run OUT PART PARTS     needs OUT/features from tools.loop_features. The same command resumes
  python -m tools.loop_opposite report OUT

The simulated ground repeats, so two keyframes that face opposite ways see the same texture some tiles apart. Shifting one by
whole tiles gives a pair in a chosen arrangement. The true path picks and judges pairs. The matcher never sees it.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.lunar_score import angle
from tools.recordings import photo_poses
from tools.tilt_record import SEEDS
from visual_slam.keyframe_vo import LIMIT
from visual_slam.stereo_motion import triangulate

NAME, ROOT = 'Moon_2', Path('/mnt/e/LuSNAR_results')
FIVE, MORE = ROOT/'leftover_tilt_v1/precise5_Moon_2/step5', ROOT/'local_map_v1/Moon_2'
CAMERA, SIZE = (610.17784, (512., 512.), .31), 1024
AHEAD, SIDE, TURN = (2, 4, 6, 8, 10, 12, 15, 20), (0, 2, 4), ((150, 165), (165, 181))
EACH, APART, SLOPE, SIMILAR = 12, 30., 3., 3.
NEAR, TURNED, LEAST = .5, 5., 30  # what counts as correct


def shared(X, here, there):
    """Which points X (camera frame of pose here, metres) the camera at pose there also sees, at a similar size."""
    Y = (X @ here[:3, :3].T+here[:3, 3]-there[:3, 3]) @ there[:3, :3]
    z = np.where(Y[:, 2] > .3, Y[:, 2], np.nan)
    f, c, _ = CAMERA
    with np.errstate(invalid='ignore'):
        inside = (np.abs(f*Y[:, 0]/z) < c[0]) & (np.abs(f*Y[:, 1]/z) < c[1])
    ratio = np.linalg.norm(Y, axis=1)/np.linalg.norm(X, axis=1)
    return inside & (ratio < SIMILAR) & (ratio > 1/SIMILAR)


def heading(P):
    h = P[..., :2, 2]
    return h/np.linalg.norm(h, axis=-1, keepdims=True)


def plane(X):
    """Ground z = a x + b y + c around a keyframe, robustly. X in world axes."""
    A, keep = np.c_[X[:, :2], np.ones(len(X))], np.ones(len(X), bool)
    for _ in range(5):
        p = np.linalg.lstsq(A[keep], X[keep, 2], rcond=None)[0]
        r = np.abs(X[:, 2]-A @ p)
        keep = r <= max(.05, 2*np.median(r))
    return p


def tile_size(P, seed=42):
    """Side of a ground tile, from recorded long matches that are wrong by whole tiles. Also the worst misfit."""
    from tools.window_score import match
    D, jobs = [], [(file, gap) for gap in (10, 15) for file in sorted((MORE/f'step{gap}').glob('*.npz'))]
    with ProcessPoolExecutor(10) as pool:
        for (file, gap), found in zip(jobs, pool.map(match, jobs, chunksize=8)):
            j = int(file.stem)//5
            if found[seed] is not None:
                d = ((P[j-gap//5] @ found[seed][0])[:3, 3]-P[j][:3, 3])[:2]
                if np.linalg.norm(d) > 1:
                    D.append(d)
    D, T = np.array(D), 4.12
    for _ in range(10):
        n = np.round(D/T)
        T = (n*D).sum()/(n*n).sum()
    return float(T), float(np.abs(D-n*T).max()), len(D)


def choose(P, ground, T, cells, rng):
    """Up to EACH pairs per arrangement: (ahead, side, turned from, to). ground: a, b, c of each keyframe's plane."""
    h, xy = heading(P), P[:, :2, 3]
    turned = np.degrees(np.arccos(np.clip(h @ h.T, -1, 1)))
    # A keyframe without a known plane (nan) fails the slope comparison.
    n = np.c_[ground[:, :2], -np.ones(len(P))]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    fine = (np.linalg.norm(xy[:, None]-xy, axis=2) >= APART) & (np.degrees(np.arccos(np.clip(n @ n.T, -1, 1))) <= SLOPE)
    out = []
    for ahead, side, low, high in cells:
        found = []
        for i, j in np.argwhere(fine & (turned >= low) & (turned < high)):
            right = np.array([-h[i, 1], h[i, 0]])  # z points down, so this is the rover's right
            for sign in ((1,) if side == 0 else (1, -1)):
                shift = np.round((xy[i]+ahead*h[i]+sign*side*right-xy[j])/T)
                d = xy[j]+shift*T-xy[i]
                if abs(d @ h[i]-ahead) <= 1 and abs(sign*(d @ right)-side) <= 1:
                    x, y = xy[j]+shift*T
                    drop = ground[i] @ (x, y, 1)-ground[j] @ (*xy[j], 1)  # keep the second rover on the first one's ground
                    found.append(dict(a=int(i), b=int(j), shift=[*(shift*T).tolist(), float(drop)], tiles=shift.astype(int).tolist(),
                                      turned=float(turned[i, j]), ahead=float(d @ h[i]), side=float(d @ right)))
        rng.shuffle(found)
        used, kept = {}, []
        for most in (1, 2, len(found)):  # prefer keyframes that were not used yet
            for q in found:
                if len(kept) < EACH and q not in kept and max(used.get(('a', q['a']), 0), used.get(('b', q['b']), 0)) < most:
                    kept.append(q)
                    for k in 'ab':
                        used[k, q[k]] = used.get((k, q[k]), 0)+1
        out += [dict(q, cell=[ahead, side, low, high]) for q in kept]
    return out


def judge(T, a, b):
    """Error of motion T against poses a and b (second one shifted): sideways, height, degrees."""
    E = a @ T
    d = E[:3, 3]-b[:3, 3]
    return float(np.linalg.norm(d[:2])), float(d[2]), float(angle(E[:3, :3].T @ b[:3, :3]))


def prepare(out):
    P = photo_poses(NAME)[::5]
    T, misfit, count = tile_size(P)
    print(f'tile {T:.4f} m from {count} wrong matches, largest misfit {misfit:.2f} m')
    ground = np.full((len(P), 3), np.nan)  # the first keyframe has no recorded points, so it is never picked
    for j in range(1, len(P)):
        with np.load(FIVE/f'{5*j:04}.npz') as z:
            obs = z['obs42'][z['inlier42']].astype(float)
        X = triangulate(obs[(obs[:, 4]-obs[:, 6]) > 15, 4:], *CAMERA)  # within 13 m
        X = X @ P[j][:3, :3].T+P[j][:3, 3]
        near = np.linalg.norm(X[:, :2]-P[j][:2, 3], axis=1) < 8
        ground[j] = plane(X[near])
    cells = [(a, s, *t) for t in TURN for a in AHEAD for s in SIDE]+[(2, 0, 0, 15)]
    pairs = choose(P, ground, T, cells, np.random.default_rng(0))
    for q in pairs:
        q['pose_a'] = P[q['a']].tolist()
        B = P[q['b']].copy()
        B[:3, 3] += q['shift']
        q['pose_b'] = B.tolist()
    file = Path(out)/'pairs.json'
    if file.exists():
        raise SystemExit(f'{file} exists')
    file.write_text(json.dumps(dict(tile=T, misfit=misfit, wrong_matches=count, seed=0, pairs=pairs)))
    print(len(pairs), 'pairs,', len({q[k] for q in pairs for k in 'ab'}), 'keyframes')


def attempt(vo, A, B, a, b, seed, find=None):
    """Match keyframe B to A as the pipeline would, using only matches on ground that both would see.

    find: another search, called with (keypoint rows, descriptors, points) of both.
    """
    core = vo.core
    core.seed = vo.seed = seed
    masks, frames, known = [], [], []
    for (features, stereo), here, there, i in ((A, a, b, 1), (B, b, a, 2)):
        matches, points = stereo[seed]
        X = np.array(points[0]).reshape(-1, 3)/1000
        mask = np.zeros(len(features[0][0]), bool)
        mask[[m[0] for m, good in zip(matches, shared(X, here, there)) if good]] = True
        masks.append(mask)
        rows = np.array([m[0] for m in matches], int)
        known.append((rows, features[0][1][rows], X))
        blank = np.zeros((SIZE, SIZE), np.uint8)
        frames.append(dict(id=i, time=i, images=(blank, blank), features=features, matches=matches, points=points))
    note = dict(seed=seed, ground=[int(m.sum()) for m in masks])
    search = core.temporal_matcher.search

    def visible(*args):
        found = core._search(*args) if find is None else find(*known)
        kept = [m for m in found if masks[0][m.queryIdx] and masks[1][m.trainIdx]]
        note.update(matches=len(found), on_shared=len(kept))
        return kept
    core.temporal_matcher.search = visible
    try:
        T, support, reason = vo._motion(frames[0], frames[1], core.temporal(A[0][0], B[0][0], seed))
    finally:
        core.temporal_matcher.search = search
    if T is None:
        return dict(note, points=0, refined=False, reason=reason)
    side, height, turn = judge(T, a, b)
    return dict(note, points=len(core.used), refined=bool(support['refined']), reason=None, side=side, height=height, turn=turn, T=T.tolist())


def correct(r):
    return bool(r['refined'] and r['side'] <= NEAR and r['turn'] <= TURNED)


def run(out, part, parts):
    from tools.loop_features import estimator, load
    from tools.stream_replay import quiet
    out, part, parts = Path(out), int(part), int(parts)
    cv.setNumThreads(1)
    jobs = list(enumerate(json.loads((out/'pairs.json').read_text())['pairs']))[part::parts]
    file = out/f'result_{part}of{parts}.jsonl'
    rows = file.read_bytes().split(b'\n')[:-1] if file.exists() else []
    file.write_bytes(b''.join(r+b'\n' for r in rows))
    done = {json.loads(r)['pair'] for r in rows}
    vo = estimator(2)
    vo.core.adaptive_params.params[LIMIT] = 30000.
    with file.open('a') as log:
        for k, q in jobs:
            if k in done:
                continue
            A, B = (load(out/'features'/f'{5*q[s]:04}.npz') for s in 'ab')
            for s in SEEDS:
                A[1][s], B[1][s]  # a missing seed must stop the run, not a single result
            results = [quiet(attempt, vo, A, B, np.array(q['pose_a']), np.array(q['pose_b']), s) for s in SEEDS]
            log.write(json.dumps(dict(pair=k, results=results))+'\n')
            log.flush()
    vo.close()
    print('done', part, parts)


def summary(pairs, rows):
    """Share of attempts per arrangement that are correct on at least LEAST points, with every seed counted."""
    if sorted(r['pair'] for r in rows) != list(range(len(pairs))):
        raise SystemExit('Results are missing or doubled')
    cells = {}
    for r in rows:
        cells.setdefault(tuple(pairs[r['pair']]['cell']), []).append(
            [(correct(x) and x['points'] >= LEAST, x['points'] >= LEAST and x['refined'] and not correct(x), x['points']) for x in r['results']])
    return {c: np.array(v, float) for c, v in cells.items()}


def report(out):
    out = Path(out)
    pairs = json.loads((out/'pairs.json').read_text())['pairs']
    rows = [json.loads(x) for f in sorted(out.glob('result_*.jsonl')) for x in f.read_text().splitlines()]
    cells = summary(pairs, rows)
    share = lambda some: {k: np.concatenate([v for c, v in cells.items() if some(c)])[:, :, k] for k in (0, 1)}
    result = {'cells': [dict(ahead=c[0], side=c[1], turned=c[2:], pairs=len(v), correct=v[:, :, 0].mean(), wrong=v[:, :, 1].mean(),
                             points=float(np.median(v[:, :, 2]))) for c, v in cells.items()]}
    for name, some in (('main', lambda c: c[2] >= 150 and 4 <= c[0] <= 12 and c[1] <= 2), ('control', lambda c: c[2] == 0)):
        s = share(some)
        result[name] = dict(pairs=len(s[0]), correct=s[0].mean(), by_seed=s[0].mean(0).tolist(), wrong=s[1].mean())
    result['passed'] = bool(result['main']['correct'] >= .2)
    for c in result['cells']:
        print('ahead {ahead:2} m, side {side} m, turned {turned}: {pairs:2} pairs, correct {correct:.0%}, wrong {wrong:.0%}, median points {points:.0f}'.format(**c))
    for name in ('main', 'control'):
        print(name, json.dumps(result[name]))
    print('PASSED' if result['passed'] else 'FAILED')
    (out/'summary.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    dict(prepare=prepare, run=run, report=report)[sys.argv[1]](*sys.argv[2:])
