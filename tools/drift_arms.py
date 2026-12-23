"""Stage 1 of DRIFT_PLAN.md: fixes for the motion between keyframes, scored on recorded matches, five seeds.

  python -m tools.drift_arms patches OUT Moon_1      right-image positions measured again (P)
  python -m tools.drift_arms errors OUT              expected error of a match (K), all four routes
  python -m tools.drift_arms score OUT Moon_1        every arm. The true path is opened after all paths are finished

Arms: now, C centre only, then any of S size check, P patches, K weights, and R the random control of S.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.live_view import LUSNAR
from tools.recordings import photo_poses, photo_times
from tools.tilt_record import SEEDS, STEP
from tools.tilt_score import CAMERA, ROW, pnp
from tools.window_score import LEAST, WINDOW, measure
from visual_slam.patch_align import align, prepare
from visual_slam.stereo_motion import _project, refine, triangulate
from visual_slam.window import join_tracks, link_information, solve_window

RESULTS = Path('/mnt/e/LuSNAR_results')
FIVE = dict(Moon_1=RESULTS/'leftover_tilt_v1/precise5_Moon_1', Moon_2=RESULTS/'leftover_tilt_v1/precise5_Moon_2',
            Moon_3=RESULTS/'leftover_tilt_v1/moon3_precise', Moon_4=RESULTS/'local_map_v1_moon4/five')
MORE = {k: RESULTS/'local_map_v1'/k for k in ('Moon_1', 'Moon_2', 'Moon_3')} | dict(Moon_4=RESULTS/'local_map_v1_moon4/more')
ARMS = 'now', 'C', 'S', 'R', 'P', 'K', 'SP', 'SK', 'PK', 'SPK'
CENTRE, SIZE, ENOUGH, HALF = .5, .1, 60, 7


def count(name):
    return (len(photo_times(name))-1)//STEP+1


def match_file(name, a, b):
    return (FIVE if b-a == 1 else MORE)[name]/f'step{STEP*(b-a)}'/f'{STEP*b:04}.npz'


def features(out, name, k):
    old = RESULTS/'loop_closure_v1'
    for f in ([old/'stage0/features'/f'{STEP*k:04}.npz'] if name == 'Moon_2' else [])+[
            old/'stage1/features'/name/f'{STEP*k:04}.npz', Path(out)/'features'/name/f'{STEP*k:04}.npz']:
        if f.exists():
            return f
    raise FileNotFoundError(f'No features of {name} keyframe {k}')


def sizes(file, uv):
    """Feature size at left pixels uv, as stored."""
    with np.load(file) as z:
        keys = z['lk']
    at = {(a, b): s for a, b, s in keys[:, :3].tolist()}
    return np.array([at[a, b] for a, b in uv.astype(np.float32).tolist()])


def remeasured(job):
    """Right pixels of every match of keyframe k, found again by comparing patches. Rows: old left, old right, new right."""
    out, name, k = job
    cv.setNumThreads(1)
    n, rows = count(name), []
    for a, b in [(k-g, k) for g in (1, 2, 3) if k >= g]+[(k, k+g) for g in (1, 2, 3) if k+g < n]:
        with np.load(match_file(name, a, b)) as z:
            rows += [z[f'obs{s}'][:, 4:] if b == k else z[f'obs{s}'][:, :4] for s in SEEDS]
    o = np.unique(np.concatenate(rows), axis=0).astype(float)
    o = o[np.abs(o[:, 1]-o[:, 3]) <= ROW]
    photo = sorted((LUSNAR/name/'image0/color').glob('*.png'))[STEP*k].name
    left, right = (prepare(cv.imread(str(LUSNAR/name/c/'color'/photo), cv.IMREAD_GRAYSCALE), .7) for c in ('image0', 'image1'))
    p, ok = align(left, right, o[:, :2], o[:, 2:], half=HALF)
    file = Path(out)/'patches'/name/f'{k:04}.npy'
    np.save(file, np.c_[o, p][ok])
    return ok.mean()


def with_patches(o, table):
    at = {tuple(r[:4]): r[4:] for r in table.tolist()}
    return np.array([at.get(tuple(r), r[2:]) for r in o.tolist()]).reshape(-1, 2)


def describe(o, T, ratio):
    """ln size, ln zoom and ln distance of matches o under motion T, and how far the size is from following the zoom."""
    W, X = np.linalg.inv(T), triangulate(o[:, :4], *CAMERA)
    with np.errstate(all='ignore'):
        zoom = np.log(X[:, 2]/(X @ W[:3, :3].T+W[:3, 3])[:, 2])
        return zoom, np.log(np.clip(X[:, 2], .3, 500)), np.abs(ratio-zoom)


def expected(model, size, zoom, far):
    zoom = np.nan_to_num(np.abs(zoom), nan=1., posinf=1.)
    return np.exp(np.c_[np.ones(len(size)), size, np.clip(zoom, 0, 1), far] @ model/2)


def fit_motion(o, size, ratio, arm, model, rng):
    """Motion, information, used pixels and expected errors of one match between keyframes."""
    keep = (np.abs(o[:, 1]-o[:, 3]) <= ROW) & (np.abs(o[:, 5]-o[:, 7]) <= ROW)
    o, size, ratio = o[keep], size[keep], ratio[keep]
    T, ids = pnp(o)
    if T is None:
        return None
    o, size, ratio = o[ids], size[ids], ratio[ids]
    error = None
    if 'K' in arm:
        zoom, far, _ = describe(o, T, ratio)
        error = expected(model, size, zoom, far)
    T, ok = refine(o[:, :4], o[:, 4:], T, *CAMERA, sigma=error)
    if ok and ('S' in arm or 'R' in arm):
        use = np.nan_to_num(describe(o, T, ratio)[2], nan=9.) < SIZE
        if 'R' in arm:
            use = np.isin(np.arange(len(o)), rng.choice(len(o), use.sum(), replace=False))
        if use.sum() >= ENOUGH:
            M, good = refine(o[use, :4], o[use, 4:], T, *CAMERA, sigma=None if error is None else error[use])
            if good:
                T, o, error = M, o[use], None if error is None else error[use]
    A = link_information(o, T, *CAMERA) if ok else None
    return T, A, o, np.ones(len(o)) if error is None else error


def motions(job):
    out, name, a, b, arms, models = job
    cv.setNumThreads(1)
    result, files = {}, [features(out, name, k) for k in (a, b)]
    tables = [np.load(Path(out)/'patches'/name/f'{k:04}.npy') for k in (a, b)] if any('P' in x for x in arms) else None
    with np.load(match_file(name, a, b)) as z:
        for seed in SEEDS:
            raw = z[f'obs{seed}']
            old, new = (np.log(sizes(f, raw[:, c:c+2])) for f, c in zip(files, (0, 4)))
            for arm in arms:
                o = raw.astype(float)
                if 'P' in arm:
                    o[:, 2:4], o[:, 6:8] = with_patches(o[:, :4], tables[0]), with_patches(o[:, 4:], tables[1])
                o += CENTRE*(arm != 'now')
                e = fit_motion(o, (old+new)/2, new-old, '' if arm in ('now', 'C') else arm, models['P' if 'P' in arm else ''] if 'K' in arm else None,
                               np.random.default_rng([seed, a, b]))
                if e is not None and b-a > 1 and (e[1] is None or len(e[2]) < LEAST):
                    e = None
                result[arm, seed] = e
    return result


def drive(edges, n):
    """Method W of tools.window_score with an expected error per match. A point's error is the geometric mean over its matches."""
    poses, final, kept = [np.eye(4)], [np.eye(4)], 0
    for j in range(1, n):
        if edges.get((j-1, j)) is None:
            return None, j
        poses.append(poses[-1] @ edges[j-1, j][0])
        low = max(0, j-WINDOW+1)
        inside = [(a-low, b-low, edges[a, b]) for b in range(low+1, j+1) for a in range(low, b) if edges.get((a, b))]
        point, frame, pixels = join_tracks([(a, b, e[2]) for a, b, e in inside])
        sigma = None
        if any((e[3] != 1).any() for *_, e in inside):
            total = {}
            for a, b, e in inside:
                for k, c in ((a, 0), (b, 4)):
                    for u, v, s in np.c_[e[2][:, c:c+2], np.log(e[3])].tolist():
                        x = total.setdefault((k, u, v), [0., 0])
                        x[0], x[1] = x[0]+s, x[1]+1
            sigma = np.exp([np.divide(*total[k, u, v]) for k, (u, v) in zip(frame.tolist(), pixels[:, :2].tolist())])
        new, _, ok = solve_window(poses[low:], point, frame, pixels, *CAMERA, sigma=sigma)
        if ok:
            poses[low:] = list(new)
        kept += not ok
        final.append(poses[j].copy())
    return np.array(final), kept


def pitch(P, truth):
    """Pitch error per step in degrees, 5% trimmed at both ends."""
    from scipy.spatial.transform import Rotation
    A, B = (np.linalg.inv(Q[:-1]) @ Q[1:] for Q in (P, truth))
    e = np.degrees(Rotation.from_matrix(np.einsum('nij,nkj->nik', A[:, :3, :3], B[:, :3, :3])).as_rotvec()[:, 0])
    lo, hi = np.percentile(e, [5, 95])
    return float(e[(e >= lo) & (e <= hi)].mean())


def residuals(job):
    out, name, b, patches = job
    cv.setNumThreads(1)
    with np.load(match_file(name, b-1, b)) as z:
        raw = z['obs42']
    old, new = (np.log(sizes(features(out, name, k), raw[:, c:c+2])) for k, c in ((b-1, 0), (b, 4)))
    o = raw.astype(float)
    if patches:
        for k, c in ((b-1, 0), (b, 4)):
            o[:, c+2:c+4] = with_patches(o[:, c:c+4], np.load(Path(out)/'patches'/name/f'{k:04}.npy'))
    keep = (np.abs(o[:, 1]-o[:, 3]) <= ROW) & (np.abs(o[:, 5]-o[:, 7]) <= ROW)
    o, old, new = o[keep]+CENTRE, old[keep], new[keep]
    T, ids = pnp(o)
    if T is None:
        return np.zeros((0, 4))
    o, old, new = o[ids], old[ids], new[ids]
    T, ok = refine(o[:, :4], o[:, 4:], T, *CAMERA)
    if not ok:
        return np.zeros((0, 4))
    W, X = np.linalg.inv(T), triangulate(o[:, :4], *CAMERA)
    for _ in range(8):  # each point at its best place under this motion
        a, Ja = _project(X, *CAMERA)
        d, Jd = _project(X @ W[:3, :3].T+W[:3, 3], *CAMERA)
        J, r = np.concatenate([Ja, Jd @ W[:3, :3]], 1), np.concatenate([o[:, :4]-a, o[:, 4:]-d], 1)
        X = X+np.linalg.solve(np.einsum('nki,nkj->nij', J, J)+1e-9*np.eye(3), np.einsum('nki,nk->ni', J, r)[..., None])[..., 0]
        X[:, 2] = np.clip(X[:, 2], .3, 500)
    zoom, far, _ = describe(o, T, new-old)
    row = np.c_[(old+new)/2, np.clip(np.abs(zoom), 0, 1), far, np.log((r**2).mean(1)+1e-6)]
    return row[np.isfinite(row).all(1)]


def main(task, out, name=None, workers=24):
    out, workers = Path(out), int(workers)
    if task == 'patches':
        (out/'patches'/name).mkdir(parents=True, exist_ok=True)
        todo = [(out, name, k) for k in range(count(name)) if not (out/'patches'/name/f'{k:04}.npy').exists()]
        with ProcessPoolExecutor(workers) as pool:
            print(name, 'usable', np.mean(list(pool.map(remeasured, todo, chunksize=2)) or [np.nan]).round(3))
    elif task == 'errors':
        found = {}
        with ProcessPoolExecutor(workers) as pool:
            for key in ('', 'P'):
                d = np.concatenate(list(pool.map(residuals, [(out, m, b, bool(key)) for m in FIVE for b in range(1, count(m))], chunksize=8)))
                A = np.c_[np.ones(len(d)), d[:, :3]]
                x = np.linalg.lstsq(A, d[:, 3], rcond=None)[0]
                x[0] = -(A[:, 1:] @ x[1:]).mean()  # geometric mean 1
                found[key] = x.tolist()
        (out/'errors.json').write_text(json.dumps(found, indent=1))
        print(found)
    else:
        n, models = count(name), json.loads((out/'errors.json').read_text())
        keys = [(j-g, j) for g in (1, 2, 3) for j in range(g, n)]
        with ProcessPoolExecutor(workers) as pool:
            M = list(pool.map(motions, [(out, name, a, b, ARMS, models) for a, b in keys], chunksize=2))
            jobs = {(arm, s): pool.submit(drive, {k: m[arm, s] for k, m in zip(keys, M)}, n) for arm in ARMS for s in SEEDS}
            paths = {k: j.result() for k, j in jobs.items()}
        np.savez(out/f'paths_{name}.npz', **{f'{a}_{s}': p for (a, s), (p, _) in paths.items() if p is not None})
        P, result = photo_poses(name)[::STEP], {}
        for arm in ARMS:
            lost = [paths[arm, s][1] for s in SEEDS if paths[arm, s][0] is None]
            S = [dict(measure(paths[arm, s][0], P), tilt=pitch(paths[arm, s][0], P)) for s in SEEDS if paths[arm, s][0] is not None]
            points = np.median([len(m[arm, 42][2]) for (a, b), m in zip(keys, M) if b-a == 1 and m[arm, 42]])
            result[arm] = dict(lost=lost, points=float(points), kept=[paths[arm, s][1] for s in SEEDS], seeds=S)
            print(f'{name} {arm:4}', 'LOST' if lost else '  '.join(f'{k} {np.mean([x[k] for x in S]):.4f} ± {np.std([x[k] for x in S], ddof=1):.4f}' for k in S[0]), f'points {points:.0f}')
        (out/f'score_{name}.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
