"""Score the arms of LOCAL_MAP_PLAN.md: A last keyframe, L linked motions, W refined window. Five seeds.
LC and WC drop long matches that disagree with the 5-frame motions.

  python -m tools.window_score Moon_1 FIVE_FRAME_RECORDING WINDOW_RECORDING OUT.json [A,L,W]

Every path is finished before the true path is opened.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.lunar_score import angle, rms
from tools.recordings import photo_poses, photo_times, require
from tools.rotation_sources import chain
from tools.tilt_score import CAMERA, ROW, pnp
from tools.tilt_record import SEEDS, STEP
from visual_slam.stereo_motion import refine
from visual_slam.window import join_tracks, link_information, solve_links, solve_window

WINDOW, LEAST = 5, 30
FAR, TURN = 1., 5.  # m, degrees


def match(job, seeds=SEEDS):
    """One recorded match: motion, information and used pixels per seed. A longer match that fails the plan's rule is None."""
    file, gap = job
    cv.setNumThreads(1)
    out = {}
    with np.load(file) as z:
        for seed in seeds:
            obs = z[f'obs{seed}'].astype(float)
            obs = obs[(np.abs(obs[:, 1]-obs[:, 3]) <= ROW) & (np.abs(obs[:, 5]-obs[:, 7]) <= ROW)]
            T, ids = pnp(obs)
            A, ok, obs = None, False, obs[ids]
            if T is not None:
                T, ok = refine(obs[:, :4], obs[:, 4:], T, *CAMERA)
                A = link_information(obs, T, *CAMERA) if ok else None
            if gap > STEP and (not ok or A is None or len(obs) < LEAST):
                out[seed] = None
            else:
                out[seed] = None if T is None else (T, A, obs)
    return out


def agreeing(edges):
    """Drop long matches that contradict the chained 5-frame motions. Repeating ground gives matches one tile away."""
    out = dict(edges)
    for (i, j), e in edges.items():
        if j-i == 1 or e is None:
            continue
        steps = [edges.get((k, k+1)) for k in range(i, j)]
        if any(s is None for s in steps):
            continue
        D = np.linalg.inv(np.linalg.multi_dot([s[0] for s in steps])) @ e[0]
        if np.linalg.norm(D[:3, 3]) > FAR or angle(D[:3, :3]) > TURN:
            out[i, j] = None
    return out


def drive(edges, count, arm, seen=None):
    """edges[(i, j)] = (T, information, obs) between keyframe numbers. Returns immediate poses, final poses, notes.

    seen: called with the poses of the window after each keyframe.
    """
    poses, final, kept, spent = [np.eye(4)], [], 0, []
    if arm.endswith('C'):
        edges, arm = agreeing(edges), arm[0]
    for j in range(1, count):
        if edges.get((j-1, j)) is None:
            return None, None, dict(lost=j)
        poses.append(poses[-1] @ edges[j-1, j][0])
        if arm != 'A':
            start, low = time.perf_counter(), max(0, j-WINDOW+1)
            inside = [(a-low, b-low, edges[a, b]) for b in range(low+1, j+1) for a in range(low, b) if edges.get((a, b))]
            if arm == 'L':
                links = [(a, b, e[0], e[1]) for a, b, e in inside if e[1] is not None]
                near = {b for a, b, *_ in links}
                new, ok = solve_links(poses[low:], links) if len(near) == j-low else (None, False)
            else:
                new, _, ok = solve_window(poses[low:], *join_tracks([(a, b, e[2]) for a, b, e in inside]), *CAMERA)
            if ok:
                poses[low:] = list(new)
            kept += not ok
            spent.append(time.perf_counter()-start)
            if seen:
                seen(np.array(poses[low:]))
        final.append(poses[j].copy())
    return np.array([np.eye(4)]+final), np.array(poses), dict(lost=0, kept=kept, ms=float(np.median(spent)*1000) if spent else 0.)


def _drive(job):
    cv.setNumThreads(1)
    return drive(*job)


def measure(P, truth):
    C = chain(np.linalg.inv(P[:-1]) @ P[1:])
    ref = np.linalg.inv(truth[0]) @ truth
    e = np.linalg.norm(C[:, :3, 3]-ref[:, :3, 3], axis=1)
    return dict(ate=rms(e), end=float(e[-1]), end_deg=float(angle(C[-1][:3, :3].T @ ref[-1][:3, :3])),
                height=-float(truth[0][2, :3] @ (C[-1]-ref[-1])[:3, 3]))


def require_more(more, name):
    """Settings of a window recording, after checking that it is the right one."""
    found = json.loads((Path(more)/'settings.json').read_text())
    if (found['name'], found['detector'], found['seeds']) != (name, 'precise', list(SEEDS)):
        raise SystemExit(f'{more} is another recording')
    return found


def main(name, five, more, out, arms='A,L,W'):
    require(five, name, 'precise')
    found = require_more(more, name)
    count = (len(photo_times(name))-1)//STEP+1
    keys, jobs = [], []
    for gap in (STEP, *found['gaps']):
        for j in range(gap//STEP, count):
            keys.append((j-gap//STEP, j))
            jobs.append((Path(five if gap == STEP else more)/f'step{gap}'/f'{STEP*j:04}.npz', gap))
    missing = [str(f) for f, _ in jobs if not f.exists()]
    if missing:
        raise SystemExit(f'{len(missing)} matches are missing, first {missing[0]}')
    arms, result = arms.split(','), {}
    with ProcessPoolExecutor(14) as pool:
        matches = list(pool.map(match, jobs, chunksize=4))
        paths = {(a, s): pool.submit(_drive, ({k: m[s] for k, m in zip(keys, matches)}, count, a)) for a in arms for s in SEEDS}
        paths = {k: p.result() for k, p in paths.items()}
    for g in found['gaps']:
        have = [m[s] is not None for (i, j), m in zip(keys, matches) if (j-i)*STEP == g for s in SEEDS]
        result[f'used_{g}'] = float(np.mean(have))
        print(f'{name}: {100*np.mean(have):.1f}% of {g}-frame matches used')
    truth = photo_poses(name)[::STEP]
    for a in arms:
        notes = [paths[a, s][2] for s in SEEDS]
        entry = result[a] = dict(notes=notes)
        if any(n['lost'] for n in notes):
            print(name, a, 'lost', [n['lost'] for n in notes])
            continue
        for kind, at in (('immediate', 0), ('final', 1)):
            rows = [measure(paths[a, s][at], truth) for s in SEEDS]
            entry[kind] = dict(seeds=rows, mean={k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
                               sd={k: float(np.std([r[k] for r in rows], ddof=1)) for k in rows[0]})
            print(name, a, f'{kind:9}', ' '.join(f"{k} {v:.4f}±{entry[kind]['sd'][k]:.4f}" for k, v in entry[kind]['mean'].items()),
                  'not converged', sum(n['kept'] for n in notes), f"{np.median([n['ms'] for n in notes]):.0f} ms")
    Path(out).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
