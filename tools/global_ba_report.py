"""Judges the stages of GLOBAL_BA_PLAN.md. Opens the true paths, and only after the drives are finished.

  python -m tools.global_ba_report steps OUT      stage 1: false steps, before and after mending
  python -m tools.global_ba_report returns OUT    stage 2: loops with the one rule and with today's rules
"""
import json
import sys
from pathlib import Path

import numpy as np

from tools.record_drives import BACK, RESULTS, USED, Route
from tools.relief_run import SEEDS
from visual_slam.drive_record import apart

FALSE = .15  # m between a step and the true one
BUS = 2600, 2660, .5  # KITTI 05: an oncoming bus turned the path between these photos, and the degrees that count
EARLIER = RESULTS/'less_drift_v1/working/out/new'  # the same drives in the study of less drift


def steps(P):
    return np.linalg.inv(P[:-1]) @ P[1:]


def filled(T):
    """Steps in gaps of the reference that were filled with a straight line: exactly equal to the one before or after."""
    t = steps(T)[:, :3, 3]
    same = np.r_[False, np.linalg.norm(np.diff(t, axis=0), axis=1) < 1e-4]
    return same | np.r_[same[1:], False]


def false_steps(P, T):
    off = np.linalg.norm(steps(P)[:, :3, 3]-steps(T)[:, :3, 3], axis=1)
    return {int(a): round(float(off[a]), 3) for a in np.flatnonzero((off > FALSE) & ~filled(T))}


def turned(P, T, a, b):
    """Degrees between the path's motion from photo a to b and the true one."""
    return float(apart(np.linalg.inv(T[a]) @ T[b], np.linalg.inv(P[a]) @ P[b])[1])


def judge_steps(name, before, after, bus):
    """Marks of stage 1 for one drive. before, after: false steps. bus: degrees before and after, on KITTI 05."""
    marks = {'no new false step': set(after) <= set(before)}
    if name == 'KITTI_05':
        marks['no false step left'] = not after
        marks['turn at the bus halved'] = bus[0] <= BUS[2] or bus[1] <= bus[0]/2
    if name == 'KITTI_06':
        marks['fewer false steps'] = not before or len(after) < len(before)
    return marks


def report_steps(out, names=USED, seeds=SEEDS):
    out, rows, missing = Path(out), [], []
    for name in names:
        truth = None
        for seed in seeds:
            file = out/'drives'/f'{name}_{seed}.npz'
            if not file.exists():
                missing.append(file.stem)
                continue
            with np.load(file) as z:
                final, path, mended, alarms, lost, made, given = (z[n] for n in ('final', 'path', 'mended', 'alarms', 'lost', 'code', 'given'))
                seconds = z['seconds'].mean(0)
            truth = Route(name).truth() if truth is None else truth
            before, after = false_steps(final, truth), false_steps(path, truth)
            bus = [turned(P, truth, *BUS[:2]) for P in (final, path)] if name == 'KITTI_05' else None
            marks = {'not lost': int(lost) == 0, **judge_steps(name, before, after, bus)}
            if name.startswith('Moon'):
                marks['exactly as before'] = not len(mended) and bool(np.abs(path-final).max() < 1e-9)
            row = dict(drive=file.stem, before=before, after=after, mended=mended.tolist(), alarms=len(alarms), steps=len(path)-1, bus=bus,
                       seconds=seconds.round(3).tolist(), code=str(made), marks=marks)
            if (EARLIER/f'{file.stem}.npz').exists() and name != 'KITTI_00':  # that one was driven in pieces
                with np.load(EARLIER/f'{file.stem}.npz') as z:
                    row['path against the earlier study'] = float(max(np.abs(given-z['given']).max(), np.abs(final-z['final']).max()))
            rows.append(row)
            print(f"{'ok  ' if all(marks.values()) else 'FAIL'} {file.stem:15} false steps {before} -> {after} | mended {len(mended)}, alarms {len(alarms)} of {len(path)-1}"
                  + (f' | bus {bus[0]:.2f} -> {bus[1]:.2f} deg' if bus else '') + f" | {seconds[0]:.2f}+{seconds[1]:.2f} s | against the earlier path {row.get('path against the earlier study', float('nan')):.1e}"
                  + ''.join(f' | NOT: {m}' for m, good in marks.items() if not good), flush=True)
    passed = not missing and all(all(r['marks'].values()) for r in rows) and len({r['code'] for r in rows}) == 1
    (out/'report_steps.json').write_text(json.dumps(dict(passed=passed, missing=missing, drives=rows), indent=1))
    print(f"Stage 1 {'PASSED' if passed else 'not complete' if missing else 'FAILED'}. Drives: {len(rows)}, missing: {', '.join(missing) or 'none'}")
    return passed


# ---------- Stage 2 ----------

ROADS, LATE = ('KITTI_00', 'KITTI_05', 'KITTI_06'), 4400  # the return at the end of KITTI 00 lies after this photo
SHORT = 30  # key photos


def errors(P, T, at):
    """Metres between a path and the true one: after the best fit, and laid on each other at photo `at`. short: over 30 key photos."""
    P, T = (np.linalg.inv(X[at]) @ X for X in (np.asarray(P), np.asarray(T)[:len(P)]))
    rms = lambda e: float(np.sqrt((e**2).sum(1).mean()))
    a, b = P[:, :3, 3], T[:, :3, 3]
    p, t = a-a.mean(0), b-b.mean(0)
    U, _, V = np.linalg.svd(p.T @ t)
    turn = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V
    far = [(np.linalg.inv(X[:-SHORT]) @ X[SHORT:])[:, :3, 3] for X in (P, T)]
    return dict(fit=rms(p @ turn-t), laid=rms(a-b), end=float(np.linalg.norm(a[-1]-b[-1])), short=rms(far[0]-far[1]))


def start(name):
    """Photo at which paths are laid on each other. The reference of KITTI 00 begins with a filled gap of 13 photos."""
    return 20 if name.startswith('KITTI') else 0


def loop_errors(pairs, motions, T):
    """Metres and degrees between each loop and the truth. pairs: (new, old)."""
    return np.array([apart(np.linalg.inv(T[old]) @ T[new], M) for (new, old), M in zip(pairs, motions)]).reshape(-1, 2)


def false_loops(off, name):
    return (off[:, 0] > (2. if name.startswith('KITTI') else .5)) | (off[:, 1] > 5)


def places(pairs, gap=20):
    """Loops (new, old) of one return after the other: new photos at most `gap` apart."""
    out = []
    for new, old in sorted((int(n), int(o)) for n, o in pairs):
        if out and new-out[-1][-1][0] <= gap:
            out[-1].append((new, old))
        else:
            out.append([(new, old)])
    return out


def found_again(place, pairs, way, near=10, metres=10.):
    """Whether one of these loops lies at a photo of the place, or a few before or after, to an old photo close to the place's own."""
    low, high, olds = place[0][0]-near, place[-1][0]+near, way[[old for _, old in place]]
    return any(low <= new <= high and np.abs(olds-way[old]).min() <= metres for new, old in pairs)


def worse(today, new):
    """By more than twice the seed deviation."""
    return bool(np.mean(new) > np.mean(today)+2*max(np.std(today, ddof=1), np.std(new, ddof=1)))


def judge_returns(rows):
    """rows: {route: [per seed: {rule: errors, loops, false, late}, missed places]}."""
    pick = lambda name, rule, key: [r[rule][key] for r in rows[name]]
    marks = {'no false loop': not any(r['one']['false'] for v in rows.values() for r in v),
             'every place found today is found': not any(r['missed'] for v in rows.values() for r in v)}
    for name in rows:
        marks[f'{name} not worse'] = not any(worse(pick(name, 'today', k), pick(name, 'one', k)) for k in ('fit', 'laid'))
    if 'KITTI_00' in rows:
        marks['KITTI 00: last return found in every seed'] = all(r['one']['late'] for r in rows['KITTI_00'])
        marks['KITTI 00: end error at least halved'] = np.mean(pick('KITTI_00', 'one', 'end')) <= .5*np.mean(pick('KITTI_00', 'today', 'end'))
    if 'Moon_5' in rows:
        marks['Moon_5 closed in at least four seeds'] = sum(r['one']['loops'] > 0 for r in rows['Moon_5']) >= 4
    return {k: bool(v) for k, v in marks.items()}


def report_returns(out, names=ROADS+('Moon_5',)+BACK, seeds=SEEDS):
    out, rows = Path(out), {}
    files = {(rule, name, seed): out/'loops'/f'{rule}_{name}_{seed}.npz' for name in names for seed in seeds for rule in ('one', 'today')}
    missing = [f.stem for f in files.values() if not f.exists()]
    if missing:
        raise SystemExit(f'{len(missing)} results are missing: {", ".join(missing[:9])}')
    for name in names:
        T, rows[name] = Route(name).truth(), []
        for seed in seeds:
            row, kept = dict(seed=seed), {}
            for rule in ('one', 'today'):
                with np.load(files[rule, name, seed]) as z:
                    pairs, off, tries = z['pairs'], loop_errors(z['pairs'], z['motions'], T), json.loads(str(z['log']))
                    bad, kept[rule] = false_loops(off, name), pairs
                    row[rule] = dict(errors(z['after'], T, start(name)), loops=len(pairs), false=int(bad.sum()), tries=len(tries), repeat=float(z['repeat']),
                                     late=bool((pairs[:, 0] > LATE).any()), worst_m=float(off[:, 0].max(initial=0)), worst_deg=float(off[:, 1].max(initial=0)),
                                     middle_m=float(np.median(off[:, 0])) if len(off) else None, false_pairs=pairs[bad].tolist())
                    if rule == 'today':
                        way, right = np.r_[0, np.cumsum(np.linalg.norm(np.diff(z['before'][:, :3, 3], axis=0), axis=1))], pairs[~bad]
            row['places'] = [(p[0][0], p[-1][0]) for p in places(right)]
            row['missed'] = [(p[0][0], p[-1][0]) for p in places(right) if not found_again(p, kept['one'].tolist(), way)]
            rows[name].append(row)
        text = lambda rule, k: f'{np.mean([r[rule][k] for r in rows[name]]):.3f}'
        print(f"{name:9} today -> one rule | after the fit {text('today', 'fit')} -> {text('one', 'fit')} | from photo {start(name)}: {text('today', 'laid')} -> {text('one', 'laid')}, end "
              f"{text('today', 'end')} -> {text('one', 'end')} m | loops {[r['today']['loops'] for r in rows[name]]} -> {[r['one']['loops'] for r in rows[name]]} | false "
              f"{[r['today']['false'] for r in rows[name]]} -> {[r['one']['false'] for r in rows[name]]} | places {[len(r['places']) for r in rows[name]]}, missed {[r['missed'] for r in rows[name] if r['missed']]}"
              f" | R {[round(r['one']['repeat'], 2) for r in rows[name]]} | worst loop {max(r['one']['worst_m'] for r in rows[name]):.2f} m", flush=True)
    marks = judge_returns(rows)
    (out/'report_returns.json').write_text(json.dumps(dict(passed=all(marks.values()), marks=marks, drives=rows), indent=1))
    for mark, good in marks.items():
        print('ok  ' if good else 'FAIL', mark)
    print(f"Stage 2 {'PASSED' if all(marks.values()) else 'FAILED'}")


if __name__ == '__main__':
    dict(steps=report_steps, returns=report_returns)[sys.argv[1]](*sys.argv[2:])
