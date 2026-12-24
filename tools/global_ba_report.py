"""Judges the stages of GLOBAL_BA_PLAN.md. Opens the true paths, and only after the drives are finished.

  python -m tools.global_ba_report steps OUT      stage 1: false steps, before and after mending
"""
import json
import sys
from pathlib import Path

import numpy as np

from tools.record_drives import RESULTS, USED, Route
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


if __name__ == '__main__':
    dict(steps=report_steps)[sys.argv[1]](*sys.argv[2:])
