"""Guided matching (version G, LOOP_CLOSURE_PLAN.md amendment 1) on the pairs of stage 0, next to the saved results of version S.

  python -m tools.loop_guided run STAGE0 OUT PART PARTS      the same command resumes
  python -m tools.loop_guided report STAGE0 OUT
"""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.loop_opposite import LEAST, attempt, correct
from tools.tilt_record import SEEDS
from visual_slam.keyframe_vo import LIMIT
from visual_slam.loop_match import guided_matches

RANDOM, TILE = (0., .5, 1., 1.4), (3., 4.12)
RADIUS, FAR = 1.8, 1.5


def predictions(count):
    """Shift of the predicted position per pair and level, fixed before the run: random directions, then along a tile axis."""
    rng = np.random.default_rng(1)
    turn, axis = rng.uniform(0, 2*np.pi, count), rng.integers(0, 4, count)*np.pi/2
    return {level: level*np.c_[np.cos(t), np.sin(t)] for t, levels in ((turn, RANDOM), (axis, TILE)) for level in levels}


def accepted(r, shift):
    """Would the plan's rule trust this match? The third condition, three agreeing keyframes, needs a drive."""
    if not r['refined'] or r['points'] < LEAST:
        return False
    return bool(np.hypot(*(np.array(r['off'])-shift)) <= FAR)


def offset(r, b, a):
    """Horizontal offset of the measured position from the true one."""
    return ((np.array(a) @ np.array(r['T']))[:2, 3]-np.array(b)[:2, 3]).tolist() if r.get('T') else None


def run(stage0, out, part, parts):
    from tools.loop_features import estimator, load
    from tools.stream_replay import quiet
    stage0, out, part, parts = Path(stage0), Path(out), int(part), int(parts)
    out.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(1)
    pairs = json.loads((stage0/'pairs.json').read_text())['pairs']
    shifts = predictions(len(pairs))
    file = out/f'guided_{part}of{parts}.jsonl'
    rows = file.read_bytes().split(b'\n')[:-1] if file.exists() else []
    file.write_bytes(b''.join(r+b'\n' for r in rows))
    done = {json.loads(r)['pair'] for r in rows}
    vo = estimator(2)
    vo.core.adaptive_params.params[LIMIT] = 30000.
    with file.open('a') as log:
        for k in range(part, len(pairs), parts):
            if k in done:
                continue
            q = pairs[k]
            a, b = np.array(q['pose_a']), np.array(q['pose_b'])
            A, B = (load(stage0/'features'/f'{5*q[s]:04}.npz') for s in 'ab')
            results = {}
            for level, shift in shifts.items():
                guess = b.copy()
                guess[:2, 3] += shift[k]
                find = lambda source, target: guided_matches(source, target, a, guess, RADIUS)
                results[level] = [quiet(attempt, vo, A, B, a, b, s, find) for s in SEEDS]
            log.write(json.dumps(dict(pair=k, results=results))+'\n')
            log.flush()
    vo.close()
    print('done', part, parts)


def report(stage0, out):
    pairs = json.loads((Path(stage0)/'pairs.json').read_text())['pairs']
    shifts = predictions(len(pairs))
    read = lambda folder, name: {r['pair']: r['results'] for f in sorted(Path(folder).glob(name)) for r in map(json.loads, f.read_text().splitlines())}
    plain, guided = read(stage0, 'result_*.jsonl'), read(out, 'guided_*.jsonl')
    if set(plain) != set(range(len(pairs))) or set(guided) != set(plain):
        raise SystemExit('Results are missing')
    opposite = lambda q: q['cell'][2] >= 150
    groups = {'main band': lambda q: opposite(q) and 4 <= q['cell'][0] <= 12 and q['cell'][1] <= 2,
              'all opposite': opposite, 'control': lambda q: not opposite(q)}
    result = {}
    for level in shifts:
        table = {}
        for arm in 'SG':
            table[arm] = []
            for k, q in enumerate(pairs):
                rows = plain[k] if arm == 'S' else guided[k][str(level)]
                table[arm].append([(accepted(dict(r, off=offset(r, q['pose_b'], q['pose_a'])), shifts[level][k]), correct(r)) if r.get('T') else (False, False)
                                   for r in rows])
            table[arm] = np.array(table[arm], bool)
        for name, some in groups.items():
            at = np.array([some(q) for q in pairs])
            for arm, t in table.items():
                yes, right = t[at, :, 0], t[at, :, 1]
                result[f'{name} | off {level} m | {arm}'] = dict(
                    true=float((yes & right).mean()), false=int((yes & ~right).sum()), attempts=int(yes.size), by_seed=(yes & right).mean(0).round(4).tolist())
        if level <= 1.4:
            line = []
            for low in range(1, 13):
                at = np.array([opposite(q) and abs(q['side']) <= 2 and low <= q['ahead'] < low+1 for q in pairs])
                line.append('/'.join(f'{(t[at, :, 0] & t[at, :, 1]).mean():.0%}' for t in table.values()))
            result[f'by distance, off {level} m'] = line
            print(f'off {level} m, true loops accepted S/G from 1-2 m to 12-13 m:', ' '.join(line))
    for name, r in result.items():
        if isinstance(r, dict):
            print(f"{name}: true {r['true']:.1%}, false {r['false']} of {r['attempts']}")
    (Path(out)/'summary.json').write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    dict(run=run, report=report)[sys.argv[1]](*sys.argv[2:])
