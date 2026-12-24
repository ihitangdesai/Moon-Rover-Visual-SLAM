"""Judges the stages of GLOBAL_BA_PLAN.md. Opens the true paths, and only after the drives are finished.

  python -m tools.global_ba_report steps OUT      stage 1: false steps, before and after mending
  python -m tools.global_ba_report returns OUT    stage 2: loops with the one rule and with today's rules
  python -m tools.global_ba_report whole OUT LOOPS DRIVES    stage 3: the whole drive against the pose graph with the same loops
  python -m tools.global_ba_report camera OUT WHOLE [fresh]  stage 4: the camera check. WHOLE: OUT of stage 3. fresh: also bent Moon_3 and Moon_4
  python -m tools.global_ba_report keys OUT WHOLE [plain]    stage 5: key photos of the rule against today's. plain: without the camera check
  python -m tools.global_ba_report first OUT WHOLE SEED      stage 5 after its first seed: whether the others are worth driving
  python -m tools.global_ba_report loops OUT SEED ...        stage 5 before the solves: whether a loop is false
"""
import json
import sys
from pathlib import Path

import numpy as np

from tools.find_returns import level, make_layer
from tools.record_drives import BACK, PLANTED, RESULTS, RULE, USED, Route
from tools.relief_run import SEEDS, STEP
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
        marks['KITTI 00: end error not worse'] = not worse(pick('KITTI_00', 'today', 'end'), pick('KITTI_00', 'one', 'end'))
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
                    bad, kept[rule] = false_loops(off, name), pairs[z['counts']] if 'counts' in z.files else pairs
                    row[rule] = dict(errors(z['after'], T, start(name)), loops=len(pairs), counted=len(kept[rule]), false=int(bad.sum()), tries=len(tries), repeat=float(z['repeat']),
                                     late=bool((kept[rule][:, 0] > LATE).any()), worst_m=float(off[:, 0].max(initial=0)), worst_deg=float(off[:, 1].max(initial=0)),
                                     middle_m=float(np.median(off[:, 0])) if len(off) else None, false_pairs=pairs[bad].tolist())
                    if rule == 'today':
                        way, right = np.r_[0, np.cumsum(np.linalg.norm(np.diff(z['before'][:, :3, 3], axis=0), axis=1))], pairs[~bad]
            row['places'] = [(p[0][0], p[-1][0]) for p in places(right)]
            row['missed'] = [(p[0][0], p[-1][0]) for p in places(right) if not found_again(p, kept['one'].tolist(), way)]
            rows[name].append(row)
        text = lambda rule, k: f'{np.mean([r[rule][k] for r in rows[name]]):.3f}'
        print(f"{name:9} today -> one rule | after the fit {text('today', 'fit')} -> {text('one', 'fit')} | from photo {start(name)}: {text('today', 'laid')} -> {text('one', 'laid')}, end "
              f"{text('today', 'end')} -> {text('one', 'end')} m | loops {[r['today']['loops'] for r in rows[name]]} -> {[r['one']['loops'] for r in rows[name]]}, counted {[r['one']['counted'] for r in rows[name]]} | false "
              f"{[r['today']['false'] for r in rows[name]]} -> {[r['one']['false'] for r in rows[name]]} | places {[len(r['places']) for r in rows[name]]}, missed {[r['missed'] for r in rows[name] if r['missed']]}"
              f" | R {[round(r['one']['repeat'], 2) for r in rows[name]]} | worst loop {max(r['one']['worst_m'] for r in rows[name]):.2f} m", flush=True)
    marks = judge_returns(rows)
    (out/'report_returns.json').write_text(json.dumps(dict(passed=all(marks.values()), marks=marks, drives=rows), indent=1))
    for mark, good in marks.items():
        print('ok  ' if good else 'FAIL', mark)
    print(f"Stage 2 {'PASSED' if all(marks.values()) else 'FAILED'}")


# ---------- Stage 3 ----------

OPEN = 'Moon_2', 'Moon_3', 'Moon_4', 'Moon_5'  # judged without loops as well
TORN = .3, 3.  # m, degrees


def judge_whole(rows):
    """rows: {route, with _open for no loops: [per seed: dict(before, after, best: errors, change: (m, degrees))]}. before: the pose graph with the same loops,
    after: the whole drive, best: with the camera check, where it is used."""
    mean = lambda name, when, key: float(np.mean([r[when][key] for r in rows[name]]))
    ratio = lambda names, key, when='after': np.mean([mean(n, when, key) for n in names])/np.mean([mean(n, 'before', key) for n in names])
    marks = {f'{n} not worse': not any(worse([r['before'][k] for r in v], [r['after'][k] for r in v]) for k in ('fit', 'laid')) for n, v in rows.items()}
    marks.update({f'{n} over {SHORT} key photos at most 5% higher': mean(n, 'after', 'short') <= 1.05*mean(n, 'before', 'short') for n in rows})
    marks['no torn step'] = all(r['change'][0] <= TORN[0] and r['change'][1] <= TORN[1] for v in rows.values() for r in v)
    if all(n in rows for n in ROADS):
        marks['roads with the camera check at least 25% lower after the fit'] = ratio(ROADS, 'fit', 'best') <= .75
        marks['roads with the camera check at least 25% lower from photo 20'] = ratio(ROADS, 'laid', 'best') <= .75
    still = [f'{n}_open' for n in OPEN]
    if all(n in rows for n in still):
        marks['Moon without loops at least 5% lower after the fit'] = ratio(still, 'fit') <= .95
        marks['Moon without loops at least 5% lower from the first photo'] = ratio(still, 'laid') <= .95
    if 'Moon_5' in rows and 'Moon_5_open' in rows:
        marks['Moon_5 with loops not worse than without'] = not worse([r['after']['laid'] for r in rows['Moon_5_open']], [r['after']['laid'] for r in rows['Moon_5']])
    return {k: bool(v) for k, v in marks.items()}


def chained(name, path, file):
    """Today's pose graph on this path, with the loops of a result of tools.find_returns."""
    r = Route(name)
    layer = make_layer('one', r, None, None)
    layer.input = layer.path = list(level(r, path))
    with np.load(file) as z:
        layer.loops = [(int(new), int(old), M) for (new, old), M in zip(z['pairs'], z['motions'])]
    return layer._solve() if layer.loops else layer.path


def report_whole(out, loops, drives, seeds=SEEDS):
    out, rows = Path(out), {}
    names = [(n, '') for n in ROADS+('Moon_5',)+BACK]+[(n, '_open') for n in OPEN]
    missing = [f'{n}_{s}{tag}' for n, tag in names for s in seeds if not (out/'whole'/f'{n}_{s}{tag}.npz').exists()]
    if missing:
        raise SystemExit(f'{len(missing)} results are missing: {", ".join(missing[:9])}')
    for name, tag in names:
        T, v = Route(name).truth(), []
        for seed in seeds:
            with np.load(out/'whole'/f'{name}_{seed}{tag}.npz') as z, np.load(Path(drives)/f'{name}_{seed}.npz') as d:
                before = false = d['path']
                if not tag:
                    file = Path(loops)/f'one_{name}_{seed}.npz'
                    with np.load(file) as g:
                        before = false = g['after']
                    if len(d['mended']):  # today's program does not mend. Beside the marks only
                        false = chained(name, d['final'], file)
                after, bent = (errors(z[k], T, start(name)) for k in ('path', 'bent'))
                v.append(dict(seed=seed, driven=errors(d['final'], T, start(name)), before=errors(before, T, start(name)), after=after, best=bent if z['used'] else after,
                              unmended=errors(false, T, start(name)), mended=len(d['mended']),
                              bent=bent, fall=float(z['fall']), change=z['path_change'].tolist(), bent_change=z['bent_change'].tolist(),
                              loops=int(z['loops']), dropped=len(z['path_dropped']), seconds=float(z['seconds']), used=bool(z['used'])))
        rows[name+tag] = v
        text = lambda k: ' -> '.join(f"{np.mean([r[w][k] for r in v]):.4f}" for w in ('before', 'after', 'best'))
        print(f"{name+tag:12} pose graph -> whole drive -> with the camera check, used in {sum(r['used'] for r in v)} of {len(v)} | after the fit {text('fit')} | from photo {start(name)} {text('laid')} | end {text('end')} | over {SHORT} photos {text('short')}"
              f" | camera error falls {100*min(r['fall'] for r in v):.2f} to {100*max(r['fall'] for r in v):.2f}% | loops {[r['loops'] for r in v]}, dropped {[r['dropped'] for r in v]}"
              f" | largest step change {max(r['change'][0] for r in v):.3f} m {max(r['change'][1] for r in v):.2f} deg | {np.mean([r['seconds'] for r in v]):.0f} s"
              + (f" | pose graph with the false steps left in: {np.mean([r['unmended']['fit'] for r in v]):.4f}, {np.mean([r['unmended']['laid'] for r in v]):.4f}" if any(r['mended'] for r in v) else ''), flush=True)
    marks = judge_whole(rows)
    (out/'report_whole.json').write_text(json.dumps(dict(passed=all(marks.values()), marks=marks, drives=rows), indent=1))
    for mark, good in marks.items():
        print('ok  ' if good else 'FAIL', mark)
    print(f"Stage 3 {'PASSED' if all(marks.values()) else 'FAILED'}")


# ---------- Stage 4 ----------

BENT = {kind: tuple(f'{n}_{kind}_open' for n in ('Moon_2', 'Moon_5')) for kind in PLANTED}
FRESH = {kind: tuple(f'{n}_{kind}_open' for n in ('Moon_3', 'Moon_4')) for kind in PLANTED}  # of the second attempt, never used to repair the first


def judge_camera(rows):
    """rows: {route, with _open for no loops: [per seed: dict(after: errors without the check, best: with it, if it was used, used)]}."""
    mean = lambda names, when, key: float(np.mean([np.mean([r[when][key] for r in rows[n]]) for n in names]))
    marks = {'roads at least 15% lower after the fit': mean(ROADS, 'best', 'fit') <= .85*mean(ROADS, 'after', 'fit'),
             'KITTI_00 at most 15% higher after the fit': mean(['KITTI_00'], 'best', 'fit') <= 1.15*mean(['KITTI_00'], 'after', 'fit')}
    marks.update({f'{n} left alone': not any(r['used'] for r in v) for n, v in rows.items() if n not in ROADS and not any(n in names for names in (*BENT.values(), *FRESH.values()))})
    fresh = [(f'{kind}, fresh drives', kind, names) for kind, names in FRESH.items() if names[0] in rows]
    for label, kind, names in [(kind, kind, names) for kind, names in BENT.items()]+fresh:  # against the same drives with clean photos
        clean = [n.replace(f'_{kind}', '') for n in names]
        for key, words in (('fit', 'after the fit'), ('laid', 'from the first photo')):
            marks[f'{label}: at most 1.5 times the clean error {words}'] = mean(names, 'best', key) <= 1.5*mean(clean, 'after', key)
    return {k: bool(v) for k, v in marks.items()}


def report_camera(out, whole, fresh='', seeds=SEEDS):
    out, rows = Path(out), {}
    names = [(Path(whole), n) for n in ROADS+('Moon_5',)+BACK+tuple(f'{n}_open' for n in OPEN)]+[(out, n) for v in BENT.values() for n in v]
    if fresh:
        names += [(out, n) for v in FRESH.values() for n in v]
    file = lambda folder, name, seed: folder/'whole'/(f"{name.removesuffix('_open')}_{seed}"+('_open' if name.endswith('_open') else '')+'.npz')
    missing = [file(d, n, s).name for d, n in names for s in seeds if not file(d, n, s).exists()]
    if missing:
        raise SystemExit(f'{len(missing)} results are missing: {", ".join(missing[:9])}')
    for folder, name in names:
        route = name.removesuffix('_open')
        T, v = Route(route).truth(), []
        for seed in seeds:
            with np.load(file(folder, name, seed)) as z:
                after, more = (errors(z[k], T, start(route)) for k in ('path', 'bent'))
                v.append(dict(seed=seed, after=after, best=more if z['used'] else after, forced=more, used=bool(z['used']), fall=float(z['fall']),
                              numbers=z['numbers'].round(3).tolist(), leash=z['leash'].round(3).tolist()))
        rows[name] = v
        text = lambda k: ' -> '.join(f"{np.mean([r[w][k] for r in v]):.4f}" for w in ('after', 'best'))
        print(f"{name:18} used in {sum(r['used'] for r in v)} of {len(v)} | after the fit {text('fit')} | from photo {start(route)} {text('laid')} | end {text('end')} | over {SHORT} photos {text('short')}"
              f" | photo error falls {100*min(r['fall'] for r in v):.2f} to {100*max(r['fall'] for r in v):.2f}% | if always used {np.mean([r['forced']['fit'] for r in v]):.4f} after the fit", flush=True)
    marks = judge_camera(rows)
    (out/'report_camera.json').write_text(json.dumps(dict(passed=all(marks.values()), marks=marks, drives=rows), indent=1))
    for mark, good in marks.items():
        print('ok  ' if good else 'FAIL', mark)
    print(f"Stage 4 {'PASSED' if all(marks.values()) else 'FAILED'}")


# ---------- Stage 5 ----------

KEYS = ROADS+('Moon_5',)+tuple(f'Moon_{k}_open' for k in range(1, 6))
CLEAR = .2  # amendment 15: one seed alone ends the stage if a drive is so much worse than today's seeds on average


def at_photos(path, keys, motions, every):
    """Poses of every so many photos of a drive, from the poses of its key photos. motions: from each photo to the key photo before it."""
    before = np.searchsorted(keys, np.arange(len(motions)), 'right')-1
    return (path[before] @ motions)[::every]


def judge_keys(rows):
    """rows: {route, with _open for no loops: [per seed: dict(today, rule: errors, false: loops)]}."""
    marks = {f'{n} not worse': not any(worse([r['today'][k] for r in v], [r['rule'][k] for r in v]) for k in ('fit', 'laid')) for n, v in rows.items()}
    marks['no false loop'] = not any(r['false'] for v in rows.values() for r in v)
    return {k: bool(v) for k, v in marks.items()}


def clearly(today, new):
    """Whether one seed alone shows that a drive got worse: by more than CLEAR, and by more than twice the deviation of today's seeds."""
    return bool(new > max((1+CLEAR)*np.mean(today), np.mean(today)+2*np.std(today, ddof=1)))


def judge_first(rows):
    """Why stage 5 ends with its first seed. rows: {route, with _open for no loops: dict(today: errors of every seed, rule: errors, false: loops)}."""
    why = [f"{n}: {r['false']} false loops" for n, r in rows.items() if r['false']]
    for n, r in rows.items():
        for key, words in (('fit', 'after the fit'), ('laid', 'from the start')):
            today = [x[key] for x in r['today']]
            if clearly(today, r['rule'][key]):
                why.append(f"{n}: {100*(r['rule'][key]/np.mean(today)-1):.0f}% worse {words}")
    return why


def split(name):
    """Route, and the ending of its results."""
    return (name.removesuffix('_open'), '_open') if name.endswith('_open') else (name, '')


def result(folder, name, seed, plain=False, rule=''):
    """The path that counts, and what else a report tells about it."""
    route, end = split(name)
    with np.load(Path(folder)/'whole'/f'{route}{rule}_{seed}{end}.npz') as z:
        return z['bent'] if z['used'] and not plain else z['path'], dict(loops=int(z['loops']), seconds=float(z['seconds']), used=bool(z['used']))


def count_false(out, name, seed):
    """False loops of a drive with the rule's key photos."""
    route, end = split(name)
    if end:
        return 0
    with np.load(Path(out)/'loops'/f'one_{route}{RULE}_{seed}.npz') as z:
        return int(false_loops(loop_errors(z['pairs'], z['motions'], Route(route+RULE).truth()), route).sum())


def of_rule(out, name, seed, plain=False):
    """As result, for a drive with the rule's key photos: its poses at today's key photos."""
    r = Route(split(name)[0]+RULE)
    path, more = result(out, name, seed, plain, RULE)
    with np.load(r.picked) as z:
        return at_photos(path, z['keys'], z['motions'], 1 if r.road else STEP), dict(more, keys=len(z['keys']), photos=len(z['motions']))


def report_loops(out, *seeds):
    false = [f'{n} {s}' for n in KEYS for s in seeds if count_false(out, n, int(s))]
    print('STOP, false loops: '+', '.join(false) if false else 'go on: no false loop')
    return not false


def report_first(out, whole, seed, names=KEYS, seeds=SEEDS):
    """It can end the stage, never pass it. So that nothing can be adjusted in between, it shows errors only if the stage ends."""
    rows = {}
    for name in names:
        T, at = Route(split(name)[0]).truth(), start(name)
        rows[name] = dict(today=[errors(result(whole, name, s)[0], T, at) for s in seeds], rule=errors(of_rule(out, name, seed)[0], T, at), false=count_false(out, name, seed))
    why = judge_first(rows)
    (Path(out)/'report_first.json').write_text(json.dumps(dict(go_on=not why, seed=int(seed), why=why, **(dict(drives=rows) if why else {})), indent=1))
    print('STOP, stage 5 is missed: '+' | '.join(why) if why else f'go on: seed {seed} does not end the stage')
    return not why


def report_keys(out, whole, plain='', names=KEYS, seeds=SEEDS):
    out, rows = Path(out), {}
    file = lambda folder, name, seed, rule: Path(folder)/'whole'/f'{split(name)[0]}{rule}_{seed}{split(name)[1]}.npz'
    missing = [str(f) for n in names for s in seeds for f in (file(whole, n, s, ''), file(out, n, s, RULE)) if not f.exists()]
    if missing:
        raise SystemExit(f'{len(missing)} results are missing: {", ".join(missing[:9])}')
    for name in names:
        T, at, v = Route(split(name)[0]).truth(), start(name), []
        for seed in seeds:
            (a, today), (b, rule) = result(whole, name, seed, plain), of_rule(out, name, seed, plain)
            v.append(dict(seed=seed, today=errors(a, T, at), rule=errors(b, T, at), false=count_false(out, name, seed), keys=[len(T), rule['keys']],
                          **{k: [today[k], rule[k]] for k in ('loops', 'seconds', 'used')}))
        rows[name] = v
        text = lambda k: ' -> '.join(f"{np.mean([x[w][k] for x in v]):.4f}" for w in ('today', 'rule'))
        print(f"{name:12} key photos {len(T)} -> {rule['keys']} of {rule['photos']} | after the fit {text('fit')} | from photo {at} {text('laid')} | end {text('end')} | over {SHORT} photos {text('short')}"
              f" | loops {[x['loops'] for x in v]}, false {[x['false'] for x in v]} | camera check used {[x['used'] for x in v]}", flush=True)
    marks = judge_keys(rows)
    (out/'report_keys.json').write_text(json.dumps(dict(passed=all(marks.values()), marks=marks, plain=bool(plain), drives=rows), indent=1))
    for mark, good in marks.items():
        print('ok  ' if good else 'FAIL', mark)
    print(f"Stage 5 {'PASSED' if all(marks.values()) else 'FAILED'}")


if __name__ == '__main__':
    good = dict(steps=report_steps, returns=report_returns, whole=report_whole, camera=report_camera, keys=report_keys, first=report_first, loops=report_loops)[sys.argv[1]](*sys.argv[2:])
    sys.exit(3 if good is False else 0)  # 3: stop
