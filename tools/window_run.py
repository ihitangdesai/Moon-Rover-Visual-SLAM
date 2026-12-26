"""Run KeyframeStereoVO with the local map over the start of a LuSNAR sequence. Never opens a true path.

  python -m tools.window_run OUT Moon_1 LAST|end [live] [WORKERS] [SEED] [loops] [relief] [whole]      "" for what is not wanted

One continuous run, because each window builds on the one before. The same command resumes from the last keyframe.
With loops, OUT/keyframes holds what is kept of each keyframe, and OUT/loops.npz the corrected path at the end.
With relief, the window uses patches of ground (visual_slam/relief.py) and the true image centre.
With whole, which needs relief and finds its own loops, OUT/whole.npz holds the best path of all photos, weighed at once at the end.
"""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.live_view import LUSNAR, LiveView
from tools.lunar_run import CENTRED, LEFT, RIGHT
from tools.recordings import check_settings, photo_times
from tools.relief_run import read
from tools.stream_replay import SPARE, quiet
from tools.viewdata import watch
from visual_slam.keyframe_vo import KeyframeStereoVO

WINDOW = 5


def save(file, state):
    pixels = {f'm{k}': o for k, (_, _, o) in enumerate(state['matches'])}
    more = {f'{part}_{k}': v for part in ('loops', 'relief', 'whole') for k, v in (state.get(part) or {}).items()}
    new = file.with_suffix('.tmp.npz')
    np.savez(new, ids=state['ids'], cameras=state['cameras'], segment=state['segment'], kept=state['kept'],
             pairs=np.array([m[:2] for m in state['matches']], int), step=state['step'], **pixels, **more)
    new.replace(file)


def complete(out, rows, last, loops, whole=''):
    """With loops, only the file written at the very end counts. The last photo is logged before it."""
    return len(rows) >= last and (not loops or (out/'loops.npz').exists()) and (not whole or (out/'whole.npz').exists())


def load(file):
    with np.load(file) as z:
        part = lambda name: {k[len(name)+1:]: z[k] for k in z.files if k.startswith(name+'_')} or None
        return dict(ids=z['ids'].tolist(), cameras=z['cameras'], segment=int(z['segment']), kept=int(z['kept']),
                    matches=[(int(i), int(j), z[f'm{k}']) for k, (i, j) in enumerate(z['pairs'])],
                    loops=part('loops'), relief=part('relief'), whole=part('whole'), step=z['step'] if 'step' in z.files else np.eye(4))


def main(out, name, last, live='', workers=8, seed=42, loops='', relief='', whole=''):
    last, out, seed = len(photo_times(name))-1 if last == 'end' else int(last), Path(out), int(seed)
    cv.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    check_settings(out, dict(name=name, detector='precise', seed=seed, window=WINDOW, **({'loops': True} if loops else {}), **({'relief': True} if relief else {}),
                             **({'whole': True} if whole else {})), 'poses.jsonl')
    file, kept = out/'poses.jsonl', out/'state.npz'
    rows = file.read_bytes().split(b'\n')[:-1] if file.exists() else []
    if complete(out, rows, last, loops, whole):
        print('already complete', name, last)
        return
    for end in ('loops.npz', 'whole.npz'):
        (out/end).unlink(missing_ok=True)  # of an earlier end, if this run goes further
    state = load(kept) if kept.exists() else None
    begin = state['ids'][-1] if state else 0
    if len(rows) < begin or [json.loads(x)['id'] for x in rows[:begin]] != list(range(1, begin+1)):
        raise SystemExit(f'Unexpected rows in {file}')
    new = file.with_suffix('.tmp')
    new.write_bytes(b''.join(x+b'\n' for x in rows[:begin]))
    new.replace(file)
    root = LUSNAR/name
    names = sorted(p.name for p in (root/'image0/color').glob('*.png'))

    def photo(i):
        pair = [read(root/k/'color'/names[i]) for k in ('image0', 'image1')]
        return i, int(names[i][:-4]), *pair
    if loops:
        from tools.lunar_score import published_mount
        from visual_slam.drift import LUNAR
        loops = dict(drift=LUNAR, start=published_mount(), folder=out/'keyframes')
    if whole:
        from tools.lunar_score import published_mount
        whole = dict(start=published_mount(), folder=out/'keyframes', workers=int(workers), temporary='/dev/shm')
    vo = quiet(KeyframeStereoVO, *(CENTRED if relief else (LEFT, RIGHT)), workers=int(workers), seed=seed, window=WINDOW, relief=bool(relief), loops=loops or None, whole=whole or None,
               output_dir=SPARE, triangulation_backend='manual')
    if state:
        quiet(vo.restore, state, [photo(i) for i in state['ids']])
        print('continuing from', begin)
    seen = watch(vo.core)
    view = LiveView(vo, seen, name, begin, last, (1024, 1024), 610.17784, .31, 20) if live else None
    if view and state:
        view.start(begin, vo.previous['time'], vo.previous['images'])
    with file.open('a') as log:
        for i in range(begin+1 if state else 0, last+1):
            seen.clear()
            frame = photo(i)
            e = quiet(vo.push, *frame)
            if view:
                view.frame(e, frame[2:])
            extra = {}
            if loops or whole:
                extra['corrected'] = None if e.corrected is None else e.corrected.tolist()
            if loops:
                if i % vo.every == 0 and vo.loops.active:
                    extra['window'] = [f['camera'].tolist() for f in vo.frames] or [np.eye(4).tolist()]
            if i:
                log.write(json.dumps(dict(
                    id=i, source=e.source_id, time_ns=e.timestamp_ns, state=e.state, method=e.method, reason=e.reason,
                    inliers=e.inliers, latency=e.latency_s, stages=e.stages, kept=vo.window_kept,
                    T=None if e.increment is None else e.increment.tolist(), **extra))+'\n')
                log.flush()
                if i % (10*vo.every if relief else vo.every) == 0 and e.state == 'TRACKING':  # the patches are about 60 MB
                    save(kept, vo.state())
    best = vo.finish() if whole else None
    if view:
        if whole:
            view.finish(best)
        view.close()
    if loops:
        new = out/'loops.tmp.npz'
        np.savez(new, ids=vo.loops.ids, path=vo.loops.path, given=np.array(vo.loops.layer.input), closed=np.array(vo.loops.closed, int).reshape(-1, 2))
        new.replace(out/'loops.npz')
    if whole:
        new = out/'whole.tmp.npz'
        np.savez(new, ids=list(best), path=np.array(list(best.values())), closed=np.array(vo.whole.closed, int).reshape(-1, 2),
                 bent=vo.whole.solved.bent if vo.whole.solved else [])  # a drive with a single keyframe leaves nothing to solve
        new.replace(out/'whole.npz')
    vo.close()
    print('done', name, last)


if __name__ == '__main__':
    main(*sys.argv[1:])
