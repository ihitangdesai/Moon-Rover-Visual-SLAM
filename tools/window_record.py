"""Record matches from each keyframe to the ones 10 and 15 frames back, five seeds. See LOCAL_MAP_PLAN.md. Never opens a true path.

  python -m tools.window_record OUT Moon_1 FIRST LAST [LIVE_RECORDING]

Targets are FIRST+5..LAST in steps of 5, FIRST divisible by 5. The same command resumes, and parts do not depend on each other.
LIVE_RECORDING: the 5-frame recording of the same route. When given, the live page shows this part with its motion.
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from tools.live_view import LUSNAR, LiveView
from tools.recordings import check_settings
from tools.stream_replay import quiet
from tools.tilt_record import SEEDS, STEP, Recorder

GAPS = 10, 15
LIMIT = 'correspondence_spatial_threshold_mm'


def todo(first, last, gaps, done):
    """Edges (source, target) still to record, by target. done(gap, target) tells whether one is stored."""
    return {i: [(i-g, i) for g in gaps if i >= g and not done(g, i)] for i in range(first+STEP, last+1, STEP)}


def main(out, name, first, last, live='', gaps=GAPS):
    first, last, out = int(first), int(last), Path(out)
    if first % STEP:
        raise SystemExit(__doc__)
    cv.setNumThreads(1)
    for g in gaps:
        (out/f'step{g}').mkdir(parents=True, exist_ok=True)
    check_settings(out, dict(name=name, detector='precise', seeds=list(SEEDS), gaps=list(gaps)), 'step*/*.json')
    edges = todo(first, last, gaps, lambda g, i: (out/f'step{g}'/f'{i:04}.json').exists())
    needed = sorted({k for e in edges.values() for pair in e for k in pair})
    if not needed:
        print('already complete', name, first, last)
        return
    root = LUSNAR/name
    names = sorted(p.name for p in (root/'image0/color').glob('*.png'))
    rec, view, frames = Recorder(4), None, {}
    params = rec.vo.adaptive_params.params
    if params[LIMIT] != 1000*STEP:
        raise SystemExit(f'The 5-frame movement limit is {params[LIMIT]} mm, not {1000*STEP}')
    rec.vo.asift.detector = cv.SIFT_create(nfeatures=1200, contrastThreshold=.04, edgeThreshold=10, sigma=1.6,
                                           enable_precise_upscale=True)
    for i in needed:
        start = time.perf_counter()
        images = [cv.imread(str(root/k/'color'/names[i]), cv.IMREAD_GRAYSCALE) for k in ('image0', 'image1')]
        now = dict(id=i, time=int(names[i][:-4]), images=images, features=quiet(rec.vo.extract_pair, images))
        found = time.perf_counter()-start
        now['stereo'] = rec.stereo(now['features'])
        frames = {k: f for k, f in frames.items() if k >= i-max(gaps)}
        frames[i] = now
        result, shown = None, {}
        for source, _ in edges.get(i, []):
            gap, arrays, rows = i-source, {}, []
            params[LIMIT] = 1000.*gap  # the rover itself moves further over a longer gap
            for seed in SEEDS:
                r, data, mask = rec.edge(frames[source], now, seed)
                if result is None:
                    result, shown = r, dict(rec.seen)
                arrays[f'obs{seed}'], arrays[f'inlier{seed}'] = data, mask
                rows.append(dict(source=source, target=i, step=gap, seed=seed, n=len(mask), inliers=int(mask.sum()),
                                 T=r['transformation_matrix'].tolist() if r['success'] else None))
            np.savez(out/f'step{gap}'/f'{i:04}.npz', **arrays)
            note = out/f'step{gap}'/f'{i:04}.json'
            note.with_suffix('.tmp').write_text(json.dumps(rows))
            note.with_suffix('.tmp').replace(note)
        if live and result is not None:
            saved = json.loads((Path(live)/'step5'/f'{i:04}.json').read_text())[0]
            shim = SimpleNamespace(previous=dict(features=now['features'], points=now['stereo'][SEEDS[0]][1]))
            if view is None:  # the page takes its first row as the start, so that row has no motion
                view = LiveView(shim, shown, name, i, last, (1024, 1024), 610.17784, .31, 20)
                view.start(i, now['time'], images)
                continue
            view.vo, view.seen = shim, shown
            view.frame(SimpleNamespace(
                frame_id=i, timestamp_ns=now['time'], state='TRACKING' if saved['T'] else 'LOST', reason=None, method=None,
                increment=np.array(saved['T']) if saved['T'] else None, inliers=saved['inliers'], residual_px=None,
                latency_s=time.perf_counter()-start, stages=dict(features=found)), images)
    if view:
        view.close()
    rec.vo.close()
    print('done', name, first, last)


if __name__ == '__main__':
    main(*sys.argv[1:])
