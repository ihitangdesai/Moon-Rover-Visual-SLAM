"""Record 5-frame matches with a changed feature detector, in the format of tilt_record. Never opens a true path.

  python -m tools.keyframe_record OUT Moon_1 FIRST LAST precise|default SEEDS [live]      SEEDS: 42 or 42,7,123,...

FIRST must be divisible by 5. The same command resumes.
"""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from tools.live_view import LUSNAR, LiveView
from tools.stream_replay import quiet
from tools.tilt_record import STEP, Recorder


def check_settings(out, settings):
    """One recording per folder. Parts start together, so the file must appear complete or not at all."""
    note = out/'settings.json'
    if not note.exists():
        if any((out/'step5').glob('*.json')) and not note.exists():
            raise SystemExit(f'{out} holds a recording without settings')
        new = out/f'settings.{os.getpid()}.tmp'
        new.write_text(json.dumps(settings))
        new.replace(note)
    if json.loads(note.read_text()) != settings:
        raise SystemExit(f'{out} holds a recording with other settings')


def main(out, name, first, last, detector, seeds, live=''):
    first, last, out, seeds = int(first), int(last), Path(out), [int(s) for s in seeds.split(',')]
    if first % STEP or detector not in ('precise', 'default'):
        raise SystemExit(__doc__)
    cv.setNumThreads(1)
    (out/'step5').mkdir(parents=True, exist_ok=True)
    check_settings(out, dict(name=name, detector=detector, seeds=seeds))
    root = LUSNAR/name
    names = sorted(p.name for p in (root/'image0/color').glob('*.png'))
    rec, view, key = Recorder(4), None, None
    if detector == 'precise':
        rec.vo.asift.detector = cv.SIFT_create(nfeatures=1200, contrastThreshold=.04, edgeThreshold=10, sigma=1.6,
                                               enable_precise_upscale=True)
    for i in range(first, last+1, STEP):
        done = out/'step5'/f'{i:04}.json'
        after = out/'step5'/f'{i+STEP:04}.json'
        if (done.exists() or i == first) and (after.exists() or i+STEP > last):
            key = None
            continue
        start = time.perf_counter()
        images = [cv.imread(str(root/k/'color'/names[i]), cv.IMREAD_GRAYSCALE) for k in ('image0', 'image1')]
        now = dict(id=i, time=int(names[i][:-4]), images=images, features=quiet(rec.vo.extract_pair, images))
        found = time.perf_counter()-start
        now['stereo'] = {s: quiet(rec.vo.stereo, now['features'], s) for s in seeds}
        result, shown = None, {}
        if key is not None:
            arrays, rows = {}, []
            for seed in seeds:
                r, data, mask = rec.edge(key, now, seed)
                if result is None:
                    result, shown = r, dict(rec.seen)
                arrays[f'obs{seed}'], arrays[f'inlier{seed}'] = data, mask
                rows.append(dict(source=key['id'], target=i, step=STEP, seed=seed, n=len(mask), inliers=int(mask.sum()),
                                 T=r['transformation_matrix'].tolist() if r['success'] else None))
            np.savez(out/'step5'/f'{i:04}.npz', **arrays)
            done.write_text(json.dumps(rows))
        if live:
            ok = bool(result and result['success'])
            s = result['pose_estimation_summary'] if ok else {}
            shim = SimpleNamespace(previous=dict(features=now['features'], points=now['stereo'][seeds[0]][1]))
            view = view or LiveView(shim, shown, name, i, last, (1024, 1024), 610.17784, .31, 20)
            view.vo, view.seen = shim, shown
            view.frame(SimpleNamespace(
                frame_id=i, timestamp_ns=now['time'], state='TRACKING' if ok else 'INITIAL' if result is None else 'LOST',
                reason=None, method=None, increment=result['transformation_matrix'].copy() if ok else None,
                inliers=s.get('num_inliers', 0), residual_px=s.get('reprojection_error'),
                latency_s=time.perf_counter()-start, stages=dict(features=found)), images)
        key = now
    if view:
        view.close()
    rec.vo.close()
    print('done', name, first, last)


if __name__ == '__main__':
    main(*sys.argv[1:])
