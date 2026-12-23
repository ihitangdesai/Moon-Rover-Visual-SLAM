"""Moon_1 ASIFT VO with a visual record per frame. Never reads ground truth, depth or labels.

  python -m tools.lunar_run OUT FIRST LAST     edges FIRST..LAST-1, see LUNAR_BASELINE_PLAN.md
"""
import json
import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.live_view import LiveView
from tools.stream_replay import quiet
from tools.viewdata import stereo_arrays, watch
from visual_slam.streaming import StreamingStereoVO

ROOT = Path('/mnt/e/LuSNAR/Moon_1')
LEFT = dict(C=np.zeros(3), A=np.array([0., 0., 1.]), H=np.array([610.17784, 0., 512.]),
            V=np.array([0., 610.17784, 512.]))
RIGHT = dict(LEFT, C=np.array([310., 0., 0.]))
# The true middle of the photos is 511.5. The older method and all its results use 512, because its errors partly cancel with that.
CENTRED = [dict(c, H=c['H']-[0, 0, .5], V=c['V']-[0, 0, .5]) for c in (LEFT, RIGHT)]


def main(out, first, last):
    cv.setNumThreads(1)
    out = Path(out)
    (out/'frames').mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in (ROOT/'image0/color').glob('*.png'))
    if names != sorted(p.name for p in (ROOT/'image1/color').glob('*.png')) or len(names) != 1094:
        raise ValueError('Unexpected image inventory')
    vo = quiet(StreamingStereoVO, LEFT, RIGHT, workers=6, output_dir='/tmp/claude-1000/lunar_vo',
               triangulation_backend='manual')
    seen = watch(vo.core)
    # Display only. LIVE=0 turns it off; the estimates are the same either way.
    live = None if os.environ.get('LIVE') == '0' else LiveView(
        vo, seen, 'Moon_1', first, last, size=(1024, 1024), focal=610.17784, baseline=.31, pitch=20)

    with (out/f'edges_{first:04}.jsonl').open('x') as log:
        for i in range(first, last+1):
            seen.clear()
            images = [cv.imread(str(ROOT/k/'color'/names[i]), cv.IMREAD_GRAYSCALE) for k in ('image0', 'image1')]
            e = quiet(vo.push, i, int(names[i][:-4]), *images)
            if live:
                live.frame(e, images)
            if i == first and first > 0:
                continue
            z = stereo_arrays(vo.previous)
            file = out/'frames'/f'{i:04}.npz'
            if not file.exists():
                np.savez_compressed(file, **z, **seen)
            if i == first:
                continue
            log.write(json.dumps(dict(
                source=i-1, time_ns=e.timestamp_ns, state=e.state, method=e.method, recovered=e.recovered,
                reason=e.reason, features=[len(z['left']), len(z['right'])], stereo=len(z['stereo']), temporal=len(seen['temporal']),
                used=len(seen.get('motion', [])), inliers=e.inliers, residual_px=e.residual_px,
                T=None if e.increment is None else e.increment.tolist()))+'\n')
            log.flush()
    if live:
        live.close()
    vo.close()
    print('done', first, last)


if __name__ == '__main__':
    main(sys.argv[1], *map(int, sys.argv[2:]))
