"""Run KeyframeStereoVO over part of a LuSNAR sequence. Never opens a true path.

  python -m tools.keyframe_run OUT Moon_1 FIRST LAST [live] [WORKERS] [precise|default]

FIRST must be divisible by 5, so that parts share the keyframes of one continuous run. The same command resumes.
"""
import json
import sys
from pathlib import Path

import cv2 as cv

from tools.live_view import LUSNAR, LiveView
from tools.lunar_run import LEFT, RIGHT
from tools.recordings import check_settings
from tools.stream_replay import quiet
from tools.viewdata import watch
from visual_slam.keyframe_vo import KeyframeStereoVO


def finished(file, first):
    """Keep whole groups of 5 frames. Returns the frame to start again from."""
    lines = file.read_bytes().split(b'\n')[:-1] if file.exists() else []
    lines = lines[:len(lines)//5*5]
    if [json.loads(x)['id'] for x in lines] != list(range(first+1, first+1+len(lines))):
        raise SystemExit(f'Unexpected rows in {file}')
    new = file.with_suffix('.tmp')
    new.write_bytes(b''.join(x+b'\n' for x in lines))
    new.replace(file)
    return first+len(lines)


def main(out, name, first, last, live='', workers=4, detector='precise'):
    first, last, out = int(first), int(last), Path(out)
    if first % 5 or detector not in ('precise', 'default'):
        raise SystemExit(__doc__)
    cv.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    check_settings(out, dict(name=name, detector=detector, seed=42), 'poses_*.jsonl')
    file = out/f'poses_{first:04}.jsonl'
    if file.exists() and file.read_bytes().count(b'\n') == last-first:
        print('already complete', first, last)
        return
    begin = finished(file, first)
    root = LUSNAR/name
    names = sorted(p.name for p in (root/'image0/color').glob('*.png'))
    vo = quiet(KeyframeStereoVO, LEFT, RIGHT, workers=int(workers), output_dir='/tmp/claude-1000/keyframe_vo',
               triangulation_backend='manual', precise_sift=detector == 'precise')
    seen = watch(vo.core)
    view = LiveView(vo, seen, name, begin, last, (1024, 1024), 610.17784, .31, 20) if live else None
    with file.open('a') as log:
        for i in range(begin, last+1):
            seen.clear()
            images = [cv.imread(str(root/k/'color'/names[i]), cv.IMREAD_GRAYSCALE) for k in ('image0', 'image1')]
            e = quiet(vo.push, i, int(names[i][:-4]), *images)
            if view:
                view.frame(e, images)
            if i > begin:
                log.write(json.dumps(dict(
                    id=i, source=e.source_id, time_ns=e.timestamp_ns, state=e.state, method=e.method, reason=e.reason,
                    inliers=e.inliers, latency=e.latency_s, stages=e.stages,
                    T=None if e.increment is None else e.increment.tolist()))+'\n')
                log.flush()
    if view:
        view.close()
    vo.close()
    print('done', name, first, last)


if __name__ == '__main__':
    main(*sys.argv[1:])
