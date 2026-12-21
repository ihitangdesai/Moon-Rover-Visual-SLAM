"""Moon_1 ASIFT VO with a visual record per frame. Never reads ground truth, depth or labels.

  python -m tools.lunar_run OUT FIRST LAST     edges FIRST..LAST-1, see LUNAR_BASELINE_PLAN.md
"""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.stream_replay import quiet
from visual_slam.streaming import StreamingStereoVO

ROOT = Path('/mnt/e/LuSNAR/Moon_1')
LEFT = dict(C=np.zeros(3), A=np.array([0., 0., 1.]), H=np.array([610.17784, 0., 512.]),
            V=np.array([0., 610.17784, 512.]))
RIGHT = dict(LEFT, C=np.array([310., 0., 0.]))


def main(out, first, last):
    cv.setNumThreads(1)
    out = Path(out)
    (out/'frames').mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in (ROOT/'image0/color').glob('*.png'))
    if names != sorted(p.name for p in (ROOT/'image1/color').glob('*.png')) or len(names) != 1094:
        raise ValueError('Unexpected image inventory')
    vo = quiet(StreamingStereoVO, LEFT, RIGHT, workers=6, output_dir='/tmp/claude-1000/lunar_vo',
               triangulation_backend='manual')
    core, seen = vo.core, {}
    temporal, pnp = core.temporal, core.estimate_pose_change_pnp

    def watch_temporal(a, b, seed=None):
        matches = temporal(a, b, seed)
        seen['temporal'] = np.array([(*a[0][m.queryIdx].pt, *b[0][m.trainIdx].pt) for m in matches],
                                    np.float32).reshape(-1, 4)
        return matches

    def watch_pnp(points, info, *args, **kwargs):
        result = pnp(points, info, *args, **kwargs)
        used = np.array([(*q['kp_t_pt'], *q['kp_t1_pt']) for q in info], np.float32).reshape(-1, 4)
        mask = np.zeros(len(used), bool)
        mask[result[2].get('inlier_indices', [])] = True
        seen.update(motion=used, inlier=mask)
        return result
    core.temporal, core.estimate_pose_change_pnp = watch_temporal, watch_pnp

    with (out/f'edges_{first:04}.jsonl').open('x') as log:
        for i in range(first, last+1):
            seen.clear()
            images = [cv.imread(str(ROOT/k/'color'/names[i]), cv.IMREAD_GRAYSCALE) for k in ('image0', 'image1')]
            e = quiet(vo.push, i, int(names[i][:-4]), *images)
            if i == first and first > 0:
                continue
            now = vo.previous
            (lk, _), (rk, _) = now['features']
            pts = lambda ks: cv.KeyPoint_convert(ks).reshape(-1, 2).astype(np.float32)
            left, right = pts(lk), pts(rk)
            xyz, pairs = now['points']
            ids = np.array(pairs, int).reshape(-1, 2)
            file = out/'frames'/f'{i:04}.npz'
            if not file.exists():
                np.savez_compressed(file, left=left, right=right, stereo=np.c_[left[ids[:, 0]], right[ids[:, 1]]],
                                    xyz_m=(np.array(xyz).reshape(-1, 3)/1000).astype(np.float32), **seen)
            if i == first:
                continue
            log.write(json.dumps(dict(
                source=i-1, time_ns=e.timestamp_ns, state=e.state, method=e.method, recovered=e.recovered,
                reason=e.reason, features=[len(lk), len(rk)], stereo=len(ids), temporal=len(seen['temporal']),
                used=len(seen.get('motion', [])), inliers=e.inliers, residual_px=e.residual_px,
                T=None if e.increment is None else e.increment.tolist()))+'\n')
            log.flush()
    vo.close()
    print('done', first, last)


if __name__ == '__main__':
    main(sys.argv[1], *map(int, sys.argv[2:]))
