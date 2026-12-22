"""Record matches and baseline motion for five seeds in one pass. See TILT_FIX_PLAN.md. Never opens a true path.

  python -m tools.tilt_record OUT Moon_1 FIRST LAST [live] [WORKERS]

Run the same command again after an interruption: finished frames are kept and the rest is recorded.

Edges end at FIRST+1..LAST. FIRST must be divisible by 5. Shards need no overlap: an edge depends only on its two frames.
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from tools.live_view import LUSNAR, LiveView
from tools.lunar_run import LEFT, RIGHT
from tools.stream_replay import quiet
from tools.viewdata import watch
from visual_slam.streaming import FastStereoVO

SEEDS, STEP = (42, 7, 123, 2024, 31337), 5


def pixels(keys, pairs, ids):
    """Left and right pixels (uL, vL, uR, vR) of left keypoints ids, through the stereo pairs the estimator used."""
    right = dict(pairs)  # as in the estimator, one right match per left keypoint
    (lk, _), (rk, _) = keys
    return np.array([(*lk[i].pt, *rk[right[i]].pt) for i in ids], np.float32).reshape(-1, 4)


class Recorder:
    def __init__(self, workers):
        self.vo = quiet(FastStereoVO, LEFT, RIGHT, workers=workers, pnp_recovery=True,
                        output_dir='/tmp/claude-1000/tilt_vo', triangulation_backend='manual')
        self.seen, self.info = watch(self.vo), None
        pnp = self.vo.estimate_pose_change_pnp

        def keep(points, info, *args, **kwargs):
            result = pnp(points, info, *args, **kwargs)
            self.info = info, result[2].get('inlier_indices', [])
            return result
        self.vo.estimate_pose_change_pnp = keep

    def stereo(self, features):
        return {s: quiet(self.vo.stereo, features, s) for s in SEEDS}

    def edge(self, a, b, seed):
        """The unchanged estimator on frames a and b. Returns its result and the matches it used."""
        self.seen.clear()
        self.info, self.vo.seed = None, seed
        temporal = quiet(self.vo.temporal, a['features'][0], b['features'][0], seed)
        r = quiet(self.vo.process_frame_pair, *a['images'], *b['images'],
                  frame_info=dict(frame_t_number=a['id'], frame_t1_number=b['id'],
                                  frame_t_timestamp_ns=a['time'], frame_t1_timestamp_ns=b['time']),
                  measurements=(a['features']+b['features'], (a['stereo'][seed][0], b['stereo'][seed][0]),
                                (a['stereo'][seed][1], b['stereo'][seed][1]), temporal))
        del self.vo.trajectory[:-1], self.vo.pose_records[:-1]
        self.vo.frame_results.clear()
        info, inliers = self.info or ([], [])
        if any('left_idx_t' not in q or 'left_idx_t1' not in q for q in info):
            info, inliers = [], []  # the estimator's last-resort pairs carry no stereo identity
        mask = np.zeros(len(info), bool)
        mask[inliers] = True
        data = np.c_[pixels(a['features'], a['stereo'][seed][1][1], [q['left_idx_t'] for q in info]),
                     pixels(b['features'], b['stereo'][seed][1][1], [q['left_idx_t1'] for q in info])]
        return r, data, mask


def finished(file, first):
    """Keep rows of complete target frames only. Returns the last complete target, or FIRST."""
    if not file.exists():
        return first
    rows = []
    for line in file.read_bytes().split(b'\n')[:-1]:  # an unfinished last line has no line end
        rows.append((json.loads(line)['target'], line))
    done, keep = first, []
    while True:
        part = [line for t, line in rows if t == done+1]
        if len(part) != len(SEEDS)*(2 if (done+1) % STEP == 0 else 1):
            break
        keep += part
        done += 1
    new = file.with_suffix('.tmp')
    new.write_bytes(b''.join(line+b'\n' for line in keep))
    new.replace(file)
    return done


def main(out, name, first, last, live='', workers=6):
    first, last, out = int(first), int(last), Path(out)
    if first % STEP:
        raise SystemExit('FIRST must be divisible by 5')
    cv.setNumThreads(1)
    for k in ('step1', 'step5'):
        (out/k).mkdir(parents=True, exist_ok=True)
    root = LUSNAR/name
    names = sorted(p.name for p in (root/'image0/color').glob('*.png'))
    rec, view = Recorder(int(workers)), None
    last_frame = key = None
    file = out/f'edges_{first:04}.jsonl'
    done = finished(file, first)
    if done == last:
        print('already complete', name, first, last)
        return
    with file.open('a') as log:
        # Start again from a frame that is also a 5-frame key, and skip what is already stored.
        for i in range(done-done % STEP, last+1):
            start = time.perf_counter()
            images = [cv.imread(str(root/k/'color'/names[i]), cv.IMREAD_GRAYSCALE) for k in ('image0', 'image1')]
            now = dict(id=i, time=int(names[i][:-4]), images=images, features=quiet(rec.vo.extract_pair, images))
            found = time.perf_counter()-start
            now['stereo'] = rec.stereo(now['features'])
            result, lines = None, []
            for step, source in ((1, last_frame), (STEP, key if i % STEP == 0 else None)):
                if source is None or i <= done:
                    continue
                arrays = {}
                for seed in SEEDS:
                    r, data, mask = rec.edge(source, now, seed)
                    if step == 1 and seed == SEEDS[0]:
                        result, shown = r, dict(rec.seen)
                    arrays[f'obs{seed}'], arrays[f'inlier{seed}'] = data, mask
                    lines.append(json.dumps(dict(
                        source=source['id'], target=i, step=step, seed=seed, time_ns=now['time'], method=r.get('chosen_method'),
                        n=len(mask), inliers=int(mask.sum()), reason=r.get('error'),
                        T=r['transformation_matrix'].tolist() if r['success'] else None))+'\n')
                np.savez(out/f'step{step}'/f'{i:04}.npz', **arrays)
            log.write(''.join(lines))  # after its files, so a stored row always has its data
            log.flush()
            if live:
                shown = {} if result is None else shown
                ok = bool(result and result['success'])
                summary = result['pose_estimation_summary'] if ok else {}
                shim = SimpleNamespace(previous=dict(features=now['features'], points=now['stereo'][SEEDS[0]][1]))
                view = view or LiveView(shim, shown, name, first, last, (1024, 1024), 610.17784, .31, 20)
                view.vo, view.seen = shim, shown
                view.frame(SimpleNamespace(
                    frame_id=i, timestamp_ns=now['time'], state='TRACKING' if ok else 'INITIAL' if result is None else 'LOST',
                    reason=None if ok or result is None else result.get('error'), method=None,
                    increment=result['transformation_matrix'].copy() if ok else None, inliers=summary.get('num_inliers', 0),
                    residual_px=summary.get('reprojection_error'), latency_s=time.perf_counter()-start,
                    stages=dict(features=found)), images)
            last_frame = now
            if i % STEP == 0:
                key = now
    if view:
        view.close()
    rec.vo.close()
    print('done', name, first, last)


if __name__ == '__main__':
    main(*sys.argv[1:])
