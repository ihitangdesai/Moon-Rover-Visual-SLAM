"""KITTI 04 frames 0-40. Baseline, replay equivalence and causal streaming arms.

See REALTIME_M1_PLAN.md. Predictions never read reference poses. Modes:
  baseline OUT | replay OUT SEED | stream OUT
"""
import contextlib
import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.kitti_dataset import KittiDataset
from tools.kitti_recovery_run import seed as reset
from visual_slam.slam_core import ImprovedVisualSLAM
from visual_slam.streaming import FastStereoVO, StreamingStereoVO

ROOT = Path('/mnt/e/KITTI-Odometry/verified')
ARCHIVE = Path('/home/ihita/projects/kit04_eviction_v1/run')
SPARE = Path(tempfile.gettempdir())/'moon_rover_slam'  # the oldest part of the program wants a folder for pictures, which these tools never make
clock = time.perf_counter


def rss_mib():
    return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/2**20


def frames(d, count):
    """Yield one decoded stereo frame at a time with separate read and decode times."""
    for i in range(count):
        f = d.frame(i)
        t = clock()
        raw = [p.read_bytes() for p in (f.left, f.right)]
        t1 = clock()
        images = [cv.imdecode(np.frombuffer(b, np.uint8), cv.IMREAD_UNCHANGED) for b in raw]
        yield f, images, dict(read=t1-t, decode=clock()-t1)


def quiet(call, *args, **kwargs):
    with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
        return call(*args, **kwargs)


def info(a, b):
    return dict(frame_t_number=a.image_id, frame_t1_number=b.image_id,
                frame_t_timestamp_ns=a.timestamp_ns, frame_t1_timestamp_ns=b.timestamp_ns)


def record(r):
    ok = r['success']
    s = r.get('pose_estimation_summary') or {}
    return dict(source=r['source_frame_id'], success=ok, method=r.get('chosen_method'),
                recovered=r['recovery']['accepted'], inliers=s.get('num_inliers', 0),
                T=r['transformation_matrix'].tolist() if ok else None)


def timed(vo, name, stage, spent):
    call = getattr(vo, name)

    def wrapper(*args, **kwargs):
        t = clock()
        try:
            return call(*args, **kwargs)
        finally:
            spent[stage] = spent.get(stage, 0.)+clock()-t
    setattr(vo, name, wrapper)


def baseline(d, out, count):
    vo = quiet(ImprovedVisualSLAM, d.left_camera, d.right_camera, output_dir=out/'vo',
               triangulation_backend='manual', pnp_recovery=True)
    spent = {}
    for owner, name, stage in (
            (vo, 'extract_features', 'features'), (vo, 'match_stereo_features', 'stereo'),
            (vo, 'triangulate_stereo_points', 'triangulation'),
            (vo.temporal_matcher, 'match_temporal_features_smart', 'temporal'),
            (vo.correspondence_finder, 'find_3d_correspondences', 'correspondence_gate'),
            (vo, 'estimate_pose_change_pnp', 'pnp'),
            (vo.visualization_system, 'save_stereo_matches', 'debug_png'),
            (vo.visualization_system, 'save_temporal_matches', 'debug_png')):
        timed(owner, name, stage, spent)
    rows, last = [], None
    for f, images, io in frames(d, count):
        if last:
            reset()
            spent.clear()
            t = clock()
            r = quiet(vo.process_frame_pair, *last[1], *images, frame_info=info(last[0], f))
            total = clock()-t
            rows.append(dict(record(r), latency=total-spent['debug_png'], stages=dict(spent),
                             io=io, rss=rss_mib()))
        last = f, images
    return rows


def replay(d, out, count, seed):
    """Archived order: stereo source, stereo target, temporal, on one continuing RNG state."""
    vo = quiet(FastStereoVO, d.left_camera, d.right_camera, seed=seed, output_dir=out/'vo',
               triangulation_backend='manual', pnp_recovery=True)
    rows, last = [], None
    for f, images, _ in frames(d, count):
        features = vo.extract_pair(images)
        same = None
        if last:
            cv.setRNGSeed(seed)
            data = [quiet(vo.stereo, x) for x in (last[2], features)]
            temporal = quiet(vo.temporal, last[2][0], features[0])
            r = quiet(vo.process_frame_pair, *last[1], *images, frame_info=info(last[0], f),
                      measurements=(last[2]+features, *zip(*data), temporal))
            with np.load(ARCHIVE/f'edge{last[0].image_id:02}.npz') as z:
                same = all(np.array_equal(z[f'kp{i}'], np.array([k.pt for k in ks]))
                           for i, (ks, _) in enumerate(last[2]+features))
            rows.append(dict(record(r), keypoints_equal=same))
        last = f, images, features
    vo.close()
    return rows


def stream(d, out, count):
    vo = quiet(StreamingStereoVO, d.left_camera, d.right_camera, output_dir=out/'vo',
               triangulation_backend='manual')
    rows = []
    for f, images, io in frames(d, count):
        e = quiet(vo.push, f.image_id, f.timestamp_ns, *images)
        if e.state == 'INITIAL':
            continue
        rows.append(dict(source=f.image_id-1, success=e.state == 'TRACKING', state=e.state, method=e.method,
                         recovered=e.recovered, inliers=e.inliers, inlier_ratio=e.inlier_ratio,
                         residual_px=e.residual_px, T=None if e.increment is None else e.increment.tolist(),
                         latency=e.latency_s, stages=e.stages, io=io, rss=rss_mib(),
                         retained=[len(vo.core.trajectory), len(vo.core.pose_records), len(vo.core.frame_results)]))
    vo.close()
    return rows


def main(mode, out, *args):
    out = Path(out)
    out.mkdir(parents=True)
    reset()
    d = KittiDataset(ROOT, '04')
    count = 11 if mode == 'baseline' else 41
    rows = dict(baseline=baseline, replay=replay, stream=stream)[mode](d, out, count, *map(int, args))
    result = dict(mode=mode, args=args, rows=rows, times=d.times[:count], cv_threads=cv.getNumThreads(),
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  written=[str(p) for p in out.rglob('*') if p.is_file()])
    (out/'result.json').write_text(json.dumps(result))
    print(mode, args, sum(r['success'] for r in rows), '/', len(rows))


if __name__ == '__main__':
    main(*sys.argv[1:])
