"""Run the pipeline on part of a sequence and watch it live.

  python -m tools.live_run Moon_1 0 200
  python -m tools.live_run KITTI_04 0 40
  python -m tools.live_run Moon_1 0 200 map          with the local map of five keyframes
  python -m tools.live_run Moon_5 0 1598 loops       with loop closure on top of the local map, Moon routes only
  python -m tools.live_run Moon_1 0 200 relief       with patches of ground in the local map. relief_loops: with loop closure too
  python -m tools.live_run Moon_5 0 1598 whole       relief, own loops, and at the end the whole drive weighed at once. Roads too
  python -m tools.live_run Moon_5 0 1598 all         whole, with keyframes where the ground asks for one, and all photos once more at the end
  python -m tools.live_run Moon_1 0 200 baseline     the earlier frame-to-frame version, default for KITTI

Saves nothing but the live recording. Never opens a true path. KITTI 10 is held out and refused.
"""
import signal
import sys
from functools import partial
from tempfile import TemporaryDirectory

import cv2 as cv

from tools.kitti_dataset import KittiDataset
from tools.live_view import KITTI, LIVE, LUSNAR, LiveView
from tools.lunar_run import CENTRED, LEFT, RIGHT
from tools.stream_replay import quiet
from tools.viewdata import watch
from visual_slam.keyframe_vo import KeyframeStereoVO
from visual_slam.streaming import StreamingStereoVO


class Files:
    """Photo pairs by frame number, also for other processes. files: left and right for each frame from number first on."""

    def __init__(self, files, first):
        self.files, self.first = files, first

    def __call__(self, i):
        return [cv.imread(str(f), cv.IMREAD_GRAYSCALE) for f in self.files[i-self.first]]


def main(name, first, last, method=None):
    # The 3D check drops points that move over 2 m, which at KITTI speed is every match across several frames.
    method = method or ('baseline' if name.startswith('KITTI_') else 'keyframe')
    road = name.startswith('KITTI_')
    whole = method in ('whole', 'all')
    relief = partial(KeyframeStereoVO, window=5, relief=True, every=1 if road or method == 'all' else 5, choose=method == 'all')
    first, last, Pipeline = int(first), int(last), dict(keyframe=KeyframeStereoVO, map=partial(KeyframeStereoVO, window=5), loops=None, relief_loops=None,
                                                        whole=None, all=None, baseline=StreamingStereoVO, relief=relief)[method]
    if Pipeline is None:
        if road and not whole:
            raise SystemExit('Loops use the drift numbers of the Moon routes')
        from tools.loop_kitti import LEVEL
        from tools.lunar_score import published_mount
        from visual_slam.drift import LUNAR
        # About 8 MB per keyframe, too much for /tmp, which is in memory. Removed at the end, also when the run is stopped.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        LIVE.mkdir(parents=True, exist_ok=True)
        keep = TemporaryDirectory(prefix='keyframes_', dir=LIVE)
        Pipeline = (partial(relief, whole=dict(start=LEVEL if road else published_mount(), folder=keep.name, workers=4, temporary='/dev/shm')) if whole else
                    partial(KeyframeStereoVO, window=5, relief=method == 'relief_loops', loops=dict(drift=LUNAR, start=published_mount(), folder=keep.name)))
    if road:
        if name[6:] == '10':
            raise SystemExit('KITTI 10 is held out')
        d = KittiDataset(KITTI, name[6:])
        cameras, pitch = (d.left_camera, d.right_camera), 0.
        focal, baseline = float(d.P[0][0, 0]), float(d.right_camera['C'][0])/1000
        frames = [(f.timestamp_ns, (f.left, f.right)) for f in map(d.frame, range(first, last+1))]
    else:
        root = LUSNAR/name
        cameras, pitch, focal, baseline = CENTRED if method.startswith('relief') or whole else (LEFT, RIGHT), 20., 610.17784, .31
        names = sorted(p.name for p in (root/'image0/color').glob('*.png'))[first:last+1]
        frames = [(int(n[:-4]), [root/k/'color'/n for k in ('image0', 'image1')]) for n in names]
    if len(frames) != last-first+1:
        raise SystemExit(f'{name} does not have frames {first} to {last}')
    cv.setNumThreads(1)
    vo = quiet(Pipeline, *cameras, workers=16, output_dir='/tmp/claude-1000/live_vo',
               triangulation_backend='manual')
    seen, live, photos = watch(vo.core), None, Files([files for _, files in frames], first)
    for i, (stamp, _) in enumerate(frames, first):
        seen.clear()
        images = photos(i)
        live = live or LiveView(vo, seen, name, first, last, images[0].shape[1::-1], focal, baseline, pitch)
        e = quiet(vo.push, i, stamp, *images)
        live.frame(e, images)
        print(f'\r{name} frame {i}: {e.state}, {e.latency_s:.2f} s', end='', flush=True)
    if whole:
        print('\nWeighing the whole drive')
        live.finish(vo.finish(photos if method == 'all' else None, print))
    live.close()
    vo.close()
    print(f'\nSaved to {live.folder}')


if __name__ == '__main__':
    main(*sys.argv[1:])
