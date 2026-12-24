"""Drives recorded routes with relief patches, as built in, and keeps what was measured. For the stages of GLOBAL_BA_PLAN.md.

  python -m tools.record_drives OUT KITTI_06 SEED [live]      the same command goes on after an interruption
  python -m tools.record_drives features Moon_2_lens FIRST LAST   ASIFT's features and stereo matches of bent photos
  python -m tools.record_drives motions Back_0 FIRST LAST     ASIFT's motions, from saved features. Only for the two kinds below

Back_0 to Back_5 are the drives of the loop closure study, stage 1b: 200 m out over every fifth photo of a Moon route, and
back over other photos. Moon_2_turned and Moon_2_lens are Moon_2 seen by a camera that differs from its calibration file:
the right camera turned by .1 degree, or both lenses bent by 2 px at the edge of the photo. For all others ASIFT's motions
come from the earlier studies. No true path is opened. Writes OUT/drives/KITTI_06_SEED.npz: the pose of every key photo as
given on arrival (given) and at the end (final), the path with false steps mended (path), and where all patches were seen
(see DriveRecord.arrays).
"""
import hashlib
import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from tools import relief_run
from tools.live_view import LUSNAR
from visual_slam.drive_record import DriveRecord
from visual_slam.relief import ReliefWindow, prepare

RESULTS = Path('/mnt/e/LuSNAR_results')
OWN, EARLIER, BENT = RESULTS/'global_ba_v1/out/motions', RESULTS/'less_drift_v1/working/out/motions', RESULTS/'global_ba_v1/out/features'
USED = 'KITTI_00', 'KITTI_05', 'KITTI_06', 'Moon_1', 'Moon_2', 'Moon_3', 'Moon_4', 'Moon_5'
BACK = tuple(f'Back_{k}' for k in range(6))
PLANTED = 'turned', 'lens'
WRONG = tuple(f'Moon_{k}_{kind}' for k in (2, 5) for kind in PLANTED)
TURNED, EDGE = .1, 2.  # degrees, px
KEEP = 400  # key photos between two saved states
DECIDE = ('visual_slam/drive_record.py', 'visual_slam/relief.py', 'visual_slam/stereo_motion.py', 'visual_slam/window.py',
          'tools/kitti_dataset.py', 'tools/lunar_run.py', 'tools/record_drives.py', 'tools/relief_run.py')


def code():
    """Fingerprint of the files that decide a drive."""
    root = Path(__file__).resolve().parents[1]
    return hashlib.sha256(b''.join((root/f).read_bytes() for f in DECIDE)).hexdigest()


def planted(kind, right, pixels, camera):
    """Where a camera that differs from its file sees what belongs at these pixels (n x 2)."""
    f, centre, _ = camera
    x, y = ((pixels-centre)/f).T
    if kind == 'lens':
        edge = centre[0]/f
        return pixels+EDGE*((x*x+y*y)/edge**3)[:, None]*np.c_[x, y]
    if not right:
        return pixels.copy()
    c, s = np.cos(np.radians(TURNED)), np.sin(np.radians(TURNED))
    z = c-s*x
    return np.c_[f*(c*x+s)/z+centre[0], f*y/z+centre[1]]


def bending(kind, right, size, camera):
    """For cv.remap: from which place of the good photo each pixel of the bent one comes. size: width, height."""
    goal = np.stack(np.meshgrid(np.arange(size[0]), np.arange(size[1])), -1).reshape(-1, 2).astype(float)
    at = goal.copy()
    for _ in range(10):
        at += goal-planted(kind, right, at, camera)
    return at.reshape(size[1], size[0], 2).astype(np.float32)


class Route(relief_run.Route):
    """Key photos of a used route, and ASIFT's motions between them."""

    def __init__(self, name):
        if name not in USED+BACK+WRONG:
            raise SystemExit(f'{name} may not be opened')
        self.photos = self.bent = None
        if name in WRONG:
            self.route, _, kind = name.rpartition('_')
            self.open(self.route)
            self.name, size = name, super().photo(0)[0].shape[::-1]
            self.bent = [bending(kind, right, size, self.camera) for right in (False, True)]
        elif name in BACK:
            plan = json.loads((RESULTS/'loop_closure_v1/stage1b/drives.json').read_text())[int(name[-1])]
            self.open(plan['route'])
            self.turn_back(name, plan)
        else:
            self.open(name)

    def turn_back(self, name, plan):
        root = LUSNAR/plan['route']
        names = sorted(p.name for p in (root/'image0/color').glob('*.png'))
        self.name, self.route, self.photos, self.out, self.allowed = name, plan['route'], plan['photos'], plan['out'], plan['allowed']
        self.files = [tuple(root/k/'color'/names[i] for k in ('image0', 'image1')) for i in self.photos]
        self.count = len(self.files)
        self.times = list(range(self.count))  # the way back shows photos in the other order

    def photo(self, k):
        pair = super().photo(k)
        if self.bent:
            pair = [cv.remap(x, at, None, cv.INTER_LANCZOS4, borderMode=cv.BORDER_REPLICATE) for x, at in zip(pair, self.bent)]
        return pair

    def features(self, k):
        if self.bent:
            return BENT/self.name/f'{k:06}.npz'
        if self.photos:
            from tools.loop_drive import feature_file
            return feature_file(RESULTS/'loop_closure_v1/stage1b', self.route, self.photos[k])
        if self.name == 'KITTI_00':
            return RESULTS/'loop_closure_v1/stage3a/features/00'/f'{k:06}.npz'
        return super().features(k)

    def motion(self, k):
        if self.photos and k < self.out:  # between the same two photos as in a drive over the whole route
            return EARLIER/self.route/f'{self.photos[k]//relief_run.STEP:06}.npz'
        return (OWN if self.photos or self.bent or self.name == 'KITTI_00' else EARLIER)/self.name/f'{k:06}.npz'

    def truth(self):
        if self.photos:
            from tools.recordings import photo_poses
            return photo_poses(self.route)[self.photos]
        if self.bent:
            return Route(self.route).truth()
        return super().truth()


def features(name, first, last):
    """ASIFT's features and stereo matches, five seeds, of bent photos. The other drives have theirs from earlier studies."""
    from tools.loop_features import SEEDS, estimator, save
    from tools.stream_replay import quiet
    r = Route(name)
    if not r.bent:
        raise SystemExit(f'{name} has its features already')
    cv.setNumThreads(1)
    core = estimator(2, r.cameras).core
    for k in range(int(first), min(int(last), r.count-1)+1):
        if not r.features(k).exists():
            r.features(k).parent.mkdir(parents=True, exist_ok=True)
            found = quiet(core.extract_pair, r.photo(k))
            save(r.features(k), found, {s: quiet(core.stereo, found, s) for s in SEEDS})
    core.close()
    print('done', name, first, last)


def drive(r, file, seed, live=''):
    """r: count, camera, photo(k) and motion(k)."""
    file.parent.mkdir(parents=True, exist_ok=True)
    state, made, lost = file.with_suffix('.pkl'), code(), 0
    if state.exists():
        with state.open('rb') as f:
            began, window, record, given, seconds = pickle.load(f)
        if began != made:
            raise SystemExit(f'{state} was made by other code. Remove it to start again')
    else:
        window, record, given, seconds = ReliefWindow(r.camera, seed), DriveRecord(r.camera), [], []
    shown = relief_run.Shown(r, len(given)) if live else None

    def ready(k):
        pair, start = r.photo(k), time.perf_counter()
        view = prepare(*pair)
        return pair, view, time.perf_counter()-start
    with ThreadPoolExecutor(1) as early:
        ahead = early.submit(ready, len(given))
        for k in range(len(given), r.count):
            (pair, view, spent), T, used = ahead.result(), None, None
            if k+1 < r.count:  # prepared while photo k is still in work, but given to the method only in its turn
                ahead = early.submit(ready, k+1)
            if k:
                with np.load(r.motion(k)) as z:
                    T, used = (z[n] if n in z.files else None for n in (f'T{seed}', f'used{seed}'))
                if T is None:
                    lost = k
                    break
            start = time.perf_counter()
            given.append(window.add(view, T, used))
            between = time.perf_counter()
            record.add(window, pair)
            seconds.append((spent+between-start, time.perf_counter()-between))
            if shown:
                shown.frame(k, pair, window, given, sum(seconds[-1]))
            if k % KEEP == 0 and k:
                new = state.with_suffix('.tmp')
                with new.open('wb') as f:
                    pickle.dump((made, window, record, given, seconds), f, protocol=5)
                new.replace(state)
    record.finish(window)
    if shown:
        shown.view.close()
    new = file.with_suffix('.tmp.npz')
    np.savez(new, given=np.array(given), final=np.array(window.poses), path=np.array(record.path), **record.arrays(),
             shares=np.array(record.shares), alarms=np.array(record.alarms, int),
             mended=np.array([(a, *n) for a, n in record.mended.items()], int).reshape(-1, 3),
             notes=np.array(window.notes, int).reshape(-1, 5), seconds=np.array(seconds), lost=lost, code=made)
    new.replace(file)
    state.unlink(missing_ok=True)


def main(out, name, seed, live=''):
    r, file = Route(name), Path(out)/'drives'/f'{name}_{int(seed)}.npz'
    if file.exists():
        print('already complete', name, seed)
        return
    cv.setNumThreads(1)
    drive(r, file, int(seed), live)
    print('done', name, seed)


if __name__ == '__main__':
    if sys.argv[1] == 'motions':
        route = Route(sys.argv[2])
        relief_run.find_motions(route, max(int(sys.argv[3]), route.out if route.photos else 1), sys.argv[4])
    elif sys.argv[1] == 'features':
        features(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
