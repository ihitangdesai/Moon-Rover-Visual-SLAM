"""Drives recorded routes with relief patches, as built in, and keeps what was measured. For the stages of GLOBAL_BA_PLAN.md.

  python -m tools.record_drives OUT KITTI_06 SEED [live]      the same command goes on after an interruption

ASIFT's motions come from the earlier studies. No true path is opened. Writes OUT/drives/KITTI_06_SEED.npz: the pose of every
key photo as given on arrival (given) and at the end (final), the path with false steps mended (path), and where all patches
were seen (see DriveRecord.arrays).
"""
import hashlib
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from tools import relief_run
from visual_slam.drive_record import DriveRecord
from visual_slam.relief import ReliefWindow, prepare

RESULTS = Path('/mnt/e/LuSNAR_results')
MOTIONS = {'KITTI_00': RESULTS/'global_ba_v1/out/motions'}  # all other routes: the study of less drift
USED = 'KITTI_00', 'KITTI_05', 'KITTI_06', 'Moon_1', 'Moon_2', 'Moon_3', 'Moon_4', 'Moon_5'
KEEP = 400  # key photos between two saved states
DECIDE = ('visual_slam/drive_record.py', 'visual_slam/relief.py', 'visual_slam/stereo_motion.py', 'visual_slam/window.py',
          'tools/kitti_dataset.py', 'tools/lunar_run.py', 'tools/record_drives.py', 'tools/relief_run.py')


def code():
    """Fingerprint of the files that decide a drive."""
    root = Path(__file__).resolve().parents[1]
    return hashlib.sha256(b''.join((root/f).read_bytes() for f in DECIDE)).hexdigest()


class Route(relief_run.Route):
    """Key photos of a used route, and ASIFT's motions between them."""

    def __init__(self, name):
        if name not in USED:
            raise SystemExit(f'{name} may not be opened')
        self.open(name)

    def motion(self, k):
        return MOTIONS.get(self.name, RESULTS/'less_drift_v1/working/out/motions')/self.name/f'{k:06}.npz'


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
    main(*sys.argv[1:])
