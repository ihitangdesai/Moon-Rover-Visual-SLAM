"""Stages 3 and 4 of GLOBAL_BA_PLAN.md: the whole drive weighed at once, on drives of tools.record_drives. Never opens a true path.

  python -m tools.solve_drives OUT DRIVES LOOPS NAME SEED [WORKERS]

LOOPS: folder with results of tools.find_returns, or none. Writes OUT/whole/NAME_SEED.npz (NAME_SEED_open.npz without
loops): the path (path), the path with the camera check (bent), what the check found, and the loops that were dropped.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from tools.record_drives import Route
from visual_slam.drive_record import unit
from visual_slam.whole_drive import Weights, WholeDrive, largest_changes

LOOPS = 30  # points that a loop needs


def loops_of(folder, name, seed):
    with np.load(Path(folder)/f'one_{name}_{seed}.npz') as z:
        firmly = [A if A.any() else None for A in z['firm']] if 'firm' in z.files else [None]*len(z['pairs'])  # older results do not say how firm a loop is
        return [(int(new), int(old), M, A) for (new, old), M, n, use, A in zip(z['pairs'], z['motions'], z['count'], z['counts'], firmly) if use and n >= LOOPS]


def solve(data, driven, camera, loops, workers, say, weights=Weights()):
    """Both solutions of a drive, as plain arrays."""
    start = time.perf_counter()
    with WholeDrive(data, driven, camera, weights, workers=workers, folder='/dev/shm' if os.path.isdir('/dev/shm') else None, say=say) as whole:
        best, plain, more = whole.checked(loops)
    row = dict(seconds=time.perf_counter()-start, used=best is more, fall=1-more.photos/plain.photos, loops=len(loops), numbers=more.bent, leash=more.leash)
    return dict(row, **solution('path', plain, driven), **solution('bent', more, driven))


def solution(key, r, driven):
    return {key: r.path, f'{key}_cost': r.cost, f'{key}_photos': r.photos, f'{key}_rounds': np.array(r.notes).reshape(-1, 3),
            f'{key}_change': largest_changes(r.path, driven), f'{key}_dropped': np.array([x[:2] for x in r.dropped], int).reshape(-1, 2)}


def main(out, drives, loops, name, seed, workers=4):
    seed, tag = int(seed), '_open' if loops == 'none' else ''
    file, r = Path(out)/'whole'/f'{name}_{int(seed)}{tag}.npz', Route(name)
    if file.exists():
        print('already complete', name, seed, tag)
        return
    with np.load(Path(drives)/f'{name}_{seed}.npz') as z:
        if 'lost' in z.files and int(z['lost']):
            raise SystemExit(f'{name} seed {seed} lost its path')
        data = {k: z[k] for k in ('own', 'gap', 'idx', 'pix', 'p0', 'v0', 'path')}
        size = unit(z['ground']) if 'ground' in z.files else 1  # drives recorded before this was kept all have 1
    row = solve(data, data['path'], r.camera, [] if tag else loops_of(loops, name, seed), int(workers), lambda text: print(name, seed, text, flush=True), Weights().sized(size))
    file.parent.mkdir(parents=True, exist_ok=True)
    new = file.with_suffix('.tmp.npz')
    np.savez(new, **row)
    new.replace(file)
    print(f"done {name} {seed}{tag}: {row['loops']} loops, dropped {len(row['path_dropped'])} and {len(row['bent_dropped'])}, camera check lowers the error by "
          f"{100*row['fall']:.2f}%, {row['seconds']:.0f} s")


if __name__ == '__main__':
    main(*sys.argv[1:])
