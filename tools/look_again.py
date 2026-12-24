"""Stage 4 of GLOBAL_BA_PLAN.md: further looks at drives whose camera turned out to be wrong. Never opens a true path.

  python -m tools.look_again OUT FIRST DRIVES LOOPS NAME SEED [WORKERS]

FIRST: folder with results of tools.solve_drives. DRIVES, LOOPS: as there. Writes OUT/whole/NAME_SEED.npz with the same entries. A drive
whose camera was found to be right is taken over as it is. Else the path with the camera check (bent) and what belongs to it are those of
the last look, and look_paths, look_numbers and look_seconds tell about every look. After an interruption it goes on with the next look.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from tools.record_drives import Route, Source
from tools.solve_drives import loops_of, solution
from visual_slam.drive_record import unit
from visual_slam.second_look import again
from visual_slam.whole_drive import Weights


def main(out, first, drives, loops, name, seed, workers=4):
    seed, tag = int(seed), '_open' if loops == 'none' else ''
    file = Path(out)/'whole'/f'{name}_{seed}{tag}.npz'
    if file.exists():
        print('already complete', name, seed, tag)
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix('.part.npz')  # after each look
    with np.load(part if part.exists() else Path(first)/'whole'/file.name) as z:
        row = {k: z[k] for k in z.files}
    if row['used']:
        r = Route(name)
        with np.load(Path(drives)/f'{name}_{seed}.npz') as z:
            driven, size = z['path'], unit(z['ground']) if 'ground' in z.files else 1
        if 'look_paths' not in row:
            row.update(look_paths=row['bent'][None], look_numbers=row['numbers'][None], look_seconds=row['seconds'][None], stays=False)
        start = time.perf_counter()
        if not row['stays']:
            for new, stays in again(row['bent'], row['numbers'], r.camera, Source(name, seed), [] if tag else loops_of(loops, name, seed), seed, bool(r.keys),
                                    Weights().sized(size), int(workers), '/dev/shm' if os.path.isdir('/dev/shm') else None,
                                    lambda text: print(name, seed, text, flush=True), len(row['look_paths'])):
                seconds, start = time.perf_counter()-start, time.perf_counter()
                row.update(solution('bent', new, driven), numbers=new.bent, leash=new.leash, stays=stays, look_paths=np.r_[row['look_paths'], new.path[None]],
                           look_numbers=np.r_[row['look_numbers'], new.bent[None]], look_seconds=np.r_[row['look_seconds'], seconds])
                save(part, row)
        row['seconds'] = row['look_seconds'].sum()
    save(file, row)
    part.unlink(missing_ok=True)
    print(f"done {name} {seed}{tag}: "+(f"{len(row['look_paths'])} looks, {row['seconds']:.0f} s" if row['used'] else 'camera is right, taken over'))


def save(file, row):
    new = file.with_suffix('.tmp.npz')
    np.savez(new, **row)
    new.replace(file)


if __name__ == '__main__':
    main(*sys.argv[1:])
