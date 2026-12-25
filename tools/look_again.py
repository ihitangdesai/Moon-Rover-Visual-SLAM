"""Stages 4 and 5 of GLOBAL_BA_PLAN.md: further looks at finished drives. Never opens a true path.

  python -m tools.look_again OUT FIRST DRIVES LOOPS NAME SEED [WORKERS]

FIRST: folder with results of tools.solve_drives. DRIVES, LOOPS: as there. Writes OUT/whole/NAME_SEED.npz with the same entries. A drive
whose camera was found to be right is taken over as it is. Else the path with the camera check (bent) and what belongs to it are those of
the last look, and look_paths, look_numbers and look_seconds tell about every look. After an interruption it goes on with the next look.

With the rule's key photos every drive is looked at again, and all its photos take part, but at most CROWD per key photo (key_photos.py). The
poses of all photos then stand in `all`, and look_paths tells about all photos, too: those that did not take part keep their motion to the
last one that did. look_angles: part by which the loops found the scale of all angles off, after each look. The camera's numbers are then those of
a fine Bend, also for the first look.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from tools.record_drives import Route, Source
from tools.solve_drives import loops_of, solution
from visual_slam.drive_record import unit
from visual_slam.key_photos import at_photos, from_last, taking_part
from visual_slam.second_look import again
from visual_slam.whole_drive import Bend, Weights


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
    r, wrong = Route(name), bool(row['used'])
    if wrong or r.keys:
        ties, best, more, some, whole = [] if tag else loops_of(loops, name, seed), 'bent' if wrong else 'path', {}, None, lambda path: path
        with np.load(Path(drives)/f'{name}_{seed}.npz') as z:
            driven, size = z['path'], unit(z['ground']) if 'ground' in z.files else 1
        if r.keys:
            with np.load(r.picked) as z:
                keys, motions = z['keys'], z['motions']
            driven, first, some = at_photos(driven, keys, motions), at_photos(row[best], keys, motions), taking_part(keys, len(motions))
            place, since = np.searchsorted(some, keys), from_last(motions, some)
            whole = lambda path: at_photos(path, some, since)
            ties, best, more = [(place[a], place[b], *x) for a, b, *x in ties], 'all', dict(keys=place)
        else:
            first = row[best]
        if 'look_paths' not in row:
            if r.keys and wrong:
                row['numbers'] = Bend(fine=True).taken_over(row['numbers'])
            row.update(look_paths=first[None], look_numbers=row['numbers'][None], look_seconds=row['seconds'][None], stays=False, **dict(look_angles=np.zeros(1)) if r.keys else {})
        if r.keys:
            more['angles'] = float(row['look_angles'][-1])
        start = time.perf_counter()
        if not row['stays']:
            last = row['look_paths'][-1]
            for new, stays in again(last if some is None else last[some], row['numbers'] if wrong else None, r.camera, Source(name, seed, some), ties, seed, False,
                                    Weights().sized(size), int(workers), '/dev/shm' if os.path.isdir('/dev/shm') else None,
                                    lambda text: print(name, seed, text, flush=True), len(row['look_paths']), **more):
                seconds, start, new = time.perf_counter()-start, time.perf_counter(), new._replace(path=whole(new.path))
                numbers = dict(numbers=new.bent, leash=new.leash) if wrong else {}
                if r.keys:
                    numbers['look_angles'] = np.r_[row['look_angles'], new.angles]
                row.update(solution(best, new, driven), **numbers, stays=stays, look_paths=np.r_[row['look_paths'], new.path[None]],
                           look_numbers=np.r_[row['look_numbers'], numbers.get('numbers', row['numbers'])[None]], look_seconds=np.r_[row['look_seconds'], seconds])
                save(part, row)
        row['seconds'] = row['look_seconds'].sum()
    save(file, row)
    part.unlink(missing_ok=True)
    print(f"done {name} {seed}{tag}: "+(f"{len(row['look_paths'])} looks, {row['seconds']:.0f} s" if wrong or r.keys else 'camera is right, taken over'))


def save(file, row):
    new = file.with_suffix('.tmp.npz')
    np.savez(new, **row)
    new.replace(file)


if __name__ == '__main__':
    main(*sys.argv[1:])
