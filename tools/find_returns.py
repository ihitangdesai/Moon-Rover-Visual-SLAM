"""Stage 2 of GLOBAL_BA_PLAN.md: loops with the one rule and with today's rules, on drives of tools.record_drives.

  python -m tools.find_returns ahead OUT DRIVES NAME SEED PART PARTS [test]   measures most matches ahead, for a part of the
                                                                       key photos. test: only what the matcher is tested with
  python -m tools.find_returns run OUT DRIVES NAME SEED one|today      one key photo after the other. Never opens a true path

DRIVES/NAME_SEED.npz holds the path. Both rules get the same path and the same matches, which OUT/matches keeps. So every
command resumes. Writes OUT/loops/one_NAME_SEED.npz: the loops, which of them count, the path before and after them, and every try.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from tools.loop_kitti import LEVEL
from tools.lunar_score import published_mount
from tools.record_drives import LABS, RESULTS, Route
from visual_slam.drift import LUNAR, DriftModel
from visual_slam.drive_record import unit
from visual_slam.loop_layer import LoopLayer, Rules
from visual_slam.loop_rule import OneRuleLayer


class Matches:
    """Matches of one drive and seed. Each pair is measured once and kept on disk."""

    def __init__(self, folder, make):
        """make: returns the matcher. Called at the first pair that is not on disk."""
        self.folder, self.make, self.matcher, self.log, self.have, self.new = Path(folder), make, None, None, {}, 0
        for file in sorted(self.folder.glob('*.jsonl')):
            for line in file.read_text().split('\n')[:-1]:  # what follows the last line break was cut off by an interruption
                new, old, T, points, refined = json.loads(line)
                self.have[new, old] = None if T is None else (np.array(T), points, refined)

    def __call__(self, old, new, *_):
        old, new = int(old), int(new)
        if (new, old) not in self.have:
            if self.matcher is None:
                self.folder.mkdir(parents=True, exist_ok=True)
                self.matcher, self.log = self.make(), (self.folder/f'{time.time_ns()}_{os.getpid()}.jsonl').open('x')
            got = self.matcher(old, new, None, None, None)
            self.have[new, old] = got = None if got is None else (np.array(got[0]), int(got[1]), bool(got[2]))
            self.log.write(json.dumps([new, old, *((None, 0, False) if got is None else (got[0].tolist(), *got[1:]))])+'\n')
            self.log.flush()
            self.new += 1
        return self.have[new, old]


def matches(out, r, seed):
    from tools.loop_drive import Matcher
    return Matches(Path(out)/'matches'/f'{r.name}_{seed}',
                   lambda: Matcher(r.features, seed, shape=r.photo(0)[0].shape, most=120, cameras=r.cameras))


def ground(out, r, seed):
    """Up to about 400 of the points (m) that every key photo sees."""
    file = Path(out)/'points'/f'{r.name}_{seed}.npz'
    if not file.exists():
        some = []
        for k in range(r.count):
            with np.load(r.features(k)) as z:
                some.append(LoopLayer._few(z[f'p{seed}']/1000).astype(np.float32))
        file.parent.mkdir(parents=True, exist_ok=True)
        new = file.with_suffix(f'.{os.getpid()}.tmp.npz')
        np.savez(new, points=np.concatenate(some), count=[len(x) for x in some])
        try:
            new.replace(file)
        except FileNotFoundError:  # E: refuses this if another part puts the same file there at the same moment
            file = file if file.exists() else new
    with np.load(file) as z:
        return np.split(z['points'].astype(float), np.cumsum(z['count'])[:-1])


def level(r, path):
    """The path in a world whose z axis is vertical, as the loop layer needs it."""
    if r.route in LABS:
        from tools.moon_lab import camera_on_rover
        return camera_on_rover() @ path
    return (LEVEL if r.road else published_mount()) @ path


def make_layer(rule, r, measure, size):
    """size: width, height. The drift model of today spreads corrections along the path for both rules."""
    if r.road:
        models = json.loads((RESULTS/'loop_closure_v1/stage3a/drift.json').read_text())  # each learnt on other roads. That for KITTI 00 on all of them
        model = models.get(r.name.removesuffix('_rule')[-2:], models['00'])['model']
        drift, today = DriftModel(**{k: tuple(v) if isinstance(v, list) else v for k, v in model.items()}), Rules(cap=np.inf, tile=np.inf, driven=100.)
    else:
        drift, today = LUNAR, Rules()
    if rule == 'one':
        return OneRuleLayer(drift, measure, r.camera[0], size)
    if rule != 'today':
        raise SystemExit(f'Unknown rule {rule}')
    return LoopLayer(drift, measure, r.camera[0], size, today)


def wanted(layers, P, points, photos):
    """Pairs that the rules will ask for on the path without loops: (new, old). layers: {rule: layer}."""
    for k in photos:
        for rule, layer in layers.items():
            layer.input = layer.path = list(P[:k+1])
            layer.points = points[:k+1]
            if rule == 'one':
                old = layer._back(layer.rules.test[k % len(layer.rules.test)])
                if old is not None:
                    yield k, old
            for old in layer.shortlist(layer.limits(layer.drift.worst(layer.path))):
                yield k, old


def ahead(out, drives, name, seed, part, parts, only=''):
    """On repeating ground the one rule looks elsewhere as soon as it knows that, so there only its test is done ahead."""
    r, seed, part, parts = Route(name), int(seed), int(part), int(parts)
    P, points, measure = level(r, load(drives, name, seed)), ground(out, r, seed), matches(out, r, seed)
    size = r.photo(0)[0].shape[::-1]
    layers = {rule: make_layer(rule, r, None, size) for rule in ('one', 'today')}
    if only or not r.road:
        layers['one'].repeat = 0.
        del layers['today']
    for new, old in wanted(layers, P, points, range(r.count*part//parts, r.count*(part+1)//parts)):
        measure(old, new)
    print('done', name, seed, part, parts, 'measured', measure.new, flush=True)


def load(drives, name, seed, what='path'):
    with np.load(Path(drives)/f'{name}_{seed}.npz') as z:
        if 'lost' in z.files and int(z['lost']):
            raise SystemExit(f'{name} seed {seed} lost its path')
        return z[what] if what in z.files else np.zeros(0)


def search(layer, P, points, allowed=None, say=None, ground=()):
    """Gives the layer one key photo after the other. ground: its distance in every key photo. In the pipeline three newer ones are known by then."""
    rules = layer.rules
    for k in range(len(P)):
        if len(ground):
            layer.rules = rules.sized(unit(ground[:k+4]))
        layer.add(P[max(k-1, 0):k+1], points[k], search=allowed is None or bool(allowed[k]))
        if say and k % 500 == 0:
            say(k)
    return layer


def run(out, drives, name, seed, rule):
    r, seed, file = Route(name), int(seed), Path(out)/'loops'/f'{rule}_{name}_{int(seed)}.npz'
    if file.exists():
        print('already complete', rule, name, seed)
        return
    path, measure, start = load(drives, name, seed), matches(out, r, seed), time.time()
    layer = make_layer(rule, r, measure, r.photo(0)[0].shape[::-1])
    search(layer, level(r, path), ground(out, r, seed), r.allowed if r.photos else None,
           lambda k: print(rule, name, seed, k, 'tried', len(layer.log), 'loops', len(layer.loops), 'measured', measure.new, f'{time.time()-start:.0f} s', flush=True),
           load(drives, name, seed, 'ground') if rule == 'one' else ())
    file.parent.mkdir(parents=True, exist_ok=True)
    points, counted = {(n['new'], n['old']): n['points'] for n in layer.log if n['passed']}, {x[:2] for x in layer.counted()}
    firmly = dict(zip([x[:2] for x in layer.counted()], layer.firmness(r.camera))) if rule == 'one' else {}
    firmly = {k: A for k, A in firmly.items() if A is not None}
    new = file.with_suffix('.tmp.npz')
    np.savez(new, before=layer.input, after=layer.path, pairs=np.array([x[:2] for x in layer.loops], int).reshape(-1, 2),
             motions=np.array([x[2] for x in layer.loops]).reshape(-1, 4, 4), count=np.array([points[x[:2]] for x in layer.loops], int),
             counts=np.array([x[:2] in counted for x in layer.loops], bool), firm=np.array([firmly.get(x[:2], np.zeros((6, 6))) for x in layer.loops]).reshape(-1, 6, 6),
             log=json.dumps(layer.log), repeat=getattr(layer, 'repeat', np.nan))
    new.replace(file)
    print('done', rule, name, seed, 'tried', len(layer.log), 'loops', len(layer.loops), 'measured', measure.new, f'{time.time()-start:.0f} s')


if __name__ == '__main__':
    cv.setNumThreads(1)
    dict(ahead=ahead, run=run)[sys.argv[1]](*sys.argv[2:])
