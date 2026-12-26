"""Loop closure inside KeyframeStereoVO: keeps each keyframe on disk, matches old ones again and corrects the path.

The acceptance rules and the correction are in loop_layer.py. See LOOP_CLOSURE_PLAN.md, stage 4.
"""
import importlib.util
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from visual_slam.loop_layer import LoopLayer, Rules

FURTHEST = 30000.  # mm between two matched cameras. The distance rule of the loop layer is far stricter.


def pack(keys):
    return np.array([(*k.pt, k.size, k.angle, k.response) for k in keys], np.float32).reshape(-1, 5), \
        np.array([k.octave for k in keys], np.int32)


def unpack(a, octave):
    return [cv.KeyPoint(x, y, s, g, r, int(o)) for (x, y, s, g, r), o in zip(a.tolist(), octave)]


def save(file, features, stereo):
    """features: left and right keypoints and descriptors. stereo: {seed: (matches, (points in mm, matches))}."""
    data = {}
    for side, (keys, desc) in zip('lr', features):
        small = desc.astype(np.uint8)
        if not np.array_equal(small, desc):
            raise ValueError('Descriptors are not whole numbers from 0 to 255')
        data[side+'k'], data[side+'o'] = pack(keys)
        data[side+'d'] = small
    for seed, (matches, (points, _)) in stereo.items():
        data[f'm{seed}'] = np.array(matches, np.int32).reshape(-1, 2)
        data[f'p{seed}'] = np.array(points, float).reshape(-1, 3)
    new = file.with_suffix('.tmp.npz')
    np.savez(new, **data)
    new.replace(file)


class LoopCloser:
    """drift: a DriftModel. start: pose of the first camera on a level rover, metres, world z vertical. folder: for the keyframes.
    layer: the class that decides about loops, LoopLayer or one of its kind."""

    def __init__(self, vo, drift, start, folder, rules=Rules(), keep=120, layer=LoopLayer):
        if importlib.util.find_spec('gtsam') is None:  # otherwise the run would only fail at its first loop
            raise ImportError('Loop closure needs GTSAM: pip install gtsam')
        self.vo, self.drift, self.start, self.folder, self.rules, self.keep = vo, drift, np.array(start, float), Path(folder), rules, keep
        self.folder.mkdir(parents=True, exist_ok=True)
        self.kind = layer
        self.ids, self.near, self.layer, self.shape = [], {}, None, None
        self.active = True  # False after a loss: what comes later has no known relation to the path so far

    @property
    def path(self):
        """Corrected camera poses of all keyframes in ids, in the world of start."""
        return np.array(self.layer.path if self.layer else []).reshape(-1, 4, 4)

    @property
    def closed(self):
        """Accepted loops as (newer frame id, older frame id)."""
        return [(self.ids[new], self.ids[old]) for new, old, *_ in self.layer.loops] if self.layer else []

    def add(self, window, now):
        """window: keyframes of the local map, now being the last. Some may be unknown here, after a fallback to an ordinary frame."""
        if not self.active:
            return
        known = [f for f in window if f is not now and f['id'] in self.ids[-self.vo.window:]]
        self.store(now)
        if [f['id'] for f in known] != self.ids[-1-len(known):-1]:
            raise RuntimeError('The window does not follow the keyframes seen so far')
        self.layer.add([self.start @ f['camera'] for f in known+[now]], np.array(now['points'][0], float).reshape(-1, 3)/1000)

    def store(self, now):
        """Keeps what a later match with keyframe now needs."""
        if self.layer is None:
            self._begin(now['images'][0].shape)
        save(self.file(now['id']), now['features'], {self.vo.seed: (now['matches'], now['points'])})
        self.ids.append(now['id'])

    def corrected(self, camera):
        """Corrected pose of the newest frame, from its pose without loops."""
        if not self.active or self.layer is None:
            return None
        return self.layer.path[-1] @ np.linalg.inv(self.layer.input[-1]) @ self.start @ camera

    def file(self, frame_id):
        return self.folder/f'{frame_id:06}.npz'

    def _begin(self, shape):
        self.shape = tuple(int(x) for x in shape[:2])  # colour photos have a third size
        self.layer = self.kind(self.drift, self._measure, self.vo.core.camera[0], self.shape[::-1], self.rules)

    def _frame(self, k):
        """A stored keyframe with what matching needs: all left features, and the right pixels that have a match."""
        if k not in self.near:
            while len(self.near) >= self.keep:  # the oldest go first
                del self.near[next(iter(self.near))]
            with np.load(self.file(self.ids[k])) as z:
                m, p = z[f'm{self.vo.seed}'], z[f'p{self.vo.seed}']
                left = unpack(z['lk'], z['lo']), z['ld']
                right = unpack(z['rk'][m[:, 1]], z['ro'][m[:, 1]]), np.broadcast_to(np.uint8(0), (len(m), 128))
            pairs = list(zip(m[:, 0].tolist(), range(len(m))))
            blank = np.broadcast_to(np.uint8(0), self.shape)
            self.near[k] = dict(images=(blank, blank), features=[left, right], matches=pairs, points=(list(p), pairs))
        return self.near[k]

    def _measure(self, old, new, *_):
        a, b = dict(self._frame(old), id=0, time=0), dict(self._frame(new), id=1, time=1)
        core = self.vo.core
        with self.vo.side_matches(FURTHEST):
            T, support, _ = self.vo._motion(a, b, core.temporal(a['features'][0], b['features'][0], self.vo.seed))
            return None if T is None else (T, len(core.used), bool(support['refined']))

    def state(self):
        """What restore needs, besides the folder. Plain arrays and text."""
        s, split = self.layer, lambda x: (np.array([q[:2] for q in x], int).reshape(-1, 2), np.array([q[2] for q in x], float).reshape(-1, 4, 4))
        (pairs, motions), (waiting, asked) = split(s.loops), split(s.waiting)
        return dict(ids=np.array(self.ids), shape=np.array(self.shape), active=np.array(self.active), input=np.array(s.input), path=np.array(s.path),
                    pairs=pairs, motions=motions, waiting=waiting, asked=asked, log=np.array(json.dumps(s.log)))

    def restore(self, state):
        if self.ids:
            raise ValueError('Restore needs a new instance')
        self._begin(state['shape'])
        self.ids, self.active, s = [int(i) for i in state['ids']], bool(state['active']), self.layer
        join = lambda pairs, motions: [(int(n), int(o), np.array(M)) for (n, o), M in zip(pairs, motions)]
        points = []
        for i in self.ids[:len(state['input'])]:  # a keyframe may be stored before the layer gets it
            with np.load(self.file(i)) as z:
                points.append(z[f'p{self.vo.seed}']/1000)
        s.resume(state['input'], state['path'], points, join(state['pairs'], state['motions']),
                 join(state['waiting'], state['asked']), json.loads(str(state['log'])))
