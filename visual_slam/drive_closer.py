"""The whole drive inside KeyframeStereoVO: keeps what the ground patches saw, finds places seen before, and weighs all of it at once.

Off by default. See GLOBAL_BA_PLAN.md. What push() gives out never changes. Loops are looked for once the window has left a
keyframe alone, so four keyframes late, on the path with false steps mended. finish() returns the better path afterwards.
"""
import pickle

import numpy as np

from visual_slam.drift import LUNAR
from visual_slam.drive_record import DriveRecord, unit
from visual_slam.loop_closer import LoopCloser
from visual_slam.loop_rule import OneRule, OneRuleLayer
from visual_slam.whole_drive import Weights, WholeDrive


class DriveCloser:
    """start: pose of the first camera on a level rover, metres, world z vertical. folder: for the keyframes. workers: processes
    for the solution. temporary: folder for the patches while several processes work, best in memory."""

    def __init__(self, vo, start, folder, drift=LUNAR, rules=OneRule(), weights=Weights(), workers=1, temporary=None):
        self.vo, self.weights, self.workers, self.temporary = vo, weights, workers, temporary
        self.loops, self.record = LoopCloser(vo, drift, start, folder, rules, layer=OneRuleLayer), DriveRecord(vo.core.camera)
        self.points = {}  # of the keyframes that the window may still move, by number
        self.between = []  # ordinary frames: frame id, number of the keyframe before, motion from the frame's camera to that keyframe's
        self.active = True  # False after a loss: what comes later has no known relation to the drive so far
        self.solved = None  # the result, after finish()

    @property
    def start(self):
        return self.loops.start

    @property
    def closed(self):
        return self.loops.closed

    @property
    def path(self):
        """Poses with the loops found so far, of all keyframes that the window has left alone."""
        return self.loops.path

    @property
    def ids(self):
        return self.loops.ids[:len(self.path)]

    def add(self, now):
        """now: the newest keyframe, which the window has just taken in."""
        if not self.active:
            return
        self.loops.store(now)
        self.points[len(self.loops.ids)-1] = np.array(now['points'][0], np.float32).reshape(-1, 3)/1000
        self.record.add(self.vo.relief, now['images'])
        self._search()

    def frame(self, frame_id, camera):
        """An ordinary frame. camera: its pose on the window's path."""
        if self.active:
            self.between.append((frame_id, len(self.loops.ids)-1, np.linalg.inv(self.vo.relief.poses[-1]) @ camera))

    def _search(self):
        """Gives the loop layer the keyframes whose pose is settled by now."""
        path, layer = self.record.path, self.loops.layer
        layer.rules = self.loops.rules.sized(unit(self.record.ground))
        for k in range(len(layer.input), min(len(path), len(self.loops.ids))):
            layer.add([self.start @ P for P in path[max(k-1, 0):k+1]], self.points.pop(k))

    def corrected(self, camera):
        """The newest frame's pose with the loops found so far. camera: its pose on the window's path."""
        layer = self.loops.layer
        if not self.active or layer is None or not layer.path:
            return None
        k = len(layer.path)-1
        return layer.path[k] @ np.linalg.inv(self.vo.relief.poses[k]) @ camera

    def close(self):
        """The drive ends here, or its path is lost. The newest keyframes will not move any more."""
        if self.active:
            self.record.finish(self.vo.relief)
            self._search()
            self.active = False

    def finish(self):
        """At the end of the drive. Returns {frame id: camera pose in the world of start} for all frames up to a loss."""
        self.close()
        weights = self.weights.sized(unit(self.record.ground))
        with WholeDrive(self.record.arrays(), self.record.path, self.vo.core.camera, weights, self.workers, self.temporary) as whole:
            layer = self.loops.layer
            self.solved, *_ = whole.checked([(*x[:3], held) for x, held in zip(layer.counted(), layer.firmness(self.vo.core.camera))])
        keys = {i: self.start @ P for i, P in zip(self.loops.ids, self.solved.path)}
        return dict(sorted({**{i: self.start @ self.solved.path[k] @ M for i, k, M in self.between}, **keys}.items()))

    def state(self):
        """What restore needs, besides the folder."""
        layer = self.loops.layer
        own = dict(record=self.record, points=self.points, between=self.between, repeat=layer.repeat, mistakes=layer.mistakes, right=layer.right, active=self.active)
        return dict(self.loops.state(), own=np.frombuffer(pickle.dumps(own, protocol=5), np.uint8))

    def restore(self, state):
        """state: from state(), of a run on this computer. It is unpickled, so never take one from somewhere else."""
        own = pickle.loads(state['own'].tobytes())
        self.loops.restore({k: v for k, v in state.items() if k != 'own'})
        self.record, self.points, self.between, self.active = (own[k] for k in ('record', 'points', 'between', 'active'))
        for name in ('repeat', 'mistakes', 'right'):
            setattr(self.loops.layer, name, own[name])
