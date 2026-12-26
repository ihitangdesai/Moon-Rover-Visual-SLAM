"""The whole drive inside KeyframeStereoVO: keeps what the ground patches saw, finds places seen before, and weighs all of it at once.

Off by default. See GLOBAL_BA_PLAN.md. What push() gives out never changes. Loops are looked for once the window has left a
keyframe alone, so four keyframes late, on the path with false steps mended. finish() returns the better path afterwards. If it
can have the photos again, it looks at the whole drive once more: see second_look.py.
"""
import pickle

import numpy as np

from visual_slam.drift import LUNAR
from visual_slam.drive_record import DriveRecord, unit
from visual_slam.key_photos import at_photos, from_last, taking_part
from visual_slam.loop_closer import LoopCloser
from visual_slam.loop_rule import OneRule, OneRuleLayer
from visual_slam.second_look import again
from visual_slam.whole_drive import Weights, WholeDrive

NONE = np.zeros((0, 2), np.float32)


class Photos:
    """What a further look needs. photos: function that gives the photo pair of a frame id. ids: of the frames that take part. pixels: {number in ids:
    left pixels where ASIFT's motions from it and to it had points}."""

    def __init__(self, photos, ids, pixels):
        self.photos, self.ids, self.pixels = photos, ids, pixels

    def photo(self, k):
        return self.photos(self.ids[k])

    def points(self, k):
        return self.pixels.get(k, NONE)


class DriveCloser:
    """start: pose of the first camera on a level rover, metres, world z vertical. folder: for the keyframes. workers: processes
    for the solution. temporary: folder for the patches while several processes work, best in memory."""

    def __init__(self, vo, start, folder, drift=LUNAR, rules=OneRule(), weights=Weights(), workers=1, temporary=None):
        self.vo, self.weights, self.workers, self.temporary = vo, weights, workers, temporary
        self.loops, self.record = LoopCloser(vo, drift, start, folder, rules, layer=OneRuleLayer), DriveRecord(vo.core.camera)
        self.points = {}  # of the keyframes that the window may still move, by number
        self.used = []  # for each keyframe the pixels of ASIFT's motion to it, in the left photo of the one before and in its own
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

    def add(self, now, used=np.zeros((0, 8))):
        """now: the newest keyframe, which the window has just taken in. used: pixels of the motion to it from the one before."""
        if not self.active:
            return
        self.loops.store(now)
        self.used.append((used[:, :2].astype(np.float32), used[:, 4:6].astype(np.float32)))
        self.points[len(self.loops.ids)-1] = (np.array(now['points'][0], float).reshape(-1, 3)/1000).astype(np.float32)  # rounded last, as OneRuleLayer does
        self.record.add(self.vo.relief, now['images'])
        self._search()

    def frame(self, frame_id, motion):
        """An ordinary frame. motion: from its camera to the newest keyframe's. It is kept to the last bit, because a further look looks for every
        patch from there, and rounds: a tiny difference can change what it finds."""
        if self.active:
            self.between.append((frame_id, len(self.loops.ids)-1, motion))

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

    def finish(self, photos=None, say=None):
        """At the end of the drive. Returns {frame id: camera pose in the world of start} for all frames up to a loss.

        photos: function that gives the photo pair of a frame id once more. Then the drive is looked at again until its path stays, which is more
        accurate, but takes far longer. With the rule for keyframes all photos take part, else the keyframes, and only if the camera's file is wrong.
        With several workers it is sent to other processes, so it must be picklable. say: gets a line of text now and then.
        """
        self.close()
        camera, weights, layer = self.vo.core.camera, self.weights.sized(unit(self.record.ground)), self.loops.layer
        loops = [(*x[:3], held) for x, held in zip(layer.counted(), layer.firmness(camera))]
        ids, motions = zip(*sorted([(i, np.eye(4)) for i in self.loops.ids]+[(i, M) for i, _, M in self.between], key=lambda x: x[0]))
        ids, motions = np.array(ids), np.array(motions)
        keys, path, bent, rule = np.searchsorted(ids, self.loops.ids), np.array(self.record.path), None, self.vo.choose
        if len(keys) > 1:  # a camera that hardly moved has a single keyframe, and nothing to weigh
            with WholeDrive(self.record.arrays(), path, camera, weights, self.workers, self.temporary, say) as whole:
                self.solved, plain, _ = whole.checked(loops)
            path, bent = self.solved.path, None if self.solved is plain else self.solved.bent
        path = at_photos(path, keys, motions)
        if photos and len(keys) > 1 and (rule or bent is not None):
            some = taking_part(keys, len(ids)) if rule else keys
            place, since = np.searchsorted(some, keys), from_last(motions, some)
            pixels = {k: np.concatenate([own, *(self.used[n+1][:1] if n+1 < len(keys) else ())]) for n, (k, (_, own)) in enumerate(zip(place.tolist(), self.used))}
            source, loops = Photos(photos, ids[some].tolist(), pixels), [(place[a], place[b], *x) for a, b, *x in loops]
            for self.solved, _ in again(path[some], bent, camera, source, loops, self.vo.seed, False, weights, self.workers, self.temporary, say,
                                        **dict(keys=place) if rule else {}):
                pass
            path = at_photos(self.solved.path, some, since)
        return {i: self.start @ P for i, P in zip(ids.tolist(), path)}

    def state(self):
        """What restore needs, besides the folder."""
        layer = self.loops.layer
        own = dict(record=self.record, points=self.points, used=self.used, between=self.between, repeat=layer.repeat, mistakes=layer.mistakes, right=layer.right, active=self.active)
        return dict(self.loops.state(), own=np.frombuffer(pickle.dumps(own, protocol=5), np.uint8))

    def restore(self, state):
        """state: from state(), of a run on this computer. It is unpickled, so never take one from somewhere else."""
        own = pickle.loads(state['own'].tobytes())
        self.loops.restore({k: v for k, v in state.items() if k != 'own'})
        self.record, self.points, self.used, self.between, self.active = (own[k] for k in ('record', 'points', 'used', 'between', 'active'))
        for name in ('repeat', 'mistakes', 'right'):
            setattr(self.loops.layer, name, own[name])
