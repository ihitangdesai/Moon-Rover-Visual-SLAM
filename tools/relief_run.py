"""Stage 1b of DRIFT_PLAN.md: whole drives with relief patches and far landmarks (visual_slam/relief.py), without loops.

  python -m tools.relief_run motions OUT Moon_2 FIRST LAST          ASIFT's motions to key photos FIRST..LAST, five seeds, from saved features
  python -m tools.relief_run path OUT Moon_2 SEED [live]            the path of the new method. Never opens a true path
  python -m tools.relief_run report OUT used|final                  opens the true paths and judges the marks
  python -m tools.relief_run freeze OUT                             opens Moon_6 and Moon_7, if the used routes passed
  python -m tools.relief_run check OUT RUN                          RUN of tools.window_run with relief: is it the same path?

The same commands resume. Moon_6 and Moon_7 are refused before the freeze, and if the code changed after it.
"""
import hashlib
import json
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from tools.kitti_dataset import KittiDataset
from tools.live_view import KITTI, LUSNAR, LiveView, true_path
from tools.loop_features import SEEDS, estimator, load
from tools.lunar_run import CENTRED
from tools.rotation_sources import chain
from tools.stream_replay import quiet
from visual_slam.relief import ReliefWindow, corners, prepare
from visual_slam.stereo_motion import triangulate

RESULTS, STEP = Path('/mnt/e/LuSNAR_results'), 5  # on the Moon every fifth photo is a key photo
MOON, OTHER, ROAD, FINAL = ('Moon_1', 'Moon_2', 'Moon_3', 'Moon_4'), ('Moon_5',), ('KITTI_05', 'KITTI_06'), ('Moon_6', 'Moon_7')
KEEP = 200  # key photos between two saved states
DECIDE = 'drift_arms', 'kitti_dataset', 'loop_features', 'lunar_run', 'relief_run', 'tilt_record'  # tools with cameras, settings, seeds and features


def code():
    """Fingerprint of everything that decides the new path."""
    root = Path(__file__).resolve().parents[1]
    files = sorted((root/'visual_slam').glob('*.py'))+[root/'tools'/f'{n}.py' for n in DECIDE]
    return hashlib.sha256(b''.join(f.read_bytes() for f in files)).hexdigest()


def same_code(file, z, made):
    """Stops at a motion file of other code. It is never replaced, because it may belong to a finished study."""
    if 'code' not in z.files or str(z['code']) != made:
        raise SystemExit(f'{file} was made by other code. Use a new OUT folder')


def allowed(out, name):
    if name in MOON+OTHER+ROAD:
        return
    file = Path(out)/'frozen.json'
    found = json.loads(file.read_text()) if file.exists() else {}
    if name not in FINAL or name not in found.get('opens', []):
        raise SystemExit(f'{name} may not be opened')
    if found['code'] != code():
        raise SystemExit('The code changed after the freeze')


def read(file, tries=30):
    """A grey photo. While the computer is short of memory, Linux cannot read from a Windows disk, so it is tried again for half a minute. np.fromfile
    would not tell, and cv.imread asks for small pieces, which is 6 times slower there."""
    for left in reversed(range(tries)):
        try:
            data = Path(file).read_bytes()
            break
        except OSError as problem:
            if not left or isinstance(problem, FileNotFoundError):
                raise
            time.sleep(1)
    photo = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE) if data else None
    if photo is None:
        raise ValueError(f'{file} is not a whole photo')
    return photo


class Route:
    """Key photos of one drive and what is stored about them."""

    def __init__(self, out, name):
        allowed(out, name)
        self.out = Path(out)
        self.open(name)

    def open(self, name):
        """Photos, times and cameras."""
        self.name, self.road = name, name.startswith('KITTI')
        if self.road:
            d = KittiDataset(KITTI, name[-2:])
            self.files = [d.frame(i) for i in range(len(d.times))]
            self.files = [(f.left, f.right) for f in self.files]
            self.times, self.cameras = d.times, (d.left_camera, d.right_camera)
        else:
            root = LUSNAR/name
            names = sorted(p.name for p in (root/'image0/color').glob('*.png'))[::STEP]
            self.files = [tuple(root/k/'color'/n for k in ('image0', 'image1')) for n in names]
            self.times = [int(n[:-4]) for n in names]
            self.cameras = CENTRED
        left, right = self.cameras
        self.camera = float(left['H'][0]), (float(left['H'][2]), float(left['V'][2])), float(right['C'][0]/1000)
        self.count = len(self.files)

    def photo(self, k):
        return [read(f) for f in self.files[k]]

    def features(self, k):
        """File with ASIFT's features of a key photo, saved for the loop closure study, stage 1 or the final test."""
        if self.name in MOON:
            from tools.drift_arms import features
            return features(RESULTS/'less_drift_v1/stage1', self.name, k)
        folder = (RESULTS/'loop_closure_v1/stage2/features'/self.name[-2:] if self.road else
                  RESULTS/'loop_closure_v1/stage3b/features'/self.name if self.name in OTHER else self.out/'features'/self.name)
        return folder/f'{k:06}.npz'

    def motion(self, k):
        return self.out/'motions'/self.name/f'{k:06}.npz'

    def present(self, seed):
        """The present method's path, each pose as given when its photo arrived."""
        if self.name in MOON:
            with np.load(RESULTS/'less_drift_v1/stage1'/f'paths_{self.name}.npz') as z:
                return z[f'now_{seed}']
        file = (RESULTS/'loop_closure_v1/stage2/paths'/f'{self.name[-2:]}_{seed}'/'windows.jsonl' if self.road else
                (RESULTS/'loop_closure_v1/stage3b' if self.name in OTHER else self.out)/'paths'/f'{self.name}_{seed}.jsonl')
        rows = [json.loads(x) for x in file.read_text().splitlines()]
        return None if rows[-1]['state'] == 'LOST' else np.array([r['window'][-1] for r in rows])

    def truth(self):
        from tools.recordings import photo_poses
        return true_path(self.name)[1] if self.road else photo_poses(self.name)[::STEP]


def motions(out, name, first, last):
    """ASIFT's motion from every key photo to the last one, as in the pipeline, and the pixels it used."""
    find_motions(Route(out, name), first, last)


def find_motions(r, first, last, choose=False):
    """choose: the rule of key_photos.py picked the key photos."""
    made, todo = code(), []
    for k in range(max(int(first), 1), min(int(last), r.count-1)+1):
        if r.motion(k).exists():
            with np.load(r.motion(k)) as z:
                same_code(r.motion(k), z, made)
        else:
            todo.append(k)
    for k in todo:
        r.motion(k).parent.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(1)
    vo = estimator(2, r.cameras, every=1, **(dict(relief=True, choose=True) if choose else {}))
    core, blank = vo.core, [np.broadcast_to(np.uint8(0), r.photo(0)[0].shape)]*2

    @lru_cache(2)
    def ready(k):
        features, stereo = load(r.features(k))
        found = {}
        for s, (matches, points) in stereo.items():
            if not r.road:  # saved with the centre at 512
                points = quiet(core.triangulate_stereo_points, features[0][0], features[1][0], matches)
            found[s] = dict(id=k, time=r.times[k], images=blank, features=features, matches=points[1], points=points)
        return found
    for k in todo:
        data = {}
        for s in SEEDS:
            source, now = ready(k-1)[s], ready(k)[s]
            core.seed = s
            T, support, reason = quiet(vo._motion, source, now, quiet(core.temporal, source['features'][0], now['features'][0], s))
            if T is not None:
                data[f'T{s}'], data[f'used{s}'], data[f'refined{s}'] = T, core.used.astype(np.float32), support['refined']
            else:
                data[f'lost{s}'] = str(reason)
        new = r.motion(k).with_suffix('.tmp.npz')
        np.savez(new, code=made, **data)
        new.replace(r.motion(k))
    vo.close()
    print('done', r.name, first, last)


class Shown:
    """Shows the patches found in the newest photos on the live page, in place of ASIFT's features."""

    def __init__(self, r, first):
        size, pitch = r.photo(0)[0].shape[::-1], 0 if r.road else 20
        self.r, self.vo, self.seen = r, SimpleNamespace(previous=None), {}
        self.keys = getattr(r, 'keys', None)
        self.view = LiveView(self.vo, self.seen, 'Final_test' if getattr(r, 'last', False) else getattr(r, 'route', r.name) if self.keys else r.name, first, r.count-1, size, r.camera[0], r.camera[2], pitch,
                             note='relief patches')

    def frame(self, k, pair, relief, given, seconds):
        q, before = np.zeros((0, 4)), None
        if k:
            old = relief.keyframes[k-1]
            q, found = old.seen[1]
            q, before = q[found], old.seen[0][0][found]
        if not len(q):  # the first photo: its corners, with the disparity of the ground there
            at = corners(relief.view.light, relief.view.found)
            q, before = np.c_[at, at-np.c_[relief.view.disparity[at[:, 1], at[:, 0]], np.zeros(len(at))]], None
        keys = [([cv.KeyPoint(float(x), float(y), 1.) for x, y in q[:, c:c+2]], None) for c in (0, 2)]
        self.vo.previous = dict(features=keys, points=(1000*triangulate(q, *self.r.camera), [(i, i) for i in range(len(q))]))
        self.seen.clear()
        if before is not None:
            flow = np.c_[before[:, :2], q[:, :2]].astype(np.float32)
            self.seen.update(temporal=flow, motion=flow, inlier=np.ones(len(q), bool))
        self.view.frame(SimpleNamespace(
            frame_id=self.keys[k] if self.keys else k*(1 if self.r.road else STEP), timestamp_ns=self.r.times[k], state='TRACKING' if k else 'INITIAL', reason=None,
            method='relief patches', increment=np.linalg.inv(given[-2]) @ given[-1] if k else None, inliers=len(q), residual_px=None,
            latency_s=seconds, stages={}), pair)


def path(out, name, seed, live=''):
    r, seed = Route(out, name), int(seed)
    file = r.out/'new'/f'{name}_{seed}.npz'
    if file.exists():
        print('already complete', name, seed)
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(1)
    drive(r, file, seed, live)
    print('done', name, seed)


def drive(r, file, seed, live=''):
    """r: count, camera, photo(k) and motion(k). Saves the pose of every key photo as given on arrival, or where the path was lost."""
    state, lost, made = file.with_suffix('.pkl'), 0, code()
    began, relief, given, seconds = pickle.loads(state.read_bytes()) if state.exists() else (made, ReliefWindow(r.camera, seed), [], [])
    if began != made:
        raise SystemExit(f'{state} was made by other code. Remove it to start again')
    view = Shown(r, len(given)) if live else None

    def ready(k):
        pair, start = r.photo(k), time.perf_counter()
        view = prepare(*pair)
        return pair, view, time.perf_counter()-start
    with ThreadPoolExecutor(1) as early:
        ahead = early.submit(ready, len(given))
        for k in range(len(given), r.count):
            (pair, photos, spent), T, used = ahead.result(), None, None
            if k+1 < r.count:  # prepared while photo k is still in work, but given to the method only in its turn
                ahead = early.submit(ready, k+1)
            if k:
                with np.load(r.motion(k)) as z:
                    same_code(r.motion(k), z, made)
                    T, used = (z[n] if n in z.files else None for n in (f'T{seed}', f'used{seed}'))
                if T is None:
                    lost = k
                    break
            start = time.perf_counter()
            given.append(relief.add(photos, T, used))
            seconds.append(spent+time.perf_counter()-start)
            if view:
                view.frame(k, pair, relief, given, seconds[-1])
            if k % KEEP == 0 and k:
                new = state.with_suffix('.tmp')
                new.write_bytes(pickle.dumps((made, relief, given, seconds), protocol=5))
                new.replace(state)
    if view:
        view.view.close()
    new = file.with_suffix('.tmp.npz')
    np.savez(new, given=np.array(given), final=np.array(relief.poses), notes=np.array(relief.notes, int).reshape(-1, 5), seconds=np.array(seconds), lost=lost, code=made)
    new.replace(file)
    state.unlink(missing_ok=True)


def worse(present, new):
    """Mean error above the present method by more than twice the larger seed deviation."""
    return bool(np.mean(new)-np.mean(present) > 2*max(np.std(present, ddof=1), np.std(new, ddof=1)))


def judge(rows, part):
    """rows: {route: (present, new)}, ATE of every seed, None for a lost path. Returns the marks."""
    lost = [n for n, (_, new) in rows.items() if any(x is None for x in new)]
    marks = dict(no_lost_step=not lost)
    kept = {n: [[x for x in seeds if x is not None] for seeds in v] for n, v in rows.items()}
    kept = {n: v for n, v in kept.items() if min(map(len, v)) > 1}

    def half(names):
        return len(names) and all(n in kept for n in names) and bool(
            np.mean([np.mean(kept[n][1]) for n in names]) <= .5*np.mean([np.mean(kept[n][0]) for n in names]))
    not_worse = lambda names: all(n in kept and not worse(*kept[n]) for n in names)
    if part == 'used':
        marks.update(moon_half=half(MOON), moon_none_worse=not_worse(MOON), moon_5_half=half(OTHER), road_not_worse=not_worse(ROAD))
    else:
        marks.update(moon_half=half(FINAL), moon_none_worse=not_worse(FINAL))
    return marks


def report(out, part):
    from tools.window_score import measure
    out, rows, detail, ready = Path(out), {}, {}, {}
    for name in MOON+OTHER+ROAD if part == 'used' else FINAL:
        r = Route(out, name)
        paths = {}
        for s in SEEDS:
            with np.load(out/'new'/f'{name}_{s}.npz') as z:
                if str(z['code']) != code():
                    raise SystemExit(f'{name} seed {s} was made by other code')
                paths[s] = None if z['lost'] else z['given'], z['notes'], z['seconds']
        ready[name] = r, paths, {s: r.present(s) for s in SEEDS}
    for name, (r, paths, present) in ready.items():  # true paths are opened only here, when the paths of all routes are there
        truth = r.truth()
        old, new = ([None if P is None else measure(P, truth) for P in x] for x in (present.values(), [p[0] for p in paths.values()]))
        rows[name] = [[None if m is None else m['ate'] for m in x] for x in (old, new)]
        notes = np.concatenate([p[1] for p in paths.values()])
        detail[name] = dict(count=r.count, present=old, new=new, near=float(np.median(notes[:, 2])), far=float(np.median(notes[:, 3])),
                            motion_kept=int((notes[:, 0] == 0).sum()), window_kept=int((notes[:, 1] == 0).sum()),
                            seconds=float(np.median(np.concatenate([p[2] for p in paths.values()]))))
        text = lambda x, k: 'LOST' if None in x else f'{np.mean([m[k] for m in x]):.3f} ± {np.std([m[k] for m in x], ddof=1):.3f}'
        a, b = (np.mean([m['ate'] for m in x if m]) for x in (old, new))
        print(f"{name:9} ATE {text(old, 'ate')} -> {text(new, 'ate')} m ({100*(b/a-1):+.0f}%) | end {text(old, 'end')} -> {text(new, 'end')} m | "
              f"turn at end {text(old, 'end_deg')} -> {text(new, 'end_deg')} deg | height {text(old, 'height')} -> {text(new, 'height')} m | "
              + ' '.join(f'{k} {detail[name][k]:g}' for k in ('near', 'far', 'motion_kept', 'window_kept')), flush=True)
    marks = judge(rows, part)
    (out/f'report_{part}.json').write_text(json.dumps(dict(code=code(), marks=marks, routes=detail), indent=1))
    print(marks, 'PASSED' if all(marks.values()) else 'FAILED')


def check(out, run):
    """The pipeline with relief=True against the path of this tool, as motions between key photos. Never opens a true path."""
    rows = [json.loads(x) for x in (Path(run)/'poses.jsonl').read_text().splitlines()]
    note = json.loads((Path(run)/'settings.json').read_text())
    if not note.get('relief') or [r['id'] for r in rows] != list(range(1, len(rows)+1)):
        raise SystemExit(f'{run} has no relief patches, or rows are missing')
    lost = sum(r['state'] != 'TRACKING' for r in rows)
    if lost:
        raise SystemExit(f'{lost} photos are lost')
    with np.load(Path(out)/'new'/f"{note['name']}_{note['seed']}.npz") as z:
        want = z['given']
    got = chain(np.array([r['T'] for r in rows]))[::STEP]
    want, got = (np.linalg.inv(P[:-1]) @ P[1:] for P in (want[:len(got)], got[:len(want)]))
    D = np.linalg.inv(want) @ got
    turn = np.linalg.norm(np.stack([D[:, 2, 1]-D[:, 1, 2], D[:, 0, 2]-D[:, 2, 0], D[:, 1, 0]-D[:, 0, 1]], 1), axis=1)/2
    result = dict(name=note['name'], seed=note['seed'], photos=len(rows)+1, key_photos=len(got)+1, kept=rows[-1]['kept'],
                  max_m=float(np.linalg.norm(D[:, :3, 3], axis=1).max()), max_rad=float(turn.max()))
    result['equal'] = bool(result['max_m'] <= 1e-6 and result['max_rad'] <= 1e-6)
    print(json.dumps(result))
    if not result['equal']:
        raise SystemExit(1)


def freeze(out):
    out, git = Path(out), lambda *a: subprocess.run(['git', *a], capture_output=True, text=True, check=True).stdout.strip()
    found = json.loads((out/'report_used.json').read_text())
    if not all(found['marks'].values()):
        raise SystemExit('The used routes did not pass, so Moon_6 and Moon_7 stay closed')
    if found['code'] != code() or git('status', '--porcelain'):
        raise SystemExit('The code is not the one that was judged, or it is not committed')
    with (out/'frozen.json').open('x') as f:
        f.write(json.dumps(dict(commit=git('rev-parse', 'HEAD'), code=code(), opens=list(FINAL), seeds=list(SEEDS)), indent=1))
    print('frozen, Moon_6 and Moon_7 may be opened once')


if __name__ == '__main__':
    dict(motions=motions, path=path, report=report, freeze=freeze, check=check)[sys.argv[1]](*sys.argv[2:])
