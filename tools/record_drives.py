"""Drives recorded routes with relief patches, as built in, and keeps what was measured. For the stages of GLOBAL_BA_PLAN.md.

  python -m tools.record_drives OUT KITTI_06 SEED [live]      the same command goes on after an interruption
  python -m tools.record_drives features Moon_2_lens FIRST LAST   ASIFT's features and stereo matches of bent photos
  python -m tools.record_drives motions Back_0 FIRST LAST     ASIFT's motions, from saved features. Only for the kinds below
  python -m tools.record_drives choose KITTI_06_rule          the key photos that the rule of key_photos.py picks among all photos
  python -m tools.record_drives grey Lab_rule GROUP           grey copy of 400 photo pairs of a laboratory recording, see moon_lab.py
  python -m tools.record_drives open                          ONLY after Hitang's yes to these drives: opens both for the final test of this code
  python -m tools.record_drives check                         after that: can everything about them be read? It says how much is there, not what
  python -m tools.record_drives reopen "WHY"                  after an error of the reader or the judge, the only files that may be repaired then

Back_0 to Back_5 are the drives of the loop closure study, stage 1b: 200 m out over every fifth photo of a Moon route, and
back over other photos. Moon_2_turned and Moon_2_lens are Moon_2 seen by a camera that differs from its calibration file:
the right camera turned by .1 degree, or both lenses bent by 2 px at the edge of the photo. For all others ASIFT's motions
come from the earlier studies. KITTI_06_rule is KITTI_06 with the key photos of the rule, and Lab_rule the practice drive in
the Moon laboratory. KITTI_07 and Lab_2, another drive there, are for the final test. They stay closed until they are opened
together, and are refused again if any code changes after that. No true path is opened, but by check, which only counts its
poses. Writes OUT/drives/KITTI_06_SEED.npz: the pose of every key photo as given on arrival (given) and at the end (final), the path with false steps mended (path), and where all
patches were seen (see DriveRecord.arrays).
"""
import hashlib
import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from tools import relief_run
from tools.live_view import LUSNAR
from visual_slam.drive_record import DriveRecord
from visual_slam.key_photos import ENOUGH, SURE, Follower
from visual_slam.relief import ReliefWindow, prepare

RESULTS = Path('/mnt/e/LuSNAR_results')
OWN, EARLIER, BENT = RESULTS/'global_ba_v1/out/motions', RESULTS/'less_drift_v1/working/out/motions', RESULTS/'global_ba_v1/out/features'
USED = 'KITTI_00', 'KITTI_05', 'KITTI_06', 'Moon_1', 'Moon_2', 'Moon_3', 'Moon_4', 'Moon_5'
BACK = tuple(f'Back_{k}' for k in range(6))
PLANTED = 'turned', 'lens'
WRONG = tuple(f'Moon_{k}_{kind}' for k in (2, 3, 4, 5) for kind in PLANTED)
TURNED, EDGE = .1, 2.  # degrees, px
RULE, LAB = '_rule', 'Lab'
CHOSEN = tuple(n+RULE for n in USED+(LAB,))
PICKED = RESULTS/'global_ba_v1/stage5/picked'  # key photos of the rule, with their features and motions
FINAL, LAST = ('KITTI_07', 'Lab_2'), RESULTS/'global_ba_v1/stage6'  # the final test, and where everything about it goes
LABS = {LAB: (Path('/mnt/e/LunaPolaris/sequence_01/sequence_01.db3'), RESULTS/'global_ba_v1/stage5/moon_lab/index.npz'),
        'Lab_2': (Path('/mnt/e/LunaPolaris/sequence_02_CLOSED_until_stage_6/sequence_02.db3'), LAST/'moon_lab/index.npz')}  # recording, and list of its photos
OPENED, MAY_CHANGE = 'opened.json', ('tools/moon_lab.py', 'tools/global_ba_report.py')  # reader and judge
KEEP = 400  # key photos between two saved states
DECIDE = ('visual_slam/drive_record.py', 'visual_slam/key_photos.py', 'visual_slam/relief.py', 'visual_slam/stereo_motion.py', 'visual_slam/window.py',
          'tools/kitti_dataset.py', 'tools/lunar_run.py', 'tools/record_drives.py', 'tools/relief_run.py')


def code():
    """Fingerprint of the files that decide a drive."""
    root = Path(__file__).resolve().parents[1]
    return hashlib.sha256(b''.join((root/f).read_bytes() for f in DECIDE)).hexdigest()


def whole_code():
    """Fingerprints of all code that has a part in the final test."""
    root = Path(__file__).resolve().parents[1]
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for part in ('visual_slam', 'tools') for f in sorted((root/part).glob('*.py'))}


def changed(old, new):
    return sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))


def open_final():
    """Written down once, before the first look at the drives. Hitang has to agree first."""
    LAST.mkdir(parents=True, exist_ok=True)
    with (LAST/OPENED).open('x') as f:  # refuses a second time
        json.dump(dict(opens=FINAL, at=time.strftime('%F %T'), code=whole_code(), repairs=[]), f, indent=1)
    print('opened', *FINAL)


def reopen_final(why):
    """After an error. Only the reader and the judge may have changed, never what finds the path. Everything about it is written down."""
    file, code = LAST/OPENED, whole_code()
    told = json.loads(file.read_text())
    other = changed(told['code'], code)
    if not why.strip() or not other or set(other)-set(MAY_CHANGE):
        raise SystemExit(f'Only after a repair of {" or ".join(MAY_CHANGE)}, and with a reason. Changed: {", ".join(other) or "nothing"}')
    told['repairs'].append(dict(at=time.strftime('%F %T'), why=why, before={k: told['code'].get(k) for k in other}))
    new = file.with_suffix('.tmp')
    new.write_text(json.dumps(dict(told, code=code), indent=1))
    new.replace(file)
    print('opened again after a repair of', *other)


def refuse_closed(name):
    """Stops unless the drives of the final test were opened for exactly this code."""
    file = LAST/OPENED
    if not file.exists():
        raise SystemExit(f'{name} is closed until the final test')
    other = changed(json.loads(file.read_text())['code'], whole_code())
    if other:
        raise SystemExit(f'The code changed after {name} was opened: {", ".join(other)}')


def check_final():
    """Reads everything about the drives of the final test once, so that an error shows before the long run. Tells numbers of photos and poses, nothing about the way."""
    from tools.global_ba_report import longest_gap, true_everywhere
    for name in FINAL:
        r = Route(name+RULE)
        for n in (0, len(r.times)//2, len(r.times)-1):
            pair = r.any_photo(n)
            if len(pair) != 2 or pair[0].shape != pair[1].shape or np.std(pair[0]) < 1:
                raise SystemExit(f'{name}: photo pair {n} cannot be used')
        T, known = true_everywhere(r)
        if len(T) != len(r.times) or not np.isfinite(T[known]).all() or known.mean() < .5:
            raise SystemExit(f'{name}: {len(T)} true poses for {len(r.times)} photos, {known.sum()} of them known')
        print(f'{name}: {len(r.times)} photo pairs of {pair[0].shape[1]} x {pair[0].shape[0]}, f {r.camera[0]:.2f} px, cameras {r.camera[2]:.4f} m apart, {known.sum()} known true poses, at most {longest_gap(known)} photos without one', flush=True)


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
        self.last = name.removesuffix(RULE) in FINAL
        if self.last:
            refuse_closed(name.removesuffix(RULE))
        elif name not in USED+BACK+WRONG+CHOSEN:
            raise SystemExit(f'{name} may not be opened')
        self.photos = self.bent = self.keys = None
        self.route = name
        if name in WRONG:
            self.route, _, kind = name.rpartition('_')
            self.open(self.route)
            self.name, size = name, super().photo(0)[0].shape[::-1]
            self.bent = [bending(kind, right, size, self.camera) for right in (False, True)]
        elif name in BACK:
            plan = json.loads((RESULTS/'loop_closure_v1/stage1b/drives.json').read_text())[int(name[-1])]
            self.open(plan['route'])
            self.turn_back(name, plan)
        elif name.endswith(RULE):
            self.open_all(name)
        else:
            self.open(name)

    def turn_back(self, name, plan):
        root = LUSNAR/plan['route']
        names = sorted(p.name for p in (root/'image0/color').glob('*.png'))
        self.name, self.route, self.photos, self.out, self.allowed = name, plan['route'], plan['photos'], plan['out'], plan['allowed']
        self.files = [tuple(root/k/'color'/names[i] for k in ('image0', 'image1')) for i in self.photos]
        self.count = len(self.files)
        self.times = list(range(self.count))  # the way back shows photos in the other order

    def open_all(self, name):
        """Every photo of the recording. pick() then leaves the key photos of the rule."""
        self.route = name.removesuffix(RULE)
        if self.route in LABS:
            from tools.moon_lab import Recording
            self.lab = Recording(*LABS[self.route])
            self.road, self.camera, self.times = False, self.lab.camera, self.lab.times.tolist()
            f, (cx, cy), wide = self.camera
            self.cameras = [dict(C=np.array([1000*x, 0, 0]), A=np.array([0., 0, 1]), H=np.array([f, 0, cx]), V=np.array([0, f, cy])) for x in (0., wide)]  # in mm
        else:
            self.open(self.route)
            if not self.road:
                root = LUSNAR/self.route
                names = sorted(p.name for p in (root/'image0/color').glob('*.png'))
                self.files = [tuple(root/k/'color'/n for k in ('image0', 'image1')) for n in names]
                self.times = [int(n[:-4]) for n in names]
        self.name, self.count = name, len(self.times)
        if self.picked.exists():
            with np.load(self.picked) as z:
                if float(z['enough']) != ENOUGH:
                    raise SystemExit(f'{self.picked} was made with another limit')
                self.pick(z['keys'].tolist())

    @property
    def picked(self):
        return (LAST/'picked' if self.last else PICKED)/f'{self.name}.npz'

    def pick(self, keys):
        self.keys, self.count, self.times = keys, len(keys), [self.times[n] for n in keys]

    def photo(self, k):
        return self.any_photo(k if self.keys is None else self.keys[k])

    def any_photo(self, n):
        """With the rule's key photos: photo n of the recording, whether it is one of them or not."""
        pair = self.lab.photos(n) if self.route in LABS else super().photo(n)
        if self.bent:
            pair = [cv.remap(x, at, None, cv.INTER_LANCZOS4, borderMode=cv.BORDER_REPLICATE) for x, at in zip(pair, self.bent)]
        return pair

    def followed(self, k):
        """Motion from key photo k to the one before, as its patches tell, or None if too few were found. Asked for only where ASIFT finds none."""
        step = None
        for j in range(max(1, k-1), k+1):  # from one key photo earlier on, because the pipeline knows the camera's last step
            a, b = self.keys[j-1:j+1]
            pair = self.any_photo(a)
            follower = Follower(self.camera, prepare(*pair), pair[0], step)
            for n in range(a+1, b+1):
                motion, share = follower.look(*self.any_photo(n))
            step = follower.step
        return motion if share >= SURE else None

    def features(self, k):
        if self.keys is not None:
            n = self.keys[k]
            if self.route not in LABS and (self.road or n % relief_run.STEP == 0):  # known from the drives over every photo, or every fifth
                return Route(self.route).features(n if self.road else n//relief_run.STEP)
            return self.picked.parent/'features'/self.route/f'{n:06}.npz'
        if self.last:
            return LAST/'features'/self.name/f'{k:06}.npz'
        if self.bent:
            return BENT/self.name/f'{k:06}.npz'
        if self.photos:
            from tools.loop_drive import feature_file
            return feature_file(RESULTS/'loop_closure_v1/stage1b', self.route, self.photos[k])
        if self.name == 'KITTI_00':
            return RESULTS/'loop_closure_v1/stage3a/features/00'/f'{k:06}.npz'
        return super().features(k)

    def motion(self, k):
        if self.keys is not None:
            return self.picked.parent/'motions'/self.route/f'{self.keys[k-1]:06}_{self.keys[k]:06}.npz'
        if self.last:
            return LAST/'motions'/self.name/f'{k:06}.npz'
        if self.photos and k < self.out:  # between the same two photos as in a drive over the whole route
            return EARLIER/self.route/f'{self.photos[k]//relief_run.STEP:06}.npz'
        return (OWN if self.photos or self.bent or self.name == 'KITTI_00' else EARLIER)/self.name/f'{k:06}.npz'

    def truth(self):
        if self.keys is not None:
            return self.truth_all()[self.keys]
        if self.photos:
            from tools.recordings import photo_poses
            return photo_poses(self.route)[self.photos]
        if self.bent:
            return Route(self.route).truth()
        return super().truth()


    def truth_all(self):
        """True poses of all photos, also of those between the key photos of the rule."""
        if self.road:
            return Route(self.route).truth()
        if self.route in LABS:
            raise SystemExit('The laboratory drive is scored with its marker')
        from tools.recordings import photo_poses
        return photo_poses(self.route)


@lru_cache(1)
def _opened(name):
    return Route(name)


class Source:
    """What a further look needs of a route. Every process opens it by itself. every: numbers of the photos that k counts, key photos or not. Without
    it, k counts the rule's key photos."""

    def __init__(self, name, seed, every=None):
        self.name, self.seed, self.every = name, int(seed), every

    def photo(self, k):
        r = _opened(self.name)
        return r.photo(k) if self.every is None else r.any_photo(int(self.every[k]))

    def points(self, k):
        """Left pixels where ASIFT's motions to keyframe k and from it had points. Between the key photos there are none."""
        r, out = _opened(self.name), [np.zeros((0, 2))]
        if self.every is not None:
            if self.every[k] not in r.keys:
                return out[0]
            k = r.keys.index(self.every[k])
        for n, columns in ((k, slice(4, 6)), (k+1, slice(2))):
            if 0 < n < r.count:
                with np.load(r.motion(n)) as z:
                    if f'used{self.seed}' in z.files:
                        out.append(z[f'used{self.seed}'][:, columns])
        return np.concatenate(out)


def features(name, first, last):
    """ASIFT's features and stereo matches, five seeds, of bent photos, of key photos that the rule picked, and for the final test. The others are
    from earlier studies."""
    from tools.loop_features import SEEDS, estimator, save
    from tools.stream_replay import quiet
    r = Route(name)
    if not r.bent and r.keys is None and not r.last:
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


def choose(name):
    """Goes through every photo, as KeyframeStereoVO does with choose=True. ASIFT has no part in it, so all seeds share the result."""
    r = Route(name)
    if r.keys is not None:
        print('already complete', name)
        return
    if not name.endswith(RULE):
        raise SystemExit(f'{name} has its key photos already')
    cv.setNumThreads(1)
    made, state, began = code(), r.picked.with_suffix('.pkl'), time.time()
    r.picked.parent.mkdir(parents=True, exist_ok=True)
    keys, motions, shares, step, seconds = [0], [np.eye(4)], [1.], None, []
    if state.exists():
        with state.open('rb') as f:
            before, keys, motions, shares, step, last, seconds = pickle.load(f)
        if before != made:
            raise SystemExit(f'{state} was made by other code. Remove it to start again')
    pair = r.photo(keys[-1])
    follower = Follower(r.camera, prepare(*pair), pair[0], step)
    if state.exists():
        follower.motion, follower.step = last
    for n in range(len(motions), r.count):
        pair, start = r.photo(n), time.perf_counter()
        motion, share = follower.look(*pair)
        if share < ENOUGH:
            step = follower.step
            follower = Follower(r.camera, prepare(*pair), pair[0], step)
            keys.append(n)
            motion = np.eye(4)
        seconds.append(time.perf_counter()-start)
        motions.append(motion)
        shares.append(share)
        if n % KEEP == 0:
            new = state.with_suffix('.tmp')
            with new.open('wb') as f:
                pickle.dump((made, keys, motions, shares, step, (follower.motion, follower.step), seconds), f, protocol=5)
            new.replace(state)
            print(name, n, 'photos,', len(keys), f'key photos, {time.time()-began:.0f} s', flush=True)
    new = r.picked.with_suffix('.tmp.npz')
    np.savez(new, keys=keys, motions=np.array(motions), shares=np.array(shares), seconds=np.array(seconds), enough=ENOUGH, code=made)
    new.replace(r.picked)
    state.unlink(missing_ok=True)
    print('done', name, len(keys), 'key photos of', r.count)


def drive(r, file, seed, live='', dense=False):
    """r: count, camera, photo(k) and motion(k). dense: see ReliefWindow."""
    file.parent.mkdir(parents=True, exist_ok=True)
    state, made, lost = file.with_suffix('.pkl'), code(), 0
    if state.exists():
        with state.open('rb') as f:
            began, window, record, given, seconds = pickle.load(f)
        if began != made:
            raise SystemExit(f'{state} was made by other code. Remove it to start again')
    else:
        window, record, given, seconds = ReliefWindow(r.camera, seed, dense=dense), DriveRecord(r.camera), [], []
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
                if T is None and r.keys is not None:  # as KeyframeStereoVO does
                    T, used = r.followed(k), np.zeros((0, 8))
                    print('no motion from ASIFT at key photo', k, 'and none from the patches' if T is None else 'but from the patches', flush=True)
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
    np.savez(new, given=np.array(given), final=np.array(window.poses), path=np.array(record.path), **(record.arrays() if len(given) > 1 else {}),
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
        relief_run.find_motions(route, max(int(sys.argv[3]), route.out if route.photos else 1), sys.argv[4], choose=bool(route.keys))
    elif sys.argv[1] == 'features':
        features(*sys.argv[2:])
    elif sys.argv[1] == 'choose':
        choose(sys.argv[2])
    elif sys.argv[1] == 'grey':
        Route(sys.argv[2]).lab.keep(int(sys.argv[3]))
    elif sys.argv[1] == 'open':
        open_final()
    elif sys.argv[1] == 'reopen':
        reopen_final(sys.argv[2])
    elif sys.argv[1] == 'check':
        check_final()
    else:
        main(*sys.argv[1:])
