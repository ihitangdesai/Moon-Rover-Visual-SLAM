"""Let a person watch a run while it happens.

The pipeline side (LiveView) writes what the estimator computed and never opens a true path.
The viewer side (Session, used by tools.serve_site) adds the true path and the errors.
A display problem is reported once and then ignored, so it cannot stop or change a run.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from urllib.request import urlopen

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from tools.viewdata import VIEW, fresh, pack, stereo_arrays

LIVE = Path('/mnt/e/LuSNAR_results/live')
URL = 'http://localhost:8420'
OPTICAL = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
KITTI = Path('/mnt/e/KITTI-Odometry/verified')
LUSNAR = Path('/mnt/e/LuSNAR')


def to_screen(pitch):
    """Left camera axes to screen axes, for a camera pitched down by this many degrees."""
    return VIEW @ Rotation.from_euler('y', -pitch, degrees=True).as_matrix() @ OPTICAL


def degrees(R):
    return float(np.degrees(Rotation.from_matrix(R).magnitude()))


# ---------- Pipeline side ----------

class LiveView:
    def __init__(self, vo, seen, name, first, last, size, focal, baseline, pitch=0., note='', root=LIVE, show=True):
        self.vo, self.seen, self.ok = vo, seen, True
        self.turn, self.cells, self.pose, self.count, self.closed, self.again = to_screen(pitch), set(), np.eye(4), 0, 0, 0
        self.worker = ThreadPoolExecutor(1, 'live-view')
        self.folder = Path(root)/f'{datetime.now():%Y%m%d_%H%M%S}_{name}_{os.getpid()}'
        meta = dict(name=name, first=first, last=last, size=size, focal=focal, baseline=baseline, pitch=pitch,
                    note=note, pid=os.getpid(), started=time.time())
        with self.safe():
            for k in ('images', 'frames', 'map'):
                (self.folder/k).mkdir(parents=True)
            self.log = (self.folder/'log.jsonl').open('x')
            (self.folder/'meta.json').write_text(json.dumps(meta))
            if show:
                threading.Thread(target=self.open_page, daemon=True).start()

    def safe(self):
        view = self

        class Guard:
            def __enter__(self):
                pass

            def __exit__(self, kind, error, trace):
                if error is not None and isinstance(error, Exception):
                    view.ok = False
                    print(f'Live view stopped, the run continues: {error!r}', file=sys.stderr)
                    return True
        return Guard()

    def open_page(self):
        """Start the local server if needed. Open a tab only if nobody is watching already."""
        try:
            for attempt in range(40):
                try:
                    watched = json.load(urlopen(URL+'/live/list', timeout=2))['watched']
                    break
                except OSError:
                    if attempt == 0:
                        subprocess.Popen([sys.executable, '-m', 'tools.serve_site'], start_new_session=True,
                                         cwd=Path(__file__).resolve().parent.parent,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    time.sleep(.25)
            else:
                raise RuntimeError('the local server did not start')
            if not watched and os.environ.get('LIVE_OPEN') != '0':
                subprocess.Popen(['/mnt/c/Windows/explorer.exe', URL+'/live.html'],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as error:  # the recording carries on, and can be opened by hand
            print(f'Could not open the live page: {error!r}', file=sys.stderr)

    def frame(self, e, images):
        """Call after each push, before the next one."""
        if self.ok:
            with self.safe():
                self.worker.submit(self.write, self.count, e, images, self.vo.previous, dict(self.seen), self.corrections())
                self.count += 1

    def corrections(self):
        """The corrected path and the loops, whenever another loop was closed. Copied here, because the run goes on."""
        loops = getattr(self.vo, 'loops', None) or getattr(self.vo, 'whole', None)
        if not loops or len(loops.closed) == self.closed or self.count < self.again:
            return None
        self.closed = len(loops.closed)
        if not getattr(self.vo, 'loops', None):  # a drive weighed as a whole ends with its best path, so not every single loop is shown
            self.again = self.count+len(loops.ids)//100
        return dict(ids=list(loops.ids), poses=np.array(loops.path).tolist(), loops=loops.closed)

    def finish(self, path):
        """At the end of a drive weighed as a whole: the best path of all photos, {frame id: pose}."""
        fix = dict(ids=[int(i) for i in path], poses=np.array(list(path.values())).tolist(), loops=self.vo.whole.closed)
        if self.ok:
            with self.safe():
                self.worker.submit(lambda: self.log.write(json.dumps(dict(fix=fix))+'\n')).result()

    def start(self, frame_id, time_ns, images):
        """First row of a run that continues or skips earlier frames: where it starts, without a motion."""
        seen, self.seen = self.seen, {}
        self.frame(SimpleNamespace(frame_id=frame_id, timestamp_ns=time_ns, state='INITIAL', reason=None, method=None, increment=None,
                                   inliers=0, residual_px=None, latency_s=0., stages={}), images)
        self.seen = seen

    def write(self, k, e, images, now, seen, fix=None):
        if not self.ok:
            return
        with self.safe():
            for side, im in zip('LR', images):
                w = 640 if im.shape[1] < 1200 else 1000
                small = cv.resize(im, (w, round(im.shape[0]*w/im.shape[1])), interpolation=cv.INTER_AREA)
                cv.imwrite(str(self.folder/'images'/f'{side}{k:04}.webp'), small, [cv.IMWRITE_WEBP_QUALITY, 66])
            z = {**stereo_arrays(now), **seen}
            data, xyz, shade = pack(z, images[0])
            (self.folder/'frames'/f'{k:04}.bin').write_bytes(data)
            if e.increment is not None:
                self.pose = self.pose @ e.increment
            keep = fresh(xyz, (xyz @ self.pose[:3, :3].T+self.pose[:3, 3]) @ self.turn.T, self.cells)
            # Points stay in their camera's frame, so the map can follow if poses are corrected later.
            (self.folder/'map'/f'{k:04}.bin').write_bytes(xyz[keep].astype('<f4').tobytes()+shade[keep].tobytes())
            row = dict(id=int(e.frame_id), time_ns=int(e.timestamp_ns), state=e.state, reason=e.reason, method=e.method,
                       T=None if e.increment is None else e.increment.tolist(), residual=e.residual_px,
                       counts=[len(z['left']), len(z['right']), len(z['stereo']), len(z.get('temporal', [])),
                               len(z.get('motion', [])), int(e.inliers)],
                       latency=round(e.latency_s, 3), stages={a: round(b, 3) for a, b in e.stages.items()})
            if fix:
                row['fix'] = fix
            self.log.write(json.dumps(row)+'\n')
            self.log.flush()

    def close(self):
        self.worker.shutdown()
        if self.ok:
            with self.safe():
                self.log.write(json.dumps(dict(end=time.time()))+'\n')
                self.log.close()


# ---------- Viewer side ----------

@lru_cache(4)
def true_path(name):
    """Left camera poses by timestamp (LuSNAR) or frame number (KITTI), or None."""
    kind, _, sequence = name.partition('_')
    if kind == 'KITTI':
        if sequence == '10':
            raise ValueError('KITTI 10 is held out')
        file = next(iter(sorted(KITTI.rglob(f'poses/{sequence}.txt'))), None)
        if file is None:
            return None
        poses = np.tile(np.eye(4), (len(file.read_text().splitlines()), 1, 1))
        poses[:, :3] = np.loadtxt(file).reshape(-1, 3, 4)
        return None, poses
    file = LUSNAR/name/'gt.txt'
    if not file.is_file():
        return None
    a = np.loadtxt(file, delimiter=',', skiprows=1, usecols=range(1, 8))
    t = np.array([int(line.split(',')[0]) for line in file.read_text().splitlines()[1:]])
    G, M = np.tile(np.eye(4), (len(a), 1, 1)), np.eye(4)
    G[:, :3, :3] = Rotation.from_quat(a[:, [4, 5, 6, 3]]).as_matrix()
    G[:, :3, 3] = a[:, :3]
    M[:3, :3] = Rotation.from_euler('y', -20, degrees=True).as_matrix() @ OPTICAL  # published mount
    M[:3, 3] = 1, -.155, -1.5
    return t, G @ M


class Session:
    """One run on disk, read as it grows."""

    def __init__(self, folder):
        self.folder, self.meta = folder, json.loads((folder/'meta.json').read_text())
        self.rows, self.at, self.end, self.lost = [], 0, None, None
        self.turn, self.pose, self.d, self.lock = to_screen(self.meta['pitch']), np.eye(4), 0., threading.Lock()
        self.first = self.last = None
        self.raw, self.trues, self.fixes, self.loops = [], [], 0, []  # path without loops, corrections so far, loops as row numbers
        self.truth = true_path(self.meta['name'])

    def reference(self, row):
        if self.truth is None:
            return None
        times, poses = self.truth
        if times is None:
            return poses[row['id']]
        i = int(np.abs(times-row['time_ns']).argmin())
        return poses[i] if abs(int(times[i])-row['time_ns']) <= 1000 else None

    def add(self, r):
        T = np.eye(4) if r['T'] is None else np.array(r['T'])
        G = self.reference(r)
        if not self.rows:
            self.first = self.last = G
        elif r['T'] is None and self.lost is None:
            self.lost = len(self.rows)
        self.pose = self.pose @ T
        known = G is not None and self.first is not None and self.last is not None
        true = np.linalg.inv(self.first) @ G if known else None
        step = np.linalg.inv(self.last) @ G if known else None
        move = float(np.linalg.norm(T[:3, 3]))
        self.d += float(np.linalg.norm(step[:3, 3])) if known else move
        view = dict(id=r['id'], state=r['state'], reason=r['reason'], counts=r['counts'], latency=r['latency'],
                    stages=r['stages'], residual=r['residual'], d=round(self.d, 3), move=move, turn=degrees(T[:3, :3]),
                    p=(self.turn @ self.pose[:3, 3]).round(4).tolist(),
                    q=Rotation.from_matrix(self.turn @ self.pose[:3, :3]).as_quat().round(6).tolist(),
                    truth=None, err=None, errDeg=None, moveErr=None, turnErr=None)
        if known:
            view['truth'] = (self.turn @ true[:3, 3]).round(4).tolist()
            if self.lost is None:  # after a loss the position is unknown, so an error would mean nothing
                view['err'] = float(np.linalg.norm(true[:3, 3]-self.pose[:3, 3]))
                view['errDeg'] = degrees(self.pose[:3, :3].T @ true[:3, :3])
            if r['T'] is not None:
                D = np.linalg.inv(T) @ step
                view['moveErr'], view['turnErr'] = float(np.linalg.norm(D[:3, 3])), degrees(D[:3, :3])
        self.last = G
        self.rows.append(view)
        self.raw.append(self.pose if not self.raw else self.raw[-1] @ T)
        self.trues.append(true)
        if r.get('fix'):
            self.correct(r['fix'])

    def correct(self, fix):
        """Move all rows so far onto the corrected path. Rows between two keyframes follow the earlier one."""
        at = {v['id']: k for k, v in enumerate(self.rows)}
        keys = [(at[i], np.array(P)) for i, P in zip(fix['ids'], fix['poses']) if i in at]
        if not keys or keys[0][0] != 0:
            return
        home, k = np.linalg.inv(keys[0][1]), 0
        for i, view in enumerate(self.rows):
            if k+1 < len(keys) and keys[k+1][0] <= i:
                k += 1
            row, P = keys[k]
            pose = home @ P @ np.linalg.inv(self.raw[row]) @ self.raw[i]
            if self.lost is not None and i >= self.lost:
                break
            view.update(p=(self.turn @ pose[:3, 3]).round(4).tolist(), q=Rotation.from_matrix(self.turn @ pose[:3, :3]).as_quat().round(6).tolist())
            if view['err'] is not None:
                view['err'], view['errDeg'] = float(np.linalg.norm(self.trues[i][:3, 3]-pose[:3, 3])), degrees(pose[:3, :3].T @ self.trues[i][:3, :3])
            self.pose = pose
        self.loops = [(at[a], at[b]) for a, b in fix['loops'] if a in at and b in at]
        self.fixes += 1

    def read(self):
        with self.lock:
            if self.end is None and (self.folder/'log.jsonl').is_file():
                with (self.folder/'log.jsonl').open('rb') as f:
                    f.seek(self.at)
                    data = f.read()
                data = data[:data.rfind(b'\n')+1]  # the last line may still be on its way
                self.at += len(data)
                for r in map(json.loads, data.splitlines()):
                    if 'end' in r:
                        self.end = r['end']
                    elif 'id' in r:
                        self.add(r)
                    else:
                        self.correct(r['fix'])
            return self

    def state(self):
        if self.end is not None:
            return 'finished'
        try:
            return 'running' if b'python' in Path(f'/proc/{self.meta["pid"]}/cmdline').read_bytes() else 'stopped'
        except OSError:
            return 'stopped'


class Sessions:
    def __init__(self, root=LIVE):
        self.root, self.open, self.lock, self.polled = Path(root), {}, threading.Lock(), 0.

    def get(self, name):
        with self.lock:
            if name not in self.open:
                if name not in self.names():
                    return None
                self.open[name] = Session(self.root/name)
            return self.open[name]

    def names(self):
        return sorted((p.parent.name for p in self.root.glob('*/meta.json')), reverse=True)

    def list(self):
        found = []
        for name in self.names()[:30]:
            s = self.get(name).read()
            found.append(dict(id=name, name=s.meta['name'], first=s.meta['first'], last=s.meta['last'],
                              started=s.meta['started'], state=s.state(), frames=len(s.rows)))
        return dict(watched=time.time()-self.polled < 90, sessions=found)

    def status(self, name, start):
        self.polled = time.time()
        s = self.get(name)
        return None if s is None else dict(meta=s.meta, rows=s.read().rows[start:], state=s.state(), lost=s.lost, fixes=s.fixes, loops=s.loops)
