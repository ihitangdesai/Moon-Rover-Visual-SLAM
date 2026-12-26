"""Stereo photos of a LunaPolaris recording: a small rover with a real camera in a Moon laboratory.

Data: (c) 2025 University of Luxembourg, Dave van der Meer, SnT SpaceR, CC BY 4.0, zenodo.org/records/15737938. The
recording is a ROS 2 bag, which is an SQLite file. Only the photos and the camera's calibration are read here. Its IMU,
lidar and depth stay unused, because the project has a stereo camera only. truth() is for scoring and nothing else.

  python -m tools.moon_lab index sequence_01.db3 OUT      list of all photo pairs, and the calibration, as OUT/index.npz

The recording gives a photo in 225 small pieces. From a Windows disk that takes up to a second per pair, so Recording.keep() puts
a grey copy beside the list, which is read in one go. The photos are the same to the last bit.
"""
import os
import sqlite3
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

PHOTOS = '/leo01/zed2/left/image_rect_color', '/leo01/zed2/right/image_rect_color'
CAMERAS = '/leo01/zed2/left/camera_info', '/leo01/zed2/right/camera_info'
TRUE = '/vrpn_mocap/ZED2_camera_marker/pose'
# How the left camera sits on the rover, from the recording's own fixed transforms: x, y, z in m, and the turn as x, y, z, w. x points forward, z up.
MOUNT = (((0, 0, .1978), (0, 0, 0, 1)), ((.067, 0, 0), (0, 0, 0, 1)), ((.0446, 0, .2588), (0, 0, 0, 1)), ((0, 0, 0), (0, .2164, 0, .9763)),
         ((0, 0, .015), (0, .025, 0, .9997)), ((-.01, .06, 0), (0, 0, 0, 1)), ((0, 0, 0), (.5, -.5, .5, -.5)))
# From the marker of the motion capture to the rover's place on the ground. In its recorded poses the marker's x axis points left, y up and z
# along the camera's view, seen from the way it drives (28 degrees down, as the mount). The fixed transform has x along the view and z up.
MARKER = ((0, 0, 0), (.5, .5, .5, -.5)), ((.122, 0, -.509), (0, -.232, 0, .973))
MEASURED = (.0598, -.0522, .0456), (-.00208, .02436, .99969, -.0054)  # MARKER and MOUNT together, as the practice drive says: turned by 3.9 degrees and 4 cm off
GROUP = 400  # photo pairs in one file of the grey copy
READERS = 8  # at once. One alone needs four times as long
GREY = dict(bgra8=(4, cv.COLOR_BGRA2GRAY), rgba8=(4, cv.COLOR_RGBA2GRAY), bgr8=(3, cv.COLOR_BGR2GRAY), rgb8=(3, cv.COLOR_RGB2GRAY), mono8=(1, None))


def joined(*parts):
    """Transforms (x, y, z), (x, y, z, w), one after the other, as one 4 x 4 matrix."""
    out = np.eye(4)
    for shift, turn in parts:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rotation.from_quat(turn).as_matrix(), shift
        out = out @ T
    return out


def camera_on_rover():
    """Pose of the left camera (z forward, y down) on a level rover, in a world with z down, as tools.lunar_score.published_mount()."""
    return np.diag([1., -1, -1, 1]) @ joined(*MOUNT)


class Message:
    """The values of a ROS 2 message, one after the other. Each lies at a multiple of its own size."""

    def __init__(self, data):
        if len(data) < 4 or data[1] not in (0, 1):
            raise ValueError('Not a plain ROS 2 message')
        self.data, self.at, self.order = data, 4, '<' if data[1] else '>'

    def numbers(self, kind, count=1):
        size = struct.calcsize(kind)
        self.at += -(self.at-4) % size
        if self.at+size*count > len(self.data):
            raise ValueError('The message ends too early')
        out = np.frombuffer(self.data, np.dtype(kind).newbyteorder(self.order), count, self.at)
        self.at += size*count
        return out

    def number(self, kind):
        return self.numbers(kind)[0].item()

    def text(self):
        return bytes(self.numbers('B', self.number('I'))).rstrip(b'\0').decode()

    def time(self):
        """In ns."""
        return self.number('i')*10**9+self.number('I')

    def header(self):
        """Time in ns. The name of the frame is skipped."""
        time = self.time()
        self.text()
        return time


def connect(bag):
    return sqlite3.connect(f'file:{Path(bag).resolve()}?mode=ro', uri=True, check_same_thread=False)  # photos are read ahead by another thread


def taken(bag, i):
    """Time of a message in ns. Only its head is read. A photo has almost a megabyte."""
    with bag.blobopen('messages', 'data', i, readonly=True) as data:
        return Message(data.read(12)).time()


def pose(bag, i):
    """Time in ns, and x, y, z in m and the turn as x, y, z, w."""
    m = Message(bag.execute('SELECT data FROM messages WHERE id = ?', (i,)).fetchone()[0])
    return m.header(), m.numbers('d', 7)


def messages(bag, names, what):
    """{name: what(connection, number) of each message under it}. Walks through the file once, 40 s for 34 GB, and looks at each message on the way.
    Coming back for single ones later takes half an hour, because they lie far apart."""
    with closing(connect(bag)) as own:
        known, last = dict(own.execute('SELECT id, name FROM topics')), own.execute('SELECT max(id) FROM messages').fetchone()[0] or 0
    out, size = {k: [] for k, name in known.items() if name in names}, last//(8*READERS)+1

    def walk(first):
        with closing(connect(bag)) as own:
            return [(k, what(own, i)) for i, k in own.execute('SELECT id, topic_id FROM messages WHERE id >= ? AND id < ?', (first, first+size)) if k in out]
    with ThreadPoolExecutor(READERS) as pool:
        for part in pool.map(walk, range(0, last+1, size)):
            for k, x in part:
                out[k].append(x)
    found = {known[k]: rows for k, rows in out.items()}
    if set(found) != set(names) or not all(found.values()):
        raise ValueError('The recording lacks '+', '.join(name for name in names if not found.get(name)))
    return found


def photo(data):
    """Grey photo of an Image message, and its time in ns."""
    m = Message(data)
    time, height, width, kind = m.header(), m.number('I'), m.number('I'), m.text()
    m.number('B')
    step, count = m.number('I'), m.number('I')
    if kind not in GREY or count != step*height:
        raise ValueError(f'Photo of an unknown kind: {kind}, {width} x {height}')
    depth, code = GREY[kind]
    image = m.numbers('B', count).reshape(height, step)[:, :width*depth].reshape(height, width, depth)
    return (image[:, :, 0].copy() if code is None else cv.cvtColor(image, code)), time


def calibration(data):
    """f, (cx, cy), and the last column of the projection, from a CameraInfo message of a rectified camera."""
    m = Message(data)
    m.header()
    size = m.number('I'), m.number('I')
    m.text()
    m.numbers('d', m.number('I'))
    m.numbers('d', 18)
    P = m.numbers('d', 12).reshape(3, 4)
    if abs(P[0, 0]-P[1, 1]) > 1e-6*P[0, 0]:
        raise ValueError('The photos are not rectified')
    return P[0, 0].item(), (P[0, 2].item(), P[1, 2].item()), P[0, 3].item(), size


class Recording:
    """Photo pairs of a bag in order of time. camera: (f in px, (cx, cy) in px, distance between the cameras in m)."""

    def __init__(self, bag, index=None):
        self.bag = connect(bag)
        self.one = threading.Lock()  # at a time
        self.folder, self.copies = index and Path(index).parent/'grey', {}
        if index and Path(index).exists():
            with np.load(index) as z:
                self.pairs, self.times = z['pairs'], z['times']
                self.camera = float(z['f']), tuple(z['centre'].tolist()), float(z['apart'])
            return
        rows = messages(bag, PHOTOS+CAMERAS, lambda own, i: (taken(own, i), i))
        found = [dict(rows[name]) for name in PHOTOS]
        self.times = np.array(sorted(found[0].keys() & found[1].keys()), np.int64)
        self.pairs = np.array([[side[t] for side in found] for t in self.times.tolist()], np.int64).reshape(-1, 2)
        (f, centre, _, _), (g, other, shift, _) = (calibration(self._data(rows[name][0][1])) for name in CAMERAS)
        if abs(f-g) > 1e-6*f or np.abs(np.subtract(centre, other)).max() > 1e-6*f:
            raise ValueError('The two cameras differ, so the photos are not rectified as a pair')
        self.camera = f, centre, -shift/f
        if index:
            Path(index).parent.mkdir(parents=True, exist_ok=True)
            np.savez(index, pairs=self.pairs, times=self.times, f=f, centre=centre, apart=-shift/f)

    def __len__(self):
        return len(self.pairs)

    def _data(self, i):
        with self.one:
            return self.bag.execute('SELECT data FROM messages WHERE id = ?', (i,)).fetchone()[0]

    def photos(self, n):
        """Left and right grey photo of pair n, from the grey copy if there is one."""
        n = range(len(self))[n]
        copy = self._copy(n//GROUP)
        if copy:
            file, start, kind = copy
            data = b''
            while len(data) < kind.itemsize:
                piece = os.pread(file, kind.itemsize-len(data), start+n % GROUP*kind.itemsize+len(data))
                if not piece:
                    raise ValueError(f'The grey copy ends before pair {n}')
                data += piece
            row = np.frombuffer(data, kind)[0]
            found = [(image.copy(), row['time']) for image in row['pair']]
        else:
            found = [photo(self._data(i)) for i in self.pairs[n].tolist()]
        if any(time != self.times[n] for _, time in found):
            raise ValueError(f'Photo pair {n} has another time than the list says')
        return [image for image, _ in found]

    def groups(self):
        """The files of the grey copy, whether they are there or not."""
        return [self.folder/f'{first:06}.npy' for first in range(0, len(self), GROUP)]

    def _copy(self, group):
        """Open file, where its first pair begins, and the layout of a pair. Nothing if it is not there yet."""
        if not self.copies.get(group) and self.folder and self.groups()[group].exists():
            rows = np.load(self.groups()[group], mmap_mode='r')
            self.copies[group] = os.open(self.groups()[group], os.O_RDONLY), rows.offset, rows.dtype
        return self.copies.get(group)

    def keep(self, group):
        """Writes one file of the grey copy, GROUP pairs."""
        file, first = self.groups()[group], group*GROUP
        if file.exists():
            return
        pairs = [self.photos(n) for n in range(first, min(first+GROUP, len(self)))]
        rows = np.zeros(len(pairs), [('time', '<i8'), ('pair', 'u1', np.shape(pairs[0]))])
        rows['time'], rows['pair'] = self.times[first:first+GROUP], pairs
        file.parent.mkdir(parents=True, exist_ok=True)
        new = file.with_suffix('.tmp.npy')
        np.save(new, rows)
        new.replace(file)


def truth(bag):
    """For scoring only: times (ns) and poses of the marker on the camera, from motion capture."""
    times, rows = zip(*messages(bag, (TRUE,), pose)[TRUE])
    order = np.argsort(times, kind='stable')
    return np.array(times, np.int64)[order], np.array(rows)[order]


def camera_poses(times, rows, at, longest=.2):
    """For scoring only: true poses of the left camera at these times (ns), and which of them are known. times, rows: from truth(). Between
    two measurements at most `longest` seconds apart the motion counts as even. A pose that is exactly the one before is no new measurement:
    the cameras on the walls have lost the marker."""
    keep = np.r_[True, (np.diff(times) > 0) & (np.diff(rows, axis=0) != 0).any(1)]
    times, rows = times[keep], rows[keep]
    at = np.asarray(at, np.int64)
    k = np.clip(np.searchsorted(times, at, 'right'), 1, len(times)-1)
    gap = times[k]-times[k-1]
    share = np.clip((at-times[k-1])/gap, 0, 1)
    first, second = Rotation.from_quat(rows[k-1, 3:]), Rotation.from_quat(rows[k, 3:])
    out = np.tile(np.eye(4), (len(at), 1, 1))
    out[:, :3, :3] = (first*Rotation.from_rotvec(share[:, None]*(first.inv()*second).as_rotvec())).as_matrix()
    out[:, :3, 3] = rows[k-1, :3]+share[:, None]*(rows[k, :3]-rows[k-1, :3])
    known = (gap <= longest*1e9) & (at >= times[0]) & (at <= times[-1])
    return out @ joined(*MARKER, *MOUNT), known


def measured(poses):
    """For scoring only: the same true poses, if the camera sits on the marker as the practice drive says."""
    return poses @ np.linalg.inv(joined(*MARKER, *MOUNT)) @ joined(MEASURED)


if __name__ == '__main__':
    recording = Recording(sys.argv[2], Path(sys.argv[3])/'index.npz')
    gaps = np.diff(recording.times)/1e9
    print(f'{len(recording)} photo pairs in {gaps.sum():.0f} s, middle gap {np.median(gaps)*1000:.0f} ms, longest {gaps.max():.2f} s, camera {recording.camera}')
