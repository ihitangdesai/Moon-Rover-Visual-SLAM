"""Stereo photos of a LunaPolaris recording: a small rover with a real camera in a Moon laboratory.

Data: (c) 2025 University of Luxembourg, Dave van der Meer, SnT SpaceR, CC BY 4.0, zenodo.org/records/15737938. The
recording is a ROS 2 bag, which is an SQLite file. Only the photos and the camera's calibration are read here. Its IMU,
lidar and depth stay unused, because the project has a stereo camera only. truth() is for scoring and nothing else.

  python -m tools.moon_lab index sequence_01.db3 OUT      list of all photo pairs, and the calibration, as OUT/index.npz
"""
import sqlite3
import struct
import sys
import threading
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


def messages(bag, names):
    """Numbers of the messages under each name. Goes through the file once: 22 s for 34 GB."""
    known = dict(bag.execute('SELECT id, name FROM topics'))
    out = {k: [] for k, name in known.items() if name in names}
    for i, k in bag.execute('SELECT id, topic_id FROM messages'):
        if k in out:
            out[k].append(i)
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
        self.bag = sqlite3.connect(f'file:{Path(bag).resolve()}?mode=ro', uri=True, check_same_thread=False)  # photos are read ahead by another thread
        self.one = threading.Lock()  # at a time
        if index and Path(index).exists():
            with np.load(index) as z:
                self.pairs, self.times = z['pairs'], z['times']
                self.camera = float(z['f']), tuple(z['centre'].tolist()), float(z['apart'])
            return
        rows = messages(self.bag, PHOTOS+CAMERAS)
        found = [{self._time(i): i for i in rows[name]} for name in PHOTOS]
        self.times = np.array(sorted(found[0].keys() & found[1].keys()), np.int64)
        self.pairs = np.array([[side[t] for side in found] for t in self.times.tolist()], np.int64).reshape(-1, 2)
        (f, centre, _, _), (g, other, shift, _) = (calibration(self._data(rows[name][0])) for name in CAMERAS)
        if abs(f-g) > 1e-6*f or np.abs(np.subtract(centre, other)).max() > 1e-6*f:
            raise ValueError('The two cameras differ, so the photos are not rectified as a pair')
        self.camera = f, centre, -shift/f
        if index:
            Path(index).parent.mkdir(parents=True, exist_ok=True)
            np.savez(index, pairs=self.pairs, times=self.times, f=f, centre=centre, apart=-shift/f)

    def __len__(self):
        return len(self.pairs)

    def _time(self, i):
        """Only the head of the message is read. A photo has almost a megabyte."""
        with self.bag.blobopen('messages', 'data', i, readonly=True) as data:
            return Message(data.read(12)).time()

    def _data(self, i):
        with self.one:
            return self.bag.execute('SELECT data FROM messages WHERE id = ?', (i,)).fetchone()[0]

    def photos(self, n):
        """Left and right grey photo of pair n."""
        out = []
        for i in self.pairs[n].tolist():
            image, time = photo(self._data(i))
            if time != self.times[n]:
                raise ValueError(f'Photo {i} has another time than the list says')
            out.append(image)
        return out


def truth(bag):
    """For scoring only: times (ns) and poses of the marker on the camera, from motion capture."""
    db = sqlite3.connect(f'file:{Path(bag).resolve()}?mode=ro', uri=True)
    times, rows = [], []
    for i in messages(db, (TRUE,))[TRUE]:
        m = Message(db.execute('SELECT data FROM messages WHERE id = ?', (i,)).fetchone()[0])
        times.append(m.header())
        rows.append(m.numbers('d', 7))
    order = np.argsort(times, kind='stable')
    return np.array(times, np.int64)[order], np.array(rows)[order]  # x, y, z in m, and the turn as x, y, z, w


def camera_poses(times, rows, at, longest=.2):
    """For scoring only: true poses of the left camera at these times (ns), and which of them are known. times, rows: from truth(). Between
    two measurements at most `longest` seconds apart the motion counts as even."""
    keep = np.r_[True, np.diff(times) > 0]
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


if __name__ == '__main__':
    recording = Recording(sys.argv[2], Path(sys.argv[3])/'index.npz')
    gaps = np.diff(recording.times)/1e9
    print(f'{len(recording)} photo pairs in {gaps.sum():.0f} s, middle gap {np.median(gaps)*1000:.0f} ms, longest {gaps.max():.2f} s, camera {recording.camera}')
