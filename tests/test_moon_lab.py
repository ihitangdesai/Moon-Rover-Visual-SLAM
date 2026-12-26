import sqlite3
import struct
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.moon_lab import (
    CAMERAS, MARKER, MOUNT, PHOTOS, TRUE, Message, Recording, camera_on_rover, camera_poses, joined, measured, photo, truth)


class Writer:
    """Writes messages the way ROS 2 does."""

    def __init__(self):
        self.data = b'\0\1\0\0'

    def put(self, kind, *values):
        self.data += b'\0'*(-(len(self.data)-4) % struct.calcsize(kind))+struct.pack(f'<{len(values)}{kind}', *values)
        return self

    def text(self, words):
        self.put('I', len(words)+1)
        self.data += words.encode()+b'\0'
        return self

    def header(self, time):
        return self.put('i', time//10**9).put('I', time % 10**9).text('camera')


def image(time, grey):
    pixels = np.dstack([grey]*3+[np.full_like(grey, 255)]).tobytes()
    w = Writer().header(time).put('I', *grey.shape).text('bgra8').put('B', 0).put('I', grey.shape[1]*4, len(pixels))
    w.data += pixels
    return w.data


def camera(shift):
    w = Writer().header(0).put('I', 20, 30).text('plumb_bob').put('I', 5).put('d', *[0.]*5).put('d', *[1.]*18)
    return w.put('d', 260., 0, 15., shift, 0, 260., 10., 0, 0, 0, 1, 0).data


class MoonLabTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.bag = Path(self.folder.name)/'lab.db3'
        rng, db = np.random.default_rng(0), sqlite3.connect(self.bag)
        db.execute('CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT)')
        db.execute('CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)')
        names = PHOTOS+CAMERAS+(TRUE,)
        db.executemany('INSERT INTO topics VALUES (?, ?, "")', enumerate(names, 1))
        add = lambda topic, data: db.execute('INSERT INTO messages (topic_id, timestamp, data) VALUES (?, 0, ?)', (topic, data))
        self.photos = rng.integers(0, 256, (4, 2, 20, 30), np.uint8)
        add(3, camera(0.))
        add(4, camera(-31.2))
        times = [3*10**9+k*66_666_667 for k in range(4)]
        for k in (1, 0, 2, 3):  # out of order, and the left photo 3 has no partner
            add(1, image(times[k], self.photos[k, 0]))
            if k < 3:
                add(2, image(times[k], self.photos[k, 1]))
        for k in (1, 0):
            add(5, Writer().header(times[k]).put('d', k, 2., 3., 0, 0, 0, 1).data)
        db.commit()
        db.close()
        self.times = times

    def tearDown(self):
        self.folder.cleanup()

    def test_pairs_in_order_and_the_camera(self):
        index = Path(self.folder.name)/'out/index.npz'
        for _ in range(2):  # from the bag, then from the saved list
            r = Recording(self.bag, index)
            self.assertEqual((len(r), r.times.tolist()), (3, self.times[:3]))
            np.testing.assert_allclose(np.r_[r.camera[0], r.camera[1], r.camera[2]], [260, 15, 10, .12])
            for k in range(3):
                np.testing.assert_array_equal(r.photos(k), self.photos[k])
            with ThreadPoolExecutor(2) as others:  # a drive reads its photos ahead
                for k, got in enumerate(others.map(r.photos, [0, 1, 2]*20)):
                    np.testing.assert_array_equal(got, self.photos[k % 3])

    @patch('tools.moon_lab.GROUP', 2)
    def test_a_grey_copy_gives_the_same_photos(self):
        index = Path(self.folder.name)/'out/index.npz'
        slow = Recording(self.bag, index)
        slow.keep(1)
        first, last = slow.groups()
        self.assertEqual((first.exists(), last.exists()), (False, True))
        for r in (slow, Recording(self.bag, index)):  # one file is there, the other photos still come from the bag
            for k in (0, 1, 2, -1):
                np.testing.assert_array_equal(r.photos(k), self.photos[:3][k])
        slow.keep(0)
        with sqlite3.connect(self.bag) as db:
            db.execute('DELETE FROM messages')
        fast, written = Recording(self.bag, index), first.stat().st_mtime_ns
        with ThreadPoolExecutor(2) as others:
            for k, got in enumerate(others.map(fast.photos, [0, 1, 2]*20)):
                np.testing.assert_array_equal(got, self.photos[k % 3])
        got[0][:] = 0  # may be changed, the next one is right again
        np.testing.assert_array_equal(fast.photos(2), self.photos[2])
        fast.keep(0)
        self.assertEqual((first.stat().st_mtime_ns, sorted(p.name for p in first.parent.iterdir())), (written, ['000000.npy', '000002.npy']))
        with self.assertRaises(IndexError):
            fast.photos(3)

    @patch('tools.moon_lab.GROUP', 2)
    def test_a_wrong_grey_copy_is_refused(self):
        index = Path(self.folder.name)/'out/index.npz'
        r = Recording(self.bag, index)
        for k in (0, 1):
            r.keep(k)
        first, last = r.groups()
        whole = first.read_bytes()
        first.write_bytes(whole[:-1])
        with self.assertRaises(ValueError):
            Recording(self.bag, index).photos(0)
        rows = np.load(last)
        rows['time'] += 1
        np.save(last, rows)
        with self.assertRaisesRegex(ValueError, 'another time'):
            Recording(self.bag, index).photos(2)

    def test_the_true_path_comes_in_order_of_time(self):
        times, poses = truth(self.bag)
        self.assertEqual(times.tolist(), self.times[:2])
        np.testing.assert_array_equal(poses, [[0, 2, 3, 0, 0, 0, 1], [1, 2, 3, 0, 0, 0, 1]])

    def test_the_camera_looks_down_from_the_height_of_a_small_rover(self):
        P = camera_on_rover()
        right, down, forward = P[:3, :3].T
        self.assertAlmostEqual(np.degrees(np.arcsin(forward[2])), 27.9, delta=.1)  # the world's z axis points down
        self.assertGreater(forward[0], .8)
        self.assertGreater(right[1], .999)
        self.assertAlmostEqual(-P[2, 3], .47, delta=.01)

    def test_true_poses_between_two_measurements(self):
        between = [self.times[0], (self.times[0]+self.times[1])//2, self.times[1], self.times[2]]
        P, known = camera_poses(*truth(self.bag), between, .1)
        self.assertEqual(known.tolist(), [True, True, True, False])
        base = joined(*MARKER, *MOUNT)
        np.testing.assert_allclose(base[:3, :3] @ [0, 0, 1], [0, 0, 1], atol=.03)  # the marker sits on the camera and looks the same way
        np.testing.assert_allclose(base[:3, 3], [.06, -.035, .005], atol=.002)  # the left camera is 6 cm beside it
        np.testing.assert_allclose(P[:3, :3, :3], np.tile(base[:3, :3], (3, 1, 1)), atol=1e-9)
        np.testing.assert_allclose(P[:3, :3, 3]-base[:3, 3], [[0, 2, 3], [.5, 2, 3], [1, 2, 3]], atol=1e-6)
        self.assertFalse(camera_poses(*truth(self.bag), between, .05)[1].any())  # the measurements are too far apart

    def test_a_marker_out_of_sight_is_no_true_pose(self):
        """The motion capture then sends the last pose again and again."""
        times, rows = np.arange(0, 3*10**9, 10**8), np.tile([0., 0, 0, 0, 0, 0, 1], (30, 1))
        rows[:, 0] = .01*np.arange(30)
        rows[10:20] = rows[9]
        rows[25] = rows[24]  # once in a while a pose comes twice
        T, known = camera_poses(times, rows, times[:-1]+5*10**7)  # photos halfway between two measurements
        self.assertEqual(np.flatnonzero(~known).tolist(), list(range(9, 20)))
        away = np.linalg.norm(T[known, :3, 3]-T[0, :3, 3], axis=1)
        np.testing.assert_allclose(away, .01*np.flatnonzero(known), atol=1e-9)

    def test_the_marker_as_measured_on_the_practice_drive(self):
        T = camera_poses(np.array([0, 1]), np.array([[1., 2, 3, 0, 0, 0, 1], [1.1, 2, 3, 0, 0, 0, 1]]), [0, 1])[0]
        off = np.linalg.inv(T) @ measured(T)
        np.testing.assert_allclose(np.linalg.norm(off[:, :3, 3], axis=1), .0437, atol=1e-3)
        np.testing.assert_allclose(np.degrees(np.arccos((np.trace(off[:, :3, :3], axis1=1, axis2=2)-1)/2)), 3.89, atol=.01)

    def test_broken_messages_are_refused(self):
        good = image(5, self.photos[0, 0])
        with self.assertRaises(ValueError):
            photo(good[:-7])
        with self.assertRaises(ValueError):
            Message(b'\0\7')
        with sqlite3.connect(self.bag) as db:
            db.execute('DELETE FROM messages WHERE topic_id = 4')
        with self.assertRaisesRegex(ValueError, 'right/camera_info'):
            Recording(self.bag)


if __name__ == '__main__':
    unittest.main()
