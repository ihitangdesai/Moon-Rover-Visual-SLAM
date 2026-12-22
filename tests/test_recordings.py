import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tools.recordings import check_settings, poses_at, require


class SettingsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        (self.out/'step5').mkdir()

    def test_other_settings_are_refused(self):
        check_settings(self.out, dict(seeds=[1]))
        check_settings(self.out, dict(seeds=[1]))
        with self.assertRaises(SystemExit):
            check_settings(self.out, dict(seeds=[2]))

    def test_unlabelled_recording_is_refused(self):
        (self.out/'step5/0005.json').write_text('[]')
        with self.assertRaises(SystemExit):
            check_settings(self.out, dict(seeds=[1]))

    def test_parts_that_start_together_all_pass(self):
        code = ('import sys,time;from pathlib import Path;from tools.recordings import check_settings, require;'
                'time.sleep(max(0,float(sys.argv[2])-time.time()));'
                '[check_settings(Path(sys.argv[1])/str(k),dict(seeds=[1])) for k in range(200)]')
        for k in range(200):
            (self.out/str(k)/'step5').mkdir(parents=True)
        parts = [subprocess.Popen([sys.executable, '-c', code, str(self.out), str(time.time()+4)]) for _ in range(4)]
        self.assertEqual([p.wait(60) for p in parts], [0]*4)
        self.assertEqual(json.loads((self.out/'0/settings.json').read_text()), dict(seeds=[1]))


    def test_only_one_of_two_different_recordings_is_accepted(self):
        code = ('import sys,time;from pathlib import Path;from tools.recordings import check_settings\n'
                'time.sleep(max(0,float(sys.argv[2])-time.time()));won=[]\n'
                'for k in range(200):\n try: check_settings(Path(sys.argv[1])/str(k),dict(kind=sys.argv[3])); won.append(k)\n'
                ' except SystemExit: pass\nprint(*won)')
        for k in range(200):
            (self.out/str(k)/'step5').mkdir(parents=True)
        start = str(time.time()+4)
        parts = [subprocess.Popen([sys.executable, '-c', code, str(self.out), start, kind], stdout=subprocess.PIPE, text=True) for kind in 'ab']
        a, b = ([int(x) for x in p.communicate(timeout=60)[0].splitlines()[-1].split()] for p in parts)
        self.assertEqual(sorted(a+b), list(range(200)))

    def test_a_recording_must_be_what_it_is_called(self):
        for i in (5, 10):
            (self.out/f'step5/{i:04}.npz').write_text('')
        with mock.patch('tools.recordings.photo_times', return_value=list(range(12))):
            require(self.out, 'Moon_1', 'default')
            with self.assertRaises(SystemExit):
                require(self.out, 'Moon_1', 'precise')
            (self.out/'settings.json').write_text(json.dumps(dict(name='Moon_1', detector='precise')))
            require(self.out, 'Moon_1', 'precise')
            for name, detector in (('Moon_2', 'precise'), ('Moon_1', 'default')):
                with self.assertRaises(SystemExit):
                    require(self.out, name, detector)
        with mock.patch('tools.recordings.photo_times', return_value=list(range(30))), self.assertRaises(SystemExit):
            require(self.out, 'Moon_1', 'precise')


class PosesAtTests(unittest.TestCase):
    def test_repeated_rows_do_not_shift_the_rest(self):
        times = np.array([0, 100, 100, 200, 300])*10**6
        poses = np.zeros((5, 4, 4))
        poses[:, 0, 3] = [0, 1, 1, 2, 3]
        found = poses_at(np.array([0, 100, 200, 300])*10**6+100, times, poses)
        np.testing.assert_array_equal(found[:, 0, 3], [0, 1, 2, 3])

    def test_disagreeing_or_missing_rows_are_refused(self):
        poses = np.zeros((3, 4, 4))
        poses[:, 0, 3] = [0, 1, 2]
        with self.assertRaises(ValueError):
            poses_at([0, 10**8], [0, 10**8, 10**8], poses)
        with self.assertRaises(ValueError):
            poses_at([0, 5*10**7], [0, 10**8, 2*10**8], poses)


if __name__ == '__main__':
    unittest.main()
