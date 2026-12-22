import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.keyframe_record import check_settings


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
        code = ('import sys,time;from pathlib import Path;from tools.keyframe_record import check_settings;'
                'time.sleep(max(0,float(sys.argv[2])-time.time()));'
                '[check_settings(Path(sys.argv[1])/str(k),dict(seeds=[1])) for k in range(200)]')
        for k in range(200):
            (self.out/str(k)/'step5').mkdir(parents=True)
        import time
        parts = [subprocess.Popen([sys.executable, '-c', code, str(self.out), str(time.time()+4)]) for _ in range(4)]
        self.assertEqual([p.wait(60) for p in parts], [0]*4)
        self.assertEqual(json.loads((self.out/'0/settings.json').read_text()), dict(seeds=[1]))


if __name__ == '__main__':
    unittest.main()
