import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tools import window_check
from tools.tilt_record import SEEDS


class WindowCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run, self.more = Path(tmp.name)/'run', Path(tmp.name)/'more'
        self.run.mkdir(), self.more.mkdir()
        self.settings(self.run, name='Moon_1', detector='precise', seed=42, window=5)
        self.settings(self.more, name='Moon_1', detector='precise', seeds=list(SEEDS), gaps=[10, 15])
        (self.run/'poses.jsonl').write_text(''.join(json.dumps(dict(
            id=i, source=(i-1)//5*5, state='TRACKING', kept=0, latency=1., stages=dict(window=1.) if i % 5 == 0 else {},
            T=np.eye(4).tolist()))+'\n' for i in range(1, 11)))

    def settings(self, folder, **values):
        (folder/'settings.json').write_text(json.dumps(values))

    def check(self, photos=11):
        out, text = self.run/'out.json', io.StringIO()
        lost = None, None, dict(lost=2)
        with mock.patch.multiple(window_check, require=mock.DEFAULT, photo_times=lambda n: list(range(photos)),
                                 drive=lambda *a: lost, match=len), \
                mock.patch.object(window_check, 'ProcessPoolExecutor') as pool, contextlib.redirect_stdout(text):
            pool.return_value.__enter__.return_value.map = lambda f, jobs, chunksize: [{42: None} for _ in jobs]
            window_check.main(self.run, 'five', self.more, 'Moon_1', out)
        return json.loads(out.read_text()), text.getvalue()

    def test_a_loss_in_the_recording_is_reported(self):
        result, text = self.check()
        self.assertEqual((result['offline_lost'], result['equal'], result['missing']), (2, False, 0))
        self.assertNotIn('NOT SCORED', text)

    def test_missing_photos_are_reported(self):
        result, text = self.check(photos=12)
        self.assertEqual(result['missing'], 1)
        self.assertIn('NOT SCORED: the last 1 photos', text)

    def test_other_recordings_are_refused(self):
        self.settings(self.more, name='Moon_2', detector='precise', seeds=list(SEEDS), gaps=[10, 15])
        with self.assertRaises(SystemExit):
            self.check()
        self.setUp()
        self.settings(self.run, name='Moon_1', detector='precise', seed=42, window=4)
        with self.assertRaises(SystemExit):
            self.check()


if __name__ == '__main__':
    unittest.main()
