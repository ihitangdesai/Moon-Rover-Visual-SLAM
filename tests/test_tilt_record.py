import json
import tempfile
import unittest
from pathlib import Path

from tools.tilt_record import SEEDS, finished


class ResumeTests(unittest.TestCase):
    def test_incomplete_frames_are_recorded_again(self):
        rows = [dict(target=t, step=s, seed=x) for t in (11, 12, 13, 14, 15, 16) for s in ((1, 5) if t == 15 else (1,)) for x in SEEDS]
        text = ''.join(json.dumps(r)+'\n' for r in rows)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'edges_0010.jsonl'
            self.assertEqual(finished(f, 10), 10)
            f.write_text(text)
            self.assertEqual(finished(f, 10), 16)
            self.assertEqual(f.read_text(), text)
            f.write_text(text[:-20])  # cut inside the last row
            self.assertEqual(finished(f, 10), 15)
            self.assertEqual(len(f.read_text().splitlines()), 30)
            f.write_text(''.join(json.dumps(r)+'\n' for r in rows[:22]))  # frame 15 half written
            self.assertEqual(finished(f, 10), 14)


if __name__ == '__main__':
    unittest.main()
