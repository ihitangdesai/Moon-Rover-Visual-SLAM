import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tools.run_parts import run


class RunPartsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def go(self, commands, free, most=6, **k):
        with mock.patch('builtins.print'):
            return run(commands, 1.5, most, self.d/'logs', free=free, pause=.02, **k)

    def test_new_parts_count_at_full_size(self):
        """8 GB free fits three parts of 1.5 GB beside the 3 GB reserve, even before they have grown."""
        started = self.d/'n'
        commands = [f"bash -c 'echo x >> {started}; sleep .6'"]*6
        seen = []

        def free():
            seen.append(len(started.read_text().split()) if started.exists() else 0)
            return 8.
        begin = time.monotonic()
        self.assertEqual(self.go(commands, free), ([], 0))
        self.assertEqual(max(n for n in seen[:15]), 3)
        self.assertGreater(time.monotonic()-begin, 1.1)

    def test_low_memory_stops_the_newest_and_runs_it_again(self):
        levels = iter([14.]*4+[1.])
        commands = [f"bash -c 'sleep .3; echo {k} >> {self.d}/done'" for k in range(3)]
        failed, stops = self.go(commands, lambda: next(levels, 14.), settle=0.)
        self.assertEqual((failed, stops), ([], 1))
        self.assertEqual(sorted((self.d/'done').read_text().split()), ['0', '1', '2'])

    def test_refuses_to_start_without_room(self):
        with self.assertRaises(MemoryError):
            self.go(['true'], lambda: 4.)

    def test_failures_are_reported(self):
        self.assertEqual(self.go(['true', 'false'], lambda: 14.), (['false'], 0))


if __name__ == '__main__':
    unittest.main()
