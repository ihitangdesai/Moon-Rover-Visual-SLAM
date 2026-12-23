import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.loop_moon import Route, judge, opened


class LoopMoonTests(unittest.TestCase):
    def test_unseen_routes_are_refused(self):
        with TemporaryDirectory() as out:
            for name in ('Moon_5', 'Moon_6', 'Moon_9'):
                with self.assertRaises(SystemExit):
                    Route(out, name)
            (Path(out)/'frozen.json').write_text('{}')
            with self.assertRaises(SystemExit):
                Route(out, 'Moon_6')
            (Path(out)/'frozen.json').write_text('{"opens": ["Moon_6", "Moon_8"]}')
            self.assertTrue(opened(out, 'Moon_6'))
            for name in ('Moon_5', 'Moon_7', 'Moon_8', 'Moon_9'):
                with self.assertRaises(SystemExit):
                    Route(out, name)

    def test_marks(self):
        def row(end=.3, ate=.2, **loop):
            loops = [dict(dict(false=False, drift=.1, D=.5), **loop)] if loop != dict(none=1) else []
            return {'with': dict(end=end, ate=ate), 'without': dict(end=.8, ate=.21), 'loops': loops}
        self.assertTrue(all(judge([row() for _ in range(5)])['marks'].values()))
        self.assertTrue(all(judge([row()]*4+[row(none=1)])['marks'].values()))
        fails = lambda rows: [k for k, ok in judge(rows)['marks'].items() if not ok]
        self.assertEqual(fails([row()]*3+[row(none=1)]*2), ['true_loop_in_4_of_5'])
        self.assertEqual(fails([row()]*4+[row(false=True)]), ['no_false_loop'])
        self.assertEqual(fails([row()]*4+[row(drift=.6)]), ['drift_below_D'])
        self.assertEqual(fails([row(end=.6)]*5), ['end_30_percent_lower'])
        self.assertEqual(fails([row(ate=.3)]*5), ['ate_no_worse'])
        self.assertEqual(fails([row()]*4+[None]), ['no_seed_lost'])


if __name__ == '__main__':
    unittest.main()
