import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import record_drives
from tools.record_drives import Route


class RouteTests(unittest.TestCase):
    def test_only_used_routes_open(self):
        for name in ('KITTI_07', 'KITTI_10', 'Moon_6', 'Moon_7', 'Moon_8', 'Moon_9', 'Back_6'):
            with self.assertRaises(SystemExit):
                Route(name)

    def test_a_drive_out_and_back_takes_the_way_out_from_the_whole_route(self):
        """Two photos in between were driven before. Way back: photo numbers go down, times still go up."""
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            for side in ('image0', 'image1'):
                (root/'lusnar/Moon_2'/side/'color').mkdir(parents=True)
                for k in range(40):
                    (root/'lusnar/Moon_2'/side/'color'/f'{1000+k}.png').touch()
            plan = dict(route='Moon_2', photos=[10, 15, 20, 25, 22, 17, 12], out=4, allowed=[False]*5+[True]*2)
            (root/'loop_closure_v1/stage1b').mkdir(parents=True)
            (root/'loop_closure_v1/stage1b/drives.json').write_text(json.dumps([plan]))
            with mock.patch.multiple(record_drives, RESULTS=root, LUSNAR=root/'lusnar', OWN=root/'own', EARLIER=root/'earlier'), \
                    mock.patch('tools.relief_run.LUSNAR', root/'lusnar'):
                r = Route('Back_0')
                self.assertEqual([f[1].name for f in r.files], [f'{1000+k}.png' for k in plan['photos']])
                self.assertEqual((r.count, r.name, r.road, r.times), (7, 'Back_0', False, list(range(7))))
                self.assertEqual(r.motion(1), root/'earlier/Moon_2/000003.npz')  # photo 15 is key photo 3 of the whole route
                self.assertEqual(r.motion(3), root/'earlier/Moon_2/000005.npz')
                self.assertEqual(r.motion(4), root/'own/Back_0/000004.npz')


if __name__ == '__main__':
    unittest.main()
