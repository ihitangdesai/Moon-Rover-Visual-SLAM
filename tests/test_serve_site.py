import unittest
from pathlib import Path
from tools.serve_site import SITE, Handler


class ServeSiteTests(unittest.TestCase):
    def test_paths_stay_inside_site_and_data(self):
        h = Handler.__new__(Handler)
        h.data, h.sessions = Path('/runs/one'), None
        self.assertEqual(h.translate_path('/data/run.json?x=1'), '/runs/one/run.json')
        self.assertEqual(h.translate_path('/site.css'), str(SITE/'site.css'))
        for bad in ('/../x', '/data/../../etc/passwd', '/data/%2e%2e/x', '/data/..%2fx', '/data/a%5cb'):
            self.assertEqual(h.translate_path(bad), str(SITE/'missing'))


if __name__ == '__main__':
    unittest.main()
