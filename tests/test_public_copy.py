import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools.public_copy import main


class PublicCopyTests(unittest.TestCase):
    def repo(self, url):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        for name, text in (('README.md', 'See [it](X_REPORT.md).\n'), ('X_REPORT.md', 'x\n'), ('.gitignore', '\n')):
            (d/name).write_text(text)
        for a in (['init', '-q'], ['add', '-A'], ['remote', 'add', 'origin', url]):
            subprocess.run(['git', '-C', str(d), *a], check=True)
        return d

    def test_reports_leave_and_links_become_text(self):
        d = self.repo('https://github.com/a/b.git')
        with mock.patch('builtins.print'):
            main(d)
        self.assertEqual([p.name for p in d.glob('*.md')], ['README.md'])
        self.assertEqual((d/'README.md').read_text(), 'See it.\n')

    def test_refuses_anything_but_a_clean_github_checkout(self):
        local = self.repo('/mnt/c/somewhere')
        extra = self.repo('https://github.com/a/b.git')
        (extra/'CLAUDE.md').write_text('only copy')
        for d in (local, extra):
            with self.assertRaises(SystemExit):
                main(d)
            self.assertTrue((d/'X_REPORT.md').exists())


if __name__ == '__main__':
    unittest.main()
