import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class DocsTests(unittest.TestCase):
    def test_links_resolve(self):
        broken = []
        for doc in [*ROOT.glob('docs/*.md'), ROOT/'README.md', ROOT/'CONTRIBUTING.md', ROOT/'CHANGELOG.md']:
            for link in re.findall(r'\]\(([^)#\s]+)', doc.read_text()):
                if '://' not in link and not (doc.parent/link).exists():
                    broken.append(f'{doc.name}: {link}')
        self.assertEqual(broken, [])

    def test_every_study_is_indexed(self):
        index = (ROOT/'docs/EXPERIMENTS.md').read_text()
        other = {'README.md', 'CONTRIBUTING.md', 'CHANGELOG.md', 'CLAUDE.md', 'HANDOVER.md', 'RECOMMENDATIONS.md', 'CODE_LEFT.md'}
        missing = [p.name for p in ROOT.glob('*.md')
                   if p.name not in other and not p.name.endswith('_PLAN.md') and f'../{p.name})' not in index]
        self.assertEqual(missing, [])


if __name__ == '__main__':
    unittest.main()
