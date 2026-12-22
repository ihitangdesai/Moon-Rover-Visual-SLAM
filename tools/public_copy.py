"""Prepare a checkout for GitHub: experiment plans and reports stay on the laptop. python -m tools.public_copy CHECKOUT

Removes the root *.md files except KEEP, and turns links to them into plain text. Run it only on a separate checkout.
"""
import re
import subprocess
import sys
from pathlib import Path

KEEP = {'README.md', 'CHANGELOG.md', 'CONTRIBUTING.md'}


def main(folder):
    root = Path(folder).resolve()
    if root == Path(__file__).resolve().parents[1]:
        raise SystemExit('Refusing to remove reports from the working repository')
    git = lambda *a: subprocess.run(['git', '-C', str(root), *a], capture_output=True, text=True, check=True).stdout
    if 'github.com' not in git('remote', 'get-url', 'origin') or git('ls-files', '--others', '--', '*.md'):
        raise SystemExit('Expected a checkout of the GitHub repository without untracked .md files')
    gone = {p.name for p in root.glob('*.md')}-KEEP
    for name in gone:
        (root/name).unlink()

    def unlink(m):
        return m[1] if Path(m[2].split('#')[0]).name in gone else m[0]
    for p in [*root.glob('*.md'), *root.glob('docs/**/*.md')]:
        text = p.read_text()
        new = re.sub(r'\[([^\]]*)\]\(([^)\s]+)\)', unlink, text)
        if p.name == 'README.md' and p.parent == root:
            new = new.replace(' Conditions and limits\n', '\n')
            new = re.sub(r"\| `\*_PLAN\.md`.*\n", '', new)
        new = re.sub(r'\nThe milestone list in REALTIME_M1_REPORT.*\n', '\n', new).rstrip('\n')+'\n'
        new = new.replace('Outcomes are short. The report holds the conditions and limits.', 'Short outcomes. The full reports are not in this repository.')
        if new != text:
            p.write_text(new)
    ignore = root/'.gitignore'
    rule = '\n# Experiment plans and reports are kept locally\n/*.md\n'+''.join(f'!/{k}\n' for k in sorted(KEEP))
    if rule not in ignore.read_text():
        ignore.write_text(ignore.read_text().rstrip('\n')+'\n'+rule)
    print(f'{len(gone)} files removed')


if __name__ == '__main__':
    main(sys.argv[1])
