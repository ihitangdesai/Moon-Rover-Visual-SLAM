import json
import os
import tempfile
import threading
import unittest
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from tools.progress import MOST, ROOT, Handler, Run, processes

START = 1_000_000


class ProgressTests(unittest.TestCase):
    """Two drives side by side, then three looks one after the other, then a check. Times in minutes from the start."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.time, self.running = Path(tmp.name), 0, [(['bash', 'all.sh', 'first'], START)]
        (self.root/'out').mkdir()
        part = lambda name, minutes, **more: dict(name=name, kind=name[0], file=str(self.root/'out'/name), minutes=minutes, words=['tools.work', name], **more)
        look = dict(log=str(self.root/'log.txt'), pattern=r'look (\d+):', first=2, text='look {} of 5')
        steps = [dict(name='Drive', what='', minutes=10, parts=[part('a1', 5), part('b1', 10)]),
                 dict(name='Look', what='', minutes=0, one_by_one=True, parts=[part('c1', 20, **look), part('c2', 20), part('d1', 10)]),
                 dict(name='Check', what='', minutes=1, parts=[part('e.json', 1, must='go_on', if_not='It ends here')])]
        (self.root/'plan.json').write_text(json.dumps(dict(title='A run', what='', alive='all.sh', began=START, groups=[dict(name='All', what='', steps=steps)])))
        self.run_ = Run(self.root/'plan.json', lambda: self.running, lambda: START+60*self.time)

    def finish(self, name, minute, text=''):
        file = self.root/'out'/name
        file.write_text(text)
        os.utime(file, (START+60*minute,)*2)

    def at(self, minute, *working):
        """Status at this time. working: (name, minute in which it began)."""
        self.time, self.running = minute, self.running[:1]+[(['python', '-m', 'tools.work', n, '7'], START+60*t) for n, t in working]
        return self.run_.status()

    def test_the_roadmap_on_the_page_is_the_one_in_the_docs(self):
        rows = [line.split('|')[1:3] for line in (ROOT/'docs/ROADMAP.md').read_text().splitlines() if line.startswith('| ') and line[2].isdigit()]
        docs = {step.split('.')[0].strip(): state for step, state in rows}
        page = {x['step']: x['state'] for x in json.loads((ROOT/'live/roadmap.json').read_text())}
        self.assertEqual([x for x in page if x != 'C++'], list(docs))
        words = {'done': ('**Done', '**Final test passed'), 'running': ('In progress',), 'waiting': ('To do',), 'later': ('Later',)}
        for step, state in docs.items():
            self.assertTrue(state.strip().startswith(words[page[step]]), step)

    def test_from_the_first_part_to_the_last(self):
        s = self.at(4, ('a1', 0), ('b1', 0))
        self.assertEqual((s['state'], s['current']['name'], [p['name'] for p in s['current']['parts']]), ('running', 'Drive', ['a1', 'b1']))
        self.assertAlmostEqual(s['groups'][0]['steps'][0]['share'], (4+4)/15)
        self.assertAlmostEqual(s['end'], START+60*(4+10*7/15+50+1))
        self.finish('a1', 5)
        self.finish('b1', 12)
        (self.root/'log.txt').write_text('c1 look 2: 5 views\nc1 look 3: 7 views\n')
        s = self.at(32, ('c1', 12))
        drive, look, _ = s['groups'][0]['steps']
        self.assertEqual((drive['state'], drive['end'], look['state'], look['done'], look['of']), ('done', START+720, 'running', 0, 3))
        self.assertEqual((s['current']['parts'][0]['more'], s['current']['parts'][0]['share'], s['current']['since']), ('look 4 of 5', MOST, START+720))  # it takes longer than planned
        self.finish('c1', 42)
        s = self.at(42)
        self.assertEqual([p['state'] for p in s['groups'][0]['steps'][1]['parts']], ['done', 'waiting', 'waiting'])
        self.assertAlmostEqual(s['end'], START+60*(42+30+10+1))  # the next of its kind will take as long as this one did
        self.finish('c2', 72)
        self.finish('d1', 80)
        self.finish('e.json', 81, '{"go_on": true}')
        s = self.at(90)
        self.assertEqual((s['state'], s['share'], s['end'], s['current']), ('finished', 1, START+60*81, None))

    def test_two_groups_side_by_side(self):
        plan = json.loads((self.root/'plan.json').read_text())
        part = lambda name, minutes: dict(name=name, kind=name[0], file=str(self.root/'out'/name), minutes=minutes, words=['tools.work', name])
        other = [dict(name='Copy', what='', minutes=30, parts=[part('f1', 30)]), dict(name='Last look', what='', minutes=0, one_by_one=True, parts=[part('g1', 5), part('g2', 5)])]
        (self.root/'plan.json').write_text(json.dumps(dict(plan, side_by_side=True, groups=plan['groups']+[dict(name='Other', what='', steps=other)])))
        s = self.at(4, ('a1', 0), ('b1', 0), ('f1', 0))
        self.assertEqual([[x['state'] for x in g['steps']] for g in s['groups']], [['running', 'waiting', 'waiting'], ['running', 'waiting']])
        self.assertEqual((s['current']['group'], s['current']['name'], [p['name'] for p in s['current']['parts']]), ('All', 'Drive, Other: Copy', ['a1', 'b1', 'f1']))
        self.assertAlmostEqual(s['end'], START+60*(4+10*7/15+50+1))  # the longer one, not the sum
        self.assertAlmostEqual(s['share'], 10*8/15/61)
        self.finish('f1', 30)
        self.finish('g1', 38)
        self.finish('g2', 46)
        s = self.at(47, ('a1', 0), ('b1', 0))
        self.assertEqual((s['state'], s['current']['name'], [x['state'] for x in s['groups'][1]['steps']], s['groups'][1]['steps'][1]['end']), ('running', 'Drive', ['done', 'done'], START+60*46))
        for k, name in enumerate(('a1', 'b1', 'c1', 'c2', 'd1')):
            self.finish(name, 50+k)
        self.finish('e.json', 60, '{"go_on": true}')
        s = self.at(61)
        self.assertEqual((s['state'], s['end'], s['share']), ('finished', START+60*60, 1.))

    def test_when_it_stands_still_or_ends_early(self):
        self.finish('a1', 5)
        self.running.clear()
        s = self.at(6)
        self.assertEqual((s['state'], s['current']['parts']), ('still', []))
        self.running.insert(0, (['bash', 'all.sh'], START))
        for name, minute in (('b1', 10), ('c1', 30), ('c2', 1000), ('d1', 1010)):
            self.finish(name, minute)
        self.finish('e.json', 1011, '{"go_on": false}')
        s = self.at(1012)
        self.assertEqual((s['state'], s['ended']), ('ended', 'It ends here'))
        self.assertEqual(s['groups'][0]['steps'][1]['minutes'], 20+20+10)  # the night in between says nothing about c2

    def test_only_the_page_is_given_out(self):
        self.at(1)
        with ThreadingHTTPServer(('127.0.0.1', 0), partial(Handler, run=self.run_)) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            site = f'http://127.0.0.1:{server.server_port}'
            self.assertIn(b'<title>Progress', urlopen(site+'/').read())
            self.assertEqual(json.loads(urlopen(site+'/status').read())['title'], 'A run')
            self.assertGreater(len(urlopen(site+'/vendor/schola-bold.otf').read()), 1000)
            for path in ('/README.md', '/../README.md', '/live/', '/vendor/'):
                with self.assertRaises(HTTPError) as problem:
                    urlopen(site+path)
                self.assertEqual(problem.exception.code, 404)
                problem.exception.close()
            server.shutdown()

    def test_this_process_is_found(self):
        self.assertTrue(any('unittest' in ' '.join(words) or 'test_progress' in ' '.join(words) for words, _ in processes()))


if __name__ == '__main__':
    unittest.main()
