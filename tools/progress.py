"""A private page that tells how far a long run is, and when it will be done.

  python -m tools.progress PLAN.json [PORT]      http://localhost:8421

The plan names the steps of a run, the file that every part leaves behind, and how long it should take. The page looks only at which
files exist, at the last lines of the logs and at which processes work. It never opens a result, so nothing about its quality shows
before it is judged. The plan is read again whenever it changes. Below the run stands the whole roadmap, from live/roadmap.json.

  title, what       what runs, in plain words
  alive             name of the program that starts everything. Without it the run stands still
  message           shown on top, if there is one
  stages            [name, state, words] of the larger work that this run belongs to
  side_by_side      true if the groups run at the same time. Otherwise they follow each other
  groups            name, words, steps. Steps follow each other: name, what, minutes, parts, and one_by_one if parts do not run side by side
  parts             name, seed, kind (parts of one kind take equally long), file, minutes, words (of its command line), and if wanted log, pattern and
                    text to tell more about it, or must: a value in its JSON file without which the run ends here
"""
import json
import os
import re
import sys
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
FILES = {'/': ROOT/'live/progress.html', '/roadmap.json': ROOT/'live/roadmap.json', **{f'/vendor/schola-{k}.otf': ROOT/f'web/vendor/schola-{k}.otf' for k in ('regular', 'bold')}}
KINDS = {'.html': 'text/html; charset=utf-8', '.json': 'application/json', '.otf': 'font/otf'}
FRESH = 3  # seconds that an answer is good for, so that many open pages cost nothing
MOST = .95  # share that a part shows at most before its file is there


def processes():
    """[(words of the command line, start in seconds since 1970)]."""
    out, tick = [], os.sysconf('SC_CLK_TCK')
    boot = next(int(x.split()[1]) for x in Path('/proc/stat').read_text().splitlines() if x.startswith('btime'))
    for pid in filter(str.isdecimal, os.listdir('/proc')):
        try:
            words = Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace').split('\0')
            out.append((words, boot+int(Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()[19])/tick))
        except (OSError, IndexError):  # it ended just now
            continue
    return out


class Run:
    def __init__(self, plan, processes=processes, now=time.time):
        self.file, self.processes, self.now, self.ends, self.lock, self.answer = Path(plan), processes, now, {}, threading.Lock(), (0, None)

    def status(self):
        with self.lock:
            if self.answer[1] is None or self.now()-self.answer[0] >= FRESH:
                self.answer = self.now(), self._status()
            return self.answer[1]

    def _find(self, parts):
        """When each part was finished. Folders are listed, because asking for every single missing file is slow on a Windows disk."""
        there = {}
        for file in {p['file'] for p in parts}-set(self.ends):
            folder, name = os.path.split(file)
            if folder not in there:
                try:
                    there[folder] = set(os.listdir(folder))
                except OSError:
                    there[folder] = set()
            if name in there[folder]:
                self.ends[file] = os.stat(file).st_mtime

    def _status(self):
        plan, now, running = json.loads(self.file.read_text()), self.now(), self.processes()
        steps = [s for g in plan['groups'] for s in g['steps']]
        self._find([p for s in steps for p in s['parts']])
        alive = any(Path(w).name == plan['alive'] for words, _ in running for w in words if '\n' not in w and len(w) < 4096)
        took, before, beside = {}, plan['began'], plan.get('side_by_side')
        firsts = [id(g['steps'][0]) for g in plan['groups']] if beside else []
        for s in steps:  # how long the parts really took that ran one after the other
            before = plan['began'] if id(s) in firsts else before
            ends = sorted((self.ends[p['file']], p['kind'], p['minutes']) for p in s['parts'] if p['file'] in self.ends)
            for end, kind, minutes in ends if s.get('one_by_one') else ():
                if 0 < end-before < 180*minutes:  # else there was a break
                    took.setdefault(kind, []).append((end-before)/60)
                before = end
            before = max([before]+[x[0] for x in ends])
        ended, clock, whole, done, current, groups, last, tracks = '', now, 0, 0, None, [], plan['began'], []
        for g in plan['groups']:
            if beside:  # every group has a time of its own
                clock, whole, done, current, last = now, 0, 0, None, plan['began']
            rows = []
            for s in g['steps']:
                parts = [self._part(p, median(took.get(p['kind'], [p['minutes']])), running if alive else (), now) for p in s['parts']]
                finished, work = sum(p['state'] == 'done' for p in parts), sum(p['minutes'] for p in parts)
                share = sum(p['share']*p['minutes'] for p in parts)/work
                minutes = work if s.get('one_by_one') else s['minutes']
                state = 'done' if finished == len(parts) else 'waiting' if current or ended else 'running'
                if state == 'running':
                    current = dict(name=s['name'], what=s['what'], group=g['name'], since=last, parts=[p for p in parts if p['state'] == 'running'])
                clock += 0 if state == 'done' else max(60*minutes*(1-share), 20)
                last = max([last]+[self.ends[p['file']] for p in s['parts'] if p['file'] in self.ends])
                rows.append(dict(name=s['name'], what=s['what'], state=state, done=finished, of=len(parts), share=share, minutes=minutes, end=last if state == 'done' else clock,
                                 parts=[{k: p[k] for k in ('name', 'seed', 'state')} for p in parts]))
                whole, done = whole+minutes, done+share*minutes
                for p in s['parts']:
                    if 'must' in p and p['file'] in self.ends and not json.loads(Path(p['file']).read_text())[p['must']]:
                        ended = p['if_not']
            groups.append(dict(name=g['name'], what=g['what'], steps=rows))
            tracks.append((clock if current else last, whole, done, last, current))
        if beside:
            going = sorted((t for t in tracks if t[4]), key=lambda t: -t[0])  # the one that ends last sets the time
            clock, whole, done = (going or [max(tracks, key=lambda t: t[0])])[0][:3]
            last, current = max(t[3] for t in tracks), going[0][4] if going else None
            if len(going) > 1:
                current = dict(current, name=', '.join([current['name']]+[f"{t[4]['group']}: {t[4]['name']}" for t in going[1:]]), parts=[p for t in going for p in t[4]['parts']])
        state = 'ended' if ended else 'finished' if not current else 'running' if alive else 'still'
        return dict(title=plan['title'], what=plan['what'], message=plan.get('message', ''), stages=plan.get('stages', []), state=state, ended=ended, now=now, began=plan['began'],
                    share=1. if state == 'finished' else done/whole, end=last if state == 'finished' else clock, last=last, current=current, groups=groups)

    def _part(self, p, minutes, running, now):
        out = dict(name=p['name'], seed=p.get('seed', ''), minutes=minutes, state='waiting', share=0., more='')
        if p['file'] in self.ends:
            return dict(out, state='done', share=1.)
        began = [t for words, t in running if p.get('words') and set(p['words']) <= set(words)]
        if not began:
            return out
        if 'log' in p:
            try:
                found = re.findall(p['pattern'], Path(p['log']).read_text(errors='replace'))
            except OSError:
                found = []
            out['more'] = p['text'].format(int(found[-1])+1 if found else p['first'])
        return dict(out, state='running', began=min(began), share=min(max(now-min(began), 0)/60/minutes, MOST))


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, run, **kwargs):
        self.run = run
        super().__init__(*args, **kwargs)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/status':
            body, kind = json.dumps(self.run.status()).encode(), 'application/json'
        elif path in FILES:
            body, kind = FILES[path].read_bytes(), KINDS[FILES[path].suffix]
        else:
            return self.send_error(404)
        self.send_response(200)
        for name, value in (('Content-Type', kind), ('Content-Length', str(len(body))), ('Cache-Control', 'max-age=86400' if kind == 'font/otf' else 'no-cache')):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main(plan, port='8421'):
    run = Run(plan)
    run.status()  # a broken plan shows at once
    with ThreadingHTTPServer(('127.0.0.1', int(port)), partial(Handler, run=run)) as server:
        print(f'Progress: http://localhost:{port}', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main(*sys.argv[1:])
