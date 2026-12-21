"""Serve the site and the private live view on this computer only.

  python -m tools.serve_site [WEB_DATA] [PORT]
"""
import json
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from tools.live_view import Sessions

SITE = Path(__file__).resolve().parent.parent/'web'
PRIVATE = SITE.parent/'live'  # kept out of web/, so publishing web/ never includes it


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript', '.webp': 'image/webp',
                      '.woff2': 'font/woff2'}

    def __init__(self, *args, data, sessions=None, **kwargs):
        self.data, self.sessions = data, sessions
        super().__init__(*args, directory=str(SITE), **kwargs)

    def translate_path(self, path):
        parts = [p for p in unquote(urlsplit(path).path).split('/') if p]
        if any(p in ('.', '..') or '\\' in p or '\0' in p for p in parts):
            return str(SITE/'missing')
        root = SITE
        if parts[:1] == ['data']:
            root, parts = self.data, parts[1:]
        elif parts[:1] == ['live'] and self.sessions:
            root, parts = self.sessions.root, parts[1:]
        elif len(parts) == 1 and parts[0] in ('live.html', 'live.js', 'live.css'):
            root = PRIVATE
        return str(root.joinpath(*parts))

    def do_GET(self):
        url = urlsplit(self.path)
        if self.sessions and url.path in ('/live/list', '/live/status'):
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            start = q.get('from', '0')
            answer = (self.sessions.list() if url.path == '/live/list'
                      else self.sessions.status(q.get('id', ''), int(start) if start.isdecimal() else 0))
            if answer is None:
                return self.send_error(404)
            body = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

    def end_headers(self):
        fixed = self.path.startswith(('/data/images', '/data/frames', '/vendor')) or (
            self.path.startswith('/live/') and self.path.endswith(('.webp', '.bin')))
        self.send_header('Cache-Control', 'max-age=86400' if fixed else 'no-cache')
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404)

    def log_message(self, *args):
        pass


def main(data='/mnt/e/LuSNAR_results/moon1_web_v1', port='8420'):
    if not (Path(data)/'run.json').is_file():
        raise SystemExit(f'No exported run in {data}. Create one with tools.export_web.')
    with ThreadingHTTPServer(('127.0.0.1', int(port)), partial(Handler, data=Path(data), sessions=Sessions())) as server:
        print(f'Site: http://localhost:{port}   Live view: http://localhost:{port}/live.html', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main(*sys.argv[1:])
