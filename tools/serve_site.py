"""Serve the replay site on this computer only.

  python -m tools.serve_site [WEB_DATA] [PORT]
"""
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

SITE = Path(__file__).resolve().parent.parent/'web'


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript', '.webp': 'image/webp',
                      '.woff2': 'font/woff2'}

    def __init__(self, *args, data, **kwargs):
        self.data = data
        super().__init__(*args, directory=str(SITE), **kwargs)

    def translate_path(self, path):
        parts = [p for p in unquote(urlsplit(path).path).split('/') if p]
        if any(p in ('.', '..') or '\\' in p or '\0' in p for p in parts):
            return str(SITE/'missing')
        root, parts = (self.data, parts[1:]) if parts[:1] == ['data'] else (SITE, parts)
        return str(root.joinpath(*parts))

    def end_headers(self):
        fixed = self.path.startswith(('/data/images', '/data/frames', '/vendor'))
        self.send_header('Cache-Control', 'max-age=86400' if fixed else 'no-cache')
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404)

    def log_message(self, *args):
        pass


def main(data='/mnt/e/LuSNAR_results/moon1_web_v1', port='8420'):
    if not (Path(data)/'run.json').is_file():
        raise SystemExit(f'No exported run in {data}. Create one with tools.export_web.')
    with ThreadingHTTPServer(('127.0.0.1', int(port)), partial(Handler, data=Path(data))) as server:
        print(f'Replay: http://localhost:{port}', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main(*sys.argv[1:])
