#!/usr/bin/env python3
"""Tiny static server for the Neuron Activation Explorer.

Serves this folder, and answers /dataset.json by streaming the capture from
--data (default: $XDG_DATA_HOME/tensorfold/neuron-ui/dataset.json, i.e.
~/.local/share/tensorfold/neuron-ui/dataset.json). No dependencies, no writes.

    python3 tools/neuron_ui/serve.py            # http://127.0.0.1:8787/
    python3 tools/neuron_ui/serve.py --port 9000 --data /path/to/capture.json
    python3 tools/neuron_ui/serve.py --open     # also open a browser
"""
from __future__ import annotations

import argparse
import functools
import http.server
import os
import socketserver
import sys
import threading
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path(
    os.environ.get(
        "XDG_DATA_HOME",
        os.path.expanduser("~/.local/share"),
    )
) / "tensorfold" / "neuron-ui" / "dataset.json"


class Handler(http.server.SimpleHTTPRequestHandler):
    data_path: Path = DEFAULT_DATA

    def do_GET(self):  # noqa: N802 (stdlib naming)
        if self.path.split("?", 1)[0] in ("/dataset.json", "/data.json"):
            self._serve_dataset()
            return
        super().do_GET()

    def do_HEAD(self):  # noqa: N802
        if self.path.split("?", 1)[0] in ("/dataset.json", "/data.json"):
            self._serve_dataset(head_only=True)
            return
        super().do_HEAD()

    def _serve_dataset(self, head_only: bool = False) -> None:
        path = self.data_path
        if not path.is_file():
            body = (
                '{"error":"dataset not found","path":"%s"}'
                % str(path).replace('"', '\\"')
            ).encode()
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
            return
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if head_only:
            return
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        if self.path.split("?", 1)[0] in ("/dataset.json", "/data.json"):
            return
        super().log_message(format, *args)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA,
                    help="path to the normalized dataset.json (default: %(default)s)")
    ap.add_argument("--port", type=int, default=8787, help="port (default: 8787; 0 picks a free one)")
    ap.add_argument("--bind", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    ap.add_argument("--open", action="store_true", help="open the UI in a browser")
    args = ap.parse_args(argv)

    data = args.data.expanduser().resolve()
    if not data.is_file():
        print(f"warning: dataset not found at {data}", file=sys.stderr)
        print("         the UI will show its friendly 'dataset not loaded' screen;", file=sys.stderr)
        print("         pass --data /path/to/dataset.json to point it elsewhere.", file=sys.stderr)

    Handler.data_path = data
    socketserver.TCPServer.allow_reuse_address = True
    handler = functools.partial(Handler, directory=str(HERE))
    with socketserver.ThreadingTCPServer((args.bind, args.port), handler) as httpd:
        port = httpd.server_address[1]
        url = f"http://{args.bind}:{port}/index.html"
        print(f"Neuron UI  ->  {url}")
        print(f"dataset    ->  {data}")
        print("Ctrl-C to stop.")
        if args.open:
            threading.Timer(0.4, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
