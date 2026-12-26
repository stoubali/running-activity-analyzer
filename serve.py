"""Local web server for Synceda (Phase 5, step 2).

Serves the static frontend and the POST /api/analyze endpoint on
127.0.0.1:8765. Standard library only.
"""
import argparse
import errno
import http.server
import json
import os
import socket
import sys
import urllib.parse
from pathlib import Path

import analyze_request

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
SOCKET_TIMEOUT = 30
ALLOWED_DIRS = ("css", "js", "assets", "tools")
DRAIN_CHUNK = 64 * 1024
MAX_DRAIN_BYTES = 100 * 1024 * 1024

CONTENT_TYPES = {
    ".html": "text/html",
    ".css": "text/css",
    ".js": "text/javascript",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".woff2": "font/woff2",
    ".ico": "image/x-icon",
}


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    allow_reuse_address = False

    def server_bind(self):
        exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
        if exclusive is not None:
            self.socket.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        super().server_bind()


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "Synceda"

    def setup(self):
        super().setup()
        try:
            self.request.settimeout(SOCKET_TIMEOUT)
        except OSError:
            pass

    def log_message(self, *args):
        pass

    # -- plumbing ---------------------------------------------------------

    def _port(self):
        return self.server.server_address[1]

    def _host_ok(self):
        host, port = self.server.server_address[:2]
        return self.headers.get("Host") == "%s:%d" % (host, port)

    def _respond(self, status, body=b"", ctype=None, headers=None,
                 head=False, length=None, close=False):
        if isinstance(body, str):
            body = body.encode("utf-8")
        extra = {"Cache-Control": "no-store"}
        if headers:
            extra.update(headers)
        if close:
            extra["Connection"] = "close"
            self.close_connection = True
        self.send_response(status)
        if ctype is not None:
            self.send_header("Content-Type", ctype)
        self.send_header("Content-Length",
                         str(len(body) if length is None else length))
        for key, value in extra.items():
            self.send_header(key, value)
        self.end_headers()
        if body and not head:
            self.wfile.write(body)
        self._log(status)

    def _json_error(self, status, code, close=False):
        return self._respond(status, json.dumps({"error": code}),
                             "application/json", close=close)

    def _forbidden(self):
        self._respond(403, "Open Synceda at http://127.0.0.1:%d/" % self._port(),
                      "text/plain", close=True)

    def _log(self, status):
        path = self.path.split("?", 1)[0]
        print("%s %s %d" % (self.command, path, status), flush=True)

    def _log_500(self):
        import traceback
        exc = sys.exc_info()[1]
        tb = traceback.extract_tb(sys.exc_info()[2])
        locs = ", ".join("%s:%d" % (f.filename, f.lineno) for f in tb)
        print("500 %s at %s" % (type(exc).__name__, locs), flush=True)

    def _run(self, fn):
        try:
            fn()
        except Exception:
            self._log_500()
            try:
                self._json_error(500, "server_error", close=True)
            except Exception:
                pass

    # -- endpoints --------------------------------------------------------

    def do_GET(self):
        if not self._host_ok():
            return self._forbidden()
        self._run(lambda: self._static(head=False))

    def do_HEAD(self):
        if not self._host_ok():
            return self._forbidden()
        self._run(lambda: self._static(head=True))

    def do_POST(self):
        if not self._host_ok():
            return self._forbidden()
        if self.path.split("?", 1)[0] != "/api/analyze":
            return self._respond(404)
        self._run(self._analyze)

    def _analyze(self):
        plan = self.headers.get("X-Synceda-Plan")
        if plan is None:
            return self._json_error(400, "missing_plan", close=True)
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return self._json_error(411, "length_required", close=True)
        try:
            length = int(raw_len)
        except ValueError:
            return self._json_error(400, "bad_request", close=True)
        if length < 0:
            return self._json_error(400, "bad_request", close=True)
        if length > analyze_request.MAX_UPLOAD_BYTES:
            self._drain(length)
            return self._json_error(413, "too_large", close=True)
        body = self.rfile.read(length)
        if len(body) < length:
            return self._json_error(400, "bad_request", close=True)
        result = analyze_request.analyze_request(body, plan)
        self._respond(200, result, "application/json")

    def _drain(self, declared):
        left = declared
        drained = 0
        read1 = getattr(self.rfile, "read1", None) or self.rfile.read
        while left > 0 and drained < MAX_DRAIN_BYTES:
            want = min(DRAIN_CHUNK, left, MAX_DRAIN_BYTES - drained)
            try:
                chunk = read1(want)
            except Exception:
                break
            if not chunk:
                break
            drained += len(chunk)
            left -= len(chunk)

    # -- static files -----------------------------------------------------

    def _static(self, head=False):
        path = urllib.parse.unquote(self.path.split("?", 1)[0])
        if "\\" in path:
            return self._respond(404)
        root = os.path.realpath(self.server.frontend_dir)
        segs = [s for s in path.split("/") if s != ""]
        if path == "/":
            rel, base = ["index.html"], root
        else:
            if (not segs or segs[0] not in ALLOWED_DIRS or len(segs) < 2
                    or any(s.startswith(".") for s in segs)):
                return self._respond(404)
            rel, base = segs, os.path.realpath(os.path.join(root, segs[0]))
        full = os.path.realpath(os.path.join(root, *rel))
        if full != base and not full.startswith(base + os.sep):
            return self._respond(404)
        if not os.path.isfile(full):
            return self._respond(404)
        ctype = CONTENT_TYPES.get(os.path.splitext(full)[1].lower(),
                                  "application/octet-stream")
        if head:
            return self._respond(200, b"", ctype, head=True,
                                 length=os.path.getsize(full))
        with open(full, "rb") as f:
            data = f.read()
        self._respond(200, data, ctype)


def make_server(frontend_dir, port):
    server = _Server((HOST, port), _Handler)
    server.frontend_dir = Path(frontend_dir)
    return server


def _default_frontend():
    return Path(__file__).resolve().parent.parent / "synceda-frontend"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the Synceda local server.")
    parser.add_argument("--frontend", default=str(_default_frontend()),
                        help="folder containing the frontend (default: "
                             "../synceda-frontend next to this repo)")
    args = parser.parse_args(argv)
    frontend = Path(args.frontend)
    if not (frontend / "index.html").is_file():
        print("Synceda frontend not found: %s has no index.html." % frontend,
              file=sys.stderr)
        return 1
    try:
        server = make_server(frontend, DEFAULT_PORT)
    except OSError as e:
        if e.errno in (errno.EADDRINUSE, errno.EACCES, 10013, 10048):
            print("Port %d is already in use. Close the other program using "
                  "it, then start again." % DEFAULT_PORT)
            return 1
        raise
    print("Synceda is running at http://127.0.0.1:%d/ - press Ctrl+C to stop."
          % server.server_address[1], flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
