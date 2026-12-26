"""Tests for serve.py (Phase 5, step 2)."""
import http.client
import json
import socket
import threading
from pathlib import Path

import pytest

import analyze_request
import serve
from analyze_request import MAX_UPLOAD_BYTES
from fit_builder import build_fit, square_wave

HOST = "127.0.0.1"
PLAN_T = {"kind": "time", "reps": 15, "target": 60, "rest": 60}


@pytest.fixture
def frontend(tmp_path):
    root = tmp_path / "frontend"
    for d in ("css", "js", "assets/img", "tools", "docs", ".hidden"):
        (root / d).mkdir(parents=True)
    (root / "index.html").write_text("<html>synceda-app</html>", encoding="ascii")
    (root / "css" / "app.css").write_text("body { color: red; }", encoding="ascii")
    (root / "js" / "app.js").write_text("console.log(1);", encoding="ascii")
    (root / "assets" / "img" / "logo.svg").write_text("<svg></svg>", encoding="ascii")
    (root / "assets" / "data.json").write_text('{"a": 1}', encoding="ascii")
    (root / "assets" / "font.woff2").write_bytes(b"wOF2fake")
    (root / "assets" / "favicon.ico").write_bytes(b"\x00\x00\x01\x00fake")
    (root / "assets" / "pic.png").write_bytes(b"\x89PNGfake")
    (root / "tools" / "check.html").write_text("<html>tool</html>", encoding="ascii")
    (root / "README.md").write_text("readme", encoding="ascii")
    (root / "docs" / "guide.txt").write_text("docs", encoding="ascii")
    (root / ".hidden" / "secret.txt").write_text("secret", encoding="ascii")
    (root / "css" / ".secret.css").write_text("hidden", encoding="ascii")
    return root


@pytest.fixture
def server(frontend):
    srv = serve.make_server(frontend, 0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=10)


@pytest.fixture
def port(server):
    return server.server_address[1]


def request(port, method, path, body=None, headers=None, host=None):
    conn = http.client.HTTPConnection(HOST, port, timeout=15)
    headers = dict(headers or {})
    if host is None:
        conn.request(method, path, body=body, headers=headers)
    else:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", host)
        for key, value in headers.items():
            conn.putheader(key, value)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
    resp = conn.getresponse()
    data = resp.read()
    result = (resp.status, resp.getheaders(), data)
    conn.close()
    return result


def header_map(headers):
    return {k.lower(): v for k, v in headers}


def raw_request(port, head, tail=b""):
    """Send a raw HTTP/1.1 request, half-close, and return the raw response."""
    s = socket.create_connection((HOST, port), timeout=15)
    s.sendall(head + tail)
    s.shutdown(socket.SHUT_WR)
    chunks = []
    while True:
        data = s.recv(65536)
        if not data:
            break
        chunks.append(data)
    s.close()
    return b"".join(chunks)


def fit_bytes(tmp_path, name="workout.fit", n=1800):
    return Path(build_fit(tmp_path / name, n, speed=square_wave(), hr=150)).read_bytes()


# --- static files ---------------------------------------------------------

def test_index(port):
    status, headers, body = request(port, "GET", "/")
    assert status == 200
    assert header_map(headers)["content-type"] == "text/html"
    assert header_map(headers)["cache-control"] == "no-store"
    assert b"synceda-app" in body


def test_index_ignores_query_string(port):
    status, _, body = request(port, "GET", "/?foo=bar")
    assert status == 200
    assert b"synceda-app" in body


@pytest.mark.parametrize("path,ctype", [
    ("/css/app.css", "text/css"),
    ("/js/app.js", "text/javascript"),
    ("/assets/img/logo.svg", "image/svg+xml"),
    ("/assets/data.json", "application/json"),
    ("/assets/font.woff2", "font/woff2"),
    ("/assets/favicon.ico", "image/x-icon"),
    ("/assets/pic.png", "image/png"),
    ("/tools/check.html", "text/html"),
])
def test_allowed_files(port, path, ctype):
    status, headers, body = request(port, "GET", path)
    assert status == 200
    assert header_map(headers)["content-type"] == ctype
    assert header_map(headers)["cache-control"] == "no-store"
    assert body


def test_allowed_file_ignores_query_string(port):
    status, _, _ = request(port, "GET", "/css/app.css?v=123")
    assert status == 200


def test_head(port):
    status, headers, body = request(port, "HEAD", "/")
    assert status == 200
    assert body == b""
    assert int(header_map(headers)["content-length"]) > 0


@pytest.mark.parametrize("path", [
    "/index.html",
    "/README.md",
    "/docs/guide.txt",
    "/.hidden/secret.txt",
    "/css/.secret.css",
    "/css/",
    "/css",
    "/assets",
    "/tools/",
    "/css/../README.md",
    "/css/..%2fREADME.md",
    "/css/%2e%2e/README.md",
    "/tools/../index.html",
    "/%2e%2e/index.html",
    "/css\\app.css",
    "/css/%5capp.css",
    "/css/%255capp.css",
    "/nope/file.txt",
])
def test_blocked_paths(port, path):
    status, _, _ = request(port, "GET", path)
    assert status == 404


def test_missing_file_in_allowed_dir_is_404(port):
    status, _, _ = request(port, "GET", "/css/nope.css")
    assert status == 404


# --- host check -----------------------------------------------------------

def test_wrong_host_get(port):
    status, headers, body = request(port, "GET", "/", host="example.com")
    assert status == 403
    assert header_map(headers)["content-type"] == "text/plain"
    assert body == ("Open Synceda at http://127.0.0.1:%d/" % port).encode()


def test_wrong_host_post(port):
    status, _, _ = request(port, "POST", "/api/analyze", body=b"x",
                           headers={"X-Synceda-Plan": "{}"}, host="evil.example")
    assert status == 403


def test_missing_host(port):
    conn = http.client.HTTPConnection(HOST, port, timeout=15)
    conn.putrequest("GET", "/", skip_host=True, skip_accept_encoding=True)
    conn.endheaders()
    resp = conn.getresponse()
    assert resp.status == 403
    conn.close()


# --- analyze endpoint -----------------------------------------------------

def test_analyze_ok_matches_engine(tmp_path, port):
    data = fit_bytes(tmp_path)
    plan_text = json.dumps(PLAN_T)
    status, headers, body = request(
        port, "POST", "/api/analyze", body=data,
        headers={"X-Synceda-Plan": plan_text})
    assert status == 200
    assert header_map(headers)["content-type"] == "application/json"
    assert body == analyze_request.analyze_request(data, plan_text).encode()
    assert json.loads(body)["status"] == "ok"


def test_analyze_unreadable_still_200(port):
    plan_text = json.dumps(PLAN_T)
    status, _, body = request(
        port, "POST", "/api/analyze", body=b"not a fit file" * 20,
        headers={"X-Synceda-Plan": plan_text})
    assert status == 200
    assert json.loads(body)["status"] == "unreadable"


def test_analyze_plan_error_still_200(tmp_path, port):
    data = fit_bytes(tmp_path)
    status, _, body = request(
        port, "POST", "/api/analyze", body=data,
        headers={"X-Synceda-Plan": "this is not json"})
    assert status == 200
    assert json.loads(body)["status"] == "planError"


def test_analyze_missing_plan(port):
    status, _, body = request(port, "POST", "/api/analyze", body=b"data")
    assert status == 400
    assert json.loads(body) == {"error": "missing_plan"}


def test_analyze_missing_content_length(port):
    conn = http.client.HTTPConnection(HOST, port, timeout=15)
    conn.putrequest("POST", "/api/analyze", skip_host=True,
                    skip_accept_encoding=True)
    conn.putheader("Host", "%s:%d" % (HOST, port))
    conn.putheader("X-Synceda-Plan", "{}")
    conn.endheaders()
    resp = conn.getresponse()
    assert resp.status == 411
    assert json.loads(resp.read()) == {"error": "length_required"}
    conn.close()


@pytest.mark.parametrize("bad_len", ["abc", "-1", "1.5"])
def test_analyze_bad_content_length(port, bad_len):
    conn = http.client.HTTPConnection(HOST, port, timeout=15)
    conn.putrequest("POST", "/api/analyze", skip_host=True,
                    skip_accept_encoding=True)
    conn.putheader("Host", "%s:%d" % (HOST, port))
    conn.putheader("X-Synceda-Plan", "{}")
    conn.putheader("Content-Length", bad_len)
    conn.endheaders()
    resp = conn.getresponse()
    assert resp.status == 400
    assert json.loads(resp.read()) == {"error": "bad_request"}
    conn.close()


def test_analyze_body_shorter_than_declared(port):
    head = ("POST /api/analyze HTTP/1.1\r\n"
            "Host: %s:%d\r\n"
            "X-Synceda-Plan: {}\r\n"
            "Content-Length: 100\r\n"
            "Connection: close\r\n\r\n" % (HOST, port)).encode()
    resp = raw_request(port, head, b"x" * 10)
    assert b" 400 " in resp.split(b"\r\n", 1)[0] or b"400" in resp.split(b"\r\n", 1)[0]
    assert b'"bad_request"' in resp


def test_analyze_too_large(port):
    head = ("POST /api/analyze HTTP/1.1\r\n"
            "Host: %s:%d\r\n"
            "X-Synceda-Plan: {}\r\n"
            "Content-Length: %d\r\n"
            "Connection: close\r\n\r\n"
            % (HOST, port, MAX_UPLOAD_BYTES + 1)).encode()
    resp = raw_request(port, head, b"y" * 1000)
    assert b"413" in resp.split(b"\r\n", 1)[0]
    assert b'"too_large"' in resp


# --- headers / methods ----------------------------------------------------

def test_no_cors_headers(port):
    for method, path, kwargs in (
            ("GET", "/", {}),
            ("POST", "/api/analyze",
             {"body": b"x", "headers": {"X-Synceda-Plan": "{}"}})):
        _, headers, _ = request(port, method, path, **kwargs)
        lowered = {k.lower() for k, _ in headers}
        assert "access-control-allow-origin" not in lowered
        assert not any(k.lower().startswith("access-control-") for k in lowered)


def test_options_not_handled(port):
    status, headers, _ = request(port, "OPTIONS", "/api/analyze")
    assert status == 501
    lowered = {k.lower() for k, _ in headers}
    assert "access-control-allow-origin" not in lowered


# --- server properties ----------------------------------------------------

def test_listens_only_on_loopback(server):
    assert server.server_address[0] == "127.0.0.1"
    assert server.socket.family == socket.AF_INET


def test_second_server_same_port_fails(frontend, port):
    with pytest.raises(OSError):
        serve.make_server(frontend, port)


def test_missing_frontend_folder(tmp_path, capsys):
    missing = tmp_path / "does-not-exist"
    assert serve.main(["--frontend", str(missing)]) == 1
    captured = capsys.readouterr()
    assert "index.html" in (captured.out + captured.err)


def test_frontend_folder_without_index(tmp_path, capsys):
    empty = tmp_path / "empty-frontend"
    empty.mkdir()
    assert serve.main(["--frontend", str(empty)]) == 1
    captured = capsys.readouterr()
    assert "index.html" in (captured.out + captured.err)


# --- logging --------------------------------------------------------------

def test_logs_contain_no_plan_or_file_bytes(tmp_path, port, capsys):
    secret_plan = json.dumps(dict(PLAN_T, marker="PLAN-SECRET-123"))
    data = fit_bytes(tmp_path)
    request(port, "POST", "/api/analyze", body=data,
            headers={"X-Synceda-Plan": secret_plan})
    request(port, "GET", "/css/app.css?query-SECRET-456")
    out = capsys.readouterr().out
    assert "PLAN-SECRET-123" not in out
    assert "query-SECRET-456" not in out
    assert "/api/analyze" in out
    assert "/css/app.css" in out


def test_log_line_format(port, capsys):
    request(port, "GET", "/js/app.js?x=1")
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.strip()]
    assert lines[-1] == "GET /js/app.js 200"
