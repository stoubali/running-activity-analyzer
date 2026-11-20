"""Step 2: shared FIT input validation (fit_input.py) and friendly CLI errors."""
import os
import re
import subprocess
import sys
import unittest.mock as mock
from pathlib import Path

import pytest

import analyze
import clean_lite
import detect
import report
import segments
from fit_input import FitInputError, MESSAGES, require_usable_records, translate_fit_errors
from fit_builder import build_fit, sha256

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _no_debug_env(monkeypatch):
    monkeypatch.delenv("RUNNING_ANALYZER_DEBUG", raising=False)


# ---------- message hygiene ----------
BANNED = ["\x1b[", "Traceback", "FitEOFError", "FitHeaderError", "FitCRCError",
          "FitParseError", "ValueError", "RUNNING_ANALYZER_DEBUG"]


def test_messages_have_no_banned_content():
    blob = "\n".join(MESSAGES.values())
    for bad in BANNED:
        assert bad not in blob
    for word in ("AI", "platform", "sorry", "unfortunately"):
        assert not re.search(rf"\b{word}\b", blob, re.IGNORECASE)


# ---------- require_usable_records ----------
def test_require_usable_records_empty_list_raises():
    for need_ts in (True, False):
        with pytest.raises(FitInputError):
            require_usable_records([], "x.fit", need_timestamps=need_ts)


def test_require_usable_records_all_timestamps_missing():
    rows = [{"timestamp": None}, {"timestamp": None}]
    with pytest.raises(FitInputError):
        require_usable_records(rows, "x.fit", need_timestamps=True)
    require_usable_records(rows, "x.fit", need_timestamps=False)


def test_require_usable_records_mixed_timestamps_ok():
    rows = [{"timestamp": None}, {"timestamp": "set"}]
    require_usable_records(rows, "x.fit", need_timestamps=True)
    require_usable_records(rows, "x.fit", need_timestamps=False)


def test_require_usable_records_does_not_modify_input():
    rows = [{"timestamp": None}, {"timestamp": "set"}]
    snapshot = [dict(r) for r in rows]
    require_usable_records(rows, "x.fit")
    assert rows == snapshot


# ---------- load_records accepts records missing GPS/speed/HR ----------
def test_load_records_missing_gps_speed_hr_not_rejected(tmp_path):
    p = build_fit(tmp_path / "sparse.fit", 30,
                  speed=lambda i: None if i == 5 else 3.0,
                  hr=lambda i: None if i == 5 else 150,
                  no_gps={7})
    rows = clean_lite.load_records(p)
    assert len(rows) == 30
    assert rows[5]["speed"] is None and rows[5]["hr_raw"] is None
    assert rows[7]["lat"] is None and rows[7]["lon"] is None


# ---------- zero-record FIT proof ----------
def test_zero_record_fit_parses_with_no_records(tmp_path):
    import fitparse
    p = build_fit(tmp_path / "norec.fit", 0)  # Step 1 helper: valid FIT, no record messages
    msgs = list(fitparse.FitFile(str(p)).get_messages())  # raises on CRC/EOF errors
    assert not any(m.name == "record" for m in msgs)


# ---------- translate_fit_errors debug behavior ----------
def test_translate_fit_errors_unexpected_friendly(tmp_path):
    p = tmp_path / "x.fit"
    with pytest.raises(FitInputError) as exc:
        with translate_fit_errors(p):
            raise RuntimeError("boom")
    assert "Something unexpected" in str(exc.value)


def test_translate_fit_errors_unexpected_debug_reraises(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNNING_ANALYZER_DEBUG", "1")
    p = tmp_path / "x.fit"
    with pytest.raises(RuntimeError, match="boom") as exc:
        with translate_fit_errors(p):
            raise RuntimeError("boom")
    assert exc.value.__traceback__ is not None


# ---------- CLI matrix: every CLI x every bad-input kind ----------
def run_cli(cwd, script, *args):
    env = {k: v for k, v in os.environ.items() if k != "RUNNING_ANALYZER_DEBUG"}
    return subprocess.run([sys.executable, str(REPO / script), *map(str, args)],
                          cwd=cwd, env=env, capture_output=True, text=True, timeout=120)


@pytest.fixture(scope="module")
def base_fit_bytes(tmp_path_factory):
    return build_fit(tmp_path_factory.mktemp("base") / "base.fit", 60).read_bytes()


@pytest.fixture(scope="module")
def no_records_bytes(tmp_path_factory):
    return build_fit(tmp_path_factory.mktemp("norec") / "norec.fit", 0).read_bytes()


def write_case(tmp_path, kind, base_fit_bytes, no_records_bytes):
    """Create the input for `kind` under tmp_path; return the path to hand to the CLI."""
    if kind == "missing":
        return tmp_path / "missing.fit"
    if kind == "folder":
        d = tmp_path / "a_folder"
        d.mkdir()
        return d
    data = {
        "empty": b"",
        "text": b"this is not a FIT file\n" * 20,          # >= 12 bytes: not-FIT, not truncated
        "truncated": base_fit_bytes[: len(base_fit_bytes) // 2],
        "corrupt": base_fit_bytes[:-1] + bytes([base_fit_bytes[-1] ^ 0xFF]),
        "no_records": no_records_bytes,
    }[kind]
    p = tmp_path / f"{kind}.fit"
    p.write_bytes(data)
    return p


CLIS = [("analyze.py", []), ("clean_lite.py", []), ("segments.py", ["2x1000"]),
        ("report.py", ["2x1000"]), ("detect.py", ["15x1min", "1min"])]
KINDS = ["missing", "folder", "empty", "text", "truncated", "corrupt", "no_records"]
PHRASE = {"missing": "couldn't find", "folder": "is a folder", "empty": "is empty",
          "text": "supported workout file", "truncated": "incomplete or damaged",
          "corrupt": "incomplete or damaged", "no_records": "no recorded activity data"}


@pytest.mark.parametrize("script,extra", CLIS, ids=[c[0] for c in CLIS])
@pytest.mark.parametrize("kind", KINDS)
def test_bad_input_fails_friendly(script, extra, kind, tmp_path, base_fit_bytes,
                                  no_records_bytes):
    target = write_case(tmp_path, kind, base_fit_bytes, no_records_bytes)
    before = sha256(target) if target.is_file() else None
    r = run_cli(tmp_path, script, target, *extra)
    assert r.returncode == 1
    assert r.stderr.startswith("Error:")
    assert PHRASE[kind] in r.stderr
    assert "Traceback" not in r.stderr
    # no output files and no data/ folder were created; only the input remains
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == \
        ([target.name] if target.is_file() else [])
    assert not (tmp_path / "data").exists()
    if target.is_file():
        assert sha256(target) == before
    for bad in BANNED:
        assert bad not in r.stderr
    for word in ("AI", "platform", "sorry", "unfortunately"):
        assert not re.search(rf"\b{word}\b", r.stderr, re.IGNORECASE)


# ---------- debug mode (in-process) ----------
DEBUG_TARGETS = [
    ("clean_lite.py", clean_lite, []),
    ("segments.py", segments, ["2x1000"]),
    ("report.py", report, ["2x1000"]),
    ("detect.py", detect, ["15x1min", "1min"]),
]


def call_main(script, module, fit, extra, monkeypatch):
    monkeypatch.setattr(sys, "argv", [script, str(fit), *extra])
    return module.main()


@pytest.mark.parametrize("script,module,extra", DEBUG_TARGETS, ids=[t[0] for t in DEBUG_TARGETS])
def test_unexpected_error_friendly_by_default(script, module, extra, tmp_path, capsys, monkeypatch):
    fit = build_fit(tmp_path / "ok.fit", 60)

    def boom(*a, **k):
        raise RuntimeError("boom")

    with mock.patch.object(module, "clean", boom):
        with pytest.raises(SystemExit) as exc:
            call_main(script, module, fit, extra, monkeypatch)
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "Something unexpected" in err
    assert "Traceback" not in err and "RuntimeError" not in err and "boom" not in err


@pytest.mark.parametrize("script,module,extra", DEBUG_TARGETS, ids=[t[0] for t in DEBUG_TARGETS])
def test_unexpected_error_propagates_in_debug(script, module, extra, tmp_path, monkeypatch):
    monkeypatch.setenv("RUNNING_ANALYZER_DEBUG", "1")
    fit = build_fit(tmp_path / "ok.fit", 60)

    def boom(*a, **k):
        raise RuntimeError("boom")

    with mock.patch.object(module, "clean", boom):
        with pytest.raises(RuntimeError, match="boom") as exc:
            call_main(script, module, fit, extra, monkeypatch)
    assert exc.value.__traceback__ is not None


@pytest.mark.parametrize("script,module,extra",
                         DEBUG_TARGETS + [("analyze.py", analyze, [])],
                         ids=[t[0] for t in DEBUG_TARGETS] + ["analyze.py"])
def test_expected_error_stays_friendly_in_debug(script, module, extra, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("RUNNING_ANALYZER_DEBUG", "1")
    missing = tmp_path / "missing.fit"
    with pytest.raises(SystemExit) as exc:
        call_main(script, module, missing, extra, monkeypatch)
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "couldn't find" in err and "Traceback" not in err
