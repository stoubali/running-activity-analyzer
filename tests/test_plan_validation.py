"""Step 3: zero-value workout plan validation (segments.parse_plan, detect.parse_plan,
detect.main rest check, detect_reps backstop guard)."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from clean_lite import clean
from detect import detect_reps, parse_duration, parse_plan as detect_parse_plan
from fit_builder import build_fit, make_rows, sha256, square_wave
from segments import parse_plan as segments_parse_plan

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _no_debug_env(monkeypatch):
    monkeypatch.delenv("RUNNING_ANALYZER_DEBUG", raising=False)


def run_cli(cwd, script, *args, env=None):
    e = env if env is not None else {k: v for k, v in os.environ.items()
                                     if k != "RUNNING_ANALYZER_DEBUG"}
    return subprocess.run([sys.executable, str(REPO / script), *map(str, args)],
                          cwd=cwd, env=e, capture_output=True, text=True, timeout=120)


@pytest.fixture(scope="module")
def ok_fit_bytes(tmp_path_factory):
    return build_fit(tmp_path_factory.mktemp("ok") / "ok.fit", 60).read_bytes()


def write_ok_fit(tmp_path, ok_fit_bytes):
    p = tmp_path / "ok.fit"
    p.write_bytes(ok_fit_bytes)
    return p


def exit_code_text(exc):
    return str(exc.value.code)


# ---------- unit: segments.parse_plan ----------
@pytest.mark.parametrize("text,phrase", [("0x1000", "at least 1 repetition"),
                                          ("0x0", "at least 1 repetition"),
                                          ("2x0", "at least 1 m")])
def test_segments_parse_plan_rejects_zero(text, phrase):
    with pytest.raises(SystemExit) as exc:
        segments_parse_plan(text)
    assert exit_code_text(exc).startswith("Error:")
    assert phrase in exit_code_text(exc)


@pytest.mark.parametrize("text,expected", [("2x1000", (2, 1000)), ("6x1000", (6, 1000)),
                                           ("1x1000", (1, 1000)), ("1x1", (1, 1)),
                                           ("2 x 1000 m", (2, 1000)), ("2\u00d71000", (2, 1000))])
def test_segments_parse_plan_valid_unchanged(text, expected):
    assert segments_parse_plan(text) == expected


def test_segments_parse_plan_malformed_keeps_old_message():
    with pytest.raises(SystemExit) as exc:
        segments_parse_plan("abc")
    assert "not supported" in exit_code_text(exc)


# ---------- unit: detect.parse_plan ----------
@pytest.mark.parametrize("text,phrase", [("0x1min", "at least 1 repetition"),
                                          ("15x0s", "work time of at least 1 second"),
                                          ("15x0min", "work time of at least 1 second"),
                                          ("15x0.2s", "work time of at least 1 second"),
                                          ("15x0.4s", "work time of at least 1 second")])
def test_detect_parse_plan_rejects_zero(text, phrase):
    with pytest.raises(SystemExit) as exc:
        detect_parse_plan(text)
    assert exit_code_text(exc).startswith("Error:")
    assert phrase in exit_code_text(exc)


@pytest.mark.parametrize("text,expected", [("15x1min", (15, 60.0)), ("10x90s", (10, 90.0)),
                                           ("1x1min", (1, 60.0)), ("15x1.5min", (15, 90.0)),
                                           ("15x1s", (15, 1.0))])
def test_detect_parse_plan_valid_unchanged(text, expected):
    assert detect_parse_plan(text) == expected


@pytest.mark.parametrize("text", ["15x60", "0x1000"])
def test_detect_parse_plan_unit_error_takes_precedence(text):
    with pytest.raises(SystemExit) as exc:
        detect_parse_plan(text)
    assert "not supported" in exit_code_text(exc)


# ---------- unit: detect.parse_duration unchanged ----------
def test_detect_parse_duration_still_accepts_zero():
    assert parse_duration("0") == 0.0 and parse_duration("0s") == 0.0


# ---------- in-process: detect_reps backstop guard ----------
def rows_for_detect():
    return clean(make_rows(1800, speed=square_wave()))


@pytest.mark.parametrize("n,work,rest", [(15, 60, 0), (15, 0, 60), (0, 60, 60)])
def test_detect_reps_rejects_zero_plan(n, work, rest):
    with pytest.raises(SystemExit) as exc:
        detect_reps(rows_for_detect(), n, work, rest)
    assert exit_code_text(exc).startswith("Error:")


def test_detect_reps_single_rep_zero_rest_is_valid():
    reps, t0, fast, slow = detect_reps(rows_for_detect(), 1, 60, 0)
    assert len(reps) == 1


def test_detect_reps_valid_plan_unchanged():
    reps, t0, fast, slow = detect_reps(rows_for_detect(), 15, 60, 60)
    assert len(reps) == 15 and t0 == 0
    assert fast == pytest.approx(4.0, abs=0.1) and slow == pytest.approx(1.0, abs=0.1)


# ---------- CLI: rejected plans ----------
REJECTED = [
    ("segments.py", ["0x1000"], "at least 1 repetition"),
    ("segments.py", ["2x0"], "at least 1 m"),
    ("report.py", ["0x1000"], "at least 1 repetition"),
    ("report.py", ["2x0"], "at least 1 m"),
    ("detect.py", ["0x1min", "1min"], "at least 1 repetition"),
    ("detect.py", ["15x0s", "1min"], "work time of at least 1 second"),
    ("detect.py", ["15x1min", "0"], "rest time must be at least 1 second"),
    ("detect.py", ["15x1min", "0.4"], "rest time must be at least 1 second"),
    ("detect.py", ["15x1min", "0s"], "rest time must be at least 1 second"),
]


@pytest.mark.parametrize("script,plan_args,phrase", REJECTED,
                         ids=[f"{r[0]}-{i}" for i, r in enumerate(REJECTED)])
def test_cli_rejects_zero_plan(script, plan_args, phrase, tmp_path, ok_fit_bytes):
    fit = write_ok_fit(tmp_path, ok_fit_bytes)
    before = sha256(fit)
    r = run_cli(tmp_path, script, fit, *plan_args)
    assert r.returncode == 1
    assert r.stderr.startswith("Error:")
    assert phrase in r.stderr
    for bad in ("Traceback", "ZeroDivisionError", "Something unexpected"):
        assert bad not in r.stderr
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["ok.fit"]
    assert not (tmp_path / "data").exists()
    assert sha256(fit) == before


# ---------- CLI: validation order (plan checked before the FIT file) ----------
@pytest.mark.parametrize("script,plan_args,phrase", [
    ("segments.py", ["0x1000"], "at least 1 repetition"),
    ("report.py", ["2x0"], "at least 1 m"),
    ("detect.py", ["15x0s", "1min"], "work time of at least 1 second"),
])
def test_rejected_plan_wins_over_missing_file(script, plan_args, phrase, tmp_path):
    missing = tmp_path / "missing.fit"
    r = run_cli(tmp_path, script, missing, *plan_args)
    assert r.returncode == 1
    assert r.stderr.startswith("Error:")
    assert phrase in r.stderr
    assert "couldn't find" not in r.stderr
    assert "Traceback" not in r.stderr


@pytest.mark.parametrize("script,plan_args", [
    ("segments.py", ["1x1"]),
    ("report.py", ["1x1"]),
    ("detect.py", ["1x1min", "0"]),      # single rep, zero rest: still a valid plan
    ("detect.py", ["15x1min", "1min"]),
])
def test_valid_plan_reaches_file_check(script, plan_args, tmp_path):
    missing = tmp_path / "missing.fit"
    r = run_cli(tmp_path, script, missing, *plan_args)
    assert r.returncode == 1
    assert r.stderr.startswith("Error:")
    assert "couldn't find" in r.stderr
    assert "Traceback" not in r.stderr


# ---------- message hygiene on captured plan-error stderr ----------
BANNED = ["\x1b[", "Traceback", "ZeroDivisionError", "ValueError", "SystemExit",
          "RUNNING_ANALYZER_DEBUG"]


def test_plan_error_stderr_hygiene(tmp_path, ok_fit_bytes):
    fit = write_ok_fit(tmp_path, ok_fit_bytes)
    for script, plan_args, _ in REJECTED:
        r = run_cli(tmp_path, script, fit, *plan_args)
        assert r.returncode == 1
        for bad in BANNED:
            assert bad not in r.stderr
        for word in ("AI", "platform", "sorry", "unfortunately"):
            assert not re.search(rf"\b{word}\b", r.stderr, re.IGNORECASE)


# ---------- debug mode: plan errors stay friendly ----------
def test_rejected_plan_stays_friendly_in_debug(tmp_path, ok_fit_bytes, monkeypatch):
    monkeypatch.setenv("RUNNING_ANALYZER_DEBUG", "1")
    fit = write_ok_fit(tmp_path, ok_fit_bytes)
    r = run_cli(tmp_path, "detect.py", fit, "15x1min", "0", env=dict(os.environ))
    assert r.returncode == 1
    assert r.stderr.startswith("Error:")
    assert "rest time must be at least 1 second" in r.stderr
    assert "Traceback" not in r.stderr
