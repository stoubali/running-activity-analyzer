"""Contract tests for engine_bridge.analyze() results (docs/ENGINE-CONTRACT.md)."""
import copy
import json
import math
import re
from datetime import datetime
from pathlib import Path

import pytest

import engine_bridge
import engine_version
from fit_builder import build_fit, sha256, square_wave

ENGINE_VERSION = engine_version.ENGINE_VERSION

PLAN_T = {"kind": "time", "reps": 15, "target": 60, "rest": 60}
PLAN_D = {"kind": "distance", "reps": 2, "target": 1000, "rest": 180}

OK_KEYS = {"status", "engineVersion", "title", "startedAt", "date", "plan",
           "durationS", "samples", "reps", "notes", "baseNotes"}
REP_KEYS = {"n", "startS", "endS", "timeS", "distM", "distEst", "paceSKm",
            "avgHr", "endHr", "maxHr", "restBeforeS", "uncertain",
            "uncertain0", "edited", "evidence"}
ISSUE_KEYS = {"code", "field", "severity"}

STARTED_AT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$")
DATE_RE = re.compile(r"^\d{1,2} [A-Z][a-z]{2} \d{4}$")


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _has_message_key(obj):
    if isinstance(obj, dict):
        return "message" in obj or any(_has_message_key(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_message_key(v) for v in obj)
    return False


def check_ok(result, plan):
    assert set(result) == OK_KEYS
    assert result["status"] == "ok"
    assert result["engineVersion"] == ENGINE_VERSION
    assert isinstance(result["title"], str) and result["title"] != ""

    started = result["startedAt"]
    assert isinstance(started, str) and STARTED_AT_RE.match(started)
    assert datetime.fromisoformat(started).tzinfo is not None
    assert isinstance(result["date"], str) and DATE_RE.match(result["date"])
    assert result["date"] == engine_bridge.display_date(started)

    assert result["plan"] == plan
    assert result["plan"] is not plan

    duration = result["durationS"]
    assert isinstance(duration, int) and not isinstance(duration, bool)
    assert duration >= 0

    samples = result["samples"]
    assert set(samples) == {"t", "pace", "hr"}
    for key in ("t", "pace", "hr"):
        assert len(samples[key]) == duration + 1
    assert samples["t"] == list(range(duration + 1))
    for key in ("pace", "hr"):
        for v in samples[key]:
            assert v is None or _is_num(v)
    for v in samples["pace"]:
        if v is not None:
            assert v > 0

    reps = result["reps"]
    assert isinstance(reps, list) and len(reps) > 0
    prev_end = None
    for i, rep in enumerate(reps):
        assert set(rep) == REP_KEYS
        assert rep["n"] == i + 1
        for key in ("startS", "endS", "timeS", "distM", "paceSKm"):
            assert _is_num(rep[key]), (i, key, rep[key])
        assert 0 <= rep["startS"] < rep["endS"] <= duration
        assert abs(rep["timeS"] - (rep["endS"] - rep["startS"])) <= 1e-6
        assert rep["distM"] > 0
        assert abs(rep["paceSKm"] - rep["timeS"] / rep["distM"] * 1000) <= 1e-6
        for key in ("avgHr", "endHr", "maxHr"):
            assert rep[key] is None or _is_num(rep[key])
        for key in ("distEst", "uncertain", "uncertain0", "edited"):
            assert type(rep[key]) is bool
        assert rep["edited"] is False
        assert rep["uncertain0"] == rep["uncertain"]
        assert isinstance(rep["evidence"], str)
        assert (rep["evidence"] != "") == rep["uncertain"]
        assert rep["evidence"] == rep["evidence"].lower()
        assert not rep["evidence"].endswith(".")
        if i == 0:
            assert rep["restBeforeS"] is None
        else:
            assert _is_num(rep["restBeforeS"])
            assert abs(rep["restBeforeS"] - (rep["startS"] - prev_end)) <= 1e-9
            assert rep["startS"] >= prev_end
        prev_end = rep["endS"]

    notes = result["notes"]
    assert isinstance(notes, list) and len(notes) > 0
    for note in notes:
        assert isinstance(note, str) and note != ""
    assert result["baseNotes"] == notes
    assert result["baseNotes"] is not notes

    json.dumps(result, allow_nan=False)
    assert not _has_message_key(result)


def check_status(result, status):
    assert result["status"] == status
    assert result["engineVersion"] == ENGINE_VERSION
    if status in ("unreadable", "noIntervals"):
        assert result == {"status": status, "engineVersion": ENGINE_VERSION}
    elif status == "planError":
        assert set(result) == {"status", "engineVersion", "issues"}
        issues = result["issues"]
        assert isinstance(issues, list) and len(issues) > 0
        for issue in issues:
            assert set(issue) == ISSUE_KEYS
            for key in ISSUE_KEYS:
                assert isinstance(issue[key], str) and issue[key] != ""
            assert issue["severity"] == "error"
        assert not _has_message_key(result)
    else:
        raise AssertionError(f"unknown status {status!r}")


# --- ok-case builders: each returns (fit_path, plan) -----------------------

def _time_file(tmp_path, name="workout.fit", **kw):
    kw.setdefault("speed", square_wave())
    kw.setdefault("hr", 150)
    return build_fit(tmp_path / name, kw.pop("n", 1800), **kw)


def ok_time_standard(tmp_path):
    return _time_file(tmp_path), dict(PLAN_T)


def ok_time_no_hr(tmp_path):
    return _time_file(tmp_path, hr=None), dict(PLAN_T)


def ok_time_weak(tmp_path):
    return _time_file(tmp_path, speed=lambda i: 3.0 + 1.0 * ((i % 120) < 60)), dict(PLAN_T)


def ok_time_gap(tmp_path):
    return _time_file(tmp_path, n=1200, pauses=[(600, 600)]), dict(PLAN_T)


def ok_time_laps(tmp_path):
    return _time_file(tmp_path, laps=[(1800, 5000)]), dict(PLAN_T)


def ok_time_single_rep(tmp_path):
    fit = build_fit(tmp_path / "workout.fit", 300,
                    speed=lambda i: 4.0 if i < 60 else 1.0, hr=150)
    return fit, {"kind": "time", "reps": 1, "target": 60, "rest": None}


def ok_time_more_reps_in_file(tmp_path):
    return _time_file(tmp_path), dict(PLAN_T, reps=12)


def _dist_file(tmp_path, name="workout.fit", **kw):
    kw.setdefault("n", 200)
    kw.setdefault("speed", 3.0)
    kw.setdefault("hr", lambda i: 140 + i // 10)
    kw.setdefault("pauses", [(100, 180)])
    kw.setdefault("laps", [(100, 300), (100, 300)])
    return build_fit(tmp_path / name, **kw)


def ok_distance_paused(tmp_path):
    return _dist_file(tmp_path), dict(PLAN_D)


def ok_distance_no_hr(tmp_path):
    return _dist_file(tmp_path, hr=None), dict(PLAN_D)


def ok_distance_no_laps(tmp_path):
    return _dist_file(tmp_path, hr=150, laps=()), dict(PLAN_D)


def ok_distance_disagree_laps(tmp_path):
    return _dist_file(tmp_path, hr=150, laps=[(100, 300), (100, 420)]), dict(PLAN_D)


def ok_distance_disagree_no_laps(tmp_path):
    return _dist_file(tmp_path, hr=150, laps=(), no_gps=set(range(20, 80))), dict(PLAN_D)


def ok_distance_short_stretch(tmp_path):
    return _dist_file(tmp_path, n=210, hr=150, laps=(),
                      pauses=[(100, 100), (110, 100)]), dict(PLAN_D)


def ok_distance_rep_count_differs(tmp_path):
    return _dist_file(tmp_path), dict(PLAN_D, reps=6)


def ok_distance_no_rest(tmp_path):
    return _dist_file(tmp_path), dict(PLAN_D, rest=None)


OK_CASES = [
    ok_time_standard, ok_time_no_hr, ok_time_weak, ok_time_gap, ok_time_laps,
    ok_time_single_rep, ok_time_more_reps_in_file, ok_distance_paused,
    ok_distance_no_hr, ok_distance_no_laps, ok_distance_disagree_laps,
    ok_distance_disagree_no_laps, ok_distance_short_stretch,
    ok_distance_rep_count_differs, ok_distance_no_rest,
]


@pytest.mark.parametrize("case", OK_CASES, ids=lambda f: f.__name__)
def test_ok_result_matches_contract(tmp_path, case):
    fit, plan = case(tmp_path)
    check_ok(engine_bridge.analyze(fit, plan), plan)


# --- status-case builders: each returns (fit_path, plan) -------------------

def _readable_file(tmp_path):
    return _dist_file(tmp_path)


def pe_bogus_kind(tmp_path):
    return _readable_file(tmp_path), {"kind": "bogus"}


def pe_zero_reps(tmp_path):
    return _readable_file(tmp_path), {"kind": "distance", "reps": 0,
                                      "target": 1000, "rest": 180}


def pe_time_reps_without_rest(tmp_path):
    return _readable_file(tmp_path), {"kind": "time", "reps": 2,
                                      "target": 60, "rest": None}


def pe_distance_text_rest(tmp_path):
    return _readable_file(tmp_path), {"kind": "distance", "reps": 2,
                                      "target": 1000, "rest": "60"}


def pe_plan_longer_than_recording(tmp_path):
    fit = _time_file(tmp_path, n=100)
    return fit, dict(PLAN_T)


PLAN_ERROR_CASES = [
    pe_bogus_kind, pe_zero_reps, pe_time_reps_without_rest,
    pe_distance_text_rest, pe_plan_longer_than_recording,
]


@pytest.mark.parametrize("case", PLAN_ERROR_CASES, ids=lambda f: f.__name__)
def test_plan_error_status(tmp_path, case):
    fit, plan = case(tmp_path)
    check_status(engine_bridge.analyze(fit, plan), "planError")


def un_missing_file(tmp_path):
    return tmp_path / "missing.fit", dict(PLAN_T)


def un_empty_file(tmp_path):
    fit = tmp_path / "empty.fit"
    fit.write_bytes(b"")
    return fit, dict(PLAN_T)


UNREADABLE_CASES = [un_missing_file, un_empty_file]


@pytest.mark.parametrize("case", UNREADABLE_CASES, ids=lambda f: f.__name__)
def test_unreadable_status(tmp_path, case):
    fit, plan = case(tmp_path)
    check_status(engine_bridge.analyze(fit, plan), "unreadable")


def ni_flat_speed(tmp_path):
    fit = _time_file(tmp_path, speed=3.0)
    return fit, dict(PLAN_T)


def ni_no_speed(tmp_path):
    fit = _time_file(tmp_path, speed=None)
    return fit, dict(PLAN_T)


def ni_short_paused(tmp_path):
    fit = build_fit(tmp_path / "workout.fit", 40, speed=3.0, hr=150,
                    pauses=[(10, 100), (20, 100)])
    return fit, dict(PLAN_D)


NO_INTERVALS_CASES = [ni_flat_speed, ni_no_speed, ni_short_paused]


@pytest.mark.parametrize("case", NO_INTERVALS_CASES, ids=lambda f: f.__name__)
def test_no_intervals_status(tmp_path, case):
    fit, plan = case(tmp_path)
    check_status(engine_bridge.analyze(fit, plan), "noIntervals")


# --- extra tests ------------------------------------------------------------

@pytest.mark.parametrize("case", [ok_time_standard, ok_distance_paused],
                         ids=lambda f: f.__name__)
def test_same_input_twice_gives_equal_results(tmp_path, case):
    fit, plan = case(tmp_path)
    r1 = engine_bridge.analyze(fit, plan)
    r2 = engine_bridge.analyze(fit, plan)
    assert r1 == r2


@pytest.mark.parametrize("case", [ok_time_standard, ok_distance_paused],
                         ids=lambda f: f.__name__)
def test_plan_not_modified(tmp_path, case):
    fit, plan = case(tmp_path)
    before = copy.deepcopy(plan)
    engine_bridge.analyze(fit, plan)
    assert plan == before


@pytest.mark.parametrize("case", [ok_time_standard, ok_distance_paused],
                         ids=lambda f: f.__name__)
def test_fit_file_unchanged(tmp_path, case):
    fit, plan = case(tmp_path)
    before = sha256(fit)
    engine_bridge.analyze(fit, plan)
    assert sha256(fit) == before


def test_engine_bridge_source_guard():
    src = (Path(__file__).resolve().parent.parent / "engine_bridge.py").read_text()
    assert src.isascii()
    assert "sys.exit" not in src
    assert ".main(" not in src
