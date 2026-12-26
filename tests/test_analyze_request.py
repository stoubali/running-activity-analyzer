"""Tests for analyze_request.analyze_request (Phase 5 step 1)."""
import json
import tempfile
from pathlib import Path

import pytest

import analyze_request
import engine_bridge
from analyze_request import MAX_UPLOAD_BYTES, UploadTooLarge, analyze_request as analyze
from fit_builder import build_fit, square_wave

PLAN_T = {"kind": "time", "reps": 15, "target": 60, "rest": 60}
PLAN_D = {"kind": "distance", "reps": 2, "target": 1000, "rest": 180}


def _time_fit(tmp_path, name="workout.fit", **kw):
    kw.setdefault("n", 1800)
    kw.setdefault("speed", square_wave())
    kw.setdefault("hr", 150)
    return build_fit(tmp_path / name, **kw)


def _dist_fit(tmp_path, name="workout.fit", **kw):
    kw.setdefault("n", 200)
    kw.setdefault("speed", 3.0)
    kw.setdefault("hr", lambda i: 140 + i // 10)
    kw.setdefault("pauses", [(100, 180)])
    kw.setdefault("laps", [(100, 300), (100, 300)])
    return build_fit(tmp_path / name, **kw)


def _bytes(path):
    return Path(path).read_bytes()


@pytest.fixture
def analyze_spy(monkeypatch):
    """Wrap engine_bridge.analyze, recording the fit path it was given."""
    calls = []
    original = engine_bridge.analyze

    def spy(fit_path, plan):
        calls.append((fit_path, plan))
        return original(fit_path, plan)

    monkeypatch.setattr(engine_bridge, "analyze", spy)
    return calls


# --- ok results -------------------------------------------------------------

def test_time_plan_ok_matches_engine(tmp_path):
    fit = _time_fit(tmp_path)
    out = analyze(_bytes(fit), json.dumps(PLAN_T))
    assert json.loads(out) == engine_bridge.analyze(fit, dict(PLAN_T))
    assert json.loads(out)["status"] == "ok"


def test_distance_plan_ok_matches_engine(tmp_path):
    fit = _dist_fit(tmp_path)
    out = analyze(_bytes(fit), json.dumps(PLAN_D))
    assert json.loads(out) == engine_bridge.analyze(fit, dict(PLAN_D))
    assert json.loads(out)["status"] == "ok"


# --- unreadable input --------------------------------------------------------

@pytest.mark.parametrize("data", [b"", b"this is not a fit file" * 20])
def test_unreadable_bytes(data):
    out = json.loads(analyze(data, json.dumps(PLAN_T)))
    assert out["status"] == "unreadable"


def test_unreadable_truncated_fit(tmp_path):
    fit = _time_fit(tmp_path)
    truncated = _bytes(fit)[: len(_bytes(fit)) // 2]
    out = json.loads(analyze(truncated, json.dumps(PLAN_T)))
    assert out["status"] == "unreadable"


# --- bad plan text ------------------------------------------------------------

@pytest.mark.parametrize("plan_text", [
    None,
    "not json",
    "",
    json.dumps([1, 2, 3]),
    json.dumps({"kind": "bogus"}),
])
def test_bad_plan_text_gives_plan_error(tmp_path, plan_text):
    fit = _time_fit(tmp_path)
    out = json.loads(analyze(_bytes(fit), plan_text))
    assert out["status"] == "planError"


def test_missing_plan_key_becomes_none(tmp_path):
    fit = _time_fit(tmp_path)
    plan = {"kind": "time", "reps": 15, "target": 60}
    out = json.loads(analyze(_bytes(fit), json.dumps(plan)))
    assert out["status"] == "planError"  # rest=None is invalid for time plans


def test_extra_plan_keys_are_dropped(tmp_path, analyze_spy):
    fit = _time_fit(tmp_path)
    plan = dict(PLAN_T, extra="x", nested={"a": 1})
    out = json.loads(analyze(_bytes(fit), json.dumps(plan)))
    assert out["status"] == "ok"
    assert out["plan"] == {k: plan[k] for k in ("kind", "reps", "target", "rest")}
    assert "extra" not in out["plan"] and "nested" not in out["plan"]
    assert analyze_spy[0][1] == {k: plan[k] for k in ("kind", "reps", "target", "rest")}


def test_non_dict_plan_passed_unchanged(tmp_path, analyze_spy):
    fit = _time_fit(tmp_path)
    analyze(_bytes(fit), json.dumps([1, 2]))
    assert analyze_spy[0][1] == [1, 2]


# --- size limit ----------------------------------------------------------------

def test_over_limit_raises_and_creates_no_temp_file(monkeypatch):
    calls = []
    real_mkstemp = tempfile.mkstemp
    monkeypatch.setattr(tempfile, "mkstemp",
                        lambda *a, **k: calls.append(1) or real_mkstemp(*a, **k))
    with pytest.raises(UploadTooLarge):
        analyze(b"x" * (MAX_UPLOAD_BYTES + 1), None)
    assert calls == []


def test_exactly_at_limit_does_not_raise(tmp_path):
    fit = _time_fit(tmp_path)
    data = _bytes(fit)
    padded = data + b" " * (MAX_UPLOAD_BYTES - len(data))
    out = analyze(padded, json.dumps(PLAN_T))
    # padding may make the FIT unreadable; the point is no UploadTooLarge
    assert isinstance(json.loads(out)["status"], str)


# --- temporary file cleanup -----------------------------------------------------

def _assert_temp_gone(calls):
    assert len(calls) == 1
    path = Path(calls[0][0])
    assert path.suffix == ".fit"
    assert not path.exists()


def test_temp_file_gone_on_ok(tmp_path, analyze_spy):
    fit = _time_fit(tmp_path)
    analyze(_bytes(fit), json.dumps(PLAN_T))
    _assert_temp_gone(analyze_spy)


def test_temp_file_gone_on_unreadable(tmp_path, analyze_spy):
    analyze(b"", json.dumps(PLAN_T))
    _assert_temp_gone(analyze_spy)


def test_temp_file_gone_on_truncated(tmp_path, analyze_spy):
    fit = _time_fit(tmp_path)
    analyze(_bytes(fit)[:50], json.dumps(PLAN_T))
    _assert_temp_gone(analyze_spy)


def test_temp_file_gone_on_engine_plan_error(tmp_path, analyze_spy):
    fit = _time_fit(tmp_path)
    bad_plan = {"kind": "time", "reps": 0, "target": 60, "rest": 60}
    out = json.loads(analyze(_bytes(fit), json.dumps(bad_plan)))
    assert out["status"] == "planError"
    _assert_temp_gone(analyze_spy)


def test_temp_file_gone_on_no_intervals(tmp_path, analyze_spy):
    fit = _time_fit(tmp_path, speed=3.0)
    out = json.loads(analyze(_bytes(fit), json.dumps(PLAN_T)))
    assert out["status"] == "noIntervals"
    _assert_temp_gone(analyze_spy)


def test_temp_file_gone_on_engine_exception(tmp_path, monkeypatch):
    fit = _time_fit(tmp_path)
    calls = []

    def boom(fit_path, plan):
        calls.append(fit_path)
        raise RuntimeError("engine exploded")

    monkeypatch.setattr(engine_bridge, "analyze", boom)
    with pytest.raises(RuntimeError):
        analyze(_bytes(fit), json.dumps(PLAN_T))
    assert len(calls) == 1
    assert not Path(calls[0]).exists()


# --- no output ------------------------------------------------------------------

def test_no_stdout_stderr_or_log(tmp_path, capsys, caplog):
    fit = _time_fit(tmp_path)
    with caplog.at_level("DEBUG"):
        analyze(_bytes(fit), json.dumps(PLAN_T))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert caplog.records == []
