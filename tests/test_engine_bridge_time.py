import json
import math

import pytest

import engine_bridge
import engine_version
from fit_builder import build_fit, sha256, square_wave

PLAN = {"kind": "time", "reps": 15, "target": 60, "rest": 60}
RESULT_KEYS = {"status", "engineVersion", "title", "startedAt", "date", "plan",
               "durationS", "samples", "reps", "notes", "baseNotes"}


def standard_fit(tmp_path, name="workout.fit", **kw):
    kw.setdefault("speed", square_wave())
    kw.setdefault("hr", 150)
    return build_fit(tmp_path / name, 1800, **kw)


def has_message_key(obj):
    if isinstance(obj, dict):
        return "message" in obj or any(has_message_key(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_message_key(v) for v in obj)
    return False


@pytest.fixture
def result(tmp_path):
    fit = standard_fit(tmp_path)
    before = sha256(fit)
    r = engine_bridge.analyze(fit, dict(PLAN))
    r["_fit_sha256"] = (before, sha256(fit))
    return r


def test_result_shape(result):
    assert set(result) - {"_fit_sha256"} == RESULT_KEYS
    assert result["status"] == "ok"
    assert result["engineVersion"] == engine_version.ENGINE_VERSION
    assert result["startedAt"] == "2026-11-11T06:00:00+00:00"
    assert result["date"] == "11 Nov 2026"
    assert result["durationS"] == 1799
    assert len(result["samples"]["t"]) == 1800
    assert result["plan"] == PLAN


def test_reps_found(result):
    reps = result["reps"]
    assert len(reps) == 15
    for k, r in enumerate(reps, 1):
        assert r["n"] == k
        assert abs(r["startS"] - 120 * (k - 1)) <= 2
        assert abs(r["timeS"] - 60) <= 5
        if k == 1:
            assert r["restBeforeS"] is None
        else:
            assert abs(r["restBeforeS"] - 60) <= 5
        assert r["edited"] is False
    for r in reps[1:13]:
        assert r["uncertain"] is False


def test_contract_rules(result):
    reps = result["reps"]
    prev = None
    for r in reps:
        if prev is not None:
            assert r["startS"] >= prev["endS"]
            assert r["restBeforeS"] == pytest.approx(r["startS"] - prev["endS"],
                                                   abs=1e-9)
        assert r["paceSKm"] == pytest.approx(r["timeS"] / r["distM"] * 1000,
                                             abs=1e-6)
        assert r["uncertain0"] == r["uncertain"]
        assert isinstance(r["evidence"], str)
        for key in ("startS", "endS", "timeS", "distM", "paceSKm",
                    "restBeforeS"):
            if r[key] is not None:
                assert math.isfinite(r[key])
        prev = r


def test_json_serializable_and_no_message(result):
    json.dumps(result, allow_nan=False)
    assert not has_message_key(result)


def test_fit_file_unchanged(result):
    before, after = result["_fit_sha256"]
    assert before == after


def test_no_heart_rate(tmp_path):
    fit = build_fit(tmp_path / "nohr.fit", 1800, speed=square_wave(), hr=None)
    r = engine_bridge.analyze(fit, dict(PLAN))
    assert r["status"] == "ok"
    assert all(v is None for v in r["samples"]["hr"])
    for rep in r["reps"]:
        assert rep["avgHr"] is None and rep["endHr"] is None and rep["maxHr"] is None


def test_flat_speed_is_no_intervals(tmp_path):
    fit = build_fit(tmp_path / "flat.fit", 1800, speed=3.0, hr=150)
    r = engine_bridge.analyze(fit, dict(PLAN))
    assert r == {"status": "noIntervals", "engineVersion": engine_version.ENGINE_VERSION}


def test_no_speed_is_no_intervals(tmp_path):
    fit = build_fit(tmp_path / "nospeed.fit", 1800, speed=None, hr=150)
    r = engine_bridge.analyze(fit, dict(PLAN))
    assert r == {"status": "noIntervals", "engineVersion": engine_version.ENGINE_VERSION}


def test_plan_longer_than_recording(tmp_path):
    fit = build_fit(tmp_path / "short.fit", 100, speed=square_wave(), hr=150)
    r = engine_bridge.analyze(fit, dict(PLAN))
    assert r["status"] == "planError"
    assert ("plan_longer_than_recording", "plan") in [
        (i["code"], i["field"]) for i in r["issues"]]


def test_plan_fits_exactly(tmp_path):
    fit_ok = build_fit(tmp_path / "exact.fit", 1740, speed=square_wave(), hr=150)
    r_ok = engine_bridge.analyze(fit_ok, dict(PLAN))
    assert r_ok["status"] != "planError"
    fit_short = build_fit(tmp_path / "almost.fit", 1739, speed=square_wave(), hr=150)
    r_short = engine_bridge.analyze(fit_short, dict(PLAN))
    assert r_short["status"] == "planError"


def test_rep_count_note(tmp_path):
    fit = standard_fit(tmp_path)
    plan = dict(PLAN, reps=12)
    r = engine_bridge.analyze(fit, plan)
    assert r["status"] == "ok"
    assert any("3 more fast stretches" in n for n in r["notes"])


def test_weak_boundaries_flag_uncertain(tmp_path):
    fit = build_fit(tmp_path / "weak.fit", 1800,
                    speed=lambda i: 3.0 + 1.0 * ((i % 120) < 60), hr=150)
    r = engine_bridge.analyze(fit, dict(PLAN))
    assert r["status"] == "ok"
    for rep in r["reps"]:
        assert rep["uncertain"] is True
        assert rep["evidence"]
        assert rep["evidence"] == rep["evidence"].lower()
        assert not rep["evidence"].endswith(".")
    assert r["baseNotes"] == r["notes"]


def test_gap_marks_reps_uncertain(tmp_path):
    fit = build_fit(tmp_path / "gap.fit", 1200, speed=square_wave(), hr=150,
                    pauses=[(600, 600)])
    r = engine_bridge.analyze(fit, dict(PLAN))
    assert r["status"] == "ok"
    flagged = [rep for rep in r["reps"]
               if rep["uncertain"] and "records are missing" in rep["evidence"]]
    assert flagged


def test_no_lap_data_note(tmp_path):
    fit = standard_fit(tmp_path)
    r = engine_bridge.analyze(fit, dict(PLAN))
    assert r["status"] == "ok"
    assert any(n.startswith("This file has no lap data") for n in r["notes"])


def test_lap_data_marks_distances_est(tmp_path):
    fit = build_fit(tmp_path / "laps.fit", 1800, speed=square_wave(), hr=150,
                    laps=[(1800, 5000)])
    r = engine_bridge.analyze(fit, dict(PLAN))
    assert r["status"] == "ok"
    assert r["notes"][0].startswith("Distances marked est.")
    assert all(rep["distEst"] for rep in r["reps"])


def test_single_rep(tmp_path):
    fit = build_fit(tmp_path / "single.fit", 300,
                    speed=lambda i: 4.0 if i < 60 else 1.0, hr=150)
    plan = {"kind": "time", "reps": 1, "target": 60, "rest": None}
    r = engine_bridge.analyze(fit, plan)
    assert r["status"] == "ok"
    assert len(r["reps"]) == 1


def test_system_exit_becomes_runtime_error(tmp_path, monkeypatch):
    def boom(*a, **kw):
        raise SystemExit("x")

    monkeypatch.setattr(engine_bridge, "detect_reps", boom)
    fit = standard_fit(tmp_path)
    with pytest.raises(RuntimeError):
        engine_bridge.analyze(fit, dict(PLAN))


def test_unreadable_file_still_unreadable(tmp_path):
    missing = tmp_path / "missing.fit"
    r = engine_bridge.analyze(missing, dict(PLAN))
    assert r == {"status": "unreadable",
                 "engineVersion": engine_version.ENGINE_VERSION}


def test_bad_plan_still_plan_error(tmp_path):
    r = engine_bridge.analyze(tmp_path / "x.fit", {"kind": "bogus"})
    assert r["status"] == "planError"
    assert ("unknown_kind", "kind") in [
        (i["code"], i["field"]) for i in r["issues"]]
