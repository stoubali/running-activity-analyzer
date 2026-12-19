import json
import math

import pytest

import engine_bridge
import engine_version
from fit_builder import build_fit, sha256

PLAN = {"kind": "distance", "reps": 2, "target": 1000, "rest": 180}
RESULT_KEYS = {"status", "engineVersion", "title", "startedAt", "date", "plan",
               "durationS", "samples", "reps", "notes", "baseNotes"}


def has_message_key(obj):
    if isinstance(obj, dict):
        return "message" in obj or any(has_message_key(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_message_key(v) for v in obj)
    return False


def analyze(path, plan=PLAN):
    return engine_bridge.analyze(path, plan)


def test_ok_result_shape(paused_fit):
    r = analyze(paused_fit)
    assert set(r) == RESULT_KEYS
    assert r["status"] == "ok"
    assert r["engineVersion"] == engine_version.ENGINE_VERSION
    assert r["title"] == "Workout report"
    assert r["startedAt"] == "2026-11-11T06:00:00+00:00"
    assert r["date"] == "11 Nov 2026"
    assert r["durationS"] == 379
    assert len(r["samples"]["t"]) == 380
    assert r["plan"] == PLAN


def test_two_reps_from_pauses(paused_fit):
    reps = analyze(paused_fit)["reps"]
    assert [r["n"] for r in reps] == [1, 2]
    assert reps[0]["startS"] == 0
    assert reps[1]["startS"] == pytest.approx(280, abs=1)
    for r in reps:
        assert r["distM"] == pytest.approx(300, abs=30)
    assert reps[0]["restBeforeS"] is None
    assert reps[1]["restBeforeS"] == pytest.approx(181, abs=1)
    for r in reps:
        assert r["uncertain"] is False
        assert r["uncertain0"] is False
        assert r["evidence"] == ""
        assert r["edited"] is False
        assert r["distEst"] is True


def test_contract_rules(paused_fit):
    r = analyze(paused_fit)
    reps = r["reps"]
    for prev, cur in zip(reps, reps[1:]):
        assert cur["n"] == prev["n"] + 1
        assert cur["startS"] >= prev["endS"]
        assert cur["restBeforeS"] == pytest.approx(cur["startS"] - prev["endS"], abs=1e-9)
    for rep in reps:
        assert rep["paceSKm"] == pytest.approx(rep["timeS"] / rep["distM"] * 1000,
                                               abs=1e-6)
        for key in ("startS", "endS", "timeS", "distM", "paceSKm"):
            assert math.isfinite(rep[key])
    json.dumps(r, allow_nan=False)
    assert not has_message_key(r)


def test_samples_have_pauses_as_gaps(paused_fit):
    samples = analyze(paused_fit)["samples"]
    assert samples["pace"][99] is not None
    assert samples["pace"][280] is not None
    assert samples["pace"][100] is None
    assert samples["pace"][279] is None
    assert samples["hr"][100] is None
    assert samples["hr"][279] is None


def test_fit_file_unchanged(paused_fit):
    before = sha256(paused_fit)
    analyze(paused_fit)
    assert sha256(paused_fit) == before


def test_no_heart_rate(tmp_path):
    fit = build_fit(tmp_path / "nohr.fit", 200, speed=3.0, hr=None,
                    pauses=[(100, 180)], laps=[(100, 300), (100, 300)])
    r = analyze(fit)
    assert r["status"] == "ok"
    assert all(v is None for v in r["samples"]["hr"])
    for rep in r["reps"]:
        assert rep["avgHr"] is None
        assert rep["endHr"] is None
        assert rep["maxHr"] is None


def test_no_lap_data(tmp_path):
    fit = build_fit(tmp_path / "nolaps.fit", 200, speed=3.0, hr=150,
                    pauses=[(100, 180)])
    r = analyze(fit)
    assert r["status"] == "ok"
    assert all(rep["distEst"] is False for rep in r["reps"])
    assert any(n.startswith("This file has no lap data") for n in r["notes"])


def test_distance_disagreement_without_laps(tmp_path):
    fit = build_fit(tmp_path / "disagree.fit", 200, speed=3.0, hr=150,
                    pauses=[(100, 180)], no_gps=set(range(20, 80)))
    r = analyze(fit)
    assert r["status"] == "ok"
    reps = r["reps"]
    assert reps[0]["distEst"] is True
    assert reps[1]["distEst"] is False
    assert all(rep["uncertain"] is False for rep in reps)
    assert any("its distance readings disagree" in n for n in r["notes"])


def test_distance_disagreement_with_laps(tmp_path):
    fit = build_fit(tmp_path / "disagree_laps.fit", 200, speed=3.0, hr=150,
                    pauses=[(100, 180)], laps=[(100, 300), (100, 420)])
    r = analyze(fit)
    assert r["status"] == "ok"
    assert any("Rep 2: its distance readings disagree" in n for n in r["notes"])
    assert not any("Rep 1: its distance readings disagree" in n for n in r["notes"])


def test_rep_count_differs_from_plan(paused_fit):
    r = analyze(paused_fit, dict(PLAN, reps=6))
    assert r["status"] == "ok"
    assert len(r["reps"]) == 2
    assert any("The plan has 6 reps but 2 stretches" in n for n in r["notes"])


def test_short_stretch_ignored(tmp_path):
    fit = build_fit(tmp_path / "short.fit", 210, speed=3.0, hr=150,
                    pauses=[(100, 100), (110, 100)])
    r = analyze(fit)
    assert r["status"] == "ok"
    reps = r["reps"]
    assert [rep["n"] for rep in reps] == [1, 2]
    assert reps[1]["restBeforeS"] == pytest.approx(
        reps[1]["startS"] - reps[0]["endS"], abs=1e-9)


def test_only_short_stretches(tmp_path):
    fit = build_fit(tmp_path / "allshort.fit", 40, speed=3.0, hr=150,
                    pauses=[(10, 100), (20, 100)])
    r = analyze(fit)
    assert r == {"status": "noIntervals",
                 "engineVersion": engine_version.ENGINE_VERSION}


def test_plan_without_rest(paused_fit):
    r = analyze(paused_fit, dict(PLAN, rest=None))
    assert r["status"] == "ok"
    assert len(r["reps"]) == 2


def test_unreadable_file(tmp_path):
    missing = tmp_path / "missing.fit"
    r = analyze(missing)
    assert r == {"status": "unreadable",
                 "engineVersion": engine_version.ENGINE_VERSION}


def test_bad_plan(paused_fit):
    r = analyze(paused_fit, {"kind": "bogus"})
    assert r["status"] == "planError"
