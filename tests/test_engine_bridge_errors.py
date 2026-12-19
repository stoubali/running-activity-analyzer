import pytest

import engine_bridge
import engine_version
from fit_builder import build_fit, sha256, square_wave

GOOD_PLAN_DISTANCE = {"kind": "distance", "reps": 2, "target": 1000, "rest": 60}
GOOD_PLAN_TIME = {"kind": "time", "reps": 2, "target": 60, "rest": 60}


def has_message_key(obj):
    if isinstance(obj, dict):
        return "message" in obj or any(has_message_key(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_message_key(v) for v in obj)
    return False


def codes(result):
    return [(i["code"], i["field"]) for i in result["issues"]]


def test_unknown_kind_gives_plan_error():
    r = engine_bridge.analyze("whatever.fit", {"kind": "laps", "reps": 2,
                                               "target": 1000, "rest": None})
    assert r["status"] == "planError"
    assert codes(r) == [("unknown_kind", "kind")]


def test_non_dict_plan_gives_plan_error():
    r = engine_bridge.analyze("whatever.fit", "2x1000")
    assert r["status"] == "planError"
    assert codes(r) == [("unknown_kind", "kind")]


def test_zero_reps_gives_plan_error():
    plan = dict(GOOD_PLAN_DISTANCE, reps=0)
    r = engine_bridge.analyze("whatever.fit", plan)
    assert r["status"] == "planError"
    assert ("zero_value", "reps") in codes(r)


def test_time_plan_without_rest_gives_recovery_required():
    plan = {"kind": "time", "reps": 2, "target": 60, "rest": None}
    r = engine_bridge.analyze("whatever.fit", plan)
    assert r["status"] == "planError"
    assert ("recovery_required", "recovery") in codes(r)


def test_distance_plan_with_text_rest_gives_wrong_type():
    plan = dict(GOOD_PLAN_DISTANCE, rest="60")
    r = engine_bridge.analyze("whatever.fit", plan)
    assert r["status"] == "planError"
    assert ("wrong_type", "recovery") in codes(r)


def test_bad_plan_wins_over_missing_file(tmp_path):
    missing = tmp_path / "missing.fit"
    r = engine_bridge.analyze(missing, {"kind": "bogus"})
    assert r["status"] == "planError"


@pytest.fixture
def bad_files(tmp_path):
    good = build_fit(tmp_path / "good_src.fit", 60).read_bytes()
    files = {
        "missing": tmp_path / "missing.fit",
        "empty": tmp_path / "empty.fit",
        "text": tmp_path / "text.fit",
        "truncated": tmp_path / "truncated.fit",
        "no_records": build_fit(tmp_path / "norec.fit", 0),
    }
    files["empty"].write_bytes(b"")
    files["text"].write_bytes(b"this is not a FIT file\n" * 20)
    files["truncated"].write_bytes(good[: len(good) // 2])
    return files


@pytest.mark.parametrize("kind", ["missing", "empty", "text", "truncated", "no_records"])
def test_unreadable_files_give_unreadable_status(bad_files, kind):
    r = engine_bridge.analyze(bad_files[kind], GOOD_PLAN_DISTANCE)
    assert r == {"status": "unreadable",
                 "engineVersion": engine_version.ENGINE_VERSION}


def test_engine_version_present_and_no_message_key(bad_files, tmp_path):
    results = [engine_bridge.analyze(bad_files["missing"], GOOD_PLAN_DISTANCE),
               engine_bridge.analyze(bad_files["empty"], GOOD_PLAN_DISTANCE),
               engine_bridge.analyze(tmp_path / "x.fit", {"kind": "bogus"})]
    for r in results:
        assert r["engineVersion"] == engine_version.ENGINE_VERSION
        assert not has_message_key(r)


def test_valid_distance_plan_raises_not_implemented(tmp_path):
    fit = build_fit(tmp_path / "practice.fit", 600, speed=square_wave(), hr=150)
    before = sha256(fit)
    with pytest.raises(NotImplementedError):
        engine_bridge.analyze(fit, GOOD_PLAN_DISTANCE)
    assert sha256(fit) == before
