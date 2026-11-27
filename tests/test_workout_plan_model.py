"""MVP Step 1: WorkoutPlan structure, immutability, as_fields round-trip,
stdlib-only imports."""
import ast
import contextlib
import copy
import dataclasses
import pickle
import sys
from pathlib import Path

import pytest

import workout_plan
from workout_plan import (IntervalBlock, PlanIssue, PlanResult, PlanValidationError,
                          Quantity, QuantityKind, UnsupportedForPathError, WorkoutPlan,
                          build_plan_or_raise, plan_from_fields, to_detect_args)

KIND = QuantityKind


def example_plans():
    """The four example plans, built through plan_from_fields."""
    return {
        "a": plan_from_fields(reps=15, work_duration_s=60,
                              recovery_duration_s=60).plan,
        "b": plan_from_fields(reps=2, work_distance_m=1000,
                              recovery_duration_s=180).plan,
        "c": plan_from_fields(reps=6, work_distance_m=800,
                              recovery_duration_s=90,
                              warmup_duration_s=900, cooldown_distance_m=1000,
                              target_pace_s_per_km=225).plan,
        "d": plan_from_fields(reps=5, work_distance_m=1000,
                              recovery_distance_m=200,
                              warmup_distance_m=2000, cooldown_duration_s=600).plan,
    }


def test_example_plan_a():
    p = example_plans()["a"]
    assert p.block.reps == 15
    assert p.block.work == Quantity(KIND.DURATION, 60.0)
    assert p.block.recovery == Quantity(KIND.DURATION, 60.0)
    assert p.warmup is None and p.cooldown is None
    assert p.block.target_pace_s_per_km is None
    assert p.schema_version == 1


def test_example_plan_b():
    p = example_plans()["b"]
    assert p.block.reps == 2
    assert p.block.work == Quantity(KIND.DISTANCE, 1000.0)
    assert p.block.recovery == Quantity(KIND.DURATION, 180.0)
    assert p.warmup is None and p.cooldown is None
    assert p.block.target_pace_s_per_km is None


def test_example_plan_c():
    p = example_plans()["c"]
    assert p.block.reps == 6
    assert p.block.work == Quantity(KIND.DISTANCE, 800.0)
    assert p.block.recovery == Quantity(KIND.DURATION, 90.0)
    assert p.warmup == Quantity(KIND.DURATION, 900.0)
    assert p.cooldown == Quantity(KIND.DISTANCE, 1000.0)
    assert p.block.target_pace_s_per_km == 225.0


def test_example_plan_d():
    p = example_plans()["d"]
    assert p.block.reps == 5
    assert p.block.work == Quantity(KIND.DISTANCE, 1000.0)
    assert p.block.recovery == Quantity(KIND.DISTANCE, 200.0)
    assert p.warmup == Quantity(KIND.DISTANCE, 2000.0)
    assert p.cooldown == Quantity(KIND.DURATION, 600.0)
    assert p.block.target_pace_s_per_km is None


def test_absent_values_stay_none():
    p = plan_from_fields(reps=3, work_duration_s=60).plan
    assert p.block.recovery is None          # never 0
    assert p.warmup is None and p.cooldown is None
    assert p.block.target_pace_s_per_km is None


@pytest.mark.parametrize("obj,field", [
    (Quantity(KIND.DISTANCE, 1.0), "value"),
    (IntervalBlock(1, Quantity(KIND.DISTANCE, 1.0), None, None), "reps"),
    (example_plans()["a"], "schema_version"),
    (PlanIssue("c", "f", "error", "m"), "code"),
    (PlanResult(None, ()), "plan"),
])
def test_dataclasses_are_frozen(obj, field):
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obj, field, None)


AS_FIELDS_KEYS = {"reps", "work_distance_m", "work_duration_s",
                  "recovery_distance_m", "recovery_duration_s",
                  "warmup_distance_m", "warmup_duration_s",
                  "cooldown_distance_m", "cooldown_duration_s",
                  "target_pace_s_per_km"}


@pytest.mark.parametrize("name", ["a", "b", "c", "d"])
def test_as_fields_keys_and_round_trip(name):
    p = example_plans()[name]
    fields = p.as_fields()
    assert set(fields) == AS_FIELDS_KEYS
    assert plan_from_fields(**fields).plan == p


def test_module_imports_only_stdlib():
    path = Path(workout_plan.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import found"
            if node.module:
                roots.add(node.module.split(".")[0])
    assert roots, "expected at least one import"
    assert roots <= sys.stdlib_module_names


# ---------- exception classes (PlanValidationError, UnsupportedForPathError) ----------
# NO-WORDING RULE: every message used below is test-supplied; nothing asserts on
# library-produced message text, repr text, or exact joining format.

TEST_MESSAGE = "test-supplied message"


def make_pve():
    return PlanValidationError(
        (PlanIssue("test-code", "reps", "error", TEST_MESSAGE),))


def make_ufpe():
    return UnsupportedForPathError(code="test-code", field="recovery",
                                   path="detect", message=TEST_MESSAGE)


EXCEPTION_MAKERS = pytest.mark.parametrize(
    "make_exc", [make_pve, make_ufpe],
    ids=["PlanValidationError", "UnsupportedForPathError"])


def exception_attrs(e):
    if isinstance(e, PlanValidationError):
        return {"issues": e.issues}
    return {"code": e.code, "field": e.field, "path": e.path, "message": e.message}


@EXCEPTION_MAKERS
def test_exceptions_are_plain_exception_subclasses(make_exc):
    e = make_exc()
    assert isinstance(e, Exception)
    assert dataclasses.is_dataclass(type(e)) is False


@EXCEPTION_MAKERS
def test_exceptions_attributes_hold_supplied_values(make_exc):
    e = make_exc()
    if isinstance(e, PlanValidationError):
        assert isinstance(e.issues, tuple) and len(e.issues) == 1
        assert e.issues[0].code == "test-code"
    else:
        assert (e.code, e.field, e.path, e.message) == (
            "test-code", "recovery", "detect", TEST_MESSAGE)


def test_plan_validation_error_issues_tuple_from_list():
    issues = [PlanIssue("c1", "reps", "error", TEST_MESSAGE),
              PlanIssue("c2", "work", "error", "second test message")]
    e = PlanValidationError(issues)
    assert isinstance(e.issues, tuple) and e.issues == tuple(issues)
    e_kw = PlanValidationError(issues=issues)
    assert e_kw.issues == e.issues


def test_unsupported_for_path_error_keyword_and_default_message():
    e = UnsupportedForPathError(code="test-code", field="recovery",
                                path="detect", message=TEST_MESSAGE)
    assert (e.code, e.field, e.path, e.message) == (
        "test-code", "recovery", "detect", TEST_MESSAGE)
    e_pos = UnsupportedForPathError("test-code", "recovery", "detect", TEST_MESSAGE)
    assert exception_attrs(e_pos) == exception_attrs(e)
    e_default = UnsupportedForPathError("test-code", "recovery", "detect")
    assert e_default.message == ""


@EXCEPTION_MAKERS
def test_exceptions_str_relative(make_exc):
    e = make_exc()
    assert isinstance(str(e), str) and str(e)


def test_plan_validation_error_str_contains_test_messages():
    e = PlanValidationError(
        (PlanIssue("c1", "reps", "error", "first test message"),
         PlanIssue("c2", "work", "error", "second test message")))
    assert "first test message" in str(e)
    assert "second test message" in str(e)


def test_unsupported_for_path_error_str_is_test_message_or_code():
    e = UnsupportedForPathError("test-code", "recovery", "detect", TEST_MESSAGE)
    assert str(e) == TEST_MESSAGE
    e_no_msg = UnsupportedForPathError("test-code", "recovery", "detect")
    assert str(e_no_msg) == "test-code"


@EXCEPTION_MAKERS
def test_exceptions_args_replay(make_exc):
    e = make_exc()
    clone = type(e)(*e.args)
    assert type(clone) is type(e)
    assert exception_attrs(clone) == exception_attrs(e)
    assert str(clone) == str(e)


@EXCEPTION_MAKERS
def test_exceptions_raise_and_catch(make_exc):
    e = make_exc()
    try:
        raise e
    except Exception as caught:
        assert caught is e
        assert exception_attrs(caught) == exception_attrs(e)
    else:
        pytest.fail("exception was not raised")


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
@EXCEPTION_MAKERS
def test_exceptions_pickle_roundtrip(make_exc, protocol):
    e = make_exc()
    restored = pickle.loads(pickle.dumps(e, protocol=protocol))
    assert type(restored) is type(e)
    assert exception_attrs(restored) == exception_attrs(e)
    assert str(restored) == str(e)


@EXCEPTION_MAKERS
def test_exceptions_copy(make_exc):
    e = make_exc()
    for restored in (copy.copy(e), copy.deepcopy(e)):
        assert type(restored) is type(e)
        assert exception_attrs(restored) == exception_attrs(e)
        assert str(restored) == str(e)


@EXCEPTION_MAKERS
def test_exceptions_add_note(make_exc):
    e = make_exc()
    before = str(e)
    e.add_note("test note")
    assert e.__notes__ == ["test note"]
    assert str(e) == before


@EXCEPTION_MAKERS
def test_exceptions_raise_from_sets_cause(make_exc):
    e = make_exc()
    cause = ValueError("test cause")
    try:
        raise e from cause
    except Exception as caught:
        assert caught.__cause__ is cause
    else:
        pytest.fail("exception was not raised")


@EXCEPTION_MAKERS
def test_exceptions_contextmanager_passthrough(make_exc):
    e = make_exc()

    @contextlib.contextmanager
    def passthrough():
        yield

    try:
        with passthrough():
            raise e
    except Exception as caught:
        assert caught is e
        assert exception_attrs(caught) == exception_attrs(e)
    else:
        pytest.fail("exception was not raised")


def test_pickle_roundtrip_real_detect_error():
    plan = plan_from_fields(reps=2, work_duration_s=60).plan
    try:
        to_detect_args(plan)
    except UnsupportedForPathError as exc:
        orig = exc
    else:
        pytest.fail("to_detect_args did not raise")
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(orig, protocol=protocol))
        assert type(restored) is UnsupportedForPathError
        assert (restored.code, restored.field, restored.path) == (
            orig.code, orig.field, orig.path)
        assert str(restored) == str(orig)


def test_pickle_roundtrip_real_validation_error():
    try:
        build_plan_or_raise(reps=0, work_duration_s=60)
    except PlanValidationError as exc:
        orig = exc
    else:
        pytest.fail("build_plan_or_raise did not raise")
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(orig, protocol=protocol))
        assert type(restored) is PlanValidationError
        assert [(i.code, i.field) for i in restored.issues] == [
            (i.code, i.field) for i in orig.issues]
        assert str(restored) == str(orig)
