"""MVP Step 1: validation rules for workout_plan.plan_from_fields."""
import pytest

import workout_plan
from workout_plan import PlanValidationError, build_plan_or_raise, plan_from_fields


def issue_pairs(result, field=None):
    pairs = [(i.code, i.field, i.severity) for i in result.issues]
    return [p for p in pairs if field is None or p[1] == field]


# ---------- missing values ----------
def test_all_fields_absent_reports_reps_and_work():
    r = plan_from_fields()
    assert r.plan is None and r.ok is False
    assert ("missing_required", "reps", "error") in issue_pairs(r)
    assert ("missing_required", "work", "error") in issue_pairs(r)
    assert len(r.issues) == 2


def test_reps_none_is_missing_required():
    r = plan_from_fields(work_duration_s=60)
    assert issue_pairs(r, "reps") == [("missing_required", "reps", "error")]
    assert r.plan is None


def test_work_with_neither_unit_is_missing_required():
    r = plan_from_fields(reps=3, recovery_duration_s=30)
    assert issue_pairs(r, "work") == [("missing_required", "work", "error")]
    assert r.plan is None


def test_reps_and_one_work_value_is_valid():
    r = plan_from_fields(reps=3, work_duration_s=60)
    assert r.ok and r.plan is not None and r.issues == ()


def test_every_optional_field_absent_is_valid():
    r = plan_from_fields(reps=1, work_distance_m=400)
    assert r.ok and r.plan.block.recovery is None
    assert r.plan.warmup is None and r.plan.cooldown is None
    assert r.plan.block.target_pace_s_per_km is None


# ---------- reps matrix: exactly one code per value ----------
@pytest.mark.parametrize("value,code", [
    (True, "wrong_type"), ("3", "wrong_type"),
    (2.0, "not_integer"), (2.5, "not_integer"),
    (float("nan"), "not_integer"), (float("inf"), "not_integer"),
    (0, "zero_value"), (-1, "negative_value"), (201, "above_maximum"),
    (1, None), (200, None),
])
def test_reps_validation_single_code(value, code):
    r = plan_from_fields(reps=value, work_duration_s=60)
    got = [c for c, f, _ in issue_pairs(r, "reps")]
    assert got == ([code] if code else [])


# ---------- quantity matrix over both kinds and all four intervals ----------
_BASE_QUANTITY_CASES = [
    (True, "wrong_type"), (False, "wrong_type"), ("5", "wrong_type"),
    (1 + 2j, "wrong_type"), ([1], "wrong_type"),
    (float("nan"), "not_finite"), (float("inf"), "not_finite"),
    (float("-inf"), "not_finite"),
    (0, "zero_value"), (0.0, "zero_value"), (-0.0, "zero_value"),
    (-1, "negative_value"), (0.5, "below_minimum"),
]


def _quantity_params():
    out = []
    for interval in ("work", "recovery", "warmup", "cooldown"):
        for kind, unit, max_v in (("distance", "distance_m", 100000.0),
                                  ("duration", "duration_s", 86400.0)):
            for value, code in _BASE_QUANTITY_CASES:
                out.append((interval, f"{interval}_{unit}", value, code))
            out.append((interval, f"{interval}_{unit}", 1.0, None))
            out.append((interval, f"{interval}_{unit}", max_v, None))
            out.append((interval, f"{interval}_{unit}", max_v + 1, "above_maximum"))
            out.append((interval, f"{interval}_{unit}", 10 ** 400, "above_maximum"))
    return out


@pytest.mark.parametrize("interval,kwarg,value,code", _quantity_params())
def test_quantity_validation_single_code(interval, kwarg, value, code):
    kwargs = {"reps": 2}
    if interval != "work":
        kwargs["work_duration_s"] = 60
    kwargs[kwarg] = value
    r = plan_from_fields(**kwargs)
    got = [c for c, f, _ in issue_pairs(r, interval)]
    assert got == ([code] if code else [])
    # exactly one issue on that field
    assert len([i for i in r.issues if i.field == interval]) == (1 if code else 0)


def test_quantity_issue_count_is_one_for_conflicting_invalid_pair():
    r = plan_from_fields(reps=2, work_distance_m=0, work_duration_s=-1)
    assert issue_pairs(r, "work") == [("conflicting_units", "work", "error")]


# ---------- target pace: steps 1, 3, 4, 5, 8 only ----------
@pytest.mark.parametrize("value,code", [
    (True, "wrong_type"), ("4:05", "wrong_type"),
    (float("nan"), "not_finite"), (float("inf"), "not_finite"),
    (float("-inf"), "not_finite"),
    (0, "zero_value"), (0.0, "zero_value"), (-0.0, "zero_value"),
    (-1, "negative_value"),
    (10 ** 400, "not_finite"),
    (225, None), (0.001, None), (1e6, None),
])
def test_target_pace_validation_single_code(value, code):
    r = plan_from_fields(reps=2, work_duration_s=60, target_pace_s_per_km=value)
    got = [c for c, f, _ in issue_pairs(r, "target_pace")]
    assert got == ([code] if code else [])


# ---------- fractional metres ----------
def test_fractional_metres_accepted_and_stored():
    r = plan_from_fields(reps=2, work_distance_m=1609.34)
    assert r.ok
    assert r.plan.block.work.value == 1609.34


# ---------- conflicting units ----------
@pytest.mark.parametrize("interval", ["work", "recovery", "warmup", "cooldown"])
def test_conflicting_units_one_issue(interval):
    kwargs = {"reps": 2, "work_duration_s": 60}
    if interval == "work":
        kwargs["work_distance_m"] = 100
    else:
        kwargs[f"{interval}_distance_m"] = 100
        kwargs[f"{interval}_duration_s"] = 30
    r = plan_from_fields(**kwargs)
    assert issue_pairs(r, interval) == [("conflicting_units", interval, "error")]
    assert r.plan is None


# ---------- several errors collected at once ----------
def test_multiple_errors_collected_in_field_order():
    r = plan_from_fields(reps=True, work_distance_m=100, work_duration_s=60,
                         recovery_duration_s=-1, target_pace_s_per_km=0)
    assert r.plan is None and r.ok is False
    assert [(i.code, i.field) for i in r.issues] == [
        ("wrong_type", "reps"),
        ("conflicting_units", "work"),
        ("negative_value", "recovery"),
        ("zero_value", "target_pace"),
    ]


# ---------- warnings ----------
def test_recovery_unused_single_rep_warning():
    r = plan_from_fields(reps=1, work_duration_s=60, recovery_duration_s=30)
    assert r.ok and r.plan is not None
    assert issue_pairs(r, "recovery") == [
        ("recovery_unused_single_rep", "recovery", "warning")]


def test_recovery_unused_single_rep_absent_for_two_reps():
    r = plan_from_fields(reps=2, work_duration_s=60, recovery_duration_s=30)
    assert r.issues == ()


def test_recovery_unused_single_rep_absent_when_reps_invalid():
    r = plan_from_fields(reps=True, work_duration_s=60, recovery_duration_s=30)
    assert all(i.code != "recovery_unused_single_rep" for i in r.issues)


def test_recovery_unused_single_rep_absent_when_recovery_invalid():
    r = plan_from_fields(reps=1, work_duration_s=60, recovery_duration_s=-1)
    assert all(i.code != "recovery_unused_single_rep" for i in r.issues)


# ---------- no detector-limit warnings exist ----------
def test_short_extreme_plan_has_no_issues():
    for pace in (0.001, 1e6):
        r = plan_from_fields(reps=10, work_duration_s=1, recovery_duration_s=1,
                             target_pace_s_per_km=pace)
        assert r.issues == () and r.ok


def test_short_distance_work_has_no_issues():
    r = plan_from_fields(reps=10, work_distance_m=10,
                         target_pace_s_per_km=1e6)
    assert r.issues == () and r.ok


# ---------- build_plan_or_raise ----------
def test_build_plan_or_raise_returns_plan():
    plan = build_plan_or_raise(reps=4, work_distance_m=800,
                               recovery_duration_s=90)
    assert plan.block.reps == 4 and plan.block.work.value == 800.0


def test_build_plan_or_raise_raises_with_issues():
    with pytest.raises(PlanValidationError) as exc:
        build_plan_or_raise(reps=0, work_duration_s=60)
    assert exc.value.issues
    assert all(isinstance(i, workout_plan.PlanIssue) for i in exc.value.issues)
