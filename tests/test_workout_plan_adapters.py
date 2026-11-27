"""MVP Step 1: adapters translating WorkoutPlan into legacy CLI arguments."""
from pathlib import Path

import pytest

import clean_lite
import detect
import report
import segments
import workout_plan
from workout_plan import (QuantityKind, UnsupportedForPathError, plan_from_fields,
                          to_detect_args, to_segments_args)

KIND = QuantityKind


def make_plan(**kwargs):
    base = {"reps": 2, "work_duration_s": 60, "recovery_duration_s": 30}
    base.update(kwargs)
    result = plan_from_fields(**base)
    assert result.ok, result.issues
    return result.plan


def make_distance_plan(**kwargs):
    base = {"reps": 2, "work_distance_m": 1000, "recovery_duration_s": 30}
    base.update(kwargs)
    result = plan_from_fields(**base)
    assert result.ok, result.issues
    return result.plan


# ---------- legacy parity: segments.parse_plan strings ----------
# Harvested from tests/test_segments.py::test_parse_plan_valid and
# tests/test_plan_validation.py::test_segments_parse_plan_valid_unchanged
SEGMENTS_PLAN_STRINGS = [
    "2x1000", "6x1000m", "2 x 1000 m", "3×400", "6X1000",
    "1x1000", "1x1", "2×1000",
]


@pytest.mark.parametrize("text", SEGMENTS_PLAN_STRINGS)
def test_segments_plan_string_parity(text):
    legacy_reps, legacy_m = segments.parse_plan(text)
    plan = plan_from_fields(reps=legacy_reps,
                            work_distance_m=legacy_m).plan
    args = to_segments_args(plan).args
    assert args[0] == legacy_reps and type(args[0]) is int
    assert args[1] == legacy_m and type(args[1]) is int
    assert args[2] is None  # no recovery given


# ---------- legacy parity: paused-path rest value ----------
# Rest value 180 is the CLI argument used with the paused path in
# tests/test_segments.py::test_segments_cli_end_to_end and
# tests/test_report.py::test_report_cli_end_to_end (float("180") == 180.0).
def test_segments_rest_parity():
    plan = plan_from_fields(reps=2, work_distance_m=1000,
                            recovery_duration_s=180.0).plan
    args = to_segments_args(plan).args
    assert args[2] == float("180") and type(args[2]) is float


# ---------- legacy parity: detect.parse_plan / parse_duration strings ----------
# Harvested from tests/test_detect.py::test_parse_plan_valid,
# tests/test_detect.py::test_parse_duration_valid and
# tests/test_plan_validation.py::test_detect_parse_plan_valid_unchanged
DETECT_PLAN_STRINGS = [
    "15x1min", "10x90s", "15x1.5min", "8 x 30sec", "1x1min", "15x1s",
]
DETECT_REST_STRINGS = ["1min", "60", "90s", "1.5min", "45sec"]


@pytest.mark.parametrize("plan_text", DETECT_PLAN_STRINGS)
@pytest.mark.parametrize("rest_text", DETECT_REST_STRINGS)
def test_detect_plan_string_parity(plan_text, rest_text):
    legacy_reps, legacy_work_s = detect.parse_plan(plan_text)
    legacy_rest_s = detect.parse_duration(rest_text)
    plan = plan_from_fields(reps=legacy_reps, work_duration_s=legacy_work_s,
                            recovery_duration_s=legacy_rest_s).plan
    args = to_detect_args(plan).args
    assert args == (legacy_reps, legacy_work_s, legacy_rest_s)
    assert type(args[0]) is int
    assert type(args[1]) is float and type(args[2]) is float


# ---------- documented divergences (model side only) ----------
def test_divergence_work_below_one_second_rejected():
    # Audit section 4.2: legacy detect accepts values that round to >= 1 s
    # (e.g. 0.6 s); the model requires >= MIN_DURATION_S.
    r = plan_from_fields(reps=2, work_duration_s=0.6, recovery_duration_s=60)
    assert [(i.code, i.field) for i in r.issues] == [("below_minimum", "work")]


def test_divergence_reps_above_maximum_rejected():
    # Legacy parsers have no upper bound on rep count; the model caps at 200.
    r = plan_from_fields(reps=201, work_duration_s=60)
    assert [(i.code, i.field) for i in r.issues] == [("above_maximum", "reps")]


def test_divergence_fractional_metres_accepted():
    r = plan_from_fields(reps=2, work_distance_m=1609.34)
    assert r.ok


@pytest.mark.parametrize("value,code", [
    (0, "zero_value"), (-1, "negative_value"), (float("nan"), "not_finite"),
])
def test_divergence_explicit_recovery_rejected(value, code):
    # On the paused path the legacy rest argument accepts these via float();
    # the model rejects an explicit invalid recovery.
    r = plan_from_fields(reps=2, work_duration_s=60,
                         recovery_duration_s=value)
    assert [(i.code, i.field) for i in r.issues] == [(code, "recovery")]


# ---------- legacy-consistent rejections ----------
@pytest.mark.parametrize("kwargs,field", [
    ({"reps": 0, "work_duration_s": 60}, "reps"),
    ({"reps": 2, "work_distance_m": 0}, "work"),
    ({"reps": 2, "work_duration_s": 0}, "work"),
    ({"reps": 2, "work_duration_s": 60, "recovery_duration_s": 0}, "recovery"),
])
def test_legacy_consistent_zero_rejections(kwargs, field):
    r = plan_from_fields(**kwargs)
    assert [(i.code, i.field) for i in r.issues] == [("zero_value", field)]


# ---------- adapter table: to_segments_args ----------
def test_segments_rejects_time_work():
    plan = make_plan()
    with pytest.raises(UnsupportedForPathError) as exc:
        to_segments_args(plan)
    assert (exc.value.code, exc.value.field, exc.value.path) == (
        "work_kind_not_supported", "work", "segments")


def test_segments_recovery_duration_gives_float_rest():
    plan = make_distance_plan(recovery_duration_s=45.5)
    res = to_segments_args(plan)
    assert res.args == (2, 1000, 45.5)
    assert type(res.args[2]) is float


def test_segments_recovery_absent_gives_none_not_zero():
    plan = plan_from_fields(reps=2, work_distance_m=1000).plan
    res = to_segments_args(plan)
    assert res.args[2] is None
    assert res.placeholders == ()


def test_segments_recovery_distance_ignored():
    plan = plan_from_fields(reps=2, work_distance_m=1000,
                            recovery_distance_m=200).plan
    res = to_segments_args(plan)
    assert res.args[2] is None
    assert ("recovery_distance_not_analyzed", "recovery") in res.ignored
    assert plan.block.recovery.kind is KIND.DISTANCE  # preserved in model


def test_segments_ignored_codes_fixed_order():
    plan = plan_from_fields(
        reps=2, work_distance_m=1000, recovery_distance_m=200,
        warmup_duration_s=300, cooldown_distance_m=500,
        target_pace_s_per_km=225).plan
    res = to_segments_args(plan)
    assert res.ignored == (
        ("recovery_distance_not_analyzed", "recovery"),
        ("warmup_not_analyzed", "warmup"),
        ("cooldown_not_analyzed", "cooldown"),
        ("target_pace_not_analyzed", "target_pace"),
    )
    assert res.placeholders == ()


def test_segments_target_m_int_for_integral_metres():
    plan = plan_from_fields(reps=2, work_distance_m=1000).plan
    assert type(to_segments_args(plan).args[1]) is int


def test_segments_target_m_float_for_fractional_metres():
    plan = plan_from_fields(reps=2, work_distance_m=1609.34).plan
    args = to_segments_args(plan).args
    assert args[1] == 1609.34 and type(args[1]) is float


# ---------- adapter table: to_detect_args ----------
def test_detect_rejects_distance_work():
    plan = make_distance_plan()
    with pytest.raises(UnsupportedForPathError) as exc:
        to_detect_args(plan)
    assert (exc.value.code, exc.value.field, exc.value.path) == (
        "work_kind_not_supported", "work", "detect")


def test_detect_multi_rep_recovery_duration_ok():
    plan = make_plan(recovery_duration_s=75)
    res = to_detect_args(plan)
    assert res.args == (2, 60.0, 75.0)
    assert type(res.args[1]) is float and type(res.args[2]) is float
    assert res.placeholders == ()


def test_detect_multi_rep_recovery_absent_raises():
    plan = plan_from_fields(reps=3, work_duration_s=60).plan
    with pytest.raises(UnsupportedForPathError) as exc:
        to_detect_args(plan)
    assert (exc.value.code, exc.value.field, exc.value.path) == (
        "recovery_required", "recovery", "detect")


def test_detect_multi_rep_recovery_distance_raises():
    plan = plan_from_fields(reps=3, work_duration_s=60,
                            recovery_distance_m=200).plan
    with pytest.raises(UnsupportedForPathError) as exc:
        to_detect_args(plan)
    assert (exc.value.code, exc.value.field, exc.value.path) == (
        "recovery_distance_not_supported", "recovery", "detect")


def test_detect_single_rep_recovery_absent_placeholder():
    plan = plan_from_fields(reps=1, work_duration_s=60).plan
    res = to_detect_args(plan)
    assert res.args == (1, 60.0, 0.0)
    assert res.placeholders == (("rest_placeholder_zero", "recovery"),)
    assert plan.block.recovery is None  # placeholder is not a prescribed zero


def test_detect_single_rep_recovery_distance_placeholder_and_ignored():
    plan = plan_from_fields(reps=1, work_duration_s=60,
                            recovery_distance_m=200).plan
    res = to_detect_args(plan)
    assert res.args[2] == 0.0
    assert res.placeholders == (("rest_placeholder_zero", "recovery"),)
    assert ("recovery_distance_not_analyzed", "recovery") in res.ignored
    assert plan.block.recovery.kind is KIND.DISTANCE


def test_detect_single_rep_recovery_duration_no_placeholder():
    plan = plan_from_fields(reps=1, work_duration_s=60,
                            recovery_duration_s=45).plan
    res = to_detect_args(plan)
    assert res.args == (1, 60.0, 45.0)
    assert res.placeholders == ()


def test_adapters_do_not_modify_plan():
    plan = plan_from_fields(
        reps=1, work_duration_s=60, warmup_duration_s=10,
        cooldown_duration_s=10, target_pace_s_per_km=200).plan
    before = plan.as_fields()
    to_detect_args(plan)
    assert plan.as_fields() == before
    plan2 = make_distance_plan()
    before2 = plan2.as_fields()
    to_segments_args(plan2)
    assert plan2.as_fields() == before2


# ---------- drop-in equivalence: paused path (report.render_report) ----------
def test_segments_drop_in_equivalence(paused_fit):
    """Same HTML whether plan args come from legacy parsing or the adapter.

    Plan values mirror the existing paused-path tests:
    tests/test_segments.py::test_segments_cli_end_to_end and
    tests/test_report.py::test_report_cli_end_to_end use plan "2x1000" with
    rest argument 180 on the paused_fit fixture.
    """
    rows = clean_lite.load_records(paused_fit)
    c = clean_lite.clean(rows)
    watch_total, laps = segments.read_watch_summary(paused_fit)
    odo = segments.watch_odometer(c, laps) if laps else None
    segs = [segments.describe(c, a, b, odo)
            for a, b in segments.split_at_pauses(c["t"])]
    report.label_stretches(segs)

    legacy_reps, legacy_target = segments.parse_plan("2x1000")
    legacy_rest = float("180")  # report.py/segments.py do float(sys.argv[3])
    html_legacy = report.render_report(
        Path(paused_fit).stem, str(rows[0]["timestamp"]),
        legacy_reps, legacy_target, legacy_rest, c, segs, watch_total)

    plan = plan_from_fields(reps=legacy_reps, work_distance_m=legacy_target,
                            recovery_duration_s=legacy_rest).plan
    a = to_segments_args(plan).args
    html_adapter = report.render_report(
        Path(paused_fit).stem, str(rows[0]["timestamp"]),
        a[0], a[1], a[2], c, segs, watch_total)

    assert html_legacy == html_adapter


# ---------- drop-in equivalence: detect path (detect.detect_reps) ----------
def test_detect_drop_in_equivalence(interval_fit):
    """detect_reps returns identical results for legacy vs adapter args.

    Plan values mirror the existing detect-path tests:
    tests/test_detect.py::test_detect_cli_end_to_end and siblings use
    "15x1min" with rest "1min" on the interval_fit fixture.
    """
    rows = clean_lite.load_records(interval_fit)
    c = clean_lite.clean(rows)

    n, work = detect.parse_plan("15x1min")
    rest = detect.parse_duration("1min")
    legacy_result = detect.detect_reps(c, n, work, rest)

    plan = plan_from_fields(reps=n, work_duration_s=work,
                            recovery_duration_s=rest).plan
    args = to_detect_args(plan).args
    assert args == (n, work, rest)
    assert detect.detect_reps(c, *args) == legacy_result
