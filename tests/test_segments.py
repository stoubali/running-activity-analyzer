import csv

import pytest

from clean_lite import clean
from fit_builder import build_fit, make_rows, sha256
from segments import (MIN_REP_SECONDS, describe, parse_plan, read_watch_summary,
                      split_at_pauses, watch_odometer)


# ---------- parse_plan ----------
@pytest.mark.parametrize("text,expected", [("2x1000", (2, 1000)), ("6x1000m", (6, 1000)),
                                           ("2 x 1000 m", (2, 1000)), ("3×400", (3, 400)),
                                           ("6X1000", (6, 1000))])
def test_parse_plan_valid(text, expected):
    assert parse_plan(text) == expected


@pytest.mark.parametrize("text", ["15x1min", "2x1000km", "abc", "", "x1000"])
def test_parse_plan_invalid_exits(text):
    with pytest.raises(SystemExit):
        parse_plan(text)


@pytest.mark.xfail(strict=True, reason="Step 3: zero-value plans are currently accepted")
@pytest.mark.parametrize("text", ["0x1000", "2x0"])
def test_parse_plan_rejects_zero(text):
    with pytest.raises(SystemExit):
        parse_plan(text)


# ---------- read_watch_summary ----------
def test_read_watch_summary_with_laps(tmp_path):
    p = build_fit(tmp_path / "a.fit", 100, laps=[(50, 150), (50, 150)])
    total, laps = read_watch_summary(p)
    assert total == pytest.approx(300.0)
    assert laps == [(50.0, 150.0), (50.0, 150.0)]


def test_read_watch_summary_without_laps(tmp_path):
    total, laps = read_watch_summary(build_fit(tmp_path / "a.fit", 100))
    assert laps == [] and total is not None


def test_read_watch_summary_without_session(tmp_path):
    total, laps = read_watch_summary(build_fit(tmp_path / "a.fit", 100, session=False))
    assert total is None and laps == []


# ---------- split_at_pauses ----------
def test_split_no_pause():
    assert split_at_pauses(list(range(50))) == [(0, 49)]


def test_split_one_pause():
    t = list(range(10)) + [100 + i for i in range(10)]
    assert split_at_pauses(t) == [(0, 9), (10, 19)]


def test_split_two_pauses():
    t = [0, 1, 2, 50, 51, 100, 101]
    assert split_at_pauses(t) == [(0, 2), (3, 4), (5, 6)]


def test_split_threshold_is_strictly_greater_than_max_gap():
    assert split_at_pauses([0, 1, 11]) == [(0, 2)]       # gap of exactly 10 s: not a pause
    assert split_at_pauses([0, 1, 12]) == [(0, 1), (2, 2)]  # 11 s: pause


def test_split_single_record():
    assert split_at_pauses([0.0]) == [(0, 0)]


# ---------- describe ----------
def test_describe_basic_stats():
    c = clean(make_rows(101, speed=4.0, hr=lambda i: 100 + i))
    d = describe(c, 0, 100)
    assert d["duration_s"] == 100
    assert d["distance_m"] == pytest.approx(400.0, rel=0.01)
    assert d["pace_s_km"] == pytest.approx(250.0, rel=0.01)
    assert d["avg_hr"] == pytest.approx(150.0)
    assert d["max_hr"] == 200
    assert d["end_hr"] == pytest.approx(190.0)       # mean of the last 20 s: 180..200
    assert d["est_distance_m"] is None and d["best_m"] == d["distance_m"]


def test_describe_end_hr_uses_last_20_seconds_only():
    c = clean(make_rows(100, hr=lambda i: 100 if i < 79 else 180))
    assert describe(c, 0, 99)["end_hr"] == pytest.approx(180.0)


def test_describe_single_record_has_no_pace():
    d = describe(clean(make_rows(10)), 3, 3)
    assert d["duration_s"] == 0 and d["pace_s_km"] is None


def test_describe_no_heart_rate():
    d = describe(clean(make_rows(20, hr=None)), 0, 19)
    assert d["avg_hr"] is None and d["end_hr"] is None and d["max_hr"] is None


def test_describe_counts_gps_problems():
    rows = make_rows(40, no_gps=set(range(10, 30)))
    d = describe(clean(rows), 0, 39)
    assert d["no_gps"] > 0.05 * 40


def test_describe_uses_lap_estimate_when_odometer_given():
    c = clean(make_rows(101, speed=4.0))
    odo = watch_odometer(c, [(100.0, 500.0)])
    d = describe(c, 0, 100, odo)
    assert d["est_distance_m"] == pytest.approx(500.0)
    assert d["best_m"] == d["est_distance_m"]
    assert d["pace_s_km"] == pytest.approx(200.0)


# ---------- watch_odometer ----------
def test_odometer_is_monotonic_and_ends_at_lap_total():
    c = clean(make_rows(201, speed=3.0))
    odo = watch_odometer(c, [(100.0, 300.0), (100.0, 320.0)])
    assert all(b >= a for a, b in zip(odo, odo[1:]))
    assert odo[-1] == pytest.approx(620.0)


def test_odometer_ignores_paused_time():
    t = lambda i: i if i < 100 else i + 180
    c = clean(make_rows(200, speed=3.0, t=t))
    odo = watch_odometer(c, [(100.0, 300.0), (100.0, 300.0)])
    assert odo[99] == pytest.approx(300.0, abs=5.0)
    assert odo[-1] == pytest.approx(600.0)


# ---------- CLI: segments.py (paused workout) ----------
def test_segments_cli_end_to_end(paused_fit, run_script, out_dir):
    before = sha256(paused_fit)
    r = run_script("segments.py", paused_fit, "2x1000", 180)
    assert r.returncode == 0, r.stderr
    assert "Traceback" not in r.stderr
    rows = list(csv.DictReader(open(out_dir / "paused_segments.csv")))
    assert [x["label"] for x in rows] == ["rep 1", "rep 2"]
    assert float(rows[1]["rest_before_s"]) == pytest.approx(181.0, abs=1.0)
    assert float(rows[0]["duration_s"]) >= MIN_REP_SECONDS
    assert sha256(paused_fit) == before
