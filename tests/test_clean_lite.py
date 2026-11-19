import pytest

from clean_lite import (MAX_GAP, clean, fill_short_gaps, haversine, load_records, mmss,
                        path_d, rolling_mean)
from fit_builder import M_PER_DEG_LAT, build_fit, make_rows, sha256


# ---------- mmss ----------
@pytest.mark.parametrize("sec,expected", [(0, "0:00"), (59, "0:59"), (60, "1:00"),
                                          (330, "5:30"), (3599, "59:59"), (59.99, "0:59")])
def test_mmss(sec, expected):
    assert mmss(sec) == expected


# ---------- fill_short_gaps ----------
def test_fill_short_gaps_interpolates_linearly():
    t = list(range(6))
    out = fill_short_gaps([0.0, None, None, 3.0, 4.0, 5.0], t, MAX_GAP)
    assert out[1] == pytest.approx(1.0) and out[2] == pytest.approx(2.0)


def test_fill_short_gaps_leaves_long_gap_unfilled():
    t = list(range(30))
    vals = [1.0] + [None] * 28 + [2.0]
    assert fill_short_gaps(vals, t, MAX_GAP) == vals


def test_fill_short_gaps_never_extrapolates_edges():
    out = fill_short_gaps([None, 1.0, 2.0, None], [0, 1, 2, 3], MAX_GAP)
    assert out[0] is None and out[3] is None


def test_fill_short_gaps_no_gaps_is_identity():
    vals = [1.0, 2.0, 3.0]
    assert fill_short_gaps(vals, [0, 1, 2], MAX_GAP) == vals


# ---------- rolling_mean ----------
def test_rolling_mean_constant_signal_unchanged():
    assert rolling_mean([2.0] * 10, list(range(10))) == pytest.approx([2.0] * 10)


def test_rolling_mean_centred_five_point_average():
    out = rolling_mean([0, 0, 10, 0, 0], list(range(5)), 2)
    assert out[2] == pytest.approx(2.0)


def test_rolling_mean_ignores_none():
    assert rolling_mean([1.0, None, 3.0], [0, 1, 2], 2)[1] == pytest.approx(2.0)


def test_rolling_mean_does_not_cross_time_gap():
    out = rolling_mean([1.0, 1.0, 9.0, 9.0], [0, 1, 100, 101], 2)
    assert out[1] == pytest.approx(1.0) and out[2] == pytest.approx(9.0)


# ---------- haversine ----------
def test_haversine_zero():
    assert haversine(33.5, -7.6, 33.5, -7.6) == 0


def test_haversine_one_degree_latitude():
    assert haversine(0, 0, 1, 0) == pytest.approx(M_PER_DEG_LAT, rel=1e-6)


# ---------- clean ----------
def test_clean_steady_run_distance_and_pace():
    c = clean(make_rows(101, speed=4.0))
    assert c["dist"][-1] == pytest.approx(400.0, rel=0.01)
    assert c["pace"][50] == pytest.approx(250.0)
    assert c["gaps"] == [] and c["gps_jumps"] == []


def test_clean_ignores_gps_jumps():
    rows = make_rows(50, speed=3.0)
    for i in range(10, 50, 2):
        rows[i]["lat"] += 1.0
    c = clean(rows)
    assert len(c["gps_jumps"]) == 40
    assert c["dist"][-1] < 100  # no 100 km jumps counted


def test_clean_fills_short_gps_gap_only():
    c = clean(make_rows(60, no_gps=set(range(10, 15)) | set(range(30, 50))))
    assert all(c["lat"][i] is not None for i in range(10, 15))   # 5 s gap filled
    assert all(c["lat"][i] is None for i in range(35, 45))       # 20 s gap left empty


def test_clean_detects_recording_gap_and_adds_no_distance_across_it():
    rows = make_rows(100, speed=3.0, t=lambda i: i if i < 50 else i + 180)
    c = clean(rows)
    assert c["gaps"] == [(49, 230)]
    assert c["dist"][50] == pytest.approx(c["dist"][49])


def test_clean_heart_rate_gap_fill_keeps_raw():
    c = clean(make_rows(10, hr=lambda i: None if i in (3, 4) else 150))
    assert c["hr_raw"][3] is None and c["hr_filled"][3] == pytest.approx(150.0)


def test_clean_pace_missing_when_nearly_stopped():
    c = clean(make_rows(10, speed=0.2))
    assert all(p is None for p in c["pace"])


def test_clean_single_record():
    c = clean(make_rows(1))
    assert c["t"] == [0.0] and c["dist"] == [0.0]


# ---------- path_d ----------
def test_path_d_lifts_pen_at_missing_value():
    d = path_d([0, 1, 2, 3], [0, 0, None, 0], [0, 1, 2, 3])
    assert d.count("M") == 2


def test_path_d_lifts_pen_at_recording_gap():
    d = path_d([0, 1, 2], [0, 0, 0], [0, 1, 100])
    assert d.count("M") == 2


# ---------- load_records (real FIT parsing, synthetic file) ----------
def test_load_records_reads_fields(tmp_path):
    p = build_fit(tmp_path / "a.fit", 30, speed=3.0, hr=lambda i: None if i == 5 else 150)
    rows = load_records(p)
    assert len(rows) == 30
    assert rows[0]["speed"] == pytest.approx(3.0, abs=0.01)
    assert rows[0]["alt"] == pytest.approx(10.0, abs=0.5)
    assert rows[0]["lat"] == pytest.approx(33.5, abs=1e-5)
    assert rows[0]["lon"] == pytest.approx(-7.6, abs=1e-5)
    assert rows[5]["hr_raw"] is None and rows[6]["hr_raw"] == 150
    assert rows[1]["timestamp"] > rows[0]["timestamp"]


def test_load_records_missing_gps_is_none(tmp_path):
    rows = load_records(build_fit(tmp_path / "a.fit", 20, no_gps={3, 4}))
    assert rows[3]["lat"] is None and rows[3]["lon"] is None and rows[2]["lat"] is not None


def test_load_records_does_not_modify_file(tmp_path):
    p = build_fit(tmp_path / "a.fit", 30)
    before = sha256(p)
    load_records(p)
    assert sha256(p) == before
