import copy
import datetime as dt
import json

import engine_bridge
from clean_lite import clean
from fit_builder import make_rows


def test_started_at_utc_naive_is_utc():
    rows = make_rows(10)
    assert engine_bridge.started_at_utc(rows) == "2026-11-11T06:00:00+00:00"


def test_started_at_utc_converts_offset_to_utc():
    rows = [{"timestamp": dt.datetime(2026, 11, 11, 7, 0, 0,
                                     tzinfo=dt.timezone(dt.timedelta(hours=1)))}]
    assert engine_bridge.started_at_utc(rows) == "2026-11-11T06:00:00+00:00"


def test_started_at_utc_drops_microseconds():
    rows = [{"timestamp": dt.datetime(2026, 11, 11, 6, 0, 0, 123456,
                                     tzinfo=dt.timezone.utc)}]
    assert engine_bridge.started_at_utc(rows) == "2026-11-11T06:00:00+00:00"


def test_display_date():
    assert engine_bridge.display_date("2026-11-11T06:00:00+00:00") == "11 Nov 2026"
    assert engine_bridge.display_date("2027-01-05T06:00:00+00:00") == "5 Jan 2027"
    assert engine_bridge.display_date("2026-12-07T06:00:00+00:00") == "7 Dec 2026"


def test_build_samples_steady_run():
    c = clean(make_rows(100, speed=4.0))
    s = engine_bridge.build_samples(c)
    assert s["t"] == list(range(100))
    assert len(s["pace"]) == 100 and len(s["hr"]) == 100
    assert s["pace"][50] == 250.0
    assert s["hr"][50] == 150.0
    json.dumps(s, allow_nan=False)


def test_build_samples_paused_recording():
    rows = make_rows(200, speed=3.0, t=lambda i: i if i < 100 else i + 180)
    c = clean(rows)
    s = engine_bridge.build_samples(c)
    assert len(s["t"]) == 380
    assert s["t"] == list(range(380))
    for i in (99, 280):
        assert s["pace"][i] is not None and s["hr"][i] is not None
    for i in (100, 279):
        assert s["pace"][i] is None and s["hr"][i] is None
    json.dumps(s, allow_nan=False)


def test_build_samples_hr_all_missing():
    c = clean(make_rows(50, speed=3.0, hr=None))
    s = engine_bridge.build_samples(c)
    assert all(v is None for v in s["hr"])
    assert any(v is not None for v in s["pace"])
    json.dumps(s, allow_nan=False)


def test_build_samples_short_hr_gap_filled():
    c = clean(make_rows(50, speed=3.0,
                        hr=lambda i: None if i in (3, 4) else 150))
    s = engine_bridge.build_samples(c)
    assert s["hr"][3] == 150.0
    assert s["hr"][4] == 150.0
    json.dumps(s, allow_nan=False)


def test_build_samples_speed_all_missing():
    c = clean(make_rows(50, speed=None, hr=150))
    s = engine_bridge.build_samples(c)
    assert all(v is None for v in s["pace"])
    assert any(v is not None for v in s["hr"])
    json.dumps(s, allow_nan=False)


def test_build_samples_does_not_change_c():
    c = clean(make_rows(200, speed=3.0, t=lambda i: i if i < 100 else i + 180,
                        hr=lambda i: None if i in (3, 4) else 150))
    before = copy.deepcopy(c)
    engine_bridge.build_samples(c)
    assert c == before
