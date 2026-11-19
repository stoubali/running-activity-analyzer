import csv

import pytest

import detect
from clean_lite import clean
from detect import (DURATION_TOL, MIN_CONTRAST, detect_reps, parse_duration, parse_plan,
                    speed_grid)
from fit_builder import make_rows, sha256, square_wave


def detect_on(speed, n_rows=1800, n=15, work=60, rest=60, **kw):
    return detect_reps(clean(make_rows(n_rows, speed=speed, **kw)), n, work, rest)


# ---------- parse_plan / parse_duration ----------
@pytest.mark.parametrize("text,expected", [("15x1min", (15, 60.0)), ("10x90s", (10, 90.0)),
                                           ("15x1.5min", (15, 90.0)), ("8 x 30sec", (8, 30.0))])
def test_parse_plan_valid(text, expected):
    assert parse_plan(text) == expected


@pytest.mark.parametrize("text", ["6x1000m", "2x1000", "abc", "15x1h"])
def test_parse_plan_unsupported_exits(text):
    with pytest.raises(SystemExit):
        parse_plan(text)


@pytest.mark.parametrize("text,expected", [("1min", 60.0), ("60", 60.0), ("90s", 90.0),
                                           ("1.5min", 90.0), ("45sec", 45.0)])
def test_parse_duration_valid(text, expected):
    assert parse_duration(text) == expected


@pytest.mark.parametrize("text", ["1:00", "-5", "abc", ""])
def test_parse_duration_invalid_exits(text):
    with pytest.raises(SystemExit):
        parse_duration(text)


@pytest.mark.xfail(strict=True, reason="Step 3: zero work/rest/reps crash with ZeroDivisionError")
@pytest.mark.parametrize("n,work,rest", [(15, 60, 0), (15, 0, 60), (0, 60, 60)])
def test_zero_plan_values_exit_cleanly(n, work, rest):
    with pytest.raises(SystemExit):
        detect_on(square_wave(), n=n, work=work, rest=rest)


# ---------- speed_grid ----------
def test_speed_grid_length_and_values():
    v = speed_grid(clean(make_rows(100, speed=3.0)))
    assert len(v) == 100 and v == pytest.approx([3.0] * 100)


def test_speed_grid_interpolates_missing_speed():
    v = speed_grid(clean(make_rows(60, speed=lambda i: None if 20 <= i < 30 else 3.0)))
    assert v == pytest.approx([3.0] * 60)


def test_speed_grid_no_speed_exits():
    with pytest.raises(SystemExit):
        speed_grid(clean(make_rows(50, speed=None)))


# ---------- detect_reps on synthetic signals ----------
def test_detect_clean_signal_exact_boundaries_no_flags():
    reps, t0, fast, slow = detect_on(square_wave())
    assert len(reps) == 15 and t0 == 0
    for k, r in enumerate(reps):
        assert abs(r["start"] - 120 * k) <= 1 and abs(r["end"] - (120 * k + 60)) <= 1
    assert fast == pytest.approx(4.0, abs=0.1) and slow == pytest.approx(1.0, abs=0.1)
    # only rep 1 start may carry the "already running" note; no weak/edge flags elsewhere
    assert all(not r["flags"] for r in reps[1:-1])


def test_detect_with_warmup_offset():
    reps, t0, _, _ = detect_on(square_wave(offset=100), n_rows=1900)
    assert t0 == pytest.approx(100, abs=1)
    assert [round(r["start"]) for r in reps[:3]] == pytest.approx([100, 220, 340], abs=1)


def test_detect_noisy_signal_within_two_seconds():
    import random
    rnd, base = random.Random(1), square_wave()
    reps, *_ = detect_on(lambda i: max(0.0, base(i) + rnd.gauss(0, 0.4)))
    assert len(reps) == 15
    assert max(abs(r["start"] - 120 * k) for k, r in enumerate(reps)) <= 2


def test_detect_single_rep():
    reps, *_ = detect_on(square_wave(), n_rows=300, n=1)
    assert len(reps) == 1


def test_detect_follows_real_timing_when_plan_durations_are_off():
    reps, *_ = detect_on(square_wave(), n=15, work=45, rest=75)
    assert {round(r["end"] - r["start"]) for r in reps} == {60}


def test_detect_recording_that_starts_mid_run_is_flagged():
    reps, *_ = detect_on(lambda i: 4.0 if i < 60 else (1.0 if i < 120 else 4.0), n_rows=180,
                         n=2, work=60, rest=60)
    assert any("already running" in f for f in reps[0]["flags"])


def test_detect_plan_longer_than_recording_exits():
    with pytest.raises(SystemExit):
        detect_on(square_wave(), n_rows=100)


def test_detect_flat_speed_still_returns_n_reps_but_flags_boundaries():
    """Characterization: detection never returns 'not found' (hardening is planned later)."""
    reps, *_ = detect_on(3.0)
    assert len(reps) == 15
    assert sum(len(r["flags"]) for r in reps) >= 15


def test_detect_wrong_rep_count_is_silently_accepted():
    """Characterization: plan of 12 against 15 real reps returns 12 with almost no warning."""
    reps, *_ = detect_on(square_wave(), n=12)
    assert len(reps) == 12
    assert sum(len(r["flags"]) for r in reps) <= 2


def test_detect_weak_contrast_boundary_is_flagged():
    reps, *_ = detect_on(lambda i: 3.0 + 0.5 * ((i % 120) < 60))
    assert any("weak speed change" in f for r in reps for f in r["flags"])
    assert MIN_CONTRAST == 1.5


@pytest.mark.xfail(strict=True, reason="Step 4: long record gaps are interpolated without a gap warning")
def test_long_record_gap_is_reported_as_missing_data():
    base = square_wave()
    rows = [r for i, r in enumerate(make_rows(1800, speed=base)) if not 600 <= i < 1200]
    reps, *_ = detect_reps(clean(rows), 15, 60, 60)
    text = " ".join(f for r in reps for f in r["flags"]).lower()
    assert "gap" in text or "missing" in text


def test_build_segments_labels_and_rest():
    c = clean(make_rows(1800, speed=square_wave()))
    reps, *_ = detect_reps(c, 15, 60, 60)
    segs = detect.build_segments(c, reps, None)
    assert [s["label"] for s in segs[:2]] == ["Rep 1", "Rep 2"]
    assert segs[0]["rest_before_s"] is None
    assert segs[1]["rest_before_s"] == pytest.approx(60, abs=2)
    assert segs[0]["duration_s"] == pytest.approx(60, abs=2)
    assert DURATION_TOL == 0.10


# ---------- CLI: detect.py ----------
def test_detect_cli_end_to_end(interval_fit, run_script, out_dir):
    before = sha256(interval_fit)
    r = run_script("detect.py", interval_fit, "15x1min", "1min")
    assert r.returncode == 0, r.stderr
    assert "Traceback" not in r.stderr and "Detected 15 reps" in r.stdout
    rows = list(csv.DictReader(open(out_dir / "intervals_reps.csv")))
    assert len(rows) == 15 and rows[0]["label"] == "Rep 1"
    assert (out_dir / "intervals_report.html").read_text(encoding="utf-8").startswith("<!doctype html>")
    assert sha256(interval_fit) == before


@pytest.mark.parametrize("extra", [[], ["15x1min"], ["15x1min", "1min", "extra"]])
def test_detect_cli_wrong_argument_count(extra, interval_fit, run_script):
    assert run_script("detect.py", interval_fit, *extra).returncode != 0
