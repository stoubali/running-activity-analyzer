import copy
import random
import re

import pytest

import detect
from clean_lite import clean
from detect import detect_reps, no_clear_intervals
from fit_builder import build_fit, make_rows, sha256, square_wave


def detect_on(speed, n_rows=1800, n=15, work=60, rest=60, **kw):
    return detect_reps(clean(make_rows(n_rows, speed=speed, **kw)), n, work, rest)


def noisy_flat():
    rnd = random.Random(1)
    return lambda i: max(0.0, 3.0 + rnd.gauss(0, 0.4))


def noisy_square():
    rnd = random.Random(1)
    base = square_wave()
    return lambda i: max(0.0, base(i) + rnd.gauss(0, 0.4))


def modest_step():
    return lambda i: 3.8 if (i % 120) < 60 else 3.0


# ---------- no_clear_intervals on synthetic signals ----------
def test_flat_speed_is_no_clear_intervals():
    reps, *_ = detect_on(3.0)
    assert no_clear_intervals(reps) is True


def test_flat_speed_with_noise_is_no_clear_intervals():
    reps, *_ = detect_on(noisy_flat())
    assert no_clear_intervals(reps) is True


def test_clean_square_wave_has_clear_intervals():
    reps, *_ = detect_on(square_wave())
    assert no_clear_intervals(reps) is False


def test_noisy_square_wave_has_clear_intervals():
    reps, *_ = detect_on(noisy_square())
    assert no_clear_intervals(reps) is False


def test_single_rep_with_real_step_has_clear_intervals():
    speed = lambda i: 4.0 if i < 60 else 1.0
    reps, *_ = detect_on(speed, n_rows=300, n=1)
    assert no_clear_intervals(reps) is False


def test_single_rep_on_flat_speed_is_no_clear_intervals():
    reps, *_ = detect_on(3.0, n_rows=300, n=1)
    assert no_clear_intervals(reps) is True


def test_modest_real_step_has_clear_intervals():
    reps, *_ = detect_on(modest_step())
    assert no_clear_intervals(reps) is False


def test_recording_starting_mid_run_has_clear_intervals():
    speed = lambda i: 4.0 if i < 60 else (1.0 if i < 120 else 4.0)
    reps, *_ = detect_on(speed, n_rows=180, n=2)
    assert no_clear_intervals(reps) is False


def test_no_clear_intervals_does_not_change_reps():
    reps, *_ = detect_on(3.0)
    before = copy.deepcopy(reps)
    no_clear_intervals(reps)
    assert reps == before


# ---------- CLI ----------
def test_detect_cli_flat_speed_exits_with_error(tmp_path, run_script):
    fit = build_fit(tmp_path / "flat.fit", 1800, speed=3.0)
    before = sha256(fit)
    r = run_script("detect.py", fit, "15x1min", "1min")
    assert r.returncode == 1
    assert r.stderr.startswith("Error:")
    assert "clear interval structure" in r.stderr
    assert "Traceback" not in r.stderr
    assert "Detected" not in r.stdout
    assert not (tmp_path / "data").exists()
    assert sha256(fit) == before
    banned = re.compile(r"\b(ai|platform|sorry|unfortunately|yet)\b", re.IGNORECASE)
    assert not banned.search(r.stdout + r.stderr)
