"""detect.py: the 'plan longer than recording' error follows the Brand Voice format."""
import re

import pytest

from clean_lite import clean
from detect import detect_reps
from fit_builder import build_fit, make_rows, sha256, square_wave


def _plan_too_long_text(n_rows):
    with pytest.raises(SystemExit) as excinfo:
        detect_reps(clean(make_rows(n_rows, speed=square_wave())), 15, 60, 60)
    return str(excinfo.value)


def test_plan_too_long_message_format():
    text = _plan_too_long_text(100)
    assert text.startswith("Error:")
    assert "29:00" in text  # plan time: 15 x 60 s work + 14 x 60 s rest = 1740 s
    assert "1:40" in text   # recording length: 100 rows -> length = 100 s
    assert "Enter the plan again, or choose another file." in text


def test_plan_too_long_message_has_no_seconds_only_numbers():
    text = _plan_too_long_text(100)
    assert not re.search(r"\d+\s*s\b", text)
    assert "1740 s" not in text and "100 s" not in text


def test_plan_that_fits_exactly_does_not_raise():
    # length = last timestamp + 1 = (n_rows - 1) + 1 = n_rows.
    # plan time = 15*60 + 14*60 = 1740 s, so n_rows = 1740 makes length == plan time
    # (the check is total > length, so an exact fit does not raise).
    reps, *_ = detect_reps(clean(make_rows(1740, speed=square_wave())), 15, 60, 60)
    assert len(reps) == 15


def test_detect_cli_plan_too_long(tmp_path, run_script):
    fit = build_fit(tmp_path / "short.fit", 100, speed=square_wave())
    before = sha256(fit)
    r = run_script("detect.py", fit, "15x1min", "1min")
    assert r.returncode == 1
    assert r.stderr.startswith("Error:")
    assert "couldn't fit the plan" in r.stderr
    assert "Traceback" not in r.stderr
    assert not (tmp_path / "data").exists()
    assert sha256(fit) == before
    assert not re.search(r"\b(ai|platform|sorry|unfortunately|yet)\b",
                         r.stderr, re.IGNORECASE)
