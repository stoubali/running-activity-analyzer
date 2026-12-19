import re

import pytest

from clean_lite import clean
from detect import parse_duration, parse_plan, speed_grid
from fit_builder import make_rows

BANNED_WORDS = re.compile(r"\b(AI|platform|sorry|unfortunately|yet)\b", re.IGNORECASE)
BANNED_TEXT = ("Traceback", "ValueError", "SystemExit")


def check_message(exc_info, key_phrase, next_step):
    text = exc_info.value.code
    assert isinstance(text, str)
    assert text.startswith("Error:")
    assert key_phrase in text
    assert next_step in text
    for bad in BANNED_TEXT:
        assert bad not in text
    assert BANNED_WORDS.search(text) is None


def test_parse_plan_bad_format_message():
    with pytest.raises(SystemExit) as exc_info:
        parse_plan("abc")
    check_message(exc_info, '"abc"', "Enter the plan again")


def test_parse_duration_bad_format_message():
    with pytest.raises(SystemExit) as exc_info:
        parse_duration("abc")
    check_message(exc_info, '"abc"', "Enter the rest time again")


def test_speed_grid_no_speed_message():
    with pytest.raises(SystemExit) as exc_info:
        speed_grid(clean(make_rows(50, speed=None)))
    check_message(exc_info, "speed data", "Choose another file")
