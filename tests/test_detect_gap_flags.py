"""Step 4: missing-record gap flags in detect_reps (additive reporting only)."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from clean_lite import clean, mmss
from detect import HALF, detect_reps
from fit_builder import build_fit, make_rows, sha256, square_wave

REPO = Path(__file__).resolve().parent.parent
GAP_PHRASE = "records are missing"
K = 7  # 0-based rep index used for the middle-rep scenarios


def gap_flags(rep):
    return [f for f in rep["flags"] if GAP_PHRASE in f]


def flagged(reps):
    return [k for k, r in enumerate(reps) if gap_flags(r)]


def expected_by_rule(reps, gaps):
    return [k for k, r in enumerate(reps)
            if any(a < r["end"] + HALF and b > r["start"] - HALF for a, b in gaps)]


def run(rows):
    c = clean(rows)
    return c, detect_reps(c, 15, 60, 60)


def with_gaps(c, gaps):
    return dict(c, gaps=list(gaps))


def drop(lo, hi):
    return [r for i, r in enumerate(make_rows(1800, speed=square_wave())) if not lo <= i < hi]


def drop_many(*ranges):
    bad = {i for lo, hi in ranges for i in range(lo, hi)}
    return [r for i, r in enumerate(make_rows(1800, speed=square_wave())) if i not in bad]


@pytest.fixture(scope="module")
def base():
    rows = make_rows(1800, speed=square_wave())
    c = clean(rows)
    assert c["gaps"] == []
    reps, t0, fast, slow = detect_reps(c, 15, 60, 60)
    return rows, c, reps


# ---------- injected-gap rule tests ----------
def test_gap_inside_a_rep(base):
    _, c0, reps0 = base
    k = K
    assert reps0[k]["end"] - reps0[k]["start"] >= 30
    gaps = [(reps0[k]["start"] + 10, reps0[k]["start"] + 25)]
    reps, *_ = detect_reps(with_gaps(c0, gaps), 15, 60, 60)
    assert flagged(reps) == [k]
    assert flagged(reps) == expected_by_rule(reps, gaps)


def test_gap_in_a_rest(base):
    _, c0, reps0 = base
    k = K
    assert reps0[k + 1]["start"] - reps0[k]["end"] >= 40
    gaps = [(reps0[k]["end"] + 10, reps0[k + 1]["start"] - 10)]
    reps, *_ = detect_reps(with_gaps(c0, gaps), 15, 60, 60)
    assert flagged(reps) == [k, k + 1]
    assert flagged(reps) == expected_by_rule(reps, gaps)


def test_gap_spanning_several_reps(base):
    _, c0, reps0 = base
    k = K
    gaps = [(reps0[k]["start"] + 5, reps0[k + 2]["end"] - 5)]
    reps, *_ = detect_reps(with_gaps(c0, gaps), 15, 60, 60)
    assert flagged(reps) == [k, k + 1, k + 2]
    assert flagged(reps) == expected_by_rule(reps, gaps)


def test_gap_after_last_rep_outside_window(base):
    _, c0, reps0 = base
    e = reps0[14]["end"]
    gaps = [(e + HALF, e + HALF + 11)]  # strict: gap_start == end + HALF is not flagged
    reps, *_ = detect_reps(with_gaps(c0, gaps), 15, 60, 60)
    assert flagged(reps) == []
    assert flagged(reps) == expected_by_rule(reps, gaps)


def test_gap_after_last_rep_one_second_inside(base):
    _, c0, reps0 = base
    e = reps0[14]["end"]
    gaps = [(e + HALF - 1, e + HALF + 10)]
    reps, *_ = detect_reps(with_gaps(c0, gaps), 15, 60, 60)
    assert flagged(reps) == [14]
    assert flagged(reps) == expected_by_rule(reps, gaps)


def test_gap_after_last_rep_touching_rep(base):
    _, c0, reps0 = base
    e = reps0[14]["end"]
    gaps = [(e + 5, e + 16)]
    reps, *_ = detect_reps(with_gaps(c0, gaps), 15, 60, 60)
    assert flagged(reps) == [14]
    assert flagged(reps) == expected_by_rule(reps, gaps)


# ---------- before the first rep ----------
@pytest.fixture(scope="module")
def warmup():
    base_fn = square_wave()
    base_vals = [base_fn(i) for i in range(1800)]
    speed_w = [min(base_vals)] * 120 + base_vals
    rows_w = make_rows(len(speed_w), speed=lambda i: speed_w[i])
    c_w = clean(rows_w)
    reps_w, *_ = detect_reps(c_w, 15, 60, 60)
    return c_w, reps_w


def test_gap_ending_at_first_rep_window_edge_not_flagged(warmup):
    c_w, reps_w = warmup
    s0 = reps_w[0]["start"]
    assert s0 >= HALF + 30  # precondition from the brief
    gaps = [(s0 - HALF - 11, s0 - HALF)]  # strict: gap_end == start - HALF is not flagged
    reps, *_ = detect_reps(with_gaps(c_w, gaps), 15, 60, 60)
    assert flagged(reps) == []
    assert flagged(reps) == expected_by_rule(reps, gaps)


def test_gap_overlapping_first_rep_flagged(warmup):
    c_w, reps_w = warmup
    s0 = reps_w[0]["start"]
    assert s0 >= HALF + 30
    gaps = [(s0 - HALF - 10, s0 - HALF + 1)]
    reps, *_ = detect_reps(with_gaps(c_w, gaps), 15, 60, 60)
    assert flagged(reps) == [0]
    assert flagged(reps) == expected_by_rule(reps, gaps)


# ---------- several gaps ----------
def test_two_gaps_on_one_rep_in_gap_order(base):
    _, c0, reps0 = base
    k = K
    gaps = [(reps0[k]["start"] + 5, reps0[k]["start"] + 16),
            (reps0[k]["start"] + 30, reps0[k]["start"] + 41)]
    reps, *_ = detect_reps(with_gaps(c0, gaps), 15, 60, 60)
    assert len(gap_flags(reps[k])) == 2
    pairs = re.findall(r"from (\d+:\d{2}) to (\d+:\d{2})", " ".join(gap_flags(reps[k])))
    secs = [int(a.split(":")[0]) * 60 + int(a.split(":")[1]) for pair in pairs for a in pair]
    assert secs == sorted(secs)
    assert flagged(reps) == expected_by_rule(reps, gaps)


def test_two_real_holes_flag_expected_reps():
    # 12-record holes inside reps 2 and 10 (0-based)
    rows = drop_many((250, 262), (1210, 1222))
    c, (reps, *_rest) = run(rows)
    assert len(c["gaps"]) == 2
    total = sum(len(gap_flags(r)) for r in reps)
    expected = sum(1 for r in reps for a, b in c["gaps"]
                   if a < r["end"] + HALF and b > r["start"] - HALF)
    assert total == expected
    assert total > 0
    assert flagged(reps) == expected_by_rule(reps, c["gaps"])


# ---------- removal tests (through clean()) ----------
def test_ten_second_gap_not_flagged_eleven_second_gap_flagged(base):
    _, _, reps0 = base
    s = int(reps0[K]["start"]) + 20
    c10, (reps10, *_r10) = run(drop(s, s + 9))    # 9 records -> exactly 10 s: not a gap
    assert c10["gaps"] == []
    assert not any(GAP_PHRASE in f for r in reps10 for f in r["flags"])
    assert flagged(reps10) == expected_by_rule(reps10, c10["gaps"])

    c11, (reps11, *_r11) = run(drop(s, s + 10))   # 10 records -> 11 s: a gap
    assert len(c11["gaps"]) == 1 and c11["gaps"][0][1] - c11["gaps"][0][0] == 11
    assert flagged(reps11) == expected_by_rule(reps11, c11["gaps"])
    assert K in flagged(reps11)


def test_gap_in_rest_flags_both_neighbors(base):
    _, _, reps0 = base
    lo = int(reps0[K]["end"]) + 10
    hi = int(reps0[K + 1]["start"]) - 10
    c, (reps, *_r) = run(drop(lo, hi))
    assert flagged(reps) == expected_by_rule(reps, c["gaps"])
    assert K in flagged(reps) and K + 1 in flagged(reps)


def test_step4_scenario_flagged_reps_match_rule():
    c, (reps, *_r) = run(drop(600, 1200))
    assert flagged(reps) == expected_by_rule(reps, c["gaps"])
    assert flagged(reps)


# ---------- message format and hygiene ----------
def test_gap_flag_message_format():
    c, (reps, *_r) = run(drop(600, 1200))
    first = next(r for r in reps if gap_flags(r))
    flag = gap_flags(first)[0]
    a, b = c["gaps"][0]
    pattern = (r"^Rep \d+: records are missing from \d+:\d{2} to \d+:\d{2} "
               r"\(a \d+:\d{2} gap\), so this rep's boundaries and measurements are less certain$")
    assert re.match(pattern, flag)
    assert f"from {mmss(a)} to {mmss(b)} (a {mmss(b - a)} gap)" in flag
    assert ";" not in flag and not flag.endswith(".") and "\x1b[" not in flag
    for word in ("pause", "sorry", "unfortunately", "platform"):
        assert word not in flag.lower()
    assert not re.search(r"\bAI\b", flag, re.IGNORECASE)


# ---------- no-gap and hand-built dict ----------
def test_no_gap_fixture_has_no_gap_flags(base):
    _, _, reps0 = base
    assert not any(GAP_PHRASE in f for r in reps0 for f in r["flags"])


def test_hand_built_dict_without_gaps_key(base):
    _, c0, _reps0 = base
    c = dict(c0)
    c.pop("gaps")
    reps, *_ = detect_reps(c, 15, 60, 60)
    assert not any(GAP_PHRASE in f for r in reps for f in r["flags"])


# ---------- numeric protection (additive-only proof) ----------
def assert_only_flags_added(reps_gap, reps_ng, t0g, t0n, fg, fn, sg, sn):
    assert t0g == t0n and fg == fn and sg == sn
    for rg, rn in zip(reps_gap, reps_ng):
        for key in ("start", "end", "start_contrast", "end_contrast"):
            assert rg[key] == rn[key]
        assert rn["flags"] == [f for f in rg["flags"] if GAP_PHRASE not in f]
        extras = [f for f in rg["flags"] if f not in rn["flags"]]
        assert all(GAP_PHRASE in f for f in extras)


def test_gap_flags_do_not_change_any_numbers():
    c, (reps_gap, t0g, fg, sg) = run(drop(600, 1200))
    reps_ng, t0n, fn, sn = detect_reps(with_gaps(c, []), 15, 60, 60)
    assert_only_flags_added(reps_gap, reps_ng, t0g, t0n, fg, fn, sg, sn)


def test_gap_flags_do_not_change_numbers_in_rest_gap():
    rows = drop_many((910, 950))
    c, (reps_gap, t0g, fg, sg) = run(rows)
    reps_ng, t0n, fn, sn = detect_reps(with_gaps(c, []), 15, 60, 60)
    assert_only_flags_added(reps_gap, reps_ng, t0g, t0n, fg, fn, sg, sn)


# ---------- CLI regression ----------
def run_cli(cwd, script, *args):
    env = {k: v for k, v in os.environ.items() if k != "RUNNING_ANALYZER_DEBUG"}
    return subprocess.run([sys.executable, str(REPO / script), *map(str, args)],
                          cwd=cwd, env=env, capture_output=True, text=True, timeout=120)


def test_detect_cli_reports_gap_flags(tmp_path):
    fit = build_fit(tmp_path / "gap.fit", 1200, speed=square_wave(), pauses=[(600, 600)])
    before = sha256(fit)
    r = run_cli(tmp_path, "detect.py", fit, "15x1min", "1min")
    assert r.returncode == 0, r.stderr
    assert r.stderr == ""
    assert "Boundaries to double-check" in r.stdout and GAP_PHRASE in r.stdout
    out = tmp_path / "data" / "output"
    csv_text = (out / "gap_reps.csv").read_text(encoding="utf-8")
    assert "flags" in csv_text.splitlines()[0] and GAP_PHRASE in csv_text
    html = (out / "gap_detect_report.html").read_text(encoding="utf-8")
    assert "Check:" in html and GAP_PHRASE in html
    assert sha256(fit) == before
