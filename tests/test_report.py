import pytest

import report
from clean_lite import clean
from fit_builder import make_rows, sha256
from report import (build_notes, build_svg, cards_html, label_stretches, render_report,
                    table_html)
from segments import describe, read_watch_summary, split_at_pauses, watch_odometer


def paused_data(laps=True):
    t = lambda i: i if i < 100 else i + 180
    c = clean(make_rows(200, speed=3.0, hr=lambda i: 140 + i // 10, t=t))
    odo = watch_odometer(c, [(100.0, 300.0), (100.0, 300.0)]) if laps else None
    segs = [describe(c, a, b, odo) for a, b in split_at_pauses(c["t"])]
    reps = label_stretches(segs)
    return c, segs, reps


# ---------- label_stretches ----------
def test_label_stretches_numbers_reps_and_rest():
    _, segs, reps = paused_data()
    assert reps == 2 and [s["label"] for s in segs] == ["Rep 1", "Rep 2"]
    assert segs[0]["rest_before_s"] is None
    assert segs[1]["rest_before_s"] == pytest.approx(181.0, abs=1.0)


def test_label_stretches_short_stretch_is_ignored():
    t = [0, 1, 2, 100, 101, 102]  # two 2-second stretches, far below MIN_REP_SECONDS
    c = clean(make_rows(6, t=lambda i: t[i]))
    segs = [describe(c, a, b) for a, b in split_at_pauses(c["t"])]
    assert label_stretches(segs) == 0
    assert all(s["label"] == "Ignored (short)" for s in segs)


# ---------- table / cards / svg ----------
def test_table_marks_estimated_vs_gps_distance():
    assert "(est.)" in table_html(paused_data(laps=True)[1])
    assert "(GPS)" in table_html(paused_data(laps=False)[1])


def test_table_marks_ignored_rows():
    c = clean(make_rows(6, t=lambda i: [0, 1, 2, 100, 101, 102][i]))
    segs = [describe(c, a, b) for a, b in split_at_pauses(c["t"])]
    label_stretches(segs)
    assert 'class="ignored"' in table_html(segs)


def test_cards_show_found_vs_planned_reps_and_pace():
    _, segs, _ = paused_data()
    html = cards_html(segs, 2)
    assert "2 of 2" in html and "average rep pace" in html and "average rest" in html


def test_cards_report_mismatch():
    _, segs, _ = paused_data()
    assert "2 of 6" in cards_html(segs, 6)


def test_svg_is_wellformed_and_has_both_panels():
    c, segs, _ = paused_data()
    svg = build_svg(c, segs)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "pace (min/km)" in svg and "heart rate (bpm)" in svg


def test_svg_survives_missing_pace_and_heart_rate():
    c = clean(make_rows(60, speed=None, hr=None))
    segs = [describe(c, 0, 59)]
    label_stretches(segs)
    assert build_svg(c, segs).endswith("</svg>")


# ---------- build_notes ----------
def notes(segs, **kw):
    args = dict(watch_total=600.0, reps=2, rep_no=2, target=1000, planned_rest=None)
    args.update(kw)
    return " ".join(build_notes(segs, **args))


def test_notes_pause_vs_auto_wording():
    _, segs, _ = paused_data()
    assert "moments you paused the watch" in notes(segs, from_pauses=True)
    assert "found automatically" in notes(segs, from_pauses=False)


def test_notes_warn_when_rep_count_differs_from_plan():
    _, segs, _ = paused_data()
    assert "plan has 6 reps but 2 stretches" in notes(segs, reps=6)


def test_notes_flag_distance_far_from_target():
    _, segs, _ = paused_data()
    assert "vs the planned 1000 m" in notes(segs, target=1000)       # 300 m reps
    assert "vs the planned" not in notes(segs, target=300)


def test_notes_flag_rest_deviation_only_beyond_15s():
    _, segs, _ = paused_data()
    assert "planned 3:00" not in notes(segs, planned_rest=180)       # 181 s actual
    assert "planned 1:00" in notes(segs, planned_rest=60)


def test_notes_without_lap_data_say_gps_only():
    _, segs, _ = paused_data(laps=False)
    assert "no lap data" in notes(segs)


# ---------- render_report ----------
def render(stem="demo", **kw):
    c, segs, _ = paused_data()
    return render_report(stem, "2026-11-11 06:00:00", 2, 1000, None, c, segs, 600.0, **kw)


def test_render_report_contains_all_sections():
    html = render()
    for part in ("<h1>Workout report</h1>", "<h2>Reps</h2>", "<h2>Pace and heart rate</h2>",
                 "How reliable is this?", "plan: 2 x 1000 m"):
        assert part in html


def test_render_report_escapes_filename():
    html = render(stem="<script>alert(1)</script>")
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_render_report_is_deterministic():
    assert render() == render()


def test_render_report_custom_plan_text():
    assert "5 x 3:00 work" in render(plan_text="5 x 3:00 work")


# ---------- CLI: report.py ----------
def test_report_cli_end_to_end(paused_fit, run_script, out_dir):
    before = sha256(paused_fit)
    r = run_script("report.py", paused_fit, "2x1000", 180)
    assert r.returncode == 0, r.stderr
    assert "Traceback" not in r.stderr
    html = (out_dir / "paused_report.html").read_text(encoding="utf-8")
    assert "Rep 1" in html and "Rep 2" in html and "2 of 2" in html
    assert sha256(paused_fit) == before


def test_report_cli_wrong_arguments(run_script):
    assert run_script("report.py").returncode != 0
    assert run_script("report.py", "a.fit").returncode != 0


# ---------- CLI robustness on bad input (all four entry points, 24 combinations) ----------
from conftest import BAD_KINDS, CLIS  # noqa: E402

COMBOS = [(script, kind) for kind in BAD_KINDS for script, _ in CLIS]
ids = [f"{s}-{k}" for s, k in COMBOS]
# analyze.py already handles a FIT file with zero records with a one-line message.
ALREADY_FRIENDLY = {("analyze.py", "no_records")}
FRIENDLY = [pytest.param(s, k, id=f"{s}-{k}",
                         marks=[] if (s, k) in ALREADY_FRIENDLY else
                         pytest.mark.xfail(strict=True, reason="Step 2: bad files currently end in raw Python tracebacks"))
            for s, k in COMBOS]


@pytest.mark.parametrize("script,kind", COMBOS, ids=ids)
def test_bad_input_fails_with_nonzero_exit_and_leaves_file_alone(script, kind, bad_runs):
    result, unchanged = bad_runs[(script, kind)]
    assert result.returncode != 0
    assert unchanged


@pytest.mark.parametrize("script,kind", FRIENDLY)
def test_bad_input_gives_friendly_message_not_traceback(script, kind, bad_runs):
    result, _ = bad_runs[(script, kind)]
    assert result.returncode != 0 and "Traceback" not in result.stderr


@pytest.mark.xfail(strict=True, reason="Step 5: report.py and detect.py write the same <stem>_report.html")
def test_report_and_detect_do_not_overwrite_each_other(interval_fit, run_script, out_dir):
    run_script("report.py", interval_fit, "2x1000")
    first = (out_dir / "intervals_report.html").read_text(encoding="utf-8")
    run_script("detect.py", interval_fit, "15x1min", "1min")
    assert (out_dir / "intervals_report.html").read_text(encoding="utf-8") == first
