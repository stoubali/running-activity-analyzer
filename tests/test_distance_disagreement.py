import copy

import pytest

import report
from clean_lite import clean
from fit_builder import build_fit, make_rows, sha256
from report import build_notes, label_stretches
from segments import describe, distance_disagreement, split_at_pauses, watch_odometer


def seg(distance_m, dist_speed_m, est_distance_m):
    return {"distance_m": distance_m, "dist_speed_m": dist_speed_m,
            "est_distance_m": est_distance_m}


# ---------- unit tests on distance_disagreement ----------
def test_disagreement_returns_example_text():
    s = seg(842, 778, 1091)
    assert distance_disagreement(s, "rep 1") == (
        "Rep 1: its distance readings disagree (GPS 842 m, speed readings 778 m, "
        "watch laps 1091 m), so its distance is uncertain.")


def test_disagreement_close_readings_return_none():
    assert distance_disagreement(seg(300, 297, 297), "rep 1") is None


def test_disagreement_threshold_is_strict():
    assert distance_disagreement(seg(800, None, 1000), "rep 1") is None   # exactly 20%
    assert distance_disagreement(seg(799, None, 1000), "rep 1") is not None


def test_disagreement_none_reading_is_skipped():
    text = distance_disagreement(seg(800, 500, None), "rep 1")
    assert text == ("Rep 1: its distance readings disagree (GPS 800 m, "
                    "speed readings 500 m), so its distance is uncertain.")


def test_disagreement_zero_reading_is_ignored():
    assert distance_disagreement(seg(0, 500, 520), "rep 1") is None


def test_disagreement_single_reading_returns_none():
    assert distance_disagreement(seg(500, None, None), "rep 1") is None


def test_disagreement_does_not_change_the_dict():
    s = seg(842, 778, 1091)
    before = copy.deepcopy(s)
    distance_disagreement(s, "rep 1")
    assert s == before


# ---------- integration: paused path only ----------
def disagreeing_fit(tmp_path):
    return build_fit(tmp_path / "disagree.fit", 200, speed=3.0,
                     hr=lambda i: 140 + i // 10, pauses=[(100, 180)],
                     laps=[(100, 300), (100, 420)])


def paused_segments(laps):
    t = lambda i: i if i < 100 else i + 180
    c = clean(make_rows(200, speed=3.0, hr=lambda i: 140 + i // 10, t=t))
    odo = watch_odometer(c, laps)
    segs = [describe(c, a, b, odo) for a, b in split_at_pauses(c["t"])]
    label_stretches(segs)
    return segs


def notes_text(segs, **kw):
    args = dict(watch_total=720.0, reps=2, rep_no=2, target=1000, planned_rest=None)
    args.update(kw)
    return " ".join(build_notes(segs, **args))


def test_segments_cli_notes_rep_two_only(tmp_path, run_script):
    fit = disagreeing_fit(tmp_path)
    before = sha256(fit)
    r = run_script("segments.py", fit, "2x1000", 180)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert any(l.startswith("Note: Rep 2: its distance readings disagree") for l in lines)
    assert not any(l.startswith("Note: Rep 1: its distance readings disagree") for l in lines)
    assert sha256(fit) == before


def test_report_html_notes_rep_two_only(tmp_path, run_script, out_dir):
    fit = disagreeing_fit(tmp_path)
    r = run_script("report.py", fit, "2x1000", 180)
    assert r.returncode == 0, r.stderr
    html = (out_dir / "disagree_report.html").read_text(encoding="utf-8")
    assert "Rep 2: its distance readings disagree" in html
    assert "Rep 1: its distance readings disagree" not in html


def test_build_notes_paused_agreeing_laps_have_no_disagree_note():
    segs = paused_segments([(100.0, 300.0), (100.0, 300.0)])
    assert "disagree" not in notes_text(segs, from_pauses=True)


def test_build_notes_from_pauses_false_has_no_disagree_note():
    segs = paused_segments([(100.0, 300.0), (100.0, 420.0)])
    assert "disagree" in notes_text(segs, from_pauses=True)
    assert "disagree" not in notes_text(segs, from_pauses=False)
