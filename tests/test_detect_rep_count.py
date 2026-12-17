import detect
from clean_lite import clean
from detect import check_rep_count, detect_reps
from fit_builder import make_rows, sha256, square_wave


def rep_notes(speed, n_rows=1800, n=15, work=60, rest=60, **kw):
    c = clean(make_rows(n_rows, speed=speed, **kw))
    reps, t0, fast, slow = detect_reps(c, n, work, rest)
    return check_rep_count(c, reps, work, rest, fast, slow)


def test_more_reps_than_plan():
    notes = rep_notes(square_wave(), n=12)
    assert len(notes) == 1
    assert "after Rep 12" in notes[0]
    assert "3 more fast stretches" in notes[0]
    assert "plan's 12" in notes[0]


def test_fewer_reps_than_plan():
    base = square_wave()
    notes = rep_notes(lambda i: base(i) if i < 1380 else 1.0)
    assert len(notes) == 1
    assert "3 of the plan's 15 reps show no fast stretch" in notes[0]
    assert "Rep 13, Rep 14, Rep 15" in notes[0]
    assert "fewer reps than the plan" in notes[0]


def test_matching_plan_gives_no_notes():
    assert rep_notes(square_wave()) == []


def test_single_rep_gives_no_notes():
    assert rep_notes(lambda i: 4.0 if i < 60 else 1.0, n_rows=300, n=1) == []


def test_detect_cli_notes_extra_reps(interval_fit, run_script, out_dir):
    before = sha256(interval_fit)
    r = run_script("detect.py", interval_fit, "12x1min", "1min")
    assert r.returncode == 0, r.stderr
    note_lines = [line for line in r.stdout.splitlines() if line.startswith("Note:")]
    assert len(note_lines) == 1
    assert "after Rep 12" in note_lines[0] and "3 more fast stretches" in note_lines[0]
    html = (out_dir / "intervals_detect_report.html").read_text(encoding="utf-8")
    assert "The speed pattern continues after Rep 12" in html
    assert "3 more fast stretches" in html
    assert sha256(interval_fit) == before


def test_detect_cli_matching_plan_has_no_rep_note(interval_fit, run_script, out_dir):
    r = run_script("detect.py", interval_fit, "15x1min", "1min")
    assert r.returncode == 0, r.stderr
    assert not any("reps than the plan" in line for line in r.stdout.splitlines())
