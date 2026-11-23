"""Step 5: detect.py writes <stem>_detect_report.html; report.py keeps <stem>_report.html."""
import csv
from pathlib import Path

DETECT_PLAN = ["15x1min", "1min"]
DETECT_PLAN_TEXT = "15 x 1:00 work, 1:00 rest"
REPORT_PLAN = ["2x1000"]
REPORT_PLAN_TEXT = "2 x 1000 m"
REPS_COLUMNS = ["label", "first_index", "last_index", "start_s", "end_s", "duration_s",
                "distance_m", "est_distance_m", "pace_s_km", "avg_hr", "end_hr", "max_hr",
                "rest_before_s", "start_contrast", "end_contrast", "flags"]


def test_detect_alone_writes_only_detect_outputs(interval_fit, run_script, out_dir):
    stem = Path(interval_fit).stem
    r = run_script("detect.py", interval_fit, *DETECT_PLAN)
    assert r.returncode == 0, r.stderr
    names = {p.name for p in out_dir.iterdir()}
    assert names == {f"{stem}_detect_report.html", f"{stem}_reps.csv"}
    assert not (out_dir / f"{stem}_report.html").exists()
    with open(out_dir / f"{stem}_reps.csv", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == REPS_COLUMNS


def test_report_alone_writes_only_report_html(interval_fit, run_script, out_dir):
    stem = Path(interval_fit).stem
    r = run_script("report.py", interval_fit, *REPORT_PLAN)
    assert r.returncode == 0, r.stderr
    assert (out_dir / f"{stem}_report.html").exists()
    assert not (out_dir / f"{stem}_detect_report.html").exists()


def test_report_then_detect_both_reports_coexist(interval_fit, run_script, out_dir):
    stem = Path(interval_fit).stem
    report_html = out_dir / f"{stem}_report.html"
    detect_html = out_dir / f"{stem}_detect_report.html"
    r1 = run_script("report.py", interval_fit, *REPORT_PLAN)
    assert r1.returncode == 0, r1.stderr
    report_content = report_html.read_text(encoding="utf-8")
    r2 = run_script("detect.py", interval_fit, *DETECT_PLAN)
    assert r2.returncode == 0, r2.stderr
    detect_content = detect_html.read_text(encoding="utf-8")
    assert report_html.read_text(encoding="utf-8") == report_content
    assert detect_content != report_content
    assert REPORT_PLAN_TEXT in report_content
    assert DETECT_PLAN_TEXT in detect_content


def test_detect_then_report_both_reports_coexist(interval_fit, run_script, out_dir):
    stem = Path(interval_fit).stem
    report_html = out_dir / f"{stem}_report.html"
    detect_html = out_dir / f"{stem}_detect_report.html"
    r1 = run_script("detect.py", interval_fit, *DETECT_PLAN)
    assert r1.returncode == 0, r1.stderr
    detect_content = detect_html.read_text(encoding="utf-8")
    r2 = run_script("report.py", interval_fit, *REPORT_PLAN)
    assert r2.returncode == 0, r2.stderr
    report_content = report_html.read_text(encoding="utf-8")
    assert detect_html.read_text(encoding="utf-8") == detect_content
    assert detect_content != report_content
    assert REPORT_PLAN_TEXT in report_content
    assert DETECT_PLAN_TEXT in detect_content


def test_detect_stdout_names_detect_report(interval_fit, run_script):
    stem = Path(interval_fit).stem
    r = run_script("detect.py", interval_fit, *DETECT_PLAN)
    assert r.returncode == 0, r.stderr
    saved = [line for line in r.stdout.splitlines() if line.startswith("Saved ")]
    assert any(line.endswith(f"{stem}_detect_report.html") for line in saved)
    assert any(line.endswith(f"{stem}_reps.csv") for line in saved)
    assert not any(line.endswith(f"{stem}_report.html") for line in saved)
