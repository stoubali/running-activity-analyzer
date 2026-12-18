"""Engine version: one constant, recorded in every result the engine produces."""
import re
from pathlib import Path

from engine_version import ENGINE_VERSION

REPO = Path(__file__).resolve().parent.parent


def test_engine_version_is_semver_string():
    assert isinstance(ENGINE_VERSION, str)
    assert re.fullmatch(r"\d+\.\d+\.\d+", ENGINE_VERSION)


def test_engine_version_file_ascii_and_single_definition():
    text = (REPO / "engine_version.py").read_text(encoding="utf-8")
    assert text.isascii()
    assert len(re.findall(r"ENGINE_VERSION\s*=", text)) == 1


def test_version_literal_not_copied_into_other_root_scripts():
    quoted = {f'"{ENGINE_VERSION}"', f"'{ENGINE_VERSION}'"}
    for path in REPO.glob("*.py"):
        if path.name == "engine_version.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert not any(q in text for q in quoted), path.name


def test_segments_cli_prints_engine_version(paused_fit, run_script):
    r = run_script("segments.py", paused_fit, "2x1000", "180")
    assert r.returncode == 0, r.stderr
    assert f"Engine version: {ENGINE_VERSION}" in r.stdout


def test_detect_cli_prints_engine_version(interval_fit, run_script):
    r = run_script("detect.py", interval_fit, "15x1min", "1min")
    assert r.returncode == 0, r.stderr
    assert f"Engine version: {ENGINE_VERSION}" in r.stdout


def test_report_html_contains_engine_version(paused_fit, run_script, out_dir):
    r = run_script("report.py", paused_fit, "2x1000", "180")
    assert r.returncode == 0, r.stderr
    stem = Path(paused_fit).stem
    html = (out_dir / f"{stem}_report.html").read_text(encoding="utf-8")
    assert f"Engine version {ENGINE_VERSION}" in html


def test_detect_html_contains_engine_version(interval_fit, run_script, out_dir):
    r = run_script("detect.py", interval_fit, "15x1min", "1min")
    assert r.returncode == 0, r.stderr
    stem = Path(interval_fit).stem
    html = (out_dir / f"{stem}_detect_report.html").read_text(encoding="utf-8")
    assert f"Engine version {ENGINE_VERSION}" in html
