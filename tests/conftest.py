import subprocess
import sys
from pathlib import Path

import pytest

from fit_builder import build_fit, square_wave

REPO = Path(__file__).resolve().parent.parent


def run_cli(cwd, script, *args):
    """Run one of the repo's CLI scripts with `cwd` as working directory, so outputs go to
    <cwd>/data/output and never into the repo."""
    return subprocess.run([sys.executable, str(REPO / script), *map(str, args)],
                          cwd=cwd, capture_output=True, text=True, timeout=120)


@pytest.fixture
def run_script(tmp_path):
    return lambda script, *args: run_cli(tmp_path, script, *args)


@pytest.fixture
def out_dir(tmp_path):
    return tmp_path / "data" / "output"


@pytest.fixture(scope="session")
def paused_fit(tmp_path_factory):
    """2 stretches of 100 records (3 m/s), watch paused 180 s between them, 2 laps of 300 m."""
    return build_fit(tmp_path_factory.mktemp("paused") / "paused.fit", 200, speed=3.0, hr=lambda i: 140 + i // 10,
                     pauses=[(100, 180)], laps=[(100, 300), (100, 300)])


@pytest.fixture(scope="session")
def interval_fit(tmp_path_factory):
    """Continuous 15 x (60 s fast / 60 s slow) recording, 1800 s, no pauses."""
    return build_fit(tmp_path_factory.mktemp("intervals") / "intervals.fit", 1800, speed=square_wave(), hr=150)


@pytest.fixture(scope="session")
def bad_fit_files(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("bad_fit")
    good = build_fit(tmp_path / "good_src.fit", 60).read_bytes()
    corrupt = bytearray(good)
    corrupt[-1] ^= 0xFF
    files = {
        "empty": b"", "garbage": b"not a fit file at all" * 20,
        "truncated": good[: len(good) // 2], "bad_crc": bytes(corrupt),
    }
    paths = {}
    for name, data in files.items():
        paths[name] = tmp_path / f"{name}.fit"
        paths[name].write_bytes(data)
    paths["no_records"] = build_fit(tmp_path / "no_records.fit", 0)
    paths["missing"] = tmp_path / "missing.fit"
    return paths


BAD_KINDS = ["empty", "garbage", "truncated", "bad_crc", "no_records", "missing"]
CLIS = [("report.py", ["2x1000"]), ("detect.py", ["1x1min", "1min"]), ("analyze.py", []),
        ("clean_lite.py", [])]


@pytest.fixture(scope="session")
def bad_runs(bad_fit_files, tmp_path_factory):
    """Run every CLI once on every bad input (24 runs). Returns {(script, kind): (result, unchanged)}."""
    from fit_builder import sha256
    cwd = tmp_path_factory.mktemp("bad_runs")
    runs = {}
    for kind in BAD_KINDS:
        path = bad_fit_files[kind]
        before = sha256(path) if path.exists() else None
        for script, extra in CLIS:
            result = run_cli(cwd, script, path, *extra)
            after = sha256(path) if path.exists() else None
            runs[(script, kind)] = (result, before == after)
    return runs
