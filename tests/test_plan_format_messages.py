"""Step 6: unsupported-plan messages for segments.parse_plan and detect.parse_plan."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from detect import parse_plan as detect_parse_plan
from fit_builder import build_fit, sha256
from segments import parse_plan as segments_parse_plan

REPO = Path(__file__).resolve().parent.parent

B1_INPUTS = ["abc", "15x1min"]
B3_INPUTS = ["6x1000m", "15x1h", "15x1minutes", "15x90secs", "15x60", "0x1000"]
BANNED = ["\x1b[", "Traceback", "ValueError", "SystemExit", "RUNNING_ANALYZER_DEBUG"]


@pytest.fixture(autouse=True)
def _no_debug_env(monkeypatch):
    monkeypatch.delenv("RUNNING_ANALYZER_DEBUG", raising=False)


def run_cli(cwd, script, *args):
    env = {k: v for k, v in os.environ.items() if k != "RUNNING_ANALYZER_DEBUG"}
    return subprocess.run([sys.executable, str(REPO / script), *map(str, args)],
                          cwd=cwd, env=env, capture_output=True, text=True, timeout=120)


@pytest.fixture(scope="module")
def ok_fit_bytes(tmp_path_factory):
    return build_fit(tmp_path_factory.mktemp("ok") / "ok.fit", 60).read_bytes()


def exit_message(fn, text):
    with pytest.raises(SystemExit) as exc:
        fn(text)
    return str(exc.value.code)


@pytest.mark.parametrize("text", B1_INPUTS)
def test_segments_unsupported_plan_message(text):
    msg = exit_message(segments_parse_plan, text)
    assert msg.startswith("Error:")
    assert "not supported" in msg
    assert f'"{text}"' in msg


@pytest.mark.parametrize("text", B3_INPUTS)
def test_detect_unsupported_plan_message(text):
    msg = exit_message(detect_parse_plan, text)
    assert msg.startswith("Error:")
    assert "not supported" in msg
    assert f'"{text}"' in msg


@pytest.mark.parametrize("script,plan_args,plan", [
    ("segments.py", ["15x1min"], "15x1min"),
    ("detect.py", ["6x1000m", "1min"], "6x1000m"),
])
def test_cli_unsupported_plan(script, plan_args, plan, tmp_path, ok_fit_bytes):
    fit = tmp_path / "ok.fit"
    fit.write_bytes(ok_fit_bytes)
    before = sha256(fit)
    r = run_cli(tmp_path, script, fit, *plan_args)
    assert r.returncode == 1
    assert r.stderr.startswith("Error:")
    assert "not supported" in r.stderr
    assert f'"{plan}"' in r.stderr
    assert "Traceback" not in r.stderr
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["ok.fit"]
    assert not (tmp_path / "data").exists()
    assert sha256(fit) == before


def test_unsupported_plan_messages_hygiene():
    messages = [exit_message(segments_parse_plan, t) for t in B1_INPUTS]
    messages += [exit_message(detect_parse_plan, t) for t in B3_INPUTS]
    for msg in messages:
        for bad in BANNED:
            assert bad not in msg
        for word in ("AI", "platform", "sorry", "unfortunately", "yet"):
            assert not re.search(rf"\b{word}\b", msg, re.IGNORECASE)
