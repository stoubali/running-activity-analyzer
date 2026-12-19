"""Bridge between the app and the Python engine.

Step 3.2: checks the plan and that the FIT file can be read, and returns a
status for each problem. The actual analysis is added in steps 3.3 and 3.4.
"""
import math
from datetime import datetime, timezone

from clean_lite import load_records
from engine_version import ENGINE_VERSION
from fit_input import FitInputError
from workout_plan import (UnsupportedForPathError, plan_from_fields,
                          to_detect_args, to_segments_args)


def _issue_dict(code, field, severity):
    return {"code": code, "field": field, "severity": severity}


def _plan_error(issues):
    return {"status": "planError", "engineVersion": ENGINE_VERSION,
            "issues": [_issue_dict(i.code, i.field, i.severity) for i in issues]}


def analyze(fit_path, plan):
    if not isinstance(plan, dict) or plan.get("kind") not in ("distance", "time"):
        return {"status": "planError", "engineVersion": ENGINE_VERSION,
                "issues": [_issue_dict("unknown_kind", "kind", "error")]}
    if plan["kind"] == "distance":
        fields = {"reps": plan.get("reps"), "work_distance_m": plan.get("target"),
                  "recovery_duration_s": plan.get("rest")}
    else:
        fields = {"reps": plan.get("reps"), "work_duration_s": plan.get("target"),
                  "recovery_duration_s": plan.get("rest")}
    result = plan_from_fields(**fields)
    if not result.ok:
        return _plan_error(result.issues)
    try:
        if plan["kind"] == "distance":
            to_segments_args(result.plan)
        else:
            to_detect_args(result.plan)
    except UnsupportedForPathError as e:
        return {"status": "planError", "engineVersion": ENGINE_VERSION,
                "issues": [_issue_dict(e.code, e.field, "error")]}
    try:
        load_records(fit_path)
    except FitInputError:
        return {"status": "unreadable", "engineVersion": ENGINE_VERSION}
    raise NotImplementedError("analysis is added in step 3.3 and 3.4")


_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def started_at_utc(rows):
    ts = rows[0]["timestamp"]
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)
    return ts.replace(microsecond=0).isoformat()


def display_date(started_at):
    d = datetime.fromisoformat(started_at).date()
    return f"{d.day} {_MONTHS[d.month - 1]} {d.year}"


def _finite_1dp(v):
    if v is None or not math.isfinite(v):
        return None
    return round(v, 1)


def build_samples(c):
    n = int(round(c["t"][-1])) + 1
    t, pace, hr = list(range(n)), [None] * n, [None] * n
    for i, sec in enumerate(c["t"]):
        s = int(round(sec))
        pace[s] = _finite_1dp(c["pace"][i])
        hr[s] = _finite_1dp(c["hr_filled"][i])
    return {"t": t, "pace": pace, "hr": hr}
