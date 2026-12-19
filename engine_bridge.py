"""Bridge between the app and the Python engine.

Step 3.2: checks the plan and that the FIT file can be read, and returns a
status for each problem. The actual analysis is added in steps 3.3 and 3.4.
"""
import math
from datetime import datetime, timezone

from clean_lite import clean, load_records, mmss
from detect import (HALF, MIN_CONTRAST, build_segments, check_rep_count,
                    detect_reps, no_clear_intervals)
from engine_version import ENGINE_VERSION
from fit_input import FitInputError
from segments import (describe, distance_readings, read_watch_summary,
                      split_at_pauses, watch_odometer)
from report import build_notes, label_stretches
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
            adapted = to_segments_args(result.plan)
        else:
            adapted = to_detect_args(result.plan)
    except UnsupportedForPathError as e:
        return {"status": "planError", "engineVersion": ENGINE_VERSION,
                "issues": [_issue_dict(e.code, e.field, "error")]}
    try:
        rows = load_records(fit_path)
    except FitInputError:
        return {"status": "unreadable", "engineVersion": ENGINE_VERSION}
    if plan["kind"] == "distance":
        return _analyze_distance(fit_path, rows, plan, adapted.args)
    return _analyze_time(fit_path, rows, plan, adapted.args)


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


def _rep_values_ok(rep):
    for key in ("timeS", "distM", "paceSKm"):
        v = rep[key]
        if v is None or not math.isfinite(v) or (key == "distM" and v <= 0):
            return False
    return True


def _ok_result(rows, plan, c, contract_reps, notes):
    samples = build_samples(c)
    started = started_at_utc(rows)
    return {
        "status": "ok",
        "engineVersion": ENGINE_VERSION,
        "title": "Workout report",
        "startedAt": started,
        "date": display_date(started),
        "plan": dict(plan),
        "durationS": len(samples["t"]) - 1,
        "samples": samples,
        "reps": contract_reps,
        "notes": notes,
        "baseNotes": list(notes),
    }


def _analyze_time(fit_path, rows, plan, args):
    c = clean(rows)
    n, work, rest = args
    no_intervals = {"status": "noIntervals", "engineVersion": ENGINE_VERSION}
    if all(v is None for v in c["speed"]):
        return no_intervals
    work_i = int(round(work))
    rest_i = int(round(rest))
    total = n * work_i + (n - 1) * rest_i
    length = int(round(c["t"][-1])) + 1
    if total > length:
        return {"status": "planError", "engineVersion": ENGINE_VERSION,
                "issues": [{"code": "plan_longer_than_recording", "field": "plan",
                            "severity": "error"}]}
    try:
        reps, t0, fast, slow = detect_reps(c, n, work, rest)
    except SystemExit:
        raise RuntimeError(
            "the engine stopped on an input the bridge did not expect") from None
    if no_clear_intervals(reps):
        return no_intervals
    rep_notes = check_rep_count(c, reps, work, rest, fast, slow)
    watch_total, laps = read_watch_summary(fit_path)
    odo = watch_odometer(c, laps) if laps else None
    segs = build_segments(c, reps, odo)

    contract = []
    for k, (s, raw) in enumerate(zip(segs, reps)):
        rep = {
            "n": k + 1,
            "startS": s["start_s"],
            "endS": s["end_s"],
            "timeS": s["duration_s"],
            "distM": s["best_m"],
            "distEst": s["est_distance_m"] is not None,
            "paceSKm": s["pace_s_km"],
            "avgHr": s["avg_hr"],
            "endHr": s["end_hr"],
            "maxHr": s["max_hr"],
            "restBeforeS": s["rest_before_s"],
            "edited": False,
        }
        if not _rep_values_ok(rep):
            return no_intervals
        parts = []
        if raw["start_contrast"] is not None and raw["start_contrast"] < MIN_CONTRAST:
            parts.append("the speed change at the start is weak "
                         f"({raw['start_contrast']:.1f} m/s)")
        if raw["end_contrast"] is not None and raw["end_contrast"] < MIN_CONTRAST:
            parts.append("the speed change at the end is weak "
                         f"({raw['end_contrast']:.1f} m/s)")
        for a, b in c["gaps"]:
            if a < raw["end"] + HALF and b > raw["start"] - HALF:
                parts.append(f"records are missing from {mmss(a)} to {mmss(b)}")
        rep["uncertain"] = bool(parts)
        rep["evidence"] = "; ".join(parts)
        rep["uncertain0"] = rep["uncertain"]
        contract.append(rep)

    notes = []
    if any(r["distEst"] for r in contract):
        notes.append("Distances marked est. use the watch's lap distances, shared out "
                     "using GPS speed. They are estimates, not exact measurements.")
    if not laps:
        notes.append("This file has no lap data, so distances come from the GPS track only.")
    notes += rep_notes
    for raw in reps:
        notes += raw["flags"]
    notes.append("Rep boundaries were found automatically from the speed signal, so they "
                 "are estimates: usually within a few seconds, less certain when your "
                 "speed changed gradually.")
    notes.append("Heart rate is shown as recorded; the watch logs it only every few "
                 "seconds. End HR (last 20 s) is the better effort marker.")
    base_notes = list(notes)

    return _ok_result(rows, plan, c, contract, notes)


def _analyze_distance(fit_path, rows, plan, args):
    reps_planned, target_m, planned_rest = args
    c = clean(rows)
    no_intervals = {"status": "noIntervals", "engineVersion": ENGINE_VERSION}
    watch_total, laps = read_watch_summary(fit_path)
    odo = watch_odometer(c, laps) if laps else None
    segs = [describe(c, a, b, odo) for a, b in split_at_pauses(c["t"])]
    rep_no = label_stretches(segs)
    if rep_no == 0:
        return no_intervals
    rep_segs = [s for s in segs if s["label"].startswith("Rep")]

    contract = []
    prev_end = None
    for k, s in enumerate(rep_segs):
        rep = {
            "n": k + 1,
            "startS": s["start_s"],
            "endS": s["end_s"],
            "timeS": s["duration_s"],
            "distM": s["best_m"],
            "distEst": (s["est_distance_m"] is not None
                        or distance_readings(s) is not None),
            "paceSKm": s["pace_s_km"],
            "avgHr": s["avg_hr"],
            "endHr": s["end_hr"],
            "maxHr": s["max_hr"],
            "restBeforeS": (None if k == 0 else s["start_s"] - prev_end),
            "edited": False,
            "uncertain": False,
            "uncertain0": False,
            "evidence": "",
        }
        if not _rep_values_ok(rep):
            return no_intervals
        contract.append(rep)
        prev_end = s["end_s"]

    notes = build_notes(segs, watch_total, reps_planned, rep_no, target_m,
                        planned_rest, from_pauses=True)
    return _ok_result(rows, plan, c, contract, notes)
