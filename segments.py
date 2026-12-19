"""Stage 3: split the activity at watch pauses and compare with the planned workout.

Usage:
    py segments.py data/raw/test_workout.fit 2x1000
    py segments.py data/raw/test_workout.fit 2x1000 180     (180 = planned rest in seconds)

Needs clean_lite.py in the same folder. The FIT file is only read, never changed.
Output: a table in the terminal + data/output/<name>_segments.csv
Each segment stores the first/last record index it covers, so it can always be
traced back to the original measurements.

Distance columns:
  GPS m    distance from the GPS track (can miss stretches where GPS had no position)
  speed m  the watch's speed readings x time (second opinion)
  est m    the watch's own distance at each lap, shared out with GPS speed. This also
           covers stretches where GPS positions are missing, so it is used for pace
           and for the plan check when lap data exists. It is an estimate.
"""
import csv
import re
import sys
from pathlib import Path

import fitparse

from clean_lite import MAX_GAP, clean, load_records, mmss
from engine_version import ENGINE_VERSION
from fit_input import cli_guard

DISTANCE_TOLERANCE = 0.15  # reps further than 15% from the planned distance get a note
MIN_REP_SECONDS = 30       # shorter stretches (e.g. a late watch stop) are not reps
END_HR_SECONDS = 20        # "end HR" = average of the last 20 s of a stretch
# provisional: based on one real file where the readings disagreed this much
DISTANCE_DISAGREEMENT = 0.20


def parse_plan(text):
    """'2x1000' -> (2, 1000). Only 'N x distance-in-metres' is supported for now."""
    m = re.fullmatch(r"(\d+)\s*[x×]\s*(\d+)\s*m?", text.strip().lower())
    if not m:
        sys.exit(f'Error: We couldn\'t use the plan "{text.strip()}". This analysis reads each rep as a '
                 f'distance in metres, so other plan formats are not supported. Enter the plan again, '
                 f'for example 6x1000.')
    reps, dist = int(m.group(1)), int(m.group(2))
    if reps < 1:
        sys.exit(f'Error: We couldn\'t use the plan "{text.strip()}". A plan needs at least '
                 f'1 repetition. Enter the plan again, for example 6x1000.')
    if dist < 1:
        sys.exit(f'Error: We couldn\'t use the plan "{text.strip()}". Each repetition needs a '
                 f'distance of at least 1 m. Enter the plan again, for example 6x1000.')
    return reps, dist


def read_watch_summary(fit_path):
    """The watch's own numbers: total distance and a (timer_s, distance_m) pair per lap."""
    fitfile = fitparse.FitFile(str(fit_path))
    total = None
    for session in fitfile.get_messages("session"):
        total = session.get_value("total_distance")
        break
    laps = []
    for lap in fitfile.get_messages("lap"):
        timer, dist = lap.get_value("total_timer_time"), lap.get_value("total_distance")
        if timer and dist is not None:
            laps.append((float(timer), float(dist)))
    return total, laps


def watch_odometer(c, laps):
    """Estimated cumulative distance (m) for every record, from the watch's lap distances.

    The watch timer excludes pauses, so we measure 'moving time' for each record
    (time with the gaps removed) and place it inside the matching lap. Inside a lap the
    lap's distance is shared out in proportion to GPS speed x time. Missing speed
    readings are replaced by the lap's average speed.
    """
    t = c["t"]
    moving = [0.0]
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        moving.append(moving[-1] + (dt if dt <= MAX_GAP else 0.0))

    ends, acc = [], 0.0
    for timer, _ in laps:
        acc += timer
        ends.append(acc)
    lap_of = [next((k for k, e in enumerate(ends) if m <= e), len(ends) - 1) for m in moving]

    odo = [0.0] * len(t)
    start_d = 0.0
    for k, (_, lap_dist) in enumerate(laps):
        idx = [i for i, kk in enumerate(lap_of) if kk == k]
        if idx:
            known = [c["speed"][i] for i in idx if c["speed"][i] is not None]
            fill = sum(known) / len(known) if known else 1.0
            weights = []
            for i in idx:
                dtm = moving[i] - moving[i - 1] if i > 0 else 0.0
                speed = c["speed"][i] if c["speed"][i] is not None else fill
                weights.append(speed * dtm)
            total_w = sum(weights) or 1.0
            running = 0.0
            for i, w in zip(idx, weights):
                running += w
                odo[i] = start_d + lap_dist * running / total_w
        start_d += lap_dist
    return odo


def split_at_pauses(t):
    """List of (first_index, last_index) for each continuous stretch of records."""
    bounds, start = [], 0
    for i in range(1, len(t)):
        if t[i] - t[i - 1] > MAX_GAP:
            bounds.append((start, i - 1))
            start = i
    bounds.append((start, len(t) - 1))
    return bounds


def describe(c, i0, i1, odo=None):
    t = c["t"]
    duration = t[i1] - t[i0]
    distance = c["dist"][i1] - c["dist"][i0]
    hrs = [v for v in c["hr_raw"][i0:i1 + 1] if v is not None]
    end_hrs = [c["hr_raw"][i] for i in range(i0, i1 + 1)
               if c["hr_raw"][i] is not None and t[i] >= t[i1] - END_HR_SECONDS]
    # second opinion on distance: the watch's own speed readings x time
    dist_speed = sum(c["speed"][i] * (t[i] - t[i - 1]) for i in range(i0 + 1, i1 + 1)
                     if c["speed"][i] is not None)
    est = odo[i1] - odo[i0] if odo else None
    best = est if est is not None else distance
    return {
        "first_index": i0, "last_index": i1,
        "start_s": t[i0], "end_s": t[i1],
        "duration_s": duration, "distance_m": distance,
        "est_distance_m": est, "dist_speed_m": dist_speed,
        "gps_jumps": sum(1 for j in c["gps_jumps"] if i0 < j <= i1),
        "no_gps": sum(1 for i in range(i0, i1 + 1) if c["lat"][i] is None),
        "best_m": best,
        "pace_s_km": duration / best * 1000 if best > 0 else None,
        "avg_hr": sum(hrs) / len(hrs) if hrs else None,
        "end_hr": sum(end_hrs) / len(end_hrs) if end_hrs else None,
        "max_hr": max(hrs) if hrs else None,
        "hr_readings": len(hrs),
    }


def distance_readings(s):
    """The segment's three distance readings as numbers, or None when they
    do not disagree by more than DISTANCE_DISAGREEMENT. Only reads s."""
    readings = {"gps_m": s["distance_m"], "speed_m": s["dist_speed_m"],
                "laps_m": s["est_distance_m"]}
    kept = [v for v in readings.values() if v is not None and v > 0]
    if len(kept) < 2:
        return None
    high = max(kept)
    low = min(kept)
    if (high - low) / high <= DISTANCE_DISAGREEMENT:
        return None
    return {k: (float(v) if v is not None and v > 0 else None)
            for k, v in readings.items()}


def distance_disagreement(s, label):
    """Note text when a segment's distance readings disagree by more than
    DISTANCE_DISAGREEMENT, else None. Only reads s."""
    readings = distance_readings(s)
    if readings is None:
        return None
    names = {"gps_m": "GPS", "speed_m": "speed readings", "laps_m": "watch laps"}
    parts = ", ".join(f"{names[k]} {v:.0f} m" for k, v in readings.items()
                      if v is not None)
    return (f"{label[:1].upper()}{label[1:]}: its distance readings disagree "
            f"({parts}), so its distance is uncertain.")


@cli_guard
def main():
    if len(sys.argv) not in (3, 4):
        sys.exit("Usage: py segments.py data/raw/file.fit 2x1000 [rest_seconds]")
    fit_path = Path(sys.argv[1])
    reps, target = parse_plan(sys.argv[2])
    planned_rest = float(sys.argv[3]) if len(sys.argv) == 4 else None

    rows = load_records(fit_path)
    c = clean(rows)
    watch_total, laps = read_watch_summary(fit_path)
    odo = watch_odometer(c, laps) if laps else None
    segs = [describe(c, a, b, odo) for a, b in split_at_pauses(c["t"])]

    # Label by structure: every stretch of at least MIN_REP_SECONDS is a rep (the watch was
    # paused around it); shorter ones are "short". Distance is checked against the plan
    # afterwards instead of deciding what a rep is, because distance can be wrong.
    rep_no = 0
    for i, s in enumerate(segs):
        s["rest_before_s"] = segs[i]["start_s"] - segs[i - 1]["end_s"] if i > 0 else None
        if s["duration_s"] >= MIN_REP_SECONDS:
            rep_no += 1
            s["label"] = f"rep {rep_no}"
        else:
            s["label"] = "short"

    print(f"\nPlan: {reps} x {target} m"
          + (f" with {planned_rest:.0f} s rest" if planned_rest else ""))
    print(f"Engine version: {ENGINE_VERSION}")
    print(f"Found {len(segs)} continuous stretches (split where the watch was paused).\n")
    print(f"{'#':>2} {'label':<6} {'start':>6} {'time':>6} {'GPS m':>6} {'speed m':>8} {'est m':>6} "
          f"{'pace':>6} {'avgHR':>6} {'endHR':>6} {'maxHR':>6} {'rest before':>12}")
    for i, s in enumerate(segs, 1):
        rest = f"{s['rest_before_s']:.0f} s" if s["rest_before_s"] is not None else "-"
        est = f"{s['est_distance_m']:.0f}" if s["est_distance_m"] is not None else "-"
        pace = mmss(s["pace_s_km"]) if s["pace_s_km"] else "-"
        avg_hr = f"{s['avg_hr']:.0f}" if s["avg_hr"] else "-"
        end_hr = f"{s['end_hr']:.0f}" if s["end_hr"] else "-"
        max_hr = s["max_hr"] if s["max_hr"] else "-"
        print(f"{i:>2} {s['label']:<6} {mmss(s['start_s']):>6} {mmss(s['duration_s']):>6} "
              f"{s['distance_m']:>6.0f} {s['dist_speed_m']:>8.0f} {est:>6} {pace:>6} "
              f"{avg_hr:>6} {end_hr:>6} {max_hr:>6} {rest:>12}")

    print()
    if odo:
        print("est m = the watch's own distance at each lap, shared out using GPS speed "
              "(an estimate). Pace and the plan check use it.")
    else:
        print("No lap data in the file, so pace and the plan check use the GPS distance.")
    if watch_total:
        gps_total = sum(s["distance_m"] for s in segs)
        print(f"Watch total distance: {watch_total:.0f} m; GPS-tracked in these stretches: "
              f"{gps_total:.0f} m ({watch_total - gps_total:+.0f} m not in the GPS track).")
    for i, s in enumerate(segs, 1):
        n = s["last_index"] - s["first_index"] + 1
        if s["no_gps"] > 0.05 * n:
            print(f"Note: segment {i}: {s['no_gps']} of {n} records have no GPS position, "
                  f"so its GPS distance is too low.")
        if s["gps_jumps"]:
            print(f"Note: segment {i} had {s['gps_jumps']} impossible GPS jump(s), ignored.")
    for s in segs:
        if s["label"].startswith("rep"):
            note = distance_disagreement(s, s["label"])
            if note:
                print(f"Note: {note}")
    if rep_no == reps:
        print(f"OK: found exactly {reps} stretches long enough to be reps.")
    else:
        print(f"WARNING: plan says {reps} reps but {rep_no} stretches last {MIN_REP_SECONDS}+ s. "
              f"Boundaries may need manual correction.")
    for s in segs:
        if s["label"].startswith("rep") and abs(s["best_m"] - target) > DISTANCE_TOLERANCE * target:
            diff = (s["best_m"] - target) / target
            print(f"Note: {s['label']} is about {s['best_m']:.0f} m, {diff:+.0%} vs the planned {target} m.")
    if planned_rest:
        for s in segs:
            r = s["rest_before_s"]
            if r is not None and abs(r - planned_rest) > 15:
                print(f"Note: pause before the stretch starting at {mmss(s['start_s'])} lasted "
                      f"{r:.0f} s (planned {planned_rest:.0f} s).")

    out = Path("data/output")
    out.mkdir(parents=True, exist_ok=True)
    out_file = out / f"{fit_path.stem}_segments.csv"
    cols = ["label", "first_index", "last_index", "start_s", "end_s", "duration_s",
            "distance_m", "est_distance_m", "dist_speed_m", "gps_jumps", "no_gps",
            "pace_s_km", "avg_hr", "end_hr", "max_hr", "hr_readings", "rest_before_s"]
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in segs:
            w.writerow({k: (round(v, 1) if isinstance(v, float) else v) for k, v in s.items() if k in cols})
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
