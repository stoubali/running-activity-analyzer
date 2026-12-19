"""Stage 5: find the reps of a TIME-based interval workout in a continuous recording.

Usage:
    py detect.py data/raw/Zepp20261111062549.fit 15x1min 1min
    (plan = N x work-duration, then the rest duration; units: min or s, rest defaults to seconds)

How it works (in plain words):
 1. Build a once-per-second speed signal.
 2. Slide the planned pattern (work, rest, work, rest ...) along the signal and keep the
    position where "fast during work, slow during rest" fits best.
 3. Walk through the reps one by one. Around each expected start/stop, look +/-20 s for the
    single moment where the speed steps up (or down) most clearly. This follows your real
    timing, so small drift does not pile up.
 4. Report how clear each boundary was, and flag the doubtful ones.

Needs clean_lite.py, segments.py and report.py in the same folder.
The FIT file is only read, never changed.
Output: terminal table, data/output/<name>_reps.csv, data/output/<name>_detect_report.html
"""
import bisect
import csv
import re
import sys
from pathlib import Path

from clean_lite import clean, load_records, mmss
from engine_version import ENGINE_VERSION
from fit_input import cli_guard
from report import render_report
from segments import describe, read_watch_summary, watch_odometer

HALF = 20            # seconds searched on each side of an expected boundary
MIN_CONTRAST = 1.5   # m/s: a smaller speed change at a boundary is flagged as weak
DURATION_TOL = 0.10  # reps whose length differs from the plan by more than 10% get a note
NO_INTERVALS_CONTRAST = 0.5   # m/s, provisional: based on synthetic data and one real file


def parse_plan(text):
    """'15x1min' -> (15, 60.0). Time-based reps only for now."""
    m = re.fullmatch(r"(\d+)\s*[x×]\s*(\d+(?:\.\d+)?)\s*([a-z]*)", text.strip().lower())
    if not m:
        sys.exit(f'Error: We couldn\'t use the plan "{text.strip()}". It is not written as '
                 f'a number of reps and a time for each rep. Enter the plan again, '
                 f'for example 15x1min or 10x90s.')
    reps, amount, unit = int(m.group(1)), float(m.group(2)), m.group(3)
    if unit in ("min", "mn"):
        seconds = amount * 60
    elif unit in ("s", "sec"):
        seconds = amount
    else:
        sys.exit(f'Error: We couldn\'t use the plan "{text.strip()}". This analysis reads each rep as a '
                 f'time in min or s, so other plan formats are not supported. Enter the plan again, '
                 f'for example 15x1min or 10x90s.')
    if reps < 1:
        sys.exit(f'Error: We couldn\'t use the plan "{text.strip()}". A plan needs at least '
                 f'1 repetition. Enter the plan again, for example 15x1min.')
    if int(round(seconds)) < 1:
        sys.exit(f'Error: We couldn\'t use the plan "{text.strip()}". Each repetition needs a '
                 f'work time of at least 1 second. Enter the plan again, for example 15x1min.')
    return reps, seconds


def parse_duration(text):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(min|s|sec)?", text.strip().lower())
    if not m:
        sys.exit(f'Error: We couldn\'t use the rest time "{text.strip()}". It is not written '
                 f'as a number, optionally followed by min or s. Enter the rest time again, '
                 f'for example 1min, 60s or 60.')
    return float(m.group(1)) * (60 if m.group(2) == "min" else 1)


def speed_grid(c):
    """Speed once per second (m/s): gaps interpolated, then a 3-second average."""
    length = int(round(c["t"][-1])) + 1
    v = [None] * length
    for t, s in zip(c["t"], c["speed"]):
        if s is not None:
            v[int(round(t))] = s
    known = [i for i, x in enumerate(v) if x is not None]
    if not known:
        sys.exit("Error: We couldn't find speed data in this file. The analysis needs "
                 "speed readings to find the reps. Choose another file.")
    for i in range(known[0]):
        v[i] = v[known[0]]
    for i in range(known[-1] + 1, length):
        v[i] = v[known[-1]]
    for a, b in zip(known, known[1:]):
        for k in range(a + 1, b):
            v[k] = v[a] + (v[b] - v[a]) * (k - a) / (b - a)
    return [(v[max(0, i - 1)] + v[i] + v[min(length - 1, i + 1)]) / 3 for i in range(length)]


def prefix_sums(v):
    p, q = [0.0], [0.0]
    for x in v:
        p.append(p[-1] + x)
        q.append(q[-1] + x * x)
    return p, q


def template_levels(p, t0, n, work, rest):
    period = work + rest
    fast = sum(p[t0 + k * period + work] - p[t0 + k * period] for k in range(n)) / (n * work)
    if n > 1:
        slow = sum(p[t0 + (k + 1) * period] - p[t0 + k * period + work]
                   for k in range(n - 1)) / ((n - 1) * rest)
    else:
        slow = 0.0
    return fast, slow


def find_offset(p, length, n, work, rest):
    """Start time where the planned work/rest pattern fits the speed signal best."""
    total = n * work + (n - 1) * rest
    if total > length:
        sys.exit(f"Error: We couldn't fit the plan into this recording. The plan needs "
                 f"{mmss(total)} and the recording lasts {mmss(length)}. Enter the plan "
                 f"again, or choose another file.")
    best_t0, best_score = 0, None
    for t0 in range(0, length - total + 1):
        fast, slow = template_levels(p, t0, n, work, rest)
        if best_score is None or fast - slow > best_score:
            best_t0, best_score = t0, fast - slow
    return best_t0


def best_split(p, q, lo, hi, rising, margin=3):
    """Best single step change inside [lo, hi). Returns (time, contrast, at_edge) or None."""
    best = None
    for tau in range(lo + margin, hi - margin + 1):
        nl, nr = tau - lo, hi - tau
        sl, sr = p[tau] - p[lo], p[hi] - p[tau]
        ml, mr = sl / nl, sr / nr
        if (rising and mr <= ml) or (not rising and mr >= ml):
            continue
        sse = (q[tau] - q[lo]) - sl * sl / nl + (q[hi] - q[tau]) - sr * sr / nr
        if best is None or sse < best[0]:
            best = (sse, tau, abs(mr - ml))
    if best is None:
        return None
    _, tau, contrast = best
    at_edge = tau - (lo + margin) <= 1 or (hi - margin) - tau <= 1
    return tau, contrast, at_edge


def boundary(p, q, lo, hi, rising, expected, what):
    res = best_split(p, q, lo, hi, rising)
    if res is None:
        return float(expected), 0.0, [f"{what}: no clear speed change found, plan timing used"]
    tau, contrast, at_edge = res
    flags = []
    if at_edge:
        flags.append(f"{what}: sits at the edge of the search window")
    if contrast < MIN_CONTRAST:
        flags.append(f"{what}: weak speed change ({contrast:.1f} m/s)")
    return float(tau), contrast, flags


def detect_reps(c, n, work, rest):
    if n < 1 or int(round(work)) < 1 or (n > 1 and int(round(rest)) < 1):
        sys.exit("Error: We couldn't use this plan. It needs at least 1 repetition, a work "
                 "time of at least 1 second and, with more than 1 repetition, a rest time of "
                 "at least 1 second. Enter the plan again, for example 15x1min with a 1min rest.")
    v = speed_grid(c)
    length = len(v)
    p, q = prefix_sums(v)
    work, rest = int(round(work)), int(round(rest))
    t0 = find_offset(p, length, n, work, rest)
    fast, slow = template_levels(p, t0, n, work, rest)
    thr = (fast + slow) / 2

    reps, pos, prev_end = [], float(t0), None
    for k in range(n):
        flags = []
        # --- start of rep k ---
        expected = int(round(pos))
        lo, hi = max(0, expected - HALF), min(length, expected + HALF)
        if prev_end is not None:
            lo = max(lo, int(prev_end) + 5)
        if k == 0 and expected - HALF <= 0 and sum(v[:3]) / 3 > thr:
            start, c_start = 0.0, None
            flags.append("Rep 1 start: the recording begins while already running, "
                         "so the true start may be earlier")
        else:
            start, c_start, f = boundary(p, q, lo, hi, True, expected, f"Rep {k + 1} start")
            flags += f
        # --- end of rep k ---
        expected_end = int(round(start)) + work
        lo, hi = max(int(start) + 10, expected_end - HALF), min(length, expected_end + HALF)
        if expected_end + HALF > length and sum(v[-3:]) / 3 > thr:
            end, c_end = float(length - 1), None
            flags.append(f"Rep {k + 1} end: the recording ends while still running, "
                         f"so the true end may be later")
        else:
            end, c_end, f = boundary(p, q, lo, hi, False, expected_end, f"Rep {k + 1} end")
            flags += f
        for gap_start, gap_end in c.get("gaps", ()):
            if gap_start < end + HALF and gap_end > start - HALF:
                flags.append(f"Rep {k + 1}: records are missing from {mmss(gap_start)} to "
                             f"{mmss(gap_end)} (a {mmss(gap_end - gap_start)} gap), so this rep's "
                             f"boundaries and measurements are less certain")
        reps.append({"start": start, "end": end, "flags": flags,
                     "start_contrast": c_start, "end_contrast": c_end})
        prev_end, pos = end, end + rest
    return reps, t0, fast, slow


def no_clear_intervals(reps):
    """True when most boundaries show almost no speed change (steady speed, no real intervals)."""
    contrasts = [r[k] for r in reps for k in ("start_contrast", "end_contrast")
                 if r[k] is not None]
    if not contrasts:
        return False
    return sum(c < NO_INTERVALS_CONTRAST for c in contrasts) > len(contrasts) / 2


def check_rep_count(c, reps, work, rest, fast, slow):
    """Warn when the speed signal suggests more or fewer reps than the plan."""
    if not reps:
        return []
    v = speed_grid(c)
    length = len(v)
    p, _ = prefix_sums(v)
    work, rest = int(round(work)), int(round(rest))
    thr = (fast + slow) / 2
    trim = min(10, work // 4)

    def window_mean(a, b):
        a, b = int(round(a)) + trim, int(round(b)) - trim
        if b - a < 1:
            return 0.0
        return (p[b] - p[a]) / (b - a)

    notes = []
    end, extra = reps[-1]["end"], 0
    while int(round(end)) + rest + work <= length:
        if (window_mean(end, end + rest) < thr
                and window_mean(end + rest, end + rest + work) > thr):
            extra += 1
            end += rest + work
        else:
            break
    if extra:
        word = "stretch" if extra == 1 else "stretches"
        notes.append(f"The speed pattern continues after Rep {len(reps)}: {extra} more fast "
                     f"{word} follow with a rest before each, so the file may hold more reps "
                     f"than the plan's {len(reps)}.")
    else:
        missing = [f"Rep {k + 1}" for k, r in enumerate(reps)
                   if window_mean(r["start"], r["end"]) <= thr]
        if missing:
            notes.append(f"{len(missing)} of the plan's {len(reps)} reps show no fast stretch "
                         f"({', '.join(missing)}), so the file may hold fewer reps than the plan.")
    return notes


def build_segments(c, reps, odo):
    t = c["t"]
    segs = []
    for k, r in enumerate(reps):
        i0 = bisect.bisect_left(t, r["start"])
        i1 = bisect.bisect_right(t, r["end"]) - 1
        s = describe(c, i0, max(i1, i0 + 1), odo)
        s["label"] = f"Rep {k + 1}"
        s["start_s"], s["end_s"] = r["start"], r["end"]
        s["duration_s"] = r["end"] - r["start"]
        s["pace_s_km"] = s["duration_s"] / s["best_m"] * 1000 if s["best_m"] > 0 else None
        s["rest_before_s"] = r["start"] - reps[k - 1]["end"] if k > 0 else None
        s["start_contrast"], s["end_contrast"] = r["start_contrast"], r["end_contrast"]
        s["flags"] = "; ".join(r["flags"])
        segs.append(s)
    return segs


def build_extra_notes(segs, reps_flags, work, rest, t0, fast, slow):
    notes = [f"Typical speed while working: {fast:.1f} m/s; while resting: {slow:.1f} m/s."]
    durs = [s["duration_s"] for s in segs]
    notes.append(f"Reps lasted {min(durs):.0f}-{max(durs):.0f} s (average {sum(durs) / len(durs):.0f} s); "
                 f"planned {work:.0f} s.")
    off = [s["label"] for s in segs if abs(s["duration_s"] - work) > DURATION_TOL * work]
    if off:
        notes.append(f"Length differs from the plan by more than {DURATION_TOL:.0%}: {', '.join(off)}.")
    if t0 > 0:
        notes.append(f"The first rep starts about {t0} s into the recording.")
    for f in reps_flags:
        notes.append("Check: " + f + ".")
    return notes


@cli_guard
def main():
    if len(sys.argv) != 4:
        sys.exit("Usage: py detect.py data/raw/file.fit 15x1min 1min")
    fit_path = Path(sys.argv[1])
    n, work = parse_plan(sys.argv[2])
    rest = parse_duration(sys.argv[3])
    if n > 1 and int(round(rest)) < 1:
        sys.exit(f'Error: We couldn\'t use the rest time "{sys.argv[3]}". With more than 1 '
                 f'repetition, the rest time must be at least 1 second. Enter the rest time '
                 f'again, for example 1min.')

    rows = load_records(fit_path)
    c = clean(rows)
    if c["gaps"]:
        print(f"Note: this recording has {len(c['gaps'])} pause(s) (gaps with no records). "
              f"For paused workouts segments.py is usually the better tool.")
    reps, t0, fast, slow = detect_reps(c, n, work, rest)
    if no_clear_intervals(reps):
        sys.exit(f"Error: We couldn't find a clear interval structure in {fit_path}. "
                 f"The speed was too steady to find the planned reps. Choose another file, "
                 f"or enter the plan again.")
    rep_notes = check_rep_count(c, reps, work, rest, fast, slow)
    watch_total, laps = read_watch_summary(fit_path)
    odo = watch_odometer(c, laps) if laps else None
    segs = build_segments(c, reps, odo)
    all_flags = [f for r in reps for f in r["flags"]]

    print(f"\nPlan: {n} x {mmss(work)} work, {mmss(rest)} rest")
    print(f"Engine version: {ENGINE_VERSION}")
    print(f"Detected {len(segs)} reps. Typical speed: working {fast:.1f} m/s, resting {slow:.1f} m/s.\n")
    print(f"{'#':>3} {'start':>6} {'end':>6} {'time':>5} {'dist m':>7} {'pace':>6} "
          f"{'avgHR':>6} {'endHR':>6} {'maxHR':>6} {'rest before':>12}")
    for k, s in enumerate(segs, 1):
        fmt = lambda x: f"{x:.0f}" if x else "-"
        rest_b = mmss(s["rest_before_s"]) if s["rest_before_s"] is not None else "-"
        print(f"{k:>3} {mmss(s['start_s']):>6} {mmss(s['end_s']):>6} {s['duration_s']:>4.0f}s "
              f"{s['best_m']:>7.0f} {mmss(s['pace_s_km']) if s['pace_s_km'] else '-':>6} "
              f"{fmt(s['avg_hr']):>6} {fmt(s['end_hr']):>6} {fmt(s['max_hr']):>6} {rest_b:>12}")
    print()
    for msg in rep_notes:
        print("Note:", msg)
    if all_flags:
        print("Boundaries to double-check:")
        for f in all_flags:
            print(" -", f)
    else:
        print("All boundaries had a clear speed change.")

    out = Path("data/output")
    out.mkdir(parents=True, exist_ok=True)
    cols = ["label", "first_index", "last_index", "start_s", "end_s", "duration_s",
            "distance_m", "est_distance_m", "pace_s_km", "avg_hr", "end_hr", "max_hr",
            "rest_before_s", "start_contrast", "end_contrast", "flags"]
    csv_file = out / f"{fit_path.stem}_reps.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for s in segs:
            w.writerow({k: (round(x, 1) if isinstance(x, float) else x)
                        for k, x in s.items() if k in cols})
    html_file = out / f"{fit_path.stem}_detect_report.html"
    html_file.write_text(render_report(
        fit_path.stem, str(rows[0]["timestamp"]), n, None, rest, c, segs, watch_total,
        plan_text=f"{n} x {mmss(work)} work, {mmss(rest)} rest",
        from_pauses=False,
        extra_notes=build_extra_notes(segs, all_flags, work, rest, t0, fast, slow) + rep_notes),
        encoding="utf-8")
    print(f"Saved {csv_file}\nSaved {html_file}")


if __name__ == "__main__":
    main()
