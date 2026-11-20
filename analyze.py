"""Milestone 1: read an Amazfit FIT file, export records to CSV, print a summary.

Usage (from the project folder, venv active):
    py analyze.py data/raw/my_run.fit
Output:
    data/output/<name>_records.csv
"""
import csv
import sys
from pathlib import Path

import fitparse

from fit_input import check_fit_path, cli_guard, require_usable_records, translate_fit_errors

SEMICIRCLE_TO_DEG = 180 / 2**31  # FIT stores GPS as "semicircles"


def first_value(msg, *names):
    """Return the first non-None field among names, else None."""
    for name in names:
        value = msg.get_value(name)
        if value is not None:
            return value
    return None


def read_records(fitfile):
    rows = []
    for msg in fitfile.get_messages("record"):
        lat = msg.get_value("position_lat")
        lon = msg.get_value("position_long")
        rows.append({
            "timestamp": msg.get_value("timestamp"),
            "distance_m": msg.get_value("distance"),
            "speed_ms": first_value(msg, "enhanced_speed", "speed"),
            "heart_rate": msg.get_value("heart_rate"),
            "altitude_m": first_value(msg, "enhanced_altitude", "altitude"),
            "lat": lat * SEMICIRCLE_TO_DEG if lat is not None else None,
            "lon": lon * SEMICIRCLE_TO_DEG if lon is not None else None,
        })
    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def pace(speed_ms):
    """m/s -> 'm:ss /km' string."""
    if not speed_ms:
        return "n/a"
    sec = 1000 / speed_ms
    return f"{int(sec // 60)}:{int(sec % 60):02d} /km"


def print_summary(fitfile, rows):
    print(f"\nRecords: {len(rows)}")
    for field in ("distance_m", "speed_ms", "heart_rate", "altitude_m", "lat"):
        missing = sum(1 for r in rows if r[field] is None)
        print(f"  missing {field}: {missing}")

    for session in fitfile.get_messages("session"):
        print("\nSession:")
        print(f"  start:        {session.get_value('start_time')}")
        print(f"  total time:   {session.get_value('total_timer_time')} s")
        print(f"  distance:     {session.get_value('total_distance')} m")
        print(f"  avg HR:       {session.get_value('avg_heart_rate')}")
        print(f"  avg pace:     {pace(first_value(session, 'enhanced_avg_speed', 'avg_speed'))}")

    laps = list(fitfile.get_messages("lap"))
    print(f"\nLaps: {len(laps)}")
    for i, lap in enumerate(laps, 1):
        speed = first_value(lap, "enhanced_avg_speed", "avg_speed")
        print(f"  {i:>2}: {lap.get_value('total_distance')} m, "
              f"{lap.get_value('total_timer_time')} s, "
              f"{pace(speed)}, HR {lap.get_value('avg_heart_rate')}")


@cli_guard
def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: py analyze.py path/to/file.fit")
    fit_path = Path(sys.argv[1])
    check_fit_path(fit_path)
    with translate_fit_errors(fit_path):
        fitfile = fitparse.FitFile(str(fit_path))
        rows = read_records(fitfile)
    require_usable_records(rows, fit_path, need_timestamps=False)

    out_path = Path("data/output") / f"{fit_path.stem}_records.csv"
    write_csv(rows, out_path)
    print(f"Saved {len(rows)} rows to {out_path}")
    with translate_fit_errors(fit_path):
        print_summary(fitfile, rows)


if __name__ == "__main__":
    main()
