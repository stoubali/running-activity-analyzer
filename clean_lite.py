"""Stage 2 (no compiled libraries): clean the records, write CSV + HTML chart.

Usage: py clean_lite.py data/raw/<file>.fit
Needs only fitparse (pure Python). The original FIT file is never modified.
Outputs in data/output/: <name>_clean.csv and <name>_overview.html
(double-click the HTML file to open it in your browser).
"""
import csv
import math
import sys
from pathlib import Path

import fitparse

from fit_input import check_fit_path, cli_guard, require_usable_records, translate_fit_errors

SEMI = 180 / 2**31
MAX_GAP = 10  # fill gaps in GPS / heart rate only if shorter than this (seconds)
MAX_STEP_SPEED = 9.0  # m/s; a GPS step implying more than this is treated as a GPS jump


def first_not_none(msg, *names):
    for n in names:
        v = msg.get_value(n)
        if v is not None:
            return v
    return None


def load_records(path):
    check_fit_path(path)
    rows = []
    with translate_fit_errors(path):
        for m in fitparse.FitFile(str(path)).get_messages("record"):
            lat, lon = m.get_value("position_lat"), m.get_value("position_long")
            rows.append({
                "timestamp": m.get_value("timestamp"),
                "lat": lat * SEMI if lat is not None else None,
                "lon": lon * SEMI if lon is not None else None,
                "speed": first_not_none(m, "enhanced_speed", "speed"),
                "hr_raw": m.get_value("heart_rate"),
                "alt": first_not_none(m, "enhanced_altitude", "altitude"),
            })
    require_usable_records(rows, path)
    return rows


def fill_short_gaps(values, t, max_gap):
    """Linear interpolation (by time) across gaps shorter than max_gap seconds."""
    out = list(values)
    known = [i for i, v in enumerate(values) if v is not None]
    for a, b in zip(known, known[1:]):
        if b - a > 1 and t[b] - t[a] <= max_gap + 1:
            for k in range(a + 1, b):
                out[k] = values[a] + (values[b] - values[a]) * (t[k] - t[a]) / (t[b] - t[a])
    return out


def rolling_mean(values, t, half_window=2):
    """Average of neighbours within +/- half_window seconds (never across a time gap)."""
    out = []
    for i in range(len(values)):
        window = [values[j] for j in range(max(0, i - half_window), min(len(values), i + half_window + 1))
                  if values[j] is not None and abs(t[j] - t[i]) <= half_window + 0.5]
        out.append(sum(window) / len(window) if window else None)
    return out


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(a))


def clean(rows):
    t0 = rows[0]["timestamp"]
    t = [(r["timestamp"] - t0).total_seconds() for r in rows]
    # Stretches with no records at all (watch paused / not recording)
    gaps = [(t[i - 1], t[i]) for i in range(1, len(t)) if t[i] - t[i - 1] > MAX_GAP]

    lat = fill_short_gaps([r["lat"] for r in rows], t, MAX_GAP)
    lon = fill_short_gaps([r["lon"] for r in rows], t, MAX_GAP)

    dist, total, jumps = [0.0], 0.0, []
    for i in range(1, len(rows)):
        dt = t[i] - t[i - 1]
        # no distance is added across a recording gap
        if 0 < dt <= MAX_GAP and None not in (lat[i], lon[i], lat[i - 1], lon[i - 1]):
            step = haversine(lat[i - 1], lon[i - 1], lat[i], lon[i])
            if step / dt <= MAX_STEP_SPEED:
                total += step
            else:
                jumps.append(i)  # physically impossible step = GPS jump, ignored
        dist.append(total)

    speed = [r["speed"] for r in rows]
    smooth = rolling_mean(speed, t, 2)  # 5-second centred average
    pace = [1000 / s if s is not None and s > 0.5 else None for s in smooth]

    hr_raw = [r["hr_raw"] for r in rows]
    hr_filled = fill_short_gaps(hr_raw, t, MAX_GAP)
    return {"t": t, "lat": lat, "lon": lon, "dist": dist, "speed": speed,
            "smooth": smooth, "pace": pace, "hr_raw": hr_raw, "hr_filled": hr_filled,
            "gaps": gaps, "gps_jumps": jumps}


def write_csv(rows, c, path):
    def f(v, nd=2):
        return "" if v is None else round(v, nd)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "t_s", "lat", "lon", "distance_m", "speed_ms",
                    "speed_smooth", "pace_s_km", "hr_raw", "hr_filled",
                    "hr_is_filled", "altitude_m"])
        for i, r in enumerate(rows):
            w.writerow([r["timestamp"], c["t"][i], f(c["lat"][i], 6), f(c["lon"][i], 6),
                        f(c["dist"][i]), f(c["speed"][i]), f(c["smooth"][i]),
                        f(c["pace"][i], 1), f(c["hr_raw"][i], 0), f(c["hr_filled"][i], 1),
                        int(c["hr_raw"][i] is None and c["hr_filled"][i] is not None),
                        f(r["alt"], 1)])


def mmss(sec):
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


def path_d(xs, ys, ts):
    """SVG path that lifts the pen at missing values and at recording gaps."""
    parts, pen_down, prev_t = [], False, None
    for x, y, t in zip(xs, ys, ts):
        if prev_t is not None and t - prev_t > MAX_GAP:
            pen_down = False
        prev_t = t
        if y is None:
            pen_down = False
            continue
        parts.append(f"{'L' if pen_down else 'M'}{x:.1f} {y:.1f}")
        pen_down = True
    return " ".join(parts)


def write_html(c, title, path):
    W, LM, RM, PH, GAP, TOP = 1200, 60, 20, 260, 60, 20
    PW = W - LM - RM
    H = TOP + PH + GAP + PH + 50
    tmax = c["t"][-1] or 1
    xs = [LM + t / tmax * PW for t in c["t"]]
    top2 = TOP + PH + GAP

    # pace panel: 2:30 (top) to 8:00 (bottom), faster = higher
    P_LO, P_HI = 150, 480
    ypace = [None if p is None else TOP + (min(max(p, P_LO), P_HI) - P_LO) / (P_HI - P_LO) * PH
             for p in c["pace"]]
    # heart-rate panel
    hrs = [v for v in c["hr_filled"] if v is not None] or [60, 200]
    lo, hi = int(min(hrs) // 20 * 20), int(max(hrs) // 20 * 20 + 20)
    yhr = lambda v: None if v is None else top2 + (hi - v) / (hi - lo) * PH

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
         f'font-family="sans-serif" font-size="12">']
    for top, label in ((TOP, "pace (min/km)"), (top2, "heart rate (bpm)")):
        s.append(f'<rect x="{LM}" y="{top}" width="{PW}" height="{PH}" fill="none" stroke="#999"/>')
        s.append(f'<text x="{LM}" y="{top - 6}" fill="#333">{label}</text>')
    for a, b in c["gaps"]:  # grey band = no records (watch not recording)
        for top in (TOP, top2):
            s.append(f'<rect x="{LM + a / tmax * PW:.1f}" y="{top}" '
                     f'width="{(b - a) / tmax * PW:.1f}" height="{PH}" fill="#ececec"/>')
    for p in range(180, P_HI + 1, 60):
        y = TOP + (p - P_LO) / (P_HI - P_LO) * PH
        s.append(f'<line x1="{LM}" x2="{LM + PW}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/>'
                 f'<text x="{LM - 6}" y="{y + 4:.1f}" text-anchor="end">{mmss(p)}</text>')
    for v in range(lo, hi + 1, 20):
        y = yhr(v)
        s.append(f'<line x1="{LM}" x2="{LM + PW}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/>'
                 f'<text x="{LM - 6}" y="{y + 4:.1f}" text-anchor="end">{v}</text>')
    for sec in range(0, int(tmax) + 1, 300):
        x = LM + sec / tmax * PW
        for top in (TOP, top2):
            s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + PH}" stroke="#eee"/>')
        s.append(f'<text x="{x:.1f}" y="{top2 + PH + 18}" text-anchor="middle">{sec // 60} min</text>')

    s.append(f'<path d="{path_d(xs, ypace, c["t"])}" fill="none" stroke="#1f77b4" stroke-width="1.2"/>')
    s.append(f'<path d="{path_d(xs, [yhr(v) for v in c["hr_filled"]], c["t"])}" fill="none" '
             f'stroke="#d62728" stroke-width="1"/>')
    for x, v in zip(xs, c["hr_raw"]):
        if v is not None:
            s.append(f'<circle cx="{x:.1f}" cy="{yhr(v):.1f}" r="1.3" fill="#000"/>')
    s.append("</svg>")

    html = (f"<!doctype html><meta charset='utf-8'><title>{title}</title>"
            f"<body style='margin:16px;font-family:sans-serif'><h3>{title}</h3>"
            f"<p>Blue: smoothed pace. Red line: heart rate with gaps under {MAX_GAP} s filled. "
            f"Black dots: heart rate as recorded.</p>{''.join(s)}</body>")
    path.write_text(html, encoding="utf-8")


@cli_guard
def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: py clean_lite.py path/to/file.fit")
    fit_path = Path(sys.argv[1])

    rows = load_records(fit_path)
    c = clean(rows)
    out_dir = Path("data/output")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(rows, c, out_dir / f"{fit_path.stem}_clean.csv")
    write_html(c, fit_path.stem, out_dir / f"{fit_path.stem}_overview.html")

    no_speed = [i for i, v in enumerate(c["speed"]) if v is None]
    n_raw = sum(v is not None for v in c["hr_raw"])
    n_fill = sum(v is not None for v in c["hr_filled"]) - n_raw
    print(f"Distance from GPS: {c['dist'][-1]:.0f} m")
    print(f"Records: {len(rows)}, duration: {c['t'][-1]:.0f} s")
    print(f"GPS jumps ignored: {len(c['gps_jumps'])}")
    print(f"Recording gaps (> {MAX_GAP} s): {len(c['gaps'])}")
    for a, b in c["gaps"]:
        print(f"  no records from {a:.0f} s to {b:.0f} s ({b - a:.0f} s)")
    print(f"Records with no speed: {len(no_speed)}"
          + (f" (first index {no_speed[0]}, last index {no_speed[-1]})" if no_speed else ""))
    print(f"HR recorded: {n_raw}  filled: {n_fill}  "
          f"still missing: {len(rows) - n_raw - n_fill}")
    print("Saved CSV and HTML chart in data/output/")


if __name__ == "__main__":
    main()
