"""Stage 4: build an HTML report for one workout.

Usage:
    py report.py data/raw/test_workout.fit 2x1000
    py report.py data/raw/test_workout.fit 2x1000 180     (180 = planned rest in seconds)

Needs clean_lite.py and segments.py in the same folder.
Output: data/output/<name>_report.html (double-click to open in your browser).
The FIT file is only read, never changed.
"""
import html
import sys
from pathlib import Path

from clean_lite import MAX_GAP, clean, load_records, mmss, path_d
from engine_version import ENGINE_VERSION
from fit_input import cli_guard
from segments import (DISTANCE_TOLERANCE, MIN_REP_SECONDS, describe, distance_disagreement,
                      parse_plan, read_watch_summary, split_at_pauses, watch_odometer)

CSS = """
:root{--bg:#fff;--fg:#1a1a1a;--muted:#666;--grid:#e3e3e3;--border:#d4d4d4;--card:#f5f5f5;
--rep:rgba(31,119,180,.13);--rest:rgba(120,120,120,.14);--short:rgba(230,150,0,.20);
--pace:#1f77b4;--hr:#d62728}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--muted:#aaa;--grid:#333;
--border:#444;--card:#222;--rep:rgba(80,160,230,.20);--rest:rgba(200,200,200,.10);
--short:rgba(255,170,0,.22);--pace:#5aa9e6;--hr:#ff6b6b}}
body{margin:0 auto;padding:24px;max-width:1100px;background:var(--bg);color:var(--fg);
font-family:system-ui,-apple-system,Segoe UI,sans-serif;line-height:1.45}
h1{margin:0 0 4px;font-size:1.5rem} h2{margin:28px 0 10px;font-size:1.1rem}
.sub{color:var(--muted);margin:0 0 18px}
.cards{display:flex;flex-wrap:wrap;gap:12px}
.card{background:var(--card);border-radius:8px;padding:12px 16px;min-width:150px}
.card .v{font-size:1.4rem;font-weight:600} .card .l{color:var(--muted);font-size:.85rem}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid var(--border)}
th:first-child,td:first-child{text-align:left} th{color:var(--muted);font-weight:500;font-size:.85rem}
tr.ignored td{color:var(--muted)}
.scroll{overflow-x:auto}
svg{width:100%;height:auto;display:block}
svg text{fill:var(--fg);font-size:12px} svg .muted{fill:var(--muted)}
svg .grid{stroke:var(--grid)} svg .frame{fill:none;stroke:var(--border)}
svg .rep{fill:var(--rep)} svg .rest{fill:var(--rest)} svg .short{fill:var(--short)}
.legend{color:var(--muted);font-size:.85rem;margin:6px 0 0}
ul.notes{padding-left:20px;color:var(--muted)} ul.notes li{margin:4px 0}
"""


def label_stretches(segs):
    """Rep 1, Rep 2, ... for stretches of at least MIN_REP_SECONDS; the rest are ignored."""
    rep_no = 0
    for i, s in enumerate(segs):
        s["rest_before_s"] = segs[i]["start_s"] - segs[i - 1]["end_s"] if i > 0 else None
        if s["duration_s"] >= MIN_REP_SECONDS:
            rep_no += 1
            s["label"] = f"Rep {rep_no}"
        else:
            s["label"] = "Ignored (short)"
    return rep_no


def build_svg(c, segs):
    W, LM, RM, TOP, PH, GAP = 1100, 56, 16, 28, 230, 56
    PW = W - LM - RM
    tmax = c["t"][-1] or 1
    top2 = TOP + PH + GAP
    H = top2 + PH + 40
    X = lambda s: LM + s / tmax * PW

    # pace axis: fitted to the data (2nd-98th percentile), faster = higher
    paces = sorted(p for p in c["pace"] if p is not None)
    if paces:
        n = len(paces) - 1
        p_lo = max(120, int(paces[int(0.02 * n)] // 30 * 30) - 30)
        p_hi = min(600, int(paces[int(0.98 * n)] // 30 * 30) + 60)
    else:
        p_lo, p_hi = 180, 420
    ypace = lambda p: None if p is None else TOP + (min(max(p, p_lo), p_hi) - p_lo) / (p_hi - p_lo) * PH

    hrs = [v for v in c["hr_filled"] if v is not None] or [60, 200]
    h_lo, h_hi = int(min(hrs) // 20 * 20), int(max(hrs) // 20 * 20 + 20)
    yhr = lambda v: None if v is None else top2 + (h_hi - v) / (h_hi - h_lo) * PH

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
         f'aria-label="Pace and heart rate over time">']

    # shaded stretches and rests, in both panels
    for top in (TOP, top2):
        for i, seg in enumerate(segs):
            cls = "rep" if seg["label"].startswith("Rep") else "short"
            s.append(f'<rect class="{cls}" x="{X(seg["start_s"]):.1f}" y="{top}" '
                     f'width="{max(X(seg["end_s"]) - X(seg["start_s"]), 1):.1f}" height="{PH}"/>')
            if i > 0:
                a, b = segs[i - 1]["end_s"], seg["start_s"]
                s.append(f'<rect class="rest" x="{X(a):.1f}" y="{top}" '
                         f'width="{X(b) - X(a):.1f}" height="{PH}"/>')
    for i, seg in enumerate(segs):  # labels above the pace panel
        w = X(seg["end_s"]) - X(seg["start_s"])
        if w > 40 or (w > 14 and seg["label"].startswith("Rep ")):
            text = seg["label"] if w > 40 else seg["label"][4:]
            s.append(f'<text x="{(X(seg["start_s"]) + X(seg["end_s"])) / 2:.1f}" y="{TOP - 8}" '
                     f'text-anchor="middle">{html.escape(text)}</text>')
        if i > 0:
            a, b = segs[i - 1]["end_s"], seg["start_s"]
            if X(b) - X(a) > 60:
                s.append(f'<text class="muted" x="{(X(a) + X(b)) / 2:.1f}" y="{TOP - 8}" '
                         f'text-anchor="middle">rest {mmss(b - a)}</text>')

    for top, label in ((TOP, "pace (min/km)"), (top2, "heart rate (bpm)")):
        s.append(f'<rect class="frame" x="{LM}" y="{top}" width="{PW}" height="{PH}"/>')
        s.append(f'<text class="muted" x="{LM + 8}" y="{top + 16}" text-anchor="start">{label}</text>')
    for p in range(p_lo, p_hi + 1, 30):
        y = ypace(p)
        s.append(f'<line class="grid" x1="{LM}" x2="{LM + PW}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<text class="muted" x="{LM - 6}" y="{y + 4:.1f}" text-anchor="end">{mmss(p)}</text>')
    for v in range(h_lo, h_hi + 1, 20):
        y = yhr(v)
        s.append(f'<line class="grid" x1="{LM}" x2="{LM + PW}" y1="{y:.1f}" y2="{y:.1f}"/>'
                 f'<text class="muted" x="{LM - 6}" y="{y + 4:.1f}" text-anchor="end">{v}</text>')
    step = 60 if tmax <= 900 else 300 if tmax <= 3600 else 600
    for sec in range(0, int(tmax) + 1, step):
        s.append(f'<text class="muted" x="{X(sec):.1f}" y="{top2 + PH + 18}" '
                 f'text-anchor="middle">{mmss(sec)}</text>')

    xs = [X(t) for t in c["t"]]
    s.append(f'<path d="{path_d(xs, [ypace(p) for p in c["pace"]], c["t"])}" fill="none" '
             f'stroke="var(--pace)" stroke-width="1.6"/>')
    s.append(f'<path d="{path_d(xs, [yhr(v) for v in c["hr_filled"]], c["t"])}" fill="none" '
             f'stroke="var(--hr)" stroke-width="1.2"/>')
    for x, v in zip(xs, c["hr_raw"]):
        if v is not None:
            s.append(f'<circle cx="{x:.1f}" cy="{yhr(v):.1f}" r="1.4" fill="var(--hr)"/>')
    s.append("</svg>")
    return "".join(s)


def table_html(segs):
    head = ("<tr><th>Stretch</th><th>Time</th><th>Distance</th><th>Pace /km</th>"
            "<th>Avg HR</th><th>End HR</th><th>Max HR</th><th>Rest before</th></tr>")
    rows = []
    for s in segs:
        est = s["est_distance_m"] is not None
        dist = f"{s['best_m']:.0f} m" + (" (est.)" if est else " (GPS)")
        pace = mmss(s["pace_s_km"]) if s["pace_s_km"] else "-"
        fmt = lambda v: f"{v:.0f}" if v else "-"
        rest = mmss(s["rest_before_s"]) if s["rest_before_s"] is not None else "-"
        cls = ' class="ignored"' if not s["label"].startswith("Rep") else ""
        rows.append(f"<tr{cls}><td>{html.escape(s['label'])}</td><td>{mmss(s['duration_s'])}</td>"
                    f"<td>{dist}</td><td>{pace}</td><td>{fmt(s['avg_hr'])}</td>"
                    f"<td>{fmt(s['end_hr'])}</td><td>{fmt(s['max_hr'])}</td><td>{rest}</td></tr>")
    return f'<div class="scroll"><table>{head}{"".join(rows)}</table></div>'


def cards_html(segs, reps):
    done = [s for s in segs if s["label"].startswith("Rep")]
    cards = [(f"{len(done)} of {reps}", "reps found")]
    good = [s for s in done if s["pace_s_km"]]
    if good:
        avg_pace = sum(s["duration_s"] for s in good) / sum(s["best_m"] for s in good) * 1000
        cards.append((mmss(avg_pace), "average rep pace /km"))
        if len(good) > 1:
            cards.append((f"{mmss(min(s['pace_s_km'] for s in good))} - "
                          f"{mmss(max(s['pace_s_km'] for s in good))}", "pace range /km"))
    rests = [s["rest_before_s"] for s in done if s["rest_before_s"] is not None]
    if rests:
        cards.append((mmss(sum(rests) / len(rests)), "average rest"))
    return '<div class="cards">' + "".join(
        f'<div class="card"><div class="v">{html.escape(v)}</div><div class="l">{html.escape(l)}</div></div>'
        for v, l in cards) + "</div>"


def build_notes(segs, watch_total, reps, rep_no, target, planned_rest,
                from_pauses=True, extra=()):
    has_est = segs[0]["est_distance_m"] is not None
    n = []
    if has_est:
        n.append('Distances marked "est." use the watch\'s own lap distances, shared out using GPS '
                 "speed. This also covers stretches where GPS had no position (for example while the "
                 "watch was still locking on). They are estimates, not exact measurements.")
    else:
        n.append("This file has no lap data, so distances come from the GPS track only.")
    if watch_total:
        gps_total = sum(s["distance_m"] for s in segs)
        if from_pauses:
            n.append(f"The watch reports {watch_total:.0f} m in total; the GPS track inside these "
                     f"stretches adds up to {gps_total:.0f} m.")
        else:
            reps_total = sum(s["best_m"] for s in segs)
            n.append(f"The watch reports {watch_total:.0f} m for the whole session, rests included. "
                     f"The reps alone add up to about {reps_total:.0f} m ({gps_total:.0f} m by GPS alone).")
    for s in segs:
        k = s["last_index"] - s["first_index"] + 1
        if s["no_gps"] > 0.05 * k:
            n.append(f"{s['label']}: {s['no_gps']} of {k} records have no GPS position, so its GPS "
                     f"distance is too low.")
    jump_segs = [s for s in segs if s["gps_jumps"]]
    if len(jump_segs) > 3:
        n.append(f"{sum(s['gps_jumps'] for s in jump_segs)} impossible GPS jumps were ignored "
                 f"(in {len(jump_segs)} of {len(segs)} stretches).")
    else:
        for s in jump_segs:
            n.append(f"{s['label']}: {s['gps_jumps']} impossible GPS jump(s) were ignored.")
    if from_pauses:
        for s in segs:
            if s["label"].startswith("Rep"):
                d = distance_disagreement(s, s["label"])
                if d:
                    n.append(d)
    if rep_no != reps:
        n.append(f"The plan has {reps} reps but {rep_no} stretches last {MIN_REP_SECONDS}+ seconds. "
                 "The boundaries may need manual correction.")
    for s in segs:
        if target and s["label"].startswith("Rep") and abs(s["best_m"] - target) > DISTANCE_TOLERANCE * target:
            n.append(f"{s['label']} is about {s['best_m']:.0f} m, "
                     f"{(s['best_m'] - target) / target:+.0%} vs the planned {target} m.")
    if planned_rest:
        for s in segs:
            r = s["rest_before_s"]
            if r is not None and s["label"].startswith("Rep") and abs(r - planned_rest) > 15:
                n.append(f"The rest before {s['label']} was {mmss(r)} (planned {mmss(planned_rest)}).")
    n.extend(extra)
    if from_pauses:
        n.append("Rep boundaries come from the moments you paused the watch, so they are only as exact "
                 "as your button presses (a late press adds a few seconds to the end of a stretch).")
    else:
        n.append("Rep boundaries were found automatically from the speed signal, so they are "
                 "estimates: usually within a few seconds, less certain when your speed changed "
                 "gradually. GPS speed also lags real effort slightly at the start and end of a rep.")
    n.append("Heart rate is shown as recorded; the watch logs it only every few seconds. Average HR "
             "is pulled down by the climb at the start of a rep, so End HR (last 20 s) is the "
             "better effort marker.")
    return n


def render_report(stem, started, reps, target, planned_rest, c, segs, watch_total,
                  plan_text=None, from_pauses=True, extra_notes=()):
    rep_no = sum(1 for s in segs if s["label"].startswith("Rep"))
    plan = plan_text or (f"{reps} x {target} m" + (f", {mmss(planned_rest)} rest" if planned_rest else ""))
    notes = "".join(f"<li>{html.escape(t)}</li>" for t in
                    build_notes(segs, watch_total, reps, rep_no, target, planned_rest,
                                from_pauses, extra_notes))
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>Workout report - {html.escape(stem)}</title><style>{CSS}</style></head><body>"
            f"<h1>Workout report</h1><p class='sub'>{html.escape(stem)} &middot; {html.escape(started)}"
            f" &middot; plan: {html.escape(plan)}</p>"
            f"{cards_html(segs, reps)}"
            f"<h2>Reps</h2>{table_html(segs)}"
            f"<h2>Pace and heart rate</h2>{build_svg(c, segs)}"
            f"<p class='legend'>Blue: pace (5 s average). Red: heart rate (dots as recorded, line fills "
            f"gaps under {MAX_GAP} s). Blue shading: rep. Grey: rest between reps. Orange: ignored short stretch.</p>"
            f"<h2>How reliable is this?</h2><ul class='notes'>{notes}</ul>"
            f"<p class='legend'>Engine version {ENGINE_VERSION}</p>"
            f"</body></html>")


@cli_guard
def main():
    if len(sys.argv) not in (3, 4):
        sys.exit("Usage: py report.py data/raw/file.fit 2x1000 [rest_seconds]")
    fit_path = Path(sys.argv[1])
    reps, target = parse_plan(sys.argv[2])
    planned_rest = float(sys.argv[3]) if len(sys.argv) == 4 else None

    rows = load_records(fit_path)
    c = clean(rows)
    watch_total, laps = read_watch_summary(fit_path)
    odo = watch_odometer(c, laps) if laps else None
    segs = [describe(c, a, b, odo) for a, b in split_at_pauses(c["t"])]
    label_stretches(segs)

    out = Path("data/output")
    out.mkdir(parents=True, exist_ok=True)
    out_file = out / f"{fit_path.stem}_report.html"
    out_file.write_text(render_report(fit_path.stem, str(rows[0]["timestamp"]), reps, target,
                                      planned_rest, c, segs, watch_total), encoding="utf-8")
    print(f"Saved {out_file}")


if __name__ == "__main__":
    main()
