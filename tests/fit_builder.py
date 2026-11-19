"""Synthetic test data: dict rows (as returned by clean_lite.load_records) and tiny FIT files.

Nothing here touches real workouts. FIT files are written with the dev-only 'fit-tool' package.
"""
import datetime as dt
import hashlib
import math

T0 = dt.datetime(2026, 11, 11, 6, 0, 0)
M_PER_DEG_LAT = 2 * math.pi * 6371000 / 360  # matches clean_lite.haversine (R = 6371000)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _val(spec, i):
    return spec(i) if callable(spec) else spec


def make_rows(n, speed=3.0, hr=150, t=lambda i: i, gps=True, no_gps=()):
    """n record dicts. Moves due north at `speed` m/s so GPS distance is predictable.
    speed/hr may be a constant or a function of the index (return None for 'missing')."""
    rows, lat = [], 33.5
    for i in range(n):
        s = _val(speed, i)
        if i > 0:
            lat += (s or 0.0) * (t(i) - t(i - 1)) / M_PER_DEG_LAT
        has_gps = gps and i not in no_gps
        rows.append({"timestamp": T0 + dt.timedelta(seconds=t(i)),
                     "lat": lat if has_gps else None, "lon": -7.6 if has_gps else None,
                     "speed": s, "hr_raw": _val(hr, i), "alt": 10.0})
    return rows


def square_wave(work=60, rest=60, fast=4.0, slow=1.0, offset=0, warm=1.5):
    """Speed function: `warm` m/s before `offset`, then work/rest cycles starting with work."""
    def f(i):
        if i < offset:
            return warm
        return fast if (i - offset) % (work + rest) < work else slow
    return f


def build_fit(path, n, speed=3.0, hr=150, pauses=(), laps=(), no_gps=(), session=True):
    """Write a small valid FIT file. pauses = [(record_index, seconds_skipped), ...]."""
    from fit_tool.fit_file_builder import FitFileBuilder
    from fit_tool.profile.messages.file_id_message import FileIdMessage
    from fit_tool.profile.messages.lap_message import LapMessage
    from fit_tool.profile.messages.record_message import RecordMessage
    from fit_tool.profile.messages.session_message import SessionMessage
    from fit_tool.profile.profile_type import FileType, Manufacturer

    t0 = int(dt.datetime(2026, 11, 11, 6, tzinfo=dt.timezone.utc).timestamp() * 1000)
    b = FitFileBuilder(auto_define=True, min_string_size=50)
    f = FileIdMessage()
    f.type, f.manufacturer, f.product = FileType.ACTIVITY, Manufacturer.DEVELOPMENT.value, 0
    f.time_created, f.serial_number = t0, 1
    b.add(f)
    skipped, lat, last_ts, total_d = {p[0]: p[1] for p in pauses}, 33.5, t0, 0.0
    off = 0
    for i in range(n):
        off += skipped.get(i, 0) * 1000
        s, h = _val(speed, i), _val(hr, i)
        r = RecordMessage()
        r.timestamp = last_ts = t0 + i * 1000 + off
        if i > 0:
            lat += (s or 0.0) / M_PER_DEG_LAT
            total_d += s or 0.0
        if i not in no_gps:
            r.position_lat, r.position_long = lat, -7.6
        if h is not None:
            r.heart_rate = h
        if s is not None:
            r.enhanced_speed = s
        r.enhanced_altitude = 10.0
        b.add(r)
    for timer, dist in laps:
        lap = LapMessage()
        lap.timestamp, lap.start_time = last_ts, t0
        lap.total_timer_time, lap.total_distance = float(timer), float(dist)
        b.add(lap)
    if session:
        s_ = SessionMessage()
        s_.timestamp, s_.start_time = last_ts, t0
        s_.total_timer_time = float(sum(x[0] for x in laps) or n)
        s_.total_distance = float(sum(x[1] for x in laps) or total_d)
        b.add(s_)
    b.build().to_file(str(path))
    return path
