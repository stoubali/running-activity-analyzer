"""Diagnostic: py inspect_fit.py data/raw/<file>.fit"""
import math
import sys
from collections import Counter

import fitparse

f = fitparse.FitFile(sys.argv[1])
records = list(f.get_messages("record"))

# 1. Every field (including developer fields) of two sample records
for idx in (0, len(records) // 2):
    print(f"\n--- record #{idx}: all fields ---")
    for field in records[idx].fields:
        print(f"  {field.name} = {field.value} {field.units or ''}")

# 2. Time spacing between records
stamps = [r.get_value("timestamp") for r in records]
gaps = Counter((b - a).total_seconds() for a, b in zip(stamps, stamps[1:]))
print("\nSeconds between records (gap: how often):", dict(gaps.most_common(5)))

# 3. Where is heart rate present / missing? (runs of consecutive records)
runs, current, start = [], None, 0
for i, r in enumerate(records):
    has = r.get_value("heart_rate") is not None
    if has != current:
        if current is not None:
            runs.append((("HR" if current else "no HR"), start, i - 1))
        current, start = has, i
runs.append((("HR" if current else "no HR"), start, len(records) - 1))
print(f"\nHeart-rate runs ({len(runs)} total), first 12:")
for kind, a, b in runs[:12]:
    print(f"  {kind:6} records {a}-{b}")

# 4. Distance computed from GPS vs. integrated from speed
def haversine(lat1, lon1, lat2, lon2):
    r = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))

k = 180 / 2**31
pts = [(r.get_value("position_lat"), r.get_value("position_long")) for r in records]
pts = [(la * k, lo * k) for la, lo in pts if la is not None and lo is not None]
gps_dist = sum(haversine(*a, *b) for a, b in zip(pts, pts[1:]))
speeds = [r.get_value("enhanced_speed") or r.get_value("speed") or 0 for r in records]
print(f"\nDistance from GPS points:       {gps_dist:.0f} m")
print(f"Distance from integrating speed: {sum(speeds):.0f} m  (1 record = 1 s)")
print("Session says:                    7850 m")

# 5. Pause/start/stop events
print("\nEvents:")
for e in f.get_messages("event"):
    print(f"  {e.get_value('timestamp')}  {e.get_value('event')} / {e.get_value('event_type')}")
