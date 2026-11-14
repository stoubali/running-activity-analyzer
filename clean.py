"""Stage 2: clean the raw records and draw an overview graph.

Usage: py clean.py data/raw/<file>.fit
Needs: pip install pandas matplotlib
Outputs: data/output/<name>_clean.csv and data/output/<name>_overview.png
The original FIT file is only read, never changed.
"""
import sys
from pathlib import Path

import fitparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

SEMI = 180 / 2**31
MAX_GAP_S = 10  # fill gaps in GPS / heart rate only if shorter than this


def load_records(path):
    rows = []
    for m in fitparse.FitFile(str(path)).get_messages("record"):
        lat, lon = m.get_value("position_lat"), m.get_value("position_long")
        rows.append({
            "timestamp": m.get_value("timestamp"),
            "lat": lat * SEMI if lat is not None else np.nan,
            "lon": lon * SEMI if lon is not None else np.nan,
            "speed_ms": m.get_value("enhanced_speed") or m.get_value("speed"),
            "hr_raw": m.get_value("heart_rate"),
            "altitude_m": m.get_value("enhanced_altitude") or m.get_value("altitude"),
        })
    df = pd.DataFrame(rows).astype(
        {"lat": float, "lon": float, "speed_ms": float, "hr_raw": float, "altitude_m": float},
        errors="ignore",
    )
    df["t_s"] = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()
    return df


def haversine_steps(lat, lon):
    """Meters between each point and the previous one."""
    la, lo = np.radians(lat.to_numpy()), np.radians(lon.to_numpy())
    dla, dlo = np.diff(la, prepend=la[0]), np.diff(lo, prepend=lo[0])
    a = np.sin(dla / 2) ** 2 + np.cos(la) * np.cos(np.roll(la, 1)) * np.sin(dlo / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def clean(df):
    # GPS: fill only short gaps, so we never invent long stretches of movement
    df["lat"] = df["lat"].interpolate(limit=MAX_GAP_S, limit_area="inside")
    df["lon"] = df["lon"].interpolate(limit=MAX_GAP_S, limit_area="inside")
    steps = pd.Series(haversine_steps(df["lat"], df["lon"])).fillna(0)
    steps.iloc[0] = 0
    df["distance_m"] = steps.cumsum()

    # Speed: 5-second centred average to calm GPS jitter
    df["speed_smooth"] = df["speed_ms"].rolling(5, center=True, min_periods=1).mean()
    df["pace_s_km"] = np.where(df["speed_smooth"] > 0.5, 1000 / df["speed_smooth"], np.nan)

    # Heart rate: keep the raw column, add a gap-filled one + a flag
    df["hr_filled"] = df["hr_raw"].interpolate(limit=MAX_GAP_S, limit_area="inside")
    df["hr_is_filled"] = df["hr_raw"].isna() & df["hr_filled"].notna()
    return df


def mmss(x, _pos=None):
    return f"{int(x // 60)}:{int(x % 60):02d}"


def plot(df, out):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    minutes = df["t_s"] / 60

    ax1.plot(minutes, df["pace_s_km"].clip(150, 480), lw=1)
    ax1.invert_yaxis()  # faster = higher on the chart
    ax1.yaxis.set_major_formatter(FuncFormatter(mmss))
    ax1.set_ylabel("pace (min/km)")
    ax1.grid(alpha=0.3)

    ax2.plot(minutes, df["hr_filled"], lw=1, color="tab:red", label="HR (gaps <10 s filled)")
    ax2.scatter(minutes, df["hr_raw"], s=3, color="black", label="HR as recorded")
    ax2.set_ylabel("heart rate (bpm)")
    ax2.set_xlabel("time (min)")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main():
    path = Path(sys.argv[1])
    out_dir = Path("data/output")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = clean(load_records(path))
    df.to_csv(out_dir / f"{path.stem}_clean.csv", index=False)
    plot(df, out_dir / f"{path.stem}_overview.png")

    missing = df.index[df["speed_ms"].isna()]
    print(f"Distance from GPS: {df['distance_m'].iloc[-1]:.0f} m")
    print(f"Records with no speed: {len(missing)} "
          f"(first index {missing.min() if len(missing) else '-'}, "
          f"last index {missing.max() if len(missing) else '-'})")
    print(f"HR recorded: {df['hr_raw'].notna().sum()}  "
          f"filled: {df['hr_is_filled'].sum()}  "
          f"still missing: {df['hr_filled'].isna().sum()}")
    print("Saved CSV and overview PNG in data/output/")


if __name__ == "__main__":
    main()
