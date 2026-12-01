import pandas as pd

import numpy as np

from pathlib import Path

# Reproducible synthetic example: 10 minutes sampled at 1 Hz.

rng = np.random.default_rng(42)

n_seconds = 10 * 60

start = pd.Timestamp("2026-01-15 08:00:00")

timestamps = pd.date_range(start=start, periods=n_seconds, freq="s")

df = pd.DataFrame({

    "timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),

    "Spo2": np.nan,

    "pulse_rate": np.nan,

    "respiratory_rate": np.nan,

    "sbp": np.nan,

    "dbp": np.nan,

    "temperature": np.nan,

})

# Continuous 1 Hz values during intermittent monitor-on periods.

monitor_segments = [(0, 145), (205, 365), (430, 600)]  # start inclusive, end exclusive

for a, b in monitor_segments:

    t = np.arange(a, b)

    spo2 = 97 + 0.7 * np.sin(t / 22) + rng.normal(0, 0.35, len(t))

    pulse = 76 + 4 * np.sin(t / 18) + rng.normal(0, 1.8, len(t))

    df.loc[a:b-1, "Spo2"] = np.clip(np.rint(spo2), 90, 100).astype(int)

    df.loc[a:b-1, "pulse_rate"] = np.clip(np.rint(pulse), 45, 130).astype(int)

# Sparse EMR observations: values appear only at their recorded timestamps.

emr_observations = {

    0:   (18, 122, 78, 36.8),

    180: (17, 120, 76, 36.8),

    360: (18, 118, 74, 36.9),

    540: (19, 124, 80, 37.0),

}

for idx, (rr, sbp, dbp, temp) in emr_observations.items():

    df.loc[idx, ["respiratory_rate", "sbp", "dbp", "temperature"]] = [rr, sbp, dbp, temp]

# Keep numeric columns numeric; blanks are exported as empty CSV cells.


# Replace wall-clock timestamps with elapsed time from the start, formatted HH:MM:SS.

elapsed_seconds = range(len(df))

df["timestamp"] = [

    f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"

    for s in elapsed_seconds

]


out = Path("/Users/lee/Documents/py_proj/risk_score/data/sample_physiological_vitals.csv")

df.to_csv(out, index=False, na_rep="")

print(f"Created: {out}")

print(f"Rows: {len(df)} (10 minutes at 1 Hz)")

print("\nPreview:")

print(df.head(8).to_string(index=False))

print("\nNon-null counts:")

print(df.count().to_string())