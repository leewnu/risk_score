from pathlib import Path
import numpy as np
import pandas as pd
from src.utils import ensure_dir

def preprocess_patient(csv_path, output_path, time_column, features, sampling_rate_hz,
                       max_forward_fill_seconds, max_time_since_seconds):
    df = pd.read_csv(csv_path)
    colmap = {str(c).strip().lower(): c for c in df.columns}
    time_col = colmap[time_column.lower()]
    t = pd.to_numeric(df[time_col], errors="coerce")
    data = pd.DataFrame({"time_seconds": t})
    for f in features:
        data[f] = pd.to_numeric(df[colmap[f.lower()]], errors="coerce")
    data = data.dropna(subset=["time_seconds"]).sort_values("time_seconds")
    # Collapse duplicate timestamps using the last non-null measurement at that timestamp.
    data = data.groupby("time_seconds", as_index=False).last()
    if data.empty:
        raise ValueError(f"No valid observations in {csv_path}")

    step = 1.0 / float(sampling_rate_hz)
    start, end = float(data.time_seconds.min()), float(data.time_seconds.max())
    grid = np.arange(start, end + step * 0.5, step)
    out = pd.DataFrame({"time_seconds": grid})
    for f in features:
        s = data.set_index("time_seconds")[f].reindex(grid)
        observed = s.notna().astype(np.float32)
        max_age = float(max_forward_fill_seconds.get(f, 0))
        filled = s.ffill()
        # Age is measured from the last actual observation, not from a filled value.
        obs_times = pd.Series(np.where(observed.to_numpy() == 1, grid, np.nan), index=grid).ffill()
        age = pd.Series(grid, index=grid) - obs_times
        valid = age <= max_age
        filled = filled.where(valid)
        out[f] = filled
        out[f"{f}__mask"] = observed
        out[f"{f}__age"] = age.fillna(max_time_since_seconds).clip(0, max_time_since_seconds)

    ensure_dir(Path(output_path).parent)
    out.to_csv(output_path, index=False)
    return out

def preprocess_all(raw_dir, processed_dir, cfg):
    results = []
    for path in sorted(Path(raw_dir).glob("*.csv")):
        pid = path.stem
        output = Path(processed_dir) / f"{pid}.csv"
        try:
            preprocess_patient(
                path, output, cfg["time_column"], cfg["features"],
                cfg["sampling_rate_hz"], cfg["max_forward_fill_seconds"],
                cfg["max_time_since_seconds"]
            )
            results.append({"patient_id": pid, "processed_path": str(output), "status": "ok"})
        except Exception as exc:
            results.append({"patient_id": pid, "processed_path": "", "status": "error", "error": str(exc)})
    return results
