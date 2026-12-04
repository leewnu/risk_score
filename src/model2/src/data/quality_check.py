from pathlib import Path
import pandas as pd
import numpy as np

def quality_check_file(path, time_column, features):
    df = pd.read_csv(path)
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    if time_column.lower() not in lower_map:
        raise ValueError(f"{path}: missing time column '{time_column}'")
    time_col = lower_map[time_column.lower()]
    missing = [f for f in features if f.lower() not in lower_map]
    if missing:
        raise ValueError(f"{path}: missing feature columns: {missing}")
    t = pd.to_numeric(df[time_col], errors="coerce")
    if t.isna().any():
        raise ValueError(f"{path}: non-numeric/missing timestamps found")
    if (t.diff().dropna() < 0).any():
        raise ValueError(f"{path}: timestamps are not non-decreasing")
    return {
        "patient_id": Path(path).stem,
        "n_rows": int(len(df)),
        "duplicate_timestamps": int(t.duplicated().sum()),
        "start_seconds": float(t.min()) if len(t) else None,
        "end_seconds": float(t.max()) if len(t) else None,
        "missing_fraction": {
            f: float(pd.to_numeric(df[lower_map[f.lower()]], errors="coerce").isna().mean())
            for f in features
        }
    }

def run_quality_checks(raw_dir, time_column, features, output_path):
    rows, errors = [], []
    for path in sorted(Path(raw_dir).glob("*.csv")):
        try:
            rows.append(quality_check_file(path, time_column, features))
        except Exception as exc:
            errors.append({"file": str(path), "error": str(exc)})
    pd.json_normalize(rows).to_csv(output_path, index=False)
    if errors:
        pd.DataFrame(errors).to_csv(str(output_path).replace(".csv", "_errors.csv"), index=False)
    return rows, errors
