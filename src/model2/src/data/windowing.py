from pathlib import Path
import numpy as np
import pandas as pd
from src.labeling.generate_labels import make_window_label
from src.utils import ensure_dir

def build_patient_windows(processed_path, patient_id, event_time, cfg, split):
    df = pd.read_csv(processed_path)
    features = cfg["features"]
    value_cols = features
    mask_cols = [f"{f}__mask" for f in features]
    age_cols = [f"{f}__age" for f in features]
    # Missing values remain NaN until after scaling; masks and ages retain missingness information.
    values = df[value_cols].to_numpy(dtype=np.float32)
    masks = df[mask_cols].to_numpy(dtype=np.float32)
    ages = np.log1p(df[age_cols].to_numpy(dtype=np.float32))
    x = np.concatenate([values, masks, ages], axis=1)

    times = df["time_seconds"].to_numpy(dtype=np.float64)
    window_n = int(round(cfg["window_seconds"] * cfg["sampling_rate_hz"]))
    stride_n = max(1, int(round(cfg["stride_seconds"] * cfg["sampling_rate_hz"])))
    if len(df) < window_n:
        return []
    patient_end = float(times[-1])
    rows = []
    for start_idx in range(0, len(df) - window_n + 1, stride_n):
        end_idx = start_idx + window_n
        start_time = float(times[start_idx])
        end_time = float(times[end_idx - 1])
        y = make_window_label(start_time, end_time, event_time, patient_end, cfg)
        if y is None:
            continue
        window = x[start_idx:end_idx].copy()
        # NaN values are temporarily replaced with zero; scaler is fitted on observed training values.
        window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)
        rows.append({
            "x": window,
            "y": np.float32(y),
            "patient_id": patient_id,
            "window_start": start_time,
            "window_end": end_time,
            "split": split
        })
    return rows

def create_window_datasets(processed_dir, split_manifest_path, patient_manifest_path,
                           datasets_dir, cfg):
    splits = pd.read_csv(split_manifest_path).set_index("patient_id")
    manifest = pd.read_csv(patient_manifest_path) if Path(patient_manifest_path).exists() else pd.DataFrame()
    if not manifest.empty and "event_time_seconds" in manifest.columns:
        event_map = manifest.drop_duplicates("patient_id").set_index("patient_id")["event_time_seconds"].to_dict()
    else:
        event_map = {}
    output = {}
    for split in ["train", "validation", "test"]:
        windows = []
        for pid, row in splits[splits["split"] == split].iterrows():
            p = Path(processed_dir) / f"{pid}.csv"
            if not p.exists():
                continue
            ev = event_map.get(pid, np.nan)
            event_time = float(ev) if pd.notna(ev) else None
            windows.extend(build_patient_windows(p, pid, event_time, cfg, split))
        outdir = Path(datasets_dir) / split
        ensure_dir(outdir)
        if windows:
            X = np.stack([w["x"] for w in windows]).astype(np.float32)
            y = np.asarray([w["y"] for w in windows], dtype=np.float32)
            patient_ids = np.asarray([w["patient_id"] for w in windows], dtype=str)
            starts = np.asarray([w["window_start"] for w in windows], dtype=np.float64)
            ends = np.asarray([w["window_end"] for w in windows], dtype=np.float64)
        else:
            n_features = len(cfg["features"]) * 3
            X = np.empty((0, int(cfg["window_seconds"] * cfg["sampling_rate_hz"]), n_features), dtype=np.float32)
            y = np.empty((0,), dtype=np.float32)
            patient_ids = np.asarray([], dtype=str)
            starts = ends = np.asarray([], dtype=np.float64)
        np.savez_compressed(outdir / "windows.npz", X=X, y=y, patient_ids=patient_ids, starts=starts, ends=ends)
        output[split] = {"n_windows": int(len(y)), "positive_windows": int(y.sum()) if len(y) else 0}
    return output
