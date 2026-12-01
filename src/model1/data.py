"""Data preparation: CSV -> cleaned segments -> 5 s feature grid -> labelled windows.

Per-step feature vector (16 values):
    [0:6]    values  : Spo2, pulse_rate, respiratory_rate, sbp, dbp, temperature
    [6:12]   observed: 1 if that vital was actually measured in this 5 s bin
    [12:16]  age     : log-scaled time since last measurement (slow vitals only)
"""
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

FAST = ["Spo2", "pulse_rate"]
SLOW = ["respiratory_rate", "sbp", "dbp", "temperature"]
COLS = FAST + SLOW
N_FEATURES = 16
_CANON = {c.lower(): c for c in COLS}


# ---------------------------------------------------------------- time parsing
def to_seconds(s):
    """Vector of timestamps ('HH:MM:SS' strings or numeric seconds) -> float seconds."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    return pd.to_timedelta(s.astype(str).str.strip(), errors="coerce").dt.total_seconds()


def to_seconds_scalar(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip()):
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return pd.Timedelta(str(v).strip()).total_seconds()


# ---------------------------------------------------------------- loading
def load_patient(path, cfg):
    df = pd.read_csv(path)
    df = df.rename(columns={c: _CANON[c.strip().lower()] for c in df.columns
                            if c.strip().lower() in _CANON})
    tcol = next((c for c in df.columns if c.strip().lower() in ("timestamp", "time", "t")), None)
    if tcol is None:
        raise ValueError(f"{path}: no timestamp column")
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df["t"] = to_seconds(df[tcol])
    if (df["t"].diff() < 0).any():
        warnings.warn(f"{Path(path).name}: timestamps are not monotonic; sorting. "
                      "Clock times that wrap past midnight are not supported.")
    df = df.dropna(subset=["t"]).sort_values("t").drop_duplicates("t", keep="last")
    for c, (lo, hi) in cfg.valid_ranges.items():       # physiologic range check
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan
    return df[["t"] + COLS].reset_index(drop=True)


def read_labels(path):
    """labels.csv columns: patient_id, label  [, episode_id, start, end].
    start/end empty -> the label applies to the whole recording."""
    L = pd.read_csv(path, dtype=str)
    L.columns = [c.strip().lower() for c in L.columns]
    for need in ("patient_id", "label"):
        if need not in L.columns:
            raise ValueError(f"labels file needs a '{need}' column")
    for opt in ("episode_id", "start", "end"):
        if opt not in L.columns:
            L[opt] = np.nan
    L["patient_id"] = L["patient_id"].str.strip()
    L["label"] = L["label"].astype(float).astype(int)
    if not set(L["label"]).issubset({0, 1}):
        raise ValueError("labels must be 0 or 1")
    L["start_s"] = L["start"].map(to_seconds_scalar)
    L["end_s"] = L["end"].map(to_seconds_scalar)
    auto = L.groupby("patient_id").cumcount().astype(str)
    L["episode_id"] = L["episode_id"].fillna(auto).astype(str)
    return L


# ---------------------------------------------------------------- segments + grid
def split_segments(df, max_gap_sec):
    """Split a recording wherever SpO2/pulse are missing for more than max_gap_sec."""
    fast = df[df[FAST].notna().any(axis=1)]
    if fast.empty:
        return []
    brk = (fast["t"].diff() > max_gap_sec).cumsum()
    segs = []
    for _, g in fast.groupby(brk):
        t0, t1 = g["t"].iloc[0], g["t"].iloc[-1]
        segs.append(df[(df["t"] >= t0) & (df["t"] <= t1)])
    return segs


def step_features(seg, cfg):
    """Segment -> (T, 16) array on a cfg.grid_sec grid."""
    g = cfg.grid_sec
    t0 = seg["t"].iloc[0]
    T = int((seg["t"].iloc[-1] - t0) // g) + 1
    bins = ((seg["t"].to_numpy() - t0) // g).astype(int)
    vals = np.full((T, 6), np.nan, dtype=np.float32)
    obs = np.zeros((T, 6), dtype=np.float32)
    age = np.zeros((T, 4), dtype=np.float32)

    for i, c in enumerate(COLS):
        grp = pd.Series(seg[c].to_numpy()).groupby(bins)
        v = (grp.mean() if c in FAST else grp.last()).dropna()
        idx = v.index.to_numpy()
        vals[idx, i] = v.to_numpy()
        obs[idx, i] = 1.0

    ar = np.arange(T)
    cap = cfg.slow_max_age_sec / g
    for i in range(2):                                    # fast: short gaps only
        vals[:, i] = pd.Series(vals[:, i]).ffill().bfill().to_numpy()
    for j in range(4):                                    # slow: hold last value + age
        i = 2 + j
        last = np.maximum.accumulate(np.where(obs[:, i] > 0, ar, -1))
        age_steps = np.minimum(np.where(last >= 0, ar - last, cap), cap)
        filled = pd.Series(vals[:, i]).ffill().to_numpy().copy()
        filled[age_steps >= cap] = np.nan                 # never measured, or too stale
        vals[:, i] = filled
        age[:, j] = np.log1p(age_steps * g) / np.log1p(cfg.slow_max_age_sec)
    return np.concatenate([vals, obs, age], axis=1)


def make_windows(feats, t0, cfg):
    W, S, g = cfg.window_steps, cfg.stride_steps, cfg.grid_sec
    ends = np.arange(W, len(feats) + 1, S)
    if len(ends) == 0:
        return np.empty((0, W, N_FEATURES), np.float32), np.empty(0), np.empty(0)
    X = np.stack([feats[e - W:e] for e in ends])
    keep = X[:, :, 6:8].max(axis=2).mean(axis=1) >= cfg.min_fast_coverage
    t_start = t0 + (ends - W) * g
    t_end = t0 + ends * g
    return X[keep], t_start[keep], t_end[keep]


# ---------------------------------------------------------------- dataset
def _cfg_hash(cfg):
    keys = ["grid_sec", "window_steps", "stride_steps", "max_gap_sec", "slow_max_age_sec",
            "min_fast_coverage", "valid_ranges", "data_dir", "labels_path"]
    blob = json.dumps({k: getattr(cfg, k) for k in keys}, sort_keys=True, default=list)
    return hashlib.md5(blob.encode()).hexdigest()


def build_dataset(cfg, rebuild=False):
    cache = Path(cfg.out_dir) / "windows.npz"
    h = _cfg_hash(cfg)
    if cache.exists() and not rebuild:
        z = np.load(cache, allow_pickle=False)
        if str(z["cfg_hash"]) == h:
            print(f"Loaded cached windows from {cache}")
            return {k: z[k] for k in ("X", "y", "patient", "episode", "t_end", "seg")}

    files = {p.stem: p for p in Path(cfg.data_dir).glob("*.csv")}
    labels = read_labels(cfg.labels_path)
    for pid in sorted(set(files) - set(labels["patient_id"])):
        warnings.warn(f"{pid}.csv has no labels and is skipped")

    out = {k: [] for k in ("X", "y", "patient", "episode", "t_end", "seg")}
    for pid, grp in labels.groupby("patient_id"):
        if pid not in files:
            warnings.warn(f"labels given for {pid} but no {pid}.csv found")
            continue
        df = load_patient(files[pid], cfg)
        for si, seg in enumerate(split_segments(df, cfg.max_gap_sec)):
            t0 = seg["t"].iloc[0]
            X, ts, te = make_windows(step_features(seg, cfg), t0, cfg)
            if len(X) == 0:
                continue
            y = np.full(len(X), -1, dtype=int)
            ep = np.full(len(X), "", dtype=object)
            for r in grp.itertuples():
                s = -np.inf if np.isnan(r.start_s) else r.start_s
                e = np.inf if np.isnan(r.end_s) else r.end_s
                m = (ts >= s) & (te <= e) & (y < 0)     # window must lie fully inside the episode
                y[m] = r.label
                ep[m] = r.episode_id
            k = y >= 0
            out["X"].append(X[k]); out["y"].append(y[k]); out["episode"].append(ep[k])
            out["t_end"].append(te[k]); out["seg"].append(np.full(k.sum(), si))
            out["patient"].append(np.full(k.sum(), pid))
    if not out["X"]:
        raise RuntimeError("No labelled windows were produced; check paths, label times and window length.")
    ds = {k: np.concatenate(v) for k, v in out.items()}
    ds["X"] = ds["X"].astype(np.float32)
    ds["patient"] = ds["patient"].astype(str)
    ds["episode"] = ds["episode"].astype(str)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, cfg_hash=h, **ds)
    return ds


def summarize(ds):
    df = pd.DataFrame({"patient": ds["patient"], "episode": ds["episode"], "y": ds["y"]})
    pt = df.groupby("patient")["y"].agg(["size", "mean"])
    print(f"\nDataset: {len(df)} windows | {df.patient.nunique()} patients | "
          f"{df.groupby(['patient', 'episode']).ngroups} episodes | "
          f"positive windows {df.y.mean():.1%}")
    print(f"Windows per patient: median {pt['size'].median():.0f} "
          f"(min {pt['size'].min()}, max {pt['size'].max()}); "
          f"patients with any positive: {(pt['mean'] > 0).sum()}")


# ---------------------------------------------------------------- scaling
class Scaler:
    """z-scores the 6 value channels using training data only; NaN -> 0 (the mean).
    Observed flags and ages are left as they are, so the model can tell 'unknown' from 'normal'."""

    def fit(self, X):
        v = X[:, :, :6].reshape(-1, 6)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mu, sd = np.nanmean(v, 0), np.nanstd(v, 0)
        self.mu = np.nan_to_num(mu, nan=0.0)
        self.sd = np.nan_to_num(sd, nan=1.0) + 1e-6
        return self

    def transform(self, X):
        X = X.copy()
        X[:, :, :6] = np.nan_to_num((X[:, :, :6] - self.mu) / self.sd, nan=0.0)
        return X.astype(np.float32)

    def to_dict(self):
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist()}

    @staticmethod
    def from_dict(d):
        s = Scaler()
        s.mu, s.sd = np.array(d["mu"]), np.array(d["sd"])
        return s
