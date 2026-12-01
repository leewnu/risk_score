"""
Risk-score model for physiological vitals (SpO2, pulse, RR, SBP, DBP, Temp).

Design:
  1. Split each recording into continuous segments at gaps.
  2. Resample to a 5 s grid. Fast vitals (SpO2, pulse) are averaged;
     slow vitals (RR, SBP, DBP, Temp) are forward-filled, with an
     "observed" mask and "time since last measurement" as extra inputs.
  3. Sliding windows (default 5 min, stride 30 s). Label = 1 if the event
     onset falls within the next HORIZON seconds, else 0.
  4. GRU (memory via hidden state) -> sigmoid = risk score.
  5. Split by patient/recording, never by window.

NOTE: written for the sample file's layout (HH:MM:SS timestamps, one
recording per CSV). Adjust load_recording() if you have dates / patient IDs.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

FAST = ["Spo2", "pulse_rate"]
SLOW = ["respiratory_rate", "sbp", "dbp", "temperature"]
COLS = FAST + SLOW
GRID = 5            # seconds per step after resampling
WINDOW = 60         # steps -> 5 min of history
STRIDE = 6          # steps -> 30 s between windows
HORIZON = 600       # seconds: "will onset occur in the next 10 min?"
MAX_GAP = 60        # seconds: larger gap in SpO2/pulse starts a new segment
SLOW_MAX_AGE = 900  # seconds: slow vital older than this is considered stale


def load_recording(path):
    df = pd.read_csv(path)
    df["t"] = pd.to_timedelta(df["timestamp"]).dt.total_seconds()
    return df.sort_values("t").reset_index(drop=True)


def split_segments(df):
    """Break at gaps in the 1 Hz channels."""
    has_fast = df[FAST].notna().any(axis=1)
    d = df[has_fast].copy()
    seg_id = (d["t"].diff() > MAX_GAP).cumsum()
    return [g for _, g in d.groupby(seg_id)]


def build_step_features(seg_full, t0, t1):
    """Return (T, 16) feature array on a GRID-second grid between t0 and t1."""
    grid = np.arange(t0, t1, GRID)
    out = np.zeros((len(grid), 16), dtype=np.float32)
    bins = ((seg_full["t"] - t0) // GRID).astype(int)
    for i, c in enumerate(COLS):
        s = seg_full[c]
        if c in FAST:
            v = s.groupby(bins).mean().reindex(range(len(grid)))
            obs = v.notna().to_numpy()
            v = v.ffill().bfill()
            out[:, i] = v.to_numpy()
            out[:, 6 + i] = obs
        else:
            v = s.groupby(bins).last().reindex(range(len(grid)))
            obs = v.notna().to_numpy()
            v = v.ffill()
            out[:, i] = v.fillna(np.nan).to_numpy()
            out[:, 6 + i] = obs
            # time since last measurement (seconds), capped
            last = np.where(obs, np.arange(len(grid)), -1)
            last = np.maximum.accumulate(last)
            age = np.where(last >= 0, (np.arange(len(grid)) - last) * GRID, SLOW_MAX_AGE)
            out[:, 12 + (i - 2)] = np.log1p(np.minimum(age, SLOW_MAX_AGE)) / np.log1p(SLOW_MAX_AGE)
    return out


def make_windows(df, onset_sec):
    """Yield (X, y) windows for one recording. onset_sec may be None (no event)."""
    Xs, ys = [], []
    for seg in split_segments(df):
        t0, t1 = seg["t"].min(), seg["t"].max() + 1
        seg_full = df[(df["t"] >= t0) & (df["t"] < t1)]
        feats = build_step_features(seg_full, t0, t1)
        for end in range(WINDOW, len(feats) + 1, STRIDE):
            t_end = t0 + end * GRID
            if onset_sec is not None and t_end > onset_sec:
                continue  # drop windows after onset (prevents leakage)
            w = feats[end - WINDOW:end]
            Xs.append(w)
            y = int(onset_sec is not None and t_end <= onset_sec < t_end + HORIZON)
            ys.append(y)
    return Xs, ys


def fit_scaler(X):
    vals = X[:, :, :6].reshape(-1, 6)
    return np.nanmean(vals, 0), np.nanstd(vals, 0) + 1e-6


def apply_scaler(X, mu, sd):
    X = X.copy()
    X[:, :, :6] = (X[:, :, :6] - mu) / sd
    return np.nan_to_num(X, nan=0.0)  # unseen slow vital -> 0 (mean); mask/age tell the model


class RiskGRU(nn.Module):
    def __init__(self, n_in=16, hidden=64, layers=1, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, 32), nn.ReLU())
        self.gru = nn.GRU(32, hidden, layers, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 32),
                                  nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, h=None):
        z, h = self.gru(self.inp(x), h)   # pass h back in for streaming/stateful use
        return self.head(z[:, -1]).squeeze(-1), h


def train(model, Xtr, ytr, Xva, yva, epochs=30, lr=1e-3, bs=64):
    pos_w = torch.tensor((len(ytr) - ytr.sum()) / max(ytr.sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            logit, _ = model(Xtr_t[idx])
            loss = loss_fn(logit, ytr_t[idx])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        p = predict(model, Xva)
        score = average_precision_score(yva, p) if yva.sum() else 0
        if score > best:
            best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep+1:02d}  val AUPRC {score:.3f}")
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, X):
    model.eval()
    logit, _ = model(torch.tensor(X))
    return torch.sigmoid(logit).numpy()


if __name__ == "__main__":
    # recordings = [(csv_path, onset_seconds_or_None), ...]  one per patient/episode
    recordings = [("sample_physiological_vitals.csv", None)]  # <- fill in

    data = []
    for path, onset in recordings:
        X, y = make_windows(load_recording(path), onset)
        if len(X):
            data.append((np.stack(X), np.array(y)))

    # Split BY RECORDING (patient), not by window.
    n = len(data)
    tr, va, te = data[: int(.6 * n) or 1], data[int(.6 * n): int(.8 * n)], data[int(.8 * n):]
    cat = lambda ds: (np.concatenate([d[0] for d in ds]), np.concatenate([d[1] for d in ds]))
    Xtr, ytr = cat(tr)
    mu, sd = fit_scaler(Xtr)
    Xtr = apply_scaler(Xtr, mu, sd)
    if va and te:
        Xva, yva = cat(va); Xte, yte = cat(te)
        Xva, Xte = apply_scaler(Xva, mu, sd), apply_scaler(Xte, mu, sd)
        model = train(RiskGRU(), Xtr, ytr, Xva, yva)
        p = predict(model, Xte)
        print("Test AUROC", roc_auc_score(yte, p), "AUPRC", average_precision_score(yte, p))
    else:
        print(f"Built {len(Xtr)} windows, {int(ytr.sum())} positive. Add more recordings to train.")