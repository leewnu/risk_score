"""Baseline: gradient boosting on hand-crafted window statistics (no memory, no deep learning).
If the GRU cannot beat this clearly, the extra complexity is not paying off."""
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from data import COLS


def window_features(X, grid_sec=5):
    """X: raw (unscaled) windows (N, W, 16) -> (N, F) feature matrix and names."""
    N, W, _ = X.shape
    vals, obs, age = X[:, :, :6], X[:, :, 6:12], X[:, :, 12:16]
    feats, names = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = (np.arange(W) * grid_sec / 60.0)[None, :, None]            # minutes
        m = ~np.isnan(vals)
        cnt = np.maximum(m.sum(1), 1)
        tm = (t * m).sum(1) / cnt
        vm = np.where(m, vals, 0).sum(1) / cnt
        num = (np.where(m, (t - tm[:, None]) * (vals - vm[:, None]), 0)).sum(1)
        den = np.maximum((np.where(m, (t - tm[:, None]) ** 2, 0)).sum(1), 1e-9)
        slope = np.where(m.sum(1) >= 2, num / den, np.nan)             # units per minute
        stats = {"mean": np.nanmean(vals, 1), "std": np.nanstd(vals, 1),
                 "min": np.nanmin(vals, 1), "max": np.nanmax(vals, 1),
                 "last": vals[:, -1, :], "slope": slope}
        for s, arr in stats.items():
            feats.append(arr)
            names += [f"{c}_{s}" for c in COLS]
        feats.append(age[:, -1, :]);  names += [f"{c}_age" for c in COLS[2:]]
        feats.append(obs[:, :, 2:].mean(1)); names += [f"{c}_obs_frac" for c in COLS[2:]]
        spo2, hr = vals[:, :, 0], vals[:, :, 1]
        extra = np.stack([np.nanmean(spo2 < 90, 1), np.nanmean(spo2 < 94, 1),
                          np.nanmean(hr > 100, 1)], axis=1)
        feats.append(extra); names += ["frac_spo2_lt90", "frac_spo2_lt94", "frac_hr_gt100"]
    return np.concatenate(feats, axis=1).astype(np.float32), names


class BaselineGB:
    def __init__(self, seed=42, grid_sec=5):
        self.grid_sec = grid_sec
        self.clf = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
            class_weight="balanced", early_stopping=False, random_state=seed)

    def fit(self, X_raw, y):
        F, self.names = window_features(X_raw, self.grid_sec)
        self.clf.fit(F, y)
        return self

    def predict_proba(self, X_raw):
        F, _ = window_features(X_raw, self.grid_sec)
        return self.clf.predict_proba(F)[:, 1]
