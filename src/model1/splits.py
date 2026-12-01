"""Patient-level splits. No patient ever appears in more than one of train/val/test."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split


def _split(ids, strat, frac, seed):
    """train_test_split that falls back to unstratified if a class is too small."""
    try:
        return train_test_split(ids, test_size=frac, stratify=strat, random_state=seed)
    except ValueError:
        return train_test_split(ids, test_size=frac, random_state=seed)


def make_splits(ds, cfg):
    pt = (pd.DataFrame({"patient": ds["patient"], "y": ds["y"]})
          .groupby("patient")["y"].max().reset_index())      # stratify on "has any positive window"
    ids, strat = pt["patient"].to_numpy(), pt["y"].to_numpy()
    if len(ids) < 5:
        raise ValueError(f"Only {len(ids)} patients: need at least 5 for train/val/test splits.")
    lookup = dict(zip(ids, strat))

    splits = []
    if cfg.split_mode == "holdout":
        trval, test = _split(ids, strat, cfg.test_frac, cfg.seed)
        tr, va = _split(trval, [lookup[i] for i in trval], cfg.val_frac / (1 - cfg.test_frac), cfg.seed)
        splits.append({"train": list(tr), "val": list(va), "test": list(test)})
    elif cfg.split_mode == "cv":
        k = min(cfg.cv_folds, len(ids))
        counts = np.bincount(strat)
        if len(counts) == 2 and counts.min() >= k:
            folds = StratifiedKFold(k, shuffle=True, random_state=cfg.seed).split(ids, strat)
        else:
            folds = KFold(k, shuffle=True, random_state=cfg.seed).split(ids)
        for tr_idx, te_idx in folds:
            rest = ids[tr_idx]
            tr, va = _split(rest, [lookup[i] for i in rest], cfg.val_frac, cfg.seed)
            splits.append({"train": list(tr), "val": list(va), "test": list(ids[te_idx])})
    else:
        raise ValueError("split_mode must be 'holdout' or 'cv'")
    return splits
