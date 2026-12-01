"""End-to-end pipeline:  windows -> patient splits -> scale -> train -> calibrate ->
choose threshold on validation -> predict test -> metrics, tables, plots.

    python run_pipeline.py --data_dir data/patients --labels_path data/labels.csv --out_dir runs/exp1
    python run_pipeline.py --split_mode cv --cv_folds 5 --models gru baseline
"""
import argparse
import json
from dataclasses import fields
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from baseline import BaselineGB
from config import Config
from data import Scaler, build_dataset, summarize
from evaluate import Platt, choose_threshold, evaluate_run
from splits import make_splits


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        if f.type is bool:
            ap.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
        elif f.type is list:
            ap.add_argument(f"--{f.name}", nargs="+", default=argparse.SUPPRESS)
        elif f.type in (str, int, float):
            ap.add_argument(f"--{f.name}", type=f.type, default=argparse.SUPPRESS)
    ap.add_argument("--rebuild", action="store_true", help="ignore cached windows")
    a = vars(ap.parse_args())
    rebuild = a.pop("rebuild")
    return Config(**a), rebuild


def main():
    cfg, rebuild = parse_args()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.json")

    ds = build_dataset(cfg, rebuild)
    summarize(ds)
    splits = make_splits(ds, cfg)
    with open(out / "splits.json", "w") as f:
        json.dump(splits, f, indent=2)

    use_gru = "gru" in cfg.models
    if use_gru:
        from train import get_device, predict_proba, train_gru

    preds, histories = [], []
    for k, sp in enumerate(splits):
        print(f"\n===== fold {k}: {len(sp['train'])} train / {len(sp['val'])} val / {len(sp['test'])} test patients =====")
        fdir = out / f"fold{k}"
        fdir.mkdir(exist_ok=True)
        m_tr, m_va, m_te = (np.isin(ds["patient"], sp[s]) for s in ("train", "val", "test"))
        X_tr, y_tr = ds["X"][m_tr], ds["y"][m_tr]
        X_va, y_va = ds["X"][m_va], ds["y"][m_va]
        X_te, y_te = ds["X"][m_te], ds["y"][m_te]
        if len(np.unique(y_tr)) < 2:
            raise RuntimeError(f"fold {k}: training patients contain only one class")
        scaler = Scaler().fit(X_tr)                         # fitted on training data only

        for name in cfg.models:
            print(f"\n-- {name}")
            if name == "gru":
                model, hist, dev = train_gru(scaler.transform(X_tr), y_tr, scaler.transform(X_va), y_va, cfg, fdir)
                hist["fold"] = k
                histories.append(hist)
                p_va = predict_proba(model, scaler.transform(X_va), dev)
                p_te = predict_proba(model, scaler.transform(X_te), dev)
            elif name == "baseline":
                bl = BaselineGB(cfg.seed, cfg.grid_sec).fit(X_tr, y_tr)
                joblib.dump(bl, fdir / "baseline.joblib")
                p_va, p_te = bl.predict_proba(X_va), bl.predict_proba(X_te)
            else:
                raise ValueError(f"unknown model '{name}'")

            platt = Platt().fit(p_va, y_va) if cfg.calibrate else Platt()
            thr = choose_threshold(y_va, platt.transform(p_va), cfg.threshold_method, cfg.target_sensitivity)
            print(f"   operating threshold (chosen on validation, method={cfg.threshold_method}): {thr:.3f}")
            with open(fdir / f"{name}_bundle.json", "w") as f:
                json.dump({"model": name, "scaler": scaler.to_dict(), "platt": platt.to_dict(),
                           "threshold": thr}, f, indent=2)

            preds.append(pd.DataFrame({
                "fold": k, "model": name, "patient": ds["patient"][m_te], "episode": ds["episode"][m_te],
                "t_end": ds["t_end"][m_te], "y": y_te, "p": p_te, "p_cal": platt.transform(p_te), "thr": thr}))

    pred_df = pd.concat(preds, ignore_index=True)
    pred_df.to_csv(out / "predictions_test.csv", index=False)
    hist_df = pd.concat(histories, ignore_index=True) if histories else None
    if hist_df is not None:
        hist_df.to_csv(out / "gru_history.csv", index=False)
    evaluate_run(pred_df, cfg, out, hist_df)
    print(f"\nAll outputs written to {out.resolve()}")


if __name__ == "__main__":
    main()
