"""Score a new recording with a trained model.

    python predict.py --run_dir runs/exp1 --fold 0 --model gru --csv new_patient.csv --out risk.csv

Output: one row per window (time of window end, calibrated risk, alert flag at the saved threshold).
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from config import Config
from data import Scaler, load_patient, make_windows, split_segments, step_features
from evaluate import Platt


def fmt(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--model", default="gru", choices=["gru", "baseline"])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="risk_scores.csv")
    a = ap.parse_args()

    run = Path(a.run_dir)
    cfg = Config.load(run / "config.json")
    fdir = run / f"fold{a.fold}"
    bundle = json.load(open(fdir / f"{a.model}_bundle.json"))
    scaler, platt = Scaler.from_dict(bundle["scaler"]), Platt(**bundle["platt"])

    df = load_patient(a.csv, cfg)
    Xs, tends, segs = [], [], []
    for si, seg in enumerate(split_segments(df, cfg.max_gap_sec)):
        X, _, te = make_windows(step_features(seg, cfg), seg["t"].iloc[0], cfg)
        if len(X):
            Xs.append(X); tends.append(te); segs.append(np.full(len(X), si))
    if not Xs:
        raise SystemExit("No windows could be built (recording too short or too sparse).")
    X, t_end, seg = np.concatenate(Xs), np.concatenate(tends), np.concatenate(segs)

    if a.model == "gru":
        import torch
        from train import build_model, get_device, predict_proba
        dev = get_device()
        model = build_model(cfg).to(dev)
        model.load_state_dict(torch.load(fdir / "gru.pt", map_location=dev))
        p = predict_proba(model, scaler.transform(X), dev)
    else:
        p = joblib.load(fdir / "baseline.joblib").predict_proba(X)

    risk = platt.transform(p)
    out = pd.DataFrame({"segment": seg, "window_end_s": t_end, "window_end": [fmt(t) for t in t_end],
                        "risk": risk, "alert": (risk >= bundle["threshold"]).astype(int)})
    out.to_csv(a.out, index=False)
    print(f"{len(out)} windows scored -> {a.out} (alert threshold {bundle['threshold']:.3f}, "
          f"{out.alert.mean():.1%} of windows flagged)")


if __name__ == "__main__":
    main()
