"""Evaluation utilities: calibration, thresholding, metrics (window + episode level),
patient-level bootstrap confidence intervals and plots."""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)


def _both(y):
    return len(np.unique(y)) == 2


def safe_auroc(y, p):
    return float(roc_auc_score(y, p)) if _both(y) else float("nan")


def safe_auprc(y, p):
    return float(average_precision_score(y, p)) if _both(y) else float("nan")


# ---------------------------------------------------------------- calibration
class Platt:
    """Logistic recalibration of a score: p' = sigmoid(a * logit(p) + b). Identity if unfitted."""

    def __init__(self, a=1.0, b=0.0):
        self.a, self.b = a, b

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def fit(self, p, y):
        if _both(y):
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p)[:, None], y)
            self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def transform(self, p):
        return 1 / (1 + np.exp(-(self.a * self._logit(p) + self.b)))

    def to_dict(self):
        return {"a": self.a, "b": self.b}


# ---------------------------------------------------------------- thresholds
def choose_threshold(y, p, method="f1", target_sens=0.9):
    """Pick the operating point on VALIDATION data only."""
    if not _both(y):
        return 0.5
    if method == "youden":
        fpr, tpr, thr = roc_curve(y, p)
        t = thr[np.argmax(tpr - fpr)]
    elif method == "sensitivity":
        fpr, tpr, thr = roc_curve(y, p)
        t = thr[np.argmax(tpr >= target_sens)]
    else:
        pr, rc, thr = precision_recall_curve(y, p)
        f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
        t = thr[np.argmax(f1)]
    return float(min(t, 1.0))


def cls_metrics(y, yhat):
    tp = int(((y == 1) & (yhat == 1)).sum()); fp = int(((y == 0) & (yhat == 1)).sum())
    tn = int(((y == 0) & (yhat == 0)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    d = lambda a, b: a / b if b else float("nan")
    sens, spec, ppv = d(tp, tp + fn), d(tn, tn + fp), d(tp, tp + fp)
    f1 = d(2 * tp, 2 * tp + fp + fn)
    return {"sensitivity": sens, "specificity": spec, "ppv": ppv, "npv": d(tn, tn + fn),
            "f1": f1, "balanced_accuracy": np.nanmean([sens, spec]), "tp": tp, "fp": fp, "tn": tn, "fn": fn}


# ---------------------------------------------------------------- bootstrap
def bootstrap_ci(df, n_boot, seed=0):
    """95% CI for AUROC/AUPRC, resampling PATIENTS (windows of one patient are correlated)."""
    rng = np.random.default_rng(seed)
    g = {k: (v.y.to_numpy(), v.p_cal.to_numpy()) for k, v in df.groupby("patient")}
    keys = list(g)
    res = {"auroc": [], "auprc": []}
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        y = np.concatenate([g[keys[i]][0] for i in pick])
        p = np.concatenate([g[keys[i]][1] for i in pick])
        if _both(y):
            res["auroc"].append(roc_auc_score(y, p))
            res["auprc"].append(average_precision_score(y, p))
    return {k: ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [np.nan, np.nan])
            for k, v in res.items()}


# ---------------------------------------------------------------- summary
def summarize_model(df, stride_sec, n_boot, seed=0):
    y, p = df.y.to_numpy(), df.p_cal.to_numpy()
    yhat = (p >= df.thr.to_numpy()).astype(int)
    out = {"n_windows": int(len(df)), "n_patients": int(df.patient.nunique()),
           "prevalence": float(y.mean()), "auroc": safe_auroc(y, p), "auprc": safe_auprc(y, p),
           "brier": float(brier_score_loss(y, p))}
    out.update(cls_metrics(y, yhat))
    neg = int((y == 0).sum())
    out["false_alarm_windows_per_neg_hour"] = out["fp"] / (neg * stride_sec / 3600) if neg else float("nan")
    ci = bootstrap_ci(df, n_boot, seed)
    out["auroc_ci95"], out["auprc_ci95"] = ci["auroc"], ci["auprc"]

    ep = (df.groupby(["patient", "episode"])
            .agg(y=("y", "first"), mean=("p_cal", "mean"), max=("p_cal", "max"), thr=("thr", "first"))
            .reset_index())
    out["episode"] = {"n_episodes": int(len(ep)), "prevalence": float(ep.y.mean()),
                      "auroc_mean_score": safe_auroc(ep.y, ep["mean"]),
                      "auprc_mean_score": safe_auprc(ep.y, ep["mean"]),
                      "auroc_max_score": safe_auroc(ep.y, ep["max"])}
    out["episode"].update({k: v for k, v in
                           cls_metrics(ep.y.to_numpy(), (ep["mean"] >= ep.thr).astype(int).to_numpy()).items()
                           if k in ("sensitivity", "specificity", "ppv")})
    return out


# ---------------------------------------------------------------- plots
def _groups(pred_df):
    return {m: g for m, g in pred_df.groupby("model")}


def plot_all(pred_df, out_dir, history=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    G = _groups(pred_df)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for m, g in G.items():
        y, p = g.y.to_numpy(), g.p_cal.to_numpy()
        if not _both(y):
            continue
        fpr, tpr, _ = roc_curve(y, p)
        pr, rc, _ = precision_recall_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{m} (AUROC {safe_auroc(y, p):.3f})")
        ax[1].plot(rc, pr, label=f"{m} (AUPRC {safe_auprc(y, p):.3f})")
        fr, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax[2].plot(mp, fr, marker="o", label=m)
    ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[0].set(title="ROC (test)", xlabel="False positive rate", ylabel="Sensitivity")
    base = pred_df.y.mean()
    ax[1].axhline(base, color="k", ls=":", lw=1); ax[1].set(title="Precision-recall (test)", xlabel="Recall", ylabel="Precision")
    ax[2].plot([0, 1], [0, 1], "k:", lw=1); ax[2].set(title="Calibration (test)", xlabel="Predicted risk", ylabel="Observed fraction positive")
    for a in ax:
        a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_dir / "curves.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, len(G), figsize=(5.5 * len(G), 3.8), squeeze=False)
    for a, (m, g) in zip(ax[0], G.items()):
        for lab, c in ((0, "tab:blue"), (1, "tab:red")):
            a.hist(g.p_cal[g.y == lab], bins=30, range=(0, 1), alpha=.55, color=c, density=True,
                   label=f"label {lab}")
        a.set(title=f"{m}: risk score by label", xlabel="Risk score"); a.legend()
    fig.tight_layout(); fig.savefig(out_dir / "score_distribution.png", dpi=130); plt.close(fig)

    for m, g in G.items():                                  # example episode risk timelines
        eps = g.groupby(["patient", "episode"]).y.first().reset_index()
        pick = pd.concat([eps[eps.y == 1].head(3), eps[eps.y == 0].head(3)])
        if pick.empty:
            continue
        fig, ax = plt.subplots(2, 3, figsize=(15, 6), sharey=True, squeeze=False)
        for a, r in zip(ax.ravel(), pick.itertuples()):
            e = g[(g.patient == r.patient) & (g.episode == r.episode)].sort_values("t_end")
            a.plot((e.t_end - e.t_end.min()) / 60, e.p_cal, color="tab:red" if r.y else "tab:blue")
            a.axhline(e.thr.iloc[0], color="k", ls="--", lw=1)
            a.set(title=f"{r.patient} / {r.episode}  (label {r.y})", xlabel="minutes into episode", ylim=(0, 1))
        for a in ax.ravel()[len(pick):]:
            a.axis("off")
        ax[0, 0].set_ylabel("risk"); ax[1, 0].set_ylabel("risk")
        fig.suptitle(f"{m}: risk over time (dashed = alert threshold)")
        fig.tight_layout(); fig.savefig(out_dir / f"timelines_{m}.png", dpi=120); plt.close(fig)

    if history is not None and len(history):
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for k, h in history.groupby("fold"):
            ax[0].plot(h.epoch, h.train_loss, label=f"train f{k}")
            ax[0].plot(h.epoch, h.val_loss, "--", label=f"val f{k}")
            ax[1].plot(h.epoch, h.val_auprc, label=f"fold {k}")
        ax[0].set(title="GRU loss", xlabel="epoch"); ax[1].set(title="GRU validation AUPRC", xlabel="epoch")
        for a in ax:
            a.legend(fontsize=7); a.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out_dir / "training_history.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------- driver
def evaluate_run(pred_df, cfg, out_dir, history=None):
    out_dir = Path(out_dir)
    stride_sec = cfg.stride_steps * cfg.grid_sec
    metrics = {m: summarize_model(g, stride_sec, cfg.n_boot, cfg.seed) for m, g in pred_df.groupby("model")}
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    rows = []
    for m, r in metrics.items():
        rows.append({"model": m, "AUROC": r["auroc"], "AUROC 95% CI": f"{r['auroc_ci95'][0]:.3f}-{r['auroc_ci95'][1]:.3f}",
                     "AUPRC": r["auprc"], "prevalence": r["prevalence"], "Brier": r["brier"],
                     "sens": r["sensitivity"], "spec": r["specificity"], "PPV": r["ppv"], "F1": r["f1"],
                     "FA/neg-hour": r["false_alarm_windows_per_neg_hour"],
                     "episode AUROC": r["episode"]["auroc_mean_score"]})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "metrics_summary.csv", index=False)
    if pred_df["fold"].nunique() > 1:
        per_fold = []
        for (m, k), g in pred_df.groupby(["model", "fold"]):
            per_fold.append({"model": m, "fold": k, "n_patients": g.patient.nunique(),
                             "AUROC": safe_auroc(g.y, g.p_cal), "AUPRC": safe_auprc(g.y, g.p_cal)})
        pd.DataFrame(per_fold).to_csv(out_dir / "metrics_per_fold.csv", index=False)
    plot_all(pred_df, out_dir, history)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        print("\n=== Test results (pooled over test patients) ===")
        print(table.round(3).to_string(index=False))
    return metrics
