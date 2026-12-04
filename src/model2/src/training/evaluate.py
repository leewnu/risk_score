from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
                             precision_score, recall_score, brier_score_loss)
from src.data.dataset import WindowDataset
from src.models.gru import GRUClassifier
from src.utils import ensure_dir

def evaluate(cfg, data_cfg, split="test", threshold=0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(data_cfg["datasets_dir"]) / split / "windows.npz"
    ds = WindowDataset(path)
    if len(ds) == 0:
        raise RuntimeError(f"{split} dataset is empty")
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False)
    ckpt = torch.load("checkpoints/best_model.pt", map_location=device)
    model_cfg = ckpt.get("model_config", cfg)
    model = GRUClassifier(
        input_size=model_cfg["input_size"], hidden_size=model_cfg["hidden_size"],
        num_layers=model_cfg["num_layers"], dropout=model_cfg["dropout"],
        bidirectional=model_cfg.get("bidirectional", False)
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    probs, ys, pids = [], [], []
    with torch.no_grad():
        for X, y, patient_ids in loader:
            logits = model(X.to(device))
            probs.extend(torch.sigmoid(logits).cpu().numpy())
            ys.extend(y.numpy())
            pids.extend(patient_ids)
    y, p = np.asarray(ys), np.asarray(probs)
    pred = (p >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    metrics = {
        "split": split, "threshold": threshold, "n_windows": int(len(y)),
        "positive_rate": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else None,
        "precision_ppv": float(precision_score(y, pred, zero_division=0)),
        "sensitivity_recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(cm[0,0] / max(cm[0,0] + cm[0,1], 1)),
        "brier_score": float(brier_score_loss(y, p)),
        "confusion_matrix_tn_fp_fn_tp": cm.tolist(),
        "n_patients": int(len(set(pids)))
    }
    ensure_dir("experiments")
    with open(f"experiments/{split}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics
