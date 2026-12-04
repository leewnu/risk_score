from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score
from src.data.dataset import WindowDataset, fit_value_scaler, apply_scaler_to_npz
from src.models.gru import GRUClassifier
from src.utils import ensure_dir

def _metrics(y_true, probs):
    result = {"n": int(len(y_true)), "positive_rate": float(np.mean(y_true)) if len(y_true) else None}
    if len(np.unique(y_true)) > 1:
        result["auroc"] = float(roc_auc_score(y_true, probs))
        result["auprc"] = float(average_precision_score(y_true, probs))
    else:
        result["auroc"] = None
        result["auprc"] = None
    return result

def _run_epoch(model, loader, criterion, optimizer, device, train):
    model.train(train)
    losses, ys, ps = [], [], []
    for X, y, _ in loader:
        X, y = X.to(device), y.to(device)
        if train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(train):
            logits = model(X)
            loss = criterion(logits, y)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        losses.append(float(loss.item()))
        ys.extend(y.detach().cpu().numpy().tolist())
        ps.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
    return float(np.mean(losses)) if losses else float("nan"), np.asarray(ys), np.asarray(ps)

def train_model(cfg, data_cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets_dir = Path(data_cfg["datasets_dir"])
    train_path = datasets_dir / "train" / "windows.npz"
    val_path = datasets_dir / "validation" / "windows.npz"
    test_path = datasets_dir / "test" / "windows.npz"

    # Fit scaler on training patients/windows only, then transform all splits.
    scaler = fit_value_scaler(train_path, len(data_cfg["features"]))
    import joblib
    ensure_dir("metadata")
    joblib.dump(scaler, "metadata/scaler.pkl")
    for p in [train_path, val_path, test_path]:
        apply_scaler_to_npz(str(p), scaler)

    train_ds, val_ds = WindowDataset(train_path), WindowDataset(val_path)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("Train or validation dataset is empty. Check labels, follow-up, and window settings.")
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg.get("num_workers", 0))
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg.get("num_workers", 0))

    model = GRUClassifier(
        input_size=cfg["input_size"], hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"], dropout=cfg["dropout"],
        bidirectional=cfg.get("bidirectional", False)
    ).to(device)

    y_train = train_ds.y
    positives = float(y_train.sum())
    negatives = float(len(y_train) - positives)
    pos_weight = torch.tensor([negatives / max(positives, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg.get("weight_decay", 0.0))

    ensure_dir("checkpoints")
    best_score, best_epoch, patience = -1.0, -1, 0
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        train_loss, _, _ = _run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, yv, pv = _run_epoch(model, val_loader, criterion, None, device, False)
        m = _metrics(yv, pv)
        score = m["auprc"] if m["auprc"] is not None else -val_loss
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **m})
        print(f"Epoch {epoch:03d}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"AUROC={m['auroc']} AUPRC={m['auprc']}")
        if score > best_score:
            best_score, best_epoch, patience = score, epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "model_config": cfg},
                       "checkpoints/best_model.pt")
        else:
            patience += 1
            if patience >= cfg["early_stopping_patience"]:
                break

    with open("experiments/training_history.json", "w") as f:
        json.dump({"best_epoch": best_epoch, "history": history}, f, indent=2)
    return model
