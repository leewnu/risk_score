"""GRU training: weighted BCE, AdamW, LR schedule, early stopping on validation AUPRC."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from evaluate import safe_auprc
from model import RiskGRU


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(cfg, n_in=16):
    return RiskGRU(n_in, cfg.hidden, cfg.n_layers, cfg.dropout)


@torch.no_grad()
def predict_proba(model, X, device, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).float().to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train_gru(Xtr, ytr, Xva, yva, cfg, save_dir):
    set_seed(cfg.seed)
    dev = get_device()
    print(f"  training GRU on {dev} | train windows {len(Xtr)} ({ytr.mean():.1%} positive)")
    model = build_model(cfg, Xtr.shape[2]).to(dev)

    n_pos = max(int(ytr.sum()), 1)
    n_neg = max(len(ytr) - int(ytr.sum()), 1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos, device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr).float(), torch.from_numpy(ytr).float()),
                        batch_size=cfg.batch_size, shuffle=True)

    best, best_state, bad, hist = -np.inf, None, 0, []
    for ep in range(1, cfg.epochs + 1):
        model.train()
        tot = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            if cfg.noise_std > 0:
                xb = xb.clone()
                xb[:, :, :6] += torch.randn_like(xb[:, :, :6]) * cfg.noise_std
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(xb)

        pv = predict_proba(model, Xva, dev)
        pc = np.clip(pv, 1e-6, 1 - 1e-6)
        vloss = float(-np.mean(yva * np.log(pc) + (1 - yva) * np.log(1 - pc)))
        auprc = safe_auprc(yva, pv)
        score = auprc if not np.isnan(auprc) else -vloss
        sched.step(score)
        hist.append({"epoch": ep, "train_loss": tot / len(Xtr), "val_loss": vloss, "val_auprc": auprc})
        print(f"  epoch {ep:02d}  train {tot / len(Xtr):.4f}  val loss {vloss:.4f}  val AUPRC {auprc:.3f}")
        if score > best + 1e-4:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"  early stop at epoch {ep}")
                break

    model.load_state_dict(best_state)
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    torch.save(best_state, Path(save_dir) / "gru.pt")
    return model, pd.DataFrame(hist), dev
