import numpy as np
import torch
from torch.utils.data import Dataset

class WindowDataset(Dataset):
    def __init__(self, npz_path):
        data = np.load(npz_path, allow_pickle=False)
        self.X = data["X"].astype(np.float32)
        self.y = data["y"].astype(np.float32)
        self.patient_ids = data["patient_ids"]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.tensor(self.y[idx]), str(self.patient_ids[idx])

def fit_value_scaler(train_npz, n_value_features):
    """
    Fits per-feature mean/std using nonzero-observed values only.
    The first n_value_features channels are the raw measurement channels.
    Missing values were encoded as zero, so use the corresponding mask channels.
    """
    data = np.load(train_npz, allow_pickle=False)
    X = data["X"]
    means, stds = [], []
    for i in range(n_value_features):
        mask = X[:, :, n_value_features + i] > 0.5
        vals = X[:, :, i][mask]
        if vals.size == 0:
            means.append(0.0)
            stds.append(1.0)
        else:
            means.append(float(vals.mean()))
            s = float(vals.std())
            stds.append(s if s > 1e-6 else 1.0)
    return {"mean": means, "std": stds, "n_value_features": n_value_features}

def apply_scaler_to_npz(npz_path, scaler, output_path=None):
    data = np.load(npz_path, allow_pickle=False)
    X = data["X"].copy()
    n = scaler["n_value_features"]
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    X[:, :, :n] = (X[:, :, :n] - mean) / std
    # Missing values have mask=0; set their normalized value to 0.
    masks = X[:, :, n:2*n]
    X[:, :, :n] = np.where(masks > 0.5, X[:, :, :n], 0.0)
    out = output_path or npz_path
    np.savez_compressed(out, X=X, y=data["y"], patient_ids=data["patient_ids"],
                        starts=data["starts"], ends=data["ends"])
