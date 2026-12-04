import joblib
import numpy as np
import pandas as pd
import torch
from src.models.gru import GRUClassifier

def predict_window(window, checkpoint_path="checkpoints/best_model.pt",
                   scaler_path="metadata/scaler.pkl", threshold=0.5):
    """
    window shape: [time, 18], ordered as:
      6 values, 6 observation masks, 6 log-age features.
    It must use the same preprocessing and time-grid convention as training.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt["model_config"]
    scaler = joblib.load(scaler_path)
    x = np.asarray(window, dtype=np.float32).copy()
    n = scaler["n_value_features"]
    x[:, :n] = (x[:, :n] - np.asarray(scaler["mean"])) / np.asarray(scaler["std"])
    x[:, :n] = np.where(x[:, n:2*n] > 0.5, x[:, :n], 0.0)
    model = GRUClassifier(cfg["input_size"], cfg["hidden_size"], cfg["num_layers"],
                          cfg["dropout"], cfg.get("bidirectional", False)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        logit = model(torch.from_numpy(x).unsqueeze(0).to(device))
        probability = float(torch.sigmoid(logit).item())
    return {"probability": probability, "alert": probability >= threshold}
