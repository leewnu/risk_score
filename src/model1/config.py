"""All pipeline settings in one place. Every scalar field can be overridden from the
command line, e.g.  python run_pipeline.py --window_steps 120 --epochs 60"""
from dataclasses import dataclass, field, asdict
import json


@dataclass
class Config:
    # ---- paths ----
    data_dir: str = "data/patients"      # one CSV per patient: <patient_id>.csv
    labels_path: str = "data/labels.csv"  # episode labels (see README)
    out_dir: str = "runs/exp1"

    # ---- preprocessing ----
    grid_sec: int = 5                 # resample step (seconds)
    window_steps: int = 60            # history length in steps (60 x 5 s = 5 min)
    stride_steps: int = 6             # window hop in steps (6 x 5 s = 30 s)
    max_gap_sec: int = 60             # gap in SpO2/pulse longer than this splits a segment
    slow_max_age_sec: int = 900       # slow vital older than this is treated as unknown
    min_fast_coverage: float = 0.5    # drop windows with less SpO2/pulse coverage than this
    valid_ranges: dict = field(default_factory=lambda: {
        "Spo2": (50, 100), "pulse_rate": (20, 250), "respiratory_rate": (3, 60),
        "sbp": (50, 260), "dbp": (20, 160), "temperature": (30, 43)})

    # ---- splitting (always by patient) ----
    split_mode: str = "holdout"       # holdout | cv
    val_frac: float = 0.2
    test_frac: float = 0.2            # holdout only
    cv_folds: int = 5                 # cv only
    seed: int = 42

    # ---- models ----
    models: list = field(default_factory=lambda: ["gru", "baseline"])
    hidden: int = 64
    n_layers: int = 1
    dropout: float = 0.2
    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    noise_std: float = 0.02           # gaussian noise added to scaled vitals while training

    # ---- evaluation ----
    calibrate: bool = True            # Platt scaling fitted on the validation patients
    threshold_method: str = "f1"      # f1 | youden | sensitivity
    target_sensitivity: float = 0.90  # used when threshold_method == "sensitivity"
    n_boot: int = 200                 # patient-level bootstrap resamples for 95% CIs

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @staticmethod
    def load(path):
        with open(path) as f:
            return Config(**json.load(f))
