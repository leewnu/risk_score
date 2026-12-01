# Vitals risk-score pipeline

Predicts a 0-1 risk score from six vitals (SpO2, pulse rate, respiratory rate, SBP, DBP, temperature)
using a GRU (memory via hidden state), compared against a gradient-boosting baseline.

## 1. Data format

**`data/patients/<patient_id>.csv`** (one file per patient)

| column | notes |
|---|---|
| `timestamp` | `HH:MM:SS` or numeric seconds, increasing within the file |
| `Spo2`, `pulse_rate` | 1 Hz, rows may be missing (non-continuous recording) |
| `respiratory_rate`, `sbp`, `dbp`, `temperature` | sparse, blank when not measured |

**`data/labels.csv`** (one row per labelled episode)

| column | notes |
|---|---|
| `patient_id` | must match the CSV file name (without `.csv`) |
| `label` | 0 or 1 |
| `episode_id` | optional, auto-numbered per patient if absent |
| `start`, `end` | optional, same time format as the CSVs. Leave empty to label the whole recording |

A window gets its episode's label only if the window lies **fully inside** the episode.
Windows outside every labelled episode are dropped.

## 2. Quick start

```bash
pip install -r requirements.txt
python make_synthetic_data.py --n_patients 40 --out data        # optional: fake data to try it out
python run_pipeline.py --data_dir data/patients --labels_path data/labels.csv --out_dir runs/exp1
python run_pipeline.py --split_mode cv --cv_folds 5 --out_dir runs/cv   # cross-validation by patient
python predict.py --run_dir runs/exp1 --fold 0 --model gru --csv some_patient.csv --out risk.csv
```
Any field in `config.py` can be set as a flag (`--window_steps 120 --hidden 128 --epochs 60`).
`--models baseline` skips the GRU (no PyTorch needed).

## 3. What the pipeline does

1. **Clean**: values outside physiologic ranges become missing.
2. **Segment**: a gap of more than 60 s in SpO2/pulse starts a new segment; windows never span a gap.
3. **Grid**: 5 s steps. SpO2/pulse are averaged per step. Slow vitals are held at their last value and
   go to "unknown" after 15 min. Each step has 16 inputs: 6 values, 6 observed flags, 4 time-since-measured.
4. **Window**: 5 min of history (60 steps), hop 30 s. Windows with under 50% SpO2/pulse coverage are dropped.
5. **Split by patient** (holdout 60/20/20 or stratified K-fold). Scaling is fitted on training patients only.
6. **Train** the GRU (weighted BCE, AdamW, early stopping on validation AUPRC) and the baseline.
7. **Calibrate** (Platt scaling) and **choose the alert threshold** on validation patients only.
8. **Test**: metrics on held-out patients only.

## 4. Outputs (in `out_dir`)

| file | content |
|---|---|
| `metrics_summary.csv`, `metrics.json` | AUROC/AUPRC with patient-bootstrap 95% CI, Brier, sensitivity, specificity, PPV, F1, false alarms per negative hour, episode-level metrics |
| `metrics_per_fold.csv` | per-fold AUROC/AUPRC (cv mode) |
| `predictions_test.csv` | every test window: patient, episode, time, label, raw and calibrated risk |
| `curves.png` | ROC, precision-recall, calibration |
| `score_distribution.png`, `timelines_<model>.png` | risk by label; risk over time in example episodes |
| `training_history.png`, `gru_history.csv` | GRU loss and validation AUPRC per epoch |
| `foldK/` | saved model, scaler, calibrator and threshold per fold |

## 5. Reading the results

- Judge the GRU against the baseline. If it does not clearly beat it, use the baseline.
- Window-level and episode-level numbers differ: windows early in a positive episode may look normal,
  so window AUROC is usually lower than episode AUROC.
- Report the confidence intervals. With few patients they are wide, and they matter more than the point estimate.
- The threshold is picked on validation data (default: best F1). Change it with `--threshold_method sensitivity
  --target_sensitivity 0.9` if missing events costs more than false alarms.
- Overlapping windows are correlated, so false-alarm rates are approximate.

## 6. Known limits

- Episode-level labels mean every window in a positive episode is labelled 1, including early quiet stretches.
  If you can mark an onset time, labelling only the period before onset will give a cleaner target.
- Timestamps that wrap past midnight are not handled.
- The pipeline was tested on synthetic data. The GRU code path was not executed in the environment it was written in
  (no PyTorch), so run a short `--epochs 2` check first.
- Not a validated medical device. Do not use it for clinical decisions without prospective validation.
