# GRU patient time-series project for pain level prediction

A configurable PyTorch baseline for patient-level physiological time-series data.

## Assumptions in this starter project

- One CSV per patient in `data/raw/`.
- Each CSV contains a numeric elapsed-time column (seconds) and six measurements:
  `spo2`, `pulse_rate`, `respiratory_rate`, `sbp`, `dbp`, `temperature`.
- SpO2 and pulse rate may be sampled at 1 Hz or intermittently. Other measurements may be sparse.
- The pipeline builds a 1 Hz time grid, forward-fills measurements only up to a configured maximum age, and adds observation-mask and time-since-observation features.
- Labels are generated from an event time supplied in `metadata/patient_manifest.csv`. A window is positive when the event occurs within the prediction horizon after the window end. Windows that overlap the event or lack enough follow-up are excluded.
- Patients, not windows, are split into train/validation/test.

These are defaults, not clinical ground truth. Adapt the event definition, timestamp convention, measurement columns, and labeling policy to your approved study protocol.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Input data

Place files like `patient_001.csv` in `data/raw/`.

Example:

```csv
time_delta_seconds,spo2,pulse_rate,respiratory_rate,sbp,dbp,temperature
0,98,72,,
1,98,73,,
2,97,73,,
60,,,18,120,75,36.8
```

Create `metadata/patient_manifest.csv` with at least:

```csv
patient_id,event_time_seconds
patient_001,14400
patient_002,
```

`event_time_seconds` is the event time on the same elapsed-time axis as the patient's CSV. Leave it blank for patients without an event during observed follow-up. If your event definition requires more metadata (infection, QADs, SOFA, etc.), implement it in `src/labeling/generate_labels.py`; do not treat this simple event-time example as a validated sepsis definition.

## Run

From the project root:

```bash
python main.py --stage all
```

Or run stages separately:

```bash
python main.py --stage extract
python main.py --stage preprocess
python main.py --stage split
python main.py --stage window
python main.py --stage train
python main.py --stage evaluate
```

The first run creates processed patient files, split manifests, window datasets, checkpoints, and metrics.

## Important modeling notes

- `DataLoader(shuffle=True)` shuffles windows, not timesteps. Temporal order inside each window is preserved.
- Each window is an independent GRU sequence. The GRU hidden state is initialized to zero for each forward pass; it is not carried between patients or windows.
- The default implementation pads/truncates windows to a fixed length, so batches have shape `[batch, time, features]`.
- The scaler is fitted using training patients only.
- Review class balance, patient-level leakage, censoring, label timing, false alerts per patient-day, calibration, and lead time before interpreting performance.
