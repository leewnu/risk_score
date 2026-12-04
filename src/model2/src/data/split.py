from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils import ensure_dir

def create_patient_splits(processed_dir, event_manifest_path, output_dir,
                          train_fraction=0.70, validation_fraction=0.15,
                          test_fraction=0.15, random_seed=42):
    if abs(train_fraction + validation_fraction + test_fraction - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1.")
    processed_ids = {p.stem for p in Path(processed_dir).glob("*.csv")}
    if Path(event_manifest_path).exists():
        events = pd.read_csv(event_manifest_path)
    else:
        events = pd.DataFrame(columns=["patient_id", "event_time_seconds"])
    if "patient_id" not in events.columns:
        raise ValueError("Patient manifest must contain patient_id.")
    if "event_time_seconds" not in events.columns:
        events["event_time_seconds"] = float("nan")
    events["patient_id"] = events["patient_id"].astype(str)
    events = events.drop_duplicates("patient_id").set_index("patient_id")
    ids = sorted(processed_ids)
    labels = [int(pd.notna(events.loc[p, "event_time_seconds"])) if p in events.index else 0 for p in ids]

    # Stratify only when both classes have enough members for a two-stage split.
    stratify = labels if len(set(labels)) > 1 and min(pd.Series(labels).value_counts()) >= 3 else None
    train_ids, temp_ids = train_test_split(
        ids, test_size=(1.0 - train_fraction), random_state=random_seed, stratify=stratify
    )
    temp_labels = [labels[ids.index(p)] for p in temp_ids]
    val_share_of_temp = validation_fraction / (validation_fraction + test_fraction)
    stratify_temp = temp_labels if len(set(temp_labels)) > 1 and min(pd.Series(temp_labels).value_counts()) >= 2 else None
    val_ids, test_ids = train_test_split(
        temp_ids, train_size=val_share_of_temp, random_state=random_seed, stratify=stratify_temp
    )
    rows = []
    for split, group in [("train", train_ids), ("validation", val_ids), ("test", test_ids)]:
        for pid in group:
            rows.append({"patient_id": pid, "split": split})
    ensure_dir(output_dir)
    split_df = pd.DataFrame(rows).sort_values(["split", "patient_id"])
    split_df.to_csv(Path(output_dir) / "split_manifest.csv", index=False)
    return split_df
