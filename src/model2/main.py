import argparse
from pathlib import Path
import pandas as pd
from src.utils import load_yaml, ensure_dir
from src.data.extract import extract_raw_files
from src.data.quality_check import run_quality_checks
from src.data.preprocess import preprocess_all
from src.data.split import create_patient_splits
from src.data.windowing import create_window_datasets
from src.training.train import train_model
from src.training.evaluate import evaluate

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "extract", "quality", "preprocess", "split", "window", "train", "evaluate"], default="all")
    args = parser.parse_args()
    dcfg = load_yaml("configs/data_config.yaml")
    mcfg = load_yaml("configs/model_config.yaml")
    ensure_dir("metadata")
    ensure_dir("experiments")

    if args.stage in ("all", "extract"):
        extract_raw_files(dcfg["raw_dir"], "metadata/raw_manifest.csv")
    if args.stage in ("all", "quality"):
        _, errors = run_quality_checks(dcfg["raw_dir"], dcfg["time_column"], dcfg["features"], "metadata/quality_report.csv")
        if errors:
            print(f"Quality check errors: {len(errors)}. See metadata/quality_report_errors.csv")
    if args.stage in ("all", "preprocess"):
        results = preprocess_all(dcfg["raw_dir"], dcfg["processed_dir"], dcfg)
        pd.DataFrame(results).to_csv("metadata/preprocess_manifest.csv", index=False)
    if args.stage in ("all", "split"):
        create_patient_splits(
            dcfg["processed_dir"], "metadata/patient_manifest.csv", "metadata",
            dcfg["train_fraction"], dcfg["validation_fraction"], dcfg["test_fraction"],
            dcfg["random_seed"]
        )
    if args.stage in ("all", "window"):
        if not Path("metadata/split_manifest.csv").exists():
            raise FileNotFoundError("Run split stage first; metadata/split_manifest.csv is missing.")
        summary = create_window_datasets(
            dcfg["processed_dir"], "metadata/split_manifest.csv",
            "metadata/patient_manifest.csv", dcfg["datasets_dir"], dcfg
        )
        print("Window dataset summary:", summary)
    if args.stage in ("all", "train"):
        train_model(mcfg, dcfg)
    if args.stage in ("all", "evaluate"):
        evaluate(mcfg, dcfg, split="test")

if __name__ == "__main__":
    main()
