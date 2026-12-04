from pathlib import Path
import pandas as pd
from src.utils import ensure_dir

def extract_raw_files(raw_dir, manifest_path):
    raw_dir = Path(raw_dir)
    ensure_dir(Path(manifest_path).parent)
    rows = []
    for path in sorted(raw_dir.glob("*.csv")):
        try:
            df = pd.read_csv(path)
            rows.append({
                "patient_id": path.stem,
                "file_path": str(path),
                "n_rows": len(df),
                "columns": "|".join(map(str, df.columns))
            })
        except Exception as exc:
            rows.append({
                "patient_id": path.stem,
                "file_path": str(path),
                "n_rows": 0,
                "columns": "",
                "read_error": str(exc)
            })
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return rows
