from pathlib import Path
import os

import pandas as pd

project_path = str(Path(__file__).resolve().parent)
repo_root = Path(project_path).parent
data_root = Path(os.environ.get("SEPSIS_DATA_ROOT", repo_root / "inputs")).resolve()
processed_data_path = data_root / "processed"
prepared_path = repo_root / "prepared"
embedding_path = repo_root / "note_embeddings"
timeseries_path = prepared_path / "deep_timeseries_organized.csv"
ID = {"PID": "PID", "AID": "AID"}

comorb_vocab_size = len(pd.read_csv(processed_data_path / "icd10_embeddings_128.csv"))
