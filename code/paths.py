"""Default paths for the processed-cohort workflow."""
from pathlib import Path
import os

import pandas as pd

project_path = str(Path(__file__).resolve().parent)
repo_root = Path(project_path).parent
remote_root = Path(os.environ.get("SEPSIS_DATA_ROOT", repo_root / "inputs")).resolve()
raw_data_path = remote_root / "cohort_3_new"
processed_data_path = raw_data_path / "data_combined"
old_raw_data_path = remote_root / "cohort_3" / "original_data"
label_data_path = repo_root / "data_v2"
embedding_path = repo_root / "note_embeddings"
timeseries_path = repo_root / "regenerated_timeseries" / "deep_timeseries_organized.csv"
ID = {"PID": "PID", "AID": "AID"}

comorb_vocab_size = len(pd.read_csv(processed_data_path / "icd10_embeddings_128.csv"))
