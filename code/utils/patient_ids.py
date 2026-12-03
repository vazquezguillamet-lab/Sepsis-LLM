"""Patient identities for grouping only; original PID/AID keys stay unchanged."""
from pathlib import Path

import pandas as pd


PATIENT_MAP_PATH = Path(__file__).resolve().parents[2] / "patient_map.csv"


def load_patient_map(path=PATIENT_MAP_PATH):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing {path}; run code/make_patient_map.py first")
    table = pd.read_csv(path, dtype=str)
    if list(table.columns) != ["PID", "canonical_patient_id"]:
        raise ValueError("Patient map must contain only PID, canonical_patient_id")
    if table.isna().any().any() or table.apply(lambda c: c.str.strip().eq("")).any().any():
        raise ValueError("Patient map contains missing or empty identities")
    if table.PID.duplicated().any():
        raise ValueError("Patient map contains duplicate PIDs")
    mapping = table.set_index("PID")["canonical_patient_id"]
    if not mapping.map(mapping).eq(mapping).all():
        raise ValueError("Canonical IDs must map to themselves in the patient map")
    return mapping


def canonical_patient_ids(pids, patient_map):
    """Fail on incomplete maps rather than silently splitting an alias apart."""
    result = pids.map(patient_map)
    if result.isna().any():
        missing = pids[result.isna()].drop_duplicates().tolist()
        raise ValueError(f"PIDs missing from patient map: {missing}")
    return result.rename("canonical_patient_id")
