"""Build patient_map.csv from note MRNs, without exporting MRNs."""
import argparse
from pathlib import Path
import sys

import pandas as pd

from utils.patient_ids import PATIENT_MAP_PATH


def build_patient_map(notes, pids):
    links = notes[["PID", "epic_mrn"]].copy()
    if links.PID.isna().any() or links.PID.str.strip().eq("").any():
        raise ValueError("Notes contain missing PIDs")
    # CSVs may represent the same numeric MRN with or without a trailing .0.
    links["epic_mrn"] = links.epic_mrn.str.strip().str.replace(r"\.0$", "", regex=True)
    links["epic_mrn"] = links.epic_mrn.replace("", pd.NA)
    links = links.dropna(subset=["epic_mrn"]).drop_duplicates()
    conflicts = links.groupby("PID").epic_mrn.nunique()
    conflicts = conflicts[conflicts > 1].index
    if len(conflicts):
        print("ERROR: PIDs linked to more than one MRN:", file=sys.stderr)
        print(links[links.PID.isin(conflicts)].sort_values(["PID", "epic_mrn"])
              .to_string(index=False), file=sys.stderr)
        raise ValueError("Resolve conflicting PID-to-MRN links before building the map")

    links["canonical_patient_id"] = links.groupby("epic_mrn").PID.transform("min")
    mapping = links.set_index("PID")["canonical_patient_id"]
    # Include label-only PIDs too: without an MRN link they retain their own PID.
    all_pids = pd.concat([pids, notes.PID], ignore_index=True).drop_duplicates().sort_values()
    if all_pids.isna().any() or all_pids.str.strip().eq("").any():
        raise ValueError("Patient universe contains missing PIDs")
    result = pd.DataFrame({"PID": all_pids.to_numpy()})
    result["canonical_patient_id"] = result.PID.map(mapping).fillna(result.PID)
    return result


def main():
    from paths import processed_data_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(processed_data_path))
    parser.add_argument("--out", type=Path, default=PATIENT_MAP_PATH)
    args = parser.parse_args()
    notes = pd.read_csv(args.data_dir / "deep_notes.csv", usecols=["PID", "epic_mrn"], dtype=str)
    labels = pd.read_csv(args.data_dir / "df_label_full.csv", usecols=["PID"], dtype=str)
    try:
        result = build_patient_map(notes, labels.PID)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    result.to_csv(args.out, index=False)
    print(f"PIDs: {len(result)}")
    print(f"PIDs merged into another PID: {int(result.PID.ne(result.canonical_patient_id).sum())}")
    print(f"Canonical IDs: {result.canonical_patient_id.nunique()}")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
