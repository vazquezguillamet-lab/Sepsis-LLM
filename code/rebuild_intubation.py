"""Rebuild episode-level intubation features for both cohort extracts."""
from os.path import join

import pandas as pd

from paths import old_raw_data_path, label_data_path, processed_data_path, raw_data_path


OLD_PROCEDURES = old_raw_data_path / "cohort3_procedures.csv"
KEYS = ["PID", "AID", "infection_id"]


def normalized_id(values):
    return values.astype("string").str.replace(r"\.0$", "", regex=True)


def load_intubations(path, admission_column, description_column, time_column, prefix):
    procedures = pd.read_csv(
        path,
        usecols=[admission_column, description_column, time_column],
        dtype="string",
    )
    procedures = procedures[
        procedures[description_column].str.contains("Endotracheal", case=False, na=False)
    ].copy()
    procedures["AID"] = prefix + normalized_id(procedures[admission_column])
    procedures["procedure_date"] = pd.to_datetime(
        procedures[time_column], utc=True, errors="coerce", format="mixed"
    )
    procedures = procedures.dropna(subset=["procedure_date"])
    return procedures.groupby("AID", as_index=False).procedure_date.min()


labels = pd.read_csv(join(label_data_path, "df_label_full.csv"), dtype={"PID": "string", "AID": "string"})
static = pd.read_csv(join(processed_data_path, "deep_static.csv"), dtype={"PID": "string", "AID": "string"})

assert not labels.duplicated(KEYS).any()
assert not static.duplicated(KEYS).any()
assert set(map(tuple, labels[KEYS].to_numpy())) == set(map(tuple, static[KEYS].to_numpy()))

old_intubations = load_intubations(
    OLD_PROCEDURES, "admission_id", "DESCRIPTION", "PROCEDURE_DATE", "O"
)
new_intubations = load_intubations(
    join(raw_data_path, "cohort3_procedures.csv"),
    "visit_occurrence_id", "description", "procedure_date", "N",
)
intubations = pd.concat([old_intubations, new_intubations], ignore_index=True)
assert not intubations.AID.duplicated().any()

episodes = labels[KEYS + ["collection_date"]].merge(intubations, how="left", on="AID")
episodes["collection_date"] = pd.to_datetime(
    episodes.collection_date, utc=True, errors="raise", format="mixed"
)
episodes["mechanical_ventilation_new"] = (
    episodes.procedure_date.notna()
    & (episodes.procedure_date <= episodes.collection_date + pd.Timedelta(hours=48))
).astype(int)

updated = static.merge(
    episodes[KEYS + ["mechanical_ventilation_new"]], how="left", on=KEYS, validate="one_to_one"
)
assert updated.mechanical_ventilation_new.notna().all()
old_value = updated.mechanical_ventilation.astype(int)
new_value = updated.pop("mechanical_ventilation_new").astype(int)
updated["mechanical_ventilation"] = new_value
updated = updated[static.columns]

changed = old_value.ne(new_value)
print(f"episodes: {len(updated)}")
print(f"old intubation=1: {int(old_value.sum())}")
print(f"new intubation=1: {int(new_value.sum())}")
print(f"changed episodes: {int(changed.sum())}")
for prefix, name in [("O", "old pull"), ("N", "new pull")]:
    mask = updated.PID.str.startswith(prefix, na=False)
    print(
        f"{name}: episodes={int(mask.sum())}, old=1 {int(old_value[mask].sum())}, "
        f"new=1 {int(new_value[mask].sum())}, changed={int((changed & mask).sum())}"
    )

output = join(label_data_path, "deep_static.csv")
updated.to_csv(output, index=False)
print("saved", output)
