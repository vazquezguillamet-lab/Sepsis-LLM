"""Restore unscaled continuous static features for train-only normalization."""

from os.path import join

import pandas as pd

from paths import old_raw_data_path, label_data_path, remote_root, ID


OLD_DEMOGRAPHICS = old_raw_data_path / "cohort3_demographics.csv"


def normalize_id(values):
    values = (
        values.astype("string")
        .str.replace(r"\.0$", "", regex=True)
        .str.lstrip("0")
    )
    return values.mask(values == "", "0")


# This file contains the corrected intubation feature.
static = pd.read_csv(
    join(label_data_path, "deep_static.csv"),
    dtype={ID["PID"]: "string", ID["AID"]: "string"},
)
labels = pd.read_csv(
    join(label_data_path, "df_label_full.csv"),
    dtype={ID["PID"]: "string", ID["AID"]: "string"},
)

# New-pull raw age.
new_demo = pd.read_csv(
    join(remote_root, "cohort_3_new", "cohort3_demographics.csv"),
    usecols=["person_id", "visit_occurrence_id", "age"],
    dtype={"person_id": "string", "visit_occurrence_id": "string"},
)
new_demo[ID["PID"]] = "N" + normalize_id(new_demo["person_id"])
new_demo[ID["AID"]] = "N" + normalize_id(new_demo["visit_occurrence_id"])
new_demo = new_demo.rename(columns={"age": "age_yrs_raw"})
new_demo = new_demo[
    [ID["PID"], ID["AID"], "age_yrs_raw"]
].drop_duplicates([ID["PID"], ID["AID"]])

# Old-pull raw age.
old_demo = pd.read_csv(
    OLD_DEMOGRAPHICS,
    usecols=["patient_id", "admission_id", "age_yrs"],
    dtype={"patient_id": "string", "admission_id": "string"},
)
old_demo[ID["PID"]] = "O" + normalize_id(old_demo["patient_id"])
old_demo[ID["AID"]] = "O" + normalize_id(old_demo["admission_id"])
old_demo = old_demo.rename(columns={"age_yrs": "age_yrs_raw"})
old_demo = old_demo[
    [ID["PID"], ID["AID"], "age_yrs_raw"]
].drop_duplicates([ID["PID"], ID["AID"]])

ages = pd.concat([old_demo, new_demo], ignore_index=True)

# Raw time from admission to culture collection, matching Hanyang's method.
labels["admit_date"] = pd.to_datetime(
    labels["admit_date"], utc=True, errors="raise", format="mixed"
)
labels["collection_date"] = pd.to_datetime(
    labels["collection_date"], utc=True, errors="raise", format="mixed"
)
labels["time_since_admission_raw"] = (
    (labels["collection_date"] - labels["admit_date"])
    .dt.total_seconds()
    .div(86400)
    .clip(lower=0)
    .astype(int)
)

keys = [ID["PID"], ID["AID"], "infection_id"]
raw_static = static.drop(
    columns=["age_yrs", "time_since_admission"]
).merge(
    ages,
    on=[ID["PID"], ID["AID"]],
    how="left",
    validate="many_to_one",
).merge(
    labels[keys + ["time_since_admission_raw"]],
    on=keys,
    how="left",
    validate="one_to_one",
)

raw_static = raw_static.rename(
    columns={
        "age_yrs_raw": "age_yrs",
        "time_since_admission_raw": "time_since_admission",
    }
)

assert len(raw_static) == len(static)
assert raw_static["time_since_admission"].notna().all()

output = join(label_data_path, "deep_static_raw.csv")
raw_static.to_csv(output, index=False)
print("saved", output)
