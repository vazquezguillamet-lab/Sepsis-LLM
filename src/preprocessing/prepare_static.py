from os.path import join

import pandas as pd

from paths import prepared_path, processed_data_path, ID


KEYS = [ID["PID"], ID["AID"], "infection_id"]

labels = pd.read_csv(
    join(processed_data_path, "labels.csv"),
    dtype={ID["PID"]: "string", ID["AID"]: "string"},
)
static = pd.read_csv(
    join(processed_data_path, "deep_static.csv"),
    dtype={ID["PID"]: "string", ID["AID"]: "string"},
)

procedures = pd.read_csv(join(processed_data_path, "procedures.csv"), dtype="string")
procedures = procedures[procedures.description.str.contains("Endotracheal", case=False, na=False)].copy()
procedures["procedure_date"] = pd.to_datetime(procedures.procedure_date, utc=True, errors="coerce", format="mixed")
intubations = procedures.dropna(subset=["procedure_date"]).groupby(ID["AID"], as_index=False).procedure_date.min()

episodes = labels[KEYS + ["collection_date"]].merge(intubations, how="left", on=ID["AID"])
episodes["collection_date"] = pd.to_datetime(
    episodes.collection_date, utc=True, errors="raise", format="mixed"
)
episodes["mechanical_ventilation"] = (
    episodes.procedure_date.notna()
    & (episodes.procedure_date <= episodes.collection_date + pd.Timedelta(hours=48))
).astype(int)

static = static.drop(columns="mechanical_ventilation").merge(
    episodes[KEYS + ["mechanical_ventilation"]], how="left", on=KEYS, validate="one_to_one"
)[static.columns]

ages = pd.read_csv(
    join(processed_data_path, "demographics.csv"),
    dtype={ID["PID"]: "string", ID["AID"]: "string"},
).drop_duplicates([ID["PID"], ID["AID"]])

labels["admit_date"] = pd.to_datetime(labels["admit_date"], utc=True, errors="raise", format="mixed")
labels["collection_date"] = pd.to_datetime(labels["collection_date"], utc=True, errors="raise", format="mixed")
labels["time_since_admission"] = (
    (labels["collection_date"] - labels["admit_date"])
    .dt.total_seconds()
    .div(86400)
    .clip(lower=0)
    .astype(int)
)

static = static.drop(columns=["age_yrs", "time_since_admission"]).merge(
    ages, on=[ID["PID"], ID["AID"]], how="left", validate="many_to_one",
).merge(
    labels[KEYS + ["time_since_admission"]], on=KEYS, how="left", validate="one_to_one",
)

prepared_path.mkdir(exist_ok=True)
output = join(prepared_path, "static_features.csv")
static.to_csv(output, index=False)
print("saved", output)
