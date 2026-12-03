"""Apply the restricted episode-label corrections supplied with the study inputs."""
from os.path import join
import pandas as pd
from paths import remote_root, label_data_path

src = join(remote_root, "cohort_3_new", "data_combined", "df_label_full.csv")
labels = pd.read_csv(src)
fixes = pd.read_csv(join(label_data_path, "label_corrections.csv"))
assert set(fixes["label"]) <= {"RR", "RS", "SS"}
assert fixes["GNB"].isin([True, False]).all()

# old rows have no timezone, new rows end in +00:00; match on minute
minute = labels.collection_date.str.slice(0, 16)
for _, f in fixes.iterrows():
    row = (labels.PID == f.PID) & (minute == f.collection_date)
    assert row.sum() == 1, (f.PID, f.collection_date, row.sum())
    before = labels.loc[row, ["RR", "RS", "SS"]].idxmax(axis=1).item()
    before_gnb = bool(labels.loc[row, "GNB"].item())
    labels.loc[row, ["RR", "RS", "SS", "UN"]] = False
    labels.loc[row, f.label] = True
    labels.loc[row, "GNB"] = bool(f.GNB)
    assert labels.loc[row, ["RR", "RS", "SS"]].sum(axis=1).item() == 1
    print(
        f"pair {f.cristina_pair}: {f.PID} {f.collection_date}  "
        f"{before}/GNB={before_gnb} -> {f.label}/GNB={bool(f.GNB)}"
    )

labels.to_csv(join(label_data_path, "df_label_full.csv"), index=False)
print("saved", join(label_data_path, "df_label_full.csv"))
