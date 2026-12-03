from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_chisquare

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("SEPSIS_DATA_ROOT", ROOT / "inputs")) / "cohort_3_new" / "data_combined"
(ROOT / "outputs" / "results").mkdir(parents=True, exist_ok=True)

labels = pd.read_csv(f"{ROOT}/data_v2/df_label_full.csv")
notes_aid = pd.read_csv(f"{BASE}/deep_notes.csv", usecols=["AID"]).AID.unique()
labels = labels[(~labels.UN) & labels.AID.isin(notes_aid)].copy()
static = pd.read_csv(f"{ROOT}/data_v2/deep_static_raw.csv")
d = labels[["PID", "AID", "infection_id", "SS", "RS", "RR"]].merge(
    static, on=["PID", "AID", "infection_id"], how="left", validate="one_to_one"
)

fam_header = pd.read_csv(f"{BASE}/deep_comorb_fam.csv", nrows=0).columns
fam_cols = ["AID", "J15", "A41", "B96", "Z16", "Z94"] + [
    c for c in fam_header if c.startswith("C8") or c.startswith("C9")
]
fam_cols = list(dict.fromkeys(fam_cols))
fam = pd.read_csv(f"{BASE}/deep_comorb_fam.csv", usecols=fam_cols).drop_duplicates("AID")
ori = pd.read_csv(
    f"{BASE}/deep_comorb_ori.csv", usecols=["AID", "K70.30", "N18.6", "J44.9"]
).drop_duplicates("AID")
d = d.merge(fam, on="AID", how="left").merge(ori, on="AID", how="left").fillna(0)

c89 = [c for c in fam_cols if c.startswith("C8") or c.startswith("C9")]
flags = {
    "Male": d.gender_M > 0,
    "White": d.race_1 > 0,
    "Black": d.race_2 > 0,
    "ESKD": d["N18.6"] > 0,
    "COPD": d["J44.9"] > 0,
    "Alcoholic cirrhosis": d["K70.30"] > 0,
    "Hematological malignant neoplasm": d[c89].sum(axis=1) > 0,
    "Solid organ transplant": d.Z94 > 0,
    "Bacterial pneumonia": d.J15 > 0,
    "Other sepsis": d.A41 > 0,
    "Resistance to antimicrobial drugs": d.Z16 > 0,
    "No history of sepsis, pneumonia, GNB, or AMR": d[["B96", "Z16", "J15", "A41"]].sum(axis=1) == 0,
    "Septic shock": d.vasop_history > 0,
    "Intubation": d.mechanical_ventilation > 0,
}

def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"

def make(onset, x):
    cohorts = {
        "All": x,
        "SS": x[x.SS],
        "RS": x[x.RS],
        "RR": x[x.RR],
        "RS+RR": x[x.RS | x.RR],
    }
    rows = []
    rows.append(["Number of sepsis episodes"] + [str(len(v)) for v in cohorts.values()] + [""])
    ages = []
    age_cells = []
    for k, v in cohorts.items():
        a = v.age_yrs
        age_cells.append(f"{a.median():.0f} ({a.quantile(.25):.0f}, {a.quantile(.75):.0f})")
        if k in ("SS", "RS", "RR"):
            ages.append(a.values)
    rows.append(["Age, median (IQR), years"] + age_cells + [fmt_p(stats.f_oneway(*ages).pvalue)])
    for name, mask_all in flags.items():
        cells, counts, totals = [], [], []
        for k, v in cohorts.items():
            mask = mask_all.loc[v.index]
            n = int(mask.sum())
            cells.append(f"{n} ({100*n/len(v):.1f})")
            if k in ("SS", "RS", "RR"):
                counts.append(n); totals.append(len(v))
        p = proportions_chisquare(count=counts, nobs=totals)[1]
        rows.append([name] + cells + [fmt_p(p)])
    out = pd.DataFrame(rows, columns=["Feature", "All", "SS", "RS", "RR", "RS+RR", "p-value"])
    print(f"\n### {onset}\n")
    print(out.to_csv(index=False))
    return out

cos = make("COMMUNITY-ONSET SEPSIS", d[d.infection_id == 0])
hos = make("HOSPITAL-ONSET SEPSIS", d[d.infection_id > 0])
cos.to_csv(f"{ROOT}/outputs/results/table1_cos.csv", index=False)
hos.to_csv(f"{ROOT}/outputs/results/table1_hos.csv", index=False)
