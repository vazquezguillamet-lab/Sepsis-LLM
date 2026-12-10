import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

from paths import prepared_path, processed_data_path

KEYS = ["PID", "AID", "infection_id"]


def format_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def load():
    ids = {"PID": "string", "AID": "string"}
    labels = pd.read_csv(processed_data_path / "labels.csv", dtype=ids)
    notes = pd.read_csv(processed_data_path / "deep_notes.csv", usecols=["AID"], dtype=ids)
    labels = labels[~labels.UN & labels.AID.isin(notes.AID.unique())]
    static = pd.read_csv(prepared_path / "static_features.csv", dtype=ids)
    data = labels[KEYS + ["SS", "RS", "RR"]].merge(static, on=KEYS, how="left", validate="one_to_one")
    header = pd.read_csv(processed_data_path / "deep_comorb_fam.csv", nrows=0).columns
    cancer = [c for c in header if c.startswith(("C8", "C9"))]
    family = pd.read_csv(processed_data_path / "deep_comorb_fam.csv", dtype=ids,
                         usecols=["AID", "J15", "A41", "B96", "Z16", "Z94"] + cancer).drop_duplicates("AID")
    codes = pd.read_csv(processed_data_path / "deep_comorb_ori.csv", dtype=ids,
                        usecols=["AID", "K70.30", "N18.6", "J44.9"]).drop_duplicates("AID")
    family = family.merge(codes, on="AID", how="outer")
    data = data.merge(family, on="AID", how="left")
    columns = [c for c in family.columns if c != "AID"]
    data[columns] = data[columns].fillna(0)
    flags = {
        "Male": data.gender_M > 0,
        "White": data.race_1 > 0,
        "Black": data.race_2 > 0,
        "ESKD": data["N18.6"] > 0,
        "COPD": data["J44.9"] > 0,
        "Alcoholic cirrhosis": data["K70.30"] > 0,
        "Hematological malignant neoplasm": data[cancer].sum(axis=1) > 0,
        "Solid organ transplant": data.Z94 > 0,
        "Bacterial pneumonia": data.J15 > 0,
        "Other sepsis": data.A41 > 0,
        "Resistance to antimicrobial drugs": data.Z16 > 0,
        "No history of sepsis, pneumonia, GNB, or AMR": data[["B96", "Z16", "J15", "A41"]].sum(axis=1) == 0,
        "Septic shock": data.vasop_history > 0,
        "Intubation": data.mechanical_ventilation > 0,
    }
    return data, flags


def table(data, flags):
    groups = {"All": data, "SS": data[data.SS], "RS": data[data.RS], "RR": data[data.RR],
              "RS+RR": data[data.RS | data.RR]}
    compared = ["SS", "RS", "RR"]
    rows = [["Number of sepsis episodes"] + [str(len(g)) for g in groups.values()] + [""]]
    age = [f"{g.age_yrs.median():.0f} ({g.age_yrs.quantile(.25):.0f}, {g.age_yrs.quantile(.75):.0f})"
           for g in groups.values()]
    p = stats.f_oneway(*[groups[k].age_yrs.dropna() for k in compared]).pvalue
    rows.append(["Age, median (IQR), years"] + age + [format_p(p)])
    for name, flag in flags.items():
        counts = {k: int(flag.loc[g.index].sum()) for k, g in groups.items()}
        cells = [f"{counts[k]} ({100 * counts[k] / len(g):.1f})" for k, g in groups.items()]
        observed = [[counts[k] for k in compared], [len(groups[k]) - counts[k] for k in compared]]
        rows.append([name] + cells + [format_p(stats.chi2_contingency(observed, correction=False)[1])])
    return pd.DataFrame(rows, columns=["Feature"] + list(groups) + ["p-value"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/tables")
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    data, flags = load()
    table(data[data.infection_id == 0], flags).to_csv(out / "table1_cos.csv", index=False)
    table(data[data.infection_id > 0], flags).to_csv(out / "table1_hos.csv", index=False)


if __name__ == "__main__":
    main()
