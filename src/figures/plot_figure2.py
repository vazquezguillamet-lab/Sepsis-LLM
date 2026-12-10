import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn import preprocessing
from xgboost import XGBClassifier

from paths import processed_data_path
from utils.utils_data import RandomizedGroupKFold, load_data

KEYS = ["PID", "AID", "infection_id"]
PANELS = [("community", "cos", "A", "Community-onset sepsis"), ("hospital", "hos", "B", "Hospital-onset sepsis")]
NAMES = {
    "B96": "Previous infection with GNB", "Z16": "Hx of AMR", "A41": "Hx of sepsis", "J15": "Hx of bacterial pneumonia",
    "B95": "Hx of Staph, Strep, Enterococcus", "J04": "Hx of laryngitis or tracheitis", "E11": "Hx of type 2 diabetes",
    "Y33": "Other specified events, undetermined intent (Y33)",
    "age_yrs": "Age", "time_since_admission": "Time since admission",
    "resistance_history": "History of resistance in same admission", "readmission": "Previous hospitalization",
    "mechanical_ventilation": "Intubation", "vasop_history": "Vasopressors",
    "pneumonia_community": "Community-acquired pneumonia", "pneumonia_acquired": "Hospital-acquired pneumonia",
    "vital_forehead temperature": "Temperature (forehead)", "vital_pulse oximetry": "SpO2",
    "vital_lying systolic blood pressure": "Systolic BP (lying)",
    "vital_breath rate spontaneous and mechanical --on ventilator": "Respiratory rate (ventilator)",
    "vital_positive end expiratory pressure setting ventilator": "PEEP (ventilator)",
    "vital_inhaled oxygen flow rate": "Oxygen (O2) therapy, flow",
}
LAB_NAMES = [("creatinine", "Creatinine"), ("calcium", "Calcium"), ("albumin", "Albumin"), ("platelets", "Platelets"),
             ("lactate", "Lactate"), ("urea nitrogen", "BUN"), ("bicarbonate", "Serum bicarbonate"),
             ("hemoglobin", "Hemoglobin"), ("hematocrit", "Hematocrit"), ("leukocytes", "WBC count"),
             ("lymphocytes", "Lymphocytes"), ("neutrophils", "Neutrophils"), ("monocytes", "Monocytes"),
             ("basophils", "Basophils"), ("sodium", "Sodium"), ("potassium", "Potassium"), ("chloride", "Chloride"),
             ("glucose", "Glucose"), ("bilirubin", "Bilirubin"), ("alkaline phosphatase", "Alkaline phosphatase"),
             ("magnesium", "Magnesium"), ("ph of", "pH"), ("oxygen [partial", "pO2"),
             ("carbon dioxide [partial", "pCO2"), ("carbon dioxide", "Carbon dioxide")]


def display_name(name):
    if name in NAMES:
        return NAMES[name]
    if name.lower().startswith("lab_"):
        for key, label in LAB_NAMES:
            if key in name.lower():
                return label
    return name


def test_set(infection):
    data_table = load_data(full_comorb=False)
    notes = pd.read_csv(os.path.join(processed_data_path, "deep_notes.csv"), usecols=["AID"])
    data_table = data_table.reset_index()
    data_table = data_table[data_table["AID"].isin(notes["AID"].unique())]
    if infection == "community":
        data_table = data_table[data_table["infection_id"] == 0]
    else:
        data_table = data_table[data_table["infection_id"] > 0]
    data_table = data_table.set_index(KEYS)
    data_table = data_table[~data_table.UN]
    data = data_table.drop(columns=["SS", "RS", "RR", "UN", "GNB", "patient_id"]).astype(float)
    data_table.loc[data_table.SS, "label"] = 0
    data_table.loc[np.logical_or(data_table.RS, data_table.RR), "label"] = 1
    labels = data_table["label"].astype(int)
    train_ix, test_ix = RandomizedGroupKFold(groups=data_table["patient_id"].to_numpy(), n_splits=5,
                                             random_state=42)[0]
    X_train, X_test = data.iloc[train_ix].copy(), data.iloc[test_ix].copy()
    normalizer = preprocessing.MinMaxScaler().fit(X_train)
    X_test.loc[:, :] = normalizer.transform(X_test)
    return X_test, labels.iloc[test_ix]


def panel(results, out, infection, onset, letter, title):
    X_test, y_test = test_set(infection)
    model = XGBClassifier()
    model.load_model(results / f"logs_xgboost_{onset}/models/AMR/xgboost/binary_rep_0.json")
    saved = pd.read_csv(results / f"logs_xgboost_{onset}/AMR/AggMM/version_0/test_predictions.csv",
                        dtype={"PID": str, "AID": str})
    rebuilt = X_test.reset_index()[KEYS].assign(y_true_rebuilt=y_test.values,
                                                y_prob_rebuilt=model.predict_proba(X_test.values)[:, 1])
    check = saved.merge(rebuilt, on=KEYS, how="left", validate="one_to_one")
    if len(rebuilt) != len(saved) or check["y_prob_rebuilt"].isna().any():
        raise ValueError(f"Test set does not match saved predictions for {onset}")
    if not np.array_equal(check["y_true"], check["y_true_rebuilt"]):
        raise ValueError(f"Labels do not match saved predictions for {onset}")
    deviation = np.abs(check["y_prob"] - check["y_prob_rebuilt"]).max()
    print(f"{onset}: max |rebuilt - saved prediction| = {deviation:.2e}")
    if deviation > 1e-6:
        raise ValueError(f"Rebuilt predictions differ from saved predictions for {onset}")

    shap_values = shap.TreeExplainer(model).shap_values(X_test.values)
    raw = [column.split(",")[0] for column in X_test.columns]
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(-mean_abs)[:10]
    top = pd.DataFrame({"onset": onset, "rank": range(1, 11), "feature": [raw[i] for i in order],
                        "display_name": [display_name(raw[i]) for i in order], "mean_abs_shap": mean_abs[order]})

    np.random.seed(0)
    plt.figure()
    shap.summary_plot(shap_values, X_test.values, feature_names=[display_name(n) for n in raw],
                      max_display=10, show=False)
    plt.title(title)
    fig = plt.gcf()
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    fig.text((bounds.x0 + 0.015 * bounds.width) / width, (bounds.y1 - 0.015 * bounds.height) / height,
             letter, ha="left", va="top", fontsize=16, fontweight="bold")
    fig.savefig(out / f"Figure2{letter}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close("all")
    return top


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out) if args.out else results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tops = [panel(results, out, *spec) for spec in PANELS]
    pd.concat(tops).to_csv(out / "figure2_top_features.csv", index=False)


if __name__ == "__main__":
    main()
