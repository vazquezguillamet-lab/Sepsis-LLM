"""
Figure 2: SHAP summary (beeswarm, top 10 features) of the rerun XGBoost model,
COS (A) and HOS (B), retaining the established Figure 2 style.

The seed-0 model is loaded directly from outputs. The feature matrix is rebuilt
with the same unified-patient split and train-only Min-Max scaling as simple_ml.py, and
its predictions must match the saved seed-0 test predictions.
As in the original code (model_explain_binary is called for the first model), SHAP uses the seed-0 model on the
test set.

Feature display names follow the original Figure 2; the raw feature names are printed so the mapping can be checked.
Run from the repository root with access to the study data.
Writes Figure 2 panels and feature rankings to outputs/figures/.
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from utils.utils_data import load_data, RandomizedGroupKFold
from utils.patient_ids import load_patient_map, canonical_patient_ids
from paths import ID, processed_data_path
from figure_common import ROOT, save_sized
from sklearn import metrics, preprocessing

OUT = ROOT / "outputs" / "figures"
PANEL_SIZE = {'A': (1496, 1064), 'B': (1510, 1064)}
RUN = ROOT / "outputs"

# display names (original Figure 2 labels; ICD-10 family codes from deep_comorb_fam)
NAMES = {
    "B96": "Previous infection with GNB", "Z16": "Hx of AMR", "A41": "Hx of sepsis", "J15": "Hx of bacterial pneumonia",
    "B95": "Hx of Staph, Strep, Enterococcus", "J04": "Hx of laryngitis or tracheitis",
    "age_yrs": "Age", "time_since_admission": "Time since admission",
    "resistance_history": "History of resistance in same admission", "readmission": "Previous hospitalization",
    "mechanical_ventilation": "Intubation", "vasop_history": "Vasopressors",
    "pneumonia_community": "Community-acquired pneumonia", "pneumonia_acquired": "Hospital-acquired pneumonia",
    # not in the original figure; names chosen in the same style
    "E11": "Hx of type 2 diabetes",
    "vital_forehead temperature": "Temperature (forehead)", "vital_pulse oximetry": "SpO2",
    "vital_lying systolic blood pressure": "Systolic BP (lying)",
    "vital_breath rate spontaneous and mechanical --on ventilator": "Respiratory rate (ventilator)",
    "vital_positive end expiratory pressure setting ventilator": "PEEP (ventilator)",
    "vital_inhaled oxygen flow rate": "Oxygen (O2) therapy, flow",
    "Y33": "Other specified events, undetermined intent (Y33)",
}
LAB_KEYS = [("creatinine", "Creatinine"), ("calcium", "Calcium"), ("albumin", "Albumin"), ("platelets", "Platelets"),
            ("lactate", "Lactate"), ("urea nitrogen", "BUN"), ("bicarbonate", "Serum bicarbonate"),
            ("hemoglobin", "Hemoglobin"), ("hematocrit", "Hematocrit"), ("leukocytes", "WBC count"),
            ("lymphocytes", "Lymphocytes"), ("neutrophils", "Neutrophils"), ("monocytes", "Monocytes"),
            ("basophils", "Basophils"), ("sodium", "Sodium"), ("potassium", "Potassium"), ("chloride", "Chloride"),
            ("glucose", "Glucose"), ("bilirubin", "Bilirubin"), ("alkaline phosphatase", "Alkaline phosphatase"),
            ("magnesium", "Magnesium"), ("ph of", "pH"), ("oxygen [partial", "pO2"), ("carbon dioxide [partial", "pCO2"),
            ("carbon dioxide", "Carbon dioxide")]


def display(name):
    if name in NAMES:
        return NAMES[name]
    low = name.lower()
    if low.startswith("lab_"):
        for k, v in LAB_KEYS:
            if k in low:
                return v
    return name


def build(infection):
    # Exactly the data, split, and normalization path in the rerun simple_ml.py.
    data_table = load_data(full_comorb=False)
    notes = pd.read_csv(os.path.join(processed_data_path, "deep_notes.csv"), usecols=["AID"])
    data_table = data_table.reset_index()
    data_table = data_table[data_table["AID"].isin(notes["AID"].unique())]
    data_table = data_table[data_table["infection_id"] == 0] if infection == "community" else data_table[data_table["infection_id"] > 0]
    data_table = data_table.set_index(["PID", "AID", "infection_id"])
    data_table = data_table[~data_table.UN]
    data = data_table.drop(columns=["SS", "RS", "RR", "UN", "GNB"]).astype(float)
    patient_map = load_patient_map()
    groups = canonical_patient_ids(data_table.reset_index()[ID["PID"]], patient_map)
    data_table.loc[data_table.SS, "label"] = 0
    data_table.loc[np.logical_or(data_table.RS, data_table.RR), "label"] = 1
    labels = data_table["label"].astype(int)
    train_ix, test_ix = RandomizedGroupKFold(groups=groups.to_numpy(), n_splits=5, random_state=42)[0]
    X_train, y_train = data.iloc[train_ix].copy(), labels.iloc[train_ix]
    X_test, y_test = data.iloc[test_ix].copy(), labels.iloc[test_ix]
    normalizer = preprocessing.MinMaxScaler()
    normalizer.fit(X_train)
    X_train.loc[:, :] = normalizer.transform(X_train)
    X_test.loc[:, :] = normalizer.transform(X_test)
    return X_train, y_train, X_test, y_test


def rerun_predictions(onset):
    files = sorted((RUN / f"logs_xgboost_{onset}/AMR/AggMM").glob("version_*/test_predictions.csv"))
    assert len(files) == 5, (onset, len(files))
    return [pd.read_csv(path, dtype={"PID": str, "AID": str}) for path in files]


def run(infection, panel, title):
    onset = "cos" if infection == "community" else "hos"
    X_train, y_train, X_test, y_test = build(infection)
    keys = ["PID", "AID", "infection_id"]
    # Verify all saved metrics against this rerun's XGBoost summary.
    dfs = rerun_predictions(onset)
    aucs = []
    for d in dfs:
        fpr, tpr, _ = metrics.roc_curve(d.y_true, d.y_prob)
        precision, recall, _ = metrics.precision_recall_curve(d.y_true, d.y_prob)
        aucs.append((metrics.auc(fpr, tpr), metrics.auc(recall, precision)))
    reported = pd.read_csv(RUN / f"logs_xgboost_{onset}/subgroup_performance_{onset}.csv").iloc[0]
    for i, metric in enumerate(['auroc', 'auprc']):
        values = np.asarray(aucs)[:, i]
        assert np.isclose(values.mean(), reported[f"{metric}_mean"])
        assert np.isclose(values.std(ddof=0), reported[f"{metric}_std"])
    model_path = RUN / f"logs_xgboost_{onset}/models/AMR/xgboost/binary_rep_0.json"
    assert model_path.is_file(), model_path
    model = XGBClassifier(objective="binary:logistic", booster="gbtree", verbosity=0, random_state=0,
                          subsample=0.8, use_label_encoder=False,
                          n_jobs=int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    model.load_model(model_path)
    saved = dfs[0]
    pred = X_test.reset_index()[keys].assign(y_true_new=y_test.values,
                                           y_prob_new=model.predict_proba(X_test.values)[:, 1])
    diff = saved.merge(pred, on=keys, how='left', validate='one_to_one')
    assert len(pred) == len(saved) and diff.y_prob_new.notna().all()
    assert np.array_equal(diff.y_true, diff.y_true_new)
    dev = np.abs(diff.y_prob - diff.y_prob_new).max()
    print(f'[{onset}] seed 0: max |reproduced - saved prediction| = {dev:.2e}')
    assert dev < 1e-6, 'XGBoost feature matrix does not reproduce rerun predictions'
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test.values)
    raw = [c.split(",")[0] for c in X_test.columns]
    order = np.argsort(-np.abs(shap_values).mean(0))[:10]
    top = pd.DataFrame({"onset": onset, "rank": range(1, 11), "feature": [raw[i] for i in order],
                        "display_name": [display(raw[i]) for i in order],
                        "mean_abs_shap": np.abs(shap_values).mean(0)[order]})
    print(top.to_string(index=False))
    np.random.seed(0)
    plt.figure()
    shap.summary_plot(shap_values, X_test.values, feature_names=[display(n) for n in raw], max_display=10, show=False)
    plt.title(title)
    fig = plt.gcf()
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    width, height = fig.get_size_inches()
    fig.text((bounds.x0 + 0.015 * bounds.width) / width,
             (bounds.y1 - 0.015 * bounds.height) / height,
             panel, ha='left', va='top', fontsize=16, fontweight='bold')
    size = PANEL_SIZE[panel]
    save_sized(fig, OUT / f'Figure2{panel}.png', size)
    plt.close("all")
    return top


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tops = [run("community", "A", "Community-onset sepsis"), run("hospital", "B", "Hospital-onset sepsis")]
    pd.concat(tops).to_csv(OUT / "fig2_top_features.csv", index=False)
    print("saved Figure2A.png, Figure2B.png, fig2_top_features.csv")
