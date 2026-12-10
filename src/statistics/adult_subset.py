from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics

from paths import prepared_path

KEYS = ["PID", "AID", "infection_id"]
IDS = {"PID": str, "AID": str}


def scores(data):
    precision, recall, _ = metrics.precision_recall_curve(data.y_true, data.y_prob)
    return metrics.roc_auc_score(data.y_true, data.y_prob), metrics.auc(recall, precision)


def main():
    age = pd.read_csv(prepared_path / "static_features.csv", dtype=IDS, usecols=KEYS + ["age_yrs"])
    rows = []
    for folder in sorted(Path("results").glob("logs_*")):
        files = sorted(folder.glob("AMR/AggMM/version_*/test_predictions.csv"))
        if len(files) != 5:
            raise ValueError(f"Expected five prediction files in {folder}, found {len(files)}")
        full, adult = [], []
        for file in files:
            data = pd.read_csv(file, dtype=IDS).merge(age, on=KEYS, how="left", validate="one_to_one")
            if data.age_yrs.isna().any():
                raise ValueError(f"Missing age for episodes in {file}")
            subset = data[data.age_yrs >= 18]
            full.append(scores(data))
            adult.append(scores(subset))
        rows.append([folder.name.replace("logs_", "", 1), len(data), len(subset),
                     *np.mean(full, axis=0), *np.mean(adult, axis=0)])
    table = pd.DataFrame(rows, columns=["model", "n_test", "n_test_adult", "auroc_all", "auprc_all",
                                        "auroc_adult", "auprc_adult"])
    out = Path("results/statistics")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "adult_subset.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
