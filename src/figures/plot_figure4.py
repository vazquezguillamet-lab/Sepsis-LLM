import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics

LLM = "Clinical-Longformer"
NOTE = "full"
SEEDS = range(5)
GRID = np.linspace(0, 1, 100)
PANELS = [("ROC", "cos", "A"), ("PRC", "cos", "B"), ("ROC", "hos", "C"), ("PRC", "hos", "D")]


def curves(onset):
    return [
        ("Note only", f"llm_{onset}_{NOTE}_{LLM}", "llm", "green"),
        ("Structured only", f"deepamr_{onset}", "deepamr", "orange"),
        ("Structured + note", f"deepamr_llm_{onset}_{NOTE}_{LLM}", "llm", "blue"),
    ]


def read_predictions(results, model):
    frames = []
    for seed in SEEDS:
        path = results / f"logs_{model}/AMR/AggMM/version_{seed}/test_predictions.csv"
        frames.append(pd.read_csv(path, dtype={"PID": str, "AID": str}))
    keys = ["PID", "AID", "infection_id", "y_true"]
    for frame in frames[1:]:
        if not frame[keys].equals(frames[0][keys]):
            raise ValueError(f"Test rows differ across seeds for {model}")
    return frames


def seed_curves(results, model, kind):
    curves_, values = [], []
    for frame in read_predictions(results, model):
        y = frame["y_true"].to_numpy()
        p = frame["y_prob"].to_numpy(float)
        if kind == "ROC":
            fpr, tpr, _ = metrics.roc_curve(y, p)
            values.append(metrics.auc(fpr, tpr))
            curve = np.interp(GRID, fpr, tpr)
            curve[0] = 0
        else:
            precision, recall, _ = metrics.precision_recall_curve(y, p)
            values.append(metrics.auc(recall, precision))
            curve = np.interp(GRID, recall[::-1], precision[::-1])
        curves_.append(curve)
    return np.asarray(curves_), np.asarray(values)


def panel(results, bootstrap, out, kind, onset, letter):
    metric = "auroc" if kind == "ROC" else "auprc"
    fig, ax = plt.subplots(figsize=(7.6, 6.3))
    records = []
    for label, model, row, color in curves(onset):
        stacked, values = seed_curves(results, model, kind)
        summary_model = f"deepamr_llm_{onset}_{NOTE}_{LLM}" if row == "deepamr" else model
        summary = pd.read_csv(bootstrap / summary_model / "bootstrap_summary.csv").set_index("metric")
        entry = summary.loc[f"{row}_{metric}"]
        low, high = float(entry["ci_lower"]), float(entry["ci_upper"])
        mean_curve = stacked.mean(axis=0)
        sd_curve = stacked.std(axis=0, ddof=1)
        ax.plot(GRID, mean_curve, color=color, linewidth=2,
                label=f"{label} {kind} (AUC = {values.mean():.3f}, 95% CI: {low:.3f}–{high:.3f})")
        ax.fill_between(GRID, np.clip(mean_curve - sd_curve, 0, 1),
                        np.clip(mean_curve + sd_curve, 0, 1), color=color, alpha=0.2)
        records.append({"panel": f"Figure4{letter}", "onset": onset, "model": model, "metric": metric,
                        "mean": values.mean(), "sd": values.std(ddof=1), "ci_lower": low, "ci_upper": high})
    if kind == "ROC":
        ax.plot([0, 1], [0, 1], "k--", label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Receiver Operating Characteristic (ROC) Curve")
        ax.legend(loc="lower right")
    else:
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve (PRC)")
        ax.legend(loc="upper right")
    ax.grid(True)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.text(-0.10, 1.06, letter, transform=ax.transAxes, fontsize=18, fontweight="bold",
            ha="left", va="bottom", clip_on=False)
    fig.tight_layout()
    fig.savefig(out / f"Figure4{letter}.png", dpi=300, facecolor="white")
    plt.close(fig)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--bootstrap", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    results = Path(args.results)
    bootstrap = Path(args.bootstrap) if args.bootstrap else results / "statistics" / "bootstrap"
    out = Path(args.out) if args.out else results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for kind, onset, letter in PANELS:
        records.extend(panel(results, bootstrap, out, kind, onset, letter))
    pd.DataFrame(records).to_csv(out / "figure4_metrics.csv", index=False)


if __name__ == "__main__":
    main()
