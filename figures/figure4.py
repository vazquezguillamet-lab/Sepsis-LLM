"""Figure 4 from outputs, retaining the established panels and models."""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics

from figure_common import ROOT, save_sized


BATCH = ROOT / "outputs"
OUT = ROOT / "outputs" / "figures"
PANEL_SIZE = {'A': (1520, 1266), 'B': (1528, 1268), 'C': (1428, 1184), 'D': (773, 642)}
CURVES = [
    ("Note only", "llm_{o}_full_Medical-Llama3-8B", "green"),
    ("Structured only", "deepamr_{o}_labs", "orange"),
    ("Structured + note", "deepamr_llm_{o}_assessment_biogpt", "blue"),
]
GRID = np.linspace(0, 1, 100)


def predictions(model):
    files = sorted((BATCH / f"logs_{model}/AMR/AggMM").glob("version_*/test_predictions.csv"))
    assert len(files) == 5, (model, len(files))
    frames = [pd.read_csv(path, dtype={"PID": str, "AID": str}) for path in files]
    keys = ["PID", "AID", "infection_id", "y_true"]
    for frame in frames:
        assert frame[keys].equals(frames[0][keys]), f"mismatched seed rows: {model}"
        assert np.isfinite(frame.y_prob).all() and frame.y_prob.between(0, 1).all()
    return frames


def validate_seed_summary(model, metric, values):
    reported = pd.read_csv(BATCH / f"logs_{model}/AMR/AggMM/version_4/all_results.csv")
    expected = reported[f"test_{metric}"].to_numpy()
    assert len(reported) == 5
    assert np.allclose(values, expected, atol=1e-12), (model, metric, values, expected)


def per_seed(model):
    roc, prc, aurocs, auprcs = [], [], [], []
    for frame in predictions(model):
        y = frame.y_true.to_numpy()
        probability = np.clip(frame.y_prob.to_numpy(float), 0, 1)
        fpr, tpr, _ = metrics.roc_curve(y, probability)
        precision, recall, _ = metrics.precision_recall_curve(y, probability)
        aurocs.append(metrics.auc(fpr, tpr))
        auprcs.append(metrics.auc(recall, precision))
        curve = np.interp(GRID, fpr, tpr)
        curve[0] = 0
        roc.append(curve)
        prc.append(np.interp(GRID, recall[::-1], precision[::-1]))
    aurocs, auprcs = np.asarray(aurocs), np.asarray(auprcs)
    validate_seed_summary(model, "auroc", aurocs)
    validate_seed_summary(model, "auprc", auprcs)
    return np.asarray(roc), np.asarray(prc), aurocs, auprcs


def confidence_interval(label, model, onset, metric):
    comparison = f"deepamr_llm_{onset}_assessment_biogpt" if label == "Structured only" else model
    summary = pd.read_csv(BATCH / f"results/bootstrap/{comparison}/bootstrap_summary.csv").set_index("metric")
    row_name = f"{'deepamr' if label == 'Structured only' else 'llm'}_{metric}"
    row = summary.loc[row_name]
    assert int(row.n_valid) == 100
    return float(row.ci_lower), float(row.ci_upper)


def panel(kind, onset, letter):
    fig, ax = plt.subplots(figsize=(7.6, 6.3))
    records = []
    for label, pattern, color in CURVES:
        model = pattern.format(o=onset)
        roc, prc, aurocs, auprcs = per_seed(model)
        curves, aucs = (prc, auprcs) if kind == "PRC" else (roc, aurocs)
        metric = "auprc" if kind == "PRC" else "auroc"
        mean_curve = curves.mean(axis=0)
        sd_curve = curves.std(axis=0, ddof=1)
        low, high = confidence_interval(label, model, onset, metric)
        records.append({"panel": f"Figure4{letter}", "onset": onset, "model": model,
                        "metric": metric, "mean": aucs.mean(), "sd": aucs.std(ddof=1),
                        "ci_lower": low, "ci_upper": high, "n_boot": 100})
        ax.plot(GRID, mean_curve, color=color, linewidth=2,
                label=f"{label} {kind} (AUC = {aucs.mean():.3f}, 95% CI: {low:.3f}–{high:.3f})")
        ax.fill_between(GRID, np.clip(mean_curve - sd_curve, 0, 1),
                        np.clip(mean_curve + sd_curve, 0, 1), color=color, alpha=0.2)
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
    ax.text(-0.10, 1.06, letter, transform=ax.transAxes, fontsize=18, fontweight="bold",
            ha="left", va="bottom", clip_on=False)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    output = OUT / f"Figure4{letter}.png"
    size = PANEL_SIZE[letter]
    save_sized(fig, output, size)
    plt.close(fig)
    print("saved", output)
    return records


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for kind, onset, letter in [("ROC", "cos", "A"), ("PRC", "cos", "B"),
                                ("ROC", "hos", "C"), ("PRC", "hos", "D")]:
        records.extend(panel(kind, onset, letter))
    frame = pd.DataFrame(records)
    assert len(frame) == 12
    frame.to_csv(OUT / "fig4_metrics.csv", index=False)
    print("saved", OUT / "fig4_metrics.csv")
