import os
import argparse
import numpy as np
import pandas as pd
from sklearn import metrics


ID_COLS = ["PID", "AID", "infection_id"]


def eval_auc(y_true, y_prob):
    valid_idx = ~np.isnan(y_prob)
    y_true = y_true[valid_idx]
    y_prob = np.clip(y_prob[valid_idx], 0, 1)

    fpr, tpr, _ = metrics.roc_curve(y_true, y_prob)
    auroc = metrics.auc(fpr, tpr)
    precision, recall, _ = metrics.precision_recall_curve(y_true, y_prob)
    auprc = metrics.auc(recall, precision)
    return auroc, auprc


def load_predictions(path):
    df = pd.read_csv(path, dtype={"PID": str, "AID": str, "patient_id": str})
    missing = [c for c in ID_COLS + ["y_true", "y_prob"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    patient_ids(df)
    return df


def patient_ids(df):
    column = "patient_id"
    ids = df[column]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any():
        raise ValueError(f"Missing or empty {column} values in predictions")
    if pd.DataFrame({"PID": df.PID, "patient": ids}).groupby("PID").patient.nunique().gt(1).any():
        raise ValueError("Inconsistent patient grouping in the prediction file.")
    return ids


def check_paired(df_ref, df_other, ref_path, other_path):
    if len(df_ref) != len(df_other):
        raise ValueError(f"Row counts differ: {ref_path} {len(df_ref)} vs {other_path} {len(df_other)}")
    for col in ID_COLS + ["y_true"]:
        if not np.array_equal(df_ref[col].to_numpy(), df_other[col].to_numpy()):
            n_diff = int((df_ref[col].to_numpy() != df_other[col].to_numpy()).sum())
            raise ValueError(f"Column '{col}' differs between {ref_path} and {other_path} ({n_diff} rows)")
    if not np.array_equal(patient_ids(df_ref).to_numpy(), patient_ids(df_other).to_numpy()):
        raise ValueError(f"Patient grouping differs between {ref_path} and {other_path}")


def eval_seeds(y_true, probs):
    scores = np.array([eval_auc(y_true, p) for p in probs])
    return scores[:, 0], scores[:, 1]


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return {
        "mean": values.mean(),
        "ci_lower": np.percentile(values, 2.5),
        "ci_upper": np.percentile(values, 97.5),
        "n_valid": len(values),
    }


def bootstrap_p(diffs):
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    p_low = (np.sum(d <= 0) + 1) / (len(d) + 1)
    p_high = (np.sum(d >= 0) + 1) / (len(d) + 1)
    return min(1.0, 2 * min(p_low, p_high))


def print_full_test(name, paths, aurocs, auprcs):
    print(f"--- {name} ({len(paths)} seeds) ---")
    for path, auroc, auprc in zip(paths, aurocs, auprcs):
        print(f"  AUROC {auroc:.4f}  AUPRC {auprc:.4f}  {path}")
    sd = (lambda x: np.std(x, ddof=1)) if len(paths) > 1 else (lambda x: np.nan)
    print(f"  mean  AUROC {np.mean(aurocs):.4f} (SD {sd(aurocs):.4f})  "
          f"AUPRC {np.mean(auprcs):.4f} (SD {sd(auprcs):.4f})")


def main():
    parser = argparse.ArgumentParser(description="Paired patient-level bootstrap comparison of a reference model and a comparison model")
    parser.add_argument("--deepamr", required=True, nargs="+",
                        help="test_predictions.csv of the reference model, one file per seed")
    parser.add_argument("--llm", required=True, nargs="+",
                        help="test_predictions.csv of the comparison model, one file per seed")
    parser.add_argument("--n_boot", type=int, default=100, help="number of bootstrap resamples")
    parser.add_argument("--seed", type=int, default=2026, help="random seed for the resamples")
    parser.add_argument("--out", default="results/statistics/bootstrap", help="output directory")
    args = parser.parse_args()

    dfs_base = [load_predictions(p) for p in args.deepamr]
    dfs_llm = [load_predictions(p) for p in args.llm]
    print(f"Loaded {len(dfs_base)} reference seed file(s) and {len(dfs_llm)} comparison seed file(s)")

    df_ref, ref_path = dfs_base[0], args.deepamr[0]
    for df, path in zip(dfs_base[1:] + dfs_llm, args.deepamr[1:] + args.llm):
        check_paired(df_ref, df, ref_path, path)

    y_true = df_ref["y_true"].to_numpy().astype(int)
    probs_base = np.stack([df["y_prob"].to_numpy().astype(float) for df in dfs_base])
    probs_llm = np.stack([df["y_prob"].to_numpy().astype(float) for df in dfs_llm])

    pids = patient_ids(df_ref).to_numpy()
    unique_pids, pid_codes = np.unique(pids, return_inverse=True)
    rows_by_pid = [np.flatnonzero(pid_codes == i) for i in range(len(unique_pids))]

    print(f"Test set: {len(df_ref)} episodes, {len(unique_pids)} patients, {y_true.sum()} positives")

    print("======= Full test set (no resampling) =======")
    print_full_test("Reference model", args.deepamr, *eval_seeds(y_true, probs_base))
    print_full_test("Comparison model", args.llm, *eval_seeds(y_true, probs_llm))

    rng = np.random.default_rng(args.seed)
    results = []
    for b in range(args.n_boot):
        sampled = rng.choice(len(unique_pids), size=len(unique_pids), replace=True)
        idx = np.concatenate([rows_by_pid[i] for i in sampled])
        y_b = y_true[idx]

        if len(np.unique(y_b)) < 2:
            print(f"[WARN] resample {b} has a single class; recorded as NaN")
            auroc_base = auprc_base = auroc_llm = auprc_llm = np.nan
        else:
            aurocs_base, auprcs_base = eval_seeds(y_b, probs_base[:, idx])
            aurocs_llm, auprcs_llm = eval_seeds(y_b, probs_llm[:, idx])
            auroc_base, auprc_base = aurocs_base.mean(), auprcs_base.mean()
            auroc_llm, auprc_llm = aurocs_llm.mean(), auprcs_llm.mean()

        results.append({
            "resample": b,
            "n_episodes": len(idx),
            "n_positive": int(y_b.sum()),
            "deepamr_auroc": auroc_base,
            "deepamr_auprc": auprc_base,
            "llm_auroc": auroc_llm,
            "llm_auprc": auprc_llm,
            "diff_auroc": auroc_llm - auroc_base,
            "diff_auprc": auprc_llm - auprc_base,
        })
    results = pd.DataFrame(results)

    summary = pd.DataFrame([
        {"metric": col, **summarize(results[col]),
         "p_value": bootstrap_p(results[col]) if col.startswith("diff_") else np.nan}
        for col in ["deepamr_auroc", "llm_auroc", "diff_auroc", "deepamr_auprc", "llm_auprc", "diff_auprc"]
    ])

    os.makedirs(args.out, exist_ok=True)
    results.to_csv(os.path.join(args.out, "bootstrap_results.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "bootstrap_summary.csv"), index=False)

    print(f"======= Paired bootstrap ({args.n_boot} patient-level resamples, seed {args.seed}) =======")
    print(f"Reference model:  {len(args.deepamr)} seed file(s)")
    print(f"Comparison model: {len(args.llm)} seed file(s)")
    print("Metrics are averaged over each model's seeds within every resample")
    print("diff = comparison model - reference model")
    for _, row in summary.iterrows():
        print(f"{row['metric']:<14} {row['mean']:.4f}  95% CI [{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]"
              f"  (n={int(row['n_valid'])})" + (f"  p={row['p_value']:.4f}" if not np.isnan(row['p_value']) else ""))
    print(f"Saved to {args.out}/bootstrap_results.csv and {args.out}/bootstrap_summary.csv")


if __name__ == "__main__":
    main()
