import argparse
from pathlib import Path

import pandas as pd

LLM_NAMES = {
    "Bio_ClinicalBERT": "BioClinicalBERT",
    "ClinicalBERT": "ClinicalBERT",
    "biogpt": "BioGPT",
    "Clinical-Longformer": "Clinical-Longformer",
    "Medical-Llama3-8B": "Medical-LLaMa3-8B",
}
NOTE_NAMES = {"hpi": "HPI", "assessment": "Assessment", "full": "Full H&P"}


def seed_results(results, model):
    frame = pd.read_csv(results / f"logs_{model}/AMR/AggMM/version_4/all_results.csv")
    if len(frame) != 5:
        raise ValueError(f"Expected five seeds for {model}, found {len(frame)}")
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    results = Path(args.results)
    out = Path(args.out) if args.out else results / "figures"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for onset in ["cos", "hos"]:
        models = [("DeepAMR", "", "DeepAMR", f"deepamr_{onset}")]
        for kind, prefix in [("LLM alone", "llm"), ("LLM + DeepAMR", "deepamr_llm")]:
            for raw_llm, llm in LLM_NAMES.items():
                for raw_note, note in NOTE_NAMES.items():
                    model = f"{prefix}_{onset}_{raw_note}_{raw_llm}"
                    if (results / f"logs_{model}").exists():
                        models.append((kind, note, llm, model))
        for kind, note, llm, model in models:
            frame = seed_results(results, model)
            for metric in ["auroc", "auprc"]:
                rows.append({"onset": onset, "kind": kind, "note": note, "llm": llm, "metric": metric.upper(),
                             "mean": frame[f"test_{metric}"].mean(), "sd": frame[f"test_{metric}"].std()})

    data = pd.DataFrame(rows)
    counts = data.groupby(["onset", "kind", "metric"]).size()
    expected = {"DeepAMR": 1, "LLM alone": 12, "LLM + DeepAMR": 12}
    if len(data) != 100 or any(counts[key] != expected[key[1]] for key in counts.index):
        raise ValueError("Missing model results for Figure 3")
    data.to_csv(out / "figure3_data.csv", index=False)


if __name__ == "__main__":
    main()
