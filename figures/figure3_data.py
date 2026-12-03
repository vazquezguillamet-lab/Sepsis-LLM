"""Build Figure 3 mean/SD data from outputs (five seeds)."""
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "outputs"
OUT = ROOT / "outputs" / "figures"
LLM_NAMES = {
    "Bio_ClinicalBERT": "BioClinicalBERT",
    "ClinicalBERT": "ClinicalBERT",
    "biogpt": "BioGPT",
    "Clinical-Longformer": "Clinical-Longformer",
    "Medical-Llama3-8B": "Medical-LLaMa3-8B",
}
NOTE_NAMES = {"hpi": "HPI", "assessment": "Assessment", "full": "Full H&P"}


def results(path):
    frame = pd.read_csv(path)
    assert len(frame) == 5, (path, len(frame))
    return frame


rows = []
for onset in ["cos", "hos"]:
    base = results(BATCH / f"logs_deepamr_{onset}_labs/AMR/AggMM/version_4/all_results.csv")
    for metric in ["auroc", "auprc"]:
        rows.append({"onset": onset, "kind": "DeepAMR", "note": "", "llm": "DeepAMR",
                     "metric": metric.upper(), "mean": base[f"test_{metric}"].mean(),
                     "sd": base[f"test_{metric}"].std()})
    for kind, prefix in [("LLM alone", "llm"), ("LLM + DeepAMR", "deepamr_llm")]:
        for raw_llm, display_llm in LLM_NAMES.items():
            for raw_note, display_note in NOTE_NAMES.items():
                path = BATCH / f"logs_{prefix}_{onset}_{raw_note}_{raw_llm}/AMR/AggMM/version_4/all_results.csv"
                if not path.exists():
                    continue
                frame = results(path)
                for metric in ["auroc", "auprc"]:
                    rows.append({"onset": onset, "kind": kind, "note": display_note,
                                 "llm": display_llm, "metric": metric.upper(),
                                 "mean": frame[f"test_{metric}"].mean(),
                                 "sd": frame[f"test_{metric}"].std()})

data = pd.DataFrame(rows)
assert len(data) == 100
assert data.groupby(["onset", "kind", "metric"]).size().to_dict() == {
    ("cos", "DeepAMR", "AUPRC"): 1, ("cos", "DeepAMR", "AUROC"): 1,
    ("cos", "LLM + DeepAMR", "AUPRC"): 12, ("cos", "LLM + DeepAMR", "AUROC"): 12,
    ("cos", "LLM alone", "AUPRC"): 12, ("cos", "LLM alone", "AUROC"): 12,
    ("hos", "DeepAMR", "AUPRC"): 1, ("hos", "DeepAMR", "AUROC"): 1,
    ("hos", "LLM + DeepAMR", "AUPRC"): 12, ("hos", "LLM + DeepAMR", "AUROC"): 12,
    ("hos", "LLM alone", "AUPRC"): 12, ("hos", "LLM alone", "AUROC"): 12,
}
OUT.mkdir(parents=True, exist_ok=True)
data.to_csv(OUT / "fig3_data.csv", index=False)
print(f"saved {OUT / 'fig3_data.csv'} ({len(data)} rows)")
