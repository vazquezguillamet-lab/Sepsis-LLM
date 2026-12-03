"""
Collect the paired-bootstrap results of the 48 LLM comparisons and apply Holm adjustment.
Holm families: onset (cos/hos) x comparison (LLM alone vs DeepAMR, DeepAMR+LLM vs DeepAMR) x metric (AUROC/AUPRC),
12 comparisons per family. XGBoost vs DeepAMR is a single comparison and is not included.
Usage (from the repository root): python analysis/holm_adjust.py 1000    (or 100)
Output: outputs/results/holm_n1000.csv (or holm_n100.csv)
"""
import os, sys, glob, numpy as np, pandas as pd

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj

n_boot = sys.argv[1] if len(sys.argv) > 1 else "100"
root = "outputs"
src = f"{root}/results/bootstrap" if n_boot == "100" else f"{root}/results/bootstrap_n{n_boot}"
rows = []
for f in sorted(glob.glob(f"{src}/*/bootstrap_summary.csv")):
    n = os.path.basename(os.path.dirname(f))
    if n.startswith("deepamr_llm_"): kind, rest = "DeepAMR+LLM", n[12:]
    elif n.startswith("llm_"): kind, rest = "LLM alone", n[4:]
    else: continue
    onset, note, llm = rest.split("_", 2)
    a = pd.read_csv(f"{root}/logs_{n}/AMR/AggMM/version_4/all_results.csv")
    s = pd.read_csv(f).set_index("metric")
    for m in ["auroc", "auprc"]:
        rows.append(dict(onset=onset, kind=kind, note=note, llm=llm, metric=m.upper(),
            seed_mean=a[f"test_{m}"].mean(), seed_sd=a[f"test_{m}"].std(),
            diff=s.loc[f"diff_{m}","mean"], ci_low=s.loc[f"diff_{m}","ci_lower"], ci_high=s.loc[f"diff_{m}","ci_upper"],
            p=s.loc[f"diff_{m}","p_value"]))
if len(rows) != 96:
    raise ValueError(f"Expected 96 results for Holm adjustment, found {len(rows)}")
df = pd.DataFrame(rows)
df["family_n"] = df.groupby(["onset","kind","metric"])["p"].transform("size")
if not df["family_n"].eq(12).all() or not df["p"].between(0, 1).all():
    raise ValueError("Expected 12 valid p-values in each Holm family")
df["p_holm"] = df.groupby(["onset","kind","metric"])["p"].transform(lambda s: holm(s.values))
df = df.sort_values(["onset","kind","metric","note","llm"])
df.to_csv(f"{root}/results/holm_n{n_boot}.csv", index=False)
pd.set_option("display.width", 200)
print(df.round(4).to_string(index=False))
