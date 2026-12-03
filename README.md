# Sepsis-LLM

This repository contains the analysis code for evaluating whether embeddings from clinical notes improve prediction of antimicrobial resistance in patients with gram-negative bloodstream infections. The workflow compares DeepAMR, note embeddings alone, DeepAMR with note embeddings, and XGBoost in community-onset and hospital-onset cohorts.

This release draft starts from the study's processed cohort tables and precomputed embeddings. Raw cohort construction is outside the current workflow. The code is adapted from the original [Sepsis-LLM project](https://github.com/HanyangLiu/sepsis-LLM). See [LICENSE](LICENSE) for its license and attribution.

## Environment

Use Python 3.9.25 in an isolated environment. Figure 3 also uses R 4.5.3, ggplot2 4.0.3, ragg 1.5.2, and the Nimbus Sans and DejaVu Sans fonts. The dependency file records the direct packages used by the analysis. The Medical-Llama3-8B embedding step requires an NVIDIA GPU with a CUDA-compatible PyTorch and bitsandbytes installation.

```bash
python -m pip install -r requirements.txt
```

## Study inputs

The study's data access route is the Washington University Becker Medical Library. Run the code with approved study data in your authorized computing environment. All commands below run from the repository root. The default input root is `inputs/`. Set `SEPSIS_DATA_ROOT` to an absolute path to use a separate data directory.

| Relative location | Required inputs |
| --- | --- |
| `cohort_3_new/data_combined/` | `df_label_full.csv`, `deep_static.csv`, `deep_labs_4H_organized.csv`, `deep_vitals_4H_organized.csv`, `deep_timeseries_organized.csv`, `deep_notes.csv`, `deep_comorb_codes_300.pickle`, `icd10_embeddings_128.csv`, `deep_comorb_fam.csv` and `deep_comorb_ori.csv` |
| `cohort_3_new/` and `cohort_3/original_data/` | `cohort3_procedures.csv` and `cohort3_demographics.csv` for each extract |
| `cohort_3_new/data_combined/` or repository-local `note_embeddings/` | One NumPy array per model and note-section combination, in the same row order as `deep_notes.csv`. Filenames follow `note_embeddings_<note>_<model-id-with-slash-replaced-by-underscore>.npy`. A repository-local array takes precedence. |

Place the restricted review table `label_corrections.csv` in the repository-local `data_v2/` directory. Its columns are `PID`, `collection_date` (minute precision), `label`, `GNB`, and `cristina_pair` (review pair number). Use only trusted pickle files. Clinical data, patient crosswalks, embeddings, checkpoints, and patient-level predictions must stay in the approved environment.

## Preprocessing used for the reported analyses

- **Vital signs and laboratory measurements.** The supplied four-hour tables were averaged into bins upstream. Bins were selected by their start time in the five days preceding episode culture collection. The final retained bin can include measurements recorded after collection. This repository merges those prepared tables for DeepAMR.
- **Missing time-series values.** The DeepAMR data loader forward-fills, then backward-fills, within each episode and sets remaining missing values to zero. This is the filled input used by the model alongside the observation mask.
- **Clinical notes.** The workflow uses the supplied admission H&P text and note sections. The upstream note assembly did not enforce a 48-hour note-entry window. Embedding generation in this repository uses the prepared note table.

## Reproduce the analysis

Prepare the patient crosswalk, corrected labels, static features, and four-hour time series.

```bash
mkdir -p data_v2
python code/make_patient_map.py
python code/fix_labels.py
python code/rebuild_intubation.py
python code/rebuild_static_raw.py
python code/prepare_timeseries.py
```

The neural data loader groups episodes by canonical patient ID for splitting and fits the normalization parameters on training observations. The XGBoost baseline reads the episode-level time series from the processed cohort.

Use the processed cohort's precomputed embeddings. The following commands regenerate the four arrays produced during the revision. The Medical-Llama3-8B commands load revision `82cb0a9d1d` in 8-bit mode.

```bash
python code/prepare_note_embeddings.py emilyalsentzer/Bio_ClinicalBERT assessment 512 64
python code/prepare_note_embeddings.py ruslanmv/Medical-Llama3-8B hpi 4096 8
python code/prepare_note_embeddings.py ruslanmv/Medical-Llama3-8B assessment 4096 8
python code/prepare_note_embeddings.py ruslanmv/Medical-Llama3-8B full 4096 1
```

Use a fresh `outputs/` directory for a complete training run. Each of the 50 neural configurations trains five seeds. Allocate a GPU for DeepAMR and DeepAMR plus LLM runs.

```bash
set -e
for config in configs/*.yaml; do
    python code/run.py --config "$config" --task AMR
done
python code/simple_ml.py --model xgboost --infection community --n_repeat 5
python code/simple_ml.py --model xgboost --infection hospital --n_repeat 5
```

Once the 52 model runs have complete predictions, run the 100-resample paired patient-level bootstrap, Holm correction, and deduplication sensitivity analysis.

```bash
bash analysis/run_bootstrap.sh 100
python analysis/holm_adjust.py 100
python analysis/deduplicate_test_sensitivity.py --out outputs/results/dedup_sensitivity
python analysis/calc_table1_rerun.py
python figures/figure2.py
python figures/figure3_data.py
Rscript figures/figure3.R
python figures/assemble_figure3.py
python figures/figure4.py
```

| Analysis | Output under `outputs/` |
| --- | --- |
| Table 1 cohort summaries | `results/table1_cos.csv`, `results/table1_hos.csv` |
| Paired AUROC and AUPRC estimates and confidence intervals | `results/bootstrap/<comparison>/bootstrap_summary.csv` |
| Holm-adjusted LLM comparisons for Supplemental Tables 3–4 | `results/holm_n100.csv` |
| Deduplicated test-set sensitivity analysis | `results/dedup_sensitivity/model_summary.csv` |
| Figure 2 SHAP panels and feature rankings | `figures/Figure2A.png`, `figures/Figure2B.png`, `figures/fig2_top_features.csv` |
| Figure 3 panels, assembled figure, and plot data | `figures/Figure3.png`, `figures/Figure3A.jpeg` through `figures/Figure3H.jpeg`, `figures/fig3_plotted_data.csv` |
| Figure 4 ROC and precision–recall panels | `figures/Figure4A.png` through `figures/Figure4D.png`, `figures/fig4_metrics.csv` |
