# Sepsis-LLM

## Repository structure

```
Sepsis-LLM/
├── configs/
├── src/
│   ├── paths.py
│   ├── preprocessing/
│   ├── models/
│   ├── training/
│   ├── statistics/
│   ├── tables/
│   ├── figures/
│   └── utils/
├── README.md
├── requirements.txt
└── LICENSE
```

## Requirements

```bash
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
```

Figure 3 is drawn with R (4.5.3) and the `ggplot2` (4.0.3) and `ragg` (1.5.2) packages.

## Input data

Patient data are not included in this repository. The code starts from processed files in `inputs/processed/` (or the folder set by `SEPSIS_DATA_ROOT`, which must contain `processed/`). Each sepsis episode is identified by `PID`, `AID`, and `infection_id` (0 for community-onset, 1 or higher for hospital-onset).

| File | Contents |
|---|---|
| `labels.csv` | One row per episode with `SS`, `RS`, `RR`, `UN`, `GNB`, and `patient_id` (all records of the same patient share one `patient_id`) |
| `deep_static.csv` | Static variables per episode |
| `demographics.csv` | `PID`, `AID`, `age_yrs` |
| `procedures.csv` | `AID`, `description`, `procedure_date` |
| `deep_vitals_4H_organized.csv`, `deep_labs_4H_organized.csv` | Vital signs and laboratory values in 4-hour windows (`PID`, `AID`, `infection_id`, `time`, then one column per variable) |
| `deep_timeseries_organized.csv` | Vital signs and laboratory values combined, used by XGBoost (same values as the file written by `prepare_timeseries.py`) |
| `deep_comorb_fam.csv` | ICD-10 comorbidity codes per admission |
| `deep_comorb_ori.csv` | Full ICD-10 codes per admission, used for Table 1 |
| `icd10_embeddings_128.csv` | Pretrained ICD-10 code embeddings |
| `deep_notes.csv` | History and physical notes per admission, with `hpi`, `assessment`, and `full` text columns |

## Usage

Run all commands from the repository root. Outputs are written to `results/`.

```bash
# Preprocessing
python src/preprocessing/prepare_static.py
python src/preprocessing/prepare_timeseries.py
python src/preprocessing/prepare_notes.py medicalai/ClinicalBERT hpi 512 64
python src/preprocessing/prepare_notes.py medicalai/ClinicalBERT assessment 512 64
python src/preprocessing/prepare_notes.py emilyalsentzer/Bio_ClinicalBERT hpi 512 64
python src/preprocessing/prepare_notes.py emilyalsentzer/Bio_ClinicalBERT assessment 512 64
python src/preprocessing/prepare_notes.py microsoft/biogpt hpi 512 64
python src/preprocessing/prepare_notes.py microsoft/biogpt assessment 512 64
python src/preprocessing/prepare_notes.py yikuan8/Clinical-Longformer hpi 512 64
python src/preprocessing/prepare_notes.py yikuan8/Clinical-Longformer assessment 512 64
python src/preprocessing/prepare_notes.py yikuan8/Clinical-Longformer full 512 64
python src/preprocessing/prepare_notes.py ruslanmv/Medical-Llama3-8B hpi 4096 8
python src/preprocessing/prepare_notes.py ruslanmv/Medical-Llama3-8B assessment 4096 8
python src/preprocessing/prepare_notes.py ruslanmv/Medical-Llama3-8B full 4096 1

# Training
for config in configs/*.yaml; do
    python src/training/run.py --config "$config" --task AMR
done
python src/training/train_xgboost.py --model xgboost --infection community --n_repeat 5
python src/training/train_xgboost.py --model xgboost --infection hospital --n_repeat 5

# Statistics
bash src/statistics/run_bootstrap.sh 100
python src/statistics/holm_adjust.py 100
python src/statistics/adult_subset.py

# Table 1
python src/tables/table1.py

# Figures
python src/figures/plot_figure2.py
python src/figures/figure3_data.py
Rscript src/figures/plot_figure3.R
python src/figures/combine_figure3.py
python src/figures/plot_figure4.py
```

The embeddings use the pooler output for ClinicalBERT and for the Bio_ClinicalBERT assessment notes, and the mean of the last hidden layer over all token positions, including padding, for the Bio_ClinicalBERT HPI notes.

`adult_subset.py` recalculates the test performance of the trained models in episodes from patients with a recorded age of 18 years or older, without retraining.

GPU training can produce different results even when the random seeds are fixed. In one rerun with the released code, we retrained all 50 neural network configurations using the five seeds used in the paper (0–4). The largest absolute differences in the five-seed means were 0.0102 for AUROC and 0.0071 for AUPRC. Across individual seeds, the largest differences were 0.0375 and 0.0484, respectively.
