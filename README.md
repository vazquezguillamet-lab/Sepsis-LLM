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

## Usage

Run all commands from the repository root. Outputs are written to `results/`.

```bash
# Preprocessing
python src/preprocessing/prepare_static.py
python src/preprocessing/prepare_timeseries.py
python src/preprocessing/prepare_notes.py emilyalsentzer/Bio_ClinicalBERT assessment 512 64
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
```
