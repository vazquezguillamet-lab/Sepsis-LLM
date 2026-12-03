#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

n_boot=${1:-100}
root=outputs
out=$root/results/bootstrap
if [[ $n_boot != 100 ]]; then
    out=${out}_n$n_boot
fi

configs=(configs/llm_*.yaml configs/deepamr_llm_*.yaml)
if (( ${#configs[@]} != 48 )); then
    echo "Expected 48 LLM configurations. Run from the repository root." >&2
    exit 1
fi

models=(deepamr_cos_labs deepamr_hos_labs xgboost_cos xgboost_hos)
for config in "${configs[@]}"; do
    name=${config##*/}
    models+=("${name%.yaml}")
done

for model in "${models[@]}"; do
    predictions=("$root/logs_$model/AMR/AggMM"/version_*/test_predictions.csv)
    if (( ${#predictions[@]} != 5 )); then
        echo "Expected five prediction files for $model." >&2
        exit 1
    fi
    for seed in {0..4}; do
        if [[ ! -s "$root/logs_$model/AMR/AggMM/version_$seed/test_predictions.csv" ]]; then
            echo "Missing predictions for $model, seed $seed." >&2
            exit 1
        fi
    done
done

mkdir -p "$root/results"
for model in "${models[@]:2}"; do
    onset=hos
    if [[ $model == *_cos* ]]; then
        onset=cos
    fi
    python analysis/paired_bootstrap.py --n_boot "$n_boot" \
        --deepamr "$root/logs_deepamr_${onset}_labs/AMR/AggMM"/version_*/test_predictions.csv \
        --llm "$root/logs_$model/AMR/AggMM"/version_*/test_predictions.csv \
        --out "$out/$model" > "${out}_$model.log" 2>&1
    echo "done $model"
done
