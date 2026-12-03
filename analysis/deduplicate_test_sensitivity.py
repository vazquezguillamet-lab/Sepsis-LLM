"""Evaluate existing unified-split predictions after removing duplicate infections.

No training or source-data changes. Both deterministic retention rules are
evaluated; neither uses predictions to choose which copy to retain.
Outputs contain aggregate results only, with no patient identifiers or dates.
"""
import argparse
from pathlib import Path
import os

import numpy as np
import pandas as pd

from paired_bootstrap import eval_auc, check_paired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    rerun = Path('outputs')
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    data = Path(os.environ.get("SEPSIS_DATA_ROOT", "inputs")) / "cohort_3_new" / "data_combined"
    labels = pd.read_csv(data / 'df_label_full.csv', dtype={'PID': str, 'AID': str})
    for c in ['admit_date', 'collection_date']:
        labels[c] = pd.to_datetime(labels[c], format='mixed', utc=True, errors='raise')
    keys = ['PID', 'AID', 'infection_id']
    assert not labels.duplicated(keys).any()
    rows, counts = [], []
    for onset in ['cos', 'hos']:
        baseline_path = rerun / f'logs_deepamr_{onset}_labs/AMR/AggMM/version_0/test_predictions.csv'
        ref = pd.read_csv(baseline_path, dtype={'PID': str, 'AID': str, 'canonical_patient_id': str})
        assert not ref.duplicated(keys).any()
        linked = ref.merge(labels[keys + ['admit_date', 'collection_date']], on=keys,
                           how='left', validate='one_to_one', sort=False)
        assert len(linked) == len(ref)
        assert linked[keys].equals(ref[keys])
        episode_key = ['canonical_patient_id', 'admit_date', 'collection_date']
        assert linked[episode_key].notna().all().all()
        linked['prefix'] = linked.PID.str[0]
        duplicate = linked.groupby(episode_key).prefix.transform('nunique').eq(2)
        pairs = linked[duplicate].groupby(episode_key)
        assert pairs.size().eq(2).all(), 'Expected one old and one new copy per infection'
        masks = {'original': np.ones(len(ref), dtype=bool)}
        for preferred, removed in [('retain_N', 'O'), ('retain_O', 'N')]:
            masks[preferred] = ~(duplicate & linked.prefix.eq(removed)).to_numpy()
        counts.append(dict(onset=onset, original_episodes=len(ref), duplicate_pairs=pairs.ngroups,
                           deduplicated_episodes=int(masks['retain_N'].sum())))
        files = sorted(rerun.glob(f'logs_*/AMR/AggMM/version_*/test_predictions.csv'))
        files = [f for f in files if f.parts[1] == f'logs_xgboost_{onset}' or
                 f.parts[1] == f'logs_deepamr_{onset}_labs' or
                 f.parts[1].startswith((f'logs_llm_{onset}_', f'logs_deepamr_llm_{onset}_'))]
        assert len(files) == 130, (onset, len(files))
        for f in files:
            d = pd.read_csv(f, dtype={'PID': str, 'AID': str, 'canonical_patient_id': str})
            check_paired(ref, d, str(baseline_path), str(f))
            assert np.isfinite(d.y_prob).all() and d.y_prob.between(0, 1).all()
            for rule, mask in masks.items():
                auroc, auprc = eval_auc(d.y_true.to_numpy()[mask], d.y_prob.to_numpy()[mask])
                rows.append(dict(onset=onset, model=f.parts[1][5:], seed=f.parent.name,
                                 rule=rule, episodes=int(mask.sum()), auroc=auroc, auprc=auprc))
    scores = pd.DataFrame(rows)
    summary = scores.groupby(['onset', 'model', 'rule'], as_index=False).agg(
        seeds=('seed', 'nunique'), episodes=('episodes', 'first'),
        auroc_mean=('auroc', 'mean'), auroc_sd=('auroc', 'std'),
        auprc_mean=('auprc', 'mean'), auprc_sd=('auprc', 'std'))
    assert summary.seeds.eq(5).all()
    original = summary[summary.rule.eq('original')][['model', 'auroc_mean', 'auprc_mean']]
    summary = summary.merge(original, on='model', validate='many_to_one', suffixes=('', '_original'))
    for metric in ['auroc', 'auprc']:
        summary[f'{metric}_change'] = summary[f'{metric}_mean'] - summary[f'{metric}_mean_original']
    # Compare each model with the same onset's DeepAMR under the same retention rule.
    base = summary[summary.model.eq('deepamr_' + summary.onset + '_labs')]
    base = base[['onset', 'rule', 'auroc_mean', 'auprc_mean']].rename(
        columns={'auroc_mean': 'baseline_auroc', 'auprc_mean': 'baseline_auprc'})
    summary = summary.merge(base, on=['onset', 'rule'], validate='many_to_one')
    for metric in ['auroc', 'auprc']:
        summary[f'difference_vs_deepamr_{metric}'] = summary[f'{metric}_mean'] - summary[f'baseline_{metric}']
    out.mkdir(parents=True)
    scores.to_csv(out / 'per_seed_metrics.csv', index=False)
    summary.to_csv(out / 'model_summary.csv', index=False)
    pd.DataFrame(counts).to_csv(out / 'episode_counts.csv', index=False)
    print(pd.DataFrame(counts).to_string(index=False))
    for onset in ['cos', 'hos']:
        x = summary[summary.onset.eq(onset) & summary.rule.ne('original')]
        print(onset.upper(), 'max absolute AUROC change:', x.auroc_change.abs().max(),
              'max absolute AUPRC change:', x.auprc_change.abs().max())
        print(summary[summary.onset.eq(onset) & summary.model.isin(
            [f'deepamr_{onset}_labs', f'xgboost_{onset}'])][
            ['model', 'rule', 'auroc_mean', 'auprc_mean', 'auroc_change', 'auprc_change']].to_string(index=False))
    print('Saved aggregate results:', out)
    print('No training. Original predictions and source data unchanged.')


if __name__ == '__main__':
    main()
