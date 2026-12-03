import os

import numpy as np
import argparse
from sklearn import preprocessing, metrics
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from utils.utils_data import load_data, RandomizedGroupKFold, select_subgroup
from utils.patient_ids import load_patient_map, canonical_patient_ids
from utils.utils_evaluation import evaluate_multi, plot_prc, plot_roc, evaluate, model_explain_multiclass, \
    evaluate_binary, model_explain_binary
import pandas as pd
from tqdm import tqdm
from paths import ID, processed_data_path, label_data_path


def train_model(X_train, y_train, model_name, rs=99):
    # train model
    if model_name == 'xgboost':
        model = XGBClassifier(objective='binary:logistic',
                              booster='gbtree',
                              verbosity=0,
                              random_state=rs,
                              subsample=0.8,
                              use_label_encoder=False)
    elif model_name == 'catboost':
        model = CatBoostClassifier(verbose=0, random_state=rs)
    elif model_name == 'logistic':
        model = LogisticRegression(max_iter=1000,
                                   random_state=rs,
                                   penalty='l1',
                                   solver='liblinear')
    elif model_name == 'svm':
        model = SVC(probability=True, random_state=rs)
    elif model_name == 'mlp':
        model = MLPClassifier(max_iter=1000, random_state=rs)
    else:
        raise NotImplementedError('Please specify the model!!')

    model.fit(X_train, y_train)

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--random_state', type=int, default=0)
    parser.add_argument('--model', type=str, default='xgboost')  # 'catboost' or 'xgboost'
    parser.add_argument('--full_comorb', type=bool, default=False)
    parser.add_argument('--infection', type=str, default='hospital')
    parser.add_argument('--n_repeat', type=int, default=3)
    args = parser.parse_args()
    print(args)

    onset = 'cos' if args.infection == 'community' else 'hos'
    rerun_dir = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..', 'outputs', f'logs_xgboost_{onset}'
    ))
    model_dir = os.path.join(rerun_dir, 'models', 'AMR', args.model)
    os.makedirs(model_dir, exist_ok=True)

    # load data
    data_table = load_data(full_comorb=args.full_comorb)

    # use only cases with notes
    notes = pd.read_csv(os.path.join(processed_data_path, "deep_notes.csv"))
    data_table = data_table.reset_index()
    data_table = data_table[data_table["AID"].isin(notes["AID"].unique())]

    # filter based on infection instances
    if args.infection == 'community':
        data_table = data_table[data_table["infection_id"] == 0]
    elif args.infection == 'hospital':
        data_table = data_table[data_table["infection_id"] > 0]
    data_table = data_table.set_index(["PID", "AID", "infection_id"])

    # get labels
    data_table = data_table[~data_table.UN]  # exclude cases with unknown labels
    data = data_table.drop(columns=['SS', 'RS', 'RR', 'UN', 'GNB']).astype(float)
    patient_map = load_patient_map()
    patient_ids = canonical_patient_ids(data_table.reset_index()[ID['PID']], patient_map)
    data_table.loc[data_table.SS, 'label'] = 0
    data_table.loc[np.logical_or(data_table.RS, data_table.RR), 'label'] = 1
    labels = data_table['label'].astype(int)

    # Patient-disjoint split, including linked old/new PIDs.
    cv = RandomizedGroupKFold(groups=patient_ids.to_numpy(), n_splits=5, random_state=42)
    train_ix, test_ix = cv[0]
    X_train, y_train = data.iloc[train_ix].copy(), labels.iloc[train_ix]
    X_test, y_test = data.iloc[test_ix].copy(), labels.iloc[test_ix]

    # Fit Min-Max parameters using train only, then apply them to both splits.
    normalizer = preprocessing.MinMaxScaler()
    normalizer.fit(X_train)
    X_train.loc[:, :] = normalizer.transform(X_train)
    X_test.loc[:, :] = normalizer.transform(X_test)

    # Rebuild DeepAMR's expected test rows from labels, not stale version_0 results.
    keys = ['PID', 'AID', 'infection_id']
    ref = pd.read_csv(os.path.join(label_data_path, 'df_label_full.csv'))
    ref = ref[ref.AID.isin(notes.AID.unique()) & ~ref.UN]
    if args.infection == 'community':
        ref = ref[ref.infection_id == 0]
    elif args.infection == 'hospital':
        ref = ref[ref.infection_id != 0]
    ref_groups = canonical_patient_ids(ref.PID, patient_map)
    _, ref_test_ix = RandomizedGroupKFold(ref_groups.to_numpy(), n_splits=5, random_state=42)[0]
    ref = ref.iloc[ref_test_ix][keys + ['SS']].copy()
    ref['y_true'] = (~ref.pop('SS')).astype(int)
    test_keys = X_test.reset_index()[keys]
    assert len(ref) == len(test_keys) and set(map(tuple, ref[keys].values)) == set(map(tuple, test_keys.values)), \
        f"test set differs from DeepAMR split: {len(ref)} vs {len(test_keys)} rows"

    # train model
    models = []
    for i, rs in enumerate(tqdm(range(args.n_repeat))):
        model = train_model(X_train.values, y_train.values, model_name=args.model, rs=rs)
        model.save_model(os.path.join(model_dir, f'binary_rep_{rs}.json'))
        models.append(model)

    # evaluate model
    evaluate_binary(
        models, X_test, y_test, args,
        output_path=os.path.join(rerun_dir, f'subgroup_performance_{onset}.csv')
    )

    # siqi: save per-episode test predictions in DeepAMR's format and row order, for the paired bootstrap
    for rs, model in enumerate(models):
        pred = test_keys.copy()
        pred['y_true'] = y_test.values
        pred['y_prob'] = model.predict_proba(X_test.values)[:, 1]
        out = ref[keys + ['y_true']].merge(pred, on=keys, how='left', suffixes=('_ref', ''))
        assert (out['y_true_ref'] == out['y_true']).all(), "labels differ from DeepAMR"
        out['canonical_patient_id'] = canonical_patient_ids(out.PID, patient_map)
        d = os.path.join(rerun_dir, 'AMR', 'AggMM', f'version_{rs}')
        os.makedirs(d, exist_ok=True)
        out[keys + ['canonical_patient_id', 'y_true', 'y_prob']].to_csv(f'{d}/test_predictions.csv', index=False)
    print('saved test predictions to', rerun_dir)
