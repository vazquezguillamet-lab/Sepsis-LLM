import pandas as pd
import numpy as np
from os.path import join
from paths import processed_data_path, ID, prepared_path


def load_data(full_comorb=False):
    # initial table
    labels_raw = pd.read_csv(join(processed_data_path, 'labels.csv'))
    data_table = labels_raw[[ID['PID'], ID['AID'], 'infection_id', 'SS', 'RS', 'RR', 'UN', 'GNB', 'patient_id']]

    static = pd.read_csv(join(prepared_path, 'static_features.csv'))
    data_table = data_table.merge(static, how='left', on=[ID['PID'], ID['AID'], 'infection_id'])

    # load time series
    ts = pd.read_csv(join(processed_data_path, 'deep_timeseries_organized.csv'))
    ts_table = ts.groupby([ID['PID'], ID['AID'], 'infection_id'])[ts.columns[4:]].mean().reset_index()
    data_table = data_table.merge(ts_table, how='left', on=[ID['PID'], ID['AID'], 'infection_id']).fillna(0)

    # load comorbidities
    if full_comorb:
        comorb = pd.read_csv(join(processed_data_path, 'deep_comorb_ori.csv'))
    else:
        comorb = pd.read_csv(join(processed_data_path, 'deep_comorb_fam.csv'))
    data_table = data_table.merge(comorb.drop_duplicates(), how='left', on=[ID['AID']]).fillna(0)

    return data_table.set_index([ID['PID'], ID['AID'], 'infection_id'])


def RandomizedGroupKFold(groups, n_splits, random_state=None):  # noqa: N802
    """
    Random analogous of sklearn.model_selection.GroupKFold.split.
    :return: list of (train, test) indices
    """
    groups = pd.Series(groups)
    ix = np.arange(len(groups))
    unique = np.unique(groups)
    np.random.RandomState(random_state).shuffle(unique)
    result = []
    for split in np.array_split(unique, n_splits):
        mask = groups.isin(split)
        train, test = ix[~mask], ix[mask]
        result.append((train, test))

    return result
