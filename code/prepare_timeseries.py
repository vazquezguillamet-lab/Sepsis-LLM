"""Merge the prepared four-hour vitals and labs for training."""
from os.path import join

import pandas as pd

from paths import processed_data_path, timeseries_path


def main():
    input_data_path = processed_data_path
    resample_window = "4H"
    print("Combining vitals and labs...")
    df_labs = pd.read_csv(join(input_data_path, "deep_labs_{}_organized.csv".format(resample_window)))
    df_vitals = pd.read_csv(join(input_data_path, "deep_vitals_{}_organized.csv".format(resample_window)))

    ratio_labs = df_labs.count() / len(df_labs)
    selected_labs = ratio_labs[ratio_labs > 0.01].index.tolist()

    ratio_vitals = df_vitals.count() / len(df_vitals)
    selected_vitals = ratio_vitals[ratio_vitals > 0.01].index.tolist()

    df_ts = pd.merge(df_vitals[selected_vitals], df_labs[selected_labs], how='outer',
                     on=['PID', 'AID', 'infection_id', 'time'])
    timeseries_path.parent.mkdir(exist_ok=True)
    df_ts.to_csv(timeseries_path, index=False)


if __name__ == "__main__":
    main()
