import numpy as np
import pandas as pd
from sklearn import metrics


def evaluate(model, X_test, y_test):
    y_prob = 1 - model.predict_proba(X_test)[:, 0]
    y_test[y_test > 0] = 1

    fpr, tpr, _ = metrics.roc_curve(y_test, y_prob)
    prec, rec, _ = metrics.precision_recall_curve(y_test, y_prob)

    return metrics.auc(fpr, tpr), metrics.auc(rec, prec)


def evaluate_binary(models, X_test, y_test, args, output_path=None):
    rows = []
    infection_ids = X_test.index.get_level_values('infection_id')
    for infection_instance in ['community', 'hospital']:
        selected = infection_ids == 0 if infection_instance == 'community' else infection_ids > 0
        X, y = X_test[selected], y_test[selected]
        if len(X) == 0:
            continue

        AUROC, AUPRC = [], []
        for i in range(args.n_repeat):
            auroc, auprc = evaluate(models[i], X.values, y.astype(int).values)
            AUROC.append(auroc)
            AUPRC.append(auprc)

        print('Number of instances tested {}...'.format(len(y)))
        print('Positive rate', "(%0.1f)" % (sum(y) / len(y) * 100))
        print("AU-ROC:", "%0.4f" % np.mean(AUROC), "(%0.4f)" % np.std(AUROC),
              "AU-PRC:", "%0.4f" % np.mean(AUPRC), "(%0.4f)" % np.std(AUPRC))

        rows.append({
            "n_instances": len(y),
            "fraction_in_set": len(y) / len(y_test),
            "positive_rate": sum(y) / len(y),
            "infection_instance": infection_instance,
            "auroc": "%0.2f" % np.mean(AUROC) + " (%0.3f)" % np.std(AUROC),
            "auprc": "%0.2f" % np.mean(AUPRC) + " (%0.3f)" % np.std(AUPRC),
            "auroc_mean": np.mean(AUROC),
            "auroc_std": np.std(AUROC),
            "auprc_mean": np.mean(AUPRC),
            "auprc_std": np.std(AUPRC)
        })

    df_results = pd.DataFrame.from_dict(rows, orient='columns')
    if output_path is not None:
        df_results.to_csv(output_path, index=False)

    return df_results
