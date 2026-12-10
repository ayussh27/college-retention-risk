"""Paired significance tests between tuned models on identical CV folds.

Uses the Nadeau-Bengio corrected resampled t-test (variance inflated by 1/k + n_test/n_train
to account for overlapping training sets). Hyperparameters are the tuned values from
results/best_params.json, so this compares fixed configurations on the training split only.

    python -m src.significance      ->  results/significance.csv
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold
from sklearn.metrics import mean_absolute_error, roc_auc_score

from src import config as C
from src.models import build, load_best, training_data


def fold_scores(task, name, params, X, y, cv):
    out = []
    for tr, te in cv.split(X, y):
        m = build(task, name, params).fit(X.iloc[tr], y.iloc[tr])
        if task == "regression":
            out.append(mean_absolute_error(y.iloc[te], m.predict(X.iloc[te])))
        else:
            score = (m.predict_proba(X.iloc[te])[:, 1] if hasattr(m, "predict_proba")
                     else m.decision_function(X.iloc[te]))
            out.append(roc_auc_score(y.iloc[te], score))
    return np.array(out)


def corrected_t(diff, n_train, n_test):
    k = len(diff)
    var = diff.var(ddof=1) * (1 / k + n_test / n_train)
    t = diff.mean() / np.sqrt(var)
    return t, 2 * stats.t.sf(abs(t), k - 1)


def main():
    best = load_best()
    train, X = training_data()
    rows = []
    for task, y, chosen in [("regression", train[C.TARGET], "SVR (RBF)"),
                            ("classification", train["at_risk"], "Gradient boosting")]:
        cv = (RepeatedKFold(n_splits=5, n_repeats=3, random_state=C.SEED) if task == "regression"
              else RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=C.SEED))
        params = best[task]["params"]
        names = list(params)
        sc = {n: fold_scores(task, n, params[n], X, y, cv) for n in names}
        n_test = len(X) // 5
        for n in names:
            if n == chosen:
                continue
            d = sc[n] - sc[chosen]            # positive = chosen model has lower MAE / (AUC: chosen higher => negative)
            if task == "classification":
                d = sc[chosen] - sc[n]        # positive = chosen better
            t, p = corrected_t(d, len(X) - n_test, n_test)
            rows.append({"task": task, "chosen": chosen, "versus": n,
                         "mean diff (chosen better > 0)": d.mean(), "t": t, "p": p})
            print(task, chosen, "vs", n, f"diff={d.mean():+.4f} t={t:.2f} p={p:.3f}")
    pd.DataFrame(rows).to_csv(C.RESULTS / "significance.csv", index=False)


if __name__ == "__main__":
    main()
