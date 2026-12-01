"""M1: tune and compare models with nested cross-validation.

Run from the project root:  python -m src.models  [--fast]

Outer loop: repeated 5-fold CV (5 x 3) on the training split gives honest scores.
Inner loop: 3-fold grid search picks hyperparameters inside each outer training fold.
After scoring, each model is tuned once more on the whole training split and its
hyperparameters are saved to results/best_params.json for the experiments and the
final model. The test split is never read here.
"""
import json
import os
import sys
import time

os.environ.setdefault("PYTHONWARNINGS", "ignore")  # silences convergence chatter in worker processes
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,  # noqa: E402
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import Lasso, LogisticRegression, Ridge  # noqa: E402
from sklearn.model_selection import (GridSearchCV, KFold, RepeatedKFold,  # noqa: E402
                                     RepeatedStratifiedKFold, StratifiedKFold, cross_validate)
from sklearn.neural_network import MLPClassifier, MLPRegressor  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import SVC, SVR  # noqa: E402

from src import config as C  # noqa: E402
from src.features import load_cohort, make_preprocessor  # noqa: E402

warnings.filterwarnings("ignore")

BEST_PARAMS_JSON = C.RESULTS / "best_params.json"
COMPARISON_CSV = C.RESULTS / "model_comparison.csv"

REG_SCORING = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
CLF_SCORING = {"ROC-AUC": "roc_auc", "Avg precision": "average_precision",
               "F1": "f1", "Precision": "precision", "Recall": "recall"}
# How the winner of each task is chosen (higher is better after sign flip).
SELECT_BY = {"regression": "MAE", "classification": "ROC-AUC"}
LINEAR = {"regression": ("Ridge", "Lasso"), "classification": ("Logistic regression",)}
TREES = ("Random forest", "Gradient boosting")


def candidates(task: str) -> dict:
    """name -> (estimator, needs_scaling, hyperparameter grid)."""
    s = C.SEED
    hgb_grid = {"model__learning_rate": [0.03, 0.08], "model__max_leaf_nodes": [8, 20],
                "model__min_samples_leaf": [10, 30], "model__l2_regularization": [0.0, 1.0]}
    rf_grid = {"model__max_features": [0.33, 0.6, 1.0], "model__min_samples_leaf": [1, 3, 8]}
    mlp_grid = {"model__hidden_layer_sizes": [(32,), (64, 32)], "model__alpha": [1e-3, 1e-2, 1e-1]}
    if task == "regression":
        return {
            "Ridge": (Ridge(), True, {"model__alpha": list(np.logspace(-2, 3, 11))}),
            "Lasso": (Lasso(max_iter=20000), True, {"model__alpha": list(np.logspace(-5, -1, 9))}),
            "SVR (RBF)": (SVR(), True, {"model__C": [0.1, 0.3, 1, 3], "model__epsilon": [0.01, 0.03],
                                        "model__gamma": ["scale", 0.01]}),
            "Random forest": (RandomForestRegressor(n_estimators=200, random_state=s), False, rf_grid),
            "Gradient boosting": (HistGradientBoostingRegressor(max_iter=400, early_stopping=False,
                                                                random_state=s), False, hgb_grid),
            "MLP": (MLPRegressor(max_iter=2000, early_stopping=True, random_state=s), True, mlp_grid),
        }
    return {
        "Logistic regression": (LogisticRegression(max_iter=5000), True,
                                {"model__C": list(np.logspace(-3, 2, 11))}),
        "SVM (RBF)": (SVC(), True, {"model__C": [0.3, 1, 3, 10], "model__gamma": ["scale", 0.01]}),
        "Random forest": (RandomForestClassifier(n_estimators=200, random_state=s), False,
                          {k: v for k, v in rf_grid.items()}),
        "Gradient boosting": (HistGradientBoostingClassifier(max_iter=400, early_stopping=False,
                                                             random_state=s), False, hgb_grid),
        "MLP": (MLPClassifier(max_iter=2000, early_stopping=True, random_state=s), True, mlp_grid),
    }


def shrink(grid: dict) -> dict:
    """Fast mode: keep only the first and last value of each hyperparameter."""
    return {k: (v if len(v) <= 2 else [v[0], v[-1]]) for k, v in grid.items()}


def build(task: str, name: str, params: dict | None = None, features=None) -> Pipeline:
    """Unfitted pipeline for a named candidate, optionally with tuned params and a feature subset."""
    est, scale, _ = candidates(task)[name]
    pipe = Pipeline([("prep", make_preprocessor(features, scale=scale)), ("model", est)])
    if params:
        pipe.set_params(**params)
    return pipe


def training_data():
    df = load_cohort()
    train = df[df["split"] == "train"].reset_index(drop=True)
    return train, train[C.FEATURES]


def outer_cv(task: str, repeats: int, seed: int = C.SEED):
    if task == "regression":
        return RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)


def summarize(scores: dict, scoring: dict) -> dict:
    row = {}
    for metric in scoring:
        vals = scores[f"test_{metric}"]
        if metric in ("MAE", "RMSE"):
            vals = -vals
        row[f"{metric} mean"], row[f"{metric} std"] = float(vals.mean()), float(vals.std())
    return row


def jsonable(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        if isinstance(v, tuple):
            v = list(v)
        out[k] = v
    return out


def from_json(params: dict) -> dict:
    return {k: (tuple(v) if k.endswith("hidden_layer_sizes") else v) for k, v in params.items()}


def load_best() -> dict:
    data = json.loads(BEST_PARAMS_JSON.read_text())
    for task in ("regression", "classification"):
        data[task]["params"] = {m: from_json(p) for m, p in data[task]["params"].items()}
    return data


def main(fast: bool = False) -> None:
    train, X = training_data()
    targets = {"regression": train[C.TARGET], "classification": train["at_risk"]}
    repeats = 1 if fast else 3
    rows, best = [], {}

    for task, y in targets.items():
        scoring = REG_SCORING if task == "regression" else CLF_SCORING
        inner_metric = "neg_mean_absolute_error" if task == "regression" else "roc_auc"
        inner = (KFold(3, shuffle=True, random_state=C.SEED) if task == "regression"
                 else StratifiedKFold(3, shuffle=True, random_state=C.SEED))
        print(f"\nM1 {task}: nested CV, outer 5 x {repeats}, inner 3-fold")
        best[task] = {"params": {}}
        for name, (_, _, grid) in candidates(task).items():
            if fast and name in ("MLP", "SVR (RBF)", "SVM (RBF)"):
                continue
            grid = shrink(grid) if fast else grid
            t0 = time.time()
            search = GridSearchCV(build(task, name), grid, cv=inner, scoring=inner_metric, n_jobs=1)
            scores = cross_validate(search, X, y, cv=outer_cv(task, repeats), scoring=scoring, n_jobs=-1)
            row = {"task": task, "model": name, **summarize(scores, scoring)}

            # Final hyperparameters for this model: one more search on the full training split.
            final = GridSearchCV(build(task, name), grid,
                                 cv=KFold(5, shuffle=True, random_state=C.SEED) if task == "regression"
                                 else StratifiedKFold(5, shuffle=True, random_state=C.SEED),
                                 scoring=inner_metric, n_jobs=-1).fit(X, y)
            best[task]["params"][name] = jsonable(final.best_params_)
            row["best params"] = json.dumps(jsonable(final.best_params_))
            rows.append(row)
            m = SELECT_BY[task]
            print(f"  {name:20s} {m} {row[f'{m} mean']:.4f} +/- {row[f'{m} std']:.4f}   "
                  f"({time.time() - t0:.0f}s)  {final.best_params_}")

    table = pd.DataFrame(rows)
    for task in targets:
        m = SELECT_BY[task]
        sub = table[table.task == task]
        lower_better = m == "MAE"
        pick = lambda names: (sub[sub.model.isin(names)]  # noqa: E731
                              .sort_values(f"{m} mean", ascending=lower_better).iloc[0].model)
        best[task]["chosen"] = pick(sub.model)
        best[task]["linear"] = pick(LINEAR[task])
        best[task]["tree"] = pick(TREES)
        print(f"{task}: chosen {best[task]['chosen']}  (best linear {best[task]['linear']}, "
              f"best tree {best[task]['tree']})")

    C.RESULTS.mkdir(exist_ok=True)
    table.round(4).to_csv(COMPARISON_CSV, index=False)
    best["fast"] = fast
    BEST_PARAMS_JSON.write_text(json.dumps(best, indent=2))
    print(f"wrote {COMPARISON_CSV.relative_to(C.ROOT)} and {BEST_PARAMS_JSON.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main(fast="--fast" in sys.argv)
