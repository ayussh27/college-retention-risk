"""Final models: fit on the whole training split, evaluate the test split once, save.

Run from the project root (after src.models and src.experiments):  python -m src.final

Writes
  models/regressor.joblib, models/classifier.joblib   fitted pipelines used by the website
  results/final_config.json                           frozen choices (models, params, threshold)
  results/test_final.csv                              test-set scores with bootstrap 95% intervals
  results/predictions.csv                             honest predictions for every college:
        training colleges -> out-of-fold (from src.experiments); test colleges -> final model
  results/partial_dependence.json                     curves for the website and report
"""
import json
import os

os.environ.setdefault("PYTHONWARNINGS", "ignore")
import warnings  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import partial_dependence  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,  # noqa: E402
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)

from src import config as C  # noqa: E402
from src.experiments import DEFAULT_RATIO, bayes_threshold, calibrated  # noqa: E402
from src.features import load_cohort  # noqa: E402
from src.models import build, load_best  # noqa: E402

warnings.filterwarnings("ignore")

MODELS_DIR = C.ROOT / "models"
PD_FEATURES = ["SAT_AVG", "PCTPELL", "PAR_ED_PCT_1STGEN", "UG25ABV", "INEXPFTE", "AVGFACSAL",
               "ADM_RATE", "PPTUG_EF"]
N_BOOT = 2000


def test_metrics(y, pred, y_bin, p, thr):
    flag = (p > thr).astype(int)
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": r2_score(y, pred),
        "ROC-AUC": roc_auc_score(y_bin, p),
        "Avg precision": average_precision_score(y_bin, p),
        "Brier": brier_score_loss(y_bin, p),
        "Precision": precision_score(y_bin, flag, zero_division=0),
        "Recall": recall_score(y_bin, flag),
        "F1": f1_score(y_bin, flag),
        "Flagged share": flag.mean(),
    }


def main() -> None:
    best = load_best()
    df = load_cohort(include_extreme=True)
    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    r, c = best["regression"]["chosen"], best["classification"]["chosen"]
    thr = bayes_threshold(DEFAULT_RATIO)

    # Freeze every choice before looking at the test split.
    config = {"regressor": r, "regressor_params": best["regression"]["params"][r],
              "classifier": c, "classifier_params": best["classification"]["params"][c],
              "calibration": "isotonic, 5-fold", "cost_ratio": DEFAULT_RATIO, "threshold": thr,
              "at_risk_cutoff": float(train[C.TARGET].quantile(C.AT_RISK_QUANTILE)),
              "n_train": len(train), "n_test": len(test)}
    (C.RESULTS / "final_config.json").write_text(json.dumps(config, indent=2, default=list))

    reg = build("regression", r, best["regression"]["params"][r]).fit(train[C.FEATURES], train[C.TARGET])
    clf = calibrated(best).fit(train[C.FEATURES], train["at_risk"])
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(reg, MODELS_DIR / "regressor.joblib", compress=3)
    joblib.dump(clf, MODELS_DIR / "classifier.joblib", compress=3)

    # The single test-set evaluation.
    y, yb = test[C.TARGET].values, test["at_risk"].values
    pred = reg.predict(test[C.FEATURES])
    p = clf.predict_proba(test[C.FEATURES])[:, 1]
    point = test_metrics(y, pred, yb, p, thr)
    rng = np.random.default_rng(C.SEED)
    boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if yb[i].min() == yb[i].max():
            continue
        boots.append(test_metrics(y[i], pred[i], yb[i], p[i], thr))
    boots = pd.DataFrame(boots)
    table = pd.DataFrame({"metric": list(point), "value": list(point.values()),
                          "ci low": [boots[m].quantile(0.025) for m in point],
                          "ci high": [boots[m].quantile(0.975) for m in point]})
    table.round(4).to_csv(C.RESULTS / "test_final.csv", index=False)
    print("Test set (348 colleges), with bootstrap 95% intervals:")
    print(table.round(4).to_string(index=False))

    # Honest predictions for every college.
    oof = pd.read_csv(C.RESULTS / "oof_predictions.csv")
    rows = [pd.DataFrame({"UNITID": oof.UNITID, "pred_retention": oof.pred_all,
                          "p_at_risk": oof.p_at_risk, "source": "cross-validated"}),
            pd.DataFrame({"UNITID": test.UNITID.values, "pred_retention": pred,
                          "p_at_risk": p, "source": "test set"})]
    ext = df[df["split"] == "excluded_extreme"]
    rows.append(pd.DataFrame({"UNITID": ext.UNITID.values,
                              "pred_retention": reg.predict(ext[C.FEATURES]),
                              "p_at_risk": clf.predict_proba(ext[C.FEATURES])[:, 1],
                              "source": "outside cohort"}))
    pd.concat(rows).round(5).to_csv(C.RESULTS / "predictions.csv", index=False)

    # Partial dependence of predicted retention on key features (final regressor).
    curves = {}
    Xtr = train[C.FEATURES]
    for feat in PD_FEATURES:
        lo, hi = Xtr[feat].quantile([0.03, 0.97])
        grid = np.linspace(lo, hi, 30)
        res = partial_dependence(reg, Xtr, [feat], custom_values={feat: grid}, kind="average")
        curves[feat] = {"x": [float(v) for v in res["grid_values"][0]],
                        "y": [float(v) for v in res["average"][0]]}
    (C.RESULTS / "partial_dependence.json").write_text(json.dumps(curves))
    print("wrote models/*.joblib, results/final_config.json, test_final.csv, predictions.csv, "
          "partial_dependence.json")


if __name__ == "__main__":
    main()
