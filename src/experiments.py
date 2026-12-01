"""Experiments E1-E5, all on the training split with cross-validation.

Run from the project root (after src.models):  python -m src.experiments  [--fast]

E1  feature-group ablation             -> results/e1_ablation.csv
E2  without sensitive features          -> results/e2_sensitive.csv, e2_groups.csv
E3  cost-sensitive Bayes decisions      -> results/e3_costs.csv, e3_reliability.csv
E4  robustness                          -> results/e4_robustness.csv
E5  error analysis                      -> results/e5_errors.csv, e5_importance.csv
Out-of-fold predictions for every training college -> results/oof_predictions.csv
"""
import os
import sys

os.environ.setdefault("PYTHONWARNINGS", "ignore")
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,  # noqa: E402
                             mean_absolute_error, r2_score, roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate  # noqa: E402

from src import config as C  # noqa: E402
from src.features import load_cohort  # noqa: E402
from src.models import build, load_best, outer_cv, summarize, training_data  # noqa: E402

warnings.filterwarnings("ignore")

COST_RATIOS = [1, 2, 3, 5, 10]   # cost of missing an at-risk college / cost of a false alarm
DEFAULT_RATIO = 3                # used by the final model and the website
REGION_LABELS = {0: "US service schools", 1: "New England", 2: "Mid East", 3: "Great Lakes",
                 4: "Plains", 5: "Southeast", 6: "Southwest", 7: "Rocky Mountains",
                 8: "Far West", 9: "Outlying areas"}
SIZE_BANDS = [(0, 500, "Up to 500"), (500, 2000, "501–2,000"), (2000, 10000, "2,001–10,000"),
              (10000, np.inf, "> 10,000")]


def bayes_threshold(ratio: float) -> float:
    """Flag when p > C_FP / (C_FP + C_FN), with C_FP = 1 and C_FN = ratio."""
    return 1.0 / (1.0 + ratio)


def expected_cost(y, p, threshold, ratio):
    flag = p > threshold
    fp = np.sum(flag & (y == 0))
    fn = np.sum(~flag & (y == 1))
    return (fp + ratio * fn) / len(y)


def size_band(ugds):
    for lo, hi, label in SIZE_BANDS:
        if lo < ugds <= hi or (lo == 0 and ugds <= hi):
            return label
    return "unknown"


def _score(pipe, X):
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def _one_fold(pipe, X, y, tr, te, task):
    m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
    return te, (m.predict(X.iloc[te]) if task == "regression" else _score(m, X.iloc[te]))


def oof(pipe, X, y, task, repeats=3, seed=C.SEED):
    """Out-of-fold predictions averaged over repeated 5-fold splits."""
    jobs = []
    for r in range(repeats):
        cv = (KFold(5, shuffle=True, random_state=seed + r) if task == "regression"
              else StratifiedKFold(5, shuffle=True, random_state=seed + r))
        jobs += [(tr, te) for tr, te in cv.split(X, y)]
    parts = Parallel(n_jobs=-1)(delayed(_one_fold)(pipe, X, y, tr, te, task) for tr, te in jobs)
    total = np.zeros(len(y))
    for te, pred in parts:
        total[te] += pred
    return total / repeats


def reg_metrics(y, pred):
    return {"MAE": mean_absolute_error(y, pred), "R2": r2_score(y, pred),
            "bias": float(np.mean(pred - y))}


def clf_metrics(y, score):
    if y.nunique() < 2:
        return {"ROC-AUC": np.nan, "Avg precision": np.nan}
    return {"ROC-AUC": roc_auc_score(y, score), "Avg precision": average_precision_score(y, score)}


# ---------------------------------------------------------------- E1
def e1_ablation(best, X, ys, repeats):
    print("\nE1 feature-group ablation")
    rows = []
    variants = [("All features", None, C.FEATURES)]
    for g, cols in C.FEATURE_GROUPS.items():
        variants.append(("Without group", g, [c for c in C.FEATURES if c not in cols]))
        variants.append(("Only group", g, cols))
    for task, y in ys.items():
        scoring = ({"MAE": "neg_mean_absolute_error", "R2": "r2"} if task == "regression"
                   else {"ROC-AUC": "roc_auc", "Avg precision": "average_precision"})
        for kind in ("linear", "tree"):
            name = best[task][kind]
            for variant, group, feats in variants:
                pipe = build(task, name, best[task]["params"][name], features=feats)
                s = cross_validate(pipe, X, y, cv=outer_cv(task, repeats), scoring=scoring, n_jobs=-1)
                rows.append({"task": task, "model": name, "kind": kind, "variant": variant,
                             "group": group or "", "n_features": len(feats), **summarize(s, scoring)})
            print(f"  {task:14s} {name}: done")
    df = pd.DataFrame(rows)
    key = {"regression": "R2 mean", "classification": "ROC-AUC mean"}
    df["delta vs all"] = np.nan
    for (task, model), sub in df.groupby(["task", "model"]):
        ref = sub.loc[sub.variant == "All features", key[task]].iloc[0]
        df.loc[sub.index, "delta vs all"] = sub[key[task]] - ref
    return df


# ---------------------------------------------------------------- E2
def group_table(frame, pred_col, score_col):
    rows = []
    groupings = {
        "Control": frame["CONTROL"].map(C.CONTROL_LABELS),
        "HBCU": frame["HBCU"].map({1.0: "HBCU", 0.0: "Not HBCU"}).fillna("Not HBCU"),
        "Region": frame["REGION"].map(REGION_LABELS),
        "Size": frame["UGDS"].apply(size_band),
    }
    for gname, labels in groupings.items():
        for label, idx in frame.groupby(labels).groups.items():
            sub = frame.loc[idx]
            if len(sub) < 10:
                continue
            rows.append({"grouping": gname, "group": label, "n": len(sub),
                         "at-risk share": sub["at_risk"].mean(),
                         **reg_metrics(sub[C.TARGET], sub[pred_col]),
                         **clf_metrics(sub["at_risk"], sub[score_col])})
    return pd.DataFrame(rows)


def e2_sensitive(best, train, X, ys, repeats):
    print("\nE2 sensitive features")
    no_sens = [c for c in C.FEATURES if c not in C.SENSITIVE]
    out = train[C.ID_COLS + ["CONTROL", "HBCU", "REGION", "UGDS", C.TARGET, "at_risk"]].copy()
    summary = []
    for label, feats in (("all", C.FEATURES), ("no_sensitive", no_sens)):
        r, c = best["regression"]["chosen"], best["classification"]["chosen"]
        out[f"pred_{label}"] = oof(build("regression", r, best["regression"]["params"][r], feats),
                                   X, ys["regression"], "regression", repeats)
        out[f"score_{label}"] = oof(build("classification", c, best["classification"]["params"][c], feats),
                                    X, ys["classification"], "classification", repeats)
        summary.append({"features": "All 25" if label == "all" else "Without race/ethnicity and share women",
                        "n_features": len(feats),
                        **reg_metrics(out[C.TARGET], out[f"pred_{label}"]),
                        **clf_metrics(out["at_risk"], out[f"score_{label}"])})
        print(f"  {label:13s} MAE {summary[-1]['MAE']:.4f}  AUC {summary[-1]['ROC-AUC']:.4f}")
    g_all = group_table(out, "pred_all", "score_all").assign(features="all")
    g_ns = group_table(out, "pred_no_sensitive", "score_no_sensitive").assign(features="no_sensitive")
    return pd.DataFrame(summary), pd.concat([g_all, g_ns], ignore_index=True), out


# ---------------------------------------------------------------- E3
def calibrated(best, features=None):
    c = best["classification"]["chosen"]
    base = build("classification", c, best["classification"]["params"][c], features)
    return CalibratedClassifierCV(base, method="isotonic", cv=5)


def e3_costs(best, X, y, repeats):
    print("\nE3 cost-sensitive decisions")
    p_cal = oof(calibrated(best), X, y, "classification", repeats)
    c = best["classification"]["chosen"]
    raw_pipe = build("classification", c, best["classification"]["params"][c])
    p_raw = oof(raw_pipe, X, y, "classification", repeats) if hasattr(raw_pipe, "predict_proba") else None

    rows = []
    prev = y.mean()
    for ratio in COST_RATIOS:
        t = bayes_threshold(ratio)
        for rule, thr in (("Bayes threshold", t), ("Default 0.5", 0.5)):
            flag = p_cal > thr
            tp, fp = np.sum(flag & (y == 1)), np.sum(flag & (y == 0))
            fn = np.sum(~flag & (y == 1))
            rows.append({"cost ratio": ratio, "rule": rule, "threshold": thr,
                         "expected cost": expected_cost(y.values, p_cal, thr, ratio),
                         "flagged share": flag.mean(), "recall": tp / max(tp + fn, 1),
                         "precision": tp / max(tp + fp, 1)})
        rows.append({"cost ratio": ratio, "rule": "Flag nobody", "threshold": 1.0,
                     "expected cost": ratio * prev, "flagged share": 0.0, "recall": 0.0, "precision": np.nan})
        rows.append({"cost ratio": ratio, "rule": "Flag everyone", "threshold": 0.0,
                     "expected cost": 1 - prev, "flagged share": 1.0, "recall": 1.0, "precision": prev})
    costs = pd.DataFrame(rows)

    bins = np.linspace(0, 1, 11)
    rel = []
    for name, p in (("calibrated", p_cal), ("uncalibrated", p_raw)):
        if p is None:
            continue
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        for b in range(10):
            m = idx == b
            if m.sum():
                rel.append({"model": name, "bin": b, "mean predicted": p[m].mean(),
                            "observed share": y.values[m].mean(), "n": int(m.sum())})
        rel.append({"model": name, "bin": -1, "mean predicted": np.nan, "observed share": np.nan,
                    "n": len(p), "brier": brier_score_loss(y, p),
                    "log loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))})
    for ratio in COST_RATIOS:
        r = costs[(costs["cost ratio"] == ratio)].set_index("rule")["expected cost"]
        print(f"  ratio {ratio:>2}: Bayes {r['Bayes threshold']:.3f}  vs 0.5 {r['Default 0.5']:.3f}")
    return costs, pd.DataFrame(rel), p_cal


# ---------------------------------------------------------------- E4
def e4_robustness(best, train, X, ys, oof_frame, repeats):
    print("\nE4 robustness")
    rows = []
    r, c = best["regression"]["chosen"], best["classification"]["chosen"]
    reg = build("regression", r, best["regression"]["params"][r])
    clf = build("classification", c, best["classification"]["params"][c])

    def score(pipe, task, y, extra=None, seed=C.SEED, reps=repeats):
        vals = []
        for tr, te in outer_cv(task, reps, seed).split(X, y):
            Xtr, ytr = X.iloc[tr], y.iloc[tr]
            if extra is not None:
                Xtr = pd.concat([Xtr, extra[0]]); ytr = pd.concat([ytr, extra[1]])
            m = clone(pipe)
            if "random_state" in m.named_steps["model"].get_params():
                m.set_params(model__random_state=seed)
            m.fit(Xtr, ytr)
            if task == "regression":
                vals.append(mean_absolute_error(y.iloc[te], m.predict(X.iloc[te])))
            else:
                vals.append(roc_auc_score(y.iloc[te], _score(m, X.iloc[te])))
        return np.mean(vals), np.std(vals)

    full = load_cohort(include_extreme=True)
    ext = full[full["split"] == "excluded_extreme"]
    for label, extra in (("Main cohort (reference)", None),
                         ("Train with the 68 0%/100% colleges added", "ext")):
        mae = score(reg, "regression", ys["regression"],
                    None if extra is None else (ext[C.FEATURES], ext[C.TARGET]))
        auc = score(clf, "classification", ys["classification"],
                    None if extra is None else (ext[C.FEATURES], ext["at_risk"]))
        rows.append({"check": "Cohort", "variant": label, "n": len(train),
                     "MAE": mae[0], "MAE std": mae[1], "ROC-AUC": auc[0], "ROC-AUC std": auc[1]})
    for seed in (0, 1, 2):
        mae = score(reg, "regression", ys["regression"], seed=seed, reps=1)
        auc = score(clf, "classification", ys["classification"], seed=seed, reps=1)
        rows.append({"check": "Random seed", "variant": f"seed {seed}", "n": len(train),
                     "MAE": mae[0], "MAE std": mae[1], "ROC-AUC": auc[0], "ROC-AUC std": auc[1]})
    sizes = oof_frame["UGDS"].apply(size_band)
    for _, _, label in SIZE_BANDS:
        sub = oof_frame[sizes == label]
        rows.append({"check": "College size (undergraduates)", "variant": label, "n": len(sub),
                     "MAE": mean_absolute_error(sub[C.TARGET], sub["pred_all"]),
                     **{"ROC-AUC": clf_metrics(sub["at_risk"], sub["score_all"])["ROC-AUC"]}})
    df = pd.DataFrame(rows)
    print(df[["check", "variant", "n", "MAE", "ROC-AUC"]].round(4).to_string(index=False))
    return df


# ---------------------------------------------------------------- E5
def _perm_fold(pipe, X, y, tr, te, scoring, seed):
    m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
    r = permutation_importance(m, X.iloc[te], y.iloc[te], scoring=scoring, n_repeats=5, random_state=seed)
    return r.importances_mean


def e5_errors(best, X, ys, oof_frame):
    print("\nE5 error analysis")
    f = oof_frame.copy()
    f["residual"] = f["pred_all"] - f[C.TARGET]
    f["abs residual"] = f["residual"].abs()
    top = f.sort_values("abs residual", ascending=False).head(20)
    top = top[["UNITID", "INSTNM", "STABBR", "CONTROL", "UGDS", C.TARGET, "pred_all", "residual"]]
    top = top.rename(columns={"pred_all": "predicted"})

    rows = []
    for task, scoring in (("regression", "neg_mean_absolute_error"), ("classification", "roc_auc")):
        name = best[task]["chosen"]
        pipe = build(task, name, best[task]["params"][name])
        y = ys[task]
        cv = (KFold(5, shuffle=True, random_state=C.SEED) if task == "regression"
              else StratifiedKFold(5, shuffle=True, random_state=C.SEED))
        imps = Parallel(n_jobs=-1)(delayed(_perm_fold)(pipe, X, y, tr, te, scoring, C.SEED)
                                   for tr, te in cv.split(X, y))
        imps = np.array(imps)
        for j, feat in enumerate(C.FEATURES):
            group = next(g for g, cols in C.FEATURE_GROUPS.items() if feat in cols)
            rows.append({"task": task, "feature": feat, "group": group,
                         "importance": imps[:, j].mean(), "std": imps[:, j].std()})
    imp = pd.DataFrame(rows).sort_values(["task", "importance"], ascending=[True, False])
    print(imp.groupby("task").head(5).round(4).to_string(index=False))
    return top, imp


def main(fast: bool = False) -> None:
    best = load_best()
    repeats = 1 if fast else 3
    train, X = training_data()
    ys = {"regression": train[C.TARGET], "classification": train["at_risk"]}

    e1 = e1_ablation(best, X, ys, repeats)
    e2_summary, e2_groups, oof_frame = e2_sensitive(best, train, X, ys, repeats)
    costs, rel, p_cal = e3_costs(best, X, ys["classification"], repeats)
    oof_frame["p_at_risk"] = p_cal
    e4 = e4_robustness(best, train, X, ys, oof_frame, repeats)
    top, imp = e5_errors(best, X, ys, oof_frame)

    R = C.RESULTS
    e1.round(5).to_csv(R / "e1_ablation.csv", index=False)
    e2_summary.round(5).to_csv(R / "e2_sensitive.csv", index=False)
    e2_groups.round(5).to_csv(R / "e2_groups.csv", index=False)
    costs.round(5).to_csv(R / "e3_costs.csv", index=False)
    rel.round(5).to_csv(R / "e3_reliability.csv", index=False)
    e4.round(5).to_csv(R / "e4_robustness.csv", index=False)
    top.round(5).to_csv(R / "e5_errors.csv", index=False)
    imp.round(6).to_csv(R / "e5_importance.csv", index=False)
    oof_frame[["UNITID", "pred_all", "score_all", "pred_no_sensitive", "score_no_sensitive", "p_at_risk"]] \
        .round(5).to_csv(R / "oof_predictions.csv", index=False)
    print("wrote results/e1-e5 CSVs and results/oof_predictions.csv")


if __name__ == "__main__":
    main(fast="--fast" in sys.argv)
