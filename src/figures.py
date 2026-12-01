"""Report figures from the result CSVs:  python -m src.figures

Writes PNGs to results/figures/: model_comparison, e1_ablation, e2_groups, e3_decisions,
e5_importance, partial_dependence, test_predicted_vs_actual.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.features import load_cohort  # noqa: E402

R, FIG = C.RESULTS, C.RESULTS / "figures"
TEAL, CORAL, BLUE, GREY, INK = "#0b7a75", "#d4502a", "#3361c4", "#b8c4ce", "#112033"
GROUP_COLORS = {"admissions": BLUE, "cost_spending": TEAL, "student_mix": "#b07a0a",
                "demographics": "#8a9aa8", "institution_type": CORAL}
GROUP_LABELS = {"admissions": "Admissions", "cost_spending": "Cost & spending", "student_mix": "Student mix",
                "demographics": "Demographics", "institution_type": "Institution type"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 130})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def model_comparison(best):
    mc = pd.read_csv(R / "model_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, task, key, label in ((axes[0], "regression", "MAE", "MAE (retention points)"),
                                 (axes[1], "classification", "ROC-AUC", "ROC-AUC")):
        sub = mc[mc.task == task].sort_values(f"{key} mean", ascending=(key != "MAE"))
        colors = [TEAL if m == best[task]["chosen"] else GREY for m in sub.model]
        scale = 100 if key == "MAE" else 1
        ax.barh(sub.model, sub[f"{key} mean"] * scale, xerr=sub[f"{key} std"] * scale, color=colors, capsize=3)
        lo = (sub[f"{key} mean"] - 2 * sub[f"{key} std"]).min() * scale
        ax.set_xlim(lo * 0.97, None)
        ax.set_xlabel(label)
        ax.set_title("Retention rate" if task == "regression" else "At-risk flag")
    save(fig, "model_comparison")


def e1():
    df = pd.read_csv(R / "e1_ablation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, task, key in ((axes[0], "regression", "R2"), (axes[1], "classification", "ROC-AUC")):
        sub = df[(df.task == task) & (df.variant == "Without group")]
        kinds = sub.kind.unique()
        groups = list(GROUP_LABELS)
        y = np.arange(len(groups))
        for i, kind in enumerate(sorted(kinds)):
            s = sub[sub.kind == kind].set_index("group").reindex(groups)
            ax.barh(y + (i - 0.5) * 0.38, -s["delta vs all"], height=0.36,
                    color=TEAL if kind == "tree" else BLUE, label=f"{s.model.iloc[0]} ({kind})")
        ax.set_yticks(y, [GROUP_LABELS[g] for g in groups])
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlabel(f"Drop in {key} when the group is removed")
        ax.set_title("Retention rate" if task == "regression" else "At-risk flag")
        ax.legend(fontsize=8, frameon=False)
    save(fig, "e1_ablation")


def e2():
    g = pd.read_csv(R / "e2_groups.csv")
    g = g[g.grouping.isin(["Control", "Size"])]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels = g[g.features == "all"].apply(lambda r: f"{r.grouping}: {r.group} ({r.n})", axis=1).tolist()
    y = np.arange(len(labels))
    for i, (feat, col, name) in enumerate((("all", TEAL, "All features"),
                                           ("no_sensitive", BLUE, "Without sensitive features"))):
        ax.barh(y + (i - 0.5) * 0.38, g[g.features == feat].MAE * 100, height=0.36, color=col, label=name)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("MAE (retention points), cross-validated")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("E2: error by group, with and without sensitive features")
    save(fig, "e2_groups")


def e3():
    rel = pd.read_csv(R / "e3_reliability.csv")
    costs = pd.read_csv(R / "e3_costs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ls="--", color=GREY)
    for m, col in (("uncalibrated", GREY), ("calibrated", TEAL)):
        s = rel[(rel.model == m) & (rel.bin >= 0)]
        if len(s):
            ax.plot(s["mean predicted"], s["observed share"], "o-", color=col, label=m)
    ax.set_xlabel("Predicted probability of being at risk")
    ax.set_ylabel("Observed share at risk")
    ax.set_title("E3: reliability (cross-validated)")
    ax.legend(frameon=False)
    ax = axes[1]
    for rule, col, ls in (("Bayes threshold", TEAL, "-"), ("Default 0.5", CORAL, "-"),
                          ("Flag nobody", GREY, ":"), ("Flag everyone", GREY, "--")):
        s = costs[costs.rule == rule]
        ax.plot(s["cost ratio"], s["expected cost"], ls, marker="o", color=col, label=rule)
    ax.set_xlabel("Cost of a missed at-risk college / cost of a false alarm")
    ax.set_ylabel("Expected cost per college")
    ax.set_ylim(0, 1.0)
    ax.set_title("E3: expected cost by decision rule")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "e3_decisions")


def e5():
    imp = pd.read_csv(R / "e5_importance.csv")
    meta = __import__("app.meta", fromlist=["FEATURE_META"]).FEATURE_META
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, task, unit in ((axes[0], "regression", 100), (axes[1], "classification", 1)):
        s = imp[imp.task == task].head(12).iloc[::-1]
        ax.barh([meta[f]["label"] for f in s.feature], s.importance * unit, xerr=s["std"] * unit,
                color=[GROUP_COLORS[g] for g in s.group], capsize=2)
        ax.set_xlabel("Increase in MAE (points)" if task == "regression" else "Drop in ROC-AUC")
        ax.set_title("Permutation importance: " + ("retention" if task == "regression" else "at-risk flag"))
    save(fig, "e5_importance")

    curves = json.loads((R / "partial_dependence.json").read_text())
    feats = list(curves)[:6]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharey=True)
    for ax, f in zip(axes.flat, feats):
        ax.plot(curves[f]["x"], np.array(curves[f]["y"]) * 100, color=TEAL, lw=2)
        ax.set_title(meta[f]["label"], fontsize=10)
        if meta[f]["kind"] == "share":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted retention (%)")
    save(fig, "partial_dependence")


def test_scatter():
    df = load_cohort().merge(pd.read_csv(R / "predictions.csv"), on="UNITID")
    t = df[df.source == "test set"]
    cfg = json.loads((R / "final_config.json").read_text())
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    flagged = t.p_at_risk > cfg["threshold"]
    ax.scatter(t.pred_retention[~flagged], t[C.TARGET][~flagged], s=14, color=TEAL, alpha=.7, label="Not flagged")
    ax.scatter(t.pred_retention[flagged], t[C.TARGET][flagged], s=14, color=CORAL, alpha=.8, label="Flagged at risk")
    ax.plot([0.3, 1], [0.3, 1], ls="--", color=GREY)
    ax.axhline(cfg["at_risk_cutoff"], color=INK, lw=0.8, ls=":")
    ax.set_xlabel("Predicted retention")
    ax.set_ylabel("Actual retention")
    ax.set_title(f"Test set ({len(t)} colleges)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "test_predicted_vs_actual")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    best = json.loads((R / "best_params.json").read_text())
    model_comparison(best)
    e1()
    e2()
    e3()
    e5()
    test_scatter()
    print(f"wrote figures to {FIG.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
