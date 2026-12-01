# Next steps (Dec 1 – Dec 12, 2026)

> **Status (Dec 1, 2026):** M1, E1–E5, the test-set evaluation, figures, the report draft and the
> website are done. What remains is review by both members, revision and a fresh-clone check.

**Where we are.** The data side is finished: cleaning pipeline, cohort review, data dictionary,
EDA, baselines and CI are all in `main`. The modelling and experiment phases planned for
Oct 25 – Nov 28 have not started yet, so the remaining work is compressed into the 11 days before
the final report is due on **Saturday, Dec 12**.

**Targets to beat** (5×3 repeated CV on the training split):

| Task | Best baseline | Score |
|---|---|---|
| Retention rate | Random forest (untuned) | MAE 0.059, R² 0.61 |
| At-risk flag | Random forest (untuned) | ROC-AUC 0.906, avg. precision 0.74 |

---

## Plan

| Dates | Workstream | Lead | Deliverable |
|---|---|---|---|
| Dec 1–3 | **M1** Tune and compare models | Ayussh | `src/models.py`, `results/model_comparison.csv` |
| Dec 2–4 | **E1** Feature-group ablation | Meghana | `src/experiments/e1_ablation.py`, `results/e1_ablation.csv` |
| Dec 3–5 | **E2** Without sensitive features | Meghana | `results/e2_sensitive.csv`, per-group error table |
| Dec 4–6 | **E3** Cost-sensitive decisions | Meghana | `results/e3_costs.csv`, expected-cost curve |
| Dec 5–7 | **E4** Robustness · **E5** Error analysis | Ayussh | `results/e4_robustness.csv`, `results/e5_errors.csv` |
| Dec 7 | **T** Final test-set evaluation (once) | Both | `results/test_final.csv` |
| Dec 7–10 | **R1** Figures and full report draft | Both | `report/` draft |
| Dec 10–12 | **R2** Revision, reproducibility check, submit | Both | final PDF |

### M1 · Tune and compare models (Ayussh, Dec 1–3)
- Add `src/models.py` with one `Pipeline(make_preprocessor(), model)` per candidate.
- Regression: ridge, lasso, SVR (RBF), random forest, `HistGradientBoostingRegressor`.
- Classification: logistic (L2), SVM (RBF, `probability=False` + calibration later), random forest,
  `HistGradientBoostingClassifier`.
- Tune with `GridSearchCV`/`RandomizedSearchCV` inside the 5×3 repeated CV (nested, so reported
  scores are not optimistic). Keep `SEED = 42`.
- **Done when:** one comparison table (mean ± std) and the chosen model per task are written down.
  Optional MLP only if M1 finishes by Dec 3.

### E1 · Feature-group ablation (Meghana, Dec 2–4)
- For the best linear and best tree model: drop each of the 5 groups in `FEATURE_GROUPS`, and fit
  each group alone.
- Report ΔMAE / ΔR² and ΔAUC against the full model, with CV standard deviations.
- **Done when:** a bar chart of the drop in R² per group exists in `results/figures/`.

### E2 · Without sensitive features (Meghana, Dec 3–5)
- Retrain the chosen models without `SENSITIVE` (race/ethnicity shares, share women).
- Compare overall scores and errors per `CONTROL` group, per `HBCU`, and per region.
- **Done when:** a table shows whether removing the features changes accuracy or the gap between groups.

### E3 · Cost-sensitive decisions (Meghana, Dec 4–6)
- Calibrate probabilities with `CalibratedClassifierCV` (isotonic, inside CV).
- Bayes decision rule: flag a college when p(at-risk) > C_FP / (C_FP + C_FN).
- Sweep cost ratios C_FN : C_FP of 1, 2, 3, 5, 10; compare with the default 0.5 threshold.
- **Done when:** an expected-cost-vs-ratio curve and a reliability diagram exist.

### E4 · Robustness and E5 · Error analysis (Ayussh, Dec 5–7)
- E4: refit with the 68 flagged 0%/100% colleges included; score small colleges (≤ 500
  undergraduates) separately; repeat with 3 other seeds.
- E5: list the 20 largest residuals with `INSTNM`/`STABBR`; permutation importance for the chosen
  model; partial-dependence plots for SAT, Pell share and instructional spending.
- **Done when:** a short written summary of which colleges the model gets wrong and why.

### T · Final test-set evaluation (both, Dec 7)
- Freeze the model choice and threshold **before** this step, in a commit.
- Run the 348-college test set **once**; report bootstrap 95% confidence intervals.

### R1 / R2 · Report (both, Dec 7–12)
- Sections: introduction, data and cohort, methods, results (M1, E1–E5, T), limitations
  (timing mismatch, institution-level associations only), conclusion.
- Dec 10–11: fresh clone → `pip install -r requirements.txt` → `python -m src.run_all --skip-clean`
  → `python -m pytest`, all green.

---

## Engineering checklist
- [ ] Extend `src/run_all.py` with the model and experiment steps (and a `--fast` flag for CI).
- [ ] Tests: no test-split rows reach tuning; ablation covers every feature group; E3 threshold formula.
- [ ] Notebooks `02_models.ipynb` and `03_experiments.ipynb` for figures only (logic stays in `src/`).
- [ ] Update the README results table and roadmap statuses after each workstream.

## If we fall behind
Cut in this order: optional MLP → extra seeds in E4 → partial-dependence plots in E5.
M1, E1, E3 and the test-set evaluation are the core of the report and are not cut.
