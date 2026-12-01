# Which Colleges Are at Risk? Predicting First-Year Retention at US Four-Year Institutions

**EECE 5644 Machine Learning and Pattern Recognition · Northeastern University · Fall 2026**
**Ayussh Srivastav · Meghana Coca**

---

## Abstract

Nearly one in three US first-year students does not return to the college where they started.
Using the October 2026 College Scorecard release, we predict the first-year retention rate of
1,737 four-year colleges from 25 institutional characteristics, and flag colleges in the bottom
quarter of retention. After comparing six regressors and five classifiers with nested
cross-validation, an RBF support vector regressor predicts retention with a test-set mean absolute
error of **6.1 percentage points** (95% CI 5.3–7.0), and a calibrated gradient-boosting
classifier ranks at-risk colleges with a test ROC-AUC of **0.885** (0.848–0.918). A Bayes decision
rule that weights a missed at-risk college three times as heavily as a false alarm catches
**84%** of at-risk test colleges and cuts expected cost by 29% relative to the default 0.5
threshold (cross-validated). Student-mix variables carry the most unique signal, demographic
features add a small but real amount, and errors concentrate in very small colleges. The models
are served in an interactive website for looking up colleges, running what-if scenarios and
building a watchlist.

---

## 1. Introduction

First-year retention is the earliest institution-level warning that students may not finish.
It varies widely: in our cohort the middle half of colleges retain between roughly 67% and 84%
of first-time, full-time students. We ask three questions:

1. **How predictable is retention from a college's reported profile, and which feature groups matter?** (M1, E1)
2. **How should predicted risk become a decision when missing an at-risk college costs more than a false alarm?** (E3)
3. **Do the models work equally well across institution types, and without race/ethnicity features?** (E2, E4)

The analysis is at the institution level. It describes associations between college
characteristics and retention, not causes, and it does not predict individual students.

## 2. Data and cohort

- **Source:** College Scorecard *Most Recent Institution-Level Data*, Oct 15 2026 release
  (6,278 institutions × 3,379 variables).
- **Cohort:** predominantly bachelor's-degree institutions (`PREDDEG = 3`) that report `RET_FT4`:
  1,805 colleges. The 68 with retention of exactly 0% or 100% are tiny or unusual and are excluded
  from training (kept for robustness check E4), leaving **1,737**.
- **Split:** stratified 80/20 by retention quartile → 1,389 training and 348 test colleges.
  The test split was read once, in Section 6.
- **Labels:** regression target `RET_FT4` (mean 0.745). Classification target *at risk* =
  retention ≤ 0.6734, the 25th percentile of the **training** split.
- **Features (25, five groups):** admissions (2), cost & spending (6), student mix (6),
  demographics (7), institution type (4). Outcome variables (completion, earnings, debt,
  repayment) are blocked by a prefix list enforced in code and tests.
- **Timing caveat:** retention describes the Fall 2023 entering cohort while most features
  describe 2024-25, so the models relate a college's *current* profile to its *recent* retention.

Full details: `docs/cohort_review.md`, `docs/data_dictionary.md`.

## 3. Methods

**Preprocessing** (fitted inside every CV fold): median imputation with missing-value indicators
(42% of colleges do not report SAT, and they retain 10 points less on average), `log1p` of
skewed dollar and count variables and standardization for linear/kernel/neural models, one-hot
encoding of control, region and locale.

**Model selection (M1).** Nested cross-validation: an outer repeated 5-fold loop (5 × 3 = 15
folds) scores each model, and an inner 3-fold grid search tunes its hyperparameters inside each
outer training fold, so reported scores are not inflated by tuning. Candidates: ridge, lasso,
SVR (RBF), random forest, histogram gradient boosting and an MLP for regression; logistic
regression, SVM (RBF), random forest, gradient boosting and an MLP for classification. The winner
per task (lowest MAE; highest ROC-AUC) was then re-tuned on the full training split.

**Experiments.** E1 drops each feature group, and fits each group alone, for the best linear and
best tree model. E2 refits the chosen models without the 7 demographic features and compares
errors by control, HBCU status, region and size using out-of-fold predictions. E3 calibrates
classifier probabilities with isotonic regression (5-fold, inside CV) and applies the Bayes rule
*flag if p > C_FP / (C_FP + C_FN)* for cost ratios C_FN : C_FP of 1, 2, 3, 5 and 10. E4 adds the
68 extreme colleges to training, re-runs with other seeds and scores colleges by size. E5 lists
the largest out-of-fold errors and computes permutation importance on held-out folds and partial
dependence for the final model.

**Final model.** SVR for retention and a calibrated gradient-boosting classifier for risk, with
the cost ratio fixed at 3 (threshold 0.25). All choices were written to
`results/final_config.json` before the test set was scored.

## 4. Model comparison (M1)

| Retention rate | MAE (pts) | R² |
|---|---|---|
| Predict the mean (baseline) | 10.50 ± 0.52 | −0.01 |
| Ridge (α ≈ 31.6) | 6.09 ± 0.25 | 0.590 |
| Lasso | 6.11 ± 0.27 | 0.586 |
| **SVR, RBF (C = 0.3, ε = 0.01, γ = 0.01)** | **5.67 ± 0.32** | 0.604 |
| Random forest | 5.81 ± 0.30 | 0.611 |
| Gradient boosting | 5.88 ± 0.28 | 0.597 |
| MLP | 7.15 ± 0.65 | 0.413 |

| At-risk flag | ROC-AUC | Avg. precision |
|---|---|---|
| Prior (baseline) | 0.500 | 0.25 |
| Logistic regression (C ≈ 0.32) | 0.895 ± 0.013 | 0.708 |
| SVM, RBF | 0.898 ± 0.014 | 0.731 |
| Random forest | 0.902 ± 0.015 | 0.734 |
| **Gradient boosting** | **0.904 ± 0.011** | 0.734 |
| MLP | 0.880 ± 0.032 | 0.686 |

Tuning improves every model family on its untuned baseline from the proposal stage, and every
model except the MLP cuts the error of the mean predictor by 42–46%. The non-linear models differ by
less than one standard deviation, so the choice among SVR, random forest and boosting matters
far less than the choice of features and decision rule. The MLP is the least stable model on
1,389 rows.

![Model comparison](../results/figures/model_comparison.png)

## 5. Experiments

### E1: Which feature groups carry the signal?

| Group removed → drop in R² (random forest) | | Group alone → R² | |
|---|---|---|---|
| Student mix | 0.056 | Student mix | 0.540 |
| Demographics | 0.015 | Demographics | 0.453 |
| Admissions | 0.012 | Cost & spending | 0.398 |
| Institution type | 0.004 | Admissions | 0.263 |
| Cost & spending | −0.002 | Institution type | 0.141 |

**Student mix** (Pell share, first-generation share, students 25+, part-time share, enrollment)
is the only group whose removal clearly hurts (ΔR² −0.056 forest, −0.063 ridge; ΔAUC −0.015),
and on its own it nearly matches the full model. Cost and spending variables are informative
alone (R² 0.40) but redundant given the other groups. The groups overlap heavily, which is why
most removals cost little.

![E1 ablation](../results/figures/e1_ablation.png)

### E2: Without sensitive features

| Features | MAE (pts) | R² | ROC-AUC | Avg. precision |
|---|---|---|---|---|
| All 25 | 5.58 | 0.618 | 0.909 | 0.745 |
| Without race/ethnicity and share women (18) | 5.88 | 0.592 | 0.888 | 0.693 |

Removing demographics costs 0.3 points of MAE and 0.021 of AUC: a real but modest loss.
The differences **between institution types** are far larger than the differences between
feature sets: MAE is 4.2 points at public colleges, 5.7 at private nonprofits and 13.2 at
for-profits (where 61% of colleges are at risk), and 8.4 at HBCUs against 5.4 elsewhere, with
or without the sensitive features. Mean signed error is within 0.8 points for every control type and every region with 100+
colleges except the Southwest (+1.3); the largest bias is at colleges with 500 or fewer
undergraduates, which the model over-predicts by 2.2 points on average.
Whether to keep demographic inputs is therefore a policy choice, a few tenths of a point of
accuracy against not conditioning on race or sex, rather than a fairness fix.

![E2 groups](../results/figures/e2_groups.png)

### E3: Cost-sensitive decisions

| C_FN : C_FP | Bayes threshold | Expected cost, Bayes | Expected cost, 0.5 | Recall, Bayes |
|---|---|---|---|---|
| 1 | 0.50 | 0.155 | 0.155 | 64% |
| 2 | 0.33 | 0.207 | 0.246 | 83% |
| **3** | **0.25** | **0.238** | 0.336 | **90%** |
| 5 | 0.17 | 0.325 | 0.518 | 93% |
| 10 | 0.09 | 0.377 | 0.971 | 97% |

Isotonic calibration lowers the Brier score from 0.112 to 0.105 and makes the reliability curve
follow the diagonal, which is what allows a threshold to be read as a probability. When a missed
at-risk college costs three false alarms, the Bayes threshold lowers expected cost by 29%; at a
ratio of 10 it lowers cost by 61% and catches 97% of at-risk colleges. The website lets users
choose the ratio and see the confusion matrix change.

![E3 decisions](../results/figures/e3_decisions.png)

### E4: Robustness

| Check | MAE (pts) | ROC-AUC |
|---|---|---|
| Main cohort (reference) | 5.66 | 0.905 |
| Training with the 68 0%/100% colleges added | 5.94 | 0.898 |
| Seeds 0 / 1 / 2 | 5.56 / 5.70 / 5.68 | 0.905 / 0.901 / 0.900 |
| ≤ 500 undergraduates (206) | 11.59 | 0.841 |
| 501–2,000 (517) | 5.34 | 0.878 |
| 2,001–10,000 (480) | 4.16 | 0.915 |
| > 10,000 (186) | 3.27 | 0.982 |

Results are stable across seeds (±0.07 points). Adding the extreme colleges makes predictions
for regular colleges worse, which supports excluding them. Error falls steadily with size: a
college with a few dozen first-year students can swing 20 points from a handful of students.

### E5: Error analysis

- **Largest errors** (`results/e5_errors.csv`): 18 of the 20 largest out-of-fold errors are at
  colleges with fewer than 3,000 undergraduates, most with under 200 (small yeshivas, Bible
  colleges, closing or online-transition institutions). The model mostly *over*-predicts them.
  The exceptions are a large online for-profit with unusually high reported retention and
  Tennessee State University, whose 33.5% is far below what its profile implies.
- **Importance:** for retention, enrollment, first-generation share, SAT average, in-state
  tuition and admission rate matter most; for the risk flag, enrollment, Black student share,
  tuition and faculty salary. Demographic shares rank high individually but the group adds
  little beyond student mix (E1), consistent with strong correlation between them.
- **Partial dependence:** predicted retention rises steadily with SAT average (about 72% at
  950 to 81% at 1,500), falls with first-generation share (78% at 14% first-generation to 71%
  at 52%) and more gently with Pell share, and rises with instructional spending, steeply up to
  about $10,000 per student and slowly after that.

![Importance](../results/figures/e5_importance.png)
![Partial dependence](../results/figures/partial_dependence.png)

## 6. Test-set results

Scored once on the 348 held-out colleges, with 2,000-sample bootstrap 95% intervals:

| Metric | Test | 95% CI | CV estimate |
|---|---|---|---|
| MAE | 6.09 pts | 5.29 – 7.01 | 5.67 |
| R² | 0.491 | 0.340 – 0.625 | 0.604 |
| ROC-AUC | 0.885 | 0.848 – 0.918 | 0.904 |
| Average precision | 0.698 | 0.604 – 0.792 | 0.734 |
| Recall at threshold 0.25 | 84% | 76 – 91% | 90% |
| Precision at threshold 0.25 | 56% | 47 – 65% | 58% |
| Brier score | 0.117 | 0.097 – 0.137 | 0.105 |

Every cross-validation estimate falls inside its test-set interval. Test scores are a little
lower, as expected for one sample of 348. R² drops more than MAE because a few test colleges
with extreme retention dominate the squared error (RMSE 10.2 points).

![Test set](../results/figures/test_predicted_vs_actual.png)

## 7. The Retention Risk website

`python -m app.server` serves a Flask website on the final models:

- **College lookup:** search any of the 1,805 colleges and see actual vs. predicted retention,
  the calibrated risk probability and flag, which inputs move the prediction (each input swapped
  for a typical college's value), and the six most similar colleges. Training colleges show
  out-of-fold predictions and test colleges show test predictions, so every number shown is one
  the model made without seeing that college.
- **What-if simulator:** start from a typical college or any real one, change the 25 inputs
  with sliders, and watch predicted retention, risk and the drivers update live.
- **Watchlist:** choose the cost ratio, see the resulting confusion matrix and expected-cost
  curve, then filter, sort and download the flagged colleges as CSV.
- **Model & evidence:** every table and chart from Sections 4–6, interactive.

## 8. Limitations

- **Associations, not causes.** Raising a college's SAT average in the simulator shows what the
  model associates with higher SAT, not what would happen if a college changed admissions.
- **Timing mismatch** between the Fall 2023 retention cohort and 2024-25 features.
- **Small colleges are noisy** and account for most large errors; their predictions deserve
  wide error bars.
- **One snapshot.** We use a single release; a panel across years would allow true forecasting.
- **First-generation share** dates from 2015-17 and may be stale for some colleges.

## 9. Conclusion

A college's reported profile predicts its first-year retention to within about 6 points and
identifies bottom-quarter colleges with an AUC near 0.89 on unseen data. Who a college enrolls
(student mix) carries the most signal that the other groups cannot replace. Calibrated
probabilities combined with an explicit cost ratio turn the classifier into a decision tool: at
a 3:1 cost ratio it catches over four in five at-risk colleges. Removing race/ethnicity
features costs only a little accuracy, while error gaps between institution types and sizes are
much larger and persist either way.

## Reproducibility

```
pip install -r requirements.txt
python -m src.run_all --skip-clean     # about 25 minutes on 8 cores; --fast for a quick run
python -m pytest                       # 21 tests
python -m app.server                   # http://127.0.0.1:5000
```

## References

1. National Student Clearinghouse Research Center (2024). *Persistence and Retention.*
2. US Department of Education. *College Scorecard* data and technical documentation.
3. Bound, J., Lovenheim, M. F., and Turner, S. (2010). Why have college completion rates declined? *AEJ: Applied Economics*, 2(3), 129–157.
4. Alyahyan, E., and Düştegör, D. (2020). Predicting academic success in higher education. *IJETHE*, 17(1), 3.
5. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
6. Zadrozny, B., and Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *KDD.*
