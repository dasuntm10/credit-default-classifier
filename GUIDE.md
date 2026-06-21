# Concepts & Techniques — Credit Default Classification

A guided tour of the ideas behind every step in
`notebooks/credit_default_prediction.ipynb`. Read it alongside the notebook: each
section maps to a notebook section and explains the *why*, the trade-offs, and
when each choice generalises beyond this dataset.

---

## 1. Framing: probability of default (PD)

Credit default prediction is a **binary classification** problem, but in finance
the *label* is rarely the deliverable. Lenders need a calibrated **probability of
default** to price loans, compute expected loss, and set capital. That single
requirement drives two themes that distinguish this from a textbook classifier:

- you must judge **probability quality** (calibration), not just label accuracy;
- you must make decisions under **asymmetric costs** (a missed default hurts far
  more than a false alarm).

---

## 2. Missing data

Real credit data has gaps (here: `MonthlyIncome`, `NumberOfDependents`). How you
handle them depends on *why* they're missing:

| Mechanism | Meaning | Implication |
|-----------|---------|-------------|
| **MCAR** (completely at random) | missingness unrelated to anything | simple imputation is safe |
| **MAR** (at random) | missingness depends on *observed* features | impute conditioning on those features |
| **MNAR** (not at random) | missingness depends on the *unobserved* value itself | the *fact* of missingness is informative |

**Strategies:**

- **Median imputation** — fill with the column median. Robust to the heavy skew
  in income/debt (mean would be dragged by outliers). Fast, reasonable default.
- **Model-based imputation** — predict the missing value from other features
  (e.g. `IterativeImputer`). More powerful, more leakage-prone, slower.
- **Missingness indicator** — add a 0/1 column flagging "was this missing?"
  (`SimpleImputer(add_indicator=True)`). Essential when missingness is MNAR.

**Always check whether missingness predicts the target.** The notebook compares
the default rate when income is missing vs present — and in this data the missing
group defaults *more*. That makes it MNAR-ish: a borrower omitting income is a
signal in itself. Median-imputing without an indicator would silently discard
that signal.

**Leakage rule:** fit the imputer (its medians) on the **training fold only**,
inside the pipeline.

---

## 3. Class imbalance

Only ~7% of borrowers default. This breaks naive workflows:

- **Accuracy is useless.** "Predict no-one defaults" scores ~93% accuracy and
  catches zero defaults. Never report accuracy on imbalanced data.
- The model's *ranking* is often fine; what's wrong is the **decision threshold**
  and the **predicted probabilities' scale**. Treat imbalance as a
  threshold/cost/calibration problem first.

**Handling techniques:**

1. **Class weights** (`class_weight="balanced"`, `scale_pos_weight`). Up-weight
   the rare class in the loss so the model stops ignoring it. Cheap, no data
   duplication, and it doesn't change the dataset size. **Preferred when you need
   calibrated probabilities** — though even weighting distorts the probability
   scale (see §7), it's milder than resampling.
2. **Threshold tuning.** Keep the model; move the decision cutoff off 0.5 to hit
   a target recall or minimum cost (§8). Often the single most effective lever.
3. **Resampling.**
   - *Random oversampling / undersampling* — duplicate minority / drop majority.
   - **SMOTE** — synthesise new minority points by interpolating between near
     neighbours (avoids exact duplicates). Can boost recall, but **inflates
     predicted probabilities** because it changes the base rate the model trains
     on. Use mainly when you only need ranking, and **recalibrate afterward**.

**Critical pipeline point:** resample **inside cross-validation**, on the
training fold only — never resample before splitting (it leaks synthetic copies
into the test set). `imbalanced-learn`'s `Pipeline` enforces this.

---

## 4. Metrics for imbalanced classification

Start from the **confusion matrix** (TP, FP, TN, FN), then:

| Metric | Definition | Reads as | Use when |
|--------|-----------|----------|----------|
| **Precision** | TP/(TP+FP) | "of flagged defaults, how many were real" | false alarms are costly |
| **Recall (TPR)** | TP/(TP+FN) | "of real defaults, how many we caught" | misses are costly |
| **F1** | harmonic mean of P & R | single balance number | you want one threshold-dependent summary |
| **ROC-AUC** | area under TPR-vs-FPR | ranking quality, threshold-free | balanced-ish, or to compare rankers |
| **PR-AUC / AP** | area under precision-vs-recall | ranking quality on the **positive** class | **imbalanced data** |
| **Brier** | mean((p − y)²) | probability accuracy | you need calibrated PDs (§7) |

**ROC-AUC vs PR-AUC.** ROC can look flatteringly high under heavy imbalance
because the huge true-negative count keeps the false-positive *rate* low. The
**precision-recall curve ignores true negatives** and focuses on the rare
positives — so **PR-AUC is the more honest headline** here. The PR baseline isn't
0.5; it's the positive rate (~0.07).

The notebook's central observation: **ROC-AUC is nearly identical** for plain vs
class-weighted logistic regression, while the confusion matrix and Brier score
change a lot — proof that imbalance is a threshold/calibration story, not a
ranking story.

---

## 5. Logistic regression — the credit workhorse

Logistic regression models `P(default) = sigmoid(β·x)`. It's the industry default
for scorecards because it's **transparent** (each coefficient → an interpretable
**odds ratio**, `exp(β)`), naturally outputs a probability, and is easy to
monitor and defend to regulators.

- **Scale the features** (`StandardScaler`): the optimiser converges better and
  the L2 penalty treats coefficients fairly.
- **Regularize** (`C` is the inverse strength; smaller `C` = stronger penalty) to
  control variance and stabilise coefficients.
- `max_iter` may need raising for convergence on scaled, weighted data.

---

## 6. Gradient boosting

Gradient-boosted decision trees (XGBoost / LightGBM / scikit-learn
`HistGradientBoostingClassifier`) are the strong tabular benchmark: sequential
trees, each correcting the ensemble's residual errors. They capture
non-linearities and interactions automatically and handle missing values
natively (the histogram-based variants learn a default split direction for NaNs).

Imbalance knobs: `scale_pos_weight` (XGBoost), `class_weight="balanced"`
(LightGBM, and scikit-learn ≥1.2), or pass `sample_weight` at fit time on older
scikit-learn. Key hyperparameters: `learning_rate`, `n_estimators`/`max_iter`,
`max_depth`, and subsampling — tune with `RandomizedSearchCV` scoring on
`average_precision`.

---

## 7. Calibration — do the probabilities mean what they say?

A classifier is **calibrated** if, among cases it scores at 0.20, about 20%
actually default. Credit decisions (pricing, expected loss, capital) depend on
this far more than on the label.

- **Reliability (calibration) curve** — plot observed default fraction vs mean
  predicted probability per bin; the diagonal is perfect.
- **Brier score** — mean squared error of the probabilities; lower is better;
  combines calibration *and* sharpness.

**What breaks calibration:** anything that distorts the base rate the model sees.
**Class weighting** and especially **SMOTE** push probabilities upward (the
notebook shows the class-weighted logistic model's Brier jumping from ~0.076 to
~0.19, and SMOTE over-predicting the mean PD). **Fix it** by wrapping the model
in `CalibratedClassifierCV`:

- **Platt scaling** (`method="sigmoid"`) — fit a logistic on the scores; good for
  small data.
- **Isotonic regression** (`method="isotonic"`) — non-parametric, more flexible,
  needs more data.

The notebook recovers the Brier score back to ~0.076 with isotonic calibration
while keeping the recall benefit of class weighting — the best of both.

---

## 8. Cost-sensitive decisions

The 0.5 threshold assumes a false negative and a false positive cost the same.
In credit they don't: approving a loan that defaults (**FN**) can lose the whole
principal, while declining/flagging a good borrower (**FP**) costs only lost
margin or a review. Encode that asymmetry:

1. Define a **cost matrix** (the notebook uses FN = 10×, FP = 1×).
2. Compute **expected cost** = `FP·count(FP) + FN·count(FN)` across thresholds.
3. Pick the **minimum-cost threshold** — almost always below 0.5 when FN ≫ FP.

This converts an abstract probability into the decision that actually maps to
money. The natural extension is an **expected-loss / profit** curve:
`expected loss = PD × exposure-at-default × loss-given-default`, optimised over
the approve/decline boundary.

---

## 9. Interpretability — are the drivers sensible?

A production credit model must be *defensible*; "the boosting said so" doesn't
pass model risk review.

- **Logistic coefficients / odds ratios** — directly readable: `exp(β)` is the
  multiplicative change in odds per unit of a (scaled) feature.
- **Permutation importance** — shuffle a feature, measure the drop in a chosen
  score (the notebook uses `average_precision`); model-agnostic, computed on
  held-out data. Watch for correlated features sharing importance.
- **SHAP** — game-theoretic per-prediction attributions that respect
  interactions; the standard for "why did this borrower get this score". Use
  `TreeExplainer` on the boosted model.

The sanity check: top drivers should be **past delinquencies, revolving
utilization, and debt ratio** — economically sensible. If something odd ranks
first, suspect **leakage** or a data-quality problem (e.g. a feature that encodes
the outcome).

---

## 10. Validation pitfalls specific to credit

- **Stratified splits / CV** — preserve the default rate across folds
  (`StratifiedKFold`), or rare-class estimates get noisy.
- **Temporal leakage** — credit data is time-ordered. In production you must
  **validate out-of-time** (train on the past, test on the future); a random
  split can leak future information and overstate performance. (This notebook uses
  a random split for simplicity; flag this when moving to the real, dated data.)
- **Resampling/imputation inside CV folds only** — never fit them on the full
  dataset before splitting.
- **Population stability** — in deployment, monitor feature/score drift (PSI) and
  recalibrate as the borrower population shifts.

---

## Glossary

- **PD** — probability of default.
- **Calibration** — agreement between predicted probabilities and observed
  frequencies.
- **Brier score** — mean squared error of predicted probabilities.
- **SMOTE** — Synthetic Minority Over-sampling Technique.
- **Odds ratio** — `exp(β)`; multiplicative effect on the odds in logistic
  regression.
- **LGD / EAD** — loss-given-default / exposure-at-default, the other two pieces
  of expected loss.

## Further reading

- scikit-learn User Guide: *Probability calibration*, *Permutation importance*,
  *Imputation of missing values*, *Linear Models*.
- `imbalanced-learn` documentation — resampling done correctly inside pipelines.
- Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* (SHAP).
- *An Introduction to Statistical Learning* (James et al.) — chs. 4, 5, 8.
