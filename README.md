# Credit Default Prediction — Classification

Predict whether a borrower will experience **serious delinquency (90+ days past
due) within two years** — the canonical finance classification problem. A
classical-ML refresher that re-exercises the things that actually matter in
production credit modelling: missing-value strategy, class imbalance, metric
choice, calibration, cost-aware thresholds, and interpretability.

## Why this dataset

The Kaggle *Give Me Some Credit* set (~150k rows) ships with the two hard things
baked in — unlike a clean toy dataset:

1. **Class imbalance** (~6.7% defaults) → accuracy is useless; you need
   ROC-AUC / PR-AUC, threshold tuning, and a cost-weighted confusion matrix.
2. **Missing values** (income, dependents) → imputation strategy, plus checking
   whether *missingness itself is predictive*.

Credit also needs a trustworthy **probability of default (PD)**, not just a
label — so calibration gets first-class treatment.

## Project layout

```
classification-credit-default/
├── README.md            ← you are here (setup + how to run)
├── GUIDE.md             ← concepts & techniques explained
├── requirements.txt
├── data/
│   └── README.md        ← how to obtain cs-training.csv
└── notebooks/
    └── credit_default_prediction.ipynb
```

## Quickstart

```bash
# from this folder
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook notebooks/credit_default_prediction.ipynb
```

Then **Run All**. The notebook runs **out of the box**: if `data/cs-training.csv`
is absent it generates a synthetic stand-in with imbalance *and informative
missingness* baked in. For a realistic run, drop the real CSV into `data/` first
(see `data/README.md`).

### Optional packages

`xgboost`, `lightgbm`, `imbalanced-learn` (SMOTE), and `shap` are **optional**.
The notebook detects what is installed and falls back to scikit-learn equivalents
(`HistGradientBoostingClassifier`, `class_weight`, permutation importance), so it
never hard-fails. Install them (see `requirements.txt`) for the full experience.

> The notebook ships **with executed outputs**. Numbers below are from the
> synthetic data; the real dataset gives similar lessons.

## What the notebook covers

| Step | What you do | Why it matters |
|------|-------------|----------------|
| EDA | Quantify imbalance; check if missingness predicts default | Accuracy is a trap; missingness can be signal |
| Preprocessing | Median impute **+ missingness indicator**, scale, stratified split | Keep the signal, avoid leakage |
| Logistic baseline | Plain vs `class_weight="balanced"` | Transparent, calibrated-ish workhorse |
| Imbalance | Class weights, threshold, SMOTE | It's a threshold/cost problem, not a ranking one |
| Boosting | XGBoost/LightGBM/HistGB | Strong tabular model |
| Metrics | ROC-AUC vs **PR-AUC** | PR-AUC is the honest view under imbalance |
| Calibration | Reliability curve, Brier, isotonic | Credit needs a real PD, not just a label |
| Cost threshold | Minimise expected cost (FN ≫ FP) | The decision that maps to money |
| Interpretability | SHAP / permutation importance | Drivers must be economically sensible |

## Representative results (synthetic run)

| Model | ROC-AUC | PR-AUC | Brier |
|-------|--------:|-------:|------:|
| LogReg (plain) | 0.735 | 0.364 | 0.076 |
| LogReg (balanced) | 0.735 | 0.363 | **0.192** ← weighting wrecks calibration |
| LogReg (balanced) + isotonic | 0.735 | 0.359 | **0.076** ← calibration restored |
| GradientBoosting | 0.730 | 0.348 | 0.190 |

Note how **AUC barely changes** with class weights while the **Brier score** (and
the confusion matrix) move a lot — the central lesson that imbalance is a
threshold/calibration problem more than a ranking one.

## Next steps

See the end of the notebook and `GUIDE.md` for stretch goals (hyperparameter
tuning with `average_precision` scoring, an expected-loss/profit curve, the
lighter German Credit dataset, or the Health Insurance Cross-Sell variant).
