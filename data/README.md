# Data folder

The notebook looks for **`cs-training.csv`** in this folder. If it is not found,
the notebook generates a synthetic stand-in (with imbalance + informative
missingness baked in) so everything still runs — but use the real file for a
realistic refresher.

## Get the real dataset (recommended)

**Give Me Some Credit** (Kaggle):
<https://www.kaggle.com/c/GiveMeSomeCredit/data>

1. Download `cs-training.csv` (~7 MB, ~150,000 rows).
2. Drop it in this folder as `data/cs-training.csv`.
   (The notebook reads it with `index_col=0` to drop the unnamed row-id column.)

Expected columns:

| column | notes |
|--------|-------|
| `SeriousDlqin2yrs` | **target** — 1 = 90+ days past due within 2 years |
| `RevolvingUtilizationOfUnsecuredLines` | balance / credit limit |
| `age` | borrower age |
| `NumberOfTime30-59DaysPastDueNotWorse` | mild past delinquencies |
| `DebtRatio` | monthly debt payments / income |
| `MonthlyIncome` | **has missing values** |
| `NumberOfOpenCreditLinesAndLoans` | open credit lines |
| `NumberOfTimes90DaysLate` | serious past delinquencies |
| `NumberRealEstateLoansOrLines` | mortgages / HELOCs |
| `NumberOfTime60-89DaysPastDueNotWorse` | moderate past delinquencies |
| `NumberOfDependents` | **has missing values** |

Class balance is ~6.7% positive — the imbalance is the point.

## Lighter / alternative datasets (optional)

- **German Credit** (1,000 rows) — fast variant for a quick refresh:
  <https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data>
- **Health Insurance Cross-Sell** — insurance propensity modelling, large and
  imbalanced: <https://www.kaggle.com/datasets/anmolkumar/health-insurance-cross-sell-prediction>

> Keep raw data local — don't commit it.
