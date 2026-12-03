# Project decisions and research questions

## Problem and audience

Working title: Predicting telecom customer churn with interpretable and ensemble models.
The audience is a retention manager who needs evidence on identifying at-risk customers,
with enough technical detail for a supporting data scientist to reproduce the analysis.
The target is `churn`: 1 means churn and 0 means retained. No retention intervention,
causal effect, or financial saving can be established from this observational dataset.

## Dataset selection

Three official UCI dataset pages were inspected on 28 November 2026:

| Candidate | Suitability assessment |
|---|---|
| [Iranian Churn](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) | Selected: 3,150 records and a compact feature set; documented predictor/outcome timing makes the prediction scenario clearer. |
| [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) | Smaller supplied samples fit the recommended scale, but campaign/contact fields require careful availability decisions. |
| [Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) | Valid alternative with 12,330 sessions; more variables and session-level availability questions add scope. |

The selected source states that predictors summarise months 1–9 and churn is measured at
month 12. This is source documentation, not independently verified chronology: the CSV
contains no event timestamps or customer identifier. Its raw 14 columns comprise 13
predictors plus the target. No fabricated or synthetically enlarged data is used.

## Research questions fixed before fitting

1. How are complaints and usage patterns associated with subsequent churn in the training sample?
2. Does a nonlinear random forest outperform logistic regression on churn ranking and classification when identical predictor profiles cannot cross evaluation partitions?
3. How much does including status and calculated customer value change training CV performance, and what does this imply for reliance on fields with unresolved operational definitions?

RQ1 is descriptive, not causal. RQ2 uses the same splits and metrics for both algorithms.
RQ3 is a sensitivity analysis; it does not alter the predeclared primary feature set.

## Decisions made before test evaluation

- Primary features exclude `status` and `customer_value`. UCI describes all predictors as
  preceding the outcome, so these fields are not asserted to be proven leakage. However,
  account inactivity needs operational clarification and the customer-value formula is
  unspecified. Exclusion provides a conservative main comparison.
- Exclude `age_group` from the main model because age is already represented; retain it
  in the all-predictor sensitivity experiment.
- Keep `charge_amount` categorical, including observed level 10. Seven source records
  conflict with the documented 0–9 range; recoding them to 9 would invent a correction.
- No missing values occur. Imputers are defensive pipeline components, fitted within folds;
  they do not imply that missing data were discovered or values changed in this release.
- Preserve repeated rows because true customer IDs are unavailable. Identical core
  profiles are kept together in every split, including rows with contradictory labels.
  This reduces exact-profile leakage but cannot prove person-level independence.
- Retain extreme values unless there is evidence of error. IQR flags are reported, not
  used as an automatic deletion rule. This is particularly important for discrete age values.
- Use seed 42 for the outer split and models; seed 43 for inner CV. The first outer fold
  is selected in advance, without searching for favourable test performance.
- Use five training CV folds, AP selection, and a fixed classification threshold of 0.5.
- Logistic regression searches C in {0.1, 1, 10} and class weights in {none, balanced}.
  Other key settings: L2 penalty, lbfgs solver, maximum 4,000 iterations.
- Random forest uses 200 trees and searches depth in {unlimited, 8, 16}, leaf size in
  {1, 4}, and class weights in {none, balanced}. Gini splitting, square-root feature
  sampling, bootstrap sampling, and minimum split size 2 are retained defaults.
- One-hot encoding avoids assuming evenly spaced effects for the charge categories.
  Standardisation supports optimisation and regularisation in the linear model; retaining it in the shared forest
  preprocessing makes the comparison consistent without changing split ordering.
- A dummy prior model, equal-fold comparisons, complete search tables, cluster bootstrap
  intervals, and permutation importance provide additional evidence beyond headline scores.

## Limitations to retain in the eventual report

The source is a single telecom setting with unknown collection dates and limited provenance.
Random grouped evaluation is not a chronological backtest. Repeated profiles may represent
duplicate records or distinct customers; group splitting cannot resolve this. Excluding
uncertain fields trades information for a clearer prediction scenario. Class imbalance,
small subgroups, correlated usage variables, and finite test size limit interpretation.
Age-related fairness, temporal transportability, probability calibration, intervention
costs, and retention effectiveness have not been established. Do not claim deployment readiness.

## Mapping to the report template

Sections 1–2 can use the problem definition, data dictionary, audit, and training EDA.
Section 3 uses the design decisions and cited algorithm documentation. Section 4 uses
the fitted parameters, concise code excerpts, and training metrics. Section 5 uses CV,
test metrics, feature sensitivity, curves, and limitations. Section 6 requires evidence-based
conclusions plus the student's authentic learning reflection and certification evidence.

## Dataset-selection requirement rechecked — 1 December 2026

The current brief's Description permits any open data and explicitly lists UCI as an example.
Neither it nor the template restricts selection to datasets supplied on Moodle. The current
3,150-row dataset satisfies the stated row minimum; the disclosed duplicate-profile issue
remains a methodological limitation. Separate Moodle notices have not been inspected.
The course-material review is retained with the separate coursework report.
