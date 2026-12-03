# Technical findings from the first completed experiment

These findings come from the saved experiment outputs, not assumed or example results.
The primary experiment is complete. Report composition, personal reflection, certification
evidence, and repository publication remain separate work.

## Data quality and evaluation design

The downloaded file contains 3,150 rows, 13 predictors, and a binary target. There are 495
churn cases (15.71%) and 2,655 retained cases. No null values or negative numeric entries
were found. Absence of missingness does not mean the dataset is free of quality problems.

There are 300 repeated complete rows beyond the first occurrence, leaving 2,850 unique
complete records. Removing the target reveals 314 repeated full predictor profiles. The
ten-feature primary representation has 324 repeated profiles and 22 profiles with conflicting
labels. Repeated profiles may be duplicated records or genuinely different customers; the
source has no ID to decide. All source rows are retained, but matching core profiles cannot
cross training/test or CV boundaries. Consequently 3,150 rows should not be described as
3,150 verified independent customers. The source exceeds the assignment's raw-row minimum;
its effective independent information is lower.

Seven rows contain charge category 10 despite the source's stated range ending at 9.
That category is retained and encoded separately rather than silently changed. IQR checks
flag long-tailed values, but no evidence establishes that those observations are erroneous.

The predetermined grouped split yields 2,500 training and 650 test rows, approximately
79.4%/20.6%. Churn proportions are 15.76% and 15.54%. There is zero overlap of core
predictor profiles. Five grouped folds within the training partition drive hyperparameter
selection. The test set is evaluated only after that selection.

Evidence: `outputs/audit.json`, `outputs/split_manifest.csv`, `outputs/train_outlier_checks.csv`.

## Research question 1: complaints and usage

In training data, 155 of 191 customers with a complaint churned (81.15%), compared with
239 of 2,309 without a complaint (10.35%). This is a strong association; it does not show
that complaints cause churn or that resolving a complaint would prevent it.

The usage distributions show churn concentrated toward lower call usage and SMS activity.
Usage variables are correlated, so they should not be interpreted as independent drivers.
Post-evaluation permutation analysis identifies complaints as the strongest individual
predictor for the selected forest: permuting this feature reduces test AP by about 0.341
on average. Seconds of use and call frequency follow at about 0.102 and 0.098.
These are model-dependent associations, not causal effect sizes. Correlated predictors can
share importance, and the permutation standard deviations are not confidence intervals.

Evidence: `outputs/train_group_rates.csv`, `outputs/train_correlations.csv`,
`outputs/permutation_importance.csv`, and the EDA figures.

## Research question 2: algorithm comparison

| Model | Training CV AP | Test AP | Test precision | Test recall | Test F1 | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Dummy prior | 0.1575 | 0.1554 | 0.0000 | 0.0000 | 0.0000 | 0.8446 |
| Tuned logistic regression | 0.7423 | 0.7951 | 0.9615 | 0.4950 | 0.6536 | 0.9185 |
| Tuned random forest | 0.8991 | 0.9494 | 0.9310 | 0.8020 | 0.8617 | 0.9600 |

Classification metrics use a fixed threshold of 0.5; AP uses probability rankings across
thresholds. A dummy model achieves 84.46% accuracy while detecting no churners, illustrating
why accuracy alone is unsuitable here.

The forest was selected by training CV AP before inspecting these test results. It correctly
flags 81 of the 101 test churners, misses 20, and falsely flags 6 of 549 retained customers.
Logistic regression catches 50, misses 51, and falsely flags 2 retained customers. The
forest therefore detects more churners at the cost of four additional false positives.
Neither result establishes the economic value of a retention campaign.

The selected logistic model uses C=10 without class weighting. The selected forest uses
200 trees, depth limit 16, minimum leaf size 1, and no class weighting. Tuning gains are
small: baseline-to-tuned CV AP changes from 0.7402 to 0.7423 for logistic regression and
from 0.8971 to 0.8991 for the forest. Do not portray the search as a large improvement.

Forest training F1 is 0.9585 versus test F1 0.8617, showing a generalisation gap. Its test
AP also exceeds its CV mean; a favourable holdout sample is possible. Five hundred
profile-cluster bootstrap samples give test AP intervals of 0.912–0.974 for forest and
0.721–0.860 for logistic regression. The paired AP improvement is 0.154, with interval
0.096–0.222. These percentile intervals condition on the fitted models and current test
sample; they do not establish performance on a different operator or future time period.

Evidence: `outputs/cv_comparison.csv`, `outputs/metrics.csv`, `outputs/search_logistic.csv`,
`outputs/search_forest.csv`, `outputs/test_predictions.csv`, `outputs/bootstrap_intervals.csv`.

## Research question 3: uncertain feature sensitivity

Using the selected forest settings and the same training folds:

| Features | Mean CV AP |
|---|---:|
| Primary ten predictors | 0.8991 |
| Primary plus status | 0.9266 |
| Primary plus customer value | 0.8968 |
| All thirteen predictors | 0.9270 |

Status adds predictive information in this experiment. The customer-value field alone
does not improve the primary model under the tested configuration. This is not proof that
customer value is never useful, nor that status is leaked: UCI describes predictor timing
as prior to the outcome. The main model remains conservative until an operator verifies
the meaning and availability of inactivity status and the customer-value calculation.
These sensitivity results are training selection estimates, not an independent test comparison.

Evidence: `outputs/feature_sensitivity.csv`.

## Practical next steps

For the manager, the forest is the stronger candidate for further evaluation, while
logistic regression provides a useful simpler comparator. Before operational use, obtain
customer IDs, timestamped records, field definitions, and current data; evaluate a future
period; investigate subgroup performance and calibration; and define the cost of missed
churners versus unnecessary contact. Choose any business threshold using new development
data and assess intervention effectiveness separately. Preserve this completed holdout
as an evaluation record rather than repeatedly tuning against it.

For the coursework, the next step is to review and understand the code and connect these
findings into the report narrative. The technical evidence does not substitute for the
student's own learning reflection, certifications, or accurate AI disclosure.
