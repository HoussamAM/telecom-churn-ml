# Understanding the churn project

This guide explains the existing experiment and connects each decision to its code and
evidence. It is a study guide, not a finished assessment report or a claim that the student
has already reviewed the work. No new model experiment was needed to produce it.

## 1. The question we are answering

We are investigating whether recorded customer characteristics can help identify customers
who subsequently leave a telecom provider. Leaving is called churn. This is binary
classification: the outcome has two categories, churn (1) and no churn (0).

The dataset contains historical outcomes. During training, the algorithm receives both
the customer characteristics, called features or X, and the known outcome, called the
target or y. It learns a relationship between them. During prediction, it receives only X.
We then compare its prediction with the known outcome to assess its performance.

The project is intended to inform a retention manager. Identifying risk does not establish
that contacting someone will prevent churn. That would require evidence about an intervention.

Read `docs/project_decisions.md` for the three research questions and `docs/data_dictionary.csv`
for the meaning of every original column.

## 2. One dataset, with different roles for its rows

There are 3,150 source rows. We reserved 650 for final testing and used 2,500 for development.
Within those 2,500, five-fold cross-validation repeatedly fits on four folds and validates
on the remaining fold. Each training row serves as validation data once per candidate
configuration. Those validation folds are portions of the training partition, not additional
datasets. Group sizes mean fold sizes are not necessarily identical.

Cross-validation helps select settings without choosing them according to final test results.
After selection, the model is fitted on all 2,500 training rows and evaluated on the 650
held-out rows. The same partitions are used for both algorithms.

The split is stratified: it tries to retain similar churn proportions. It is also grouped:
identical core feature profiles must remain together. We chose the first outer fold and
seeds in advance, rather than trying many splits and reporting the most favourable one.

Code: `profile_groups()` and `make_splits()` in `src/churn.py`.
Evidence: `outputs/split_manifest.csv`.

## 3. Why repeated profiles matter

Suppose two rows have exactly the same predictor values. If one enters training and the
other enters testing, the test can partly reward recognition of a profile already seen.
This can make the evaluation more optimistic than performance on new profiles.

The source contains 300 repeated complete rows beyond their first occurrence. With the
ten primary predictors, 324 rows repeat an earlier profile. Some matching profiles have
different targets. Group membership is therefore defined from predictors alone, never
the target; both matching and conflicting-label cases remain together.

We retained the supplied records because the file has no customer ID that would show
whether they are duplicate records or different people. Grouping limits exact-profile
overlap, but it does not prove that every person occurs in only one partition. The data
contains 3,150 rows, not 3,150 verified independent customers.

Code: `profile_groups()`, `make_splits()`, and `audit_data()`.

## 4. What exploratory data analysis established

Basic source-quality checks cover the whole file: schema, missingness, duplicate patterns,
class counts, and documented ranges. Substantive relationship analysis and plots use the
training partition. Describing the file for these checks is different from using held-out
performance to choose a model.

No missing values were found. Seven records have charge level 10 even though the source
description ends the range at 9. We retained that observed category rather than inventing
a replacement. Extreme-value checks were recorded without automatically deleting rows;
an unusual value is not necessarily an incorrect one.

In training data, 155 of 191 complaint records have churn outcomes (81.15%), compared with
239 of 2,309 non-complaint records (10.35%). Complaints are associated with churn in this
sample. The observation does not establish causation, and these proportions are based on
records whose independence is uncertain.

Read the charts with their denominators in mind: histograms show density within each class,
not raw class counts. Both classes use the same bin boundaries. The class-balance chart
separately shows that non-churn records greatly outnumber churn records.

Code: `audit_data()` and `exploratory_analysis()`.
Evidence: `outputs/train_group_rates.csv`, `outputs/train_summary.csv`, and `outputs/figures/`.

## 5. Which predictors enter the main models

The original CSV has 13 predictors and one target. The primary models use ten predictors.
The target is never an input. Three original predictors are excluded from the main comparison:

| Predictor | Reason for primary exclusion |
|---|---|
| Status | Its active/non-active meaning needs operational clarification before relying on it for a retention decision. |
| Customer value | The inspected source does not specify its calculation or units. |
| Age group | Age is already represented; the grouped representation is reserved for the all-predictor comparison. |

Excluding status and customer value is a conservative design choice. It is not a finding
that either field is proven to contain future information. We separately compare feature
sets using training CV and report how much those exclusions affect performance.

Code: `CORE`, `ALL_FEATURES`, and `feature_sensitivity()`.

## 6. What preprocessing does

Numerical features such as call duration have different scales. Standardisation subtracts
the training mean and divides by the training standard deviation. It helps numerical
optimisation and makes regularisation in logistic regression less dependent on units;
it is not a mathematical prerequisite for fitting logistic regression.

Categorical predictors are one-hot encoded: separate indicator columns represent their
levels. For example, charge band 10 gets its own category rather than being silently treated
as a known monetary amount or corrected to 9. The encoder can handle a previously unseen
category without refitting itself on the evaluation data.

An imputer is included defensively for missing values. Since the supplied data has no
missing values, it does not mean we filled gaps that actually existed in this experiment.

The crucial implementation detail is the pipeline: every learned preprocessing step is
fitted using only the rows used for fitting that particular model, including inside each CV
fold. Applying a scaler fitted on all rows before cross-validation would expose validation
information to model development. The fitted transformations are reused for evaluation.

Code: `make_pipeline()`.
Check: `test_scaler_is_fit_only_on_supplied_training_rows` in `tests/test_integrity.py`.

## 7. What the three models contribute

| Model | What it does in this experiment | Why include it? |
|---|---|---|
| Dummy prior | Assigns the same training churn proportion to every record; at threshold 0.5 it predicts no churn. | Establishes a no-information baseline. |
| Logistic regression | Learns a weighted combination of transformed features and converts it to a score between 0 and 1. | Provides a simpler, regularised linear comparator. |
| Random forest | Combines 200 decision trees, allowing nonlinear patterns and interactions. | Tests whether a more flexible relationship improves prediction. |

There are two substantive algorithms plus the dummy baseline, all using the same dataset.
The output scores are used for ranking and classification; their calibration as real-world
probabilities has not been established.

Code: `train_models()`.

## 8. How settings and the winner were selected

Hyperparameters are settings chosen for training, such as tree depth or regularisation
strength. They are distinct from values learned during training, such as regression weights.

Grid search evaluates six logistic configurations and twelve forest configurations across
the same five validation folds. It selects by mean average precision (AP), which summarises
how effectively the score ranking retrieves churn cases across recall levels. AP is not
the percentage of records classified correctly and is not the same quantity as precision
at threshold 0.5.

Logistic regression selected C=10 and no class weighting. The forest selected depth 16,
minimum leaf size 1, and no class weighting, with 200 trees fixed in advance. Forest mean
CV AP was 0.8991 versus 0.7423 for logistic regression, so the forest was selected before
evaluating the final test performance.

Tuning improved CV AP only slightly over the baselines. A truthful account reports that
small improvement. Because CV was used to choose settings, the winning CV score has
selection optimism. This is a fixed holdout experiment with inner CV, not a full nested
cross-validation evaluation across all outer folds.

Evidence: `outputs/cv_comparison.csv`, `outputs/search_logistic.csv`,
`outputs/search_forest.csv`, and `outputs/run_metadata.json`.

## 9. Reading the final results in ordinary language

The test partition contains 101 churn records and 549 non-churn records. At threshold 0.5,
the selected forest produces:

| Actual outcome | Predicted no churn | Predicted churn |
|---|---:|---:|
| No churn | 543 true negatives | 6 false positives |
| Churn | 20 false negatives | 81 true positives |

- Precision = 81 / (81 + 6) = 93.1%: of records flagged, how many actually churned?
- Recall = 81 / (81 + 20) = 80.2%: of actual churners, how many did we catch?
- Accuracy = (543 + 81) / 650 = 96.0%: how many predictions were correct overall?
- F1 = 2 x 81 / (2 x 81 + 6 + 20) = 86.2%: a harmonic balance of precision and recall.

The dummy model has 84.5% accuracy but zero recall. It misses every churner. This is why
accuracy alone would give an incomplete impression of usefulness.

Logistic regression catches 50 churners and falsely flags 2 retained records. Forest catches
31 more churners at the cost of 4 extra false positives. Which trade-off is worthwhile
depends on contact costs and retention effectiveness, neither of which this dataset measures.

Evidence: `outputs/metrics.csv`, `outputs/test_predictions.csv`,
and `outputs/figures/confusion_matrices.png`.

## 10. What the additional analyses mean

The feature sensitivity study adds fields back using the same training folds. Status
increases forest CV AP from 0.8991 to 0.9266; customer value alone gives 0.8968. This supports
investigating the status definition, not quietly replacing the primary model after looking
at test performance.

Permutation importance shuffles one test feature at a time and measures the score reduction
for the already selected model. Complaints cause the largest reduction here. That means
the fitted model relies on that feature; it does not establish that the feature causes churn.
This post-evaluation explanation was not fed back into model selection.

The bootstrap resamples test profile groups together 500 times. It describes variation
associated with resampling this test sample while holding the models fixed. It does not
retrain models or demonstrate performance on a future population.

Forest training F1 (0.9585) is higher than test F1 (0.8617). A successful test result does
not erase that generalisation gap or the need for external and temporal validation.

Code: `feature_sensitivity()`, `bootstrap_intervals()`, and `evaluate()`.

## 11. Navigating the code

Start at `run_experiment.py`, which calls `run()` in `src/churn.py`. Read that orchestration
function first, then follow the function calls in order:

1. `load_data`: verifies the exact data version and schema.
2. `make_splits`: keeps matching profile groups together across train/test and training CV folds.
3. `audit_data`: saves quality checks and a row-level split record.
4. `exploratory_analysis`: produces training summaries and charts.
5. `train_models`: builds pipelines, evaluates baselines, tunes, and selects by CV.
6. `feature_sensitivity`: compares the predeclared alternative feature sets.
7. `evaluate`: computes train/test results and explanatory outputs.
8. The remainder of `run`: saves versions, settings, and limitations.

The five existing tests cover feature exclusions, split and fold separation, target-independent
grouping, training-only scaling, and the majority-only prediction case. They do not establish
external validity, causal effects, absence of every possible bug, or a guaranteed grade.

## 12. Preparing to explain the work yourself

Use these as self-checks, not claims that you have already completed a review:

- Explain the difference between a feature, a target, a prediction, and an actual outcome.
- Show why the dummy model can be accurate overall yet useless for detecting churn.
- Explain why matching predictor profiles must not appear on both sides of a split.
- Distinguish validation used to choose settings from testing used for final evaluation.
- Locate the preprocessing pipeline and explain why its position inside CV matters.
- Recalculate precision and recall directly from the forest confusion matrix.
- Explain why excluding status is a conservative choice, not proof of leakage.
- Identify one limitation that remains despite the good test scores.
- Describe a decision you personally reviewed, what you checked, and what you learned.

When preparing the report, link each claim to the relevant saved result and code function.
Use your actual review experience for the reflection. Do not turn this guide into invented
first-person experiences, certifications, or claims of independent work.
