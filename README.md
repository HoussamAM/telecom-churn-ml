# Telecom customer churn prediction

CMP6202 technical project: compare logistic regression and random forest for predicting customer churn. The intended audience is a telecom retention manager supported by a data scientist. This is a retrospective research experiment, not a deployed retention system.

## Results

The held-out partition contains 650 records, including 101 churners. Classification uses
a fixed probability threshold of 0.5; model selection uses training cross-validation.

| Model | Average precision | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Dummy | 0.1554 | 0.0000 | 0.0000 | 0.0000 |
| Logistic regression | 0.7951 | 0.9615 | 0.4950 | 0.6536 |
| Random forest | 0.9494 | 0.9310 | 0.8020 | 0.8617 |

Source: [saved metrics](outputs/metrics.csv). Forest identifies 81 churners with six false
alarms; logistic regression identifies 50 with two. This does not establish retention benefit.

## Start here

- `docs/project_walkthrough.md`: a plain-language guide to the dataset, code, decisions, and metrics.
- `docs/project_decisions.md`: research questions, dataset choice, and experimental design.
- `docs/data_dictionary.csv`: every raw attribute, its type, meaning, and modelling role.
- `docs/technical_findings.md`: interpretation of the completed run.
- `src/churn.py`: annotated experiment implementation.
- `src/report_figures.py`: supplementary report charts from saved outputs, without refitting.
- `outputs/metrics.csv`: actual train and held-out test results.
- `outputs/figures/`: charts generated from the experiment.
- `docs/ai_usage.md`: truthful record of assistance and verification scope.
- `data/source/provenance.json`: exact source, licence and unchanged raw-data checksum.

## Reproduce on a standard Python installation

Use 64-bit Python 3.12. From this project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_experiment.py
.\.venv\Scripts\python.exe -m src.report_figures
```

On macOS/Linux, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.
The raw data is included, so the experiment itself requires no network access.
Results are regenerated in `outputs/`. To preserve the supplied outputs, use a separate
directory with `python -m src.churn --output outputs-reproduced`.

To regenerate the supplementary training-performance report figure from the existing
default `outputs/metrics.csv`, run `python -m src.report_figures` with the same environment.
This reads saved results and does not train models. The supplementary chart command
always reads the default `outputs/metrics.csv`, even if the experiment used a custom directory.

## Experiment design

1. Verify the source checksum and schema; audit missingness, repeats, labels, and documented ranges.
2. Group identical core predictor profiles. Keep every supplied row; group identities exclude the target.
3. Reserve the first fold of a seeded five-fold stratified group split as the test partition.
4. Conduct substantive EDA on training data only.
5. Fit numeric scaling and categorical encoding within each training fold using pipelines.
6. Evaluate a prior-probability dummy model and tune two distinct algorithms with five-fold grouped CV.
7. Select the algorithm by training CV average precision. Run a training-only feature sensitivity study.
8. Evaluate locked models on the test partition at a fixed 0.5 classification threshold.
9. Save confusion matrices, curves, cluster bootstrap intervals, and post-evaluation permutation importance.

Average precision (AP) is the primary ranking metric. F1, precision, recall, balanced
accuracy, accuracy, and ROC-AUC provide complementary views. AP is not labelled as
trapezoidal PR-AUC. The dummy model exposes why accuracy alone can be misleading.
Tuning CV estimates have selection optimism; they are not nested-CV generalisation estimates.
The holdout was reserved until model selection was complete.

## Outputs and interpretation

`audit.json` records data issues. `split_manifest.csv` records original zero-based row
positions, profile groups, and partitions. `search_*.csv` records every hyperparameter
candidate and fold score. `cv_comparison.csv` distinguishes baselines from tuned
models. Blank tuned F1/AUC entries mean those scores were not computed during the AP-only
search, not that they equal zero. `feature_sensitivity.csv` uses training CV only.

`test_predictions.csv` supports independent metric recalculation.
`bootstrap_intervals.csv` contains 95% percentile intervals from 500 cluster bootstrap
samples and a paired forest-minus-logistic AP difference. These intervals condition on
the fitted models; they do not incorporate training-set or temporal uncertainty.
`selected_model.joblib` contains the fitted preprocessing pipeline and CV-selected model.
`run_metadata.json` records versions, settings, selection, and limitations.

The test set has now been evaluated. Further substantive modelling changes should be
reported as exploratory or evaluated with a genuinely new holdout/external dataset;
do not silently optimise against these test results.

## Data attribution and licence

Iranian Churn (2020), UCI Machine Learning Repository, DOI
[10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The original CSV is redistributed unchanged. Column names are normalised only in memory;
feature exclusions and all analysis are project modifications. See `data/source/provenance.json`.

The coursework report, personal certificates and supplied teaching materials are maintained
separately from this technical repository. The data licence above applies to the dataset.
