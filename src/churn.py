"""Reproducible CMP6202 churn experiment, written for this project with AI assistance.

API references (not copied tutorials):
https://scikit-learn.org/stable/common_pitfalls.html
https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
Dataset attribution: Iranian Churn (2020), UCI, DOI 10.24432/C5JW3Z, CC BY 4.0.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    precision_recall_curve, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
DATA_SHA256 = '90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1'
COLUMNS = [
    'call_failure', 'complains', 'subscription_length', 'charge_amount',
    'seconds_of_use', 'frequency_of_use', 'frequency_of_sms',
    'distinct_called_numbers', 'age_group', 'tariff_plan', 'status',
    'age', 'customer_value', 'churn',
]
# Exclusions are specified before fitting: status needs operational verification,
# customer_value has no published calculation here, and age_group duplicates age.
CORE = [c for c in COLUMNS if c not in {'churn', 'status', 'customer_value', 'age_group'}]
ALL_FEATURES = [c for c in COLUMNS if c != 'churn']
CATEGORICAL = ['complains', 'tariff_plan', 'status', 'age_group', 'charge_amount']
OUTPUT_FILES = [
    'audit.json', 'split_manifest.csv', 'train_summary.csv', 'train_correlations.csv',
    'train_group_rates.csv', 'train_outlier_checks.csv', 'cv_comparison.csv',
    'search_logistic.csv', 'search_forest.csv', 'feature_sensitivity.csv',
    'metrics.csv', 'test_predictions.csv', 'permutation_importance.csv',
    'bootstrap_intervals.csv', 'run_metadata.json', 'selected_model.joblib',
    'figures/class_balance.png', 'figures/usage_distributions.png',
    'figures/churn_by_complaint.png', 'figures/correlations.png',
    'figures/model_comparison.png', 'figures/confusion_matrices.png',
    'figures/precision_recall.png', 'figures/roc_curves.png',
    'figures/permutation_importance.png',
]


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + '\n', encoding='utf-8')


def load_data(path: Path) -> pd.DataFrame:
    """Keep the downloaded bytes unchanged; normalise column whitespace in memory."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError('Dataset checksum differs from the inspected UCI release.')
    df = pd.read_csv(path)
    df.columns = ['_'.join(c.lower().split()) for c in df.columns]
    if list(df.columns) != COLUMNS or len(df) != 3150:
        raise ValueError('Unexpected dataset schema or row count.')
    if not df.churn.isin([0, 1]).all():
        raise ValueError('Churn must be a nonmissing binary target.')
    return df


def profile_groups(df: pd.DataFrame) -> np.ndarray:
    """Group identical *core predictors*, never the target, to prevent overlap.

    These are profile IDs, not verified customer IDs. Keeping repeats preserves
    the supplied sample distribution without claiming repeats are distinct people.
    """
    return pd.factorize(pd.MultiIndex.from_frame(df[CORE]), sort=True)[0]


def make_splits(df: pd.DataFrame):
    groups = profile_groups(df)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    # First fold chosen in advance; do not try seeds/folds to improve test scores.
    train, test = next(outer.split(df[CORE], df.churn, groups))
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    folds = list(inner.split(df.iloc[train][CORE], df.iloc[train].churn, groups[train]))
    if set(groups[train]) & set(groups[test]):
        raise AssertionError('Predictor profile overlap across train/test.')
    for fit, valid in folds:
        if set(groups[train][fit]) & set(groups[train][valid]):
            raise AssertionError('Predictor profile overlap inside cross-validation.')
    return train, test, groups, folds


def make_pipeline(estimator, features=CORE) -> Pipeline:
    categorical = [c for c in features if c in CATEGORICAL]
    numerical = [c for c in features if c not in categorical]
    numeric_steps = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler()),
    ])
    category_steps = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ('numeric', numeric_steps, numerical), ('categorical', category_steps, categorical),
    ])
    # All learned transformations are fit inside the relevant CV training fold.
    return Pipeline([('preprocess', preprocess), ('model', estimator)])


def scores(y, probability) -> dict:
    predicted = (np.asarray(probability) >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        'accuracy': accuracy_score(y, predicted),
        'balanced_accuracy': balanced_accuracy_score(y, predicted),
        'precision': precision_score(y, predicted, zero_division=0),
        'recall': recall_score(y, predicted, zero_division=0),
        'f1': f1_score(y, predicted, zero_division=0),
        'roc_auc': roc_auc_score(y, probability),
        'average_precision': average_precision_score(y, probability),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }


def audit_data(df, train, test, groups, out):
    predictor_conflicts = df.groupby(CORE, dropna=False).churn.nunique()
    audit = {
        'rows': len(df), 'columns': len(df.columns), 'predictors_in_raw_file': 13,
        'core_predictors': CORE, 'missing_by_column': df.isna().sum().to_dict(),
        'churn_counts': df.churn.value_counts().sort_index().to_dict(),
        'exact_duplicate_rows_beyond_first': int(df.duplicated().sum()),
        'identical_all_predictors_beyond_first': int(df[ALL_FEATURES].duplicated().sum()),
        'identical_core_profiles_beyond_first': int(df[CORE].duplicated().sum()),
        'core_profiles_with_conflicting_targets': int((predictor_conflicts > 1).sum()),
        'charge_amount_outside_documented_0_9': int((~df.charge_amount.between(0, 9)).sum()),
        'negative_entries': (df < 0).sum().to_dict(),
        'train_rows': len(train), 'test_rows': len(test),
        'train_churn_rate': float(df.iloc[train].churn.mean()),
        'test_churn_rate': float(df.iloc[test].churn.mean()),
        'profile_overlap': len(set(groups[train]) & set(groups[test])),
        'decision': 'Retain repeats and charge level 10; group repeats and encode charge categorically. No fabricated corrections.',
    }
    save_json(out / 'audit.json', audit)
    manifest = pd.DataFrame({'source_row_0based': df.index, 'profile_group': groups, 'partition': 'train'})
    manifest.loc[test, 'partition'] = 'test'
    manifest.to_csv(out / 'split_manifest.csv', index=False)


def exploratory_analysis(train: pd.DataFrame, out: Path):
    """Only the training partition drives substantive exploratory analysis."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    figures = out / 'figures'
    train.describe().T.to_csv(out / 'train_summary.csv')
    correlation = train[CORE + ['churn']].corr(method='spearman')
    correlation.to_csv(out / 'train_correlations.csv')
    rates = []
    for feature in ['complains', 'tariff_plan', 'charge_amount', 'status']:
        table = train.groupby(feature).churn.agg(['count', 'sum', 'mean']).reset_index()
        table.columns = ['category', 'n', 'churners', 'churn_rate']
        table.insert(0, 'feature', feature)
        rates.append(table)
    pd.concat(rates).to_csv(out / 'train_group_rates.csv', index=False)
    outliers = []
    for c in [c for c in CORE if c not in CATEGORICAL]:
        q1, q3 = train[c].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outliers.append({'feature': c, 'lower_fence': low, 'upper_fence': high,
                         'flagged_count': int(((train[c] < low) | (train[c] > high)).sum()),
                         'action': 'retained; an IQR flag alone is not a data error'})
    pd.DataFrame(outliers).to_csv(out / 'train_outlier_checks.csv', index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = train.churn.value_counts().reindex([0, 1])
    bars = ax.bar(['Retained', 'Churned'], counts, color=['#264653', '#e76f51'])
    ax.bar_label(bars)
    ax.set(ylabel='Customers', title='Class balance in training data')
    fig.tight_layout(); fig.savefig(figures / 'class_balance.png', dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, feature in zip(axes.flat, ['seconds_of_use', 'frequency_of_sms', 'call_failure', 'subscription_length']):
        bins = np.histogram_bin_edges(train[feature], bins=25)
        for target, label, color in [(0, 'Retained', '#264653'), (1, 'Churned', '#e76f51')]:
            ax.hist(train.loc[train.churn == target, feature], bins=bins, alpha=.55,
                    density=True, label=label, color=color)
        label = feature.replace('_', ' ')
        if feature == 'subscription_length':
            label += ' (months)'
        ax.set(xlabel=label, ylabel='Density')
        ax.legend()
    fig.suptitle('Usage and subscription distributions — training data')
    fig.tight_layout(); fig.savefig(figures / 'usage_distributions.png', dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    rates = train.groupby('complains').churn.mean().reindex([0, 1])
    bars = ax.bar(['No complaint', 'Complaint'], rates, color=['#264653', '#e76f51'])
    ax.bar_label(bars, fmt='%.2f')
    ax.set(ylabel='Observed churn proportion', ylim=(0, 1), title='Complaint association — training data')
    fig.tight_layout(); fig.savefig(figures / 'churn_by_complaint.png', dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(correlation, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation)), correlation.columns, rotation=65, ha='right')
    ax.set_yticks(range(len(correlation)), correlation.columns)
    ax.set_title('Spearman correlations — training data (association, not causation)')
    fig.colorbar(im, ax=ax, label='Spearman correlation')
    fig.tight_layout(); fig.savefig(figures / 'correlations.png', dpi=160); plt.close(fig)


def train_models(train, folds, out):
    X, y = train[CORE], train.churn
    specifications = {
        'dummy': (DummyClassifier(strategy='prior'), {}),
        'logistic': (LogisticRegression(max_iter=4000, random_state=SEED), {
            'model__C': [0.1, 1.0, 10.0], 'model__class_weight': [None, 'balanced'],
        }),
        'forest': (RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=SEED), {
            'model__max_depth': [None, 8, 16], 'model__min_samples_leaf': [1, 4],
            'model__class_weight': [None, 'balanced'],
        }),
    }
    fitted, comparison, parameters = {}, [], {}
    for name, (estimator, grid) in specifications.items():
        print(f'Cross-validation: {name}', flush=True)
        pipeline = make_pipeline(estimator)
        baseline = cross_validate(pipeline, X, y, cv=folds,
                                  scoring={'ap': 'average_precision', 'f1': 'f1', 'auc': 'roc_auc'},
                                  n_jobs=1, error_score='raise')
        comparison.append({'model': name, 'variant': 'baseline',
                           'cv_ap_mean': baseline['test_ap'].mean(),
                           'cv_ap_std': baseline['test_ap'].std(ddof=1),
                           'cv_f1_mean': baseline['test_f1'].mean(),
                           'cv_auc_mean': baseline['test_auc'].mean()})
        if grid:
            search = GridSearchCV(pipeline, grid, cv=folds, scoring='average_precision',
                                  n_jobs=1, refit=True, error_score='raise', return_train_score=True)
            search.fit(X, y)
            pd.DataFrame(search.cv_results_).to_csv(out / f'search_{name}.csv', index=False)
            fitted[name] = search.best_estimator_
            parameters[name] = search.best_params_
            comparison.append({'model': name, 'variant': 'tuned',
                               'cv_ap_mean': search.best_score_,
                               'cv_ap_std': np.std([search.cv_results_[f'split{i}_test_score'][search.best_index_] for i in range(5)], ddof=1),
                               'cv_f1_mean': np.nan, 'cv_auc_mean': np.nan})
        else:
            fitted[name] = pipeline.fit(X, y)
    table = pd.DataFrame(comparison)
    table.to_csv(out / 'cv_comparison.csv', index=False)
    winner = table.loc[table.variant == 'tuned'].sort_values('cv_ap_mean', ascending=False).iloc[0]['model']
    return fitted, parameters, winner


def feature_sensitivity(train, folds, forest, out):
    """Training-only ablation; does not change the predeclared primary feature set."""
    rows = []
    for name, features in [
        ('core', CORE), ('core_plus_status', CORE + ['status']),
        ('core_plus_customer_value', CORE + ['customer_value']), ('all_predictors', ALL_FEATURES),
    ]:
        result = cross_validate(make_pipeline(clone(forest.named_steps['model']), features),
                                train[features], train.churn, cv=folds,
                                scoring='average_precision', n_jobs=1, error_score='raise')
        rows.append({'feature_set': name, 'predictor_count': len(features),
                     'cv_ap_mean': result['test_score'].mean(),
                     'cv_ap_std': result['test_score'].std(ddof=1)})
    pd.DataFrame(rows).to_csv(out / 'feature_sensitivity.csv', index=False)


def bootstrap_intervals(y, probabilities, groups, out, repetitions=500):
    """Resample profile clusters together, keeping paired model predictions aligned."""
    rng = np.random.default_rng(SEED)
    unique = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in unique]
    draws = {name: {'average_precision': [], 'f1': []} for name in probabilities}
    differences = []
    for _ in range(repetitions):
        ids = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[ids])) < 2:
            continue
        aps = {}
        for name, p in probabilities.items():
            aps[name] = average_precision_score(y[ids], p[ids])
            draws[name]['average_precision'].append(aps[name])
            draws[name]['f1'].append(f1_score(y[ids], p[ids] >= .5, zero_division=0))
        differences.append(aps['forest'] - aps['logistic'])
    rows = []
    for name, metrics in draws.items():
        for metric, values in metrics.items():
            lower, upper = np.quantile(values, [.025, .975])
            point = (average_precision_score(y, probabilities[name]) if metric == 'average_precision'
                     else f1_score(y, probabilities[name] >= .5, zero_division=0))
            rows.append({'model': name, 'metric': metric, 'point': point,
                         'lower_95': lower, 'upper_95': upper, 'bootstrap_replicates': len(values)})
    lower, upper = np.quantile(differences, [.025, .975])
    rows.append({'model': 'forest_minus_logistic', 'metric': 'average_precision_difference',
                 'point': average_precision_score(y, probabilities['forest']) - average_precision_score(y, probabilities['logistic']),
                 'lower_95': lower, 'upper_95': upper, 'bootstrap_replicates': len(differences)})
    pd.DataFrame(rows).to_csv(out / 'bootstrap_intervals.csv', index=False)


def evaluate(fitted, winner, train, test, test_groups, out):
    import joblib
    import matplotlib.pyplot as plt
    rows, probabilities = [], {}
    for name, estimator in fitted.items():
        for label, partition in [('train', train), ('test', test)]:
            p = estimator.predict_proba(partition[CORE])[:, 1]
            rows.append({'model': name, 'partition': label, **scores(partition.churn, p)})
            if label == 'test':
                probabilities[name] = p
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / 'metrics.csv', index=False)
    predictions = pd.DataFrame({'source_row_0based': test.index, 'actual_churn': test.churn.to_numpy(),
                                **{f'{name}_probability': p for name, p in probabilities.items()}})
    predictions.to_csv(out / 'test_predictions.csv', index=False)
    bootstrap_intervals(test.churn.to_numpy(), probabilities, test_groups, out)

    # Post-evaluation explanation only: these results never feed model selection.
    importance = permutation_importance(fitted[winner], test[CORE], test.churn,
                                        scoring='average_precision', n_repeats=10,
                                        random_state=SEED, n_jobs=1)
    importance_table = pd.DataFrame({'feature': CORE, 'ap_decrease_mean': importance.importances_mean,
                                     'ap_decrease_std': importance.importances_std}).sort_values('ap_decrease_mean')
    importance_table.to_csv(out / 'permutation_importance.csv', index=False)
    joblib.dump(fitted[winner], out / 'selected_model.joblib')

    figures = out / 'figures'
    test_metrics = metrics[metrics.partition == 'test'].set_index('model')
    fig, ax = plt.subplots(figsize=(9, 5))
    test_metrics[['average_precision', 'f1', 'recall', 'precision']].plot.bar(ax=ax)
    ax.set(ylabel='Score', ylim=(0, 1.1), title='Held-out performance (classification threshold 0.5)')
    ax.tick_params(axis='x', rotation=0)
    fig.tight_layout(); fig.savefig(figures / 'model_comparison.png', dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, p) in zip(axes, probabilities.items()):
        cm = confusion_matrix(test.churn, p >= .5, labels=[0, 1])
        ax.imshow(cm, cmap='Blues')
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha='center', va='center', color='white' if value > cm.max()/2 else 'black')
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Retained', 'Churned'],
               yticklabels=['Retained', 'Churned'], xlabel='Predicted', ylabel='Actual', title=name)
    fig.suptitle('Held-out confusion matrices — threshold 0.5')
    fig.tight_layout(); fig.savefig(figures / 'confusion_matrices.png', dpi=160); plt.close(fig)

    for kind in ['precision_recall', 'roc_curves']:
        fig, ax = plt.subplots(figsize=(7, 5))
        for name, p in probabilities.items():
            if kind == 'precision_recall':
                precision, recall, _ = precision_recall_curve(test.churn, p)
                ax.step(recall, precision, where='post', label=name)
            else:
                fpr, tpr, _ = roc_curve(test.churn, p)
                ax.plot(fpr, tpr, label=name)
        if kind == 'precision_recall':
            ax.axhline(test.churn.mean(), color='gray', linestyle='--', label='Test prevalence')
            ax.set(xlabel='Recall', ylabel='Precision', title='Held-out precision–recall curves')
        else:
            ax.plot([0, 1], [0, 1], '--', color='gray')
            ax.set(xlabel='False positive rate', ylabel='True positive rate', title='Held-out ROC curves')
        ax.legend(); fig.tight_layout(); fig.savefig(figures / f'{kind}.png', dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(importance_table.feature, importance_table.ap_decrease_mean,
            xerr=importance_table.ap_decrease_std, color='#264653')
    ax.set(xlabel='Decrease in average precision after permutation',
           title=f'{winner}: held-out feature importance (bars: permutation SD)')
    fig.tight_layout(); fig.savefig(figures / 'permutation_importance.png', dpi=160); plt.close(fig)
    return metrics


def run(data_path: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'figures').mkdir(exist_ok=True)
    df = load_data(data_path)
    train_ids, test_ids, groups, folds = make_splits(df)
    train, test = df.iloc[train_ids], df.iloc[test_ids]
    audit_data(df, train_ids, test_ids, groups, out)
    exploratory_analysis(train, out)
    fitted, parameters, winner = train_models(train, folds, out)
    print('Training-only feature sensitivity study', flush=True)
    feature_sensitivity(train, folds, fitted['forest'], out)
    print(f'Model locked by training CV: {winner}. Evaluating test partition.', flush=True)
    metrics = evaluate(fitted, winner, train, test, groups[test_ids], out)
    packages = ['numpy', 'pandas', 'scikit-learn', 'scipy', 'matplotlib', 'joblib']
    metadata = {
        'seed': SEED, 'data_sha256': DATA_SHA256, 'python': platform.python_version(),
        'packages': {p: importlib.metadata.version(p) for p in packages},
        'selected_model_by_cv': winner, 'selected_parameters': parameters,
        'core_features': CORE, 'classification_threshold': 0.5,
        'selection_metric': 'average_precision', 'outer_fold': 0, 'outer_n_splits': 5,
        'inner_n_splits': 5, 'bootstrap_replicates': 500,
        'cv_warning': 'Tuning CV scores are selection estimates, not unbiased nested-CV estimates. Final test scores are held-out.',
        'timing_assumption': 'UCI states predictors aggregate months 1–9 and churn is measured at month 12; no timestamps allow independent verification.',
        'limitations': ['Profile groups are not customer identifiers.', 'No temporal or external validation.',
                        'Bootstrap conditions on fitted models and does not include training variability.',
                        'Permutation importance is associational and affected by correlated predictors.',
                        'Retrospective benchmark; no causal retention effect or business profit measured.'],
    }
    save_json(out / 'run_metadata.json', metadata)
    print(metrics.to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/raw/Customer Churn.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs')
    args = parser.parse_args()
    run(args.data, args.output)
