"""Scientific validity checks; run with python -m unittest discover -s tests -v."""
import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.churn import ROOT, CORE, load_data, make_splits, make_pipeline, profile_groups, scores


class ExperimentIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_data(ROOT / 'data/raw/Customer Churn.csv')

    def test_target_and_excluded_fields_never_enter_core(self):
        self.assertTrue(set(CORE).isdisjoint({'churn', 'status', 'customer_value', 'age_group'}))

    def test_split_and_cv_profiles_are_disjoint_and_cover_data(self):
        train, test, groups, folds = make_splits(self.df)
        self.assertEqual(set(train) | set(test), set(range(len(self.df))))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(groups[train]) & set(groups[test]))
        valid_all = []
        for fit, valid in folds:
            self.assertFalse(set(groups[train][fit]) & set(groups[train][valid]))
            self.assertEqual(set(self.df.iloc[train].iloc[valid].churn), {0, 1})
            valid_all.extend(valid)
        self.assertEqual(sorted(valid_all), list(range(len(train))))

    def test_grouping_does_not_depend_on_target(self):
        changed = self.df.copy()
        changed['churn'] = 1 - changed.churn
        np.testing.assert_array_equal(profile_groups(self.df), profile_groups(changed))

    def test_scaler_is_fit_only_on_supplied_training_rows(self):
        train, test, _, _ = make_splits(self.df)
        pipeline = make_pipeline(LogisticRegression(max_iter=4000))
        pipeline.fit(self.df.iloc[train][CORE], self.df.iloc[train].churn)
        numeric = pipeline.named_steps['preprocess'].transformers_[0][2]
        scaler = pipeline.named_steps['preprocess'].named_transformers_['numeric'].named_steps['scale']
        np.testing.assert_allclose(scaler.mean_, self.df.iloc[train][numeric].mean())
        before = scaler.mean_.copy()
        shifted = self.df.iloc[test][CORE].copy()
        shifted[numeric] = shifted[numeric] + 100000
        # An unseen charge category must not force refitting or crash encoding.
        shifted['charge_amount'] = 999
        pipeline.predict_proba(shifted)
        np.testing.assert_array_equal(before, scaler.mean_)

    def test_metrics_handle_majority_only_predictions(self):
        result = scores(np.array([0, 0, 0, 1]), np.array([.25] * 4))
        self.assertEqual(result['accuracy'], .75)
        self.assertEqual(result['f1'], 0)
        self.assertEqual(result['recall'], 0)
        self.assertEqual(result['average_precision'], .25)


if __name__ == '__main__':
    unittest.main()
