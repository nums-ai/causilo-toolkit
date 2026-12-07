import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.label_error_detection import (
    OOFProbabilities, collect_oof, rank_label_errors, review_budget,
)


class RecordingClassifier:
    records = []

    def fit(self, X, y):
        self.train = set(X["source"])
        self.classes_ = np.array(["b", "a"])
        return self

    def predict_proba(self, X):
        assert not self.train.intersection(X["source"])
        self.records.append(tuple(X["source"]))
        a = X["source"].to_numpy() / 20 + .1
        return np.column_stack((1 - a, a))


class LabelErrorTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"source": [0, 1, 2, 3, 4, 5]}, index=[9, 9, 1, 1, 9, 2])
        self.y = pd.Series(["a", "b", "a", "b", "a", "b"], index=self.X.index)
        self.kw = dict(row_ids=list("abcdef"), fold_ids=[2, 0, 1, 2, 0, 1],
                       estimator_factory=RecordingClassifier, classes=["a", "b"])

    def test_scatter_alignment_and_class_order(self):
        oof = collect_oof(self.X, self.y, **self.kw)
        np.testing.assert_allclose(oof.probabilities[:, 0], np.arange(6) / 20 + .1)
        self.assertEqual(oof.row_ids, tuple("abcdef"))
        self.assertFalse(oof.probabilities.flags.writeable)
        queue = rank_label_errors(self.y, oof, row_ids=oof.row_ids)
        self.assertEqual(set(queue.position), set(range(6)))
        for row in queue.itertuples():
            self.assertEqual(row.row_id, oof.row_ids[row.position])
            self.assertEqual(row.observed_label, self.y.iloc[row.position])

    def test_reject_duplicate_feature_leakage(self):
        X = self.X.copy()
        X.iloc[1] = X.iloc[0]
        with self.assertRaisesRegex(ValueError, "Identical"):
            collect_oof(X, self.y, **self.kw)

    def test_reject_alignment_missing_classes_and_reused_model(self):
        for key, value in [("row_ids", list("aaaaaa")), ("fold_ids", [0] * 6),
                           ("fold_ids", [0, 1, 0, 1, 0, 1]),
                           ("estimator_factory", lambda: model)]:
            model = RecordingClassifier()
            with self.subTest(key=key, value=str(value)), self.assertRaises(ValueError):
                collect_oof(self.X, self.y, **(self.kw | {key: value}))
        with self.assertRaises(ValueError):
            collect_oof(self.X, self.y.reset_index(drop=True), **self.kw)

    def test_planted_fixture_and_stable_ties(self):
        y = pd.Series([0, 0, 1, 1])
        oof = OOFProbabilities(tuple("abcd"), (0, 1),
                               np.array([[.95, .05], [.05, .95], [.05, .95], [.05, .95]]),
                               (0, 1, 0, 1))
        queue = rank_label_errors(y, oof, row_ids=oof.row_ids)
        self.assertEqual(queue.iloc[0].row_id, "b")
        self.assertEqual(queue.iloc[0].suggested_label, 1)
        self.assertLess(queue.row_id.tolist().index("c"), queue.row_id.tolist().index("d"))
        with self.assertRaises(ValueError):
            rank_label_errors(y, oof, row_ids=list("bacd"))

    def test_bad_probabilities(self):
        for values in [np.ones((6, 2)), np.full((6, 2), np.nan), np.ones((6, 3))]:
            oof = OOFProbabilities(tuple("abcdef"), ("a", "b"), values, (0, 1, 2, 0, 1, 2))
            with self.assertRaises(ValueError):
                rank_label_errors(self.y, oof, row_ids=oof.row_ids)

    def test_accept_float32_normalization_roundoff(self):
        y = pd.Series([0, 1, 2])
        probabilities = np.tile(np.array([.10000002, .20000004, .7000001], dtype=np.float32), (3, 1))
        oof = OOFProbabilities(tuple("abc"), (0, 1, 2), probabilities, (0, 1, 2))
        queue = rank_label_errors(y, oof, row_ids=oof.row_ids)
        self.assertEqual(len(queue), 3)

    def test_budget_boundaries(self):
        self.assertEqual([review_budget(n) for n in [1, 19, 100, 2101, 100000]],
                         [1, 19, 20, 22, 200])
        for n in [True, 0, -1, 1.5]:
            with self.assertRaises(ValueError):
                review_budget(n)


if __name__ == "__main__":
    unittest.main()
