import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.interpretation.global_feature_importance import discover_groups, rank_groups
from tfm_toolkit.tools.interpretation.global_feature_importance.benchmark import (
    exact_attributions, fixture, mse,
)


class GlobalFeatureImportanceTest(unittest.TestCase):
    def test_signal_proxy_are_masked_together_in_budget(self):
        x = np.arange(12)
        frame = pd.DataFrame({
            "signal": x,
            "proxy": -x,
            "noise": pd.Categorical(list("abababababab")),
        }, index=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        train, rank = frame.iloc[:6], frame.iloc[6:]
        groups = discover_groups(train)
        self.assertEqual(tuple(groups.values()), (("signal", "proxy"), ("noise",)))

        def predict(features):
            self.assertTrue((features["signal"] == -features["proxy"]).all())
            self.assertEqual(features["noise"].dtype, frame["noise"].dtype)
            return features["signal"] * 2

        result = rank_groups(
            predict, rank, rank["signal"] * 2, groups, mse,
            background=train.iloc[:3], max_evaluations=8, batch_rows=4,
        )
        self.assertEqual(result.retained_columns(), ("signal", "proxy"))
        self.assertAlmostEqual(result.scores["group_1"], 0)
        self.assertLessEqual(result.scored_rows, len(rank) * 8)
        self.assertEqual(result.paths, 64)

    def test_rejects_overlap_and_incomplete_group_map(self):
        X = pd.DataFrame({"a": [1], "b": [2]})
        with self.assertRaisesRegex(ValueError, "partition"):
            rank_groups(
                lambda rows: rows["a"], X, np.array([1]), {"ab": ("a", "a")}, mse,
                background=X,
            )

    def test_exact_coalitions_have_dummy_groups_and_conserve_loss(self):
        predict, groups, donors, X, y = fixture(0, True)
        scores = exact_attributions(predict, groups, donors, X, y)
        self.assertAlmostEqual(scores["g6"], 0)
        self.assertAlmostEqual(scores["g7"], 0)
        self.assertAlmostEqual(sum(scores.values()), mse(y, predict(donors).mean()) - mse(y, predict(X)))
