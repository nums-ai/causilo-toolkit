import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution import ExactShapley
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.replay import replay_table


class ReplayTest(unittest.TestCase):
    def test_saved_correlated_donor_game_replays_without_model(self):
        background = pd.DataFrame({"a": [0., 2.], "b": [0., 4.]})
        query = pd.DataFrame({"a": [3.], "b": [6.]})
        calls = []
        def predict(frame):
            calls.append(len(frame))
            return frame.a * frame.b
        oracle = ExactShapley(predict, background).explain(query)
        before = len(calls)
        result = replay_table(oracle.coalition_values, methods=("permutation", "no_reuse"), budgets=(32,))
        self.assertEqual(len(calls), before)
        np.testing.assert_allclose(result["oracle_values"], [7., 7.])
        for record in result["records"]:
            self.assertLess(record["normalized_l1"], 1e-12)
            self.assertNotIn("elapsed_ms", record)
            self.assertNotIn("scored_rows", record)

    def test_incomplete_or_nonfinite_game_is_rejected(self):
        for table in ([1., 2., 3.], [0., float("nan")], [[0., 1.]], [1.]):
            with self.subTest(table=table), self.assertRaises(ValueError):
                replay_table(table, methods=())


if __name__ == "__main__":
    unittest.main()
