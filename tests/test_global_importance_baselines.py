"""Contract checks for the optional pinned global importance baselines."""

from importlib.metadata import PackageNotFoundError, version
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.interpretation.global_feature_importance.baselines import (
    rank_permutation,
    rank_sage,
)


def require_baseline(case, package, expected):
    try:
        installed = version(package)
    except PackageNotFoundError:
        case.skipTest(f"{package} is an optional benchmark dependency")
    if installed != expected:
        case.skipTest(f"This comparison requires {package}=={expected}")


def classification():
    pattern = np.tile([False, False, True, True], 12)
    X = pd.DataFrame({
        "signal": pd.Categorical(np.where(pattern, "yes", "no"), categories=["yes", "no"]),
        "proxy": pd.array(pattern, dtype="boolean"),
        "noise": np.tile([1, 2, 3], 16),
    })
    groups = {"signal and proxy": ["signal", "proxy"], "noise": ["noise"]}

    def predict(rows):
        assert rows.dtypes.equals(X.dtypes)
        flag = rows["signal"].eq("yes")
        assert flag.tolist() == rows["proxy"].tolist()
        probability = np.where(flag, .875, .125)
        return np.column_stack([1 - probability, probability])

    def row_loss(target, probabilities):
        return -np.log(probabilities[np.arange(len(target)), target])

    def loss(target, probabilities):
        return row_loss(target, probabilities).mean()

    return X, pattern.astype(int), groups, predict, loss, row_loss


class GlobalImportanceBaselinesTest(unittest.TestCase):
    def test_scikit_explain_preserves_probabilities_and_joint_group(self):
        require_baseline(self, "scikit-explain", "1.0.0")
        X, y, groups, predict, loss, _ = classification()
        scores = rank_permutation(predict, X, y, groups, loss, repeats=3, seed=29)
        self.assertGreater(scores["signal and proxy"], .5)
        self.assertAlmostEqual(scores["noise"], 0.0)


    def test_sage_joint_donors_and_custom_loss_match_exact_value(self):
        require_baseline(self, "sage-importance", "0.0.6")
        X, y, groups, predict, _, _ = classification()

        def brier_rows(target, probabilities):
            return (1 - probabilities[np.arange(len(target)), target]) ** 2

        def brier(target, probabilities):
            return brier_rows(target, probabilities).mean()

        diagnostics = {}
        scores = rank_sage(
            predict, X, y, groups, brier, background=X.iloc[[0, 2]],
            seed=29, row_loss=brier_rows, diagnostics=diagnostics,
        )
        # Marginalizing the signal group averages the two donors' predictions
        # to 0.5. With the group observed, the true class always has p=0.875.
        self.assertAlmostEqual(scores["signal and proxy"], .5 ** 2 - .125 ** 2)
        self.assertAlmostEqual(scores["noise"], 0.0)
        self.assertEqual(diagnostics, {
            "permutations": 16, "convergence_ratio": 0.0, "converged": True,
        })
