"""Offline conditional-residual example; real-model evaluation uses benchmark.py."""

import numpy as np
import pandas as pd

from . import ResidualOutlierDetector


class LeastSquares:
    """Small offline regression backend for demonstrating the public contract."""

    def prepare(self, X_context, y_context):
        coefficients = np.linalg.lstsq(
            np.c_[np.ones(len(X_context)), X_context], y_context, rcond=None)[0]
        def predict(X_query):
            return pd.Series(np.c_[np.ones(len(X_query)), X_query] @ coefficients,
                             index=X_query.index)
        return predict


def main():
    train = pd.DataFrame({"a": np.arange(20.), "b": 2 * np.arange(20.)})
    held_out = pd.DataFrame({"a": [21., 21.], "b": [42., -42.]})
    detector = ResidualOutlierDetector(LeastSquares).fit(train)
    print(held_out.assign(outlier_score=detector.score_samples(held_out)).to_string(index=False))


if __name__ == "__main__":
    main()
