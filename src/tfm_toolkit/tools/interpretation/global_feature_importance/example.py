"""Explain a fixed fitted Predictor on labeled ranking rows."""

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor

from . import discover_groups, rank_groups


class LeastSquares:
    """Keep the example offline with a fitted numeric backend."""

    def prepare(self, context, labels):
        coefficients = np.linalg.lstsq(context, labels, rcond=None)[0]
        return lambda queries: pd.Series(queries.to_numpy() @ coefficients, index=queries.index)


def main() -> None:
    rng = np.random.default_rng(42)
    signal = rng.normal(size=96)
    frame = pd.DataFrame({
        "signal": signal, "proxy": signal + rng.normal(scale=0.02, size=96),
        "noise": rng.normal(size=96),
    })
    labels = pd.Series(signal * 3)
    training, validation = frame.iloc[:64], frame.iloc[64:]
    predictor = Predictor(backend=LeastSquares()).fit(training, labels.iloc[:64])
    result = rank_groups(
        predictor.predict, validation, labels.iloc[64:], discover_groups(training),
        lambda y, pred: float(np.mean((y - pred) ** 2)), background=training.iloc[:8],
    )
    for group, score in result.scores.items():
        print(f"{result.groups[group]}  {score:.3f}")
    print(f"Retain {result.retained_columns()}")


if __name__ == "__main__":
    main()
