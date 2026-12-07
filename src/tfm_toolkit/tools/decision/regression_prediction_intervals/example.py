"""Offline example; replace ContextMean with a prepared regression backend."""

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.tools.context.per_query_context_selection.example import ContextMean
from . import RegressionIntervals


def main():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x": rng.normal(size=400)})
    y = pd.Series(rng.normal(size=400), index=X.index)
    predictor = Predictor(backend=ContextMean()).fit(X.iloc[:200], y.iloc[:200])
    intervals = RegressionIntervals(predictor).calibrate(X.iloc[200:300], y.iloc[200:300])
    print(intervals.predict(X.iloc[300:305]))


if __name__ == "__main__":
    main()
