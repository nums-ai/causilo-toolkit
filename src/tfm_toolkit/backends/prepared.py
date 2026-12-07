"""Callable backend output with optional class-probability capability."""
from collections.abc import Callable
import pandas as pd


class PreparedPrediction:
    """Preserve the Series callable contract and expose named probabilities.

    Adapters return class columns in their own explicit order. Callers align by
    label; no implicit binary positive-class or probability-column convention.
    """
    def __init__(self, predict: Callable, *, probabilities: Callable | None = None):
        self._predict = predict
        self._probabilities = probabilities

    def __call__(self, X_query: pd.DataFrame) -> pd.Series:
        return self._predict(X_query)

    def predict_proba(self, X_query: pd.DataFrame) -> pd.DataFrame:
        if self._probabilities is None:
            raise ValueError('This prepared predictor does not expose class probabilities.')
        result = self._probabilities(X_query)
        if not isinstance(result, pd.DataFrame) or not result.index.equals(X_query.index):
            raise ValueError('Probabilities must be a DataFrame in query row order.')
        if not result.columns.is_unique:
            raise ValueError('Probability class columns must be unique.')
        return result
