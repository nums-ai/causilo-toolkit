"""Shapley attribution under a fixed original-column replacement game."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd

ScalarPredict = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class Explanation:
    """One signed contribution per original column, on the prediction scale."""

    values: pd.Series
    baseline: float
    prediction: float
    residual: float
    requests: int
    scored_rows: int
    coalitions: int


class ReplacementGame:
    """A query and fixed whole-row donors; preprocessing stays in predict.

    The scalar callable must return a finite Series aligned to the input index.
    For classification bind the unmodified query's predicted class probability
    before constructing this game. Never pass predicted class labels.
    """

    def __init__(self, predict: ScalarPredict, background: pd.DataFrame,
                 query: pd.DataFrame, *, batch_size: int = 1024):
        if (background.empty or not background.columns.is_unique
                or len(query) != 1 or not query.columns.equals(background.columns)):
            raise ValueError("Use nonempty unique-column background and one query with identical ordered columns.")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        self.predict = predict
        self.background = background.copy(deep=True)
        self.query = query.copy(deep=True)
        self.batch_size = batch_size
        self.n_features = len(background.columns)
        self.requests = self.scored_rows = 0

    def _score(self, rows: pd.DataFrame) -> np.ndarray:
        output = []
        for start in range(0, len(rows), self.batch_size):
            batch = rows.iloc[start:start + self.batch_size].reset_index(drop=True)
            result = self.predict(batch)
            self.requests += 1
            self.scored_rows += len(batch)
            if not isinstance(result, pd.Series) or not result.index.equals(batch.index):
                raise ValueError("Scalar predictor must return a Series aligned to input rows.")
            values = result.to_numpy(dtype=float)
            if values.shape != (len(batch),) or not np.isfinite(values).all():
                raise ValueError("Scalar predictor must return one finite value per row.")
            output.append(values)
        return np.concatenate(output)

    def __call__(self, coalitions: Iterable[int]) -> np.ndarray:
        """Evaluate bitmask coalitions with bounded memory and no persistent cache."""
        masks = list(coalitions)
        if any(not isinstance(m, (int, np.integer)) or m < 0
               or m >= 2**self.n_features for m in masks):
            raise ValueError("Coalitions must be integer bitmasks in feature range.")
        results = []
        # Build only enough donor blocks for a bounded prediction batch.
        block_size = max(1, self.batch_size // len(self.background))
        for start in range(0, len(masks), block_size):
            blocks = []
            for mask in masks[start:start + block_size]:
                block = self.background.copy(deep=True)
                for j, column in enumerate(block.columns):
                    if mask & (1 << j):
                        # Series repetition preserves categorical and extension dtypes.
                        block[column] = self.query[column].iloc[np.zeros(len(block), dtype=int)].set_axis(block.index)
                blocks.append(block)
            scores = self._score(pd.concat(blocks, ignore_index=True))
            results.extend(scores.reshape(len(blocks), len(self.background)).mean(axis=1))
        return np.asarray(results, dtype=float)


class ExactShapley:
    """Enumerate every subset. Exponential cost is explicitly limited by default."""

    def __init__(self, predict: ScalarPredict, background: pd.DataFrame, *,
                 max_features: int = 10, batch_size: int = 1024):
        if max_features < 1 or len(background.columns) > max_features:
            raise ValueError("Exact enumeration exceeds max_features.")
        self.predict = predict
        self.background = background.copy(deep=True)
        self.batch_size = batch_size

    def explain(self, query: pd.DataFrame) -> Explanation:
        game = ReplacementGame(self.predict, self.background, query, batch_size=self.batch_size)
        n = game.n_features
        values = game(range(2**n))
        phi = np.zeros(n)
        for j in range(n):
            for mask in range(2**n):
                if not mask & (1 << j):
                    phi[j] += (values[mask | (1 << j)] - values[mask]) / (n * comb(n - 1, mask.bit_count()))
        prediction = float(values[-1])
        baseline = float(values[0])
        return Explanation(pd.Series(phi, index=self.background.columns, name="attribution"),
                           baseline, prediction, prediction - baseline - float(phi.sum()),
                           game.requests, game.scored_rows, len(values))


__all__ = ["ExactShapley", "Explanation", "ReplacementGame"]
