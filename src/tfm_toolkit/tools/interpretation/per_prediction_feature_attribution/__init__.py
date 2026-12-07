"""Shapley attribution under a fixed original-column replacement game."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd

ScalarPredict = Callable[[pd.DataFrame], pd.Series]


def _same_dtype(left, right):
    return (pd.api.types.is_dtype_equal(left, right)
            and (not isinstance(left, pd.CategoricalDtype)
                 or left.categories.equals(right.categories)))


def _exact_values(values, n):
    phi = np.zeros(n)
    for j in range(n):
        for mask in range(2**n):
            if not mask & (1 << j):
                phi[j] += (values[mask | (1 << j)] - values[mask]) / (n * comb(n - 1, mask.bit_count()))
    return phi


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
    coalition_values: tuple[float, ...] | None = None


class ReplacementGame:
    """A query and fixed whole-row donors; preprocessing stays in predict.

    The scalar callable must return a finite Series aligned to the input index.
    For classification bind the unmodified query's predicted class probability
    before constructing this game. Never pass predicted class labels.
    """

    def __init__(self, predict: ScalarPredict, background: pd.DataFrame,
                 query: pd.DataFrame, *, batch_size: int = 1024):
        if (not isinstance(background, pd.DataFrame) or not isinstance(query, pd.DataFrame)
                or background.empty or not background.columns.is_unique
                or len(query) != 1 or not query.columns.equals(background.columns)):
            raise ValueError("Use nonempty unique-column background and one query with identical ordered columns.")
        if any(not _same_dtype(background[c].dtype, query[c].dtype)
               for c in background.columns):
            raise ValueError("Background and query must have the same original-column dtypes.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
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
        phi = _exact_values(values, n)
        prediction = float(values[-1])
        baseline = float(values[0])
        return Explanation(pd.Series(phi, index=self.background.columns, name="attribution"),
                           baseline, prediction, prediction - baseline - float(phi.sum()),
                           game.requests, game.scored_rows, len(values), tuple(map(float, values)))


class PermutationShapley:
    """Average forward/reverse paths, reusing coalitions within one request.

    Unlike exact enumeration this supports wide tables. The number of paired
    permutations is explicit; accuracy and reference convergence must be measured.
    No values are reused across query requests or fitted predictors.
    """

    def __init__(self, predict: ScalarPredict, background: pd.DataFrame, *,
                 permutations: int = 32, seed: int = 42, batch_size: int = 1024,
                 reuse: bool = True):
        if not isinstance(permutations, int) or permutations < 1:
            raise ValueError("permutations must be a positive integer.")
        self.predict = predict
        self.background = background.copy(deep=True)
        self.permutations = permutations
        self.seed = seed
        self.batch_size = batch_size
        self.reuse = reuse

    def explain(self, query: pd.DataFrame) -> Explanation:
        game = ReplacementGame(self.predict, self.background, query, batch_size=self.batch_size)
        n = game.n_features
        rng = np.random.default_rng(self.seed)
        paths = []
        orders = []
        for _ in range(self.permutations):
            order = rng.permutation(n)
            for sequence in (order, order[::-1]):
                mask = 0
                path = [mask]
                for j in sequence:
                    mask |= 1 << int(j)
                    path.append(mask)
                orders.append(sequence)
                paths.extend(path)
        if self.reuse:
            unique = list(dict.fromkeys(paths))
            scored = dict(zip(unique, game(unique)))
            path_values = np.array([scored[m] for m in paths]).reshape(-1, n + 1)
            coalitions = len(unique)
        else:
            path_values = game(paths).reshape(-1, n + 1)
            coalitions = len(paths)
            scored = dict(zip(paths, path_values.ravel()))
        phi = np.zeros(n)
        for order, values in zip(orders, path_values):
            phi[order] += np.diff(values)
        phi /= len(orders)
        # A complete table already contains the exact answer. Use it in both
        # reuse and control modes, without spending additional prediction calls.
        if n <= 10 and len(scored) == 2**n:
            phi = _exact_values(scored, n)
        baseline = float(path_values[0, 0])
        prediction = float(path_values[0, -1])
        return Explanation(pd.Series(phi, index=self.background.columns, name="attribution"),
                           baseline, prediction, prediction - baseline - float(phi.sum()),
                           game.requests, game.scored_rows, coalitions)


__all__ = ["ExactShapley", "PermutationShapley", "Explanation", "ReplacementGame"]
