"""Shapley attribution under a fixed original-column replacement game."""

from collections.abc import Callable, Iterable
from copy import deepcopy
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


def _check_received_prediction(game, query, expected):
    if expected is None:
        return None
    expected = float(expected)
    if not np.isfinite(expected):
        raise ValueError("The received prediction must be finite.")
    observed = float(game._score(query)[0])
    if not np.isclose(observed, expected, rtol=1e-5, atol=1e-6):
        raise ValueError("The scalar callable does not reproduce the received prediction; preserve its original batch context and precision.")
    return expected


def _reported_prediction(game_value, expected):
    if expected is not None and not np.isclose(game_value, expected, rtol=1e-5, atol=1e-6):
        raise ValueError("The masking game's full coalition differs from the received prediction.")
    return float(game_value) if expected is None else expected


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
                 query: pd.DataFrame, *, batch_size: int = 1):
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
        groups, other = {}, []
        for position, dtype in enumerate(self.background.dtypes):
            if isinstance(dtype, np.dtype) and dtype.kind in "biufc":
                groups.setdefault(dtype, []).append(position)
            else:
                other.append(position)
        self._numeric_groups = tuple((tuple(positions), dtype) for dtype, positions in groups.items())
        self._other_positions = tuple(other)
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
                blocks.append(self.masked_rows(mask))
            scores = self._score(pd.concat(blocks, ignore_index=True))
            results.extend(scores.reshape(len(blocks), len(self.background)).mean(axis=1))
        return np.asarray(results, dtype=float)

    def masked_rows(self, mask: int) -> pd.DataFrame:
        """Construct one coalition's original-column donor rows without scoring."""
        if not isinstance(mask, (int, np.integer)) or not 0 <= mask < 2**self.n_features:
            raise ValueError("Coalition must be an integer bitmask in feature range.")
        mask = int(mask)
        if not mask or not self._numeric_groups:
            block = self.background.copy(deep=True)
            for j, column in enumerate(block.columns):
                if mask & (1 << j):
                    block[column] = self.query[column].iloc[np.zeros(len(block), dtype=int)].set_axis(block.index)
            return block
        parts = []
        for positions, dtype in self._numeric_groups:
            # Select a homogeneous column group BEFORE extracting the query row.
            # Whole-row promotion would silently round uint64 values above 2**53.
            columns = list(positions)
            values = self.background.iloc[:, columns].to_numpy(dtype=dtype, copy=True)
            selected = [i for i, position in enumerate(positions) if mask & (1 << position)]
            if selected:
                query_values = self.query.iloc[:, columns].to_numpy(dtype=dtype, copy=False)[0]
                values[:, selected] = query_values[selected]
            parts.append(pd.DataFrame(values, index=self.background.index,
                                      columns=self.background.columns.take(columns)))
        if self._other_positions:
            other = self.background.iloc[:, list(self._other_positions)].copy(deep=True)
            for position, column in zip(self._other_positions, other.columns):
                if mask & (1 << position):
                    other[column] = self.query[column].iloc[np.zeros(len(other), dtype=int)].set_axis(other.index)
            parts.append(other)
        block = parts[0] if len(parts) == 1 else pd.concat(parts, axis=1)
        if not block.columns.equals(self.background.columns):
            block = block.reindex(columns=self.background.columns)
        block.attrs = deepcopy(self.background.attrs)
        return block


def validate_batch_game(predict: ScalarPredict, background: pd.DataFrame,
                        query: pd.DataFrame, *, batch_size: int = 1024,
                        samples: int = 16, seed: int = 42,
                        rtol: float = 1e-5, atol: float = 1e-6) -> dict:
    """Audit fixed mixed masks/donors against singleton calls before using reuse.

    This is an empirical contract check, not proof for every possible batch.
    It includes empty/full coalitions and seeded mixed masks and donor rows.
    Validation cost is reported separately from warm explanation latency.
    """
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 2:
        raise ValueError("samples must be an integer >=2.")
    batch = ReplacementGame(predict, background, query, batch_size=batch_size)
    single = ReplacementGame(predict, background, query, batch_size=1)
    rng = np.random.default_rng(seed)
    masks = [0, 2**batch.n_features - 1]
    for _ in range(samples - 2):
        masks.append(sum(1 << j for j, present in enumerate(rng.integers(0, 2, batch.n_features)) if present))
    donors = rng.integers(0, len(background), size=samples)
    rows = pd.concat([batch.masked_rows(mask).iloc[[donor]]
                      for mask, donor in zip(masks, donors)], ignore_index=True)
    batched, singleton = batch._score(rows), single._score(rows)
    discrepancy = np.abs(batched - singleton)
    return {"passed": bool(np.allclose(batched, singleton, rtol=rtol, atol=atol)),
            "max_absolute_error": float(discrepancy.max()), "rtol": rtol, "atol": atol,
            "samples": samples, "seed": seed, "masks_hex": [hex(m) for m in masks],
            "batch_values": batched.tolist(), "singleton_values": singleton.tolist(),
            "donor_positions": donors.tolist(), "batch_size": batch_size,
            "requests": batch.requests + single.requests,
            "scored_rows": batch.scored_rows + single.scored_rows}


class ExactShapley:
    """Enumerate every subset. Exponential cost is explicitly limited by default."""

    def __init__(self, predict: ScalarPredict, background: pd.DataFrame, *,
                 max_features: int = 10, batch_size: int = 1):
        if max_features < 1 or len(background.columns) > max_features:
            raise ValueError("Exact enumeration exceeds max_features.")
        self.predict = predict
        self.background = background.copy(deep=True)
        self.batch_size = batch_size

    def explain(self, query: pd.DataFrame, *, expected_prediction: float | None = None) -> Explanation:
        game = ReplacementGame(self.predict, self.background, query, batch_size=self.batch_size)
        expected = _check_received_prediction(game, query, expected_prediction)
        n = game.n_features
        values = game(range(2**n))
        phi = _exact_values(values, n)
        prediction = _reported_prediction(values[-1], expected)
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
                 permutations: int = 32, seed: int = 42, batch_size: int = 1,
                 reuse: bool = True):
        if not isinstance(permutations, int) or permutations < 1:
            raise ValueError("permutations must be a positive integer.")
        self.predict = predict
        self.background = background.copy(deep=True)
        self.permutations = permutations
        self.seed = seed
        self.batch_size = batch_size
        self.reuse = reuse

    def explain(self, query: pd.DataFrame, *, expected_prediction: float | None = None) -> Explanation:
        game = ReplacementGame(self.predict, self.background, query, batch_size=self.batch_size)
        expected = _check_received_prediction(game, query, expected_prediction)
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
        prediction = _reported_prediction(path_values[0, -1], expected)
        return Explanation(pd.Series(phi, index=self.background.columns, name="attribution"),
                           baseline, prediction, prediction - baseline - float(phi.sum()),
                           game.requests, game.scored_rows, coalitions)


__all__ = ["ExactShapley", "PermutationShapley", "Explanation", "ReplacementGame", "validate_batch_game"]
