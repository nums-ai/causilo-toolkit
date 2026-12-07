"""Loss-based group ranking for a fixed fitted predictor."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Hashable

import numpy as np
import pandas as pd

Predict = Callable[[pd.DataFrame], np.ndarray | pd.Series | pd.DataFrame]
Loss = Callable[[np.ndarray, np.ndarray], float]
Groups = Mapping[str, Sequence[Hashable]]


@dataclass(frozen=True)
class GroupRanking:
    """Scores in descending order, member columns, and ranking work counters."""

    scores: dict[str, float]
    groups: dict[str, tuple[Hashable, ...]]
    predictor_calls: int
    scored_rows: int
    paths: int
    coalitions: int

    def retained_columns(self) -> tuple[Hashable, ...]:
        """Return the members of the top half of groups, rounded up."""
        keep = tuple(self.scores)[: (len(self.scores) + 1) // 2]
        return tuple(column for group in keep for column in self.groups[group])


def discover_groups(
    training: pd.DataFrame, *, threshold: float = 0.9
) -> dict[str, tuple[Hashable, ...]]:
    """Join train columns connected by absolute Spearman correlation.

    Categorical, constant and uncorrelated columns remain singleton groups.
    Supply a domain-defined partition to group categorical or derived features.
    """
    if training.empty or not training.columns.is_unique:
        raise ValueError("Training must contain rows and unique columns.")
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1].")
    roots = list(range(len(training.columns)))

    def root(column: int) -> int:
        while roots[column] != column:
            roots[column] = roots[roots[column]]
            column = roots[column]
        return column

    numeric = training.select_dtypes(include=["number", "bool"])
    correlation = numeric.corr(method="spearman", min_periods=3).abs().to_numpy()
    left, right = np.nonzero(np.triu(correlation >= threshold, k=1))
    numeric_positions = training.columns.get_indexer(numeric.columns)
    for i, j in zip(left, right):
        roots[root(numeric_positions[j])] = root(numeric_positions[i])
    components: dict[int, list[Hashable]] = {}
    for position, column in enumerate(training.columns):
        components.setdefault(root(position), []).append(column)
    return {
        f"group_{i}": tuple(columns) for i, columns in enumerate(components.values())
    }


class _CoalitionLoss:
    def __init__(
        self,
        predict: Predict,
        X: pd.DataFrame,
        y: np.ndarray,
        groups: Groups,
        loss: Loss,
        background: pd.DataFrame,
        batch_rows: int,
    ) -> None:
        self.predict, self.X, self.y, self.loss = predict, X, y, loss
        self.groups, self.background = tuple(groups.values()), background
        self.batch_rows = batch_rows
        self.full = (1 << len(groups)) - 1
        self.cache: dict[int, float] = {}
        self.predictor_calls = self.scored_rows = 0
        self._prediction_shape: tuple[int, ...] | None = None

    def _predict(self, rows: pd.DataFrame) -> np.ndarray:
        self.predictor_calls += 1
        self.scored_rows += len(rows)
        raw = self.predict(rows)
        if isinstance(raw, (pd.Series, pd.DataFrame)) and not raw.index.equals(rows.index):
            raise ValueError("Pandas predictions must preserve the input index and row order.")
        result = np.asarray(raw, dtype=float)
        if (result.ndim not in (1, 2) or result.shape[0] != len(rows)
                or (result.ndim == 2 and not result.shape[1])
                or not np.isfinite(result).all()):
            raise ValueError("Predict must return finite scalar values or a matrix in row order.")
        if self._prediction_shape is None:
            self._prediction_shape = result.shape[1:]
        if result.shape[1:] != self._prediction_shape:
            raise ValueError("Predict changed its output shape across batches.")
        return result

    def _batched(self, rows: pd.DataFrame) -> np.ndarray:
        return np.concatenate([
            self._predict(rows.iloc[start:start + self.batch_rows])
            for start in range(0, len(rows), self.batch_rows)
        ])

    def __call__(self, mask: int) -> float:
        if mask in self.cache:
            return self.cache[mask]
        if mask == self.full:
            predictions = self._batched(self.X)
        elif mask == 0:
            mean = self._batched(self.background).mean(axis=0)
            predictions = np.broadcast_to(mean, (len(self.X), *mean.shape))
        else:
            columns = [
                column
                for i, group in enumerate(self.groups) if not mask & (1 << i)
                for column in group
            ]
            chunks = []
            donors = len(self.background)
            for start in range(0, len(self.X), self.batch_rows):
                queries = self.X.iloc[start:start + self.batch_rows]
                query_positions = np.arange(len(queries))
                mean = None
                donors_per_batch = max(1, self.batch_rows // len(queries))
                for first in range(0, donors, donors_per_batch):
                    donor_positions = np.arange(first, min(first + donors_per_batch, donors))
                    block = queries.iloc[np.tile(query_positions, len(donor_positions))].copy()
                    donors_block = self.background.iloc[
                        np.repeat(donor_positions, len(queries))
                    ]
                    for column in columns:
                        block[column] = donors_block[column].array
                    values = self._predict(block)
                    summed = values.reshape(len(donor_positions), len(queries), *values.shape[1:]).sum(axis=0)
                    mean = summed if mean is None else mean + summed
                chunks.append(mean / donors)
            predictions = np.concatenate(chunks)
        score = float(self.loss(self.y, predictions))
        if not np.isfinite(score):
            raise ValueError("Loss must return a finite scalar.")
        self.cache[mask] = score
        return score


def _path(order: Sequence[int]) -> tuple[int, ...]:
    masks = [0]
    for group in order:
        masks.append(masks[-1] | (1 << group))
    return tuple(masks)


def rank_groups(
    predict: Predict,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    groups: Groups,
    loss: Loss,
    *,
    background: pd.DataFrame,
    seed: int = 0,
    max_evaluations: int | None = None,
    max_paths: int = 64,
    batch_rows: int = 1024,
) -> GroupRanking:
    """Rank groups by mean marginal loss reduction along sampled coalition paths.

    Masked columns come jointly from a training donor, and predictions are
    averaged over all supplied donors before evaluating loss. The budget is in
    units of validation rows scored and includes all prediction work. The
    fitted callable must be row independent and accept batched DataFrames.
    """
    if X.empty or background.empty or not X.columns.is_unique or not X.columns.equals(background.columns):
        raise ValueError("Ranking and background data need rows and the same unique columns in order.")
    if not X.dtypes.equals(background.dtypes):
        raise ValueError("Ranking and background data need matching feature dtypes.")
    if isinstance(y, pd.Series) and not y.index.equals(X.index):
        raise ValueError("Ranking labels must share the ranking data's index.")
    labels = np.asarray(y)
    if labels.shape != (len(X),) or pd.isna(labels).any():
        raise ValueError("Supply one non-missing label for each ranking row.")
    members = {name: tuple(columns) for name, columns in groups.items()}
    flattened = [column for columns in members.values() for column in columns]
    positions = X.columns.get_indexer(flattened)
    if not members or not all(members.values()) or sorted(positions) != list(range(len(X.columns))):
        raise ValueError("Groups must partition the feature columns exactly once.")
    if max_paths < 1 or batch_rows < 1:
        raise ValueError("max_paths and batch_rows must be positive.")
    n_groups = len(members)
    donors = len(background)
    empty_cost = (donors + len(X) - 1) // len(X)
    minimum = 1 + empty_cost + (n_groups - 1) * donors
    budget = max_evaluations if max_evaluations is not None else minimum * 16
    if budget < minimum:
        raise ValueError(f"max_evaluations must be at least {minimum} for this group map and background.")

    evaluate = _CoalitionLoss(predict, X, labels, members, loss, background, batch_rows)
    rng = np.random.default_rng(seed)
    scores = np.zeros(n_groups)
    paths = 0
    spent = 1 + empty_cost
    seen = {0, evaluate.full}
    for _ in range(max_paths):
        order = tuple(int(i) for i in rng.permutation(n_groups))
        pair = ((order, _path(order)), (order[::-1], _path(order[::-1])))
        candidates = tuple(islice(pair, max_paths - paths))
        new_masks = {mask for _, masks in candidates for mask in masks} - seen
        if spent + len(new_masks) * donors > budget:
            candidates = pair[:1]
            new_masks = set(candidates[0][1]) - seen
            if spent + len(new_masks) * donors > budget:
                break
        for sequence, masks in candidates:
            for group, before, after in zip(sequence, masks, masks[1:]):
                scores[group] += evaluate(before) - evaluate(after)
        paths += len(candidates)
        spent += len(new_masks) * donors
        seen.update(new_masks)
        if paths == max_paths or n_groups == 1:
            break

    ordered = sorted(zip(members, scores / paths), key=lambda item: -item[1])
    return GroupRanking(
        {name: float(score) for name, score in ordered},
        {name: members[name] for name, _ in ordered},
        evaluate.predictor_calls, evaluate.scored_rows, paths, len(evaluate.cache),
    )


__all__ = ["GroupRanking", "discover_groups", "rank_groups"]
