"""Adapters for the pinned external grouped-importance benchmark baselines."""

from collections.abc import Callable, Hashable, Mapping, Sequence
from importlib.metadata import version
from typing import Any

import numpy as np
import pandas as pd

Predict = Callable[[pd.DataFrame], np.ndarray]
Loss = Callable[[np.ndarray, np.ndarray], float]
RowLoss = Callable[[np.ndarray, np.ndarray], np.ndarray]
Groups = Mapping[str, Sequence[Hashable]]

PERMUTATION_UPSTREAM_SEED = 42
SAGE_BATCH_SIZE = 16
SAGE_MAX_PERMUTATIONS = 1024
SAGE_CONVERGENCE_THRESHOLD = 0.025


def _require_version(package: str, expected: str) -> None:
    installed = version(package)
    if installed != expected:
        raise RuntimeError(f"Benchmark requires {package}=={expected}, found {installed}.")


def _positions(X: pd.DataFrame, groups: Groups) -> dict[str, np.ndarray]:
    if X.empty or not X.columns.is_unique:
        raise ValueError("Ranking rows must contain unique feature columns.")
    positions = {name: X.columns.get_indexer(columns) for name, columns in groups.items()}
    if not positions or any(len(columns) == 0 for columns in positions.values()):
        raise ValueError("Benchmark requires nonempty groups.")
    if sorted(np.concatenate(list(positions.values()))) != list(range(X.shape[1])):
        raise ValueError("Groups must partition all feature columns.")
    return positions


def _targets(X: pd.DataFrame, y: Any) -> np.ndarray:
    values = np.asarray(y)
    if values.shape != (len(X),):
        raise ValueError("Ranking targets must have one value per row.")
    if isinstance(y, pd.Series) and not X.index.equals(y.index):
        raise ValueError("Ranking targets must have the same index as ranking rows.")
    return values


class _RowReferences:
    """Let array-only explainers exchange row positions without coercing data."""

    def __init__(self, rows: pd.DataFrame, predict: Predict) -> None:
        self.rows = rows
        self.predict = predict

    def encode(self, positions: np.ndarray) -> np.ndarray:
        return np.repeat(positions[:, None], self.rows.shape[1], axis=1)

    def __call__(self, references: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(
            {
                column: self.rows.iloc[:, position].array.take(references[:, position])
                for position, column in enumerate(self.rows.columns)
            }
        )
        frame.columns = self.rows.columns
        return np.asarray(self.predict(frame))


def rank_permutation(
    predict: Predict,
    X: pd.DataFrame,
    y: Any,
    groups: Groups,
    loss: Loss,
    *,
    repeats: int,
    seed: int,
) -> dict[str, float]:
    """Run Scikit-Explain grouped permutation with the original loss and fitted predictor.

    The wrapper seed orders the input rows. The pinned grouped method uses an
    internal bootstrap seed of 42 and does not expose a seed parameter.
    """
    _require_version("scikit-explain", "1.0.0")
    from skexplain import ExplainToolkit
    from sklearn.base import BaseEstimator

    if not 1 <= repeats <= 10_000:
        raise ValueError("Scikit-Explain requires between 1 and 10,000 repeats.")
    positions = _positions(X, groups)
    y_values = _targets(X, y)
    ref = _RowReferences(X, predict)
    order = np.random.default_rng(seed).permutation(len(X))

    class FittedPrediction(BaseEstimator):
        # Scikit-Explain checks fitted status and selects its prediction route
        # by method name. The raw route preserves all probability columns.
        def __sklearn_is_fitted__(self) -> bool:
            return True

        def fit(self, *_: Any) -> "FittedPrediction":
            return self

        def predict(self, references: np.ndarray) -> np.ndarray:
            return ref(references)

    def evaluate(targets: np.ndarray, predictions: np.ndarray) -> float:
        return loss(targets, predictions)

    explainer = ExplainToolkit(
        estimators=("fixed", FittedPrediction()),
        X=pd.DataFrame(ref.encode(order)),
        y=y_values[order],
        estimator_output="raw",
        seaborn_kws=False,
    )
    result = explainer.grouped_permutation_importance(
        perm_method="grouped",
        evaluation_fn=evaluate,
        scoring_strategy="maximize",
        n_permute=repeats,
        groups=positions,
        subsample=1.0,
        n_jobs=1,
    )
    names = result["grouped_rankings__fixed"].values.tolist()
    means = result["grouped_scores__fixed"].values.mean(axis=1).tolist()
    return dict(zip(names, means, strict=True))


def rank_sage(
    predict: Predict,
    X: pd.DataFrame,
    y: Any,
    groups: Groups,
    loss: Loss,
    *,
    background: pd.DataFrame,
    seed: int,
    row_loss: RowLoss | None = None,
    max_permutations: int = SAGE_MAX_PERMUTATIONS,
    batch_size: int = SAGE_BATCH_SIZE,
    threshold: float = SAGE_CONVERGENCE_THRESHOLD,
    diagnostics: dict[str, float | int | bool | None] | None = None,
) -> dict[str, float]:
    """Run the pinned SAGE permutation estimator on groups and fixed donor rows.

    SAGE requires additive row loss. Pass an equivalent vectorized row loss
    for throughput, or this adapter evaluates the scalar loss on one row at a
    time. A ranking at the hard cap is returned with convergence diagnostics.
    """
    _require_version("sage-importance", "0.0.6")
    from sage import GroupedMarginalImputer, PermutationEstimator

    if batch_size < 2 or max_permutations < batch_size or max_permutations % batch_size:
        raise ValueError("SAGE's maximum permutations must be a positive multiple of batch_size >= 2.")
    if not 0 < threshold < 1:
        raise ValueError("SAGE's convergence threshold must be between zero and one.")
    positions = _positions(X, groups)
    y_values = _targets(X, y)
    if background.empty or not background.columns.equals(X.columns):
        raise ValueError("SAGE background must contain rows with the same ordered feature columns.")
    if not background.dtypes.equals(X.dtypes):
        raise ValueError("SAGE ranking rows and donor rows must have the same feature dtypes.")
    ref = _RowReferences(pd.concat([X, background], ignore_index=True), predict)
    ranking = ref.encode(np.arange(len(X)))
    donors = ref.encode(len(X) + np.arange(len(background)))

    class CountingImputer(GroupedMarginalImputer):
        permutations = 0

        def __call__(self, x: np.ndarray, included: np.ndarray) -> np.ndarray:
            if not included.any():
                self.permutations += len(x)
            return super().__call__(x, included)

    imputer = CountingImputer(ref, donors, list(positions.values()))
    estimator = PermutationEstimator(imputer, loss="mse", n_jobs=1, random_state=seed)

    def evaluate(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
        if row_loss is not None:
            losses = np.asarray(row_loss(targets, predictions), dtype=float)
        else:
            losses = np.array(
                [loss(targets[i : i + 1], predictions[i : i + 1]) for i in range(len(targets))]
            )
        if losses.shape != (len(targets),) or not np.isfinite(losses).all():
            raise ValueError("SAGE requires one finite loss per row.")
        return losses

    # SAGE 0.0.6 only accepts loss names at construction. Adapt the loss
    # callable in the direction and shape used by its upstream estimator.
    estimator.loss_fn = evaluate
    # The upstream variance can be slightly negative under cancellation.
    # Preserve its stopping behavior and record an undefined ratio as null.
    with np.errstate(invalid="ignore"):
        result = estimator(
            ranking, y_values, batch_size=batch_size, detect_convergence=True,
            thresh=threshold, n_permutations=max_permutations, bar=False,
        )
    ratio = float(np.max(result.std) / max(np.ptp(result.values), 1e-12))
    if diagnostics is not None:
        diagnostics.update(
            permutations=imputer.permutations,
            convergence_ratio=ratio if np.isfinite(ratio) else None,
            converged=ratio < threshold,
        )
    return dict(zip(groups, result.values.tolist(), strict=True))
