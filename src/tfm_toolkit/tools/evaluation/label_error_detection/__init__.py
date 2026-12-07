"""Leakage-checked out-of-fold probabilities and label-review queues.

The estimator factory must return a fresh classifier exposing fit,
predict_proba and classes_. Provider invocation stays outside the detector.
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any
import weakref

import numpy as np
import pandas as pd

__all__ = ["OOFProbabilities", "collect_oof", "rank_label_errors", "review_budget"]


def _probabilities(values: Any, n: int, k: int) -> np.ndarray:
    p = np.array(values, dtype=float, copy=True)
    if p.shape != (n, k) or not np.isfinite(p).all():
        raise ValueError("Probabilities must be a finite n_rows by n_classes matrix.")
    if (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Probability rows must be nonnegative and sum to one.")
    return p


def _labels(y: pd.Series, classes: Sequence) -> tuple[pd.Index, np.ndarray]:
    classes = pd.Index(classes)
    if len(classes) < 2 or not classes.is_unique or classes.hasnans:
        raise ValueError("classes must contain at least two unique non-missing labels.")
    if y.isna().any():
        raise ValueError("Observed labels must be non-missing.")
    encoded = classes.get_indexer(y)
    if (encoded < 0).any():
        raise ValueError("Every observed label must occur in classes.")
    return classes, encoded


@dataclass(frozen=True)
class OOFProbabilities:
    """Explicit source IDs, class order, probabilities, and held-out fold IDs.

    IDs are independent of the DataFrame index, which may contain duplicates.
    Save these fields together when caching predictions for offline evaluation.
    """
    row_ids: tuple
    classes: tuple
    probabilities: np.ndarray
    fold_ids: tuple


def collect_oof(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    row_ids: Sequence,
    fold_ids: Sequence,
    estimator_factory: Callable[[], Any],
    classes: Sequence | None = None,
    on_fold: Callable[[Any, Any], None] | None = None,
) -> OOFProbabilities:
    """Fit a fresh estimator per explicit fold and scatter by row position.

    No training row or exact duplicate feature row may occur in its validation
    context. All classes must be available in every training fold. Model class
    columns are reordered explicitly; missing or additional classes fail closed.
    """
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique feature columns.")
    if not isinstance(y, pd.Series) or not X.index.equals(y.index):
        raise ValueError("y must be a Series with exactly the X index in input order.")
    ids = pd.Index(row_ids)
    folds = pd.Index(fold_ids)
    if len(ids) != len(X) or not ids.is_unique or ids.hasnans:
        raise ValueError("row_ids must be unique non-missing source IDs, one per row.")
    if len(folds) != len(X) or folds.hasnans or folds.nunique() < 2:
        raise ValueError("fold_ids must assign every row to at least two non-missing folds.")
    classes, _ = _labels(y, pd.unique(y) if classes is None else classes)
    # Hashing is conservative: a hash collision can reject a valid assignment,
    # but cannot let identical feature rows leak across folds.
    hashes = pd.util.hash_pandas_object(X, index=False)
    grouped = pd.DataFrame({"hash": hashes.to_numpy(), "fold": folds.to_numpy()})
    if grouped.groupby("hash", sort=False)["fold"].nunique().gt(1).any():
        raise ValueError("Identical feature rows must remain in the same OOF fold.")
    result = np.empty((len(X), len(classes)), dtype=float)
    estimators = []
    for fold in pd.unique(folds):
        valid = np.flatnonzero(folds == fold)
        train = np.flatnonzero(folds != fold)
        if set(pd.unique(y.iloc[train])) != set(classes):
            raise ValueError("Every training fold must contain all declared classes.")
        model = estimator_factory()
        if any(model is previous() for previous in estimators):
            raise ValueError("estimator_factory must return a fresh estimator per fold.")
        try:
            estimators.append(weakref.ref(model))
        except TypeError:
            # Rare non-weak-referenceable estimators require a strong reference
            # to detect a factory that reuses mutable fitted state.
            estimators.append(lambda model=model: model)
        model.fit(X.iloc[train].copy(), y.iloc[train].copy())
        model_classes = pd.Index(model.classes_)
        if not model_classes.is_unique or set(model_classes) != set(classes):
            raise ValueError("Estimator classes_ must match the declared classes exactly.")
        raw = model.predict_proba(X.iloc[valid].copy())
        if isinstance(raw, pd.DataFrame):
            if not raw.index.equals(X.iloc[valid].index) or not raw.columns.equals(model_classes):
                raise ValueError("Probability DataFrame must match query index and classes_.")
        p = _probabilities(raw, len(valid), len(classes))
        result[valid] = p[:, model_classes.get_indexer(classes)]
        if on_fold is not None:
            on_fold(fold, model)
        del model
    result.setflags(write=False)
    return OOFProbabilities(tuple(ids), tuple(classes), result, tuple(folds))


def review_budget(n_rows: int) -> int:
    """Notion protocol: ceil(1%), minimum 20, maximum 200, capped by rows."""
    if isinstance(n_rows, bool) or not isinstance(n_rows, Integral) or n_rows < 1:
        raise ValueError("n_rows must be a positive integer.")
    return min(n_rows, 200, max(20, int(np.ceil(n_rows * .01))))


def rank_label_errors(y: pd.Series, oof: OOFProbabilities, *, row_ids: Sequence) -> pd.DataFrame:
    """Rank every row by class-calibrated alternative-label evidence.

    This independent candidate scales each class score by mean self-confidence
    on rows observed in that class, then ranks alternative minus given evidence.
    High scores are review priorities, not confirmed errors. No clean labels,
    planted mask, features or audit evidence enter this function.
    """
    if not isinstance(y, pd.Series) or tuple(row_ids) != oof.row_ids:
        raise ValueError("row_ids must match cached OOF source IDs exactly in order.")
    if len(y) != len(oof.row_ids) or len(oof.fold_ids) != len(y):
        raise ValueError("Labels and fold IDs must match the OOF row count.")
    if not pd.Index(oof.row_ids).is_unique or pd.Index(oof.row_ids).hasnans:
        raise ValueError("OOF source IDs must be unique and non-missing.")
    classes, encoded = _labels(y, oof.classes)
    p = _probabilities(oof.probabilities, len(y), len(classes))
    thresholds = np.array([p[encoded == k, k].mean() if (encoded == k).any() else np.nan
                           for k in range(len(classes))])
    if not np.isfinite(thresholds).all():
        raise ValueError("Every class needs at least one observed label.")
    evidence = p / np.maximum(thresholds, np.finfo(float).eps)
    given = evidence[np.arange(len(y)), encoded].copy()
    evidence[np.arange(len(y)), encoded] = -np.inf
    alternatives = evidence.argmax(axis=1)
    scores = evidence[np.arange(len(y)), alternatives] - given
    order = np.argsort(-scores, kind="stable")
    return pd.DataFrame({
        "position": order,
        "row_id": np.asarray(oof.row_ids)[order],
        "observed_label": y.to_numpy()[order],
        "suggested_label": classes.to_numpy()[alternatives[order]],
        "review_score": scores[order],
        "given_probability": p[np.arange(len(y)), encoded][order],
    }).rename_axis("review_rank")
