"""Evaluator-only equal-budget correction and untouched held-out loss."""
from collections.abc import Callable, Mapping, Sequence
import time
from typing import Any

import numpy as np
import pandas as pd

from . import _labels, _probabilities, review_budget


def evaluate_corrections(
    X_train: pd.DataFrame,
    observed_labels: pd.Series,
    original_labels: pd.Series,
    X_test: pd.DataFrame,
    test_labels: pd.Series,
    *,
    rankings: Mapping[str, Sequence[int]],
    estimator_factory: Callable[[], Any],
    classes: Sequence,
) -> dict:
    """Restore only verified planted labels in each arm's equal-budget queue.

    This function is an offline synthetic evaluator. Never pass original labels
    to a detector. A ranking is a complete permutation of input row positions;
    suggestions are deliberately not consumed. Noisy and original-label models
    are references, and every fit uses a fresh estimator with caller-fixed options.
    """
    if X_train.empty or X_test.empty or not X_train.columns.equals(X_test.columns):
        raise ValueError('Train and held-out features need identical nonempty schemas.')
    for y in (observed_labels, original_labels):
        if not isinstance(y, pd.Series) or not X_train.index.equals(y.index):
            raise ValueError('Training label Series must match training feature index/order.')
    if not isinstance(test_labels, pd.Series) or not X_test.index.equals(test_labels.index):
        raise ValueError('Test labels must match untouched held-out feature index/order.')
    classes, _ = _labels(observed_labels, classes)
    _labels(original_labels, classes)
    _, encoded_test = _labels(test_labels, classes)
    n = len(X_train)
    budget = review_budget(n)
    labels_to_fit = {'reference_noisy': observed_labels.copy(),
                     'reference_original': original_labels.copy()}
    corrected_counts = {}
    for name, ranking in rankings.items():
        if name in labels_to_fit:
            raise ValueError('Ranking names must be unique and cannot use reference names.')
        order = np.asarray(ranking)
        if (order.shape != (n,) or order.dtype.kind not in 'iu' or
                not np.array_equal(np.sort(order), np.arange(n))):
            raise ValueError('Each ranking must be a complete permutation of row positions.')
        selected = order[:budget]
        corrected = observed_labels.copy()
        corrected.iloc[selected] = original_labels.iloc[selected].to_numpy()
        corrected_counts[name] = int((observed_labels.iloc[selected].to_numpy() !=
                                       original_labels.iloc[selected].to_numpy()).sum())
        labels_to_fit[name] = corrected
    results = {}
    # Retain weak references to avoid keeping fitted GPU contexts alive.
    import weakref
    fitted = []
    for name, labels in labels_to_fit.items():
        start = time.perf_counter()
        model = estimator_factory()
        if any(previous() is model for previous in fitted):
            raise ValueError('estimator_factory must return a fresh downstream model per arm.')
        try:
            fitted.append(weakref.ref(model))
        except TypeError:
            fitted.append(lambda model=model: model)
        model.fit(X_train.copy(), labels.copy())
        model_classes = pd.Index(model.classes_)
        if not model_classes.is_unique or set(model_classes) != set(classes):
            raise ValueError('Downstream class scores must cover exactly the declared classes.')
        raw = model.predict_proba(X_test.copy())
        if isinstance(raw, pd.DataFrame) and (not raw.index.equals(X_test.index) or
                                              not raw.columns.equals(model_classes)):
            raise ValueError('Downstream score DataFrame must preserve query index and class order.')
        probabilities = _probabilities(raw, len(X_test), len(classes))[:, model_classes.get_indexer(classes)]
        true_scores = probabilities[np.arange(len(X_test)), encoded_test]
        loss = float(-np.log(np.clip(true_scores, np.finfo(float).eps, 1)).mean())
        results[name] = {'downstream_log_loss': loss,
                         'downstream_fit_and_prediction_seconds': time.perf_counter() - start,
                         'review_budget': None if name.startswith('reference_') else budget,
                         'corrected_planted_labels': corrected_counts.get(name)}
        del model
    return results
