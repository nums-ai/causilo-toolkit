"""Choose a capped baseline on declared inner folds, never outer-test labels."""

from collections.abc import Mapping
import weakref

import numpy as np
import pandas as pd


def validate_folds(n_rows, folds, *, regime="iid", groups=None, times=None):
    """Validate explicit positions and boundary separation before any fitting.

    Temporal gap/calendar policy remains the caller's declared fold-generation
    responsibility; this rejects reversed time and shared boundary timestamps.
    """
    if regime not in ("iid", "grouped", "temporal"):
        raise ValueError("Declare iid, grouped, or temporal inner validation.")
    if regime == "grouped" and groups is None:
        raise ValueError("Grouped validation requires group identities.")
    if regime == "temporal" and times is None:
        raise ValueError("Temporal validation requires timestamps.")
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != (n_rows,):
            raise ValueError("Group identities must be complete and aligned to training rows.")
    if times is not None:
        times = np.asarray(times)
        if times.shape != (n_rows,):
            raise ValueError("Timestamps must be complete and aligned to training rows.")
    checked = []
    for train, validation in folds:
        train, validation = np.asarray(train), np.asarray(validation)
        for positions in (train, validation):
            if positions.ndim != 1 or positions.dtype.kind not in "iu" or not len(positions):
                raise ValueError("Inner folds require nonempty integer position vectors.")
            if (positions < 0).any() or (positions >= n_rows).any() or len(np.unique(positions)) != len(positions):
                raise ValueError("Inner fold positions must be unique training-side positions.")
        if np.intersect1d(train, validation).size:
            raise ValueError("Inner training and validation rows overlap.")
        if groups is not None:
            group_values = np.asarray(groups)
            if pd.isna(group_values[np.r_[train, validation]]).any():
                raise ValueError("Used inner rows require non-missing group identities.")
            if set(group_values[train]) & set(group_values[validation]):
                raise ValueError("Inner fold crosses group boundaries.")
        if times is not None:
            time_values = np.asarray(times)
            if pd.isna(time_values[np.r_[train, validation]]).any():
                raise ValueError("Used inner rows require non-missing timestamps.")
            if not time_values[train].max() < time_values[validation].min():
                raise ValueError("Temporal inner validation must follow training strictly.")
        checked.append((train.copy(), validation.copy()))
    if not checked:
        raise ValueError("At least one declared inner fold is required.")
    return checked


def choose_baseline(X_train, y_train, *, candidates: Mapping, folds, score,
                    regime="iid", groups=None, times=None, prediction_method="predict",
                    query_batch_size=None):
    """Fit fresh candidate predictors on each inner training fold.

    candidates maps stable names to zero-argument fresh-predictor factories.
    score receives held-out labels and predictions and returns official error.
    Every factory must enforce the same K, source pool and eligibility rules.
    Failure propagates: a failed candidate is not silently replaced.
    """
    if not y_train.index.equals(X_train.index):
        raise ValueError("Training features and labels must have aligned row identities.")
    if not candidates:
        raise ValueError("At least one baseline factory is required.")
    if prediction_method not in ("predict", "predict_proba"):
        raise ValueError("Use predict or predict_proba for inner scoring.")
    if query_batch_size is not None and (isinstance(query_batch_size, bool)
            or not isinstance(query_batch_size, int) or query_batch_size < 1):
        raise ValueError("query_batch_size must be a positive integer or None.")
    checked = validate_folds(len(X_train), folds, regime=regime, groups=groups, times=times)
    errors = {}
    fitted_predictors = []
    for name, factory in candidates.items():
        fold_errors = []
        for train, validation in checked:
            predictor = factory()
            if any(predictor is prior() for prior in fitted_predictors):
                raise ValueError("Factories must create fresh predictors for each inner fold.")
            # Keep identity guards without retaining every completed resident
            # model/cache across the full grid. Non-weakrefable custom wrappers
            # retain the conservative old behavior.
            try:
                fitted_predictors.append(weakref.ref(predictor))
            except TypeError:
                fitted_predictors.append(lambda predictor=predictor: predictor)
            predictor.fit(X_train.iloc[train], y_train.iloc[train])
            queries = X_train.iloc[validation]
            predict = getattr(predictor, prediction_method)
            prediction = (predict(queries) if query_batch_size is None else pd.concat(
                [predict(queries.iloc[i:i + query_batch_size]) for i in range(0, len(queries), query_batch_size)]))
            error = float(score(y_train.iloc[validation], prediction))
            if not np.isfinite(error) or error < 0:
                raise ValueError(f"Invalid inner-validation error from {name}.")
            fold_errors.append(error)
        errors[name] = {"fold_errors": fold_errors,
                       "geometric_error": float(np.exp(np.mean(np.log(np.maximum(fold_errors, 1e-12)))))}
    winner = min(sorted(errors), key=lambda name: errors[name]["geometric_error"])
    return {"selected": winner, "regime": regime, "candidates": errors,
            "query_batch_size": query_batch_size,
            "folds": [{"train": train.tolist(), "validation": validation.tolist()}
                      for train, validation in checked]}
