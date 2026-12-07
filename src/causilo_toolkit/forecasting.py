"""Forecast a single regularly spaced numeric series."""

import numpy as np
import pandas as pd

_LAGS = (1, 2, 3, 7)


def _features(history):
    return [history[-lag] for lag in _LAGS]


def forecast(history: pd.DataFrame, *, time_col: str, value_col: str, horizon: int) -> pd.DataFrame:
    """Return timestamp and prediction columns for the next horizon steps."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    missing = [column for column in (time_col, value_col) if column not in history]
    if missing:
        raise ValueError(f"Missing columns {missing}. Available columns: {list(history.columns)}")
    if time_col == value_col:
        raise ValueError("Time and value columns must differ")
    if len(history) <= max(_LAGS):
        raise ValueError("At least 8 observations are required")

    raw_times = history[time_col]
    if pd.api.types.is_numeric_dtype(raw_times):
        raise ValueError("Time column must contain ISO dates or timestamps")
    times = pd.to_datetime(raw_times, format="ISO8601", utc=True, errors="coerce")
    if times.isna().any():
        raise ValueError("Time column must contain valid ISO dates or timestamps")

    order = np.argsort(times.array.asi8)
    times = times.iloc[order].reset_index(drop=True)
    gaps = times.diff().iloc[1:]
    step = gaps.iloc[0]
    if step <= pd.Timedelta(0) or not gaps.eq(step).all():
        raise ValueError("Timestamps must be unique and evenly spaced")

    values = pd.to_numeric(history[value_col].iloc[order], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Value column must contain finite numbers")
    future = pd.date_range(start=times.iloc[-1] + step, periods=horizon, freq=step)

    from causilo import CausiloRegressor

    first = max(_LAGS)
    training = np.column_stack([values[first - lag : len(values) - lag] for lag in _LAGS])
    model = CausiloRegressor(device="cpu")
    model.fit(training, values[first:])

    context = values[-first:].tolist()
    predictions = []
    for _ in range(horizon):
        prediction = float(model.predict(np.asarray([_features(context)]))[0])
        if not np.isfinite(prediction):
            raise RuntimeError("Causilo returned a non-finite forecast")
        predictions.append(prediction)
        context.append(prediction)

    return pd.DataFrame({"timestamp": future, "prediction": predictions})
