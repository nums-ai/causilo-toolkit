"""Optional GluonTS 0.15.1 reference adapter; upstream owns split generation.

Use GIFT-Eval c81dada87a38be2eae3b01042944204c8f949acf Dataset.test_data
with to_univariate=True. This adapter never reimplements its window formula.
"""

import importlib.metadata

from . import Observation, Window


GIFT_REVISION = "c81dada87a38be2eae3b01042944204c8f949acf"


def windows_from_test_data(configuration, test_data):
    """Convert upstream univariate windows preserving absolute Period ordinals.

    Targets are separated before the forecasting boundary; NaN labels become
    None in replay rows and are restored for the official evaluator. Covariate
    availability cannot be inferred from upstream arrays and must be declared
    explicitly by callers outside this target-only reference adapter.
    """
    import numpy as np
    import pandas as pd
    import math
    from itertools import zip_longest
    missing = object()
    for history, label in zip_longest(test_data.input, test_data.label, fillvalue=missing):
        if history is missing or label is missing:
            raise ValueError("Upstream history and label window counts differ.")
        values, targets = np.asarray(history["target"]), np.asarray(label["target"])
        if values.ndim != 1 or targets.ndim != 1:
            raise ValueError("Use GIFT to_univariate=True for canonical target keys.")
        if not len(values) or not len(targets):
            raise ValueError("Upstream windows must contain history and targets.")
        start, label_start = history["start"], label["start"]
        if start + len(values) != label_start:
            raise ValueError("Upstream label must immediately follow its history.")
        if str(history["item_id"]) != str(label["item_id"]):
            raise ValueError("Upstream history/target series identities differ.")
        # PeriodIndex generates the same upstream ordinals in compiled code.
        # Constructing two scalar Periods for every history observation makes
        # large rolling panels spend most of their time in timestamp conversion.
        history_times = pd.period_range(start, periods=len(values), freq=start.freq).asi8
        target_times = pd.period_range(label_start, periods=len(targets), freq=label_start.freq).asi8
        origin = int(history_times[-1])
        def value(v):
            v = float(v)
            return None if math.isnan(v) else v
        def observations():
            for timestamp, raw in zip(history_times, values.tolist()):
                timestamp = int(timestamp)
                yield Observation(timestamp, value(raw), timestamp)
        yield Window.from_observations(configuration=configuration,
            series_id=str(history["item_id"]), target="target", origin=origin,
            timestamps=tuple(int(t) for t in target_times),
            observations=tuple(observations()),
            targets=tuple(value(v) for v in targets.tolist()))


def quantile_forecast(window, prediction, *, frequency):
    """Restore saved tensors without sorting or correcting model outputs."""
    import numpy as np
    import pandas as pd
    from gluonts.model.forecast import QuantileForecast
    prediction.validate(len(window.inputs.timestamps))
    keys = ["mean"] + [str(q) for q, _ in prediction.quantiles]
    arrays = [prediction.point] + [v for _, v in prediction.quantiles]
    return QuantileForecast(forecast_arrays=np.asarray(arrays), forecast_keys=keys,
        start_date=pd.Period(ordinal=window.inputs.timestamps[0], freq=frequency),
        item_id=window.inputs.series_id)


def official_metrics(test_data, forecasts, *, frequency):
    """Official global MASE and CRPS approximation, including NaN policy."""
    if importlib.metadata.version("gluonts") != "0.15.1":
        raise RuntimeError("Official reference requires gluonts==0.15.1.")
    from gluonts.ev.metrics import MASE, MeanWeightedSumQuantileLoss
    from gluonts.model import evaluate_forecasts
    from gluonts.time_feature import get_seasonality
    return evaluate_forecasts(forecasts, test_data=test_data,
        metrics=[MASE(), MeanWeightedSumQuantileLoss(quantile_levels=[i / 10 for i in range(1, 10)])],
        axis=None, batch_size=512, mask_invalid_label=True, allow_nan_forecast=False,
        seasonality=get_seasonality(frequency))


def predictions_from_rows(windows, rows):
    """Rehydrate in upstream order and reject missing/extra/duplicate output keys."""
    from . import Forecast
    indexed = {}
    levels_by_window = {}
    for row in rows:
        key = tuple(row[k] for k in ("configuration", "series_id", "target", "origin",
                                    "timestamp", "quantile"))
        if key in indexed:
            raise ValueError("Duplicate replay output key.")
        indexed[key] = row
        if key[-1] is not None:
            levels_by_window.setdefault(key[:4], set()).add(key[-1])
    forecasts = []
    for window in windows:
        x = window.inputs
        levels = sorted(levels_by_window.get(x.key, ()))
        def values(level):
            output = []
            for t, target in zip(x.timestamps, window.targets):
                row = indexed.pop((*x.key, t, level))
                if row["actual"] != target:
                    raise ValueError("Replay target differs from upstream target.")
                output.append(row["prediction"])
            return tuple(output)
        forecasts.append(Forecast(values(None), tuple((q, values(q)) for q in levels)))
    if indexed:
        raise ValueError("Replay contains unexpected output keys.")
    return forecasts
