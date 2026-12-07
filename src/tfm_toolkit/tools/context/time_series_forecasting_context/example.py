"""Use a historical series to forecast four future days with the shared API."""

from tfm_toolkit import Predictor

from . import ForecastContextBuilder
from .benchmark import OfflineMean, synthetic_batches


def main():
    window = synthetic_batches(42)[0][0]
    context = ForecastContextBuilder(max_rows_per_horizon=16).build(
        window.history, cutoff=window.history.index[-1], horizon=window.horizon,
        freq=window.freq, series_id=window.series_id,
    )
    predictions = Predictor(backend=OfflineMean()).fit(
        context.X_context, context.y_context,
    ).predict(context.X_query)
    print(context.query_keys.assign(prediction=predictions).to_string(index=False))


if __name__ == "__main__":
    main()
