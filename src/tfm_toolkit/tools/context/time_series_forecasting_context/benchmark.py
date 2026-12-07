"""Paired forecast replay and a small development workload."""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
import os
import platform
from time import perf_counter

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo

from . import ForecastContextBuilder

QUANTILES = tuple(i / 10 for i in range(1, 10))


class OfflineMean:
    def prepare(self, X_context, y_context):
        mean = y_context.mean()
        return lambda X_query: pd.Series(mean, index=X_query.index)


@dataclass(frozen=True)
class Window:
    series_id: str
    history: pd.Series
    horizon: int
    freq: str


class Reduction:
    """Shared point-to-quantile forecast path for a toolkit regression backend."""

    def __init__(self, backend, *, reuse, rows_per_horizon):
        self.backend = backend
        self.reuse = reuse
        self.rows_per_horizon = rows_per_horizon
        self.builders = {}

    def reset(self):
        self.builders.clear()

    def forecast(self, batch):
        forecasts = []
        refit_forecast = getattr(self.backend, "forecast_quantiles", None)
        quantile_prepare = getattr(self.backend, "prepare_quantiles", None)
        for window in batch:
            builder = self.builders.get(window.series_id)
            if builder is None:
                builder = ForecastContextBuilder(
                    reuse=self.reuse, max_rows_per_horizon=self.rows_per_horizon,
                    pad_initial_lags=True,
                )
                if self.reuse:
                    self.builders[window.series_id] = builder
            history = window.history
            if not np.isfinite(history.to_numpy(dtype=float)).all():
                # A missing value can use only an earlier finite observation.
                history = history.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
            context = builder.build(
                history, cutoff=history.index[-1], horizon=window.horizon,
                freq=window.freq, series_id=window.series_id,
            )
            if refit_forecast is not None:
                predictions = np.asarray(refit_forecast(
                    context.X_context, context.y_context, context.X_query, QUANTILES,
                ), dtype=float)
            elif quantile_prepare is not None:
                predict = quantile_prepare(context.X_context, context.y_context, QUANTILES)
                predictions = np.asarray(predict(context.X_query), dtype=float)
            else:
                point = Predictor(backend=self.backend).fit(
                    context.X_context, context.y_context,
                ).predict(context.X_query).to_numpy(dtype=float)
                # Historical persistence errors are observed at this origin.
                residuals = context.y_context - context.X_context["lag_0"]
                offsets = np.column_stack([
                    np.quantile(residuals[context.X_context.horizon == step], QUANTILES)
                    for step in range(1, window.horizon + 1)
                ])
                predictions = point + offsets - offsets[4]
            if predictions.shape != (len(QUANTILES), window.horizon):
                raise ValueError(f"Invalid forecast shape for {window.series_id}")
            if not np.isfinite(predictions).all():
                raise ValueError(f"Nonfinite forecast for {window.series_id}")
            forecasts.append((context.query_keys, predictions))
        return forecasts


def timing_summary(samples):
    return {"p95_seconds": float(np.quantile(samples, .95)), "samples": len(samples)}


def replay(factory, batches, *, repeats, sync=lambda: None):
    """Time a fixed origin sequence and retain forecasts from the first replay."""
    started = perf_counter()
    route = factory()
    sync()
    initialization = perf_counter() - started
    started = perf_counter()
    route.forecast(batches[0])
    sync()
    cold = perf_counter() - started
    timings, predictions = [], []
    for repeat in range(repeats):
        route.reset()
        for batch in batches:
            started = perf_counter()
            result = route.forecast(batch)
            sync()
            timings.append(perf_counter() - started)
            if repeat == 0:
                predictions.extend(result)
    return {
        "cold_initialization_seconds": initialization,
        "cold_first_batch_seconds": cold,
        **timing_summary(timings),
        "warm_seconds": timings,
    }, predictions


def synthetic_batches(seed):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=112, freq="D")
    history = pd.Series(10 + np.sin(np.arange(len(index)) / 2) + rng.normal(0, .1, len(index)), index)
    return [[Window("synthetic", history.iloc[:end], 4, "D")] for end in (96, 100, 104)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("offline", "causilo"), default="offline")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    sync = lambda: None
    if args.backend == "causilo":
        import torch

        if args.device == "cuda":
            torch.cuda.manual_seed_all(args.seed)
            sync = torch.cuda.synchronize
        torch.manual_seed(args.seed)
    batches = synthetic_batches(args.seed)

    def factory(reuse):
        backend = OfflineMean() if args.backend == "offline" else Causilo("regression", device=args.device)
        return Reduction(backend, reuse=reuse, rows_per_horizon=16)

    measurements = {}
    reference = None
    for reuse in (False, True):
        timings, predictions = replay(lambda: factory(reuse), batches, repeats=args.repeats, sync=sync)
        measurements["reuse" if reuse else "control"] = timings
        if reference is None:
            reference = predictions
        else:
            for (keys, forecast), (expected_keys, expected_forecast) in zip(predictions, reference, strict=True):
                pd.testing.assert_frame_equal(keys, expected_keys)
                np.testing.assert_allclose(forecast, expected_forecast, rtol=1e-5, atol=1e-6)
    print(json.dumps({
        **vars(args), "data": "synthetic, three expanding daily origins", "horizon": 4,
        "rows_per_horizon": 16, "commit": os.getenv("TFM_COMMIT"), "job_id": os.getenv("SLURM_JOB_ID"),
        "runtime": platform.platform(),
        "model_version": version("causilo") if args.backend == "causilo" else None,
        "measurements": measurements,
        "warm_p95_reduction": 1 - measurements["reuse"]["p95_seconds"] / measurements["control"]["p95_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
