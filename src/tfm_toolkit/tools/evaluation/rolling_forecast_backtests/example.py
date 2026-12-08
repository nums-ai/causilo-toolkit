"""Minimal offline example: python -m ...rolling_forecast_backtests.example."""

import json
import tempfile

from . import ArtifactCache, Forecast, ForecastSpec, Observation, Window, backtest


def fixture_windows(count=10):
    return [Window.from_observations(
        configuration="synthetic/daily/short", series_id="series-0", target="value",
        origin=origin, timestamps=tuple(range(origin + 1, origin + 4)),
        observations=[Observation(t, float(t % 7), t) for t in range(origin + 4)],
        targets=tuple(float(t % 7) for t in range(origin + 1, origin + 4)),
    ) for origin in range(28, 28 + count)]


def persistence(inputs):
    value = inputs.history[-1].value
    point = (value,) * len(inputs.timestamps)
    return Forecast(point, tuple((q, tuple(value + (q - .5) * 2 for _ in point))
                                 for q in (.1, .5, .9)))


def main():
    spec = ForecastSpec("fixture:persistence", "1", "1", '{"seed": 0}')
    with tempfile.TemporaryDirectory() as directory:
        cache = ArtifactCache(directory)
        for label in ("cold", "warm"):
            result = backtest(fixture_windows(), spec=spec, forecast=persistence, cache=cache)
            print(json.dumps(dict(run=label, rows=len(result.rows),
                                  forecast_calls=result.forecast_calls, cache_hits=result.cache_hits)))


if __name__ == "__main__":
    main()
