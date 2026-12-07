"""Pinned native FEV windows and an independent per-window cache control.

FEV owns native slicing. This target-only bridge does not infer covariate
release times. Explicit serialized fallback is counted, never selected silently.
The comparator is independently implemented and shares only public value types.
"""

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import importlib.metadata
import json
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter

from .replay import Forecast, Observation, Window


class UnsupportedFEVInput(ValueError):
    """The native target-only adapter cannot represent this input exactly."""


@dataclass
class WindowCoverage:
    native_windows: int = 0
    serialized_windows: int = 0
    fallback_reasons: list[str] = field(default_factory=list)


def iter_fev_windows(configuration, task, *, frequency, coverage=None,
                     serialized_windows=None, fallback_reason=None):
    """Yield canonical target-only Windows from FEV 0.10.0 native slices.

    Counts are series/windows, not task cutoff counts. To use serialized upstream
    windows for an unsupported configuration, provide both ``serialized_windows``
    and a nonempty ``fallback_reason``; this bypass is explicit in coverage.
    Unexpected native errors propagate and are never converted to fallback.
    Timestamp ordinals use the declared frequency, matching the GluonTS bridge.
    """
    if coverage is None:
        coverage = WindowCoverage()
    if serialized_windows is not None:
        if not fallback_reason or not fallback_reason.strip():
            raise ValueError("Serialized fallback requires an explicit reason.")
        coverage.fallback_reasons.append(fallback_reason)
        for window in serialized_windows:
            if window.inputs.configuration != configuration:
                raise ValueError("Serialized fallback configuration differs.")
            window.__post_init__()
            coverage.serialized_windows += 1
            yield window
        return
    if fallback_reason is not None:
        raise ValueError("A fallback reason requires serialized windows.")
    if importlib.metadata.version("fev") != "0.10.0":
        raise RuntimeError("Native workflow reference requires fev==0.10.0.")
    if len(task.target_columns) != 1 or any((task.known_dynamic_columns,
            task.past_dynamic_columns, task.static_columns)):
        raise UnsupportedFEVInput("Native bridge requires one target and no covariates; use explicit serialized fallback.")
    import pandas as pd

    def periods(values):
        result = tuple(pd.Period(pd.Timestamp(t), freq=frequency) for t in values)
        if not result or result != tuple(result[0] + i for i in range(len(result))):
            raise UnsupportedFEVInput("Irregular or duplicate timestamps require explicit serialized fallback.")
        return result

    def value(number):
        return None if number is None or math.isnan(number) else float(number)

    def by_id(rows):
        indexed = {}
        for row in rows:
            key = str(row[task.id_column])
            if key in indexed:
                raise ValueError("Duplicate FEV series identity.")
            indexed[key] = row
        return indexed

    target = task.target_columns[0]
    for native in task.iter_windows(num_proc=1):
        past, future = native.get_input_data()
        # Ground truth is used only here to construct the scoring side of Window;
        # backtest receives ForecastInput separately at the prediction boundary.
        truth = native.get_ground_truth()
        past, future, truth = by_id(past), by_id(future), by_id(truth)
        if not past.keys() == future.keys() == truth.keys():
            raise ValueError("FEV input and ground-truth series populations differ.")
        for series_id in sorted(past):
            history, known, label = past[series_id], future[series_id], truth[series_id]
            hp = periods(history[task.timestamp_column])
            fp = periods(known[task.timestamp_column])
            lp = periods(label[task.timestamp_column])
            if fp != lp or hp[-1] + 1 != fp[0]:
                raise ValueError("FEV forecast timestamps must immediately follow history.")
            if len(history[target]) != len(hp) or len(label[target]) != len(lp):
                raise ValueError("FEV timestamp and target lengths differ.")
            window = Window.from_observations(configuration=configuration,
                series_id=series_id, target="target", origin=int(hp[-1].ordinal),
                timestamps=tuple(int(t.ordinal) for t in fp),
                observations=tuple(Observation(int(t.ordinal), value(v), int(t.ordinal))
                    for t, v in zip(hp, history[target])),
                targets=tuple(value(v) for v in label[target]))
            coverage.native_windows += 1
            yield window


def _encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(data):
    return sha256(_encode(data).encode()).hexdigest()


class PerWindowCache:
    """Independent atomic JSON artifact comparator, one worker per key.

    No locks or exactly-once concurrent inference claim. A malformed completed
    artifact raises; abandoned temporary files never count as completed work.
    """

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def key(self, inputs, spec):
        return _hash({"schema": 1, "inputs": asdict(inputs), "spec": asdict(spec)})

    def load(self, key, horizon):
        path = self.directory / f"{key}.json"
        try:
            payload = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        if payload["key"] != key or payload["checksum"] != _hash(payload["forecast"]):
            raise ValueError(f"Invalid comparator artifact: {path}")
        data = payload["forecast"]
        prediction = Forecast(data["point"], data["quantiles"])
        prediction.validate(horizon)
        return prediction

    def save(self, key, prediction):
        data = asdict(prediction)
        record = _encode(dict(key=key, forecast=data, checksum=_hash(data)))
        with tempfile.NamedTemporaryFile(mode="w", prefix=".uncommitted-",
                dir=self.directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(record)
                stream.flush()
                os.fsync(stream.fileno())
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            os.replace(temporary, self.directory / f"{key}.json")
            fd = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temporary.unlink(missing_ok=True)


@dataclass
class ComparatorResult:
    windows: list[Window]
    forecasts: list[Forecast]
    scores: list[dict]
    cache_hits: int
    forecast_calls: int
    elapsed_seconds: float


def run_cached_workflow(windows, *, spec, forecast, directory, scorer=None,
                        after_window=None):
    """Independent cache-control loop including iterator preparation and scoring.

    Windows and predictions are returned in canonical order. Ground truth never
    enters a prediction key. Scorer changes can reuse the same artifact cache.
    Materializing all windows is included in elapsed time; data already prepared
    by the caller must be accounted for by an enclosing benchmark timer.
    """
    start = perf_counter()
    cache = PerWindowCache(directory)
    ordered = sorted(windows, key=lambda w: w.inputs.key)
    if len({w.inputs.key for w in ordered}) != len(ordered):
        raise ValueError("Duplicate comparator window identity.")
    predictions, scores = [], []
    hits = calls = 0
    for count, window in enumerate(ordered, 1):
        window.__post_init__()
        key = cache.key(window.inputs, spec)
        prediction = cache.load(key, len(window.inputs.timestamps))
        if prediction is None:
            prediction = forecast(window.inputs)
            prediction.validate(len(window.inputs.timestamps))
            cache.save(key, prediction)
            calls += 1
        else:
            hits += 1
        predictions.append(prediction)
        if scorer is not None:
            scores.append(dict(scorer(window, prediction)))
        if after_window is not None:
            after_window(count)
    return ComparatorResult(ordered, predictions, scores, hits, calls, perf_counter() - start)
