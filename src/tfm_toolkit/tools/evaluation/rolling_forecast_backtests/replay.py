"""Independent replay engine; scoring is supplied by the evaluation protocol.

Times are comparable integer positions (or UTC nanoseconds), never inferred
from row order. The caller owns dataset revision and timestamp normalization.
No target or unavailable observation is passed to the forecasting callable.
"""

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Callable, Mapping, Sequence

from .identity import forecast_identity


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return sha256(_json(value).encode()).hexdigest()


@dataclass(frozen=True)
class Observation:
    timestamp: int
    value: float | None
    available_at: int
    feature: str = "target"

    def __post_init__(self):
        if not isinstance(self.timestamp, int) or not isinstance(self.available_at, int):
            raise ValueError("Observation times must be integer positions or UTC nanoseconds.")
        if not self.feature or (self.value is not None and not math.isfinite(self.value)):
            raise ValueError("Use None for missing values and a nonempty feature name.")
        if self.feature == "target" and self.available_at < self.timestamp:
            raise ValueError("Targets cannot be released before their timestamp.")


@dataclass(frozen=True)
class ForecastInput:
    configuration: str
    series_id: str
    target: str
    origin: int
    timestamps: tuple[int, ...]
    history: tuple[Observation, ...]
    known_future: tuple[Observation, ...]

    def __post_init__(self):
        object.__setattr__(self, "timestamps", tuple(self.timestamps))
        object.__setattr__(self, "history", tuple(self.history))
        object.__setattr__(self, "known_future", tuple(self.known_future))

    @property
    def key(self):
        return (self.configuration, self.series_id, self.target, self.origin)


@dataclass(frozen=True)
class Window:
    inputs: ForecastInput
    targets: tuple[float | None, ...]

    @classmethod
    def from_observations(cls, *, configuration: str, series_id: str,
                          target: str, origin: int, timestamps: Sequence[int],
                          observations: Sequence[Observation],
                          targets: Sequence[float | None]):
        """Filter by release time before constructing predictor-visible inputs.

        Non-target covariates beyond the origin are visible only if already
        released. Duplicate (feature, timestamp) observations are rejected.
        Missing/irregular timestamps are preserved; no implicit filling occurs.
        """
        observations = tuple(observations)
        keys = [(o.feature, o.timestamp) for o in observations]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate observation timestamps within a feature.")
        observable = sorted((o for o in observations if o.available_at <= origin),
                            key=lambda o: (o.timestamp, o.feature))
        history = tuple(o for o in observable if o.timestamp <= origin)
        future = tuple(o for o in observable if o.timestamp > origin and o.feature != "target")
        return cls(ForecastInput(configuration, series_id, target, origin,
                                 tuple(timestamps), history, future), tuple(targets))

    def __post_init__(self):
        object.__setattr__(self, "targets", tuple(self.targets))
        x = self.inputs
        if not all(isinstance(k, str) and k for k in (x.configuration, x.series_id, x.target)):
            raise ValueError("Configuration, series and target must be nonempty strings.")
        if not isinstance(x.origin, int) or not x.timestamps or any(
            not isinstance(t, int) or t <= x.origin for t in x.timestamps
        ) or tuple(sorted(set(x.timestamps))) != x.timestamps:
            raise ValueError("Forecast times must be unique increasing integers after origin.")
        if len(self.targets) != len(x.timestamps):
            raise ValueError("One target is required per forecast timestamp.")
        if any(v is not None and not math.isfinite(v) for v in self.targets):
            raise ValueError("Use None for missing targets.")
        seen = set()
        for obs in x.history + x.known_future:
            key = (obs.feature, obs.timestamp)
            if key in seen or obs.available_at > x.origin:
                raise ValueError("Duplicate or unreleased input observation.")
            seen.add(key)
        if any(o.timestamp > x.origin for o in x.history) or any(
            o.timestamp <= x.origin or o.feature == "target" for o in x.known_future
        ):
            raise ValueError("History and known-future inputs violate the cutoff.")


@dataclass(frozen=True)
class ForecastSpec:
    backend: str
    model_revision: str
    implementation_revision: str
    settings_json: str = "{}"

    def __post_init__(self):
        if ":" not in self.backend or not all(self.backend.split(":", 1)) or not self.model_revision or not self.implementation_revision:
            raise ValueError("Use a provider-qualified backend and explicit model/code revisions.")
        # Canonicalize once; caller mutation cannot change an in-flight identity.
        object.__setattr__(self, "settings_json", _json(json.loads(self.settings_json)))


@dataclass(frozen=True)
class Forecast:
    point: tuple[float, ...]
    quantiles: tuple[tuple[float, tuple[float, ...]], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "point", tuple(self.point))
        object.__setattr__(self, "quantiles", tuple((q, tuple(values)) for q, values in self.quantiles))

    def validate(self, horizon):
        if len(self.point) != horizon or any(not math.isfinite(v) for v in self.point):
            raise ValueError("Point forecast must contain finite values for the full horizon.")
        levels = [q for q, _ in self.quantiles]
        if levels != sorted(set(levels)) or any(not 0 < q < 1 for q in levels):
            raise ValueError("Quantile levels must be unique, increasing and inside (0,1).")
        if any(len(v) != horizon or any(not math.isfinite(p) for p in v)
               for _, v in self.quantiles):
            raise ValueError("Each quantile must cover the full horizon with finite values.")


class ArtifactCache:
    """One atomically committed, checksum-validated JSON artifact per forecast.

    Concurrent writers can duplicate computation but never expose partial files.
    Use one worker per key when exactly-once calls are required. A corrupt
    completed artifact raises instead of silently triggering expensive inference.
    Cache directories must be trusted; no pickle or executable payloads are used.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def identity(self, inputs, spec):
        return forecast_identity(inputs, spec)

    def _artifact_path(self, key):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Artifact keys must be SHA-256 hexadecimal digests.")
        return self.path / (key + ".json")

    def get(self, key, horizon):
        path = self._artifact_path(key)
        try:
            payload = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        if payload["key"] != key or _digest(payload["forecast"]) != payload["checksum"]:
            raise ValueError(f"Corrupt forecast artifact: {path}")
        data = payload["forecast"]
        result = Forecast(tuple(data["point"]), tuple((q, tuple(v)) for q, v in data["quantiles"]))
        result.validate(horizon)
        return result

    def put(self, key, forecast):
        path = self._artifact_path(key)
        data = asdict(forecast)
        payload = _json({"key": key, "forecast": data, "checksum": _digest(data)})
        fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=self.path)
        try:
            with os.fdopen(fd, "w") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            directory = os.open(self.path, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


@dataclass
class ReplayResult:
    rows: list[dict]
    scores: list[dict]
    cache_hits: int
    forecast_calls: int
    elapsed_seconds: float
    forecasts: list[Forecast] = field(default_factory=list)


def backtest(windows: Sequence[Window], *, spec: ForecastSpec,
             forecast: Callable[[ForecastInput], Forecast], cache: ArtifactCache,
             scorer: Callable[[Window, Forecast], Mapping[str, float | None]] | None = None,
             after_window: Callable[[int], None] | None = None) -> ReplayResult:
    """Replay in canonical order; commit predictions before scoring/checkpoint.

    Supply a fresh predictor inside ``forecast`` for each uncached window.
    Scorer changes and target corrections reuse forecasts. Exceptions propagate;
    restart with the same cache to reuse every committed completed window.
    ``after_window`` permits deterministic preemption after a fixed window count.
    No aggregate metric is inferred: official evaluators own aggregation/NaNs.
    """
    start = perf_counter()
    ordered = sorted(windows, key=lambda w: w.inputs.key)
    keys = [w.inputs.key for w in ordered]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate window identity.")
    rows, scores, forecasts = [], [], []
    hits = calls = 0
    for count, window in enumerate(ordered, 1):
        window.__post_init__()
        x = window.inputs
        key = cache.identity(x, spec)
        prediction = cache.get(key, len(x.timestamps))
        if prediction is None:
            prediction = forecast(x)
            prediction.validate(len(x.timestamps))
            cache.put(key, prediction)
            calls += 1
        else:
            hits += 1
        forecasts.append(prediction)
        base = dict(backend=spec.backend, forecast_id=_digest(asdict(spec)), configuration=x.configuration,
                    series_id=x.series_id, target=x.target, origin=x.origin)
        for index, timestamp in enumerate(x.timestamps):
            for quantile, values in ((None, prediction.point),) + prediction.quantiles:
                rows.append(dict(base, timestamp=timestamp, quantile=quantile,
                                 prediction=values[index], actual=window.targets[index]))
        if scorer is not None:
            scores.append(dict(base, metrics=dict(scorer(window, prediction))))
        if after_window is not None:
            after_window(count)
    return ReplayResult(rows, scores, hits, calls, perf_counter() - start, forecasts)
