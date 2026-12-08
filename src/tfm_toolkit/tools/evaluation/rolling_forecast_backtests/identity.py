"""Forecast artifact keys compatible with the original dataclass JSON schema.

The common immutable public types are projected without deep-copying every
Observation. Unknown classes, added dataclass fields or nonprimitive values use
legacy asdict serialization, preserving dependencies instead of dropping them.
"""

from dataclasses import asdict, fields
from hashlib import sha256
import json

_INPUT_FIELDS = ("configuration", "series_id", "target", "origin", "timestamps", "history", "known_future")
_SPEC_FIELDS = ("backend", "model_revision", "implementation_revision", "settings_json")
_OBSERVATION_FIELDS = ("timestamp", "value", "available_at", "feature")
_ATOMIC_TYPES = (str, int, float, bool, type(None))


def _atomic(value):
    # Exact types matter: subclasses may define __deepcopy__ behavior that the
    # legacy key includes. Those objects take the asdict compatibility path.
    return type(value) in _ATOMIC_TYPES


def _schema_matches(cls, names):
    return tuple(field.name for field in fields(cls)) == names


def _project(inputs, spec):
    # Lazy type lookup lets replay import this helper without an import cycle.
    from .replay import ForecastInput, ForecastSpec, Observation

    if (type(inputs) is not ForecastInput or type(spec) is not ForecastSpec
            or not _schema_matches(ForecastInput, _INPUT_FIELDS)
            or not _schema_matches(ForecastSpec, _SPEC_FIELDS)
            or not _schema_matches(Observation, _OBSERVATION_FIELDS)):
        return None
    if (not all(_atomic(getattr(inputs, name)) for name in _INPUT_FIELDS[:4])
            or not all(_atomic(getattr(spec, name)) for name in _SPEC_FIELDS)
            or type(inputs.timestamps) is not tuple
            or not all(_atomic(value) for value in inputs.timestamps)
            or type(inputs.history) is not tuple or type(inputs.known_future) is not tuple):
        return None

    def observations(values):
        output = []
        for observation in values:
            if type(observation) is not Observation:
                return None
            row = {name: getattr(observation, name) for name in _OBSERVATION_FIELDS}
            if not all(_atomic(value) for value in row.values()):
                return None
            output.append(row)
        return output

    history, future = observations(inputs.history), observations(inputs.known_future)
    if history is None or future is None:
        return None
    return dict(schema=1, inputs=dict(
        configuration=inputs.configuration, series_id=inputs.series_id,
        target=inputs.target, origin=inputs.origin, timestamps=inputs.timestamps,
        history=history, known_future=future),
        spec={name: getattr(spec, name) for name in _SPEC_FIELDS})


def forecast_identity(inputs, spec):
    """Return the exact legacy SHA-256 key, including JSON encoding details.

    This preserves sort_keys, compact separators, ASCII escaping, nonfinite
    rejection, negative zero and every serialized dependency. settings_json is
    retained as the original canonical string, not parsed or reformatted here.
    The helper does not perform semantic window validation; execution boundaries
    retain that responsibility. It never reads targets or scoring settings.
    """
    projected = _project(inputs, spec)
    if projected is None:
        projected = {"schema": 1, "inputs": asdict(inputs), "spec": asdict(spec)}
    encoded = json.dumps(projected, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(encoded).hexdigest()
