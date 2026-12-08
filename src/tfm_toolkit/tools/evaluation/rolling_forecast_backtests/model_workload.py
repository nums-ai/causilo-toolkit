"""Bounded paired workflow pilot for caller-supplied real forecasting callables.

No provider/runtime is imported. Callers preload source datasets and supply
fresh window iterators; generation, prediction, scoring, cache I/O, canonical
row production and durable output writes are timed. This is not the full
97-configuration adoption benchmark. RSS is explicitly unmeasured.
"""

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from time import perf_counter

from .replay import ArtifactCache, Forecast, Window, backtest
from .fev_workflow import run_cached_workflow


ARMS = ("stock_fev", "toolkit", "artifact_cache")
INTERRUPTION_TIMING_LIMITATION = (
    "Exception preemption stops toolkit after row construction, whereas stock/control serialize only fully returned "
    "specification blocks; interrupted and interruption_total timings are diagnostic, not comparable performance gates."
)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _safe(value):
    if isinstance(value, Mapping):
        return {key: _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_float": str(value)}
    if hasattr(value, "item"):
        return _safe(value.item())
    return value


def forecast_id(spec):
    """Match replay.py's canonical specification identity exactly."""
    return sha256(_json(asdict(spec)).encode()).hexdigest()


def _base(window, spec):
    x = window.inputs
    return dict(backend=spec.backend, forecast_id=forecast_id(spec), configuration=x.configuration,
                series_id=x.series_id, target=x.target, origin=x.origin)


def _serialize_rows(window, prediction, base):
    return [dict(base, timestamp=timestamp, quantile=level, prediction=values[i], actual=window.targets[i])
        for i, timestamp in enumerate(window.inputs.timestamps)
        for level, values in ((None, prediction.point),) + prediction.quantiles]


def serialize_forecast(window, prediction, spec):
    """Serialize an already-validated forecast with exactly the toolkit fields."""
    return _serialize_rows(window, prediction, _base(window, spec))


def _load(factory):
    supplied = factory()
    coverage = None
    if (isinstance(supplied, tuple) and len(supplied) == 2
            and not isinstance(supplied[1], Window)
            and (isinstance(supplied[1], Mapping) or is_dataclass(supplied[1]))):
        supplied, coverage = supplied
    windows = sorted(supplied, key=lambda w: w.inputs.key)
    for window in windows:
        window.__post_init__()
    if not windows or len({w.inputs.key for w in windows}) != len(windows):
        raise ValueError("Window source must contain nonempty unique canonical window identities.")
    if is_dataclass(coverage):
        coverage = asdict(coverage)
    return windows, dict(coverage) if coverage is not None else {"status": "unreported"}


def _write(path, encoded):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def _default_scorer(window, prediction):
    errors = [abs(a - b) for a, b in zip(window.targets, prediction.point) if a is not None]
    return {"absolute_error_sum": sum(errors) if errors else None}


def _revised_scorer(scorer):
    def revised(window, prediction):
        # An actual different scorer/schema, including a revision field even
        # when a perfect forecast makes all numerical errors zero.
        return {"scorer_revision": 2, **{"revised/" + str(key): value
            for key, value in scorer(window, prediction).items()}}
    return revised


class _Preempted(Exception):
    pass


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def run_model_workload(window_factory, fev_window_factory, *, forecasts, changed_forecast,
                       output_root, repetitions=5, sync=lambda: None, scorer=None,
                       changed_scorer=None, warmup=True):
    """Run a bounded three-configuration paired pilot, retaining all artifacts.

    ``forecasts`` contains three distinct (ForecastSpec, callable) pairs for one
    backend. ``changed_forecast`` replaces the FIRST pair with a new identity
    and the supplied changed callable. The other two configurations stay fixed.
    Factories must refer to preloaded sources and yield identical Window values;
    each may return an iterable or (iterable, coverage dict/WindowCoverage).
    Output root must be new, so 'cold' never silently reuses prior artifacts.
    Caches remain under repetition-N/ARM/cache and interruption-cache for
    subsequent clean-process replay. Runtime warmup is explicit, outside measured
    workflows: each of the four forecast callables runs once on the first window.
    Set warmup=False only when caller-controlled warmup is recorded elsewhere.
    evidence.json checkpoints completed measurements outside timers and identifies
    the active stage if a later failure prevents report.json.
    """
    forecasts = list(forecasts)
    if len(forecasts) != 3 or not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("Supply exactly three forecast configurations and positive repetitions.")
    changed_spec, changed_callable = changed_forecast
    identities = [forecast_id(spec) for spec, _ in forecasts]
    backend = forecasts[0][0].backend
    if (len(set(identities)) != 3 or forecast_id(changed_spec) in identities
            or any(spec.backend != backend or not callable(fn) for spec, fn in forecasts)
            or changed_spec.backend != backend or not callable(changed_callable)):
        raise ValueError("Use distinct same-backend specifications and a new changed identity/callable.")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Output root must be empty to establish genuinely cold caches.")
    scorer = scorer or _default_scorer
    changed_scorer = changed_scorer or _revised_scorer(scorer)
    setup_start = perf_counter()
    reference, source_coverage = _load(window_factory)
    native, native_coverage = _load(fev_window_factory)
    if native != reference:
        raise AssertionError("Native FEV and toolkit windows/history/targets differ.")
    setup_seconds = perf_counter() - setup_start
    combinations = len(reference) * 3
    stop_at = math.floor(.4 * combinations)
    if not 0 < stop_at < combinations:
        raise ValueError("Workload is too small for a meaningful 40% interruption.")
    original = sorted(forecasts, key=lambda pair: forecast_id(pair[0]))
    changed = sorted([changed_forecast, *forecasts[1:]], key=lambda pair: forecast_id(pair[0]))
    warmups, measurements = [], []
    evidence_path = root / "evidence.json"

    def checkpoint(*, status="running", active_stage=None):
        # Keep completed timing evidence durable even if a later forecast or
        # scheduler termination prevents the final report. This write is always
        # outside both warmup and measured workflow timing intervals.
        evidence = dict(scope="bounded model workflow pilot; full97 adoption unverified",
            status=status, active_stage=active_stage, setup_seconds=setup_seconds,
            backend=backend, repetitions=repetitions,
            original_forecasts=[asdict(spec) for spec, _ in forecasts], changed_forecast=asdict(changed_spec),
            interruption=dict(stop_after=stop_at, stable_combinations=combinations,
                              timing_boundary_limitation=INTERRUPTION_TIMING_LIMITATION),
            source_coverage=source_coverage, fev_coverage=native_coverage,
            warmup=dict(enabled=warmup, measurements=warmups,
                        forecast_calls=sum(item["forecast_calls"] for item in warmups)),
            measurements=measurements)
        _write(evidence_path, json.dumps(_safe(evidence), indent=2, allow_nan=False) + "\n")

    checkpoint()
    if warmup:
        for spec, fn in [*forecasts, changed_forecast]:
            checkpoint(active_stage=dict(phase="warmup", forecast_id=forecast_id(spec)))
            sync()
            started = perf_counter()
            prediction = fn(reference[0].inputs)
            prediction.validate(len(reference[0].inputs.timestamps))
            sync()
            warmups.append(dict(forecast_id=forecast_id(spec), forecast_calls=1,
                                seconds=perf_counter() - started))
            checkpoint()
    parity = {}

    def measure(repetition, arm, scenario, current, score, cache_name="cache", stop=None):
        calls = completed = 0
        rows, scores, tensors = [], [], []
        coverage = None
        interrupted = False
        checkpoint(active_stage=dict(phase="workflow", repetition=repetition, arm=arm, scenario=scenario))
        sync()
        started = perf_counter()
        try:
            windows, coverage = _load(fev_window_factory if arm == "stock_fev" else window_factory)
            if windows != reference:
                raise AssertionError("Window source changed between workload scenarios.")
            cache_directory = root / f"repetition-{repetition}" / arm / cache_name
            def completed_window(count):
                nonlocal completed
                completed += 1
                if stop is not None and completed == stop:
                    raise _Preempted()
            for spec, fn in current:
                def counted(inputs):
                    nonlocal calls
                    calls += 1
                    return fn(inputs)
                if arm == "toolkit":
                    result = backtest(windows, spec=spec, forecast=counted,
                        cache=ArtifactCache(cache_directory), scorer=score, after_window=completed_window)
                    predictions = result.forecasts
                    rows.extend(result.rows)
                    scores.extend(result.scores)
                elif arm == "artifact_cache":
                    result = run_cached_workflow(windows, spec=spec, forecast=counted,
                        directory=cache_directory, scorer=score, after_window=completed_window)
                    predictions = result.forecasts
                    for window, prediction, metrics in zip(windows, predictions, result.scores, strict=True):
                        base = _base(window, spec)
                        rows.extend(_serialize_rows(window, prediction, base))
                        scores.append(dict(base, metrics=metrics))
                else:
                    predictions, metrics = [], []
                    for window in windows:
                        prediction = counted(window.inputs)
                        prediction.validate(len(window.inputs.timestamps))
                        predictions.append(prediction)
                        metrics.append(dict(score(window, prediction)))
                        completed_window(1)
                    for window, prediction, values in zip(windows, predictions, metrics, strict=True):
                        base = _base(window, spec)
                        rows.extend(_serialize_rows(window, prediction, base))
                        scores.append(dict(base, metrics=values))
                tensors.extend(dict(forecast_id=forecast_id(spec), window_key=window.inputs.key,
                                    forecast=asdict(prediction))
                               for window, prediction in zip(windows, predictions, strict=True))
            def row_key(row):
                return (row["forecast_id"], row["configuration"], row["series_id"], row["target"],
                        row["origin"], row["timestamp"], -1 if row["quantile"] is None else row["quantile"])
            rows.sort(key=row_key)
            keys = [row_key(row) for row in rows]
            if len(keys) != len(set(keys)):
                raise AssertionError("Duplicate canonical output row.")
            scores.sort(key=lambda item: tuple(item[k] for k in
                ("forecast_id", "configuration", "series_id", "target", "origin")))
            payload = _safe(dict(rows=rows, scores=scores, tensors=tensors))
            encoded = _json(payload)
            artifact = root / f"repetition-{repetition}" / arm / f"{scenario}.json"
            _write(artifact, encoded)
        except _Preempted:
            interrupted = True
            encoded = None
            artifact = None
        finally:
            sync()
            elapsed = perf_counter() - started
        record = dict(repetition=repetition, arm=arm, scenario=scenario, seconds=elapsed,
            forecast_calls=calls, cache_hits=0 if arm == "stock_fev" else completed - calls,
            completed_combinations=completed, interrupted=interrupted, coverage=coverage,
            output_artifact=str(artifact) if artifact is not None else None,
            canonical_sha256=sha256(encoded.encode()).hexdigest() if encoded is not None else None,
            output_rows=len(rows) if encoded is not None else None,
            cache_directory=str(cache_directory))
        measurements.append(record)
        checkpoint()
        if not interrupted:
            key = (repetition, scenario)
            if key in parity:
                if parity[key] != encoded:
                    raise AssertionError(f"Canonical rows/tensors/scores differ: {arm}/{scenario}.")
            else:
                parity[key] = encoded
        return record, encoded

    for repetition in range(repetitions):
        order = ARMS[repetition % 3:] + ARMS[:repetition % 3]
        for arm in order:
            cold, cold_output = measure(repetition, arm, "cold", original, scorer)
            warm, warm_output = measure(repetition, arm, "warm", original, scorer)
            model, model_output = measure(repetition, arm, "model_change", changed, scorer)
            rescored, scorer_output = measure(repetition, arm, "scorer_only", changed, changed_scorer)
            if cold_output != warm_output:
                raise AssertionError("Warm output differs from clean output.")
            model_payload, rescored_payload = json.loads(model_output), json.loads(scorer_output)
            if (model_payload["rows"] != rescored_payload["rows"]
                    or model_payload["tensors"] != rescored_payload["tensors"]):
                raise AssertionError("Scorer-only changes must preserve forecast rows and tensors.")
            if model_payload["scores"] == rescored_payload["scores"]:
                raise AssertionError("Scorer-only workload must execute an actual scorer change.")
            expected = combinations if arm == "stock_fev" else 0
            for result, calls in ((cold, combinations), (warm, expected),
                    (model, combinations if arm == "stock_fev" else len(reference)), (rescored, expected)):
                _require(result["forecast_calls"] == calls, "Unexpected recomputation count.")
                _require(result["completed_combinations"] == combinations, "Incomplete workload coverage.")
                _require(result["cache_hits"] == (0 if arm == "stock_fev" else combinations - calls),
                         "Unexpected cache-hit count.")
            interrupted, _ = measure(repetition, arm, "interrupted", original, scorer,
                                      cache_name="interruption-cache", stop=stop_at)
            resumed, resumed_output = measure(repetition, arm, "restart", original, scorer,
                                              cache_name="interruption-cache")
            _require(interrupted["interrupted"] and interrupted["completed_combinations"] == stop_at,
                     "Interruption did not occur at the fixed stable-combination count.")
            _require(interrupted["forecast_calls"] == stop_at, "Interrupted cold cache unexpectedly reused forecasts.")
            _require(resumed["forecast_calls"] == (combinations if arm == "stock_fev" else combinations - stop_at),
                     "Restart recomputed completed windows or skipped unfinished windows.")
            _require(resumed["cache_hits"] == (0 if arm == "stock_fev" else stop_at),
                     "Restart did not reuse exactly the committed completed forecasts.")
            if resumed_output != cold_output:
                raise AssertionError("Restart output differs from clean output.")
            measurements.append(dict(repetition=repetition, arm=arm, scenario="interruption_total",
                seconds=interrupted["seconds"] + resumed["seconds"],
                forecast_calls=interrupted["forecast_calls"] + resumed["forecast_calls"],
                cache_hits=interrupted["cache_hits"] + resumed["cache_hits"],
                completed_combinations=stop_at + combinations, interrupted=True))
            checkpoint()
    scenarios = ("cold", "warm", "model_change", "scorer_only", "interrupted", "restart", "interruption_total")
    medians = {arm: {scenario: statistics.median(m["seconds"] for m in measurements
        if m["arm"] == arm and m["scenario"] == scenario) for scenario in scenarios} for arm in ARMS}
    report = dict(scope="bounded model workflow pilot; full97 adoption unverified",
        backend=backend, repetitions=repetitions, configurations=3, windows_per_configuration=len(reference),
        changed_configuration=forecast_id(forecasts[0][0]), changed_forecast=asdict(changed_spec),
        original_forecasts=[asdict(spec) for spec, _ in forecasts], source_coverage=source_coverage,
        fev_coverage=native_coverage, setup_seconds=setup_seconds,
        warmup=dict(enabled=warmup, forecast_calls=sum(item["forecast_calls"] for item in warmups),
                    measurements=warmups, seconds=sum(item["seconds"] for item in warmups)),
        peak_rss=dict(status="unmeasured", sampling_interval_seconds=None),
        arm_contracts=dict(stock_fev="supplied native FEV window factory, no forecast cache, common scorer and output serializer; not FEV metric aggregation",
            toolkit="toolkit backtest and ArtifactCache",
            artifact_cache="independent run_cached_workflow and PerWindowCache"),
        interruption=dict(fraction=.4, stable_combinations=combinations, stop_after=stop_at,
            timing_boundary_limitation=INTERRUPTION_TIMING_LIMITATION),
        evidence_checkpoint=str(evidence_path),
        boundaries="preloaded sources; window generation/preparation, prediction, common scoring, cache I/O, canonical rows/tensors/scores and durable JSON writes; GPU sync before/after",
        arm_order=[list(ARMS[r % 3:] + ARMS[:r % 3]) for r in range(repetitions)],
        measurements=measurements, median_seconds=medians,
        model_change_speedup_vs_fev=1 - medians["toolkit"]["model_change"] / medians["stock_fev"]["model_change"],
        model_change_slowdown_vs_cache=medians["toolkit"]["model_change"] / medians["artifact_cache"]["model_change"] - 1)
    _write(root / "report.json", json.dumps(_safe(report), indent=2, allow_nan=False) + "\n")
    checkpoint(status="complete")
    return report
