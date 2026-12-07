"""Paired synthetic native-FEV/cache workflow pilot, five timing repetitions.

No sleeps, mocked inference latency or claims about real backend speed. The
deterministic reference is intentionally cheap; failed timing gates are retained.
"""

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
from time import perf_counter

from . import ArtifactCache, ForecastSpec, backtest
from .fev_workflow import WindowCoverage, iter_fev_windows, run_cached_workflow
from .gift_replay import deterministic
from .official import predictions_from_rows, windows_from_test_data


def run_pilot(repetitions=5):
    import datasets
    import fev
    import numpy as np
    import pandas as pd
    from gluonts.dataset.common import ListDataset
    from gluonts.dataset.split import split
    measurements = []
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        series = [dict(item_id=str(i), start="2000-01-01", target=np.arange(30 + i, dtype=float) % 7)
                  for i in range(5)]
        data = ListDataset(series, freq="D")
        _, template = split(data, offset=-6)
        test_data = template.generate_instances(prediction_length=3, windows=2, distance=3)
        parquet = root / "fixture.parquet"
        datasets.Dataset.from_list([dict(id=r["item_id"], timestamp=pd.date_range(pd.Period(r["start"], freq="D").to_timestamp(),
            periods=len(r["target"]), freq="D"), target=r["target"]) for r in series]).to_parquet(str(parquet))
        task = fev.Task(dataset_path=str(parquet), horizon=3, num_windows=2,
                        window_step_size=3, initial_cutoff=-6, min_context_length=1)
        def native():
            coverage = WindowCoverage()
            return list(iter_fev_windows("synthetic/D/short", task, frequency="D", coverage=coverage))
        def official():
            return list(windows_from_test_data("synthetic/D/short", test_data))
        assert sorted(native(), key=lambda w: w.inputs.key) == sorted(official(), key=lambda w: w.inputs.key)
        specs = [ForecastSpec("fixture:deterministic", "1", "1", json.dumps({"seed": 0, "setting": i}))
                 for i in range(3)]
        changed = [replace(specs[0], implementation_revision="2"), *specs[1:]]
        for repetition in range(repetitions):
            parity = {}
            for arm in ("fev_native_no_cache", "toolkit", "artifact_cache"):
                directory = root / str(repetition) / arm
                def measure(scenario, current, score_revision=1):
                    started = perf_counter()
                    windows = sorted(native() if arm == "fev_native_no_cache" else official(), key=lambda w: w.inputs.key)
                    tensors, scores = [], []
                    calls = hits = 0
                    def score(w, p):
                        return {"absolute_error_sum": score_revision * sum(abs(a - b) for a, b in zip(w.targets, p.point))}
                    for spec in current:
                        if arm == "toolkit":
                            result = backtest(windows, spec=spec, forecast=deterministic,
                                              cache=ArtifactCache(directory), scorer=score)
                            predictions = predictions_from_rows(windows, result.rows)
                            calls += result.forecast_calls
                            hits += result.cache_hits
                            scores.append([s["metrics"] for s in result.scores])
                        elif arm == "artifact_cache":
                            result = run_cached_workflow(windows, spec=spec, forecast=deterministic,
                                                         directory=directory, scorer=score)
                            predictions = result.forecasts
                            calls += result.forecast_calls
                            hits += result.cache_hits
                            scores.append(result.scores)
                        else:
                            predictions = [deterministic(w.inputs) for w in windows]
                            calls += len(predictions)
                            scores.append([score(w, p) for w, p in zip(windows, predictions)])
                        tensors.append(predictions)
                    elapsed = perf_counter() - started
                    record = dict(repetition=repetition, arm=arm, scenario=scenario,
                                  seconds=elapsed, forecast_calls=calls, cache_hits=hits,
                                  windows=len(windows) * len(current))
                    measurements.append(record)
                    expected_calls = len(windows) * len(current) if arm == "fev_native_no_cache" or scenario == "cold" else {
                        "warm": 0, "model_change": len(windows), "scorer_only": 0,
                        "restart": len(windows) - int(.4 * len(windows))}[scenario]
                    assert calls == expected_calls, f"Unexpected call count: {arm}/{scenario}"
                    key = (scenario, score_revision)
                    canonical = (windows, tensors, scores)
                    if key in parity:
                        assert parity[key] == canonical, f"Paired outputs differ: {arm}/{scenario}"
                    else:
                        parity[key] = canonical
                    return canonical
                clean = measure("cold", specs)
                warm = measure("warm", specs)
                assert clean == warm
                model = measure("model_change", changed)
                rescored = measure("scorer_only", changed, score_revision=2)
                assert model[:2] == rescored[:2] and model[2] != rescored[2]
                # Fixed 40% restart, one deterministic configuration. Stock FEV
                # reruns every window; cached arms retain completed predictions.
                interrupted_start = perf_counter()
                windows = sorted(native() if arm == "fev_native_no_cache" else official(), key=lambda w: w.inputs.key)
                stop_at = int(.4 * len(windows))
                interrupted = root / str(repetition) / (arm + "-interrupted")
                def stop(count):
                    if count == stop_at:
                        raise InterruptedError("fixed-40-percent")
                def partial_score(w, p):
                    return {"absolute_error_sum": sum(abs(a-b) for a,b in zip(w.targets, p.point))}
                if arm == "toolkit":
                    try:
                        backtest(windows, spec=specs[0], forecast=deterministic,
                                 cache=ArtifactCache(interrupted), scorer=partial_score, after_window=stop)
                    except InterruptedError:
                        pass
                elif arm == "artifact_cache":
                    try:
                        run_cached_workflow(windows, spec=specs[0], forecast=deterministic,
                                            directory=interrupted, scorer=partial_score, after_window=stop)
                    except InterruptedError:
                        pass
                else:
                    for window in windows[:stop_at]:
                        prediction = deterministic(window.inputs)
                        partial_score(window, prediction)
                interrupted_seconds = perf_counter() - interrupted_start
                measurements.append(dict(repetition=repetition, arm=arm, scenario="interrupted",
                    seconds=interrupted_seconds, forecast_calls=stop_at, cache_hits=0, windows=stop_at))
                saved_directory = directory
                directory = interrupted
                restart = measure("restart", specs[:1])
                resumed_record = measurements[-1]
                measurements.append(dict(repetition=repetition, arm=arm, scenario="restart_total",
                    seconds=interrupted_seconds + resumed_record["seconds"],
                    forecast_calls=stop_at + resumed_record["forecast_calls"],
                    cache_hits=resumed_record["cache_hits"], windows=stop_at + len(windows)))
                directory = saved_directory
                assert restart[1] == clean[1][:1]
    medians = {arm: {scenario: statistics.median(m["seconds"] for m in measurements
        if m["arm"] == arm and m["scenario"] == scenario) for scenario in
        ("cold", "warm", "model_change", "scorer_only", "interrupted", "restart", "restart_total")} for arm in
        ("fev_native_no_cache", "toolkit", "artifact_cache")}
    speedup = 1 - medians["toolkit"]["model_change"] / medians["fev_native_no_cache"]["model_change"]
    slowdown = medians["toolkit"]["model_change"] / medians["artifact_cache"]["model_change"] - 1
    return dict(scope="synthetic native-FEV workflow pilot; no backend/full-GIFT adoption claim",
        toolkit_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        host=platform.node(), platform=platform.platform(), python=platform.python_version(), device="cpu",
        worker_count=1, storage_parent=str(Path(tempfile.gettempdir()).resolve()),
        scenario_peak_ram_bytes=None, scenario_peak_ram_status="not yet measured",
        thread_environment={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        fev_version=fev.__version__, repetitions=repetitions, seed=0,
        preparation_boundary="Both dataset sources preloaded; window slicing/conversion, cache I/O, inference and common scorer timed. Cache comparator uses direct official windows.",
        limitation="FEV native window loop with common scorer, not Task.evaluation_summary; toolkit row emission/rehydration is included, comparator returns tensors. Provisional pilot timings cannot establish adoption gates.",
        measurements=measurements, median_seconds=medians,
        model_change_speedup_vs_fev=speedup, model_change_slowdown_vs_cache=slowdown,
        timing_gates=dict(fev_speedup_at_least_30_percent=speedup >= .30,
                          cache_slowdown_at_most_10_percent=slowdown <= .10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run_pilot(), indent=2) + "\n")


if __name__ == "__main__":
    main()
