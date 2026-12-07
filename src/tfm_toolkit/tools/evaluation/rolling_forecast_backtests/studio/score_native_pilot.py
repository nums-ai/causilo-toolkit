"""CPU-only official scoring of the bounded saved native-quantile sine pilot.

This is one synthetic series, not GIFT-Eval coverage or an accuracy comparison.
No provider, checkpoint, forecasting callable or model runtime is imported.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from ..replay import ArtifactCache, ForecastSpec
from ..official import (official_metrics, predictions_from_rows, quantile_forecast,
                        windows_from_test_data)
from ..model_workload import _safe, forecast_id
from ..verify_saved_pilot import windows_from_json


CONFIGURATION = "synthetic/D/short"
DECILES = tuple(i / 10 for i in range(1, 10))


def reconstruct_test_data(windows):
    """Rebuild the exact 64-value official source from the final saved window."""
    from gluonts.dataset.common import ListDataset
    from gluonts.dataset.split import split
    windows = sorted(windows, key=lambda window: window.inputs.key)
    if len(windows) != 5:
        raise ValueError("Native sine pilot requires exactly five windows.")
    for window in windows:
        window.__post_init__()
        x = window.inputs
        if (x.configuration != CONFIGURATION or x.target != "target" or len(x.timestamps) != 2
                or x.known_future or any(o.feature != "target" for o in x.history)):
            raise ValueError("Native sine pilot requires daily target-only horizon-two windows.")
    if len({w.inputs.series_id for w in windows}) != 1:
        raise ValueError("Native sine pilot requires one series.")
    last = max(windows, key=lambda window: window.inputs.origin)
    history = last.inputs.history
    if len(history) != 62 or not history:
        raise ValueError("Final pilot window must contain exactly 62 history values.")
    start = min(o.timestamp for o in history)
    values = [o.value for o in history] + list(last.targets)
    if any(value is None for value in values):
        raise ValueError("Native sine pilot requires all 64 targets to be finite.")
    source = np.asarray(values, dtype=np.float32)
    if not np.isfinite(source).all() or any(float(v) != value for v, value in zip(source, values)):
        raise ValueError("Saved source values must already be exactly representable as finite float32.")
    data = ListDataset([dict(item_id=last.inputs.series_id,
        start=pd.Period(ordinal=start, freq="D"), target=source)], freq="D")
    _, template = split(data, offset=-10)
    test_data = template.generate_instances(prediction_length=2, windows=5, distance=2)
    reconstructed = list(windows_from_test_data(CONFIGURATION, test_data))
    if reconstructed != windows:
        raise AssertionError("Saved window histories/targets/keys differ from reconstructed upstream windows.")
    return windows, test_data


def _validate_native(predictions):
    for prediction in predictions:
        prediction.validate(2)
        if tuple(q for q, _ in prediction.quantiles) != DECILES:
            raise ValueError("Native scoring requires exactly the nine deciles 0.1 through 0.9.")
        if prediction.point != dict(prediction.quantiles)[.5]:
            raise ValueError("Saved point forecast must equal the native 0.5 median exactly.")


def score_saved_native_pilot(report_path, windows_path, *, output_root):
    """Score original three configurations using frozen tensors and cold rows."""
    report_path, windows_path, root = Path(report_path), Path(windows_path), Path(output_root)
    report_bytes, window_bytes = report_path.read_bytes(), windows_path.read_bytes()
    report = json.loads(report_bytes)
    if report.get("scope") != "bounded model workflow pilot; full97 adoption unverified":
        raise ValueError("Expected the native bounded model-workload pilot report.")
    windows, test_data = reconstruct_test_data(windows_from_json(windows_path))
    specifications = [ForecastSpec(**record) for record in report["original_forecasts"]]
    identities = {forecast_id(spec) for spec in specifications}
    if len(specifications) != 3 or len(identities) != 3:
        raise ValueError("Expected exactly three distinct original specifications.")
    cold_path = root / "repetition-0/toolkit/cold.json"
    cold_bytes = cold_path.read_bytes()
    cold_sha = sha256(cold_bytes).hexdigest()
    measurements = [m for m in report["measurements"] if
        m["repetition"] == 0 and m["arm"] == "toolkit" and m["scenario"] == "cold"]
    if len(measurements) != 1 or measurements[0]["canonical_sha256"] != cold_sha:
        raise AssertionError("Frozen cold output checksum differs from the native workload report.")
    cold_rows = json.loads(cold_bytes)["rows"]
    if {row["forecast_id"] for row in cold_rows} != identities:
        raise AssertionError("Cold output forecast configuration population differs.")
    directory = root / "repetition-0/toolkit/cache"
    if not directory.is_dir():
        raise FileNotFoundError("Frozen native forecast cache is missing.")
    cache = ArtifactCache(directory)
    results = []
    for spec in sorted(specifications, key=forecast_id):
        identity = forecast_id(spec)
        frozen = []
        for window in windows:
            key = cache.identity(window.inputs, spec)
            prediction = cache.get(key, len(window.inputs.timestamps))
            if prediction is None:
                raise FileNotFoundError(f"Frozen native forecast missing; inference is forbidden: {key}")
            frozen.append(prediction)
        selected = [row for row in cold_rows if row["forecast_id"] == identity]
        if any(row["backend"] != spec.backend for row in selected):
            raise AssertionError("Cold output backend differs from the frozen specification.")
        replayed = predictions_from_rows(windows, selected)
        _validate_native(frozen)
        _validate_native(replayed)
        if frozen != replayed:
            raise AssertionError("Saved native point/decile tensors differ between cache and cold rows.")
        baseline = official_metrics(test_data, [quantile_forecast(window, prediction, frequency="D")
            for window, prediction in zip(windows, frozen, strict=True)], frequency="D")
        candidate = official_metrics(test_data, [quantile_forecast(window, prediction, frequency="D")
            for window, prediction in zip(windows, replayed, strict=True)], frequency="D")
        if not baseline.columns.equals(candidate.columns) or not baseline.index.equals(candidate.index):
            raise AssertionError("Official scorer metric populations differ.")
        np.testing.assert_allclose(baseline.to_numpy(), candidate.to_numpy(), atol=1e-6, rtol=0, equal_nan=True)
        errors = {}
        for name in baseline.columns:
            a, b = float(baseline[name].iloc[0]), float(candidate[name].iloc[0])
            errors[name] = abs(a - b) if np.isfinite(a) and np.isfinite(b) else None
        results.append(dict(forecast_id=identity, spec=asdict(spec),
            frozen={name:float(baseline[name].iloc[0]) for name in baseline.columns},
            from_cold_rows={name:float(candidate[name].iloc[0]) for name in candidate.columns},
            absolute_errors=errors, output_rows=len(selected),
            point_statistic="exact native 0.5 median", quantiles=DECILES))
    counts = [dict(window_key=window.inputs.key, valid=sum(value is not None for value in window.targets),
                   missing=sum(value is None for value in window.targets)) for window in windows]
    if any(item["valid"] != 2 or item["missing"] != 0 for item in counts):
        raise AssertionError("Expected five windows with two finite scoring targets each.")
    exposed = sum(sum(o.available_at > window.inputs.origin or o.timestamp > window.inputs.origin
        for o in window.inputs.history) + sum(o.available_at > window.inputs.origin for o in window.inputs.known_future)
        for window in windows)
    if exposed:
        raise AssertionError("Saved forecast inputs expose future observations.")
    return _safe(dict(scope="synthetic native point/decile pilot official scoring; full97 adoption unverified",
        mode="CPU-only NumPy/GluonTS scoring of frozen predictions; no model inference", forecast_calls=0,
        gluonts=version("gluonts"), numpy=version("numpy"), pandas=version("pandas"),
        python=platform.python_version(), pid=os.getpid(),
        synthetic_configuration=CONFIGURATION, signal="producer synthetic sine; exact saved float32 values replayed without regenerating signal",
        series_length=64, horizon=2, windows=5, distance=2,
        initial_cutoff=-10, target_counts=counts, valid_targets=10, missing_targets=0,
        future_exposure_count=exposed, official_window_history_target_key_parity=True,
        report_sha256=sha256(report_bytes).hexdigest(), windows_sha256=sha256(window_bytes).hexdigest(),
        cold_sha256=cold_sha, results=results, source_provenance=report.get("provenance")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve() in (args.report.resolve(), args.windows.resolve()):
        raise ValueError("Choose a new output path; frozen inputs must remain unchanged.")
    result = score_saved_native_pilot(args.report, args.windows, output_root=args.output_root)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
