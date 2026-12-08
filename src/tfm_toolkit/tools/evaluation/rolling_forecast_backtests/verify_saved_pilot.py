"""Verify persisted model pilot caches without importing a model or recomputing.

Launch this CLI in a fresh Python interpreter after the pilot-producing process
exits. A JSON snapshot of the exact original Window objects is sufficient; no
provider runtime or checkpoint is loaded. This proves bounded pilot replay only.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform

from .replay import ArtifactCache, ForecastInput, ForecastSpec, Observation, Window, backtest
from .fev_workflow import run_cached_workflow
from .model_workload import _base, _default_scorer, _json, _safe, forecast_id, serialize_forecast


def windows_from_json(path):
    """Load a list of asdict(Window) records, optionally in a schema-1 envelope."""
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, dict):
        if payload.get("schema") != 1:
            raise ValueError("Window snapshot requires schema=1.")
        payload = payload["windows"]
    if not isinstance(payload, list):
        raise ValueError("Window snapshot must contain a list of Window records.")
    windows = []
    for record in payload:
        fields = dict(record["inputs"])
        fields["history"] = tuple(Observation(**item) for item in fields["history"])
        fields["known_future"] = tuple(Observation(**item) for item in fields["known_future"])
        windows.append(Window(ForecastInput(**fields), tuple(record["targets"])))
    return windows


def _row_key(row):
    return (row["forecast_id"], row["configuration"], row["series_id"], row["target"],
            row["origin"], row["timestamp"], -1 if row["quantile"] is None else row["quantile"])


def _payload(windows, specifications, *, arm, directory, scorer):
    rows, scores, tensors = [], [], []
    hits = calls = 0
    if not directory.is_dir():
        raise FileNotFoundError(f"Saved cache directory is missing: {directory}")

    def forbidden(inputs):
        nonlocal calls
        calls += 1
        raise AssertionError(f"Saved pilot replay attempted forbidden inference: {directory}, {inputs.key}")

    for spec in specifications:
        if arm == "toolkit":
            result = backtest(windows, spec=spec, forecast=forbidden,
                              cache=ArtifactCache(directory), scorer=scorer)
            rows.extend(result.rows)
            scores.extend(result.scores)
        else:
            result = run_cached_workflow(windows, spec=spec, forecast=forbidden,
                                         directory=directory, scorer=scorer)
            for window, prediction, metrics in zip(windows, result.forecasts, result.scores, strict=True):
                rows.extend(serialize_forecast(window, prediction, spec))
                scores.append(dict(_base(window, spec), metrics=metrics))
        hits += result.cache_hits
        tensors.extend(dict(forecast_id=forecast_id(spec), window_key=window.inputs.key,
                            forecast=asdict(prediction))
                       for window, prediction in zip(windows, result.forecasts, strict=True))
    rows.sort(key=_row_key)
    keys = [_row_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise AssertionError("Saved replay produced duplicate output rows.")
    scores.sort(key=lambda item: tuple(item[k] for k in
        ("forecast_id", "configuration", "series_id", "target", "origin")))
    return _json(_safe(dict(rows=rows, scores=scores, tensors=tensors))), hits, calls


def verify_saved_pilot(report_path, *, window_factory, output_root=None, scorer=None):
    """Replay all original configurations through every saved pilot cache.

    ``output_root`` remaps a downloaded/copied pilot directory. No saved report,
    forecast artifact or output row is modified. A missing artifact fails rather
    than invoking any forecaster. ``scorer`` must match the original cold-run
    scorer; the default is model_workload's missing-aware absolute error sum.
    For a new-process proof, invoke the CLI rather than calling this function in
    the process that produced the forecasts. Process identity is recorded here.
    """
    report_path = Path(report_path)
    raw_report = report_path.read_bytes()
    report = json.loads(raw_report)
    if report.get("scope") != "bounded model workflow pilot; full97 adoption unverified":
        raise ValueError("Expected a bounded model workload pilot report.")
    repetitions = report["repetitions"]
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("Pilot report requires positive repetitions.")
    specifications = sorted([ForecastSpec(**item) for item in report["original_forecasts"]], key=forecast_id)
    if len(specifications) != 3 or len({forecast_id(spec) for spec in specifications}) != 3:
        raise ValueError("Pilot report must contain three distinct original forecast specifications.")
    windows = sorted(window_factory(), key=lambda window: window.inputs.key)
    if (len(windows) != report["windows_per_configuration"] or not windows
            or len({window.inputs.key for window in windows}) != len(windows)):
        raise ValueError("Window snapshot count/identity differs from the pilot.")
    for window in windows:
        window.__post_init__()
    scorer = scorer or _default_scorer
    root = Path(output_root) if output_root is not None else report_path.parent
    declared = {}
    for item in report["measurements"]:
        if item["scenario"] == "cold":
            key = (item["repetition"], item["arm"])
            if key in declared:
                raise ValueError("Duplicate cold measurement in report.")
            declared[key] = item
    checks = []
    common_cold = None
    for repetition in range(repetitions):
        for arm in ("toolkit", "artifact_cache"):
            expected_path = root / f"repetition-{repetition}" / arm / "cold.json"
            expected = expected_path.read_text()
            expected_digest = sha256(expected.encode()).hexdigest()
            measurement = declared[(repetition, arm)]
            if expected_digest != measurement["canonical_sha256"]:
                raise AssertionError(f"Saved cold output checksum differs from report: {expected_path}")
            # Every cold output must itself be canonical and agree across arms
            # and timing repetitions, rather than trusting only its checksum.
            if _json(json.loads(expected)) != expected:
                raise AssertionError(f"Saved cold output is not canonical JSON: {expected_path}")
            if common_cold is None:
                common_cold = expected
            elif expected != common_cold:
                raise AssertionError("Saved cold rows/tensors/scores differ across arms or repetitions.")
            for cache_name in ("cache", "interruption-cache"):
                directory = root / f"repetition-{repetition}" / arm / cache_name
                actual, hits, calls = _payload(windows, specifications, arm=arm, directory=directory, scorer=scorer)
                if calls or hits != len(windows) * len(specifications):
                    raise AssertionError("Saved replay did not reuse every completed original forecast.")
                if actual != expected:
                    raise AssertionError(f"Saved replay rows/tensors/scores differ from cold output: {directory}")
                checks.append(dict(repetition=repetition, arm=arm, cache=cache_name,
                    cache_hits=hits, forecast_calls=calls, canonical_sha256=expected_digest,
                    output_rows=len(json.loads(actual)["rows"])))
    return dict(scope="bounded saved pilot verification; full97 adoption unverified",
        execution_mode="function; launch the standalone CLI for a new-process proof",
        pid=os.getpid(), parent_pid=os.getppid(), python=platform.python_version(),
        report_sha256=sha256(raw_report).hexdigest(),
        verifier_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        windows_sha256=sha256(_json([asdict(window) for window in windows]).encode()).hexdigest(),
        output_root=str(root), repetitions=repetitions, windows_per_configuration=len(windows),
        forecast_calls=0, cache_hits=sum(check["cache_hits"] for check in checks), checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--windows", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, help="Remap persisted cache and cold-output paths")
    parser.add_argument("--output", type=Path, help="New verification report; stdout when omitted")
    args = parser.parse_args()
    result = verify_saved_pilot(args.report, window_factory=lambda: windows_from_json(args.windows),
                                output_root=args.output_root)
    result["execution_mode"] = "standalone CLI process; no provider runtime or inference"
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        # Never overwrite the source report, window snapshot, cache or cold rows.
        root = (args.output_root or args.report.parent).resolve()
        target = args.output.resolve()
        if (target in (args.report.resolve(), args.windows.resolve())
                or (root in target.parents and any(parent.name in ("cache", "interruption-cache")
                                                   for parent in target.parents))):
            raise ValueError("Verification output must not overwrite sources or enter a forecast cache.")
        with args.output.open("x") as stream:
            stream.write(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
