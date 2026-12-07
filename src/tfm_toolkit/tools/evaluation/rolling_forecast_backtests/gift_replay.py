"""Stream pinned GIFT windows through saved-forecast replay and official scoring.

This command covers correctness only. FEV workflow timings and actual backend
coverage must be reported separately; deterministic fixtures are not backends.
"""

import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import importlib.metadata
import os
from pathlib import Path
import resource
import sqlite3
import subprocess
import sys
from time import perf_counter

from . import ArtifactCache, Forecast, ForecastSpec, backtest
from .official import (GIFT_REVISION, official_metrics, predictions_from_rows,
                       quantile_forecast, windows_from_test_data)


def deterministic(inputs):
    """Fixed reference tensor fixture; no model accuracy/capability claim."""
    values = [o.value for o in inputs.history if o.feature == "target" and o.value is not None]
    last = values[-1] if values else 0.
    return Forecast((last,) * len(inputs.timestamps), tuple(
        (i / 10, (last + (i / 10 - .5),) * len(inputs.timestamps)) for i in range(1, 10)))


def manifest(checkout):
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != GIFT_REVISION:
        raise ValueError(f"Expected GIFT revision {GIFT_REVISION}, got {revision}.")
    path = checkout / "results/Seasonal_Naive/all_results.csv"
    committed = subprocess.check_output(["git", "-C", str(checkout), "show",
                                         f"{GIFT_REVISION}:results/Seasonal_Naive/all_results.csv"])
    if path.read_bytes() != committed:
        raise ValueError("GIFT manifest differs from its pinned committed content.")
    sources = subprocess.check_output(["git", "-C", str(checkout), "ls-tree", "-r", "--name-only",
                                       GIFT_REVISION, "src/gift_eval"], text=True).splitlines()
    for name in sources:
        if name.endswith(".py") and (checkout / name).read_bytes() != subprocess.check_output(
                ["git", "-C", str(checkout), "show", f"{GIFT_REVISION}:{name}"]):
            raise ValueError(f"GIFT source differs from its pin: {name}")
    configurations = [r["dataset"] for r in csv.DictReader(committed.decode().splitlines())]
    if len(configurations) != 97 or len(set(configurations)) != 97:
        raise ValueError("Expected exactly 97 distinct official configurations.")
    return configurations, sha256(committed).hexdigest()


def dataset_identity(root):
    """Hash original local Arrow bytes; a revision label alone is not evidence."""
    records = []
    for path in sorted(root.glob("**/*")):
        if path.is_file() and (path.suffix == ".arrow" or path.name in ("dataset_info.json", "state.json")):
            digest = sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            records.append(dict(path=str(path.relative_to(root)), bytes=path.stat().st_size,
                                sha256=digest.hexdigest()))
    if not records:
        raise ValueError("No original Arrow dataset files found.")
    return dict(files=records, manifest_sha256=sha256(json.dumps(records, sort_keys=True).encode()).hexdigest())


def verify_data_manifest(path, observed, *, revision, configurations, manifest_digest, sources):
    """Bind actual consumed Arrow bytes to the pinned upstream staging evidence."""
    data = json.loads(path.read_text())
    if (data.get("state") != "verified" or data.get("dataset") != "Salesforce/GiftEval"
            or data.get("data_revision") != revision or data.get("manifest_sha256") != manifest_digest
            or not set(configurations) <= set(data.get("configurations", ()))):
        raise ValueError("Dataset staging evidence does not cover this pinned evaluation.")
    records = data["files"]
    if sha256(json.dumps(records, sort_keys=True).encode()).hexdigest() != data["verified_manifest_sha256"]:
        raise ValueError("Dataset staging manifest checksum differs.")
    expected = {r["path"]: r["sha256"] for r in records if any(
        r["path"].startswith(source + "/") for source in sources) and
        (r["path"].endswith(".arrow") or Path(r["path"]).name in ("state.json", "dataset_info.json"))}
    actual = {r["path"]: r["sha256"] for r in observed["files"] if any(
        r["path"].startswith(source + "/") for source in sources)}
    if not expected or actual != expected:
        raise ValueError("Consumed Arrow files differ from the verified upstream snapshot.")
    return sha256(path.read_bytes()).hexdigest()


def source_names(root):
    names = {}
    for info in root.glob("**/dataset_info.json"):
        relative = str(info.parent.relative_to(root))
        names[relative.lower()] = relative
    return names


def source_name(configuration, names):
    dataset, freq, _ = configuration.split("/")
    # The pinned official notebook lists frequency-qualified sources except
    # these fixed-frequency IDs and M4. Some Hub roots (notably Jena) coexist
    # with their qualified copies, so discovering a unique directory is unsafe.
    plain = dataset.startswith("m4_") or dataset in (
        "hospital", "covid_deaths", "temperature_rain", "car_parts", "restaurant",
        "bizitobs_application", "bizitobs_service")
    directory = {"saugeen": "saugeenday", "temperature_rain": "temperature_rain_with_missing",
               "kdd_cup_2018": "kdd_cup_2018_with_missing",
               "car_parts": "car_parts_with_missing"}.get(dataset, dataset)
    key = directory if plain else directory + "/" + freq
    if key.lower() not in names:
        raise ValueError(f"Missing official Arrow source {key} for {configuration}.")
    return names[key.lower()]


def run_configuration(configuration, dataset, *, spec, reference, replay, index):
    """At most one history window and evaluator batch are resident at a time."""
    import numpy as np
    started = perf_counter()
    test_data = dataset.test_data
    calls = hits = windows = rows = exposed = 0

    def frozen_forecasts():
        nonlocal calls
        for window in windows_from_test_data(configuration, test_data):
            key = reference.identity(window.inputs, spec)
            prediction = reference.get(key, len(window.inputs.timestamps))
            if prediction is None:
                if spec.backend != "fixture:deterministic":
                    raise FileNotFoundError(f"Missing frozen backend forecast: {key}")
                prediction = deterministic(window.inputs)
                prediction.validate(len(window.inputs.timestamps))
                reference.put(key, prediction)
                calls += 1
            if tuple(q for q, _ in prediction.quantiles) != tuple(i / 10 for i in range(1, 10)):
                raise ValueError("The official workload requires all nine frozen decile forecasts.")
            yield quantile_forecast(window, prediction, frequency=dataset.freq)

    baseline = official_metrics(test_data, frozen_forecasts(), frequency=dataset.freq)

    def replay_forecasts():
        nonlocal hits, windows, rows, exposed
        for window in windows_from_test_data(configuration, test_data):
            x = window.inputs
            exposed += sum(o.available_at > x.origin for o in x.history + x.known_future)
            exposed += sum(o.timestamp > x.origin for o in x.history)
            def saved(inputs):
                result = reference.get(reference.identity(inputs, spec), len(inputs.timestamps))
                if result is None:
                    raise FileNotFoundError("Frozen forecast missing during replay.")
                return result
            result = backtest([window], spec=spec, forecast=saved, cache=replay)
            prediction = predictions_from_rows([window], result.rows)[0]
            expected = saved(x)
            if prediction != expected:
                raise AssertionError("Saved point/quantile tensor differs after replay.")
            # A UNIQUE primary key independently rejects repeated upstream windows.
            key = json.dumps(x.key, separators=(",", ":"))
            index.execute("INSERT INTO windows VALUES (?, ?, ?)", (configuration, key,
                sha256(json.dumps(result.rows, sort_keys=True, allow_nan=False).encode()).hexdigest()))
            hits += result.cache_hits
            rows += len(result.rows)
            windows += 1
            yield quantile_forecast(window, prediction, frequency=dataset.freq)

    candidate = official_metrics(test_data, replay_forecasts(), frequency=dataset.freq)
    np.testing.assert_allclose(baseline.to_numpy(), candidate.to_numpy(), atol=1e-6, rtol=0, equal_nan=True)
    if exposed:
        raise AssertionError("Unavailable observations reached the forecast boundary.")
    def encode(value):
        return float(value) if np.isfinite(value) else str(float(value))
    canonical = sha256()
    for key, digest in index.execute("SELECT key, digest FROM windows WHERE configuration=? ORDER BY key", (configuration,)):
        canonical.update(json.dumps([key, digest], separators=(",", ":")).encode())
    return dict(configuration=configuration, windows=windows, output_rows=rows,
        canonical_output_sha256=canonical.hexdigest(),
        fixture_generation_calls=calls, replay_cache_hits=hits, unavailable_inputs_exposed=exposed,
        baseline={k: encode(v.iloc[0]) for k, v in baseline.items()},
        replay={k: encode(v.iloc[0]) for k, v in candidate.items()},
        elapsed_seconds=perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gift-checkout", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--data-revision", required=True)
    parser.add_argument("--data-manifest", type=Path, help="Verified stage_data report; required for full data identity evidence")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configuration", action="append")
    parser.add_argument("--saved-forecast-cache", type=Path)
    parser.add_argument("--spec", type=Path, help="JSON ForecastSpec for real saved backend forecasts")
    args = parser.parse_args()
    configurations, digest = manifest(args.gift_checkout)
    if args.configuration:
        if not set(args.configuration) <= set(configurations):
            raise ValueError("Unknown configuration requested.")
        configurations = [c for c in configurations if c in args.configuration]
    sys.path.insert(0, str(args.gift_checkout / "src"))
    from gift_eval.data import Dataset
    import gift_eval.data
    if Path(gift_eval.data.__file__).resolve() != (args.gift_checkout / "src/gift_eval/data.py").resolve():
        raise ValueError("Imported GIFT loader is not the verified pinned checkout.")
    os.environ["GIFT_EVAL"] = str(args.data_root)
    names = source_names(args.data_root)
    observed_data = dataset_identity(args.data_root)
    sources = {source_name(configuration, names) for configuration in configurations}
    staged_digest = verify_data_manifest(args.data_manifest, observed_data,
        revision=args.data_revision, configurations=configurations, manifest_digest=digest,
        sources=sources) if args.data_manifest else None
    spec = ForecastSpec(**json.loads(args.spec.read_text())) if args.spec else ForecastSpec(
        "fixture:deterministic", "last-value-quantile-fixture-v1", "1", '{"seed":0}')
    if args.spec and not args.saved_forecast_cache:
        raise ValueError("A real backend spec requires its frozen saved forecast cache.")
    reference = ArtifactCache(args.saved_forecast_cache or args.cache / "frozen")
    replay = ArtifactCache(args.cache / "replay")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Separate index per audit; forecast artifacts persist across clean restarts.
    import tempfile
    with tempfile.TemporaryDirectory(dir=args.cache) as scratch, sqlite3.connect(Path(scratch) / "audit.sqlite") as index:
        index.execute("PRAGMA cache_size=-8192")
        index.execute("PRAGMA temp_store=FILE")
        index.execute("CREATE TABLE windows (configuration TEXT, key TEXT PRIMARY KEY, digest TEXT)")
        report = dict(scope="GIFT saved-forecast correctness only; workflow speed unmeasured",
            gift_revision=GIFT_REVISION, data_revision=args.data_revision, manifest_sha256=digest,
            observed_data=observed_data,
            staged_manifest_sha256=staged_digest,
            data_identity_evidence="upstream_file_digests_verified" if staged_digest else "local_content_hashed_only",
            requested_configurations=configurations,
            dependency_versions={name: importlib.metadata.version(name) for name in ("numpy", "pandas", "gluonts", "datasets")},
            toolkit_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            job_id=os.environ.get("SLURM_JOB_ID"),
            spec=asdict(spec), seed=0, configurations_expected=97, results=[])
        for configuration in configurations:
            source = source_name(configuration, names)
            dataset = Dataset(source, term=configuration.split("/")[-1], to_univariate=False)
            if dataset.target_dim > 1:
                dataset = Dataset(source, term=configuration.split("/")[-1], to_univariate=True)
            result = run_configuration(configuration, dataset, spec=spec, reference=reference,
                                       replay=replay, index=index)
            report["results"].append(result)
            index.execute("DELETE FROM windows WHERE configuration=?", (configuration,))
            report["configurations_completed"] = len(report["results"])
            report["peak_rss_KiB_linux_bytes_macos"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            temporary = args.output.with_suffix(".pending")
            temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            os.replace(temporary, args.output)
            print(configuration, result["windows"], "passed", flush=True)


if __name__ == "__main__":
    main()
