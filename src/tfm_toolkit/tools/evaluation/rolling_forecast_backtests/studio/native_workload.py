"""Studio pilot with hash-pinned external forecasting-context dependencies."""
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import distribution, version
import json
from pathlib import Path
import sys
import tempfile
import types

import datasets
import numpy as np
import pandas as pd
import resource
import torch
import fev
from gluonts.dataset.common import ListDataset
from gluonts.dataset.split import split

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import (
    ForecastContextAdapter, ForecastSpec, SynchronousQuantileBackendForecast,
)
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.fev_workflow import WindowCoverage, iter_fev_windows
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.official import windows_from_test_data
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.model_workload import run_model_workload

preflight = len(sys.argv) > 3 and sys.argv[3] == "--preflight"
arm = sys.argv[4] if len(sys.argv) > 4 else "causilo"
if arm not in ("causilo", "kumo"):
    raise ValueError("Select the causilo or kumo pilot arm.")
payload = json.loads(Path(sys.argv[1]).read_text())


def dependency(name):
    record = payload["dependencies"][name]
    source = (Path(sys.argv[2]) / record["path"]).read_bytes()
    if sha256(source).hexdigest() != record["source_sha256"]:
        raise ValueError("Injected dependency source checksum differs.")
    module_name = "_tfm_rolling_dependency_" + name
    module = types.ModuleType(module_name)
    sys.modules[module_name] = module
    exec(compile(source, record["path"] + "@" + record["git_commit"], "exec"), module.__dict__)
    return module


builder_module = dependency("context")
providers = dependency("providers")
if (not preflight and not torch.cuda.is_available()) or version("fev") != "0.10.0":
    raise RuntimeError("This run requires Studio CUDA and FEV 0.10.0.")
if arm == "causilo":
    direct = json.loads(distribution("causilo").read_text("direct_url.json") or "{}")
    if direct.get("vcs_info", {}).get("commit_id") != "9507adc1a700b8f39a80355f7e18be3eb232b85c":
        raise ValueError("Causilo code is not the pinned native-quantile source.")
    weights = list(Path("/inputs/model").glob("**/regressor/model.safetensors"))
    if len(weights) != 1:
        raise ValueError("Expected exactly one approved Causilo regressor checkpoint.")
    checkpoint = str(weights[0])
    digest = sha256()
    with weights[0].open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    checkpoint_sha256 = digest.hexdigest()
    if checkpoint_sha256 != "0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be":
        raise ValueError("Causilo checkpoint checksum differs.")
    model_revision = "causilo-1.5@4ca2275bae85014a19422e8c18fcf8f24c5c14e1"
    runtime_package = "causilo"
else:
    from kumo_runtime import SynchronousKumoBackend
    staged = json.loads(Path("/results/kumo-checkpoint.json").read_text())
    checkpoint, checkpoint_sha256 = staged["checkpoint"], staged["sha256"]
    model_revision = "kumo-tabular-large@" + staged["model_revision"]
    runtime_package = "structured-data-models"

seed = 42
torch.manual_seed(seed)
if not preflight:
    torch.cuda.manual_seed_all(seed)
torch.set_num_threads(4)
levels = tuple(i / 10 for i in range(1, 10))
dependencies = {name: {k: v for k, v in record.items() if k != "source_base64"}
                for name, record in payload["dependencies"].items()}
runtime = {name: version(name) for name in (runtime_package, "numpy", "pandas", "torch", "fev", "datasets", "scikit-learn", "gluonts", "pyarrow", "scipy")}


def configured(rows):
    builder = builder_module.ForecastContextBuilder(
        lags=(0, 1, 2, 7), max_rows_per_horizon=rows, reuse=False, pad_initial_lags=True)
    adapter = ForecastContextAdapter(builder, period_frequency="D", missing="ffill_zero")
    if arm == "causilo":
        backend = providers.CausiloBackend(checkpoint, device="cuda", seed=seed, reuse_weights=True)
    else:
        backend = SynchronousKumoBackend(providers, device="cuda", seed=seed)
    forecast = SynchronousQuantileBackendForecast(backend, adapter, levels)
    settings = dict(resident_weights=True, context_binding="fit" if arm == "causilo" else "in-context forward", seed=seed, rows_per_horizon=rows, lags=[0,1,2,7], reuse=False,
        pad_initial_lags=True, missing="ffill_zero", quantiles=levels, point_statistic="median",
        frequency="D", device="cuda", runtime=runtime,
        dependency_hashes={name: record["source_sha256"] for name, record in dependencies.items()})
    spec = ForecastSpec("nums:" + arm, model_revision,
                        "shared-context-native-quantile-v1", json.dumps(settings, sort_keys=True))
    return spec, forecast


with tempfile.TemporaryDirectory() as scratch:
    data = ListDataset([dict(item_id="series-0", start="2000-01-01",
        target=np.sin(np.arange(64) / 5).astype(np.float32))], freq="D")
    _, template = split(data, offset=-10)
    test_data = template.generate_instances(prediction_length=2, windows=5, distance=2)
    processed = next(iter(data))
    source = Path(scratch) / "synthetic.parquet"
    datasets.Dataset.from_list([dict(id=processed["item_id"], timestamp=pd.date_range(
        processed["start"].to_timestamp(), periods=64, freq="D"),
        target=np.asarray(processed["target"], dtype=np.float64).tolist())]).to_parquet(str(source))
    task = fev.Task(dataset_path=str(source), horizon=2, initial_cutoff=-10,
                    num_windows=5, window_step_size=2, min_context_length=1)
    def official_factory():
        return list(windows_from_test_data("synthetic/D/short", test_data)), {
            "official_windows": 5, "configurations": 1, "serialized_windows": 0}
    def fev_factory():
        coverage = WindowCoverage()
        windows = list(iter_fev_windows("synthetic/D/short", task, frequency="D", coverage=coverage))
        return windows, coverage
    assert sorted(official_factory()[0], key=lambda w: w.inputs.key) == sorted(fev_factory()[0], key=lambda w: w.inputs.key)
    def squared_error(window, prediction):
        return {"squared_error_sum": sum((a-b)**2 for a,b in zip(window.targets, prediction.point) if a is not None)}
    Path("/results/native-windows.json").write_text(json.dumps(
        {"schema": 1, "windows": [asdict(w) for w in official_factory()[0]]}, allow_nan=False) + "\n")
    if preflight:
        Path("/results/native-preflight.json").write_text(json.dumps(dict(
            scope="CPU Studio runtime preflight; no forecasts computed", forecast_calls=0,
            toolkit_commit=payload["toolkit_commit"], dependencies=dependencies, runtime=runtime,
            official_fev_windows_exact=True, windows=5, horizon=2,
            checkpoint_sha256=checkpoint_sha256), indent=2) + "\n")
        print("CPU preflight passed; exact official/FEV windows and imports verified", flush=True)
        sys.exit(0)
    report = run_model_workload(official_factory, fev_factory,
        forecasts=[configured(rows) for rows in (4,8,16)], changed_forecast=configured(24),
        output_root=Path("/results/native-forecast-cache"), repetitions=5,
        sync=torch.cuda.synchronize, changed_scorer=squared_error)

report["process_peak_rss_linux_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
report["provenance"] = dict(backend=arm, model_revision=model_revision, toolkit_commit=payload["toolkit_commit"], dependencies=dependencies,
    runtime=runtime, checkpoint_sha256=checkpoint_sha256, device=torch.cuda.get_device_name(),
    seed=seed, row_budgets=[4,8,16], changed_first_row_budget=24,
    cpu_threads=torch.get_num_threads(), data="synthetic float32 sine; one series, five official windows, horizon2",
    source_point_statistic="native median", quantiles=levels,
    source_job_id=None, job_id_note="Join authenticated NUMS/Slurm receipt after completion.")
Path("/results/native-model-workload.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print("Native quantile workload completed; report /results/native-model-workload.json", flush=True)
