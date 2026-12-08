"""Per-configuration, five-repeat GIFT workflow pilot with isolated workers.

The CLI submits no jobs and downloads no data/models. Run inside an approved
CPU/GPU allocation with prepared dependencies and local pinned inputs. Stock FEV
means native window iteration plus the common callable/scorer, not FEV metric
aggregation. Reports never qualify the global 97-configuration benchmark.
"""

import argparse
from dataclasses import asdict
import gc
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import random
import resource
import signal
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd

from ..fev_workflow import WindowCoverage, iter_fev_windows
from ..gift_sources import GiftWindowSource, score_gift_output
from ..model_workload import _safe, forecast_id
from ..replay import Forecast, ForecastSpec, Observation, Window
from ..resource_monitor import ScenarioMemoryMonitor
from ..streaming_execution import run_stream_arm
from ..streaming_sink import COMMIT_MARKER, read_committed_manifest
from ..window_manifest import SQLiteWindowManifest


MODULE = "tfm_toolkit.tools.evaluation.rolling_forecast_backtests.studio.gift_workload"
ARMS = ("stock_fev", "toolkit", "artifact_cache")
REGULAR = ("cold", "warm", "model_change", "scorer_only")
SCOPE = "per-configuration source/model workflow pilot; global97 adoption unverified"
LEVELS = tuple(i / 10 for i in range(1, 10))


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(_safe(data), stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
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


def _hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head():
    for candidate in Path(__file__).resolve().parents:
        if (candidate / ".git").exists():
            return subprocess.check_output(["git", "-C", str(candidate), "rev-parse", "HEAD"], text=True).strip()
    return None


def _code_identity(source_sha):
    if not isinstance(source_sha, str) or re.fullmatch(r"[0-9a-f]{40}", source_sha) is None:
        raise ValueError("source_sha must be the immutable 40-hex submitted toolkit revision.")
    observed = _git_head()
    if observed is not None and observed != source_sha:
        raise ValueError("Available checkout HEAD differs from the submitted source_sha.")
    return dict(submitted_git_sha=source_sha, checkout_head=observed,
        checkout_head_verified=observed is not None, worker_module_sha256=_hash(__file__),
        snapshot_note="Without .git, join this source argument and module hash to the independently verified managed submission receipt.")


def _rss():
    return dict(raw=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                unit="bytes" if platform.system() == "Darwin" else "KiB", scope="ru_maxrss readback; own-process HWM resets may affect this value, so it is not an unconditional lifetime peak")


class _FixtureDataset:
    def __init__(self, payload):
        from gluonts.dataset.common import ListDataset
        self.freq, self.prediction_length, self.windows = payload["frequency"], payload["horizon"], payload["windows"]
        self.gluonts_dataset = ListDataset([dict(item_id=row["item_id"], start=pd.Period(row["start"], freq=self.freq),
            target=np.asarray([np.nan if v is None else v for v in row["target"]], dtype=np.float32))
            for row in payload["series"]], freq=self.freq)
    @property
    def test_data(self):
        from gluonts.dataset.split import split
        _, template = split(self.gluonts_dataset, offset=-self.prediction_length*self.windows)
        return template.generate_instances(prediction_length=self.prediction_length, windows=self.windows,
                                           distance=self.prediction_length)


class _ParquetDataset:
    """CPU replay of the sealed lossless processed-source export, never a model arm."""
    def __init__(self, path, stage):
        self.path = Path(path)
        self.freq, self.prediction_length, self.windows = stage["frequency"], stage["horizon"], stage["windows"]
        self.gluonts_dataset = self
        self.series_count = stage["native_export"]["series"]
    def __len__(self):
        return self.series_count
    def __iter__(self):
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(self.path).iter_batches(batch_size=1):
            for row in batch.to_pylist():
                values = np.asarray(row["target"], dtype=np.float64)
                narrowed = values.astype(np.float32)
                if not np.array_equal(values, narrowed.astype(np.float64), equal_nan=True):
                    raise ValueError("Sealed replay source is not a lossless float32 projection.")
                start = pd.Period(pd.Timestamp(row["timestamp"][0]), freq=self.freq)
                expected = pd.period_range(start, periods=len(values), freq=self.freq).to_timestamp()
                if not pd.DatetimeIndex(row["timestamp"]).equals(expected):
                    raise ValueError("Sealed replay source timestamps differ from original Period starts.")
                yield dict(item_id=str(row["id"]), start=start, target=narrowed)
    @property
    def test_data(self):
        from gluonts.dataset.split import split
        _, template = split(self.gluonts_dataset, offset=-self.prediction_length*self.windows)
        return template.generate_instances(prediction_length=self.prediction_length, windows=self.windows,
                                           distance=self.prediction_length)


def _source(options):
    if options.get("fixture_contract"):
        if options["device"] != "cpu":
            raise ValueError("Synthetic contract mode is CPU-only and cannot qualify a model backend.")
        path = Path(options["fixture_contract"])
        payload = json.loads(path.read_text())
        if payload.get("schema") != 1 or payload["configuration"] != options["configuration"]:
            raise ValueError("Fixture schema/configuration differs.")
        return GiftWindowSource(_FixtureDataset(payload), payload["configuration"],
            dict(source_kind="synthetic contract fixture; not GIFT data", fixture_sha256=_hash(path),
                 configuration=payload["configuration"])), "synthetic_contract"
    required = ("gift_checkout", "data_root", "configuration", "data_revision", "data_manifest")
    if any(not options.get(name) for name in required):
        raise ValueError("Real GIFT mode requires all pinned source/staging paths and revision.")
    return GiftWindowSource.from_pinned(*(options[name] for name in required)), "real_GIFT"


def prepare_gift_workload(options, root):
    """Stage one source once, outside all scenario clocks; no model is invoked."""
    root = Path(root)
    started = perf_counter()
    source, kind = _source(options)
    directory = root / "staging"
    directory.mkdir()
    export = source.export_fev(directory / "source.parquet", batch_series=options.get("batch_series", 8))
    manifest_path = directory / "windows.sqlite"
    with SQLiteWindowManifest.build(manifest_path, source.official_windows(),
            {"source_identity":source.provenance, "native_export":export}) as manifest:
        stage = dict(source_kind=kind, source_identity=source.provenance, native_export=export,
            manifest_sha256=manifest.fingerprint(), manifest_canonical_sha256=manifest.metadata["canonical_sha256"],
            count=manifest.count, frequency=str(source.dataset.freq), horizon=source.dataset.prediction_length,
            windows=source.dataset.windows, parquet_sha256=export["sha256"],
            source_path="staging/source.parquet", manifest_path="staging/windows.sqlite",
            setup_seconds=perf_counter()-started, process_peak_rss=_rss())
    if stage["count"] < 1:
        raise ValueError("A per-configuration pilot requires at least one official window.")
    _write(root / "stage.json", stage)
    return stage


def _fixture_suite(options):
    def configured(budget):
        settings = dict(seed=options["seed"], point_statistic="native median", row_budget=budget,
                        quantiles=LEVELS, fixture=True)
        spec = ForecastSpec("fixture:contract", "deterministic-deciles-1", "fixture-only-1", json.dumps(settings))
        def predict(inputs):
            values = [o.value for o in inputs.history if o.value is not None and o.feature == "target"]
            center = (values[-1] if values else 0.) + budget/100.
            quantiles = tuple((q, (center+q-.5,)*len(inputs.timestamps)) for q in LEVELS)
            return Forecast(dict(quantiles)[.5],quantiles)
        return spec, predict
    return ([configured(n) for n in options["row_budgets"]], configured(options["changed_budget"]),
            dict(backend="deterministic CPU contract fixture; zero vendor inference", device_policy="cpu"))


def _runtime(options):
    random.seed(options["seed"])
    np.random.seed(options["seed"])
    if options.get("fixture_contract"):
        return _fixture_suite(options), lambda:None, {"device":"cpu synthetic fixture", "vendor_inference":False}
    import torch
    torch.manual_seed(options["seed"])
    torch.set_num_threads(options.get("cpu_threads", 4))
    if options["device"] == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable; no CPU fallback is performed.")
        torch.cuda.manual_seed_all(options["seed"])
        sync = torch.cuda.synchronize
        hardware = dict(device=torch.cuda.get_device_name(), device_policy="cuda", vendor_inference=True)
    else:
        sync = lambda:None
        hardware = dict(device="CPU", device_policy="cpu", vendor_inference=True)
    from .gift_forecaster import build_native_suite
    suite = build_native_suite(options["backend"], options["checkpoint_path"], options["dependency_manifest"],
        options["dependency_root"], device=options["device"], seed=options["seed"],
        row_budgets=options["row_budgets"], changed_budget=options["changed_budget"],
        max_context_rows=options["max_context_rows"])
    hardware.update(torch_version=version("torch"), cpu_threads=torch.get_num_threads())
    return suite, sync, hardware


def _warmup_input():
    start = pd.Period("2000-01-01", freq="D")
    return Window.from_observations(configuration="rolling_warmup/D/short", series_id="nonbenchmark",
        target="target", origin=int((start+63).ordinal), timestamps=tuple(int((start+i).ordinal) for i in (64,65)),
        observations=[Observation(int((start+i).ordinal), float(value), int((start+i).ordinal))
                      for i,value in enumerate(np.sin(np.arange(64)/5).astype(np.float32))], targets=(None,None)).inputs


def _score(window, prediction):
    return {"absolute_error_sum":sum(abs(a-b) for a,b in zip(window.targets,prediction.point) if a is not None)}


def _rescore(window, prediction):
    return {"scorer_revision":2, "squared_error_sum":sum((a-b)**2 for a,b in zip(window.targets,prediction.point) if a is not None)}


def _require_counts(report, expected_calls, expected_hits, expected_completed):
    counts = report["counts"]
    if (counts["forecast_calls"],counts["cache_hits"],counts["completed"],counts["future_exposure_count"]) != (
            expected_calls,expected_hits,expected_completed,0):
        raise AssertionError("Unexpected forecast/cache/coverage/future-exposure counts.")


def _canonical(report):
    return (report["output_manifest"]["logical_digests"], report["output_manifest"]["counts"],
        {item["forecast_id"]:{"metrics":item["metrics"], "windows":item["windows"],
            "valid_targets":item["valid_targets"], "missing_targets":item["missing_targets"]}
         for item in report["output_scores"]["results"]})


def run_gift_worker(job, *, root_override=None):
    """Replay one persisted job in a standalone process; no scheduling occurs."""
    root = Path(root_override or job["root"]).absolute()
    options, stage = job["options"], json.loads((root/"stage.json").read_text())
    if job.get("schema") != 1 or job["mode"] not in ("regular","crash","restart","verify") or job["arm"] not in ARMS:
        raise ValueError("Invalid scenario worker schema, mode or arm.")
    if job["mode"]=="verify" and job["arm"]=="stock_fev":
        raise ValueError("Forbidden-inference replay applies to persisted cache arms.")
    report_path = root/job["report_path"]
    record = dict(scope=SCOPE, status="starting", mode=job["mode"], arm=job["arm"],
        repetition=job["repetition"], pid=os.getpid(), parent_pid=os.getppid(),
        code=_code_identity(options["source_sha"]), source_kind=stage["source_kind"],
        job_environment={name:os.environ.get(name) for name in ("SLURM_JOB_ID","SLURM_CPUS_PER_TASK","NUMS_REQUEST_ID")},
        results={}, warmups=[], started_at_phase="source_setup")
    _write(report_path, record)
    started = perf_counter()
    try:
        parquet, manifest_path = root/stage["source_path"], root/stage["manifest_path"]
        if _hash(parquet) != stage["parquet_sha256"]:
            raise ValueError("Shared FEV staging bytes differ from their sealed receipt.")
        with SQLiteWindowManifest(manifest_path) as manifest:
            if manifest.fingerprint() != stage["manifest_sha256"] or manifest.count != stage["count"]:
                raise ValueError("Shared window manifest differs from the sealed staging receipt.")
        if job["mode"] == "verify":
            source = GiftWindowSource(_ParquetDataset(parquet,stage),options["configuration"],stage["source_identity"])
            record["source_mode"] = "CPU replay of hash-verified lossless processed Parquet; every window checked against original manifest"
        else:
            source, kind = _source(options)
            if kind != stage["source_kind"] or source.provenance != stage["source_identity"]:
                raise ValueError("Worker source identity differs from immutable staging identity.")
            record["source_mode"] = "original pinned GIFT Dataset" if kind=="real_GIFT" else "synthetic contract Dataset"
        native_task = None
        if job["mode"] != "verify":
            import fev
            native_task = fev.Task(dataset_path=str(parquet),task_name="gift/"+options["configuration"],
                horizon=stage["horizon"],num_windows=stage["windows"],initial_cutoff=-stage["horizon"]*stage["windows"],
                window_step_size=stage["horizon"],min_context_length=1)
            native_task.load_full_dataset(num_proc=1)
        record["source_setup_seconds"] = perf_counter()-started
        coverage = dict(official_generated=0,native_generated=0,serialized_generated=0)
        def official_factory():
            for window in source.official_windows():
                coverage["official_generated"] += 1
                yield window
        def native_factory():
            native_coverage = WindowCoverage()
            for window in iter_fev_windows(options["configuration"],native_task,frequency=source.dataset.freq,
                    coverage=native_coverage,aligned_rows=True):
                coverage["native_generated"] += 1
                yield window
        if job["mode"] == "verify":
            specifications = [ForecastSpec(**item) for item in job["original_specs"]]
            def forbidden(inputs):
                raise AssertionError("Clean CPU replay attempted forbidden forecast inference.")
            original = [(spec,forbidden) for spec in specifications]
            changed = None
            sync = lambda:None
            record.update(hardware={"device":"CPU frozen replay; no model/runtime loaded", "vendor_inference":False},
                          suite_provenance=None)
        else:
            record["started_at_phase"] = "model_setup"
            _write(report_path,record)
            model_started = perf_counter()
            (original,changed,provenance),sync,hardware = _runtime(options)
            record.update(model_setup_seconds=perf_counter()-model_started, suite_provenance=provenance,hardware=hardware,
                original_specs=[asdict(spec) for spec,_ in original],changed_spec=asdict(changed[0]))
            for spec,fn in [*original,changed]:
                record["started_at_phase"] = "synthetic_nonbenchmark_warmup/"+forecast_id(spec)
                _write(report_path,record)
                sync()
                warm_started = perf_counter()
                prediction = fn(_warmup_input())
                prediction.validate(2)
                sync()
                record["warmups"].append(dict(forecast_id=forecast_id(spec),forecast_calls=1,
                    seconds=perf_counter()-warm_started,configuration="rolling_warmup/D/short",synthetic=True))
                _write(report_path,record)
        total, stop = 3*stage["count"], (2*3*stage["count"])//5
        scenarios = REGULAR if job["mode"]=="regular" else (("regular_cache","crash_cache") if job["mode"]=="verify" else (job["mode"],))
        for scenario in scenarios:
            record["started_at_phase"] = scenario
            _write(report_path,record)
            current = ([changed,*original[1:]] if scenario in ("model_change","scorer_only") else original)
            revision = _rescore if scenario=="scorer_only" else _score
            cache_kind = "crash" if scenario in ("crash","restart","crash_cache") else "regular"
            cache_root = root/job["cache_paths"][cache_kind]
            output = root/job["output_parent"]/scenario
            scoring_seconds = [0.]
            def output_scorer(destination, output_manifest, specifications):
                begin = perf_counter()
                try:
                    return score_gift_output(source,destination,specifications,manifest_path,
                        verify_files=job["mode"]=="verify")
                finally:
                    scoring_seconds[0] += perf_counter()-begin
            previous_coverage = dict(coverage)
            last_checkpoint = [perf_counter()]
            def checkpoint(event):
                if scenario=="crash" and event["completed"]==stop:
                    record.update(status="sigkill_armed",crash_receipt=dict(event,death_mechanism="SIGKILL to scenario child",
                        scenario_memory={"method":"unavailable: SIGKILL prevents monitor exit; whole-process RSS recorded separately"}),
                                  source_coverage=dict(coverage),process_peak_rss=_rss())
                    _write(report_path,record)
                    print("SIGKILL at committed canonical prefix",stop,flush=True)
                    os.kill(os.getpid(),signal.SIGKILL)
                    raise RuntimeError("SIGKILL unexpectedly returned")
                if perf_counter()-last_checkpoint[0]>=60:
                    record["latest_checkpoint"] = event
                    _write(report_path,record)
                    last_checkpoint[0] = perf_counter()
            with ScenarioMemoryMonitor(sample_interval=.02) as memory:
                result = run_stream_arm(native_factory if job["arm"]=="stock_fev" else official_factory,
                    manifest_path,current,arm=job["arm"],cache_root=cache_root,output_dir=output,scorer=revision,
                    selection_end=stop if scenario=="crash" else None,sync=sync,after_window=checkpoint,
                    output_scorer=None if scenario=="crash" else output_scorer)
            result["process_peak_rss"]["scope"] = "ru_maxrss readback after scenario monitoring may have reset own-process HWM; not an unconditional lifetime peak"
            result["scenario_memory"] = memory.result
            result["scenario_memory_boundary"] = "complete stream invocation, including manifest open/fingerprint excluded from latency timing; excludes worker source/model setup and warmup"
            if scenario=="crash":
                raise AssertionError("Crash worker returned instead of receiving SIGKILL.")
            if job["mode"]=="verify":
                calls,hits=0,total
            elif job["arm"]=="stock_fev":
                calls,hits=total,0
            elif scenario=="cold":
                calls,hits=total,0
            elif scenario in ("warm","scorer_only"):
                calls,hits=0,total
            elif scenario=="model_change":
                calls,hits=stage["count"],2*stage["count"]
            else:
                calls,hits=total-stop,stop
            _require_counts(result,calls,hits,total)
            result["aggregate_scoring_seconds"] = scoring_seconds[0]
            result["source_coverage"] = {key:coverage[key]-previous_coverage[key] for key in coverage}
            record["results"][scenario] = result
            _write(report_path,record)
            print(job["arm"],job["repetition"],scenario,"completed",result["counts"],flush=True)
        record.update(status="complete",started_at_phase=None,process_peak_rss=_rss(),
            warmup_forecast_calls=sum(item["forecast_calls"] for item in record["warmups"]))
        _write(report_path,record)
        return record
    except BaseException as error:
        record.update(status="failed",error=dict(type=type(error).__name__,message=str(error)),process_peak_rss=_rss())
        _write(report_path,record)
        raise


def _launch(job_path,log_path,timeout):
    with Path(log_path).open("w") as log:
        begin = perf_counter()
        completed = subprocess.run([sys.executable,"-m",MODULE,"worker","--job",str(job_path)],
                                   stdout=log,stderr=subprocess.STDOUT,timeout=timeout,check=False)
    return completed.returncode,perf_counter()-begin


def run_gift_workload(options, output_root, *, repetitions=5, worker_timeout=3600):
    """Run one configuration; each model arm uses identical suite/warmup policy."""
    if type(repetitions) is not int or repetitions<1 or type(worker_timeout) is not int or worker_timeout<1:
        raise ValueError("Use positive repetitions and per-worker timeout.")
    if (len(options["row_budgets"])!=3 or len(set(options["row_budgets"]))!=3
            or any(type(n) is not int or n<1 for n in options["row_budgets"])
            or type(options["changed_budget"]) is not int or options["changed_budget"]<1
            or options["changed_budget"] in options["row_budgets"]
            or type(options["seed"]) is not int or not 0<=options["seed"]<2**32
            or type(options["cpu_threads"]) is not int or options["cpu_threads"]<1):
        raise ValueError("Use three distinct positive budgets, a new positive changed budget, uint32 seed and positive CPU threads.")
    options = dict(options)
    for name in ("checkpoint_path","dependency_manifest","dependency_root","gift_checkout","data_root","data_manifest","fixture_contract"):
        if options.get(name):
            options[name] = str(Path(options[name]).expanduser().absolute())
    code = _code_identity(options["source_sha"])
    root = Path(output_root).absolute()
    root.mkdir(parents=True,exist_ok=False)
    report = dict(scope=SCOPE,status="staging",options=options,code=code,repetitions=repetitions,
        worker_timeout_seconds=worker_timeout,workers=[],results=[],source_kind=None,
        arm_contract="native-FEV windows/common callable/common scorer; official GluonTS aggregation for every full output",
        crash_policy="SIGKILL child after durable cache commit and sink.append at exact canonical 40% prefix; output remains uncommitted",
        global97_qualified=False)
    _write(root/"report.json",report)
    try:
        stage = prepare_gift_workload(options,root)
        report.update(stage=stage,source_kind=stage["source_kind"],status="running",
            stable_combinations=3*stage["count"], stop_after=(2*3*stage["count"])//5,
            requested_interruption_fraction=.4, realized_interruption_fraction=((2*3*stage["count"])//5)/(3*stage["count"]))
        _write(root/"report.json",report)
        gc.collect()
        try:
            import pyarrow as pa
            pa.default_memory_pool().release_unused()
        except AttributeError:
            pass
        parity = {}
        for repetition in range(repetitions):
            order = ARMS[repetition%3:]+ARMS[:repetition%3]
            for arm in order:
                base = Path(f"repetition-{repetition}")/arm
                cache_paths = dict(regular=str(base/"cache"),crash=str(base/"crash-cache"))
                regular_specs = None
                cold = None
                for mode in (("regular","crash","restart","verify") if arm!="stock_fev" else ("regular","crash","restart")):
                    job_dir = root/base/"workers"/mode
                    job_dir.mkdir(parents=True)
                    job = dict(schema=1,root=str(root),options=options,repetition=repetition,arm=arm,mode=mode,
                        cache_paths=cache_paths,output_parent=str(base/"outputs"/mode),
                        report_path=str(base/"workers"/mode/"report.json"))
                    if mode=="verify":
                        job["original_specs"] = regular_specs
                    job_path,log_path = job_dir/"job.json",job_dir/"worker.log"
                    _write(job_path,job)
                    print("Starting",repetition,arm,mode,flush=True)
                    returncode,wall = _launch(job_path,log_path,worker_timeout)
                    receipt = json.loads((root/job["report_path"]).read_text()) if (root/job["report_path"]).exists() else None
                    report["workers"].append(dict(job=str(job_path.relative_to(root)),log=str(log_path.relative_to(root)),
                        returncode=returncode,wall_seconds=wall,receipt=receipt))
                    _write(root/"report.json",report)
                    if mode=="crash":
                        if returncode != -signal.SIGKILL or receipt is None or receipt.get("status")!="sigkill_armed":
                            raise AssertionError("Crash worker did not terminate with the recorded SIGKILL receipt.")
                        crash = receipt["crash_receipt"]
                        stop = (2*3*stage["count"])//5
                        if (crash["completed"],crash["forecast_calls"],crash["cache_hits"]) != (stop,stop,0):
                            raise AssertionError("Crash did not preserve exactly the cold 40% canonical prefix.")
                        if (root/job["output_parent"]/"crash"/COMMIT_MARKER).exists():
                            raise AssertionError("SIGKILL output was incorrectly committed.")
                        continue
                    if returncode!=0 or receipt is None or receipt.get("status")!="complete":
                        raise RuntimeError(f"Scenario worker failed: {arm}/{mode}; see {log_path}")
                    if mode=="regular":
                        regular_specs = receipt["original_specs"]
                        cold = receipt["results"]["cold"]
                        if _canonical(cold)!=_canonical(receipt["results"]["warm"]):
                            raise AssertionError("Warm output differs from clean output.")
                        model,rescore = receipt["results"]["model_change"],receipt["results"]["scorer_only"]
                        for key in ("rows","tensors","window_keys"):
                            if model["output_manifest"]["logical_digests"][key] != rescore["output_manifest"]["logical_digests"][key]:
                                raise AssertionError("Scorer-only update changed forecasts/keys.")
                        if model["output_manifest"]["logical_digests"]["scores"] == rescore["output_manifest"]["logical_digests"]["scores"]:
                            raise AssertionError("Scorer-only change did not change scored rows.")
                    for scenario,result in receipt["results"].items():
                        expected_scenario = "cold" if mode=="verify" or scenario=="restart" else scenario
                        canonical = _canonical(result)
                        if expected_scenario in parity and parity[expected_scenario]!=canonical:
                            raise AssertionError(f"Exact output/official metric parity failed: {arm}/{mode}/{scenario}")
                        parity.setdefault(expected_scenario,canonical)
                        report["results"].append(dict(repetition=repetition,arm=arm,scenario=scenario,mode=mode,
                            elapsed_seconds=result["elapsed_seconds"],aggregate_scoring_seconds=result["aggregate_scoring_seconds"],
                            counts=result["counts"],source_coverage=result["source_coverage"],selection=result["selection"],
                            logical_digests=result["output_manifest"]["logical_digests"],
                            output_scores=result["output_scores"],process_peak_rss=result["process_peak_rss"],
                            scenario_memory=result["scenario_memory"],scenario_memory_boundary=result["scenario_memory_boundary"]))
                    if mode=="restart":
                        report["results"].append(dict(repetition=repetition,arm=arm,scenario="interruption_total",mode=mode,
                            elapsed_seconds=crash["elapsed_seconds"]+receipt["results"]["restart"]["elapsed_seconds"],
                            counts=dict(forecast_calls=crash["forecast_calls"]+receipt["results"]["restart"]["counts"]["forecast_calls"],
                                cache_hits=crash["cache_hits"]+receipt["results"]["restart"]["counts"]["cache_hits"]),
                            timing_note="Measured work before SIGKILL plus resumed complete workflow; worker teardown/new-process setup/warmup excluded and separately recorded."))
                    _write(root/"report.json",report)
        medians = {arm:{scenario:statistics.median(item["elapsed_seconds"] for item in report["results"]
            if item["arm"]==arm and item["scenario"]==scenario and item["mode"]!="verify")
            for scenario in (*REGULAR,"restart","interruption_total")} for arm in ARMS}
        full_workload = []
        for repetition in range(repetitions):
            for arm in ARMS:
                measured = [item for item in report["results"] if item["repetition"]==repetition
                    and item["arm"]==arm and item["mode"]!="verify"
                    and item["scenario"] in (*REGULAR,"interruption_total")]
                if len(measured)!=5:
                    raise AssertionError("Full workload requires four regular scenarios and interruption plus restart.")
                workers = [item for item in report["workers"] if item["receipt"]["repetition"]==repetition
                    and item["receipt"]["arm"]==arm]
                full_workload.append(dict(repetition=repetition,arm=arm,
                    measured_workflow_seconds=sum(item["elapsed_seconds"] for item in measured),
                    inclusive_child_wall_seconds=sum(item["wall_seconds"] for item in workers),
                    source_setup_seconds=sum(item["receipt"].get("source_setup_seconds",0.) for item in workers),
                    model_setup_seconds=sum(item["receipt"].get("model_setup_seconds",0.) for item in workers),
                    synthetic_warmup_seconds=sum(w["seconds"] for item in workers for w in item["receipt"].get("warmups",[])),
                    includes_cpu_verification_in_child_wall=True))
        report["full_workload"] = dict(per_repetition=full_workload,
            median_measured_seconds={arm:statistics.median(item["measured_workflow_seconds"]
                for item in full_workload if item["arm"]==arm) for arm in ARMS},
            timing_boundary="Sum cold/warm/model_change/scorer_only plus pre-SIGKILL work and complete restart; excludes source/model setup, warmups, process startup/teardown and CPU verification. Inclusive child wall/setup/warmup totals are separate; shared source staging is recorded once in stage.")
        reports = [worker["receipt"] for worker in report["workers"]]
        report["accounting"] = dict(
            workflow_forecast_calls=sum(sum(item["counts"]["forecast_calls"] for item in worker.get("results",{}).values()) + worker.get("crash_receipt",{}).get("forecast_calls",0) for worker in reports),
            synthetic_warmup_forecast_calls=sum(sum(item["forecast_calls"] for item in worker.get("warmups",[])) for worker in reports),
            cached_forecast_reuses=sum(sum(item["counts"]["cache_hits"] for item in worker.get("results",{}).values()) for worker in reports),
            synthetic_warmup_seconds=sum(sum(item["seconds"] for item in worker.get("warmups",[])) for worker in reports),
            source_setup_seconds=sum(worker.get("source_setup_seconds",0.) for worker in reports),
            model_setup_seconds=sum(worker.get("model_setup_seconds",0.) for worker in reports),
            process_wall_seconds=sum(worker["wall_seconds"] for worker in report["workers"]))
        report.update(status="complete",median_seconds=medians,
            model_change_speedup_vs_fev=1-medians["toolkit"]["model_change"]/medians["stock_fev"]["model_change"],
            model_change_slowdown_vs_cache=medians["toolkit"]["model_change"]/medians["artifact_cache"]["model_change"]-1,
            clean_cpu_cache_replay_verified=True,all_exact_outputs_and_official_metrics_paired=True)
        _write(root/"report.json",report)
        return report
    except BaseException as error:
        report.update(status="failed",error=dict(type=type(error).__name__,message=str(error)))
        _write(root/"report.json",report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    run = commands.add_parser("run")
    run.add_argument("--backend",choices=("causilo","kumo","fixture"),default="causilo")
    for name in ("checkpoint-path","dependency-manifest","dependency-root","gift-checkout","data-root","data-revision","data-manifest","fixture-contract"):
        run.add_argument("--"+name)
    run.add_argument("--configuration",required=True)
    run.add_argument("--output-root",required=True,type=Path)
    run.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    run.add_argument("--seed",type=int,default=42)
    run.add_argument("--repetitions",type=int,default=5)
    run.add_argument("--source-sha",required=True)
    run.add_argument("--row-budgets",nargs=3,type=int,default=[4,8,16])
    run.add_argument("--changed-budget",type=int,default=24)
    run.add_argument("--max-context-rows",type=int,default=4096)
    run.add_argument("--cpu-threads",type=int,default=4)
    run.add_argument("--batch-series",type=int,default=8)
    run.add_argument("--worker-timeout",type=int,default=3600)
    worker = commands.add_parser("worker")
    worker.add_argument("--job",type=Path,required=True)
    worker.add_argument("--root-remap",type=Path)
    args = parser.parse_args()
    if args.command=="worker":
        run_gift_worker(json.loads(args.job.read_text()),root_override=args.root_remap)
    else:
        options = vars(args).copy()
        output,repetitions,timeout = options.pop("output_root"),options.pop("repetitions"),options.pop("worker_timeout")
        options.pop("command")
        if options["backend"]=="fixture" and not options["fixture_contract"]:
            parser.error("--backend fixture requires --fixture-contract")
        if not options["fixture_contract"] and any(not options.get(name) for name in
            ("checkpoint_path","dependency_manifest","dependency_root")):
            parser.error("Native model mode requires checkpoint and pinned dependency paths")
        run_gift_workload(options,output,repetitions=repetitions,worker_timeout=timeout)


if __name__=="__main__":
    main()
