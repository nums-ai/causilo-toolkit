"""Pinned target-only GIFT sources, native FEV staging and frozen-output scoring.

Source datasets are injected or loaded from a verified original Arrow snapshot.
Export buffers at most batch_series converted series; FEV's native Arrow dataset
and cutoff slicing still have their own memory costs. No history window corpus,
provider runtime, model download or inference is created by this module.
"""

from dataclasses import asdict
from hashlib import sha256
from importlib import util
from importlib.metadata import version
from itertools import zip_longest
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import uuid

import numpy as np
import pandas as pd

from . import gift_replay
from .fev_workflow import WindowCoverage, iter_fev_windows
from .model_workload import _safe, forecast_id
from .official import GIFT_REVISION, official_metrics, windows_from_test_data
from .replay import ForecastSpec
from .streaming_sink import CommittedForecastReader
from .window_manifest import SQLiteWindowManifest


_DECILES = tuple(i / 10 for i in range(1, 10))


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_parent(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _load_verified_module(path, source_bytes):
    name = "_tfm_verified_gift_data_" + uuid.uuid4().hex
    specification = util.spec_from_file_location(name, path)
    if specification is None or specification.loader is None:
        raise ValueError("Cannot load the verified upstream GIFT data module.")
    module = util.module_from_spec(specification)
    sys.modules[name] = module
    try:
        # Compile the exact verified Git bytes; do not execute a stale .pyc.
        exec(compile(source_bytes, str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


class GiftWindowSource:
    """One regular, processed, univariate GIFT configuration.

    Injected datasets must expose re-iterable gluonts_dataset, test_data, freq,
    prediction_length and windows. Multivariate expansion belongs to upstream;
    entries must already have unique expanded IDs and one-dimensional float32
    targets. Covariates are explicitly excluded from all three arms. No fallback
    from native FEV is selected silently. export_fev performs preparation and
    native Task preloading; call it before measured factory invocations.
    """

    def __init__(self, dataset, configuration, provenance):
        if not isinstance(configuration, str) or not configuration:
            raise ValueError("A nonempty configuration is required.")
        if not isinstance(provenance, dict):
            raise ValueError("Source provenance must be a JSON dictionary.")
        self._provenance_json = _json(provenance)
        if any(type(getattr(dataset, name)) is not int or getattr(dataset, name) < 1
               for name in ("prediction_length", "windows")):
            raise ValueError("Dataset horizon and window count must be positive integers.")
        self.dataset, self.configuration = dataset, configuration
        self.native_coverage = WindowCoverage()
        self.fev_export = None
        self._task = None

    @property
    def provenance(self):
        """Immutable raw-source identity, returned as an independent JSON copy."""
        return json.loads(self._provenance_json)

    @classmethod
    def from_pinned(cls, gift_checkout, data_root, configuration, data_revision, data_manifest):
        checkout, root, staged = Path(gift_checkout), Path(data_root), Path(data_manifest)
        configurations, manifest_digest = gift_replay.manifest(checkout)
        if configuration not in configurations:
            raise ValueError("Configuration is absent from the pinned 97-configuration manifest.")
        source = gift_replay.source_name(configuration, gift_replay.source_names(root))
        selected = gift_replay.dataset_identity(root / source)
        records = [dict(record, path=source + "/" + record["path"]) for record in selected["files"]]
        observed = dict(files=records, manifest_sha256=sha256(json.dumps(records, sort_keys=True).encode()).hexdigest())
        staged_sha = gift_replay.verify_data_manifest(staged, observed, revision=data_revision,
            configurations=[configuration], manifest_digest=manifest_digest, sources=[source])
        module_path = checkout / "src/gift_eval/data.py"
        committed = subprocess.check_output(["git", "-C", str(checkout), "show",
            GIFT_REVISION + ":src/gift_eval/data.py"])
        if module_path.read_bytes() != committed:
            raise ValueError("Upstream data.py differs from its verified Git bytes.")
        module = _load_verified_module(module_path, committed)
        variable = "TFM_ROLLING_GIFT_" + uuid.uuid4().hex.upper()
        previous = os.environ.get(variable)
        os.environ[variable] = str(root)
        try:
            dataset = module.Dataset(source, term=configuration.rsplit("/", 1)[-1],
                                     to_univariate=False, storage_env_var=variable)
            expanded = dataset.target_dim > 1
            if expanded:
                dataset = module.Dataset(source, term=configuration.rsplit("/", 1)[-1],
                                         to_univariate=True, storage_env_var=variable)
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous
        provenance = dict(gift_revision=GIFT_REVISION, gift_manifest_sha256=manifest_digest,
            source_code_sha256=sha256(committed).hexdigest(), dataset="Salesforce/GiftEval", data_revision=data_revision,
            verified_data_manifest_sha256=staged_sha, selected_source=source,
            selected_files=records, selected_files_sha256=observed["manifest_sha256"],
            configuration=configuration, upstream_to_univariate=expanded,
            input_policy="processed univariate float32 target only; covariates excluded; lossless float64 FEV widening")
        return cls(dataset, configuration, provenance)

    def official_windows(self):
        return windows_from_test_data(self.configuration, self.dataset.test_data)

    def export_fev(self, parquet_path, batch_series=8):
        """Atomically stage a new Parquet file and preload FEV 0.10.0.

        Timestamp arrays use Period starts, including anchored month/quarter/week
        frequencies. Targets retain float32 values and NaNs widened to float64.
        A complete file can remain if FEV subsequently rejects its task format;
        failures never publish a partial Parquet file or overwrite an old file.
        """
        if type(batch_series) is not int or batch_series < 1:
            raise ValueError("batch_series must be positive.")
        path = Path(parquet_path).absolute()
        if path.exists():
            raise FileExistsError(path)
        if version("fev") != "0.10.0":
            raise RuntimeError("Native source requires fev==0.10.0.")
        import pyarrow as pa
        import pyarrow.parquet as pq
        import fev
        self._task, self.fev_export = None, None
        self.native_coverage = WindowCoverage()
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=".gift-fev-", suffix=".parquet", dir=path.parent)
        os.close(descriptor)
        temporary = Path(name)
        writer = None
        batch = []
        count = maximum = 0
        identifiers = set()
        schema = pa.schema([("id", pa.string()), ("timestamp", pa.list_(pa.timestamp("ns"))),
                            ("target", pa.list_(pa.float64()))])
        try:
            writer = pq.ParquetWriter(temporary, schema, compression="zstd", use_dictionary=True)
            for entry in self.dataset.gluonts_dataset:
                values = np.asarray(entry["target"])
                start = entry["start"]
                if values.ndim != 1 or values.dtype != np.dtype("float32") or not len(values) or not isinstance(start, pd.Period):
                    raise ValueError("Export requires nonempty processed univariate float32 targets and Period starts.")
                identity = str(entry["item_id"])
                if identity in identifiers:
                    raise ValueError("Expanded series IDs must be unique.")
                identifiers.add(identity)
                timestamps = pd.period_range(start, periods=len(values), freq=self.dataset.freq).to_timestamp()
                offsets = pa.array([0, len(values)], type=pa.int32())
                table = pa.Table.from_arrays([pa.array([identity]),
                    pa.ListArray.from_arrays(offsets, pa.array(timestamps.to_numpy(dtype="datetime64[ns]"), type=pa.timestamp("ns"))),
                    pa.ListArray.from_arrays(offsets, pa.array(values.astype(np.float64), type=pa.float64()))], schema=schema)
                batch.append(table)
                maximum = max(maximum, len(batch))
                count += 1
                if len(batch) == batch_series:
                    writer.write_table(pa.concat_tables(batch), row_group_size=batch_series)
                    batch.clear()
                del entry, values, table, timestamps
            if not count:
                raise ValueError("Cannot export an empty source.")
            if batch:
                writer.write_table(pa.concat_tables(batch), row_group_size=batch_series)
                batch.clear()
            writer.close()
            writer = None
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            os.link(temporary, path)
            temporary.unlink()
            _fsync_parent(path.parent)
        finally:
            try:
                if writer is not None:
                    writer.close()
            finally:
                batch.clear()
                temporary.unlink(missing_ok=True)
        task = fev.Task(dataset_path=str(path), task_name="gift/" + self.configuration,
            horizon=self.dataset.prediction_length, num_windows=self.dataset.windows,
            initial_cutoff=-self.dataset.prediction_length * self.dataset.windows,
            window_step_size=self.dataset.prediction_length, min_context_length=1)
        task.load_full_dataset(num_proc=1)
        self._task = task
        self.fev_export = dict(path=str(path), sha256=_sha(path), series=count, batch_series=batch_series,
            maximum_buffered_series=maximum, frequency=str(self.dataset.freq),
            timestamp_policy="Period start timestamps", target_policy="float32 widened losslessly to float64; NaNs preserved",
            source_provenance_sha256=sha256(_json(self.provenance).encode()).hexdigest(), fev_version=version("fev"))
        return dict(self.fev_export)

    def native_fev_windows(self):
        """New native iterator; native_coverage describes this latest iterator."""
        if self._task is None:
            raise RuntimeError("Call export_fev to stage and preload the native FEV task first.")
        self.native_coverage = WindowCoverage()
        return iter_fev_windows(self.configuration, self._task, frequency=self.dataset.freq,
                               coverage=self.native_coverage, aligned_rows=True)


def score_gift_output(source, output_dir, specifications, window_manifest_path, *, verify_files=True):
    """Score a full committed configuration in upstream order, never by sink order.

    Source histories remain NumPy arrays; no Observation corpus is constructed.
    The compact manifest checks source order, history length, forecast coordinates
    and exact labels/populations. Historical content is bound by pinned source
    provenance and execution-time manifest.validate; it is not rehashed here.
    verify_files=False is reserved for the just-finished trusted writer path.
    Partial selections must be scored after a full restart, not as full coverage.
    Manifest provenance must equal source.provenance, or bind it under the
    source_identity key when the caller adds workload annotations.
    """
    from gluonts.model.forecast import QuantileForecast
    specifications = sorted(specifications, key=forecast_id)
    if not specifications or len({forecast_id(spec) for spec in specifications}) != len(specifications):
        raise ValueError("Supply distinct forecast specifications.")
    results = []
    populations = None
    with SQLiteWindowManifest(window_manifest_path) as manifest, CommittedForecastReader(output_dir, verify_files=verify_files) as reader:
        binding = manifest.metadata["provenance"]
        if binding != source.provenance and binding.get("source_identity") != source.provenance:
            raise ValueError("Window manifest provenance does not bind this source identity.")
        if reader.manifest["counts"]["windows"] != manifest.count * len(specifications):
            raise ValueError("Committed output does not cover the full requested configuration/specification population.")
        for spec in specifications:
            if not isinstance(spec, ForecastSpec):
                raise TypeError("Specifications must be ForecastSpec objects.")
            counters = dict(windows=0, valid_targets=0, missing_targets=0)
            settings = json.loads(spec.settings_json)
            median_declared = isinstance(settings, dict) and settings.get("point_statistic") in ("median", "native median")
            test_data = source.dataset.test_data
            missing = object()
            def forecasts():
                for index, (history, label, record) in enumerate(zip_longest(
                        test_data.input, test_data.label, manifest.iter_records(keyorder=False), fillvalue=missing)):
                    if history is missing or label is missing or record is missing:
                        raise ValueError("Upstream and manifest source-order window counts differ.")
                    past, targets = np.asarray(history["target"]), np.asarray(label["target"])
                    if past.ndim != 1 or targets.ndim != 1 or not len(past) or not len(targets):
                        raise ValueError("Official scoring requires nonempty univariate upstream windows.")
                    origin = int((history["start"] + len(past) - 1).ordinal)
                    key = (source.configuration, str(history["item_id"]), "target", origin)
                    timestamps = tuple(int((label["start"] + t).ordinal) for t in range(len(targets)))
                    values = tuple(None if np.isnan(value) else float(value) for value in targets)
                    valid = sum(value is not None for value in values)
                    target_digest = sha256(_json(values).encode()).hexdigest()
                    if (history["start"] + len(past) != label["start"]
                            or str(history["item_id"]) != str(label["item_id"])
                            or key != tuple(record[name] for name in ("configuration", "series_id", "target", "origin"))
                            or record["source_index"] != index or timestamps != record["timestamps"]
                            or record["history_length"] != len(past) or record["known_future_length"] != 0
                            or record["horizon"] != len(targets) or record["targets_digest"] != target_digest
                            or record["valid_targets"] != valid or record["missing_targets"] != len(values)-valid):
                        raise ValueError("Upstream keys/timestamps/targets/populations differ from the window manifest.")
                    prediction = reader.get(spec, key, len(targets))
                    if prediction is None:
                        raise KeyError(f"Missing committed forecast; inference is forbidden: {key}")
                    if tuple(level for level, _ in prediction.quantiles) != _DECILES:
                        raise ValueError("Official scoring requires exactly nine frozen decile forecasts.")
                    if median_declared and prediction.point != dict(prediction.quantiles)[.5]:
                        raise ValueError("Declared native median differs from point forecast.")
                    counters["windows"] += 1
                    counters["valid_targets"] += valid
                    counters["missing_targets"] += len(values)-valid
                    yield QuantileForecast(forecast_arrays=np.asarray([prediction.point] + [values for _, values in prediction.quantiles]),
                        forecast_keys=["mean"] + [str(level) for level, _ in prediction.quantiles],
                        start_date=label["start"], item_id=str(history["item_id"]))
            iterator = forecasts()
            try:
                scores = official_metrics(test_data, iterator, frequency=source.dataset.freq)
                # GluonTS zip may stop on its own input before resuming the final
                # forecast yield. Resume once to detect missing/extra manifest rows.
                if next(iterator, missing) is not missing:
                    raise ValueError("Frozen forecasts outlast the evaluator population.")
            finally:
                iterator.close()
            if counters["windows"] != manifest.count:
                raise ValueError("Official scoring population is incomplete.")
            if populations is None:
                populations = dict(counters)
            elif counters != populations:
                raise ValueError("Scoring populations differ between specifications.")
            results.append(dict(forecast_id=forecast_id(spec), spec=asdict(spec),
                metrics={name:float(scores[name].iloc[0]) for name in scores.columns}, **counters))
        counts = reader.manifest["counts"]
        if (counts["target_valid"] != populations["valid_targets"] * len(specifications)
                or counts["target_null"] != populations["missing_targets"] * len(specifications)):
            raise ValueError("Committed output and source target populations differ.")
        return _safe(dict(scope="official frozen-output GIFT scoring; model coverage/adoption gates separate",
            mode="CPU-only GluonTS evaluation; zero provider inference", forecast_calls=0,
            configuration=source.configuration, source_identity=source.provenance,
            window_manifest_sha256=manifest.fingerprint(), output_logical_digests=reader.manifest["logical_digests"],
            populations=populations, results=results, gluonts_version=version("gluonts"),
            physical_output_files_verified=verify_files))
