"""Count the pinned official GIFT workload without materializing observations.

Run the CLI in a bounded remote CPU environment. It opens one verified GIFT
configuration at a time and streams processed entries and actual upstream test
pairs. Counts never reimplement the upstream cutoff/window formula. Temporary
SQLite metadata has an 8 MiB page cache and contains no target values/history.
This is workload sizing evidence, not a forecast correctness or speed result.
"""

import argparse
from contextlib import closing
import gc
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import os
import platform
import sqlite3
import subprocess
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd

from . import gift_replay
from .gift_sources import GiftWindowSource
from .official import GIFT_REVISION


SCOPE = "Official GIFT metadata census only; no forecasts or adoption qualification"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _feed(digest, value):
    digest.update(_json(value).encode())
    digest.update(b"\n")


def _file_sha(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def _missing(values):
    nan = infinity = 0
    for start in range(0, len(values), 65536):
        chunk = values[start:start+65536]
        nan += int(np.count_nonzero(np.isnan(chunk)))
        infinity += int(np.count_nonzero(np.isinf(chunk)))
    return nan, infinity


def _values(entry, label):
    values = np.asarray(entry["target"])
    _require(values.ndim == 1 and values.dtype == np.dtype("float32") and len(values) > 0,
             f"{label} must contain nonempty processed univariate float32 targets.")
    _require(isinstance(entry["start"], pd.Period), f"{label} requires a processed Period start.")
    return values


def census_source(source, *, scan_missing=False, scratch_dir=None):
    """Count one GiftWindowSource, retaining only bounded disk-backed metadata.

    Missing scans, when enabled, visit original source targets once plus short
    forecast labels. Histories are NEVER rescanned for missing values, and no
    toolkit Observation/Window objects or timestamp arrays are constructed.
    """
    started = perf_counter()
    _require(isinstance(source, GiftWindowSource), "Supply a GiftWindowSource.")
    horizon, windows_per_series = source.dataset.prediction_length, source.dataset.windows
    _require(type(horizon) is int and horizon > 0 and type(windows_per_series) is int and windows_per_series > 0,
             "Official horizon and window count must be positive integers.")
    expected_frequency = pd.Period("2000-01-01",freq=source.dataset.freq).freq
    if scratch_dir is not None:
        Path(scratch_dir).mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gift-census-",dir=scratch_dir) as temporary, \
            closing(sqlite3.connect(Path(temporary) / "census.sqlite")) as index:
        index.execute("PRAGMA cache_size=-8192")
        index.execute("PRAGMA temp_store=FILE")
        index.execute("PRAGMA mmap_size=0")
        index.execute("""CREATE TABLE series (
            series_id TEXT PRIMARY KEY, length INTEGER, start INTEGER, stop INTEGER,
            frequency TEXT, nan_count INTEGER, inf_count INTEGER, observed_windows INTEGER DEFAULT 0
        ) WITHOUT ROWID""")
        index.execute("""CREATE TABLE windows (
            series_id TEXT, origin INTEGER, start INTEGER, history_length INTEGER,
            label_start INTEGER, horizon INTEGER, nan_count INTEGER, inf_count INTEGER,
            PRIMARY KEY (series_id, origin)
        ) WITHOUT ROWID""")
        for entry in source.dataset.gluonts_dataset:
            values = _values(entry,"Processed source")
            start = entry["start"]
            _require(start.freq == expected_frequency, "Source Period frequency differs from the declared dataset frequency.")
            identity = str(entry["item_id"])
            _require(bool(identity), "Processed series ID is empty.")
            missing, invalid = _missing(values) if scan_missing else (None,None)
            try:
                index.execute("INSERT INTO series (series_id,length,start,stop,frequency,nan_count,inf_count) VALUES (?,?,?,?,?,?,?)",
                    (identity,len(values),int(start.ordinal),int((start+len(values)).ordinal),start.freqstr,missing,invalid))
            except sqlite3.IntegrityError as error:
                raise ValueError("Processed expanded series IDs must be unique.") from error
            del entry,values,start
        raw = index.execute("SELECT COUNT(*),SUM(length),MIN(length),MAX(length),SUM(nan_count),SUM(inf_count) FROM series").fetchone()
        _require(raw[0] > 0, "Official configuration contains no processed source series.")
        # Iterate TestData directly: one upstream (history,label) pair at a time.
        # No independent label/history iterators or Observation expansion needed.
        for history,label in source.dataset.test_data:
            values = _values(history,"Official history")
            targets = _values(label,"Official label")
            identity = str(history["item_id"])
            start,label_start = history["start"],label["start"]
            _require(identity == str(label["item_id"]), "Official history and label identities differ.")
            _require(len(targets) == horizon and start+len(values) == label_start,
                     "Official labels must immediately follow the full history with the declared horizon.")
            row = index.execute("SELECT start,stop,frequency FROM series WHERE series_id=?",(identity,)).fetchone()
            _require(row is not None, "Official test pair is absent from the processed source IDs.")
            _require(start.freqstr == label_start.freqstr == row[2]
                     and int(start.ordinal) >= row[0] and int((label_start+len(targets)).ordinal) <= row[1],
                     "Official window coordinates lie outside the processed source.")
            origin = int((start+len(values)-1).ordinal)
            missing,invalid = _missing(targets) if scan_missing else (None,None)
            try:
                index.execute("INSERT INTO windows VALUES (?,?,?,?,?,?,?,?)",
                    (identity,origin,int(start.ordinal),len(values),int(label_start.ordinal),len(targets),missing,invalid))
            except sqlite3.IntegrityError as error:
                raise ValueError("Duplicate official series/origin window.") from error
            index.execute("UPDATE series SET observed_windows=observed_windows+1 WHERE series_id=?",(identity,))
            del history,label,values,targets,start,label_start
        wrong = index.execute("SELECT COUNT(*) FROM series WHERE observed_windows!=?",(windows_per_series,)).fetchone()[0]
        _require(wrong == 0, "Official windows per processed series differ from the declared count.")
        observed = index.execute("SELECT COUNT(*),SUM(history_length),MIN(history_length),MAX(history_length),"
            "SUM(horizon),SUM(nan_count),SUM(inf_count) FROM windows").fetchone()
        _require(observed[0] == raw[0]*windows_per_series, "Official total window count differs from processed series coverage.")
        series_digest,window_digest = sha256(),sha256()
        for record in index.execute("SELECT series_id,length,start,stop,frequency FROM series ORDER BY series_id"):
            _feed(series_digest,list(record))
        for record in index.execute("SELECT series_id,origin,start,history_length,label_start,horizon "
                                    "FROM windows ORDER BY series_id,origin"):
            _feed(window_digest,list(record))
        provenance = source.provenance
        result = dict(configuration=source.configuration,frequency=str(source.dataset.freq),
            horizon=horizon,official_windows_per_processed_series=windows_per_series,
            processed_series=raw[0],processed_target_observations=raw[1],
            processed_series_length_min=raw[2],processed_series_length_max=raw[3],
            expected_windows=raw[0]*windows_per_series,windows=observed[0],
            history_observations=observed[1],history_length_min=observed[2],history_length_max=observed[3],
            history_length_mean=observed[1]/observed[0],target_positions=observed[4],
            processed_missing_targets=raw[4],processed_infinite_targets=raw[5],
            forecast_missing_targets=observed[5],forecast_infinite_targets=observed[6],
            history_missing_targets=None,
            missing_scan_policy="chunked processed source targets once plus labels; histories not rescanned" if scan_missing else "not scanned",
            processed_series_metadata_sha256=series_digest.hexdigest(),
            official_window_metadata_sha256=window_digest.hexdigest(),
            source_identity=provenance,source_identity_sha256=sha256(_json(provenance).encode()).hexdigest(),
            sqlite_cache_KiB=8192,elapsed_seconds=perf_counter()-started)
    return result


def _write(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",dir=path.parent,prefix=".census-",delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(json.dumps(report,indent=2,allow_nan=False)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(pending,path)
            descriptor = os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            pending.unlink(missing_ok=True)


def _totals(report, *, final=False):
    results = report["results"]
    offset = 0
    for result in results:
        result["manifest_window_offset"] = offset
        result["manifest_window_stop"] = offset+result["windows"]
        result["canonical_window_offset"] = result["canonical_window_stop"] = None
        offset += result["windows"]
    if final:
        canonical_offset = 0
        for result in sorted(results,key=lambda value:value["configuration"]):
            result["canonical_window_offset"] = canonical_offset
            result["canonical_window_stop"] = canonical_offset+result["windows"]
            canonical_offset += result["windows"]
    report.update(configurations_completed=len(results),totals=dict(windows=offset,
        three_profile_combinations=3*offset,history_observations=sum(r["history_observations"] for r in results),
        target_positions=sum(r["target_positions"] for r in results),
        processed_series_across_configurations=sum(r["processed_series"] for r in results),
        processed_target_observations_across_configurations=sum(r["processed_target_observations"] for r in results),
        maximum_history_length=max((r["history_length_max"] for r in results),default=None),
        maximum_horizon=max((r["horizon"] for r in results),default=None)))


def run_census(gift_checkout, data_root, data_revision, data_manifest, output, *,
               configurations=None, scan_missing=False, scratch_dir=None, toolkit_commit=None):
    """Run a sequential verified census, atomically preserving partial progress."""
    started = perf_counter()
    official,manifest_digest = gift_replay.manifest(Path(gift_checkout))
    if configurations is None:
        selected = official
    else:
        _require(len(set(configurations)) == len(configurations) and set(configurations) <= set(official),
                 "Requested configurations must be distinct members of the official manifest.")
        selected = [name for name in official if name in configurations]
    _require(bool(selected), "Select at least one official configuration.")
    _require(version("gluonts") == "0.15.1", "The census requires the official GluonTS 0.15.1 splitter.")
    if toolkit_commit is None:
        try:
            toolkit_commit = subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],
                                                       text=True,stderr=subprocess.PIPE).strip()
        except subprocess.CalledProcessError as error:
            raise ValueError("Pass --toolkit-commit when running from a source snapshot without Git metadata.") from error
    _require(isinstance(toolkit_commit,str) and len(toolkit_commit) == 40
             and all(c in "0123456789abcdef" for c in toolkit_commit), "Use the full toolkit commit SHA.")
    identity = dict(gift_revision=GIFT_REVISION,gift_manifest_sha256=manifest_digest,
                    data_revision=data_revision,verified_data_manifest_sha256=_file_sha(data_manifest))
    report = dict(schema=1,scope=SCOPE,status="running",gift_revision=GIFT_REVISION,
        gift_manifest_sha256=manifest_digest,data_revision=data_revision,
        verified_data_manifest_sha256=identity["verified_data_manifest_sha256"],gift_data_source_sha256=None,
        toolkit_commit=toolkit_commit,census_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        dependency_versions={name:version(name) for name in ("numpy","pandas","gluonts","datasets","pyarrow")},
        host=platform.node(),configuration_manifest=official,requested_configurations=selected,
        configurations_expected=97,configurations_completed=0,full97_complete=False,
        prefix_scope="requested configurations only; canonical configuration order offsets are null until selection completes",
        prefix_orders=dict(manifest="official CSV requested order",canonical="configuration lexical/BINARY order; per-configuration canonical window ranks come from the window manifest"),
        scan_missing=bool(scan_missing),results=[],forecast_calls=0,goal_completion_claimed=False)
    _totals(report)
    _write(output,report)
    active = None
    try:
        for configuration in selected:
            active = configuration
            source = GiftWindowSource.from_pinned(gift_checkout,data_root,configuration,data_revision,data_manifest)
            try:
                binding = source.provenance
                _require(all(binding.get(key) == value for key,value in identity.items()),
                         "Pinned source identity differs from the census snapshot.")
                code_sha = binding.get("source_code_sha256")
                _require(isinstance(code_sha,str) and len(code_sha) == 64
                         and all(c in "0123456789abcdef" for c in code_sha), "Pinned loader source hash is missing.")
                if report["gift_data_source_sha256"] is None:
                    report["gift_data_source_sha256"] = code_sha
                _require(report["gift_data_source_sha256"] == code_sha,
                         "Pinned GIFT loader source differs between configurations.")
                result = census_source(source,scan_missing=scan_missing,scratch_dir=scratch_dir)
            finally:
                del source
                gc.collect()
            report["results"].append(result)
            _totals(report)
            report["elapsed_seconds"] = perf_counter()-started
            _write(output,report)
        _totals(report,final=True)
        report.update(status="complete",full97_complete=len(selected)==97 and set(selected)==set(official),
                      elapsed_seconds=perf_counter()-started)
        _write(output,report)
    except BaseException as error:
        report.update(status="failed",failed_configuration=active,
                      error_type=type(error).__name__,error=str(error),elapsed_seconds=perf_counter()-started)
        _write(output,report)
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gift-checkout",type=Path,required=True)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--data-revision",required=True)
    parser.add_argument("--data-manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--configuration",action="append")
    parser.add_argument("--scan-missing",action="store_true")
    parser.add_argument("--scratch-dir",type=Path)
    parser.add_argument("--toolkit-commit")
    args = parser.parse_args()
    run_census(args.gift_checkout,args.data_root,args.data_revision,args.data_manifest,args.output,
        configurations=args.configuration,scan_missing=args.scan_missing,scratch_dir=args.scratch_dir,
        toolkit_commit=args.toolkit_commit)


if __name__ == "__main__":
    main()
