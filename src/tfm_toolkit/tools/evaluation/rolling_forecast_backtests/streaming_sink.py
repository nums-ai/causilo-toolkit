"""Bounded, durable logical forecast outputs with a final commit marker.

Arrow is optional and imported only when opening a sink/reader. Rows, scores and
Parquet footer metadata are bounded by batches and rotating parts; the caller's
one Window/Forecast remains caller-owned. An 8 MiB SQLite index rejects duplicate
forecast-window identities and supplies typed, append-order-independent digest
ordering. No history or complete forecast tensor collection is retained in memory.
"""

from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
import json
from itertools import chain
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from .model_workload import _safe, forecast_id
from .replay import Forecast, ForecastSpec, Window


COMMIT_MARKER = "COMMITTED"
FORMAT = "tfm-rolling-output-v2"
_PART_BATCHES = 128
_KEY_COLUMNS = "forecast_id, configuration, series_id, target, origin"


def _arrow():
    import pyarrow as pa
    import pyarrow.parquet as pq
    return pa, pq


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _scalar(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__} as a logical forecast value.")


def _value_digest(value):
    digest = sha256()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False, default=_scalar)
    for chunk in encoder.iterencode(value):
        digest.update(chunk.encode())
    return digest.hexdigest()


def _record(digest, value):
    encoded = _json(value).encode()
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)


def _file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fsync(path, *, directory=False):
    descriptor = os.open(path, os.O_RDONLY | (os.O_DIRECTORY if directory else 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _schemas(pa):
    base = [pa.field("backend", pa.string(), nullable=False),
            pa.field("forecast_id", pa.string(), nullable=False),
            pa.field("configuration", pa.string(), nullable=False),
            pa.field("series_id", pa.string(), nullable=False),
            pa.field("target", pa.string(), nullable=False),
            pa.field("origin", pa.int64(), nullable=False)]
    return dict(rows=pa.schema(base + [pa.field("timestamp", pa.int64(), nullable=False),
        pa.field("quantile", pa.float64()), pa.field("prediction", pa.float64(), nullable=False),
        pa.field("actual", pa.float64())]),
        scores=pa.schema(base + [pa.field("metrics", pa.string(), nullable=False)]))


class StreamingOutputSink:
    """Create one exclusively owned private destination and append one window.

    ``finish()`` flushes and fsyncs all files before atomically installing the
    JSON ``COMMITTED`` manifest. Normal context exit finishes automatically;
    exceptional exit or ``abort()`` leaves no marker. Once committed the sink is
    immutable. Any append/finish failure aborts the unfinished sink permanently.

    Logical numeric row fields use the declared float64/int64 Arrow types.
    Score ``metrics`` stores canonical JSON; readers decode it to the public
    score dictionary, using the workload's explicit nonfinite JSON policy.
    Forecast quantile selection belongs to the caller's evaluation protocol.
    """

    def __init__(self, destination, *, batch_rows=2048):
        if type(batch_rows) is not int or batch_rows < 1:
            raise ValueError("batch_rows must be a positive integer.")
        self._pa, self._pq = _arrow()
        self.destination = Path(destination).absolute()
        # Exclusive creation happens before opening any file in the directory.
        self.destination.mkdir(mode=0o700, parents=False, exist_ok=False)
        self.batch_rows = batch_rows
        self._schemas = _schemas(self._pa)
        self._buffers = {"rows": [], "scores": []}
        self._writers = {"rows": None, "scores": None}
        self._parts = {"rows": 0, "scores": 0}
        self._groups = {"rows": 0, "scores": 0}
        self._max_buffered = {"rows": 0, "scores": 0}
        self._state, self._manifest, self._index = "open", None, None
        try:
            self._index = sqlite3.connect(self.destination / "index.sqlite")
            self._index.execute("PRAGMA cache_size=-8192")
            self._index.execute("PRAGMA temp_store=FILE")
            self._index.execute("PRAGMA mmap_size=0")
            self._index.execute("PRAGMA journal_mode=DELETE")
            self._index.execute("PRAGMA synchronous=FULL")
            self._index.execute("""CREATE TABLE windows (
                forecast_id TEXT NOT NULL, configuration TEXT NOT NULL,
                series_id TEXT NOT NULL, target TEXT NOT NULL, origin INTEGER NOT NULL,
                rows_digest TEXT, scores_digest TEXT, tensors_digest TEXT,
                row_count INTEGER, horizon INTEGER, target_nulls INTEGER,
                tensor_json TEXT NOT NULL,
                PRIMARY KEY (forecast_id, configuration, series_id, target, origin)
            ) WITHOUT ROWID""")
            self._index.execute("PRAGMA user_version=2")
        except BaseException:
            self.abort()
            raise

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None and self._state == "open":
            self.finish()
        elif kind is not None:
            self.abort()
        return False

    def _require_open(self):
        if self._state != "open":
            raise RuntimeError(f"Output sink is {self._state}.")

    def _writer(self, table):
        if self._writers[table] is None:
            directory = self.destination / table
            directory.mkdir(mode=0o700, exist_ok=True)
            path = directory / f"part-{self._parts[table]:06d}.parquet"
            self._writers[table] = self._pq.ParquetWriter(path, self._schemas[table],
                compression="zstd", use_dictionary=True)
            self._parts[table] += 1
            self._groups[table] = 0
        return self._writers[table]

    def _close_writer(self, table):
        writer = self._writers[table]
        if writer is not None:
            writer.close()
            self._writers[table] = None

    def _flush(self, table):
        buffer = self._buffers[table]
        if not buffer:
            return
        values = self._pa.Table.from_pylist(buffer, schema=self._schemas[table])
        self._writer(table).write_table(values, row_group_size=self.batch_rows)
        buffer.clear()
        self._groups[table] += 1
        if self._groups[table] >= _PART_BATCHES:
            self._close_writer(table)

    def _append_row(self, table, value):
        self._buffers[table].append(value)
        self._max_buffered[table] = max(self._max_buffered[table], len(self._buffers[table]))
        if len(self._buffers[table]) >= self.batch_rows:
            self._flush(table)

    def append(self, window, spec, prediction, metrics):
        self._require_open()
        try:
            if not isinstance(window, Window) or not isinstance(spec, ForecastSpec) or not isinstance(prediction, Forecast):
                raise TypeError("Supply Window, ForecastSpec and Forecast values.")
            window.__post_init__()
            prediction.validate(len(window.inputs.timestamps))
            if not isinstance(metrics, Mapping):
                raise TypeError("Metrics must be a mapping.")
            x = window.inputs
            if any(type(value) is not int or not -(1 << 63) <= value < (1 << 63)
                   for value in chain((x.origin,), x.timestamps)):
                raise ValueError("Origin and timestamps must fit signed int64.")
            identity = forecast_id(spec)
            key = (identity, *x.key)
            safe_metrics = _safe(dict(metrics))
            metrics_json = _json(safe_metrics)
            base = dict(backend=spec.backend, forecast_id=identity, configuration=x.configuration,
                        series_id=x.series_id, target=x.target, origin=x.origin)
            score = dict(base, metrics=safe_metrics)
            score_digest = _value_digest(score)
            tensor_json = json.dumps(dict(forecast_id=identity, window_key=x.key,
                forecast=dict(point=prediction.point, quantiles=prediction.quantiles)),
                sort_keys=True, separators=(",", ":"), allow_nan=False, default=_scalar)
            tensor_digest = sha256(tensor_json.encode()).hexdigest()
            try:
                self._index.execute(f"INSERT INTO windows ({_KEY_COLUMNS}, tensor_json) VALUES (?, ?, ?, ?, ?, ?)",
                                    (*key, tensor_json))
            except sqlite3.IntegrityError as error:
                raise ValueError(f"Duplicate forecast window: {key}") from error
            row_digest = sha256(b"[")
            count = 0
            for i, timestamp in enumerate(x.timestamps):
                for level, values in ((None, prediction.point), *prediction.quantiles):
                    row = dict(base, timestamp=timestamp, quantile=None if level is None else float(level),
                               prediction=float(values[i]), actual=None if window.targets[i] is None else float(window.targets[i]))
                    if count:
                        row_digest.update(b",")
                    row_digest.update(_json(row).encode())
                    count += 1
                    self._append_row("rows", row)
            row_digest.update(b"]")
            self._append_row("scores", dict(base, metrics=metrics_json))
            self._index.execute(f"""UPDATE windows SET rows_digest=?, scores_digest=?, tensors_digest=?,
                row_count=?, horizon=?, target_nulls=? WHERE
                forecast_id=? AND configuration=? AND series_id=? AND target=? AND origin=?""",
                (row_digest.hexdigest(), score_digest, tensor_digest, count, len(x.timestamps),
                 sum(value is None for value in window.targets), *key))
        except BaseException:
            self.abort()
            raise

    def abort(self):
        if self._state == "committed":
            return
        self._state = "aborted"
        for table in self._writers:
            try:
                self._close_writer(table)
            except BaseException:
                pass
            finally:
                self._writers[table] = None
            self._buffers[table].clear()
        if self._index is not None:
            try:
                self._index.rollback()
                self._index.close()
            except BaseException:
                pass
            self._index = None
        (self.destination / COMMIT_MARKER).unlink(missing_ok=True)
        for path in self.destination.glob(".pending-*"):
            path.unlink(missing_ok=True)

    def _logical_summary(self):
        digests = {name: sha256() for name in ("rows", "scores", "tensors", "window_keys")}
        windows = rows = horizon = null_targets = null_actuals = 0
        for record in self._index.execute(f"SELECT {_KEY_COLUMNS}, rows_digest, scores_digest, tensors_digest, "
                f"row_count, horizon, target_nulls FROM windows ORDER BY {_KEY_COLUMNS}"):
            key = list(record[:5])
            for name, value in zip(("rows", "scores", "tensors"), record[5:8]):
                _record(digests[name], [key, value])
            _record(digests["window_keys"], key)
            windows += 1
            rows += record[8]
            horizon += record[9]
            null_targets += record[10]
            null_actuals += record[10] * (record[8] // record[9])
        return dict(logical_digests={name: value.hexdigest() for name, value in digests.items()},
            counts=dict(windows=windows, rows=rows, scores=windows, target_positions=horizon,
                target_null=null_targets, target_valid=horizon-null_targets,
                actual_null=null_actuals, actual_valid=rows-null_actuals,
                prediction_null=0, prediction_valid=rows, quantile_null=horizon, quantile_valid=rows-horizon))

    def finish(self):
        if self._state == "committed":
            return deepcopy(self._manifest)
        self._require_open()
        try:
            for table in self._writers:
                self._flush(table)
                if self._parts[table] == 0:
                    self._writer(table)  # Empty tables still retain a readable typed schema.
                self._close_writer(table)
            self._index.commit()
            logical = self._logical_summary()
            self._index.close()
            self._index = None
            files = []
            for path in sorted(self.destination.rglob("*")):
                if path.is_file():
                    _fsync(path)
                    files.append(dict(path=path.relative_to(self.destination).as_posix(),
                                      bytes=path.stat().st_size, sha256=_file_digest(path)))
            for directory in (self.destination / "rows", self.destination / "scores", self.destination):
                _fsync(directory, directory=True)
            _fsync(self.destination.parent, directory=True)
            manifest = dict(format=FORMAT, status="committed", **logical, files=files,
                schemas={name: [dict(name=f.name, type=str(f.type), nullable=f.nullable) for f in schema]
                         for name, schema in self._schemas.items()},
                score_metrics_encoding="canonical JSON using model_workload nonfinite policy",
                tensor_encoding="canonical public forecast JSON retained per-window in the disk index; float64 JSON round trip",
                parquet=dict(compression="zstd", use_dictionary=True, batch_rows=self.batch_rows,
                             max_row_groups_per_part=_PART_BATCHES),
                max_buffered_records=deepcopy(self._max_buffered),
                sqlite=dict(schema_version=2, cache_size_KiB=8192, temp_store="FILE", mmap_size=0, without_rowid=True),
                versions=dict(pyarrow=self._pa.__version__, sqlite=sqlite3.sqlite_version))
            with tempfile.NamedTemporaryFile("w", dir=self.destination, prefix=".pending-", delete=False) as stream:
                pending = Path(stream.name)
                stream.write(_json(manifest) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(pending, self.destination / COMMIT_MARKER)
            _fsync(self.destination, directory=True)
            self._manifest, self._state = manifest, "committed"
            return deepcopy(manifest)
        except BaseException:
            self.abort()
            raise


def read_committed_manifest(destination, *, verify_files=True):
    """Require the final marker; optionally stream-check every physical file."""
    root = Path(destination).absolute()
    marker = root / COMMIT_MARKER
    if not marker.is_file():
        raise ValueError("Output directory has no COMMITTED manifest.")
    manifest = json.loads(marker.read_text())
    if manifest.get("format") != FORMAT or manifest.get("status") != "committed":
        raise ValueError("Invalid committed output manifest.")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Committed manifest lacks physical files.")
    seen = set()
    for item in files:
        name = item["path"]
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name in seen or name == COMMIT_MARKER:
            raise ValueError("Invalid committed output file path.")
        seen.add(name)
        if verify_files:
            path = root / relative
            if path.is_symlink() or path.stat().st_size != item["bytes"] or _file_digest(path) != item["sha256"]:
                raise ValueError(f"Committed output file checksum differs: {name}")
    return manifest


def _iter_table(destination, table, *, batch_rows, verify_files):
    if type(batch_rows) is not int or batch_rows < 1:
        raise ValueError("batch_rows must be a positive integer.")
    manifest = read_committed_manifest(destination, verify_files=verify_files)
    _, pq = _arrow()
    for item in manifest["files"]:
        if item["path"].startswith(table + "/") and item["path"].endswith(".parquet"):
            for batch in pq.ParquetFile(Path(destination) / item["path"]).iter_batches(batch_size=batch_rows):
                for row in batch.to_pylist():
                    if table == "scores":
                        row["metrics"] = json.loads(row["metrics"])
                    yield row


def iter_committed_rows(destination, *, batch_rows=2048, verify_files=True):
    """Stream the exact public ten-field row schema from a committed sink."""
    return _iter_table(destination, "rows", batch_rows=batch_rows, verify_files=verify_files)


def iter_committed_scores(destination, *, batch_rows=2048, verify_files=True):
    """Stream public per-window score dictionaries, decoding canonical metrics."""
    return _iter_table(destination, "scores", batch_rows=batch_rows, verify_files=verify_files)


class CommittedForecastReader:
    """Read frozen tensors by typed window key without models or Arrow scans.

    Default construction checks every physical file against COMMITTED, including
    the index. ``verify_files=False`` is only appropriate for the writer's just-
    finished, trusted timed path. Every lookup still checks the stored canonical
    tensor SHA, specification/key binding, and requested horizon. Missing keys
    return None; malformed or corrupted records raise. Existing v1 outputs are
    intentionally unsupported; new sinks use v2 without in-place migration.
    """

    def __init__(self, destination, *, verify_files=True):
        self.destination = Path(destination).absolute()
        self.manifest = read_committed_manifest(self.destination, verify_files=verify_files)
        entries = [item for item in self.manifest["files"] if item["path"] == "index.sqlite"]
        if len(entries) != 1 or self.manifest.get("sqlite", {}).get("schema_version") != 2:
            raise ValueError("Committed output lacks a v2 frozen-forecast index.")
        path = self.destination / "index.sqlite"
        if not path.is_file() or path.is_symlink():
            raise ValueError("Committed frozen-forecast index is missing or is a symlink.")
        self._index = None
        try:
            self._index = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
            self._index.execute("PRAGMA query_only=ON")
            self._index.execute("PRAGMA cache_size=-8192")
            self._index.execute("PRAGMA temp_store=FILE")
            self._index.execute("PRAGMA mmap_size=0")
            if self._index.execute("PRAGMA user_version").fetchone()[0] != 2:
                raise ValueError("Committed frozen-forecast index schema differs.")
            self._index.execute(f"SELECT {_KEY_COLUMNS}, tensor_json, tensors_digest, horizon FROM windows LIMIT 0")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        if self._index is None:
            raise RuntimeError("Committed forecast reader is closed.")
        return self

    def __exit__(self, kind, value, traceback):
        self.close()
        return False

    def close(self):
        if self._index is not None:
            self._index.close()
            self._index = None

    @staticmethod
    def _key(spec_or_id, window_key, horizon):
        identity = forecast_id(spec_or_id) if isinstance(spec_or_id, ForecastSpec) else spec_or_id
        if not isinstance(identity, str) or re.fullmatch(r"[0-9a-f]{64}", identity) is None:
            raise ValueError("Use a ForecastSpec or its canonical forecast_id.")
        if (not isinstance(window_key, (tuple, list)) or len(window_key) != 4
                or any(not isinstance(value, str) or not value for value in window_key[:3])
                or type(window_key[3]) is not int or not -(1 << 63) <= window_key[3] < (1 << 63)):
            raise ValueError("Window key must be (configuration, series_id, target, int64 origin).")
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Forecast horizon must be a positive integer.")
        return (identity, *window_key)

    def get(self, spec_or_id, window_key, horizon):
        if self._index is None:
            raise RuntimeError("Committed forecast reader is closed.")
        key = self._key(spec_or_id, window_key, horizon)
        record = self._index.execute("""SELECT tensor_json, tensors_digest, horizon FROM windows
            WHERE forecast_id=? AND configuration=? AND series_id=? AND target=? AND origin=?""", key).fetchone()
        if record is None:
            return None
        encoded, checksum, stored_horizon = record
        if type(stored_horizon) is not int or stored_horizon != horizon:
            raise ValueError("Requested horizon differs from the committed forecast.")
        if not isinstance(encoded, str) or sha256(encoded.encode()).hexdigest() != checksum:
            raise ValueError("Committed frozen tensor checksum differs.")
        try:
            payload = json.loads(encoded)
            if (not isinstance(payload, dict) or set(payload) != {"forecast_id", "window_key", "forecast"}
                    or self._key(payload["forecast_id"], payload["window_key"], horizon) != key
                    or _json(payload) != encoded):
                raise ValueError("Committed frozen tensor key or canonical encoding differs.")
            values = payload["forecast"]
            if not isinstance(values, dict) or set(values) != {"point", "quantiles"}:
                raise ValueError("Committed frozen tensor schema differs.")
            prediction = Forecast(**values)
            prediction.validate(horizon)
        except (KeyError, TypeError, OverflowError, json.JSONDecodeError) as error:
            raise ValueError("Invalid committed frozen forecast tensor.") from error
        return prediction
