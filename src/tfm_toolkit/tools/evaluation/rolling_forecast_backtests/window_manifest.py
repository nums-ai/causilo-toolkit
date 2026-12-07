"""Compact, sealed metadata for streaming forecast-window workloads.

No histories or forecast arrays are stored. Locators are caller-supplied JSON
pointers into immutable source data, not an alternative dataset serialization.
Canonical ranks are zero based, ordered by (configuration, series_id, target,
origin) using SQLite BINARY text order and signed integer origin order.
"""

from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile

from .identity import forecast_identity
from .replay import ForecastSpec


PROBE_SPEC = ForecastSpec("manifest:probe", "schema-1", "schema-1", "{}")
_KEY = ("configuration", "series_id", "target", "origin")
_LOGICAL = (*_KEY, "timestamps", "horizon", "history_length", "known_future_length",
            "input_digest", "targets_digest", "valid_targets", "missing_targets")
_COLUMNS = ("configuration", "series_id", "target", "origin", "canonical_rank", "source_index",
            "locator_json", "timestamps_json", "horizon", "history_length", "known_future_length",
            "input_digest", "targets_digest", "valid_targets", "missing_targets")


def _check_json(value):
    if type(value) in (str, int, bool, type(None)):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _check_json(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _check_json(item)
        return
    raise ValueError("Metadata/locators must contain JSON-native values, string keys and finite numbers.")


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _json_dict(value):
    if type(value) is not dict:
        raise ValueError("Provenance and locator must be JSON dictionaries.")
    _check_json(value)
    return _json(value)


def _feed(digest, value):
    digest.update(_json(value).encode())
    digest.update(b"\n")


def _key(value):
    value = tuple(value)
    if (len(value) != 4 or not all(isinstance(item, str) and item for item in value[:3])
            or type(value[3]) is not int or not -(2**63) <= value[3] < 2**63):
        raise ValueError("Window key requires three nonempty strings and a plain signed-int64 origin.")
    return value


def _window_record(window):
    window.__post_init__()
    x = window.inputs
    _key(x.key)
    if (any(o.available_at > x.origin or o.timestamp > x.origin for o in x.history)
            or any(o.available_at > x.origin for o in x.known_future)):
        raise ValueError("Manifest window exposes unavailable observations.")
    return dict(configuration=x.configuration, series_id=x.series_id, target=x.target, origin=x.origin,
        timestamps=tuple(x.timestamps), horizon=len(x.timestamps), history_length=len(x.history),
        known_future_length=len(x.known_future), input_digest=forecast_identity(x, PROBE_SPEC),
        targets_digest=sha256(_json(window.targets).encode()).hexdigest(),
        valid_targets=sum(value is not None for value in window.targets),
        missing_targets=sum(value is None for value in window.targets))


def _logical(record):
    return {name: record[name] for name in _LOGICAL}


def _source(record):
    return dict(_logical(record), source_index=record["source_index"], locator=record["locator"])


def _from_row(row):
    record = {name: row[name] for name in _KEY}
    record.update(rank=row["canonical_rank"], source_index=row["source_index"],
        locator=json.loads(row["locator_json"]), timestamps=tuple(json.loads(row["timestamps_json"])))
    record.update({name: row[name] for name in _LOGICAL if name not in _KEY and name != "timestamps"})
    return record


def _settings(connection, *, writing=False):
    connection.execute("PRAGMA cache_size=-8192")
    connection.execute("PRAGMA temp_store=FILE")
    if writing:
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=FULL")
    else:
        connection.execute("PRAGMA query_only=ON")
    connection.row_factory = sqlite3.Row


def _parent_fsync(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class SQLiteWindowManifest:
    """Read-only compact window index with exact dependency validation.

    ``build`` streams one Window at a time into a same-directory temporary DB,
    then fsyncs and atomically publishes with a no-overwrite hard link. This
    Linux/macOS local-filesystem protocol avoids os.rename's overwrite race.
    Input digests are exact forecast_identity(inputs, PROBE_SPEC) keys; targets
    are separately hashed, so scorer/target policy can be audited independently.
    Provenance and the physical source order are separate from the canonical
    logical digest. Origin must be a plain Python int fitting signed int64.
    """

    @classmethod
    def build(cls, path, windows_iterator, provenance, locator=None):
        provenance_json = _json_dict(provenance)
        if locator is not None and not callable(locator):
            raise ValueError("locator must be a callable returning a JSON pointer dictionary.")
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".window-manifest-", suffix=".sqlite", dir=path.parent)
        os.close(descriptor)
        temporary = Path(temporary_name)
        connection = None
        try:
            connection = sqlite3.connect(temporary)
            _settings(connection, writing=True)
            connection.execute("CREATE TABLE header (singleton INTEGER PRIMARY KEY CHECK(singleton=1), metadata TEXT NOT NULL)")
            connection.execute('''CREATE TABLE windows (
                configuration TEXT COLLATE BINARY NOT NULL, series_id TEXT COLLATE BINARY NOT NULL,
                target TEXT COLLATE BINARY NOT NULL, origin INTEGER NOT NULL,
                canonical_rank INTEGER UNIQUE, source_index INTEGER NOT NULL UNIQUE,
                locator_json TEXT NOT NULL, timestamps_json TEXT NOT NULL,
                horizon INTEGER NOT NULL, history_length INTEGER NOT NULL, known_future_length INTEGER NOT NULL,
                input_digest TEXT NOT NULL, targets_digest TEXT NOT NULL,
                valid_targets INTEGER NOT NULL, missing_targets INTEGER NOT NULL,
                PRIMARY KEY(configuration,series_id,target,origin))''')
            count = 0
            source_digest = sha256()
            for window in windows_iterator:
                record = _window_record(window)
                pointer = {} if locator is None else locator(window, count)
                pointer_json = _json_dict(pointer)
                record.update(source_index=count, locator=json.loads(pointer_json))
                try:
                    connection.execute("INSERT INTO windows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                        *(record[name] for name in _KEY), None, count, pointer_json, _json(record["timestamps"]),
                        *(record[name] for name in _LOGICAL if name not in _KEY and name != "timestamps")))
                except sqlite3.IntegrityError as error:
                    raise ValueError(f"Duplicate manifest window key: {window.inputs.key}") from error
                _feed(source_digest, _source(record))
                count += 1
                del window  # do not retain the prior window while requesting the next
            # SQL's disk-backed sort avoids retaining all keys or histories in Python.
            connection.execute('''WITH ranks AS (
                SELECT configuration,series_id,target,origin,
                       ROW_NUMBER() OVER (ORDER BY configuration,series_id,target,origin)-1 AS position
                FROM windows)
                UPDATE windows SET canonical_rank=(SELECT position FROM ranks WHERE
                    ranks.configuration=windows.configuration AND ranks.series_id=windows.series_id
                    AND ranks.target=windows.target AND ranks.origin=windows.origin)''')
            canonical = sha256()
            for row in connection.execute("SELECT * FROM windows ORDER BY canonical_rank"):
                record = _from_row(row)
                _feed(canonical, dict(_logical(record), rank=record["rank"]))
            metadata = dict(schema=1, provenance=json.loads(provenance_json), count=count,
                provenance_sha256=sha256(provenance_json.encode()).hexdigest(),
                input_probe_spec=asdict(PROBE_SPEC), source_order_sha256=source_digest.hexdigest(),
                canonical_sha256=canonical.hexdigest(), rank_order=list(_KEY), rank_base=0,
                sqlite_cache_KiB=8192, sqlite_temp_store="FILE")
            connection.execute("INSERT INTO header VALUES (1,?)", (_json(metadata),))
            connection.commit()
            connection.close()
            connection = None
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            # link is atomic and fails if another writer created the destination.
            os.link(temporary, path)
            temporary.unlink()
            _parent_fsync(path.parent)
        finally:
            if connection is not None:
                connection.close()
            temporary.unlink(missing_ok=True)
            Path(str(temporary) + "-journal").unlink(missing_ok=True)
        return cls(path)

    def __init__(self, path):
        self.path = Path(path)
        self._connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        _settings(self._connection)
        try:
            rows = self._connection.execute("SELECT metadata FROM header WHERE singleton=1").fetchall()
            if len(rows) != 1 or self._connection.execute("SELECT COUNT(*) FROM header").fetchone()[0] != 1:
                raise ValueError("Manifest requires exactly one header.")
            metadata = json.loads(rows[0][0])
            _json_dict(metadata)
            if (type(metadata.get("schema")) is not int or metadata["schema"] != 1
                    or type(metadata.get("count")) is not int or metadata["count"] < 0
                    or metadata.get("input_probe_spec") != asdict(PROBE_SPEC)
                    or metadata.get("rank_order") != list(_KEY) or type(metadata.get("rank_base")) is not int
                    or metadata["rank_base"] != 0 or metadata.get("sqlite_cache_KiB") != 8192
                    or metadata.get("sqlite_temp_store") != "FILE"
                    or sha256(_json_dict(metadata["provenance"]).encode()).hexdigest() != metadata["provenance_sha256"]):
                raise ValueError("Invalid or incompatible manifest header.")
            if self._connection.execute("SELECT COUNT(*) FROM windows").fetchone()[0] != metadata["count"]:
                raise ValueError("Manifest window count differs from its header.")
            canonical = sha256()
            previous_key = None
            for rank, record in enumerate(self.iter_records()):
                current_key = _key(record[name] for name in _KEY)
                if record["rank"] != rank or (previous_key is not None and current_key <= previous_key):
                    raise ValueError("Manifest canonical ranks are not contiguous typed-key order.")
                previous_key = current_key
                _feed(canonical, dict(_logical(record), rank=rank))
            source_digest = sha256()
            for index, record in enumerate(self.iter_records(keyorder=False)):
                if record["source_index"] != index:
                    raise ValueError("Manifest source indices are not contiguous.")
                _json_dict(record["locator"])
                _feed(source_digest, _source(record))
            if (canonical.hexdigest() != metadata["canonical_sha256"]
                    or source_digest.hexdigest() != metadata["source_order_sha256"]):
                raise ValueError("Manifest structural digest differs from its header.")
            self._metadata_json = _json(metadata)
        except BaseException:
            self._connection.close()
            raise

    @property
    def count(self):
        return self.metadata["count"]

    @property
    def metadata(self):
        return json.loads(self._metadata_json)

    def rank(self, key):
        key = _key(key)
        row = self._connection.execute("SELECT canonical_rank FROM windows WHERE configuration=? AND series_id=? AND target=? AND origin=?", key).fetchone()
        if row is None:
            raise KeyError(key)
        return row[0]

    def _find(self, key):
        key = _key(key)
        row = self._connection.execute("SELECT * FROM windows WHERE configuration=? AND series_id=? AND target=? AND origin=?", key).fetchone()
        if row is None:
            raise KeyError(key)
        return _from_row(row)

    def validate(self, window):
        observed = _window_record(window)
        record = self._find(window.inputs.key)
        if _logical(observed) != _logical(record):
            raise ValueError(f"Window inputs/targets/timestamps differ from manifest: {window.inputs.key}")
        return record

    def iter_records(self, keyorder=True):
        """Yield decoded compact records in canonical order (or source order)."""
        order = "canonical_rank" if keyorder else "source_index"
        for row in self._connection.execute("SELECT * FROM windows ORDER BY " + order):
            yield _from_row(row)

    def fingerprint(self):
        """SHA-256 of the actual sealed SQLite bytes, distinct from logical hashes."""
        digest = sha256()
        with self.path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def close(self):
        self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
