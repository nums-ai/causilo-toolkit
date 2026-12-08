"""Read verified published frames and preserve calibration policy columns.

Only load pickle assets from a trusted, independently pinned publication. A
receipt verifies member integrity; it is not an authenticity or license grant.
This module neither chooses a calibration partition nor changes model features.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
import hashlib
import json
from numbers import Integral, Real
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _positions(values, n_rows: int, label: str) -> np.ndarray:
    rows = np.asarray(values, dtype=object)
    if rows.ndim != 1 or not len(rows):
        raise ValueError(f"{label} must be a nonempty row-position sequence.")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) for v in rows):
        raise ValueError(f"{label} must contain integer row positions.")
    if any(v < 0 or v >= n_rows for v in rows):
        raise ValueError(f"{label} contains an out-of-range row position.")
    if len(set(rows)) != len(rows):
        raise ValueError(f"{label} contains duplicate row positions.")
    return np.asarray(rows, dtype=np.int64)


def _train_groups(groups: pd.Series) -> pd.Series:
    if groups.isna().any():
        raise ValueError("Official train has null group labels.")
    try:
        unique = set(groups.tolist())
        sorted(unique)
    except (TypeError, ValueError) as error:
        raise ValueError("Official train has unhashable or incomparable group labels.") from error
    if any(isinstance(v, Real) and not np.isfinite(v) for v in unique):
        raise ValueError("Official train has nonfinite group labels.")
    return groups


def _train_times(times: pd.Series) -> pd.Series:
    if times.isna().any():
        raise ValueError("Official train has null timestamps.")
    values = times.tolist()
    if all(isinstance(v, Real) and not isinstance(v, (bool, np.bool_)) for v in values):
        result = pd.to_numeric(times)
        if not np.isfinite(result.to_numpy(dtype=float)).all():
            raise ValueError("Official train has nonfinite timestamps.")
        return result
    if all(isinstance(v, (str, date, datetime, pd.Timestamp, np.datetime64)) for v in values):
        try:
            result = pd.to_datetime(times, utc=True, errors="raise", format="mixed")
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Official train has unparseable or incomparable timestamps.") from error
        if result.isna().any():
            raise ValueError("Official train has null timestamps after datetime parsing.")
        return result
    raise ValueError("Official train has incomparable timestamp types; numeric clocks cannot mix with dates.")


@dataclass
class PublishedSource:
    """Frames, official row positions and raw, full-source policy vectors.

    Original pandas indexes and policy columns remain intact. Missing policy
    values outside a selected official train do not make that split ineligible.
    Use :meth:`validate_train_policy` before passing its vectors to the separate
    calibration partition function. This method does not establish chronological
    separation, calibration support or a common calendar for within-group clocks.
    """

    X: pd.DataFrame
    y: pd.Series
    splits: dict[str, dict]
    receipt_sha256: str
    receipt: dict
    groups: pd.Series | None
    timestamps: pd.Series | None
    regime: str

    def validate_train_policy(
        self, rows: Sequence[int] | np.ndarray,
    ) -> tuple[pd.Series | None, pd.Series | None]:
        """Validate only these official-train positions, in the supplied order.

        Return aligned group labels and ordered numeric or UTC datetime clocks.
        Numeric ordinals and fractional clocks are never interpreted as epochs.
        The raw full-source vectors on this object are not changed.
        """
        positions = _positions(rows, len(self.X), "Official train")
        groups = None if self.groups is None else _train_groups(self.groups.iloc[positions].copy())
        timestamps = None if self.timestamps is None else _train_times(self.timestamps.iloc[positions].copy())
        return groups, timestamps


def load_published_source(root, dataset: str, policy: Mapping) -> PublishedSource:
    """Load a trusted published dataset with an explicit calibration policy.

    ``root`` is the asset's data directory, containing ``published-sources``.
    ``policy`` requires ``regime`` (iid/group/temporal/group_time), ``group_key``
    for grouped regimes and ``time_key`` for temporal regimes. Keys name original
    X columns; no column is removed. This loader checks all three member hashes
    before unpickling, validates every supplied official split and preserves its
    row order. The caller must additionally reconcile its chosen splits and row
    hashes against the pinned benchmark inventory.

    Legacy receipts without a splits.json hash are rejected explicitly; a caller
    must provide an independently verified publication covering that member.
    """
    if not isinstance(dataset, str) or not dataset:
        raise ValueError("A nonempty dataset identity is required.")
    if not isinstance(policy, Mapping) or policy.get("regime") not in {"iid", "group", "temporal", "group_time"}:
        raise ValueError("An explicit supported calibration regime is required.")
    regime = policy["regime"]
    required = {"group_key": regime in {"group", "group_time"},
                "time_key": regime in {"temporal", "group_time"}}
    for key, needed in required.items():
        value = policy.get(key)
        if needed and (not isinstance(value, str) or not value):
            raise ValueError(f"{regime} requires a nonempty {key} column name.")
        if not needed and value is not None:
            raise ValueError(f"{key} contradicts the declared {regime} regime.")

    name_hash = hashlib.sha256(json.dumps(dataset, separators=(",", ":")).encode()).hexdigest()
    folder = Path(root) / "published-sources" / "beyondarena" / name_hash
    receipt_path = folder / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if not isinstance(receipt, dict) or receipt.get("dataset") != dataset:
        raise ValueError("Dataset receipt identity mismatch.")
    files = receipt.get("files")
    if not isinstance(files, dict):
        raise ValueError("Dataset receipt has no member hash inventory.")
    for name in ("X.pkl", "y.pkl", "splits.json"):
        expected = files.get(name)
        if isinstance(expected, dict):
            expected = expected.get("sha256")
        if (not isinstance(expected, str) or len(expected) != 64
                or any(c not in "0123456789abcdef" for c in expected)):
            raise ValueError(f"Dataset receipt lacks a valid SHA256 for {name}.")
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"Published member escapes its source directory: {name}.")
        if _file_hash(path) != expected:
            raise ValueError(f"Dataset receipt checksum mismatch: {name}.")

    with (folder / "X.pkl").open("rb") as stream:
        X = pickle.load(stream)
    with (folder / "y.pkl").open("rb") as stream:
        y = pickle.load(stream)
    if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
        y = y.iloc[:, 0]
    if (not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series)
            or not len(X) or not X.index.equals(y.index)):
        raise ValueError("Expected nonempty aligned published feature DataFrame and target Series.")
    if not X.columns.is_unique:
        raise ValueError("Published feature column names must be unique.")
    if (not pd.api.types.is_numeric_dtype(y.dtype) or pd.api.types.is_bool_dtype(y.dtype)
            or pd.api.types.is_complex_dtype(y.dtype)
            or not np.isfinite(y.to_numpy(dtype=float, na_value=np.nan)).all()):
        raise ValueError("Published regression targets must be finite numeric values.")
    for key, observed in (("rows", len(X)), ("columns", X.shape[1])):
        if key in receipt and (type(receipt[key]) is not int or receipt[key] != observed):
            raise ValueError(f"Dataset receipt {key} differs from the published frame.")

    raw_splits = json.loads((folder / "splits.json").read_text())
    if not isinstance(raw_splits, list) or not raw_splits:
        raise ValueError("Expected a nonempty published split list.")
    splits = {}
    for item in raw_splits:
        if not isinstance(item, dict) or not {"repeat", "fold", "train", "test"}.issubset(item):
            raise ValueError("Every published split requires repeat, fold, train and test.")
        if any(type(item[key]) is not int or item[key] < 0 for key in ("repeat", "fold")):
            raise ValueError("Published repeat and fold must be nonnegative integers.")
        split_id = f"r{item['repeat']}f{item['fold']}"
        if split_id in splits:
            raise ValueError(f"Duplicate published split identity: {split_id}.")
        train = _positions(item["train"], len(X), f"{split_id} train")
        test = _positions(item["test"], len(X), f"{split_id} test")
        if set(train) & set(test):
            raise ValueError(f"Published split {split_id} has overlapping train and test rows.")
        splits[split_id] = dict(item, train=train.tolist(), test=test.tolist())
    if "splits" in receipt and (type(receipt["splits"]) is not int or receipt["splits"] != len(splits)):
        raise ValueError("Dataset receipt split count differs from the published split list.")

    vectors = {}
    for key, needed in required.items():
        column = policy.get(key)
        if needed and column not in X.columns:
            raise ValueError(f"Required {key} column is absent from the published source: {column}.")
        vectors[key] = X[column].copy() if needed else None
    return PublishedSource(X=X, y=y, splits=splits, receipt_sha256=_file_hash(receipt_path),
                           receipt=receipt, groups=vectors["group_key"],
                           timestamps=vectors["time_key"], regime=regime)
