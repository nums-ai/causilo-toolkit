"""Pinned TabArena workload and deterministic official-split sampling.

Data downloads belong on the authorized remote evaluation host, not CI.
"""

import csv
import hashlib
import io
import json
import math
from pathlib import Path
from urllib.request import urlopen

import numpy as np

MANIFEST_REVISION = "34e00135ce99d9cfd53275319a1855a40b14e43d"
MANIFEST_SHA256 = "856b1b73ee64d11567b965c85adb5faeadd4ad4bec346f3fe6fb8a428ee968e7"
MANIFEST_URL = (f"https://raw.githubusercontent.com/autogluon/tabarena/{MANIFEST_REVISION}/"
                "packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/TabArena-v0.1_tasks_metadata.csv")
SEED = 42
ROWS = 32
COUNT_METADATA_SOURCE = (f"https://github.com/autogluon/tabarena/blob/{MANIFEST_REVISION}/"
    "packages/tabarena/src/tabarena/benchmark/task/metadata/sources/tabarena_v0pt1.py#L62-L100")


def manifest(path=None):
    """Verify exact source bytes before selecting all 51 repeat-0/fold-0 rows."""
    if path is None:
        with urlopen(MANIFEST_URL, timeout=60) as response:
            data = response.read()
    else:
        data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("TabArena manifest hash differs from the frozen protocol.")
    rows = [row for row in csv.DictReader(io.StringIO(data.decode()))
            if row["repeat"] == "0" and row["fold"] == "0"]
    if len(rows) != 51 or sum(int(row["num_features"]) <= 10 for row in rows) != 18:
        raise ValueError("Expected 51 datasets and 18 exact-audit datasets.")
    return rows


def split_hash(train, test):
    digest = hashlib.sha256()
    for name, positions in (("train", train), ("test", test)):
        array = np.asarray(positions, dtype="<i8")
        digest.update(name.encode())
        digest.update(len(array).to_bytes(8, "little"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _validated_task_dimensions(row, task, X, y, train, test):
    """Validate raw inputs against curated averages and actual official indices.

    Pinned TabArena conversion tabarena_v0pt1.py62-66 excludes only the target
    from NumberOfFeatures; lines93-96 write N*2/3 and N/3 for every split, not
    the integer size of a particular fold. The official three-fold indices are
    authoritative. Their sizes must be balanced floor/ceil with exact union N.
    """
    expected = {key: row[key] for key in ("num_instances", "num_features", "num_instances_train", "num_instances_test")}
    observed = {"num_instances": len(X), "num_features": len(X.columns),
                "train_shape": list(train.shape), "test_shape": list(test.shape),
                "num_instances_train": len(train) if train.ndim else None,
                "num_instances_test": len(test) if test.ndim else None}
    def fail(reason):
        raise ValueError(f"OpenML task {row['task_id_str']} dimension validation failed: {reason}; "
                         f"expected={json.dumps(expected)}; observed={json.dumps(observed, default=str)}")
    def integral(value, label):
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            fail(f"{label} must be a finite positive integer")
        if not math.isfinite(numeric) or numeric <= 0 or not numeric.is_integer():
            fail(f"{label} must be a finite positive integer")
        return int(numeric)
    n, width = integral(row["num_instances"], "manifest total rows"), integral(row["num_features"], "manifest features")
    if len(X) != n or len(X.columns) != width:
        fail("raw total rows or original feature count differs from the manifest")
    if (getattr(y, "ndim", None) != 1 or len(y) != n
            or not hasattr(y, "index") or not y.index.equals(X.index)):
        fail("target must be a one-dimensional vector aligned to all raw rows")
    procedure = task.estimation_procedure
    if not isinstance(procedure, dict) or not isinstance(procedure.get("parameters"), dict):
        fail("task must expose declared crossvalidation parameters")
    declared_folds = integral((procedure.get("parameters") or {}).get("number_folds"), "declared fold count")
    dimensions = tuple(task.get_split_dimensions())
    observed["split_dimensions"] = list(dimensions)
    observed["estimation_procedure_type"] = procedure.get("type")
    observed["declared_number_folds"] = declared_folds
    if (procedure.get("type") != "crossvalidation" or declared_folds != 3 or len(dimensions) != 3
            or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in dimensions)
            or dimensions[0] < 1 or dimensions[1] != 3 or dimensions[2] != 1):
        fail("expected three-fold crossvalidation with at least one repeat and one sample (sample index0)")
    try:
        averages = [float(row["num_instances_train"]), float(row["num_instances_test"])]
    except (TypeError, ValueError):
        fail("manifest split averages must be numeric")
    if not all(math.isclose(actual, wanted, rel_tol=1e-12, abs_tol=1e-9)
               for actual, wanted in zip(averages, (n * 2 / 3, n / 3))):
        fail("manifest split averages do not match the pinned N*2/3 and N/3 conversion")
    for label, positions in (("train", train), ("test", test)):
        if positions.ndim != 1 or positions.dtype.kind not in "iu":
            fail(f"{label} indices must be a one-dimensional integer vector")
        if len(positions) < ROWS:
            fail(f"{label} split cannot provide {ROWS} distinct sampled rows")
        if np.any(positions < 0) or np.any(positions >= n):
            fail(f"{label} indices must be within [0,{n})")
        if len(np.unique(positions)) != len(positions):
            fail(f"{label} indices contain duplicates")
    if np.intersect1d(train, test).size or len(train) + len(test) != n:
        fail("train/test indices must be a disjoint complete partition of all raw rows")
    low, remainder = divmod(n, 3)
    allowed_test = {low, low + bool(remainder)}
    if len(test) not in allowed_test or len(train) != n - len(test):
        fail(f"official balanced3-fold test size must be one of {sorted(allowed_test)}, with complementary train size")
    return {"manifest_num_instances": n, "manifest_num_features": width,
        "manifest_train_average": averages[0], "manifest_test_average": averages[1],
        "actual_train_rows": len(train), "actual_test_rows": len(test),
        "split_dimensions": {"repeats": int(dimensions[0]), "folds": int(dimensions[1]), "samples": int(dimensions[2])},
        "declared_number_folds": declared_folds, "estimation_procedure_type": procedure["type"],
        "count_rule": "balanced_three_fold_test_floor_or_ceil_with_complementary_train",
        "partition_validation": "integer_unique_in_bounds_disjoint_complete",
        "manifest_count_source": COUNT_METADATA_SOURCE}


def load_task(row, *, cache_directory=None):
    """Load official OpenML task and retain all original feature columns.

    Returns full train context, 32 train donors, 32 held-out queries and metadata.
    Caller must check dataset/model permissions and capacity before inference.
    No implicit training-row truncation, encoding, or split substitution occurs.
    """
    import openml
    if cache_directory is not None:
        openml.config.set_root_cache_directory(str(cache_directory))
    task_id = int(row["task_id_str"])
    task = openml.tasks.get_task(task_id, download_data=False)
    dataset = task.get_dataset()
    X, y, categorical, names = dataset.get_data(dataset_format="dataframe", target=task.target_name)
    train, test = task.get_train_test_split_indices(repeat=0, fold=0, sample=0)
    train, test = np.asarray(train), np.asarray(test)
    dimension_validation = _validated_task_dimensions(row, task, X, y, train, test)
    # Independent named streams, stable per immutable task ID and sample purpose.
    donor_rng = np.random.default_rng(np.random.SeedSequence([SEED, task_id, 0]))
    query_rng = np.random.default_rng(np.random.SeedSequence([SEED, task_id, 1]))
    donors = train[donor_rng.choice(len(train), ROWS, replace=False)]
    queries = test[query_rng.choice(len(test), ROWS, replace=False)]
    metadata = {"dataset": row["dataset_name"], "task_id": task_id,
                "dataset_id": dataset.dataset_id, "dataset_version": dataset.version,
                "dataset_md5": dataset.md5_checksum, "license": dataset.licence,
                "manifest_revision": MANIFEST_REVISION, "manifest_sha256": MANIFEST_SHA256,
                "repeat": 0, "fold": 0, "sample": 0, "seed": SEED,
                "split_sha256": split_hash(train, test), "donor_indices": donors.tolist(),
                "query_indices": queries.tolist(), "original_columns": list(names),
                "categorical": list(categorical), "problem_type": row["problem_type"],
                "exact_audit": int(row["num_features"]) <= 10,
                "dimension_validation": dimension_validation,
                "target_missing_values": int(y.isna().sum()),
                "target_unique_non_missing": int(y.nunique(dropna=True))}
    return X.iloc[train], y.iloc[train], X.iloc[donors], X.iloc[queries], metadata


def inventory(path=None):
    """All dataset/backend cells stay visible even before execution."""
    return [{"dataset": row["dataset_name"], "task_id": int(row["task_id_str"]),
             "backend": backend, "status": "not_run", "reason": None,
             "exact_audit": int(row["num_features"]) <= 10}
            for row in manifest(path) for backend in ("causilo", "kumo", "tabpfn")]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Path(args.output).write_text(json.dumps(inventory(args.manifest), indent=2))
