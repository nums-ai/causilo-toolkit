"""Pinned TabArena workload and deterministic official-split sampling.

Data downloads belong on the authorized remote evaluation host, not CI.
"""

import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np

MANIFEST_REVISION = "34e00135ce99d9cfd53275319a1855a40b14e43d"
MANIFEST_SHA256 = "856b1b73ee64d11567b965c85adb5faeadd4ad4bec346f3fe6fb8a428ee968e7"
MANIFEST_URL = (f"https://raw.githubusercontent.com/autogluon/tabarena/{MANIFEST_REVISION}/"
                "packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/TabArena-v0.1_tasks_metadata.csv")
SEED = 42
ROWS = 32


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
    if (len(X.columns) != int(row["num_features"])
            or len(train) != int(float(row["num_instances_train"]))
            or len(test) != int(float(row["num_instances_test"]))):
        raise ValueError("OpenML data does not match pinned task dimensions.")
    if len(train) < ROWS or len(test) < ROWS or np.intersect1d(train, test).size:
        raise ValueError("Official split cannot provide disjoint 32-row samples.")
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
                "exact_audit": int(row["num_features"]) <= 10}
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
