"""Pinned TabArena v0.1 inventory and official OpenML data access."""

import csv
import hashlib
import io
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np

MANIFEST_REVISION = "34e00135ce99d9cfd53275319a1855a40b14e43d"
MANIFEST_SHA256 = "856b1b73ee64d11567b965c85adb5faeadd4ad4bec346f3fe6fb8a428ee968e7"
MANIFEST_URL = (
    f"https://raw.githubusercontent.com/autogluon/tabarena/{MANIFEST_REVISION}/"
    "packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/"
    "TabArena-v0.1_tasks_metadata.csv"
)
OPENML_VERSION = "0.15.1"
OFFICIAL_METRICS = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}


@dataclass(frozen=True)
class OfficialSplit:
    task_id: int
    name: str
    task: str
    metric: str
    repeat: int
    fold: int

    @property
    def key(self) -> str:
        return f"{self.task_id}-r{self.repeat}f{self.fold}"


def load_manifest(path: Path | None = None) -> list[OfficialSplit]:
    """Read the canonical 816 split inventory and fail closed on a different revision."""
    if path is None:
        with urlopen(MANIFEST_URL, timeout=30) as response:
            content = response.read()
    else:
        content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != MANIFEST_SHA256:
        raise ValueError("TabArena manifest SHA-256 does not match the pinned revision.")
    splits = []
    for row in csv.DictReader(io.StringIO(content.decode("utf-8"))):
        split = OfficialSplit(
            int(row["task_id_str"]), row["dataset_name"], row["problem_type"],
            row["eval_metric"], int(row["repeat"]), int(row["fold"]),
        )
        if row["split_index"] != f"r{split.repeat}f{split.fold}":
            raise ValueError(f"Unexpected split index for {split.key}.")
        if OFFICIAL_METRICS[split.task] != split.metric:
            raise ValueError(f"Unexpected official metric for {split.key}.")
        splits.append(split)
    if (
        len(splits) != 816
        or len({split.key for split in splits}) != 816
        or len({split.task_id for split in splits}) != 51
    ):
        raise ValueError("The inventory must contain 816 distinct splits over 51 tasks.")
    return splits


def select_shard(splits: list[OfficialSplit], shard: int, shards: int) -> list[OfficialSplit]:
    """Balance fold counts while keeping all rows of each dataset on one worker."""
    if not 0 <= shard < shards:
        raise ValueError("shard must be between 0 and shards - 1.")
    counts = Counter(split.task_id for split in splits)
    load = [0] * shards
    assignments = {}
    for task_id in sorted(counts, key=lambda task_id: (-counts[task_id], task_id)):
        worker = min(range(shards), key=load.__getitem__)
        assignments[task_id] = worker
        load[worker] += counts[task_id]
    return [split for split in splits if assignments[split.task_id] == shard]


def load_task(task_id: int):
    """Load the official task and its parsed data once per collection of folds."""
    import openml

    task = openml.tasks.get_task(task_id, download_splits=True)
    dataset = task.get_dataset()
    X, y, _, _ = dataset.get_data(target=task.target_name, dataset_format="dataframe")
    if y is None or not X.index.equals(y.index):
        raise ValueError(f"OpenML task {task_id} returned a missing or unaligned target.")
    provenance = {
        "openml_dataset_id": dataset.dataset_id,
        "openml_dataset_version": dataset.version,
        "openml_dataset_md5": dataset.md5_checksum,
        "openml_dataset_license": dataset.licence,
    }
    return task, X, y, provenance


def official_indices(task, split: OfficialSplit, n_rows: int):
    """Retrieve sample 0 of the published split and hash its ordered indices."""
    train, test = task.get_train_test_split_indices(
        repeat=split.repeat, fold=split.fold, sample=0
    )
    train, test = np.asarray(train), np.asarray(test)
    return train, test, split_fingerprint(train, test, n_rows)


def split_fingerprint(train, test, n_rows: int) -> str:
    """Validate and fingerprint ordered training and test row positions."""
    train, test = np.asarray(train), np.asarray(test)
    for indices in (train, test):
        if (
            indices.ndim != 1
            or not np.issubdtype(indices.dtype, np.integer)
            or not len(indices)
            or np.any(indices < 0)
            or np.any(indices >= n_rows)
            or len(np.unique(indices)) != len(indices)
        ):
            raise ValueError(f"Invalid OpenML indices for {split.key}.")
    if np.intersect1d(train, test).size:
        raise ValueError(f"Overlapping official train and test rows for {split.key}.")
    digest = hashlib.sha256()
    digest.update(np.asarray([len(train), len(test)], dtype="<i8").tobytes())
    digest.update(train.astype("<i8", copy=False).tobytes())
    digest.update(test.astype("<i8", copy=False).tobytes())
    return digest.hexdigest()
