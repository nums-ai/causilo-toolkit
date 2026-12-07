"""Verified published sources and canonical train-only capture plans."""
import csv
import hashlib
from itertools import islice
import json
from pathlib import Path
import re
import subprocess
import os

import numpy as np
import pandas as pd

from .capture import row_hash, validate_plan
from .partition import make_calibration_plan


def find_verified_checkpoint(root, expected_sha256, *, max_candidates=16):
    """Locate immutable approved weights by bytes, without assuming cache layout."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir() or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Need an approved checkpoint directory and full SHA256.")
    candidates = sorted(islice(root.rglob("*.safetensors"), max_candidates + 1))
    if len(candidates) > max_candidates:
        raise ValueError("Unexpected checkpoint asset layout: too many candidate files.")
    matches = []
    for candidate in candidates:
        path = candidate.resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Checkpoint candidate escapes the approved asset directory.")
        if file_hash(path) == expected_sha256:
            matches.append(candidate)
    if not matches:
        raise ValueError("Approved classifier checkpoint hash was not found in the mounted asset.")
    return sorted(matches)[0]


def resolve_source_commit(explicit=None, *, required=True):
    """Resolve Git checkouts or an explicitly pinned source archive revision."""
    claimed = explicit
    if claimed is None:
        claimed = next((os.environ[k] for k in ("NUMS_SOURCE_COMMIT", "NUMS_COMMIT", "NUMS_PROJECT_COMMIT")
                        if os.environ.get(k)), None)
    if claimed is not None and not re.fullmatch(r"[0-9a-f]{40}", claimed):
        raise ValueError("Source commit must be a full lowercase 40-character Git SHA.")
    try:
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        actual = None
    if claimed and actual and claimed != actual:
        raise ValueError("Explicit source commit differs from the current Git checkout.")
    commit = claimed or actual
    if required and commit is None:
        raise ValueError("Source archive has no Git metadata; pass --source-commit from its submitted revision.")
    return commit


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_metadata(path, expected_hash):
    if file_hash(path) != expected_hash:
        raise ValueError("Metadata CSV checksum differs from the frozen protocol.")
    by_name = {}
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["dataset_name"]
            # Repeated split-level metadata must agree on partition semantics.
            semantics = ("tabarena_task_name", "target_name", "task_type", "group_on", "time_on")
            if name in by_name and any(by_name[name].get(k) != row.get(k) for k in semantics):
                raise ValueError(f"Inconsistent partition semantics for {name}.")
            by_name[name] = row
    return by_name


def load_published(root, dataset, metadata):
    names = set((dataset, metadata["tabarena_task_name"]))
    candidates = []
    for name in names:
        key = hashlib.sha256(json.dumps(name, separators=(",", ":")).encode()).hexdigest()
        directory = Path(root) / "published-sources" / "beyondarena" / key
        if (directory / "receipt.json").is_file():
            receipt = json.loads((directory / "receipt.json").read_text())
            if receipt["dataset"] != name:
                raise ValueError("Published dataset identity differs from its keyed receipt.")
            candidates.append((directory, receipt))
    if not candidates:
        # Older framework aliases contain a metadata-derived 12-hex suffix.
        # A unique receipt may identify the same named dataset; official row
        # hashes below still have to match the pinned split export exactly.
        for file in (Path(root) / "published-sources" / "beyondarena").glob("*/receipt.json"):
            receipt = json.loads(file.read_text())
            if re.fullmatch(re.escape(dataset)+r"-[0-9a-f]{12}", receipt["dataset"]):
                candidates.append((file.parent, receipt))
    if len(candidates) != 1:
        raise ValueError(f"Expected one approved published asset for {dataset}; found {len(candidates)}.")
    directory, receipt = candidates[0]
    for name in ("X.pkl", "y.pkl", "splits.json"):
        if file_hash(directory / name) != receipt["files"][name]:
            raise ValueError(f"Published asset checksum mismatch: {dataset}/{name}.")
    frame = pd.read_pickle(directory / "X.pkl").reset_index(drop=True)
    labels = pd.read_pickle(directory / "y.pkl")
    if isinstance(labels, pd.DataFrame):
        if labels.shape[1] != 1:
            raise ValueError("Published labels must contain exactly one target.")
        labels = labels.iloc[:, 0]
    labels = pd.Series(np.asarray(labels), index=frame.index)
    splits = json.loads((directory / "splits.json").read_text())
    splits = {(int(s["repeat"]), int(s["fold"])): (s["train"], s["test"]) for s in splits}
    return frame, labels, splits, receipt


def metadata_columns(value):
    """Warehouse group metadata is a column name or a serialized list."""
    if not value:
        return []
    if value.startswith("["):
        # Metadata is data; parse literals, never evaluate executable code.
        import ast
        result = ast.literal_eval(value)
        if not isinstance(result, list) or not all(isinstance(x, str) for x in result):
            raise ValueError("Invalid group column metadata.")
        return result
    return [value]


def prepare_plan(dataset, split_id, metadata, frame, labels, splits, seed, official_hashes):
    match = re.fullmatch(re.escape(dataset) + r"/r(\d+)f(\d+)", split_id)
    if match is None:
        raise ValueError("Official split ID is not a dataset/repeat/fold identity.")
    train, test = splits[tuple(map(int, match.groups()))]
    if (row_hash(train), row_hash(test)) != official_hashes:
        raise ValueError("Source train/test row hashes differ from the pinned official split.")
    regime = {"random": "iid", "iid": "iid", "grouped": "grouped",
              "temporal": "temporal"}.get(metadata["task_type"])
    if regime is None:
        raise ValueError("Unsupported official regime metadata.")
    groups = None
    group_columns = metadata_columns(metadata.get("group_on", ""))
    if regime == "grouped":
        if not group_columns or frame[group_columns].isna().any().any():
            raise ValueError("Grouped task lacks complete group metadata.")
        groups = frame[group_columns].apply(
            lambda row: json.dumps(row.tolist(), default=str, separators=(",", ":")), axis=1)
    times = frame[metadata["time_on"]] if regime == "temporal" else None
    plan = make_calibration_plan(train, test, labels, regime=regime,
                                 groups=groups, times=times, seed=seed)
    plan.update(dataset=dataset, split_id=split_id)
    # Add metadata-only validation columns to a private copy for capture. They
    # are excluded from model inference; original warehouse metadata columns
    # also stay out of inference, matching the official task preparation.
    reserved = ["__tfm_calibration_target__", "__tfm_calibration_group__", "__tfm_calibration_time__"]
    if any(name in frame for name in reserved):
        raise ValueError("Dataset collides with reserved capture metadata columns.")
    prepared = frame.copy()
    excluded = list(group_columns)
    time_column = metadata.get("time_on")
    if time_column:
        excluded.append(time_column)
    if groups is not None:
        prepared[reserved[1]] = groups
        plan["group_column"] = reserved[1]
        excluded.append(reserved[1])
    if times is not None:
        prepared[reserved[2]] = times
        plan["time_column"] = reserved[2]
        excluded.append(reserved[2])
    plan["exclude_columns"] = list(dict.fromkeys(excluded))
    prepared[reserved[0]] = labels
    return prepared, plan, reserved[0]


def saved_source_verifier(asset_root, metadata, official_hashes, *, seed=19):
    """Reconstruct source regimes/partitions without repeating model inference.

    Only one dataset is cached at once. A saved bundle's self-reported regime,
    group/time metadata, labels or capture plan cannot certify themselves.
    """
    cached = [None, None]

    def verify(record):
        dataset, split_id = record["dataset"], record["split_id"]
        if cached[0] != dataset:
            cached[:] = [dataset, load_published(asset_root, dataset, metadata[dataset])]
        frame, labels, splits, receipt = cached[1]
        prepared, plan, _ = prepare_plan(dataset, split_id, metadata[dataset], frame,
            labels, splits, seed, official_hashes[(dataset, split_id)])
        validate_plan(plan, prepared)
        for field in ("regime", "official_train_ids", "model_fit_ids", "calibration_ids",
                      "test_ids", "budgets", "budget_exclusions", "selection_folds",
                      "calibration_groups", "calibration_times"):
            if record.get(field, {}) != plan.get(field, {}):
                raise ValueError(f"Saved {field} differs from the verified source capture protocol.")
        for part in ("calibration", "test"):
            actual = labels.iloc[plan[f"{part}_ids"]].tolist()
            if record[f"y_{part}"] != actual:
                raise ValueError(f"Saved {part} labels differ from the verified published source.")
        if record["provenance"].get("dataset_receipt") != receipt:
            raise ValueError("Saved source receipt differs from the verified published asset.")
        return True

    return verify


