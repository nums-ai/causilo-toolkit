"""Capture the complete pinned Core2K classification inventory, one backend.

Use only approved, receipt-verified published assets in an isolated compute job.
The metadata CSV is supplied separately with a required checksum and source
revision. It identifies regimes and metadata columns; it cannot replace the
pinned official split inventory. This runner never downloads datasets or models.
Interrupted runs resume identical completed records, including failures. Use a
new output directory to change the model, data, seed or protocol.
"""
import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np
import pandas as pd

from .benchmark import (PINNED_REVISION, PINNED_SPLIT_SHA256, read_official_manifest,
                        read_official_partition_hashes)
from .capture import capture, row_hash
from .partition import make_calibration_plan


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_metadata(path, expected_hash):
    if file_hash(path) != expected_hash:
        raise ValueError("Metadata CSV checksum differs from the frozen protocol.")
    by_name = {}
    for row in csv.DictReader(Path(path).open()):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--official-splits", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--metadata-sha256", required=True)
    parser.add_argument("--metadata-revision", required=True)
    parser.add_argument("--backend", choices=("causilo", "kumo", "tabpfn"), required=True)
    parser.add_argument("--factory", required=True)
    parser.add_argument("--model-options", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--cpus", type=int, default=1, help="Bound native CPU thread pools")
    parser.add_argument("--dataset", action="append", help="Explicit pilot subset; default all 98")
    parser.add_argument("--max-splits", type=int, help="Explicit pilot cap")
    parser.add_argument("--time-budget-seconds", type=float, default=0,
                        help="Stop before starting a new split after this budget (0=none)")
    args = parser.parse_args()
    if args.cpus < 1:
        parser.error("--cpus must be positive")
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation and args.cpus > int(allocation):
        parser.error("--cpus exceeds the Slurm allocation")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.cpus)
    from threadpoolctl import threadpool_limits
    thread_limits = threadpool_limits(limits=args.cpus)
    expected = sorted(read_official_manifest(args.official_splits))
    official_hashes = read_official_partition_hashes(args.official_splits)
    if args.dataset:
        unknown = set(args.dataset) - {d for d, _ in expected}
        if unknown:
            parser.error(f"Unknown official datasets: {sorted(unknown)}")
        expected = [(d, s) for d, s in expected if d in args.dataset]
    if args.max_splits is not None:
        if args.max_splits < 1:
            parser.error("--max-splits must be positive")
        expected = expected[:args.max_splits]
    metadata = load_metadata(args.metadata, args.metadata_sha256)
    options = json.loads(args.model_options.read_text())
    provenance = json.loads(args.provenance.read_text())
    module, name = args.factory.split(":")
    factory = getattr(importlib.import_module(module), name)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    config = {"backend": args.backend, "factory": args.factory, "model_options": options,
              "seed": args.seed, "pool_fraction": .25, "provenance": provenance,
              "cpus": args.cpus,
              "git_commit": commit, "metadata_revision": args.metadata_revision,
              "metadata_sha256": args.metadata_sha256, "official_revision": PINNED_REVISION,
              "official_sha256": PINNED_SPLIT_SHA256}
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "capture-config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output belongs to a different frozen capture config; choose a new directory.")
    config_path.write_text(json.dumps(config, indent=2, allow_nan=False))
    records_dir = args.output / "records"
    records_dir.mkdir(exist_ok=True)
    started = time.monotonic()
    cached_dataset, cached = None, None
    paths = []
    for dataset, split_id in expected:
        filename = hashlib.sha256(json.dumps((args.backend, dataset, split_id)).encode()).hexdigest()+".json"
        path = records_dir / filename
        if path.exists():
            paths.append(path)
            continue
        if args.time_budget_seconds and time.monotonic()-started >= args.time_budget_seconds:
            break
        identity = {"backend": args.backend, "dataset": dataset, "split_id": split_id,
                    "regime": {"random": "iid"}.get(metadata.get(dataset, {}).get("task_type"),
                               metadata.get(dataset, {}).get("task_type", "iid"))}
        run_provenance = {**provenance, "git_commit": commit, "seed": args.seed,
                          "job_id": os.environ.get("SLURM_JOB_ID", provenance.get("job_id")),
                          "metadata_revision": args.metadata_revision,
                          "metadata_sha256": args.metadata_sha256}
        try:
            if dataset != cached_dataset:
                cached = load_published(args.asset_root, dataset, metadata[dataset])
                cached_dataset = dataset
            frame, labels, splits, receipt = cached
            prepared, plan, target = prepare_plan(dataset, split_id, metadata[dataset],
                                                   frame, labels, splits, args.seed,
                                                   official_hashes[(dataset, split_id)])
            plan["backend"] = args.backend
            run_provenance["dataset_receipt"] = receipt
            record = capture(prepared, target, plan, factory, options, run_provenance)
            json.dumps(record, allow_nan=False)  # Unsupported label types are split failures.
        except Exception as error:
            record = {**identity, "status": "failed", "reason": f"{type(error).__name__}: {error}",
                      "provenance": run_provenance}
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, allow_nan=False))
        temporary.replace(path)
        paths.append(path)
        print(json.dumps({**identity, "status": record.get("status", "ok"),
                          "reason": record.get("reason"), "record": str(path)}), flush=True)
    # Keep per-split records durable before constructing a replay bundle.
    bundle = {"schema_version": 1, "metadata": config,
              "records": [json.loads(path.read_text()) for path in paths]}
    (args.output / "probabilities.json").write_text(json.dumps(bundle, allow_nan=False))
    print(json.dumps({"attempted": len(paths), "requested": len(expected),
                      "full_official_inventory": len(expected) == 1446,
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
