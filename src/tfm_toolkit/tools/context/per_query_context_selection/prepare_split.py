"""Export one Data Foundry official regression partition for the GPU pilot.

Run in the approved remote CPU environment. This keeps outer partitions intact
and checks ordered row hashes against the exact pinned result manifest.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

DATA_REVISION = "2ecfe882ccfb814fc27c4de10a64ceefd5d7655c"
SPLIT_MANIFEST_SHA256 = "9d384edf87b010b02bd1317e30c2b88db378b9d8d73558256f5c651c5b855d84"


def row_hash(rows):
    """Hash explicit little-endian int64 ordered positions; encoding is declared."""
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def inner_plan(task, fold, *, seed=42, max_validation_rows=None):
    """Use the pinned task's own group/unit/time/gap-aware inner splitter."""
    roles = task.split_roles
    if task.regime == "temporal" and roles.time is None:
        raise ValueError("Temporal task lacks a time role; refusing random inner validation.")
    if task.regime == "grouped" and not roles.group and not roles.unit:
        raise ValueError("Grouped task lacks group/unit identities for inner validation.")
    fraction = min(.2, max_validation_rows / len(fold.train)) if max_validation_rows is not None else .2
    fit, validation = task.validation_split(fold.train, fraction=fraction, random_state=seed)
    lookup = {int(row): i for i, row in enumerate(fold.train)}
    local_fit = [lookup[int(row)] for row in fit]
    local_validation = [lookup[int(row)] for row in validation]
    boundaries = {}
    raw = task.container.dataset.iloc[fold.train]
    if roles.group:
        boundaries["group"] = pd.factorize(pd.MultiIndex.from_frame(raw[list(roles.group)]))[0].tolist()
    if roles.unit:
        boundaries["unit"] = pd.factorize(raw[roles.unit], use_na_sentinel=False)[0].tolist()
    times = (json.loads(raw[roles.time].to_json(orient="values", date_format="iso"))
             if roles.time is not None else None)
    from .inner_validation import validate_folds
    # Verify each independent group/unit boundary, not just their joint key.
    for groups in boundaries.values():
        validate_folds(len(fold.train), [(local_fit, local_validation)], groups=groups)
    validate_folds(len(fold.train), [(local_fit, local_validation)],
                   regime="temporal" if task.regime == "temporal" else "iid", times=times)
    return {"generator": "DataFoundry.BenchmarkTask.validation_split", "fraction": fraction, "seed": seed,
            "max_validation_rows_requested": max_validation_rows,
            "regime": task.regime, "roles": roles.to_dict(), "boundary_groups": boundaries,
            "times": times, "folds": [{"train": local_fit, "validation": local_validation}],
            "train_source_sha256": row_hash(fit), "validation_source_sha256": row_hash(validation)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--license", required=True, help="Reviewed dataset license URL or identifier")
    parser.add_argument("--inner-max-validation-rows", type=int, help="Request a smaller source-generated inner holdout; whole group/time units may exceed it")
    parser.add_argument("--manifest", required=True, help="Pinned official split-results.csv")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.inner_max_validation_rows is not None and args.inner_max_validation_rows < 30:
        parser.error("Inner validation row target must be at least 30")
    from data_foundry.collections import BEYOND_ARENA
    if BEYOND_ARENA.source.revision != DATA_REVISION:
        raise ValueError("Installed Data Foundry uses a different BeyondArena revision.")
    container = BEYOND_ARENA.get_dataset(args.dataset, verify=True)
    task = container.task()
    task_type = {"regression": "regression", "binary_classification": "binary",
                 "multiclass_classification": "multiclass"}[task.problem_type]
    task_view = task.to_dict()
    classes = None if task_type == "regression" else pd.Index(task.classes)
    folds = [f for f in task.folds() if f.repeat == args.repeat and f.fold == args.fold]
    if len(folds) != 1:
        raise ValueError("Requested official partition not found exactly once.")
    fold = folds[0]
    if np.intersect1d(fold.train, fold.test).size:
        raise ValueError("Official train/test positions overlap.")
    manifest_path = Path(args.manifest)
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != SPLIT_MANIFEST_SHA256:
        raise ValueError("Split manifest does not match the pinned official revision.")
    manifest = pd.read_csv(manifest_path)
    split_id = f"{task.name}/r{args.repeat}f{args.fold}"
    matched = manifest[manifest.dataset.eq(task.name) & manifest.split_id.eq(split_id)]
    if len(matched) != 2 or set(matched["mode"]) != {"light", "default"}:
        raise ValueError("Partition is not present exactly once per mode in the official manifest.")
    for name, rows in (("train", fold.train), ("test", fold.test)):
        if set(matched[f"{name}_row_sha256"]) != {row_hash(rows)}:
            raise ValueError(f"Official ordered {name} row hash does not match Data Foundry.")
    plan = inner_plan(task, fold, max_validation_rows=args.inner_max_validation_rows)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    from .feature_io import feature_schema, encode_features
    schema = None
    for name, rows in (("train", fold.train), ("test", fold.test)):
        frame = task.X(rows).copy()
        if schema is None:
            schema = feature_schema(frame)
        frame = encode_features(frame, schema)
        if "target" in frame:
            raise ValueError("Feature name target conflicts with exported label column.")
        labels = task.y(rows)
        if classes is not None:
            labels = classes.get_indexer(labels)
            if (labels < 0).any():
                raise ValueError("Task class metadata does not contain an observed label.")
        frame["target"] = np.asarray(labels)
        frame.to_csv(output / f"{name}.csv", index=False)
    metadata = {"dataset": task.name, "revision": DATA_REVISION,
                "split_id": split_id, "partition": task.regime,
                "license": args.license, "data_foundry_version": version("data-foundry"),
                "row_hash_encoding": "little-endian-int64-bytes",
                "train_row_sha256": row_hash(fold.train), "test_row_sha256": row_hash(fold.test),
                "official_manifest_hash_verified": True,
                "official_manifest_sha256": SPLIT_MANIFEST_SHA256,
                "task_type": task_type,
                "classes": list(range(len(classes))) if classes is not None else None,
                "original_classes": task_view.get("classes"), "feature_schema": schema,
                "train_positions": fold.train.tolist(), "test_positions": fold.test.tolist(),
                "task_view": task_view}
    metadata["inner_validation"] = plan
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    summary = {k: v for k, v in metadata.items() if k not in (
        "train_positions", "test_positions", "task_view", "inner_validation")}
    summary["inner_validation"] = {"generator": plan["generator"],
        "train_rows": len(plan["folds"][0]["train"]),
        "validation_rows": len(plan["folds"][0]["validation"]),
        "train_source_sha256": plan["train_source_sha256"],
        "validation_source_sha256": plan["validation_source_sha256"]}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
