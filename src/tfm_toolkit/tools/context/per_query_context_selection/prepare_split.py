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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--license", required=True, help="Reviewed dataset license URL or identifier")
    parser.add_argument("--manifest", required=True, help="Pinned official split-results.csv")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from data_foundry.collections import BEYOND_ARENA
    if BEYOND_ARENA.source.revision != DATA_REVISION:
        raise ValueError("Installed Data Foundry uses a different BeyondArena revision.")
    container = BEYOND_ARENA.get_dataset(args.dataset, verify=True)
    task = container.task()
    if task.problem_type != "regression":
        raise ValueError("The current pilot exporter supports regression only.")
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
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("train", fold.train), ("test", fold.test)):
        frame = task.X(rows).copy()
        if "target" in frame:
            raise ValueError("Feature name target conflicts with exported label column.")
        frame["target"] = task.y(rows).to_numpy()
        frame.to_csv(output / f"{name}.csv", index=False)
    metadata = {"dataset": task.name, "revision": DATA_REVISION,
                "split_id": split_id, "partition": task.regime,
                "license": args.license, "data_foundry_version": version("data-foundry"),
                "row_hash_encoding": "little-endian-int64-bytes",
                "train_row_sha256": row_hash(fold.train), "test_row_sha256": row_hash(fold.test),
                "official_manifest_hash_verified": True,
                "official_manifest_sha256": SPLIT_MANIFEST_SHA256,
                "train_positions": fold.train.tolist(), "test_positions": fold.test.tolist(),
                "task_view": task.to_dict()}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metadata.items() if k not in ("train_positions", "test_positions", "task_view")}, indent=2))


if __name__ == "__main__":
    main()
