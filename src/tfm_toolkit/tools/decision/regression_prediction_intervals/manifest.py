"""Build the full pinned inventory before any test outcomes are evaluated."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

EXPORT_REVISION = "ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb"
EXPORT_SHA256 = "9d384edf87b010b02bd1317e30c2b88db378b9d8d73558256f5c651c5b855d84"
METADATA_REVISION = "51f76f86f6d9550560d315da80d3f805b2c6697e"
METADATA_SHA256 = "5158cfa427771ee76302e764aafc649aabdc675aabc21dd65a93dafb265c1208"
INVENTORY_SHA256 = "0215dbcd5c267be7d5eacbac5ec2185d29ea29edc1789a8a23891e989d37a284"


def build_manifest(split_export: Path, metadata: Path):
    for path, expected in ((split_export, EXPORT_SHA256), (metadata, METADATA_SHA256)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Pinned source hash mismatch: {path}")
    with metadata.open(newline="") as stream:
        policies = {r["dataset_name"] + "/" + r["split_index"]: r for r in csv.DictReader(stream)}
    inventory = {}
    with split_export.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["task_type"] != "regression":
                continue
            key = row["split_id"]
            identity = row["train_row_sha256"], row["test_row_sha256"]
            if key in inventory and inventory[key] != identity:
                raise ValueError(f"Inconsistent official row hashes: {key}")
            inventory[key] = identity
    if len(inventory) != 554 or len({k.split('/')[0] for k in inventory}) != 44:
        raise ValueError("Expected all 44 regression datasets and 554 splits.")
    splits = []
    for key, (train_hash, test_hash) in sorted(inventory.items()):
        policy = policies[key]
        regime = "group_time" if policy["group_time_on"] else {
            "random": "iid", "grouped": "group", "temporal": "temporal"}[policy["task_type"]]
        train_rows = int(policy["num_instances_train"])
        ineligible = regime == "iid" and math.ceil(.2 * train_rows) < 50
        splits.append({"dataset": policy["dataset_name"], "split_id": policy["split_index"],
                       "regime": regime, "group_on": policy["group_on"],
                       "time_on": policy["time_on"], "group_time_on": policy["group_time_on"],
                       "train_rows": train_rows, "test_rows": int(policy["num_instances_test"]),
                       "official_train_sha256": train_hash, "official_test_sha256": test_hash,
                       "status": "ineligible" if ineligible else "not_run",
                       "reason": "20% calibration has fewer than 50 rows" if ineligible else
                       "needs data/provenance/eligibility and backend execution"})
    return {"export_revision": EXPORT_REVISION, "metadata_revision": METADATA_REVISION,
            "source_hashes": {"split_export": EXPORT_SHA256, "metadata": METADATA_SHA256},
            "dataset_count": 44, "split_count": 554, "seed": 42,
            "preflight_ineligible": sum(r["status"] == "ineligible" for r in splits), "splits": splits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_export", type=Path)
    parser.add_argument("metadata", type=Path)
    args = parser.parse_args()
    print(json.dumps(build_manifest(args.split_export, args.metadata), indent=2))


if __name__ == "__main__":
    main()
