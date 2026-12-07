"""Inventory the official windows and batch counts without running a model."""

import argparse
import json
from pathlib import Path

from .gift_eval import DATA_REVISION, GIFT_REVISION, _signature, load_dataset, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gift-repo", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--configuration", action="append")
    parser.add_argument("--layout-only", action="store_true",
                        help="Read official dataset dimensions and minimum history lengths without hashing targets")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    names = manifest(args.gift_repo)
    selected = args.configuration or names
    if len(selected) != len(set(selected)) or not set(selected).issubset(names):
        parser.error("Select unique official configurations")
    rows = {}
    for name in selected:
        data = load_dataset(args.gift_repo.resolve(), args.data_root.resolve(), name)
        series = len(data.hf_dataset) * data.target_dim
        horizon, windows = int(data.prediction_length), int(data.windows)
        groups = (series + args.batch_size - 1) // args.batch_size
        row = {
            "series": series, "origins_per_series": windows, "horizon": horizon,
            "minimum_first_history": int(data._min_series_length) - horizon * windows,
            "series_windows": series * windows, "batch_groups": groups,
            "batches_per_replay": groups * windows,
        }
        if not args.layout_only:
            split, plan, observed_groups = _signature(data, name, args.batch_size, include_groups=True)
            if observed_groups != groups:
                raise ValueError(f"Calculated and observed batch groups differ for {name}")
            row.update(split_sha256=split, batch_plan_sha256=plan)
        rows[name] = row
    result = {
        "data_revision": DATA_REVISION, "gift_revision": GIFT_REVISION,
        "batch_size": args.batch_size, "layout_only": args.layout_only, "configurations": rows,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
