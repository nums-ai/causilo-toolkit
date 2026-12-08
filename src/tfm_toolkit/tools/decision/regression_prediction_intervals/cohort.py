"""Replay a declared run ledger and aggregate splits then datasets equally.

This produces descriptive evidence, never an automatic adoption decision.
Ledger entries retain rejected/unrun splits and missing route denominators.
"""

import argparse
import json
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import evaluate
from .protocol import verify_partition_provenance
from .manifest import INVENTORY_SHA256

METRICS = ("coverage", "scaled_width", "scaled_interval_score", "lower_miss_rate", "upper_miss_rate")


def evaluate_cohort(ledger, root):
    policy = ledger.get("provenance_policy", "descriptive")
    if policy not in {"descriptive", "strict"}:
        raise ValueError("provenance_policy must be descriptive or strict.")
    inventory = None
    if policy == "strict":
        inventory = json.loads((root / ledger["inventory"]).read_text())
        digest = hashlib.sha256(json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if digest != INVENTORY_SHA256:
            raise ValueError("Strict replay requires the complete pinned inventory without edits.")
        expected_splits = {(r["dataset"],r["split_id"]):r for r in inventory["splits"]}
    attempts = []
    dataset_values = defaultdict(list)
    identities = set()
    for entry in ledger["runs"]:
        identity = (entry["backend"], entry["dataset"], entry["split_id"])
        if identity in identities:
            raise ValueError(f"Duplicate split/backend in ledger: {identity}")
        identities.add(identity)
        record = dict(entry)
        if entry["status"] != "ready":
            attempts.append(record)
            continue
        try:
            prediction_path = root / entry["predictions"]
            frame = pd.read_csv(prediction_path)
            metadata = json.loads((root / entry["metadata"]).read_text())
            if policy == "strict":
                expected = expected_splits[(entry["dataset"],entry["split_id"])]
                if entry["regime"] != expected["regime"]:
                    raise ValueError("Declared regime does not match the pinned inventory.")
                record["provenance_audit"] = verify_partition_provenance(frame, metadata, expected, seed=inventory["seed"])
            else:
                record["provenance_audit"] = "unverified: descriptive replay only"
            result = evaluate(frame)
            grid_audit=metadata.get("quantile_grid_audit")
            if grid_audit:
                result["capture_quantile_grid_audit"]=grid_audit
                if grid_audit.get("status")!="verified" or "native_nested" not in result["results"]:
                    reason=("live grid audit has no complete saved grid" if grid_audit.get("status")=="verified" else
                        f"live grid capture {grid_audit.get('status')}: {grid_audit.get('reason','incomplete coherence audit')}")
                    result["results"]["native_nested"]={"uncertainty_source":"native_quantiles",
                        "tool":{"rejected":reason}}
                    result["diagnostic_operating_grid"]["native_nested"]=[{"nominal":v,"rejected":reason}
                        for v in (.8,.85,.875,.9,.925,.95)]
                    result["matched_coverage_width_diagnostic"]["native_nested"]={"coverage":.9,"unavailable":reason}
                    result["slices"].pop("native_nested",None)
            record.update(status="evaluated", evaluation=result, provenance=metadata)
            for route, values in result["results"].items():
                if "rejected" in values:
                    continue
                arms = {"tool": values["tool"]} if "tool" in values else {"raw": values}
                if "mapie" in values:
                    arms["mapie"] = values["mapie"]
                if "mapie_default_asymmetric" in values:
                    arms["mapie_default_asymmetric"] = values["mapie_default_asymmetric"]
                for arm, measurements in arms.items():
                    if "rejected" in measurements:
                        continue
                    dataset_values[(entry["backend"], route, arm, entry["regime"], entry["dataset"])].append(measurements)
        except (ValueError, OSError, KeyError) as error:
            record.update(status="rejected", reason=str(error))
        attempts.append(record)
    datasets = []
    across_datasets = defaultdict(list)
    for (backend, route, arm, regime, dataset), values in sorted(dataset_values.items()):
        averages = {m: float(np.mean([v[m] for v in values])) for m in METRICS}
        record = dict(backend=backend, route=route, arm=arm, regime=regime, dataset=dataset,
                      evaluated_splits=len(values), evaluated_rows=sum(v["rows"] for v in values), **averages)
        datasets.append(record)
        across_datasets[(backend, route, arm, regime)].append(record)
    aggregate = []
    for (backend, route, arm, regime), values in sorted(across_datasets.items()):
        aggregate.append(dict(backend=backend, route=route, arm=arm, regime=regime,
                              datasets=len(values), dataset_names=[v["dataset"] for v in values],
                              evaluated_splits=sum(v["evaluated_splits"] for v in values),
                              **{m:float(np.mean([v[m] for v in values])) for m in METRICS}))
    inventory_coverage = {"status": "unverified"}
    if inventory is not None:
        backends = ledger.get("backends", sorted({r[0] for r in identities}))
        expected_pairs = {(b,d,s) for b in backends for d,s in expected_splits}
        inventory_coverage = {"expected_backend_splits": len(expected_pairs),
                              "undeclared_backend_splits": len(expected_pairs-identities),
                              "unexpected_backend_splits": len(identities-expected_pairs)}
    return {"scope": ledger.get("scope", "unspecified"), "provenance_policy": policy,
            "inventory_coverage": inventory_coverage,
            "aggregation": "splits equally within dataset; datasets equally within backend/route/arm/regime",
            "declared_attempts": len(attempts), "attempts": attempts, "dataset_metrics": datasets,
            "aggregate_metrics": aggregate,
            "gate_status": "not assessed: needs full inventory reconciliation, paired uncertainty, independent-unit slice support, matched-coverage comparator selection and serving audit"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    args = parser.parse_args()
    ledger = json.loads(args.ledger.read_text())
    print(json.dumps(evaluate_cohort(ledger, args.ledger.parent), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
