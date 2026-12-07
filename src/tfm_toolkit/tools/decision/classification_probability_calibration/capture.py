"""Capture one prepared estimator's probabilities from a frozen partition plan.

No provider-specific inference lives here. --factory names a sklearn-compatible
constructor; ordinary backend setup and model terms are the caller's concern.
Run inside the approved compute allocation, not on the submission host.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .calibration import probabilities
from .partition import normalized_times


def row_hash(rows):
    """Official export convention: original ordered positions, little-endian int64."""
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def validate_plan(plan, frame):
    """Require a complete partition of official train and an untouched test."""
    keys = ("official_train_ids", "model_fit_ids", "calibration_ids", "test_ids")
    for key in keys:
        rows = plan[key]
        if (not rows or any(type(i) is not int or i < 0 or i >= len(frame) for i in rows)
                or len(set(rows)) != len(rows)):
            raise ValueError(f"{key} must contain unique bounded row positions.")
    official, fit, cal, test = (set(plan[key]) for key in keys)
    if fit & cal or official & test or fit | cal != official:
        raise ValueError("Fit/calibration must partition official train and be disjoint from test.")
    # Budget lists are nested positions in one fixed calibration pool.
    previous = set()
    for budget in ("128", "512", "full"):
        if budget not in plan["budgets"]:
            continue
        rows = plan["budgets"][budget]
        if (not rows or any(type(i) is not int or i < 0 or i >= len(cal) for i in rows)
                or len(set(rows)) != len(rows) or not previous.issubset(rows)):
            raise ValueError("Budgets must be nonempty, bounded, unique and nested.")
        if budget == "full" and set(rows) != set(range(len(cal))):
            raise ValueError("full must contain the complete eligible calibration pool.")
        if budget != "full" and len(rows) > int(budget):
            raise ValueError("Realized labels cannot exceed the declared budget.")
        previous = set(rows)
    regime = plan["regime"]
    required_rows = plan["official_train_ids"] + plan["test_ids"]
    if regime == "grouped":
        groups = frame[plan["group_column"]]
        if groups.iloc[required_rows].isna().any():
            raise ValueError("Group metadata must not be missing.")
        parts = [set(groups.iloc[plan[key]]) for key in ("model_fit_ids", "calibration_ids", "test_ids")]
        if any(parts[i] & parts[j] for i in range(3) for j in range(i)):
            raise ValueError("Groups must be disjoint across fit, calibration and test.")
        for rows in plan["budgets"].values():
            ids = np.asarray(plan["calibration_ids"])[rows]
            chosen = set(groups.iloc[ids])
            expected = {i for i in plan["calibration_ids"] if groups.iloc[i] in chosen}
            if set(ids) != expected:
                raise ValueError("Grouped budgets must retain intact groups.")
    elif regime == "temporal":
        parsed, _ = normalized_times(frame[plan["time_column"]].iloc[required_rows])
        times = pd.Series(parsed, index=required_rows)
        if not (times.loc[plan["model_fit_ids"]].max() < times.loc[plan["calibration_ids"]].min()
                and times.loc[plan["calibration_ids"]].max() < times.loc[plan["test_ids"]].min()):
            raise ValueError("Temporal partitions must be strictly past-only.")
        calibration_times = times.loc[plan["calibration_ids"]].reset_index(drop=True)
        if not calibration_times.is_monotonic_increasing:
            raise ValueError("Temporal calibration rows must be in chronological order.")
        for rows in plan["budgets"].values():
            if rows != list(range(len(rows))):
                raise ValueError("Temporal budgets must be chronological prefixes of the pool.")
            if (len(rows) < len(calibration_times)
                    and calibration_times.iloc[len(rows)-1] >= calibration_times.iloc[len(rows)]):
                raise ValueError("Temporal budgets must not split a tied timestamp block.")
    elif regime != "iid":
        raise ValueError("Unknown split regime.")


def capture(frame, target, plan, factory, options, provenance):
    validate_plan(plan, frame)
    features = frame.drop(columns=[target] + plan.get("exclude_columns", []))
    labels = frame[target]
    model = factory(**options)
    started = time.perf_counter()
    prepare = getattr(model, "prepare_proba", None)
    if callable(prepare):
        predict = prepare(features.iloc[plan["model_fit_ids"]], labels.iloc[plan["model_fit_ids"]])
        classes = None
        interface = "prepared_backend"
    else:
        model.fit(features.iloc[plan["model_fit_ids"]], labels.iloc[plan["model_fit_ids"]])
        predict = model.predict_proba
        classes = list(model.classes_)
        interface = "sklearn_estimator"
    fit_seconds = time.perf_counter() - started
    if not callable(predict):
        raise ValueError("Prepared probability backend must return a callable.")
    outputs = {}
    timings = {}
    for part in ("calibration", "test"):
        ids = plan[f"{part}_ids"]
        started = time.perf_counter()
        scores = predict(features.iloc[ids])
        timings[f"{part}_predict_seconds"] = time.perf_counter() - started
        # Preserve explicit score-column identity when a provider returns a frame.
        if isinstance(scores, pd.DataFrame):
            if not scores.index.equals(features.iloc[ids].index):
                raise ValueError("Provider score DataFrame must retain query row identity.")
            if classes is None:
                classes = list(scores.columns)
            scores = probabilities(scores, classes)
        elif classes is None:
            raise ValueError("Prepared backend must declare class columns in a probability DataFrame.")
        scores = np.asarray(scores)
        if scores.shape != (len(ids), len(classes)):
            raise ValueError("Provider must return one probability row per query and one column per class.")
        scores = probabilities(pd.DataFrame(scores, columns=classes))
        outputs[f"p_{part}"] = scores.tolist()
        outputs[f"y_{part}"] = labels.iloc[ids].tolist()
    record = {key: plan[key] for key in ("backend", "dataset", "split_id", "regime",
               "official_train_ids", "model_fit_ids", "calibration_ids", "test_ids", "budgets")}
    record["official_train_row_sha256"] = row_hash(plan["official_train_ids"])
    record["official_test_row_sha256"] = row_hash(plan["test_ids"])
    for optional in ("selection_folds", "budget_exclusions"):
        if optional in plan:
            record[optional] = plan[optional]
    if plan["regime"] == "grouped":
        record["calibration_groups"] = frame[plan["group_column"]].iloc[plan["calibration_ids"]].tolist()
    elif plan["regime"] == "temporal":
        _, record["calibration_times"] = normalized_times(
            frame[plan["time_column"]].iloc[plan["calibration_ids"]])
    record.update(classes=[x.item() if isinstance(x, np.generic) else x for x in classes],
                  provenance=provenance, model_options=options, provider_interface=interface,
                  timings={"model_fit_seconds": fit_seconds, **timings}, **outputs)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Authorized parquet table")
    parser.add_argument("--target", required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--factory", required=True, help="module:constructor")
    parser.add_argument("--model-options", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    module, name = args.factory.split(":")
    provenance = json.loads(args.provenance.read_text())
    provenance["job_id"] = os.environ.get("SLURM_JOB_ID", provenance.get("job_id"))
    provenance["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    provenance["plan_sha256"] = hashlib.sha256(args.plan.read_bytes()).hexdigest()
    provenance["dependencies"] = {name: importlib.metadata.version(name)
                                  for name in ("numpy", "pandas", "scikit-learn")}
    record = capture(pd.read_parquet(args.data), args.target, json.loads(args.plan.read_text()),
                     getattr(importlib.import_module(module), name),
                     json.loads(args.model_options.read_text()), provenance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schema_version": 1, "metadata": provenance,
                                      "records": [record]}, indent=2, allow_nan=False))
    print(args.output)


if __name__ == "__main__":
    main()
