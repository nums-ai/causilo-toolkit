"""Recompute official pilot errors and p95 from saved requests on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from .metrics import score_predictions


def rescore(path):
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("Prediction artifact is empty.")
    if frame.duplicated(["arm", "query_position"]).any():
        raise ValueError("Duplicate arm/query requests in prediction artifact.")
    if frame.target.isna().any():
        raise ValueError("Prediction artifact contains missing targets.")
    timing_path = Path(path).with_name("latency-requests.csv")
    timing = pd.read_csv(timing_path) if timing_path.exists() else None
    if timing is not None and (set(timing.arm) != set(frame.arm)
            or timing.duplicated(["arm", "request_position"]).any()):
        raise ValueError("Timing artifact arm set or request identities differ from predictions.")
    reference = None
    scores = {}
    for arm, rows in frame.groupby("arm"):
        rows = rows.sort_values("query_position")
        if not np.array_equal(rows.query_position.to_numpy(), np.arange(len(rows))):
            raise ValueError("Each arm must contain every contiguous query position.")
        identity = rows[["query_position", "target"]].reset_index(drop=True)
        if reference is None:
            reference = identity
        elif not identity.equals(reference):
            raise ValueError("Arms do not share the same held-out query positions and targets.")
        latency = rows.latency_ms
        if latency.notna().any() and (not np.isfinite(latency).all() or (latency <= 0).any()):
            raise ValueError("Timed arms require a positive finite latency for every query.")
        if timing is not None:
            timed = timing[timing.arm.eq(arm)].sort_values("request_position")
            expected_count = max(30, len(rows))
            if (len(timed) != expected_count
                    or not np.array_equal(timed.request_position, np.arange(expected_count))
                    or not np.array_equal(timed.query_position, np.arange(expected_count) % len(rows))
                    or not np.isfinite(timed.latency_ms).all() or (timed.latency_ms <= 0).any()
                    or not np.array_equal(timed.latency_ms.iloc[:len(rows)].to_numpy(), latency.to_numpy())):
                raise ValueError("Timing artifact must preserve quality requests and complete cyclic latency samples.")
            latency = timed.latency_ms
        tasks = rows.task_type.unique().tolist() if "task_type" in rows else ["regression"]
        if len(tasks) != 1:
            raise ValueError("An arm must declare a single task type.")
        task = tasks[0]
        if task == "regression":
            prediction, classes = rows.prediction.astype(float), None
        else:
            if "classes" not in rows or rows.classes.nunique() != 1:
                raise ValueError("Probability artifacts must declare one explicit class order.")
            classes = json.loads(rows.classes.iloc[0])
            prediction = pd.DataFrame([json.loads(value) for value in rows.prediction],
                                      index=rows.index, columns=classes)
        normalization = (rows.probability_normalization.unique().tolist()
                         if "probability_normalization" in rows else ["none"])
        if len(normalization) != 1 or normalization[0] not in ("none", "float64_rows"):
            raise ValueError("Prediction artifacts must declare one known probability normalization.")
        result = score_predictions(rows.target, prediction, task=task, classes=classes,
                                   normalize_probabilities=normalization[0] == "float64_rows")
        if task == "regression":
            result["rmse"] = result["error"]
        scores[arm] = {**result,
                       "queries": len(rows), "timing_requests": len(latency), "p95_single_query_ms": float(np.quantile(latency, .95)) if latency.notna().all() else None}
    return {"latency_file_sha256": hashlib.sha256(timing_path.read_bytes()).hexdigest() if timing is not None else None,
            "prediction_file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "scores": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = rescore(args.predictions)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
