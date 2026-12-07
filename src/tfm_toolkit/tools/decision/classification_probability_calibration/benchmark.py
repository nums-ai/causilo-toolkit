"""Evaluate identical saved probabilities with train-only calibration.

Input is JSON: ``{schema_version: 1, metadata: {...}, records: [...]}``.
Each successful record declares backend/dataset/split_id/regime, classes,
model_fit_ids/calibration_ids/test_ids, p_calibration/y_calibration/p_test/y_test,
budgets (128/512/full -> calibration positions), and provenance. Failure records
declare status=failed|ineligible and reason instead of probability arrays.
Optional selection_folds maps each budget to [{train: [...], valid: [...]}].
Non-IID folds additionally require calibration_groups or calibration_times,
respectively, aligned to the complete calibration_ids (not budget-local order).
No inference or model fitting occurs here. Run large evaluations on bounded
remote CPU allocations, not the control machine.

For full captures, use --capture-dir instead of --input. The capture directory
contains record-index.json: {schema_version: 1, metadata: {...}, records:
[{backend, dataset, split_id, path: "records/<name>.json"}, ...]}. Record paths
must remain inside that directory. Only one record's probabilities and
reliability rows are retained at once; reliability.json is written incrementally.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pandas as pd

from .calibration import EPSILON, PROBABILITY_SUM_TOLERANCE, ProbabilityCalibrator, loss, probabilities
from .capture import row_hash

PINNED_REVISION = "ec07168e1df86ba4b008ab6c11fdc2056f1f8ffb"
PINNED_SPLIT_SHA256 = "9d384edf87b010b02bd1317e30c2b88db378b9d8d73558256f5c651c5b855d84"
BACKENDS = ("causilo", "kumo", "tabpfn")
BUDGETS = ("128", "512", "full")
BASELINES = ("raw", "sigmoid", "isotonic", "temperature", "flexible", "conventional_policy")
PROVENANCE_FIELDS = ("model_version", "execution_mode", "device", "job_id", "git_commit", "seed")
BIN_EDGES = np.linspace(0, 1, 11)


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _strict_json(content):
    return json.loads(content, object_pairs_hook=_unique_json_object)


class CaptureRecords:
    """Read one indexed record at a time, binding hashes to the parsed bytes.

    The complete lightweight index is validated before reading record contents.
    ``record_hashes`` accumulates identities/paths/content hashes, never arrays.
    Iteration is single-use so a second pass cannot silently mix file revisions.
    """
    def __init__(self, directory):
        self.directory = Path(directory).resolve(strict=True)
        if not self.directory.is_dir():
            raise ValueError("capture-dir must be a directory.")
        index_path = self._record_path("record-index.json")
        content = index_path.read_bytes()
        index = _strict_json(content)
        if not isinstance(index, dict) or index.get("schema_version") != 1:
            raise ValueError("Expected capture index schema_version 1.")
        self.metadata = index.get("metadata", {})
        if not isinstance(self.metadata, dict):
            raise ValueError("Capture index metadata must be an object.")
        entries = index.get("records")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Capture index needs at least one attempted split.")
        self.index_sha256 = hashlib.sha256(content).hexdigest()
        self.record_hashes = []
        self._entries = []
        self._iterated = False
        seen_keys, seen_paths = set(), set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("Capture index entries must be objects.")
            identity = {key: entry.get(key) for key in ("backend", "dataset", "split_id")}
            if not all(isinstance(value, str) and value for value in identity.values()):
                raise ValueError("Capture index entries require backend, dataset and split_id strings.")
            key = tuple(identity.values())
            if key in seen_keys:
                raise ValueError("Duplicate backend/dataset/split records in capture index.")
            path = entry.get("path")
            resolved = self._record_path(path)
            if resolved == index_path:
                raise ValueError("A capture record cannot be its own index.")
            if resolved in seen_paths:
                raise ValueError("Duplicate record paths in capture index.")
            seen_keys.add(key)
            seen_paths.add(resolved)
            expected_hash = entry.get("sha256")
            if expected_hash is not None and (not isinstance(expected_hash, str)
                    or len(expected_hash) != 64 or any(c not in "0123456789abcdef" for c in expected_hash)):
                raise ValueError("Invalid frozen record SHA256 in capture index.")
            self._entries.append({**identity, "path": path, "resolved": resolved,
                                  "expected_sha256": expected_hash})

    def _record_path(self, value):
        if not isinstance(value, str) or not value or "\\" in value:
            raise ValueError("Capture record paths must be relative paths inside capture-dir.")
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Capture record paths must be relative paths inside capture-dir.")
        resolved = (self.directory / relative).resolve(strict=True)
        if not resolved.is_relative_to(self.directory) or not resolved.is_file():
            raise ValueError("Capture record paths must identify files inside capture-dir.")
        return resolved

    def __iter__(self):
        if self._iterated:
            raise ValueError("CaptureRecords is single-use; construct a new reader for another replay.")
        self._iterated = True
        for entry in self._entries:
            path = self._record_path(entry["path"])
            if path != entry["resolved"]:
                raise ValueError("Capture record path changed after index validation.")
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if entry["expected_sha256"] is not None and digest != entry["expected_sha256"]:
                raise ValueError("Capture record differs from its frozen index SHA256.")
            record = _strict_json(content)
            if (not isinstance(record, dict)
                    or any(record.get(key) != entry[key] for key in ("backend", "dataset", "split_id"))):
                raise ValueError("Capture index identity differs from its record content.")
            self.record_hashes.append({**{key: entry[key] for key in ("backend", "dataset", "split_id", "path")},
                                       "sha256": digest})
            yield record
            # Drop the previous arrays before requesting/reading the next file.
            del record, content

    def reproduction(self):
        if len(self.record_hashes) != len(self._entries):
            raise ValueError("Capture reproduction hashes require a complete replay.")
        hashes = {"index_sha256": self.index_sha256, "record_content_sha256": self.record_hashes}
        combined = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
        return {"input_sha256": hashlib.sha256(combined).hexdigest(), **hashes}


def read_official_manifest(path):
    """Verify the export bytes, not a caller's claim that a pilot is complete."""
    content = Path(path).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != PINNED_SPLIT_SHA256:
        raise ValueError("Official split export does not match the pinned SHA256.")
    rows = csv.DictReader(content.decode().splitlines())
    pairs = {(row["dataset"], row["split_id"]) for row in rows
             if row["task_type"] in ("binary", "multiclass", "classification")}
    if len(pairs) != 1446 or len({dataset for dataset, _ in pairs}) != 98:
        raise ValueError("Pinned classification manifest must contain 98 datasets / 1446 splits.")
    return pairs


def read_official_partition_hashes(path):
    read_official_manifest(path)
    result = {}
    for row in csv.DictReader(Path(path).open()):
        if row["task_type"] not in ("binary", "multiclass", "classification"):
            continue
        key = row["dataset"], row["split_id"]
        hashes = row["train_row_sha256"], row["test_row_sha256"]
        if key in result and result[key] != hashes:
            raise ValueError("Pinned configurations disagree on official partition row hashes.")
        result[key] = hashes
    return result


def verify_official_partitions(record, official_hashes):
    """Check original ordered partitions, not just a matching split name."""
    train = _ids(record["official_train_ids"], "official_train_ids")
    fit = _ids(record["model_fit_ids"], "model_fit_ids")
    calibration = _ids(record["calibration_ids"], "calibration_ids")
    test = _ids(record["test_ids"], "test_ids")
    if (set(train) != set(fit) | set(calibration) or len(fit.intersection(calibration))
            or len(train.intersection(test))):
        raise ValueError("Fit/calibration must partition the official training rows.")
    # String coercion could otherwise turn a different row-ID representation
    # into a plausible int64 digest. Official positions are JSON integers.
    if any(type(i) is not int or i < 0 for field in
           ("official_train_ids", "model_fit_ids", "calibration_ids", "test_ids")
           for i in record[field]):
        raise ValueError("Official row positions must be nonnegative JSON integers.")
    actual = row_hash(record["official_train_ids"]), row_hash(record["test_ids"])
    expected = official_hashes[(record["dataset"], record["split_id"])]
    if actual != expected:
        raise ValueError("Saved probabilities use different official train/test row hashes.")


def _ids(values, name):
    index = pd.Index(values)
    if not len(index) or not index.is_unique or index.hasnans:
        raise ValueError(f"{name} must be nonempty, unique, and non-missing.")
    return index


def _selection_metadata(record, size):
    """Parse only explicitly provided metadata; never infer groups or time."""
    result = {}
    for key in ("calibration_groups", "calibration_times"):
        if key not in record:
            continue
        values = record[key]
        if not isinstance(values, list) or len(values) != size:
            raise ValueError(f"{key} must align to the complete calibration_ids.")
        if pd.Series(values).isna().any():
            raise ValueError(f"{key} must not contain missing values.")
        if key == "calibration_groups":
            try:
                set(values)
            except TypeError as error:
                raise ValueError("calibration_groups must contain hashable group IDs.") from error
            result[key] = np.asarray(values, dtype=object)
        else:
            numeric = [isinstance(value, (int, float)) and not isinstance(value, bool)
                       for value in values]
            if all(numeric):
                parsed = np.asarray(values, dtype=float)
                if not np.isfinite(parsed).all():
                    raise ValueError("calibration_times must be finite.")
            elif not any(numeric) and all(isinstance(value, str) for value in values):
                try:
                    parsed = pd.to_datetime(values, utc=True, errors="raise").to_numpy()
                except (ValueError, TypeError) as error:
                    raise ValueError("calibration_times must be comparable timestamps.") from error
                if pd.isna(parsed).any():
                    raise ValueError("calibration_times must not contain missing timestamps.")
            else:
                raise ValueError("calibration_times must be all numeric or all timestamp strings.")
            result[key] = parsed
    return result


def _validate_selection_folds(record, budget, selected, metadata):
    """Check budget-local positions against full-pool group/time metadata."""
    folds_by_budget = record.get("selection_folds", {})
    if set(folds_by_budget) - set(record["budgets"]):
        raise ValueError("selection_folds must refer to declared calibration budgets.")
    if budget not in folds_by_budget:
        return
    folds = folds_by_budget[budget]
    if not isinstance(folds, list) or not folds:
        raise ValueError("selection_folds must contain nonempty train/valid folds.")
    regime = record["regime"]
    required = {"grouped": "calibration_groups", "temporal": "calibration_times"}.get(regime)
    if required and required not in metadata:
        raise ValueError(f"{regime} selection_folds require {required}.")
    selected = np.asarray(selected, dtype=int)
    seen_validation = set()
    for fold in folds:
        if not isinstance(fold, dict) or set(fold) != {"train", "valid"}:
            raise ValueError("Each selection fold must declare only train and valid positions.")
        for name in ("train", "valid"):
            positions = fold[name]
            if (not isinstance(positions, list) or not positions
                    or any(isinstance(value, bool) or not isinstance(value, int) for value in positions)
                    or len(set(positions)) != len(positions)
                    or min(positions) < 0 or max(positions) >= len(selected)):
                raise ValueError("Selection fold positions must be unique budget-local integers.")
        train, valid = set(fold["train"]), set(fold["valid"])
        if train & valid or seen_validation & valid:
            raise ValueError("Selection folds must be disjoint with no repeated validation rows.")
        seen_validation |= valid
        train_pool = selected[fold["train"]]
        valid_pool = selected[fold["valid"]]
        if regime == "grouped":
            groups = metadata[required]
            if set(groups[train_pool]) & set(groups[valid_pool]):
                raise ValueError("Selection fold train and valid groups must be disjoint.")
        elif regime == "temporal":
            times = metadata[required]
            if times[train_pool].max() >= times[valid_pool].min():
                raise ValueError("Temporal selection folds require every train time before valid time.")


def validate_record(record):
    """Validate leakage and shape before any calibration or test scoring."""
    for key in ("backend", "dataset", "split_id", "regime", "provenance"):
        if key not in record:
            raise ValueError(f"Missing record field {key}.")
    if record["regime"] not in ("iid", "grouped", "temporal"):
        raise ValueError("regime must be iid, grouped, or temporal.")
    for field in PROVENANCE_FIELDS:
        if field not in record["provenance"] or record["provenance"][field] is None:
            raise ValueError(f"Missing provenance {field}.")
    if record.get("status", "ok") != "ok":
        if record["status"] not in ("failed", "ineligible") or not record.get("reason"):
            raise ValueError("Failure/ineligible records require a status and reason.")
        return None
    fit = _ids(record["model_fit_ids"], "model_fit_ids")
    calibration = _ids(record["calibration_ids"], "calibration_ids")
    test = _ids(record["test_ids"], "test_ids")
    if (len(fit.intersection(calibration)) or len(fit.intersection(test))
            or len(calibration.intersection(test))):
        raise ValueError("Model fit, calibration, and official test IDs must be disjoint.")
    classes = pd.Index(record["classes"])
    pc = pd.DataFrame(record["p_calibration"], index=calibration, columns=classes)
    pt = pd.DataFrame(record["p_test"], index=test, columns=classes)
    probabilities(pc)
    probabilities(pt, classes)
    yc = pd.Series(record["y_calibration"], index=calibration)
    yt = pd.Series(record["y_test"], index=test)
    for labels in (yc, yt):
        if labels.isna().any() or not labels.isin(classes).all():
            raise ValueError("Labels must belong to all declared class columns.")
    budgets = record["budgets"]
    if set(budgets) - set(BUDGETS):
        raise ValueError("Unknown calibration budget.")
    selection_metadata = _selection_metadata(record, len(calibration))
    previous = set()
    for budget in BUDGETS:
        if budget not in budgets:
            if budget == "full":
                raise ValueError("The full calibration-pool budget is required.")
            reason = record.get("budget_exclusions", {}).get(budget)
            if not reason:
                raise ValueError(f"Missing {budget} budget requires budget_exclusions reason.")
            continue
        positions = budgets[budget]
        if (not positions or any(isinstance(x, bool) or not isinstance(x, int) for x in positions)
                or len(set(positions)) != len(positions)
                or min(positions) < 0 or max(positions) >= len(calibration)):
            raise ValueError("Budget positions must be unique valid calibration positions.")
        selected = set(positions)
        if not previous.issubset(selected):
            raise ValueError("Calibration budgets must be nested.")
        if record["regime"] == "iid" and budget != "full" and len(positions) != int(budget):
            raise ValueError("IID budgets must realize the requested label count exactly.")
        if record["regime"] != "iid" and budget != "full" and len(positions) > int(budget):
            raise ValueError("Grouped/temporal realized labels must not exceed the budget.")
        if budget == "full" and selected != set(range(len(calibration))):
            raise ValueError("full must use the complete eligible calibration pool.")
        _validate_selection_folds(record, budget, positions, selection_metadata)
        previous = selected
    return fit, pc, yc, pt, yt


def metrics(p, y, classes):
    """Brier is mean(sum_k (p_k - 1[y=k])**2), range [0,2]."""
    encoded = pd.Index(classes).get_indexer(y)
    onehot = np.eye(len(classes))[encoded]
    return {"log_loss": loss(p, encoded),
            "brier": float(np.square(p-onehot).sum(axis=1).mean()),
            "accuracy": float((p.argmax(axis=1) == encoded).mean())}


def classwise_reliability(p, y, classes):
    """Ten fixed-width bins, [left,right), with probability 1 in the last bin."""
    rows = []
    encoded = pd.Index(classes).get_indexer(y)
    for column, label in enumerate(classes):
        observed = encoded == column
        assigned = np.minimum((p[:, column] * 10).astype(int), 9)
        for bucket in range(10):
            mask = assigned == bucket
            count = int(mask.sum())
            rows.append({"class_index": column, "class_label": label,
                         "class_test_support": int(observed.sum()), "bin": bucket,
                         "left": float(BIN_EDGES[bucket]), "right": float(BIN_EDGES[bucket+1]),
                         "count": count,
                         "mean_probability": float(p[mask, column].mean()) if count else None,
                         "observed_frequency": float(observed[mask].mean()) if count else None})
    return rows


def evaluate_record(record, *, seed=19):
    prepared = validate_record(record)
    identity = {key: record[key] for key in ("backend", "dataset", "split_id", "regime")}
    if prepared is None:
        return [], [], [{**identity, "status": record["status"], "reason": record["reason"]}]
    fit_ids, pc, yc, pt, yt = prepared
    scores, reliability, failures = [], [], []
    methods = ("raw", "sigmoid", "isotonic", "temperature",
               "beta" if len(pc.columns) == 2 else "dirichlet", "conventional_policy", "blend")
    for budget in BUDGETS:
        if budget not in record["budgets"]:
            failures.append({**identity, "budget": budget, "status": "ineligible",
                             "reason": record["budget_exclusions"][budget]})
            continue
        selected = record["budgets"][budget]
        folds = record.get("selection_folds", {}).get(budget)
        cv_splits = None if folds is None else [(fold["train"], fold["valid"]) for fold in folds]
        for method in methods:
            try:
                calibrator = ProbabilityCalibrator(method, seed=seed)
                start = time.perf_counter()
                kwargs = {"model_fit_ids": fit_ids}
                # Parent adds regime-aware OOF folds to the core API; keep this
                # explicit so older cores cannot silently certify non-IID runs.
                kwargs.update(regime=record["regime"], cv_splits=cv_splits)
                calibrator.fit(pc.iloc[selected], yc.iloc[selected], **kwargs)
                fit_seconds = time.perf_counter()-start
                out = calibrator.transform(pt)
                warm = []
                for _ in range(3):
                    start = time.perf_counter()
                    calibrator.transform(pt)
                    warm.append(time.perf_counter()-start)
                score = {**identity, "budget": budget, "method": method,
                         "policy": "flexible" if method in ("beta", "dirichlet") else method,
                         "n_calibration_labels": len(selected),
                         "class_support": calibrator.class_support_.tolist(),
                         "fallback_reason": calibrator.fallback_reason_,
                         "selection": calibrator.selection_,
                         "fit_seconds": fit_seconds,
                         "warm_batch_seconds_median": float(np.median(warm)),
                         "warm_batch_seconds_p95": float(np.quantile(warm, .95)),
                         "test_rows": len(pt), **metrics(out.to_numpy(), yt, pc.columns)}
                scores.append(score)
                reliability.extend({**identity, "budget": budget, "method": method, **row}
                                   for row in classwise_reliability(out.to_numpy(), yt, pc.columns))
            except Exception as error:
                failures.append({**identity, "budget": budget, "method": method,
                                 "status": "failed", "reason": f"{type(error).__name__}: {error}"})
    return scores, reliability, failures


def paired_relative(rows, candidate, reference, *, metric="log_loss", seed=19, bootstrap=2000):
    """Split ratios, then mean within dataset, then equal dataset macro mean.

    Ratios use max(reference, 1e-12). Paired bootstrap samples dataset means,
    preserving pairing and all splits inside each sampled dataset.
    """
    candidate_rows = {(row["dataset"], row["split_id"]): row for row in rows
                      if (row["policy"], row["budget"]) == candidate}
    reference_rows = {(row["dataset"], row["split_id"]): row for row in rows
                      if (row["policy"], row["budget"]) == reference}
    common = sorted(candidate_rows.keys() & reference_rows.keys())
    by_dataset = {}
    near_zero = set()
    for key in common:
        a, b = candidate_rows[key][metric], reference_rows[key][metric]
        if b <= EPSILON:
            near_zero.add(key)
        by_dataset.setdefault(key[0], []).append((a-b) / max(b, EPSILON))
    means = np.array([np.mean(values) for values in by_dataset.values()])
    if not len(means):
        return {"macro_relative_change": None, "ci95": None, "datasets": 0, "splits": 0,
                "near_zero_reference_splits": 0, "near_zero_reference_datasets": 0}
    rng = np.random.default_rng(seed)
    # Small batches avoid a bootstrap x dataset temporary for huge manifests.
    samples = [float(rng.choice(means, size=len(means), replace=True).mean())
               for _ in range(bootstrap)]
    return {"macro_relative_change": float(means.mean()),
            "ci95": np.quantile(samples, [.025, .975]).tolist(),
            "datasets": len(means), "splits": len(common),
            "near_zero_reference_splits": len(near_zero),
            "near_zero_reference_datasets": len({dataset for dataset, _ in near_zero})}


def _common_rows(rows, budget):
    """Use one cohort across all fixed policies and the candidate."""
    policies = set(BASELINES) | {"blend"}
    keys = None
    for policy in policies:
        found = {(r["dataset"], r["split_id"]) for r in rows
                 if r["budget"] == budget and r["policy"] == policy}
        keys = found if keys is None else keys & found
    return [r for r in rows if (r["dataset"], r["split_id"]) in (keys or set())]


def aggregate_scores(scores):
    """Absolute proper scores by backend/regime/budget/policy, datasets equal."""
    groups = {}
    for row in scores:
        key = tuple(row[k] for k in ("backend", "regime", "budget", "policy"))
        groups.setdefault(key, []).append(row)
    results = []
    for key, rows in sorted(groups.items()):
        datasets = sorted({row["dataset"] for row in rows})
        result = dict(zip(("backend", "regime", "budget", "policy"), key))
        result.update(datasets=len(datasets), splits=len(rows),
                      fallback_events=sum(row["fallback_reason"] is not None for row in rows),
                      calibration_label_count_min=min(row["n_calibration_labels"] for row in rows),
                      calibration_label_count_max=max(row["n_calibration_labels"] for row in rows))
        for metric in ("log_loss", "brier", "accuracy", "fit_seconds", "warm_batch_seconds_median"):
            result[metric] = float(np.mean([np.mean([row[metric] for row in rows if row["dataset"] == dataset])
                                            for dataset in datasets]))
        results.append(result)
    return results


def aggregate_datasets(scores):
    """Keep every fixed baseline's absolute per-dataset scores visible."""
    keys = ("backend", "regime", "dataset", "budget", "policy")
    groups = {}
    for row in scores:
        key = tuple(row[name] for name in keys)
        groups.setdefault(key, []).append(row)
    results = []
    for key, rows in sorted(groups.items()):
        result = dict(zip(keys, key))
        result["splits"] = len(rows)
        result["fallback_events"] = sum(row["fallback_reason"] is not None for row in rows)
        for metric in ("log_loss", "brier", "accuracy", "n_calibration_labels"):
            result[metric] = float(np.mean([row[metric] for row in rows]))
        results.append(result)
    return results


def summarize(scores, records, failures, expected=None, *, seed=19, bootstrap=2000,
              partitions_verified=False, source_boundaries_verified=False):
    """Report pilot results without claiming full benchmark success."""
    keys = [(r["backend"], r["dataset"], r["split_id"]) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate backend/dataset/split records are not allowed.")
    observed_backends = sorted({r["backend"] for r in records})
    reports = {}
    for backend in sorted(set(BACKENDS) | set(observed_backends)):
        rows = [row for row in scores if row["backend"] == backend]
        backend_records = [r for r in records if r["backend"] == backend]
        attempted = {(r["dataset"], r["split_id"]) for r in backend_records}
        fixed = _common_rows(rows, "128")
        # Strongest fixed policy uses the same 128-label cohort for all methods.
        conventional = {policy: paired_relative(fixed, (policy, "128"), ("raw", "128"),
                                                seed=seed, bootstrap=bootstrap)
                        for policy in BASELINES}
        viable = {policy: result["macro_relative_change"] for policy, result in conventional.items()
                  if result["macro_relative_change"] is not None}
        strongest = min(viable, key=viable.get) if viable else None
        comparisons = {}
        if strongest is not None:
            comparisons["128_vs_strongest_fixed"] = paired_relative(
                fixed, ("blend", "128"), (strongest, "128"), seed=seed, bootstrap=bootstrap)
            comparisons["128_brier_vs_strongest_fixed"] = paired_relative(
                fixed, ("blend", "128"), (strongest, "128"), metric="brier", seed=seed, bootstrap=bootstrap)
        regime_reports = {}
        for regime in ("iid", "grouped", "temporal"):
            regime_rows = [r for r in rows if r["regime"] == regime]
            regime_reports[regime] = paired_relative(
                regime_rows, ("blend", "128"), ("raw", "128"), seed=seed, bootstrap=bootstrap)
        # Select the 512-label reference as a fixed policy on the *paired*
        # all-policy cohort. Never choose a different comparator per dataset.
        paired_rows = _common_rows(_common_rows(rows, "128"), "512")
        reference_scores = {policy: paired_relative(
            paired_rows, (policy, "512"), ("raw", "512"), seed=seed, bootstrap=bootstrap)
                            for policy in BASELINES}
        viable512 = {p: v["macro_relative_change"] for p, v in reference_scores.items()
                     if v["macro_relative_change"] is not None}
        reference512 = min(viable512, key=viable512.get) if viable512 else None
        label_efficiency = paired_relative(
            paired_rows, ("blend", "128"), (reference512 or "raw", "512"),
            seed=seed, bootstrap=bootstrap)
        full_manifest = (expected is not None and len(expected) == 1446
                         and len({d for d, _ in expected}) == 98)
        full_attempt = full_manifest and attempted == expected
        complete_methods = not any(f["backend"] == backend and f["status"] == "failed" for f in failures)
        selection_covered = not any(row["fallback_reason"] == "selection_folds_unavailable" for row in rows)
        successful = {(row["dataset"], row["split_id"]) for row in rows
                      if row["budget"] == "full" and row["policy"] == "blend"}
        # An attempted but unsupported split is a coverage result, not evidence
        # that the complete Success Criterion has been verified on that split.
        complete_coverage = expected is not None and successful == expected
        quality = (strongest is not None
                   and comparisons["128_vs_strongest_fixed"]["macro_relative_change"] <= -.02
                   and comparisons["128_brier_vs_strongest_fixed"]["macro_relative_change"] <= .01
                   and all(v["macro_relative_change"] is None or v["macro_relative_change"] <= .02
                           for v in regime_reports.values())
                   and label_efficiency["macro_relative_change"] is not None
                   and label_efficiency["macro_relative_change"] <= .01)
        reports[backend] = {
            "attempted_datasets": len({d for d, _ in attempted}), "attempted_splits": len(attempted),
            "expected_datasets": 98, "expected_splits": 1446, "full_manifest_attempted": full_attempt,
            "successful_splits_by_budget": {budget: len({(r["dataset"], r["split_id"]) for r in rows
                                                         if r["budget"] == budget and r["policy"] == "blend"})
                                            for budget in BUDGETS},
            "strongest_fixed_policy_128": strongest, "fixed_policies_128_vs_raw": conventional,
            "comparisons": comparisons, "regime_128_vs_raw": regime_reports,
            "strongest_fixed_policy_512_paired": reference512,
            "label_efficiency_128_vs_512": label_efficiency,
            "selection_folds_covered": selection_covered, "all_methods_completed": complete_methods,
            "all_official_splits_scored": complete_coverage,
            "official_partitions_verified": partitions_verified,
            "source_regimes_and_calibration_boundaries_verified": source_boundaries_verified,
            "criterion_status": ("met" if quality else "not_met")
                                if (full_attempt and complete_coverage and complete_methods
                                    and partitions_verified and source_boundaries_verified) else "unverified",
            "measured_thresholds_pass_on_observed_cohort": bool(quality),
        }
    return {"scope": "full" if expected is not None else "pilot",
            "criterion_status": "met" if all(reports[b]["criterion_status"] == "met" for b in BACKENDS)
                                else "unverified" if any(reports[b]["criterion_status"] == "unverified" for b in BACKENDS)
                                else "not_met",
            "backends": reports,
            "aggregates_by_backend_regime_budget_policy": aggregate_scores(scores),
            "per_dataset_scores": aggregate_datasets(scores),
            "relative_rule": "mean within dataset of split relative changes, then equal dataset mean; denominator max(reference,1e-12)",
            "near_zero_reference_rule": "reference <= 1e-12; counts reported for each paired comparison",
            "brier_definition": "mean over rows of sum over classes squared probability error; range [0,2]",
            "bootstrap": {"unit": "paired dataset", "replicates": bootstrap, "seed": seed},
            "reliability_bins": BIN_EDGES.tolist(), "epsilon": EPSILON,
            "probability_sum_tolerance": PROBABILITY_SUM_TOLERANCE,
            "probability_canonicalization": "float64 row normalization for raw and every calibrator"}


def _write_plots(output, reliability):
    """Write raw/blend classwise reliability SVGs, one per split and budget."""
    grouped = {}
    for row in reliability:
        if row["method"] in ("raw", "blend"):
            key = (row["backend"], row["dataset"], row["split_id"], row["budget"])
            grouped.setdefault(key, []).append(row)
    directory = output / "reliability-plots"
    directory.mkdir(exist_ok=True)
    for key, rows in grouped.items():
        classes = sorted({r["class_index"] for r in rows})
        width, panel = 320, 300
        chunks = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width*len(classes)}" height="{panel}">',
                  '<rect width="100%" height="100%" fill="white"/>']
        for i, column in enumerate(classes):
            x0, y0 = i*width+45, 250
            chunks.extend([f'<path d="M{x0},30 V{y0} H{x0+220}" fill="none" stroke="black"/>',
                           f'<path d="M{x0},{y0} L{x0+220},30" stroke="#999" stroke-dasharray="4"/>',
                           f'<text x="{x0}" y="20" font-size="12">Class index {column}; raw blue, blend red</text>'])
            for method, color in (("raw", "#2769a6"), ("blend", "#b74135")):
                points = [r for r in rows if r["class_index"] == column and r["method"] == method and r["count"]]
                coords = " ".join(f'{x0+220*r["mean_probability"]:.3f},{y0-220*r["observed_frequency"]:.3f}' for r in points)
                chunks.append(f'<polyline points="{coords}" fill="none" stroke="{color}"/>')
                for r in points:
                    chunks.append(f'<circle cx="{x0+220*r["mean_probability"]:.3f}" cy="{y0-220*r["observed_frequency"]:.3f}" r="3" fill="{color}"/>')
            chunks.extend([f'<text x="{x0}" y="275" font-size="12">Mean predicted probability (0 to 1)</text>',
                           f'<text x="{x0}" y="292" font-size="10">y: observed class frequency (0 to 1)</text>'])
        chunks.append("</svg>")
        name = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
        (directory / f"{name}.svg").write_text("\n".join(chunks))
        (directory / f"{name}.json").write_text(json.dumps({"backend": key[0], "dataset": key[1],
                                                         "split_id": key[2], "budget": key[3]}))


def _check_benchmark_environment():
    if importlib.metadata.version("scikit-learn") != "1.9.1":
        raise RuntimeError("The frozen benchmark requires scikit-learn==1.9.1.")


def _replay_records(records, *, expected=None, official_hashes=None, source_verifier=None,
                    seed=19, bootstrap=2000, reliability_sink=None):
    """Common scoring/gates for in-memory bundles and bounded record streams."""
    _check_benchmark_environment()
    scores, reliability, failures = [], [], []
    record_metadata, records_provenance = [], []
    seen = set()
    partition_checks_succeeded = official_hashes is not None
    source_checks_succeeded = source_verifier is not None
    for record in records:
        key = tuple(record[k] for k in ("backend", "dataset", "split_id"))
        if key in seen:
            raise ValueError("Duplicate backend/dataset/split records are not allowed.")
        seen.add(key)
        if expected is not None and (record["dataset"], record["split_id"]) not in expected:
            raise ValueError("A record is not in the pinned official classification manifest.")
        record_metadata.append({k: record.get(k) for k in
                                ("backend", "dataset", "split_id", "regime", "status", "reason")})
        records_provenance.append({**{k: record.get(k) for k in ("backend", "dataset", "split_id", "regime")},
                                   "provenance": record.get("provenance")})
        record_reliability = []
        try:
            if official_hashes is not None and record.get("status", "ok") == "ok":
                try:
                    verify_official_partitions(record, official_hashes)
                except Exception:
                    partition_checks_succeeded = False
                    raise
            if source_verifier is not None and record.get("status", "ok") == "ok":
                try:
                    if source_verifier(record) is not True:
                        raise ValueError("Source verifier did not confirm this record.")
                except Exception:
                    source_checks_succeeded = False
                    raise
            result = evaluate_record(record, seed=seed)
            scores.extend(result[0])
            record_reliability = result[1]
            failures.extend(result[2])
            del result
        except Exception as error:
            failures.append({**{k: record.get(k) for k in ("backend", "dataset", "split_id", "regime")},
                             "status": "failed", "reason": f"{type(error).__name__}: {error}"})
        if reliability_sink is None:
            reliability.extend(record_reliability)
        else:
            reliability_sink(record_reliability)
        del record, record_reliability
    if not seen:
        raise ValueError("The benchmark needs at least one attempted split.")
    result = {"summary": summarize(scores, record_metadata, failures, expected, seed=seed, bootstrap=bootstrap,
                                 partitions_verified=partition_checks_succeeded,
                                 source_boundaries_verified=source_checks_succeeded),
              "scores": scores, "failures": failures, "records_provenance": records_provenance}
    if reliability_sink is None:
        result["reliability"] = reliability
    return result


def run(bundle, *, expected=None, official_hashes=None, source_verifier=None, seed=19, bootstrap=2000):
    """Replay a small in-memory bundle, retaining the existing result API."""
    if bundle.get("schema_version") != 1:
        raise ValueError("Expected bundle schema_version 1.")
    return _replay_records(bundle["records"], expected=expected, official_hashes=official_hashes,
                           source_verifier=source_verifier, seed=seed, bootstrap=bootstrap)


def run_capture(capture_dir, output, *, expected=None, official_hashes=None,
                source_verifier=None, seed=19, bootstrap=2000):
    """Stream a capture into reliability.json/plots; return only scalar results.

    Scores/provenance/failures remain available in the returned object. Instead
    of a reliability list, ``stream`` records its on-disk path and row count.
    A failed index/content check raises; it never certifies a partial replay.
    """
    source = CaptureRecords(capture_dir)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "reliability.json"
    temporary = output / "reliability.json.partial"
    row_count = 0
    with temporary.open("w") as stream:
        stream.write("[")

        def write_reliability(rows):
            nonlocal row_count
            for row in rows:
                if row_count:
                    stream.write(",\n")
                json.dump(row, stream, allow_nan=False)
                row_count += 1
            _write_plots(output, rows)

        result = _replay_records(source, expected=expected, official_hashes=official_hashes,
                                 source_verifier=source_verifier, seed=seed, bootstrap=bootstrap,
                                 reliability_sink=write_reliability)
        stream.write("]\n")
    temporary.replace(target)
    result["stream"] = {"reliability_path": str(target), "reliability_rows": row_count,
                        "input": source.reproduction(), "metadata": source.metadata}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path)
    inputs.add_argument("--capture-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--official-splits", type=Path)
    parser.add_argument("--asset-root", type=Path, help="Verify source regimes, labels and capture plan")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--metadata-sha256")
    parser.add_argument("--metadata-revision")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--source-commit", help="Submitted Git SHA when executing a source archive")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    expected = read_official_manifest(args.official_splits) if args.official_splits else None
    official_hashes = read_official_partition_hashes(args.official_splits) if args.official_splits else None
    source_options = (args.asset_root, args.metadata, args.metadata_sha256, args.metadata_revision)
    source_verifier = None
    if any(source_options):
        if not all(source_options) or official_hashes is None:
            parser.error("Source verification requires asset root, metadata/hash/revision and official splits.")
        from .source import load_metadata, saved_source_verifier
        source_verifier = saved_source_verifier(args.asset_root,
            load_metadata(args.metadata, args.metadata_sha256), official_hashes, seed=args.seed)
    if args.capture_dir:
        result = run_capture(args.capture_dir, args.output, expected=expected, official_hashes=official_hashes,
                             source_verifier=source_verifier, seed=args.seed, bootstrap=args.bootstrap)
        input_hashes = result["stream"]["input"]
        metadata = result["stream"]["metadata"]
    else:
        content = args.input.read_bytes()
        bundle = json.loads(content)
        result = run(bundle, expected=expected, official_hashes=official_hashes, source_verifier=source_verifier,
                     seed=args.seed, bootstrap=args.bootstrap)
        input_hashes = {"input_sha256": hashlib.sha256(content).hexdigest()}
        metadata = bundle.get("metadata", {})
    from .source import resolve_source_commit
    commit = resolve_source_commit(args.source_commit, required=False)
    try:
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True,
                                            stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        dirty = None
    result["reproduction"] = {**input_hashes,
                              "manifest_revision": PINNED_REVISION,
                              "manifest_sha256": PINNED_SPLIT_SHA256 if expected is not None else None,
                              "source_metadata_sha256": args.metadata_sha256,
                              "source_metadata_revision": args.metadata_revision,
                              "metadata": metadata, "git_commit": commit, "git_dirty": dirty,
                              "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                                for name in ("calibration.py", "benchmark.py")},
                              "python": platform.python_version(),
                              "packages": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn")}}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in result.items():
        (args.output / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False))
    if "reliability" in result:
        _write_plots(args.output, result["reliability"])
    print(json.dumps({"criterion_status": result["summary"]["criterion_status"],
                      "scores": len(result["scores"]), "failures": len(result["failures"]),
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
