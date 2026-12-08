"""Run and report the paired retained-feature benchmark on TabArena v0.1."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np

from . import discover_groups, rank_groups
from .tabarena_data import (
    MANIFEST_REVISION,
    MANIFEST_SHA256,
    OPENML_VERSION,
    load_manifest,
    load_task,
    official_indices,
    select_shard,
)

SEED = 1729
VALIDATION_FRACTION = 0.2
RANK_ROWS = 64
DONOR_ROWS = 4
PERMUTATIONS = 16
PREDICTION_BATCH_ROWS = 256
GROUP_THRESHOLD = 0.9
PROBABILITY_FLOOR = 1e-15
RANKERS = ("toolkit", "permutation", "sage")


class IneligibleSplit(ValueError):
    """The requested analysis is undefined for this official split."""


def _row_loss(y, predictions):
    if predictions.ndim == 1:
        return (y - predictions) ** 2
    selected = predictions[np.arange(len(y)), y]
    return -np.log(np.maximum(selected, PROBABILITY_FLOOR))


def _ranking_loss(y, predictions):
    return float(_row_loss(y, predictions).mean())


def held_out_loss(metric, y, predictions):
    if metric == "rmse":
        return float(np.sqrt(_ranking_loss(y, predictions)))
    if metric == "log_loss":
        from sklearn.metrics import log_loss

        return float(log_loss(y, predictions, labels=np.arange(predictions.shape[1])))
    if metric == "roc_auc":
        from sklearn.metrics import roc_auc_score

        if len(np.unique(y)) != 2 or predictions.shape[1] != 2:
            raise IneligibleSplit("Official binary test AUC needs both classes.")
        return float(1 - roc_auc_score(y, predictions[:, 1]))
    raise ValueError(f"Unsupported official metric: {metric}")


class PredictionCounter:
    """Use one class order and record actual bounded backend requests."""

    def __init__(self, model, n_classes):
        self.model = model
        self.n_classes = n_classes
        self.calls = 0
        self.rows = 0
        if n_classes and not np.array_equal(model.classes_, np.arange(n_classes)):
            raise ValueError("Backend classes differ from the ordered training labels.")

    def __call__(self, X):
        chunks = []
        for start in range(0, len(X), PREDICTION_BATCH_ROWS):
            frame = X.iloc[start:start + PREDICTION_BATCH_ROWS]
            self.calls += 1
            self.rows += len(frame)
            if self.n_classes:
                result = np.asarray(self.model.predict_proba(frame), dtype=float)
                if (
                    result.shape != (len(frame), self.n_classes)
                    or np.any(result < 0)
                    or not np.allclose(result.sum(axis=1), 1.0, atol=1e-5)
                ):
                    raise ValueError("Backend returned invalid classification probabilities.")
            else:
                result = np.asarray(self.model.predict(frame), dtype=float)
                if result.shape != (len(frame),):
                    raise ValueError("Backend must return one regression value per row.")
            if not np.isfinite(result).all():
                raise ValueError("Backend returned non-finite predictions.")
            chunks.append(result)
        return np.concatenate(chunks, axis=0)


def _inner_partition(X, y, split, seed):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    is_classification = split.task != "regression"
    if y.isna().any():
        raise IneligibleSplit("Official train contains missing labels.")
    try:
        fit, validation = train_test_split(
            np.arange(len(X)), test_size=VALIDATION_FRACTION, random_state=seed,
            stratify=y if is_classification else None,
        )
    except ValueError as error:
        raise IneligibleSplit(f"Cannot form inner train/validation split: {error}") from error
    rng = np.random.default_rng(seed)
    validation = np.sort(rng.choice(validation, min(RANK_ROWS, len(validation)), replace=False))
    donors = np.sort(rng.choice(fit, min(DONOR_ROWS, len(fit)), replace=False))
    encoder = LabelEncoder().fit(y.iloc[fit]) if is_classification else None
    if encoder is not None and not np.array_equal(np.unique(y), encoder.classes_):
        raise IneligibleSplit("Inner train does not contain all official training classes.")
    if encoder is not None and len(encoder.classes_) < 2:
        raise IneligibleSplit("Inner train has fewer than two classes.")
    return fit, validation, donors, encoder


def _rank(arm, model, n_classes, X_fit, X_val, y_val, make_background, seed):
    from .baselines import rank_permutation, rank_sage

    started = perf_counter()
    groups = discover_groups(X_fit, threshold=GROUP_THRESHOLD)
    if len(groups) < 2:
        raise IneligibleSplit(f"Only {len(groups)} eligible feature group remains.")
    predict = PredictionCounter(model, n_classes)
    diagnostics = {}
    budget = 1 + len(groups) * PERMUTATIONS
    if arm == "toolkit":
        result = rank_groups(
            predict, X_val, y_val, groups, _ranking_loss,
            background=make_background(), seed=seed,
            max_evaluations=budget, batch_rows=PREDICTION_BATCH_ROWS,
        )
        scores = result.scores
        diagnostics = {"paths": result.paths, "coalitions": result.coalitions}
    elif arm == "permutation":
        scores = rank_permutation(
            predict, X_val, y_val, groups, _ranking_loss, repeats=PERMUTATIONS, seed=seed,
        )
    elif arm == "sage":
        scores = rank_sage(
            predict, X_val, y_val, groups, _ranking_loss,
            background=make_background(), seed=seed,
            row_loss=_row_loss, diagnostics=diagnostics,
        )
    else:
        raise ValueError(f"Unknown ranking arm {arm}")
    if set(scores) != set(groups) or not all(np.isfinite(list(scores.values()))):
        raise ValueError("Ranking did not return one finite score per group.")
    ordered = sorted(groups, key=lambda name: -scores[name])
    retained = ordered[: (len(groups) + 1) // 2]
    member_columns = {column for name in retained for column in groups[name]}
    columns = [column for column in X_fit.columns if column in member_columns]
    elapsed = perf_counter() - started
    if arm == "permutation" and predict.rows != len(X_val) * budget:
        raise ValueError(f"Permutation scored {predict.rows} rows, expected {len(X_val) * budget}.")
    if arm == "toolkit" and predict.rows > len(X_val) * budget:
        raise ValueError("Toolkit exceeded the grouped permutation row budget.")
    return columns, {
        "ranking_seconds": elapsed,
        "scored_rows": predict.rows,
        "predictor_calls": predict.calls,
        "groups": groups,
        "group_ranking": ordered,
        "scores": {name: float(scores[name]) for name in ordered},
        "retained_columns": columns,
        "retained_groups": len(retained),
        "diagnostics": diagnostics,
    }


def _seed(split) -> int:
    return int(np.random.SeedSequence([SEED, split.task_id, split.repeat, split.fold])
               .generate_state(1)[0])


def _evaluate(split, data, create_model, backend, device, record):
    openml_task, X, y, provenance = data
    train, test, split_hash = official_indices(openml_task, split, len(X))
    X_train, y_train = X.iloc[train], y.iloc[train]
    seed = _seed(split)
    fit, validation, donor, encoder = _inner_partition(X_train, y_train, split, seed)
    n_classes = len(encoder.classes_) if encoder is not None else 0

    def encode(labels):
        if encoder is None:
            return np.asarray(labels, dtype=float)
        return encoder.transform(labels)

    def new_model():
        return create_model(backend, split.task, seed, device)

    X_fit = X_train.iloc[fit]
    X_val, y_val = X_train.iloc[validation], encode(y_train.iloc[validation])

    def make_background():
        return X_train.iloc[donor]

    record.update(provenance)
    record.update({
        "split_sha256": split_hash, "dataset_rows": len(X), "seed": seed, "sample": 0,
        "train_rows": len(train), "test_rows": len(test), "ranking_fit_rows": len(fit),
        "ranking_rows": len(validation), "donor_rows": len(donor),
        "rank_validation_positions": train[validation].tolist(),
        "background_positions": train[donor].tolist(),
    })
    ranker = new_model()
    started = perf_counter()
    ranker.fit(X_fit, encode(y_train.iloc[fit]))
    record["ranking_fit_seconds"] = perf_counter() - started
    deltas = {}
    record["arms"] = deltas
    selections = {"full": list(X_train.columns)}
    # Counterbalance where a backend has a one-time lazy initialization.
    arm_order = np.random.default_rng(seed).permutation(RANKERS).tolist()
    record["arm_order"] = arm_order
    group_map = None
    for arm in arm_order:
        record["stage"] = f"rank:{arm}"
        selections[arm], deltas[arm] = _rank(
            arm, ranker, n_classes, X_fit, X_val, y_val, make_background, seed,
        )
        inferred = deltas[arm]["groups"]
        if group_map is not None and inferred != group_map:
            raise ValueError("Feature group discovery changed between ranking arms.")
        group_map = inferred
    del ranker

    # Official test features and labels are first accessed after every ranking is frozen.
    record["stage"] = "official_test"
    y_test_raw = y.iloc[test]
    if y_test_raw.isna().any():
        raise IneligibleSplit("Official test contains missing labels.")
    if n_classes and not y_test_raw.isin(encoder.classes_).all():
        raise IneligibleSplit("Official test includes a label absent from official train.")
    X_test, y_test = X.iloc[test], encode(y_test_raw)
    y_train_encoded = encode(y_train)
    evidence = {
        "y_test": y_test, "official_train_positions": train, "official_test_positions": test,
    }
    for arm, columns in selections.items():
        record["stage"] = f"retained_evaluation:{arm}"
        started = perf_counter()
        fitted = new_model()
        fitted.fit(X_train.loc[:, columns], y_train_encoded)
        fit_seconds = perf_counter() - started
        started = perf_counter()
        predictions = PredictionCounter(fitted, n_classes)(X_test.loc[:, columns])
        prediction_seconds = perf_counter() - started
        deltas.setdefault(arm, {}).update({
            "held_out_loss": held_out_loss(split.metric, y_test, predictions),
            "refit_seconds": fit_seconds,
            "test_prediction_seconds": prediction_seconds,
            "retained_column_count": len(columns),
        })
        evidence[arm] = predictions
        del fitted
    return evidence


def _system_details():
    def command(*parts):
        try:
            return subprocess.check_output(parts, text=True, timeout=10, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    checkout = str(Path(__file__).parent)
    revision = command("git", "-C", checkout, "rev-parse", "HEAD")
    status = command("git", "-C", checkout, "status", "--porcelain", "--untracked-files=normal")
    managed_revision = os.environ.get("GFI_GIT_COMMIT")
    return {
        "git_commit": revision or managed_revision,
        # NUMS sends only committed project files and does not include .git.
        "git_dirty": bool(status) if status is not None else (False if managed_revision else None),
        "git_source": "checkout" if revision else ("managed-archive" if managed_revision else None),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device_name": command(
            "nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"
        ),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
    }


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args, splits):
    import sage  # noqa: F401
    import skexplain  # noqa: F401

    from . import baselines
    from .model_modes import IneligibleModelError, create_model, model_configuration

    if version("openml") != OPENML_VERSION:
        raise ValueError(f"Install openml=={OPENML_VERSION} for the official benchmark.")
    args.output.mkdir(parents=True, exist_ok=True)
    execution = _system_details()
    config = {
        "manifest_revision": MANIFEST_REVISION,
        "manifest_sha256": MANIFEST_SHA256,
        "backend": args.backend,
        "device": args.device,
        "model": model_configuration(args.backend, args.device),
        "versions": {
            name: version(name) for name in
            ("openml", "numpy", "pandas", "scikit-learn", "sage-importance", "scikit-explain")
        },
        "base_seed": SEED,
        "validation_fraction": VALIDATION_FRACTION,
        "max_ranking_rows": RANK_ROWS,
        "training_donors": DONOR_ROWS,
        "prediction_batch_rows": PREDICTION_BATCH_ROWS,
        "group_abs_spearman_threshold": GROUP_THRESHOLD,
        "permutation_repeats": PERMUTATIONS,
        "permutation_upstream_seed": baselines.PERMUTATION_UPSTREAM_SEED,
        "sage_batch_size": baselines.SAGE_BATCH_SIZE,
        "sage_max_permutations": baselines.SAGE_MAX_PERMUTATIONS,
        "sage_convergence_threshold": baselines.SAGE_CONVERGENCE_THRESHOLD,
        "ranking_probability_floor": PROBABILITY_FLOOR,
        "prediction_evidence_version": 2,
    }
    config_sha = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    for task_id, task_splits in groupby(splits, key=lambda split: split.task_id):
        data = None
        data_error = None
        for split in task_splits:
            path = args.output / f"{split.key}.json"
            if path.exists():
                prior = json.loads(path.read_text())
                if prior["config_sha256"] != config_sha:
                    raise ValueError(f"{path} already belongs to a different benchmark configuration.")
                if prior["status"] == "ok" or not args.retry_failed:
                    continue
            record = {
                "split": asdict(split), "key": split.key, "config": config,
                "config_sha256": config_sha, "execution": execution, "stage": "openml",
            }
            # Keep the attempt visible if the scheduler stops the worker or the
            # process is killed before the exception handler can write a result.
            _write_json(path, {
                **record, "status": "interrupted",
                "error": "Attempt started but no terminal split result was written.",
            })
            print(f"{args.backend} {split.key} started", flush=True)
            try:
                if data_error is not None:
                    raise data_error
                if data is None:
                    try:
                        data = load_task(task_id)
                    except Exception as error:
                        data_error = error
                        raise
                evidence = _evaluate(
                    split, data, create_model, args.backend, args.device, record
                )
                evidence_path = path.with_suffix(".npz")
                temporary = evidence_path.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, **evidence)
                temporary.replace(evidence_path)
                record["predictions_sha256"] = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
                record.update(status="ok", stage="complete")
            except (IneligibleSplit, IneligibleModelError) as error:
                record.update(status="ineligible", error=f"{type(error).__name__}: {error}")
            except Exception as error:
                record.update(status="failed", error=f"{type(error).__name__}: {error}")
            _write_json(path, record)
            print(f"{args.backend} {split.key} {record['status']} {record.get('error', '')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Local copy of the pinned official CSV.")
    modes = parser.add_subparsers(dest="command", required=True)
    workload = modes.add_parser("run")
    workload.add_argument("--backend", choices=("causilo", "kumo", "tabpfn"), required=True)
    workload.add_argument("--device", default="cuda")
    workload.add_argument("--output", type=Path, required=True)
    workload.add_argument("--task", type=int, action="append", default=[])
    workload.add_argument("--max-splits", type=int, help="Override coverage for an explicit pilot.")
    workload.add_argument("--shard", type=int, default=0)
    workload.add_argument("--shards", type=int, default=1)
    workload.add_argument("--retry-failed", action="store_true")
    report = modes.add_parser("report")
    report.add_argument("inputs", type=Path, nargs="+")
    report.add_argument("--verify-predictions", action="store_true")
    report.add_argument("--pool-status", type=Path, help="Attach saved NUMS status JSON for these results.")
    args = parser.parse_args()
    splits = load_manifest(args.manifest)
    if args.command == "report":
        from .tabarena_report import summarize

        pool_status = json.loads(args.pool_status.read_text()) if args.pool_status else None
        print(json.dumps(
            summarize(splits, args.inputs, args.verify_predictions, pool_status=pool_status),
            indent=2,
        ))
        return
    if not 0 <= args.shard < args.shards:
        parser.error("--shard must be between 0 and --shards - 1")
    if args.max_splits is not None and args.max_splits < 1:
        parser.error("--max-splits must be positive")
    available = {split.task_id for split in splits}
    if set(args.task) - available:
        parser.error(f"Unknown TabArena task IDs: {sorted(set(args.task) - available)}")
    if args.task:
        splits = [split for split in splits if split.task_id in args.task]
    splits = select_shard(splits, args.shard, args.shards)
    run(args, splits[: args.max_splits])


if __name__ == "__main__":
    main()
