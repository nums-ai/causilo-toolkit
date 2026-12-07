"""Aggregate paired benchmark results without fitting or downloading models."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .tabarena_data import MANIFEST_SHA256, split_fingerprint

RELATIVE_LOSS_FLOOR = 1e-6
BOOTSTRAP_SEED = 7937
BOOTSTRAP_RESAMPLES = 2_000
ARMS = ("toolkit", "permutation", "sage", "full")


def _verify_evidence(record, path):
    from .tabarena import held_out_loss

    data = path.with_suffix(".npz").read_bytes()
    if hashlib.sha256(data).hexdigest() != record["predictions_sha256"]:
        raise ValueError(f"Prediction evidence checksum mismatch for {path}.")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as evidence:
        y = evidence["y_test"]
        if y.shape != (record["test_rows"],):
            raise ValueError(f"Prediction evidence has wrong test row count for {path}.")
        if record["config"].get("prediction_evidence_version", 1) >= 2:
            train = evidence["official_train_positions"]
            test = evidence["official_test_positions"]
            if (
                train.shape != (record["train_rows"],)
                or test.shape != y.shape
                or split_fingerprint(train, test, record["dataset_rows"]) != record["split_sha256"]
            ):
                raise ValueError(f"Official split fingerprint mismatch for {path}.")
            validation = record["rank_validation_positions"]
            donors = record["background_positions"]
            if (
                len(set(validation)) != len(validation) or len(validation) != record["ranking_rows"]
                or len(set(donors)) != len(donors) or len(donors) != record["donor_rows"]
                or not np.isin(validation, train).all() or not np.isin(donors, train).all()
                or np.intersect1d(validation, donors).size
            ):
                raise ValueError(f"Ranking validation or donor positions violate the split for {path}.")
        for arm in ARMS:
            measured = held_out_loss(record["split"]["metric"], y, evidence[arm])
            if not np.isclose(measured, record["arms"][arm]["held_out_loss"], atol=1e-12):
                raise ValueError(f"Saved {arm} predictions disagree with {path}.")


def _p95(samples):
    return float(np.quantile(samples, .95))


def _interval(samples):
    return np.quantile(samples, (.025, .975)).tolist()


def _paired_summary(datasets, comparator):
    paired_loss = []
    paired_times = []
    for splits in datasets.values():
        toolkit = np.array([split["arms"]["toolkit"]["held_out_loss"] for split in splits])
        baseline = np.array([split["arms"][comparator]["held_out_loss"] for split in splits])
        paired_loss.append(float((toolkit - baseline).mean()
                                 / max(float(baseline.mean()), RELATIVE_LOSS_FLOOR)))
        if comparator != "full":
            paired_times.append((
                np.array([split["arms"]["toolkit"]["ranking_seconds"] for split in splits]),
                np.array([split["arms"][comparator]["ranking_seconds"] for split in splits]),
            ))
    loss = np.asarray(paired_loss)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(loss), size=(BOOTSTRAP_RESAMPLES, len(loss)))
    medians = np.median(loss[draws], axis=1)
    wins = np.count_nonzero(loss < 0)
    result = {
        "datasets": len(loss),
        "median_relative_loss_change": float(np.median(loss)),
        "median_relative_loss_change_95pct_interval": _interval(medians),
        "wins": int(wins),
        "ties": int(np.count_nonzero(loss == 0)),
        "losses": int(np.count_nonzero(loss > 0)),
        "win_fraction": float(wins / len(loss)),
        "win_fraction_95pct_interval": _interval((loss[draws] < 0).mean(axis=1)),
        "relative_loss_change_by_task_id": dict(zip(datasets, loss.tolist())),
    }
    if paired_times:
        def p95_reduction(indices):
            first = np.concatenate([paired_times[i][0] for i in indices])
            second = np.concatenate([paired_times[i][1] for i in indices])
            return 1 - _p95(first) / _p95(second)

        result["p95_ranking_time_reduction"] = p95_reduction(range(len(loss)))
        result["p95_ranking_time_reduction_95pct_interval"] = _interval([
            p95_reduction(indices) for indices in draws
        ])
    return result


def _completed_pool_receipt(status: dict) -> dict:
    """Read only completion and source provenance from NUMS status JSON."""
    summary = status.get("summary", {})
    commit = summary.get("commit", "")
    if (
        status.get("action") != "status" or not status.get("terminal")
        or status.get("state") != "COMPLETED"
        or str(status.get("exit_code")) not in {"0", "0:0"}
        or not status.get("run") or not status.get("job_id")
        or len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit)
    ):
        raise ValueError("Expected NUMS status JSON from a successfully completed Pool run.")
    return {"request_id": status["run"], "job_id": str(status["job_id"]), "git_commit": commit}


def summarize(
    splits, directories: list[Path], verify_predictions: bool = False, *, pool_status: dict | None = None
):
    receipt = _completed_pool_receipt(pool_status) if pool_status is not None else None
    if receipt and not verify_predictions:
        raise ValueError("Verify saved predictions when attaching a Pool receipt.")
    official = {split.key: split for split in splits}
    by_backend = defaultdict(dict)
    for directory in directories:
        for path in sorted(directory.glob("*.json")):
            record = json.loads(path.read_text())
            key = record["key"]
            if (
                key not in official or record["split"] != asdict(official[key])
                or record["config"]["manifest_sha256"] != MANIFEST_SHA256
            ):
                raise ValueError(f"{path} does not match the official split manifest.")
            config_digest = hashlib.sha256(
                json.dumps(record["config"], sort_keys=True).encode()
            ).hexdigest()
            if record["config_sha256"] != config_digest:
                raise ValueError(f"Configuration checksum mismatch for {path}.")
            backend = record["config"]["backend"]
            if key in by_backend[backend]:
                raise ValueError(f"Duplicate {backend} result for {key}.")
            if record["status"] not in {"ok", "ineligible", "failed", "interrupted"}:
                raise ValueError(f"Unexpected split status in {path}.")
            if verify_predictions and record["status"] == "ok":
                _verify_evidence(record, path)
            if receipt:
                execution = record["execution"]
                if (
                    execution["git_commit"] != receipt["git_commit"]
                    or str(execution["slurm_job_id"] or receipt["job_id"]) != receipt["job_id"]
                    or execution.get("git_source") == "checkout"
                ):
                    raise ValueError(f"{path} does not match the submitted Pool source archive.")
                # Earlier container runs had no .git, which made the checkout
                # probe report dirty despite NUMS shipping only committed files.
                execution["git_dirty"] = False
                execution["slurm_job_id"] = receipt["job_id"]
            by_backend[backend][key] = record
    if receipt and len(by_backend) != 1:
        raise ValueError("A Pool receipt applies to one backend and one run per report.")
    result = {
        "manifest_sha256": MANIFEST_SHA256,
        "official_splits": len(official),
        "official_datasets": len({split.task_id for split in splits}),
        "relative_loss_floor": RELATIVE_LOSS_FLOOR,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "backends": {},
    }
    if receipt:
        result["pool_receipt"] = receipt
    for backend in ("causilo", "kumo", "tabpfn"):
        records = by_backend[backend]
        config_ids = {record["config_sha256"] for record in records.values()}
        if len(config_ids) > 1:
            raise ValueError(f"{backend} results use multiple benchmark configurations.")
        hardware = set()
        commits = set()
        datasets = defaultdict(list)
        for split in splits:
            record = records.get(split.key)
            if record is None or record["status"] != "ok":
                continue
            datasets[split.task_id].append(record)
            execution = record["execution"]
            hardware.add((execution["platform"], execution["device_name"], execution["slurm_cpus"]))
            commits.add((execution["git_commit"], execution["git_dirty"]))
        if len(hardware) > 1 or len(commits) > 1:
            raise ValueError(f"{backend} results mix hardware, CPU allocations or code revisions.")
        counts = Counter(record["status"] for record in records.values())
        completed = [record for values in datasets.values() for record in values]
        missing = sorted(set(official) - set(records))
        issues = [
            {name: record[name] for name in ("key", "status", "stage", "error")}
            for record in records.values() if record["status"] != "ok"
        ]
        summary = {
            "attempted_splits": len(records),
            "successful_splits": counts["ok"],
            "failed_splits": counts["failed"],
            "interrupted_splits": counts["interrupted"],
            "ineligible_splits": counts["ineligible"],
            "eligible_datasets_with_paired_results": len(datasets),
            "missing_splits": missing,
            "split_issues": issues,
        }
        result["backends"][backend] = summary
        if not completed:
            continue
        summary["config"] = completed[0]["config"]
        summary["execution"] = {
            "hardware": list(hardware)[0], "git_commit_and_dirty": list(commits)[0],
            "slurm_job_ids": sorted({record["execution"]["slurm_job_id"] or "local"
                                     for record in completed}),
        }
        summary["sage_converged_splits"] = sum(
            bool(record["arms"]["sage"]["diagnostics"].get("converged"))
            for record in completed
        )
        summary["arm_metrics"] = {
            arm: {
                "median_refit_seconds": float(np.median([
                    record["arms"][arm]["refit_seconds"] for record in completed
                ])),
                "p95_ranking_seconds": None if arm == "full" else _p95([
                    record["arms"][arm]["ranking_seconds"] for record in completed
                ]),
                "median_scored_rows": None if arm == "full" else float(np.median([
                    record["arms"][arm]["scored_rows"] for record in completed
                ])),
                "median_retained_columns": float(np.median([
                    record["arms"][arm]["retained_column_count"] for record in completed
                ])),
                "median_dataset_held_out_loss_by_metric": {
                    output_metric: float(np.median([
                        np.mean([record["arms"][arm]["held_out_loss"] for record in values])
                        for values in datasets.values()
                        if values[0]["split"]["metric"] == official_metric
                    ]))
                    for official_metric, output_metric in (
                        ("roc_auc", "1_minus_roc_auc"), ("rmse", "rmse"), ("log_loss", "log_loss")
                    )
                    if any(values[0]["split"]["metric"] == official_metric
                           for values in datasets.values())
                },
            }
            for arm in ARMS
        }
        comparisons = {
            arm: _paired_summary(datasets, arm)
            for arm in ("permutation", "sage", "full")
        }
        summary["comparisons"] = comparisons
        summary["full_workload_evidence"] = (
            not missing and not counts["failed"] and not counts["interrupted"] and bool(completed)
            and bool(completed[0]["execution"]["git_commit"])
            and completed[0]["execution"]["git_dirty"] is False
            and verify_predictions and summary["config"].get("prediction_evidence_version", 1) >= 2
        )
        permutation, sage = comparisons["permutation"], comparisons["sage"]
        summary["retention_and_latency_thresholds_met_on_measured_pairs"] = {
            "permutation_median_loss": permutation["median_relative_loss_change"] <= -.02,
            "permutation_dataset_win_fraction": permutation["win_fraction"] >= .60,
            "sage_median_loss": abs(sage["median_relative_loss_change"]) <= .01,
            "sage_p95_latency": sage["p95_ranking_time_reduction"] >= .30,
        }
    return result
