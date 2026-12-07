"""Evaluate saved, row-aligned OOF probabilities against Cleanlab 2.9.0.

This module never injects labels or generates probabilities. Ground truth is
loaded only by the evaluator. A cache is a single run, not the adoption gate.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from . import OOFProbabilities, rank_label_errors, review_budget


def evaluate_cache(path: str | Path, *, include_full_rankings: bool = False) -> dict:
    from cleanlab.rank import get_label_quality_scores
    from sklearn.metrics import average_precision_score

    if version("cleanlab") != "2.9.0":
        raise RuntimeError("The frozen comparator requires cleanlab==2.9.0.")
    path = Path(path)
    payload = json.loads(path.read_text())
    ids = payload["row_ids"]
    classes = payload["classes"]
    y = pd.Series(payload["observed_labels"])
    clean = pd.Series(payload["original_labels"])
    oof = OOFProbabilities(tuple(ids), tuple(classes), np.array(payload["probabilities"]),
                           tuple(payload["fold_ids"]))
    start = time.perf_counter()
    queue = rank_label_errors(y, oof, row_ids=ids)
    candidate_seconds = time.perf_counter() - start
    encoded = pd.Index(classes).get_indexer(y)
    if len(clean) != len(y) or not clean.isin(classes).all():
        raise ValueError("Original labels must be row-aligned and in the declared classes.")
    planted = clean.to_numpy() != y.to_numpy()
    if not planted.any() or planted.all():
        raise ValueError("AP evaluation requires both planted and unchanged rows.")
    budget = review_budget(len(y))
    candidate_scores = np.empty(len(y))
    candidate_scores[queue.position] = queue.review_score
    arms = {}
    for name, scores, seconds in [("candidate", candidate_scores, candidate_seconds)]:
        arms[name] = _metrics(planted, scores, budget, seconds, average_precision_score, include_full_rankings)
    for method in ("self_confidence", "normalized_margin"):
        start = time.perf_counter()
        quality = get_label_quality_scores(labels=encoded, pred_probs=oof.probabilities,
                                          method=method)
        seconds = time.perf_counter() - start
        arms["cleanlab_" + method] = _metrics(planted, -quality, budget, seconds,
                                             average_precision_score, include_full_rankings)
    # Report both the all-row queue and Cleanlab's confident-learning filter.
    from cleanlab.filter import find_label_issues
    start = time.perf_counter()
    issues = find_label_issues(labels=encoded, pred_probs=oof.probabilities,
                              return_indices_ranked_by="self_confidence", n_jobs=1)
    quality = get_label_quality_scores(labels=encoded, pred_probs=oof.probabilities,
                                      method="self_confidence")
    flagged = np.zeros(len(y), dtype=bool)
    flagged[issues] = True
    # Complete the filter's queue without silently changing review coverage.
    # All flagged rows precede unflagged rows; self-confidence orders each part.
    filtered_scores = np.where(flagged, 1 - quality, -1 - quality)
    filter_seconds = time.perf_counter() - start
    arms["cleanlab_confident_learning_self_confidence"] = _metrics(
        planted, filtered_scores, budget, filter_seconds, average_precision_score, include_full_rankings)
    arms["cleanlab_confident_learning_self_confidence"]["flagged_count"] = len(issues)
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    return {"scope": "single_cache_synthetic_injection", "adoption_gate": "not_evaluated",
            "cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "evaluation_commit": git_commit,
            "versions": {p: version(p) for p in ["numpy", "pandas", "scikit-learn", "cleanlab"]},
            "metadata": payload.get("metadata", {}), "rows": len(y),
            "realized_flip_rate": float(planted.mean()), "review_budget": budget,
            "arms": arms,
            "candidate_gain_vs_cleanlab_confident_learning":
                arms["candidate"]["errors_per_100_reviews"] -
                arms["cleanlab_confident_learning_self_confidence"]["errors_per_100_reviews"],
            "missing": ["six-dataset aggregate", "four-mechanism coverage", "paired uncertainty",
                        "CatBoost + Cleanlab", "AQuA SimiFeat", "equal-budget downstream loss",
                        "independent real-error audit"]}


def _metrics(planted, scores, budget, seconds, ap, include_full_rankings=False):
    start = time.perf_counter()
    order = np.argsort(-scores, kind="stable")
    ranking_seconds = seconds + time.perf_counter() - start
    found = int(planted[order[:budget]].sum())
    result = {"errors_per_100_reviews": 100 * found / budget,
            "injected_error_ap": float(ap(planted, scores)),
            "review_coverage": budget / len(planted),
            "planted_error_recall": found / int(planted.sum()),
            "ranking_seconds": ranking_seconds,
            "review_positions": order[:budget].tolist()}
    if include_full_rankings:
        result["ranking_positions"] = order.tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_cache(args.cache)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
