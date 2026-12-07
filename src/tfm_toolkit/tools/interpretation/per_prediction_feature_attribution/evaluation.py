"""Dataset-balanced summaries and explicit acceptance decisions.

The summary never treats a pilot, missing backend or nonconverged reference as
full acceptance. Runtime measurement records remain the source of truth.
"""

from statistics import mean, median

import numpy as np

NORMALIZATION_FLOOR = 1e-8
REFERENCE_SEEDS = (1701, 2903, 4517)
REFERENCE_BUDGETS = (4096, 16384, 65536)
REFERENCE_MAX_L1 = .05
REFERENCE_MIN_NDCG = .98


def reference_agreement(vectors):
    """All independent references must agree pairwise on the unprojected vector."""
    from .benchmark import metrics
    vectors = [np.asarray(v, dtype=float) for v in vectors]
    if len(vectors) != len(REFERENCE_SEEDS) or not all(np.isfinite(v).all() for v in vectors):
        return {"converged": False, "reason": "missing_or_nonfinite_reference"}
    pairs = [metrics(a, b, 0., 0.) for i, a in enumerate(vectors) for b in vectors[i + 1:]]
    worst_l1 = max(r["normalized_l1"] for r in pairs)
    worst_ndcg = min(r["top3_ndcg"] for r in pairs)
    return {"converged": worst_l1 <= REFERENCE_MAX_L1 and worst_ndcg >= REFERENCE_MIN_NDCG,
            "max_pairwise_normalized_l1": worst_l1, "min_pairwise_top3_ndcg": worst_ndcg}


def operating_points(records):
    """Dataset-balanced fidelity and warm p95 per backend/audit/method/budget.

    Every record represents a fresh, warm single-row request, including solver
    setup. Initialization of the fitted predictor is retained separately.
    """
    groups = {}
    for record in records:
        key = (record["backend"], record.get("audit", "exact"), record["method"], record["budget"])
        groups.setdefault(key, []).append(record)
    result = []
    for (backend, audit, method, budget), rows in groups.items():
        datasets = sorted({r["dataset"] for r in rows})
        dataset_scores = []
        scored_rows = [r for r in rows if all(k in r for k in
                       ("near_zero", "normalized_l1", "absolute_l1", "top3_ndcg"))
                       and r.get("reference_converged", True)]
        for dataset in datasets:
            selected = [r for r in scored_rows if r["dataset"] == dataset]
            raw = [r for r in rows if r["dataset"] == dataset]
            material = [r for r in selected if not r["near_zero"]]
            zero = [r for r in selected if r["near_zero"]]
            directions = [r["direction_agreement"] for r in material if r.get("direction_agreement") is not None]
            dataset_scores.append({"dataset": dataset,
                                   "scored_requests": len(selected),
                                   "unscored_requests": sum(r["dataset"] == dataset for r in rows) - len(selected),
                                   "normalized_l1": median(r["normalized_l1"] for r in material) if material else (0. if zero else None),
                                   "top3_ndcg": mean(r["top3_ndcg"] for r in material) if material else (1. if zero else None),
                                   "median_top3_ndcg": median(r["top3_ndcg"] for r in material) if material else (1. if zero else None),
                                   "direction_agreement": median(directions) if directions else None,
                                   "warm_single_row_p95_ms": float(np.percentile([r["elapsed_ms"] for r in raw], 95)),
                                   "requests": sum(r["requests"] for r in raw),
                                   "scored_rows": sum(r["scored_rows"] for r in raw),
                                   "max_abs_residual": max((abs(r["residual"]) for r in raw if "residual" in r), default=None),
                                   "near_zero_requests": len(zero),
                                   "near_zero_median_absolute_l1": median(r["absolute_l1"] for r in zero) if zero else None,
                                   "near_zero_absolute_l1": max((r["absolute_l1"] for r in zero), default=0.)})
        scored_datasets = [r for r in dataset_scores if r["scored_requests"]]
        l1 = median(r["normalized_l1"] for r in scored_datasets) if scored_datasets else None
        ndcg = mean(r["top3_ndcg"] for r in scored_datasets) if scored_datasets else None
        ndcg_median = median(r["median_top3_ndcg"] for r in scored_datasets) if scored_datasets else None
        zeros_ok = all(r["near_zero_absolute_l1"] <= NORMALIZATION_FLOOR for r in scored_datasets)
        directions = [r["direction_agreement"] for r in scored_datasets if r["direction_agreement"] is not None]
        complete = len(scored_rows) == len(rows)
        result.append({"backend": backend, "audit": audit, "method": method, "budget": budget,
                       "coverage": sorted({(r["dataset"], r["query"], r["repeat"]) for r in rows}),
                       "datasets": dataset_scores, "median_normalized_l1": l1,
                       "mean_top3_ndcg": ndcg, "median_top3_ndcg": ndcg_median,
                       "median_direction_agreement": median(directions) if directions else None,
                       "qualifying": complete and l1 is not None and l1 <= .10 and ndcg >= .95 and zeros_ok,
                       "complete_fidelity": complete,
                       "scored_requests": len(scored_rows),
                       "unscored_requests": len(rows) - len(scored_rows),
                       "warm_single_row_p95_ms": float(np.percentile([r["elapsed_ms"] for r in rows], 95)),
                       "requests": sum(r["requests"] for r in rows),
                       "scored_rows": sum(r["scored_rows"] for r in rows),
                       "timed_requests": len(rows),
                       "max_abs_residual": max((abs(r["residual"]) for r in rows if "residual" in r), default=None)})
    return result


def compare(points, backend, required_coverage=None, *, audit="exact"):
    """Compare operating points only. Full coverage is checked independently."""
    baselines = [p for p in points if p["backend"] == backend
                 and p.get("audit", "exact") == audit
                 and p["method"] in ("shap", "shapiq") and p["qualifying"]]
    candidates = [p for p in points if p["backend"] == backend
                  and p.get("audit", "exact") == audit
                  and p["method"] == "permutation" and p["qualifying"]]
    if required_coverage is None:
        coverages = {tuple(p["coverage"]) for p in baselines + candidates}
        if not coverages:
            return {"passed": False, "reason": "no_qualifying_baseline"}
        size = max(map(len, coverages))
        largest = [c for c in coverages if len(c) == size]
        if len(largest) != 1:
            return {"passed": False, "reason": "unpaired_coverage"}
        required_coverage = largest[0]
    required_coverage = sorted(map(tuple, required_coverage))
    baselines = [p for p in baselines if p["coverage"] == required_coverage]
    candidates = [p for p in candidates if p["coverage"] == required_coverage]
    if not baselines:
        return {"passed": False, "reason": "no_qualifying_baseline"}
    fastest = min(baselines, key=lambda p: p["warm_single_row_p95_ms"])
    best_l1 = min(p["median_normalized_l1"] for p in baselines)
    candidates = [p for p in candidates if p["median_normalized_l1"] <= best_l1 + .02]
    if not candidates:
        return {"passed": False, "reason": "no_candidate_meets_fidelity_guardrail"}
    candidate = min(candidates, key=lambda p: p["warm_single_row_p95_ms"])
    reduction = 1 - candidate["warm_single_row_p95_ms"] / fastest["warm_single_row_p95_ms"]
    return {"passed": reduction >= .30, "latency_reduction": reduction,
            "baseline_method": fastest["method"], "baseline_budget": fastest["budget"],
            "candidate_budget": candidate["budget"],
            "candidate_p95_ms": candidate["warm_single_row_p95_ms"],
            "baseline_p95_ms": fastest["warm_single_row_p95_ms"],
            "candidate_normalized_l1": candidate["median_normalized_l1"],
            "best_baseline_normalized_l1": best_l1}
