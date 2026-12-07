"""Reproducible matched-game synthetic audit; not the full TabArena acceptance run."""

import argparse
from importlib.metadata import version
import json
import os
import platform
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from . import ExactShapley, PermutationShapley, ReplacementGame, _check_received_prediction
from .execution import execution_identity, verify_source

SEED = 42
FLOOR = 1e-8
BUDGETS = (32, 128, 500, 2048)


def metrics(values, oracle, prediction, baseline):
    values, oracle = np.asarray(values), np.asarray(oracle)
    norm = float(np.abs(oracle).sum())
    error = float(np.abs(values - oracle).sum())
    k = min(3, len(oracle))
    relevance = np.abs(oracle)
    order = np.argsort(-np.abs(values), kind="stable")[:k]
    ideal = np.sort(relevance)[::-1][:k]
    discount = np.log2(np.arange(k) + 2)
    ideal_score = float((ideal / discount).sum())
    material = relevance > FLOOR
    return {"normalized_l1": error / max(norm, FLOOR), "absolute_l1": error,
            "near_zero": norm < FLOOR,
            "top3_ndcg": float((relevance[order] / discount).sum()) / ideal_score if ideal_score else 1.,
            "residual": float(prediction - baseline - values.sum()),
            "direction_agreement": float(np.mean(np.sign(values[material]) == np.sign(oracle[material]))) if material.any() else None}


def boolean_game(game):
    """Lift a Boolean coalition matrix into the exact same donor replacement game."""
    def evaluate(coalitions):
        array = np.asarray(coalitions)
        if array.ndim != 2 or array.shape[1] != game.n_features:
            raise ValueError("Expected Boolean coalition matrix.")
        return game([sum(1 << j for j, present in enumerate(row) if present) for row in array])
    return evaluate


def run_method(predict, background, query, method, budget, batch_size, seed, *,
               expected_prediction=None):
    # Every method validates one received scalar inside its measured request.
    # Core explainers count this call internally; baseline wrappers count it here.
    start = perf_counter()
    if method == "shap":
        from .shap_baseline import run_shap
        check = ReplacementGame(predict, background, query, batch_size=batch_size)
        _check_received_prediction(check, query, expected_prediction)
        values, baseline, requests, rows, _ = run_shap(
            predict, background, query, budget, batch_size, seed)
        return values, baseline, requests + check.requests, rows + check.scored_rows, perf_counter() - start
    if method == "exact":
        result = ExactShapley(predict, background, batch_size=batch_size).explain(query, expected_prediction=expected_prediction)
        return result.values.to_numpy(), result.baseline, result.requests, result.scored_rows, perf_counter() - start
    if method in ("permutation", "no_reuse"):
        pairs = max(1, budget // (2 * (len(background.columns) + 1)))
        result = PermutationShapley(predict, background, permutations=pairs,
                                    seed=seed, batch_size=batch_size,
                                    reuse=method == "permutation").explain(query, expected_prediction=expected_prediction)
        return result.values.to_numpy(), result.baseline, result.requests, result.scored_rows, perf_counter() - start
    game = ReplacementGame(predict, background, query, batch_size=batch_size)
    _check_received_prediction(game, query, expected_prediction)
    evaluate = boolean_game(game)
    n = game.n_features
    if method == "shap_game":
        import shap
        # Explain the coalition indicator function at all-present against
        # all-absent. Its value is exactly the original-column donor game.
        explainer = shap.PermutationExplainer(evaluate, np.zeros((1, n)), seed=seed)
        result = explainer(np.ones((1, n)), max_evals=budget, batch_size=batch_size, silent=True)
        values, baseline = result.values[0], float(result.base_values[0])
    elif method == "shapiq":
        from shapiq.approximator import KernelSHAP
        result = KernelSHAP(n=n, random_state=seed).approximate(budget=budget, game=evaluate)
        values, baseline = np.array([result[(j,)] for j in range(n)]), float(result.baseline_value)
    else:
        raise ValueError(method)
    return values, baseline, game.requests, game.scored_rows, perf_counter() - start


def fixtures():
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=64)
    data = pd.DataFrame({"x": x, "correlated": x + rng.normal(scale=.1, size=64),
                         "category": pd.Categorical(np.where(x > 0, "high", "low")),
                         "dummy": rng.normal(size=64)})
    return data.iloc[:32], data.iloc[32:], {
        "linear": lambda z: 2 * z.x - z.correlated + 3 * (z.category == "high").astype(float),
        "interaction": lambda z: z.x * z.correlated * (z.category == "high").astype(float),
        "near_zero": lambda z: pd.Series(1., index=z.index),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--commit")
    parser.add_argument("--source-sha256")
    parser.add_argument("--execution-target", choices=("studio", "pool"))
    parser.add_argument("--execution-id")
    args = parser.parse_args()
    if not 1 <= args.queries <= 32 or args.repeats < 1:
        parser.error("queries must be 1..32 and repeats must be positive")
    if not args.commit and (args.source_sha256 or args.execution_target or args.execution_id):
        parser.error("Managed source/execution options require --commit")
    # Validate all metadata before fixture/oracle/timed work. Managed NUMS
    # bundles may omit .git; verify their source bytes and execution receipt.
    if args.commit:
        source = verify_source(args.commit, args.source_sha256)
        execution = execution_identity(args.execution_target or "studio", args.execution_id)
        identity = {"git_commit": source["commit"],
                    "git_dirty": False if source["source_verification"] == "clean_git_checkout_and_python_fingerprint" else None,
                    "source": source, **execution}
    else:
        identity = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
                    "job_id": os.environ.get("SLURM_JOB_ID")}
    versions = {p: version(p) for p in ("numpy", "pandas", "shap", "shapiq", "tfm-toolkit")}
    for package, required in (("shap", "0.54.1"), ("shapiq", "1.9.0")):
        if versions[package] != required:
            raise RuntimeError(f"Expected {package}=={required}")
    runtime = {"python": platform.python_version(), "platform": platform.platform()}
    background, queries, predictors = fixtures()
    records, oracle_records = [], []
    for fixture, predict in predictors.items():
        for position in range(args.queries):
            query = queries.iloc[[position]]
            oracle = ExactShapley(predict, background).explain(
                query, expected_prediction=float(predict(query).iloc[0]))
            oracle_records.append({"dataset": f"synthetic_{fixture}", "fixture": fixture,
                "query": position, "feature_names": list(query.columns),
                "oracle_values": oracle.values.tolist(), "coalition_values": list(oracle.coalition_values),
                "baseline": oracle.baseline, "prediction": oracle.prediction, "residual": oracle.residual})
            for method, budget in [("exact", 16)] + [(m, b) for m in ("permutation", "no_reuse", "shap", "shap_game", "shapiq") for b in BUDGETS]:
                # One warmup followed by fresh request state every timed repeat.
                run_method(predict, background, query, method, budget, args.batch_size, SEED,
                           expected_prediction=oracle.prediction)
                latencies = []
                for repeat in range(args.repeats):
                    values, baseline, requests, scored_rows, elapsed = run_method(
                        predict, background, query, method, budget, args.batch_size, SEED + repeat,
                        expected_prediction=oracle.prediction)
                    latencies.append(elapsed * 1000)
                    records.append({"fixture": fixture, "query": position, "repeat": repeat,
                                    "method": method, "budget": budget,
                                    "requests": requests, "scored_rows": scored_rows,
                                    "elapsed_ms": elapsed * 1000, "values": np.asarray(values).tolist(),
                                    "baseline": float(baseline), "prediction": oracle.prediction,
                                    **metrics(values, oracle.values, oracle.prediction, baseline)})
    output = {"scope": "synthetic development audit only", "seed": SEED,
              "floor": FLOOR, "budgets": BUDGETS, "config": vars(args),
              **identity, **runtime,
              "versions": versions, "commit": identity["git_commit"],
              "queries": oracle_records, "records": records}
    with open(args.output, "w") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
    print(f"Saved {len(records)} paired measurements to {args.output}")


if __name__ == "__main__":
    main()
