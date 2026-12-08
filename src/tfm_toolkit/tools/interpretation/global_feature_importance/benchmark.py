"""Evaluate the ranking on 256-coalition independent and correlated fixtures."""

import argparse
from importlib.metadata import version
import json
from math import comb
import os
import platform
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from . import _CoalitionLoss, rank_groups


def mse(y: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean((y - prediction) ** 2))


def fixture(seed: int, correlated: bool):
    """Eight groups with paired Gaussian columns and two interaction partners."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(48, 8))
    if correlated:
        signal[:, 1] = 0.9 * signal[:, 0] + np.sqrt(1 - 0.9**2) * signal[:, 1]
    rho = 0.95 if correlated else 0
    proxy = rho * signal + np.sqrt(1 - rho**2) * rng.normal(size=signal.shape)
    groups = {f"g{i}": (f"signal_{i}", f"proxy_{i}") for i in range(8)}
    features = {}
    for i, (primary, secondary) in enumerate(groups.values()):
        features[primary], features[secondary] = signal[:, i], proxy[:, i]
    frame = pd.DataFrame(features)

    def predict(X: pd.DataFrame) -> np.ndarray:
        return (
            3 * X["signal_0"] + X["proxy_0"]
            + 2 * X["signal_1"] + 0.7 * X["proxy_1"]
            + 1.4 * X["signal_2"]
            + 1.8 * X["signal_3"] * X["signal_4"]
            + 0.5 * X["signal_5"]
        ).to_numpy()

    donor, X = frame.iloc[:8], frame.iloc[8:]
    y = predict(X) + 0.1 * rng.normal(size=len(X))
    return predict, groups, donor, X, y


def exact_attributions(
    predict, groups, background, X, y, loss=mse
) -> dict[str, float]:
    """Use every subset and the closed-form Shapley weight."""
    n = len(groups)
    evaluate = _CoalitionLoss(predict, X, y, groups, loss, background, 1024)
    values = [evaluate(mask) for mask in range(1 << n)]
    return {
        group: sum(
            (values[mask] - values[mask | (1 << i)]) / (n * comb(n - 1, mask.bit_count()))
            for mask in range(1 << n) if not mask & (1 << i)
        )
        for i, group in enumerate(groups)
    }


def ndcg_at_5(scores: dict[str, float], exact: dict[str, float]) -> float:
    """Linear gain from nonnegative oracle relevance, with stable ties."""
    def dcg(order):
        return sum(
            max(exact[name], 0.0) / np.log2(2 + i) for i, name in enumerate(order[:5])
        )

    ideal = dcg(sorted(exact, key=exact.__getitem__, reverse=True))
    if ideal <= 0:
        raise ValueError("Oracle must have a group with positive relevance.")
    return float(dcg(sorted(scores, key=scores.__getitem__, reverse=True)) / ideal)


def run_fixture(seed: int, correlated: bool, *, baselines: bool = False) -> dict:
    predict, groups, donors, X, y = fixture(seed, correlated)
    oracle = exact_attributions(predict, groups, donors, X, y)
    if abs(oracle["g6"]) > 1e-12 or abs(oracle["g7"]) > 1e-12:
        raise AssertionError("Independent noise groups must have zero oracle attribution.")
    start = perf_counter()
    ranking = rank_groups(predict, X, y, groups, mse, background=donors, seed=seed)
    elapsed = perf_counter() - start
    record = {
        "seed": seed, "fixture": "correlated" if correlated else "independent",
        "ndcg_at_5": ndcg_at_5(ranking.scores, oracle),
        "oracle": oracle, "scores": ranking.scores, "toolkit_seconds": elapsed,
        "paths": ranking.paths, "coalitions": ranking.coalitions, "scored_rows": ranking.scored_rows,
        "predictor_calls": ranking.predictor_calls,
    }
    if baselines:
        from .baselines import rank_permutation, rank_sage

        for name, rank, options in (
            ("permutation", rank_permutation, {"repeats": 32}),
            ("sage", rank_sage, {"background": donors, "row_loss": lambda y, p: (y - p) ** 2}),
        ):
            start = perf_counter()
            scores = rank(predict, X, y, groups, mse, seed=seed, **options)
            elapsed = perf_counter() - start
            record[name] = {
                "scores": scores, "ndcg_at_5": ndcg_at_5(scores, oracle),
                "seconds": elapsed,
            }
    return record


def summarize_fixtures(records: list[dict], baselines: bool) -> dict:
    """Summarize nDCG by fixture family with seed-paired bootstrap intervals."""
    summary = {}
    for name in ("independent", "correlated"):
        fixtures = [item for item in records if item["fixture"] == name]
        toolkit = np.array([item["ndcg_at_5"] for item in fixtures])
        draws = np.random.default_rng(20261208).integers(
            0, len(fixtures), size=(2_000, len(fixtures))
        )

        def interval(values):
            return np.quantile(values[draws].mean(axis=1), [0.025, 0.975]).tolist()

        summary[name] = {
            "cases": len(fixtures),
            "toolkit_mean_ndcg_at_5": float(toolkit.mean()),
            "toolkit_minimum_ndcg_at_5": float(toolkit.min()),
            "toolkit_mean_95pct_interval": interval(toolkit),
        }
        if baselines:
            for comparator in ("permutation", "sage"):
                scores = np.array([item[comparator]["ndcg_at_5"] for item in fixtures])
                summary[name][comparator] = {
                    "mean_ndcg_at_5": float(scores.mean()),
                    "toolkit_mean_paired_difference": float((toolkit - scores).mean()),
                    "toolkit_difference_95pct_interval": interval(toolkit - scores),
                }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30, help="Use seeds from 0 through N-1.")
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.seeds <= 30:
        parser.error("--seeds must be in [1, 30]")
    results = [
        run_fixture(seed, correlated, baselines=args.baselines)
        for correlated in (False, True) for seed in range(args.seeds)
    ]
    packages = ["numpy", "pandas", "tfm-toolkit"]
    if args.baselines:
        packages += ["scikit-explain", "sage-importance"]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    print(json.dumps({
        "revision": revision or os.environ.get("GFI_GIT_COMMIT"), "device": "cpu", "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "versions": {name: version(name) for name in packages},
        "fixture_config": {"donors": 8, "ranking_rows": 40, "coalitions": 256, "loss": "mse"},
        "mean_ndcg_at_5": {
            name: float(np.mean([item["ndcg_at_5"] for item in results if item["fixture"] == name]))
            for name in ("independent", "correlated")
        },
        "paired_bootstrap": {"seed": 20261208, "resamples": 2000},
        "fixture_summary": summarize_fixtures(results, args.baselines),
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
