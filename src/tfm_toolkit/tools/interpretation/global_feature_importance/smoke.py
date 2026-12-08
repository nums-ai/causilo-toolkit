"""Run grouped ranking with a real local model on generated tabular data."""

import argparse
from importlib.metadata import version
import json
import os
import platform
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd

from . import discover_groups, rank_groups
from .benchmark import mse
from .model_modes import create_model, model_configuration


def run(backend: str, device: str, task: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=128)
    X = pd.DataFrame({
        "signal": signal,
        "proxy": signal + rng.normal(scale=0.01, size=128),
        "decoy": rng.normal(size=128),
        "noise": rng.normal(size=128),
    })
    raw_target = 3 * signal + rng.normal(scale=0.1, size=128)
    y = np.digitize(raw_target, [-1, 1]) if task == "multiclass" else (raw_target > 0).astype(int)
    if task == "regression":
        y = raw_target

    training, validation = X.iloc[:96], X.iloc[96:]
    start = perf_counter()
    model = create_model(backend, task, seed, device)
    model.fit(training, y[:96])
    fit_seconds = perf_counter() - start
    start = perf_counter()
    groups = discover_groups(training)
    if task == "regression":
        predict, loss = model.predict, mse
    else:
        predict = model.predict_proba

        def loss(y, prediction):
            classes = {label: i for i, label in enumerate(model.classes_)}
            indices = [classes[label] for label in y]
            return float(-np.log(prediction[np.arange(len(y)), indices].clip(1e-15, 1)).mean())

    ranking = rank_groups(
        predict, validation, y[96:], groups, loss, background=training.iloc[:4],
        seed=seed, max_evaluations=28, max_paths=8, batch_rows=128,
    )
    rank_seconds = perf_counter() - start
    return {
        "task": task, "fit_seconds": fit_seconds, "rank_seconds": rank_seconds,
        "groups": ranking.groups, "scores": ranking.scores,
        "predictor_calls": ranking.predictor_calls, "scored_rows": ranking.scored_rows,
        "retained_columns": ranking.retained_columns(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("causilo", "kumo", "tabpfn"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    package = {"causilo": "causilo", "kumo": "structured-data-models", "tabpfn": "tabpfn"}
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    gpu = None
    if args.device.startswith("cuda"):
        import torch

        gpu = torch.cuda.get_device_name(args.device)
    print(json.dumps({
        "git_revision": revision or os.environ.get("GFI_GIT_COMMIT"),
        "backend": args.backend, "mode": "local", "device": args.device, "seed": args.seed,
        "backend_version": version(package[args.backend]), "system": platform.platform(),
        "model_configuration": model_configuration(args.backend, args.device),
        "gpu": gpu,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "fixture_config": {"train_rows": 96, "ranking_rows": 32, "donor_rows": 4},
        "results": [
            run(args.backend, args.device, task, args.seed)
            for task in ("regression", "binary", "multiclass")
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
