"""Studio Causilo point-forecast smoke on synthetic data; no adoption claim."""

import argparse
from dataclasses import asdict
import importlib.metadata
import json
import math
from hashlib import sha256
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from . import ArtifactCache, ForecastSpec, Observation, Window, backtest
from .predictor import PredictorForecast


def context(inputs):
    # Direct reduction: predict each horizon with lag-1 and horizon features.
    # Only labels and lag values at/before the origin enter labeled context.
    history = {o.timestamp: o.value for o in inputs.history if o.feature == "target"}
    rows, labels = [], []
    for horizon in (t - inputs.origin for t in inputs.timestamps):
        for t in sorted(history):
            if t - horizon in history and history[t] is not None and history[t - horizon] is not None:
                rows.append((history[t - horizon], horizon))
                labels.append(history[t])
    X = pd.DataFrame(rows, columns=["lag", "horizon"])
    query = pd.DataFrame([(history[inputs.origin], t - inputs.origin) for t in inputs.timestamps],
                         columns=X.columns)
    return X, pd.Series(labels, index=X.index), query


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint-root")
    parser.add_argument("--source-revision")
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("This smoke requires a Studio GPU allocation.")
    data = [Window.from_observations(configuration="synthetic/sine/short", series_id="0",
        target="y", origin=origin, timestamps=(origin + 1, origin + 2),
        observations=[Observation(t, math.sin(t / 5), t) for t in range(65)],
        targets=(math.sin((origin + 1) / 5), math.sin((origin + 2) / 5))) for origin in (48, 56)]
    checkpoint = None
    if args.checkpoint_root:
        candidates = list(Path(args.checkpoint_root).glob("**/regressor/model.safetensors"))
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one regressor checkpoint, found {len(candidates)}.")
        checkpoint = str(candidates[0])
    checkpoint_digest = None
    if checkpoint:
        digest = sha256()
        with Path(checkpoint).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        checkpoint_digest = digest.hexdigest()
        if checkpoint_digest != "0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be":
            raise ValueError("Causilo checkpoint differs from the pinned regression weights.")
    spec = ForecastSpec("nums:causilo", "causilo-1.5@4ca2275bae85014a19422e8c18fcf8f24c5c14e1", "direct-lag-horizon-v1",
                        '{"seed":0,"device":"cuda","task":"regression"}')
    forecast = PredictorForecast(lambda: Predictor(backend=Causilo("regression", device="cuda",
                                checkpoint_path=checkpoint, random_state=0)), context)
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as directory:
        cold = backtest(data, spec=spec, forecast=forecast, cache=ArtifactCache(directory))
        warm = backtest(list(reversed(data)), spec=spec, forecast=forecast, cache=ArtifactCache(directory))
        if cold.rows != warm.rows or warm.forecast_calls:
            raise AssertionError("Clean restart/cache parity failed.")
    result = dict(scope="synthetic Causilo GPU point smoke; not GIFT/FEV or quantile verification",
        git_commit=args.source_revision or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        job_id=os.environ.get("SLURM_JOB_ID"), device=torch.cuda.get_device_name(),
        python=platform.python_version(), causilo=importlib.metadata.version("causilo"),
        torch=torch.__version__, spec=asdict(spec), origins=[48,56], seed=0,
        checkpoint=checkpoint, checkpoint_sha256=checkpoint_digest,
        dependency_versions={name: importlib.metadata.version(name) for name in
                             ("numpy", "pandas", "scipy", "scikit-learn", "safetensors", "psutil")},
        cold=asdict(cold), warm=asdict(warm))
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
