"""Replay saved backend predictions against MAPIE 1.6.0 on identical rows.

CSV contract: partition (proper_train/calibration/test), y, prediction;
optional lower/upper native 5%/95% quantiles. One file is one official split.
No model is fitted by this evaluator. Do not use test outcomes for calibration.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from . import RegressionIntervals


def metrics(y, bands, scale):
    lower, upper = bands[:, 0], bands[:, 1]
    below, above = y < lower, y > upper
    width = upper - lower
    score = width + 20 * (np.maximum(lower - y, 0) + np.maximum(y - upper, 0))
    return {"rows": len(y), "coverage": float(np.mean(~(below | above))),
            "scaled_width": float(np.mean(width) / scale),
            "scaled_interval_score": float(np.mean(score) / scale),
            "lower_miss_rate": float(below.mean()), "upper_miss_rate": float(above.mean())}


def evaluate(frame):
    from sklearn.base import BaseEstimator, RegressorMixin
    from mapie.regression import SplitConformalRegressor, ConformalizedQuantileRegressor

    if version("MAPIE") != "1.6.0":
        raise ValueError("The baseline requires MAPIE 1.6.0.")
    if not set(frame.partition) <= {"proper_train", "calibration", "test"}:
        raise ValueError("Unexpected partition.")
    parts = {p: frame[frame.partition == p] for p in ("proper_train", "calibration", "test")}
    if any(part.empty for part in parts.values()) or len(parts["calibration"]) < 50:
        raise ValueError("Require proper train, at least 50 calibration rows, and test rows.")
    train = parts["proper_train"].y.to_numpy(float)
    scale = float(np.subtract(*np.percentile(train, [75, 25])))
    # Frozen fallback, using proper train only: standard deviation then one.
    if scale < 1e-12:
        scale = float(np.std(train))
    if scale < 1e-12:
        scale = 1.0

    class Frozen(RegressorMixin, BaseEstimator):
        def __init__(self, column="prediction"):
            self.column = column
            self.fitted_ = True

        def fit(self, X, y):
            raise RuntimeError("Frozen outputs must not be fitted.")

        def predict(self, X):
            return X[self.column].to_numpy(float)

    class Points:
        def predict(self, X):
            return X.prediction

    cal, test = parts["calibration"], parts["test"]
    y = test.y.to_numpy(float)
    results = {}
    for route in ("point", "cqr"):
        if route == "cqr" and not {"lower", "upper"} <= set(frame.columns):
            continue
        quantiles = None if route == "point" else lambda X: X[["lower", "upper"]]
        tool = RegressionIntervals(Points(), quantiles=quantiles).calibrate(cal, cal.y)
        bands = tool.predict(test).to_numpy()
        if route == "point":
            baseline = SplitConformalRegressor(Frozen(), confidence_level=0.9, prefit=True)
        else:
            baseline = ConformalizedQuantileRegressor(
                [Frozen("lower"), Frozen("upper"), Frozen()], confidence_level=0.9, prefit=True)
        baseline.conformalize(cal, cal.y.to_numpy())
        _, reference = baseline.predict_interval(test, **({"symmetric_correction": True} if route == "cqr" else {}))
        reference = reference[:, :, 0]
        np.testing.assert_allclose(bands, reference, atol=1e-12, rtol=1e-12)
        own, ref = metrics(y, bands, scale), metrics(y, reference, scale)
        results[route] = {"tool": own, "mapie": ref,
                          "max_absolute_bound_delta": float(np.max(np.abs(bands-reference))),
                          "width_improvement_fraction": 1 - own["scaled_width"] / ref["scaled_width"] if ref["scaled_width"] else None,
                          "score_improvement_fraction": 1 - own["scaled_interval_score"] / ref["scaled_interval_score"] if ref["scaled_interval_score"] else None}
        if route == "cqr":
            _, asymmetric = baseline.predict_interval(test)
            results[route]["mapie_default_asymmetric"] = metrics(y, asymmetric[:, :, 0], scale)
    if {"lower", "upper"} <= set(frame.columns):
        results["raw_native"] = metrics(y, test[["lower", "upper"]].to_numpy(), scale)
        # Prespecified uncertainty route: frozen native width, floor from proper
        # train target scale. No calibration labels fit the scale function.
        width_scale = lambda X: (X.upper - X.lower).clip(lower=scale * 1e-6)
        for route, quantiles in (("native_scaled_point", None),
                                  ("native_scaled_cqr", lambda X: X[["lower", "upper"]])):
            tool = RegressionIntervals(Points(), quantiles=quantiles, scale=width_scale).calibrate(cal, cal.y)
            results[route] = {"uncertainty_source": "native_quantiles",
                              "tool": metrics(y, tool.predict(test).to_numpy(), scale)}
    return {"scale": scale, "scale_policy": "proper-train IQR; if <1e-12 std; if <1e-12 one", "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--metadata", type=Path, required=True,
                        help="JSON recording model/checkpoint, git, config, split hashes, seed, device and job ID")
    args = parser.parse_args()
    output = evaluate(pd.read_csv(args.predictions))
    output.update({"prediction_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
                   "metadata": json.loads(args.metadata.read_text()),
                   "versions": {p: version(p) for p in ("MAPIE", "numpy", "pandas", "scikit-learn")},
                   "claim": "baseline parity only; not full benchmark or adoption evidence"})
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
