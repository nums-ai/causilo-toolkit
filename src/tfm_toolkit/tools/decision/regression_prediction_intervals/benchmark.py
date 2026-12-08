"""Replay saved backend predictions against MAPIE 1.6.0 on identical rows.

CSV contract: partition (proper_train/calibration/test), y, prediction;
optional lower/upper native 5%/95% quantiles. One file is one official split.
Optional q001..q999 columns enable experimental nested native quantile bands.
No model is fitted by this evaluator. Do not use test outcomes for calibration.
"""

import argparse
import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from . import RegressionIntervals, conformal_radius
from .nested import NestedQuantileIntervals


def _saved_nested_quantiles(frame, scale):
    """Validate the complete saved family before allowing pair-only replay.

    Agreement between saved columns does not establish that live full-grid
    and selected-pair backend requests return the same quantiles.
    """
    columns = [f"q{i:03d}" for i in range(1, 1000)]
    present = [c for c in frame.columns if isinstance(c, str) and re.fullmatch(r"q\d+", c)]
    if len(present) != len(columns) or set(present) != set(columns):
        raise ValueError("Nested route requires the complete unique q001..q999 saved grid.")
    saved = frame[columns]
    if any(not pd.api.types.is_numeric_dtype(dtype)
           or pd.api.types.is_bool_dtype(dtype)
           or pd.api.types.is_complex_dtype(dtype) for dtype in saved.dtypes):
        raise ValueError("Nested saved grid must contain finite real numeric quantiles.")
    values = saved.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("Nested saved grid must contain finite real numeric quantiles.")
    if np.any(values[:, 1:] < values[:, :-1]):
        raise ValueError("Nested saved grid must be monotone across all saved rows.")
    for native, grid_column in (("lower", "q050"), ("median", "q500"), ("upper", "q950")):
        if native in frame and not np.allclose(frame[native].to_numpy(float),
                                               frame[grid_column].to_numpy(float),
                                               atol=scale*1e-6, rtol=0):
            raise ValueError(f"Nested saved-grid coherence mismatch: {grid_column} versus {native}.")

    def quantiles(X, levels):
        selected = [f"q{round(p*1000):03d}" for p in levels]
        return X[selected].set_axis(levels, axis=1)

    return quantiles


def metrics(y, bands, scale):
    y, bands = np.asarray(y, dtype=float), np.asarray(bands, dtype=float)
    if y.ndim != 1 or not len(y) or bands.shape != (len(y), 2):
        raise ValueError("Scoring requires nonempty labels and one lower/upper pair per row.")
    if not np.isfinite(y).all() or not np.isfinite(bands).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Scoring requires finite values and positive scale.")
    if np.any(bands[:, 0] > bands[:, 1]):
        raise ValueError("Cannot score crossed or empty intervals.")
    lower, upper = bands[:, 0], bands[:, 1]
    below, above = y < lower, y > upper
    width = upper - lower
    score = width + 20 * (np.maximum(lower - y, 0) + np.maximum(y - upper, 0))
    return {"rows": len(y), "coverage": float(np.mean(~(below | above))),
            "scaled_width": float(np.mean(width) / scale),
            "scaled_interval_score": float(np.mean(score) / scale),
            "lower_miss_rate": float(below.mean()), "upper_miss_rate": float(above.mean())}


def matched_width(operating_points, target=.9):
    """Interpolate a diagnostic width only when fixed points bracket coverage."""
    points = sorted((p["coverage"], p["scaled_width"]) for p in operating_points if "coverage" in p)
    exact = [width for coverage, width in points if coverage == target]
    if exact:
        return {"coverage": target, "scaled_width": min(exact), "interpolated": False}
    lower = [p for p in points if p[0] < target]
    upper = [p for p in points if p[0] > target]
    if not lower or not upper:
        return {"coverage": target, "unavailable": "fixed grid does not bracket target; no extrapolation"}
    lo, hi = lower[-1], upper[0]
    width = lo[1] + (hi[1]-lo[1]) * (target-lo[0]) / (hi[0]-lo[0])
    return {"coverage": target, "scaled_width": width, "interpolated": True,
            "bracket_coverage": [lo[0], hi[0]]}


def evaluate(frame):
    from sklearn.base import BaseEstimator, RegressorMixin
    from mapie.regression import SplitConformalRegressor, ConformalizedQuantileRegressor

    if version("MAPIE") != "1.6.0":
        raise ValueError("The baseline requires MAPIE 1.6.0.")
    required = {"partition", "y", "prediction"}
    if not required <= set(frame.columns) or frame.partition.isna().any():
        raise ValueError("Saved outputs require partition, y, and prediction.")
    numeric = ["y", "prediction"] + [c for c in ("lower", "upper", "median") if c in frame]
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Saved labels and predictions must be finite numeric values.")
    if ("lower" in frame) != ("upper" in frame):
        raise ValueError("Both native quantile columns are required together.")
    if "lower" in frame and (frame.lower > frame.upper).any():
        raise ValueError("Saved native quantiles must not cross.")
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
    def score_or_reject(bands):
        try:
            return metrics(y, bands, scale)
        except ValueError as error:
            return {"rejected": str(error)}

    for route in ("point", "cqr"):
        if route == "cqr" and not {"lower", "upper"} <= set(frame.columns):
            continue
        quantiles = None if route == "point" else lambda X: X[["lower", "upper"]]
        bands = None
        try:
            tool = RegressionIntervals(Points(), quantiles=quantiles).calibrate(cal, cal.y)
            bands = tool.predict(test).to_numpy()
            own = metrics(y, bands, scale)
        except ValueError as error:
            own = {"rejected": str(error)}
        if route == "point":
            baseline = SplitConformalRegressor(Frozen(), confidence_level=0.9, prefit=True)
        else:
            baseline = ConformalizedQuantileRegressor(
                [Frozen("lower"), Frozen("upper"), Frozen("median" if "median" in frame else "prediction")], confidence_level=0.9, prefit=True)
        baseline.conformalize(cal, cal.y.to_numpy())
        _, reference = baseline.predict_interval(test, **({"symmetric_correction": True} if route == "cqr" else {}))
        reference = reference[:, :, 0]
        ref = score_or_reject(reference)
        results[route] = {"tool": own, "mapie": ref}
        if "rejected" not in own and "rejected" not in ref:
            np.testing.assert_allclose(bands, reference, atol=1e-12, rtol=1e-12)
            results[route].update({"max_absolute_bound_delta": float(np.max(np.abs(bands-reference))),
                                  "width_improvement_fraction": 1 - own["scaled_width"] / ref["scaled_width"] if ref["scaled_width"] else None,
                                  "score_improvement_fraction": 1 - own["scaled_interval_score"] / ref["scaled_interval_score"] if ref["scaled_interval_score"] else None})
        if route == "cqr":
            results[route]["central_estimator"] = "native median" if "median" in frame else "frozen point; native median not separately saved; center does not affect interval bounds"
            _, asymmetric = baseline.predict_interval(test)
            lower_radius = conformal_radius(cal.lower.to_numpy()-cal.y.to_numpy(), .95)
            upper_radius = conformal_radius(cal.y.to_numpy()-cal.upper.to_numpy(), .95)
            independent = np.column_stack((test.lower.to_numpy()-lower_radius,
                                           test.upper.to_numpy()+upper_radius))
            np.testing.assert_allclose(independent, asymmetric[:, :, 0], atol=1e-12, rtol=1e-12)
            results[route]["mapie_default_asymmetric"] = score_or_reject(asymmetric[:, :, 0])
    if {"lower", "upper"} <= set(frame.columns):
        results["raw_native"] = metrics(y, test[["lower", "upper"]].to_numpy(), scale)
        # Prespecified uncertainty route: frozen native width, floor from proper
        # train target scale. No calibration labels fit the scale function.
        width_scale = lambda X: (X.upper - X.lower).clip(lower=scale * 1e-6)
        for route, quantiles in (("native_scaled_point", None),
                                  ("native_scaled_cqr", lambda X: X[["lower", "upper"]])):
            try:
                tool = RegressionIntervals(Points(), quantiles=quantiles,
                    scale="native_width" if quantiles is not None else width_scale,
                    scale_floor=scale*1e-6).calibrate(cal, cal.y)
                results[route] = {"uncertainty_source": "native_quantiles",
                                  "tool": metrics(y, tool.predict(test).to_numpy(), scale)}
            except ValueError as error:
                results[route] = {"rejected": str(error)}
    # Fixed operating grid; outcomes only score each frozen operating point.
    # It is diagnostic and never chooses the deployed nominal 90% correction.
    grid = {}
    routes = {"point": (False, False)}
    if "lower" in frame:
        routes.update({"cqr": (True, False), "native_scaled_point": (False, True),
                       "native_scaled_cqr": (True, True)})
    slice_reports = {}
    def report_slices(bands):
        slices = {}
        variables = {"predicted_range": (parts["proper_train"].prediction, test.prediction)}
        if "lower" in frame:
            variables["native_scale"] = (parts["proper_train"].upper-parts["proper_train"].lower,
                                         test.upper-test.lower)
        for name, (proper_values, query_values) in variables.items():
            cutpoints = np.quantile(proper_values, [.25,.5,.75])
            bins = np.searchsorted(cutpoints, query_values, side="right")
            slices[name] = {"proper_train_cutpoints": cutpoints.tolist(), "quartiles": []}
            for quartile in range(4):
                mask = bins == quartile
                slices[name]["quartiles"].append({"quartile": quartile+1,
                    **(metrics(y[mask], bands[mask], scale) if mask.any() else {"rows": 0}),
                    "gate_status": "not_audited: independent-unit metadata required"})
        return slices

    for route, (native, scaled) in routes.items():
        low_cal = cal.lower.to_numpy() if native else cal.prediction.to_numpy()
        high_cal = cal.upper.to_numpy() if native else cal.prediction.to_numpy()
        low_test = test.lower.to_numpy() if native else test.prediction.to_numpy()
        high_test = test.upper.to_numpy() if native else test.prediction.to_numpy()
        cal_scale = np.maximum(cal.upper-cal.lower, scale*1e-6) if scaled else 1.
        test_scale = np.maximum(test.upper-test.lower, scale*1e-6) if scaled else 1.
        scores = np.maximum(low_cal-cal.y.to_numpy(), cal.y.to_numpy()-high_cal) / cal_scale
        grid[route] = []
        nominal_bands = None
        for coverage in (.8, .85, .875, .9, .925, .95):
            correction = conformal_radius(scores, coverage) * test_scale
            bands = np.column_stack((low_test-correction, high_test+correction))
            if np.any(bands[:, 0] > bands[:, 1]):
                grid[route].append({"nominal": coverage, "rejected": "empty interval"})
                continue
            grid[route].append({"nominal": coverage, **metrics(y, bands, scale)})
            if coverage == .9:
                nominal_bands = bands
        slice_reports[route] = report_slices(nominal_bands) if nominal_bands is not None else {}
    if "lower" in frame:
        route = "mapie_default_asymmetric_cqr"
        grid[route] = []
        slice_reports[route] = {}
        for coverage in (.8, .85, .875, .9, .925, .95):
            lower_radius = conformal_radius(cal.lower.to_numpy()-cal.y.to_numpy(), (1+coverage)/2)
            upper_radius = conformal_radius(cal.y.to_numpy()-cal.upper.to_numpy(), (1+coverage)/2)
            bands = np.column_stack((test.lower.to_numpy()-lower_radius, test.upper.to_numpy()+upper_radius))
            measurements = score_or_reject(bands)
            grid[route].append({"nominal": coverage, **measurements})
            if coverage == .9 and "rejected" not in measurements:
                slice_reports[route] = report_slices(bands)
        slice_reports["raw_native"] = report_slices(test[["lower", "upper"]].to_numpy())
    if any(isinstance(c, str) and re.fullmatch(r"q\d+", c) for c in frame.columns):
        route = "native_nested"
        details = {
            "uncertainty_source": "native_quantiles",
            "method": "fixed central quantile bands; held-out finite-rank calibration",
            "nominal_coverage": .9,
            "quantile_grid": {"columns": 999, "minimum": .001, "maximum": .999,
                              "step": .001, "finite_radius_indices": [0, 499], "unbounded_sentinel": 500},
            "coherence_check": {"scope": "all saved rows only",
                                "native_columns": [c for c in ("lower", "median", "upper") if c in frame],
                                "absolute_tolerance": scale*1e-6, "relative_tolerance": 0,
                                "live_backend_coherence": "not established by saved-grid consistency"},
            "claim": "experimental replay; no efficiency or adoption claim",
            "coverage_limits": "IID/exchangeable scores only; ties may overcover; no conditional guarantee after finite-support rejection",
        }
        grid[route] = []
        slice_reports[route] = {}
        results[route] = details
        try:
            nested_quantiles = _saved_nested_quantiles(frame, scale)
        except ValueError as error:
            details["rejected"] = str(error)
            grid[route] = [{"nominal": coverage, "rejected": str(error)}
                           for coverage in (.8, .85, .875, .9, .925, .95)]
        else:
            for coverage in (.8, .85, .875, .9, .925, .95):
                try:
                    nested = NestedQuantileIntervals(nested_quantiles, coverage=coverage).calibrate(cal, cal.y)
                    bands = nested.predict(test).to_numpy()
                    measurements = metrics(y, bands, scale)
                    selection = {"selected_k": nested.selected_k_,
                                 "calibration_rank": nested.calibration_rank_,
                                 "calibration_size": nested.calibration_size_}
                    grid[route].append({"nominal": coverage, **selection, **measurements})
                    if coverage == .9:
                        details.update(tool=measurements, **selection)
                        slice_reports[route] = report_slices(bands)
                except ValueError as error:
                    grid[route].append({"nominal": coverage, "rejected": str(error)})
                    if coverage == .9:
                        details["rejected"] = str(error)
    return {"scale": scale, "scale_policy": "proper-train IQR; if <1e-12 std; if <1e-12 one", "results": results,
            "diagnostic_operating_grid": grid, "slices": slice_reports,
            "matched_coverage_width_diagnostic": {k: matched_width(v) for k,v in grid.items()},
            "gate_status": "not evaluated; requires dataset/regime aggregation and independent-unit support"}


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
                   "claim": ("baseline parity and experimental nested saved-output replay; not full benchmark or adoption evidence"
                             if "native_nested" in output["results"]
                             else "baseline parity only; not full benchmark or adoption evidence")})
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
