"""Bounded development capture and live consistency checks for native grids.

This checks the declared rows/requests only, not universal backend coherence.
It does not change the model or tune a quantile family from evaluation labels.
"""

import math
from numbers import Real

import numpy as np
import pandas as pd

from .nested import NestedQuantileIntervals


PARTITIONS = ("proper_train", "calibration", "test")
NOMINALS = (.8, .85, .875, .9, .925, .95)
LEVELS = tuple(i/1000 for i in range(1, 1000))
GRID_COLUMNS = tuple(f"q{i:03d}" for i in range(1, 1000))


def _numeric(frame):
    if any(not pd.api.types.is_numeric_dtype(dtype)
           or pd.api.types.is_bool_dtype(dtype)
           or pd.api.types.is_complex_dtype(dtype) for dtype in frame.dtypes):
        raise ValueError("Quantiles must contain finite real numeric values.")
    # Freeze results even if a prepared backend reuses its output buffer.
    values = frame.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Quantiles must contain finite real numeric values.")
    return values


def _validate(frame, rows, levels):
    if not isinstance(frame, pd.DataFrame) or not frame.index.equals(rows.index):
        raise ValueError("Quantile output must be a DataFrame aligned with query rows.")
    if (len(frame.columns) != len(levels)
            or any(isinstance(p, (bool, np.bool_)) or not isinstance(p, Real) for p in frame.columns)
            or list(frame.columns) != list(levels)):
        raise ValueError("Quantile columns must exactly match requested numeric levels in order.")
    values = _numeric(frame)
    if np.any(values[:, 1:] < values[:, :-1]):
        raise ValueError("Quantile outputs must be monotone, including interior levels.")
    return values


def capture_grid(prepared, partitions, scale, max_rows=2000):
    """Return ``(record_dict, audit)`` without mutating baseline records.

    ``partitions`` maps proper_train/calibration/test to ``(X, record)``.
    X and record must have equal lengths; their indices may differ because
    native values and grid columns are merged by position. Quantile responses
    must preserve X's index, including duplicates. Records require lower,
    median, upper and y; only calibration y is read for band selection.

    ``scale`` is the caller's frozen proper-train target scale. Every numerical
    consistency check uses absolute tolerance ``scale * 1e-6`` and no relative
    tolerance. ``max_rows`` caps TOTAL rows over the three partitions: this is
    an explicit development limitation, not a provider/model prohibition.

    A grid/request/coherence failure returns the ORIGINAL records and rejected
    audit. Finite-support selection failures are retained per nominal level,
    separately from family coherence; they do not discard a consistent grid.
    No efficiency or adoption claim follows from a successful audit.
    """
    originals = {name: pair[1] for name, pair in partitions.items()}
    audit = {
        "status": "pending", "scope": "declared live requests only; not universal backend coherence",
        "nominals": list(NOMINALS), "grid": {"levels": 999, "minimum": .001, "maximum": .999, "step": .001},
        "row_limit": {"max_rows": max_rows, "scope": "total across partitions",
                      "kind": "development limitation, not provider prohibition"},
        "batch_checks": {"prefix_caps": [1, 32, 128], "reversal": "first 128 test rows, reversed"},
        "requests": [], "model_callback_calls": 0, "cached_calibration_requests": 0, "selections": [],
    }
    try:
        if (isinstance(scale, (bool, np.bool_)) or not isinstance(scale, Real)
                or not math.isfinite(scale) or scale <= 0):
            raise ValueError("Provide a finite positive frozen proper-train scale.")
        if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
            raise ValueError("max_rows must be a positive development row limit.")
        tolerance = float(scale)*1e-6
        audit["absolute_tolerance"] = tolerance
        audit["relative_tolerance"] = 0
        if set(partitions) != set(PARTITIONS):
            raise ValueError("Require exactly proper_train, calibration and test partitions.")
        for name in PARTITIONS:
            rows, record = partitions[name]
            if (not isinstance(rows, pd.DataFrame) or not isinstance(record, pd.DataFrame)
                    or rows.empty or len(rows) != len(record) or not record.columns.is_unique
                    or not {"lower", "median", "upper", "y"} <= set(record.columns)):
                raise ValueError("Each partition requires nonempty rows and equally sized native records.")
            if set(GRID_COLUMNS) & set(record.columns):
                raise ValueError("Baseline records already contain grid columns; refusing to overwrite.")
        audit["partition_rows"] = {name: len(partitions[name][0]) for name in PARTITIONS}
        audit["total_rows"] = sum(audit["partition_rows"].values())
        if audit["total_rows"] > max_rows:
            raise ValueError("Total rows exceed the explicit development grid-capture limit.")

        def request(name, partition, rows, levels, expected, compare_positions=None, row_positions=None):
            check = {"name": name, "partition": partition, "rows": len(rows), "levels": list(levels),
                     "row_positions": list(range(len(rows))) if row_positions is None else row_positions.tolist(),
                     "compared_levels": list(levels) if compare_positions is None else [levels[i] for i in compare_positions],
                     "reference": "saved full grid" if compare_positions is None else "saved lower/median/upper",
                     "status": "running", "max_absolute_delta": None}
            audit["requests"].append(check)
            audit["model_callback_calls"] += 1
            try:
                raw = prepared.quantile_levels(rows.copy(), list(levels))
                values = _validate(raw, rows, levels)
                compared = values if compare_positions is None else values[:, compare_positions]
                with np.errstate(over="ignore", invalid="ignore"):
                    delta = float(np.max(np.abs(compared-expected)))
                check["max_absolute_delta"] = delta if math.isfinite(delta) else None
                if not math.isfinite(delta) or delta > tolerance:
                    raise ValueError("Native quantile coherence mismatch at frozen absolute tolerance.")
                check["status"] = "passed"
                return values
            except Exception as error:
                check.update(status="rejected", reason=f"{type(error).__name__}: {error}")
                raise

        grids = {}
        for name in PARTITIONS:
            rows, record = partitions[name]
            native = _numeric(record[["lower", "median", "upper"]])
            grids[name] = request(f"full_grid/{name}", name, rows, LEVELS, native, [49, 499, 949])

        cal_rows, cal_record = partitions["calibration"]
        labels = pd.Series(cal_record.y.to_numpy(), index=cal_rows.index)

        def cached_calibration(rows, levels):
            audit["cached_calibration_requests"] += 1
            positions = [round(p*1000)-1 for p in levels]
            return pd.DataFrame(grids["calibration"][:, positions], index=rows.index, columns=levels)

        union = set()
        for nominal in NOMINALS:
            selection = {"nominal": nominal, "calibration_rows": len(cal_rows),
                         "calibration_rank": math.ceil(nominal*(len(cal_rows)+1))}
            try:
                nested = NestedQuantileIntervals(cached_calibration, coverage=nominal).calibrate(cal_rows, labels)
                k = nested.selected_k_
                selected_levels = [.5] if k == 0 else [(500-k)/1000, (500+k)/1000]
                selection.update(status="selected", selected_k=k, levels=selected_levels)
                union.update(selected_levels)
            except ValueError as error:
                selection.update(status="rejected", reason=str(error),
                                 selected_k=500 if "sentinel 500" in str(error) else None)
            audit["selections"].append(selection)

        union_levels = sorted(union)
        audit["union_selected_levels"] = union_levels
        if union_levels:
            positions = [round(p*1000)-1 for p in union_levels]
            for name in PARTITIONS:
                request(f"union_selected/{name}", name, partitions[name][0], union_levels, grids[name][:, positions])
            audit["selected_level_coherence"] = "verified on declared requests"
        else:
            audit["selected_level_coherence"] = "not applicable: no finite selection"

        nominal = next(s for s in audit["selections"] if s["nominal"] == .9)
        if nominal["status"] == "selected":
            rows = partitions["test"][0]
            levels = nominal["levels"]
            columns = [round(p*1000)-1 for p in levels]
            row_sets = [("full", np.arange(len(rows)))]
            row_sets.extend((f"prefix_{cap}", np.arange(min(cap, len(rows)))) for cap in (1, 32, 128))
            row_sets.append(("reversed_first_128", np.arange(min(128, len(rows)))[::-1]))
            for name, positions in row_sets:
                request(f"nominal90/test/{name}", "test", rows.iloc[positions], levels,
                        grids["test"][positions][:, columns], row_positions=positions)
            audit["nominal90_batch_coherence"] = "verified on declared full/prefix/reversed requests"
        else:
            audit["nominal90_batch_coherence"] = "not applicable: nominal selection rejected"

        updated = {name: pd.concat([originals[name].copy(),
                   pd.DataFrame(grids[name], index=originals[name].index, columns=GRID_COLUMNS)], axis=1)
                   for name in PARTITIONS}
        audit["status"] = "verified"
        return updated, audit
    except Exception as error:
        audit.update(status="rejected", reason=f"{type(error).__name__}: {error}")
        return originals, audit


__all__ = ["capture_grid"]
