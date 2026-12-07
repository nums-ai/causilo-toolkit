"""Frozen, target-free feature preparation for matched research benchmarks."""

from numbers import Number

import numpy as np
import pandas as pd

NS_PER_DAY = 86_400_000_000_000


def _kind(dtype):
    if pd.api.types.is_datetime64_any_dtype(dtype) or getattr(dtype, "kind", None) == "M":
        return "datetime"
    if pd.api.types.is_complex_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
        raise ValueError("Complex and timedelta features require a separate explicit policy.")
    if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        return "numerical"
    if (isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)):
        return "categorical"
    raise ValueError(f"Unsupported feature dtype: {dtype}.")


def _datetime_ns(series):
    """Normalize typed or textual query dates to explicitly ns UTC storage."""
    present = series.notna()
    if not present.any():
        return pd.Series(pd.NaT, index=series.index, name=series.name, dtype="datetime64[ns, UTC]")
    if (pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype)):
        raise ValueError("Datetime query schema cannot change to ambiguous numeric epochs.")
    if (not pd.api.types.is_datetime64_any_dtype(series.dtype)
            and series[present].map(lambda value: isinstance(value, Number)).any()):
        raise ValueError("Datetime query values cannot contain ambiguous numeric epochs.")
    try:
        parsed = pd.to_datetime(series, utc=True, errors="raise", format="mixed")
        parsed = parsed.astype("datetime64[ns, UTC]")
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("Datetime feature contains unparseable values or values outside the ns UTC range.") from error
    if (present & parsed.isna()).any():
        raise ValueError("Nonmissing datetime values must parse to real timestamps.")
    return parsed


def _days_since(values, origin_ns):
    """Subtract in integer ns before float conversion, handling rare overflow.

    Nearby ns/us differences remain visible. Float64 day features cannot retain
    nanosecond resolution at every large offset and must not prove chronology.
    """
    valid = values.notna().to_numpy()
    result = np.full(len(values), np.nan, dtype=np.float64)
    ns = values.array.asi8[valid]  # _datetime_ns explicitly chose ns storage.
    with np.errstate(over="ignore"):
        delta = ns - np.int64(origin_ns)
    overflow = ((ns < origin_ns) & (delta > 0)) | ((ns > origin_ns) & (delta < 0))
    days = delta.astype(np.float64) / NS_PER_DAY
    if overflow.any():
        # Python integers avoid int64 wrapping across the full ns date range.
        days[overflow] = [(int(value)-origin_ns)/NS_PER_DAY for value in ns[overflow]]
    result[valid] = days
    return result


class CommonFeaturePreparation:
    """Fit on the full proper-train feature frame, without accepting targets.

    Typed datetime columns become float64 elapsed UTC days from their minimum
    proper-train timestamp. All-missing train columns use the fixed Unix epoch.
    Other columns are shallow-shared and unmodified. No category vocabulary is
    fitted, extended, or inferred from calibration/test rows. Retain raw time
    vectors separately for split and chronology proofs; transformed float64
    values are model inputs only. Callers needing independently mutable copies
    of other columns should explicitly copy the returned frame.
    """

    def __init__(self):
        self._columns = None

    @staticmethod
    def _frame(X):
        if (not isinstance(X, pd.DataFrame) or not X.columns.is_unique
                or not all(isinstance(column, str) for column in X.columns)):
            raise ValueError("Features must be a DataFrame with unique string column names.")

    def fit(self, X_proper):
        """Freeze schema and origins using every supplied proper-train row."""
        self._frame(X_proper)
        if X_proper.empty:
            raise ValueError("Full proper train must contain rows and feature columns.")
        kinds = {column: _kind(dtype) for column, dtype in X_proper.dtypes.items()}
        origins = {}
        for column, kind in kinds.items():
            if kind == "datetime":
                normalized = _datetime_ns(X_proper[column])
                valid = normalized.notna().to_numpy()
                origins[column] = int(normalized.array.asi8[valid].min()) if valid.any() else 0
        self._columns = tuple(X_proper.columns)
        self._kinds, self._origins = kinds, origins
        self._input_dtypes = {column: str(dtype) for column, dtype in X_proper.dtypes.items()}
        self._proper_rows = len(X_proper)
        return self

    def transform(self, X):
        """Apply the frozen origins; reject changed feature order or schema."""
        if self._columns is None:
            raise ValueError("Fit on full proper train before transforming features.")
        self._frame(X)
        if tuple(X.columns) != self._columns:
            raise ValueError("Query feature columns and order must match the fitted schema exactly.")
        transformed = {}
        for column, kind in self._kinds.items():
            if kind == "datetime":
                transformed[column] = _days_since(_datetime_ns(X[column]), self._origins[column])
            elif _kind(X[column].dtype) != kind:
                raise ValueError(f"Query feature schema changed for column {column}.")
        result = X.copy(deep=False)
        for column, values in transformed.items():
            result[column] = values
        return result

    def fit_transform(self, X_proper):
        return self.fit(X_proper).transform(X_proper)

    @property
    def kumo_stypes(self):
        if self._columns is None:
            raise ValueError("Fit feature preparation before requesting its schema.")
        return {column: "numerical" if kind in ("datetime", "numerical") else "categorical"
                for column, kind in self._kinds.items()}

    @property
    def metadata(self):
        if self._columns is None:
            raise ValueError("Fit feature preparation before requesting metadata.")
        return {"policy": {"name": "proper-train-utc-days-v1", "fit_scope": "full supplied proper train, no targets",
                    "datetime_storage_unit": "ns", "output_unit": "days", "output_dtype": "float64",
                    "nanoseconds_per_day": NS_PER_DAY, "naive_timezone": "UTC", "missing_output": "NaN",
                    "all_missing_train_origin": "1970-01-01T00:00:00+00:00",
                    "categorical_policy": "declared category/string/object columns stay unchanged; no vocabulary fitted from any query",
                    "copy_policy": "shallow frame copy; replace datetime columns only; other columns remain shared",
                    "chronology_policy": "retain raw time vectors outside this helper; float64 features are not chronology proofs",
                    "query_schema_policy": "exact column order and feature family; datetime columns may accept parseable text, not numeric epochs"},
                "columns": list(self._columns), "proper_train_rows": self._proper_rows,
                "input_dtypes": dict(self._input_dtypes), "kumo_stypes": self.kumo_stypes,
                "origins": {column: {"origin_utc": pd.Timestamp(origin, unit="ns", tz="UTC").isoformat(),
                                     "origin_unix_ns": str(origin)} for column, origin in self._origins.items()}}
