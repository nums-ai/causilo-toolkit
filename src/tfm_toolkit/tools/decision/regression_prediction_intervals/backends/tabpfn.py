"""Pinned local TabPFN v3.5 research capture with an explicit checkpoint."""

import hashlib
from importlib.metadata import version
from pathlib import Path
from numbers import Real

import numpy as np
import pandas as pd


def _quantile_levels(levels):
    try:
        levels = list(levels)
    except TypeError as error:
        raise ValueError("Quantile levels must be a sorted nonempty sequence.") from error
    if (not levels or any(isinstance(p, (bool, np.bool_)) or not isinstance(p, Real)
                          or not np.isfinite(p) or not .001 <= p <= .999 for p in levels)
            or any(a >= b for a, b in zip(levels, levels[1:]))):
        raise ValueError("Quantile levels must be sorted unique finite probabilities within .001.. .999.")
    return [float(p) for p in levels]

CHECKPOINT_REVISION = "06bf2ba35c80a92a3b9abb436b99cf49e7a0365e"
CHECKPOINT_SHA256 = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
CHECKPOINT_FILENAME = "tabpfn-v3.5-20260909.safetensors"


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TabPFNCapture:
    """Fit a frozen v3.5 mean predictor and native P05/P50/P95 quantiles.

    Intended for the separately reported permitted research reference. The
    caller supplies the already downloaded checkpoint and owns applicable model
    permissions. Default SDK input limits remain enabled; no rows/features are
    subsampled by this adapter. SDK preprocessing is fitted on proper train.
    """

    def __init__(self, X_context, y_context, *, checkpoint, seed=42, device="cuda",
                 n_estimators=1, n_preprocessing_jobs=1):
        if version("tabpfn") != "10.3.0":
            raise ValueError("Capture requires tabpfn==10.3.0.")
        for name, count in (("n_estimators", n_estimators), ("n_preprocessing_jobs", n_preprocessing_jobs)):
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if (not isinstance(X_context, pd.DataFrame) or X_context.empty
                or not X_context.columns.is_unique
                or not all(isinstance(c, str) for c in X_context.columns)):
            raise ValueError("Context must have rows and unique string feature names.")
        if not isinstance(y_context, pd.Series) or not y_context.index.equals(X_context.index):
            raise ValueError("Context labels must be an index-aligned Series.")
        if not np.isfinite(y_context.to_numpy(dtype=float)).all():
            raise ValueError("Regression labels must be finite numeric values.")
        self._columns = tuple(X_context.columns)
        self._validate_features(X_context)
        checkpoint = Path(checkpoint).expanduser().absolute()
        if not checkpoint.is_file() or checkpoint.name != CHECKPOINT_FILENAME:
            raise ValueError("Provide the existing explicitly named TabPFN v3.5 checkpoint.")
        if checkpoint.resolve().suffix!=".safetensors":
            raise ValueError("TabPFN requires a real named safetensors checkpoint; extensionless HF blob symlinks select the wrong SDK loader.")
        checkpoint_hash = _hash(checkpoint)
        if checkpoint_hash != CHECKPOINT_SHA256:
            raise ValueError("Pinned TabPFN checkpoint SHA-256 mismatch.")
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        self.config = dict(sdk="tabpfn==10.3.0", model_version="v3.5", device=device,
            seed=seed, n_estimators=n_estimators, n_preprocessing_jobs=n_preprocessing_jobs,
            fit_mode="fit_with_cache", point="mean", checkpoint_path=str(checkpoint),
            checkpoint_revision=CHECKPOINT_REVISION, checkpoint_sha256=checkpoint_hash,
            schema={c: str(X_context[c].dtype) for c in self._columns},
            input_limit_policy="SDK defaults enabled; no adapter subsampling")
        self.model = TabPFNRegressor.create_default_for_version(ModelVersion.V3_5,
            device=device, random_state=seed, n_preprocessing_jobs=n_preprocessing_jobs,
            model_path=str(checkpoint), n_estimators=n_estimators, fit_mode="fit_with_cache")
        self.model.fit(X_context.copy(), y_context.copy())
        resolved=getattr(self.model,"inference_config_",None)
        limits={}
        for field in ("MAX_NUMBER_OF_SAMPLES","MAX_NUMBER_OF_FEATURES","MAX_CPU_SAMPLES",
                      "SUBSAMPLE_SAMPLES","SAMPLE_SUBSAMPLING_METHOD","FEATURE_SUBSAMPLING_METHOD",
                      "FEATURE_SUBSAMPLING_CONSTANT_FEATURE_COUNT","FEATURE_SUBSAMPLING_IMPORTANCE_TOP_K_COUNT"):
            if resolved is not None and hasattr(resolved,field):
                value=getattr(resolved,field)
                if isinstance(value,np.generic):value=value.item()
                if hasattr(value,"value"):value=value.value
                limits[field]=value if value is None or isinstance(value,(str,int,float,bool)) else {
                    "recorded":False,"type":type(value).__name__}
        self.config["resolved_inference_limits"]=limits or {"status":"not exposed"}
        if hasattr(self.model,"n_estimators_"):
            self.config["resolved_n_estimators"]=int(self.model.n_estimators_)

    @staticmethod
    def _validate_features(rows):
        for column, dtype in rows.dtypes.items():
            if (pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype)
                    or pd.api.types.is_complex_dtype(dtype)):
                raise ValueError("Datetime/complex features need an explicit preprocessing policy before capture.")
            if pd.api.types.is_numeric_dtype(dtype) and np.isinf(rows[column].to_numpy(dtype=float, na_value=np.nan)).any():
                raise ValueError("Numerical features may contain missing values but not infinities.")

    def _queries(self, rows):
        if (not isinstance(rows, pd.DataFrame) or not rows.columns.is_unique
                or set(rows.columns) != set(self._columns)):
            raise ValueError("Queries must have exactly the proper-train feature columns.")
        rows = rows.reindex(columns=self._columns)
        self._validate_features(rows)
        return rows

    def predict(self, X_query):
        rows = self._queries(X_query)
        if rows.empty:
            return pd.Series(index=rows.index, dtype=float, name="prediction")
        values = np.asarray(self.model.predict(rows, output_type="mean"), dtype=float)
        if values.shape != (len(rows),) or not np.isfinite(values).all():
            raise ValueError("TabPFN returned invalid point predictions.")
        return pd.Series(values, index=rows.index, name="prediction")

    def native(self, X_query):
        rows = self._queries(X_query)
        if rows.empty:
            return pd.DataFrame(index=rows.index, columns=["lower", "median", "upper"], dtype=float)
        raw = self.model.predict(rows, output_type="quantiles", quantiles=[.05, .5, .95])
        values = np.column_stack(raw).astype(float)
        if values.shape != (len(rows), 3) or not np.isfinite(values).all() or np.any(np.diff(values, axis=1) < 0):
            raise ValueError("TabPFN returned invalid native P05/P50/P95 outputs.")
        return pd.DataFrame(values, columns=["lower", "median", "upper"], index=rows.index)

    def quantiles(self, X_query):
        return self.native(X_query)[["lower", "upper"]]

    def quantile_levels(self, X_query, levels):
        """Request native quantiles with one model call and numeric level columns.

        Checks requested values only; full-grid/pair coherence on the real
        backend remains a separate validation requirement.
        """
        levels = _quantile_levels(levels)
        rows = self._queries(X_query)
        if rows.empty:
            return pd.DataFrame(index=rows.index, columns=levels, dtype=float)
        raw = self.model.predict(rows, output_type="quantiles", quantiles=levels)
        if (not isinstance(raw, (list, tuple)) or len(raw) != len(levels)
                or any(np.asarray(column).shape != (len(rows),) for column in raw)):
            raise ValueError("TabPFN returned invalid requested native quantile shapes.")
        values = np.column_stack(raw)
        if (not np.issubdtype(values.dtype, np.number) or not np.isrealobj(values)
                or not np.isfinite(values).all() or np.any(values[:, 1:] < values[:, :-1])):
            raise ValueError("TabPFN returned invalid requested native quantiles.")
        return pd.DataFrame(values, columns=levels, index=rows.index)
