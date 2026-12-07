"""Pinned local Kumo capture; weights must already be in an offline HF cache."""

import hashlib
import os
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
    if any(float(p) != round(float(p)*1000)/1000 for p in levels):
        raise ValueError("Kumo quantile levels must lie exactly on the 1/1000 native grid.")
    return [float(p) for p in levels]

CHECKPOINT_REVISION = "3c3e10bbdb590ace29e7026847f92db3c603096d"
SMALL_CHECKPOINT_SHA256 = "fc672f536501d64356036050ac2acea7e46927f7b9ad38366abe048f88e7d423"


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class KumoCapture:
    """Fit Kumo small once on proper train, exposing its native median and bands.

    SDK 0.3.0 internally selects at most 500 features per estimator. This
    adapter rejects wider inputs by default. Explicit opt-in records the SDK's
    native feature-selection profile without claiming every feature is used. Numeric
    and pandas categorical columns are inferred; object/string columns require
    an explicit complete ``stypes`` mapping to declare categorical semantics.
    Datetime/text transformations are not inferred. No download is performed.
    """

    def __init__(self, X_context, y_context, *, seed=42, device="cuda",
                 n_estimators=1, stypes=None,allow_feature_subsampling=False):
        if version("structured-data-models") != "0.3.0":
            raise ValueError("Capture requires structured-data-models==0.3.0.")
        if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer.")
        if (not isinstance(X_context, pd.DataFrame) or X_context.empty
                or not X_context.columns.is_unique
                or not all(isinstance(c, str) for c in X_context.columns)):
            raise ValueError("Context must have rows and unique string feature names.")
        if not isinstance(allow_feature_subsampling,bool):
            raise ValueError("allow_feature_subsampling must be an explicit boolean.")
        if len(X_context.columns) > 500 and not allow_feature_subsampling:
            raise ValueError("Kumo capture rejects more than 500 features to prevent feature omission.")
        if not isinstance(y_context, pd.Series) or not y_context.index.equals(X_context.index):
            raise ValueError("Context labels must be an index-aligned Series.")
        labels = y_context.to_numpy(dtype=float)
        if not np.isfinite(labels).all():
            raise ValueError("Regression labels must be finite numeric values.")
        self._columns = tuple(X_context.columns)
        if stypes is None:
            stypes = {}
            for column, dtype in X_context.dtypes.items():
                if isinstance(dtype, pd.CategoricalDtype):
                    stypes[column] = "categorical"
                elif pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype):
                    stypes[column] = "numerical"
                else:
                    raise ValueError("Ambiguous text/datetime features require an explicit supported schema.")
        if set(stypes) != set(self._columns) or not set(stypes.values()) <= {"numerical", "categorical"}:
            raise ValueError("stypes must declare every feature as numerical or categorical.")
        self._stypes = {column: stypes[column] for column in self._columns}
        self._validate_features(X_context)
        if os.environ.get("HF_HUB_OFFLINE", "").lower() not in {"1", "true", "yes"}:
            raise ValueError("Set HF_HUB_OFFLINE=1 with the prepared pinned Kumo cache.")
        from huggingface_hub import hf_hub_download
        checkpoint = Path(hf_hub_download(repo_id="nvidia/Kumo-Tabular",
            filename="small/regressor.pt", revision="v1.0.1", local_files_only=True))
        if (not checkpoint.is_file() or checkpoint.parent.name != "small"
                or checkpoint.parent.parent.name != CHECKPOINT_REVISION
                or checkpoint.parent.parent.parent.name != "snapshots"):
            raise ValueError("Kumo cache must resolve v1.0.1 to the pinned checkpoint revision.")
        checkpoint_hash = _hash(checkpoint)
        if checkpoint_hash != SMALL_CHECKPOINT_SHA256:
            raise ValueError("Pinned Kumo checkpoint SHA-256 mismatch.")
        import torch
        from sdm import TableTensor
        from sdm.models import KumoTabular
        self._torch, self._table_type, self._device = torch, TableTensor, device
        self.config = dict(sdk="structured-data-models==0.3.0", size="small",
            task="regression", device=device, seed=seed, n_estimators=n_estimators,
            schema=dict(self._stypes), point="native median q500",
            checkpoint_revision=CHECKPOINT_REVISION, checkpoint_path=str(checkpoint),
            checkpoint_sha256=checkpoint_hash,
            outside_pretraining_scope=dict(rows=len(X_context) > 60000, features=len(self._columns) > 100),
            allow_feature_subsampling=allow_feature_subsampling,input_feature_count=len(self._columns),
            estimator_feature_cap=500,
            feature_limit_policy=("explicit SDK-native ShuffleColumns/SelectColumns(500) profile; actual internal selections not exposed"
                if allow_feature_subsampling else "reject more than 500 features; complete schema required"))
        with torch.inference_mode():
            self.model = KumoTabular(task="regression", size="small", pretrained=True, device=device)
            target = TableTensor.from_pandas(pd.DataFrame({"target": labels}, index=y_context.index),
                stypes={"target": "numerical"}, device=device)
            self.model.fit(x=self._table(X_context), y=target, num_estimators=n_estimators,
                generator=torch.Generator(device=device).manual_seed(seed))

    def _validate_features(self, rows):
        for column, kind in self._stypes.items():
            dtype = rows[column].dtype
            if pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
                raise ValueError("Datetime features need an explicit preprocessing policy before capture.")
            if kind == "numerical":
                if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_complex_dtype(dtype):
                    raise ValueError("Numerical schema columns must contain real numeric values.")
                if np.isinf(rows[column].to_numpy(dtype=float, na_value=np.nan)).any():
                    raise ValueError("Numerical features may contain missing values but not infinities.")

    def _queries(self, rows):
        if (not isinstance(rows, pd.DataFrame) or not rows.columns.is_unique
                or set(rows.columns) != set(self._columns)):
            raise ValueError("Queries must have exactly the proper-train feature columns.")
        rows = rows.reindex(columns=self._columns)
        self._validate_features(rows)
        return rows

    def _table(self, rows):
        return self._table_type.from_pandas(rows, stypes=self._stypes, device=self._device)

    def native(self, X_query):
        rows = self._queries(X_query)
        if rows.empty:
            return pd.DataFrame(index=rows.index, columns=["lower", "median", "upper"], dtype=float)
        with self._torch.inference_mode():
            output = self.model.predict(self._table(rows))
            values = np.column_stack([output[q].numerical.detach().cpu().numpy().reshape(-1)
                                      for q in ("q050", "q500", "q950")])
        if values.shape != (len(rows), 3) or not np.isfinite(values).all() or np.any(np.diff(values, axis=1) < 0):
            raise ValueError("Kumo returned invalid native P05/P50/P95 outputs.")
        return pd.DataFrame(values, columns=["lower", "median", "upper"], index=rows.index)

    def predict(self, X_query):
        return self.native(X_query)["median"].rename("prediction")

    def quantiles(self, X_query):
        return self.native(X_query)[["lower", "upper"]]

    def quantile_levels(self, X_query, levels):
        """Extract requested q001..q999 levels from one native inference.

        Validate requested outputs only; a full-grid calibration request checks
        all 999 levels. Real-backend cross-call coherence is checked separately.
        """
        levels = _quantile_levels(levels)
        rows = self._queries(X_query)
        if rows.empty:
            return pd.DataFrame(index=rows.index, columns=levels, dtype=float)
        with self._torch.inference_mode():
            output = self.model.predict(self._table(rows))
            try:
                values = np.column_stack([
                    output[f"q{round(p*1000):03d}"].numerical.detach().cpu().numpy().reshape(-1)
                    for p in levels])
            except KeyError as error:
                raise ValueError("Kumo omitted a requested native quantile.") from error
        if (values.shape != (len(rows), len(levels)) or not np.issubdtype(values.dtype, np.number)
                or not np.isrealobj(values) or not np.isfinite(values).all()
                or np.any(values[:, 1:] < values[:, :-1])):
            raise ValueError("Kumo returned invalid requested native quantiles.")
        return pd.DataFrame(values, columns=levels, index=rows.index)
