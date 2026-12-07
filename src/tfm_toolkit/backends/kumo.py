"""Optional local Kumo Tabular adapter for structured-data-models 0.3.0.

Independently authored API integration against NVIDIA SDK commit
c4e648505c09bbd54768618223b0b8f91b296313 (Apache-2.0). Model weights are a
separate OpenMDW-1.1 asset. Only an explicit local checkpoint is loaded; this
adapter never asks the SDK to download pretrained weights.
"""

from importlib.metadata import version
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd


class Kumo:
    """Prepare local cached Kumo Tabular contexts with train-only schemas.

    The reference checkpoint is nvidia/Kumo-Tabular v1.0.1, revision
    3c3e10bbdb590ace29e7026847f92db3c603096d. Caller supplies the approved
    classifier/regressor file and matching size. Default execution is eight
    estimators, one estimator per batch, with a device-matched generator seeded to 42.

    Regression's native output is 999 quantiles. ``regression_summary='mean'``
    averages those quantiles as an approximate predictive mean; ``'median'``
    returns q500. Record this explicit reduction in paired comparisons.

    Default prepared contexts remain independent. Opt-in ``reuse_model``
    retains weights for serial refits but invalidates earlier callbacks when
    another context is prepared. Instances are not thread-safe. The SDK's
    default recipe uses at most 500 columns per estimator.
    """

    def __init__(self, task, *, checkpoint_path, size="small", device="cuda",
                 seed=42, num_estimators=8, estimator_batch_size=1,
                 regression_summary="mean", reuse_model=False):
        if task not in ("classification", "regression"):
            raise ValueError("Kumo task must be classification or regression.")
        if size not in ("small", "medium", "large"):
            raise ValueError("Kumo size must be small, medium, or large.")
        if regression_summary not in ("mean", "median"):
            raise ValueError("regression_summary must be mean or median.")
        for name, value in (("num_estimators", num_estimators), ("estimator_batch_size", estimator_batch_size)):
            if value is None and name == "estimator_batch_size":
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        self.task = task
        self.checkpoint_path = Path(checkpoint_path)
        self.size, self.device, self.seed = size, device, seed
        self.num_estimators, self.estimator_batch_size = int(num_estimators), estimator_batch_size
        self.regression_summary, self.reuse_model = regression_summary, reuse_model
        self._model = None
        self._generation = 0

    def _prepare(self, X_context, y_context):
        if (not isinstance(X_context, pd.DataFrame) or X_context.empty
                or not X_context.columns.is_unique or not all(isinstance(c, str) for c in X_context)):
            raise ValueError("Kumo needs nonempty features with unique string column names.")
        if (not isinstance(y_context, pd.Series) or not y_context.index.equals(X_context.index)
                or y_context.isna().any()):
            raise ValueError("Context labels must be a non-missing Series aligned to features.")
        if not self.checkpoint_path.is_file():
            raise ValueError("Supply an existing approved local Kumo checkpoint file.")
        try:
            import sdm
            import torch
            from sdm.models import KumoTabular
        except ModuleNotFoundError as error:
            if error.name not in ("sdm", "torch"):
                raise
            raise ImportError("Install structured-data-models==0.3.0 and its supported PyTorch runtime.") from error
        if version("structured-data-models") != "0.3.0":
            raise RuntimeError("Kumo adapter requires structured-data-models==0.3.0.")
        features, labels = X_context.copy(), y_context.copy()
        stypes = sdm.infer_stypes(features)
        if set(stypes) != set(features.columns) or any(
                t not in (sdm.Stype.numerical, sdm.Stype.categorical) for t in stypes.values()):
            raise ValueError("Kumo adapter supports numerical and categorical features without dropped columns.")
        classes = None
        if self.task == "classification":
            try:
                classes = pd.Index(pd.unique(labels)).sort_values()
            except TypeError as error:
                raise ValueError("Classification labels must have a sortable stable class order.") from error
            if len(classes) < 2:
                raise ValueError("Kumo classification requires at least two context classes.")
            target = pd.DataFrame({"target": classes.get_indexer(labels)}, index=features.index)
            target_stype = sdm.Stype.categorical
        else:
            values = labels.to_numpy(float)
            if not np.isfinite(values).all():
                raise ValueError("Regression context labels must be finite.")
            target = pd.DataFrame({"target": values}, index=features.index)
            target_stype = sdm.Stype.numerical
        x = sdm.TableTensor.from_pandas(features, stypes, device=self.device)
        y = sdm.TableTensor.from_pandas(target, {"target": target_stype}, device=self.device)
        model = self._model if self.reuse_model else None
        if model is None:
            model = KumoTabular(task=self.task, size=self.size, pretrained=False, device=self.device)
            state = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
            model.models[self.task].load_state_dict(state, strict=True)
            model.eval()
        if self.reuse_model:
            self._generation += 1
            self._model = model
        generation = self._generation
        model.fit(x=x, y=y, num_estimators=self.num_estimators,
                  estimator_batch_size=self.estimator_batch_size,
                  generator=torch.Generator(device=self.device).manual_seed(self.seed))
        columns = features.columns.copy()

        def predict_frame(queries):
            if self.reuse_model and generation != self._generation:
                raise RuntimeError("This Kumo context was replaced; use separate backend instances for resident contexts.")
            if (not isinstance(queries, pd.DataFrame) or not queries.columns.is_unique
                    or set(queries.columns) != set(columns)):
                raise ValueError("Query features must match the context feature columns exactly.")
            if queries.empty:
                names = [str(i) for i in range(len(classes))] if classes is not None else [f"q{i:03d}" for i in range(1, 1000)]
                return pd.DataFrame(index=queries.index, columns=names, dtype=float)
            query_tensor = sdm.TableTensor.from_pandas(queries.reindex(columns=columns), stypes, device=self.device)
            frame = model.predict(query_tensor).to_pandas()
            if not isinstance(frame, pd.DataFrame) or len(frame) != len(queries) or not frame.columns.is_unique:
                raise ValueError("Kumo returned malformed prediction rows or columns.")
            frame = frame.copy()
            frame.index = queries.index
            return frame

        return predict_frame, classes

    @staticmethod
    def _probabilities(frame, classes):
        names = [str(i) for i in range(len(classes))]
        if set(frame.columns) != set(names):
            raise ValueError("Kumo probability columns do not match encoded training classes.")
        values = frame.reindex(columns=names).to_numpy(float)
        if (not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
                or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6)):
            raise ValueError("Kumo probabilities must be finite and sum to one.")
        return pd.DataFrame(values, index=frame.index, columns=classes)

    def prepare_proba(self, X_context, y_context):
        if self.task != "classification":
            raise ValueError("Probability output requires classification.")
        predict_frame, classes = self._prepare(X_context, y_context)
        return lambda queries: self._probabilities(predict_frame(queries), classes)

    def prepare(self, X_context, y_context):
        predict_frame, classes = self._prepare(X_context, y_context)

        def predict(queries):
            frame = predict_frame(queries)
            if classes is not None:
                probabilities = self._probabilities(frame, classes)
                values = classes.to_numpy()[probabilities.to_numpy().argmax(axis=1)]
            else:
                names = [f"q{i:03d}" for i in range(1, 1000)]
                if set(frame.columns) != set(names):
                    raise ValueError("Kumo regression must return q001 through q999.")
                quantiles = frame.reindex(columns=names).to_numpy(float)
                if not np.isfinite(quantiles).all() or (np.diff(quantiles, axis=1) < -1e-6).any():
                    raise ValueError("Kumo regression quantiles must be finite and nondecreasing.")
                values = quantiles.mean(axis=1) if self.regression_summary == "mean" else quantiles[:, 499]
            return pd.Series(values, index=queries.index, name="prediction")

        return predict
