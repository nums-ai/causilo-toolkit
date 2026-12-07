"""Optional, version-pinned scalar predictors for attribution experiments.

These factories do not change Predictor's label-returning classification API.
Importing this module does not import or download any model runtime. Package
versions are checked when a factory is used. Callers own checkpoint approval,
revision/hash recording and batch-versus-singleton parity checks.
"""

from dataclasses import dataclass
from importlib import import_module, metadata
from typing import Callable

import numpy as np
import pandas as pd


_VERSIONS = {"causilo": ("causilo", "1.5.1"),
             "tabpfn": ("tabpfn", "10.3.0"),
             "kumo": ("structured-data-models", "0.3.0")}


def _version(name):
    package, expected = _VERSIONS[name]
    try:
        actual = metadata.version(package)
    except metadata.PackageNotFoundError as error:
        raise ImportError(f"Install {package}=={expected} explicitly before this run.") from error
    if actual != expected:
        raise ValueError(f"Attribution backend requires {package}=={expected}; found {actual}.")
    return expected


def _array(value, queries, *, matrix=False):
    if isinstance(value, (pd.Series, pd.DataFrame)) and not value.index.equals(queries.index):
        raise ValueError("Backend output index must match the query index.")
    result = np.asarray(value, dtype=float)
    if result.ndim != (2 if matrix else 1) or len(result) != len(queries):
        raise ValueError("Backend output shape does not match query rows.")
    if not np.isfinite(result).all():
        raise ValueError("Backend output must be finite.")
    return result


@dataclass(frozen=True)
class BoundScalar:
    """A row-bound class probability or regression callable, in query order."""

    _call: Callable
    class_index: int | None = None
    class_label: object = None

    def __call__(self, queries):
        return self._call(queries)

    def predict(self, queries):
        return self(queries)


class PreparedAttributionBackend:
    """Prepared model with a fixed original-column mapping and scalar output."""

    def __init__(self, task, columns, predict, *, classes=None, predict_label=None,
                 provenance=None):
        self.task = task
        self.columns = columns.copy()
        self._predict = predict
        self.classes_ = None if classes is None else np.asarray(classes).copy()
        self._predict_label = predict_label
        self.provenance = dict(provenance or {})

    def _queries(self, queries):
        if (not isinstance(queries, pd.DataFrame) or not queries.columns.is_unique
                or set(queries.columns) != set(self.columns)):
            raise ValueError("Queries must have exactly the original context feature columns.")
        return queries.reindex(columns=self.columns)

    def predict(self, queries):
        """Regression output only; classifiers require scalar_for(original_row)."""
        if self.task != "regression":
            raise ValueError("Use scalar_for(query) to bind a classification probability.")
        queries = self._queries(queries)
        if queries.empty:
            return pd.Series(index=queries.index, dtype=float, name="prediction")
        return pd.Series(_array(self._predict(queries), queries), index=queries.index,
                         name="prediction")

    def _probabilities(self, queries):
        queries = self._queries(queries)
        values = _array(self._predict(queries), queries, matrix=True)
        if (self.classes_ is None or values.shape[1] != len(self.classes_)
                or np.any(values < 0) or np.any(values > 1)
                or not np.allclose(values.sum(axis=1), 1, rtol=1e-5, atol=1e-6)):
            raise ValueError("Backend must return class-aligned normalized probabilities.")
        return values

    def scalar_for(self, query):
        """Bind the unmodified row's predicted class once, before any masking."""
        query = self._queries(query)
        if len(query) != 1:
            raise ValueError("scalar_for requires exactly one unmodified query row.")
        if self.task == "regression":
            return BoundScalar(self.predict)
        probabilities = self._probabilities(query)
        position = int(np.argmax(probabilities[0]))
        if self._predict_label is not None:
            label = self._predict_label(query)
            if isinstance(label, pd.Series) and not label.index.equals(query.index):
                raise ValueError("Backend output index must match the query index.")
            label = np.asarray(label)
            if label.shape != (1,):
                raise ValueError("Backend class prediction must have one label per query.")
            positions = np.flatnonzero(self.classes_ == label[0])
            if len(positions) != 1:
                raise ValueError("Predicted class is absent from the fitted class ordering.")
            position = int(positions[0])

        def predict_probability(queries):
            queries = self._queries(queries)
            if queries.empty:
                return pd.Series(index=queries.index, dtype=float, name="probability")
            values = self._probabilities(queries)[:, position]
            return pd.Series(values, index=queries.index, name="probability")

        return BoundScalar(predict_probability, position, self.classes_[position])


def prepare_attribution_backend(name, task, X_context, y_context, *,
                                device="cuda", seed=42, **options):
    """Fit an optional scalar backend without changing shared model contracts.

    Supported names are ``causilo``, ``tabpfn`` and ``kumo``. TabPFN requires
    caller-supplied ``model_path`` plus immutable ``checkpoint_revision``. Kumo
    0.3.0 loads its built-in v1.0.1 checkpoints; regression explains ``q500``
    (the median), selectable with ``regression_output``. Backend constructor
    options remain explicit; Kumo additionally accepts ``num_estimators``.
    """
    if name not in _VERSIONS:
        raise ValueError(f"Unsupported attribution backend: {name!r}.")
    if task not in ("classification", "regression"):
        raise ValueError("task must be classification or regression.")
    if (not isinstance(X_context, pd.DataFrame) or X_context.empty
            or not X_context.columns.is_unique):
        raise ValueError("Context must contain rows and unique original feature columns.")
    if (not isinstance(y_context, pd.Series) or not y_context.index.equals(X_context.index)
            or y_context.isna().any()):
        raise ValueError("Context labels must be nonmissing and have the same index as context.")
    if task == "classification" and y_context.nunique() < 2:
        raise ValueError("Classification context needs at least two classes.")
    version = _version(name)
    features, labels = X_context.copy(), y_context.copy()
    provenance = {"backend": name, "package_version": version, "device": device,
                  "seed": seed, "task": task, "options": dict(options)}
    if name == "kumo":
        return _prepare_kumo(task, features, labels, device, seed, options, provenance)

    module = import_module(name)
    prefix = "Causilo" if name == "causilo" else "TabPFN"
    if name == "tabpfn":
        revision = options.pop("checkpoint_revision", None)
        if (not isinstance(revision, str) or len(revision) != 40
                or any(c not in "0123456789abcdef" for c in revision.lower())
                or options.get("model_path") in (None, "auto")):
            raise ValueError("TabPFN requires explicit model_path and immutable checkpoint_revision.")
        provenance["checkpoint_revision"] = revision
    else:
        if options.get("model_version", "1.5") != "1.5":
            raise ValueError("Causilo attribution requires model_version='1.5'.")
        options["model_version"] = "1.5"
        provenance["checkpoint_revision"] = ("caller_supplied" if options.get("checkpoint_path")
                                               else "4ca2275bae85014a19422e8c18fcf8f24c5c14e1")
        provenance["model_version"] = "1.5"
    options.setdefault("random_state", seed)
    if options["random_state"] != seed:
        raise ValueError("Set random_state through seed so provenance stays consistent.")
    estimator = getattr(module, prefix + ("Classifier" if task == "classification" else "Regressor"))(
        device=device, **options)
    estimator.fit(features, labels)
    predict = estimator.predict_proba if task == "classification" else estimator.predict
    return PreparedAttributionBackend(task, features.columns, predict,
                                      classes=getattr(estimator, "classes_", None),
                                      predict_label=estimator.predict if task == "classification" else None,
                                      provenance=provenance)


def _prepare_kumo(task, features, labels, device, seed, options, provenance):
    sdm, torch = import_module("sdm"), import_module("torch")
    names = [f"feature_{i}" for i in range(len(features.columns))]
    raw = features.set_axis(names, axis=1)
    # Infer semantic types only on the official context. Every mask uses this
    # frozen mapping; internal names cannot collide with a target column.
    stypes = sdm.infer_stypes(raw)
    if any(getattr(value, "value", value) not in ("numerical", "categorical")
           for value in stypes.values()):
        raise NotImplementedError("Kumo attribution currently supports numerical/categorical columns only.")
    tensor = lambda frame: sdm.TableTensor.from_pandas(
        frame.set_axis(names, axis=1), stypes=stypes, device=device)
    classes = None
    if task == "classification":
        codes, classes = pd.factorize(labels, sort=True)
        target = pd.DataFrame({"target": codes})
    else:
        target = labels.reset_index(drop=True).to_frame("target")
    target_tensor = sdm.TableTensor.from_pandas(
        target, stypes={"target": "categorical" if task == "classification" else "numerical"},
        device=device)
    num_estimators = options.pop("num_estimators", 8)
    if options.get("pretrained", True) is not True:
        raise ValueError("Kumo attribution requires pretrained checkpoint weights.")
    output = options.pop("regression_output", "q500")
    if not isinstance(output, str) or output not in {f"q{i:03d}" for i in range(1, 1000)}:
        raise ValueError("Kumo regression_output must be q001 through q999.")
    model = sdm.models.KumoTabular(task=task, device=device, **options)
    model.eval()
    with torch.inference_mode():
        model.fit(x=tensor(features), y=target_tensor, num_estimators=num_estimators,
                  generator=torch.Generator(device=device).manual_seed(seed))

    def predict(queries):
        with torch.inference_mode():
            frame = model.predict(tensor(queries)).to_pandas()
        if len(frame) != len(queries):
            raise ValueError("Kumo output shape does not match query rows.")
        if task == "classification":
            expected = [str(i) for i in range(len(classes))]
            if set(frame.columns) != set(expected):
                raise ValueError("Kumo output classes do not match the fixed target encoding.")
            return frame[expected].to_numpy()
        return frame[output].to_numpy()

    provenance.update(checkpoint_revision="3c3e10bbdb590ace29e7026847f92db3c603096d",
                      checkpoint_tag="v1.0.1", regression_output=output,
                      num_estimators=num_estimators)
    return PreparedAttributionBackend(task, features.columns, predict,
                                      classes=classes, provenance=provenance)
