"""Explicit, pinned local classification probabilities for OOF workflows.

Provider packages load only at fit. Construction never downloads checkpoints,
changes environment settings, authenticates, or accepts terms.
"""
from importlib import import_module
from importlib.metadata import version
import hashlib
from numbers import Integral
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

CAUSILO_REVISION = "4ca2275bae85014a19422e8c18fcf8f24c5c14e1"
KUMO_REVISION = "3c3e10bbdb590ace29e7026847f92db3c603096d"
KUMO_CONFIG_SHA256 = "de7d618ec4019293e976e37371612ff9b8e71c22336c463a7225b0f130e78318"
KUMO_SHA256 = "1ff91f484e19021aaf7d9eff6cc07e6d95a60b4aaad473e83e2ab2c3bfd2b617"
TABPFN_REVISION = "06bf2ba35c80a92a3b9abb436b99cf49e7a0365e"
TABPFN_SHA256 = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"
TABPFN_FILENAME = "tabpfn-v3.5-20260909.safetensors"


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_version(package, expected):
    actual = version(package)
    if actual != expected:
        raise RuntimeError(f"Require {package}=={expected}; found {actual}.")


class _ProbabilityEstimator:
    def __init__(self, *, device, seed, n_estimators):
        if device not in {"cpu", "cuda:0"}:
            raise ValueError("device must be explicitly 'cpu' or 'cuda:0'.")
        for name, value, minimum in [("seed", seed, 0), ("n_estimators", n_estimators, 1)]:
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        self.device, self.seed, self.n_estimators = device, int(seed), int(n_estimators)

    def _context(self, X, y):
        # Invalidate previously fitted state even if refitting fails.
        for name in ("classes_", "_model", "_X", "_y", "provenance_"):
            self.__dict__.pop(name, None)
        self._table(X)
        if not isinstance(y, pd.Series) or not X.index.equals(y.index) or y.isna().any():
            raise ValueError("y must be nonmissing and match the context index exactly.")
        classes = pd.Index(pd.unique(y))
        if len(classes) < 2:
            raise ValueError("Classification requires at least two observed classes.")
        try:
            self._classes = classes.sort_values().to_numpy()
        except TypeError as exc:
            raise ValueError("Observed labels must have a consistent sortable type.") from exc
        self._columns = X.columns.copy()
        return X.reset_index(drop=True).copy(), y.reset_index(drop=True).copy()

    @staticmethod
    def _table(X):
        if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
            raise ValueError("Features must be a nonempty DataFrame with unique columns.")

    def _query(self, X):
        if not hasattr(self, "classes_"):
            raise RuntimeError("Estimator must be fitted before predicting.")
        self._table(X)
        if not X.columns.equals(self._columns):
            raise ValueError("Query features must match context columns exactly in order.")
        return X.reset_index(drop=True).copy()

    def _output(self, raw, source_classes, X):
        source_classes = pd.Index(source_classes)
        wanted = pd.Index(self.classes_)
        if not source_classes.is_unique or source_classes.hasnans or set(source_classes) != set(wanted):
            raise ValueError("Provider probability classes must match observed classes exactly.")
        if isinstance(raw, pd.DataFrame):
            if not raw.index.equals(pd.RangeIndex(len(X))) or not raw.columns.equals(source_classes):
                raise ValueError("Provider probability DataFrame must preserve query order and class columns.")
        p = np.asarray(raw, dtype=float)
        if p.shape != (len(X), len(wanted)) or not np.isfinite(p).all():
            raise ValueError("Provider probabilities must be finite rows by classes.")
        if (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0):
            raise ValueError("Provider probabilities must lie in [0,1] and sum to one.")
        return pd.DataFrame(p[:, source_classes.get_indexer(wanted)], index=X.index, columns=wanted)

    def _finish(self, model):
        if hasattr(model, "classes_"):
            actual = pd.Index(model.classes_)
            if not actual.is_unique or actual.hasnans or set(actual) != set(self._classes):
                raise ValueError("Provider fitted classes must match observed classes exactly.")
        self._model = model
        self.classes_ = self._classes.copy()
        return self


class CausiloProbabilityEstimator(_ProbabilityEstimator):
    """Causilo 1.5.1, model 1.5, with asserted checkpoint source revision."""
    def fit(self, X, y):
        X, y = self._context(X, y)
        _require_version("causilo", "1.5.1")
        provider = import_module("causilo")
        source = import_module("causilo.model_selection").MODEL_SOURCES["1.5", "classification"]
        if source.revision != CAUSILO_REVISION or source.repository != "nums-ai/causilo-1.5":
            raise RuntimeError("Unexpected Causilo classification checkpoint source.")
        model = provider.CausiloClassifier(
            model_version="1.5", device=self.device, random_state=self.seed,
            n_estimators=self.n_estimators,
        )
        model.fit(X, y)
        self.provenance_ = {"package": "causilo", "version": "1.5.1", "revision": source.revision,
                            "repository": source.repository, "model_version": "1.5"}
        return self._finish(model)

    def predict_proba(self, X):
        query = self._query(X)
        return self._output(self._model.predict_proba(query), self._model.classes_, X)


class KumoProbabilityEstimator(_ProbabilityEstimator):
    """SDM 0.3.0 small classifier; requires an explicitly prepared offline cache."""
    @staticmethod
    def _checkpoint():
        if os.environ.get("HF_HUB_OFFLINE", "").upper() not in {"1", "TRUE", "YES", "ON"}:
            raise RuntimeError("Set HF_HUB_OFFLINE=1 before importing Hugging Face/SDM; prepare the cache explicitly.")
        loaded = sys.modules.get("huggingface_hub.constants")
        if loaded is not None and not loaded.HF_HUB_OFFLINE:
            raise RuntimeError("Hugging Face was imported before offline mode was active.")
        constants = import_module("huggingface_hub.constants")
        if not constants.HF_HUB_OFFLINE:
            raise RuntimeError("Hugging Face offline mode must already be active.")
        root = Path(constants.HF_HUB_CACHE) / "models--nvidia--Kumo-Tabular"
        ref = root / "refs" / "v1.0.1"
        if not ref.is_file() or ref.read_text().strip() != KUMO_REVISION:
            raise RuntimeError("Prepared Kumo v1.0.1 cache reference does not match the pinned revision.")
        snapshot = root / "snapshots" / KUMO_REVISION
        weight = snapshot / "small" / "classifier.pt"
        if (not (snapshot / "config.json").is_file() or
                _hash(snapshot / "config.json") != KUMO_CONFIG_SHA256 or
                not weight.is_file() or _hash(weight) != KUMO_SHA256):
            raise RuntimeError("Prepared Kumo checkpoint/config missing or checkpoint SHA256 mismatch.")
        return weight

    def fit(self, X, y):
        X, y = self._context(X, y)
        _require_version("structured-data-models", "0.3.0")
        checkpoint = self._checkpoint()  # Before SDM import or model construction.
        sdm = import_module("sdm")
        model = sdm.models.KumoTabular(task="classification", size="small", device=self.device)
        self._X, self._y = X, y
        self.provenance_ = {"package": "structured-data-models", "version": "0.3.0", "size": "small",
                            "revision": KUMO_REVISION, "sha256": KUMO_SHA256,
                            "config_sha256": KUMO_CONFIG_SHA256, "path": str(checkpoint)}
        return self._finish(model)

    def predict_proba(self, X):
        query = self._query(X)
        sdm, torch = import_module("sdm"), import_module("torch")
        # Encode labels only from the fitted context; query labels are unavailable.
        target = "__tfm_probability_target__"
        while target in self._columns:
            target += "_"
        context = self._X.assign(**{target: self._y.to_numpy()})
        unknown = query.assign(**{target: pd.NA})
        frame = pd.concat([context, unknown], ignore_index=True)
        table = sdm.TableTensor.from_pandas(
            df=frame, stypes=sdm.infer_stypes(frame, overrides={target: "categorical"}), device=self.device,
        )
        n = len(context)
        with torch.inference_mode():
            result = self._model(
                x_context=table[:n].drop_columns(target), y_context=table[:n, target],
                x_query=table[n:].drop_columns(target), num_estimators=self.n_estimators,
                estimator_batch_size=1,
                generator=torch.Generator(device=self.device).manual_seed(self.seed),
            ).to_pandas()
        # SDM names columns by original class value and can permute them per run.
        names = pd.Index([str(c) for c in self.classes_])
        if not names.is_unique or set(result.columns) != set(names):
            raise ValueError("Kumo probability columns must name every observed class uniquely.")
        aligned = result.loc[:, names].copy()
        aligned.columns = pd.Index(self.classes_)
        return self._output(aligned, self.classes_, X)


class TabPFNProbabilityEstimator(_ProbabilityEstimator):
    """TabPFN 10.3.0 with a user-prepared, SHA256-pinned local 3.5 checkpoint."""
    def __init__(self, *, device, seed, n_estimators, checkpoint_path):
        super().__init__(device=device, seed=seed, n_estimators=n_estimators)
        self.checkpoint_path = Path(checkpoint_path)

    def fit(self, X, y):
        X, y = self._context(X, y)
        _require_version("tabpfn", "10.3.0")
        path = self.checkpoint_path
        if path.name != TABPFN_FILENAME or not path.is_file() or _hash(path) != TABPFN_SHA256:
            raise RuntimeError("Provide the prepared pinned TabPFN-3.5 local checkpoint with matching filename and SHA256.")
        provider, torch = import_module("tabpfn"), import_module("torch")
        # Do not suppress, spoof or bypass the provider's normal authentication/license checks.
        model = provider.TabPFNClassifier(
            model_path=str(path), device=self.device, random_state=self.seed,
            n_estimators=self.n_estimators, fit_mode="fit_preprocessors",
            inference_precision=torch.float32, n_preprocessing_jobs=1,
            ignore_pretraining_limits=False,
        )
        model.fit(X, y)
        self.provenance_ = {"package": "tabpfn", "version": "10.3.0", "revision": TABPFN_REVISION,
                            "sha256": TABPFN_SHA256, "path": str(path), "fit_mode": "fit_preprocessors",
                            "inference_precision": "float32"}
        return self._finish(model)

    def predict_proba(self, X):
        query = self._query(X)
        return self._output(self._model.predict_proba(query), self._model.classes_, X)
