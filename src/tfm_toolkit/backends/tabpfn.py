"""Optional local TabPFN 3.5 adapter with an explicit approved checkpoint."""

from importlib.metadata import PackageNotFoundError, version
import hashlib
from numbers import Integral
from pathlib import Path
import re

import numpy as np
import pandas as pd


class TabPFN:
    """Pinned TabPFN 10.3.0 local execution; no implicit model download.

    The checkpoint must already be available under an approved license. Keep
    its original v3.5 filename because the SDK infers model version from it.
    Estimator count is fixed across pool sizes. Opt-in reuse_model retains a
    serial estimator across refits; actual weight/cache reuse must be measured.
    Preparing another context invalidates older callbacks in that mode.
    """

    def __init__(self, task, *, checkpoint_path, checkpoint_sha256, device="cuda",
                 random_state=42, n_estimators=8, fit_mode="fit_with_cache",
                 inference_precision="auto", reuse_model=False):
        if task not in ("classification", "regression"):
            raise ValueError("TabPFN task must be classification or regression.")
        if (isinstance(n_estimators, bool) or not isinstance(n_estimators, Integral)
                or n_estimators < 1):
            raise ValueError("n_estimators must be a positive integer.")
        if fit_mode not in ("fit_with_cache", "fit_preprocessors"):
            raise ValueError("Use the local fit_with_cache or fit_preprocessors execution mode.")
        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file() or "v3.5" not in path.name or "fast" in path.name or path.suffix != ".safetensors":
            raise ValueError("Provide an existing approved TabPFN-3.5 checkpoint with its original filename.")
        if not isinstance(checkpoint_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256):
            raise ValueError("Declare the approved checkpoint's SHA256.")
        self.task, self.checkpoint_path = task, path
        self.checkpoint_sha256 = checkpoint_sha256
        self.options = dict(model_path=str(path), device=device, random_state=random_state,
                            n_estimators=int(n_estimators), auto_scale_n_estimators=False,
                            fit_mode=fit_mode, inference_precision=inference_precision,
                            n_preprocessing_jobs=1, ignore_pretraining_limits=False)
        self.reuse_model = reuse_model
        self._estimator = None
        self._generation = 0
        self._verified_stat = None

    def _verify_checkpoint(self):
        stat = self.checkpoint_path.stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        if signature != self._verified_stat:
            digest = hashlib.sha256()
            with self.checkpoint_path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != self.checkpoint_sha256:
                raise ValueError("TabPFN checkpoint SHA256 does not match the approved revision.")
            self._verified_stat = signature

    def _prepare(self, features, labels):
        if self.task == "classification" and labels.nunique() < 2:
            raise ValueError("TabPFN classification requires at least two eligible training classes.")
        try:
            installed = version("tabpfn")
        except PackageNotFoundError as error:
            raise ImportError("Install the optional tabpfn==10.3.0 runtime in the approved execution environment.") from error
        if installed != "10.3.0":
            raise RuntimeError("This adapter requires tabpfn==10.3.0.")
        self._verify_checkpoint()
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        estimator = self._estimator if self.reuse_model else None
        if estimator is None:
            model_type = TabPFNClassifier if self.task == "classification" else TabPFNRegressor
            estimator = model_type(**self.options)
        if self.reuse_model:
            self._generation += 1
            self._estimator = estimator
        generation = self._generation
        estimator.fit(features, labels)
        return estimator, generation

    def _check_generation(self, generation):
        if self.reuse_model and generation != self._generation:
            raise RuntimeError("This TabPFN context was replaced; use separate backends for concurrent contexts.")

    def prepare(self, X_context, y_context):
        estimator, generation = self._prepare(X_context, y_context)

        def predict(queries):
            self._check_generation(generation)
            values = (estimator.predict(queries, output_type="mean") if self.task == "regression"
                      else estimator.predict(queries))
            values = np.asarray(values)
            if values.shape != (len(queries),):
                raise ValueError("TabPFN must return exactly one point prediction per query.")
            if self.task == "regression" and not np.isfinite(values.astype(float)).all():
                raise ValueError("TabPFN returned nonfinite regression predictions.")
            if self.task == "classification" and (pd.isna(values).any()
                    or not pd.Series(values).isin(estimator.classes_).all()):
                raise ValueError("TabPFN returned an unknown or missing predicted class.")
            return pd.Series(values, index=queries.index, name="prediction")

        return predict

    def prepare_proba(self, X_context, y_context):
        if self.task != "classification":
            raise ValueError("Probability output requires a classification backend.")
        estimator, generation = self._prepare(X_context, y_context)
        classes = pd.Index(estimator.classes_).copy()
        if not classes.is_unique or classes.hasnans or len(classes) < 2:
            raise ValueError("TabPFN must declare unique non-missing fitted classes.")

        def predict_proba(queries):
            self._check_generation(generation)
            values = np.asarray(estimator.predict_proba(queries), dtype=float)
            if (values.shape != (len(queries), len(classes)) or not np.isfinite(values).all()
                    or (values < 0).any() or (values > 1).any()
                    or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-6)):
                raise ValueError("TabPFN returned invalid class probability rows.")
            return pd.DataFrame(values, index=queries.index, columns=classes)

        return predict_proba
