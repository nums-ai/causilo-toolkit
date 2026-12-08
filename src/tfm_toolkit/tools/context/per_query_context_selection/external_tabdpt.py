"""Optional pinned TabDPT external retrieval-first reference, not a selector arm.

Independent integration of tabdpt 1.3.2 (Apache-2.0), source revision
bd03b004cd66fb45f77539036fdd9c187c3f5493, wheel SHA256
e40d1dd5574be8e97b862e71acd66dd3bf4db6122bc60dd408b8dba419ad051e.
Weights: Layer6/TabDPT at a5ca6e01c0fa09ec68c73e958e5199d1932abb3a,
file tabdpt1_3.safetensors (Apache-2.0). No SDK or weights are downloaded here.

Native FAISS retrieval does not implement original-source-ID ties, mandatory
class coverage or dynamic eligibility. This provider cannot serve as a faithful
implementation of those selector contracts. Fit the FULL training pool once,
then supply k to prediction; never wrap it in per-query context selection.
Numerical medians and categorical vocabularies fit only training rows. The SDK
then applies its native train-fit standard scaling, PCA above model feature
capacity and digit decomposition above its direct class capacity. These are
explicit external-product behaviors, not dataset exclusion conditions.
"""

from importlib.metadata import PackageNotFoundError, version
import hashlib
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd


SDK_VERSION = '1.3.2'
SDK_COMMIT = 'bd03b004cd66fb45f77539036fdd9c187c3f5493'
SDK_WHEEL_SHA256 = 'e40d1dd5574be8e97b862e71acd66dd3bf4db6122bc60dd408b8dba419ad051e'
CHECKPOINT_REVISION = 'a5ca6e01c0fa09ec68c73e958e5199d1932abb3a'
EXPECTED_CHECKPOINT_SHA256 = '97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb'


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer.')
    return int(value)


class _TrainingEncoder:
    def __init__(self, features):
        self.columns = features.columns.copy()
        self.numeric = set(features.select_dtypes(include='number', exclude='complex').columns)
        if any(pd.api.types.is_complex_dtype(dtype) for dtype in features.dtypes):
            raise ValueError('Complex features are unsupported by the external numeric encoder.')
        self.medians = {}
        self.categories = {}
        for column in self.columns:
            values = features[column]
            if column in self.numeric:
                numeric = values.to_numpy(dtype=float, na_value=np.nan)
                if np.isinf(numeric).any():
                    raise ValueError('Numeric features must be finite or missing.')
                self.medians[column] = float(np.nanmedian(numeric)) if np.isfinite(numeric).any() else 0.
            else:
                self.categories[column] = pd.Index(pd.unique(values.dropna()))

    def transform(self, features):
        if (not isinstance(features, pd.DataFrame) or not features.columns.is_unique
                or set(features.columns) != set(self.columns)):
            raise ValueError('Queries must contain exactly the fitted feature columns.')
        encoded = np.empty((len(features), len(self.columns)), dtype=float)
        for i, column in enumerate(self.columns):
            values = features[column]
            if column in self.numeric:
                numeric = values.to_numpy(dtype=float, na_value=np.nan)
                if np.isinf(numeric).any():
                    raise ValueError('Numeric features must be finite or missing.')
                encoded[:, i] = np.where(np.isnan(numeric), self.medians[column], numeric)
            else:
                # Observed categories are 0..M-1; missing=-1; unseen=-2.
                codes = self.categories[column].get_indexer(values).astype(float)
                codes[(codes == -1) & values.notna().to_numpy()] = -2
                encoded[:, i] = codes
        return encoded


class TabDPTReference:
    """Native retrieval over a full source training pool, variable K after fit.

    ``flash`` and ``compile`` are explicit requests; SDK enables them only when
    device is exactly 'cuda'. Fit metadata records effective settings. Every fit
    builds a fresh estimator and resets Torch's RNG to the declared seed (needed
    for native randomized PCA). A failed refit invalidates the old fitted state.
    Predict calls are serialized per query, including when K covers the pool,
    so peer queries are never passed into the same native inference call.
    The native estimator mutates inference state; this provider is not thread-safe.
    """

    capabilities = {'source_id_ties': False, 'class_coverage': False,
                    'dynamic_eligibility': False, 'native_retrieval': True,
                    'single_query_calls': True}

    def __init__(self, checkpoint, *, checkpoint_sha256=EXPECTED_CHECKPOINT_SHA256,
                 device='cuda', n_ensembles=8, seed=42, compile=False, flash=True):
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise ValueError('Provide an existing local approved TabDPT checkpoint.')
        if checkpoint_sha256 != EXPECTED_CHECKPOINT_SHA256:
            raise ValueError('TabDPT reference requires the pinned approved checkpoint SHA256.')
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
            raise ValueError('seed must be an integer in [0, 2**32).')
        if not isinstance(compile, bool) or not isinstance(flash, bool):
            raise ValueError('compile and flash must be explicit booleans.')
        self.checkpoint, self.checkpoint_sha256 = path, checkpoint_sha256
        self.device, self.seed = device, int(seed)
        self.n_ensembles = _positive_integer(n_ensembles, 'n_ensembles')
        self.options = dict(model_weight_path=str(path), device=device,
                            context_reduction='retrieval', faiss_metric='l2',
                            normalizer='standard', missing_indicators=False,
                            feature_reduction='pca', clip_sigma=8.,
                            use_flash=flash, compile=compile, verbose=False)
        self._verified_signature = None
        self._estimator = None
        self.classes_ = None
        self.fit_metadata_ = None

    def _verify_checkpoint(self):
        stat = self.checkpoint.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if signature != self._verified_signature:
            digest = hashlib.sha256()
            with self.checkpoint.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != self.checkpoint_sha256:
                raise ValueError('TabDPT checkpoint does not match the pinned SHA256.')
            self._verified_signature = signature

    def fit(self, X_train, y_train, *, task='regression'):
        self._estimator = None
        self.classes_ = None
        self.fit_metadata_ = None
        if task not in ('regression', 'binary', 'multiclass'):
            raise ValueError('Declare regression, binary or multiclass task.')
        if (not isinstance(X_train, pd.DataFrame) or X_train.empty
                or not X_train.columns.is_unique or not isinstance(y_train, pd.Series)
                or not y_train.index.equals(X_train.index) or y_train.isna().any()):
            raise ValueError('Provide nonempty features with unique columns and aligned nonmissing labels.')
        encoder = _TrainingEncoder(X_train)
        features = encoder.transform(X_train)
        classes = None
        if task == 'regression':
            targets = y_train.to_numpy(dtype=float)
            if not np.isfinite(targets).all():
                raise ValueError('Regression targets must be finite.')
        else:
            classes = pd.Index(pd.unique(y_train))
            if len(classes) < 2 or (task == 'binary' and len(classes) != 2):
                raise ValueError('Classification needs at least two classes; binary needs exactly two.')
            targets = pd.Categorical(y_train, categories=classes).codes.astype(np.int64)
        self._verify_checkpoint()
        try:
            installed = version('tabdpt')
        except PackageNotFoundError as exc:
            raise ImportError('Install optional tabdpt==1.3.2 in the approved runtime.') from exc
        if installed != SDK_VERSION:
            raise RuntimeError('TabDPT reference requires tabdpt==1.3.2.')
        from tabdpt import TabDPTClassifier, TabDPTRegressor
        import torch
        estimator = (TabDPTRegressor if task == 'regression' else TabDPTClassifier)(**self.options)
        torch.manual_seed(self.seed)
        estimator.fit(features, targets)
        feature_capacity, class_capacity = int(estimator.max_features), int(estimator.max_num_classes)
        self.fit_metadata_ = dict(
            sdk_version=installed, sdk_commit=SDK_COMMIT, sdk_wheel_sha256=SDK_WHEEL_SHA256,
            checkpoint_revision=CHECKPOINT_REVISION, checkpoint_sha256=self.checkpoint_sha256,
            task=task, training_rows=len(X_train), input_features=len(X_train.columns),
            direct_feature_capacity=feature_capacity, direct_class_capacity=class_capacity,
            feature_reduction='pca' if features.shape[1] > feature_capacity else 'none',
            class_mode='native_multidigit' if classes is not None and len(classes) > class_capacity else 'direct',
            context_reduction='retrieval', faiss_metric='l2', normalizer='standard',
            numeric_missing='train_median_or_zero', categorical_missing=-1, categorical_unseen=-2,
            classes=None if classes is None else classes.tolist(), n_ensembles=self.n_ensembles,
            seed=self.seed, batch_size=1, device=self.device,
            constructor_options=self.options.copy(),
            compile_requested=self.options['compile'], flash_requested=self.options['use_flash'],
            compile_effective=bool(estimator.compile), flash_effective=bool(estimator.use_flash),
            capabilities=self.capabilities.copy())
        self._estimator, self._encoder, self._task = estimator, encoder, task
        self.classes_ = classes
        return self

    def _inputs(self, X, k):
        if self._estimator is None:
            raise ValueError('Call fit on the full training pool before prediction.')
        k = _positive_integer(k, 'k')
        return self._encoder.transform(X), dict(context_size=k, batch_size=1,
                                                n_ensembles=self.n_ensembles, seed=self.seed)

    def predict_proba(self, X, *, k):
        features, options = self._inputs(X, k)
        if self.classes_ is None:
            raise ValueError('Probability output requires classification.')
        values = np.empty((len(X), len(self.classes_)), dtype=float)
        for i in range(len(X)):
            row = np.asarray(self._estimator.ensemble_predict_proba(features[i:i+1], **options), dtype=float)
            if (row.shape != (1, len(self.classes_)) or not np.isfinite(row).all()
                    or (row < 0).any() or (row > 1).any()
                    or not np.allclose(row.sum(axis=1), 1., rtol=0, atol=1e-6)):
                raise ValueError('TabDPT returned invalid class probabilities.')
            values[i] = row[0]
        return pd.DataFrame(values, index=X.index, columns=self.classes_)

    def predict(self, X, *, k):
        if self._estimator is not None and self.classes_ is not None:
            frame = self.predict_proba(X, k=k)
            values = self.classes_.to_numpy()[frame.to_numpy().argmax(axis=1)]
        else:
            features, options = self._inputs(X, k)
            values = np.empty(len(X), dtype=float)
            for i in range(len(X)):
                row = np.asarray(self._estimator.predict(features[i:i+1], output_type='mean', **options), dtype=float)
                if row.shape != (1,) or not np.isfinite(row).all():
                    raise ValueError('TabDPT returned invalid regression predictions.')
                values[i] = row[0]
        return pd.Series(values, index=X.index, name='prediction')
