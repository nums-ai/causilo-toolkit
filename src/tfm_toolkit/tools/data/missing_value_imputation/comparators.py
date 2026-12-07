"""Train-fitted mixed comparator adapters with explicit protocol exclusions."""
import random
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


class UnsupportedComparator(ValueError):
    """The pinned comparator cannot satisfy this declared protocol/input."""


class TrainSchema:
    """Encode only observed masked-training categories; restore original cells."""
    def fit(self, X_train):
        self.columns = X_train.columns.copy()
        self.numeric, self.domains = {}, {}
        for col in self.columns:
            series = X_train[col]
            observed = series.dropna()
            if observed.empty:
                raise UnsupportedComparator(f'No observed training target in {col!r}')
            self.numeric[col] = is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype)
            if not self.numeric[col]:
                self.domains[col] = tuple(pd.unique(observed))
        return self

    def encode(self, X, *, dtype=np.float32):
        if not X.columns.equals(self.columns):
            raise ValueError('Comparator predictor schema must match training columns')
        result = np.empty(X.shape, dtype=dtype)
        for i, col in enumerate(self.columns):
            if self.numeric[col]:
                result[:, i] = X[col].to_numpy(dtype=dtype, na_value=np.nan)
            else:
                mapping = {value: code for code, value in enumerate(self.domains[col])}
                result[:, i] = X[col].map(mapping).to_numpy(dtype=dtype, na_value=np.nan)
        return result

    def restore(self, predictions, original):
        values = np.asarray(predictions)
        if values.shape != original.shape:
            raise ValueError('Comparator returned a different matrix shape')
        result = original.copy(deep=True)
        for i, col in enumerate(self.columns):
            rows = np.flatnonzero(original[col].isna().to_numpy())
            if not len(rows):
                continue
            filled = values[rows, i]
            if not np.isfinite(filled).all():
                raise ValueError('Comparator did not fill supported cells with finite values')
            if self.numeric[col]:
                converted = original[col].astype(float)
                observed = original[col].notna()
                if any(a != b for a, b in zip(original[col][observed], converted[observed])):
                    raise ValueError('Numeric round trip would change an observed scalar')
                result[col] = converted
                result.iloc[rows, i] = filled
            else:
                domain = self.domains[col]
                if not ((filled == np.floor(filled)) & (filled >= 0) & (filled < len(domain))).all():
                    raise UnsupportedComparator('Categorical output is not a valid encoded class label')
                series = original[col].astype(object)
                series.iloc[rows] = [domain[int(v)] for v in filled]
                dtype = original[col].dtype
                if isinstance(dtype, pd.CategoricalDtype):
                    extra = [v for v in domain if v not in dtype.categories]
                    dtype = pd.CategoricalDtype(list(dtype.categories) + extra, ordered=dtype.ordered)
                result[col] = series.astype(dtype)
        return result


class MedianMode:
    """Training-only median/mode sanity comparator."""
    def fit(self, X_train):
        self.schema = TrainSchema().fit(X_train)
        self.values = {}
        for col in X_train:
            observed = X_train[col].dropna()
            self.values[col] = (float(observed.median()) if self.schema.numeric[col]
                                else observed.value_counts(sort=False).idxmax())
        return self

    def transform(self, X):
        encoded = self.schema.encode(X, dtype=np.float64)
        for i, col in enumerate(X):
            value = self.values[col]
            if not self.schema.numeric[col]:
                value = self.schema.domains[col].index(value)
            # Unknown observed query categories are restored from the original.
            encoded[np.isnan(encoded[:, i]), i] = value
        return self.schema.restore(encoded, X)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class HyperImputeHeldout:
    """The exact 0.1.17 plugin has no frozen held-out transform."""
    @property
    def provenance_(self):
        return [dict(package='hyperimpute',version='0.1.17',runtime_executed=False,
                     preflight='no_frozen_heldout_transform',
                     inspected_source_revision='cbc4cc9c5f7ab11eb2596d2e6331a7284dcfbe78',
                     inspected_wheel_sha256='a856fa2b07592e9edbf69d4370d426b10e75487e2f28923970b6f5bbf391429b')]

    def fit(self, X_train):
        raise UnsupportedComparator(
            'HyperImpute 0.1.17 _fit is a no-op and _transform calls fit_transform on its input. '
            'Strict held-out mixed protocol is unsupported; numeric full-matrix use is separate.')

    def fit_transform(self, X_train):
        return self.fit(X_train)


class ExtensionsImputer:
    """Unmodified Extensions 0.6.3 / TabPFN V3_5 with train-only encoding.

    Reject inconsistent categorical routing rather than silently patching the
    published comparator or rounding regression output into categorical labels.
    """
    def __init__(self, *, device='cuda', seed=42, capture_provenance=False):
        self.device, self.seed = device, seed
        self.capture_provenance = capture_provenance

    def fit(self, X_train):
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.constants import ModelVersion
        from tabpfn_extensions.unsupervised import TabPFNUnsupervisedModel
        import torch
        self.schema = TrainSchema().fit(X_train)
        data = self.schema.encode(X_train)
        clf = TabPFNClassifier.create_default_for_version(
            ModelVersion.V3_5, device=self.device, random_state=self.seed, n_estimators=1)
        reg = TabPFNRegressor.create_default_for_version(
            ModelVersion.V3_5, device=self.device, random_state=self.seed, n_estimators=1)
        model = TabPFNUnsupervisedModel(tabpfn_clf=clf, tabpfn_reg=reg)
        categories = [i for i, col in enumerate(X_train) if not self.schema.numeric[col]]
        model.set_categorical_features(categories)
        model.fit(data)
        for i in model.categorical_features:
            full = torch.tensor(data[:, i], dtype=torch.float32)
            observed = full[~torch.isnan(full)]
            uses_full = model.use_classifier_(i, full)
            uses_observed = model.use_classifier_(i, observed)
            if uses_full != uses_observed:
                raise UnsupportedComparator(f'Extensions classifier/regressor routing disagrees for column {i}')
            if i in categories and not uses_observed:
                raise UnsupportedComparator(f'Categorical column {i} exceeds native classifier routing support')
        self.model = model
        self.inferred_categories_ = list(model.categorical_features)
        return self

    def transform(self, X):
        import torch
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        prediction = self.model.impute(self.schema.encode(X), t=1e-9, n_permutations=10)
        if self.capture_provenance:
            from tfm_toolkit.backends.provenance import capture
            paths, configurations = [], []
            self.provenance_ = []
            for estimator in [self.model.tabpfn_clf, self.model.tabpfn_reg]:
                if hasattr(estimator, 'inference_config_'):
                    resolved = estimator.model_path if isinstance(estimator.model_path, list) else [estimator.model_path]
                    paths.extend(resolved)
                    config = dict(inference_config=estimator.inference_config_,
                                  architecture_configs=getattr(estimator, 'configs_', None))
                    configurations.append(config)
                    self.provenance_.append(capture('tabpfn', 'tabpfn', '10.3.0', resolved, config))
            self.provenance_.append(capture('tabpfn-extensions', 'tabpfn_extensions', '0.6.3', paths,
                dict(t=1e-9, n_permutations=10, seed=self.seed, inferred_categories=self.inferred_categories_,
                     estimator_configurations=configurations)))
        return self.schema.restore(prediction.detach().cpu().numpy(), X)

    def fit_transform(self, X):
        return self.fit(X).transform(X)
