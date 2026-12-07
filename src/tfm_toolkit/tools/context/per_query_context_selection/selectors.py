"""Train-only mixed-feature retrieval and matched fixed selection.

These policies are independent implementations. No test labels or peer queries
are used. Row position breaks distance ties; callers must preserve manifest order.
"""

from numbers import Integral

import numpy as np
import pandas as pd


def _budget(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("n_neighbors must be a positive integer.")
    return int(value)


def cover_classes(ranking, labels, size, classification):
    """Reserve each eligible class's best row, then fill by rank."""
    ranking = np.asarray(ranking, dtype=int)
    size = min(size, len(ranking))
    if not classification:
        return tuple(sorted(ranking[:size].tolist()))
    ranked_labels = labels.iloc[ranking]
    representatives = ranking[~ranked_labels.duplicated().to_numpy()]
    if len(representatives) > size:
        raise ValueError("Class count exceeds requested context cap.")
    chosen = set(representatives.tolist())
    for row in ranking:
        if len(chosen) == size:
            break
        chosen.add(int(row))
    return tuple(sorted(chosen))


class FixedContext:
    """Seeded fixed sample with the same class-coverage rule as retrieval.

    Classification uses proportional stratification with one slot per class.
    """

    def __init__(self, n_neighbors, *, classification=False, seed=42):
        self.n_neighbors = _budget(n_neighbors)
        self.classification = classification
        self.seed = seed

    def prepare(self, X_context, y_context):
        size = min(self.n_neighbors, len(X_context))
        rng = np.random.default_rng(self.seed)
        ranking = rng.permutation(len(X_context))
        if self.classification:
            classes = pd.unique(y_context)
            if len(classes) > size:
                raise ValueError("Class count exceeds requested context cap.")
            # Allocate the remaining slots proportionally, with deterministic
            # largest-remainder rounding and no duplicate or exhausted classes.
            counts = np.array([(y_context == c).sum() for c in classes])
            allocation = np.ones(len(classes), dtype=int)
            remaining = size - len(classes)
            capacities = counts - 1
            if remaining and capacities.sum():
                quotas = remaining * capacities / capacities.sum()
                allocation += np.floor(quotas).astype(int)
                for j in np.argsort(-(quotas - np.floor(quotas)), kind="stable")[:size - allocation.sum()]:
                    allocation[j] += 1
            selected = []
            for c, count in zip(classes, allocation):
                selected.extend([r for r in ranking if y_context.iloc[r] == c][:count])
            rows = tuple(sorted(selected))
        else:
            rows = tuple(sorted(ranking[:size].tolist()))

        def select(queries):
            for _ in range(len(queries)):
                yield rows

        return select


class MixedFeatureContext:
    """Exact robust-scaled numerical and categorical-mismatch retrieval.

    Numerical missing values use train medians (zero for all-missing columns).
    Categorical missing values match each other and differ from observed values.
    Modality weights are explicit; tuning must use outer-training inner folds.
    """

    def __init__(self, n_neighbors, *, classification=False,
                 numeric_weight=1.0, categorical_weight=1.0):
        self.n_neighbors = _budget(n_neighbors)
        weights = np.array([numeric_weight, categorical_weight], dtype=float)
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() == 0:
            raise ValueError("Weights must be finite, nonnegative, and not all zero.")
        self.numeric_weight, self.categorical_weight = weights
        self.classification = classification

    def prepare(self, X_context, y_context):
        numeric = list(X_context.select_dtypes(include="number", exclude="complex").columns)
        categorical = [c for c in X_context if c not in numeric]
        if not ((numeric and self.numeric_weight) or (categorical and self.categorical_weight)):
            raise ValueError("At least one present modality must have positive weight.")
        values = X_context[numeric].to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError("Infinite numeric values are unsupported.")
        medians = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0
                            for c in values.T])
        values = np.where(np.isnan(values), medians, values)
        scales = (np.quantile(values, .75, axis=0) - np.quantile(values, .25, axis=0)
                  if numeric else np.array([]))
        scales[scales == 0] = 1
        categories = X_context[categorical].astype(object)
        # A private object cannot collide with an observed category string.
        missing = object()
        categories = categories.where(categories.notna(), missing).to_numpy()
        labels = y_context.reset_index(drop=True).copy()

        def select(queries):
            for _, query in queries.iterrows():
                distances = np.zeros(len(X_context))
                if numeric and self.numeric_weight:
                    q = query[numeric].to_numpy(dtype=float, na_value=np.nan)
                    if np.isinf(q).any():
                        raise ValueError("Infinite numeric values are unsupported.")
                    q = np.where(np.isnan(q), medians, q)
                    distances += self.numeric_weight * np.mean(((values - q) / scales) ** 2, axis=1)
                if categorical and self.categorical_weight:
                    q = query[categorical].astype(object)
                    q = q.where(q.notna(), missing).to_numpy()
                    distances += self.categorical_weight * np.mean(categories != q, axis=1)
                ranking = np.argsort(distances, kind="stable")
                yield cover_classes(ranking, labels, self.n_neighbors, self.classification)

        return select


class LeafContext:
    """Supervised equal-weight tree-leaf similarity using CatBoost 1.2.10.

    Fit a fresh policy on each inner training fold when tuning; preparing this
    policy on outer training and scoring inner validation would leak labels.
    """

    def __init__(self, n_neighbors, *, classification=False, seed=42,
                 iterations=64, depth=6, thread_count=1):
        self.n_neighbors = _budget(n_neighbors)
        self.classification = classification
        self.options = dict(iterations=iterations, depth=depth, random_seed=seed,
                            thread_count=thread_count, verbose=False,
                            allow_writing_files=False, task_type="CPU")

    def prepare(self, X_context, y_context):
        from importlib.metadata import version
        if version("catboost") != "1.2.10":
            raise RuntimeError("LeafContext requires catboost==1.2.10.")
        from catboost import CatBoostClassifier, CatBoostRegressor
        numeric = list(X_context.select_dtypes(include="number", exclude="complex").columns)
        categorical = [c for c in X_context if c not in numeric]
        medians = {c: X_context[c].median() if X_context[c].notna().any() else 0 for c in numeric}
        categories = {c: list(pd.unique(X_context[c].dropna())) for c in categorical}

        def encode(frame):
            encoded = frame.copy()
            for c in numeric:
                encoded[c] = encoded[c].fillna(medians[c])
                if not np.isfinite(encoded[c].to_numpy(float)).all():
                    raise ValueError("LeafContext requires finite or missing numeric values.")
            for c in categorical:
                encoded[c] = pd.Categorical(encoded[c], categories=categories[c]).codes.astype(str)
            return encoded

        model_type = CatBoostClassifier if self.classification else CatBoostRegressor
        model = model_type(**self.options)
        encoded = encode(X_context)
        model.fit(encoded, y_context, cat_features=categorical)
        leaves = model.calc_leaf_indexes(encoded)
        labels = y_context.reset_index(drop=True).copy()

        def select(queries):
            for leaf in model.calc_leaf_indexes(encode(queries)):
                matches = np.sum(leaves == leaf, axis=1)
                ranking = np.argsort(-matches, kind="stable")
                yield cover_classes(ranking, labels, self.n_neighbors, self.classification)

        return select
