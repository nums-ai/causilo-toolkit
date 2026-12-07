"""Train-only mixed-feature retrieval and matched fixed selection.

These policies are independent implementations. No test labels or peer queries
are used. Row position breaks ties by default; source protocols can explicitly
require original nonnegative integer row IDs via tie_by_index=True.
"""

from numbers import Integral, Real

import numpy as np
import pandas as pd


def _budget(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("n_neighbors must be a positive integer.")
    return int(value)


def _tie_keys(frame, tie_by_index):
    """Snapshot source row IDs, validating even policies that need no ranking."""
    if not tie_by_index:
        return np.arange(len(frame))
    ids = frame.index.to_numpy(copy=True)
    if (not frame.index.is_unique
            or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                   or value < 0 for value in ids)):
        raise ValueError('tie_by_index requires unique nonnegative integer source row IDs.')
    return ids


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


def eligible_ranking(ranking, query, eligibility, n_rows):
    if eligibility is None:
        return ranking
    mask = np.asarray(eligibility(query.copy()))
    if mask.shape != (n_rows,) or mask.dtype != np.dtype(bool):
        raise ValueError("Eligibility must return one boolean per training row.")
    ranking = ranking[mask[ranking]]
    if not len(ranking):
        raise ValueError("No eligible training context rows for this query.")
    return ranking


class FixedContext:
    """Seeded fixed sample with the same class-coverage rule as retrieval.

    Classification uses proportional stratification with one slot per class.
    """

    def __init__(self, n_neighbors, *, classification=False, seed=42, eligibility=None):
        self.n_neighbors = _budget(n_neighbors)
        self.classification = classification
        self.seed = seed
        self.eligibility = eligibility

    def prepare(self, X_context, y_context):
        n_rows = len(X_context)
        rng = np.random.default_rng(self.seed)
        ranking = rng.permutation(n_rows)
        labels = y_context.reset_index(drop=True).copy()

        def sample(eligible):
            size = min(self.n_neighbors, len(eligible))
            if not self.classification:
                return tuple(sorted(eligible[:size].tolist()))
            classes = pd.unique(labels.iloc[eligible])
            if len(classes) > size:
                raise ValueError("Class count exceeds requested context cap.")
            # Allocate the remaining slots proportionally, with deterministic
            # largest-remainder rounding and no duplicate or exhausted classes.
            counts = np.array([(labels.iloc[eligible] == c).sum() for c in classes])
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
                selected.extend([r for r in eligible if labels.iloc[r] == c][:count])
            return tuple(sorted(map(int, selected)))

        rows = sample(ranking) if self.eligibility is None else None

        def select(queries):
            for _, query in queries.iterrows():
                yield rows if rows is not None else sample(
                    eligible_ranking(ranking, query, self.eligibility, n_rows))

        return select


class MixedFeatureContext:
    """Exact robust-scaled numerical and categorical-mismatch retrieval.

    Numerical missing values use train medians (zero for all-missing columns).
    Categorical missing values match each other and differ from observed values.
    Modality weights are explicit; tuning must use outer-training inner folds.
    """

    def __init__(self, n_neighbors, *, classification=False,
                 numeric_weight=1.0, categorical_weight=1.0,
                 text_weight=1.0, embedding_columns=(), eligibility=None,
                 tie_by_index=False):
        self.n_neighbors = _budget(n_neighbors)
        self.tie_by_index = tie_by_index
        weights = np.array([numeric_weight, categorical_weight, text_weight], dtype=float)
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() == 0:
            raise ValueError("Weights must be finite, nonnegative, and not all zero.")
        self.numeric_weight, self.categorical_weight, self.text_weight = weights
        self.classification = classification
        self.embedding_columns = tuple(embedding_columns)
        self.eligibility = eligibility

    def prepare(self, X_context, y_context):
        n_rows = len(X_context)
        _tie_keys(X_context, self.tie_by_index)
        if self.n_neighbors >= n_rows and self.eligibility is None:
            rows = tuple(range(n_rows))
            return lambda queries: (rows for _ in range(len(queries)))
        rank = self.prepare_ranker(X_context, y_context)
        labels = y_context.reset_index(drop=True).copy()
        return lambda queries: (cover_classes(ranking, labels, self.n_neighbors,
                                              self.classification)
                                for ranking in rank(queries))

    def prepare_ranker(self, X_context, y_context):
        """Prepare train-only geometry; yield full eligible rankings per query."""
        n_rows = len(X_context)
        row_ids = _tie_keys(X_context, self.tie_by_index)
        embeddings = list(self.embedding_columns)
        if len(set(embeddings)) != len(embeddings) or not set(embeddings).issubset(X_context):
            raise ValueError("Embedding columns must be unique context column names.")
        numeric = [c for c in X_context.select_dtypes(include="number", exclude="complex").columns if c not in embeddings]
        categorical = [c for c in X_context if c not in numeric and c not in embeddings]
        if not ((numeric and self.numeric_weight) or (categorical and self.categorical_weight)
                or (embeddings and self.text_weight)):
            raise ValueError("At least one present modality must have positive weight.")
        vectors = X_context[embeddings].to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(vectors).all():
            raise ValueError("Provided text embeddings must be finite.")
        vector_norms = np.linalg.norm(vectors, axis=1)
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

        def select(queries):
            for _, query in queries.iterrows():
                distances = np.zeros(n_rows)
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
                if embeddings and self.text_weight:
                    q = query[embeddings].to_numpy(dtype=float, na_value=np.nan)
                    if not np.isfinite(q).all():
                        raise ValueError("Provided text embeddings must be finite.")
                    norm = np.linalg.norm(q)
                    denominator = vector_norms * norm
                    cosine = np.divide(vectors @ q, denominator, out=np.zeros(len(vectors)), where=denominator != 0)
                    text_distance = 1 - np.clip(cosine, -1, 1)
                    text_distance[(vector_norms == 0) & (norm == 0)] = 0
                    distances += self.text_weight * text_distance
                ranking = (np.lexsort((row_ids, distances)) if self.tie_by_index
                           else np.argsort(distances, kind="stable"))
                ranking = eligible_ranking(ranking, query, self.eligibility, n_rows)
                yield ranking

        return select


class LeafContext:
    """Supervised equal-weight tree-leaf similarity using CatBoost 1.2.10.

    Fit a fresh policy on each inner training fold when tuning; preparing this
    policy on outer training and scoring inner validation would leak labels.
    """

    def __init__(self, n_neighbors, *, classification=False, seed=42,
                 iterations=64, depth=6, thread_count=1, eligibility=None,
                 tie_by_index=False):
        self.n_neighbors = _budget(n_neighbors)
        self.tie_by_index = tie_by_index
        self.classification = classification
        self.eligibility = eligibility
        self.options = dict(iterations=iterations, depth=depth, random_seed=seed,
                            thread_count=thread_count, verbose=False,
                            allow_writing_files=False, task_type="CPU")

    def prepare(self, X_context, y_context):
        _tie_keys(X_context, self.tie_by_index)
        if self.n_neighbors >= len(X_context) and self.eligibility is None:
            rows = tuple(range(len(X_context)))
            return lambda queries: (rows for _ in range(len(queries)))
        rank = self.prepare_ranker(X_context, y_context)
        labels = y_context.reset_index(drop=True).copy()
        return lambda queries: (cover_classes(ranking, labels, self.n_neighbors,
                                              self.classification)
                                for ranking in rank(queries))

    def prepare_ranker(self, X_context, y_context):
        """Fit one fresh train-only model; yield full eligible leaf rankings."""
        row_ids = _tie_keys(X_context, self.tie_by_index)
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

        def select(queries):
            for (_, query), leaf in zip(queries.iterrows(), model.calc_leaf_indexes(encode(queries))):
                matches = np.sum(leaves == leaf, axis=1)
                ranking = (np.lexsort((row_ids, -matches)) if self.tie_by_index
                           else np.argsort(-matches, kind="stable"))
                ranking = eligible_ranking(ranking, query, self.eligibility, len(leaves))
                yield ranking

        return select


class HybridContext:
    """Candidate reciprocal-rank fusion of mixed geometry and leaf similarity.

    ``fusion_weight`` weights mixed-feature retrieval; its complement weights
    supervised leaves. Ranks are one-based with reciprocal-rank constant 60.
    Tune weights only on source-derived inner training/validation folds. Each
    prepare call owns fresh training state; queries never fit or tune models.
    """

    def __init__(self, n_neighbors, *, classification=False,
                 numeric_weight=1.0, categorical_weight=1.0,
                 text_weight=1.0, embedding_columns=(), eligibility=None,
                 seed=42, iterations=64, depth=6, thread_count=1,
                 fusion_weight=0.5, tie_by_index=False):
        self.n_neighbors = _budget(n_neighbors)
        self.tie_by_index = tie_by_index
        if (isinstance(fusion_weight, bool) or not isinstance(fusion_weight, Real)
                or not np.isfinite(fusion_weight) or not 0 <= fusion_weight <= 1):
            raise ValueError("fusion_weight must be finite and between zero and one.")
        self.fusion_weight = float(fusion_weight)
        self.classification = classification
        self.eligibility = eligibility
        self.mixed = MixedFeatureContext(
            n_neighbors, classification=classification, numeric_weight=numeric_weight,
            categorical_weight=categorical_weight, text_weight=text_weight,
            embedding_columns=embedding_columns, eligibility=eligibility,
            tie_by_index=tie_by_index)
        self.leaf = LeafContext(n_neighbors, classification=classification, seed=seed,
                                iterations=iterations, depth=depth,
                                thread_count=thread_count, eligibility=eligibility,
                                tie_by_index=tie_by_index)

    def prepare(self, X_context, y_context):
        # Snapshot training input before lazy fitting, including when the first
        # queries fit the budget and a later query needs a trained ranker.
        training = X_context.copy(deep=True)
        targets = y_context.copy(deep=True)
        labels = targets.reset_index(drop=True)
        positions = np.arange(len(training))
        row_ids = _tie_keys(training, self.tie_by_index)
        # Static full pools can build their index during preparation, so setup
        # costs are comparable to LeafContext. Dynamic eligibility stays lazy.
        rankers = ((self.mixed.prepare_ranker(training, targets),
                    self.leaf.prepare_ranker(training, targets))
                   if self.eligibility is None and len(training) > self.n_neighbors else None)

        def select(queries):
            nonlocal rankers
            for i, (_, query) in enumerate(queries.iterrows()):
                eligible = eligible_ranking(positions, query, self.eligibility, len(training))
                if len(eligible) <= self.n_neighbors:
                    yield cover_classes(eligible, labels, self.n_neighbors, self.classification)
                    continue
                if rankers is None:
                    rankers = (self.mixed.prepare_ranker(training, targets),
                               self.leaf.prepare_ranker(training, targets))
                one = queries.iloc[[i]]
                mixed = np.asarray(next(iter(rankers[0](one))), dtype=int)
                leaf = np.asarray(next(iter(rankers[1](one))), dtype=int)
                expected = np.sort(eligible)
                if (not np.array_equal(np.sort(mixed), expected)
                        or not np.array_equal(np.sort(leaf), expected)):
                    raise ValueError("Hybrid rankers returned inconsistent eligible training rows.")
                scores = np.zeros(len(training))
                ranks = np.arange(1, len(eligible) + 1)
                scores[mixed] += self.fusion_weight / (60 + ranks)
                scores[leaf] += (1 - self.fusion_weight) / (60 + ranks)
                ranking = eligible[np.lexsort((row_ids[eligible], -scores[eligible]))]
                yield cover_classes(ranking, labels, self.n_neighbors, self.classification)

        return select
