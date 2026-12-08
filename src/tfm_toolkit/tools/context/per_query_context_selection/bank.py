"""Train-only finite context banks and explicitly bounded prepared model caches.

These are amortization candidates, not measured quality or latency claims.
Tune bank size only on source inner folds. Use a new cache wrapper per source
fit: a content fingerprint identifies context, not the evaluation fit boundary.
"""

import hashlib
import pickle
from numbers import Real

import numpy as np
import pandas as pd

from .selectors import FixedContext, HybridContext, MixedFeatureContext, _budget, _tie_keys, cover_classes


class ContextBank:
    """Route each query to a deterministic training-anchor context.

    Base policy must be MixedFeatureContext or HybridContext without dynamic
    eligibility. Anchors use seeded proportional stratification, reserving each
    class only when the bank can fit them; selected K-row contexts always apply
    the base policy class-coverage rule. Routing uses only
    anchor features with train-only robust mixed geometry and row-position ties.
    ``routing_options`` can override modality weights or embedding columns.
    ``global_fraction`` reserves floor(K * fraction) seeded training rows before
    local context filling and common class coverage. Zero preserves the pure
    local bank; one yields a single seeded fixed context. Tune only on inner
    folds; no quality benefit is assumed.
    """

    def __init__(self, base_policy, *, bank_size=8, seed=42, routing_options=None,
                 global_fraction=0.0):
        if not isinstance(base_policy, (MixedFeatureContext, HybridContext)):
            raise ValueError('ContextBank requires a mixed-feature or hybrid base policy.')
        if base_policy.eligibility is not None:
            raise ValueError('ContextBank does not support dynamic eligibility.')
        if (isinstance(global_fraction, bool) or not isinstance(global_fraction, Real)
                or not np.isfinite(global_fraction) or not 0 <= global_fraction <= 1):
            raise ValueError('global_fraction must be finite and between zero and one.')
        self.global_fraction = float(global_fraction)
        self.base_policy = base_policy
        self.bank_size = _budget(bank_size)
        self.seed = seed
        geometry = base_policy.mixed if isinstance(base_policy, HybridContext) else base_policy
        self.routing_options = dict(numeric_weight=geometry.numeric_weight,
                                    categorical_weight=geometry.categorical_weight,
                                    text_weight=geometry.text_weight,
                                    embedding_columns=geometry.embedding_columns)
        overrides = dict(routing_options or {})
        if set(overrides) - set(self.routing_options):
            raise ValueError('Routing options may only set modality weights and embedding columns.')
        self.routing_options.update(overrides)
        self.routing_options['tie_by_index'] = base_policy.tie_by_index
        # Validate routing options before any training.
        MixedFeatureContext(1, **self.routing_options)
        self.prepared_contexts_ = ()
        self.anchor_positions_ = ()

    def prepare(self, X_context, y_context):
        if self.base_policy.eligibility is not None:
            raise ValueError('ContextBank does not support dynamic eligibility.')
        if X_context.empty or not X_context.columns.is_unique:
            raise ValueError('ContextBank needs nonempty training rows and unique columns.')
        if not isinstance(y_context, pd.Series) or not X_context.index.equals(y_context.index):
            raise ValueError('Training labels must be a Series aligned with feature rows.')
        if y_context.isna().any():
            raise ValueError('Training labels must be nonmissing.')
        _tie_keys(X_context, self.base_policy.tie_by_index)
        X, y = X_context.copy(deep=True), y_context.copy(deep=True)
        if self.base_policy.n_neighbors >= len(X):
            rows = tuple(range(len(X)))
            self.anchor_positions_ = (0,)
            self.prepared_contexts_ = (rows,)
            return lambda queries: (rows for _ in range(len(queries)))
        cap = self.base_policy.n_neighbors
        global_count = int(np.floor(cap * self.global_fraction))
        global_rows = ()
        if global_count:
            global_rows = next(FixedContext(
                global_count, seed=self.seed,
                classification=self.base_policy.classification and global_count >= y.nunique()
            ).prepare(X, y)(X.iloc[:1]))
        if global_count == cap:
            if self.base_policy.classification and y.nunique() > cap:
                raise ValueError('Class count exceeds requested context cap.')
            # Every query uses one global context; no local tree fit or router
            # is necessary. Preserve the usual class-count failure if K is too
            # small, even when the global sampling itself could be uniform.
            rows = cover_classes(global_rows, y.reset_index(drop=True), cap,
                                 self.base_policy.classification)
            self.anchor_positions_ = (0,)
            self.prepared_contexts_ = (rows,)
            return lambda queries: (rows for _ in range(len(queries)))
        if self.base_policy.classification and y.nunique() > self.bank_size:
            # Anchors route queries; they are not model training contexts. A
            # small bank need not contain every class when every K-row context
            # still reserves each eligible class through the base selector.
            ranking = np.random.default_rng(self.seed).permutation(len(X))
            labels = y.reset_index(drop=True)
            classes = pd.unique(labels.iloc[ranking])
            counts = np.array([(labels == c).sum() for c in classes])
            quotas = self.bank_size * counts / counts.sum()
            allocation = np.floor(quotas).astype(int)
            remainder = self.bank_size - allocation.sum()
            allocation[np.argsort(-(quotas - allocation), kind="stable")[:remainder]] += 1
            anchors = tuple(sorted(int(row) for c, count in zip(classes, allocation)
                for row in [r for r in ranking if labels.iloc[r] == c][:count]))
        else:
            anchors = next(FixedContext(self.bank_size,
                                       classification=self.base_policy.classification,
                                       seed=self.seed).prepare(X, y)(X.iloc[:1]))
        anchor_frame = X.iloc[list(anchors)]
        base_select = self.base_policy.prepare(X, y)
        anchor_contexts = tuple(base_select(anchor_frame))
        if len(anchor_contexts) != len(anchors):
            raise ValueError('Base policy must return one context for each anchor.')
        if global_count:
            fallback = np.random.default_rng(self.seed).permutation(len(X)).tolist()
            labels = y.reset_index(drop=True)
            def combine(local):
                ranking = tuple(dict.fromkeys((*global_rows, *local)))
                if len(ranking) < cap:
                    ranking = tuple(dict.fromkeys((*ranking, *fallback)))
                return cover_classes(ranking, labels, cap, self.base_policy.classification)

            anchor_contexts = tuple(combine(local) for local in anchor_contexts)
        contexts = tuple(dict.fromkeys(anchor_contexts))
        route = MixedFeatureContext(1, **self.routing_options).prepare_ranker(
            anchor_frame, pd.Series(0, index=anchor_frame.index))
        self.anchor_positions_ = anchors
        self.prepared_contexts_ = contexts

        def select(queries):
            for ranking in route(queries):
                yield anchor_contexts[int(ranking[0])]

        return select


def _fingerprint(X, y):
    """Hash values, row order/identity, schema and label content, not just IDs.

    Scalar values must be pickle serializable. Pickle is used only to encode
    local values; no serialized external input is loaded or executed.
    """
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise ValueError('Cache contexts must be a DataFrame and label Series.')
    if not X.index.equals(y.index):
        raise ValueError('Cache features and labels must have aligned row identities.')
    def index_schema(index):
        return (type(index).__name__, index.dtype, tuple(index.names), index.tolist())
    payload = (index_schema(X.columns), tuple(X.dtypes), index_schema(X.index),
               X.to_numpy(dtype=object).tolist(), y.name, y.dtype,
               index_schema(y.index), y.tolist())
    try:
        encoded = pickle.dumps(payload, protocol=5)
    except (TypeError, pickle.PicklingError, AttributeError) as exc:
        raise ValueError('Cache context values must be serializable.') from exc
    return hashlib.sha256(encoded).digest()


class PreparedBackendCache:
    """Keep independent prepared callbacks resident for a finite context bank.

    ``backend_factory`` must return a fresh independent backend for every
    context/mode. Point and probability callbacks use separate providers because
    a provider may invalidate its old callback on another prepare call.
    Exceeding max_contexts raises; entries are never evicted. This cache is not
    thread-safe. A fresh wrapper per source fit is the caller's responsibility.
    """

    def __init__(self, backend_factory, *, max_contexts=8):
        self.backend_factory = backend_factory
        self.max_contexts = _budget(max_contexts)
        self._entries = {}
        self._providers = []

    @property
    def cache_count(self):
        """Number of unique resident context fingerprints, across both modes."""
        return len(self._entries)

    def _prepare(self, X_context, y_context, method):
        key = _fingerprint(X_context, y_context)
        entry = self._entries.get(key, {})
        if method in entry:
            return entry[method]
        if key not in self._entries and self.cache_count >= self.max_contexts:
            raise ValueError('Prepared backend cache exceeded max_contexts; no eviction is permitted.')
        backend = self.backend_factory()
        if any(backend is prior for prior in self._providers):
            raise ValueError('backend_factory must return fresh independent backends.')
        self._providers.append(backend)
        callback = getattr(backend, method)(X_context.copy(deep=True), y_context.copy(deep=True))
        if not callable(callback):
            raise ValueError('Backend preparation must return a prediction callback.')
        entry[method] = callback
        self._entries[key] = entry
        return callback

    def prepare(self, X_context, y_context):
        return self._prepare(X_context, y_context, 'prepare')

    def prepare_proba(self, X_context, y_context):
        return self._prepare(X_context, y_context, 'prepare_proba')

    def prefill(self, X_context, y_context, contexts, *, prediction_method='predict'):
        """Eagerly prepare deduplicated row-position contexts for setup timing."""
        if prediction_method not in ('predict', 'predict_proba'):
            raise ValueError('Use predict or predict_proba for cache prefill.')
        prepare = self.prepare if prediction_method == 'predict' else self.prepare_proba
        for context in contexts:
            rows = list(context)
            prepare(X_context.iloc[rows], y_context.iloc[rows])
        return self


class BankPredictor:
    """Fit and eagerly prefill a fresh finite bank cache for each source fit.

    With explicit task-declared ``classes``, use ProbabilityPredictor and cached
    probability providers for both predict and predict_proba. Otherwise use the
    shared point Predictor; probability output is unavailable. Explicit classes
    require a classification base policy. All index/model preparation happens
    inside fit; subsequent requests reuse its resident prepared callbacks.
    ``backend_factory`` must create independent providers, including across fits.
    """

    def __init__(self, *, backend_factory, context_policy, classes=None):
        if not isinstance(context_policy, ContextBank):
            raise ValueError('BankPredictor requires a ContextBank context_policy.')
        if classes is not None and not context_policy.base_policy.classification:
            raise ValueError('Explicit classes require a classification context policy.')
        self.backend_factory = backend_factory
        self.context_policy = context_policy
        self.classes = None if classes is None else pd.Index(classes).copy()
        self._predictor = None
        self._cache = None

    @property
    def cache_count(self):
        return 0 if self._cache is None else self._cache.cache_count

    def fit(self, X_context, y_context):
        from ....prediction import Predictor
        from .probability import ProbabilityPredictor

        # A failed new source fit must not leave the old source model usable.
        self._predictor = None
        self._cache = None
        cache = PreparedBackendCache(self.backend_factory,
                                     max_contexts=self.context_policy.bank_size)
        if self.classes is None:
            predictor = Predictor(backend=cache, context_policy=self.context_policy)
            method = 'predict'
        else:
            predictor = ProbabilityPredictor(backend=cache, classes=self.classes,
                                             context_policy=self.context_policy)
            method = 'predict_proba'
        predictor.fit(X_context, y_context)
        cache.prefill(X_context, y_context, self.context_policy.prepared_contexts_,
                      prediction_method=method)
        self._cache = cache
        self._predictor = predictor
        return self

    def predict(self, X_query):
        if self._predictor is None:
            raise ValueError('Call fit before predicting with BankPredictor.')
        return self._predictor.predict(X_query)

    def predict_proba(self, X_query):
        if self.classes is None:
            raise ValueError('Probability output requires explicit classification classes.')
        if self._predictor is None:
            raise ValueError('Call fit before predicting with BankPredictor.')
        return self._predictor.predict_proba(X_query)
